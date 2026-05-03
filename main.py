
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import pandas as pd

from data import fetch_stock_data, add_technical_indicators, find_support_resistance, summary_stats
from forecast import build_forecast, scenario_summary
from charts import save_all_charts, chart_correlation


# ─────────────────────────────────────────────
# SINGLE TICKER PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(
    ticker:         str,
    period_years:   int  = 5,
    forecast_days:  int  = 90,
    run_cv:         bool = True,
    out_dir:        str  = "output",
    changepoint_scale: float = 0.05,
) -> dict:
    """Run the full analysis + forecast pipeline for a single ticker."""
    print("\n" + "=" * 60)
    print(f"  STOCK ANALYSIS PIPELINE — {ticker.upper()}")
    print("=" * 60)

    # ── 1. Fetch ──
    df, info = fetch_stock_data(ticker, period_years=period_years)

    # ── 2. Indicators ──
    print("Computing technical indicators...")
    df = add_technical_indicators(df)

    # ── 3. Support / Resistance ──
    print("Finding support and resistance levels...")
    levels = find_support_resistance(df)

    # ── 4. Summary stats ──
    stats = summary_stats(df, info)
    print("\nKey statistics:")
    for k, v in stats.items():
        print(f"  {k:<22}: {v}")

    # ── 5. Forecast ──
    result = build_forecast(
        df,
        forecast_days      = forecast_days,
        run_cv             = run_cv,
        changepoint_scale  = changepoint_scale,
    )

    # ── 6. Scenarios ──
    scenarios = scenario_summary(result["future_only"], result["last_price"])
    print(f"\nForecast scenarios ({scenarios.get('horizon_days', '?')}-day horizon):")
    print(f"  Bear  : {scenarios.get('bear_target','?')}  ({scenarios.get('bear_return_pct','?')}%)")
    print(f"  Base  : {scenarios.get('base_target','?')}  ({scenarios.get('base_return_pct','?')}%)")
    print(f"  Bull  : {scenarios.get('bull_target','?')}  ({scenarios.get('bull_return_pct','?')}%)")

    # ── 7. CV metrics ──
    if result["cv_metrics"] is not None:
        m = result["cv_metrics"]
        print("\nCross-validation metrics (log-price scale):")
        print(f"  Median RMSE  : {m['rmse'].median():.4f}")
        print(f"  Median MAE   : {m['mae'].median():.4f}")
        print(f"  Median MAPE  : {m['mape'].median():.4f}")

    # ── 8. Changepoints ──
    cp = result["changepoints"]
    if not cp.empty:
        print("\nTop structural changepoints detected:")
        for _, row in cp.head(5).iterrows():
            direction = "up" if row["delta"] > 0 else "down"
            print(f"  {str(row['date'].date()):12}  delta={row['delta']:+.4f}  ({direction})")

    # ── 9. Charts ──
    ticker_out = os.path.join(out_dir, ticker.upper())
    print(f"\nSaving charts to {ticker_out}/")
    saved = save_all_charts(df, result, ticker.upper(), levels, out_dir=ticker_out)

    # ── 10. Persist summary JSON ──
    summary = {
        "ticker":    ticker.upper(),
        "generated": datetime.now().isoformat(),
        "info":      info,
        "stats":     stats,
        "scenarios": scenarios,
        "levels":    {
            "resistance": [round(v, 2) for v in levels.get("resistance", [])],
            "support":    [round(v, 2) for v in levels.get("support",    [])],
        },
        "charts":    saved,
    }
    json_path = os.path.join(ticker_out, "summary.json")
    os.makedirs(ticker_out, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Saved: {json_path}")

    return {"df": df, "info": info, "result": result, "stats": stats, "scenarios": scenarios}


# ─────────────────────────────────────────────
# MULTI-TICKER COMPARISON
# ─────────────────────────────────────────────

def run_comparison(
    tickers:      list[str],
    period_years: int = 3,
    out_dir:      str = "output",
) -> None:
    """
    Fetch close prices for multiple tickers, plot:
      - Normalised performance (indexed to 100)
      - Pairwise return correlation heatmap
    """
    print("\n" + "=" * 60)
    print(f"  MULTI-TICKER COMPARISON: {', '.join(t.upper() for t in tickers)}")
    print("=" * 60)

    close_dict: dict[str, pd.Series] = {}
    stats_rows = []

    for ticker in tickers:
        try:
            df, info = fetch_stock_data(ticker, period_years=period_years)
            df = add_technical_indicators(df)
            close_dict[ticker.upper()] = df["Close"]
            stats_rows.append(summary_stats(df, info))
        except Exception as e:
            print(f"  Skipping {ticker}: {e}")

    if not close_dict:
        print("No valid tickers.")
        return

    # ── Normalised performance chart ──
    import plotly.graph_objects as go
    fig = go.Figure()
    colors = ["#0EA5E9", "#F59E0B", "#22C55E", "#EC4899", "#8B5CF6", "#EF4444"]
    for i, (t, series) in enumerate(close_dict.items()):
        normalised = series / series.iloc[0] * 100
        fig.add_trace(go.Scatter(
            x=series.index, y=normalised, name=t,
            line=dict(color=colors[i % len(colors)], width=1.8),
        ))
    fig.update_layout(
        template       = "plotly_dark",
        paper_bgcolor  = "#0F172A",
        plot_bgcolor   = "#0F172A",
        font           = dict(family="'IBM Plex Mono', monospace", size=12, color="#E2E8F0"),
        title          = dict(text="Normalised Performance (base = 100)", font=dict(size=16)),
        yaxis_title    = "Indexed Price (100 = start)",
        hovermode      = "x unified",
        height         = 500,
        margin         = dict(l=60, r=40, t=60, b=50),
    )

    comp_dir = os.path.join(out_dir, "comparison")
    os.makedirs(comp_dir, exist_ok=True)

    perf_path = os.path.join(comp_dir, "performance.html")
    fig.write_html(perf_path, include_plotlyjs="cdn")
    print(f"  Saved: {perf_path}")

    # ── Correlation heatmap ──
    corr_fig  = chart_correlation(close_dict, "Pairwise Return Correlation")
    corr_path = os.path.join(comp_dir, "correlation.html")
    corr_fig.write_html(corr_path, include_plotlyjs="cdn")
    print(f"  Saved: {corr_path}")

    # ── Stats table ──
    stats_df = pd.DataFrame(stats_rows)
    print("\nComparative statistics:")
    cols = ["ticker", "latest_price", "ytd_return_pct", "ann_return_pct",
            "ann_volatility", "sharpe_ratio", "max_drawdown_pct"]
    available = [c for c in cols if c in stats_df.columns]
    print(stats_df[available].to_string(index=False))

    stats_path = os.path.join(comp_dir, "comparison_stats.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"\n  Stats saved: {stats_path}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Stock analysis + Prophet forecasting pipeline")
    p.add_argument("--ticker",    default="AAPL",  help="Single ticker symbol (default: AAPL)")
    p.add_argument("--tickers",   nargs="+",        help="Multiple tickers for comparison mode")
    p.add_argument("--compare",   action="store_true", help="Run multi-ticker comparison only")
    p.add_argument("--horizon",   type=int, default=90,  help="Forecast horizon in days (default: 90)")
    p.add_argument("--years",     type=int, default=5,   help="Years of history to fetch (default: 5)")
    p.add_argument("--no-cv",     action="store_true",   help="Skip cross-validation (faster)")
    p.add_argument("--cp-scale",  type=float, default=0.05, help="Prophet changepoint scale (default: 0.05)")
    p.add_argument("--out-dir",   default="output",      help="Output directory (default: ./output)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.compare and args.tickers:
        run_comparison(args.tickers, period_years=args.years, out_dir=args.out_dir)
    elif args.tickers:
        # Run full pipeline for each ticker
        for t in args.tickers:
            run_pipeline(
                ticker            = t,
                period_years      = args.years,
                forecast_days     = args.horizon,
                run_cv            = not args.no_cv,
                out_dir           = args.out_dir,
                changepoint_scale = args.cp_scale,
            )
    else:
        run_pipeline(
            ticker            = args.ticker,
            period_years      = args.years,
            forecast_days     = args.horizon,
            run_cv            = not args.no_cv,
            out_dir           = args.out_dir,
            changepoint_scale = args.cp_scale,
        )
