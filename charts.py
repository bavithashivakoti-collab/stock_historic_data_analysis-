

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from prophet import Prophet

# ─── Palette ───────────────────────────────────────────────
C = dict(
    price   = "#0EA5E9",   # sky blue
    sma20   = "#F59E0B",   # amber
    sma50   = "#8B5CF6",   # violet
    sma200  = "#EC4899",   # pink
    bull    = "#22C55E",   # green
    bear    = "#EF4444",   # red
    neutral = "#64748B",   # slate
    band    = "rgba(14,165,233,0.12)",
    up_vol  = "rgba(34,197,94,0.6)",
    dn_vol  = "rgba(239,68,68,0.6)",
    bg      = "#0F172A",   # dark bg
    grid    = "#1E293B",
    text    = "#E2E8F0",
)

LAYOUT_BASE = dict(
    template        = "plotly_dark",
    paper_bgcolor   = C["bg"],
    plot_bgcolor    = C["bg"],
    font            = dict(family="'IBM Plex Mono', monospace", size=12, color=C["text"]),
    legend          = dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
    xaxis           = dict(gridcolor=C["grid"], showgrid=True, zeroline=False),
    yaxis           = dict(gridcolor=C["grid"], showgrid=True, zeroline=False),
    margin          = dict(l=60, r=40, t=60, b=50),
    hovermode       = "x unified",
)


def _apply_base(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(**LAYOUT_BASE, title=dict(text=title, font=dict(size=16)))
    return fig


# ─────────────────────────────────────────────
# 1. CANDLESTICK + SMA + VOLUME OVERVIEW
# ─────────────────────────────────────────────

def chart_price_overview(df: pd.DataFrame, ticker: str) -> go.Figure:
    """4-panel: Candlestick + SMAs / MACD / RSI / Volume"""
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        row_heights=[0.50, 0.18, 0.18, 0.14],
        vertical_spacing=0.02,
        subplot_titles=["Price + Moving Averages", "MACD", "RSI (14)", "Volume"],
    )

    # ── Candlestick ──
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name="OHLC",
        increasing_line_color=C["bull"],
        decreasing_line_color=C["bear"],
        increasing_fillcolor=C["bull"],
        decreasing_fillcolor=C["bear"],
    ), row=1, col=1)

    for col, color, name in [
        ("SMA_20",  C["sma20"],  "SMA 20"),
        ("SMA_50",  C["sma50"],  "SMA 50"),
        ("SMA_200", C["sma200"], "SMA 200"),
    ]:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], name=name,
                line=dict(color=color, width=1.2),
            ), row=1, col=1)

    # Bollinger Bands fill
    if "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Upper"], name="BB Upper",
            line=dict(color=C["price"], width=0.6, dash="dot"), showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Lower"], name="BB Band",
            line=dict(color=C["price"], width=0.6, dash="dot"),
            fill="tonexty", fillcolor=C["band"], showlegend=False,
        ), row=1, col=1)

    # ── MACD ──
    if "MACD" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD"], name="MACD",
            line=dict(color=C["price"], width=1.2),
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD_Signal"], name="Signal",
            line=dict(color=C["sma20"], width=1.2),
        ), row=2, col=1)
        colors = np.where(df["MACD_Hist"] >= 0, C["bull"], C["bear"])
        fig.add_trace(go.Bar(
            x=df.index, y=df["MACD_Hist"], name="Histogram",
            marker_color=colors.tolist(), showlegend=False,
        ), row=2, col=1)

    # ── RSI ──
    if "RSI_14" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["RSI_14"], name="RSI 14",
            line=dict(color=C["sma50"], width=1.5),
        ), row=3, col=1)
        for level, color in [(70, C["bear"]), (30, C["bull"]), (50, C["neutral"])]:
            fig.add_hline(y=level, line_dash="dash", line_color=color,
                          line_width=0.8, row=3, col=1)

    # ── Volume ──
    vol_colors = [C["up_vol"] if c >= o else C["dn_vol"]
                  for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker_color=vol_colors, showlegend=False,
    ), row=4, col=1)
    if "Volume_SMA_20" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["Volume_SMA_20"], name="Vol SMA 20",
            line=dict(color=C["sma20"], width=1.0),
        ), row=4, col=1)

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text=f"{ticker} — Price Overview", font=dict(size=16)),
        xaxis_rangeslider_visible=False,
        height=800,
    )
    return fig


# ─────────────────────────────────────────────
# 2. PROPHET FORECAST CHART
# ─────────────────────────────────────────────

def chart_forecast(
    df: pd.DataFrame,
    forecast: pd.DataFrame,
    ticker: str,
    last_date,
) -> go.Figure:
    """Prophet forecast with 95% uncertainty band, changepoints, and actual price."""
    fig = go.Figure()

    # Historical actual price
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"],
        name="Actual Price",
        line=dict(color=C["price"], width=1.8),
    ))

    # Historical in-sample fit
    hist_fc = forecast[forecast["ds"] <= pd.Timestamp(last_date)]
    fig.add_trace(go.Scatter(
        x=hist_fc["ds"], y=hist_fc["yhat_price"],
        name="Model Fit",
        line=dict(color=C["neutral"], width=1.0, dash="dot"),
        opacity=0.7,
    ))

    # Future forecast
    fut_fc = forecast[forecast["ds"] > pd.Timestamp(last_date)]
    if not fut_fc.empty:
        fig.add_trace(go.Scatter(
            x=fut_fc["ds"], y=fut_fc["yhat_upper_price"],
            name="95% Upper",
            line=dict(color=C["bull"], width=0.5, dash="dash"),
            showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=fut_fc["ds"], y=fut_fc["yhat_lower_price"],
            name="95% CI",
            line=dict(color=C["bear"], width=0.5, dash="dash"),
            fill="tonexty",
            fillcolor="rgba(99,102,241,0.18)",
        ))
        fig.add_trace(go.Scatter(
            x=fut_fc["ds"], y=fut_fc["yhat_price"],
            name="Forecast",
            line=dict(color="#818CF8", width=2.5),
        ))

    # Vertical line at last known date — use a shape to avoid Plotly string-timestamp bug
    last_ts = pd.Timestamp(last_date).value // 10**6  # milliseconds for Plotly
    fig.add_shape(
        type="line",
        x0=last_ts, x1=last_ts, y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(dash="dash", color=C["sma20"], width=1.2),
    )
    fig.add_annotation(
        x=last_ts, y=1, xref="x", yref="paper",
        text="Forecast start",
        showarrow=False,
        xanchor="left", yanchor="top",
        font=dict(color=C["sma20"], size=11),
        bgcolor="rgba(0,0,0,0)",
    )

    _apply_base(fig, f"{ticker} — Prophet Forecast")
    fig.update_layout(height=550)
    return fig


# ─────────────────────────────────────────────
# 3. TREND + SEASONALITY COMPONENTS
# ─────────────────────────────────────────────

def chart_components(forecast: pd.DataFrame, ticker: str) -> go.Figure:
    """Prophet decomposition: trend, yearly seasonality, weekly seasonality."""
    components = ["trend", "yearly", "weekly", "monthly"]
    present    = [c for c in components if c in forecast.columns]
    n          = len(present)

    fig = make_subplots(
        rows=n, cols=1,
        shared_xaxes=False,
        vertical_spacing=0.08,
        subplot_titles=[c.capitalize() for c in present],
    )

    colors = [C["price"], C["sma20"], C["sma50"], C["bull"]]
    for i, comp in enumerate(present):
        y = forecast[comp]
        if comp == "trend":
            # Back-transform trend from log scale
            y = np.exp(y)
        fig.add_trace(go.Scatter(
            x=forecast["ds"], y=y,
            name=comp.capitalize(),
            line=dict(color=colors[i % len(colors)], width=1.8),
            fill="tozeroy" if comp != "trend" else None,
            fillcolor=f"rgba(14,165,233,0.08)" if comp != "trend" else None,
        ), row=i + 1, col=1)

    _apply_base(fig, f"{ticker} — Forecast Components")
    fig.update_layout(height=180 * n + 80, showlegend=False)
    return fig


# ─────────────────────────────────────────────
# 4. RETURNS DISTRIBUTION
# ─────────────────────────────────────────────

def chart_returns(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Histogram + KDE of daily log returns with VaR lines."""
    if "Daily_Return" not in df.columns:
        df = df.copy()
        df["Daily_Return"] = np.log(df["Close"] / df["Close"].shift(1))

    returns = df["Daily_Return"].dropna()

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=returns,
        nbinsx=80,
        name="Daily Returns",
        marker_color=C["price"],
        opacity=0.75,
        histnorm="probability density",
    ))

    # Normal overlay
    from scipy.stats import norm
    mu, sigma = returns.mean(), returns.std()
    x_range = np.linspace(returns.min(), returns.max(), 200)
    fig.add_trace(go.Scatter(
        x=x_range, y=norm.pdf(x_range, mu, sigma),
        name="Normal fit",
        line=dict(color=C["sma20"], width=2),
    ))

    # VaR lines
    for pct, color, label in [
        (0.01, C["bear"],    "VaR 99%"),
        (0.05, C["sma20"],   "VaR 95%"),
    ]:
        var = returns.quantile(pct)
        fig.add_vline(x=var, line_dash="dash", line_color=color, line_width=1.2,
                      annotation_text=f"{label}: {var:.3f}",
                      annotation_position="top right",
                      annotation_font_color=color)

    _apply_base(fig, f"{ticker} — Return Distribution")
    fig.update_layout(
        xaxis_title="Daily Log Return",
        yaxis_title="Probability Density",
        height=420,
    )
    return fig


# ─────────────────────────────────────────────
# 5. ROLLING VOLATILITY
# ─────────────────────────────────────────────

def chart_volatility(df: pd.DataFrame, ticker: str) -> go.Figure:
    """21-day and 63-day annualised rolling volatility."""
    fig = go.Figure()
    for col, color, name in [
        ("Volatility_21", C["price"],  "21-day vol (ann.)"),
        ("Volatility_63", C["sma20"],  "63-day vol (ann.)"),
    ]:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col] * 100,
                name=name, line=dict(color=color, width=1.5),
            ))

    _apply_base(fig, f"{ticker} — Rolling Volatility (%)")
    fig.update_layout(yaxis_title="Annualised Volatility (%)", height=380)
    return fig


# ─────────────────────────────────────────────
# 6. DRAWDOWN
# ─────────────────────────────────────────────

def chart_drawdown(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Rolling drawdown from all-time high over the dataset period."""
    close     = df["Close"]
    roll_max  = close.cummax()
    drawdown  = (close - roll_max) / roll_max * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=drawdown,
        name="Drawdown",
        fill="tozeroy",
        fillcolor="rgba(239,68,68,0.25)",
        line=dict(color=C["bear"], width=1.2),
    ))
    fig.add_hline(y=-10, line_dash="dash", line_color=C["sma20"],
                  line_width=0.8, annotation_text="-10%")
    fig.add_hline(y=-20, line_dash="dash", line_color=C["bear"],
                  line_width=0.8, annotation_text="-20% (bear)")

    _apply_base(fig, f"{ticker} — Drawdown from Peak")
    fig.update_layout(yaxis_title="Drawdown (%)", height=380)
    return fig


# ─────────────────────────────────────────────
# 7. SUPPORT / RESISTANCE
# ─────────────────────────────────────────────

def chart_support_resistance(
    df: pd.DataFrame,
    levels: dict,
    ticker: str,
    lookback_days: int = 252,
) -> go.Figure:
    """Recent price with support and resistance levels."""
    recent = df.iloc[-lookback_days:]
    fig    = go.Figure()

    fig.add_trace(go.Scatter(
        x=recent.index, y=recent["Close"],
        name="Price", line=dict(color=C["price"], width=1.8),
    ))

    for lv in levels.get("resistance", []):
        fig.add_hline(y=lv, line_dash="dot", line_color=C["bear"], line_width=1.0,
                      annotation_text=f"R {lv:.2f}",
                      annotation_position="right",
                      annotation_font_color=C["bear"])
    for lv in levels.get("support", []):
        fig.add_hline(y=lv, line_dash="dot", line_color=C["bull"], line_width=1.0,
                      annotation_text=f"S {lv:.2f}",
                      annotation_position="right",
                      annotation_font_color=C["bull"])

    _apply_base(fig, f"{ticker} — Support & Resistance (1Y)")
    fig.update_layout(height=450)
    return fig


# ─────────────────────────────────────────────
# 8. CORRELATION HEATMAP (multi-ticker)
# ─────────────────────────────────────────────

def chart_correlation(close_dict: dict[str, pd.Series], title: str = "Return Correlation") -> go.Figure:
    """Heatmap of pairwise return correlations for a dict of {ticker: close_series}."""
    rets = pd.DataFrame({k: np.log(v / v.shift(1)) for k, v in close_dict.items()}).dropna()
    corr = rets.corr()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale=[[0, C["bear"]], [0.5, C["bg"]], [1, C["bull"]]],
        zmin=-1, zmax=1,
        text=corr.round(2).values,
        texttemplate="%{text}",
        showscale=True,
    ))
    _apply_base(fig, title)
    fig.update_layout(height=400)
    return fig


# ─────────────────────────────────────────────
# 9. SAVE ALL
# ─────────────────────────────────────────────

def save_all_charts(
    df:        pd.DataFrame,
    forecast_result: dict,
    ticker:    str,
    levels:    dict,
    out_dir:   str = ".",
) -> list[str]:
    """
    Render and save all charts as self-contained HTML files.
    Returns list of saved file paths.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)

    forecast = forecast_result["forecast"]
    last_date= forecast_result["last_date"]
    saved    = []

    charts = [
        (chart_price_overview(df, ticker),                      "01_price_overview"),
        (chart_forecast(df, forecast, ticker, last_date),       "02_forecast"),
        (chart_components(forecast, ticker),                     "03_components"),
        (chart_returns(df, ticker),                              "04_returns"),
        (chart_volatility(df, ticker),                           "05_volatility"),
        (chart_drawdown(df, ticker),                             "06_drawdown"),
        (chart_support_resistance(df, levels, ticker),           "07_support_resistance"),
    ]

    for fig, name in charts:
        path = os.path.join(out_dir, f"{ticker}_{name}.html")
        fig.write_html(path, include_plotlyjs="cdn")
        saved.append(path)
        print(f"  Saved: {path}")

    return saved
