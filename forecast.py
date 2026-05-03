
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from prophet.plot import plot_cross_validation_metric

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. PROPHET DATA PREP
# ─────────────────────────────────────────────

REGRESSORS = [
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "BB_Pct",
    "Volatility_21",
    "Volume_Ratio",
    "ROC_10",
]


def _prepare_prophet_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert OHLCV+indicators DataFrame to Prophet format.
    Prophet requires columns 'ds' (datestamp) and 'y' (target).
    Regressors are added as additional columns.
    """
    pdf = pd.DataFrame()
    pdf["ds"] = pd.to_datetime(df.index)
    pdf["y"]  = np.log(df["Close"].values)   # model log-price → smoother

    for reg in REGRESSORS:
        if reg in df.columns:
            # Normalise each regressor to [-1, 1] to keep Prophet stable
            col  = df[reg].fillna(method="ffill").fillna(0)
            rng  = col.max() - col.min()
            pdf[reg] = ((col - col.min()) / rng * 2 - 1).values if rng != 0 else 0.0

    pdf = pdf.dropna(subset=["y"])
    return pdf.reset_index(drop=True)


def _make_future_regressors(
    pdf: pd.DataFrame,
    future: pd.DataFrame,
    forecast_days: int,
) -> pd.DataFrame:
    """
    Fill regressor columns in the future frame by propagating the last
    known values + adding Gaussian noise to simulate uncertainty.
    """
    future = future.copy()
    train_tail = pdf[REGRESSORS].iloc[-30:] if all(r in pdf.columns for r in REGRESSORS) else None

    for reg in REGRESSORS:
        if reg not in pdf.columns:
            continue
        last_vals = pdf[reg].dropna().tail(20).values
        mean, std = last_vals.mean(), last_vals.std() * 0.3

        # Known period — use actual values
        future.loc[future["ds"].isin(pdf["ds"]), reg] = pdf.set_index("ds")[reg].reindex(
            future.loc[future["ds"].isin(pdf["ds"]), "ds"]
        ).values

        # Future period — random walk around last observed value
        n_future = future["ds"].gt(pdf["ds"].max()).sum()
        future.loc[future["ds"].gt(pdf["ds"].max()), reg] = (
            mean + np.random.normal(0, std, n_future)
        ).clip(-1, 1)

    return future


# ─────────────────────────────────────────────
# 2. MODEL CONSTRUCTION
# ─────────────────────────────────────────────

def build_prophet_model(
    growth:           str   = "linear",
    changepoint_scale: float = 0.05,
    seasonality_scale: float = 10.0,
    yearly:           bool  = True,
    weekly:           bool  = True,
    monthly:          bool  = True,
) -> Prophet:
    """Instantiate and configure a Prophet model."""
    model = Prophet(
        growth                      = growth,
        changepoint_prior_scale     = changepoint_scale,
        seasonality_prior_scale     = seasonality_scale,
        yearly_seasonality          = yearly,
        weekly_seasonality          = weekly,
        daily_seasonality           = False,
        interval_width              = 0.95,
        uncertainty_samples         = 1000,
    )

    if monthly:
        model.add_seasonality(name="monthly", period=30.5, fourier_order=5)

    # Add earnings season effect (quarterly, ~63 trading days)
    model.add_seasonality(name="quarterly", period=91.25, fourier_order=5)

    for reg in REGRESSORS:
        model.add_regressor(reg, standardize=False)

    return model


# ─────────────────────────────────────────────
# 3. CROSS-VALIDATION
# ─────────────────────────────────────────────

def run_cross_validation(
    model:       Prophet,
    pdf:         pd.DataFrame,
    horizon_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run Prophet cross-validation with a rolling-window approach.
    Uses the last 80% of data so at least one fold always fits.

    Returns (cv_df, metrics_df).
    """
    n_days    = (pdf["ds"].max() - pdf["ds"].min()).days
    initial   = f"{int(n_days * 0.6)} days"
    period    = f"{max(horizon_days // 2, 30)} days"
    horizon   = f"{horizon_days} days"

    print(f"  Cross-validation: initial={initial}, period={period}, horizon={horizon}")
    cv_df      = cross_validation(model, initial=initial, period=period, horizon=horizon,
                                   parallel=None, disable_tqdm=True)
    metrics_df = performance_metrics(cv_df)
    return cv_df, metrics_df


# ─────────────────────────────────────────────
# 4. CHANGEPOINT ANALYSIS
# ─────────────────────────────────────────────

def get_changepoints(model: Prophet, pdf: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """
    Return the most significant detected changepoints with their dates
    and the magnitude of trend change at each point.
    """
    if not hasattr(model, "params"):
        return pd.DataFrame()

    try:
        deltas  = model.params["delta"].mean(axis=0)
        cp_dates= model.changepoints
        cp_df   = pd.DataFrame({
            "date":      cp_dates,
            "delta":     deltas,
            "abs_delta": np.abs(deltas),
        }).sort_values("abs_delta", ascending=False).head(top_n)
        return cp_df.reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


# ─────────────────────────────────────────────
# 5. MAIN FORECAST FUNCTION
# ─────────────────────────────────────────────

def build_forecast(
    df:             pd.DataFrame,
    forecast_days:  int   = 90,
    run_cv:         bool  = True,
    cv_horizon_days: int  = 30,
    changepoint_scale: float = 0.05,
) -> dict[str, Any]:
    """
    Build a full Prophet forecast for the given OHLCV+indicators DataFrame.

    Args:
        df:               Output of add_technical_indicators()
        forecast_days:    Number of calendar days to forecast ahead
        run_cv:           Whether to run cross-validation (adds ~30s)
        cv_horizon_days:  Horizon for cross-validation
        changepoint_scale: Prophet changepoint sensitivity (higher = more flexible)

    Returns a dict with keys:
        forecast     — full forecast DataFrame (historical + future)
        future_only  — just the forecasted future rows
        cv_metrics   — cross-validation metric summary (or None)
        changepoints — DataFrame of significant trend change points
        model        — fitted Prophet object
        pdf          — Prophet-format training DataFrame
        last_price   — last actual closing price
        last_log     — log of last price (to back-transform yhat)
    """
    print("\nPreparing Prophet training data...")
    pdf = _prepare_prophet_df(df)
    print(f"  Training rows: {len(pdf)}  |  Regressors: {[r for r in REGRESSORS if r in pdf.columns]}")

    print("Building and fitting Prophet model...")
    model = build_prophet_model(changepoint_scale=changepoint_scale)
    model.fit(pdf)
    print("  Model fitted.")

    # Build future frame
    future = model.make_future_dataframe(periods=forecast_days, freq="D")
    future = _make_future_regressors(pdf, future, forecast_days)

    print("Generating forecast...")
    forecast = model.predict(future)

    # Back-transform from log-price to price
    for col in ["yhat", "yhat_lower", "yhat_upper", "trend", "trend_lower", "trend_upper"]:
        if col in forecast.columns:
            forecast[f"{col}_price"] = np.exp(forecast[col])

    last_price = df["Close"].iloc[-1]
    last_date  = df.index[-1]
    future_only = forecast[forecast["ds"] > pd.Timestamp(last_date)].copy()

    # Cross-validation
    cv_metrics = None
    if run_cv:
        print("Running cross-validation...")
        try:
            cv_df, cv_metrics = run_cross_validation(model, pdf, horizon_days=cv_horizon_days)
            print(f"  CV RMSE (median): {cv_metrics['rmse'].median():.4f} (log-price scale)")
        except Exception as e:
            print(f"  Cross-validation skipped: {e}")

    # Changepoints
    changepoints = get_changepoints(model, pdf)
    if not changepoints.empty:
        print(f"  Top changepoint: {changepoints.iloc[0]['date'].date()}")

    return {
        "forecast":     forecast,
        "future_only":  future_only,
        "cv_metrics":   cv_metrics,
        "changepoints": changepoints,
        "model":        model,
        "pdf":          pdf,
        "last_price":   last_price,
        "last_date":    last_date,
    }


# ─────────────────────────────────────────────
# 6. SCENARIO ANALYSIS
# ─────────────────────────────────────────────

def scenario_summary(future_only: pd.DataFrame, last_price: float) -> dict:
    """
    Summarise bull / base / bear price targets from the forecast.
    """
    if future_only.empty:
        return {}

    end = future_only.iloc[-1]
    return {
        "horizon_days":   len(future_only),
        "base_target":    round(float(np.exp(end["yhat"])),       2),
        "bull_target":    round(float(np.exp(end["yhat_upper"])), 2),
        "bear_target":    round(float(np.exp(end["yhat_lower"])), 2),
        "base_return_pct":round((np.exp(end["yhat"])       / last_price - 1) * 100, 2),
        "bull_return_pct":round((np.exp(end["yhat_upper"]) / last_price - 1) * 100, 2),
        "bear_return_pct":round((np.exp(end["yhat_lower"]) / last_price - 1) * 100, 2),
    }


if __name__ == "__main__":
    from data import fetch_stock_data, add_technical_indicators
    df, info = fetch_stock_data("AAPL", period_years=3)
    df = add_technical_indicators(df)
    result = build_forecast(df, forecast_days=60, run_cv=True)
    sc = scenario_summary(result["future_only"], result["last_price"])
    print("\nScenario summary:")
    for k, v in sc.items():
        print(f"  {k:<22}: {v}")
