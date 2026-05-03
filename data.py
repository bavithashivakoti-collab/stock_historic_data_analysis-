
from __future__ import annotations

import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. DATA FETCHING
# ─────────────────────────────────────────────

def fetch_stock_data(
    ticker: str,
    period_years: int = 5,
    end_date: str | None = None,
) -> pd.DataFrame:
    """
    Download historical OHLCV data for a given ticker.

    Args:
        ticker:       Stock symbol (e.g. 'AAPL', 'TSLA', 'RELIANCE.NS')
        period_years: Years of history to fetch
        end_date:     ISO date string for end of range (defaults to today)

    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume, Adj Close
    """
    end   = pd.to_datetime(end_date) if end_date else datetime.today()
    start = end - timedelta(days=period_years * 365)

    print(f"Fetching {ticker}  {start.date()} → {end.date()} ...")
    ticker_obj = yf.Ticker(ticker)
    df = ticker_obj.history(start=start, end=end, auto_adjust=True)

    if df.empty:
        raise ValueError(
            f"No data returned for '{ticker}'. "
            "Check the ticker symbol and your internet connection."
        )

    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(subset=["Close"], inplace=True)

    # Basic info
    info = {}
    try:
        raw = ticker_obj.info
        info = {
            "name":     raw.get("longName", ticker),
            "sector":   raw.get("sector", "N/A"),
            "currency": raw.get("currency", "USD"),
            "exchange": raw.get("exchange", "N/A"),
        }
    except Exception:
        info = {"name": ticker, "sector": "N/A", "currency": "USD", "exchange": "N/A"}

    print(f"  Fetched {len(df):,} trading days for {info['name']}")
    return df, info


# ─────────────────────────────────────────────
# 2. TECHNICAL INDICATORS
# ─────────────────────────────────────────────

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute and append technical indicators to the OHLCV DataFrame.

    Indicators added
    ────────────────
    Trend:
        SMA_20, SMA_50, SMA_200       Simple moving averages
        EMA_12, EMA_26                Exponential moving averages
        MACD, MACD_Signal, MACD_Hist  MACD oscillator
        BB_Upper, BB_Mid, BB_Lower    Bollinger Bands (20, 2σ)
        BB_Width, BB_Pct              Band width and %B

    Momentum:
        RSI_14                        Relative Strength Index
        Stoch_K, Stoch_D              Stochastic oscillator
        ROC_10                        Rate of change (10-day)

    Volatility:
        ATR_14                        Average True Range
        Daily_Return                  Log return
        Volatility_21                 21-day rolling std of log returns
        Volatility_63                 63-day rolling std of log returns

    Volume:
        OBV                           On-Balance Volume
        Volume_SMA_20                 20-day volume average
        Volume_Ratio                  Volume / Volume_SMA_20

    Derived:
        Gap                           Open vs previous Close
        High_Low_Range                Intraday range %
    """
    df = df.copy()
    close  = df["Close"]
    high   = df["High"]
    low    = df["Low"]
    volume = df["Volume"]

    # ── Trend ──
    df["SMA_20"]  = close.rolling(20).mean()
    df["SMA_50"]  = close.rolling(50).mean()
    df["SMA_200"] = close.rolling(200).mean()
    df["EMA_12"]  = _ema(close, 12)
    df["EMA_26"]  = _ema(close, 26)

    df["MACD"]        = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = _ema(df["MACD"], 9)
    df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]

    df["BB_Mid"]   = close.rolling(20).mean()
    bb_std         = close.rolling(20).std()
    df["BB_Upper"] = df["BB_Mid"] + 2 * bb_std
    df["BB_Lower"] = df["BB_Mid"] - 2 * bb_std
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]
    df["BB_Pct"]   = (close - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])

    # ── Momentum ──
    delta  = close.diff()
    gain   = delta.clip(lower=0).rolling(14).mean()
    loss   = (-delta.clip(upper=0)).rolling(14).mean()
    rs     = gain / loss.replace(0, np.nan)
    df["RSI_14"] = 100 - (100 / (1 + rs))

    low14  = low.rolling(14).min()
    high14 = high.rolling(14).max()
    df["Stoch_K"] = 100 * (close - low14) / (high14 - low14 + 1e-9)
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    df["ROC_10"] = close.pct_change(10) * 100

    # ── Volatility ──
    prev_close    = close.shift(1)
    tr            = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["ATR_14"]       = tr.rolling(14).mean()
    df["Daily_Return"] = np.log(close / close.shift(1))
    df["Volatility_21"]= df["Daily_Return"].rolling(21).std() * np.sqrt(252)
    df["Volatility_63"]= df["Daily_Return"].rolling(63).std() * np.sqrt(252)

    # ── Volume ──
    obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
    df["OBV"]           = obv
    df["Volume_SMA_20"] = volume.rolling(20).mean()
    df["Volume_Ratio"]  = volume / df["Volume_SMA_20"].replace(0, np.nan)

    # ── Derived ──
    df["Gap"]            = (df["Open"] / close.shift(1) - 1) * 100
    df["High_Low_Range"] = (high - low) / close * 100

    return df


# ─────────────────────────────────────────────
# 3. SUPPORT / RESISTANCE LEVELS
# ─────────────────────────────────────────────

def find_support_resistance(
    df: pd.DataFrame,
    window: int = 20,
    n_levels: int = 5,
) -> dict[str, list[float]]:
    """
    Identify local support and resistance levels using rolling pivots.
    Returns {'support': [...], 'resistance': [...]}
    """
    highs  = df["High"].rolling(window, center=True).max()
    lows   = df["Low"].rolling(window, center=True).min()

    resistance_raw = df["High"][df["High"] == highs].dropna().values
    support_raw    = df["Low"][df["Low"]   == lows ].dropna().values

    def cluster(levels, n):
        if len(levels) == 0:
            return []
        levels = np.sort(levels)
        clusters, current = [levels[0]], levels[0]
        for lv in levels[1:]:
            if (lv - current) / current < 0.02:   # within 2% → same cluster
                current = (current + lv) / 2
                clusters[-1] = current
            else:
                clusters.append(lv)
                current = lv
        # pick n levels closest to recent price
        recent = df["Close"].iloc[-1]
        return sorted(clusters, key=lambda x: abs(x - recent))[:n]

    return {
        "resistance": cluster(resistance_raw, n_levels),
        "support":    cluster(support_raw,    n_levels),
    }


# ─────────────────────────────────────────────
# 4. QUICK SUMMARY STATS
# ─────────────────────────────────────────────

def summary_stats(df: pd.DataFrame, info: dict) -> dict:
    close    = df["Close"]
    ret      = df["Daily_Return"] if "Daily_Return" in df.columns else np.log(close / close.shift(1))
    ann_ret  = ret.mean() * 252
    ann_vol  = ret.std()  * np.sqrt(252)
    sharpe   = ann_ret / ann_vol if ann_vol > 0 else 0

    rolling_max = close.cummax()
    drawdown    = (close - rolling_max) / rolling_max
    max_dd      = drawdown.min()

    ytd_start  = close[close.index.year == close.index[-1].year].iloc[0]
    ytd_ret    = (close.iloc[-1] / ytd_start - 1) * 100

    return {
        "ticker":          info.get("name", ""),
        "sector":          info.get("sector", ""),
        "currency":        info.get("currency", "USD"),
        "latest_price":    round(close.iloc[-1], 2),
        "52w_high":        round(close.rolling(252).max().iloc[-1], 2),
        "52w_low":         round(close.rolling(252).min().iloc[-1], 2),
        "ytd_return_pct":  round(ytd_ret, 2),
        "ann_return_pct":  round(ann_ret * 100, 2),
        "ann_volatility":  round(ann_vol * 100, 2),
        "sharpe_ratio":    round(sharpe, 3),
        "max_drawdown_pct":round(max_dd * 100, 2),
        "trading_days":    len(df),
    }


if __name__ == "__main__":
    df, info = fetch_stock_data("AAPL", period_years=3)
    df = add_technical_indicators(df)
    stats = summary_stats(df, info)
    print("\nSummary:")
    for k, v in stats.items():
        print(f"  {k:<22}: {v}")
