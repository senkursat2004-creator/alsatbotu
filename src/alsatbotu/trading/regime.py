"""Shared market-regime entry filters used identically by the backtest engine and live paper bot.

Filters (all computed on CLOSED candles only — zero lookahead):
1. Higher-timeframe trend (HTF): ~daily EMA-50 approximated by an EMA of span
   `htf_ema_days * bars_per_day` on the trading timeframe. LONG requires price >= HTF EMA,
   SHORT requires price <= HTF EMA.
2. Over-extension: `(close - EMA21) / ATR`. Blocks chasing LONGs far above / SHORTs far below
   the short-term mean (entry timing guard).
3. BTC regime: blocks LONGs on a BTC 24h crash (<= -btc_shock_pct) and SHORTs on a BTC 24h
   pump (>= +btc_shock_pct). Optionally requires alt LONGs only when BTC > its EMA-200 and
   alt SHORTs only when BTC < its EMA-200.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from alsatbotu.config import RiskConfig

BARS_PER_DAY = {"1m": 1440, "5m": 288, "15m": 96, "30m": 48, "1h": 24, "4h": 6, "1d": 1}

REGIME_COLUMNS = (
    "htf_ema",
    "ext_atr",
    "btc_ret_24h",
    "btc_above_ema200",
    "atr_pct",
    "upper_wick_ratio",
    "lower_wick_ratio",
)


def _finite(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def regime_filters_enabled(cfg: RiskConfig) -> bool:
    return bool(
        cfg.htf_trend_filter
        or cfg.max_entry_extension_atr > 0
        or cfg.btc_shock_pct > 0
        or cfg.btc_ema200_align
        or cfg.max_atr_pct > 0
        or cfg.min_atr_pct > 0
        or cfg.max_wick_ratio > 0
    )


def compute_symbol_regime(featured_df: pd.DataFrame, timeframe: str, htf_ema_days: int = 50) -> pd.DataFrame:
    """Return DataFrame with closed-candle symbol regime columns aligned to featured_df rows."""
    bpd = BARS_PER_DAY.get(timeframe, 6)
    close = featured_df["close"].astype(float)
    span = max(2, int(htf_ema_days * bpd))
    htf_ema = close.ewm(span=span, adjust=False, min_periods=min(span, max(50, span // 2))).mean()
    ema21 = featured_df["ema_21"].astype(float) if "ema_21" in featured_df.columns else close.ewm(span=21, adjust=False).mean()
    atr = featured_df["atr"].astype(float) if "atr" in featured_df.columns else pd.Series(np.nan, index=featured_df.index)
    ext_atr = (close - ema21) / atr.replace(0.0, np.nan)
    atr_pct = atr / close.replace(0.0, np.nan)
    if {"open", "high", "low"}.issubset(featured_df.columns):
        open_ = featured_df["open"].astype(float)
        high = featured_df["high"].astype(float)
        low = featured_df["low"].astype(float)
        candle_range = (high - low).replace(0.0, np.nan)
        upper_wick_ratio = ((high - np.maximum(open_, close)) / candle_range).clip(0.0, 1.0)
        lower_wick_ratio = ((np.minimum(open_, close) - low) / candle_range).clip(0.0, 1.0)
    else:
        upper_wick_ratio = pd.Series(np.nan, index=featured_df.index)
        lower_wick_ratio = pd.Series(np.nan, index=featured_df.index)
    return pd.DataFrame(
        {
            "htf_ema": htf_ema,
            "ext_atr": ext_atr,
            "atr_pct": atr_pct,
            "upper_wick_ratio": upper_wick_ratio,
            "lower_wick_ratio": lower_wick_ratio,
        },
        index=featured_df.index,
    )


def compute_btc_regime(btc_df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Return DataFrame [timestamp, btc_ret_24h, btc_above_ema200] from CLOSED BTC candles."""
    bpd = BARS_PER_DAY.get(timeframe, 6)
    close = btc_df["close"].astype(float)
    ema200 = btc_df["ema_200"].astype(float) if "ema_200" in btc_df.columns else close.ewm(span=200, adjust=False).mean()
    ret_24h = close / close.shift(max(1, bpd)) - 1.0
    above = (close >= ema200).astype(float)
    above[ema200.isna()] = np.nan
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(btc_df["timestamp"], utc=True),
            "btc_ret_24h": ret_24h.to_numpy(),
            "btc_above_ema200": above.to_numpy(),
        }
    )


def add_regime_columns(
    featured_df: pd.DataFrame,
    timeframe: str,
    btc_featured_df: pd.DataFrame | None = None,
    htf_ema_days: int = 50,
) -> pd.DataFrame:
    """Attach regime columns to a featured (closed-candle) DataFrame for backtesting."""
    out = featured_df.copy()
    sym_reg = compute_symbol_regime(out, timeframe, htf_ema_days=htf_ema_days)
    out["htf_ema"] = sym_reg["htf_ema"].to_numpy()
    out["ext_atr"] = sym_reg["ext_atr"].to_numpy()
    out["atr_pct"] = sym_reg["atr_pct"].to_numpy()
    out["upper_wick_ratio"] = sym_reg["upper_wick_ratio"].to_numpy()
    out["lower_wick_ratio"] = sym_reg["lower_wick_ratio"].to_numpy()
    if btc_featured_df is not None and len(btc_featured_df) > 0:
        btc_reg = compute_btc_regime(btc_featured_df, timeframe).sort_values("timestamp")
        left = out[["timestamp"]].copy()
        left["timestamp"] = pd.to_datetime(left["timestamp"], utc=True)
        left["_row"] = np.arange(len(left))
        merged = pd.merge_asof(left.sort_values("timestamp"), btc_reg, on="timestamp", direction="backward")
        merged = merged.sort_values("_row")
        out["btc_ret_24h"] = merged["btc_ret_24h"].to_numpy()
        out["btc_above_ema200"] = merged["btc_above_ema200"].to_numpy()
    else:
        out["btc_ret_24h"] = np.nan
        out["btc_above_ema200"] = np.nan
    return out


def latest_regime_snapshot(featured_df: pd.DataFrame, timeframe: str, htf_ema_days: int = 50) -> dict[str, float | None]:
    """Latest closed-candle symbol regime values for the live bot."""
    reg = compute_symbol_regime(featured_df, timeframe, htf_ema_days=htf_ema_days)
    last = reg.iloc[-1]
    return {
        "htf_ema": float(last["htf_ema"]) if _finite(last["htf_ema"]) else None,
        "ext_atr": float(last["ext_atr"]) if _finite(last["ext_atr"]) else None,
        "atr_pct": float(last["atr_pct"]) if _finite(last["atr_pct"]) else None,
        "upper_wick_ratio": float(last["upper_wick_ratio"]) if _finite(last["upper_wick_ratio"]) else None,
        "lower_wick_ratio": float(last["lower_wick_ratio"]) if _finite(last["lower_wick_ratio"]) else None,
    }


def latest_btc_snapshot(btc_featured_df: pd.DataFrame, timeframe: str) -> dict[str, float | None]:
    reg = compute_btc_regime(btc_featured_df, timeframe)
    last = reg.iloc[-1]
    return {
        "btc_ret_24h": float(last["btc_ret_24h"]) if _finite(last["btc_ret_24h"]) else None,
        "btc_above_ema200": float(last["btc_above_ema200"]) if _finite(last["btc_above_ema200"]) else None,
    }


def regime_block_reason(
    side: str,
    price: float,
    cfg: RiskConfig,
    htf_ema: float | None = None,
    ext_atr: float | None = None,
    btc_ret_24h: float | None = None,
    btc_above_ema200: float | None = None,
    is_btc: bool = False,
    atr_pct: float | None = None,
    upper_wick_ratio: float | None = None,
    lower_wick_ratio: float | None = None,
) -> str | None:
    """Return a block reason string if the entry violates a regime filter, else None.

    Missing (None / NaN) inputs never block (fail-open), matching backtest warm-up behavior.
    """
    if side not in ("LONG", "SHORT"):
        return None
    if cfg.htf_trend_filter and _finite(htf_ema) and float(htf_ema) > 0:
        if side == "LONG" and price < float(htf_ema):
            return "FILTERED_BY_HTF_TREND"
        if side == "SHORT" and price > float(htf_ema):
            return "FILTERED_BY_HTF_TREND"
    if cfg.max_entry_extension_atr > 0 and _finite(ext_atr):
        if side == "LONG" and float(ext_atr) > cfg.max_entry_extension_atr:
            return "FILTERED_BY_OVEREXTENSION"
        if side == "SHORT" and float(ext_atr) < -cfg.max_entry_extension_atr:
            return "FILTERED_BY_OVEREXTENSION"
    if cfg.btc_shock_pct > 0 and _finite(btc_ret_24h):
        if side == "LONG" and float(btc_ret_24h) <= -cfg.btc_shock_pct:
            return "FILTERED_BY_BTC_SHOCK"
        if side == "SHORT" and float(btc_ret_24h) >= cfg.btc_shock_pct:
            return "FILTERED_BY_BTC_SHOCK"
    if cfg.btc_ema200_align and not is_btc and _finite(btc_above_ema200):
        if side == "LONG" and float(btc_above_ema200) < 0.5:
            return "FILTERED_BY_BTC_TREND"
        if side == "SHORT" and float(btc_above_ema200) >= 0.5:
            return "FILTERED_BY_BTC_TREND"
    if cfg.max_atr_pct > 0 and _finite(atr_pct) and float(atr_pct) > cfg.max_atr_pct:
        return "FILTERED_BY_HIGH_VOLATILITY"
    if cfg.min_atr_pct > 0 and _finite(atr_pct) and float(atr_pct) < cfg.min_atr_pct:
        return "FILTERED_BY_LOW_VOLATILITY"
    if cfg.max_wick_ratio > 0:
        if side == "LONG" and _finite(upper_wick_ratio) and float(upper_wick_ratio) > cfg.max_wick_ratio:
            return "FILTERED_BY_WICK_TRAP"
        if side == "SHORT" and _finite(lower_wick_ratio) and float(lower_wick_ratio) > cfg.max_wick_ratio:
            return "FILTERED_BY_WICK_TRAP"
    return None
