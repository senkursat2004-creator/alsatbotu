"""Technical indicator and stationary feature engineering for crypto OHLCV."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alsatbotu.config import FeatureConfig


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Pure uptrend (avg_loss == 0, avg_gain > 0) -> RSI = 100.0; flat (both 0) -> RSI = 50.0
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi.fillna(50.0)


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


TIMEFRAME_BARS_PER_DAY: dict[str, int] = {
    "1m": 1440,
    "5m": 288,
    "15m": 96,
    "30m": 48,
    "1h": 24,
    "4h": 6,
    "1d": 1,
}


def add_technical_features(
    df: pd.DataFrame,
    cfg: FeatureConfig | None = None,
    timeframe: str = "1h",
) -> pd.DataFrame:
    """Compute stationary ML features from raw OHLCV data without lookahead bias.

    All price-level indicators are normalized as ratios or log-returns so models generalize
    across different price scales (e.g. $20,000 vs $100,000 BTC), and multi-timeframe windows
    automatically adapt to `timeframe` (e.g. 15m, 1h, 4h, 1d).
    """
    cfg = cfg or FeatureConfig()
    bpd = TIMEFRAME_BARS_PER_DAY.get(timeframe, 24)
    bars_4h = max(1, round(bpd / 6))
    bars_1d = max(1, bpd)
    bars_7d = max(2, bpd * 7)
    bars_30d = max(10, bpd * 30)
    out = df.copy()

    close = out["close"]
    high = out["high"]
    low = out["low"]
    open_ = out["open"]
    volume = out["volume"]

    # 1. Log returns across multiple horizons
    log_close = np.log(close.clip(lower=1e-9))
    for lag in cfg.return_lags:
        out[f"feat_log_ret_{lag}"] = log_close.diff(lag)

    # 2. EMA relative distances & trend crossovers (9, 21, 50, 200)
    emas: dict[int, pd.Series] = {}
    for period in cfg.ema_periods:
        ema = close.ewm(span=period, adjust=False).mean()
        emas[period] = ema
        out[f"ema_{period}"] = ema  # Raw EMA kept for chart overlays, not fed as raw feature
        out[f"feat_ema_dist_{period}"] = (close - ema) / ema.replace(0.0, np.nan)

    if 9 in emas and 21 in emas:
        out["feat_ema_9_21_ratio"] = (emas[9] - emas[21]) / emas[21].replace(0.0, np.nan)
    if 21 in emas and 50 in emas:
        out["feat_ema_21_50_ratio"] = (emas[21] - emas[50]) / emas[50].replace(0.0, np.nan)
    if 50 in emas and 200 in emas:
        out["feat_ema_50_200_ratio"] = (emas[50] - emas[200]) / emas[200].replace(0.0, np.nan)

    # 3. Momentum: RSI & MACD (normalized by close price)
    out["rsi"] = compute_rsi(close, period=cfg.rsi_period)
    out["feat_rsi_norm"] = (out["rsi"] - 50.0) / 50.0

    ema_fast = close.ewm(span=cfg.macd_fast, adjust=False).mean()
    ema_slow = close.ewm(span=cfg.macd_slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=cfg.macd_signal, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    out["macd_line"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist
    out["feat_macd_pct"] = macd_line / close.replace(0.0, np.nan)
    out["feat_macd_signal_pct"] = macd_signal / close.replace(0.0, np.nan)
    out["feat_macd_hist_pct"] = macd_hist / close.replace(0.0, np.nan)

    # 4. Volatility: Bollinger Bands width & %B, ATR%, rolling std
    bb_mid = close.rolling(cfg.bb_period).mean()
    bb_std = close.rolling(cfg.bb_period).std()
    bb_upper = bb_mid + cfg.bb_std * bb_std
    bb_lower = bb_mid - cfg.bb_std * bb_std

    out["bb_upper"] = bb_upper
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_lower
    out["feat_bb_width"] = ((bb_upper - bb_lower) / bb_mid.replace(0.0, np.nan)).clip(0.0, 5.0)
    out["feat_bb_pct_b"] = ((close - bb_lower) / (bb_upper - bb_lower).replace(0.0, np.nan)).clip(-5.0, 5.0)

    atr = compute_atr(high, low, close, period=cfg.atr_period)
    out["atr"] = atr
    out["feat_atr_pct"] = atr / close.replace(0.0, np.nan)
    out["feat_volatility_20"] = out["feat_log_ret_1"].rolling(20).std()

    # 5. Volume: OBV momentum & volume ratio to moving average
    direction = np.sign(close.diff().fillna(0.0))
    obv = (direction * volume).cumsum()
    out["obv"] = obv
    obv_ma = obv.rolling(cfg.volume_ma_period).mean()
    obv_std = obv.rolling(cfg.volume_ma_period).std().replace(0.0, np.nan)
    out["feat_obv_zscore"] = ((obv - obv_ma) / obv_std).fillna(0.0).clip(-5.0, 5.0)

    vol_ma = volume.rolling(cfg.volume_ma_period).mean()
    safe_vol_ratio = np.where(vol_ma.to_numpy(dtype=float) > 1e-9, volume.to_numpy(dtype=float) / np.maximum(vol_ma.to_numpy(dtype=float), 1e-9), 1.0)
    out["feat_volume_ratio"] = np.log1p(np.clip(safe_vol_ratio, 0.0, 100.0))

    # 6. Candle microstructure (zero-range doji candles map cleanly to 0.0 instead of NaN gaps)
    candle_range = (high - low).replace(0.0, np.nan)
    out["feat_body_ratio"] = ((close - open_) / candle_range).fillna(0.0).clip(-1.0, 1.0)
    out["feat_upper_wick_ratio"] = ((high - np.maximum(open_, close)) / candle_range).fillna(0.0).clip(0.0, 1.0)
    out["feat_lower_wick_ratio"] = ((np.minimum(open_, close) - low) / candle_range).fillna(0.0).clip(0.0, 1.0)
    out["feat_hl_range_pct"] = ((high - low) / close.replace(0.0, np.nan)).fillna(0.0).clip(0.0, 2.0)

    # 7. Multi-Timeframe (4h / 1d / 7d) & Market Regime features (timeframe-aware & strictly backward-looking)
    out["feat_mtf_4h_ret"] = log_close.diff(bars_4h)
    out["feat_mtf_1d_ret"] = log_close.diff(bars_1d)
    eff_7d = min(bars_7d, max(2, len(out) // 3))
    out["feat_mtf_7d_ret"] = log_close.diff(eff_7d)
    out["feat_mtf_4h_rsi_norm"] = (compute_rsi(close, period=max(7, min(60, 14 * bars_4h))) - 50.0) / 50.0
    out["feat_mtf_1d_rsi_norm"] = (compute_rsi(close, period=max(14, min(120, 14 * bars_1d))) - 50.0) / 50.0

    vol_1d = out["feat_log_ret_1"].rolling(max(6, bars_1d), min_periods=6).std()
    vol_7d = out["feat_log_ret_1"].rolling(max(14, eff_7d), min_periods=12).std().replace(0.0, np.nan)
    out["feat_mtf_vol_ratio"] = (vol_1d / vol_7d).clip(0.0, 5.0)
    out["feat_regime_vol_zscore"] = (
        (vol_1d - vol_1d.rolling(max(14, eff_7d), min_periods=12).mean())
        / vol_1d.rolling(max(14, eff_7d), min_periods=12).std().replace(0.0, np.nan)
    ).clip(-4.0, 4.0)

    if 200 in emas:
        out["feat_regime_ema200_slope"] = (emas[200] / emas[200].shift(bars_1d).replace(0.0, np.nan) - 1.0).clip(-0.2, 0.2)

    roll_high_30d = high.rolling(bars_30d, min_periods=max(12, min(48, bars_1d))).max()
    roll_low_30d = low.rolling(bars_30d, min_periods=max(12, min(48, bars_1d))).min()
    out["feat_regime_drawdown_30d"] = (close / roll_high_30d.replace(0.0, np.nan) - 1.0).clip(-0.8, 0.0)
    out["feat_regime_pos_30d_range"] = (
        (close - roll_low_30d) / (roll_high_30d - roll_low_30d).replace(0.0, np.nan)
    ).clip(0.0, 1.0)

    # 8. Cyclical time features
    if "timestamp" in out.columns and pd.api.types.is_datetime64_any_dtype(out["timestamp"]):
        hours = out["timestamp"].dt.hour
        dow = out["timestamp"].dt.dayofweek
        out["feat_hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        out["feat_hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        out["feat_dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["feat_dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered list of stationary model feature columns (`feat_*`)."""
    return [c for c in df.columns if c.startswith("feat_")]
