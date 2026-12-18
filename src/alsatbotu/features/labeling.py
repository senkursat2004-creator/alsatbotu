"""Target labeling, chronological splitting, and strictly leak-free feature scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from alsatbotu.config import LabelingConfig
from alsatbotu.features.indicators import get_feature_columns

LABEL_NAMES: dict[int, str] = {
    0: "SELL",
    1: "HOLD",
    2: "BUY",
}


@dataclass
class DatasetSplits:
    """Chronological train/val/test splits with a scaler fit strictly on training data."""

    feature_cols: list[str]
    scaler: StandardScaler
    X_train: np.ndarray
    y_train: np.ndarray
    df_train: pd.DataFrame
    X_val: np.ndarray
    y_val: np.ndarray
    df_val: pd.DataFrame
    X_test: np.ndarray
    y_test: np.ndarray
    df_test: pd.DataFrame


def create_triple_barrier_target(
    df: pd.DataFrame,
    horizon: int = 12,
    tp_atr_mult: float = 1.75,
    sl_atr_mult: float = 1.75,
    fallback_pct: float = 0.015,
    friction_pct: float = 0.002,
) -> pd.DataFrame:
    """Triple-Barrier Labeling aligned with ATR-based TP/SL execution and round-trip friction.

    For each candle `i`, scans forward up to `horizon` candles checking intrabar high/low:
      - Upper barrier touched first (`high >= entry + tp_atr_mult * atr + entry * friction_pct`) -> 2 (BUY)
      - Lower barrier touched first (`low  <= entry - sl_atr_mult * atr - entry * friction_pct`) -> 0 (SELL)
      - Vertical barrier (neither touched within `horizon`)                                       -> 1 (HOLD)
    """
    out = df.copy()
    closes = out["close"].to_numpy(dtype=float)
    highs = out["high"].to_numpy(dtype=float)
    lows = out["low"].to_numpy(dtype=float)
    atrs = (
        out["atr"].to_numpy(dtype=float)
        if "atr" in out.columns
        else closes * fallback_pct
    )

    n = len(out)
    target = np.ones(n, dtype=int)

    for i in range(n - horizon):
        entry = closes[i]
        atr_val = atrs[i]
        if not np.isfinite(atr_val) or atr_val <= 0:
            atr_val = entry * fallback_pct
        friction_abs = entry * max(0.0, friction_pct)
        upper = entry + tp_atr_mult * atr_val + friction_abs
        lower = entry - sl_atr_mult * atr_val - friction_abs

        label = 1
        for j in range(i + 1, i + horizon + 1):
            hit_up = highs[j] >= upper
            hit_dn = lows[j] <= lower
            if hit_up and not hit_dn:
                label = 2
                break
            if hit_dn and not hit_up:
                label = 0
                break
            if hit_up and hit_dn:
                # Ambiguous intrabar touch -> conservative HOLD
                label = 1
                break
        target[i] = label

    out["target"] = target
    out["future_return"] = out["close"].shift(-horizon) / out["close"] - 1.0
    return out.iloc[:-horizon].copy() if horizon > 0 else out


def create_classification_target(
    df: pd.DataFrame,
    horizon: int = 6,
    threshold_pct: float = 0.010,
    use_atr_threshold: bool = True,
    atr_multiplier: float = 0.65,
) -> pd.DataFrame:
    """Label each row with future directional class over `horizon` candles."""
    out = df.copy()
    future_return = out["close"].shift(-horizon) / out["close"] - 1.0
    out["future_return"] = future_return

    if use_atr_threshold and "feat_atr_pct" in out.columns:
        dyn_thr = (out["feat_atr_pct"] * np.sqrt(max(horizon, 1)) * atr_multiplier).clip(0.004, 0.030)
        dyn_thr = dyn_thr.fillna(threshold_pct)
    else:
        dyn_thr = pd.Series(threshold_pct, index=out.index)

    target = np.ones(len(out), dtype=int)
    target[future_return > dyn_thr] = 2
    target[future_return < -dyn_thr] = 0
    out["target"] = target
    out = out.iloc[:-horizon].copy() if horizon > 0 else out
    return out


def prepare_datasets(
    featured_df: pd.DataFrame,
    cfg: LabelingConfig | None = None,
) -> DatasetSplits:
    """Create target labels, perform chronological 70/15/15 split, and fit StandardScaler on train only."""
    cfg = cfg or LabelingConfig()
    feature_cols = get_feature_columns(featured_df)
    if not feature_cols:
        raise ValueError("No feature columns (feat_*) found in DataFrame.")

    if cfg.method == "triple_barrier":
        labeled = create_triple_barrier_target(
            featured_df,
            horizon=cfg.prediction_horizon,
            tp_atr_mult=cfg.tb_tp_atr_mult,
            sl_atr_mult=cfg.tb_sl_atr_mult,
            fallback_pct=cfg.threshold_pct,
        )
    else:
        labeled = create_classification_target(
            featured_df,
            horizon=cfg.prediction_horizon,
            threshold_pct=cfg.threshold_pct,
            use_atr_threshold=(cfg.method == "atr_adaptive" or cfg.use_atr_threshold),
            atr_multiplier=cfg.atr_multiplier,
        )
    clean = (
        labeled.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=feature_cols + ["target"])
        .reset_index(drop=True)
    )

    n = len(clean)
    if n < 100:
        raise ValueError(f"Not enough clean rows after indicator warmup: {n} (need >= 100)")

    train_end = int(n * cfg.train_ratio)
    val_end = train_end + int(n * cfg.val_ratio)

    # Purge/embargo gap of `prediction_horizon` bars between splits so future-looking labels
    # at the end of train/val never overlap the start of val/test (Marcos Lopez de Prado).
    purge = cfg.prediction_horizon if (train_end > cfg.prediction_horizon + 30 and (val_end - train_end) > cfg.prediction_horizon + 15) else 0
    df_train = clean.iloc[: train_end - purge].reset_index(drop=True)
    df_val = clean.iloc[train_end : val_end - purge].reset_index(drop=True)
    df_test = clean.iloc[val_end:].reset_index(drop=True)

    # Prune zero-variance training columns (e.g. 24h-only RSS news over multi-year history)
    # so dead features never enter StandardScaler with scale=1.0 and cause live train-serve skew.
    train_stds = np.std(df_train[feature_cols].to_numpy(dtype=np.float64), axis=0)
    active_cols = [c for c, s in zip(feature_cols, train_stds) if np.isfinite(s) and s > 1e-10]
    if active_cols:
        feature_cols = active_cols

    # CRITICAL: Fit scaler strictly on training data to prevent data leakage!
    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[feature_cols].to_numpy(dtype=np.float32))
    X_val = scaler.transform(df_val[feature_cols].to_numpy(dtype=np.float32))
    X_test = scaler.transform(df_test[feature_cols].to_numpy(dtype=np.float32))

    return DatasetSplits(
        feature_cols=feature_cols,
        scaler=scaler,
        X_train=X_train,
        y_train=df_train["target"].to_numpy(dtype=np.int64),
        df_train=df_train,
        X_val=X_val,
        y_val=df_val["target"].to_numpy(dtype=np.int64),
        df_val=df_val,
        X_test=X_test,
        y_test=df_test["target"].to_numpy(dtype=np.int64),
        df_test=df_test,
    )
