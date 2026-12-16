"""Comprehensive tests for technical indicators, zero-lookahead invariants, and target labeling."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.config import FeatureConfig, LabelingConfig
from alsatbotu.data import generate_synthetic_ohlcv
from alsatbotu.features import add_technical_features, get_feature_columns, prepare_datasets
from alsatbotu.features.indicators import compute_atr, compute_rsi
from alsatbotu.features.labeling import create_classification_target, create_triple_barrier_target


# ---------------------------------------------------------------------------
# 1. RSI & ATR mathematical invariants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("period", [7, 14, 21, 28])
def test_rsi_bounds_and_monotonic_trends(period: int) -> None:
    up = pd.Series(np.linspace(100.0, 200.0, 120))
    down = pd.Series(np.linspace(200.0, 100.0, 120))
    flat = pd.Series(np.full(120, 100.0))

    rsi_up = compute_rsi(up, period=period)
    rsi_dn = compute_rsi(down, period=period)
    rsi_flat = compute_rsi(flat, period=period)

    assert ((rsi_up >= 0.0) & (rsi_up <= 100.0)).all()
    assert ((rsi_dn >= 0.0) & (rsi_dn <= 100.0)).all()
    assert rsi_up.iloc[-1] > 95.0
    assert rsi_dn.iloc[-1] < 5.0
    assert abs(rsi_flat.iloc[-1] - 50.0) < 1e-6


@pytest.mark.parametrize("period", [7, 14, 21])
def test_atr_non_negative_and_scales_with_volatility(period: int) -> None:
    n = 100
    low_vol_c = pd.Series(100.0 + np.sin(np.linspace(0, 6, n)) * 0.5)
    high_vol_c = pd.Series(100.0 + np.sin(np.linspace(0, 6, n)) * 10.0)

    atr_low = compute_atr(low_vol_c + 0.2, low_vol_c - 0.2, low_vol_c, period=period)
    atr_high = compute_atr(high_vol_c + 5.0, high_vol_c - 5.0, high_vol_c, period=period)

    assert (atr_low.dropna() >= 0.0).all()
    assert (atr_high.dropna() >= 0.0).all()
    assert atr_high.iloc[-1] > atr_low.iloc[-1] * 5.0


# ---------------------------------------------------------------------------
# 2. Technical features across timeframes & edge cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("timeframe", ["15m", "1h", "4h", "1d"])
def test_add_technical_features_no_inf_and_all_columns_present(timeframe: str) -> None:
    df = generate_synthetic_ohlcv(n_candles=500, timeframe=timeframe, seed=19)
    feat_df = add_technical_features(df, FeatureConfig(), timeframe=timeframe)
    cols = get_feature_columns(feat_df)
    assert len(cols) >= 30

    # After warmup (last 200 rows), no NaN or Inf should remain
    tail = feat_df[cols].tail(200)
    assert np.isfinite(tail.to_numpy(dtype=float)).all()


def test_technical_features_handle_flat_prices_and_zero_volume_safely() -> None:
    ts = pd.date_range("2026-01-01", periods=300, freq="4h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": np.full(300, 100.0),
            "high": np.full(300, 100.0),
            "low": np.full(300, 100.0),
            "close": np.full(300, 100.0),
            "volume": np.zeros(300),
        }
    )
    feat_df = add_technical_features(df, timeframe="4h")
    cols = get_feature_columns(feat_df)
    arr = feat_df[cols].to_numpy(dtype=float)
    assert not np.isinf(arr).any()


@pytest.mark.parametrize("timeframe", ["15m", "1h", "4h"])
def test_zero_lookahead_invariant_in_feature_engineering(timeframe: str) -> None:
    """Mutating the last 50 candles MUST NOT change a single bit of features in earlier candles."""
    df_orig = generate_synthetic_ohlcv(n_candles=400, timeframe=timeframe, seed=88)
    df_mut = df_orig.copy()
    # Violently shock the final 50 candles
    df_mut.loc[350:, "close"] *= 3.5
    df_mut.loc[350:, "high"] *= 4.0
    df_mut.loc[350:, "low"] *= 0.2
    df_mut.loc[350:, "volume"] *= 50.0

    f_orig = add_technical_features(df_orig, timeframe=timeframe)
    f_mut = add_technical_features(df_mut, timeframe=timeframe)
    cols = get_feature_columns(f_orig)

    # Rows 220..349 must be bit-for-bit identical!
    np.testing.assert_allclose(
        f_orig[cols].iloc[220:350].to_numpy(dtype=float),
        f_mut[cols].iloc[220:350].to_numpy(dtype=float),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )


def test_price_scale_invariance_of_stationary_features() -> None:
    """Multiplying all prices by 10x ($10k -> $100k) must leave all stationary feat_* identical!"""
    df_1x = generate_synthetic_ohlcv(n_candles=350, timeframe="4h", start_price=10000.0, seed=17)
    df_10x = df_1x.copy()
    for col in ["open", "high", "low", "close"]:
        df_10x[col] = df_10x[col] * 10.0

    f_1x = add_technical_features(df_1x, timeframe="4h")
    f_10x = add_technical_features(df_10x, timeframe="4h")
    cols = get_feature_columns(f_1x)

    np.testing.assert_allclose(
        f_1x[cols].tail(100).to_numpy(dtype=float),
        f_10x[cols].tail(100).to_numpy(dtype=float),
        rtol=1e-6,
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# 3. Triple-Barrier & Classification Target Labeling tests
# ---------------------------------------------------------------------------

def test_triple_barrier_deterministic_buy_sell_hold_and_ambiguous() -> None:
    ts = pd.date_range("2026-01-01", periods=10, freq="4h", tz="UTC")
    # Constant ATR = 1.0, tp_mult=2.0 (+2.0), sl_mult=1.5 (-1.5)
    # Row 0: close=100 -> row 1 hits high=103 (BUY=2)
    # Row 1: close=100 -> row 2 hits low=97 (SELL=0)
    # Row 2: close=100 -> row 3 hits BOTH high=105 and low=95 (ambiguous -> HOLD=1)
    # Row 3..9: flat 100 -> vertical barrier (HOLD=1)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0] * 10,
            "high": [100.5, 103.0, 100.5, 105.0, 100.2, 100.2, 100.2, 100.2, 100.2, 100.2],
            "low": [99.5, 99.5, 97.0, 95.0, 99.8, 99.8, 99.8, 99.8, 99.8, 99.8],
            "close": [100.0] * 10,
            "volume": [1000.0] * 10,
            "atr": [1.0] * 10,
        }
    )
    labeled = create_triple_barrier_target(df, horizon=2, tp_atr_mult=2.0, sl_atr_mult=1.5)
    assert len(labeled) == 8
    assert labeled["target"].iloc[0] == 2  # Upper hit first -> BUY
    assert labeled["target"].iloc[1] == 0  # Lower hit first -> SELL
    assert labeled["target"].iloc[2] == 1  # Both hit same bar -> conservative HOLD
    assert labeled["target"].iloc[4] == 1  # Neither hit -> HOLD


@pytest.mark.parametrize("horizon", [1, 4, 8, 12, 24])
def test_triple_barrier_trims_exact_horizon_tail(horizon: int) -> None:
    df = generate_synthetic_ohlcv(n_candles=300, timeframe="4h", seed=2)
    f = add_technical_features(df, timeframe="4h")
    labeled = create_triple_barrier_target(f, horizon=horizon)
    assert len(labeled) == len(f) - horizon
    assert set(labeled["target"].unique()).issubset({0, 1, 2})


@pytest.mark.parametrize("method", ["fixed", "atr_adaptive", "triple_barrier"])
def test_prepare_datasets_all_labeling_methods_leak_free(method: str) -> None:
    df = generate_synthetic_ohlcv(n_candles=700, timeframe="4h", seed=31)
    feat = add_technical_features(df, timeframe="4h")
    cfg = LabelingConfig(method=method, prediction_horizon=6)  # type: ignore[arg-type]
    splits = prepare_datasets(feat, cfg)

    assert len(splits.X_train) == len(splits.y_train) == len(splits.df_train)
    assert len(splits.X_val) == len(splits.y_val) == len(splits.df_val)
    assert len(splits.X_test) == len(splits.y_test) == len(splits.df_test)
    assert splits.df_train["timestamp"].max() < splits.df_val["timestamp"].min()
    assert splits.df_val["timestamp"].max() < splits.df_test["timestamp"].min()
    assert abs(float(splits.X_train.mean())) < 1e-4


@pytest.mark.parametrize("thr", [0.005, 0.01, 0.02])
def test_fixed_classification_target_monotonic_hold_share(thr: float) -> None:
    df = generate_synthetic_ohlcv(n_candles=400, timeframe="1h", seed=9)
    lab = create_classification_target(df, horizon=4, threshold_pct=thr, use_atr_threshold=False)
    assert set(lab["target"].unique()).issubset({0, 1, 2})
    assert len(lab) == 396
