"""Large-scale parameterized stress-test matrix covering market regimes, asset price scales,
risk grids, indicator stability, and execution invariants."""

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

from alsatbotu.backtest import run_backtest
from alsatbotu.config import LabelingConfig, RiskConfig
from alsatbotu.data import generate_synthetic_ohlcv
from alsatbotu.features import add_technical_features, get_feature_columns, prepare_datasets
from alsatbotu.trading import PaperTradingEngine, RiskManager


# ---------------------------------------------------------------------------
# 1. Multi-scale asset stability (from $0.0005 meme coins to $150,000 BTC)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("start_price", [0.0005, 0.05, 0.32, 5.5, 55.0, 425.0, 3500.0, 65000.0, 150000.0])
@pytest.mark.parametrize("timeframe", ["15m", "1h", "4h"])
def test_feature_and_backtest_stability_across_price_scales(start_price: float, timeframe: str) -> None:
    df = generate_synthetic_ohlcv(n_candles=320, timeframe=timeframe, start_price=start_price, seed=101)
    feat = add_technical_features(df, timeframe=timeframe)
    cols = get_feature_columns(feat)
    tail = feat[cols].tail(80).to_numpy(dtype=float)
    assert np.isfinite(tail).all()

    rng = np.random.default_rng(7)
    probs = rng.dirichlet([1.0, 1.2, 1.0], size=len(feat))
    cfg = RiskConfig(
        initial_capital=10000.0,
        commission_rate=0.001,
        slippage_rate=0.0005,
        use_atr_sl_tp=True,
        enable_trailing_stop=True,
        confidence_threshold=0.50,
    )
    bt = run_backtest(feat, probs, risk_cfg=cfg)
    assert bt.metrics["final_equity"] > 0.0
    assert bt.metrics["max_drawdown_pct"] <= 0.0
    assert np.isfinite(bt.metrics["sharpe_ratio"])


# ---------------------------------------------------------------------------
# 2. Full Risk & Execution Parameter Grid Stress Matrix (48 scenarios)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("conf", [0.40, 0.50, 0.60, 0.75])
@pytest.mark.parametrize("use_atr", [False, True])
@pytest.mark.parametrize("trailing", [False, True])
@pytest.mark.parametrize("trend_filter", [False, True])
@pytest.mark.parametrize("allow_short", [False, True])
def test_backtest_full_strategy_configuration_grid(
    conf: float,
    use_atr: bool,
    trailing: bool,
    trend_filter: bool,
    allow_short: bool,
) -> None:
    df = generate_synthetic_ohlcv(n_candles=280, timeframe="4h", seed=202)
    feat = add_technical_features(df, timeframe="4h")
    rng = np.random.default_rng(202)
    probs = rng.dirichlet([1.1, 1.0, 1.1], size=len(feat))

    cfg = RiskConfig(
        initial_capital=10000.0,
        commission_rate=0.001,
        slippage_rate=0.0005,
        confidence_threshold=conf,
        use_atr_sl_tp=use_atr,
        enable_trailing_stop=trailing,
        trend_filter_ema200=trend_filter,
        allow_short=allow_short,
        daily_max_loss_pct=0.05,
    )
    bt = run_backtest(feat, probs, risk_cfg=cfg)
    assert bt.metrics["final_equity"] > 0.0
    assert bt.metrics["max_drawdown_pct"] <= 0.0
    assert bt.metrics["total_commission_paid"] >= 0.0
    if not allow_short and not bt.trades.empty:
        assert (bt.trades["side"] == "LONG").all()
    if not bt.trades.empty:
        assert (bt.trades["fees"] > 0).all()
        assert np.isfinite(bt.trades["net_pnl"].to_numpy()).all()


# ---------------------------------------------------------------------------
# 3. Synthetic Extreme Market Regimes (Crash, Moon, Chop, Gap)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "regime,drift,vol",
    [
        ("extreme_crash", -0.025, 0.03),
        ("extreme_moon", 0.025, 0.03),
        ("dead_flat", 0.0, 0.0002),
        ("wild_chop", 0.0, 0.045),
        ("slow_bleed", -0.003, 0.008),
        ("steady_bull", 0.004, 0.008),
    ],
)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_extreme_market_regimes_never_break_accounting(regime: str, drift: float, vol: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 260
    rets = rng.normal(drift, vol, size=n)
    closes = 1000.0 * np.exp(np.cumsum(rets))
    opens = np.concatenate([[1000.0], closes[:-1]])
    spread = np.abs(rng.normal(0.005, 0.004, size=n))
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    volumes = 500.0 * rng.lognormal(0.0, 0.4, size=n)

    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC"),
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )
    feat = add_technical_features(df, timeframe="4h")
    probs = rng.dirichlet([1.0, 1.0, 1.0], size=n)
    cfg = RiskConfig(
        initial_capital=10000.0,
        commission_rate=0.001,
        slippage_rate=0.001,
        use_atr_sl_tp=True,
        enable_trailing_stop=True,
        daily_max_loss_pct=0.04,
        confidence_threshold=0.50,
    )
    bt = run_backtest(feat, probs, risk_cfg=cfg)
    assert bt.metrics["final_equity"] > 0.0
    assert np.isfinite(bt.metrics["final_equity"])
    assert bt.metrics["max_drawdown_pct"] >= -100.0


# ---------------------------------------------------------------------------
# 4. Multi-step PaperTradingEngine Simulation Invariants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [10, 20, 30, 40, 50])
@pytest.mark.parametrize("allow_short", [False, True])
def test_paper_engine_random_walk_accounting_invariant(tmp_path: Path, seed: int, allow_short: bool) -> None:
    rng = np.random.default_rng(seed)
    df = generate_synthetic_ohlcv(n_candles=60, timeframe="4h", seed=seed)
    feat = add_technical_features(df, timeframe="4h")
    cfg = RiskConfig(
        initial_capital=10000.0,
        commission_rate=0.001,
        slippage_rate=0.0005,
        use_atr_sl_tp=True,
        enable_trailing_stop=True,
        allow_short=allow_short,
        confidence_threshold=0.50,
    )
    eng = PaperTradingEngine(wallet_path=tmp_path / f"w_{seed}_{allow_short}.json", risk_cfg=cfg)
    for idx in range(len(feat)):
        row = feat.iloc[idx]
        p = rng.dirichlet([1.0, 1.0, 1.0])
        atr_val = float(row["atr"]) if pd.notna(row["atr"]) else None
        ev = eng.step("BTC/USDT", price=float(row["close"]), probs=(p[0], p[1], p[2]), atr=atr_val)
        assert ev["equity"] > 0.0
        if not allow_short and eng.state["position"] is not None:
            assert eng.state["position"]["side"] == "LONG"


# ---------------------------------------------------------------------------
# 5. RiskManager Position Sizing & Labeling Edge Matrix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("risk_pct", [0.005, 0.01, 0.015, 0.02, 0.05])
@pytest.mark.parametrize("sl_pct", [0.005, 0.01, 0.02, 0.05, 0.10])
def test_risk_manager_sizing_never_exceeds_spot_cap(risk_pct: float, sl_pct: float) -> None:
    rm = RiskManager(RiskConfig(initial_capital=10000.0, risk_per_trade_pct=risk_pct, stop_loss_pct=sl_pct))
    notional = rm.calculate_position_notional(10000.0)
    assert 0.0 < notional <= 9800.0 + 1e-6


@pytest.mark.parametrize("tp_mult", [1.5, 2.0, 3.0])
@pytest.mark.parametrize("sl_mult", [1.0, 1.5, 2.0])
def test_triple_barrier_parameter_matrix_always_valid(tp_mult: float, sl_mult: float) -> None:
    df = generate_synthetic_ohlcv(n_candles=500, timeframe="4h", seed=77)
    feat = add_technical_features(df, timeframe="4h")
    cfg = LabelingConfig(method="triple_barrier", prediction_horizon=10, tb_tp_atr_mult=tp_mult, tb_sl_atr_mult=sl_mult)
    splits = prepare_datasets(feat, cfg)
    assert len(splits.X_train) > 100
    assert set(np.unique(splits.y_train).tolist()).issubset({0, 1, 2})
