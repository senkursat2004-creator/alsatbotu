"""Exhaustive tests for RiskManager, Backtest Engine (SL/TP/Trailing/Circuit Breaker/Costs), and Walk-Forward."""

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

from alsatbotu.backtest import run_backtest, run_walk_forward_validation
from alsatbotu.config import RiskConfig, load_settings
from alsatbotu.data import generate_synthetic_ohlcv
from alsatbotu.features import add_technical_features
from alsatbotu.trading import PaperTradingEngine, RiskManager
from alsatbotu.trading.regime import regime_block_reason


def _make_df(opens, highs, lows, closes, atr=None, ema200=None, freq="4h") -> pd.DataFrame:
    n = len(closes)
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n, freq=freq, tz="UTC"),
            "open": [float(x) for x in opens],
            "high": [float(x) for x in highs],
            "low": [float(x) for x in lows],
            "close": [float(x) for x in closes],
            "volume": [1000.0] * n,
        }
    )
    if atr is not None:
        df["atr"] = [float(x) for x in atr]
    if ema200 is not None:
        df["ema_200"] = [float(x) for x in ema200]
    return df


# ---------------------------------------------------------------------------
# 1. RiskManager signal gating, sizing, SL/TP, slippage, commission
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "probs,threshold,allow_short,expected_side",
    [
        ((0.10, 0.20, 0.70), 0.60, True, "LONG"),
        ((0.70, 0.20, 0.10), 0.60, True, "SHORT"),
        ((0.70, 0.20, 0.10), 0.60, False, "FLAT"),
        ((0.35, 0.30, 0.35), 0.40, True, "FLAT"),
        ((0.50, 0.00, 0.50), 0.50, True, "LONG"),  # tie goes to LONG
        ((0.46, 0.20, 0.34), 0.46, True, "SHORT"),
        ((0.34, 0.20, 0.46), 0.46, True, "LONG"),
        ((0.10, 0.80, 0.10), 0.40, True, "FLAT"),
        ((0.41, 0.18, 0.41), 0.40, False, "LONG"),
        ((0.90, 0.05, 0.05), 0.95, True, "FLAT"),
    ],
)
def test_risk_manager_signal_evaluation_matrix(probs, threshold, allow_short, expected_side) -> None:
    rm = RiskManager(RiskConfig(confidence_threshold=threshold, allow_short=allow_short))
    sig = rm.evaluate_signal(probs)
    assert sig.side == expected_side


@pytest.mark.parametrize("equity", [0.0, -500.0])
def test_risk_manager_zero_or_negative_equity_gives_zero_notional(equity: float) -> None:
    rm = RiskManager()
    assert rm.calculate_position_notional(equity) == 0.0


@pytest.mark.parametrize(
    "equity,risk_pct,sl_pct,expected_notional",
    [
        (10000.0, 0.01, 0.02, 5000.0),
        (10000.0, 0.015, 0.03, 5000.0),
        (10000.0, 0.05, 0.01, 9800.0),  # capped at 98% of equity (1x spot cap)
        (25000.0, 0.02, 0.04, 12500.0),
    ],
)
def test_risk_manager_position_sizing_exact_and_capped(equity, risk_pct, sl_pct, expected_notional) -> None:
    rm = RiskManager(RiskConfig(risk_per_trade_pct=risk_pct, stop_loss_pct=sl_pct))
    np.testing.assert_allclose(rm.calculate_position_notional(equity), expected_notional, rtol=1e-6)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("is_entry", [True, False])
def test_slippage_is_always_adverse(side: str, is_entry: bool) -> None:
    rm = RiskManager(RiskConfig(slippage_rate=0.002))
    base = 100.0
    fill = rm.apply_slippage(base, side, is_entry=is_entry)
    if (side == "LONG" and is_entry) or (side == "SHORT" and not is_entry):
        assert fill > base
    else:
        assert fill < base


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_stop_and_target_direction(side: str) -> None:
    rm = RiskManager(RiskConfig(stop_loss_pct=0.02, take_profit_pct=0.05))
    sl, tp = rm.stop_and_target(100.0, side)
    if side == "LONG":
        assert sl == pytest.approx(98.0) and tp == pytest.approx(105.0)
    else:
        assert sl == pytest.approx(102.0) and tp == pytest.approx(95.0)


# ---------------------------------------------------------------------------
# 2. Deterministic Backtest Execution Scenarios (LONG/SHORT/SL/TP/Trailing/CB)
# ---------------------------------------------------------------------------

def test_backtest_long_take_profit_exact() -> None:
    df = _make_df(
        opens=[100, 100, 101, 106],
        highs=[101, 102, 106, 107],
        lows=[99, 99.5, 100.5, 105],
        closes=[100, 101, 105, 106],
    )
    probs = np.array([[0.05, 0.10, 0.85], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1]])
    cfg = RiskConfig(commission_rate=0.001, slippage_rate=0.0, stop_loss_pct=0.02, take_profit_pct=0.04, enable_trailing_stop=False)
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert len(bt.trades) == 1
    assert bt.trades.iloc[0]["side"] == "LONG"
    assert bt.trades.iloc[0]["exit_reason"] == "TAKE_PROFIT"
    assert bt.metrics["final_equity"] > 10000.0


def test_backtest_short_take_profit_exact() -> None:
    df = _make_df(
        opens=[100, 100, 99, 94],
        highs=[101, 100.5, 99.5, 95],
        lows=[99, 98.5, 94, 93],
        closes=[100, 99, 95, 94],
    )
    probs = np.array([[0.85, 0.10, 0.05], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1]])
    cfg = RiskConfig(commission_rate=0.001, slippage_rate=0.0, stop_loss_pct=0.02, take_profit_pct=0.04, enable_trailing_stop=False)
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert len(bt.trades) == 1
    assert bt.trades.iloc[0]["side"] == "SHORT"
    assert bt.trades.iloc[0]["exit_reason"] == "TAKE_PROFIT"
    assert bt.metrics["final_equity"] > 10000.0


def test_backtest_short_stop_loss_exact() -> None:
    df = _make_df(
        opens=[100, 100, 101, 105],
        highs=[101, 101, 104, 106],
        lows=[99, 99.5, 100, 104],
        closes=[100, 101, 103, 105],
    )
    probs = np.array([[0.85, 0.10, 0.05], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1]])
    cfg = RiskConfig(commission_rate=0.001, slippage_rate=0.0, stop_loss_pct=0.02, take_profit_pct=0.04, enable_trailing_stop=False)
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert len(bt.trades) == 1
    assert bt.trades.iloc[0]["exit_reason"] == "STOP_LOSS"
    assert bt.metrics["final_equity"] < 10000.0


def test_backtest_ambiguous_bar_checks_stop_loss_before_take_profit() -> None:
    """When BOTH SL and TP are hit in the same candle, backtester MUST conservatively fill STOP_LOSS."""
    df = _make_df(
        opens=[100, 100, 100],
        highs=[101, 110, 101],  # candle 1 hits BOTH +10% TP and -10% SL!
        lows=[99, 90, 99],
        closes=[100, 100, 100],
    )
    probs = np.array([[0.05, 0.10, 0.85], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1]])
    cfg = RiskConfig(stop_loss_pct=0.02, take_profit_pct=0.04, enable_trailing_stop=False)
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert bt.trades.iloc[0]["exit_reason"] == "STOP_LOSS"


def test_backtest_long_trailing_stop_locks_profit() -> None:
    df = _make_df(
        opens=[100, 100, 102, 104, 101],
        highs=[100.5, 103.5, 105.0, 104.5, 101.5],  # peaks at 105 (+5%), trail SL moves to 105*(1-0.015)=103.425
        lows=[99.5, 99.8, 101.5, 102.0, 100.5],     # candle 3 drops to 102 -> triggers TRAILING_STOP in profit!
        closes=[100, 102, 104, 102.5, 101],
    )
    probs = np.array([[0.05, 0.10, 0.85]] + [[0.1, 0.8, 0.1]] * 4)
    cfg = RiskConfig(
        commission_rate=0.001,
        slippage_rate=0.0,
        stop_loss_pct=0.03,
        take_profit_pct=0.10,
        enable_trailing_stop=True,
        breakeven_trigger_pct=0.015,
        trailing_distance_pct=0.015,
    )
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert len(bt.trades) == 1
    assert bt.trades.iloc[0]["exit_reason"] == "TRAILING_STOP"
    assert bt.trades.iloc[0]["net_pnl"] > 0.0


def test_backtest_short_trailing_stop_locks_profit() -> None:
    df = _make_df(
        opens=[100, 100, 98, 95, 98],
        highs=[100.5, 100.2, 98.5, 97.5, 99.0],     # candle 3 rises to 97.5 -> triggers SHORT TRAILING_STOP!
        lows=[99.5, 96.5, 95.0, 95.0, 97.5],        # troughs at 95 (-5%), trail SL moves to 95*(1+0.015)=96.425
        closes=[100, 98, 95.5, 97.0, 98.5],
    )
    probs = np.array([[0.85, 0.10, 0.05]] + [[0.1, 0.8, 0.1]] * 4)
    cfg = RiskConfig(
        commission_rate=0.001,
        slippage_rate=0.0,
        stop_loss_pct=0.03,
        take_profit_pct=0.10,
        enable_trailing_stop=True,
        breakeven_trigger_pct=0.015,
        trailing_distance_pct=0.015,
    )
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert len(bt.trades) == 1
    assert bt.trades.iloc[0]["side"] == "SHORT"
    assert bt.trades.iloc[0]["exit_reason"] == "TRAILING_STOP"
    assert bt.trades.iloc[0]["net_pnl"] > 0.0


def test_backtest_opposite_signal_closes_position() -> None:
    df = _make_df(
        opens=[100, 100, 101, 101],
        highs=[100.5, 101.2, 101.5, 101.5],
        lows=[99.5, 99.5, 100.5, 100.5],
        closes=[100, 101, 101, 101],
    )
    probs = np.array(
        [
            [0.05, 0.10, 0.85],  # enter LONG on candle 1
            [0.10, 0.80, 0.10],
            [0.85, 0.10, 0.05],  # opposite SHORT signal closes LONG on candle 2
            [0.10, 0.80, 0.10],
        ]
    )
    cfg = RiskConfig(stop_loss_pct=0.05, take_profit_pct=0.10, enable_trailing_stop=False)
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert any(bt.trades["exit_reason"] == "OPPOSITE_SIGNAL")


def test_backtest_ema200_trend_filter_blocks_counter_trend_entries() -> None:
    # Price (100) is strictly BELOW ema_200 (120) -> LONG signals MUST be blocked!
    df = _make_df(
        opens=[100] * 5,
        highs=[101] * 5,
        lows=[99] * 5,
        closes=[100] * 5,
        ema200=[120] * 5,
    )
    probs = np.array([[0.05, 0.10, 0.85]] * 5)
    cfg = RiskConfig(trend_filter_ema200=True, confidence_threshold=0.50)
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert bt.metrics["total_trades"] == 0.0


def test_backtest_atr_dynamic_sl_tp_scales_with_atr() -> None:
    # High ATR=4.0 on entry=100 with sl_atr_mult=1.5 -> SL distance = 6% (94.0), so a -3% dip does NOT stop out!
    df = _make_df(
        opens=[100, 100, 98, 109],
        highs=[101, 101, 100, 110],
        lows=[99, 97, 97, 108],
        closes=[100, 98, 99, 109],
        atr=[4.0, 4.0, 4.0, 4.0],
    )
    probs = np.array([[0.05, 0.10, 0.85], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1]])
    cfg = RiskConfig(use_atr_sl_tp=True, sl_atr_mult=1.5, tp_atr_mult=2.0, enable_trailing_stop=False)
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert len(bt.trades) == 1
    assert bt.trades.iloc[0]["exit_reason"] == "TAKE_PROFIT"


def test_backtest_zero_trades_when_all_hold() -> None:
    df = generate_synthetic_ohlcv(n_candles=200, timeframe="4h", seed=6)
    probs = np.tile([0.1, 0.8, 0.1], (len(df), 1))
    bt = run_backtest(df, probs, risk_cfg=RiskConfig(confidence_threshold=0.60))
    assert bt.metrics["total_trades"] == 0.0
    assert bt.metrics["final_equity"] == pytest.approx(10000.0)
    assert bt.metrics["total_commission_paid"] == 0.0


def test_backtest_length_mismatch_raises() -> None:
    df = generate_synthetic_ohlcv(n_candles=50, timeframe="4h", seed=6)
    probs = np.tile([0.1, 0.8, 0.1], (49, 1))
    with pytest.raises(ValueError):
        run_backtest(df, probs)


@pytest.mark.parametrize("comm_a,comm_b", [(0.0, 0.001), (0.001, 0.0025), (0.0025, 0.005)])
def test_backtest_commission_monotonicity(comm_a: float, comm_b: float) -> None:
    df = generate_synthetic_ohlcv(n_candles=250, timeframe="4h", seed=44)
    rng = np.random.default_rng(44)
    probs = rng.dirichlet([1.0, 1.0, 1.0], size=len(df))
    bt_a = run_backtest(df, probs, risk_cfg=RiskConfig(commission_rate=comm_a, slippage_rate=0.0, confidence_threshold=0.50))
    bt_b = run_backtest(df, probs, risk_cfg=RiskConfig(commission_rate=comm_b, slippage_rate=0.0, confidence_threshold=0.50))
    if bt_a.metrics["total_trades"] > 0:
        assert bt_b.metrics["final_equity"] < bt_a.metrics["final_equity"]


@pytest.mark.parametrize("slip_a,slip_b", [(0.0, 0.001), (0.001, 0.003)])
def test_backtest_slippage_monotonicity(slip_a: float, slip_b: float) -> None:
    df = generate_synthetic_ohlcv(n_candles=250, timeframe="4h", seed=45)
    rng = np.random.default_rng(45)
    probs = rng.dirichlet([1.0, 1.0, 1.0], size=len(df))
    bt_a = run_backtest(df, probs, risk_cfg=RiskConfig(commission_rate=0.0, slippage_rate=slip_a, confidence_threshold=0.50))
    bt_b = run_backtest(df, probs, risk_cfg=RiskConfig(commission_rate=0.0, slippage_rate=slip_b, confidence_threshold=0.50))
    if bt_a.metrics["total_trades"] > 0:
        assert bt_b.metrics["final_equity"] < bt_a.metrics["final_equity"]


def test_backtest_daily_circuit_breaker_halts_same_day_and_resets_next_day() -> None:
    # 12 hourly candles on Day 1 (losing trades trip 3% CB), then Day 2 resets CB
    ts = list(pd.date_range("2026-01-01 00:00", periods=8, freq="1h", tz="UTC")) + list(
        pd.date_range("2026-01-02 00:00", periods=4, freq="1h", tz="UTC")
    )
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100, 100, 95, 95, 90, 90, 88, 88, 88, 88, 92, 95],
            "high": [100.5, 100.5, 95.5, 95.5, 90.5, 90.5, 88.5, 88.5, 88.5, 93, 96, 97],
            "low": [99.5, 94.0, 94.5, 89.0, 89.5, 87.0, 87.5, 87.5, 87.5, 87.5, 91.5, 94.5],
            "close": [100, 95, 95, 90, 90, 88, 88, 88, 88, 92, 95, 96],
            "volume": [1000.0] * 12,
        }
    )
    probs = np.tile([0.05, 0.10, 0.85], (12, 1))
    cfg = RiskConfig(
        initial_capital=10000.0,
        risk_per_trade_pct=0.04,
        stop_loss_pct=0.02,
        take_profit_pct=0.05,
        daily_max_loss_pct=0.015,
        enable_trailing_stop=False,
    )
    bt = run_backtest(df, probs, risk_cfg=cfg)
    # Day 1 should stop after first SL (~4% loss > 3% daily max loss), Day 2 should resume and take profit
    day1_trades = [t for t in bt.trades.to_dict("records") if str(t["entry_time"]).startswith("2026-01-01")]
    day2_trades = [t for t in bt.trades.to_dict("records") if str(t["entry_time"]).startswith("2026-01-02")]
    assert len(day1_trades) == 1
    assert len(day2_trades) >= 1


@pytest.mark.parametrize("n_splits", [3, 4, 5])
def test_walk_forward_multiple_split_counts(n_splits: int) -> None:
    settings = load_settings()
    settings.data.timeframe = "4h"
    settings.model.lightgbm.n_estimators = 25
    df = generate_synthetic_ohlcv(n_candles=800, timeframe="4h", seed=61)
    feat = add_technical_features(df, settings.features, timeframe="4h")
    wf = run_walk_forward_validation(feat, settings, model_type="lightgbm", n_splits=n_splits)
    assert len(wf.folds) == n_splits
    assert wf.summary["worst_drawdown_pct"] <= 0.0


def test_regime_volatility_and_wick_trap_filters() -> None:
    cfg = RiskConfig(max_atr_pct=0.045, min_atr_pct=0.004, max_wick_ratio=0.65)
    # High volatility blocks both sides
    assert regime_block_reason("LONG", 100.0, cfg, atr_pct=0.05) == "FILTERED_BY_HIGH_VOLATILITY"
    assert regime_block_reason("SHORT", 100.0, cfg, atr_pct=0.05) == "FILTERED_BY_HIGH_VOLATILITY"
    # Low volatility (dead chop) blocks both sides
    assert regime_block_reason("LONG", 100.0, cfg, atr_pct=0.002) == "FILTERED_BY_LOW_VOLATILITY"
    assert regime_block_reason("SHORT", 100.0, cfg, atr_pct=0.002) == "FILTERED_BY_LOW_VOLATILITY"
    # Normal volatility allowed
    assert regime_block_reason("LONG", 100.0, cfg, atr_pct=0.02) is None
    # Opposing rejection wick blocks entry; favorable wick does not
    assert regime_block_reason("LONG", 100.0, cfg, atr_pct=0.02, upper_wick_ratio=0.75, lower_wick_ratio=0.1) == "FILTERED_BY_WICK_TRAP"
    assert regime_block_reason("LONG", 100.0, cfg, atr_pct=0.02, upper_wick_ratio=0.1, lower_wick_ratio=0.80) is None
    assert regime_block_reason("SHORT", 100.0, cfg, atr_pct=0.02, upper_wick_ratio=0.1, lower_wick_ratio=0.75) == "FILTERED_BY_WICK_TRAP"
    assert regime_block_reason("SHORT", 100.0, cfg, atr_pct=0.02, upper_wick_ratio=0.80, lower_wick_ratio=0.1) is None
    # Fail-open on missing / NaN inputs
    assert regime_block_reason("LONG", 100.0, cfg, atr_pct=None, upper_wick_ratio=float("nan")) is None
    assert regime_block_reason("SHORT", 100.0, cfg, atr_pct=float("nan"), lower_wick_ratio=None) is None


@pytest.mark.parametrize(
    "side,atr_val,high,low,expected_action",
    [
        ("LONG", 6.0, 101.0, 99.0, "FILTERED_BY_HIGH_VOLATILITY"),   # atr_pct = 0.06 > 0.045
        ("LONG", 0.2, 101.0, 99.0, "FILTERED_BY_LOW_VOLATILITY"),    # atr_pct = 0.002 < 0.004
        ("LONG", 2.0, 108.0, 99.0, "FILTERED_BY_WICK_TRAP"),         # upper wick = 8/9 = 0.89 > 0.65
        ("SHORT", 2.0, 101.0, 92.0, "FILTERED_BY_WICK_TRAP"),        # lower wick = 8/9 = 0.89 > 0.65
    ],
)
def test_backtest_and_live_engine_parity_for_new_regime_guards(
    tmp_path: Path,
    side: str,
    atr_val: float,
    high: float,
    low: float,
    expected_action: str,
) -> None:
    cfg = RiskConfig(
        initial_capital=10000.0,
        confidence_threshold=0.44,
        trend_filter_ema200=False,
        max_atr_pct=0.045,
        min_atr_pct=0.004,
        max_wick_ratio=0.65,
    )
    df = _make_df(
        opens=[100.0, 100.0, 100.0],
        highs=[high, 101.0, 101.0],
        lows=[low, 99.0, 99.0],
        closes=[100.0, 100.0, 100.0],
        atr=[atr_val, atr_val, atr_val],
    )
    probs = np.array([[0.10, 0.10, 0.80], [0.10, 0.80, 0.10], [0.10, 0.80, 0.10]])
    if side == "SHORT":
        probs[0] = [0.80, 0.10, 0.10]

    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert bt.metrics["total_trades"] == 0.0

    candle_rng = high - low
    regime = {
        "atr_pct": atr_val / 100.0,
        "upper_wick_ratio": max(0.0, min(1.0, (high - 100.0) / candle_rng)),
        "lower_wick_ratio": max(0.0, min(1.0, (100.0 - low) / candle_rng)),
    }
    eng = PaperTradingEngine(wallet_path=tmp_path / f"w_{side}_{atr_val}_{high}_{low}.json", risk_cfg=cfg)
    ev = eng.step("ETH/USDT", price=100.0, probs=tuple(probs[0]), regime=regime)
    assert ev["action"] == expected_action
    assert not eng.state["positions"]


def test_paper_engine_reference_only_symbol_blocks_new_entry_but_manages_open_position(tmp_path: Path) -> None:
    cfg = RiskConfig(
        initial_capital=10000.0,
        confidence_threshold=0.44,
        trend_filter_ema200=False,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        use_atr_sl_tp=False,
        reference_only_symbols=["BTC/USDT"],
        max_open_positions=3,
    )
    eng = PaperTradingEngine(wallet_path=tmp_path / "w_ref.json", risk_cfg=cfg)

    # 1. Strong signal on reference-only BTC/USDT must NOT open a position
    ev_btc = eng.step("BTC/USDT", price=50000.0, probs=(0.80, 0.10, 0.10))
    assert ev_btc["action"] == "REFERENCE_SYMBOL_ONLY"
    assert "BTC/USDT" not in eng.state["positions"]

    # Non-reference coin opens normally
    ev_eth = eng.step("ETH/USDT", price=1600.0, probs=(0.10, 0.10, 0.80))
    assert ev_eth["action"] == "OPEN_LONG"
    assert "ETH/USDT" in eng.state["positions"]

    # 2. Existing open BTC/USDT position is still managed to SL/TP exit, then refuses re-entry
    eng.state["positions"]["BTC/USDT"] = {
        "symbol": "BTC/USDT",
        "side": "SHORT",
        "entry_time": "2026-12-26T12:00:00+00:00",
        "entry_price": 50000.0,
        "last_price": 50000.0,
        "qty": 0.04,
        "notional": 2000.0,
        "stop_loss": 51000.0,
        "take_profit": 48000.0,
        "trailing_active": False,
        "peak_price": 50000.0,
        "entry_fee": 2.0,
        "confidence": 0.46,
    }
    eng._save()
    ev_close = eng.step("BTC/USDT", price=51500.0, probs=(0.80, 0.10, 0.10))
    assert ev_close["action"] == "CLOSE_SHORT (STOP_LOSS)"
    assert "BTC/USDT" not in eng.state["positions"]

    ev_reenter = eng.step("BTC/USDT", price=51500.0, probs=(0.80, 0.10, 0.10))
    assert ev_reenter["action"] == "REFERENCE_SYMBOL_ONLY"
    assert "BTC/USDT" not in eng.state["positions"]
