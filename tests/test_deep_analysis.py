"""Tests for deep-analysis upgrades: regime filters (backtest/live parity), wick guard, ranking,
execution gates, post-trade analytics, and the universe analyzer helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.analytics import format_trade_analytics_markdown, position_level_trades, summarize_signals, summarize_trades
from alsatbotu.backtest import run_backtest
from alsatbotu.config import RiskConfig, load_settings
from alsatbotu.trading import PaperTradingEngine
from alsatbotu.trading.execution import (
    candidate_score,
    execution_block_reason,
    intrabar_range_from_klines,
    max_correlation_with,
)
from alsatbotu.trading.regime import (
    add_regime_columns,
    compute_btc_regime,
    latest_regime_snapshot,
    regime_block_reason,
    regime_filters_enabled,
)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _df(n: int = 6, price: float = 100.0, **extra) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC"),
            "open": [price] * n,
            "high": [price * 1.001] * n,
            "low": [price * 0.999] * n,
            "close": [price] * n,
            "volume": [1000.0] * n,
        }
    )
    for k, v in extra.items():
        df[k] = v
    return df


LONG_PROBS = np.array([[0.1, 0.2, 0.7]])


# --------------------------------------------------------------------------- regime_block_reason
class TestRegimeBlockReason:
    def test_all_off_never_blocks(self) -> None:
        cfg = RiskConfig()
        assert not regime_filters_enabled(cfg)
        assert regime_block_reason("LONG", 100.0, cfg, htf_ema=200.0, ext_atr=9.0, btc_ret_24h=-0.5, btc_above_ema200=0.0) is None

    @pytest.mark.parametrize(
        "side,price,htf,expected",
        [("LONG", 90.0, 100.0, "FILTERED_BY_HTF_TREND"), ("LONG", 110.0, 100.0, None),
         ("SHORT", 110.0, 100.0, "FILTERED_BY_HTF_TREND"), ("SHORT", 90.0, 100.0, None)],
    )
    def test_htf_trend(self, side: str, price: float, htf: float, expected: str | None) -> None:
        cfg = RiskConfig(htf_trend_filter=True)
        assert regime_block_reason(side, price, cfg, htf_ema=htf) == expected

    @pytest.mark.parametrize(
        "side,ext,expected",
        [("LONG", 3.0, "FILTERED_BY_OVEREXTENSION"), ("LONG", -3.0, None), ("LONG", 2.0, None),
         ("SHORT", -3.0, "FILTERED_BY_OVEREXTENSION"), ("SHORT", 3.0, None)],
    )
    def test_overextension(self, side: str, ext: float, expected: str | None) -> None:
        cfg = RiskConfig(max_entry_extension_atr=2.5)
        assert regime_block_reason(side, 100.0, cfg, ext_atr=ext) == expected

    @pytest.mark.parametrize(
        "side,ret,expected",
        [("LONG", -0.05, "FILTERED_BY_BTC_SHOCK"), ("LONG", -0.03, None),
         ("SHORT", 0.05, "FILTERED_BY_BTC_SHOCK"), ("SHORT", -0.05, None)],
    )
    def test_btc_shock(self, side: str, ret: float, expected: str | None) -> None:
        cfg = RiskConfig(btc_shock_pct=0.04)
        assert regime_block_reason(side, 100.0, cfg, btc_ret_24h=ret) == expected

    def test_btc_align(self) -> None:
        cfg = RiskConfig(btc_ema200_align=True)
        assert regime_block_reason("LONG", 1.0, cfg, btc_above_ema200=0.0) == "FILTERED_BY_BTC_TREND"
        assert regime_block_reason("LONG", 1.0, cfg, btc_above_ema200=1.0) is None
        assert regime_block_reason("SHORT", 1.0, cfg, btc_above_ema200=1.0) == "FILTERED_BY_BTC_TREND"
        assert regime_block_reason("SHORT", 1.0, cfg, btc_above_ema200=1.0, is_btc=True) is None

    def test_missing_inputs_fail_open(self) -> None:
        cfg = RiskConfig(htf_trend_filter=True, max_entry_extension_atr=1.0, btc_shock_pct=0.01, btc_ema200_align=True)
        assert regime_block_reason("LONG", 100.0, cfg) is None
        assert regime_block_reason("LONG", 100.0, cfg, htf_ema=float("nan"), ext_atr=float("nan"),
                                   btc_ret_24h=float("nan"), btc_above_ema200=float("nan")) is None
        assert regime_block_reason("FLAT", 100.0, cfg, htf_ema=1e9) is None


# --------------------------------------------------------------------------- regime columns
def test_add_regime_columns_aligns_btc_without_lookahead() -> None:
    n = 400
    ts = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    alt = pd.DataFrame({"timestamp": ts, "close": np.linspace(10, 20, n), "atr": 0.5, "ema_21": np.linspace(10, 20, n)})
    btc_close = np.full(n, 100.0)
    btc_close[-1] = 50.0  # crash only on the very last BTC candle
    btc = pd.DataFrame({"timestamp": ts, "close": btc_close})
    out = add_regime_columns(alt, "4h", btc_featured_df=btc)
    assert {"htf_ema", "ext_atr", "btc_ret_24h", "btc_above_ema200"} <= set(out.columns)
    assert out["btc_ret_24h"].iloc[-1] == pytest.approx(-0.5)
    assert out["btc_ret_24h"].iloc[-2] == pytest.approx(0.0)  # earlier rows never see the future crash
    assert out["ext_atr"].iloc[-1] == pytest.approx(0.0)


def test_add_regime_columns_without_btc_is_nan_and_snapshot_finite() -> None:
    n = 400
    alt = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC"),
                        "close": np.linspace(10, 20, n), "atr": 0.5})
    out = add_regime_columns(alt, "4h")
    assert out["btc_ret_24h"].isna().all()
    snap = latest_regime_snapshot(alt, "4h")
    assert snap["htf_ema"] is not None and snap["htf_ema"] < 20.0
    btc_reg = compute_btc_regime(alt, "4h")
    assert btc_reg["btc_above_ema200"].iloc[-1] == 1.0


# --------------------------------------------------------------------------- backtest / live parity
@pytest.mark.parametrize(
    "cfg_kwargs,col,val,reason",
    [
        ({"htf_trend_filter": True}, "htf_ema", 200.0, "FILTERED_BY_HTF_TREND"),
        ({"max_entry_extension_atr": 2.0}, "ext_atr", 3.0, "FILTERED_BY_OVEREXTENSION"),
        ({"btc_shock_pct": 0.04}, "btc_ret_24h", -0.06, "FILTERED_BY_BTC_SHOCK"),
        ({"btc_ema200_align": True}, "btc_above_ema200", 0.0, "FILTERED_BY_BTC_TREND"),
    ],
)
def test_regime_filter_parity_backtest_and_live(tmp_path: Path, cfg_kwargs: dict, col: str, val: float, reason: str) -> None:
    cfg = RiskConfig(confidence_threshold=0.5, max_open_positions=3, **cfg_kwargs)
    df = _df(6, **{col: [val] * 6})
    probs = np.repeat(LONG_PROBS, 6, axis=0)

    bt_blocked = run_backtest(df, probs, risk_cfg=cfg)
    assert bt_blocked.metrics["total_trades"] == 0
    assert bt_blocked.metrics[f"blocked_{reason.lower()}"] > 0
    bt_free = run_backtest(df.drop(columns=[col]), probs, risk_cfg=cfg)
    assert bt_free.metrics["total_trades"] >= 1

    eng = PaperTradingEngine(wallet_path=tmp_path / "w.json", risk_cfg=cfg)
    ev = eng.step("ETH/USDT", price=100.0, probs=(0.1, 0.2, 0.7), regime={col: val})
    assert ev["action"] == reason
    assert not eng.state["positions"]
    ev2 = eng.step("SOL/USDT", price=100.0, probs=(0.1, 0.2, 0.7), regime={})
    assert ev2["action"] == "OPEN_LONG"


# --------------------------------------------------------------------------- wick guard
def _open_long(tmp_path: Path, use_ib: bool) -> PaperTradingEngine:
    cfg = RiskConfig(confidence_threshold=0.5, stop_loss_pct=0.02, take_profit_pct=0.04, slippage_rate=0.0,
                     enable_trailing_stop=False, use_intrabar_sl_tp=use_ib, max_holding_hours=0.0)
    eng = PaperTradingEngine(wallet_path=tmp_path / "w.json", risk_cfg=cfg)
    assert eng.step("BTC/USDT", price=100.0, probs=(0.1, 0.2, 0.7))["action"] == "OPEN_LONG"
    return eng


def test_wick_guard_triggers_stop_loss_at_stop_price(tmp_path: Path) -> None:
    eng = _open_long(tmp_path, use_ib=True)
    ev = eng.step("BTC/USDT", price=99.5, probs=(0.2, 0.6, 0.2), intrabar_high=99.9, intrabar_low=97.5)
    assert ev["action"] == "CLOSE_LONG (STOP_LOSS)"
    assert eng.state["trades"][-1]["exit_price"] == pytest.approx(98.0)


def test_wick_guard_off_keeps_legacy_behavior(tmp_path: Path) -> None:
    eng = _open_long(tmp_path, use_ib=False)
    ev = eng.step("BTC/USDT", price=99.5, probs=(0.2, 0.6, 0.2), intrabar_high=99.9, intrabar_low=97.5)
    assert ev["action"] == "HOLD"
    assert "BTC/USDT" in eng.state["positions"]


def test_wick_guard_take_profit_and_gap_through_stop(tmp_path: Path) -> None:
    eng = _open_long(tmp_path, use_ib=True)
    ev = eng.step("BTC/USDT", price=101.0, probs=(0.2, 0.6, 0.2), intrabar_high=104.5, intrabar_low=100.5)
    assert ev["action"] == "CLOSE_LONG (TAKE_PROFIT)"
    assert eng.state["trades"][-1]["exit_price"] == pytest.approx(104.0)

    eng2 = _open_long(tmp_path / "b", use_ib=True)
    eng2.step("BTC/USDT", price=96.0, probs=(0.2, 0.6, 0.2), intrabar_high=99.0, intrabar_low=95.5)
    assert eng2.state["trades"][-1]["exit_price"] == pytest.approx(96.0)  # gap below SL fills at worse live price


def test_intrabar_range_from_klines_filters_pre_entry_and_checked_bars() -> None:
    base = int(pd.Timestamp("2026-01-01T00:00:00Z").timestamp() * 1000)
    step = 5 * 60 * 1000
    kl = [[base + i * step, "0", str(100 + i), str(90 - i), "0", "0", base + (i + 1) * step - 1] for i in range(6)]
    hi, lo = intrabar_range_from_klines(kl, "2026-01-01T00:10:00+00:00", "2026-01-01T00:20:00+00:00")
    assert (hi, lo) == (105.0, 85.0)  # bars 4,5 only
    assert intrabar_range_from_klines([], "2026-01-01T00:00:00+00:00") == (None, None)


# --------------------------------------------------------------------------- ranking & gates
def test_candidate_score_prefers_edge_and_penalizes_extension() -> None:
    strong = candidate_score((0.1, 0.3, 0.6), "LONG")
    weak = candidate_score((0.25, 0.3, 0.45), "LONG")
    assert strong > weak
    assert candidate_score((0.1, 0.3, 0.6), "LONG", ext_atr=4.0) < strong
    assert candidate_score((0.6, 0.3, 0.1), "SHORT") == pytest.approx(strong)
    assert candidate_score((0.3, 0.4, 0.3), "FLAT") == 0.0


def test_max_correlation_with() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=60)
    assert max_correlation_with(a, [a * 2.0]) == pytest.approx(1.0)
    assert max_correlation_with(a, [rng.normal(size=60)]) < 0.5
    assert max_correlation_with(a, []) == 0.0
    assert max_correlation_with(None, [a]) == 0.0


def test_execution_block_reason() -> None:
    cfg = RiskConfig(max_spread_pct=0.002, max_abs_funding_rate=0.0005)
    assert execution_block_reason("LONG", cfg, spread_pct=0.005) == "FILTERED_BY_SPREAD"
    assert execution_block_reason("LONG", cfg, funding_rate=0.001) == "FILTERED_BY_FUNDING"
    assert execution_block_reason("SHORT", cfg, funding_rate=0.001) is None
    assert execution_block_reason("SHORT", cfg, funding_rate=-0.001) == "FILTERED_BY_FUNDING"
    assert execution_block_reason("LONG", cfg) is None
    assert execution_block_reason("LONG", RiskConfig(), spread_pct=0.5, funding_rate=0.5) is None


# --------------------------------------------------------------------------- analytics
TRADES = [
    {"symbol": "BNB/USDT", "side": "LONG", "entry_time": "2026-12-16T18:57:03+00:00", "exit_time": "2026-12-17T19:06:24+00:00",
     "net_pnl": 79.0, "fees": 2.0, "exit_reason": "PARTIAL_TP_50", "confidence": 0.47},
    {"symbol": "BNB/USDT", "side": "LONG", "entry_time": "2026-12-16T18:57:03+00:00", "exit_time": "2026-12-17T23:32:06+00:00",
     "net_pnl": 37.0, "fees": 5.3, "exit_reason": "TRAILING_STOP", "confidence": 0.47},
    {"symbol": "SOL/USDT", "side": "LONG", "entry_time": "2026-12-17T20:17:31+00:00", "exit_time": "2026-12-17T23:32:11+00:00",
     "net_pnl": -63.0, "fees": 4.0, "exit_reason": "STOP_LOSS", "confidence": 0.445},
]


def test_position_level_merges_partial_tp_legs() -> None:
    pos = position_level_trades(TRADES)
    assert len(pos) == 2
    bnb = pos[pos["symbol"] == "BNB/USDT"].iloc[0]
    assert bnb["net_pnl"] == pytest.approx(116.0)
    assert bnb["exit_reason"] == "TRAILING_STOP"
    assert bool(bnb["had_partial_tp"]) is True


def test_summarize_trades_breakdowns() -> None:
    s = summarize_trades(TRADES)
    assert s["legs"] == 3
    assert s["overall"]["positions"] == 2
    assert s["overall"]["win_rate_pct"] == pytest.approx(50.0)
    assert s["overall"]["net_pnl"] == pytest.approx(53.0)
    assert set(s["by_exit_reason"]) == {"TRAILING_STOP", "STOP_LOSS"}
    assert "0.46-0.48" in s["by_confidence"] and "0.44-0.46" in s["by_confidence"]
    md = format_trade_analytics_markdown(s, summarize_signals([]))
    assert "Çıkış Nedenine Göre" in md
    assert summarize_trades([])["overall"]["positions"] == 0
    assert "Henüz" in format_trade_analytics_markdown(summarize_trades([]))


def test_summarize_signals_counts_blocks_and_near_misses() -> None:
    log = [
        {"signal": "LONG", "confidence": 0.45, "action": "MAX_SAME_SIDE_LIMIT"},
        {"signal": "LONG", "confidence": 0.46, "action": "OPEN_LONG"},
        {"signal": "FLAT", "confidence": 0.43, "action": "HOLD"},
        {"signal": "SHORT", "confidence": 0.47, "action": "FILTERED_BY_BTC_SHOCK"},
        {"signal": "LONG", "confidence": 0.5, "action": "HOLD"},
    ]
    s = summarize_signals(log, threshold=0.44)
    assert s["events"] == 5 and s["opened"] == 1 and s["directional_signals"] == 4
    assert s["blocked_by_reason"] == {"MAX_SAME_SIDE_LIMIT": 1, "FILTERED_BY_BTC_SHOCK": 1}
    assert s["near_miss_count"] == 1


def test_backtest_trades_have_confidence_for_calibration() -> None:
    df = _df(8)
    df.loc[3:, ["high"]] = 110.0
    probs = np.repeat(LONG_PROBS, 8, axis=0)
    bt = run_backtest(df, probs, risk_cfg=RiskConfig(confidence_threshold=0.5))
    s = summarize_trades(bt.trades.assign(symbol="X/USDT"))
    assert s["overall"]["positions"] >= 1 and s["by_confidence"]


def test_live_trade_records_store_confidence(tmp_path: Path) -> None:
    eng = _open_long(tmp_path, use_ib=False)
    eng.step("BTC/USDT", price=90.0, probs=(0.2, 0.6, 0.2))
    assert eng.state["trades"][-1]["confidence"] == pytest.approx(0.7)


# --------------------------------------------------------------------------- universe analyzer helpers
def test_universe_helpers_classify_summarize_and_render() -> None:
    mod = _load_script("analyze_universe")
    assert mod._classify_coin({"total_trades": 2, "profit_factor": 5, "total_return_pct": 5}) == "WATCH"
    assert mod._classify_coin({"total_trades": 10, "profit_factor": 1.5, "total_return_pct": 3}) == "KEEP"
    assert mod._classify_coin({"total_trades": 10, "profit_factor": 0.5, "total_return_pct": -5}) == "EXCLUDE"
    base = {"total_return_pct": 1.0, "buy_hold_return_pct": 0.0, "sharpe_ratio": 1.0, "profit_factor": 1.2,
            "win_rate_pct": 50.0, "max_drawdown_pct": -2.0, "total_trades": 10}
    rows = [
        {**base, "symbol": "A/USDT", "in_panel": True, "recommendation": "KEEP",
         "variants": {"baseline": {"return_pct": 1.0, "profit_factor": 1.2, "max_dd_pct": -2.0, "trades": 10}}},
        {**base, "symbol": "B/USDT", "in_panel": False, "recommendation": "WATCH",
         "variants": {"baseline": {"return_pct": -1.0, "profit_factor": 0.8, "max_dd_pct": -3.0, "trades": 6}}},
    ]
    summ = mod.summarize_universe(rows)
    assert summ["in_panel"]["count"] == 1 and summ["out_of_panel"]["count"] == 1
    assert summ["filter_ablation"]["overall"]["baseline"]["total_trades"] == 16
    assert summ["filter_ablation"]["overall"]["baseline"]["positive_coins"] == 1
    md = mod.format_universe_markdown({"generated_at_utc": "t", "model_name": "m", "timeframe": "4h",
                                       "confidence_threshold": 0.44, "results": rows, "summary": summ})
    assert "Ablasyonu" in md and "A/USDT" in md
    assert mod.summarize_universe([]) == {"count": 0}


def test_settings_yaml_risk_fields_load() -> None:
    s = load_settings()
    assert isinstance(s.risk.use_intrabar_sl_tp, bool)
    assert s.risk.htf_ema_days >= 5
