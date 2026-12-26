"""Comprehensive production invariant tests covering regime parity filters, execution guards,
post-trade analytics, intrabar wick protection, sub-cent precision, and CI/config consistency."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.analytics.trade_analytics import position_level_trades, summarize_trades
from alsatbotu.config import RiskConfig, load_settings
from alsatbotu.trading.execution import (
    _binance_symbol,
    candidate_score,
    execution_block_reason,
    intrabar_range_from_klines,
    max_correlation_with,
)
from alsatbotu.trading.paper_bot import PaperTradingEngine
from alsatbotu.trading.regime import regime_block_reason, regime_filters_enabled


def _load_run_bot_module():
    spec = importlib.util.spec_from_file_location("run_bot_mod", ROOT / "scripts" / "run_bot.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Regime Filter Truth-Table Matrix (68 tests)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(
    "price,htf_ema,expected_block",
    [
        (95.0, 100.0, "LONG"),
        (100.0, 100.0, None),
        (105.0, 100.0, "SHORT"),
        (100.0, None, None),
        (100.0, float("nan"), None),
        (100.0, 0.0, None),
    ],
)
def test_regime_htf_trend_filter_matrix(
    side: str,
    price: float,
    htf_ema: float | None,
    expected_block: str | None,
) -> None:
    cfg = RiskConfig(htf_trend_filter=True, max_entry_extension_atr=0.0, btc_shock_pct=0.0, btc_ema200_align=False)
    reason = regime_block_reason(side=side, price=price, cfg=cfg, htf_ema=htf_ema)
    if expected_block == side:
        assert reason == "FILTERED_BY_HTF_TREND"
    else:
        assert reason is None


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ext_atr", [-4.0, -2.51, -2.5, -1.0, 0.0, 1.0, 2.5, 2.51, 4.0])
def test_regime_overextension_atr_boundary_matrix(side: str, ext_atr: float) -> None:
    cfg = RiskConfig(htf_trend_filter=False, max_entry_extension_atr=2.5, btc_shock_pct=0.0, btc_ema200_align=False)
    reason = regime_block_reason(side=side, price=100.0, cfg=cfg, ext_atr=ext_atr)
    if side == "LONG" and ext_atr > 2.5:
        assert reason == "FILTERED_BY_OVEREXTENSION"
    elif side == "SHORT" and ext_atr < -2.5:
        assert reason == "FILTERED_BY_OVEREXTENSION"
    else:
        assert reason is None


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("btc_ret_24h", [-0.08, -0.04, -0.039, 0.0, 0.039, 0.04, 0.08])
def test_regime_btc_shock_lock_matrix(side: str, btc_ret_24h: float) -> None:
    cfg = RiskConfig(htf_trend_filter=False, max_entry_extension_atr=0.0, btc_shock_pct=0.04, btc_ema200_align=False)
    reason = regime_block_reason(side=side, price=100.0, cfg=cfg, btc_ret_24h=btc_ret_24h)
    if side == "LONG" and btc_ret_24h <= -0.04:
        assert reason == "FILTERED_BY_BTC_SHOCK"
    elif side == "SHORT" and btc_ret_24h >= 0.04:
        assert reason == "FILTERED_BY_BTC_SHOCK"
    else:
        assert reason is None


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("btc_above_ema200", [0.0, 1.0, None, float("nan")])
@pytest.mark.parametrize("is_btc", [False, True])
def test_regime_btc_ema200_alignment_matrix(
    side: str,
    btc_above_ema200: float | None,
    is_btc: bool,
) -> None:
    cfg = RiskConfig(htf_trend_filter=False, max_entry_extension_atr=0.0, btc_shock_pct=0.0, btc_ema200_align=True)
    reason = regime_block_reason(
        side=side,
        price=100.0,
        cfg=cfg,
        btc_above_ema200=btc_above_ema200,
        is_btc=is_btc,
    )
    finite_flag = btc_above_ema200 is not None and math.isfinite(btc_above_ema200)
    if is_btc or not finite_flag:
        assert reason is None
    elif side == "LONG" and btc_above_ema200 < 0.5:
        assert reason == "FILTERED_BY_BTC_TREND"
    elif side == "SHORT" and btc_above_ema200 >= 0.5:
        assert reason == "FILTERED_BY_BTC_TREND"
    else:
        assert reason is None


@pytest.mark.parametrize("htf", [False, True])
@pytest.mark.parametrize("ext", [0.0, 2.5])
@pytest.mark.parametrize("shock", [0.0, 0.04])
def test_regime_filters_enabled_flag_matrix(htf: bool, ext: float, shock: float) -> None:
    cfg = RiskConfig(htf_trend_filter=htf, max_entry_extension_atr=ext, btc_shock_pct=shock, btc_ema200_align=False)
    assert regime_filters_enabled(cfg) is bool(htf or ext > 0 or shock > 0)


# ---------------------------------------------------------------------------
# 2. Execution Guards, Scoring, Correlation & Intrabar Matrix (74 tests)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("spread_pct", [None, 0.001, 0.0025, 0.0026, 0.01])
@pytest.mark.parametrize("funding_rate", [None, -0.001, 0.0, 0.001])
def test_execution_block_reason_full_matrix(
    side: str,
    spread_pct: float | None,
    funding_rate: float | None,
) -> None:
    cfg = RiskConfig(max_spread_pct=0.0025, max_abs_funding_rate=0.0008)
    reason = execution_block_reason(side=side, cfg=cfg, spread_pct=spread_pct, funding_rate=funding_rate)
    if spread_pct is not None and spread_pct > 0.0025:
        assert reason == "FILTERED_BY_SPREAD"
    elif funding_rate is not None and side == "LONG" and funding_rate > 0.0008:
        assert reason == "FILTERED_BY_FUNDING"
    elif funding_rate is not None and side == "SHORT" and funding_rate < -0.0008:
        assert reason == "FILTERED_BY_FUNDING"
    else:
        assert reason is None


@pytest.mark.parametrize("side", ["LONG", "SHORT", "FLAT"])
@pytest.mark.parametrize("ext_atr", [None, 0.0, 1.0, 3.0])
def test_candidate_score_behavior_and_extension_penalty(side: str, ext_atr: float | None) -> None:
    probs = (0.20, 0.25, 0.55) if side == "LONG" else (0.55, 0.25, 0.20)
    score = candidate_score(probs, side=side, ext_atr=ext_atr)
    if side == "FLAT":
        assert score == 0.0
    else:
        base = 0.55 * (1.0 + (0.55 - 0.25))
        if ext_atr is not None and ext_atr > 1.0:
            assert score < base
            assert math.isclose(score, base - 0.02 * (ext_atr - 1.0), rel_tol=1e-9)
        else:
            assert math.isclose(score, base, rel_tol=1e-9)


@pytest.mark.parametrize(
    "case_name,cand,others,expected_min,expected_max",
    [
        ("identical", np.linspace(-1, 1, 30), [np.linspace(-1, 1, 30)], 0.999, 1.001),
        ("negated_clamped_zero", np.linspace(-1, 1, 30), [-np.linspace(-1, 1, 30)], -1e-9, 1e-9),
        ("empty_others", np.linspace(-1, 1, 30), [], 0.0, 0.0),
        ("none_candidate", None, [np.linspace(-1, 1, 30)], 0.0, 0.0),
        ("too_short", [0.01, -0.01, 0.02], [[0.01, -0.01, 0.02]], 0.0, 0.0),
        ("zero_variance", np.ones(25), [np.linspace(0, 1, 25)], 0.0, 0.0),
        ("nan_masked", np.r_[np.nan, np.linspace(-1, 1, 25)], [np.r_[0.0, np.linspace(-1, 1, 25)]], 0.999, 1.001),
        ("multi_series_max", np.linspace(-1, 1, 30), [-np.linspace(-1, 1, 30), np.linspace(-1, 1, 30)], 0.999, 1.001),
    ],
)
def test_max_correlation_with_edge_cases(
    case_name: str,
    cand,
    others,
    expected_min: float,
    expected_max: float,
) -> None:
    val = max_correlation_with(cand, others)
    assert expected_min <= val <= expected_max


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("BTC/USDT", "BTCUSDT"),
        ("btc/usdt", "BTCUSDT"),
        ("ETH/USDT:USDT", "ETHUSDT"),
        ("SOLUSDT", "SOLUSDT"),
        ("doge/usdt", "DOGEUSDT"),
        ("1000PEPE/USDT:USDT", "1000PEPEUSDT"),
    ],
)
def test_binance_symbol_normalization(raw: str, expected: str) -> None:
    assert _binance_symbol(raw) == expected


@pytest.mark.parametrize(
    "case_name,klines,entry_ts,checked_ts,exp_hi,exp_lo",
    [
        ("empty", [], "2026-12-18T10:00:00Z", None, None, None),
        (
            "single_valid",
            [[1797588300000, "100", "105.5", "98.2", "102", "10", 1797588599999]],
            "2026-12-18T10:00:00+00:00",
            None,
            105.5,
            98.2,
        ),
        (
            "filtered_before_entry",
            [[1797587700000, "100", "120.0", "80.0", "102", "10", 1797587999999]],
            "2026-12-18T10:00:00Z",
            None,
            None,
            None,
        ),
        (
            "filtered_before_checked_until",
            [[1797588300000, "100", "105.5", "98.2", "102", "10", 1797588599999]],
            "2026-12-18T10:00:00Z",
            "2026-12-18T10:10:00Z",
            None,
            None,
        ),
        (
            "multi_kline_extremes",
            [
                [1797588300000, "100", "105.0", "99.0", "102", "10", 1797588599999],
                [1797588600000, "102", "109.5", "97.5", "104", "10", 1797588899999],
            ],
            "2026-12-18T10:00:00Z",
            None,
            109.5,
            97.5,
        ),
        (
            "malformed_rows_skipped",
            [["bad"], [1797588300000, "100", "104.0", "96.0", "101", "10", 1797588599999]],
            "2026-12-18T10:00:00Z",
            None,
            104.0,
            96.0,
        ),
        (
            "naive_timestamp_treated_as_utc",
            [[1797588300000, "100", "103.0", "99.5", "101", "10", 1797588599999]],
            "2026-12-18T10:00:00",
            None,
            103.0,
            99.5,
        ),
        (
            "none_timestamps_include_all",
            [[1797588300000, "100", "107.0", "95.0", "101", "10", 1797588599999]],
            None,
            None,
            107.0,
            95.0,
        ),
    ],
)
def test_intrabar_range_from_klines_matrix(
    case_name: str,
    klines,
    entry_ts,
    checked_ts,
    exp_hi: float | None,
    exp_lo: float | None,
) -> None:
    hi, lo = intrabar_range_from_klines(klines, entry_ts, checked_ts)
    assert hi == exp_hi
    assert lo == exp_lo


# ---------------------------------------------------------------------------
# 3. Post-Trade Analytics & Partial-TP Merging (10 tests)
# ---------------------------------------------------------------------------

def test_analytics_empty_and_none() -> None:
    assert summarize_trades(None)["overall"]["positions"] == 0
    assert summarize_trades([])["overall"]["positions"] == 0
    assert position_level_trades(pd.DataFrame()).empty


def test_analytics_merges_partial_tp_into_single_round_trip() -> None:
    trades = [
        {
            "symbol": "BNB/USDT",
            "side": "LONG",
            "entry_time": "2026-12-16T18:00:00+00:00",
            "exit_time": "2026-12-17T10:00:00+00:00",
            "net_pnl": 50.0,
            "fees": 2.0,
            "exit_reason": "PARTIAL_TP_50",
        },
        {
            "symbol": "BNB/USDT",
            "side": "LONG",
            "entry_time": "2026-12-16T18:00:00+00:00",
            "exit_time": "2026-12-17T14:00:00+00:00",
            "net_pnl": 30.0,
            "fees": 2.5,
            "exit_reason": "TRAILING_STOP",
        },
    ]
    pos = position_level_trades(trades)
    assert len(pos) == 1
    assert bool(pos.iloc[0]["had_partial_tp"]) is True
    assert math.isclose(float(pos.iloc[0]["net_pnl"]), 80.0)
    assert math.isclose(float(pos.iloc[0]["fees"]), 4.5)
    assert pos.iloc[0]["exit_reason"] == "TRAILING_STOP"


@pytest.mark.parametrize(
    "pnls,expected_wr,expected_pf",
    [
        ([100.0, 50.0], 100.0, 99.0),
        ([-40.0, -60.0], 0.0, 0.0),
        ([100.0, -50.0], 50.0, 2.0),
        ([60.0, 40.0, -25.0, -25.0], 50.0, 2.0),
    ],
)
def test_analytics_win_rate_and_profit_factor(pnls: list[float], expected_wr: float, expected_pf: float) -> None:
    trades = [
        {
            "symbol": f"COIN{i}/USDT",
            "side": "LONG" if i % 2 == 0 else "SHORT",
            "entry_time": f"2026-12-18T0{i}:00:00+00:00",
            "exit_time": f"2026-12-18T1{i}:00:00+00:00",
            "net_pnl": p,
            "fees": 1.5,
            "exit_reason": "TAKE_PROFIT" if p > 0 else "STOP_LOSS",
        }
        for i, p in enumerate(pnls)
    ]
    summary = summarize_trades(trades)
    assert summary["overall"]["positions"] == len(pnls)
    assert summary["overall"]["win_rate_pct"] == expected_wr
    assert summary["overall"]["profit_factor"] == expected_pf


def test_analytics_handles_missing_optional_columns() -> None:
    trades = [
        {
            "side": "SHORT",
            "entry_time": "2026-12-18T08:00:00+00:00",
            "exit_time": "2026-12-18T12:00:00+00:00",
            "net_pnl": 12.5,
            "exit_reason": "TRAILING_STOP",
        }
    ]
    summary = summarize_trades(trades)
    assert "UNKNOWN" in summary["by_symbol"]
    assert summary["overall"]["fees"] == 0.0
    assert summary["overall"]["avg_hold_hours"] == 4.0


def test_analytics_by_side_and_exit_reason_breakdown() -> None:
    trades = [
        {
            "symbol": "BTC/USDT",
            "side": "LONG",
            "entry_time": "2026-12-18T01:00:00+00:00",
            "exit_time": "2026-12-18T05:00:00+00:00",
            "net_pnl": -20.0,
            "fees": 2.0,
            "exit_reason": "STOP_LOSS",
        },
        {
            "symbol": "DOT/USDT",
            "side": "SHORT",
            "entry_time": "2026-12-18T09:00:00+00:00",
            "exit_time": "2026-12-18T13:00:00+00:00",
            "net_pnl": 35.0,
            "fees": 2.0,
            "exit_reason": "TAKE_PROFIT",
        },
    ]
    summary = summarize_trades(trades)
    assert summary["by_side"]["LONG"]["net_pnl"] == -20.0
    assert summary["by_side"]["SHORT"]["net_pnl"] == 35.0
    assert "STOP_LOSS" in summary["by_exit_reason"]
    assert "TAKE_PROFIT" in summary["by_exit_reason"]


def test_analytics_entry_hour_buckets_valid() -> None:
    trades = [
        {
            "symbol": "ETH/USDT",
            "side": "LONG",
            "entry_time": "2026-12-18T14:30:00+00:00",
            "exit_time": "2026-12-18T18:30:00+00:00",
            "net_pnl": 25.0,
            "fees": 1.0,
            "exit_reason": "TAKE_PROFIT",
        }
    ]
    summary = summarize_trades(trades)
    assert "12-16" in summary["by_entry_hour_utc"]


def test_analytics_partial_tp_loss_overall_counts_as_loss() -> None:
    trades = [
        {
            "symbol": "SOL/USDT",
            "side": "LONG",
            "entry_time": "2026-12-18T00:00:00+00:00",
            "exit_time": "2026-12-18T04:00:00+00:00",
            "net_pnl": 10.0,
            "fees": 1.0,
            "exit_reason": "PARTIAL_TP_50",
        },
        {
            "symbol": "SOL/USDT",
            "side": "LONG",
            "entry_time": "2026-12-18T00:00:00+00:00",
            "exit_time": "2026-12-18T08:00:00+00:00",
            "net_pnl": -25.0,
            "fees": 1.0,
            "exit_reason": "STOP_LOSS",
        },
    ]
    summary = summarize_trades(trades)
    assert summary["legs"] == 2
    assert summary["overall"]["positions"] == 1
    assert summary["overall"]["win_rate_pct"] == 0.0
    assert summary["overall"]["net_pnl"] == -15.0


# ---------------------------------------------------------------------------
# 4. PaperTradingEngine Intrabar Wick, Cooldown & Resilience Matrix (15 tests)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("use_intrabar", [True, False])
def test_paper_engine_intrabar_wick_stop_loss(tmp_path: Path, side: str, use_intrabar: bool) -> None:
    cfg = RiskConfig(
        initial_capital=10000.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        use_atr_sl_tp=False,
        confidence_threshold=0.44,
        trend_filter_ema200=False,
        allow_short=True,
        use_intrabar_sl_tp=use_intrabar,
    )
    eng = PaperTradingEngine(tmp_path / f"w_sl_{side}_{use_intrabar}.json", risk_cfg=cfg)
    probs = (0.10, 0.10, 0.80) if side == "LONG" else (0.80, 0.10, 0.10)
    t0 = "2026-12-18T10:00:00+00:00"
    ev_open = eng.step("BTC/USDT", price=100.0, probs=probs, timestamp=t0)
    assert ev_open["action"] == f"OPEN_{side}"

    # Wick breaches 2% SL while current close recovered back to 100.0
    wick_lo = 97.0 if side == "LONG" else 99.5
    wick_hi = 100.5 if side == "LONG" else 103.0
    t1 = "2026-12-18T10:15:00+00:00"
    ev_next = eng.step(
        "BTC/USDT",
        price=100.0,
        probs=(0.33, 0.34, 0.33),
        timestamp=t1,
        intrabar_high=wick_hi,
        intrabar_low=wick_lo,
    )
    if use_intrabar:
        assert ev_next["action"] == f"CLOSE_{side} (STOP_LOSS)"
        assert "BTC/USDT" not in eng.state["positions"]
    else:
        assert ev_next["action"] == "HOLD"
        assert "BTC/USDT" in eng.state["positions"]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("use_intrabar", [True, False])
def test_paper_engine_intrabar_wick_take_profit(tmp_path: Path, side: str, use_intrabar: bool) -> None:
    cfg = RiskConfig(
        initial_capital=10000.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        use_atr_sl_tp=False,
        enable_partial_tp=False,
        confidence_threshold=0.44,
        trend_filter_ema200=False,
        allow_short=True,
        use_intrabar_sl_tp=use_intrabar,
    )
    eng = PaperTradingEngine(tmp_path / f"w_tp_{side}_{use_intrabar}.json", risk_cfg=cfg)
    probs = (0.10, 0.10, 0.80) if side == "LONG" else (0.80, 0.10, 0.10)
    t0 = "2026-12-18T10:00:00+00:00"
    eng.step("ETH/USDT", price=100.0, probs=probs, timestamp=t0)

    wick_hi = 105.0 if side == "LONG" else 100.2
    wick_lo = 99.8 if side == "LONG" else 95.0
    t1 = "2026-12-18T10:15:00+00:00"
    ev_next = eng.step(
        "ETH/USDT",
        price=100.5 if side == "LONG" else 99.5,
        probs=(0.33, 0.34, 0.33),
        timestamp=t1,
        intrabar_high=wick_hi,
        intrabar_low=wick_lo,
    )
    if use_intrabar:
        assert ev_next["action"] == f"CLOSE_{side} (TAKE_PROFIT)"
        assert "ETH/USDT" not in eng.state["positions"]
    else:
        assert "ETH/USDT" in eng.state["positions"]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("hours_later,expect_blocked", [(1.0, True), (2.5, False)])
def test_paper_engine_post_sl_side_cooldown(
    tmp_path: Path,
    side: str,
    hours_later: float,
    expect_blocked: bool,
) -> None:
    cfg = RiskConfig(
        initial_capital=10000.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        use_atr_sl_tp=False,
        confidence_threshold=0.44,
        trend_filter_ema200=False,
        allow_short=True,
        post_sl_side_cooldown_hours=2.0,
    )
    eng = PaperTradingEngine(tmp_path / f"w_cd_{side}_{hours_later}.json", risk_cfg=cfg)
    probs = (0.10, 0.10, 0.80) if side == "LONG" else (0.80, 0.10, 0.10)
    t0 = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    eng.step("SOL/USDT", price=100.0, probs=probs, timestamp=t0.isoformat())
    sl_price = 97.0 if side == "LONG" else 103.0
    t1 = t0 + timedelta(minutes=15)
    ev_sl = eng.step("SOL/USDT", price=sl_price, probs=(0.33, 0.34, 0.33), timestamp=t1.isoformat())
    assert ev_sl["action"] == f"CLOSE_{side} (STOP_LOSS)"

    t2 = t1 + timedelta(hours=hours_later)
    ev_re = eng.step("AVAX/USDT", price=50.0, probs=probs, timestamp=t2.isoformat())
    if expect_blocked:
        assert "COOLDOWN" in ev_re["action"]
        assert "AVAX/USDT" not in eng.state["positions"]
    else:
        assert ev_re["action"] == f"OPEN_{side}"
        assert "AVAX/USDT" in eng.state["positions"]


def test_paper_engine_corrupt_wallet_recovers_from_backup(tmp_path: Path) -> None:
    w_path = tmp_path / "paper_wallet.json"
    eng = PaperTradingEngine(w_path, risk_cfg=RiskConfig(initial_capital=10000.0))
    eng.state["cash"] = 9876.54
    eng._save()
    eng.state["cash"] = 9999.0
    eng._save()  # writes 9876.54 into .json.bak
    w_path.write_text("{corrupt json!!!", encoding="utf-8")

    eng2 = PaperTradingEngine(w_path, risk_cfg=RiskConfig(initial_capital=10000.0))
    assert math.isclose(float(eng2.state["cash"]), 9876.54, rel_tol=1e-6)


def test_paper_engine_corrupt_wallet_without_backup_resets_cleanly(tmp_path: Path) -> None:
    w_path = tmp_path / "paper_wallet.json"
    w_path.write_text("{broken", encoding="utf-8")
    eng = PaperTradingEngine(w_path, risk_cfg=RiskConfig(initial_capital=10000.0))
    assert eng.state["cash"] == 10000.0
    assert eng.state["positions"] == {}


def test_paper_engine_reloads_when_modified_externally(tmp_path: Path) -> None:
    w_path = tmp_path / "paper_wallet.json"
    eng = PaperTradingEngine(w_path, risk_cfg=RiskConfig(initial_capital=10000.0))
    raw = json.loads(w_path.read_text(encoding="utf-8"))
    raw["cash"] = 12345.0
    w_path.write_text(json.dumps(raw), encoding="utf-8")
    eng._last_mtime_ns = 0  # force external mtime mismatch
    eng._sync_if_modified_externally()
    assert eng.state["cash"] == 12345.0


# ---------------------------------------------------------------------------
# 5. Sub-Dollar & Micro-Coin Price Precision Matrix (12 tests)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "price,expected_decimals",
    [
        (0.00001234, 7),
        (0.00095123, 7),
        (0.0099999, 7),
        (0.01, 5),
        (0.04582, 5),
        (0.57871, 5),
        (0.99999, 5),
        (1.0, 4),
        (5.8612, 4),
        (9.9999, 4),
        (10.0, 2),
        (65432.19, 2),
    ],
)
def test_run_bot_price_formatting_precision(price: float, expected_decimals: int) -> None:
    mod = _load_run_bot_module()
    rounded = mod._round_price(price)
    formatted = mod._fmt_price_str(price)
    assert rounded == round(price, expected_decimals)
    assert formatted.startswith("$")
    dec_part = formatted.split(".")[1]
    assert len(dec_part) == expected_decimals


# ---------------------------------------------------------------------------
# 6. Production Config, Model Metadata & CI Workflow Consistency (5 tests)
# ---------------------------------------------------------------------------

def test_ci_workflow_yaml_cron_and_safety_invariants() -> None:
    wf_path = ROOT / ".github" / "workflows" / "paper_bot.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    on_block = wf.get("on", wf.get(True))
    assert "schedule" in on_block and "workflow_dispatch" in on_block
    assert on_block["schedule"][0]["cron"] == "8,23,38,53 * * * *"
    assert wf["concurrency"]["cancel-in-progress"] is False
    steps = wf["jobs"]["run-paper-bot"]["steps"]
    checkout_step = next(s for s in steps if str(s.get("uses", "")).startswith("actions/checkout@"))
    assert checkout_step.get("with", {}).get("ref") == "main"
    run_cmd = next(s["run"] for s in steps if "scripts/run_bot.py" in str(s.get("run", "")))
    assert "--once" in run_cmd
    assert "--interval 900" in run_cmd
    assert "--daily-max-loss" not in run_cmd
    assert "--max-positions" not in run_cmd
    persist_cmd = next(s["run"] for s in steps if "git push" in str(s.get("run", "")))
    assert "git rebase --abort" in persist_cmd
    assert "exit 1" in persist_cmd


def test_settings_and_active_model_metadata_parity() -> None:
    settings = load_settings()
    meta_path = ROOT / "artifacts" / "models" / "BTC_USDT_4h_ensemble_cloud" / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert math.isclose(settings.risk.confidence_threshold, float(meta["calibrated_confidence_threshold"]), rel_tol=1e-9)
    assert settings.risk.trend_filter_ema200 is bool(meta["calibrated_trend_filter_ema200"])


def test_settings_risk_invariants_safe_for_live() -> None:
    settings = load_settings()
    r = settings.risk
    assert r.use_atr_sl_tp is True
    assert r.tp_atr_mult > r.sl_atr_mult > 0
    assert r.risk_per_trade_pct == 0.0075
    assert r.breakeven_trigger_pct == 0.015
    assert r.trailing_distance_pct == 0.015
    assert r.daily_max_loss_pct <= 0.02
    assert r.max_open_positions <= 3
    assert r.max_same_side_positions == 1
    assert r.post_sl_side_cooldown_hours >= 4.0
    assert r.htf_trend_filter is False
    assert r.btc_ema200_align is False
    assert 0.0 < r.btc_shock_pct <= 0.04
    assert r.max_atr_pct > r.min_atr_pct > 0
    assert 0.0 < r.max_wick_ratio <= 0.75
    assert 0.0 < r.max_correlation <= 0.70
    assert r.use_intrabar_sl_tp is True
    assert "BTC/USDT" in r.reference_only_symbols


def test_analyze_universe_uses_regime_columns_constant() -> None:
    src = (ROOT / "scripts" / "analyze_universe.py").read_text(encoding="utf-8")
    assert "REGIME_COLUMNS" in src
    assert 'for col in ("htf_ema", "ext_atr", "btc_ret_24h", "btc_above_ema200")' not in src


def test_run_bot_scan_summary_and_fallback_prefers_directional(tmp_path: Path, monkeypatch) -> None:
    mod = _load_run_bot_module()
    settings = load_settings()
    cfg = RiskConfig(
        initial_capital=10000.0,
        confidence_threshold=0.44,
        trend_filter_ema200=True,
        max_open_positions=3,
        max_same_side_positions=1,
    )
    eng = PaperTradingEngine(wallet_path=tmp_path / "w.json", risk_cfg=cfg)

    fake_evals = {
        "ADA/USDT": {
            "symbol": "ADA/USDT",
            "price": 0.12,
            "probs": (0.20, 0.55, 0.25),  # FLAT with high prob_hold
            "timestamp": "2026-12-23T20:00:00+00:00",
            "candle_time": "2026-12-23 16:00:00+00:00",
            "candle_close": 0.12,
            "atr": 0.002,
            "ema_trend": 0.13,
            "data_source": "binance_rest",
            "external_sources": [],
            "regime": {"htf_ema": 0.13, "ext_atr": -0.5, "atr_pct": 0.0167, "upper_wick_ratio": 0.1, "lower_wick_ratio": 0.1},
            "btc_regime": None,
            "returns": np.zeros(30),
        },
        "NEAR/USDT": {
            "symbol": "NEAR/USDT",
            "price": 2.20,
            "probs": (0.18, 0.42, 0.40),  # FLAT near-miss (higher directional prob than ADA)
            "timestamp": "2026-12-23T20:00:00+00:00",
            "candle_time": "2026-12-23 16:00:00+00:00",
            "candle_close": 2.20,
            "atr": 0.04,
            "ema_trend": 2.30,
            "data_source": "binance_rest",
            "external_sources": [],
            "regime": {"htf_ema": 2.30, "ext_atr": -0.3, "atr_pct": 0.0182, "upper_wick_ratio": 0.1, "lower_wick_ratio": 0.1},
            "btc_regime": None,
            "returns": np.zeros(30),
        },
        "BNB/USDT": {
            "symbol": "BNB/USDT",
            "price": 440.0,
            "probs": (0.20, 0.35, 0.45),  # LONG blocked by EMA200 (price < ema_trend)
            "timestamp": "2026-12-23T20:00:00+00:00",
            "candle_time": "2026-12-23 16:00:00+00:00",
            "candle_close": 440.0,
            "atr": 6.0,
            "ema_trend": 460.0,
            "data_source": "binance_rest",
            "external_sources": [],
            "regime": {"htf_ema": 460.0, "ext_atr": -0.2, "atr_pct": 0.0136, "upper_wick_ratio": 0.1, "lower_wick_ratio": 0.1},
            "btc_regime": None,
            "returns": np.zeros(30),
        },
    }
    monkeypatch.setattr(mod, "_evaluate_symbol", lambda *args, **kwargs: fake_evals[args[4]])

    event, scan_summary = mod.run_multi_symbol_tick(
        model=None,
        scaler=None,
        meta={},
        engine=eng,
        settings=settings,
        symbols=["ADA/USDT", "NEAR/USDT", "BNB/USDT"],
        timeframe="4h",
        use_external=False,
        trend_ema_period=200,
        notifier=None,
    )
    assert event["symbol"] == "BNB/USDT"
    assert event["action"] == "FILTERED_BY_EMA200"
    by_sym = {r["symbol"]: r for r in scan_summary}
    for sym in ("ADA/USDT", "NEAR/USDT", "BNB/USDT"):
        for k in ("prob_sell", "prob_hold", "prob_buy", "atr_pct"):
            assert k in by_sym[sym]
    assert by_sym["BNB/USDT"]["prob_buy"] == 0.45
    assert by_sym["NEAR/USDT"]["prob_buy"] == 0.40


def test_run_bot_excludes_weak_watch_coins() -> None:
    src = (ROOT / "scripts" / "run_bot.py").read_text(encoding="utf-8")
    for weak in ("APT/USDT", "OP/USDT", "ATOM/USDT", "UNI/USDT", "INJ/USDT"):
        assert weak not in src
    assert "BTC/USDT" in src


def test_run_bot_default_interval_is_15_minutes() -> None:
    src = (ROOT / "scripts" / "run_bot.py").read_text(encoding="utf-8")
    assert 'parser.add_argument("--interval", type=int, default=900' in src


def test_gitattributes_preserves_lf_for_lightgbm_models() -> None:
    ga = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.lgb.txt" in ga and "eol=lf" in ga
