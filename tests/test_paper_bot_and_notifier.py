"""Comprehensive tests for PaperTradingEngine, TelegramNotifier, PID lock, and .env loader."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (SRC, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from alsatbotu.config import RiskConfig
from alsatbotu.trading import PaperTradingEngine, TelegramNotifier


# ---------------------------------------------------------------------------
# 1. PaperTradingEngine exhaustive lifecycle & edge cases
# ---------------------------------------------------------------------------

def test_paper_wallet_initializes_and_persists_across_reloads(tmp_path: Path) -> None:
    wallet = tmp_path / "wallet.json"
    cfg = RiskConfig(initial_capital=15000.0, confidence_threshold=0.50)
    eng1 = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)
    assert wallet.exists()
    eng1.step("BTC/USDT", price=50000.0, probs=(0.1, 0.2, 0.7))

    eng2 = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)
    assert eng2.state["position"] is not None
    assert eng2.state["position"]["symbol"] == "BTC/USDT"
    assert eng2.state["initial_capital"] == 15000.0


def test_paper_wallet_reset_clears_positions_and_history(tmp_path: Path) -> None:
    wallet = tmp_path / "wallet.json"
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=RiskConfig(initial_capital=10000.0, confidence_threshold=0.5))
    eng.step("ETH/USDT", price=2000.0, probs=(0.1, 0.1, 0.8))
    assert eng.state["position"] is not None
    eng.reset()
    assert eng.state["position"] is None
    assert eng.state["cash"] == 10000.0
    assert eng.state["trades"] == []
    assert eng.state["signals_log"] == []


@pytest.mark.parametrize(
    "side,open_probs,exit_price,expected_reason,expect_profit",
    [
        ("LONG", (0.05, 0.15, 0.80), 105.0, "TAKE_PROFIT", True),
        ("LONG", (0.05, 0.15, 0.80), 97.0, "STOP_LOSS", False),
        ("SHORT", (0.80, 0.15, 0.05), 95.0, "TAKE_PROFIT", True),
        ("SHORT", (0.80, 0.15, 0.05), 103.0, "STOP_LOSS", False),
    ],
)
def test_paper_engine_long_and_short_sl_tp_matrix(
    tmp_path: Path, side, open_probs, exit_price, expected_reason, expect_profit
) -> None:
    wallet = tmp_path / f"w_{side}_{expected_reason}.json"
    cfg = RiskConfig(
        initial_capital=10000.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        confidence_threshold=0.60,
        enable_trailing_stop=False,
    )
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)
    ev1 = eng.step("SOL/USDT", price=100.0, probs=open_probs)
    assert ev1["action"] == f"OPEN_{side}"

    ev2 = eng.step("SOL/USDT", price=exit_price, probs=(0.2, 0.6, 0.2))
    assert expected_reason in ev2["action"]
    assert eng.state["position"] is None
    assert len(eng.state["trades"]) == 1
    if expect_profit:
        assert eng.state["cash"] > 10000.0
    else:
        assert eng.state["cash"] < 10000.0


def test_paper_engine_short_trailing_stop_moves_and_closes_in_profit(tmp_path: Path) -> None:
    wallet = tmp_path / "short_trail.json"
    cfg = RiskConfig(
        initial_capital=10000.0,
        stop_loss_pct=0.03,
        take_profit_pct=0.10,
        enable_trailing_stop=True,
        breakeven_trigger_pct=0.015,
        trailing_distance_pct=0.01,
        confidence_threshold=0.60,
    )
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)
    ev1 = eng.step("AVAX/USDT", price=100.0, probs=(0.80, 0.10, 0.10))
    assert ev1["action"] == "OPEN_SHORT"
    orig_sl = eng.state["position"]["stop_loss"]

    # Drop -3% -> trailing stop lowers below entry
    ev2 = eng.step("AVAX/USDT", price=97.0, probs=(0.20, 0.60, 0.20))
    assert ev2["action"] == "TRAIL_STOP_MOVED"
    new_sl = eng.state["position"]["stop_loss"]
    assert new_sl < eng.state["position"]["entry_price"] < orig_sl

    # Rebound above new_sl -> closes via TRAILING_STOP in profit
    ev3 = eng.step("AVAX/USDT", price=new_sl + 0.5, probs=(0.20, 0.60, 0.20))
    assert "TRAILING_STOP" in ev3["action"]
    assert eng.state["cash"] > 10000.0


def test_paper_engine_ema200_filter_blocks_both_directions(tmp_path: Path) -> None:
    wallet = tmp_path / "ema.json"
    cfg = RiskConfig(trend_filter_ema200=True, confidence_threshold=0.50)
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)

    # Price < EMA -> LONG blocked
    ev_long = eng.step("BTC/USDT", price=95.0, probs=(0.1, 0.1, 0.8), ema_200=100.0)
    assert ev_long["action"] == "FILTERED_BY_EMA200"
    assert eng.state["position"] is None

    # Price > EMA -> SHORT blocked
    ev_short = eng.step("BTC/USDT", price=105.0, probs=(0.8, 0.1, 0.1), ema_200=100.0)
    assert ev_short["action"] == "FILTERED_BY_EMA200"
    assert eng.state["position"] is None

    # Price > EMA -> LONG allowed
    ev_ok = eng.step("BTC/USDT", price=105.0, probs=(0.1, 0.1, 0.8), ema_200=100.0)
    assert ev_ok["action"] == "OPEN_LONG"


def test_paper_engine_atr_dynamic_sl_tp_applied(tmp_path: Path) -> None:
    wallet = tmp_path / "atr.json"
    cfg = RiskConfig(use_atr_sl_tp=True, sl_atr_mult=1.5, tp_atr_mult=2.0, confidence_threshold=0.50)
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)
    eng.step("BTC/USDT", price=100.0, probs=(0.1, 0.1, 0.8), atr=2.0)
    pos = eng.state["position"]
    assert pos is not None
    # SL ~ 100 - 3.0 = 97, TP ~ 100 + 4.0 = 104 (with tiny slippage)
    assert 96.5 < pos["stop_loss"] < 97.5
    assert 103.5 < pos["take_profit"] < 104.5


def test_paper_engine_signals_log_capped_at_200(tmp_path: Path) -> None:
    wallet = tmp_path / "cap.json"
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=RiskConfig(confidence_threshold=0.90))
    for i in range(215):
        eng.step("BTC/USDT", price=50000.0 + i, probs=(0.2, 0.6, 0.2))
    assert len(eng.state["signals_log"]) == 200


def test_paper_engine_symbol_isolation_ignores_other_symbol_exit(tmp_path: Path) -> None:
    wallet = tmp_path / "iso.json"
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=RiskConfig(confidence_threshold=0.50))
    eng.step("BTC/USDT", price=50000.0, probs=(0.1, 0.1, 0.8))
    # Tick for ETH at $2000 must NOT falsely trigger BTC's stop loss!
    eng.step("ETH/USDT", price=2000.0, probs=(0.1, 0.8, 0.1))
    assert eng.state["position"] is not None
    assert eng.state["position"]["symbol"] == "BTC/USDT"


# ---------------------------------------------------------------------------
# 2. TelegramNotifier unit tests (zero network, mocked requests.post)
# ---------------------------------------------------------------------------

def test_telegram_notifier_disabled_when_missing_credentials(monkeypatch) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    n = TelegramNotifier()
    assert not n.enabled
    assert n.send("hello") is False


@pytest.mark.parametrize("action", ["HOLD", "FILTERED_BY_EMA200"])
def test_telegram_notifier_suppresses_non_trade_spam(action: str) -> None:
    n = TelegramNotifier(bot_token="fake_tok", chat_id="12345")
    with patch("alsatbotu.trading.notifier.requests.post") as mock_post:
        sent = n.notify_event({"action": action, "symbol": "BTC/USDT", "price": 50000.0, "equity": 10000.0, "confidence": 0.4})
    assert sent is False
    mock_post.assert_not_called()


@pytest.mark.parametrize(
    "action,expected_substr",
    [
        ("OPEN_LONG", "OPEN_LONG"),
        ("OPEN_SHORT", "OPEN_SHORT"),
        ("CLOSE_LONG (TAKE_PROFIT)", "TAKE_PROFIT"),
        ("CLOSE_SHORT (TRAILING_STOP)", "TRAILING_STOP"),
        ("CIRCUIT_BREAKER_HALT", "ZARAR"),
    ],
)
def test_telegram_notifier_sends_formatted_trade_alerts(action: str, expected_substr: str) -> None:
    n = TelegramNotifier(bot_token="fake_tok", chat_id="12345")
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    with patch("alsatbotu.trading.notifier.requests.post", return_value=mock_resp) as mock_post:
        ok = n.notify_event(
            {"action": action, "symbol": "APT/USDT", "price": 0.32, "equity": 10150.0, "confidence": 0.62},
            position={"stop_loss": 0.30, "take_profit": 0.35},
        )
    assert ok is True
    mock_post.assert_called_once()
    payload = mock_post.call_args.kwargs["json"]
    assert expected_substr in payload["text"]
    assert payload["chat_id"] == "12345"


# ---------------------------------------------------------------------------
# 3. Bot helper tests (.env loader & PID lock)
# ---------------------------------------------------------------------------

def test_load_dotenv_parses_comments_and_quotes(tmp_path: Path, monkeypatch) -> None:
    from run_bot import _load_dotenv

    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nTEST_KEY_A="hello_world"\nTEST_KEY_B=12345\n', encoding="utf-8")
    monkeypatch.delenv("TEST_KEY_A", raising=False)
    monkeypatch.delenv("TEST_KEY_B", raising=False)
    _load_dotenv(env_file)

    import os

    assert os.environ["TEST_KEY_A"] == "hello_world"
    assert os.environ["TEST_KEY_B"] == "12345"


def test_pid_lock_writes_current_pid(tmp_path: Path) -> None:
    import os
    from run_bot import _acquire_pid_lock

    lock = tmp_path / "bot.lock"
    _acquire_pid_lock(lock)
    assert lock.exists()
    assert int(lock.read_text(encoding="utf-8").strip()) == os.getpid()


def test_post_sl_side_cooldown_blocks_same_side_reentry_across_symbols(tmp_path: Path) -> None:
    wallet = tmp_path / "sl_cooldown.json"
    cfg = RiskConfig(
        initial_capital=10000.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        confidence_threshold=0.50,
        enable_trailing_stop=False,
        max_open_positions=5,
        max_same_side_positions=2,
        post_sl_side_cooldown_hours=2.0,
    )
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)

    # 1. Open SOL LONG and trigger STOP_LOSS at 10:00 UTC
    ev_open = eng.step("SOL/USDT", price=100.0, probs=(0.1, 0.1, 0.8), timestamp="2026-12-18T09:00:00+00:00")
    assert ev_open["action"] == "OPEN_LONG"
    ev_sl = eng.step("SOL/USDT", price=97.0, probs=(0.2, 0.6, 0.2), timestamp="2026-12-18T10:00:00+00:00")
    assert "STOP_LOSS" in ev_sl["action"]

    # 2. 30 minutes later: another symbol (XRP) trying to open LONG must be blocked by SL_SIDE_COOLDOWN
    ev_blocked = eng.step("XRP/USDT", price=1.0, probs=(0.1, 0.1, 0.8), timestamp="2026-12-18T10:30:00+00:00")
    assert ev_blocked["action"] == "SL_SIDE_COOLDOWN"
    assert "XRP/USDT" not in eng.state["positions"]

    # 3. Opposite direction (SHORT) is NOT blocked by LONG's cooldown
    ev_short = eng.step("DOGE/USDT", price=0.1, probs=(0.8, 0.1, 0.1), timestamp="2026-12-18T10:30:00+00:00")
    assert ev_short["action"] == "OPEN_SHORT"

    # 4. After 2 hours (12:01 UTC): LONG is allowed again
    ev_allowed = eng.step("XRP/USDT", price=1.0, probs=(0.1, 0.1, 0.8), timestamp="2026-12-18T12:01:00+00:00")
    assert ev_allowed["action"] == "OPEN_LONG"
    assert "XRP/USDT" in eng.state["positions"]
