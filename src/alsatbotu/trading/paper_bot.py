"""Local virtual wallet paper trading engine + optional Binance Testnet order router."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alsatbotu.config import RiskConfig
from alsatbotu.trading.risk import RiskManager

logger = logging.getLogger(__name__)


class PaperTradingEngine:
    """Persistent virtual wallet engine for live paper trading with realistic costs."""

    def __init__(
        self,
        wallet_path: Path,
        risk_cfg: RiskConfig | None = None,
        use_binance_testnet: bool = False,
    ) -> None:
        self.wallet_path = wallet_path
        self.rm = RiskManager(risk_cfg)
        self.use_binance_testnet = use_binance_testnet
        self._last_mtime_ns: int = 0
        self.state = self._load_or_init()

    def _default_state(self) -> dict[str, Any]:
        return {
            "initial_capital": self.rm.cfg.initial_capital,
            "cash": self.rm.cfg.initial_capital,
            "day_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "day_start_equity": self.rm.cfg.initial_capital,
            "circuit_breaker_tripped": False,
            "last_closed_candle": {},
            "position": None,
            "trades": [],
            "signals_log": [],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def _load_or_init(self) -> dict[str, Any]:
        if self.wallet_path.exists():
            try:
                data = json.loads(self.wallet_path.read_text(encoding="utf-8"))
                self._last_mtime_ns = self.wallet_path.stat().st_mtime_ns
                data.setdefault("last_closed_candle", {})
                return data
            except (json.JSONDecodeError, OSError) as exc:
                logger.error("Corrupted wallet file %s (%s); attempting backup recovery.", self.wallet_path, exc)
                corrupt_copy = self.wallet_path.with_suffix(".corrupt.json")
                try:
                    corrupt_copy.write_bytes(self.wallet_path.read_bytes())
                except Exception:
                    pass
                bak_path = self.wallet_path.with_suffix(".json.bak")
                if bak_path.exists():
                    try:
                        data = json.loads(bak_path.read_text(encoding="utf-8"))
                        data.setdefault("last_closed_candle", {})
                        self._save(data)
                        return data
                    except Exception:
                        pass
        state = self._default_state()
        self._save(state)
        return state

    def _sync_if_modified_externally(self) -> None:
        """Reload wallet state if another process (e.g. Streamlit Reset) updated wallet_path."""
        if not self.wallet_path.exists():
            return
        try:
            cur_mtime = self.wallet_path.stat().st_mtime_ns
            if cur_mtime != self._last_mtime_ns:
                self.state = self._load_or_init()
        except OSError:
            pass

    def _save(self, state: dict[str, Any] | None = None) -> None:
        data = state if state is not None else self.state
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.wallet_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, default=str)
        # Atomic write via temp file + os.replace() prevents half-written JSON on crash/kill
        tmp_path = self.wallet_path.with_suffix(f".tmp.{os.getpid()}")
        tmp_path.write_text(payload, encoding="utf-8")
        if self.wallet_path.exists():
            try:
                self.wallet_path.with_suffix(".json.bak").write_bytes(self.wallet_path.read_bytes())
            except Exception:
                pass
        os.replace(tmp_path, self.wallet_path)
        try:
            self._last_mtime_ns = self.wallet_path.stat().st_mtime_ns
        except OSError:
            pass

    def reset(self) -> dict[str, Any]:
        self.state = self._default_state()
        self._save()
        return self.state

    def _refresh_daily_circuit_breaker(self, mark_price: float, symbol: str | None = None) -> bool:
        """Reset daily baseline on a new UTC day and evaluate daily max-loss circuit breaker."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        eq = self.current_equity(mark_price, symbol=symbol)
        if self.state.get("day_utc") != today or "day_start_equity" not in self.state:
            self.state["day_utc"] = today
            self.state["day_start_equity"] = eq
            self.state["circuit_breaker_tripped"] = False
            return False
        day_start = float(self.state.get("day_start_equity", self.rm.cfg.initial_capital))
        if day_start > 0 and (eq / day_start - 1.0) <= -self.rm.cfg.daily_max_loss_pct:
            self.state["circuit_breaker_tripped"] = True
        return bool(self.state.get("circuit_breaker_tripped", False))

    def step(
        self,
        symbol: str,
        price: float,
        probs: list[float] | tuple[float, float, float],
        timestamp: str | None = None,
        atr: float | None = None,
        ema_200: float | None = None,
        candle_time: str | None = None,
    ) -> dict[str, Any]:
        """Process latest market tick and model probabilities, updating virtual wallet."""
        self._sync_if_modified_externally()
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        sig = self.rm.evaluate_signal(probs)
        action = "HOLD"
        pos = self.state.get("position")
        block_reentry_this_tick = False

        # 1. Check exit conditions & Trailing Stop on open position (matching symbol)
        if pos is not None and pos.get("symbol", symbol) == symbol:
            side = pos["side"]
            entry_p = float(pos["entry_price"])
            sl = float(pos["stop_loss"])
            tp = float(pos["take_profit"])
            exit_reason: str | None = None
            if side == "LONG":
                if price <= sl:
                    exit_reason = "TRAILING_STOP" if pos.get("trailing_active") else "STOP_LOSS"
                elif price >= tp:
                    exit_reason = "TAKE_PROFIT"
                elif self.rm.cfg.enable_trailing_stop:
                    peak = max(float(pos.get("peak_price", entry_p)), price)
                    pos["peak_price"] = peak
                    if (peak - entry_p) / entry_p >= self.rm.cfg.breakeven_trigger_pct:
                        be_sl = entry_p * (1.0 + (self.rm.cfg.commission_rate + self.rm.cfg.slippage_rate) * 2.0)
                        trail_sl = peak * (1.0 - self.rm.cfg.trailing_distance_pct)
                        new_sl = max(sl, be_sl, trail_sl)
                        if new_sl > sl:
                            pos["stop_loss"] = new_sl
                            pos["trailing_active"] = True
                            action = "TRAIL_STOP_MOVED"
            else:
                if price >= sl:
                    exit_reason = "TRAILING_STOP" if pos.get("trailing_active") else "STOP_LOSS"
                elif price <= tp:
                    exit_reason = "TAKE_PROFIT"
                elif self.rm.cfg.enable_trailing_stop:
                    trough = min(float(pos.get("peak_price", entry_p)), price)
                    pos["peak_price"] = trough
                    if (entry_p - trough) / entry_p >= self.rm.cfg.breakeven_trigger_pct:
                        be_sl = entry_p * (1.0 - (self.rm.cfg.commission_rate + self.rm.cfg.slippage_rate) * 2.0)
                        trail_sl = trough * (1.0 + self.rm.cfg.trailing_distance_pct)
                        new_sl = min(sl, be_sl, trail_sl)
                        if new_sl < sl:
                            pos["stop_loss"] = new_sl
                            pos["trailing_active"] = True
                            action = "TRAIL_STOP_MOVED"

            if exit_reason is None and sig.side != "FLAT" and sig.side != side:
                exit_reason = "OPPOSITE_SIGNAL"

            if exit_reason is not None:
                exit_price = self.rm.apply_slippage(price, side, is_entry=False)
                qty = float(pos["qty"])
                exit_fee = self.rm.commission(qty * exit_price)
                gross_pnl = (
                    (exit_price - pos["entry_price"]) * qty
                    if side == "LONG"
                    else (pos["entry_price"] - exit_price) * qty
                )
                self.state["cash"] = max(0.0, float(self.state["cash"]) + gross_pnl - exit_fee)
                net_pnl = gross_pnl - pos["entry_fee"] - exit_fee

                trade_record = {
                    "symbol": symbol,
                    "side": side,
                    "entry_time": pos["entry_time"],
                    "exit_time": ts,
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "qty": qty,
                    "net_pnl": net_pnl,
                    "exit_reason": exit_reason,
                }
                self.state["trades"].append(trade_record)
                self.state["position"] = None
                action = f"CLOSE_{side} ({exit_reason})"
                if exit_reason in ("STOP_LOSS", "TRAILING_STOP", "TAKE_PROFIT"):
                    # Prevent immediate same-candle stop-out churning!
                    block_reentry_this_tick = True
                    if candle_time:
                        self.state.setdefault("last_closed_candle", {})[symbol] = candle_time
                if self.use_binance_testnet:
                    self._try_testnet_order(symbol, "sell" if side == "LONG" else "buy", qty)
                pos = None

        # Refresh daily circuit breaker before opening any new position (symbol-safe!)
        cb_tripped = self._refresh_daily_circuit_breaker(price, symbol=symbol)

        # 2. Open new position if flat and signal passes confidence, cooldown, circuit breaker & 200 EMA filter
        same_candle_cooldown = bool(
            candle_time and self.state.get("last_closed_candle", {}).get(symbol) == candle_time
        )
        if pos is None and not block_reentry_this_tick and not same_candle_cooldown and sig.side in ("LONG", "SHORT"):
            allow = True
            if cb_tripped:
                allow = False
                action = "CIRCUIT_BREAKER_HALT"
            elif self.rm.cfg.trend_filter_ema200 and ema_200 is not None and ema_200 > 0:
                if sig.side == "LONG" and price < ema_200:
                    allow = False
                    action = "FILTERED_BY_EMA200"
                elif sig.side == "SHORT" and price > ema_200:
                    allow = False
                    action = "FILTERED_BY_EMA200"

            if allow:
                entry_price = self.rm.apply_slippage(price, sig.side, is_entry=True)
                if self.rm.cfg.use_atr_sl_tp and atr is not None and atr > 0:
                    sl_pct = min(max((self.rm.cfg.sl_atr_mult * atr) / entry_price, 0.008), 0.08)
                    tp_pct = min(max((self.rm.cfg.tp_atr_mult * atr) / entry_price, 0.012), 0.16)
                    if sig.side == "LONG":
                        sl, tp = entry_price * (1.0 - sl_pct), entry_price * (1.0 + tp_pct)
                    else:
                        sl, tp = entry_price * (1.0 + sl_pct), entry_price * (1.0 - tp_pct)
                    notional = min((float(self.state["cash"]) * self.rm.cfg.risk_per_trade_pct) / max(sl_pct, 1e-4), float(self.state["cash"]) * 0.98)
                else:
                    notional = self.rm.calculate_position_notional(float(self.state["cash"]))
                    sl, tp = self.rm.stop_and_target(entry_price, sig.side)

                if notional > 10.0:
                    entry_fee = self.rm.commission(notional)
                    self.state["cash"] -= entry_fee
                    qty = notional / entry_price
                    self.state["position"] = {
                        "symbol": symbol,
                        "side": sig.side,
                        "entry_time": ts,
                        "entry_price": entry_price,
                        "qty": qty,
                        "notional": notional,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "trailing_active": False,
                        "peak_price": entry_price,
                        "entry_fee": entry_fee,
                        "confidence": sig.confidence,
                    }
                    action = f"OPEN_{sig.side}"
                    if self.use_binance_testnet:
                        self._try_testnet_order(symbol, "buy" if sig.side == "LONG" else "sell", qty)

        equity = self.current_equity(price, symbol=symbol)
        event = {
            "timestamp": ts,
            "symbol": symbol,
            "price": price,
            "signal": sig.side,
            "confidence": round(sig.confidence, 4),
            "prob_sell": round(sig.prob_sell, 4),
            "prob_hold": round(sig.prob_hold, 4),
            "prob_buy": round(sig.prob_buy, 4),
            "action": action,
            "equity": round(equity, 2),
        }
        self.state["signals_log"].append(event)
        self.state["signals_log"] = self.state["signals_log"][-200:]
        self._save()
        return event

    def current_equity(self, mark_price: float, symbol: str | None = None) -> float:
        cash = float(self.state["cash"])
        pos = self.state.get("position")
        if pos is None:
            return cash
        if symbol is not None and pos.get("symbol") and pos.get("symbol") != symbol:
            # Never multiply another symbol's price against an open position's quantity
            return cash
        qty = float(pos["qty"])
        entry = float(pos["entry_price"])
        unrealized = (mark_price - entry) * qty if pos["side"] == "LONG" else (entry - mark_price) * qty
        return cash + unrealized

    def _try_testnet_order(self, symbol: str, side: str, amount: float) -> None:
        """Optional Binance Spot Testnet order execution via CCXT when credentials exist."""
        api_key = os.getenv("BINANCE_TESTNET_API_KEY")
        secret = os.getenv("BINANCE_TESTNET_SECRET")
        if not api_key or not secret:
            return
        try:
            import ccxt  # type: ignore[import-untyped]

            exchange = ccxt.binance({"apiKey": api_key, "secret": secret, "enableRateLimit": True, "timeout": 15000})
            exchange.set_sandbox_mode(True)
            exchange.load_markets()
            precise_amt = float(exchange.amount_to_precision(symbol, amount))
            if precise_amt > 0:
                exchange.create_market_order(symbol, side, precise_amt)
        except Exception as exc:
            # Never crash virtual paper wallet if testnet call fails, but log clearly
            logger.warning("Binance Testnet order failed (%s %s %.6f): %s", side, symbol, amount, exc)
