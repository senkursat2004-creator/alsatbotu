"""Local virtual wallet paper trading engine + optional Binance Testnet order router."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from alsatbotu.config import RiskConfig
from alsatbotu.trading.regime import regime_block_reason
from alsatbotu.trading.risk import RiskManager

logger = logging.getLogger(__name__)


def _parse_utc(ts_str: str) -> datetime:
    dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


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
            "side_sl_cooldown_until": {},
            "positions": {},
            "position": None,
            "trades": [],
            "signals_log": [],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    @staticmethod
    def _normalize_positions(data: dict[str, Any]) -> dict[str, Any]:
        """Migrate legacy single `position` into multi-symbol `positions` dict seamlessly."""
        positions = data.get("positions")
        if not isinstance(positions, dict):
            positions = {}
        legacy_pos = data.get("position")
        if isinstance(legacy_pos, dict) and legacy_pos.get("symbol"):
            sym = str(legacy_pos["symbol"])
            positions.setdefault(sym, legacy_pos)
        data["positions"] = positions
        data["position"] = next(iter(positions.values()), None)
        data.setdefault("last_closed_candle", {})
        data.setdefault("side_sl_cooldown_until", {})
        return data

    def _sync_legacy_position(self) -> None:
        positions: dict[str, Any] = self.state.setdefault("positions", {})
        self.state["position"] = next(iter(positions.values()), None)

    def locked_margin(self) -> float:
        positions: dict[str, Any] = self.state.get("positions") or {}
        return float(sum(float(p.get("notional", 0.0)) for p in positions.values()))

    def free_cash(self) -> float:
        return max(0.0, float(self.state.get("cash", 0.0)) - self.locked_margin())

    def _load_or_init(self) -> dict[str, Any]:
        if self.wallet_path.exists():
            try:
                data = json.loads(self.wallet_path.read_text(encoding="utf-8"))
                self._last_mtime_ns = self.wallet_path.stat().st_mtime_ns
                return self._normalize_positions(data)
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
                        data = self._normalize_positions(json.loads(bak_path.read_text(encoding="utf-8")))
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

    def _refresh_daily_circuit_breaker(
        self,
        mark_price: float,
        symbol: str | None = None,
        mark_prices: dict[str, float] | None = None,
    ) -> bool:
        """Reset daily baseline on a new UTC day and evaluate daily max-loss circuit breaker."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        eq = (
            self.portfolio_equity(mark_prices)
            if mark_prices
            else self.current_equity(mark_price, symbol=symbol)
        )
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
        candle_close: float | None = None,
        mark_prices: dict[str, float] | None = None,
        regime: dict[str, Any] | None = None,
        intrabar_high: float | None = None,
        intrabar_low: float | None = None,
    ) -> dict[str, Any]:
        """Process latest market tick and model probabilities, updating virtual wallet.

        `regime` carries closed-candle regime values (htf_ema, ext_atr, btc_ret_24h, btc_above_ema200)
        evaluated with the same `regime_block_reason` used by the backtest engine.
        `intrabar_high` / `intrabar_low` (when `use_intrabar_sl_tp` is on) are the extreme prices seen
        since the last tick, so wicks between cron runs still trigger SL/TP like the backtest does.
        """
        self._sync_if_modified_externally()
        self._normalize_positions(self.state)
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        sig = self.rm.evaluate_signal(probs)
        action = "HOLD"
        positions: dict[str, Any] = self.state["positions"]
        if mark_prices:
            for m_sym, m_val in mark_prices.items():
                if m_sym in positions:
                    positions[m_sym]["last_price"] = float(m_val)
        pos = positions.get(symbol)
        block_reentry_this_tick = False
        last_trade_info: dict[str, Any] | None = None

        # 1. Check exit conditions & Trailing Stop on open position for this symbol
        if pos is not None:
            pos["last_price"] = float(price)
            side = pos["side"]
            entry_p = float(pos["entry_price"])
            sl = float(pos["stop_loss"])
            tp = float(pos["take_profit"])
            exit_reason: str | None = None
            exit_raw = float(price)
            use_ib = bool(self.rm.cfg.use_intrabar_sl_tp)
            hi = float(price)
            lo = float(price)
            if use_ib:
                try:
                    if intrabar_high is not None and float(intrabar_high) > 0:
                        hi = max(hi, float(intrabar_high))
                    if intrabar_low is not None and float(intrabar_low) > 0:
                        lo = min(lo, float(intrabar_low))
                except (TypeError, ValueError):
                    hi = lo = float(price)
                pos["ib_checked_until"] = ts
            if side == "LONG":
                if lo <= sl:
                    exit_reason = "TRAILING_STOP" if pos.get("trailing_active") else "STOP_LOSS"
                    exit_raw = min(float(price), sl) if use_ib else float(price)
                elif hi >= tp:
                    exit_reason = "TAKE_PROFIT"
                    exit_raw = tp if (use_ib and price < tp) else float(price)
                elif self.rm.cfg.enable_trailing_stop:
                    peak = max(float(pos.get("peak_price", entry_p)), hi)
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
                if hi >= sl:
                    exit_reason = "TRAILING_STOP" if pos.get("trailing_active") else "STOP_LOSS"
                    exit_raw = max(float(price), sl) if use_ib else float(price)
                elif lo <= tp:
                    exit_reason = "TAKE_PROFIT"
                    exit_raw = tp if (use_ib and price > tp) else float(price)
                elif self.rm.cfg.enable_trailing_stop:
                    trough = min(float(pos.get("peak_price", entry_p)), lo)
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
                exit_raw = float(price)

            # 1b. Time-Stop: close stagnant non-trailing positions after max_holding_hours
            if exit_reason is None and self.rm.cfg.max_holding_hours > 0 and not pos.get("trailing_active", False):
                try:
                    entry_dt = datetime.fromisoformat(str(pos["entry_time"]).replace("Z", "+00:00"))
                    now_dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                    held_hours = (now_dt - entry_dt).total_seconds() / 3600.0
                    if held_hours >= self.rm.cfg.max_holding_hours:
                        exit_reason = "TIME_STOP"
                        exit_raw = float(price)
                except Exception:
                    pass

            # 1c. Partial Take-Profit (50%): lock half the gain at +partial_tp_trigger_pct and move SL to breakeven
            if (
                exit_reason is None
                and self.rm.cfg.enable_partial_tp
                and not pos.get("partial_tp_done", False)
            ):
                best = hi if side == "LONG" else lo
                cur_gain = (best - entry_p) / entry_p if side == "LONG" else (entry_p - best) / entry_p
                if cur_gain >= self.rm.cfg.partial_tp_trigger_pct:
                    half_qty = float(pos["qty"]) * 0.5
                    now_gain = (price - entry_p) / entry_p if side == "LONG" else (entry_p - price) / entry_p
                    ptp_raw = float(price)
                    if use_ib and now_gain < self.rm.cfg.partial_tp_trigger_pct:
                        ptp_raw = (
                            entry_p * (1.0 + self.rm.cfg.partial_tp_trigger_pct)
                            if side == "LONG"
                            else entry_p * (1.0 - self.rm.cfg.partial_tp_trigger_pct)
                        )
                    exit_price = self.rm.apply_slippage(ptp_raw, side, is_entry=False)
                    exit_fee = self.rm.commission(half_qty * exit_price)
                    gross_pnl = (
                        (exit_price - entry_p) * half_qty
                        if side == "LONG"
                        else (entry_p - exit_price) * half_qty
                    )
                    half_entry_fee = float(pos["entry_fee"]) * 0.5
                    self.state["cash"] = max(0.0, float(self.state["cash"]) + gross_pnl - exit_fee)
                    net_pnl = gross_pnl - half_entry_fee - exit_fee
                    self.state["trades"].append(
                        {
                            "symbol": symbol,
                            "side": side,
                            "entry_time": pos["entry_time"],
                            "exit_time": ts,
                            "entry_price": entry_p,
                            "exit_price": exit_price,
                            "qty": half_qty,
                            "notional": float(pos["notional"]) * 0.5,
                            "fees": half_entry_fee + exit_fee,
                            "net_pnl": net_pnl,
                            "return_pct": (net_pnl / max(float(pos["notional"]) * 0.5, 1e-9)) * 100.0,
                            "confidence": float(pos.get("confidence", 0.0) or 0.0),
                            "exit_reason": "PARTIAL_TP_50",
                        }
                    )
                    last_trade_info = self.state["trades"][-1]
                    pos["qty"] = float(pos["qty"]) - half_qty
                    pos["notional"] = float(pos["notional"]) * 0.5
                    pos["entry_fee"] = float(pos["entry_fee"]) - half_entry_fee
                    pos["partial_tp_done"] = True
                    # Protect remaining 50% at breakeven
                    if side == "LONG":
                        be_sl = entry_p * (1.0 + (self.rm.cfg.commission_rate + self.rm.cfg.slippage_rate) * 2.0)
                        if be_sl > float(pos["stop_loss"]):
                            pos["stop_loss"] = be_sl
                            pos["trailing_active"] = True
                    else:
                        be_sl = entry_p * (1.0 - (self.rm.cfg.commission_rate + self.rm.cfg.slippage_rate) * 2.0)
                        if be_sl < float(pos["stop_loss"]):
                            pos["stop_loss"] = be_sl
                            pos["trailing_active"] = True
                    action = f"PARTIAL_TP_{side}"
                    if self.use_binance_testnet:
                        self._try_testnet_order(symbol, "sell" if side == "LONG" else "buy", half_qty, is_short_leg=(side == "SHORT"))

            if exit_reason is not None:
                exit_price = self.rm.apply_slippage(exit_raw, side, is_entry=False)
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
                    "notional": float(pos["notional"]),
                    "fees": float(pos["entry_fee"]) + exit_fee,
                    "net_pnl": net_pnl,
                    "return_pct": (net_pnl / max(float(pos["notional"]), 1e-9)) * 100.0,
                    "confidence": float(pos.get("confidence", 0.0) or 0.0),
                    "exit_reason": exit_reason,
                }
                self.state["trades"].append(trade_record)
                last_trade_info = trade_record
                positions.pop(symbol, None)
                self._sync_legacy_position()
                action = f"CLOSE_{side} ({exit_reason})"
                if exit_reason in ("STOP_LOSS", "TRAILING_STOP", "TAKE_PROFIT"):
                    # Prevent immediate same-candle stop-out churning!
                    block_reentry_this_tick = True
                    if candle_time:
                        self.state.setdefault("last_closed_candle", {})[symbol] = candle_time
                if exit_reason == "STOP_LOSS" and self.rm.cfg.post_sl_side_cooldown_hours > 0:
                    try:
                        now_dt = _parse_utc(ts)
                        until_dt = now_dt + timedelta(hours=self.rm.cfg.post_sl_side_cooldown_hours)
                        self.state.setdefault("side_sl_cooldown_until", {})[side] = until_dt.isoformat()
                    except Exception:
                        pass
                if self.use_binance_testnet:
                    self._try_testnet_order(symbol, "sell" if side == "LONG" else "buy", qty, is_short_leg=(side == "SHORT"))
                pos = None

        # Refresh daily circuit breaker before opening any new position (using full fresh mark_prices when available!)
        cb_tripped = self._refresh_daily_circuit_breaker(price, symbol=symbol, mark_prices=mark_prices)

        # 2. Open new position if symbol is flat, slot & free cash available, and signal passes filters
        same_candle_cooldown = bool(
            candle_time and self.state.get("last_closed_candle", {}).get(symbol) == candle_time
        )
        has_slot = len(positions) < self.rm.cfg.max_open_positions
        if pos is None and has_slot and not block_reentry_this_tick and not same_candle_cooldown and sig.side in ("LONG", "SHORT"):
            allow = True
            ref_only = {s.upper() for s in self.rm.cfg.reference_only_symbols}
            same_side_cnt = sum(1 for p in positions.values() if p.get("side") == sig.side)
            if symbol.upper() in ref_only:
                allow = False
                action = "REFERENCE_SYMBOL_ONLY"
            elif cb_tripped:
                allow = False
                action = "CIRCUIT_BREAKER_HALT"
            elif same_side_cnt >= self.rm.cfg.max_same_side_positions:
                allow = False
                action = "MAX_SAME_SIDE_LIMIT"
            elif self.rm.cfg.post_sl_side_cooldown_hours > 0:
                cooldown_str = (self.state.get("side_sl_cooldown_until") or {}).get(sig.side)
                if cooldown_str:
                    try:
                        now_dt = _parse_utc(ts)
                        until_dt = _parse_utc(cooldown_str)
                        if now_dt < until_dt:
                            allow = False
                            action = "SL_SIDE_COOLDOWN"
                    except Exception:
                        pass
            if allow and self.rm.cfg.trend_filter_ema200 and ema_200 is not None and ema_200 > 0:
                if sig.side == "LONG" and price < ema_200:
                    allow = False
                    action = "FILTERED_BY_EMA200"
                elif sig.side == "SHORT" and price > ema_200:
                    allow = False
                    action = "FILTERED_BY_EMA200"

            # Shared market-regime filters (identical function to backtest engine)
            if allow and regime:
                reason = regime_block_reason(
                    sig.side,
                    float(price),
                    self.rm.cfg,
                    htf_ema=regime.get("htf_ema"),
                    ext_atr=regime.get("ext_atr"),
                    btc_ret_24h=regime.get("btc_ret_24h"),
                    btc_above_ema200=regime.get("btc_above_ema200"),
                    is_btc=symbol.upper().startswith("BTC/"),
                    atr_pct=regime.get("atr_pct"),
                    upper_wick_ratio=regime.get("upper_wick_ratio"),
                    lower_wick_ratio=regime.get("lower_wick_ratio"),
                )
                if reason is not None:
                    allow = False
                    action = reason

            # Guard against stale mid-candle entries (e.g. 3.5h after a 4h candle closed when price already crashed/ran away)
            if allow and candle_close is not None and candle_close > 0:
                if sig.side == "LONG" and (price < candle_close * 0.988 or price > candle_close * 1.022):
                    allow = False
                    action = "STALE_CANDLE_PRICE_DRIFT"
                elif sig.side == "SHORT" and (price > candle_close * 1.012 or price < candle_close * 0.978):
                    allow = False
                    action = "STALE_CANDLE_PRICE_DRIFT"

            if allow:
                avail_cash = self.free_cash()
                eff_marks = dict(mark_prices) if mark_prices else {symbol: float(price)}
                sizing_equity = max(0.0, self.portfolio_equity(eff_marks))
                max_slots = max(1, int(self.rm.cfg.max_open_positions))
                # Size positions from true mark-to-market portfolio equity (never bloated realized cash during drawdowns)
                per_coin_cap = (sizing_equity * 0.98) if max_slots == 1 else (sizing_equity / min(max_slots, 5))
                entry_price = self.rm.apply_slippage(price, sig.side, is_entry=True)
                if self.rm.cfg.use_atr_sl_tp and atr is not None and atr > 0:
                    sl_pct = min(max((self.rm.cfg.sl_atr_mult * atr) / entry_price, 0.008), 0.08)
                    tp_pct = min(max((self.rm.cfg.tp_atr_mult * atr) / entry_price, 0.012), 0.16)
                    if sig.side == "LONG":
                        sl, tp = entry_price * (1.0 - sl_pct), entry_price * (1.0 + tp_pct)
                    else:
                        sl, tp = entry_price * (1.0 + sl_pct), entry_price * (1.0 - tp_pct)
                    risk_notional = self.rm.calculate_position_notional(sizing_equity, stop_loss_pct=sl_pct)
                else:
                    risk_notional = self.rm.calculate_position_notional(sizing_equity)
                    sl, tp = self.rm.stop_and_target(entry_price, sig.side)

                notional = min(risk_notional, per_coin_cap, avail_cash * 0.98)
                if notional > 10.0:
                    entry_fee = self.rm.commission(notional)
                    self.state["cash"] -= entry_fee
                    qty = notional / entry_price
                    positions[symbol] = {
                        "symbol": symbol,
                        "side": sig.side,
                        "entry_time": ts,
                        "entry_price": entry_price,
                        "last_price": float(price),
                        "qty": qty,
                        "notional": notional,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "trailing_active": False,
                        "peak_price": entry_price,
                        "entry_fee": entry_fee,
                        "confidence": sig.confidence,
                    }
                    self._sync_legacy_position()
                    action = f"OPEN_{sig.side}"
                    if self.use_binance_testnet:
                        self._try_testnet_order(symbol, "buy" if sig.side == "LONG" else "sell", qty, is_short_leg=(sig.side == "SHORT"))

        equity = self.portfolio_equity(mark_prices) if mark_prices else self.current_equity(price, symbol=symbol)
        event: dict[str, Any] = {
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
        if last_trade_info is not None:
            event["trade"] = last_trade_info
        self.state["signals_log"].append(event)
        self.state["signals_log"] = self.state["signals_log"][-200:]
        self._save()
        return event

    def portfolio_equity(self, mark_prices: dict[str, float] | None = None) -> float:
        """Compute total portfolio equity across all open positions using each symbol's mark price."""
        cash = float(self.state["cash"])
        positions: dict[str, Any] = self.state.get("positions") or {}
        if not positions and self.state.get("position"):
            pos = self.state["position"]
            positions = {str(pos.get("symbol", "")): pos}
        prices = mark_prices or {}
        total_unrealized = 0.0
        for sym, pos in positions.items():
            mp = float(prices.get(sym, pos.get("last_price", pos["entry_price"])))
            qty = float(pos["qty"])
            entry = float(pos["entry_price"])
            total_unrealized += (mp - entry) * qty if pos["side"] == "LONG" else (entry - mp) * qty
        return cash + total_unrealized

    def current_equity(self, mark_price: float, symbol: str | None = None) -> float:
        positions: dict[str, Any] = self.state.get("positions") or {}
        if not positions and self.state.get("position") is None:
            return float(self.state["cash"])
        if symbol is not None:
            return self.portfolio_equity({symbol: float(mark_price)})
        # Legacy single-position call without symbol
        pos = self.state.get("position")
        if pos is None:
            return float(self.state["cash"])
        return self.portfolio_equity({str(pos.get("symbol", "")): float(mark_price)})

    def _try_testnet_order(self, symbol: str, side: str, amount: float, is_short_leg: bool = False) -> None:
        """Optional Binance Spot Testnet order execution via CCXT when credentials exist."""
        if is_short_leg:
            logger.info("Skipping Binance Spot Testnet mirror for SHORT leg (%s %s); Spot API does not support naked shorting.", side, symbol)
            return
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
