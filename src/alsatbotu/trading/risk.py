"""Risk management and position sizing rules."""

from __future__ import annotations

from dataclasses import dataclass

from alsatbotu.config import RiskConfig


@dataclass
class TradeSignal:
    """Actionable signal produced after applying confidence threshold."""

    side: str  # "LONG" | "SHORT" | "FLAT"
    confidence: float
    prob_sell: float
    prob_hold: float
    prob_buy: float


class RiskManager:
    """Enforces confidence gating, risk-based position sizing, SL/TP, and execution costs."""

    def __init__(self, cfg: RiskConfig | None = None) -> None:
        self.cfg = cfg or RiskConfig()

    def evaluate_signal(self, probs: list[float] | tuple[float, float, float]) -> TradeSignal:
        p_sell, p_hold, p_buy = float(probs[0]), float(probs[1]), float(probs[2])
        # Require chosen direction to exceed both confidence threshold AND p_hold (dominant class)
        if p_buy >= self.cfg.confidence_threshold and p_buy >= p_sell and p_buy > p_hold:
            return TradeSignal("LONG", p_buy, p_sell, p_hold, p_buy)
        if self.cfg.allow_short and p_sell >= self.cfg.confidence_threshold and p_sell > p_buy and p_sell > p_hold:
            return TradeSignal("SHORT", p_sell, p_sell, p_hold, p_buy)
        return TradeSignal("FLAT", max(p_sell, p_hold, p_buy), p_sell, p_hold, p_buy)

    def calculate_position_notional(self, equity: float, stop_loss_pct: float | None = None) -> float:
        """Compute position notional value using fixed fractional risk per trade.

        risk_amount = equity * risk_per_trade_pct
        notional = risk_amount / stop_loss_pct
        Capped at 98% of equity (1x spot cap, leaving buffer for entry commission).
        """
        if equity <= 0:
            return 0.0
        eff_sl = self.cfg.stop_loss_pct if stop_loss_pct is None else float(stop_loss_pct)
        risk_amount = equity * self.cfg.risk_per_trade_pct
        notional = risk_amount / max(eff_sl, 1e-4)
        max_notional = equity * 0.98
        return min(notional, max_notional)

    def stop_and_target(self, entry_price: float, side: str) -> tuple[float, float]:
        if side == "LONG":
            stop_loss = entry_price * (1.0 - self.cfg.stop_loss_pct)
            take_profit = entry_price * (1.0 + self.cfg.take_profit_pct)
        else:
            stop_loss = entry_price * (1.0 + self.cfg.stop_loss_pct)
            take_profit = entry_price * (1.0 - self.cfg.take_profit_pct)
        return stop_loss, take_profit

    def apply_slippage(self, price: float, side: str, is_entry: bool) -> float:
        """Apply adverse market slippage to execution price."""
        slip = self.cfg.slippage_rate
        if (side == "LONG" and is_entry) or (side == "SHORT" and not is_entry):
            return price * (1.0 + slip)
        return price * (1.0 - slip)

    def commission(self, notional: float) -> float:
        return abs(notional) * self.cfg.commission_rate
