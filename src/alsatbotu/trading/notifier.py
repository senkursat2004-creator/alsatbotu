"""Optional Telegram notification helper for AlSatBotu autonomous bot.

Activates automatically when `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` environment
variables are set. When unset, all calls are safe no-ops so the bot never crashes.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

import requests

logger = logging.getLogger(__name__)


def _fmt_price(price: float) -> str:
    if price < 0.01:
        return f"${price:,.7f}"
    if price < 1.0:
        return f"${price:,.5f}"
    if price < 10.0:
        return f"${price:,.4f}"
    return f"${price:,.2f}"


class TelegramNotifier:
    """Sends concise Turkish trade and risk alerts to a Telegram chat."""

    def __init__(self, bot_token: str | None = None, chat_id: str | None = None) -> None:
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "").strip()
        self._last_cb_alert_day: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def send(self, text: str) -> bool:
        if not self.enabled:
            return False
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        try:
            resp = requests.post(
                url,
                json={"chat_id": self.chat_id, "text": text, "parse_mode": "HTML"},
                timeout=10,
            )
            resp.raise_for_status()
            return True
        except Exception as exc:
            # Mask secret bot token so it is NEVER written in plaintext to bot.log!
            safe_msg = str(exc).replace(self.bot_token, "***") if self.bot_token else str(exc)
            logger.warning("Telegram notification failed: %s", safe_msg)
            return False

    def notify_event(self, event: dict, position: dict | None = None) -> bool:
        action = str(event.get("action", "HOLD"))
        if action in ("HOLD", "FILTERED_BY_EMA200"):
            return False
        sym = event.get("symbol", "")
        price = float(event.get("price", 0.0))
        equity = float(event.get("equity", 0.0))
        conf = float(event.get("confidence", 0.0)) * 100.0

        if action.startswith("OPEN_"):
            sl = float(position["stop_loss"]) if position else 0.0
            tp = float(position["take_profit"]) if position else 0.0
            notional = float(position.get("notional", 0.0)) if position else 0.0
            qty = float(position.get("qty", 0.0)) if position else 0.0
            entry_p = float(position.get("entry_price", price)) if position else price
            msg = (
                f"<b>AlSatBotu | {action}</b>\n"
                f"Parite: <code>{sym}</code>\n"
                f"Yatırılan Tutar: <b>${notional:,.2f}</b> ({qty:.4f} adet)\n"
                f"Alış Fiyatı: <b>{_fmt_price(entry_p)}</b> (Güven: %{conf:.1f})\n"
                f"SL: {_fmt_price(sl)} | TP: {_fmt_price(tp)}\n"
                f"Toplam Sanal Bakiye: <b>${equity:,.2f}</b>"
            )
            return self.send(msg)

        if action.startswith("PARTIAL_TP_"):
            sl = float(position["stop_loss"]) if position else 0.0
            tr = event.get("trade") or {}
            entry_p = float(tr.get("entry_price", 0.0))
            exit_p = float(tr.get("exit_price", price))
            notional = float(tr.get("notional", 0.0))
            net_pnl = float(tr.get("net_pnl", 0.0))
            ret_pct = float(tr.get("return_pct", 0.0))
            pnl_icon = "🟢" if net_pnl >= 0 else "🔴"
            msg = (
                f"<b>AlSatBotu | KISMİ KÂR ALINDI (%50)</b>\n"
                f"Parite: <code>{sym}</code>\n"
                f"Satılan Tutar: <b>${notional:,.2f}</b>\n"
                f"Alış → Satış: <b>{_fmt_price(entry_p)} → {_fmt_price(exit_p)}</b>\n"
                f"{pnl_icon} Net Kâr/Zarar: <b>${net_pnl:+,.2f} ({ret_pct:+.2f}%)</b>\n"
                f"Kalan %50 için Yeni SL (Başabaş): {_fmt_price(sl)}\n"
                f"Toplam Sanal Bakiye: <b>${equity:,.2f}</b>"
            )
            return self.send(msg)

        if action.startswith("CLOSE_"):
            tr = event.get("trade") or {}
            entry_p = float(tr.get("entry_price", 0.0))
            exit_p = float(tr.get("exit_price", price))
            notional = float(tr.get("notional", 0.0))
            qty = float(tr.get("qty", 0.0))
            net_pnl = float(tr.get("net_pnl", 0.0))
            ret_pct = float(tr.get("return_pct", 0.0))
            fees = float(tr.get("fees", 0.0))
            pnl_icon = "🟢" if net_pnl >= 0 else "🔴"
            details = (
                f"Yatırılan: <b>${notional:,.2f}</b> ({qty:.4f} adet)\n"
                f"Alış → Satış: <b>{_fmt_price(entry_p)} → {_fmt_price(exit_p)}</b>\n"
                f"{pnl_icon} Net Kâr/Zarar: <b>${net_pnl:+,.2f} ({ret_pct:+.2f}%)</b> (Komisyon: ${fees:,.2f})\n"
                if tr
                else f"Çıkış Fiyatı: <b>{_fmt_price(price)}</b>\n"
            )
            msg = (
                f"<b>AlSatBotu | {action}</b>\n"
                f"Parite: <code>{sym}</code>\n"
                f"{details}"
                f"Yeni Sanal Bakiye: <b>${equity:,.2f}</b>"
            )
            return self.send(msg)

        if action == "CIRCUIT_BREAKER_HALT":
            # Send at most one circuit breaker alert per UTC day to avoid 5-min phone spam
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if self._last_cb_alert_day == today:
                return False
            self._last_cb_alert_day = today
            msg = (
                f"<b>AlSatBotu | GÜNLÜK ZARAR KİLİDİ AKTİF</b>\n"
                f"Günlük maksimum zarar eşiği aşıldığı için yeni işlem alımı durduruldu.\n"
                f"Güncel Bakiye: <b>${equity:,.2f}</b>"
            )
            return self.send(msg)

        return False

    def notify_daily_summary(
        self,
        equity: float,
        initial_capital: float,
        day_start_equity: float,
        positions: dict,
        total_trades: int,
    ) -> bool:
        """Send a concise evening Turkish portfolio summary once per UTC day."""
        if not self.enabled:
            return False
        total_pnl = equity - initial_capital
        total_pct = (equity / initial_capital - 1.0) * 100.0 if initial_capital > 0 else 0.0
        day_pnl = equity - day_start_equity
        day_pct = (equity / day_start_equity - 1.0) * 100.0 if day_start_equity > 0 else 0.0
        pos_lines = []
        for sym, p in positions.items():
            pos_lines.append(f"• <code>{sym}</code> ({p.get('side')}) @ {_fmt_price(float(p.get('entry_price', 0.0)))}")
        pos_block = "\n".join(pos_lines) if pos_lines else "• Açık pozisyon yok (FLAT)"
        msg = (
            f"<b>AlSatBotu | GÜNLÜK PORTFÖY ÖZETİ</b>\n"
            f"Toplam Bakiye: <b>${equity:,.2f}</b> ({total_pct:+.2f}% / ${total_pnl:+,.2f})\n"
            f"Bugünkü Değişim: <b>{day_pct:+.2f}% (${day_pnl:+,.2f})</b>\n"
            f"Tamamlanan İşlem: <b>{total_trades}</b>\n"
            f"Açık Pozisyonlar ({len(positions)}):\n{pos_block}"
        )
        return self.send(msg)
