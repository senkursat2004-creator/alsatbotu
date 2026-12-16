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
            msg = (
                f"<b>AlSatBotu | {action}</b>\n"
                f"Parite: <code>{sym}</code>\n"
                f"Fiyat: <b>{_fmt_price(price)}</b> (Güven: %{conf:.1f})\n"
                f"SL: {_fmt_price(sl)} | TP: {_fmt_price(tp)}\n"
                f"Sanal Bakiye: <b>${equity:,.2f}</b>"
            )
            return self.send(msg)

        if action.startswith("CLOSE_"):
            msg = (
                f"<b>AlSatBotu | {action}</b>\n"
                f"Parite: <code>{sym}</code>\n"
                f"Çıkış Fiyatı: <b>{_fmt_price(price)}</b>\n"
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
