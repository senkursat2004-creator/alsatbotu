"""Post-trade analytics for the live paper wallet (and optional universe backtest trades).

Writes `artifacts/reports/trade_analytics.{json,md}`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.analytics import format_trade_analytics_markdown, summarize_signals, summarize_trades
from alsatbotu.config import load_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze closed paper trades and bot decisions.")
    parser.add_argument("--wallet", type=str, default="artifacts/reports/paper_wallet.json")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    settings = load_settings(args.config)
    wallet_path = Path(args.wallet)
    if not wallet_path.is_absolute():
        wallet_path = ROOT / wallet_path
    wallet = json.loads(wallet_path.read_text(encoding="utf-8"))

    trades = wallet.get("trades") or []
    live_summary = summarize_trades(trades)
    signal_summary = summarize_signals(wallet.get("signals_log") or [], threshold=settings.risk.confidence_threshold)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "wallet_updated_at": wallet.get("updated_at"),
        "live_trades": live_summary,
        "signals": signal_summary,
    }

    universe_path = ROOT / settings.data.reports_dir / "universe_analysis.json"
    md = format_trade_analytics_markdown(live_summary, signal_summary, title="AlSatBotu Canlı İşlem Sonrası Analiz")
    if universe_path.exists():
        try:
            uni = json.loads(universe_path.read_text(encoding="utf-8"))
            bt_summary = uni.get("backtest_trade_analytics")
            if bt_summary:
                payload["universe_backtest_trades"] = bt_summary
                md += "\n" + format_trade_analytics_markdown(
                    bt_summary, None, title="20-Coin Backtest İşlem Kalibrasyonu (Güven/Çıkış/Saat)"
                )
        except Exception:
            pass

    reports_dir = ROOT / settings.data.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "trade_analytics.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    (reports_dir / "trade_analytics.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
