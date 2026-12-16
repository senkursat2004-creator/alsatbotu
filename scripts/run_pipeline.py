"""CLI runner for the AlSatBotu algorithmic trading pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.config import load_settings
from alsatbotu.pipeline import run_full_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="AlSatBotu End-to-End Crypto ML Trading Pipeline")
    parser.add_argument("--symbol", default=None, help="Trading pair, e.g. BTC/USDT")
    parser.add_argument("--timeframe", default=None, help="Candle timeframe: 15m, 1h, 4h")
    parser.add_argument("--limit", type=int, default=None, help="Number of historical candles")
    parser.add_argument("--model", choices=["lightgbm", "xgboost", "lstm", "transformer", "ensemble"], default=None)
    parser.add_argument("--source", choices=["auto", "ccxt", "binance_rest", "synthetic"], default="auto")
    parser.add_argument("--confidence", type=float, default=None, help="Confidence threshold (0.34-0.99)")
    args = parser.parse_args()

    settings = load_settings()
    if args.symbol:
        settings.data.symbol = args.symbol
    if args.timeframe:
        settings.data.timeframe = args.timeframe
    if args.limit:
        settings.data.limit_candles = args.limit
    if args.confidence:
        settings.risk.confidence_threshold = args.confidence

    result = run_full_pipeline(settings=settings, source=args.source, model_type=args.model)

    summary = {
        "symbol": settings.data.symbol,
        "timeframe": settings.data.timeframe,
        "data_source": result.data_source,
        "candles": len(result.raw_df),
        "model": result.training.model_type,
        "val_metrics": result.training.val_metrics,
        "test_metrics": result.training.test_metrics,
        "backtest_metrics": result.backtest.metrics,
        "artifact_path": str(result.training.artifact_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
