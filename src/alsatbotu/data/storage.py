"""Local OHLCV persistence helpers (CSV / Parquet)."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def _sanitize_symbol(symbol: str) -> str:
    clean = symbol.replace("/", "_").replace(":", "_").upper()
    return re.sub(r"[^A-Z0-9_-]", "", clean) or "UNKNOWN"


def ohlcv_filepath(data_dir: Path, symbol: str, timeframe: str, ext: str = "csv") -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    safe_tf = re.sub(r"[^a-zA-Z0-9_-]", "", timeframe) or "1h"
    return data_dir / f"{_sanitize_symbol(symbol)}_{safe_tf}.{ext}"


def save_ohlcv(df: pd.DataFrame, data_dir: Path, symbol: str, timeframe: str) -> Path:
    """Atomically save OHLCV DataFrame to CSV (portable across environments without pyarrow)."""
    path = ohlcv_filepath(data_dir, symbol, timeframe, ext="csv")
    tmp_path = path.with_suffix(f".tmp.{os.getpid()}")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)
    return path


def load_ohlcv(data_dir: Path, symbol: str, timeframe: str) -> pd.DataFrame | None:
    """Load cached OHLCV DataFrame if present and valid."""
    path = ohlcv_filepath(data_dir, symbol, timeframe, ext="csv")
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if df.empty or "timestamp" not in df.columns:
            return None
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.sort_values("timestamp").reset_index(drop=True)
    except Exception as exc:
        logger.warning("Corrupt or unreadable OHLCV cache %s (%s); ignoring cache.", path, exc)
        return None
