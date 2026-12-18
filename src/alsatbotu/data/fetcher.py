"""OHLCV data fetchers for Binance (CCXT, REST, Data Vision) + synthetic multi-regime fallback."""

from __future__ import annotations

import io
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

TIMEFRAME_TO_MINUTES: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, deduplicate, sort, and cast OHLCV DataFrame."""
    out = df[OHLCV_COLUMNS].copy()
    if not pd.api.types.is_datetime64_any_dtype(out["timestamp"]):
        out["timestamp"] = pd.to_datetime(out["timestamp"], unit="ms", utc=True)
    elif out["timestamp"].dt.tz is None:
        out["timestamp"] = out["timestamp"].dt.tz_localize("UTC")
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    out = out.dropna(subset=["timestamp", "open", "high", "low", "close"])
    out = out[
        (out["open"] > 0.0)
        & (out["high"] > 0.0)
        & (out["low"] > 0.0)
        & (out["close"] > 0.0)
        & (out["high"] >= out["low"])
        & (out["volume"] >= 0.0)
    ]
    out = (
        out.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return out


def fetch_ccxt_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    limit: int = 2000,
    exchange_id: str = "binance",
) -> pd.DataFrame:
    """Fetch historical OHLCV data using CCXT with automatic pagination."""
    import ccxt  # type: ignore[import-untyped]

    exchange_cls = getattr(ccxt, exchange_id)
    exchange = exchange_cls({"enableRateLimit": True, "timeout": 15000})

    tf_minutes = TIMEFRAME_TO_MINUTES.get(timeframe, 60)
    ms_per_candle = tf_minutes * 60 * 1000
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    all_rows: list[list[float]] = []
    if limit <= 300:
        # Omit `since` so exchanges (OKX/Bybit/KuCoin/Binance) return the exact newest candles
        candles = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if candles:
            all_rows.extend(candles)
    else:
        since = now_ms - (limit + 5) * ms_per_candle
        batch_size = 1000
        seen_ts: set[int] = set()
        while len(all_rows) < limit:
            candles = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=batch_size)
            if not candles:
                break
            new_rows = [c for c in candles if int(c[0]) not in seen_ts]
            if not new_rows:
                break
            for c in new_rows:
                seen_ts.add(int(c[0]))
            all_rows.extend(new_rows)
            last_ts = int(candles[-1][0])
            if last_ts <= since or last_ts >= now_ms - ms_per_candle:
                break
            since = last_ts + ms_per_candle

    if not all_rows:
        raise RuntimeError(f"CCXT returned no candles for {symbol} ({timeframe})")

    df = pd.DataFrame(all_rows[-limit:], columns=OHLCV_COLUMNS)
    return _normalize_ohlcv(df)


BINANCE_REST_MIRRORS: list[str] = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
    "https://api1.binance.com/api/v3/klines",
    "https://api2.binance.com/api/v3/klines",
    "https://api3.binance.com/api/v3/klines",
]


def fetch_binance_rest_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    limit: int = 2000,
    timeout: int = 12,
) -> pd.DataFrame:
    """Fetch historical OHLCV from Binance public REST mirrors (tries data-api.binance.vision first)."""
    binance_symbol = symbol.replace("/", "").upper()

    last_exc: Exception | None = None
    for url in BINANCE_REST_MIRRORS:
        try:
            rows: list[list[float]] = []
            if limit <= 1000:
                # Omit startTime so Binance returns the exact latest `limit` live candles!
                params = {
                    "symbol": binance_symbol,
                    "interval": timeframe,
                    "limit": limit,
                }
                resp = requests.get(url, params=params, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()
                if not isinstance(payload, list):
                    raise RuntimeError(f"Unexpected Binance REST payload type: {type(payload).__name__}")
                for k in payload:
                    rows.append([int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])])
            else:
                # Paginate backwards from latest candle using endTime so the newest live candle is always included
                end_time: int | None = None
                prev_first_ts: int | None = None
                while len(rows) < limit:
                    params = {
                        "symbol": binance_symbol,
                        "interval": timeframe,
                        "limit": min(1000, limit - len(rows)),
                    }
                    if end_time is not None:
                        params["endTime"] = end_time
                    resp = requests.get(url, params=params, timeout=timeout)
                    resp.raise_for_status()
                    payload = resp.json()
                    if not isinstance(payload, list):
                        raise RuntimeError(f"Unexpected Binance REST payload type: {type(payload).__name__}")
                    if not payload:
                        break
                    first_ts = int(payload[0][0])
                    if prev_first_ts is not None and first_ts >= prev_first_ts:
                        break
                    prev_first_ts = first_ts
                    batch = [
                        [int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])]
                        for k in payload
                    ]
                    rows = batch + rows
                    if len(payload) < 1000:
                        break
                    end_time = first_ts - 1

            if rows:
                df = pd.DataFrame(rows[-limit:], columns=OHLCV_COLUMNS)
                return _normalize_ohlcv(df)
        except Exception as exc:
            last_exc = exc
            logger.debug("Binance REST mirror %s failed: %s", url, exc)
            continue

    raise RuntimeError(f"All Binance REST mirrors failed for {symbol} ({timeframe}): {last_exc}")


def fetch_binance_vision_monthly(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    year: int = 2025,
    months: list[int] | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Download bulk historical klines from Binance Data Vision (data.binance.vision)."""
    binance_symbol = symbol.replace("/", "").upper()
    months = months or [1, 2, 3]
    frames: list[pd.DataFrame] = []

    def _download_one_month(month: int) -> pd.DataFrame | None:
        ym = f"{year}-{month:02d}"
        filename = f"{binance_symbol}-{timeframe}-{ym}"
        url = (
            f"https://data.binance.vision/data/spot/monthly/klines/"
            f"{binance_symbol}/{timeframe}/{filename}.zip"
        )
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            logger.warning("Binance Data Vision archive missing: %s (HTTP %s)", url, resp.status_code)
            return None
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as csv_file:
                raw = pd.read_csv(csv_file, header=None)
        part = raw.iloc[:, :6].copy()
        part.columns = OHLCV_COLUMNS
        # Safely strip optional header rows introduced in newer Binance Data Vision archives
        part["timestamp"] = pd.to_numeric(part["timestamp"], errors="coerce")
        part = part.dropna(subset=["timestamp"]).reset_index(drop=True)
        if part.empty:
            return None
        # Handle microsecond timestamps introduced by Binance Data Vision in 2025+
        if float(part["timestamp"].iloc[0]) > 1e14:
            part["timestamp"] = part["timestamp"] // 1000
        return part

    if len(months) <= 1:
        results = [_download_one_month(m) for m in months]
    else:
        with ThreadPoolExecutor(max_workers=min(6, len(months))) as pool:
            results = list(pool.map(_download_one_month, months))
    frames = [p for p in results if p is not None]

    if not frames:
        raise RuntimeError(f"No Binance Data Vision archives downloaded for {symbol} {year} {months}")

    return _normalize_ohlcv(pd.concat(frames, ignore_index=True))


def generate_synthetic_ohlcv(
    n_candles: int = 2000,
    timeframe: str = "1h",
    start_price: float = 65000.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic multi-regime (bull, bear, sideways) synthetic crypto OHLCV data.

    Useful for offline testing, CI pipelines, and verifying zero data leakage without
    requiring live network access.
    """
    rng = np.random.default_rng(seed)
    tf_minutes = TIMEFRAME_TO_MINUTES.get(timeframe, 60)

    # Create alternating market regimes (bull, sideways, bear, recovery)
    regimes = [
        (0.00045, 0.009),   # Bull trend
        (0.00002, 0.006),   # Sideways consolidation
        (-0.00040, 0.011),  # Bear trend
        (0.00035, 0.0085),  # Recovery bull
        (-0.00010, 0.0075), # Choppy pullback
    ]
    segment_len = max(1, n_candles // len(regimes))

    returns = np.zeros(n_candles, dtype=float)
    momentum = 0.0
    for i in range(n_candles):
        regime_idx = min(i // segment_len, len(regimes) - 1)
        drift, vol = regimes[regime_idx]
        shock = rng.normal(drift, vol)
        # Mild autocorrelation + mean reversion so indicators carry real predictive signal
        momentum = 0.25 * momentum + 0.75 * shock
        returns[i] = momentum

    closes = start_price * np.exp(np.cumsum(returns))
    opens = np.concatenate([[start_price], closes[:-1]])
    spread = np.abs(rng.normal(0.004, 0.0025, size=n_candles))
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    base_vol = 800.0 + 4500.0 * np.abs(returns) / 0.01
    volumes = base_vol * rng.lognormal(mean=0.0, sigma=0.35, size=n_candles)

    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(minutes=tf_minutes * n_candles)
    timestamps = pd.date_range(start=start_dt, periods=n_candles, freq=f"{tf_minutes}min", tz="UTC")

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


def fetch_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    limit: int = 2000,
    source: str = "auto",
    exchange_id: str = "binance",
    seed: int = 42,
) -> tuple[pd.DataFrame, str]:
    """Fetch OHLCV from the requested source with automatic fallback.

    Returns (dataframe, actual_source_used).
    """
    if source == "synthetic":
        return generate_synthetic_ohlcv(n_candles=limit, timeframe=timeframe, seed=seed), "synthetic"

    if source in ("auto", "binance_rest"):
        try:
            df = fetch_binance_rest_ohlcv(symbol=symbol, timeframe=timeframe, limit=limit)
            return df, "binance_rest"
        except Exception as exc:
            logger.warning("Binance REST mirrors failed (%s); trying backup exchanges.", exc)
            if source == "binance_rest":
                raise

    if source in ("auto", "ccxt"):
        for ex_id in [exchange_id, "okx", "bybit", "kucoin"]:
            try:
                df = fetch_ccxt_ohlcv(symbol=symbol, timeframe=timeframe, limit=limit, exchange_id=ex_id)
                return df, f"ccxt:{ex_id}"
            except Exception as exc:
                logger.warning("CCXT %s fetch failed (%s).", ex_id, exc)
                if source == "ccxt" and ex_id == exchange_id:
                    raise

    return generate_synthetic_ohlcv(n_candles=limit, timeframe=timeframe, seed=seed), "synthetic"
