"""Multi-source external data aggregator: Binance Data Vision (Cross-Crypto & Futures Funding),
Fear & Greed, Extended Macro (S&P500, NASDAQ, DXY, Gold, VIX, US10Y, Oil, MSTR, COIN), and News.

All external series are aligned to the base OHLCV timeline using strictly backward-looking
`pd.merge_asof` (with a 1-day lag on daily macro series) to guarantee zero lookahead leakage.
"""

from __future__ import annotations

import io
import logging
import threading
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from alsatbotu.data.fetcher import fetch_binance_vision_monthly, fetch_ohlcv
from alsatbotu.data.sentiment import fetch_crypto_news_rss, merge_news_sentiment_asof

logger = logging.getLogger(__name__)

# Thread-safe bounded 15-minute TTL cache so scanning 20+ symbols never spams external APIs or leaks RAM
_EXT_CACHE: dict[str, tuple[float, Any]] = {}
_EXT_CACHE_LOCK = threading.Lock()
_CACHE_TTL_SECONDS = 900.0
_CACHE_MAX_ENTRIES = 128


def _cache_get(key: str) -> Any | None:
    now = time.monotonic()
    with _EXT_CACHE_LOCK:
        entry = _EXT_CACHE.get(key)
        if entry is None:
            return None
        ts, val = entry
        if (now - ts) > _CACHE_TTL_SECONDS:
            _EXT_CACHE.pop(key, None)
            return None
        return val


def _cache_set(key: str, val: Any) -> Any:
    now = time.monotonic()
    with _EXT_CACHE_LOCK:
        if len(_EXT_CACHE) >= _CACHE_MAX_ENTRIES:
            # Evict expired entries first, then oldest entry
            expired = [k for k, (t, _) in _EXT_CACHE.items() if (now - t) > _CACHE_TTL_SECONDS]
            for k in expired:
                _EXT_CACHE.pop(k, None)
            if len(_EXT_CACHE) >= _CACHE_MAX_ENTRIES:
                oldest_key = min(_EXT_CACHE, key=lambda k: _EXT_CACHE[k][0])
                _EXT_CACHE.pop(oldest_key, None)
        _EXT_CACHE[key] = (now, val)
    return val

MACRO_TICKERS: dict[str, str] = {
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "dxy": "DX-Y.NYB",
    "gold": "GC=F",
    "vix": "^VIX",
    "us10y": "^TNX",
    "oil": "CL=F",
    "mstr": "MSTR",
    "coin": "COIN",
}


@dataclass
class EnrichmentReport:
    """Tracks which external sources succeeded and which feature columns were added."""

    sources_used: list[str] = field(default_factory=list)
    sources_failed: dict[str, str] = field(default_factory=dict)
    added_features: list[str] = field(default_factory=list)


def _months_covering_range(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> dict[int, list[int]]:
    """Return {year: [months]} covering [start_ts, end_ts] excluding the incomplete current month."""
    now = datetime.now(timezone.utc)
    cur_ym = (now.year, now.month)
    by_year: dict[int, list[int]] = {}
    cursor = pd.Timestamp(year=start_ts.year, month=start_ts.month, day=1, tz="UTC")
    end_limit = pd.Timestamp(year=end_ts.year, month=end_ts.month, day=1, tz="UTC")
    while cursor <= end_limit:
        if (cursor.year, cursor.month) < cur_ym:
            by_year.setdefault(cursor.year, []).append(cursor.month)
        cursor = cursor + pd.DateOffset(months=1)
    return by_year


def fetch_binance_vision_funding_rate(
    symbol: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    timeout: int = 20,
) -> pd.DataFrame:
    """Download historical 8h funding rates from Binance Data Vision (geo-unrestricted!)."""
    futures_symbol = symbol.replace("/", "").upper()
    by_year = _months_covering_range(start_ts, end_ts)
    frames: list[pd.DataFrame] = []

    for year, months in sorted(by_year.items()):
        for month in sorted(months):
            ym = f"{year}-{month:02d}"
            url = (
                f"https://data.binance.vision/data/futures/um/monthly/fundingRate/"
                f"{futures_symbol}/{futures_symbol}-fundingRate-{ym}.zip"
            )
            resp = requests.get(url, timeout=timeout)
            if resp.status_code != 200:
                continue
            try:
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_name = zf.namelist()[0]
                    with zf.open(csv_name) as csv_file:
                        raw = pd.read_csv(csv_file)
                # Columns: calc_time, funding_interval_hours, last_funding_rate
                ts_col = "calc_time" if "calc_time" in raw.columns else raw.columns[0]
                rate_col = "last_funding_rate" if "last_funding_rate" in raw.columns else raw.columns[-1]
                part = pd.DataFrame(
                    {
                        "timestamp": pd.to_datetime(pd.to_numeric(raw[ts_col], errors="coerce"), unit="ms", utc=True),
                        "funding_rate": pd.to_numeric(raw[rate_col], errors="coerce"),
                    }
                )
                frames.append(part.dropna())
            except Exception as exc:
                logger.warning("Failed parsing funding zip %s: %s", url, exc)

    if not frames:
        raise RuntimeError(f"No Binance Data Vision funding archives found for {futures_symbol}")
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def fetch_binance_funding_rate(
    symbol: str = "BTC/USDT",
    limit: int = 1000,
    timeout: int = 15,
    start_ts: pd.Timestamp | None = None,
    end_ts: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Fetch historical 8h funding rates (REST first for short live windows, Data Vision for long history)."""
    use_vision_first = (
        start_ts is not None
        and end_ts is not None
        and (end_ts - start_ts) > pd.Timedelta(days=90)
    )
    if use_vision_first and start_ts is not None and end_ts is not None:
        try:
            vision_df = fetch_binance_vision_funding_rate(symbol, start_ts, end_ts, timeout=timeout)
            # Append current incomplete month from live REST so recent validation/test candles aren't frozen via ffill!
            if not vision_df.empty and vision_df["timestamp"].iloc[-1] < (end_ts - pd.Timedelta(hours=8)):
                try:
                    recent_fr = fetch_binance_funding_rate(
                        symbol=symbol,
                        limit=300,
                        timeout=timeout,
                        start_ts=vision_df["timestamp"].iloc[-1],
                        end_ts=end_ts,
                    )
                    vision_df = (
                        pd.concat([vision_df, recent_fr], ignore_index=True)
                        .drop_duplicates("timestamp")
                        .sort_values("timestamp")
                        .reset_index(drop=True)
                    )
                except Exception:
                    pass
            return vision_df
        except Exception as exc:
            logger.warning("Data Vision funding fallback to REST (%s)", exc)

    futures_symbol = symbol.replace("/", "").upper()
    url = "https://fapi.binance.com/fapi/v1/fundingRate"
    try:
        params: dict[str, Any] = {"symbol": futures_symbol, "limit": min(limit, 1000)}
        if start_ts is not None:
            params["startTime"] = int(start_ts.timestamp() * 1000)
        if end_ts is not None:
            params["endTime"] = int(end_ts.timestamp() * 1000)
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            raise RuntimeError(f"No funding rate data returned for {futures_symbol}")
        df = pd.DataFrame(rows)
        out = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(df["fundingTime"].astype("int64"), unit="ms", utc=True),
                "funding_rate": pd.to_numeric(df["fundingRate"], errors="coerce"),
            }
        )
        return out.dropna().sort_values("timestamp").reset_index(drop=True)
    except Exception:
        if start_ts is not None and end_ts is not None and not use_vision_first:
            return fetch_binance_vision_funding_rate(symbol, start_ts, end_ts, timeout=timeout)
        raise


def fetch_fear_greed_index(limit: int = 1500, timeout: int = 15) -> pd.DataFrame:
    """Fetch daily Crypto Fear & Greed Index from Alternative.me public API."""
    url = "https://api.alternative.me/fng/"
    resp = requests.get(url, params={"limit": limit, "format": "json"}, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json().get("data", [])
    if not payload:
        raise RuntimeError("Empty Fear & Greed payload")
    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [int(item["timestamp"]) for item in payload], unit="s", utc=True
            ),
            "fear_greed": [float(item["value"]) for item in payload],
        }
    )
    # Shift daily index forward by 1 day so intraday candles only see already-published values
    out["timestamp"] = out["timestamp"] + pd.Timedelta(days=1)
    return out.dropna().sort_values("timestamp").reset_index(drop=True)


def fetch_macro_indicators(start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
    """Fetch daily macro & crypto-proxy equities (S&P500, NASDAQ, DXY, Gold, VIX, US10Y, Oil, MSTR, COIN)."""
    import yfinance as yf  # type: ignore[import-untyped]

    start_str = (start_ts - pd.Timedelta(days=20)).strftime("%Y-%m-%d")
    end_str = (end_ts + pd.Timedelta(days=2)).strftime("%Y-%m-%d")

    frames: list[pd.Series] = []
    # Single batched yfinance download reduces latency and rate-limit errors vs 9 sequential requests
    tickers_list = list(MACRO_TICKERS.values())
    try:
        batch = yf.download(
            tickers_list,
            start=start_str,
            end=end_str,
            progress=False,
            auto_adjust=True,
            group_by="ticker",
            threads=True,
        )
        if batch is not None and not batch.empty:
            for name, ticker in MACRO_TICKERS.items():
                try:
                    if isinstance(batch.columns, pd.MultiIndex) and ticker in batch.columns.get_level_values(0):
                        close_col = batch[ticker]["Close"]
                    elif "Close" in batch.columns and len(tickers_list) == 1:
                        close_col = batch["Close"]
                    else:
                        continue
                    if isinstance(close_col, pd.DataFrame):
                        close_col = close_col.iloc[:, 0]
                    if close_col.dropna().empty:
                        continue
                    frames.append(close_col.rename(name))
                except Exception:
                    continue
    except Exception as exc:
        logger.warning("Batched macro download failed (%s); falling back to per-ticker fetch.", exc)

    if not frames:
        for name, ticker in MACRO_TICKERS.items():
            try:
                hist = yf.download(ticker, start=start_str, end=end_str, progress=False, auto_adjust=True)
                if hist is None or hist.empty:
                    continue
                close_col = hist["Close"]
                if isinstance(close_col, pd.DataFrame):
                    close_col = close_col.iloc[:, 0]
                frames.append(close_col.rename(name))
            except Exception as exc:
                logger.warning("Macro ticker %s (%s) failed: %s", name, ticker, exc)

    if not frames:
        raise RuntimeError("No macro tickers could be downloaded via yfinance.")

    macro = pd.concat(frames, axis=1).sort_index().ffill()
    idx = pd.to_datetime(macro.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")

    # CRITICAL: Shift daily close forward by 1 day to prevent intraday lookahead leakage
    macro.insert(0, "timestamp", idx + pd.Timedelta(days=1))
    return macro.reset_index(drop=True)


def _fetch_peer_crypto_history(
    peer: str,
    timeframe: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    limit: int,
) -> pd.DataFrame:
    """Fetch peer crypto OHLCV via geo-free Binance Data Vision first, then CCXT/REST."""
    by_year = _months_covering_range(start_ts, end_ts)
    parts: list[pd.DataFrame] = []
    for yr, mlist in sorted(by_year.items()):
        try:
            parts.append(fetch_binance_vision_monthly(symbol=peer, timeframe=timeframe, year=yr, months=sorted(mlist)))
        except Exception:
            continue
    if parts:
        combined = (
            pd.concat(parts, ignore_index=True)
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        # Also append the current incomplete month via live REST/CCXT so test-set cross-asset returns don't freeze at 0!
        if not combined.empty and combined["timestamp"].iloc[-1] < end_ts:
            try:
                recent_peer, r_src = fetch_ohlcv(symbol=peer, timeframe=timeframe, limit=300, source="auto")
                if r_src != "synthetic" and not recent_peer.empty:
                    combined = (
                        pd.concat([combined, recent_peer], ignore_index=True)
                        .drop_duplicates("timestamp")
                        .sort_values("timestamp")
                        .reset_index(drop=True)
                    )
            except Exception:
                pass
        return combined
    peer_df, src = fetch_ohlcv(symbol=peer, timeframe=timeframe, limit=limit, source="auto")
    if src == "synthetic":
        raise RuntimeError("Offline fallback avoided for cross-asset merge")
    return peer_df


def enrich_with_external_sources(
    base_df: pd.DataFrame,
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    include_funding: bool = True,
    include_fear_greed: bool = True,
    include_macro: bool = True,
    include_news: bool = True,
    use_finbert: bool = False,
    cross_symbols: list[str] | None = None,
) -> tuple[pd.DataFrame, EnrichmentReport]:
    """Attach leak-free external features (`feat_ext_*`) to an OHLCV DataFrame."""
    out = base_df.sort_values("timestamp").reset_index(drop=True).copy()
    report = EnrichmentReport()

    if out.empty:
        return out, report

    start_ts = out["timestamp"].iloc[0]
    end_ts = out["timestamp"].iloc[-1]
    bpd = {"1m": 1440, "5m": 288, "15m": 96, "30m": 48, "1h": 24, "4h": 6, "1d": 1}.get(timeframe, 24)
    bars_1d = max(1, bpd)
    bars_7d = max(2, bpd * 7)

    # 1. Binance Futures Funding Rate (REST first for live, Data Vision for >90d history)
    if include_funding:
        try:
            fr = fetch_binance_funding_rate(symbol=symbol, start_ts=start_ts, end_ts=end_ts)
            out = pd.merge_asof(out, fr, on="timestamp", direction="backward")
            out["feat_ext_funding_bps"] = (out["funding_rate"].ffill().fillna(0.0) * 10000.0).clip(-50.0, 50.0)
            out["feat_ext_funding_ma24"] = out["feat_ext_funding_bps"].rolling(bars_1d, min_periods=1).mean()
            out["feat_ext_funding_ma168"] = out["feat_ext_funding_bps"].rolling(bars_7d, min_periods=1).mean()
            report.sources_used.append("binance_futures_funding")
            report.added_features.extend(["feat_ext_funding_bps", "feat_ext_funding_ma24", "feat_ext_funding_ma168"])
        except Exception as exc:
            report.sources_failed["binance_futures_funding"] = str(exc)

    # 2. Crypto Fear & Greed Index (15-min cached)
    if include_fear_greed:
        try:
            fg = _cache_get("fear_greed")
            if fg is None:
                fg = _cache_set("fear_greed", fetch_fear_greed_index(limit=1500))
            out = pd.merge_asof(out, fg, on="timestamp", direction="backward")
            out["feat_ext_fear_greed"] = (out["fear_greed"].ffill().fillna(50.0) - 50.0) / 50.0
            out["feat_ext_fear_greed_chg7d"] = out["feat_ext_fear_greed"].diff(bars_7d).fillna(0.0)
            report.sources_used.append("fear_greed_index")
            report.added_features.extend(["feat_ext_fear_greed", "feat_ext_fear_greed_chg7d"])
        except Exception as exc:
            report.sources_failed["fear_greed_index"] = str(exc)

    # 3. Extended Traditional Macro & Crypto Equities (15-min cached)
    if include_macro:
        try:
            macro_key = f"macro:{start_ts.strftime('%Y-%m-%d')}:{end_ts.strftime('%Y-%m-%d')}"
            macro = _cache_get(macro_key)
            if macro is None:
                macro = _cache_set(macro_key, fetch_macro_indicators(start_ts=start_ts, end_ts=end_ts))
            macro_feats = pd.DataFrame({"timestamp": macro["timestamp"]})
            new_cols: list[str] = []
            for name in MACRO_TICKERS:
                if name not in macro.columns:
                    continue
                if name == "vix":
                    col = "feat_ext_vix_norm"
                    macro_feats[col] = (macro[name] - 20.0) / 10.0
                    new_cols.append(col)
                elif name == "us10y":
                    col = "feat_ext_us10y_chg5d"
                    macro_feats[col] = macro[name].diff(5).fillna(0.0)
                    new_cols.append(col)
                else:
                    col1 = f"feat_ext_{name}_ret1d"
                    col5 = f"feat_ext_{name}_ret5d"
                    log_s = np.log(macro[name].clip(lower=1e-6))
                    macro_feats[col1] = log_s.diff(1).fillna(0.0)
                    macro_feats[col5] = log_s.diff(5).fillna(0.0)
                    new_cols.extend([col1, col5])
            if new_cols:
                out = pd.merge_asof(out, macro_feats, on="timestamp", direction="backward")
                for col in new_cols:
                    out[col] = out[col].ffill().fillna(0.0)
                report.sources_used.append("yfinance_macro_extended")
                report.added_features.extend(new_cols)
        except Exception as exc:
            report.sources_failed["yfinance_macro_extended"] = str(exc)

    # 4. Cross-Asset Crypto Momentum (15-min cached per peer + latest candle timestamp)
    breadth_cols: list[str] = []
    base_log = np.log(out["close"].clip(lower=1e-9))
    end_key = end_ts.strftime("%Y%m%d%H%M")
    for peer in cross_symbols or []:
        slug = peer.split("/")[0].lower()
        ret1_col = f"feat_ext_{slug}_log_ret_1"
        ret24_col = f"feat_ext_{slug}_log_ret_24"
        rel_col = f"feat_ext_rel_{slug}_24h"
        if peer.upper() == symbol.upper():
            # Keep consistent market-factor columns even when scanning a peer itself
            out[ret1_col] = base_log.diff(1).fillna(0.0)
            out[ret24_col] = base_log.diff(bars_1d).fillna(0.0)
            out[rel_col] = 0.0
            breadth_cols.append(ret24_col)
            report.added_features.extend([ret1_col, ret24_col, rel_col])
            continue
        try:
            peer_key = f"peer:{peer}:{timeframe}:{len(out)}:{end_key}"
            peer_df = _cache_get(peer_key)
            if peer_df is None:
                peer_df = _cache_set(
                    peer_key,
                    _fetch_peer_crypto_history(
                        peer=peer, timeframe=timeframe, start_ts=start_ts, end_ts=end_ts, limit=len(out)
                    ),
                )
            peer_sub = pd.DataFrame(
                {
                    "timestamp": peer_df["timestamp"],
                    f"peer_{slug}_close": peer_df["close"],
                }
            )
            out = pd.merge_asof(out, peer_sub, on="timestamp", direction="backward")
            peer_log = np.log(out[f"peer_{slug}_close"].ffill().clip(lower=1e-9))
            out[ret1_col] = peer_log.diff(1).fillna(0.0)
            out[ret24_col] = peer_log.diff(bars_1d).fillna(0.0)
            out[rel_col] = (base_log.diff(bars_1d) - peer_log.diff(bars_1d)).fillna(0.0)
            breadth_cols.append(ret24_col)
            report.sources_used.append(f"cross_crypto:{peer}")
            report.added_features.extend([ret1_col, ret24_col, rel_col])
        except Exception as exc:
            report.sources_failed[f"cross_crypto:{peer}"] = str(exc)

    # Market breadth index: average 24h return across major altcoins
    if breadth_cols:
        out["feat_ext_altcoin_breadth_24h"] = out[breadth_cols].mean(axis=1)
        report.added_features.append("feat_ext_altcoin_breadth_24h")

    # 5. Crypto News RSS + FinBERT / Lexicon Sentiment (15-min cached)
    if include_news:
        try:
            news_key = f"news:{use_finbert}"
            news_res = _cache_get(news_key)
            if news_res is None:
                news_res = _cache_set(news_key, fetch_crypto_news_rss(use_finbert=use_finbert))
            if not news_res.articles.empty:
                out = merge_news_sentiment_asof(out, news_res.articles, symbol=symbol)
                report.sources_used.append(f"crypto_news_{news_res.scorer_used}")
                report.added_features.extend(
                    [
                        "feat_ext_news_sent_24h",
                        "feat_ext_news_sent_4h",
                        "feat_ext_news_shock",
                        "feat_ext_news_volume_4h",
                        "feat_ext_coin_news_sent",
                    ]
                )
        except Exception as exc:
            report.sources_failed["crypto_news"] = str(exc)

    return out, report
