"""Live-only execution & portfolio guards: candidate ranking, correlation gate, spread/funding gate, intrabar range.

These guards rely on order-book / perp-funding / sub-candle data that the historical 4h backtest
does not have, so they are applied only in the live bot (documented exception to backtest parity).
All network helpers are fail-open: on any error they return None and never block a trade.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np

from alsatbotu.config import RiskConfig

logger = logging.getLogger(__name__)

SPOT_MIRRORS = (
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
)
FUTURES_BASE = "https://fapi.binance.com"


def _binance_symbol(symbol: str) -> str:
    return symbol.replace("/", "").replace(":USDT", "").upper()


def candidate_score(
    probs: Sequence[float],
    side: str,
    ext_atr: float | None = None,
) -> float:
    """Composite ranking score: confidence boosted by directional edge, penalized by over-extension.

    edge = p(side) - max(p(other side), p(hold)); score = conf * (1 + edge) - 0.02 * max(0, |ext_atr| - 1).
    """
    p_sell, p_hold, p_buy = float(probs[0]), float(probs[1]), float(probs[2])
    if side == "LONG":
        conf, other = p_buy, max(p_sell, p_hold)
    elif side == "SHORT":
        conf, other = p_sell, max(p_buy, p_hold)
    else:
        return 0.0
    edge = conf - other
    score = conf * (1.0 + edge)
    if ext_atr is not None and math.isfinite(float(ext_atr)):
        score -= 0.02 * max(0.0, abs(float(ext_atr)) - 1.0)
    return float(score)


def max_correlation_with(candidate_returns: Sequence[float] | None, others: list[Sequence[float]]) -> float:
    """Max Pearson correlation between candidate returns and each series in `others` (aligned on tail)."""
    if candidate_returns is None or len(candidate_returns) < 10 or not others:
        return 0.0
    cand = np.asarray(candidate_returns, dtype=float)
    best = 0.0
    for other in others:
        if other is None or len(other) < 10:
            continue
        o = np.asarray(other, dtype=float)
        n = min(len(cand), len(o))
        a, b = cand[-n:], o[-n:]
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() < 10 or np.std(a[mask]) < 1e-12 or np.std(b[mask]) < 1e-12:
            continue
        corr = float(np.corrcoef(a[mask], b[mask])[0, 1])
        if math.isfinite(corr):
            best = max(best, corr)
    return best


def execution_block_reason(
    side: str,
    cfg: RiskConfig,
    spread_pct: float | None = None,
    funding_rate: float | None = None,
) -> str | None:
    """Block entries with too-wide spreads or when funding shows the chosen side is overcrowded."""
    if cfg.max_spread_pct > 0 and spread_pct is not None and spread_pct > cfg.max_spread_pct:
        return "FILTERED_BY_SPREAD"
    if cfg.max_abs_funding_rate > 0 and funding_rate is not None:
        if side == "LONG" and funding_rate > cfg.max_abs_funding_rate:
            return "FILTERED_BY_FUNDING"
        if side == "SHORT" and funding_rate < -cfg.max_abs_funding_rate:
            return "FILTERED_BY_FUNDING"
    return None


def fetch_spread_pct(symbol: str, timeout: float = 5.0) -> float | None:
    """Current best bid/ask spread as a fraction of mid price (fail-open None)."""
    try:
        import requests
    except Exception:
        return None
    sym = _binance_symbol(symbol)
    for base in SPOT_MIRRORS:
        try:
            r = requests.get(f"{base}/api/v3/ticker/bookTicker", params={"symbol": sym}, timeout=timeout)
            if r.status_code != 200:
                continue
            d = r.json()
            bid, ask = float(d["bidPrice"]), float(d["askPrice"])
            if bid <= 0 or ask <= 0:
                return None
            mid = (bid + ask) / 2.0
            return (ask - bid) / mid
        except Exception:
            continue
    return None


def fetch_funding_rate(symbol: str, timeout: float = 5.0) -> float | None:
    """Latest perpetual futures funding rate (fail-open None, e.g. geo-blocked runners)."""
    try:
        import requests

        r = requests.get(
            f"{FUTURES_BASE}/fapi/v1/premiumIndex", params={"symbol": _binance_symbol(symbol)}, timeout=timeout
        )
        if r.status_code != 200:
            return None
        return float(r.json()["lastFundingRate"])
    except Exception:
        return None


def _parse_ms(ts: Any) -> int | None:
    if ts is None:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except Exception:
        return None


def intrabar_range_from_klines(
    klines: list[list[Any]],
    entry_time: Any,
    checked_until: Any = None,
) -> tuple[float | None, float | None]:
    """Extreme high/low from 5m klines that opened after entry and closed after the last check."""
    entry_ms = _parse_ms(entry_time)
    check_ms = _parse_ms(checked_until)
    highs: list[float] = []
    lows: list[float] = []
    for k in klines:
        try:
            open_ms, high, low, close_ms = int(k[0]), float(k[2]), float(k[3]), int(k[6])
        except (IndexError, TypeError, ValueError):
            continue
        if entry_ms is not None and open_ms < entry_ms:
            continue
        if check_ms is not None and close_ms <= check_ms:
            continue
        highs.append(high)
        lows.append(low)
    if not highs:
        return None, None
    return max(highs), min(lows)


def fetch_intrabar_range(
    symbol: str,
    entry_time: Any,
    checked_until: Any = None,
    interval: str = "5m",
    limit: int = 72,
    timeout: float = 5.0,
) -> tuple[float | None, float | None]:
    """Fetch recent sub-candle klines and return (high, low) since max(entry, last check). Fail-open."""
    try:
        import requests
    except Exception:
        return None, None
    sym = _binance_symbol(symbol)
    for base in SPOT_MIRRORS:
        try:
            r = requests.get(
                f"{base}/api/v3/klines",
                params={"symbol": sym, "interval": interval, "limit": limit},
                timeout=timeout,
            )
            if r.status_code != 200:
                continue
            return intrabar_range_from_klines(r.json(), entry_time, checked_until)
        except Exception:
            continue
    return None, None
