"""Crypto & macro news sentiment fetcher (RSS feeds + FinBERT GPU / lightweight lexicon fallback)."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

DEFAULT_CRYPTO_RSS_FEEDS: list[tuple[str, str]] = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
    ("BitcoinMagazine", "https://bitcoinmagazine.com/.rss/full/"),
]

# Coin keyword aliases for asset-specific breaking news sentiment
COIN_KEYWORDS: dict[str, set[str]] = {
    "BTC": {"btc", "bitcoin"},
    "ETH": {"eth", "ethereum", "ether"},
    "SOL": {"sol", "solana"},
    "BNB": {"bnb", "binance"},
    "XRP": {"xrp", "ripple"},
    "AVAX": {"avax", "avalanche"},
    "ADA": {"ada", "cardano"},
    "DOGE": {"doge", "dogecoin"},
    "LINK": {"link", "chainlink"},
    "SUI": {"sui"},
    "DOT": {"dot", "polkadot"},
    "LTC": {"ltc", "litecoin"},
    "UNI": {"uni", "uniswap"},
    "ATOM": {"atom", "cosmos"},
    "NEAR": {"near"},
    "APT": {"apt", "aptos"},
    "ARB": {"arb", "arbitrum"},
    "OP": {"op", "optimism"},
    "FIL": {"fil", "filecoin"},
    "INJ": {"inj", "injective"},
}

# Lightweight zero-dependency financial/crypto + Turkish KAP disclosure lexicon
BULLISH_WORDS: set[str] = {
    "surge", "surges", "rally", "rallies", "bull", "bullish", "breakout", "gain", "gains",
    "soar", "soars", "record", "high", "ath", "approval", "approved", "inflow",
    "inflows", "adoption", "institutional", "upgrade", "partnership", "rebound", "growth",
    "accumulate", "accumulation", "buy", "outperform", "recover", "recovery", "boost",
    "listing", "listed", "launch", "launched", "burn", "staking", "treasury",
    # Turkish KAP / BIST positive corporate disclosure terms
    "ihale", "sözleşme", "sozlesme", "anlaşma", "anlasma", "temettü", "temettu",
    "bedelsiz", "kar", "kâr", "artış", "artis", "büyüme", "buyume", "teşvik", "tesvik",
    "geri-alim", "gerialım", "yatırım", "yatirim", "onay", "onaylandı", "rekor", "kazanç",
}
BEARISH_WORDS: set[str] = {
    "crash", "crashes", "plunge", "plunges", "bear", "bearish", "drop", "drops", "fall",
    "falls", "slump", "hack", "hacked", "exploit", "lawsuit", "sues", "sued", "ban", "banned",
    "outflow", "outflows", "liquidation", "liquidations", "bankruptcy", "collapse",
    "fraud", "warning", "selloff", "sell-off", "dump", "decline", "fear", "recession",
    "inflation", "hawkish", "downgrade", "fine", "fined", "default", "rejected", "reject",
    "delist", "delisted", "delisting", "insolvent", "freeze", "frozen", "halted",
    # Turkish KAP / BIST negative corporate disclosure terms
    "zarar", "dava", "ceza", "iptal", "iflas", "konkordato", "durdurma", "durduruldu",
    "düşüş", "dusus", "azalış", "azalis", "uyarı", "uyari", "soruşturma", "sorusturma",
    "red", "reddedildi", "fesih", "feshedildi", "borç", "borc", "kayıp", "kayip",
}
NEGATION_WORDS: set[str] = {
    "not", "no", "never", "without", "unlikely", "fails", "failed", "denies", "denied", "against",
    "değil", "degil", "yok", "olmadı", "olmadi",
}
POST_NEGATION_WORDS: set[str] = {
    "rejected", "reject", "denied", "fails", "failed", "halted", "canceled", "cancelled", "delayed",
    "iptal", "reddedildi", "durduruldu", "ertelendi", "feshedildi",
}
_FINBERT_CACHE: dict[str, Any] = {}


@dataclass
class NewsSentimentResult:
    articles: pd.DataFrame
    scorer_used: str
    mean_score: float


def score_text_lexicon(text: str) -> float:
    """Fast negation-aware rule-based financial/crypto/KAP sentiment score in [-1.0, +1.0]."""
    tokens = re.findall(r"[a-zA-Z0-9çğıöşüÇĞİÖŞÜ\-]+", text.lower())
    if not tokens:
        return 0.0
    pos = 0
    neg = 0
    for idx, tok in enumerate(tokens):
        # Flip polarity if preceded within 2 tokens by a negation word (e.g. "not bullish")
        # or followed immediately by a rejection word (e.g. "approval rejected")
        prev_window = tokens[max(0, idx - 2) : idx]
        next_window = tokens[idx + 1 : idx + 2]
        negated = any(w in NEGATION_WORDS for w in prev_window) or any(w in POST_NEGATION_WORDS for w in next_window)
        if tok in BULLISH_WORDS:
            if negated:
                neg += 1
            else:
                pos += 1
        elif tok in BEARISH_WORDS:
            if negated and tok not in POST_NEGATION_WORDS:
                pos += 1
            else:
                neg += 1
    total = pos + neg
    if total == 0:
        return 0.0
    return float(np.clip((pos - neg) / total, -1.0, 1.0))


def score_texts_finbert(texts: list[str]) -> list[float]:
    """Score headlines with ProsusAI/finbert on GPU/CPU (cached singleton to avoid reloading 438MB)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore[import-untyped]

    model_name = "ProsusAI/finbert"
    device = 0 if torch.cuda.is_available() else -1
    if "model" not in _FINBERT_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        if device == 0:
            model = model.to("cuda")
        model.eval()
        _FINBERT_CACHE["tokenizer"] = tokenizer
        _FINBERT_CACHE["model"] = model
        _FINBERT_CACHE["device"] = device

    tokenizer = _FINBERT_CACHE["tokenizer"]
    model = _FINBERT_CACHE["model"]
    device = _FINBERT_CACHE["device"]

    scores: list[float] = []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            if device == 0:
                enc = {k: v.to("cuda") for k, v in enc.items()}
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
            # ProsusAI/finbert label order: [positive, negative, neutral]
            for p in probs:
                scores.append(float(p[0] - p[1]))
    return scores


def fetch_crypto_news_rss(
    feeds: list[tuple[str, str]] | None = None,
    max_per_feed: int = 25,
    timeout: int = 12,
    use_finbert: bool = False,
) -> NewsSentimentResult:
    """Fetch recent crypto news headlines from public RSS feeds and compute sentiment scores."""
    feeds = feeds or DEFAULT_CRYPTO_RSS_FEEDS
    rows: list[dict[str, Any]] = []
    headers = {"User-Agent": "AlSatBotu/1.0 (+crypto-research)"}

    for source_name, url in feeds:
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            items = root.findall(".//item")[:max_per_feed]
            if not items:
                # Support Atom <entry> feeds as fallback
                items = root.findall(".//{http://www.w3.org/2005/Atom}entry")[:max_per_feed]
            for item in items:
                title = (
                    item.findtext("title")
                    or item.findtext("{http://www.w3.org/2005/Atom}title")
                    or ""
                ).strip()
                pub = (
                    item.findtext("pubDate")
                    or item.findtext("{http://www.w3.org/2005/Atom}updated")
                    or item.findtext("{http://www.w3.org/2005/Atom}published")
                    or ""
                ).strip()
                link = (
                    item.findtext("link")
                    or item.findtext("{http://www.w3.org/2005/Atom}link")
                    or ""
                ).strip()
                if not title or not pub:
                    continue
                try:
                    dt = parsedate_to_datetime(pub)
                    ts = pd.Timestamp(dt).tz_convert("UTC") if dt.tzinfo else pd.Timestamp(dt, tz="UTC")
                except Exception:
                    try:
                        ts = pd.Timestamp(pub)
                        ts = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
                    except Exception:
                        # Skip articles with unparseable timestamps rather than faking "breaking news now"
                        continue
                rows.append({"timestamp": ts, "source": source_name, "title": title, "link": link})
        except Exception as exc:
            logger.warning("RSS feed %s failed: %s", source_name, exc)

    if not rows:
        empty = pd.DataFrame(columns=["timestamp", "source", "title", "link", "sentiment"])
        return NewsSentimentResult(articles=empty, scorer_used="none", mean_score=0.0)

    df = pd.DataFrame(rows).drop_duplicates(subset=["title"]).sort_values("timestamp").reset_index(drop=True)
    titles = df["title"].tolist()

    scorer_used = "lexicon"
    if use_finbert:
        try:
            df["sentiment"] = score_texts_finbert(titles)
            scorer_used = "finbert"
        except Exception as exc:
            logger.warning("FinBERT unavailable (%s); falling back to lexicon scorer.", exc)
            df["sentiment"] = [score_text_lexicon(t) for t in titles]
    else:
        df["sentiment"] = [score_text_lexicon(t) for t in titles]

    mean_score = float(df["sentiment"].mean()) if len(df) else 0.0
    return NewsSentimentResult(articles=df, scorer_used=scorer_used, mean_score=mean_score)


def merge_news_sentiment_asof(
    ohlcv_df: pd.DataFrame,
    articles_df: pd.DataFrame,
    symbol: str | None = None,
) -> pd.DataFrame:
    """Attach strictly backward-looking news sentiment, breaking-news shock, volume burst,
    and optional coin-specific sentiment (`feat_ext_news_*`) to OHLCV."""
    out = ohlcv_df.sort_values("timestamp").reset_index(drop=True).copy()
    if articles_df.empty:
        out["feat_ext_news_sent_24h"] = 0.0
        out["feat_ext_news_sent_4h"] = 0.0
        out["feat_ext_news_shock"] = 0.0
        out["feat_ext_news_volume_4h"] = 0.0
        out["feat_ext_coin_news_sent"] = 0.0
        return out

    idx_df = articles_df.set_index("timestamp").sort_index()
    sent_1h = idx_df["sentiment"].resample("1h").mean()
    cnt_1h = idx_df["sentiment"].resample("1h").count().fillna(0.0)

    hourly = pd.DataFrame(
        {
            "timestamp": sent_1h.index,
            "feat_ext_news_sent_24h": sent_1h.rolling(24, min_periods=1).mean().to_numpy(),
            "feat_ext_news_sent_4h": sent_1h.rolling(4, min_periods=1).mean().to_numpy(),
            "feat_ext_news_volume_4h": np.log1p(cnt_1h.rolling(4, min_periods=1).sum().to_numpy()),
        }
    )
    hourly["feat_ext_news_shock"] = (
        hourly["feat_ext_news_sent_4h"].fillna(0.0) - hourly["feat_ext_news_sent_24h"].fillna(0.0)
    )

    out = pd.merge_asof(
        out,
        hourly,
        on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta("24h"),
    )
    for col in ("feat_ext_news_sent_24h", "feat_ext_news_sent_4h", "feat_ext_news_shock", "feat_ext_news_volume_4h"):
        out[col] = out[col].fillna(0.0)

    # Asset-specific breaking news sentiment (e.g. headlines mentioning SOL/Solana, BNB/Binance, BTC/Bitcoin)
    out["feat_ext_coin_news_sent"] = 0.0
    if symbol and "title" in articles_df.columns:
        base_coin = symbol.split("/")[0].upper()
        kws = COIN_KEYWORDS.get(base_coin, {base_coin.lower()})
        mask = articles_df["title"].astype(str).str.lower().apply(
            lambda t: any(re.search(rf"\b{re.escape(kw)}\b", t) for kw in kws)
        )
        coin_articles = articles_df[mask]
        if not coin_articles.empty:
            coin_hourly = (
                coin_articles.set_index("timestamp")["sentiment"]
                .resample("1h")
                .mean()
                .rolling(12, min_periods=1)
                .mean()
                .reset_index()
                .rename(columns={"sentiment": "_coin_sent"})
            )
            out = pd.merge_asof(
                out,
                coin_hourly,
                on="timestamp",
                direction="backward",
                tolerance=pd.Timedelta("24h"),
            )
            out["feat_ext_coin_news_sent"] = out["_coin_sent"].fillna(0.0)
            out = out.drop(columns=["_coin_sent"])

    return out
