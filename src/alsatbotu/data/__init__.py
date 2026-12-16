"""Data collection, multi-source enrichment, and local storage modules."""

from .fetcher import (
    fetch_binance_rest_ohlcv,
    fetch_binance_vision_monthly,
    fetch_ccxt_ohlcv,
    fetch_ohlcv,
    generate_synthetic_ohlcv,
)
from .multi_source import (
    EnrichmentReport,
    enrich_with_external_sources,
    fetch_binance_funding_rate,
    fetch_fear_greed_index,
    fetch_macro_indicators,
)
from .sentiment import (
    NewsSentimentResult,
    fetch_crypto_news_rss,
    merge_news_sentiment_asof,
    score_text_lexicon,
)
from .storage import load_ohlcv, save_ohlcv

__all__ = [
    "EnrichmentReport",
    "NewsSentimentResult",
    "enrich_with_external_sources",
    "fetch_binance_funding_rate",
    "fetch_binance_rest_ohlcv",
    "fetch_binance_vision_monthly",
    "fetch_ccxt_ohlcv",
    "fetch_crypto_news_rss",
    "fetch_fear_greed_index",
    "fetch_macro_indicators",
    "fetch_ohlcv",
    "generate_synthetic_ohlcv",
    "load_ohlcv",
    "merge_news_sentiment_asof",
    "save_ohlcv",
    "score_text_lexicon",
]
