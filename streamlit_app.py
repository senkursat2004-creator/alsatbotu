"""AlSatBotu Streamlit multi-page dashboard entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.config import load_settings
from alsatbotu.data import enrich_with_external_sources, fetch_ohlcv, save_ohlcv
from alsatbotu.features import add_technical_features


st.set_page_config(
    page_title="AlSatBotu — Kripto Algo-Trading",
    page_icon=":material/candlestick_chart:",
    layout="wide",
)

# Initialize shared session state in one place
if "settings" not in st.session_state:
    st.session_state.settings = load_settings()
if "training_result" not in st.session_state:
    st.session_state.training_result = None
if "backtest_result" not in st.session_state:
    st.session_state.backtest_result = None
if "enrichment_sources" not in st.session_state:
    st.session_state.enrichment_sources = []


@st.cache_data(ttl="5m", max_entries=16, show_spinner="Piyasa verisi yükleniyor...")
def load_market_data(symbol: str, timeframe: str, limit: int, source: str, use_external: bool):
    settings = load_settings()
    raw_df, actual_source = fetch_ohlcv(
        symbol=symbol,
        timeframe=timeframe,
        limit=limit,
        source=source,
        exchange_id=settings.data.exchange,
        seed=settings.model.random_state,
    )
    save_ohlcv(raw_df, settings.resolve_path(settings.data.data_dir), symbol, timeframe)

    work_df = raw_df
    ext_sources: list[str] = []
    if use_external and actual_source != "synthetic":
        work_df, report = enrich_with_external_sources(
            base_df=raw_df,
            symbol=symbol,
            timeframe=timeframe,
            include_funding=True,
            include_fear_greed=True,
            include_macro=True,
            include_news=True,
            cross_symbols=["ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"],
        )
        ext_sources = report.sources_used

    featured_df = add_technical_features(work_df, settings.features, timeframe=timeframe)
    return raw_df, featured_df, actual_source, ext_sources


with st.sidebar:
    st.markdown("### :material/candlestick_chart: AlSatBotu")
    st.caption("Kripto finansal tahmin ve algo-trading boru hattı")

    symbol = st.selectbox(
        "Parite",
        options=["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "AVAX/USDT"],
        index=0,
        key="selected_symbol",
    )
    timeframe = st.segmented_control(
        "Zaman dilimi",
        options=["15m", "1h", "4h"],
        default="4h",
        key="selected_timeframe",
    )
    if timeframe is None:
        timeframe = "4h"

    limit_candles = st.slider(
        "Mum sayısı",
        min_value=500,
        max_value=3000,
        value=1500,
        step=250,
        key="selected_limit",
    )
    data_source = st.segmented_control(
        "Veri kaynağı",
        options=["auto", "synthetic"],
        format_func=lambda x: "Canlı / Otomatik" if x == "auto" else "Sentetik (Çevrimdışı)",
        default="auto",
        key="selected_source",
    )
    if data_source is None:
        data_source = "auto"

    use_external = st.toggle(
        "Çoklu dış veri (Futures + Makro + Fear&Greed)",
        value=True,
        key="selected_external",
        help="Binance Futures Funding Rate, Fear & Greed, S&P500/NASDAQ/DXY/VIX ve çapraz kripto sinyallerini ekler.",
    )

    if st.button("Veriyi yenile", icon=":material/refresh:", width="stretch", key="refresh_data_btn"):
        load_market_data.clear()

raw_df, featured_df, actual_source, ext_sources = load_market_data(
    symbol, timeframe, limit_candles, data_source, use_external
)
st.session_state.raw_df = raw_df
st.session_state.featured_df = featured_df
st.session_state.actual_source = actual_source
st.session_state.enrichment_sources = ext_sources
st.session_state.settings.data.symbol = symbol
st.session_state.settings.data.timeframe = timeframe
st.session_state.settings.data.limit_candles = limit_candles
st.session_state.settings.data.external.enabled = use_external

pages = [
    st.Page("app_pages/overview.py", title="Piyasa ve indikatörler", icon=":material/show_chart:", default=True),
    st.Page("app_pages/training.py", title="Model eğitimi ve Colab", icon=":material/model_training:"),
    st.Page("app_pages/backtest.py", title="Backtest simülasyonu", icon=":material/history:"),
    st.Page("app_pages/paper_trading.py", title="Paper trading", icon=":material/account_balance_wallet:"),
]
nav = st.navigation(pages)
nav.run()
