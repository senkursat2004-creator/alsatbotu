"""Market overview, candlestick chart, and technical indicators page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

featured_df: pd.DataFrame = st.session_state.featured_df
symbol: str = st.session_state.settings.data.symbol
timeframe: str = st.session_state.settings.data.timeframe
actual_source: str = st.session_state.actual_source

st.title(f"Piyasa özeti — {symbol} ({timeframe})")
st.caption(f"Aktif veri kaynağı: {actual_source} · Toplam mum: {len(featured_df):,}")

if len(featured_df) < 2:
    st.warning("Grafik ve metrikleri göstermek için en az 2 mum verisi gerekiyor.", title="Yetersiz veri")
    st.stop()

latest = featured_df.iloc[-1]
prev = featured_df.iloc[-2]
price_change_pct = (latest["close"] / prev["close"] - 1.0) * 100.0
price_dec = 5 if float(latest["close"]) < 1.0 else (4 if float(latest["close"]) < 10.0 else 2)
recent_closes = featured_df["close"].tail(24).round(price_dec).tolist()
recent_rsi = featured_df["rsi"].tail(24).round(2).tolist()

with st.container(horizontal=True):
    st.metric(
        "Son fiyat",
        f"${latest['close']:,.{price_dec}f}",
        f"{price_change_pct:+.2f}%",
        border=True,
        chart_data=recent_closes,
        chart_type="line",
    )
    st.metric(
        "RSI (14)",
        f"{latest['rsi']:.1f}",
        f"{latest['rsi'] - prev['rsi']:+.1f}",
        border=True,
        chart_data=recent_rsi,
        chart_type="line",
    )
    st.metric(
        "ATR volatilite (%)",
        f"{latest['feat_atr_pct'] * 100:.2f}%",
        f"{(latest['feat_atr_pct'] - prev['feat_atr_pct']) * 100:+.2f}%",
        border=True,
    )
    st.metric(
        "Bollinger genişliği",
        f"{latest['feat_bb_width'] * 100:.2f}%",
        f"{(latest['feat_bb_width'] - prev['feat_bb_width']) * 100:+.2f}%",
        border=True,
    )

# Candlestick + EMA overlay chart using native ECharts
chart_df = featured_df.tail(200).copy()
chart_df["time_str"] = chart_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
candle_source = chart_df[["time_str", "open", "close", "low", "high", "ema_9", "ema_21", "ema_50"]].round(price_dec)

with st.container(border=True):
    st.subheader("Mum grafiği ve EMA trendleri (son 200 mum)")
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {"top": 0},
            "grid": {"left": "6%", "right": "3%", "top": "12%", "bottom": "18%"},
            "dataset": {"source": candle_source},
            "xAxis": {"type": "category", "boundaryGap": True},
            "yAxis": {"type": "value", "scale": True},
            "dataZoom": [{"type": "inside", "start": 40, "end": 100}, {"type": "slider", "start": 40, "end": 100}],
            "series": [
                {
                    "name": symbol,
                    "type": "candlestick",
                    "encode": {"x": "time_str", "y": ["open", "close", "low", "high"]},
                },
                {
                    "name": "EMA 9",
                    "type": "line",
                    "showSymbol": False,
                    "encode": {"x": "time_str", "y": "ema_9"},
                },
                {
                    "name": "EMA 21",
                    "type": "line",
                    "showSymbol": False,
                    "encode": {"x": "time_str", "y": "ema_21"},
                },
                {
                    "name": "EMA 50",
                    "type": "line",
                    "showSymbol": False,
                    "encode": {"x": "time_str", "y": "ema_50"},
                },
            ],
        },
        height=440,
        alt=f"{symbol} mum grafiği ve EMA 9, 21, 50 trend çizgileri",
    )

col1, col2 = st.columns(2)
with col1:
    with st.container(border=True):
        st.subheader("RSI (14) momentum")
        rsi_df = chart_df[["time_str", "rsi"]].round(2)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "8%", "right": "4%", "top": "10%", "bottom": "14%"},
                "dataset": {"source": rsi_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 0, "max": 100},
                "series": [
                    {
                        "name": "RSI",
                        "type": "line",
                        "showSymbol": False,
                        "encode": {"x": "time_str", "y": "rsi"},
                        "markLine": {
                            "silent": True,
                            "data": [{"yAxis": 70}, {"yAxis": 30}],
                        },
                    }
                ],
            },
            height=260,
            alt="RSI 14 momentum grafiği, 30 ve 70 eşik çizgileriyle",
        )

with col2:
    with st.container(border=True):
        st.subheader("MACD histogram")
        macd_df = chart_df[["time_str", "macd_line", "macd_signal", "macd_hist"]].round(4)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 0},
                "grid": {"left": "8%", "right": "4%", "top": "14%", "bottom": "14%"},
                "dataset": {"source": macd_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "scale": True},
                "series": [
                    {
                        "name": "MACD",
                        "type": "line",
                        "showSymbol": False,
                        "encode": {"x": "time_str", "y": "macd_line"},
                    },
                    {
                        "name": "Sinyal",
                        "type": "line",
                        "showSymbol": False,
                        "encode": {"x": "time_str", "y": "macd_signal"},
                    },
                    {
                        "name": "Histogram",
                        "type": "bar",
                        "encode": {"x": "time_str", "y": "macd_hist"},
                    },
                ],
            },
            height=260,
            alt="MACD çizgisi, sinyal çizgisi ve histogram grafiği",
        )

with st.container(border=True):
    st.subheader("Son hesaplanan özellikler")
    preview_cols = ["timestamp", "open", "high", "low", "close", "volume", "rsi", "feat_log_ret_1", "feat_atr_pct", "feat_bb_width"]
    st.dataframe(
        featured_df[preview_cols].tail(20).iloc[::-1],
        hide_index=True,
        width="stretch",
        alt="Son 20 muma ait OHLCV ve teknik indikatör tablosu",
    )

news_exp = st.expander("Canlı kripto haber duygu analizi (RSS)", icon=":material/newspaper:", on_change="rerun")
if news_exp.open:
    with news_exp:
        from alsatbotu.data import fetch_crypto_news_rss

        with st.spinner("Kripto haber başlıkları çekiliyor ve puanlanıyor..."):
            news_res = fetch_crypto_news_rss(max_per_feed=10, use_finbert=False)
        if news_res.articles.empty:
            st.info("Çevrimdışı ortam veya RSS erişim kısıtı nedeniyle haber alınamadı.", title="Haber akışı yok")
        else:
            sentiment_label = "Pozitif" if news_res.mean_score > 0.05 else ("Negatif" if news_res.mean_score < -0.05 else "Nötr")
            st.metric("Ortalama haber duygusu", f"{news_res.mean_score:+.2f} ({sentiment_label})", border=True)
            st.dataframe(
                news_res.articles[["timestamp", "source", "title", "sentiment"]].iloc[::-1],
                hide_index=True,
                width="stretch",
                alt="Son kripto haberleri ve duygu skorları",
            )
