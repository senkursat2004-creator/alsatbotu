"""Paper trading virtual wallet and 7/24 autonomous bot monitor page."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from alsatbotu.analytics import summarize_signals, summarize_trades
from alsatbotu.config import Settings
from alsatbotu.features import get_feature_columns
from alsatbotu.models import load_trained_artifact
from alsatbotu.trading import PaperTradingEngine


def _round_p(val: float) -> float:
    if val < 0.01:
        return round(val, 7)
    if val < 1.0:
        return round(val, 5)
    if val < 10.0:
        return round(val, 4)
    return round(val, 2)

settings: Settings = st.session_state.settings
featured_df: pd.DataFrame = st.session_state.featured_df
reports_dir = settings.resolve_path(settings.data.reports_dir)
wallet_path = reports_dir / "paper_wallet.json"
status_path = reports_dir / "bot_status.json"

st.title("Paper trading (sanal cüzdan & 7/24 otonom bot)")
st.caption(
    "Gerçek borsa hesabı bağlamadan %100 sanal cüzdanla canlı piyasa üzerinde komisyon, slippage, "
    "ATR dinamik SL/TP ve 200 EMA trend filtresiyle performansı takip edin."
)


@st.fragment(run_every="30s")
def render_live_wallet_panel() -> None:
    engine = PaperTradingEngine(wallet_path=wallet_path, risk_cfg=settings.risk)
    latest_row = featured_df.iloc[-1]
    latest_price = float(latest_row["close"])
    mark_prices: dict[str, float] = {settings.data.symbol: latest_price}

    # Show 7/24 autonomous bot heartbeat if present
    if status_path.exists():
        try:
            bot_status = json.loads(status_path.read_text(encoding="utf-8"))
            last_ev = bot_status.get("last_event") or {}
            if last_ev.get("symbol") and last_ev.get("price"):
                mark_prices[str(last_ev["symbol"])] = float(last_ev["price"])
            for srow in bot_status.get("scan_summary") or []:
                if srow.get("symbol") and srow.get("price"):
                    mark_prices[str(srow["symbol"])] = float(srow["price"])
            mode = bot_status.get("mode", "VIRTUAL_WALLET_ONLY")
            model_name = bot_status.get("model_name", "-")
            last_tick = bot_status.get("last_tick_utc", "-")
            last_err = bot_status.get("last_error")
            if last_err:
                st.warning(f"Son bot turunda hata: `{last_err}`", title="Otonom bot uyarısı")
            else:
                state_txt = "7/24 Aktif" if bot_status.get("running") else "Hazır (Son tur tamamlandı)"
                syms = ", ".join(bot_status.get("symbols", [bot_status.get("symbol", "BTC/USDT")]))
                cb_txt = "TETİKLENDİ (Yeni işlem kapalı)" if bot_status.get("circuit_breaker_tripped") else "Normal"
                tg_txt = "Açık" if bot_status.get("telegram_enabled") else "Kapalı"
                st.success(
                    f"**{state_txt}** · Pariteler: `{syms}` · Model: `{model_name}` · "
                    f"Trailing Stop: **Açık** · Günlük Zarar Kilidi: **{cb_txt}** · Telegram: **{tg_txt}** · "
                    f"Son tarama (UTC): `{last_tick}`",
                    title="Otonom çoklu parite sanal cüzdan botu",
                )
                scan_rows = bot_status.get("scan_summary")
                if scan_rows:
                    with st.container(border=True):
                        st.markdown("**Son çoklu parite taraması**")
                        st.dataframe(
                            pd.DataFrame(scan_rows),
                            hide_index=True,
                            width="stretch",
                            alt="BTC, ETH ve SOL çoklu parite canlı sinyal taraması",
                        )
        except Exception:
            pass
    else:
        st.info(
            "7/24 arka plan botunu başlatmak için terminalde `python scripts/run_bot.py` çalıştırabilirsiniz.",
            title="Otonom bot henüz başlatılmadı",
        )

    equity = engine.portfolio_equity(mark_prices)
    initial_cap = float(engine.state["initial_capital"])
    pnl_pct = (equity / initial_cap - 1.0) * 100.0
    pnl_usd = equity - initial_cap
    open_positions_map: dict = engine.state.get("positions") or {}
    locked_margin = engine.locked_margin()
    free_cash = engine.free_cash()
    if len(open_positions_map) == 0:
        pos_label = "FLAT"
    elif len(open_positions_map) == 1:
        p0 = next(iter(open_positions_map.values()))
        pos_label = f"{p0['symbol']} ({p0['side']})"
    else:
        pos_label = f"{len(open_positions_map)} Coin Açık"

    logs = engine.state.get("signals_log", [])
    eq_spark = [float(item["equity"]) for item in logs[-24:]] if len(logs) >= 2 else None

    with st.container(horizontal=True):
        st.metric(
            "Sanal bakiye (Equity)",
            f"${equity:,.2f}",
            f"{pnl_pct:+.2f}% (${pnl_usd:+,.2f})",
            border=True,
            chart_data=eq_spark,
            chart_type="line",
        )
        st.metric("Serbest nakit", f"${free_cash:,.2f}", border=True)
        st.metric("Kilitli teminat", f"${locked_margin:,.2f}", border=True)
        st.metric("Açık pozisyon", pos_label, border=True)
        st.metric("Tamamlanan işlem", f"{len(engine.state['trades'])}", border=True)

    # Live Equity Curve & Model Confidence chart
    if len(logs) >= 2:
        log_df = pd.DataFrame(logs)
        log_df["time_str"] = pd.to_datetime(log_df["timestamp"], utc=True, errors="coerce").dt.strftime("%m-%d %H:%M")
        log_df["time_str"] = log_df["time_str"].fillna(log_df["timestamp"].astype(str))
        log_df["prob_buy_pct"] = (log_df["prob_buy"] * 100.0).round(1)
        log_df["prob_sell_pct"] = (log_df["prob_sell"] * 100.0).round(1)

        ch1, ch2 = st.columns(2)
        with ch1:
            with st.container(border=True):
                st.subheader("Canlı sanal bakiye eğrisi (Equity Curve)")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                        "grid": {"left": "10%", "right": "4%", "top": "10%", "bottom": "14%"},
                        "dataset": {"source": log_df[["time_str", "equity"]].round(2)},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "scale": True},
                        "series": [
                            {
                                "name": "Sanal bakiye ($)",
                                "type": "line",
                                "areaStyle": {"opacity": 0.18},
                                "showSymbol": True,
                                "encode": {"x": "time_str", "y": "equity"},
                                "markLine": {"silent": True, "data": [{"yAxis": initial_cap}]},
                            }
                        ],
                    },
                    height=260,
                    alt="Zaman içinde sanal cüzdan bakiyesi değişim grafiği",
                )
        with ch2:
            with st.container(border=True):
                st.subheader("Model BUY / SELL güven olasılıkları (%)")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "grid": {"left": "8%", "right": "4%", "top": "16%", "bottom": "14%"},
                        "dataset": {"source": log_df[["time_str", "prob_buy_pct", "prob_sell_pct"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "min": 0, "max": 100},
                        "series": [
                            {"name": "BUY %", "type": "line", "showSymbol": False, "encode": {"x": "time_str", "y": "prob_buy_pct"}},
                            {"name": "SELL %", "type": "line", "showSymbol": False, "encode": {"x": "time_str", "y": "prob_sell_pct"}},
                        ],
                    },
                    height=260,
                    alt="Modelin canlı BUY ve SELL olasılık grafiği",
                )

    col_act1, col_act2 = st.columns([2, 1], vertical_alignment="bottom")
    with col_act1:
        run_step = st.button(
            "Manuel değerlendir (son mumla sinyal üret)",
            icon=":material/bolt:",
            type="primary",
            width="stretch",
            key="paper_step_btn",
        )
    with col_act2:
        reset_wallet = st.button(
            "Sanal cüzdanı sıfırla",
            icon=":material/restart_alt:",
            width="stretch",
            key="paper_reset_btn",
        )

    if reset_wallet:
        engine.reset()
        st.success("Sanal cüzdan başlangıç bakiyesine sıfırlandı.", title="Sıfırlandı")
        st.rerun()

    if run_step:
        if st.session_state.get("actual_source") == "synthetic":
            st.warning(
                "Sentetik (çevrimdışı) veri seçiliyken sanal cüzdana işlem yazılamaz. "
                "Sol menüden **Canlı / Otomatik** veri kaynağını seçin.",
                title="Sentetik veri koruması",
            )
        else:
            tr = st.session_state.training_result
            model = None
            scaler = None
            feature_cols = get_feature_columns(featured_df)

            if tr is not None and tr.artifact_path is not None and tr.artifact_path.exists():
                model, scaler, meta = load_trained_artifact(tr.artifact_path)
                feature_cols = meta["feature_cols"]
            else:
                models_dir = settings.resolve_path(settings.data.models_dir)
                saved = (
                    sorted(models_dir.glob("*/metadata.json"), key=lambda x: x.stat().st_mtime, reverse=True)
                    if models_dir.exists()
                    else []
                )
                if saved:
                    model, scaler, meta = load_trained_artifact(saved[0].parent)
                    feature_cols = meta["feature_cols"]

            if model is None or scaler is None:
                st.warning(
                    "Önce **Model eğitimi ve Colab** sayfasından bir model eğitin veya yükleyin.",
                    title="Eğitilmiş model bulunamadı",
                )
            else:
                # Use closed candles (exclude last forming candle) for ML inference
                closed_feat_df = featured_df.iloc[:-1] if len(featured_df) > 100 else featured_df
                work_feat = closed_feat_df.copy()
                scaler_means = getattr(scaler, "mean_", None)
                for idx, col in enumerate(feature_cols):
                    neutral_val = float(scaler_means[idx]) if (scaler_means is not None and idx < len(scaler_means)) else 0.0
                    if col not in work_feat.columns or work_feat[col].isna().all():
                        work_feat[col] = neutral_val
                clean_feat = work_feat.dropna(subset=feature_cols).tail(max(settings.model.lookback_window, 60) + 5)
                X_scaled = scaler.transform(clean_feat[feature_cols].to_numpy(dtype=np.float32))
                probs = model.predict_proba(X_scaled)[-1]
                closed_row = clean_feat.iloc[-1]
                atr_val = float(closed_row["atr"]) if "atr" in closed_row and pd.notna(closed_row["atr"]) else None
                ema_val = float(closed_row["ema_200"]) if "ema_200" in closed_row and pd.notna(closed_row["ema_200"]) else None
                event = engine.step(
                    symbol=settings.data.symbol,
                    price=latest_price,
                    probs=(float(probs[0]), float(probs[1]), float(probs[2])),
                    timestamp=str(latest_row["timestamp"]),
                    atr=atr_val,
                    ema_200=ema_val,
                    candle_time=str(closed_row["timestamp"]),
                    candle_close=float(closed_row["close"]),
                    mark_prices=mark_prices,
                )
                st.success(
                    f"Sinyal: **{event['signal']}** (Güven: %{event['confidence'] * 100:.1f}) · Aksiyon: **{event['action']}**",
                    title="Sinyal işlendi",
                )
                st.rerun()

    if open_positions_map:
        with st.container(border=True):
            st.subheader(f"Aktif pozisyonlar ({len(open_positions_map)} coin)")
            pos_rows = []
            for sym, p in open_positions_map.items():
                mp = float(mark_prices.get(sym, p.get("last_price", p["entry_price"])))
                qty = float(p["qty"])
                ep = float(p["entry_price"])
                unrl = (mp - ep) * qty if p["side"] == "LONG" else (ep - mp) * qty
                pos_rows.append(
                    {
                        "Parite": sym,
                        "Yön": p["side"],
                        "Giriş": _round_p(ep),
                        "Güncel": _round_p(mp),
                        "Kâr/Zarar ($)": round(unrl, 2),
                        "SL": _round_p(float(p["stop_loss"])),
                        "TP": _round_p(float(p["take_profit"])),
                        "Trailing": "Aktif" if p.get("trailing_active") else "Bekliyor",
                        "Teminat ($)": round(float(p["notional"]), 2),
                    }
                )
            st.dataframe(pd.DataFrame(pos_rows), hide_index=True, width="stretch", alt="Açık çoklu paper trading pozisyonları")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Son sinyal günlüğü (30 sn'de bir güncellenir)")
            logs = engine.state.get("signals_log", [])
            if logs:
                st.dataframe(pd.DataFrame(logs[::-1]), hide_index=True, width="stretch", alt="Paper trading sinyal günlüğü")
            else:
                st.caption("Henüz sinyal değerlendirilmedi.")

    with c2:
        with st.container(border=True):
            st.subheader("Kapanan sanal işlemler (Alış / Satış & Net Kâr)")
            trades = engine.state.get("trades", [])
            if trades:
                t_rows = []
                for tr in reversed(trades):
                    ep = float(tr.get("entry_price", 0.0))
                    xp = float(tr.get("exit_price", 0.0))
                    qty = float(tr.get("qty", 0.0))
                    notional = float(tr.get("notional", ep * qty))
                    pnl = float(tr.get("net_pnl", 0.0))
                    ret = float(tr.get("return_pct", (pnl / max(notional, 1e-9)) * 100.0))
                    t_rows.append(
                        {
                            "Parite": tr.get("symbol", "-"),
                            "Yön": tr.get("side", "-"),
                            "Yatırılan ($)": round(notional, 2),
                            "Alış": _round_p(ep),
                            "Satış": _round_p(xp),
                            "Net Kâr/Zarar ($)": round(pnl, 2),
                            "Getiri (%)": round(ret, 2),
                            "Neden": tr.get("exit_reason", "-"),
                            "Zaman": str(tr.get("exit_time", ""))[:16],
                        }
                    )
                tot_realized = sum(float(t.get("net_pnl", 0.0)) for t in trades)
                win_rate = (sum(1 for t in trades if float(t.get("net_pnl", 0.0)) > 0) / len(trades)) * 100.0
                st.caption(f"Gerçekleşen Toplam Net Kâr/Zarar: **${tot_realized:+,.2f}** · Kazanma Oranı: **%{win_rate:.1f}**")
                st.dataframe(pd.DataFrame(t_rows), hide_index=True, width="stretch", alt="Kapanan paper trading işlemleri")
            else:
                st.caption("Henüz kapanan işlem yok — açık pozisyonlar kapandığında alış/satış ve net kâr burada görünür.")


render_live_wallet_panel()

# Post-trade calibration & 20-coin universe analysis (read from persisted reports)
st.divider()
st.subheader("Derin analiz ve işlem kalibrasyonu")
try:
    wallet_data = json.loads(wallet_path.read_text(encoding="utf-8")) if wallet_path.exists() else {}
    t_sum = summarize_trades(wallet_data.get("trades") or [])
    s_sum = summarize_signals(wallet_data.get("signals_log") or [], threshold=settings.risk.confidence_threshold)

    a1, a2 = st.columns(2)
    with a1:
        with st.container(border=True):
            st.markdown("**Pozisyon bazlı çıkış analizi (canlı cüzdan)**")
            ov = t_sum.get("overall") or {}
            if ov.get("positions", 0) > 0:
                st.caption(
                    f"Round-trip pozisyon: **{ov['positions']}** · Pozisyon win rate: **%{ov['win_rate_pct']:.1f}** · "
                    f"Beklenti: **${ov['expectancy']:+,.2f}** · PF: **{ov['profit_factor']:.2f}**"
                )
                exit_rows = [
                    {
                        "Çıkış nedeni": k,
                        "Pozisyon": v["positions"],
                        "Win %": v["win_rate_pct"],
                        "Net PnL ($)": v["net_pnl"],
                        "Ort. süre (s)": v["avg_hold_hours"],
                    }
                    for k, v in (t_sum.get("by_exit_reason") or {}).items()
                ]
                if exit_rows:
                    st.dataframe(
                        pd.DataFrame(exit_rows),
                        hide_index=True,
                        width="stretch",
                        alt="Çıkış nedenine göre canlı pozisyon özeti",
                    )
            else:
                st.caption("Henüz kapanmış pozisyon yok.")

    with a2:
        with st.container(border=True):
            st.markdown("**Sinyal ve filtre karar dağılımı**")
            if s_sum.get("events", 0) > 0:
                st.caption(
                    f"Toplam olay: **{s_sum['events']}** · Yönlü sinyal: **{s_sum['directional_signals']}** · "
                    f"Açılan: **{s_sum['opened']}** · Eşiğe yakın kaçan: **{s_sum['near_miss_count']}**"
                )
                blocked = s_sum.get("blocked_by_reason") or {}
                if blocked:
                    b_df = pd.DataFrame([{"Filtre / neden": k, "Adet": v} for k, v in blocked.items()])
                    st.dataframe(
                        b_df,
                        hide_index=True,
                        width="stretch",
                        alt="Sinyal filtre engelleme dağılımı",
                    )
                else:
                    st.caption("Engellenen yönlü sinyal kaydı yok.")
            else:
                st.caption("Henüz sinyal günlüğü kaydı yok.")

    universe_path = reports_dir / "universe_analysis.json"
    if universe_path.exists():
        uni = json.loads(universe_path.read_text(encoding="utf-8"))
        uni_rows = uni.get("results") or []
        if uni_rows:
            with st.container(border=True):
                u_sum = uni.get("summary") or {}
                ip = u_sum.get("in_panel") or {}
                op = u_sum.get("out_of_panel") or {}
                st.markdown("**20-coin derin tarama ve backtest matrisi**")
                st.caption(
                    f"Panel içi ({ip.get('count', 0)} coin): **{ip.get('avg_return_pct', 0):+.2f}%** (PF {ip.get('avg_profit_factor', 0):.2f}) · "
                    f"Panel dışı ({op.get('count', 0)} coin): **{op.get('avg_return_pct', 0):+.2f}%** (PF {op.get('avg_profit_factor', 0):.2f}) · "
                    f"Güncelleme: `{str(uni.get('generated_at_utc', ''))[:16]}`"
                )
                tbl = pd.DataFrame(
                    [
                        {
                            "Sembol": r["symbol"],
                            "Panel": "Evet" if r.get("in_panel") else "Hayır",
                            "Getiri %": r["total_return_pct"],
                            "Sharpe": r["sharpe_ratio"],
                            "PF": r["profit_factor"],
                            "Win %": r["win_rate_pct"],
                            "İşlem": r["total_trades"],
                            "Max DD %": r["max_drawdown_pct"],
                            "Öneri": r["recommendation"],
                        }
                        for r in uni_rows
                    ]
                )
                st.dataframe(
                    tbl,
                    hide_index=True,
                    width="stretch",
                    alt="20 coinlik backtest ve öneri matrisi",
                )
except Exception as exc:
    st.warning(f"Analiz verisi okunamadı: {exc}", title="Analiz uyarısı")
