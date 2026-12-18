"""Interactive backtesting simulator with realistic commission, slippage, SL/TP, and confidence gating."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from alsatbotu.backtest import run_backtest
from alsatbotu.config import RiskConfig, Settings

settings: Settings = st.session_state.settings
training_result = st.session_state.training_result

st.title("Geriye dönük test (backtest)")
st.caption("Test seti (out-of-sample) üzerinde komisyon, kayma (slippage), Stop-Loss/Take-Profit ve güven eşiği dahil simülasyon.")

if training_result is None:
    st.warning(
        "Backtest çalıştırmak için önce **Model eğitimi** sayfasından bir model eğitin.",
        title="Önce model eğitilmeli",
    )
else:
    with st.form("backtest_form", border=True):
        st.subheader("Risk ve işlem parametreleri")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            initial_capital = st.number_input(
                "Başlangıç sermayesi ($)",
                min_value=500.0,
                max_value=1_000_000.0,
                value=float(settings.risk.initial_capital),
                step=500.0,
                key="bt_capital",
            )
        with c2:
            commission_pct = st.number_input(
                "Komisyon oranı (%)",
                min_value=0.0,
                max_value=1.0,
                value=round(settings.risk.commission_rate * 100.0, 3),
                step=0.025,
                format="%.3f",
                key="bt_commission",
            )
        with c3:
            slippage_pct = st.number_input(
                "Slippage / kayma (%)",
                min_value=0.0,
                max_value=1.0,
                value=round(settings.risk.slippage_rate * 100.0, 3),
                step=0.025,
                format="%.3f",
                key="bt_slippage",
            )
        with c4:
            confidence = st.slider(
                "Güven eşiği",
                min_value=0.35,
                max_value=0.90,
                value=float(settings.risk.confidence_threshold),
                step=0.02,
                key="bt_conf",
            )

        c5, c6, c7, c8 = st.columns(4, vertical_alignment="bottom")
        with c5:
            sl_pct = st.slider("Stop-Loss (%)", 0.5, 10.0, round(settings.risk.stop_loss_pct * 100.0, 2), 0.25, key="bt_sl")
        with c6:
            tp_pct = st.slider("Take-Profit (%)", 1.0, 20.0, round(settings.risk.take_profit_pct * 100.0, 2), 0.5, key="bt_tp")
        with c7:
            risk_pct = st.slider("İşlem başı kasa riski (%)", 0.5, 5.0, round(settings.risk.risk_per_trade_pct * 100.0, 2), 0.25, key="bt_risk")
        with c8:
            allow_short = st.toggle("Short işlemlere izin ver", value=settings.risk.allow_short, key="bt_short")

        c9, c10, c11, c12, c13 = st.columns(5, vertical_alignment="bottom")
        with c9:
            use_atr_sl_tp = st.toggle(
                "ATR dinamik SL/TP",
                value=settings.risk.use_atr_sl_tp,
                key="bt_atr_sltp",
            )
        with c10:
            trend_filter = st.toggle(
                "200 EMA trend filtresi",
                value=settings.risk.trend_filter_ema200,
                key="bt_trend_filter",
            )
        with c11:
            trailing_stop = st.toggle(
                "Trailing stop",
                value=settings.risk.enable_trailing_stop,
                key="bt_trailing_stop",
            )
        with c12:
            partial_tp = st.toggle(
                "Kısmi kâr al (%50)",
                value=settings.risk.enable_partial_tp,
                key="bt_partial_tp",
            )
        with c13:
            daily_max_loss = st.slider(
                "Günlük zarar kilidi (%)",
                min_value=1.0,
                max_value=10.0,
                value=round(settings.risk.daily_max_loss_pct * 100.0, 1),
                step=0.5,
                key="bt_daily_loss",
            )

        run_bt = st.form_submit_button(
            "Backtest çalıştır",
            icon=":material/analytics:",
            type="primary",
            width="stretch",
        )

    if run_bt or st.session_state.backtest_result is None:
        # Use model_copy(update=...) so non-form RiskConfig fields (sl_atr_mult, max_open_positions, cooldowns) are never wiped!
        risk_cfg = settings.risk.model_copy(
            update={
                "initial_capital": float(initial_capital),
                "commission_rate": float(commission_pct) / 100.0,
                "slippage_rate": float(slippage_pct) / 100.0,
                "stop_loss_pct": float(sl_pct) / 100.0,
                "take_profit_pct": float(tp_pct) / 100.0,
                "use_atr_sl_tp": bool(use_atr_sl_tp),
                "trend_filter_ema200": bool(trend_filter),
                "enable_trailing_stop": bool(trailing_stop),
                "enable_partial_tp": bool(partial_tp),
                "daily_max_loss_pct": float(daily_max_loss) / 100.0,
                "risk_per_trade_pct": float(risk_pct) / 100.0,
                "confidence_threshold": float(confidence),
                "allow_short": bool(allow_short),
            }
        )
        settings.risk = risk_cfg
        tf_periods = {"1m": 525600, "5m": 105120, "15m": 35040, "30m": 17520, "1h": 8760, "4h": 2190, "1d": 365}
        bt = run_backtest(
            df=training_result.test_df,
            probabilities=training_result.test_probabilities,
            risk_cfg=risk_cfg,
            periods_per_year=tf_periods.get(training_result.timeframe, 8760),
        )
        st.session_state.backtest_result = bt

    bt = st.session_state.backtest_result
    m = bt.metrics

    with st.container(horizontal=True):
        st.metric("Final bakiye", f"${m['final_equity']:,.2f}", f"{m['total_return_pct']:+.2f}%", border=True)
        st.metric("Al ve tut (Buy & Hold)", f"{m['buy_hold_return_pct']:+.2f}%", border=True)
        st.metric("Maksimum düşüş (Max DD)", f"{m['max_drawdown_pct']:.2f}%", border=True)
        st.metric("Sharpe oranı", f"{m['sharpe_ratio']:.2f}", border=True)

    with st.container(horizontal=True):
        st.metric("Toplam işlem", f"{int(m['total_trades'])}", border=True)
        st.metric("Kazanma oranı", f"{m['win_rate_pct']:.1f}%", border=True)
        st.metric("Kâr faktörü", f"{m['profit_factor']:.2f}", border=True)
        st.metric("Ödenen komisyon", f"${m['total_commission_paid']:,.2f}", border=True)

    eq_df = bt.equity_curve.copy()
    eq_df["time_str"] = eq_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M")

    with st.container(border=True):
        st.subheader("Sermaye eğrisi vs. al ve tut")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
                "legend": {"top": 0},
                "grid": {"left": "7%", "right": "3%", "top": "12%", "bottom": "18%"},
                "dataset": {"source": eq_df[["time_str", "equity", "buy_hold_equity"]].round(2)},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "scale": True},
                "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                "series": [
                    {"name": "Strateji sermayesi", "type": "line", "showSymbol": False, "encode": {"x": "time_str", "y": "equity"}},
                    {"name": "Buy & Hold", "type": "line", "showSymbol": False, "encode": {"x": "time_str", "y": "buy_hold_equity"}},
                ],
            },
            height=360,
            alt="Strateji sermaye eğrisi ve al-ve-tut karşılaştırması",
        )

    with st.container(border=True):
        st.subheader("Drawdown (erime) yüzdesi")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "7%", "right": "3%", "top": "8%", "bottom": "14%"},
                "dataset": {"source": eq_df[["time_str", "drawdown_pct"]].round(2)},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value"},
                "series": [
                    {
                        "name": "Drawdown %",
                        "type": "line",
                        "areaStyle": {"opacity": 0.25},
                        "showSymbol": False,
                        "encode": {"x": "time_str", "y": "drawdown_pct"},
                    }
                ],
            },
            height=220,
            alt="Zaman içinde portföy drawdown yüzdesi",
        )

    with st.container(border=True):
        st.subheader("İşlem geçmişi")
        if bt.trades.empty:
            st.info(
                "Bu güven eşiğiyle hiç işlem açılmadı. Güven eşiğini biraz düşürerek tekrar deneyebilirsiniz.",
                title="İşlem yok",
            )
        else:
            st.dataframe(bt.trades, hide_index=True, width="stretch", alt="Backtest işlem listesi")

    wf_exp = st.expander("Kayan pencereli doğrulama (Walk-Forward 4-Fold stres testi)", icon=":material/science:", on_change="rerun")
    if wf_exp.open:
        with wf_exp:
            st.caption(
                "Veriyi 4 ardışık kronolojik test dönemine böler; her dönem için yalnızca geçmiş veride yeni model "
                "ve scaler eğitip hiç görülmemiş sonraki dönemde komisyon + slippage + Trailing Stop ile test eder."
            )
            if st.button("4-Fold Walk-Forward stres testini çalıştır", icon=":material/play_arrow:", key="run_wf_btn"):
                from alsatbotu.backtest import run_walk_forward_validation

                with st.spinner("4 kronolojik katmanda Walk-Forward doğrulaması çalışıyor..."):
                    wf_res = run_walk_forward_validation(
                        featured_df=st.session_state.featured_df,
                        settings=settings,
                        model_type="lightgbm",
                        n_splits=4,
                        risk_cfg=settings.risk,
                    )
                s = wf_res.summary
                with st.container(horizontal=True):
                    st.metric("Ortalama getiri", f"{s['mean_return_pct']:+.2f}%", border=True)
                    st.metric("Ort. Buy & Hold", f"{s['mean_buy_hold_pct']:+.2f}%", border=True)
                    st.metric("En kötü Max DD", f"{s['worst_drawdown_pct']:.2f}%", border=True)
                    st.metric("Piyasayı geçen dönem", f"%{s['outperformed_bh_folds_pct']:.0f}", border=True)
                st.dataframe(wf_res.folds, hide_index=True, width="stretch", alt="4-Fold Walk-Forward sonuç tablosu")
