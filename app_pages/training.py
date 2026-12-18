"""Interactive model training, evaluation, and Google Colab GPU artifact import page."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import streamlit as st

from alsatbotu.config import LabelingConfig, Settings
from alsatbotu.features import prepare_datasets
from alsatbotu.models import (
    TrainingResult,
    export_artifact_zip,
    import_artifact_zip,
    load_trained_artifact,
    train_and_evaluate,
)
from alsatbotu.models.trainer import compute_classification_metrics, predict_proba_with_context
from sklearn.metrics import confusion_matrix


@st.cache_data(max_entries=4, show_spinner=False)
def _cached_zip_bytes(artifact_dir_str: str, mtime_ns: int) -> tuple[str, bytes]:
    from pathlib import Path

    zip_path = export_artifact_zip(Path(artifact_dir_str))
    return zip_path.name, zip_path.read_bytes()

featured_df: pd.DataFrame = st.session_state.featured_df
settings: Settings = st.session_state.settings

st.title("Model eğitimi ve Colab GPU entegrasyonu")
st.caption(
    "Kronolojik %70 eğitim / %15 doğrulama / %15 test bölünmesi uygulanır. "
    "Büyük Temporal Transformer modellerini Google Colab T4/L4/A100 GPU üzerinde eğitip buradan .zip olarak içeri aktarabilirsiniz."
)

# Section 0: One-click load of already-installed local/cloud models (e.g. v4 Multi-Asset)
models_dir_root = settings.resolve_path(settings.data.models_dir)
saved_model_dirs = (
    sorted([p.parent for p in models_dir_root.glob("*/metadata.json")], key=lambda d: d.stat().st_mtime, reverse=True)
    if models_dir_root.exists()
    else []
)
if saved_model_dirs:
    with st.container(border=True):
        st.subheader(":material/inventory_2: Kayıtlı modelleri tek tıkla aktifleştir")
        col_sel, col_btn = st.columns([3, 1], vertical_alignment="bottom")
        with col_sel:
            chosen_dir = st.selectbox(
                "Kurulu model klasörü",
                options=saved_model_dirs,
                format_func=lambda d: d.name,
                key="local_saved_model_select",
            )
        with col_btn:
            load_saved_btn = st.button(
                "Modeli yükle",
                icon=":material/bolt:",
                type="primary",
                width="stretch",
                key="load_saved_model_btn",
            )
        if load_saved_btn and chosen_dir is not None:
            try:
                model, scaler, meta = load_trained_artifact(chosen_dir)
                model_tf = meta.get("timeframe")
                if model_tf and model_tf != settings.data.timeframe:
                    st.warning(
                        f"Bu model **{model_tf}** zaman diliminde eğitilmiş, ancak sol menüde **{settings.data.timeframe}** seçili. "
                        f"Doğru değerlendirme için sol menüden `{model_tf}` seçin.",
                        title="Zaman dilimi uyuşmazlığı",
                    )
                eval_label_cfg = LabelingConfig(**meta["labeling"]) if isinstance(meta.get("labeling"), dict) else settings.labeling
                splits = prepare_datasets(featured_df, eval_label_cfg)
                req_cols = meta["feature_cols"]
                eval_df = splits.df_test.copy()
                val_df = splits.df_val.copy()
                scaler_means = getattr(scaler, "mean_", None)
                for idx, col in enumerate(req_cols):
                    neutral_val = float(scaler_means[idx]) if (scaler_means is not None and idx < len(scaler_means)) else 0.0
                    if col not in eval_df.columns:
                        eval_df[col] = neutral_val
                    if col not in val_df.columns:
                        val_df[col] = neutral_val
                X_val_scaled = scaler.transform(val_df[req_cols].to_numpy(dtype=np.float32))
                X_test_scaled = scaler.transform(eval_df[req_cols].to_numpy(dtype=np.float32))
                test_probs = predict_proba_with_context(model, X_test_scaled, X_context=X_val_scaled)
                test_metrics = compute_classification_metrics(splits.y_test, test_probs)
                cm = confusion_matrix(splits.y_test, np.argmax(test_probs, axis=1), labels=[0, 1, 2]).tolist()
                if "calibrated_confidence_threshold" in meta:
                    settings.risk.confidence_threshold = float(meta["calibrated_confidence_threshold"])
                if "calibrated_trend_filter_ema200" in meta:
                    settings.risk.trend_filter_ema200 = bool(meta["calibrated_trend_filter_ema200"])
                st.session_state.training_result = TrainingResult(
                    model_type=meta["model_type"],
                    symbol=meta.get("symbol", settings.data.symbol),
                    timeframe=meta.get("timeframe", settings.data.timeframe),
                    model=model,
                    feature_cols=req_cols,
                    val_metrics=meta.get("val_metrics", test_metrics),
                    test_metrics=test_metrics,
                    confusion_matrix=cm,
                    feature_importance=model.feature_importances(req_cols),
                    test_probabilities=test_probs,
                    test_df=eval_df,
                    history=meta.get("history_summary", {}),
                    artifact_path=chosen_dir,
                )
                st.session_state.backtest_result = None
                st.success(f"Aktif model yüklendi: **{chosen_dir.name}** ({len(req_cols)} özellik)", title="Model hazır")
            except Exception as exc:
                st.error(f"Model yüklenemedi: {exc}", title="Yükleme hatası")

# Section 1: Import Colab GPU-trained model bundle
with st.container(border=True):
    st.subheader(":material/cloud_download: Google Colab GPU modelini içeri aktar")
    st.caption(
        "`notebooks/colab_gpu_training.ipynb` ile Colab GPU'da eğittiğiniz `.zip` paketini yükleyin — "
        "bilgisayarınızı yormadan anında Backtest ve Paper Trading çalıştırın."
    )
    uploaded_zip = st.file_uploader(
        "Colab model paketi (.zip)",
        type=["zip"],
        key="colab_zip_uploader",
    )
    if uploaded_zip is not None:
        if st.button("Colab modelini yükle ve test et", icon=":material/upload:", width="stretch", key="import_colab_btn"):
            try:
                models_dir = settings.resolve_path(settings.data.models_dir)
                dest_dir = import_artifact_zip(uploaded_zip.getvalue(), models_dir)
                model, scaler, meta = load_trained_artifact(dest_dir)

                model_tf = meta.get("timeframe")
                if model_tf and model_tf != settings.data.timeframe:
                    st.warning(
                        f"İçe aktarılan model **{model_tf}** zaman diliminde eğitilmiş, ancak sol menüde **{settings.data.timeframe}** seçili.",
                        title="Zaman dilimi uyuşmazlığı",
                    )
                eval_label_cfg = LabelingConfig(**meta["labeling"]) if isinstance(meta.get("labeling"), dict) else settings.labeling
                splits = prepare_datasets(featured_df, eval_label_cfg)
                req_cols = meta["feature_cols"]
                eval_df = splits.df_test.copy()
                val_df = splits.df_val.copy()
                scaler_means = getattr(scaler, "mean_", None)
                missing = [c for c in req_cols if c not in eval_df.columns]
                for idx, col in enumerate(req_cols):
                    neutral_val = float(scaler_means[idx]) if (scaler_means is not None and idx < len(scaler_means)) else 0.0
                    if col not in eval_df.columns:
                        eval_df[col] = neutral_val
                    if col not in val_df.columns:
                        val_df[col] = neutral_val
                if missing:
                    st.warning(
                        f"{len(missing)} dış özellik sütunu canlı veride bulunamadığı için eğitim ortalaması ile dolduruldu "
                        f"(tam doğruluk için sol menüden **Çoklu dış veri** açıkken **Veriyi yenile** yapın).",
                        title="Bazı dış özellikler nötr dolduruldu",
                    )

                X_val_scaled = scaler.transform(val_df[req_cols].to_numpy(dtype=np.float32))
                X_test_scaled = scaler.transform(eval_df[req_cols].to_numpy(dtype=np.float32))
                test_probs = predict_proba_with_context(model, X_test_scaled, X_context=X_val_scaled)
                test_metrics = compute_classification_metrics(splits.y_test, test_probs)
                cm = confusion_matrix(splits.y_test, np.argmax(test_probs, axis=1), labels=[0, 1, 2]).tolist()
                if "calibrated_confidence_threshold" in meta:
                    settings.risk.confidence_threshold = float(meta["calibrated_confidence_threshold"])
                if "calibrated_trend_filter_ema200" in meta:
                    settings.risk.trend_filter_ema200 = bool(meta["calibrated_trend_filter_ema200"])
                st.session_state.training_result = TrainingResult(
                    model_type=meta["model_type"],
                    symbol=meta.get("symbol", settings.data.symbol),
                    timeframe=meta.get("timeframe", settings.data.timeframe),
                    model=model,
                    feature_cols=req_cols,
                    val_metrics=meta.get("val_metrics", test_metrics),
                    test_metrics=test_metrics,
                    confusion_matrix=cm,
                    feature_importance=model.feature_importances(req_cols),
                    test_probabilities=test_probs,
                    test_df=eval_df,
                    history=meta.get("history_summary", {}),
                    artifact_path=dest_dir,
                )
                st.session_state.backtest_result = None
                st.success(
                    f"Colab modeli başarıyla yüklendi: **{meta['model_type'].upper()}** (`{dest_dir.name}`)",
                    title="Bulut modeli aktif",
                )
            except Exception as exc:
                st.error(f"Model paketi okunamadı: {exc}", title="İçe aktarma hatası")

has_xgb = importlib.util.find_spec("xgboost") is not None
available_models = ["lightgbm", "lstm", "transformer", "ensemble"] + (["xgboost"] if has_xgb else [])

with st.form("training_form", border=True):
    st.subheader("Yerel hızlı eğitim parametreleri")
    col1, col2, col3 = st.columns(3)
    with col1:
        model_type = st.segmented_control(
            "Model mimarisi",
            options=available_models,
            default="lightgbm",
            key="train_model_type",
        )
    with col2:
        horizon = st.number_input(
            "Tahmin ufku (mum sayısı)",
            min_value=1,
            max_value=24,
            value=settings.labeling.prediction_horizon,
            step=1,
            key="train_horizon",
        )
    with col3:
        threshold_pct = st.slider(
            "Sınıflandırma eşiği (%)",
            min_value=0.3,
            max_value=3.0,
            value=round(settings.labeling.threshold_pct * 100.0, 2),
            step=0.1,
            key="train_threshold",
        )

    col4, col5 = st.columns(2)
    with col4:
        lookback = st.slider(
            "LSTM / Transformer geriye bakış penceresi (mum)",
            min_value=15,
            max_value=120,
            value=settings.model.lookback_window,
            step=5,
            key="train_lookback",
        )
    with col5:
        nn_epochs = st.slider(
            "Derin öğrenme epoch sayısı (yerel CPU için 3–10 önerilir)",
            min_value=2,
            max_value=30,
            value=6,
            step=1,
            key="train_epochs",
        )

    submitted = st.form_submit_button(
        "Modeli eğit ve değerlendir",
        icon=":material/play_arrow:",
        type="primary",
        width="stretch",
    )

if submitted:
    chosen = model_type or "lightgbm"
    train_settings = settings.model_copy(deep=True)
    train_settings.labeling.prediction_horizon = int(horizon)
    train_settings.labeling.threshold_pct = float(threshold_pct) / 100.0
    train_settings.model.lookback_window = int(lookback)
    train_settings.model.lstm.epochs = int(nn_epochs)
    train_settings.model.transformer.epochs = int(nn_epochs)
    # Keep local CPU Transformer lightweight automatically without mutating session defaults
    if chosen in ("transformer", "ensemble"):
        train_settings.model.transformer.d_model = 64
        train_settings.model.transformer.nhead = 4
        train_settings.model.transformer.num_layers = 2
        train_settings.model.transformer.dim_feedforward = 128

    with st.spinner(f"{chosen.upper()} modeli eğitiliyor..."):
        splits = prepare_datasets(featured_df, train_settings.labeling)
        result = train_and_evaluate(splits=splits, settings=train_settings, model_type=chosen, save_artifact=True)
        st.session_state.training_result = result
        st.session_state.backtest_result = None
    st.success(f"{chosen.upper()} eğitimi tamamlandı ve kaydedildi: `{result.artifact_path}`", title="Eğitim başarılı")

result = st.session_state.training_result
if result is None:
    st.info(
        "Henüz aktif bir model yok. Yerel olarak hızlı bir model eğitebilir veya Colab GPU'da eğittiğiniz `.zip` paketini yukarıdan yükleyebilirsiniz.",
        title="Model bekleniyor",
    )
else:
    st.subheader(f"Aktif model — {result.model_type.upper()} ({result.symbol} · {result.timeframe})")
    with st.container(horizontal=True):
        st.metric("Test doğruluğu", f"{result.test_metrics['accuracy'] * 100:.1f}%", border=True)
        st.metric("Test Macro F1", f"{result.test_metrics['macro_f1']:.3f}", border=True)
        st.metric("Doğrulama Macro F1", f"{result.val_metrics['macro_f1']:.3f}", border=True)
        st.metric("Özellik sayısı", f"{len(result.feature_cols)}", border=True)

    if isinstance(result.history, dict) and "weights" in result.history:
        with st.container(border=True):
            st.subheader("Ensemble üye ağırlıkları (doğrulama Macro-F1 bazlı)")
            weights_df = pd.DataFrame(
                [
                    {"model": k.upper(), "agirlik_pct": round(float(v) * 100.0, 1)}
                    for k, v in result.history["weights"].items()
                ]
            )
            st.dataframe(weights_df, hide_index=True, width="stretch", alt="Ensemble alt modellerinin oylama ağırlıkları")

    if result.artifact_path is not None and result.artifact_path.exists():
        meta_mtime = (result.artifact_path / "metadata.json").stat().st_mtime_ns if (result.artifact_path / "metadata.json").exists() else 0
        zip_name, zip_bytes = _cached_zip_bytes(str(result.artifact_path), meta_mtime)
        st.download_button(
            "Model paketini indir (.zip)",
            data=zip_bytes,
            file_name=zip_name,
            mime="application/zip",
            icon=":material/download:",
            width="content",
        )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.subheader("Karmaşıklık matrisi (test seti)")
            cm_df = pd.DataFrame(
                result.confusion_matrix,
                index=["Gerçek SELL", "Gerçek HOLD", "Gerçek BUY"],
                columns=["Tahmin SELL", "Tahmin HOLD", "Tahmin BUY"],
            )
            st.dataframe(cm_df, width="stretch", alt="Test seti karmaşıklık matrisi")

    with c2:
        with st.container(border=True):
            st.subheader("En önemli özellikler / Eğitim kaybı")
            top_feat = result.feature_importance.head(12).copy()
            if top_feat["importance"].sum() > 0:
                top_feat["importance_pct"] = (top_feat["importance"] * 100.0).round(2)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": "35%", "right": "6%", "top": "6%", "bottom": "10%"},
                        "dataset": {"source": top_feat.iloc[::-1][["feature", "importance_pct"]]},
                        "xAxis": {"type": "value"},
                        "yAxis": {"type": "category"},
                        "series": [{"type": "bar", "encode": {"x": "importance_pct", "y": "feature"}}],
                    },
                    height=320,
                    alt="Modelin en yüksek ağırlık verdiği ilk 12 teknik özellik",
                )
            elif "val_losses" in result.history:
                loss_df = pd.DataFrame(
                    {
                        "epoch": list(range(1, len(result.history["train_losses"]) + 1)),
                        "train_loss": result.history["train_losses"],
                        "val_loss": result.history["val_losses"],
                    }
                )
                st.line_chart(
                    loss_df,
                    x="epoch",
                    y=["train_loss", "val_loss"],
                    alt="Derin öğrenme eğitim ve doğrulama kayıp eğrisi",
                )
            else:
                st.caption("Bulut modelinde tablosal özellik önem skoru bulunmuyor.")
