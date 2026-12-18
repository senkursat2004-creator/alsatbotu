"""Training orchestrator, evaluation metrics, and portable Colab/local artifact persistence."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from alsatbotu.config import Settings
from alsatbotu.features.labeling import DatasetSplits
from alsatbotu.models.base import BaseTradingModel, TrainingResult
from alsatbotu.models.ensemble import EnsembleTradingModel
from alsatbotu.models.gbm import LightGBMTradingModel, XGBoostTradingModel
from alsatbotu.models.lstm import LSTMTradingModel
from alsatbotu.models.transformer import TemporalTransformerTradingModel


def _build_model(model_type: str, settings: Settings) -> BaseTradingModel:
    if model_type == "lightgbm":
        return LightGBMTradingModel(
            params=settings.model.lightgbm,
            random_state=settings.model.random_state,
        )
    if model_type == "xgboost":
        return XGBoostTradingModel(
            params=settings.model.xgboost,
            random_state=settings.model.random_state,
        )
    if model_type == "lstm":
        return LSTMTradingModel(
            params=settings.model.lstm,
            lookback_window=settings.model.lookback_window,
            random_state=settings.model.random_state,
        )
    if model_type == "transformer":
        return TemporalTransformerTradingModel(
            params=settings.model.transformer,
            lookback_window=settings.model.lookback_window,
            random_state=settings.model.random_state,
        )
    if model_type == "ensemble":
        return EnsembleTradingModel(model_cfg=settings.model)
    raise ValueError(f"Unsupported model_type: {model_type}")


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y_pred = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def predict_proba_with_context(
    model: BaseTradingModel,
    X_eval: np.ndarray,
    X_context: np.ndarray | None = None,
    eval_groups: np.ndarray | None = None,
    context_groups: np.ndarray | None = None,
) -> np.ndarray:
    """Predict probabilities on `X_eval`, prepending per-asset `lookback - 1` warmup context from `X_context`
    so sequence models (LSTM/Transformer/Ensemble) never output dummy `[0, 1, 0]` HOLD pads at split boundaries."""
    if len(X_eval) == 0:
        return np.empty((0, 3), dtype=np.float64)
    is_seq = getattr(model, "model_type", "") in ("lstm", "transformer", "ensemble")
    lb = int(getattr(model, "lookback_window", 1)) if is_seq else 1
    if not is_seq or lb <= 1:
        return model.predict_proba(X_eval)

    if eval_groups is None:
        if X_context is not None and len(X_context) > 0:
            tail = X_context[-(lb - 1) :]
            ctx = np.vstack([tail, X_eval])
            return model.predict_proba(ctx)[len(tail) :]
        return model.predict_proba(X_eval)

    out = np.zeros((len(X_eval), 3), dtype=np.float64)
    for gid in pd.unique(eval_groups):
        e_idx = np.flatnonzero(eval_groups == gid)
        Xe = X_eval[e_idx]
        Xc = np.empty((0, X_eval.shape[1]), dtype=X_eval.dtype)
        if X_context is not None and context_groups is not None and len(X_context) > 0:
            c_idx = np.flatnonzero(context_groups == gid)
            if len(c_idx) > 0:
                Xc = X_context[c_idx][-(lb - 1) :]
        if len(Xc) > 0:
            out[e_idx] = model.predict_proba(np.vstack([Xc, Xe]))[len(Xc) :]
        else:
            out[e_idx] = model.predict_proba(Xe)
    return out


def train_and_evaluate(
    splits: DatasetSplits,
    settings: Settings,
    model_type: str | None = None,
    save_artifact: bool = True,
) -> TrainingResult:
    """Train selected model on leak-free splits, evaluate on val/test, and optionally save artifact."""
    chosen_type = model_type or settings.model.default_type
    model = _build_model(chosen_type, settings)

    # Pass per-asset group IDs when training on multi-asset panels so sequence models
    # (LSTM/Transformer) never mix candles from different coins inside one lookback window!
    train_groups = splits.df_train["asset_symbol"].to_numpy() if "asset_symbol" in splits.df_train.columns else None
    val_groups = splits.df_val["asset_symbol"].to_numpy() if "asset_symbol" in splits.df_val.columns else None
    if chosen_type in ("lstm", "transformer", "ensemble") and (train_groups is not None or val_groups is not None):
        history = model.fit(
            splits.X_train, splits.y_train, splits.X_val, splits.y_val,
            train_groups=train_groups, val_groups=val_groups,
        )  # type: ignore[call-arg]
    else:
        history = model.fit(splits.X_train, splits.y_train, splits.X_val, splits.y_val)

    # Provide preceding split tail (grouped per asset when applicable) as sequence context
    # so val/test never waste their first `lookback - 1` bars on dummy HOLD padding!
    test_groups = splits.df_test["asset_symbol"].to_numpy() if "asset_symbol" in splits.df_test.columns else None
    val_probs = predict_proba_with_context(
        model,
        splits.X_val,
        X_context=splits.X_train,
        eval_groups=val_groups,
        context_groups=train_groups,
    )
    test_probs = predict_proba_with_context(
        model,
        splits.X_test,
        X_context=splits.X_val,
        eval_groups=test_groups,
        context_groups=val_groups,
    )

    val_metrics = compute_classification_metrics(splits.y_val, val_probs)
    test_metrics = compute_classification_metrics(splits.y_test, test_probs)
    cm = confusion_matrix(splits.y_test, np.argmax(test_probs, axis=1), labels=[0, 1, 2]).tolist()
    feat_imp = model.feature_importances(splits.feature_cols)

    artifact_dir: Path | None = None
    if save_artifact:
        symbol_slug = settings.data.symbol.replace("/", "_").upper()
        base_dir = settings.resolve_path(settings.data.models_dir)
        artifact_dir = base_dir / f"{symbol_slug}_{settings.data.timeframe}_{chosen_type}"
        artifact_dir.mkdir(parents=True, exist_ok=True)

        if chosen_type == "ensemble":
            model.save(artifact_dir)
        else:
            ext = "pt" if chosen_type in ("lstm", "transformer") else "joblib"
            model.save(artifact_dir / f"model.{ext}")
        joblib.dump(splits.scaler, artifact_dir / "scaler.joblib")
        # Version-independent JSON scaler snapshot (prevents sklearn pickle version warnings across Colab/Local)
        scaler_stats = {
            "mean": splits.scaler.mean_.tolist(),
            "scale": splits.scaler.scale_.tolist(),
            "var": splits.scaler.var_.tolist(),
            "n_features_in": int(splits.scaler.n_features_in_),
        }
        (artifact_dir / "scaler_stats.json").write_text(json.dumps(scaler_stats, indent=2), encoding="utf-8")

        meta = {
            "model_type": chosen_type,
            "symbol": settings.data.symbol,
            "timeframe": settings.data.timeframe,
            "feature_cols": splits.feature_cols,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "confusion_matrix": cm,
            "history_summary": {
                k: v for k, v in history.items() if not isinstance(v, list)
            },
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "labeling": settings.labeling.model_dump(),
        }
        (artifact_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return TrainingResult(
        model_type=chosen_type,
        symbol=settings.data.symbol,
        timeframe=settings.data.timeframe,
        model=model,
        feature_cols=splits.feature_cols,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        confusion_matrix=cm,
        feature_importance=feat_imp,
        test_probabilities=test_probs,
        test_df=splits.df_test,
        history=history,
        artifact_path=artifact_dir,
    )


def load_trained_artifact(artifact_dir: Path) -> tuple[BaseTradingModel, Any, dict[str, Any]]:
    """Load saved model, version-safe scaler (JSON preferred, joblib fallback), and metadata JSON."""
    from sklearn.preprocessing import StandardScaler

    meta = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    model_type = meta["model_type"]

    stats_path = artifact_dir / "scaler_stats.json"
    if stats_path.exists():
        st_data = json.loads(stats_path.read_text(encoding="utf-8"))
        scaler = StandardScaler()
        scaler.mean_ = np.asarray(st_data["mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(st_data["scale"], dtype=np.float64)
        scaler.var_ = np.asarray(st_data["var"], dtype=np.float64)
        scaler.n_features_in_ = int(st_data["n_features_in"])
    else:
        scaler = joblib.load(artifact_dir / "scaler.joblib")

    if model_type == "lightgbm":
        model: BaseTradingModel = LightGBMTradingModel.load(artifact_dir / "model.joblib")
    elif model_type == "xgboost":
        model = XGBoostTradingModel.load(artifact_dir / "model.joblib")
    elif model_type == "lstm":
        model = LSTMTradingModel.load(artifact_dir / "model.pt")
    elif model_type == "transformer":
        model = TemporalTransformerTradingModel.load(artifact_dir / "model.pt")
    elif model_type == "ensemble":
        model = EnsembleTradingModel.load(artifact_dir)
    else:
        raise ValueError(f"Unknown saved model_type: {model_type}")

    return model, scaler, meta


def export_artifact_zip(artifact_dir: Path, output_zip: Path | None = None) -> Path:
    """Bundle a trained artifact directory into a single portable .zip (ideal for Colab -> Local transfer)."""
    zip_path = output_zip or artifact_dir.with_suffix(".zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in artifact_dir.iterdir():
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.name)
    return zip_path


def import_artifact_zip(zip_bytes_or_path: bytes | Path, target_models_dir: Path) -> Path:
    """Import a Colab-trained model .zip bundle into the local artifacts/models directory safely."""
    import io
    import re

    max_uncompressed_bytes = 500 * 1024 * 1024  # 500 MB zip-bomb guard
    zf_source: Any = io.BytesIO(zip_bytes_or_path) if isinstance(zip_bytes_or_path, bytes) else zip_bytes_or_path
    with zipfile.ZipFile(zf_source, "r") as zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > max_uncompressed_bytes:
            raise ValueError(f"Model archive exceeds 500 MB safety limit ({total_uncompressed / 1e6:.1f} MB).")
        names = set(zf.namelist())
        has_scaler = ("scaler_stats.json" in names) or ("scaler.joblib" in names)
        if "metadata.json" not in names or not has_scaler:
            raise ValueError("Invalid model archive: missing metadata.json or scaler file")
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        # Strictly sanitize metadata components to prevent directory traversal
        symbol_slug = re.sub(r"[^A-Za-z0-9_-]", "", str(meta.get("symbol", "UNKNOWN")).replace("/", "_").upper()) or "UNKNOWN"
        tf = re.sub(r"[^A-Za-z0-9_-]", "", str(meta.get("timeframe", "1h"))) or "1h"
        mtype = re.sub(r"[^A-Za-z0-9_-]", "", str(meta.get("model_type", "model"))) or "model"
        dest_dir = (target_models_dir / f"{symbol_slug}_{tf}_{mtype}_cloud").resolve()
        if not dest_dir.is_relative_to(target_models_dir.resolve()):
            raise ValueError("Unsafe destination path detected in model archive metadata.")
        dest_dir.mkdir(parents=True, exist_ok=True)
        for member in names:
            # Guard against zip-slip path traversal
            safe_name = Path(member).name
            if safe_name:
                (dest_dir / safe_name).write_bytes(zf.read(member))
    return dest_dir
