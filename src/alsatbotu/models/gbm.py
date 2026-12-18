"""Tabular gradient-boosted tree models: LightGBM and XGBoost."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from alsatbotu.config import LightGBMParams, XGBoostParams
from alsatbotu.models.base import BaseTradingModel


class LightGBMTradingModel(BaseTradingModel):
    """3-class LightGBM classifier with early stopping and balanced class weights."""

    model_type = "lightgbm"

    def __init__(self, params: LightGBMParams | None = None, random_state: int = 42) -> None:
        self.params = params or LightGBMParams()
        self.random_state = random_state
        self.estimator: Any = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, Any]:
        import lightgbm as lgb

        self.estimator = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=self.params.n_estimators,
            learning_rate=self.params.learning_rate,
            num_leaves=self.params.num_leaves,
            max_depth=self.params.max_depth,
            min_child_samples=self.params.min_child_samples,
            reg_lambda=self.params.reg_lambda,
            subsample=self.params.subsample,
            colsample_bytree=self.params.colsample_bytree,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        import inspect

        X_tr = np.asarray(X_train, dtype=np.float32)
        X_va = np.asarray(X_val, dtype=np.float32)
        fit_sig = inspect.signature(self.estimator.fit).parameters
        if "eval_X" in fit_sig and "eval_y" in fit_sig:
            self.estimator.fit(
                X_tr,
                y_train,
                eval_X=X_va,
                eval_y=y_val,
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
        else:
            self.estimator.fit(
                X_tr,
                y_train,
                eval_set=[(X_va, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
        return {
            "best_iteration": int(getattr(self.estimator, "best_iteration_", self.params.n_estimators)),
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("Model has not been fitted yet.")
        X_arr = np.asarray(X, dtype=np.float32)
        if hasattr(self.estimator, "predict_proba"):
            probs = np.asarray(self.estimator.predict_proba(X_arr), dtype=np.float64)
        else:
            # Native lgb.Booster loaded from version-safe .lgb.txt
            probs = np.asarray(self.estimator.predict(X_arr), dtype=np.float64)
            if probs.ndim == 1:
                probs = probs.reshape(-1, 3)
        classes = getattr(self, "_loaded_classes", None)
        if classes is None:
            classes = getattr(self.estimator, "classes_", np.array([0, 1, 2]))
        return _ensure_three_classes(probs, classes)

    def feature_importances(self, feature_names: list[str]) -> pd.DataFrame:
        if self.estimator is None:
            return super().feature_importances(feature_names)
        if hasattr(self.estimator, "feature_importances_"):
            raw = np.asarray(self.estimator.feature_importances_, dtype=float)
        elif hasattr(self.estimator, "feature_importance"):
            raw = np.asarray(self.estimator.feature_importance(importance_type="split"), dtype=float)
        else:
            return super().feature_importances(feature_names)
        total = raw.sum()
        norm = raw / total if total > 0 else raw
        return (
            pd.DataFrame({"feature": feature_names, "importance": norm})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, path: Path) -> None:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        if self.estimator is None:
            raise RuntimeError("Cannot save unfitted LightGBM model.")
        # Save version-safe native LightGBM text booster (no sklearn pickle version warnings!)
        booster = self.estimator.booster_ if hasattr(self.estimator, "booster_") else self.estimator
        lgb_txt = path.with_suffix(".lgb.txt")
        booster.save_model(str(lgb_txt))
        meta = {
            "params": self.params.model_dump(),
            "random_state": self.random_state,
            "lgb_model_file": lgb_txt.name,
            "classes": [int(c) for c in getattr(self.estimator, "classes_", [0, 1, 2])],
        }
        path.with_suffix(".lgb.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        path.write_text(json.dumps({"format": "lgb_txt_v1", "meta": path.with_suffix(".lgb.meta.json").name}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> LightGBMTradingModel:
        import json

        meta_path = path.with_suffix(".lgb.meta.json")
        if meta_path.exists():
            import lightgbm as lgb

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = cls(params=LightGBMParams(**meta["params"]), random_state=meta["random_state"])
            # Load via UTF-8 text (`model_str`) so Windows Git CRLF line endings never trigger LightGBM C++ fatal crashes
            model_txt = (path.parent / meta["lgb_model_file"]).read_text(encoding="utf-8")
            inst.estimator = lgb.Booster(model_str=model_txt)
            inst._loaded_classes = np.array(meta.get("classes", [0, 1, 2]))
            return inst

        # Legacy joblib fallback for previously saved v4 models
        payload = joblib.load(path)
        inst = cls(params=LightGBMParams(**payload["params"]), random_state=payload["random_state"])
        inst.estimator = payload["estimator"]
        return inst


class XGBoostTradingModel(BaseTradingModel):
    """3-class XGBoost classifier with balanced sample weights and early stopping."""

    model_type = "xgboost"

    def __init__(self, params: XGBoostParams | None = None, random_state: int = 42) -> None:
        self.params = params or XGBoostParams()
        self.random_state = random_state
        self.estimator: Any = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, Any]:
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError(
                "xgboost is not installed. Install it via `pip install xgboost` or use `lightgbm`."
            ) from exc

        sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
        self.estimator = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=self.params.n_estimators,
            learning_rate=self.params.learning_rate,
            max_depth=self.params.max_depth,
            min_child_weight=self.params.min_child_weight,
            reg_lambda=self.params.reg_lambda,
            subsample=self.params.subsample,
            colsample_bytree=self.params.colsample_bytree,
            eval_metric="mlogloss",
            early_stopping_rounds=30,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.estimator.fit(
            X_train,
            y_train,
            sample_weight=sample_weights,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return {
            "best_iteration": int(getattr(self.estimator, "best_iteration", self.params.n_estimators)),
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("Model has not been fitted yet.")
        probs = np.asarray(self.estimator.predict_proba(np.asarray(X, dtype=np.float32)), dtype=np.float64)
        classes = getattr(self, "_loaded_classes", None)
        if classes is None:
            classes = getattr(self.estimator, "classes_", np.array([0, 1, 2]))
        return _ensure_three_classes(probs, classes)

    def feature_importances(self, feature_names: list[str]) -> pd.DataFrame:
        if self.estimator is None:
            return super().feature_importances(feature_names)
        try:
            raw = np.asarray(self.estimator.feature_importances_, dtype=float)
        except Exception:
            return super().feature_importances(feature_names)
        total = raw.sum()
        norm = raw / total if total > 0 else raw
        return (
            pd.DataFrame({"feature": feature_names, "importance": norm})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, path: Path) -> None:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        if self.estimator is None:
            raise RuntimeError("Cannot save unfitted XGBoost model.")
        xgb_json = path.with_suffix(".xgb.json")
        self.estimator.save_model(str(xgb_json))
        meta = {
            "params": self.params.model_dump(),
            "random_state": self.random_state,
            "xgb_model_file": xgb_json.name,
            "classes": [int(c) for c in getattr(self.estimator, "classes_", [0, 1, 2])],
        }
        path.with_suffix(".xgb.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        # Also keep lightweight marker at `path` for zip bundlers expecting path to exist
        path.write_text(json.dumps({"format": "xgb_json_v1", "meta": path.with_suffix(".xgb.meta.json").name}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> XGBoostTradingModel:
        import json

        meta_path = path.with_suffix(".xgb.meta.json")
        if meta_path.exists():
            import xgboost as xgb

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = cls(params=XGBoostParams(**meta["params"]), random_state=meta["random_state"])
            est = xgb.XGBClassifier()
            est.load_model(str(path.parent / meta["xgb_model_file"]))
            inst._loaded_classes = np.array(meta.get("classes", [0, 1, 2]))
            inst.estimator = est
            return inst

        # Legacy pickle/joblib fallback for previously saved models
        payload = joblib.load(path)
        inst = cls(params=XGBoostParams(**payload["params"]), random_state=payload["random_state"])
        inst.estimator = payload["estimator"]
        return inst


def _ensure_three_classes(probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Guarantee (N, 3) output ordering for classes [0, 1, 2] even if a split missed a rare class."""
    if probs.shape[1] == 3 and np.array_equal(classes, np.array([0, 1, 2])):
        return probs
    out = np.zeros((probs.shape[0], 3), dtype=np.float64)
    for col_idx, cls_label in enumerate(classes):
        if int(cls_label) in (0, 1, 2):
            out[:, int(cls_label)] = probs[:, col_idx]
    return out
