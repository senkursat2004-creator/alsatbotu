"""Validation-weighted soft-voting Ensemble combining LightGBM, XGBoost, and Temporal Transformer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from alsatbotu.config import ModelConfig
from alsatbotu.models.base import BaseTradingModel
from alsatbotu.models.gbm import LightGBMTradingModel, XGBoostTradingModel
from alsatbotu.models.lstm import LSTMTradingModel
from alsatbotu.models.transformer import TemporalTransformerTradingModel


class EnsembleTradingModel(BaseTradingModel):
    """Combines tabular GBMs and deep sequence models via validation-weighted probability blending."""

    model_type = "ensemble"

    def __init__(
        self,
        model_cfg: ModelConfig | None = None,
        members: list[str] | None = None,
    ) -> None:
        self.model_cfg = model_cfg or ModelConfig()
        default_members = ["lightgbm", "transformer"]
        if importlib.util.find_spec("xgboost") is not None:
            default_members.insert(1, "xgboost")
        self.member_names: list[str] = members or default_members
        self.models: dict[str, BaseTradingModel] = {}
        self.weights: dict[str, float] = {}

    def _instantiate(self, name: str) -> BaseTradingModel:
        if name == "lightgbm":
            return LightGBMTradingModel(self.model_cfg.lightgbm, self.model_cfg.random_state)
        if name == "xgboost":
            return XGBoostTradingModel(self.model_cfg.xgboost, self.model_cfg.random_state)
        if name == "lstm":
            return LSTMTradingModel(
                self.model_cfg.lstm, self.model_cfg.lookback_window, self.model_cfg.random_state
            )
        if name == "transformer":
            return TemporalTransformerTradingModel(
                self.model_cfg.transformer, self.model_cfg.lookback_window, self.model_cfg.random_state
            )
        raise ValueError(f"Unsupported ensemble member: {name}")

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        train_groups: np.ndarray | None = None,
        val_groups: np.ndarray | None = None,
    ) -> dict[str, Any]:
        member_scores: dict[str, float] = {}
        member_weights_raw: dict[str, float] = {}
        member_histories: dict[str, Any] = {}

        for name in self.member_names:
            model = self._instantiate(name)
            if name in ("lstm", "transformer") and (train_groups is not None or val_groups is not None):
                hist = model.fit(
                    X_train, y_train, X_val, y_val,
                    train_groups=train_groups, val_groups=val_groups,
                )  # type: ignore[call-arg]
            else:
                hist = model.fit(X_train, y_train, X_val, y_val)
            val_probs = model.predict_proba(X_val)
            # Exclude sequence-model warmup rows from validation F1 comparison so deep nets aren't penalized
            lb = getattr(model, "lookback_window", 1) if name in ("lstm", "transformer") else 1
            eval_start = min(lb - 1, max(0, len(y_val) - 10))
            val_f1 = float(
                f1_score(
                    y_val[eval_start:],
                    np.argmax(val_probs[eval_start:], axis=1),
                    average="macro",
                    zero_division=0,
                )
            )
            self.models[name] = model
            member_scores[name] = val_f1
            # Weight by above-chance F1 so stronger models dominate random-chance (~0.33) models
            member_weights_raw[name] = max(val_f1 - 0.30, 0.05)
            member_histories[name] = {k: v for k, v in hist.items() if not isinstance(v, list)}

        total_score = sum(member_weights_raw.values())
        self.weights = {name: round(score / total_score, 4) for name, score in member_weights_raw.items()}

        return {
            "members": list(self.models.keys()),
            "weights": self.weights,
            "member_val_f1": {k: round(v, 4) for k, v in member_scores.items()},
            "member_histories": member_histories,
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.models:
            raise RuntimeError("EnsembleTradingModel has not been fitted yet.")
        blended = np.zeros((len(X), 3), dtype=np.float64)
        total_w = 0.0
        for name, model in self.models.items():
            w = float(self.weights.get(name, 1.0 / len(self.models)))
            blended += w * model.predict_proba(X)
            total_w += w
        if total_w > 0:
            blended /= total_w
        return blended

    def feature_importances(self, feature_names: list[str]) -> pd.DataFrame:
        acc = np.zeros(len(feature_names), dtype=float)
        used = 0.0
        for name, model in self.models.items():
            imp_df = model.feature_importances(feature_names)
            if imp_df["importance"].sum() > 0:
                w = float(self.weights.get(name, 1.0))
                aligned = imp_df.set_index("feature").reindex(feature_names)["importance"].fillna(0.0).to_numpy()
                acc += w * aligned
                used += w
        if used > 0:
            acc /= used
            total = acc.sum()
            if total > 0:
                acc /= total
        return (
            pd.DataFrame({"feature": feature_names, "importance": acc})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, path: Path) -> None:
        """Save ensemble manifest and all member models inside `path` directory."""
        ens_dir = path if path.suffix == "" else path.parent
        ens_dir.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, Any] = {
            "member_names": list(self.models.keys()),
            "weights": self.weights,
            "model_cfg": self.model_cfg.model_dump(),
            "files": {},
        }
        for name, model in self.models.items():
            ext = "pt" if name in ("lstm", "transformer") else "joblib"
            fname = f"member_{name}.{ext}"
            model.save(ens_dir / fname)
            manifest["files"][name] = fname
        (ens_dir / "ensemble_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> EnsembleTradingModel:
        ens_dir = path if path.is_dir() else path.parent
        manifest = json.loads((ens_dir / "ensemble_manifest.json").read_text(encoding="utf-8"))
        inst = cls(
            model_cfg=ModelConfig(**manifest["model_cfg"]),
            members=manifest["member_names"],
        )
        inst.weights = manifest["weights"]
        for name, fname in manifest["files"].items():
            fpath = ens_dir / fname
            if name == "lightgbm":
                inst.models[name] = LightGBMTradingModel.load(fpath)
            elif name == "xgboost":
                inst.models[name] = XGBoostTradingModel.load(fpath)
            elif name == "lstm":
                inst.models[name] = LSTMTradingModel.load(fpath)
            elif name == "transformer":
                inst.models[name] = TemporalTransformerTradingModel.load(fpath)
        return inst
