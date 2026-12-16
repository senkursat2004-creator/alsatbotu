"""Abstract base class and shared result containers for trading models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class BaseTradingModel(ABC):
    """Unified interface for tabular (GBM) and sequence (LSTM) directional classifiers."""

    model_type: str = "base"

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, Any]:
        """Train model and return training history / diagnostics."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return (N, 3) array of class probabilities for [SELL, HOLD, BUY]."""

    def feature_importances(self, feature_names: list[str]) -> pd.DataFrame:
        """Return DataFrame with columns ['feature', 'importance'] sorted descending."""
        return pd.DataFrame({"feature": feature_names, "importance": np.zeros(len(feature_names))})

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist model weights to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> BaseTradingModel:
        """Load model weights from disk."""


@dataclass
class TrainingResult:
    """Complete output of a training and evaluation run."""

    model_type: str
    symbol: str
    timeframe: str
    model: BaseTradingModel
    feature_cols: list[str]
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    confusion_matrix: list[list[int]]
    feature_importance: pd.DataFrame
    test_probabilities: np.ndarray
    test_df: pd.DataFrame
    history: dict[str, Any] = field(default_factory=dict)
    artifact_path: Path | None = None
