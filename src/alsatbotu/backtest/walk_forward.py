"""Expanding-window Walk-Forward Validation engine for realistic multi-regime strategy testing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from alsatbotu.backtest.engine import run_backtest
from alsatbotu.config import RiskConfig, Settings
from alsatbotu.features.indicators import get_feature_columns
from alsatbotu.features.labeling import create_classification_target, create_triple_barrier_target
from alsatbotu.models.trainer import _build_model, compute_classification_metrics, predict_proba_with_context


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame
    summary: dict[str, float]


def run_walk_forward_validation(
    featured_df: pd.DataFrame,
    settings: Settings,
    model_type: str = "lightgbm",
    n_splits: int = 4,
    risk_cfg: RiskConfig | None = None,
) -> WalkForwardResult:
    """Run expanding chronological Walk-Forward validation with zero leakage across folds.

    Each fold fits a fresh StandardScaler and model strictly on past data, evaluates on the
    immediately following unseen test window with full commission, slippage, ATR SL/TP,
    Trailing Stop, and Daily Circuit Breaker rules.
    """
    feature_cols = get_feature_columns(featured_df)
    if not feature_cols:
        raise ValueError("No feature columns (feat_*) found in featured_df.")

    lcfg = settings.labeling
    if lcfg.method == "triple_barrier":
        labeled = create_triple_barrier_target(
            featured_df,
            horizon=lcfg.prediction_horizon,
            tp_atr_mult=lcfg.tb_tp_atr_mult,
            sl_atr_mult=lcfg.tb_sl_atr_mult,
            fallback_pct=lcfg.threshold_pct,
        )
    else:
        labeled = create_classification_target(
            featured_df,
            horizon=lcfg.prediction_horizon,
            threshold_pct=lcfg.threshold_pct,
            use_atr_threshold=lcfg.use_atr_threshold,
            atr_multiplier=lcfg.atr_multiplier,
        )

    clean = (
        labeled.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=feature_cols + ["target"])
        .reset_index(drop=True)
    )
    n = len(clean)
    if n < 240:
        raise ValueError(f"Not enough rows for walk-forward validation: {n} (need >= 240)")

    # Reserve initial 40% for first training window, split remaining 60% into `n_splits` test folds
    initial_train = int(n * 0.40)
    fold_size = (n - initial_train) // n_splits
    if fold_size < 30:
        raise ValueError(f"Fold size too small ({fold_size}) for n_splits={n_splits}")

    tf_periods = {"1m": 525600, "5m": 105120, "15m": 35040, "30m": 17520, "1h": 8760, "4h": 2190, "1d": 365}
    periods_per_year = tf_periods.get(settings.data.timeframe, 2190)
    rcfg = risk_cfg or settings.risk
    purge = lcfg.prediction_horizon

    fold_rows: list[dict[str, object]] = []
    for fold_idx in range(n_splits):
        test_start = initial_train + fold_idx * fold_size
        test_end = test_start + fold_size if fold_idx < n_splits - 1 else n
        val_len = max(25, int(test_start * 0.15))
        train_end = test_start - val_len

        eff_purge_tr = purge if train_end > purge + 30 else 0
        eff_purge_va = purge if (test_start - train_end) > purge + 15 else 0
        df_tr = clean.iloc[: train_end - eff_purge_tr].reset_index(drop=True)
        df_va = clean.iloc[train_end : test_start - eff_purge_va].reset_index(drop=True)
        df_te = clean.iloc[test_start:test_end].reset_index(drop=True)

        # Leak-free scaler fit strictly on fold's training window
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(df_tr[feature_cols].to_numpy(dtype=np.float32))
        X_va = scaler.transform(df_va[feature_cols].to_numpy(dtype=np.float32))
        X_te = scaler.transform(df_te[feature_cols].to_numpy(dtype=np.float32))

        y_tr = df_tr["target"].to_numpy(dtype=np.int64)
        y_va = df_va["target"].to_numpy(dtype=np.int64)
        y_te = df_te["target"].to_numpy(dtype=np.int64)

        model = _build_model(model_type, settings)
        model.fit(X_tr, y_tr, X_va, y_va)
        probs = predict_proba_with_context(model, X_te, X_context=X_va)

        cls_m = compute_classification_metrics(y_te, probs)
        bt = run_backtest(df_te, probs, risk_cfg=rcfg, periods_per_year=periods_per_year)
        bm = bt.metrics

        fold_rows.append(
            {
                "fold": fold_idx + 1,
                "train_rows": len(df_tr),
                "test_rows": len(df_te),
                "test_start": str(df_te["timestamp"].iloc[0]),
                "test_end": str(df_te["timestamp"].iloc[-1]),
                "test_macro_f1": round(cls_m["macro_f1"], 4),
                "return_pct": round(bm["total_return_pct"], 2),
                "buy_hold_pct": round(bm["buy_hold_return_pct"], 2),
                "max_drawdown_pct": round(bm["max_drawdown_pct"], 2),
                "sharpe": round(bm["sharpe_ratio"], 2),
                "trades": int(bm["total_trades"]),
                "win_rate_pct": round(bm["win_rate_pct"], 1),
                "commission_paid": round(bm["total_commission_paid"], 2),
            }
        )

    folds_df = pd.DataFrame(fold_rows)
    outperformed = (folds_df["return_pct"] > folds_df["buy_hold_pct"]).mean() * 100.0
    summary = {
        "n_splits": float(n_splits),
        "mean_macro_f1": float(folds_df["test_macro_f1"].mean()),
        "mean_return_pct": float(folds_df["return_pct"].mean()),
        "mean_buy_hold_pct": float(folds_df["buy_hold_pct"].mean()),
        "worst_drawdown_pct": float(folds_df["max_drawdown_pct"].min()),
        "mean_sharpe": float(folds_df["sharpe"].mean()),
        "total_trades": float(folds_df["trades"].sum()),
        "mean_win_rate_pct": float(folds_df["win_rate_pct"].mean()),
        "outperformed_bh_folds_pct": float(outperformed),
    }
    return WalkForwardResult(folds=folds_df, summary=summary)
