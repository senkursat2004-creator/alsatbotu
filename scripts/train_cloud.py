"""Cloud / Google Colab GPU training script for large multi-source AlSatBotu models.

Usage on Google Colab / Kaggle / RunPod:
    python scripts/train_cloud.py --symbol BTC/USDT --timeframe 1h --preset large --months 12 --export-zip /content/drive/MyDrive/alsatbotu_model.zip
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.backtest import run_backtest
from alsatbotu.config import load_settings
from alsatbotu.data import enrich_with_external_sources, fetch_binance_vision_monthly, fetch_ohlcv
from alsatbotu.features import add_technical_features, prepare_datasets
from alsatbotu.models import export_artifact_zip, train_and_evaluate
from alsatbotu.models.trainer import predict_proba_with_context

TRANSFORMER_PRESETS = {
    "small": {"d_model": 64, "nhead": 4, "num_layers": 2, "dim_feedforward": 256, "epochs": 10, "batch_size": 64},
    "medium": {"d_model": 128, "nhead": 8, "num_layers": 4, "dim_feedforward": 512, "epochs": 25, "batch_size": 128},
    "large": {"d_model": 256, "nhead": 8, "num_layers": 6, "dim_feedforward": 1024, "epochs": 40, "batch_size": 128},
}


def fetch_multi_month_history(symbol: str, timeframe: str, months_back: int) -> tuple:
    """Try Binance Data Vision bulk archives first; fall back to CCXT/REST."""
    now = datetime.now(timezone.utc)
    by_year: dict[int, list[int]] = {}
    y, m = now.year, now.month - 1
    for _ in range(months_back):
        if m <= 0:
            y -= 1
            m = 12
        by_year.setdefault(y, []).append(m)
        m -= 1

    import pandas as pd

    parts = []
    for yr, mlist in sorted(by_year.items()):
        try:
            parts.append(fetch_binance_vision_monthly(symbol=symbol, timeframe=timeframe, year=yr, months=sorted(mlist)))
        except Exception as exc:
            print(f"[WARN] Binance Data Vision {yr} skipped: {exc}")

    if parts:
        # Also append the current incomplete month via REST/CCXT so newest market regime is included
        try:
            recent_df, _ = fetch_ohlcv(symbol=symbol, timeframe=timeframe, limit=300, source="auto")
            parts.append(recent_df)
        except Exception:
            pass
        combined = pd.concat(parts, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        return combined, "binance_data_vision"

    return fetch_ohlcv(symbol=symbol, timeframe=timeframe, limit=months_back * 720, source="auto")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud GPU Multi-Source Model Trainer for AlSatBotu")
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument(
        "--multi-asset",
        default=None,
        help="Comma-separated symbols for joint multi-asset panel training (e.g. BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,AVAX/USDT)",
    )
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--model", choices=["ensemble", "transformer", "lightgbm", "xgboost", "lstm"], default="ensemble")
    parser.add_argument("--preset", choices=["small", "medium", "large"], default="small")
    parser.add_argument("--months", type=int, default=36, help="Months of historical data to pull (default: 36 = 3 years)")
    parser.add_argument("--train-ratio", type=float, default=0.78, help="Chronological train split ratio (default: 0.78)")
    parser.add_argument("--val-ratio", type=float, default=0.16, help="Chronological validation split ratio (default: 0.16)")
    parser.add_argument("--test-ratio", type=float, default=0.06, help="Chronological recent holdout test ratio (default: 0.06 ~= last 1-2 months)")
    parser.add_argument("--labeling", choices=["triple_barrier", "atr_adaptive", "fixed"], default="triple_barrier")
    parser.add_argument("--horizon", type=int, default=12, help="Labeling horizon in candles")
    parser.add_argument("--no-external", action="store_true", help="Disable external Futures/Macro/Sentiment enrichment")
    parser.add_argument("--use-finbert", action="store_true", help="Score crypto RSS news with FinBERT (GPU recommended)")
    parser.add_argument("--export-zip", default=None, help="Output .zip path for Colab -> Local transfer")
    args = parser.parse_args()

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"=== AlSatBotu Cloud Trainer v5 | Device: {device_name} | "
        f"TF: {args.timeframe} | Model: {args.model} ({args.preset}) | Labeling: {args.labeling} | "
        f"Split: {args.train_ratio:.2f}/{args.val_ratio:.2f}/{args.test_ratio:.2f} ==="
    )

    settings = load_settings()
    settings.data.symbol = args.symbol
    settings.data.timeframe = args.timeframe
    settings.labeling.method = args.labeling
    settings.labeling.prediction_horizon = args.horizon
    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    settings.labeling.train_ratio = args.train_ratio / ratio_sum
    settings.labeling.val_ratio = args.val_ratio / ratio_sum
    settings.labeling.test_ratio = args.test_ratio / ratio_sum
    settings.risk.use_atr_sl_tp = True
    settings.risk.sl_atr_mult = 1.60
    settings.risk.tp_atr_mult = 2.80
    settings.risk.trend_filter_ema200 = True

    if args.model in ("transformer", "ensemble"):
        preset = TRANSFORMER_PRESETS[args.preset]
        for k, v in preset.items():
            setattr(settings.model.transformer, k, v)

    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from alsatbotu.features.indicators import get_feature_columns
    from alsatbotu.features.labeling import DatasetSplits, create_classification_target, create_triple_barrier_target

    if args.multi_asset:
        panel_symbols = [s.strip().upper() for s in args.multi_asset.split(",") if s.strip()]
        panel_frames: list[pd.DataFrame] = []
        ext_used = []
        total_candles = 0
        data_source = "binance_data_vision_multi_asset"

        for sym in panel_symbols:
            sdf, _src = fetch_multi_month_history(sym, args.timeframe, args.months)
            total_candles += len(sdf)
            wdf = sdf
            if not args.no_external:
                wdf, rep = enrich_with_external_sources(
                    base_df=sdf,
                    symbol=sym,
                    timeframe=args.timeframe,
                    include_funding=True,
                    include_fear_greed=True,
                    include_macro=True,
                    include_news=False,
                    use_finbert=False,
                    cross_symbols=["ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"],
                )
                ext_used = sorted(set(ext_used) | set(rep.sources_used))
            fdf = add_technical_features(wdf, settings.features, timeframe=args.timeframe)
            if args.labeling == "triple_barrier":
                ldf = create_triple_barrier_target(
                    fdf,
                    horizon=settings.labeling.prediction_horizon,
                    tp_atr_mult=settings.labeling.tb_tp_atr_mult,
                    sl_atr_mult=settings.labeling.tb_sl_atr_mult,
                    fallback_pct=settings.labeling.threshold_pct,
                )
            else:
                ldf = create_classification_target(
                    fdf,
                    horizon=settings.labeling.prediction_horizon,
                    threshold_pct=settings.labeling.threshold_pct,
                    use_atr_threshold=settings.labeling.use_atr_threshold,
                    atr_multiplier=settings.labeling.atr_multiplier,
                )
            ldf["asset_symbol"] = sym
            panel_frames.append(ldf)
            print(f"Prepared panel asset {sym}: {len(ldf):,} labeled rows")

        # Align common stationary features across panel assets, excluding weekday memorization features (`feat_dow_*`)
        panel_exclude = {"feat_dow_sin", "feat_dow_cos"}
        common_feats = sorted(
            set.intersection(*(set(get_feature_columns(f)) for f in panel_frames)) - panel_exclude
        )
        # Regularize GBMs on correlated multi-asset panels so trees learn asset technicals instead of memorizing dates
        n_assets = max(1, len(panel_symbols))
        settings.model.lightgbm.max_depth = 4
        settings.model.lightgbm.num_leaves = 15
        settings.model.lightgbm.colsample_bytree = 0.55
        settings.model.lightgbm.min_child_samples = max(60, n_assets * 15)
        settings.model.lightgbm.reg_lambda = 2.0
        settings.model.xgboost.max_depth = 4
        settings.model.xgboost.colsample_bytree = 0.55
        settings.model.xgboost.min_child_weight = float(max(10, n_assets * 3))
        settings.model.xgboost.reg_lambda = 2.0
        all_panel = pd.concat(panel_frames, ignore_index=True)
        all_panel = (
            all_panel.replace([np.inf, -np.inf], np.nan)
            .dropna(subset=common_feats + ["target"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        # Strict chronological global timestamp cutoffs with purge/embargo gap (zero future leakage!)
        uniq_ts = np.sort(all_panel["timestamp"].unique())
        purge = settings.labeling.prediction_horizon
        idx_tr = int(len(uniq_ts) * settings.labeling.train_ratio)
        idx_va = int(len(uniq_ts) * (settings.labeling.train_ratio + settings.labeling.val_ratio))
        t_train_end = uniq_ts[max(1, idx_tr - purge)]
        t_val_start = uniq_ts[idx_tr]
        t_val_end = uniq_ts[max(idx_tr + 1, idx_va - purge)]
        t_test_start = uniq_ts[idx_va]

        # Sort by (asset_symbol, timestamp) so each asset's time series is strictly contiguous
        df_train = (
            all_panel[all_panel["timestamp"] <= t_train_end]
            .sort_values(["asset_symbol", "timestamp"])
            .reset_index(drop=True)
        )
        df_val_all = (
            all_panel[(all_panel["timestamp"] >= t_val_start) & (all_panel["timestamp"] <= t_val_end)]
            .sort_values(["asset_symbol", "timestamp"])
            .reset_index(drop=True)
        )
        df_test_all = (
            all_panel[all_panel["timestamp"] >= t_test_start]
            .sort_values(["asset_symbol", "timestamp"])
            .reset_index(drop=True)
        )

        # Use ALL panel assets for validation early-stopping & ensemble weighting (prevents single-coin overfitting),
        # while evaluating final out-of-sample backtest on the primary symbol (`args.symbol`).
        df_val_eval = df_val_all if len(df_val_all) >= 50 else df_train
        df_test_primary = df_test_all[df_test_all["asset_symbol"] == args.symbol].reset_index(drop=True)
        if len(df_test_primary) < 50:
            df_test_primary = df_test_all

        # Prune zero-variance training columns before scaling
        tr_stds = np.std(df_train[common_feats].to_numpy(dtype=np.float64), axis=0)
        active_common = [c for c, s in zip(common_feats, tr_stds) if np.isfinite(s) and s > 1e-10]
        if active_common:
            common_feats = active_common

        scaler = StandardScaler()
        X_train = scaler.fit_transform(df_train[common_feats].to_numpy(dtype=np.float32))
        X_val = scaler.transform(df_val_eval[common_feats].to_numpy(dtype=np.float32))
        X_test = scaler.transform(df_test_primary[common_feats].to_numpy(dtype=np.float32))

        splits = DatasetSplits(
            feature_cols=common_feats,
            scaler=scaler,
            X_train=X_train,
            y_train=df_train["target"].to_numpy(dtype=np.int64),
            df_train=df_train,
            X_val=X_val,
            y_val=df_val_eval["target"].to_numpy(dtype=np.int64),
            df_val=df_val_eval,
            X_test=X_test,
            y_test=df_test_primary["target"].to_numpy(dtype=np.int64),
            df_test=df_test_primary,
        )
        raw_df = all_panel
        print(f"Multi-asset panel ready ({len(panel_symbols)} assets, {total_candles:,} raw candles, {len(common_feats)} common features)")
    else:
        raw_df, data_source = fetch_multi_month_history(args.symbol, args.timeframe, args.months)
        print(f"Loaded {len(raw_df):,} candles from {data_source}")

        work_df = raw_df
        ext_used = []
        if not args.no_external:
            work_df, report = enrich_with_external_sources(
                base_df=raw_df,
                symbol=args.symbol,
                timeframe=args.timeframe,
                include_funding=True,
                include_fear_greed=True,
                include_macro=True,
                include_news=False,
                use_finbert=False,
                cross_symbols=["ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"],
            )
            ext_used = report.sources_used
            print(f"External sources attached: {ext_used} (+{len(report.added_features)} features)")
            if report.sources_failed:
                print(f"External sources skipped: {list(report.sources_failed.keys())}")

        featured_df = add_technical_features(work_df, settings.features, timeframe=args.timeframe)
        splits = prepare_datasets(featured_df, settings.labeling)

    cls_dist = {int(k): int(v) for k, v in zip(*np.unique(splits.y_train, return_counts=True))}
    print(
        f"Leak-free splits -> Train: {len(splits.df_train):,} | Val: {len(splits.df_val):,} | "
        f"Test: {len(splits.df_test):,} | Features: {len(splits.feature_cols)} | Train classes: {cls_dist}"
    )

    training = train_and_evaluate(splits=splits, settings=settings, model_type=args.model, save_artifact=True)

    # Calibrate confidence threshold & trend filter strictly on VALIDATION set (zero test leakage!)
    tf_periods = {"15m": 35040, "1h": 8760, "4h": 2190, "1d": 365}
    periods_per_year = tf_periods.get(args.timeframe, 2190)

    train_groups = splits.df_train["asset_symbol"].to_numpy() if "asset_symbol" in splits.df_train.columns else None
    val_groups = splits.df_val["asset_symbol"].to_numpy() if "asset_symbol" in splits.df_val.columns else None
    val_probs = predict_proba_with_context(
        training.model,
        splits.X_val,
        X_context=splits.X_train,
        eval_groups=val_groups,
        context_groups=train_groups,
    )
    # If multi-asset validation panel, calibrate backtest strictly on primary symbol's contiguous slice
    if "asset_symbol" in splits.df_val.columns:
        prim_mask = (splits.df_val["asset_symbol"] == args.symbol).to_numpy()
        cal_df = splits.df_val.loc[prim_mask].reset_index(drop=True)
        cal_probs = val_probs[prim_mask]
        if len(cal_df) < 50:
            cal_df, cal_probs = splits.df_val, val_probs
    else:
        cal_df, cal_probs = splits.df_val, val_probs

    best_conf = 0.44
    best_trend = True
    best_score = -1e9
    min_cal_trades = max(8, len(cal_df) // 90)
    for use_tf in [True, False]:
        for cand_conf in [0.42, 0.44, 0.46, 0.48, 0.50, 0.54, 0.58]:
            cand_risk = settings.risk.model_copy(
                update={"confidence_threshold": cand_conf, "trend_filter_ema200": use_tf}
            )
            val_bt = run_backtest(cal_df, cal_probs, risk_cfg=cand_risk, periods_per_year=periods_per_year)
            trades = val_bt.metrics["total_trades"]
            if trades >= min_cal_trades:
                score = val_bt.metrics["sharpe_ratio"] + 0.05 * val_bt.metrics["total_return_pct"]
                if score > best_score:
                    best_score = score
                    best_conf = cand_conf
                    best_trend = use_tf

    calibrated_risk = settings.risk.model_copy(
        update={"confidence_threshold": best_conf, "trend_filter_ema200": best_trend}
    )
    print(f"Validation-calibrated -> confidence: {best_conf:.2f} | trend_filter_ema200: {best_trend}")
    backtest = run_backtest(
        training.test_df,
        training.test_probabilities,
        risk_cfg=calibrated_risk,
        periods_per_year=periods_per_year,
    )

    zip_path = None
    if training.artifact_path is not None:
        # Persist calibrated parameters into metadata.json before zipping so run_bot.py can read them
        meta_file = training.artifact_path / "metadata.json"
        if meta_file.exists():
            meta_obj = json.loads(meta_file.read_text(encoding="utf-8"))
            meta_obj["calibrated_confidence_threshold"] = best_conf
            meta_obj["calibrated_trend_filter_ema200"] = best_trend
            meta_file.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        out_zip = Path(args.export_zip) if args.export_zip else training.artifact_path.with_suffix(".zip")
        zip_path = export_artifact_zip(training.artifact_path, out_zip)

    summary = {
        "device": device_name,
        "data_source": data_source,
        "external_sources": ext_used,
        "candles": len(raw_df),
        "features": len(splits.feature_cols),
        "model": args.model,
        "history": {k: v for k, v in training.history.items() if not isinstance(v, list)},
        "val_metrics": training.val_metrics,
        "test_metrics": training.test_metrics,
        "calibrated_confidence_threshold": best_conf,
        "calibrated_trend_filter_ema200": best_trend,
        "backtest_metrics": backtest.metrics,
        "exported_zip": str(zip_path) if zip_path else None,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
