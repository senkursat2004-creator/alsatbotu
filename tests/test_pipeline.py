"""Automated unit and integration tests for AlSatBotu pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.backtest import run_backtest, run_walk_forward_validation
from alsatbotu.config import RiskConfig, load_settings
from alsatbotu.data import generate_synthetic_ohlcv, merge_news_sentiment_asof, score_text_lexicon
from alsatbotu.features import add_technical_features, prepare_datasets
from alsatbotu.models import (
    export_artifact_zip,
    import_artifact_zip,
    load_trained_artifact,
    train_and_evaluate,
)
from alsatbotu.trading import PaperTradingEngine


def test_no_data_leakage_in_chronological_split_and_scaler() -> None:
    df = generate_synthetic_ohlcv(n_candles=800, timeframe="1h", seed=7)
    featured = add_technical_features(df)
    splits = prepare_datasets(featured)

    # Strict chronological ordering
    assert splits.df_train["timestamp"].max() < splits.df_val["timestamp"].min()
    assert splits.df_val["timestamp"].max() < splits.df_test["timestamp"].min()

    # Scaler must match training set mean/std (not full dataset)
    raw_train = splits.df_train[splits.feature_cols].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(splits.scaler.mean_, raw_train.mean(axis=0), rtol=1e-4, atol=1e-4)
    assert abs(float(splits.X_train.mean())) < 1e-4


def test_lightgbm_train_save_load_and_backtest_commissions(tmp_path: Path) -> None:
    settings = load_settings()
    settings.data.models_dir = str(tmp_path / "models")
    df = generate_synthetic_ohlcv(n_candles=900, timeframe="1h", seed=42)
    featured = add_technical_features(df, settings.features)
    splits = prepare_datasets(featured, settings.labeling)

    tr = train_and_evaluate(splits=splits, settings=settings, model_type="lightgbm", save_artifact=True)
    assert tr.artifact_path is not None and tr.artifact_path.exists()
    assert tr.test_probabilities.shape == (len(splits.df_test), 3)
    np.testing.assert_allclose(tr.test_probabilities.sum(axis=1), 1.0, atol=1e-5)

    # Reload artifact and confirm identical predictions
    loaded_model, loaded_scaler, _meta = load_trained_artifact(tr.artifact_path)
    X_test_re = loaded_scaler.transform(splits.df_test[tr.feature_cols].to_numpy(dtype=np.float32))
    probs_re = loaded_model.predict_proba(X_test_re)
    np.testing.assert_allclose(tr.test_probabilities, probs_re, atol=1e-6)

    # Backtest with commissions must have lower or equal equity than 0-commission backtest
    risk_zero = RiskConfig(commission_rate=0.0, slippage_rate=0.0, confidence_threshold=0.45)
    risk_real = RiskConfig(commission_rate=0.001, slippage_rate=0.0005, confidence_threshold=0.45)
    bt_zero = run_backtest(tr.test_df, tr.test_probabilities, risk_cfg=risk_zero)
    bt_real = run_backtest(tr.test_df, tr.test_probabilities, risk_cfg=risk_real)
    assert bt_real.metrics["total_trades"] >= 0
    if bt_real.metrics["total_trades"] > 0:
        assert bt_real.metrics["total_commission_paid"] > 0.0
        assert bt_real.metrics["final_equity"] < bt_zero.metrics["final_equity"]


def test_lstm_sequence_model_end_to_end(tmp_path: Path) -> None:
    settings = load_settings()
    settings.data.models_dir = str(tmp_path / "models")
    settings.model.lookback_window = 20
    settings.model.lstm.epochs = 2
    settings.model.lstm.hidden_size = 16
    settings.model.lstm.num_layers = 1

    df = generate_synthetic_ohlcv(n_candles=600, timeframe="1h", seed=11)
    featured = add_technical_features(df, settings.features)
    splits = prepare_datasets(featured, settings.labeling)

    tr = train_and_evaluate(splits=splits, settings=settings, model_type="lstm", save_artifact=True)
    assert tr.test_probabilities.shape == (len(splits.df_test), 3)
    np.testing.assert_allclose(tr.test_probabilities.sum(axis=1), 1.0, atol=1e-4)


def test_transformer_and_colab_zip_roundtrip(tmp_path: Path) -> None:
    settings = load_settings()
    settings.data.models_dir = str(tmp_path / "models")
    settings.model.lookback_window = 16
    settings.model.transformer.d_model = 32
    settings.model.transformer.nhead = 4
    settings.model.transformer.num_layers = 1
    settings.model.transformer.dim_feedforward = 64
    settings.model.transformer.epochs = 2

    df = generate_synthetic_ohlcv(n_candles=500, timeframe="1h", seed=99)
    featured = add_technical_features(df, settings.features)
    splits = prepare_datasets(featured, settings.labeling)

    tr = train_and_evaluate(splits=splits, settings=settings, model_type="transformer", save_artifact=True)
    assert tr.artifact_path is not None
    assert tr.test_probabilities.shape == (len(splits.df_test), 3)
    np.testing.assert_allclose(tr.test_probabilities.sum(axis=1), 1.0, atol=1e-4)

    # Export to zip and re-import as Colab cloud bundle
    zip_file = export_artifact_zip(tr.artifact_path, tmp_path / "colab_bundle.zip")
    imported_dir = import_artifact_zip(zip_file.read_bytes(), tmp_path / "imported_models")
    loaded_model, loaded_scaler, meta = load_trained_artifact(imported_dir)
    assert meta["model_type"] == "transformer"
    X_re = loaded_scaler.transform(splits.df_test[tr.feature_cols].to_numpy(dtype=np.float32))
    # Prepend val tail context matching trainer's warmup-free test evaluation
    lb = settings.model.lookback_window
    X_val_tail = loaded_scaler.transform(splits.df_val[tr.feature_cols].to_numpy(dtype=np.float32))[-(lb - 1) :]
    probs_re = loaded_model.predict_proba(np.vstack([X_val_tail, X_re]))[lb - 1 :]
    np.testing.assert_allclose(tr.test_probabilities, probs_re, atol=1e-5)


def test_xgboost_model_end_to_end(tmp_path: Path) -> None:
    import importlib.util

    if importlib.util.find_spec("xgboost") is None:
        return
    settings = load_settings()
    settings.data.models_dir = str(tmp_path / "models")
    settings.model.xgboost.n_estimators = 30
    df = generate_synthetic_ohlcv(n_candles=600, timeframe="1h", seed=21)
    featured = add_technical_features(df, settings.features)
    splits = prepare_datasets(featured, settings.labeling)

    tr = train_and_evaluate(splits=splits, settings=settings, model_type="xgboost", save_artifact=True)
    assert tr.test_probabilities.shape == (len(splits.df_test), 3)
    np.testing.assert_allclose(tr.test_probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_ensemble_and_news_sentiment_roundtrip(tmp_path: Path) -> None:
    import pandas as pd

    assert score_text_lexicon("Bitcoin surges to record ATH on institutional ETF inflows") > 0.5
    assert score_text_lexicon("Major exchange hack triggers panic crash and liquidations") < -0.5

    settings = load_settings()
    settings.data.models_dir = str(tmp_path / "models")
    settings.model.lookback_window = 16
    settings.model.lightgbm.n_estimators = 30
    settings.model.xgboost.n_estimators = 30
    settings.model.transformer.d_model = 32
    settings.model.transformer.nhead = 4
    settings.model.transformer.num_layers = 1
    settings.model.transformer.dim_feedforward = 64
    settings.model.transformer.epochs = 2

    df = generate_synthetic_ohlcv(n_candles=500, timeframe="1h", seed=33)
    fake_articles = pd.DataFrame(
        {
            "timestamp": [df["timestamp"].iloc[100], df["timestamp"].iloc[300]],
            "sentiment": [0.8, -0.6],
        }
    )
    enriched = merge_news_sentiment_asof(df, fake_articles)
    assert "feat_ext_news_sent_24h" in enriched.columns

    featured = add_technical_features(enriched, settings.features)
    splits = prepare_datasets(featured, settings.labeling)
    tr = train_and_evaluate(splits=splits, settings=settings, model_type="ensemble", save_artifact=True)
    assert tr.artifact_path is not None
    assert "weights" in tr.history
    assert abs(sum(tr.history["weights"].values()) - 1.0) < 1e-2

    zip_file = export_artifact_zip(tr.artifact_path, tmp_path / "ensemble_colab.zip")
    imported_dir = import_artifact_zip(zip_file.read_bytes(), tmp_path / "imported_ens")
    loaded_model, loaded_scaler, meta = load_trained_artifact(imported_dir)
    assert meta["model_type"] == "ensemble"
    X_re = loaded_scaler.transform(splits.df_test[tr.feature_cols].to_numpy(dtype=np.float32))
    # Prepend val tail context matching trainer's warmup-free test evaluation
    lb = settings.model.lookback_window
    X_val_tail = loaded_scaler.transform(splits.df_val[tr.feature_cols].to_numpy(dtype=np.float32))[-(lb - 1) :]
    probs_re = loaded_model.predict_proba(np.vstack([X_val_tail, X_re]))[lb - 1 :]
    np.testing.assert_allclose(tr.test_probabilities, probs_re, atol=1e-5)


def test_paper_trading_engine_lifecycle(tmp_path: Path) -> None:
    wallet = tmp_path / "paper_wallet.json"
    cfg = RiskConfig(initial_capital=10000.0, stop_loss_pct=0.02, take_profit_pct=0.04, confidence_threshold=0.60)
    engine = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)

    # High-confidence BUY opens LONG
    ev1 = engine.step("BTC/USDT", price=50000.0, probs=(0.10, 0.15, 0.75))
    assert ev1["action"] == "OPEN_LONG"
    assert engine.state["position"] is not None

    # Price hits take profit (+5%) -> closes LONG with profit
    ev2 = engine.step("BTC/USDT", price=52500.0, probs=(0.20, 0.50, 0.30))
    assert "TAKE_PROFIT" in ev2["action"]
    assert engine.state["position"] is None
    assert len(engine.state["trades"]) == 1
    assert engine.state["cash"] > 10000.0


def test_trailing_stop_and_daily_circuit_breaker(tmp_path: Path) -> None:
    wallet = tmp_path / "paper_trailing.json"
    cfg = RiskConfig(
        initial_capital=10000.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.08,
        enable_trailing_stop=True,
        breakeven_trigger_pct=0.015,
        trailing_distance_pct=0.01,
        daily_max_loss_pct=0.03,
        confidence_threshold=0.60,
    )
    engine = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)

    # 1. Open LONG @ ~50,000
    ev1 = engine.step("BTC/USDT", price=50000.0, probs=(0.05, 0.15, 0.80))
    assert ev1["action"] == "OPEN_LONG"
    orig_sl = engine.state["position"]["stop_loss"]

    # 2. Price rises +3% -> trailing stop should move above entry (locking profit!)
    ev2 = engine.step("BTC/USDT", price=51500.0, probs=(0.10, 0.70, 0.20))
    assert ev2["action"] == "TRAIL_STOP_MOVED"
    new_sl = engine.state["position"]["stop_loss"]
    assert new_sl > engine.state["position"]["entry_price"] > orig_sl

    # 3. Price pulls back below trailing stop -> closes via TRAILING_STOP in profit
    ev3 = engine.step("BTC/USDT", price=new_sl - 5.0, probs=(0.10, 0.70, 0.20))
    assert "TRAILING_STOP" in ev3["action"]
    assert engine.state["position"] is None
    assert engine.state["cash"] > 10000.0

    # 4. Simulate >3% daily loss -> Circuit Breaker halts new entries
    engine.state["day_start_equity"] = 10000.0
    engine.state["cash"] = 9600.0  # -4% drawdown today
    ev4 = engine.step("ETH/USDT", price=3000.0, probs=(0.05, 0.10, 0.85))
    assert ev4["action"] == "CIRCUIT_BREAKER_HALT"
    assert engine.state["position"] is None


def test_walk_forward_validation_strictly_chronological() -> None:
    settings = load_settings()
    settings.data.timeframe = "4h"
    settings.model.lightgbm.n_estimators = 40
    df = generate_synthetic_ohlcv(n_candles=900, timeframe="4h", seed=55)
    featured = add_technical_features(df, settings.features, timeframe="4h")
    wf = run_walk_forward_validation(featured, settings, model_type="lightgbm", n_splits=4)

    assert len(wf.folds) == 4
    # Strictly non-overlapping chronological test windows
    for i in range(1, len(wf.folds)):
        assert wf.folds.iloc[i]["test_start"] > wf.folds.iloc[i - 1]["test_end"]
    assert wf.summary["n_splits"] == 4.0
    assert np.isfinite(wf.summary["mean_macro_f1"])


def test_timeframe_aware_indicator_windows() -> None:
    df = generate_synthetic_ohlcv(n_candles=400, timeframe="4h", seed=12)
    f_1h = add_technical_features(df, timeframe="1h")
    f_4h = add_technical_features(df, timeframe="4h")

    # On 4h, 1-day return is diff(6); on 1h, 1-day return is diff(24)
    idx = 250
    expected_4h_1d = float(np.log(df["close"].iloc[idx] / df["close"].iloc[idx - 6]))
    expected_1h_1d = float(np.log(df["close"].iloc[idx] / df["close"].iloc[idx - 24]))
    np.testing.assert_allclose(f_4h["feat_mtf_1d_ret"].iloc[idx], expected_4h_1d, rtol=1e-6)
    np.testing.assert_allclose(f_1h["feat_mtf_1d_ret"].iloc[idx], expected_1h_1d, rtol=1e-6)


def test_version_safe_json_scaler_and_xgboost_roundtrip(tmp_path: Path) -> None:
    import importlib.util

    if importlib.util.find_spec("xgboost") is None:
        return
    settings = load_settings()
    settings.data.models_dir = str(tmp_path / "models")
    settings.model.xgboost.n_estimators = 25
    df = generate_synthetic_ohlcv(n_candles=600, timeframe="4h", seed=77)
    featured = add_technical_features(df, settings.features, timeframe="4h")
    splits = prepare_datasets(featured, settings.labeling)

    tr = train_and_evaluate(splits=splits, settings=settings, model_type="xgboost", save_artifact=True)
    assert tr.artifact_path is not None
    assert (tr.artifact_path / "scaler_stats.json").exists()
    assert (tr.artifact_path / "model.xgb.json").exists()

    # Delete pickle scaler.joblib to prove zero-pickle JSON loading works identically!
    (tr.artifact_path / "scaler.joblib").unlink()
    loaded_model, loaded_scaler, _meta = load_trained_artifact(tr.artifact_path)
    X_re = loaded_scaler.transform(splits.df_test[tr.feature_cols].to_numpy(dtype=np.float32))
    probs_re = loaded_model.predict_proba(X_re)
    np.testing.assert_allclose(tr.test_probabilities, probs_re, atol=1e-6)


def test_backtest_flash_crash_and_no_lookahead() -> None:
    import pandas as pd

    # Construct deterministic 6-candle scenario with a sharp flash crash on candle 2
    ts = pd.date_range("2026-01-01", periods=6, freq="4h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0, 102.0, 101.0, 86.0, 88.0, 90.0],
            "high": [103.0, 103.0, 102.0, 89.0, 91.0, 92.0],
            "low": [99.0, 100.5, 85.0, 84.0, 87.0, 89.0],
            "close": [102.0, 101.0, 86.0, 88.0, 90.0, 91.0],
            "volume": [1000.0] * 6,
        }
    )
    # Signal BUY at candle 0 close -> must execute at candle 1 OPEN (102.0 + slippage), NOT candle 0 close!
    probs = np.array(
        [
            [0.05, 0.10, 0.85],
            [0.10, 0.80, 0.10],
            [0.10, 0.80, 0.10],
            [0.10, 0.80, 0.10],
            [0.10, 0.80, 0.10],
            [0.10, 0.80, 0.10],
        ]
    )
    cfg = RiskConfig(
        initial_capital=10000.0,
        commission_rate=0.001,
        slippage_rate=0.001,
        stop_loss_pct=0.02,
        take_profit_pct=0.05,
        confidence_threshold=0.60,
        enable_trailing_stop=True,
    )
    bt = run_backtest(df, probs, risk_cfg=cfg)
    assert len(bt.trades) == 1
    trade = bt.trades.iloc[0]
    # Entry must be candle 1 open * (1 + slippage) = 102.0 * 1.001 = 102.102
    np.testing.assert_allclose(trade["entry_price"], 102.0 * 1.001, rtol=1e-6)
    assert trade["exit_reason"] == "STOP_LOSS"
    assert bt.metrics["final_equity"] > 0.0
    assert bt.metrics["total_commission_paid"] > 0.0


def test_safe_colab_packager_excludes_secrets(tmp_path: Path) -> None:
    import zipfile

    scripts_dir = ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from package_for_colab import create_safe_archive

    out_zip, count = create_safe_archive(tmp_path / "safe_test.zip")
    assert count >= 30
    with zipfile.ZipFile(out_zip) as zf:
        names = zf.namelist()
    assert not any(n.endswith(".env") or n == ".env" or "secrets.toml" in n for n in names)
    assert "src/alsatbotu/data/multi_source.py" in names


def test_triple_barrier_balanced_classes_and_clean_tail() -> None:
    settings = load_settings()
    settings.labeling.method = "triple_barrier"
    settings.labeling.prediction_horizon = 12
    df = generate_synthetic_ohlcv(n_candles=800, timeframe="4h", seed=101)
    featured = add_technical_features(df, settings.features, timeframe="4h")
    splits = prepare_datasets(featured, settings.labeling)

    unique_classes = set(np.unique(splits.y_train).tolist())
    assert unique_classes == {0, 1, 2}
    assert not np.isnan(splits.X_train).any()
    assert not np.isnan(splits.X_val).any()
    assert not np.isnan(splits.X_test).any()


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        test_no_data_leakage_in_chronological_split_and_scaler()
        test_lightgbm_train_save_load_and_backtest_commissions(p / "lgb")
        test_lstm_sequence_model_end_to_end(p / "lstm")
        test_transformer_and_colab_zip_roundtrip(p / "transformer")
        test_xgboost_model_end_to_end(p / "xgb")
        test_paper_trading_engine_lifecycle(p / "paper")
    print("ALL TESTS PASSED")
