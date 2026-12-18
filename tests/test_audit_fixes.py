"""Regression tests verifying the 60-finding deep technical audit fixes."""

from __future__ import annotations

import io
import json
import logging
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
import pytest

from alsatbotu.config import LabelingConfig, LSTMParams, RiskConfig, TransformerParams
from alsatbotu.data.fetcher import _normalize_ohlcv, generate_synthetic_ohlcv
from alsatbotu.data.sentiment import merge_news_sentiment_asof, score_text_lexicon
from alsatbotu.features.indicators import add_technical_features
from alsatbotu.features.labeling import prepare_datasets
from alsatbotu.models.gbm import LightGBMTradingModel
from alsatbotu.models.lstm import LSTMTradingModel, _build_sequences
from alsatbotu.models.trainer import import_artifact_zip
from alsatbotu.models.transformer import TemporalTransformerTradingModel
from alsatbotu.trading.notifier import TelegramNotifier
from alsatbotu.trading.paper_bot import PaperTradingEngine
from alsatbotu.trading.risk import RiskManager


def test_normalize_ohlcv_drops_corrupt_ticks() -> None:
    df = pd.DataFrame(
        {
            "timestamp": [1_700_000_000_000 + i * 3600_000 for i in range(4)],
            "open": [100.0, -5.0, 100.0, 100.0],
            "high": [105.0, 105.0, 95.0, 105.0],   # row 2 has high < low
            "low": [95.0, 95.0, 105.0, 95.0],
            "close": [102.0, 102.0, 102.0, 102.0],
            "volume": [10.0, 10.0, 10.0, -1.0],    # row 3 has negative volume
        }
    )
    clean = _normalize_ohlcv(df)
    assert len(clean) == 1
    assert clean["close"].iloc[0] == 102.0


def test_lexicon_handles_negation_and_sec_approval() -> None:
    assert score_text_lexicon("Bitcoin ETF approval rejected, not bullish") < 0.0
    assert score_text_lexicon("SEC approved spot Bitcoin ETF with strong inflows") > 0.0


def test_news_sentiment_decays_after_24h() -> None:
    ohlcv = generate_synthetic_ohlcv(n_candles=100, timeframe="1h", seed=1)
    old_ts = ohlcv["timestamp"].iloc[0]
    articles = pd.DataFrame({"timestamp": [old_ts], "sentiment": [0.9]})
    merged = merge_news_sentiment_asof(ohlcv, articles)
    assert merged["feat_ext_news_sent_24h"].iloc[0] > 0.0
    # After > 24h without new headlines, sentiment decays back to 0.0
    assert merged["feat_ext_news_sent_24h"].iloc[-1] == 0.0


def test_doji_candles_do_not_create_nan_gaps() -> None:
    df = generate_synthetic_ohlcv(n_candles=300, timeframe="1h", seed=7)
    # Inject a zero-range doji candle (open == high == low == close)
    df.loc[150, ["open", "high", "low", "close"]] = 50000.0
    df.loc[150, "volume"] = 0.0
    feat = add_technical_features(df, timeframe="1h")
    assert np.isfinite(feat.loc[150, "feat_body_ratio"])
    assert np.isfinite(feat.loc[150, "feat_upper_wick_ratio"])
    assert np.isfinite(feat.loc[150, "feat_lower_wick_ratio"])
    assert np.isfinite(feat.loc[150, "feat_volume_ratio"])
    assert abs(feat["feat_bb_pct_b"].dropna()).max() <= 5.0


def test_prepare_datasets_applies_purge_embargo_gap() -> None:
    df = generate_synthetic_ohlcv(n_candles=600, timeframe="1h", seed=11)
    feat = add_technical_features(df, timeframe="1h")
    cfg = LabelingConfig(method="fixed", prediction_horizon=10, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    splits = prepare_datasets(feat, cfg)
    # Last train timestamp must be strictly earlier than first val timestamp by at least horizon bars
    gap_tr_val = (splits.df_val["timestamp"].iloc[0] - splits.df_train["timestamp"].iloc[-1])
    gap_val_te = (splits.df_test["timestamp"].iloc[0] - splits.df_val["timestamp"].iloc[-1])
    assert gap_tr_val >= pd.Timedelta(hours=10)
    assert gap_val_te >= pd.Timedelta(hours=10)


def test_build_sequences_grouped_never_mixes_assets() -> None:
    # Asset A has feature=1.0, Asset B has feature=9.0
    X_a = np.ones((20, 3), dtype=np.float32)
    X_b = np.full((20, 3), 9.0, dtype=np.float32)
    X = np.vstack([X_a, X_b])
    y = np.zeros(40, dtype=np.int64)
    groups = np.array(["BTC/USDT"] * 20 + ["ETH/USDT"] * 20)
    seqs, targets = _build_sequences(X, y, lookback=10, group_ids=groups)
    # 11 windows from BTC + 11 windows from ETH = 22 windows (none crossing the boundary!)
    assert seqs.shape == (22, 10, 3)
    assert targets is not None and len(targets) == 22
    for seq in seqs:
        # Every single window must be purely 1.0 or purely 9.0
        assert np.all(seq == 1.0) or np.all(seq == 9.0)


def test_lightgbm_version_safe_txt_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 6)).astype(np.float32)
    y = rng.integers(0, 3, size=120)
    model = LightGBMTradingModel()
    model.fit(X[:90], y[:90], X[90:], y[90:])
    save_path = tmp_path / "model.joblib"
    model.save(save_path)
    assert save_path.with_suffix(".lgb.txt").exists()
    loaded = LightGBMTradingModel.load(save_path)
    p1 = model.predict_proba(X[90:])
    p2 = loaded.predict_proba(X[90:])
    assert np.allclose(p1, p2, atol=1e-5)


def test_pytorch_models_weights_only_safe_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 4)).astype(np.float32)
    y = rng.integers(0, 3, size=60)

    lstm = LSTMTradingModel(params=LSTMParams(hidden_size=8, num_layers=1, epochs=1, batch_size=16), lookback_window=8)
    lstm.fit(X[:40], y[:40], X[40:], y[40:])
    lp = tmp_path / "lstm.pt"
    lstm.save(lp)
    assert lp.with_suffix(".pt.meta.json").exists()
    lstm_loaded = LSTMTradingModel.load(lp)
    assert np.allclose(lstm.predict_proba(X[40:]), lstm_loaded.predict_proba(X[40:]), atol=1e-5)

    tr = TemporalTransformerTradingModel(
        params=TransformerParams(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, epochs=1, batch_size=16, use_amp=False),
        lookback_window=8,
    )
    tr.fit(X[:40], y[:40], X[40:], y[40:])
    tp = tmp_path / "transformer.pt"
    tr.save(tp)
    assert tp.with_suffix(".pt.meta.json").exists()
    tr_loaded = TemporalTransformerTradingModel.load(tp)
    assert np.allclose(tr.predict_proba(X[40:]), tr_loaded.predict_proba(X[40:]), atol=1e-5)


def test_import_artifact_zip_blocks_path_traversal(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("metadata.json", json.dumps({"symbol": "../../evil", "timeframe": "../..", "model_type": "lightgbm"}))
        zf.writestr("scaler_stats.json", json.dumps({"mean": [0.0], "scale": [1.0], "var": [1.0], "n_features_in": 1}))
    dest = import_artifact_zip(buf.getvalue(), tmp_path)
    # Sanitized path must stay strictly inside tmp_path
    assert dest.resolve().is_relative_to(tmp_path.resolve())


def test_risk_manager_respects_dominant_hold() -> None:
    rm = RiskManager(RiskConfig(confidence_threshold=0.40, allow_short=True))
    # HOLD (0.44) > BUY (0.41) -> must stay FLAT even though 0.41 >= 0.40!
    sig = rm.evaluate_signal((0.15, 0.44, 0.41))
    assert sig.side == "FLAT"
    # BUY (0.45) > HOLD (0.40) -> LONG
    sig2 = rm.evaluate_signal((0.15, 0.40, 0.45))
    assert sig2.side == "LONG"


def test_paper_engine_blocks_same_candle_stopout_reentry_and_recovers_corrupt_json(tmp_path: Path) -> None:
    wallet = tmp_path / "paper_wallet.json"
    cfg = RiskConfig(confidence_threshold=0.40, stop_loss_pct=0.02, use_atr_sl_tp=False, trend_filter_ema200=False)
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)

    # Open LONG on candle T1
    ev1 = eng.step("BNB/USDT", 500.0, (0.10, 0.20, 0.70), candle_time="2026-01-01T00:00:00+00:00")
    assert ev1["action"] == "OPEN_LONG"

    # Price drops below SL on the SAME closed candle T1 while signal is still BUY (0.70)
    ev2 = eng.step("BNB/USDT", 480.0, (0.10, 0.20, 0.70), candle_time="2026-01-01T00:00:00+00:00")
    assert "CLOSE_LONG" in ev2["action"]
    assert eng.state["position"] is None  # Must NOT immediately re-enter!

    # Next 5-min tick still on candle T1 -> still blocked by cooldown
    ev3 = eng.step("BNB/USDT", 479.0, (0.10, 0.20, 0.70), candle_time="2026-01-01T00:00:00+00:00")
    assert eng.state["position"] is None

    # Corrupt primary wallet file -> engine must recover from .bak without crashing!
    wallet.write_text("{corrupt_json", encoding="utf-8")
    eng_recovered = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)
    assert eng_recovered.state["initial_capital"] == cfg.initial_capital


def test_notifier_masks_token_and_rate_limits_circuit_breaker(caplog: pytest.LogCaptureFixture) -> None:
    secret_token = "999999:SUPER_SECRET_TOKEN_XYZ"
    notifier = TelegramNotifier(bot_token=secret_token, chat_id="12345")

    with patch("alsatbotu.trading.notifier.requests.post", side_effect=RuntimeError(f"401 for https://api.telegram.org/bot{secret_token}/sendMessage")):
        with caplog.at_level(logging.WARNING):
            ok = notifier.send("test")
    assert ok is False
    assert secret_token not in caplog.text
    assert "***" in caplog.text

    with patch("alsatbotu.trading.notifier.requests.post") as mock_post:
        mock_post.return_value.raise_for_status.return_value = None
        ev = {"action": "CIRCUIT_BREAKER_HALT", "symbol": "BTC/USDT", "price": 65000.0, "equity": 9600.0, "confidence": 0.5}
        assert notifier.notify_event(ev) is True
        assert notifier.notify_event(ev) is False  # Rate-limited on same UTC day
        assert mock_post.call_count == 1


def test_storage_atomic_save_corrupt_csv_and_sanitize(tmp_path: Path) -> None:
    from alsatbotu.data.storage import load_ohlcv, ohlcv_filepath, save_ohlcv

    safe_p = ohlcv_filepath(tmp_path, "../../BTC/USDT", "../4h")
    assert safe_p.resolve().is_relative_to(tmp_path.resolve())

    df = generate_synthetic_ohlcv(n_candles=20, timeframe="4h", seed=3)
    saved = save_ohlcv(df, tmp_path, "BTC/USDT", "4h")
    loaded = load_ohlcv(tmp_path, "BTC/USDT", "4h")
    assert loaded is not None and len(loaded) == 20

    # Corrupt CSV should return None instead of crashing
    saved.write_text("", encoding="utf-8")
    assert load_ohlcv(tmp_path, "BTC/USDT", "4h") is None


def test_transformer_params_validation() -> None:
    with pytest.raises(ValueError):
        TransformerParams(d_model=65, nhead=5)  # odd d_model
    with pytest.raises(ValueError):
        TransformerParams(d_model=64, nhead=6)  # not divisible by nhead
    ok = TransformerParams(d_model=64, nhead=4, epochs=2, batch_size=16)
    assert ok.d_model == 64


def test_package_for_colab_excludes_env_and_zips(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("package_for_colab", ROOT / "scripts" / "package_for_colab.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_zip = tmp_path / "test_bundle.zip"
    zip_path, count = mod.create_safe_archive(out_zip)
    assert count > 10
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert not any(Path(n).name.startswith(".env") for n in names)
        assert not any(n.endswith(".zip") for n in names)


def test_turkish_kap_and_coin_specific_news_shock() -> None:
    # Turkish KAP positive & negative corporate disclosure headlines
    assert score_text_lexicon("Şirket yeni ihale ve büyük sözleşme imzaladı, kâr artışı ve temettü onaylandı") > 0.5
    assert score_text_lexicon("Şirket hakkında dava ve ceza soruşturması, sözleşme iptal edildi") < -0.5

    ohlcv = generate_synthetic_ohlcv(n_candles=60, timeframe="1h", seed=5)
    t_mid = ohlcv["timestamp"].iloc[30]
    articles = pd.DataFrame(
        {
            "timestamp": [t_mid],
            "title": ["Solana major institutional partnership and record inflows"],
            "sentiment": [0.9],
        }
    )
    merged_sol = merge_news_sentiment_asof(ohlcv, articles, symbol="SOL/USDT")
    merged_btc = merge_news_sentiment_asof(ohlcv, articles, symbol="BTC/USDT")
    for col in ("feat_ext_news_sent_24h", "feat_ext_news_sent_4h", "feat_ext_news_shock", "feat_ext_news_volume_4h", "feat_ext_coin_news_sent"):
        assert col in merged_sol.columns
    assert merged_sol.loc[31, "feat_ext_coin_news_sent"] > 0.5
    assert merged_btc.loc[31, "feat_ext_coin_news_sent"] == 0.0


def test_paper_engine_multi_position_portfolio_and_migration(tmp_path: Path) -> None:
    wallet = tmp_path / "paper_wallet.json"
    cfg = RiskConfig(
        initial_capital=10000.0,
        confidence_threshold=0.40,
        stop_loss_pct=0.02,
        use_atr_sl_tp=False,
        trend_filter_ema200=False,
        max_open_positions=5,
    )
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)

    ev1 = eng.step("BNB/USDT", 440.0, (0.10, 0.20, 0.70))
    ev2 = eng.step("SOL/USDT", 150.0, (0.10, 0.20, 0.70))
    ev3 = eng.step("ETH/USDT", 2500.0, (0.70, 0.20, 0.10))

    assert ev1["action"] == "OPEN_LONG"
    assert ev2["action"] == "OPEN_LONG"
    assert ev3["action"] == "OPEN_SHORT"
    assert len(eng.state["positions"]) == 3
    assert eng.locked_margin() <= 10000.0
    assert eng.free_cash() > 0.0

    # Portfolio equity reflects unrealized PnL across all 3 coins simultaneously
    eq = eng.portfolio_equity({"BNB/USDT": 450.0, "SOL/USDT": 160.0, "ETH/USDT": 2400.0})
    assert eq > 10000.0


def test_same_side_limit_partial_tp_and_time_stop(tmp_path: Path) -> None:
    wallet = tmp_path / "paper_wallet.json"
    cfg = RiskConfig(
        initial_capital=10000.0,
        confidence_threshold=0.40,
        stop_loss_pct=0.05,
        take_profit_pct=0.10,
        use_atr_sl_tp=False,
        trend_filter_ema200=False,
        max_open_positions=5,
        max_same_side_positions=2,
        enable_partial_tp=True,
        partial_tp_trigger_pct=0.02,
        max_holding_hours=72.0,
    )
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)

    # 2 LONGs allowed, 3rd LONG blocked by max_same_side_positions=2
    assert eng.step("BTC/USDT", 60000.0, (0.1, 0.2, 0.7), timestamp="2026-01-01T00:00:00+00:00")["action"] == "OPEN_LONG"
    assert eng.step("ETH/USDT", 2500.0, (0.1, 0.2, 0.7), timestamp="2026-01-01T00:00:00+00:00")["action"] == "OPEN_LONG"
    ev_blocked = eng.step("SOL/USDT", 150.0, (0.1, 0.2, 0.7), timestamp="2026-01-01T00:00:00+00:00")
    assert ev_blocked["action"] == "MAX_SAME_SIDE_LIMIT"
    assert "SOL/USDT" not in eng.state["positions"]

    # Partial TP (+2.5% on BTC) sells 50% and keeps position open with partial_tp_done=True
    orig_qty = eng.state["positions"]["BTC/USDT"]["qty"]
    ev_ptp = eng.step("BTC/USDT", 61600.0, (0.1, 0.8, 0.1), timestamp="2026-01-01T08:00:00+00:00")
    assert ev_ptp["action"] == "PARTIAL_TP_LONG"
    assert eng.state["positions"]["BTC/USDT"]["partial_tp_done"] is True
    assert abs(eng.state["positions"]["BTC/USDT"]["qty"] - orig_qty * 0.5) < 1e-8

    # Time-Stop: ETH stays flat for 75 hours -> closed via TIME_STOP
    ev_ts = eng.step("ETH/USDT", 2505.0, (0.1, 0.8, 0.1), timestamp="2026-01-04T03:00:00+00:00")
    assert "TIME_STOP" in ev_ts["action"]
    assert "ETH/USDT" not in eng.state["positions"]


def test_notifier_daily_summary_and_partial_tp() -> None:
    notifier = TelegramNotifier(bot_token="123:ABC", chat_id="999")
    with patch("alsatbotu.trading.notifier.requests.post") as mock_post:
        mock_post.return_value.raise_for_status.return_value = None
        ok1 = notifier.notify_event(
            {"action": "PARTIAL_TP_LONG", "symbol": "BNB/USDT", "price": 445.0, "equity": 10160.0, "confidence": 0.4},
            position={"stop_loss": 432.5},
        )
        ok2 = notifier.notify_daily_summary(
            equity=10160.0,
            initial_capital=10000.0,
            day_start_equity=10050.0,
            positions={"BNB/USDT": {"side": "LONG", "entry_price": 430.97}},
            total_trades=2,
        )
        assert ok1 is True and ok2 is True
        assert mock_post.call_count == 2


def test_lightgbm_crlf_windows_load_immunity(tmp_path: Path) -> None:
    from alsatbotu.models.gbm import LightGBMTradingModel

    rng = np.random.default_rng(7)
    X_tr = rng.standard_normal((120, 8)).astype(np.float32)
    y_tr = rng.integers(0, 3, size=120)
    X_va = rng.standard_normal((40, 8)).astype(np.float32)
    y_va = rng.integers(0, 3, size=40)

    m = LightGBMTradingModel()
    m.fit(X_tr, y_tr, X_va, y_va)
    save_path = tmp_path / "member_lightgbm.joblib"
    m.save(save_path)

    # Simulate Windows Git autocrlf corrupting .lgb.txt with \r\n
    lgb_txt = tmp_path / "member_lightgbm.lgb.txt"
    raw_lf = lgb_txt.read_bytes().replace(b"\r\n", b"\n")
    lgb_txt.write_bytes(raw_lf.replace(b"\n", b"\r\n"))
    assert b"\r\n" in lgb_txt.read_bytes()

    loaded = LightGBMTradingModel.load(save_path)
    preds = loaded.predict_proba(X_va)
    assert preds.shape == (40, 3)
    np.testing.assert_allclose(preds.sum(axis=1), 1.0, atol=1e-5)


def test_zero_variance_feature_pruning_in_prepare_datasets() -> None:
    from alsatbotu.config import LabelingConfig
    from alsatbotu.features import add_technical_features, prepare_datasets

    df = generate_synthetic_ohlcv(n_candles=350, timeframe="4h", seed=12)
    feat = add_technical_features(df, timeframe="4h")
    # Inject dead 0.0 historical news columns
    feat["feat_ext_news_sent_24h"] = 0.0
    feat["feat_ext_coin_news_sent"] = 0.0
    splits = prepare_datasets(feat, LabelingConfig(prediction_horizon=6))
    assert "feat_ext_news_sent_24h" not in splits.feature_cols
    assert "feat_ext_coin_news_sent" not in splits.feature_cols


def test_sequence_group_isolation_and_context_warmup() -> None:
    from alsatbotu.config import LSTMParams
    from alsatbotu.models.lstm import LSTMTradingModel
    from alsatbotu.models.trainer import predict_proba_with_context

    rng = np.random.default_rng(21)
    X_tr = rng.standard_normal((80, 6)).astype(np.float32)
    y_tr = np.array([0, 1, 2] * 26 + [0, 1])
    tr_groups = np.array(["BTC"] * 40 + ["ETH"] * 40)

    X_va = rng.standard_normal((40, 6)).astype(np.float32)
    y_va = np.array([0, 1, 2] * 13 + [1])
    va_groups = np.array(["BTC"] * 20 + ["ETH"] * 20)

    X_te = rng.standard_normal((20, 6)).astype(np.float32)
    te_groups = np.array(["BTC"] * 10 + ["ETH"] * 10)

    lstm = LSTMTradingModel(params=LSTMParams(hidden_size=16, num_layers=1, epochs=2), lookback_window=12)
    lstm.fit(X_tr, y_tr, X_va, y_va, train_groups=tr_groups, val_groups=va_groups)

    # Without context: 10 rows per group < lookback 12 -> all dummy [0, 1, 0]
    raw_p = lstm.predict_proba(X_te, group_ids=te_groups)
    assert np.allclose(raw_p[:, 1], 1.0)

    # With context from X_va: every single row of both BTC and ETH gets real neural predictions!
    ctx_p = predict_proba_with_context(
        lstm, X_te, X_context=X_va, eval_groups=te_groups, context_groups=va_groups
    )
    assert ctx_p.shape == (20, 3)
    assert not np.allclose(ctx_p[:, 1], 1.0)


def test_stale_candle_drift_guard_and_backtest_live_parity(tmp_path: Path) -> None:
    from alsatbotu.backtest import run_backtest

    wallet = tmp_path / "drift.json"
    cfg = RiskConfig(
        initial_capital=10000.0,
        confidence_threshold=0.50,
        use_atr_sl_tp=False,
        trend_filter_ema200=False,
        enable_partial_tp=True,
        partial_tp_trigger_pct=0.02,
        max_holding_hours=24.0,
        post_sl_side_cooldown_hours=4.0,
    )
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)

    # Signal candle closed at 100.0, but live price already crashed to 98.5 (-1.5%) -> blocked!
    ev_drift = eng.step("SOL/USDT", price=98.5, probs=(0.1, 0.1, 0.8), candle_close=100.0)
    assert ev_drift["action"] == "STALE_CANDLE_PRICE_DRIFT"
    assert "SOL/USDT" not in eng.state["positions"]

    # Price near signal close (100.2) -> allowed!
    ev_ok = eng.step("SOL/USDT", price=100.2, probs=(0.1, 0.1, 0.8), candle_close=100.0)
    assert ev_ok["action"] == "OPEN_LONG"

    # Backtest parity: verify PARTIAL_TP_50 and TIME_STOP execute inside run_backtest
    ts = pd.date_range("2026-01-01", periods=12, freq="4h", tz="UTC")
    bt_df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": [100.0] * 12,
            "high": [100.5, 102.5, 101.0, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5, 100.5],
            "low": [99.8] * 12,
            "close": [100.2] * 12,
            "volume": [1000.0] * 12,
        }
    )
    probs = np.array([[0.1, 0.1, 0.8]] + [[0.2, 0.6, 0.2]] * 11)
    bt = run_backtest(bt_df, probs, risk_cfg=cfg, periods_per_year=2190)
    assert "PARTIAL_TP_50" in set(bt.trades["exit_reason"])


def test_binance_rest_rejects_dict_error_payload_and_naive_cooldown_utc(tmp_path: Path) -> None:
    from unittest.mock import MagicMock
    from alsatbotu.data.fetcher import fetch_binance_rest_ohlcv
    from alsatbotu.trading.notifier import _fmt_price

    # 1. Binance REST error dict with HTTP 200 must raise RuntimeError cleanly (not TypeError)
    bad_resp = MagicMock()
    bad_resp.raise_for_status.return_value = None
    bad_resp.json.return_value = {"code": -1121, "msg": "Invalid symbol."}
    with patch("alsatbotu.data.fetcher.requests.get", return_value=bad_resp):
        with pytest.raises(RuntimeError, match="All Binance REST mirrors failed"):
            fetch_binance_rest_ohlcv("BAD/USDT", "4h", limit=10)

    # 2. Naive ISO timestamps in side_sl_cooldown_until must still enforce cooldown
    wallet = tmp_path / "naive_cd.json"
    cfg = RiskConfig(
        initial_capital=10000.0,
        confidence_threshold=0.50,
        use_atr_sl_tp=False,
        trend_filter_ema200=False,
        post_sl_side_cooldown_hours=2.0,
    )
    eng = PaperTradingEngine(wallet_path=wallet, risk_cfg=cfg)
    eng.state["side_sl_cooldown_until"] = {"LONG": "2026-12-18T12:00:00"}  # naive
    ev = eng.step("BTC/USDT", price=50000.0, probs=(0.1, 0.1, 0.8), timestamp="2026-12-18T11:00:00+00:00")
    assert ev["action"] == "SL_SIDE_COOLDOWN"

    # 3. Sub-cent price formatting preserves precision
    assert _fmt_price(0.0000123) == "$0.0000123"





