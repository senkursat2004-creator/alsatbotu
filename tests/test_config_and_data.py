"""Comprehensive tests for configuration validation, OHLCV generation/storage, sentiment, and packaging."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.config import DataConfig, LabelingConfig, ModelConfig, RiskConfig, Settings, load_settings
from alsatbotu.data import (
    generate_synthetic_ohlcv,
    load_ohlcv,
    merge_news_sentiment_asof,
    save_ohlcv,
    score_text_lexicon,
)


# ---------------------------------------------------------------------------
# 1. Configuration validation tests
# ---------------------------------------------------------------------------

def test_load_default_settings_file() -> None:
    s = load_settings()
    assert s.data.exchange == "binance"
    assert s.risk.initial_capital > 0
    assert abs(s.labeling.train_ratio + s.labeling.val_ratio + s.labeling.test_ratio - 1.0) < 1e-6


def test_load_missing_settings_falls_back_to_defaults(tmp_path: Path) -> None:
    s = load_settings(tmp_path / "does_not_exist.yaml")
    assert isinstance(s, Settings)
    assert s.data.symbol == "BTC/USDT"


@pytest.mark.parametrize(
    "tr,va,te",
    [
        (0.70, 0.15, 0.15),
        (0.60, 0.20, 0.20),
        (0.80, 0.10, 0.10),
        (0.50, 0.25, 0.25),
    ],
)
def test_labeling_valid_split_ratios(tr: float, va: float, te: float) -> None:
    cfg = LabelingConfig(train_ratio=tr, val_ratio=va, test_ratio=te)
    assert abs(cfg.train_ratio + cfg.val_ratio + cfg.test_ratio - 1.0) < 1e-6


@pytest.mark.parametrize(
    "tr,va,te",
    [
        (0.70, 0.20, 0.20),
        (0.50, 0.20, 0.20),
        (0.0, 0.50, 0.50),
        (-0.1, 0.60, 0.50),
    ],
)
def test_labeling_invalid_split_ratios_raise(tr: float, va: float, te: float) -> None:
    with pytest.raises(ValidationError):
        LabelingConfig(train_ratio=tr, val_ratio=va, test_ratio=te)


@pytest.mark.parametrize("bad_cap", [0.0, -100.0, -1e6])
def test_risk_invalid_capital_raises(bad_cap: float) -> None:
    with pytest.raises(ValidationError):
        RiskConfig(initial_capital=bad_cap)


@pytest.mark.parametrize("bad_conf", [0.0, 0.33, 1.0, 1.5, -0.5])
def test_risk_invalid_confidence_raises(bad_conf: float) -> None:
    with pytest.raises(ValidationError):
        RiskConfig(confidence_threshold=bad_conf)


@pytest.mark.parametrize("bad_limit", [0, 10, 249])
def test_data_limit_candles_minimum_enforced(bad_limit: int) -> None:
    with pytest.raises(ValidationError):
        DataConfig(limit_candles=bad_limit)


@pytest.mark.parametrize("model_type", ["lightgbm", "xgboost", "lstm", "transformer", "ensemble"])
def test_model_config_accepts_all_supported_types(model_type: str) -> None:
    cfg = ModelConfig(default_type=model_type)  # type: ignore[arg-type]
    assert cfg.default_type == model_type


def test_model_config_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError):
        ModelConfig(default_type="random_forest")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Synthetic OHLCV invariants & local storage roundtrips
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("timeframe", ["1m", "5m", "15m", "30m", "1h", "4h", "1d"])
def test_synthetic_ohlcv_invariants_across_timeframes(timeframe: str) -> None:
    df = generate_synthetic_ohlcv(n_candles=300, timeframe=timeframe, seed=42)
    assert len(df) == 300
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].dt.tz is not None
    assert not df.isna().any().any()
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["close"] > 0).all()
    assert (df["volume"] > 0).all()


@pytest.mark.parametrize("seed", [1, 7, 42, 123, 999])
def test_synthetic_ohlcv_determinism_by_seed(seed: int) -> None:
    df1 = generate_synthetic_ohlcv(n_candles=120, timeframe="1h", seed=seed)
    df2 = generate_synthetic_ohlcv(n_candles=120, timeframe="1h", seed=seed)
    np.testing.assert_allclose(df1["close"].to_numpy(), df2["close"].to_numpy())


@pytest.mark.parametrize("symbol", ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "APT/USDT"])
def test_save_and_load_ohlcv_roundtrip(tmp_path: Path, symbol: str) -> None:
    df = generate_synthetic_ohlcv(n_candles=100, timeframe="4h", seed=5)
    saved = save_ohlcv(df, tmp_path, symbol, "4h")
    assert saved.exists()
    loaded = load_ohlcv(tmp_path, symbol, "4h")
    assert loaded is not None
    assert len(loaded) == len(df)
    np.testing.assert_allclose(loaded["close"].to_numpy(), df["close"].to_numpy(), rtol=1e-9)
    assert loaded["timestamp"].dt.tz is not None


def test_load_missing_ohlcv_returns_none(tmp_path: Path) -> None:
    assert load_ohlcv(tmp_path, "NONEXISTENT/USDT", "4h") is None


def test_binance_rest_fetcher_omits_start_time_for_live_latest_candles() -> None:
    from unittest.mock import MagicMock, patch
    from alsatbotu.data import fetch_binance_rest_ohlcv

    fake_klines = [
        [1797436800000, "420.0", "426.0", "418.0", "425.15", "20000.0"],
        [1797451200000, "425.15", "428.0", "424.0", "427.50", "15000.0"],
    ]
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = fake_klines

    with patch("alsatbotu.data.fetcher.requests.get", return_value=mock_resp) as mock_get:
        df = fetch_binance_rest_ohlcv("BNB/USDT", "4h", limit=400)

    params = mock_get.call_args.kwargs["params"]
    assert "startTime" not in params
    assert params["limit"] == 400
    assert df["close"].iloc[-1] == pytest.approx(427.50)


# ---------------------------------------------------------------------------
# 3. Crypto News Lexicon & Leak-Free Sentiment Merge
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "headline",
    [
        "Bitcoin surges to new ATH on record institutional ETF inflows",
        "Ethereum upgrade triggers strong bullish rally and breakout",
        "Solana adoption accelerates with major partnership and growth",
        "Crypto markets rebound as institutional accumulation gains momentum",
        "Spot Bitcoin ETF approved, prices soar to record high",
        "Altcoins outperform as bullish recovery continues",
    ],
)
def test_lexicon_scores_bullish_headlines_positive(headline: str) -> None:
    score = score_text_lexicon(headline)
    assert 0.0 < score <= 1.0


@pytest.mark.parametrize(
    "headline",
    [
        "Major crypto exchange hack triggers panic crash and liquidations",
        "SEC lawsuit and fraud charges spark heavy market selloff",
        "Inflation warning and hawkish Fed cause crypto plunge and fear",
        "DeFi protocol exploit leads to collapse and massive outflows",
        "Exchange bankruptcy and default push Bitcoin into bear decline",
        "Regulator announces crypto ban and heavy fine amid recession fears",
    ],
)
def test_lexicon_scores_bearish_headlines_negative(headline: str) -> None:
    score = score_text_lexicon(headline)
    assert -1.0 <= score < 0.0


@pytest.mark.parametrize("headline", ["", "   ", "12345 !!!", "Bitcoin conference scheduled for Tuesday in Zurich"])
def test_lexicon_scores_neutral_or_empty_zero(headline: str) -> None:
    assert score_text_lexicon(headline) == 0.0


def test_merge_news_sentiment_strictly_no_future_leakage() -> None:
    df = generate_synthetic_ohlcv(n_candles=100, timeframe="1h", seed=3)
    # Place a strongly positive article ONLY at candle 60
    t60 = df["timestamp"].iloc[60]
    articles = pd.DataFrame({"timestamp": [t60], "sentiment": [1.0]})
    merged = merge_news_sentiment_asof(df, articles)

    # All candles strictly BEFORE t60 MUST have 0.0 sentiment (no lookahead!)
    assert (merged["feat_ext_news_sent_24h"].iloc[:60] == 0.0).all()
    # Candles AT or AFTER t60 should reflect the positive sentiment
    assert merged["feat_ext_news_sent_24h"].iloc[60] > 0.5


def test_merge_news_sentiment_empty_articles_fills_zero() -> None:
    df = generate_synthetic_ohlcv(n_candles=50, timeframe="4h", seed=4)
    empty = pd.DataFrame(columns=["timestamp", "sentiment"])
    merged = merge_news_sentiment_asof(df, empty)
    assert (merged["feat_ext_news_sent_24h"] == 0.0).all()


# ---------------------------------------------------------------------------
# 4. Safe Colab Packager Security Tests
# ---------------------------------------------------------------------------

def test_colab_packager_contains_all_core_modules_and_no_secrets(tmp_path: Path) -> None:
    scripts_dir = ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from package_for_colab import create_safe_archive

    out_zip, count = create_safe_archive(tmp_path / "pkg.zip")
    assert count >= 35
    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())

    for required in [
        "src/alsatbotu/config.py",
        "src/alsatbotu/data/multi_source.py",
        "src/alsatbotu/features/indicators.py",
        "src/alsatbotu/features/labeling.py",
        "src/alsatbotu/models/ensemble.py",
        "src/alsatbotu/models/transformer.py",
        "src/alsatbotu/backtest/engine.py",
        "src/alsatbotu/backtest/walk_forward.py",
        "scripts/train_cloud.py",
    ]:
        assert required in names

    for name in names:
        assert not name.endswith(".env")
        assert "secrets.toml" not in name
        assert not name.startswith("artifacts/")
        assert not name.startswith("data/")
