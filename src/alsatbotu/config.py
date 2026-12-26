"""Pydantic configuration models and YAML settings loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


class ExternalDataConfig(BaseModel):
    enabled: bool = False
    include_funding: bool = True
    include_fear_greed: bool = True
    include_macro: bool = True
    cross_symbols: list[str] = Field(default_factory=lambda: ["ETH/USDT", "SOL/USDT"])


class DataConfig(BaseModel):
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    limit_candles: int = Field(default=2000, ge=250)
    data_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    models_dir: str = "artifacts/models"
    reports_dir: str = "artifacts/reports"
    external: ExternalDataConfig = Field(default_factory=ExternalDataConfig)


class FeatureConfig(BaseModel):
    ema_periods: list[int] = Field(default_factory=lambda: [9, 21, 50, 200])
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    volume_ma_period: int = 20
    return_lags: list[int] = Field(default_factory=lambda: [1, 3, 6, 12, 24])


class LabelingConfig(BaseModel):
    method: Literal["fixed", "atr_adaptive", "triple_barrier"] = "triple_barrier"
    prediction_horizon: int = Field(default=12, ge=1)
    threshold_pct: float = Field(default=0.010, gt=0.0)
    use_atr_threshold: bool = True
    atr_multiplier: float = Field(default=0.65, gt=0.1)
    tb_tp_atr_mult: float = Field(default=1.75, gt=0.2)
    tb_sl_atr_mult: float = Field(default=1.75, gt=0.2)
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_ratios(self) -> LabelingConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"train + val + test ratios must sum to 1.0, got {total}")
        return self


class LightGBMParams(BaseModel):
    n_estimators: int = 300
    learning_rate: float = 0.03
    num_leaves: int = 31
    max_depth: int = 6
    min_child_samples: int = 40
    reg_lambda: float = 1.0
    subsample: float = 0.8
    colsample_bytree: float = 0.8


class XGBoostParams(BaseModel):
    n_estimators: int = 300
    learning_rate: float = 0.03
    max_depth: int = 6
    min_child_weight: float = 5.0
    reg_lambda: float = 1.0
    subsample: float = 0.8
    colsample_bytree: float = 0.8


class LSTMParams(BaseModel):
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    epochs: int = 12
    batch_size: int = 64
    learning_rate: float = 0.001


class TransformerParams(BaseModel):
    d_model: int = Field(default=128, ge=4)
    nhead: int = Field(default=8, ge=1)
    num_layers: int = Field(default=4, ge=1)
    dim_feedforward: int = Field(default=512, ge=8)
    dropout: float = Field(default=0.15, ge=0.0, lt=1.0)
    epochs: int = Field(default=20, ge=1)
    batch_size: int = Field(default=64, ge=1)
    learning_rate: float = Field(default=0.0005, gt=0.0)
    use_amp: bool = True

    @model_validator(mode="after")
    def validate_attention_dims(self) -> TransformerParams:
        if self.d_model % 2 != 0:
            raise ValueError(f"Transformer d_model must be even, got {self.d_model}")
        if self.d_model % self.nhead != 0:
            raise ValueError(f"Transformer d_model ({self.d_model}) must be divisible by nhead ({self.nhead})")
        return self


class ModelConfig(BaseModel):
    default_type: Literal["lightgbm", "xgboost", "lstm", "transformer", "ensemble"] = "lightgbm"
    lookback_window: int = Field(default=60, ge=5)
    random_state: int = 42
    lightgbm: LightGBMParams = Field(default_factory=LightGBMParams)
    xgboost: XGBoostParams = Field(default_factory=XGBoostParams)
    lstm: LSTMParams = Field(default_factory=LSTMParams)
    transformer: TransformerParams = Field(default_factory=TransformerParams)


class RiskConfig(BaseModel):
    initial_capital: float = Field(default=10000.0, gt=0.0)
    commission_rate: float = Field(default=0.001, ge=0.0)
    slippage_rate: float = Field(default=0.0005, ge=0.0)
    stop_loss_pct: float = Field(default=0.02, gt=0.0)
    take_profit_pct: float = Field(default=0.04, gt=0.0)
    use_atr_sl_tp: bool = False
    sl_atr_mult: float = Field(default=1.5, gt=0.2)
    tp_atr_mult: float = Field(default=2.0, gt=0.2)
    trend_filter_ema200: bool = False
    enable_trailing_stop: bool = True
    breakeven_trigger_pct: float = Field(default=0.012, gt=0.0)
    trailing_distance_pct: float = Field(default=0.015, gt=0.0)
    daily_max_loss_pct: float = Field(default=0.03, gt=0.0, le=0.5)
    risk_per_trade_pct: float = Field(default=0.015, gt=0.0, le=0.5)
    confidence_threshold: float = Field(default=0.60, ge=0.34, le=0.99)
    allow_short: bool = True
    max_open_positions: int = Field(default=1, ge=1)
    max_same_side_positions: int = Field(default=3, ge=1)
    post_sl_side_cooldown_hours: float = Field(default=0.0, ge=0.0)
    enable_partial_tp: bool = False
    partial_tp_trigger_pct: float = Field(default=0.02, gt=0.0)
    max_holding_hours: float = Field(default=72.0, ge=0.0)
    # Market-regime entry filters (shared by backtest engine & live bot via trading/regime.py)
    htf_trend_filter: bool = False             # Require price on the right side of ~daily EMA-50
    htf_ema_days: int = Field(default=50, ge=5, le=200)
    max_entry_extension_atr: float = Field(default=0.0, ge=0.0)  # 0 = off; block if |close-EMA21| > k*ATR
    btc_shock_pct: float = Field(default=0.0, ge=0.0, le=0.5)    # 0 = off; block LONG on BTC 24h crash
    btc_ema200_align: bool = False             # Alt LONG only when BTC > EMA200 (SHORT when below)
    max_atr_pct: float = Field(default=0.0, ge=0.0, le=0.5)      # 0 = off; block entries when ATR/close > max_atr_pct
    min_atr_pct: float = Field(default=0.0, ge=0.0, le=0.5)      # 0 = off; block entries in dead chop (ATR/close < min_atr_pct)
    max_wick_ratio: float = Field(default=0.0, ge=0.0, le=1.0)   # 0 = off; block entries with extreme opposing rejection wick
    # Live-only execution & portfolio guards (no historical data available for backtest parity)
    max_correlation: float = Field(default=0.0, ge=0.0, le=1.0)  # 0 = off; skip candidates too correlated with same-side open positions
    max_spread_pct: float = Field(default=0.0, ge=0.0)           # 0 = off; skip if bid-ask spread too wide
    max_abs_funding_rate: float = Field(default=0.0, ge=0.0)     # 0 = off; skip crowded side (perp funding)
    use_intrabar_sl_tp: bool = False           # Check SL/TP against high/low since last tick (wick guard)
    reference_only_symbols: list[str] = Field(default_factory=list)  # Scanned for market regime only; no new trades opened


class Settings(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)

    def resolve_path(self, relative_or_abs: str) -> Path:
        path = Path(relative_or_abs)
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path


def load_settings(path: str | Path | None = None) -> Settings:
    """Load Settings from a YAML file, falling back to defaults if missing."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        return Settings()
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Settings.model_validate(raw)
