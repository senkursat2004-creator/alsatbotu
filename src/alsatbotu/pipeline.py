"""Unified end-to-end pipeline connecting multi-source data, features, training, and backtesting."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from alsatbotu.backtest import BacktestResult, run_backtest
from alsatbotu.config import Settings, load_settings
from alsatbotu.data import EnrichmentReport, enrich_with_external_sources, fetch_ohlcv, load_ohlcv, save_ohlcv
from alsatbotu.features import add_technical_features, prepare_datasets
from alsatbotu.models import TrainingResult, train_and_evaluate


@dataclass
class PipelineOutput:
    data_source: str
    raw_df: pd.DataFrame
    featured_df: pd.DataFrame
    training: TrainingResult
    backtest: BacktestResult
    enrichment_report: EnrichmentReport | None = None


def run_full_pipeline(
    settings: Settings | None = None,
    source: str = "auto",
    model_type: str | None = None,
    use_cache: bool = False,
    save_artifact: bool = True,
    include_external: bool | None = None,
) -> PipelineOutput:
    """Execute end-to-end: Fetch OHLCV -> External Enrichment -> Features -> Train -> Backtest."""
    cfg = settings or load_settings()
    data_dir = cfg.resolve_path(cfg.data.data_dir)

    raw_df: pd.DataFrame | None = None
    actual_source = "cache"
    if use_cache:
        raw_df = load_ohlcv(data_dir, cfg.data.symbol, cfg.data.timeframe)

    if raw_df is None or len(raw_df) < 300:
        raw_df, actual_source = fetch_ohlcv(
            symbol=cfg.data.symbol,
            timeframe=cfg.data.timeframe,
            limit=cfg.data.limit_candles,
            source=source,
            exchange_id=cfg.data.exchange,
            seed=cfg.model.random_state,
        )
        save_ohlcv(raw_df, data_dir, cfg.data.symbol, cfg.data.timeframe)

    enrichment_report: EnrichmentReport | None = None
    use_ext = cfg.data.external.enabled if include_external is None else include_external
    work_df = raw_df
    if use_ext and actual_source != "synthetic":
        work_df, enrichment_report = enrich_with_external_sources(
            base_df=raw_df,
            symbol=cfg.data.symbol,
            timeframe=cfg.data.timeframe,
            include_funding=cfg.data.external.include_funding,
            include_fear_greed=cfg.data.external.include_fear_greed,
            include_macro=cfg.data.external.include_macro,
            include_news=True,
            cross_symbols=cfg.data.external.cross_symbols,
        )

    featured_df = add_technical_features(work_df, cfg.features, timeframe=cfg.data.timeframe)
    splits = prepare_datasets(featured_df, cfg.labeling)

    training = train_and_evaluate(
        splits=splits,
        settings=cfg,
        model_type=model_type or cfg.model.default_type,
        save_artifact=save_artifact,
    )

    tf_periods = {"1m": 525600, "5m": 105120, "15m": 35040, "30m": 17520, "1h": 8760, "4h": 2190, "1d": 365}
    periods_per_year = tf_periods.get(cfg.data.timeframe, 8760)
    backtest = run_backtest(
        df=training.test_df,
        probabilities=training.test_probabilities,
        risk_cfg=cfg.risk,
        periods_per_year=periods_per_year,
    )

    return PipelineOutput(
        data_source=actual_source,
        raw_df=raw_df,
        featured_df=featured_df,
        training=training,
        backtest=backtest,
        enrichment_report=enrichment_report,
    )
