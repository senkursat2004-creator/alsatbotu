"""Deep 20-coin universe backtest, threshold sensitivity, and Walk-Forward analyzer.

Evaluates the active trained model across all scanning symbols, compares in-panel
trained coins vs. unseen out-of-panel coins, and writes JSON + Markdown reports to
`artifacts/reports/universe_analysis.{json,md}`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alsatbotu.analytics import summarize_trades
from alsatbotu.backtest import run_backtest, run_walk_forward_validation
from alsatbotu.config import RiskConfig, Settings, load_settings
from alsatbotu.data import fetch_ohlcv
from alsatbotu.features import add_technical_features
from alsatbotu.models import load_trained_artifact
from alsatbotu.trading.regime import add_regime_columns

FILTER_VARIANTS: dict[str, dict[str, Any]] = {
    "baseline": {"htf_trend_filter": False, "max_entry_extension_atr": 0.0, "btc_shock_pct": 0.0, "btc_ema200_align": False},
    "htf_trend": {"htf_trend_filter": True, "max_entry_extension_atr": 0.0, "btc_shock_pct": 0.0, "btc_ema200_align": False},
    "overext_2.5atr": {"htf_trend_filter": False, "max_entry_extension_atr": 2.5, "btc_shock_pct": 0.0, "btc_ema200_align": False},
    "btc_shock_4pct": {"htf_trend_filter": False, "max_entry_extension_atr": 0.0, "btc_shock_pct": 0.04, "btc_ema200_align": False},
    "btc_ema200_align": {"htf_trend_filter": False, "max_entry_extension_atr": 0.0, "btc_shock_pct": 0.0, "btc_ema200_align": True},
    "all_filters": {"htf_trend_filter": True, "max_entry_extension_atr": 2.5, "btc_shock_pct": 0.04, "btc_ema200_align": True},
}

DEFAULT_UNIVERSE_SYMBOLS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT",
    "AVAX/USDT", "ADA/USDT", "DOGE/USDT", "LINK/USDT", "SUI/USDT",
    "DOT/USDT", "LTC/USDT", "UNI/USDT", "ATOM/USDT", "NEAR/USDT",
    "APT/USDT", "ARB/USDT", "OP/USDT", "FIL/USDT", "INJ/USDT",
]

TF_PERIODS_PER_YEAR = {
    "1m": 525600,
    "5m": 105120,
    "15m": 35040,
    "30m": 17520,
    "1h": 8760,
    "4h": 2190,
    "1d": 365,
}


def _classify_coin(metrics: dict[str, float]) -> str:
    """Classify a symbol as KEEP, WATCH, or EXCLUDE based on backtest expectancy."""
    trades = float(metrics.get("total_trades", 0.0))
    pf = float(metrics.get("profit_factor", 0.0))
    ret = float(metrics.get("total_return_pct", 0.0))
    if trades < 3:
        return "WATCH"
    if pf >= 1.15 and ret > 0.0:
        return "KEEP"
    if trades >= 5 and pf < 0.90 and ret < -3.0:
        return "EXCLUDE"
    return "WATCH"


def evaluate_symbol_backtest(
    raw_df: pd.DataFrame,
    symbol: str,
    model: Any,
    scaler: Any,
    meta: dict[str, Any],
    settings: Settings,
    risk_cfg: RiskConfig,
    timeframe: str,
    thresholds: list[float] | None = None,
    include_walk_forward: bool = False,
    btc_featured_df: pd.DataFrame | None = None,
    variants: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run zero-lookahead feature prep, model inference, and backtest on one symbol."""
    # Exclude forming candle if enough bars exist
    closed_df = raw_df.iloc[:-1].reset_index(drop=True) if len(raw_df) > 100 else raw_df.reset_index(drop=True)
    featured_df = add_technical_features(closed_df, settings.features, timeframe=timeframe)

    req_cols: list[str] = list(meta["feature_cols"])
    scaler_means = getattr(scaler, "mean_", None)
    for idx, col in enumerate(req_cols):
        neutral = float(scaler_means[idx]) if (scaler_means is not None and idx < len(scaler_means)) else 0.0
        if col not in featured_df.columns or featured_df[col].isna().all():
            featured_df[col] = neutral

    clean_df = featured_df.dropna(subset=req_cols).reset_index(drop=True)
    if len(clean_df) < 120:
        raise ValueError(f"Insufficient clean rows for {symbol}: {len(clean_df)}")
    # Regime columns are computed on the full featured history (warm-up) then aligned to clean rows
    reg_full = add_regime_columns(
        featured_df, timeframe, btc_featured_df=btc_featured_df, htf_ema_days=risk_cfg.htf_ema_days
    )
    reg_clean = reg_full.dropna(subset=req_cols).reset_index(drop=True)
    for col in ("htf_ema", "ext_atr", "btc_ret_24h", "btc_above_ema200"):
        clean_df[col] = reg_clean[col].to_numpy()

    X_scaled = scaler.transform(clean_df[req_cols].to_numpy(dtype=np.float32))
    probs = model.predict_proba(X_scaled)
    periods_per_year = TF_PERIODS_PER_YEAR.get(timeframe, 2190)

    bt = run_backtest(clean_df, probs, risk_cfg=risk_cfg, periods_per_year=periods_per_year)
    m = bt.metrics

    # Threshold sensitivity sweep
    sweep: dict[str, dict[str, float]] = {}
    for thr in (thresholds or [0.40, 0.44, 0.48, 0.52]):
        thr_cfg = risk_cfg.model_copy(update={"confidence_threshold": float(thr)})
        thr_bt = run_backtest(clean_df, probs, risk_cfg=thr_cfg, periods_per_year=periods_per_year)
        sweep[f"{thr:.2f}"] = {
            "return_pct": round(float(thr_bt.metrics["total_return_pct"]), 2),
            "sharpe": round(float(thr_bt.metrics["sharpe_ratio"]), 2),
            "profit_factor": round(float(thr_bt.metrics["profit_factor"]), 2),
            "win_rate_pct": round(float(thr_bt.metrics["win_rate_pct"]), 1),
            "trades": int(thr_bt.metrics["total_trades"]),
        }

    variant_metrics: dict[str, dict[str, float]] = {}
    for vname, vupd in (variants or {}).items():
        v_cfg = risk_cfg.model_copy(update=vupd)
        v_bt = run_backtest(clean_df, probs, risk_cfg=v_cfg, periods_per_year=periods_per_year)
        variant_metrics[vname] = {
            "return_pct": round(float(v_bt.metrics["total_return_pct"]), 2),
            "profit_factor": round(float(v_bt.metrics["profit_factor"]), 2),
            "max_dd_pct": round(float(v_bt.metrics["max_drawdown_pct"]), 2),
            "trades": int(v_bt.metrics["total_trades"]),
        }

    wf_summary: dict[str, float] | None = None
    if include_walk_forward and len(clean_df) >= 300:
        try:
            wf_res = run_walk_forward_validation(
                featured_df=clean_df,
                settings=settings,
                model_type="lightgbm",
                n_splits=4,
                risk_cfg=risk_cfg,
            )
            wf_summary = {k: round(float(v), 3) for k, v in wf_res.summary.items()}
        except Exception:
            wf_summary = None

    panel_assets = set(meta.get("panel_assets") or [])
    in_panel = symbol in panel_assets

    # Signal distribution diagnostics
    p_sell = probs[:, 0]
    p_buy = probs[:, 2]
    max_dir_prob = np.maximum(p_sell, p_buy)
    pct_above_thr = float(np.mean(max_dir_prob >= risk_cfg.confidence_threshold) * 100.0)

    trades_records: list[dict[str, Any]] = []
    if not bt.trades.empty:
        tdf = bt.trades.copy()
        tdf["symbol"] = symbol
        trades_records = tdf.to_dict(orient="records")

    return {
        "_trades": trades_records,
        "symbol": symbol,
        "in_panel": in_panel,
        "candles": int(len(clean_df)),
        "start_utc": str(clean_df["timestamp"].iloc[0]),
        "end_utc": str(clean_df["timestamp"].iloc[-1]),
        "total_return_pct": round(float(m["total_return_pct"]), 2),
        "buy_hold_return_pct": round(float(m["buy_hold_return_pct"]), 2),
        "sharpe_ratio": round(float(m["sharpe_ratio"]), 2),
        "sortino_ratio": round(float(m["sortino_ratio"]), 2),
        "max_drawdown_pct": round(float(m["max_drawdown_pct"]), 2),
        "profit_factor": round(float(m["profit_factor"]), 2),
        "win_rate_pct": round(float(m["win_rate_pct"]), 1),
        "avg_trade_return_pct": round(float(m["avg_trade_return_pct"]), 3),
        "total_trades": int(m["total_trades"]),
        "signal_rate_pct": round(pct_above_thr, 1),
        "recommendation": _classify_coin(m),
        "threshold_sweep": sweep,
        "variants": variant_metrics,
        "walk_forward": wf_summary,
    }


def summarize_universe(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate universe metrics and compare in-panel vs. unseen coins."""
    if not results:
        return {"count": 0}

    def _agg(rows: list[dict[str, Any]]) -> dict[str, float | int]:
        if not rows:
            return {"count": 0}
        return {
            "count": len(rows),
            "avg_return_pct": round(float(np.mean([r["total_return_pct"] for r in rows])), 2),
            "avg_sharpe": round(float(np.mean([r["sharpe_ratio"] for r in rows])), 2),
            "avg_profit_factor": round(float(np.mean([r["profit_factor"] for r in rows])), 2),
            "avg_win_rate_pct": round(float(np.mean([r["win_rate_pct"] for r in rows])), 1),
            "avg_max_dd_pct": round(float(np.mean([r["max_drawdown_pct"] for r in rows])), 2),
            "total_trades": int(sum(r["total_trades"] for r in rows)),
        }

    in_panel = [r for r in results if r.get("in_panel")]
    unseen = [r for r in results if not r.get("in_panel")]

    def _variant_agg(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
        out: dict[str, dict[str, float | int]] = {}
        names = sorted({v for r in rows for v in (r.get("variants") or {})})
        for v in names:
            vals = [r["variants"][v] for r in rows if v in (r.get("variants") or {})]
            if not vals:
                continue
            out[v] = {
                "avg_return_pct": round(float(np.mean([x["return_pct"] for x in vals])), 2),
                "avg_profit_factor": round(float(np.mean([min(x["profit_factor"], 10.0) for x in vals])), 2),
                "avg_max_dd_pct": round(float(np.mean([x["max_dd_pct"] for x in vals])), 2),
                "total_trades": int(sum(x["trades"] for x in vals)),
                "positive_coins": int(sum(1 for x in vals if x["return_pct"] > 0)),
            }
        return out

    return {
        "overall": _agg(results),
        "in_panel": _agg(in_panel),
        "out_of_panel": _agg(unseen),
        "filter_ablation": {
            "overall": _variant_agg(results),
            "in_panel": _variant_agg(in_panel),
            "out_of_panel": _variant_agg(unseen),
        },
        "keep_symbols": [r["symbol"] for r in results if r.get("recommendation") == "KEEP"],
        "watch_symbols": [r["symbol"] for r in results if r.get("recommendation") == "WATCH"],
        "exclude_symbols": [r["symbol"] for r in results if r.get("recommendation") == "EXCLUDE"],
    }


def format_universe_markdown(payload: dict[str, Any]) -> str:
    """Render a concise Markdown report from the universe analysis payload."""
    lines = [
        "# AlSatBotu 20-Coin Derin Tarama & Backtest Raporu",
        "",
        f"- **Tarih (UTC):** {payload['generated_at_utc']}",
        f"- **Model:** `{payload['model_name']}` (`{payload['timeframe']}`, eşik `{payload['confidence_threshold']}`)",
        "",
        "> **Not:** Panel içi coinlerin son ~1000 mumu, eğitimde doğrulama (early-stopping / ağırlık / eşik kalibrasyonu)",
        "> ve test dilimine denk gelir; bu yüzden panel içi sonuçlar iyimser olabilir. Gerçek genelleme ölçüsü panel dışı coinlerdir.",
        "> Win rate bacak bazlıdır (kısmi TP ayrı işlem sayılır); pozisyon bazlı değerler `trade_analytics.md` içindedir.",
        "",
        "## Özet Karşılaştırma",
    ]
    summary = payload.get("summary", {})
    for label, key in [("Genel (Tümü)", "overall"), ("Eğitim Seti İçi (In-Panel)", "in_panel"), ("Eğitim Dışı (Out-of-Panel)", "out_of_panel")]:
        s = summary.get(key, {})
        if s.get("count", 0) > 0:
            lines.append(
                f"- **{label} ({s['count']} coin):** Ort. Getiri `{s['avg_return_pct']:+.2f}%` | "
                f"Sharpe `{s['avg_sharpe']:.2f}` | PF `{s['avg_profit_factor']:.2f}` | "
                f"Win Rate `{s['avg_win_rate_pct']:.1f}%` | Ort. Max DD `{s['avg_max_dd_pct']:.2f}%` | İşlem `{s['total_trades']}`"
            )

    lines.extend([
        "",
        f"- **KEEP:** {', '.join(summary.get('keep_symbols') or ['—'])}",
        f"- **WATCH:** {', '.join(summary.get('watch_symbols') or ['—'])}",
        f"- **EXCLUDE:** {', '.join(summary.get('exclude_symbols') or ['—'])}",
        "",
    ])
    ablation = summary.get("filter_ablation") or {}
    if ablation.get("overall"):
        lines.extend([
            "## Rejim Filtresi Ablasyonu (Ort. coin başına)",
            "",
            "| Varyant | Kapsam | Ort. Getiri % | Ort. PF (≤10) | Ort. Max DD % | İşlem | Pozitif Coin |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for scope_key, scope_label in [("overall", "Tümü"), ("in_panel", "Panel içi"), ("out_of_panel", "Panel dışı")]:
            for vname, s in (ablation.get(scope_key) or {}).items():
                lines.append(
                    f"| {vname} | {scope_label} | {s['avg_return_pct']:+.2f}% | {s['avg_profit_factor']:.2f} | "
                    f"{s['avg_max_dd_pct']:.2f}% | {s['total_trades']} | {s['positive_coins']} |"
                )
        lines.append("")
    lines.extend([
        "## Coin Bazlı Performans",
        "",
        "| Sembol | Panel | Getiri % | Buy&Hold % | Sharpe | PF | Win % | İşlem | Max DD % | Öneri |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in payload.get("results", []):
        panel_tag = "Evet" if r["in_panel"] else "Hayır"
        lines.append(
            f"| {r['symbol']} | {panel_tag} | {r['total_return_pct']:+.2f}% | {r['buy_hold_return_pct']:+.2f}% | "
            f"{r['sharpe_ratio']:.2f} | {r['profit_factor']:.2f} | {r['win_rate_pct']:.1f}% | "
            f"{r['total_trades']} | {r['max_drawdown_pct']:.2f}% | **{r['recommendation']}** |"
        )
    return "\n".join(lines) + "\n"


def _resolve_model_dir(models_dir: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        return p
    cloud_dir = models_dir / "BTC_USDT_4h_ensemble_cloud"
    if (cloud_dir / "metadata.json").exists():
        return cloud_dir
    candidates = sorted(models_dir.glob("*/metadata.json"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No trained models found in {models_dir}")
    return candidates[0].parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 20-coin trading universe with active model.")
    parser.add_argument("--config", type=str, default=None, help="Path to settings.yaml")
    parser.add_argument("--model-dir", type=str, default=None, help="Model artifact directory")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_UNIVERSE_SYMBOLS), help="Comma-separated symbols")
    parser.add_argument("--limit", type=int, default=1000, help="Candles per symbol")
    parser.add_argument("--walk-forward", action="store_true", help="Also run 4-fold LightGBM walk-forward per coin")
    parser.add_argument("--no-ablation", action="store_true", help="Skip regime filter ablation variants")
    args = parser.parse_args()

    settings = load_settings(args.config)
    model_dir = _resolve_model_dir(ROOT / settings.data.models_dir, args.model_dir)
    model, scaler, meta = load_trained_artifact(model_dir)

    timeframe = str(meta.get("timeframe", settings.data.timeframe))
    eff_conf = float(meta.get("calibrated_confidence_threshold", settings.risk.confidence_threshold))
    eff_ema200 = bool(meta.get("calibrated_trend_filter_ema200", settings.risk.trend_filter_ema200))
    risk_cfg = settings.risk.model_copy(
        update={
            "confidence_threshold": eff_conf,
            "trend_filter_ema200": eff_ema200,
        }
    )

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    # BTC regime reference (closed candles only) shared by every symbol's backtest
    btc_featured: pd.DataFrame | None = None
    try:
        btc_raw, btc_src = fetch_ohlcv(
            symbol="BTC/USDT", timeframe=timeframe, limit=args.limit, source="auto", exchange_id=settings.data.exchange
        )
        if btc_src != "synthetic":
            btc_closed = btc_raw.iloc[:-1].reset_index(drop=True) if len(btc_raw) > 100 else btc_raw
            btc_featured = add_technical_features(btc_closed, settings.features, timeframe=timeframe)
    except Exception as exc:
        print(f"[WARN] BTC regime reference unavailable: {exc}")
    variants = None if args.no_ablation else FILTER_VARIANTS

    for sym in symbols:
        try:
            raw_df, data_source = fetch_ohlcv(
                symbol=sym,
                timeframe=timeframe,
                limit=args.limit,
                source="auto",
                exchange_id=settings.data.exchange,
            )
            if data_source == "synthetic":
                raise RuntimeError(f"Exchange unreachable for {sym} (synthetic fallback blocked).")
            row = evaluate_symbol_backtest(
                raw_df=raw_df,
                symbol=sym,
                model=model,
                scaler=scaler,
                meta=meta,
                settings=settings,
                risk_cfg=risk_cfg,
                timeframe=timeframe,
                include_walk_forward=args.walk_forward,
                btc_featured_df=btc_featured,
                variants=variants,
            )
            results.append(row)
            print(
                f"[OK] {sym:<10} | Ret: {row['total_return_pct']:+6.2f}% | PF: {row['profit_factor']:4.2f} | "
                f"WR: {row['win_rate_pct']:5.1f}% | Trades: {row['total_trades']:2d} | {row['recommendation']}"
            )
        except Exception as exc:
            errors.append({"symbol": sym, "error": str(exc)})
            print(f"[ERR] {sym:<10} | {exc}")

    all_trades: list[dict[str, Any]] = []
    for r in results:
        all_trades.extend(r.pop("_trades", []))
    results.sort(key=lambda r: (r["profit_factor"], r["total_return_pct"]), reverse=True)
    summary = summarize_universe(results)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_dir.name,
        "timeframe": timeframe,
        "confidence_threshold": eff_conf,
        "trend_filter_ema200": eff_ema200,
        "results": results,
        "summary": summary,
        "backtest_trade_analytics": summarize_trades(all_trades),
        "errors": errors,
    }

    reports_dir = ROOT / settings.data.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "universe_analysis.json"
    md_path = reports_dir / "universe_analysis.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md_path.write_text(format_universe_markdown(payload), encoding="utf-8")
    print(f"\nSaved reports -> {json_path} & {md_path}")


if __name__ == "__main__":
    main()
