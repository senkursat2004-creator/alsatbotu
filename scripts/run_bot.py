"""7/24 Autonomous Multi-Symbol Paper Trading Bot for AlSatBotu (100% Virtual Wallet by default).

Features:
- Multi-symbol scanner (default: BTC/USDT, ETH/USDT, SOL/USDT) selecting the highest-confidence valid setup.
- ATR dynamic Stop-Loss / Take-Profit + Trailing Stop (Breakeven + profit lock).
- 200 EMA Trend Filter & Daily Max-Loss Circuit Breaker (default: 3%).
- Optional Telegram notifications when TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID env vars are set.
"""

from __future__ import annotations

import argparse
import atexit
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from .env into os.environ without external dependencies."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


_load_dotenv(ROOT / ".env")

from alsatbotu.config import RiskConfig, load_settings
from alsatbotu.data import enrich_with_external_sources, fetch_ohlcv
from alsatbotu.features import add_technical_features
from alsatbotu.models import load_trained_artifact
from alsatbotu.trading import PaperTradingEngine, TelegramNotifier
from alsatbotu.trading.execution import (
    candidate_score,
    execution_block_reason,
    fetch_funding_rate,
    fetch_intrabar_range,
    fetch_spread_pct,
    max_correlation_with,
)
from alsatbotu.trading.regime import latest_btc_snapshot, latest_regime_snapshot, regime_block_reason

_LOG_DIR = ROOT / "artifacts" / "reports"
_LOG_DIR.mkdir(parents=True, exist_ok=True)


def _crash_excepthook(exc_type, exc_value, exc_tb) -> None:
    """Persist uncaught fatal errors even when launched silently via pythonw.exe."""
    try:
        crash_file = _LOG_DIR / "bot_crash.log"
        with crash_file.open("a", encoding="utf-8") as fh:
            fh.write(f"\n--- {datetime.now(timezone.utc).isoformat()} ---\n")
            traceback.print_exception(exc_type, exc_value, exc_tb, file=fh)
    except Exception:
        pass
    sys.__excepthook__(exc_type, exc_value, exc_tb)


sys.excepthook = _crash_excepthook

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        RotatingFileHandler(_LOG_DIR / "bot.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("alsatbotu.bot")


def _round_price(price: float) -> float:
    if price < 0.01:
        return round(price, 7)
    if price < 1.0:
        return round(price, 5)
    if price < 10.0:
        return round(price, 4)
    return round(price, 2)


def _fmt_price_str(price: float) -> str:
    if price < 0.01:
        return f"${price:,.7f}"
    if price < 1.0:
        return f"${price:,.5f}"
    if price < 10.0:
        return f"${price:,.4f}"
    return f"${price:,.2f}"


def _find_best_model_dir(models_dir: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        if (p / "metadata.json").exists():
            return p
        raise FileNotFoundError(f"Model metadata not found at {p}")

    def _model_sort_key(meta_path: Path) -> tuple[str, float]:
        try:
            trained_at = str(json.loads(meta_path.read_text(encoding="utf-8")).get("trained_at_utc", ""))
        except Exception:
            trained_at = ""
        return (trained_at, meta_path.stat().st_mtime)

    candidates = sorted(
        models_dir.glob("*/metadata.json"),
        key=_model_sort_key,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No trained models found in {models_dir}")
    return candidates[0].parent


def _write_status(status_path: Path, payload: dict) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = status_path.with_suffix(f".tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp_path, status_path)


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == 259  # STILL_ACTIVE
            return True
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except (OSError, SystemError):
        return False


def _acquire_pid_lock(lock_path: Path) -> None:
    """Prevent two autonomous bot processes from writing to paper_wallet.json concurrently (atomic)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    for _attempt in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(str(os.getpid()))
            break
        except FileExistsError:
            try:
                existing_pid = int(lock_path.read_text(encoding="utf-8").strip())
                if existing_pid != os.getpid() and _pid_is_alive(existing_pid):
                    logger.error("Another AlSatBotu bot instance is already running (PID %d). Exiting.", existing_pid)
                    sys.exit(0)
            except (ValueError, OSError):
                pass
            # Stale lock from dead process — remove and retry atomic creation
            lock_path.unlink(missing_ok=True)
    else:
        lock_path.write_text(str(os.getpid()), encoding="utf-8")

    def _release() -> None:
        try:
            if lock_path.exists() and lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                lock_path.unlink(missing_ok=True)
        except Exception:
            pass

    atexit.register(_release)


def _evaluate_symbol(
    model,
    scaler,
    meta: dict,
    settings,
    symbol: str,
    timeframe: str,
    use_external: bool,
    trend_ema_period: int = 50,
) -> dict:
    bpd = {"1m": 1440, "5m": 288, "15m": 96, "30m": 48, "1h": 24, "4h": 6, "1d": 1}.get(timeframe, 24)
    # Fetch >= 750 candles so EMA-200 has ~690 bars of warmup before the 60-bar sequence window (<0.1% drift)
    min_limit = min(1000, max(750, bpd * 7 + 350))
    raw_df, data_source = fetch_ohlcv(
        symbol=symbol,
        timeframe=timeframe,
        limit=min_limit,
        source="auto",
        exchange_id=settings.data.exchange,
    )
    if data_source == "synthetic":
        raise RuntimeError(f"Live exchange unreachable for {symbol}; skipping tick to avoid synthetic prices.")

    # CRITICAL FIX #1: Separate live mark price (latest tick) from CLOSED candles for ML inference!
    # The last row of fetch_ohlcv is an incomplete forming candle with artificially low volume.
    live_price = float(raw_df.iloc[-1]["close"])
    if not np.isfinite(live_price) or live_price <= 0.0:
        raise RuntimeError(f"Invalid live price ({live_price}) for {symbol}; skipping.")
    latest_ts = raw_df.iloc[-1]["timestamp"]
    if hasattr(latest_ts, "to_pydatetime"):
        age_hours = (datetime.now(timezone.utc) - latest_ts.to_pydatetime()).total_seconds() / 3600.0
        max_stale_hours = max(6.0, (bpd_minutes := {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}.get(timeframe, 240)) * 3 / 60.0)
        if age_hours > max_stale_hours:
            raise RuntimeError(f"Stale OHLCV feed for {symbol}: latest candle is {age_hours:.1f}h old.")
    closed_df = raw_df.iloc[:-1].reset_index(drop=True) if len(raw_df) > 100 else raw_df

    req_cols: list[str] = meta["feature_cols"]
    needs_ext = any(c.startswith("feat_ext_") for c in req_cols)
    needs_news = any("news" in c for c in req_cols)
    work_df = closed_df
    ext_sources: list[str] = []
    if use_external and needs_ext:
        work_df, report = enrich_with_external_sources(
            base_df=closed_df,
            symbol=symbol,
            timeframe=timeframe,
            include_funding=True,
            include_fear_greed=True,
            include_macro=True,
            include_news=needs_news,
            use_finbert=False,
            cross_symbols=["ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"],
        )
        ext_sources = report.sources_used

    featured_df = add_technical_features(work_df, settings.features, timeframe=timeframe)
    scaler_means = getattr(scaler, "mean_", None)
    for idx, col in enumerate(req_cols):
        neutral_val = float(scaler_means[idx]) if (scaler_means is not None and idx < len(scaler_means)) else 0.0
        if col not in featured_df.columns:
            featured_df[col] = neutral_val
        elif featured_df[col].isna().all():
            featured_df[col] = neutral_val

    lookback = max(settings.model.lookback_window, 60)
    regime = latest_regime_snapshot(featured_df, timeframe, htf_ema_days=settings.risk.htf_ema_days)
    btc_regime = latest_btc_snapshot(featured_df, timeframe) if symbol.upper().startswith("BTC/") else None
    log_rets = np.log(closed_df["close"].astype(float)).diff().tail(60).to_numpy(dtype=float)
    clean_feat = featured_df.dropna(subset=req_cols).tail(lookback + 5)
    X_scaled = scaler.transform(clean_feat[req_cols].to_numpy(dtype=np.float32))
    probs = model.predict_proba(X_scaled)[-1]

    latest_closed = clean_feat.iloc[-1]
    ema_col = f"ema_{trend_ema_period}"
    if ema_col not in latest_closed:
        ema_col = "ema_50" if "ema_50" in latest_closed else "ema_200"
    return {
        "symbol": symbol,
        "price": live_price,
        "probs": (float(probs[0]), float(probs[1]), float(probs[2])),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "candle_time": str(latest_closed["timestamp"]),
        "candle_close": float(latest_closed["close"]),
        "atr": float(latest_closed["atr"]) if "atr" in latest_closed and np.isfinite(latest_closed["atr"]) else None,
        "ema_trend": float(latest_closed[ema_col]) if ema_col in latest_closed and np.isfinite(latest_closed[ema_col]) else None,
        "data_source": data_source,
        "external_sources": ext_sources,
        "regime": regime,
        "btc_regime": btc_regime,
        "returns": log_rets,
    }


def run_multi_symbol_tick(
    model,
    scaler,
    meta: dict,
    engine: PaperTradingEngine,
    settings,
    symbols: list[str],
    timeframe: str,
    use_external: bool,
    trend_ema_period: int = 50,
    notifier: TelegramNotifier | None = None,
) -> tuple[dict, list[dict]]:
    """Scan ALL symbols every tick: manage all open positions AND open new high-confidence setups while free cash & slots allow."""
    engine._normalize_positions(engine.state)
    open_positions: dict = engine.state.get("positions") or {}
    scan_summary: list[dict] = []
    evals_by_sym: dict[str, dict] = {}
    candidates: list[tuple[float, dict]] = []
    fallback_ev: dict | None = None
    best_fallback_key: tuple[int, int, float] = (-1, -1, -1.0)
    ref_only = {s.upper() for s in engine.rm.cfg.reference_only_symbols}

    # Ensure any currently open symbol is included even if not in default symbols list
    scan_list = list(dict.fromkeys(list(open_positions.keys()) + list(symbols)))

    # 1. Evaluate ALL symbols simultaneously
    raw_signals: dict[str, object] = {}
    for sym in scan_list:
        try:
            ev = _evaluate_symbol(
                model, scaler, meta, settings, sym, timeframe, use_external, trend_ema_period=trend_ema_period
            )
            sig = engine.rm.evaluate_signal(ev["probs"])
            trend_ok = True
            if engine.rm.cfg.trend_filter_ema200 and ev["ema_trend"] is not None:
                if sig.side == "LONG" and ev["price"] < ev["ema_trend"]:
                    trend_ok = False
                elif sig.side == "SHORT" and ev["price"] > ev["ema_trend"]:
                    trend_ok = False

            evals_by_sym[sym] = ev
            raw_signals[sym] = (sig, trend_ok)
        except Exception as exc:
            logger.warning("Symbol scan failed for %s: %s", sym, exc)

    if not evals_by_sym:
        raise RuntimeError("No symbols could be evaluated in this tick.")

    # 1b. Merge BTC market regime into every symbol's closed-candle regime snapshot (fail-open if BTC missing)
    btc_snap = next(
        (e.get("btc_regime") for s, e in evals_by_sym.items() if s.upper().startswith("BTC/") and e.get("btc_regime")),
        None,
    ) or {}
    for sym, ev in evals_by_sym.items():
        ev["regime"] = {**(ev.get("regime") or {}), **btc_snap}
        sig, trend_ok = raw_signals[sym]  # type: ignore[misc]
        regime_reason = (
            regime_block_reason(
                sig.side,
                float(ev["price"]),
                engine.rm.cfg,
                htf_ema=ev["regime"].get("htf_ema"),
                ext_atr=ev["regime"].get("ext_atr"),
                btc_ret_24h=ev["regime"].get("btc_ret_24h"),
                btc_above_ema200=ev["regime"].get("btc_above_ema200"),
                is_btc=sym.upper().startswith("BTC/"),
                atr_pct=ev["regime"].get("atr_pct"),
                upper_wick_ratio=ev["regime"].get("upper_wick_ratio"),
                lower_wick_ratio=ev["regime"].get("lower_wick_ratio"),
            )
            if sig.side in ("LONG", "SHORT")
            else None
        )
        is_ref_only = sym.upper() in ref_only
        if is_ref_only and regime_reason is None and sig.side in ("LONG", "SHORT") and sym not in open_positions:
            regime_reason = "REFERENCE_SYMBOL_ONLY"
        score = candidate_score(ev["probs"], sig.side, ev["regime"].get("ext_atr"))
        scan_summary.append(
            {
                "symbol": sym,
                "price": _round_price(ev["price"]),
                "signal": sig.side,
                "confidence": round(sig.confidence, 4),
                "prob_sell": round(sig.prob_sell, 4),
                "prob_hold": round(sig.prob_hold, 4),
                "prob_buy": round(sig.prob_buy, 4),
                "atr_pct": round(float(ev["regime"]["atr_pct"]), 5) if ev["regime"].get("atr_pct") is not None else None,
                "score": round(score, 4),
                "trend_ok": trend_ok,
                "regime_block": regime_reason,
                "status": (
                    f"OPEN ({open_positions[sym]['side']})"
                    if sym in open_positions
                    else ("REF_ONLY" if is_ref_only else "WATCH")
                ),
            }
        )
        dir_prob = max(sig.prob_buy, sig.prob_sell)
        fb_key = (
            0 if is_ref_only else 1,
            1 if sig.side in ("LONG", "SHORT") else 0,
            sig.confidence if sig.side in ("LONG", "SHORT") else dir_prob,
        )
        if fb_key > best_fallback_key:
            best_fallback_key = fb_key
            fallback_ev = ev
        if (
            sym not in open_positions
            and not is_ref_only
            and sig.side in ("LONG", "SHORT")
            and trend_ok
            and regime_reason is None
        ):
            candidates.append((score, ev))

    events_emitted: list[dict] = []
    mark_prices = {s: e["price"] for s, e in evals_by_sym.items()}
    if notifier is not None and engine.state.get("last_cb_alert_day"):
        notifier._last_cb_alert_day = str(engine.state["last_cb_alert_day"])

    # 2. First update ALL open positions (SL / TP / Trailing Stop / Opposite Signal)
    for sym in list(open_positions.keys()):
        ev = evals_by_sym.get(sym)
        if ev is None:
            continue
        ib_high = ib_low = None
        if engine.rm.cfg.use_intrabar_sl_tp:
            pos_now = open_positions.get(sym) or {}
            ib_high, ib_low = fetch_intrabar_range(
                sym, pos_now.get("entry_time"), pos_now.get("ib_checked_until")
            )
        event = engine.step(
            symbol=sym,
            price=ev["price"],
            probs=ev["probs"],
            timestamp=ev["timestamp"],
            atr=ev["atr"],
            ema_200=ev["ema_trend"],
            candle_time=ev["candle_time"],
            candle_close=ev.get("candle_close"),
            mark_prices=mark_prices,
            regime=ev.get("regime"),
            intrabar_high=ib_high,
            intrabar_low=ib_low,
        )
        event["data_source"] = ev["data_source"]
        event["external_sources"] = ev["external_sources"]
        events_emitted.append(event)
        if notifier is not None:
            notifier.notify_event(event, position=(engine.state.get("positions") or {}).get(sym))
            if notifier._last_cb_alert_day and engine.state.get("last_cb_alert_day") != notifier._last_cb_alert_day:
                engine.state["last_cb_alert_day"] = notifier._last_cb_alert_day
                engine._save()

    # 3. Open new positions for top-confidence valid candidates while slots & free cash remain
    candidates.sort(key=lambda x: x[0], reverse=True)
    for _conf, ev in candidates:
        cur_positions = engine.state.get("positions") or {}
        if len(cur_positions) >= engine.rm.cfg.max_open_positions or engine.free_cash() < 25.0:
            break
        sym = ev["symbol"]
        if sym in cur_positions:
            continue
        cand_side = engine.rm.evaluate_signal(ev["probs"]).side
        gate_reason: str | None = None
        cfg = engine.rm.cfg
        if cfg.max_correlation > 0:
            same_side_rets = [
                evals_by_sym[s]["returns"]
                for s, p in cur_positions.items()
                if p.get("side") == cand_side and s in evals_by_sym and evals_by_sym[s].get("returns") is not None
            ]
            corr = max_correlation_with(ev.get("returns"), same_side_rets)
            if corr > cfg.max_correlation:
                gate_reason = f"FILTERED_BY_CORRELATION ({corr:.2f})"
        if gate_reason is None and (cfg.max_spread_pct > 0 or cfg.max_abs_funding_rate > 0):
            spread = fetch_spread_pct(sym) if cfg.max_spread_pct > 0 else None
            funding = fetch_funding_rate(sym) if cfg.max_abs_funding_rate > 0 else None
            gate_reason = execution_block_reason(cand_side, cfg, spread_pct=spread, funding_rate=funding)
        if gate_reason is not None:
            logger.info("Candidate %s %s skipped: %s", sym, cand_side, gate_reason)
            for row in scan_summary:
                if row["symbol"] == sym:
                    row["regime_block"] = gate_reason
            continue
        event = engine.step(
            symbol=sym,
            price=ev["price"],
            probs=ev["probs"],
            timestamp=ev["timestamp"],
            atr=ev["atr"],
            ema_200=ev["ema_trend"],
            candle_time=ev["candle_time"],
            candle_close=ev.get("candle_close"),
            mark_prices=mark_prices,
            regime=ev.get("regime"),
        )
        event["data_source"] = ev["data_source"]
        event["external_sources"] = ev["external_sources"]
        events_emitted.append(event)
        if notifier is not None:
            notifier.notify_event(event, position=(engine.state.get("positions") or {}).get(sym))
            if notifier._last_cb_alert_day and engine.state.get("last_cb_alert_day") != notifier._last_cb_alert_day:
                engine.state["last_cb_alert_day"] = notifier._last_cb_alert_day
                engine._save()

    # 4. If no positions were open and no candidates fired, record the top-confidence observation
    if not events_emitted and fallback_ev is not None:
        event = engine.step(
            symbol=fallback_ev["symbol"],
            price=fallback_ev["price"],
            probs=fallback_ev["probs"],
            timestamp=fallback_ev["timestamp"],
            atr=fallback_ev["atr"],
            ema_200=fallback_ev["ema_trend"],
            candle_time=fallback_ev["candle_time"],
            candle_close=fallback_ev.get("candle_close"),
            mark_prices=mark_prices,
            regime=fallback_ev.get("regime"),
        )
        event["data_source"] = fallback_ev["data_source"]
        event["external_sources"] = fallback_ev["external_sources"]
        events_emitted.append(event)

    # Return the most actionable event (OPEN/CLOSE/TRAIL first, otherwise last event) with full portfolio equity
    port_eq = round(engine.portfolio_equity(mark_prices), 2)
    non_actionable = ("HOLD", "SL_SIDE_COOLDOWN", "STALE_CANDLE_PRICE_DRIFT", "MAX_SAME_SIDE_LIMIT")
    actionable = [
        e for e in events_emitted
        if e.get("action") not in non_actionable and not str(e.get("action", "")).startswith("FILTERED_BY_")
    ]
    primary_event = actionable[-1] if actionable else events_emitted[-1]
    primary_event["equity"] = port_eq
    primary_event["open_positions_count"] = len(engine.state.get("positions") or {})
    return primary_event, scan_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="AlSatBotu 7/24 Autonomous Multi-Symbol Virtual Wallet Bot")
    parser.add_argument("--model-dir", default=None, help="Path to trained model artifact directory")
    parser.add_argument(
        "--symbols",
        default="BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,XRP/USDT,AVAX/USDT,ADA/USDT,DOGE/USDT,LINK/USDT,SUI/USDT,DOT/USDT,LTC/USDT,NEAR/USDT,ARB/USDT,FIL/USDT",
        help="Comma-separated symbols to scan",
    )
    parser.add_argument("--interval", type=int, default=900, help="Seconds between ticks (default: 900s = 15m)")
    parser.add_argument("--confidence", type=float, default=None, help="Minimum signal confidence threshold (defaults to model's calibrated threshold)")
    parser.add_argument("--trend-ema", type=int, default=None, choices=[0, 21, 50, 200], help="Trend filter EMA period (defaults to model's calibrated trend filter)")
    parser.add_argument("--daily-max-loss", type=float, default=None, help="Daily circuit breaker max loss (defaults to settings.yaml)")
    parser.add_argument("--max-positions", type=int, default=None, help="Max simultaneous open positions across symbols (defaults to settings.yaml)")
    parser.add_argument("--no-external", action="store_true", help="Disable external Futures/Macro/News enrichment")
    parser.add_argument("--testnet", action="store_true", help="Also mirror orders to Binance Spot Testnet")
    parser.add_argument("--once", action="store_true", help="Run a single evaluation tick and exit")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    settings = load_settings()
    models_dir = settings.resolve_path(settings.data.models_dir)
    reports_dir = settings.resolve_path(settings.data.reports_dir)
    wallet_path = reports_dir / "paper_wallet.json"
    status_path = reports_dir / "bot_status.json"
    if not args.once:
        _acquire_pid_lock(reports_dir / "bot.lock")

    model_dir = _find_best_model_dir(models_dir, args.model_dir)
    model, scaler, meta = load_trained_artifact(model_dir)
    timeframe = meta.get("timeframe", "4h")

    eff_confidence = (
        float(args.confidence)
        if args.confidence is not None
        else float(meta.get("calibrated_confidence_threshold", settings.risk.confidence_threshold))
    )
    if args.trend_ema is not None:
        eff_trend_ema = int(args.trend_ema)
    else:
        use_cal_tf = bool(meta.get("calibrated_trend_filter_ema200", settings.risk.trend_filter_ema200))
        eff_trend_ema = 200 if use_cal_tf else 0

    eff_daily_max_loss = (
        float(args.daily_max_loss)
        if args.daily_max_loss is not None
        else float(settings.risk.daily_max_loss_pct)
    )
    eff_max_positions = (
        max(1, int(args.max_positions))
        if args.max_positions is not None
        else max(1, int(settings.risk.max_open_positions))
    )

    # Carry EVERY risk setting from settings.yaml (incl. regime / execution guards), overriding only CLI/meta values
    risk_cfg = settings.risk.model_copy(
        update={
            "trend_filter_ema200": (eff_trend_ema > 0),
            "daily_max_loss_pct": eff_daily_max_loss,
            "confidence_threshold": eff_confidence,
            "max_open_positions": eff_max_positions,
        }
    )
    risk_cfg = RiskConfig.model_validate(risk_cfg.model_dump())
    engine = PaperTradingEngine(
        wallet_path=wallet_path,
        risk_cfg=risk_cfg,
        use_binance_testnet=args.testnet,
    )
    notifier = TelegramNotifier()

    mode_label = "BINANCE_TESTNET + PAPER" if args.testnet else "VIRTUAL_WALLET_ONLY"
    logger.info(
        "Bot started | Mode: %s | Symbols: %s | Model: %s (%s, %d feats) | Trailing: ON | DailyMaxLoss: %.1f%% | Telegram: %s",
        mode_label,
        ",".join(symbols),
        model_dir.name,
        timeframe,
        len(meta["feature_cols"]),
        eff_daily_max_loss * 100.0,
        "ON" if notifier.enabled else "OFF",
    )

    while True:
        now = datetime.now(timezone.utc)
        try:
            engine.state = engine._load_or_init()
            event, scan_summary = run_multi_symbol_tick(
                model=model,
                scaler=scaler,
                meta=meta,
                engine=engine,
                settings=settings,
                symbols=symbols,
                timeframe=timeframe,
                use_external=not args.no_external,
                trend_ema_period=eff_trend_ema,
                notifier=notifier,
            )

            logger.info(
                "Tick OK | %s @ %s | Signal: %s (%.1f%%) | Action: %s | Open: %d/%d | Equity: $%.2f | CB: %s",
                event["symbol"],
                _fmt_price_str(float(event["price"])),
                event["signal"],
                event["confidence"] * 100.0,
                event["action"],
                len(engine.state.get("positions") or {}),
                risk_cfg.max_open_positions,
                event["equity"],
                "TRIPPED" if engine.state.get("circuit_breaker_tripped") else "OK",
            )
            # Send automated daily evening Telegram summary once per UTC day after 18:00 UTC (21:00 TR)
            today_str = now.strftime("%Y-%m-%d")
            if notifier.enabled and now.hour >= 18 and engine.state.get("last_daily_summary_day") != today_str:
                sent = notifier.notify_daily_summary(
                    equity=float(event["equity"]),
                    initial_capital=float(engine.state.get("initial_capital", settings.risk.initial_capital)),
                    day_start_equity=float(engine.state.get("day_start_equity", event["equity"])),
                    positions=engine.state.get("positions") or {},
                    total_trades=len(engine.state.get("trades") or []),
                )
                if sent:
                    engine.state["last_daily_summary_day"] = today_str
                    engine._save()
            next_run = (now + timedelta(seconds=args.interval)).isoformat() if not args.once else None
            _write_status(
                status_path,
                {
                    "running": not args.once,
                    "mode": mode_label,
                    "symbols": symbols,
                    "model_name": model_dir.name,
                    "timeframe": timeframe,
                    "interval_seconds": args.interval,
                    "confidence_threshold": eff_confidence,
                    "trailing_stop_enabled": True,
                    "daily_max_loss_pct": eff_daily_max_loss,
                    "circuit_breaker_tripped": bool(engine.state.get("circuit_breaker_tripped", False)),
                    "telegram_enabled": notifier.enabled,
                    "last_tick_utc": now.isoformat(),
                    "next_tick_utc": next_run,
                    "scan_summary": scan_summary,
                    "last_event": event,
                    "last_error": None,
                },
            )
        except Exception as exc:
            logger.exception("Bot tick failed: %s", exc)
            prev_status = {}
            if status_path.exists():
                try:
                    prev_status = json.loads(status_path.read_text(encoding="utf-8"))
                except Exception:
                    prev_status = {}
            prev_status.update(
                {
                    "running": not args.once,
                    "mode": mode_label,
                    "symbols": symbols,
                    "model_name": model_dir.name,
                    "timeframe": timeframe,
                    "interval_seconds": args.interval,
                    "last_tick_utc": now.isoformat(),
                    "last_error": str(exc),
                }
            )
            _write_status(status_path, prev_status)

        if args.once:
            break
        time.sleep(max(10, args.interval))


if __name__ == "__main__":
    main()
