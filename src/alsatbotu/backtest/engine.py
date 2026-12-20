"""Event-driven realistic backtesting engine with commission, slippage, SL/TP, and position sizing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from alsatbotu.config import RiskConfig
from alsatbotu.trading.regime import regime_block_reason
from alsatbotu.trading.risk import RiskManager


@dataclass
class BacktestResult:
    """Outputs of a backtest simulation."""

    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, float]


def run_backtest(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    risk_cfg: RiskConfig | None = None,
    periods_per_year: int = 8760,
) -> BacktestResult:
    """Simulate trading strategy on historical OHLCV with model probabilities.

    To avoid lookahead bias:
    - Signal generated at candle `i` close executes at candle `i + 1` open (with slippage).
    - Intrabar Stop-Loss and Take-Profit are checked on candle `i` high/low (SL checked first conservatively).
    - Entry and exit commissions are deducted from realized equity.
    """
    if len(df) != len(probabilities):
        raise ValueError(f"df length ({len(df)}) != probabilities length ({len(probabilities)})")

    rm = RiskManager(risk_cfg)
    cfg = rm.cfg

    cash = cfg.initial_capital
    position: dict[str, float | str | bool | pd.Timestamp] | None = None
    pending_side: str | None = None
    pending_conf: float = 0.0
    side_sl_cooldown_until: dict[str, pd.Timestamp] = {}

    trades: list[dict[str, object]] = []
    equity_rows: list[dict[str, object]] = []
    total_commission = 0.0
    current_day: object = None
    day_start_equity = cfg.initial_capital
    circuit_breaker_active = False

    timestamps = df["timestamp"].tolist()
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    atrs = df["atr"].to_numpy(dtype=float) if "atr" in df.columns else np.full(len(df), np.nan)
    ema200s = df["ema_200"].to_numpy(dtype=float) if "ema_200" in df.columns else np.full(len(df), np.nan)

    def _opt_col(name: str) -> np.ndarray:
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float) if name in df.columns else np.full(len(df), np.nan)

    htf_emas = _opt_col("htf_ema")
    ext_atrs = _opt_col("ext_atr")
    btc_rets = _opt_col("btc_ret_24h")
    btc_aboves = _opt_col("btc_above_ema200")
    if "atr_pct" in df.columns:
        atr_pcts = _opt_col("atr_pct")
    else:
        atr_pcts = np.where(closes > 0, atrs / np.where(closes > 0, closes, 1.0), np.nan)
    candle_rng = highs - lows
    safe_rng = np.where(candle_rng > 0, candle_rng, 1.0)
    if "upper_wick_ratio" in df.columns:
        upper_wicks = _opt_col("upper_wick_ratio")
    else:
        upper_wicks = np.where(
            candle_rng > 0,
            np.clip((highs - np.maximum(opens, closes)) / safe_rng, 0.0, 1.0),
            np.nan,
        )
    if "lower_wick_ratio" in df.columns:
        lower_wicks = _opt_col("lower_wick_ratio")
    else:
        lower_wicks = np.where(
            candle_rng > 0,
            np.clip((np.minimum(opens, closes) - lows) / safe_rng, 0.0, 1.0),
            np.nan,
        )
    filter_counts: dict[str, int] = {}

    for i in range(len(df)):
        ts = timestamps[i]
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        # Reset daily circuit breaker on new UTC calendar day using mark-to-market equity
        ts_day = ts.date() if hasattr(ts, "date") else str(ts)[:10]
        if ts_day != current_day:
            current_day = ts_day
            open_unreal = 0.0
            if position is not None:
                p_qty = float(position["qty"])
                p_entry = float(position["entry_price"])
                open_unreal = (o - p_entry) * p_qty if position["side"] == "LONG" else (p_entry - o) * p_qty
            day_start_equity = max(0.0, cash + open_unreal)
            circuit_breaker_active = False

        # 1. Execute pending signal at current candle open (no lookahead: use prev closed candle's ATR)
        if pending_side is not None and position is None and not circuit_breaker_active:
            entry_price = rm.apply_slippage(o, pending_side, is_entry=True)
            prev_atr = atrs[i - 1] if i > 0 else np.nan
            # Determine Stop-Loss and Take-Profit (ATR-adaptive or fixed %)
            if cfg.use_atr_sl_tp and np.isfinite(prev_atr) and prev_atr > 0:
                sl_pct = float(np.clip((cfg.sl_atr_mult * prev_atr) / entry_price, 0.008, 0.08))
                tp_pct = float(np.clip((cfg.tp_atr_mult * prev_atr) / entry_price, 0.012, 0.16))
                if pending_side == "LONG":
                    sl, tp = entry_price * (1.0 - sl_pct), entry_price * (1.0 + tp_pct)
                else:
                    sl, tp = entry_price * (1.0 + sl_pct), entry_price * (1.0 - tp_pct)
                notional = rm.calculate_position_notional(cash, stop_loss_pct=sl_pct)
            else:
                notional = rm.calculate_position_notional(cash)
                sl, tp = rm.stop_and_target(entry_price, pending_side)

            if notional > 10.0:
                entry_fee = rm.commission(notional)
                cash -= entry_fee
                total_commission += entry_fee
                qty = notional / entry_price
                position = {
                    "side": pending_side,
                    "entry_time": ts,
                    "entry_price": entry_price,
                    "qty": qty,
                    "notional": notional,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "trailing_active": False,
                    "partial_tp_done": False,
                    "peak_price": entry_price,
                    "entry_fee": entry_fee,
                    "confidence": pending_conf,
                }
            pending_side = None
            pending_conf = 0.0

        # 2. Check intrabar Stop-Loss / Take-Profit & update Trailing Stop for open position
        if position is not None:
            side = str(position["side"])
            sl = float(position["stop_loss"])
            tp = float(position["take_profit"])
            entry_p = float(position["entry_price"])
            exit_reason: str | None = None
            raw_exit_price: float | None = None

            if side == "LONG":
                if l <= sl:
                    exit_reason = "TRAILING_STOP" if position.get("trailing_active") else "STOP_LOSS"
                    raw_exit_price = sl
                elif h >= tp:
                    exit_reason = "TAKE_PROFIT"
                    raw_exit_price = tp
                elif cfg.enable_trailing_stop:
                    peak = max(float(position.get("peak_price", entry_p)), h)
                    position["peak_price"] = peak
                    gain_pct = (peak - entry_p) / entry_p
                    if gain_pct >= cfg.breakeven_trigger_pct:
                        be_sl = entry_p * (1.0 + (cfg.commission_rate + cfg.slippage_rate) * 2.0)
                        trail_sl = peak * (1.0 - cfg.trailing_distance_pct)
                        new_sl = max(sl, be_sl, trail_sl)
                        if new_sl > sl:
                            position["stop_loss"] = new_sl
                            position["trailing_active"] = True
            else:
                if h >= sl:
                    exit_reason = "TRAILING_STOP" if position.get("trailing_active") else "STOP_LOSS"
                    raw_exit_price = sl
                elif l <= tp:
                    exit_reason = "TAKE_PROFIT"
                    raw_exit_price = tp
                elif cfg.enable_trailing_stop:
                    trough = min(float(position.get("peak_price", entry_p)), l)
                    position["peak_price"] = trough
                    gain_pct = (entry_p - trough) / entry_p
                    if gain_pct >= cfg.breakeven_trigger_pct:
                        be_sl = entry_p * (1.0 - (cfg.commission_rate + cfg.slippage_rate) * 2.0)
                        trail_sl = trough * (1.0 + cfg.trailing_distance_pct)
                        new_sl = min(sl, be_sl, trail_sl)
                        if new_sl < sl:
                            position["stop_loss"] = new_sl
                            position["trailing_active"] = True

            # Close on opposing high-confidence signal at candle close
            sig = rm.evaluate_signal(probabilities[i])
            if exit_reason is None and sig.side != "FLAT" and sig.side != side:
                exit_reason = "OPPOSITE_SIGNAL"
                raw_exit_price = c

            # Time-Stop: close stagnant non-trailing positions after max_holding_hours (live parity)
            if (
                exit_reason is None
                and cfg.max_holding_hours > 0
                and not bool(position.get("trailing_active", False))
            ):
                try:
                    held_h = (pd.Timestamp(ts) - pd.Timestamp(position["entry_time"])).total_seconds() / 3600.0
                    if held_h >= cfg.max_holding_hours:
                        exit_reason = "TIME_STOP"
                        raw_exit_price = c
                except Exception:
                    pass

            # Partial Take-Profit (50%): lock half at +partial_tp_trigger_pct & move SL to breakeven (live parity)
            if (
                exit_reason is None
                and cfg.enable_partial_tp
                and not bool(position.get("partial_tp_done", False))
            ):
                best_intrabar = h if side == "LONG" else l
                cur_gain = (best_intrabar - entry_p) / entry_p if side == "LONG" else (entry_p - best_intrabar) / entry_p
                if cur_gain >= cfg.partial_tp_trigger_pct:
                    ptp_raw = entry_p * (1.0 + cfg.partial_tp_trigger_pct) if side == "LONG" else entry_p * (1.0 - cfg.partial_tp_trigger_pct)
                    ptp_exit = rm.apply_slippage(ptp_raw, side, is_entry=False)
                    half_qty = float(position["qty"]) * 0.5
                    half_fee = rm.commission(half_qty * ptp_exit)
                    total_commission += half_fee
                    half_gross = (ptp_exit - entry_p) * half_qty if side == "LONG" else (entry_p - ptp_exit) * half_qty
                    half_entry_fee = float(position["entry_fee"]) * 0.5
                    cash = max(0.0, cash + half_gross - half_fee)
                    half_net = half_gross - half_entry_fee - half_fee
                    half_notional = max(float(position["notional"]) * 0.5, 1e-9)
                    trades.append(
                        {
                            "entry_time": position["entry_time"],
                            "exit_time": ts,
                            "side": side,
                            "entry_price": entry_p,
                            "exit_price": ptp_exit,
                            "qty": half_qty,
                            "confidence": float(position["confidence"]),
                            "gross_pnl": half_gross,
                            "fees": half_entry_fee + half_fee,
                            "net_pnl": half_net,
                            "return_pct": (half_net / half_notional) * 100.0,
                            "exit_reason": "PARTIAL_TP_50",
                        }
                    )
                    position["qty"] = float(position["qty"]) - half_qty
                    position["notional"] = float(position["notional"]) * 0.5
                    position["entry_fee"] = float(position["entry_fee"]) - half_entry_fee
                    position["partial_tp_done"] = True
                    if side == "LONG":
                        be_sl = entry_p * (1.0 + (cfg.commission_rate + cfg.slippage_rate) * 2.0)
                        if be_sl > float(position["stop_loss"]):
                            position["stop_loss"] = be_sl
                            position["trailing_active"] = True
                    else:
                        be_sl = entry_p * (1.0 - (cfg.commission_rate + cfg.slippage_rate) * 2.0)
                        if be_sl < float(position["stop_loss"]):
                            position["stop_loss"] = be_sl
                            position["trailing_active"] = True

            # Force close on final candle
            if exit_reason is None and i == len(df) - 1:
                exit_reason = "END_OF_DATA"
                raw_exit_price = c

            if exit_reason is not None and raw_exit_price is not None:
                exit_price = rm.apply_slippage(raw_exit_price, side, is_entry=False)
                qty = float(position["qty"])
                entry_price = float(position["entry_price"])
                exit_notional = qty * exit_price
                exit_fee = rm.commission(exit_notional)
                total_commission += exit_fee

                if side == "LONG":
                    gross_pnl = (exit_price - entry_price) * qty
                else:
                    gross_pnl = (entry_price - exit_price) * qty

                cash = max(0.0, cash + gross_pnl - exit_fee)
                net_pnl = gross_pnl - float(position["entry_fee"]) - exit_fee
                pnl_pct = net_pnl / float(position["notional"])

                trades.append(
                    {
                        "entry_time": position["entry_time"],
                        "exit_time": ts,
                        "side": side,
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "qty": qty,
                        "confidence": float(position["confidence"]),
                        "gross_pnl": gross_pnl,
                        "fees": float(position["entry_fee"]) + exit_fee,
                        "net_pnl": net_pnl,
                        "return_pct": pnl_pct * 100.0,
                        "exit_reason": exit_reason,
                    }
                )
                if exit_reason == "STOP_LOSS" and cfg.post_sl_side_cooldown_hours > 0:
                    try:
                        side_sl_cooldown_until[side] = pd.Timestamp(ts) + timedelta(hours=cfg.post_sl_side_cooldown_hours)
                    except Exception:
                        pass
                position = None

        # Mark-to-market unrealized PnL and daily circuit breaker check (includes open drawdown)
        unrealized = 0.0
        if position is not None:
            qty = float(position["qty"])
            entry_price = float(position["entry_price"])
            if position["side"] == "LONG":
                unrealized = (c - entry_price) * qty
            else:
                unrealized = (entry_price - c) * qty

        equity = max(0.0, cash + unrealized)
        if day_start_equity > 0 and (equity / day_start_equity - 1.0) <= -cfg.daily_max_loss_pct:
            circuit_breaker_active = True

        # 3. Evaluate new entry signal for next candle open if flat and circuit breaker not tripped
        if position is None and not circuit_breaker_active and i < len(df) - 1:
            sig = rm.evaluate_signal(probabilities[i])
            if sig.side in ("LONG", "SHORT"):
                allow = True
                if cfg.post_sl_side_cooldown_hours > 0 and sig.side in side_sl_cooldown_until:
                    try:
                        if pd.Timestamp(ts) < side_sl_cooldown_until[sig.side]:
                            allow = False
                    except Exception:
                        pass
                if allow and cfg.trend_filter_ema200 and np.isfinite(ema200s[i]):
                    if sig.side == "LONG" and c < ema200s[i]:
                        allow = False
                    elif sig.side == "SHORT" and c > ema200s[i]:
                        allow = False
                if allow:
                    reason = regime_block_reason(
                        sig.side,
                        c,
                        cfg,
                        htf_ema=htf_emas[i],
                        ext_atr=ext_atrs[i],
                        btc_ret_24h=btc_rets[i],
                        btc_above_ema200=btc_aboves[i],
                        atr_pct=atr_pcts[i],
                        upper_wick_ratio=upper_wicks[i],
                        lower_wick_ratio=lower_wicks[i],
                    )
                    if reason is not None:
                        allow = False
                        filter_counts[reason] = filter_counts.get(reason, 0) + 1
                if allow:
                    pending_side = sig.side
                    pending_conf = sig.confidence

        equity_rows.append(
            {
                "timestamp": ts,
                "close": c,
                "equity": equity,
                "position": position["side"] if position is not None else "FLAT",
            }
        )

    equity_df = pd.DataFrame(equity_rows)
    equity_df["peak"] = equity_df["equity"].cummax()
    equity_df["drawdown_pct"] = (equity_df["equity"] / equity_df["peak"] - 1.0) * 100.0
    buy_hold_eq = cfg.initial_capital * (equity_df["close"] / equity_df["close"].iloc[0])
    equity_df["buy_hold_equity"] = buy_hold_eq

    trades_df = pd.DataFrame(trades)
    metrics = _compute_backtest_metrics(
        equity_df=equity_df,
        trades_df=trades_df,
        initial_capital=cfg.initial_capital,
        total_commission=total_commission,
        periods_per_year=periods_per_year,
    )
    for reason, cnt in filter_counts.items():
        metrics[f"blocked_{reason.lower()}"] = float(cnt)
    return BacktestResult(equity_curve=equity_df, trades=trades_df, metrics=metrics)


def _compute_backtest_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    initial_capital: float,
    total_commission: float,
    periods_per_year: int,
) -> dict[str, float]:
    final_equity = float(equity_df["equity"].iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100.0
    buy_hold_return_pct = (float(equity_df["close"].iloc[-1]) / float(equity_df["close"].iloc[0]) - 1.0) * 100.0
    max_drawdown_pct = float(equity_df["drawdown_pct"].min())

    rets = equity_df["equity"].pct_change().dropna()
    ret_std = float(rets.std())
    sharpe = float((rets.mean() / ret_std) * np.sqrt(periods_per_year)) if ret_std > 1e-12 else 0.0

    # Standard Sortino downside deviation around 0: sqrt(mean(min(r, 0)^2))
    neg_sq = np.minimum(rets.to_numpy(dtype=float), 0.0) ** 2
    down_dev = float(np.sqrt(np.mean(neg_sq))) if len(neg_sq) > 0 else 0.0
    sortino = float((rets.mean() / down_dev) * np.sqrt(periods_per_year)) if down_dev > 1e-12 else 0.0

    n_trades = len(trades_df)
    if n_trades > 0:
        wins = trades_df[trades_df["net_pnl"] > 0]
        losses = trades_df[trades_df["net_pnl"] <= 0]
        win_rate_pct = float(len(wins) / n_trades * 100.0)
        gross_profit = float(wins["net_pnl"].sum())
        gross_loss = abs(float(losses["net_pnl"].sum()))
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 1e-9 else (float("inf") if gross_profit > 0 else 0.0)
        avg_trade_pct = float(trades_df["return_pct"].mean())
    else:
        win_rate_pct = 0.0
        profit_factor = 0.0
        avg_trade_pct = 0.0

    return {
        "initial_capital": float(initial_capital),
        "final_equity": final_equity,
        "total_return_pct": total_return_pct,
        "buy_hold_return_pct": buy_hold_return_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "total_trades": float(n_trades),
        "win_rate_pct": win_rate_pct,
        "profit_factor": profit_factor if np.isfinite(profit_factor) else 99.0,
        "avg_trade_return_pct": avg_trade_pct,
        "total_commission_paid": float(total_commission),
    }
