"""Post-trade analytics: exit-reason / symbol / side / confidence / entry-hour breakdowns.

Works on both live `paper_wallet.json` trade records and backtest `trades` DataFrames.
Partial take-profit legs (`PARTIAL_TP_50`) are merged into one *position-level* round trip
so that win rate is not artificially inflated by counting the half-exit as a separate win.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

CONFIDENCE_BINS = [0.0, 0.42, 0.44, 0.46, 0.48, 0.50, 0.55, 1.01]
CONFIDENCE_LABELS = ["<0.42", "0.42-0.44", "0.44-0.46", "0.46-0.48", "0.48-0.50", "0.50-0.55", ">=0.55"]
NON_ENTRY_ACTIONS = {"HOLD", "TRAIL_STOP_MOVED"}


def _to_frame(trades: Iterable[dict[str, Any]] | pd.DataFrame | None) -> pd.DataFrame:
    if trades is None:
        return pd.DataFrame()
    df = trades.copy() if isinstance(trades, pd.DataFrame) else pd.DataFrame(list(trades))
    if df.empty:
        return df
    if "symbol" not in df.columns:
        df["symbol"] = "UNKNOWN"
    for col in ("net_pnl", "fees", "notional", "return_pct"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if "fees" not in df.columns:
        df["fees"] = 0.0
    df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True, errors="coerce", format="mixed")
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True, errors="coerce", format="mixed")
    return df


def position_level_trades(trades: Iterable[dict[str, Any]] | pd.DataFrame | None) -> pd.DataFrame:
    """Merge partial-TP legs with their final exit into one row per position round trip."""
    df = _to_frame(trades)
    if df.empty:
        return df
    df = df.sort_values("exit_time", kind="stable")
    agg: dict[str, Any] = {
        "net_pnl": "sum",
        "fees": "sum",
        "exit_time": "max",
        "exit_reason": "last",
    }
    if "confidence" in df.columns:
        agg["confidence"] = "first"
    if "entry_price" in df.columns:
        agg["entry_price"] = "first"
    if "notional" in df.columns:
        df["_leg_notional"] = df["notional"]
        agg["_leg_notional"] = "sum"
    grouped = df.groupby(["symbol", "side", "entry_time"], dropna=False, sort=False).agg(agg).reset_index()
    partial = (
        df.assign(_is_partial=df["exit_reason"].eq("PARTIAL_TP_50"))
        .groupby(["symbol", "side", "entry_time"], dropna=False, sort=False)["_is_partial"]
        .any()
        .reset_index(drop=True)
    )
    grouped["had_partial_tp"] = partial.to_numpy()
    if "_leg_notional" in grouped.columns:
        grouped = grouped.rename(columns={"_leg_notional": "notional"})
    grouped["hold_hours"] = (grouped["exit_time"] - grouped["entry_time"]).dt.total_seconds() / 3600.0
    return grouped


def _stats(pos_df: pd.DataFrame) -> dict[str, float | int]:
    n = int(len(pos_df))
    if n == 0:
        return {"positions": 0}
    pnl = pos_df["net_pnl"].to_numpy(dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    gross_win = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    pf = gross_win / gross_loss if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)
    hold = pos_df["hold_hours"].to_numpy(dtype=float) if "hold_hours" in pos_df else np.array([np.nan])
    return {
        "positions": n,
        "win_rate_pct": round(float(len(wins) / n * 100.0), 1),
        "net_pnl": round(float(pnl.sum()), 2),
        "expectancy": round(float(pnl.mean()), 2),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "profit_factor": round(float(min(pf, 99.0)), 2),
        "fees": round(float(pos_df["fees"].sum()), 2),
        "avg_hold_hours": round(float(np.nanmean(hold)), 1) if np.isfinite(hold).any() else 0.0,
    }


def _group_stats(pos_df: pd.DataFrame, key: str) -> dict[str, dict[str, float | int]]:
    if pos_df.empty or key not in pos_df.columns:
        return {}
    out: dict[str, dict[str, float | int]] = {}
    for val, sub in pos_df.groupby(key, observed=True, sort=True):
        out[str(val)] = _stats(sub)
    return out


def summarize_trades(trades: Iterable[dict[str, Any]] | pd.DataFrame | None) -> dict[str, Any]:
    """Return position-level breakdowns by exit reason, symbol, side, entry hour and confidence."""
    legs = _to_frame(trades)
    if legs.empty:
        return {"legs": 0, "overall": {"positions": 0}}
    pos = position_level_trades(legs)
    pos["entry_hour_bucket"] = pos["entry_time"].dt.hour.floordiv(4).mul(4).map(
        lambda h: f"{int(h):02d}-{int(h) + 4:02d}" if pd.notna(h) else "NA"
    )
    result: dict[str, Any] = {
        "legs": int(len(legs)),
        "leg_win_rate_pct": round(float((legs["net_pnl"] > 0).mean() * 100.0), 1),
        "overall": _stats(pos),
        "by_exit_reason": _group_stats(pos, "exit_reason"),
        "by_symbol": _group_stats(pos, "symbol"),
        "by_side": _group_stats(pos, "side"),
        "by_entry_hour_utc": _group_stats(pos, "entry_hour_bucket"),
    }
    if "confidence" in pos.columns and pos["confidence"].notna().any():
        pos["confidence_bucket"] = pd.cut(
            pd.to_numeric(pos["confidence"], errors="coerce"),
            bins=CONFIDENCE_BINS,
            labels=CONFIDENCE_LABELS,
            right=False,
        )
        result["by_confidence"] = _group_stats(pos.dropna(subset=["confidence_bucket"]), "confidence_bucket")
    else:
        result["by_confidence"] = {}
    return result


def summarize_signals(signals_log: Iterable[dict[str, Any]] | None, threshold: float = 0.44) -> dict[str, Any]:
    """Summarize bot decisions: action distribution, block reasons, and near-miss signals."""
    rows = list(signals_log or [])
    if not rows:
        return {"events": 0}
    df = pd.DataFrame(rows)
    actions = df.get("action", pd.Series(dtype=str)).fillna("UNKNOWN").astype(str)
    conf = pd.to_numeric(df.get("confidence", pd.Series(dtype=float)), errors="coerce")
    sig = df.get("signal", pd.Series(dtype=str)).fillna("FLAT").astype(str)
    directional = sig.isin(["LONG", "SHORT"])
    blocked = directional & ~actions.str.startswith("OPEN_") & ~actions.isin(NON_ENTRY_ACTIONS) & ~actions.str.startswith(("CLOSE_", "PARTIAL_TP_"))
    near_miss = (~directional) & conf.between(threshold - 0.02, threshold, inclusive="left")
    return {
        "events": int(len(df)),
        "action_counts": {k: int(v) for k, v in actions.value_counts().items()},
        "directional_signals": int(directional.sum()),
        "opened": int(actions.str.startswith("OPEN_").sum()),
        "blocked_by_reason": {k: int(v) for k, v in actions[blocked].value_counts().items()},
        "near_miss_count": int(near_miss.sum()),
        "avg_confidence": round(float(conf.mean()), 4) if conf.notna().any() else 0.0,
    }


def _fmt_table(title: str, groups: dict[str, dict[str, Any]]) -> list[str]:
    if not groups:
        return []
    lines = [
        f"### {title}",
        "",
        "| Grup | Pozisyon | Win % | Net PnL | Beklenti | PF | Ort. Süre (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, s in groups.items():
        if s.get("positions", 0) == 0:
            continue
        lines.append(
            f"| {key} | {s['positions']} | {s['win_rate_pct']:.1f}% | ${s['net_pnl']:+,.2f} | "
            f"${s['expectancy']:+,.2f} | {s['profit_factor']:.2f} | {s['avg_hold_hours']:.1f} |"
        )
    lines.append("")
    return lines


def format_trade_analytics_markdown(
    live_summary: dict[str, Any],
    signal_summary: dict[str, Any] | None = None,
    title: str = "AlSatBotu İşlem Sonrası Analiz Raporu",
) -> str:
    """Render analytics dictionaries into a Markdown report."""
    lines = [f"# {title}", ""]
    ov = live_summary.get("overall", {})
    if ov.get("positions", 0) == 0:
        lines.append("_Henüz kapanmış işlem yok._")
    else:
        lines.extend(
            [
                f"- **Pozisyon (round-trip):** {ov['positions']} | **Bacak:** {live_summary['legs']} "
                f"(bacak bazlı win rate `{live_summary['leg_win_rate_pct']:.1f}%`)",
                f"- **Pozisyon Win Rate:** `{ov['win_rate_pct']:.1f}%` | **Net PnL:** `${ov['net_pnl']:+,.2f}` | "
                f"**Beklenti/İşlem:** `${ov['expectancy']:+,.2f}` | **PF:** `{ov['profit_factor']:.2f}` | "
                f"**Komisyon:** `${ov['fees']:,.2f}`",
                "",
            ]
        )
        lines += _fmt_table("Çıkış Nedenine Göre", live_summary.get("by_exit_reason", {}))
        lines += _fmt_table("Yöne Göre", live_summary.get("by_side", {}))
        lines += _fmt_table("Güven Aralığına Göre", live_summary.get("by_confidence", {}))
        lines += _fmt_table("Giriş Saatine Göre (UTC)", live_summary.get("by_entry_hour_utc", {}))
        lines += _fmt_table("Sembole Göre", live_summary.get("by_symbol", {}))
    if signal_summary and signal_summary.get("events", 0) > 0:
        lines.extend(
            [
                "## Sinyal / Karar Dağılımı",
                "",
                f"- **Olay:** {signal_summary['events']} | **Yönlü sinyal:** {signal_summary['directional_signals']} | "
                f"**Açılan:** {signal_summary['opened']} | **Eşiğe yakın kaçan (near-miss):** {signal_summary['near_miss_count']}",
                f"- **Engellenme nedenleri:** "
                + (", ".join(f"`{k}`: {v}" for k, v in signal_summary.get("blocked_by_reason", {}).items()) or "—"),
                "",
            ]
        )
    return "\n".join(lines) + "\n"
