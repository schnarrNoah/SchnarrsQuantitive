"""
decay.py — Decay-Wächter (M7), pure Funktionen.

Vergleicht den Live-Test mit dem, was der Backtest per CPCV versprochen hat:

  expected_band        — Perzentil-Pfade der kumulierten OOS-PnL über den
                         Trade-Index (kein Zeitachsen-Alignment nötig).
  decay_status         — rollierende Trade-Sharpe der letzten `window`
                         Live-Trades vs. 5%-Perzentil der CPCV-OOS-Sharpes.
  rolling_window_stats — PnL/Win-Rate/Sharpe der Live-Trades der letzten X
                         Kalendertage (Basis für die paper<->deployed
                         Auto-Promotion in gates.py).

Arbeitet auf der CPCVOrchestrator.run()-Struktur:
  {"results": {key: {"oos_sharpes": ndarray, "pct5_sharpe": float,
                     "combined_oos_tlog": DataFrame mit combo_id/pnl, ...}}}
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from src.core.math.returns import trade_array_stats


def _strategy_entry(cpcv_result: "dict | None") -> "dict | None":
    """Erster (im Regelfall einziger) Strategie-Eintrag aus results."""
    if not cpcv_result:
        return None
    results = cpcv_result.get("results") or {}
    for entry in results.values():
        return entry
    return None


def expected_band(
    *,
    cpcv_result: "dict | None",
    quantiles: tuple = (0.05, 0.5, 0.95),
) -> dict:
    """Erwartungsband der kumulierten PnL über den Trade-Index.

    Jede CPCV-Kombination (combo_id im combined_oos_tlog) liefert einen
    kumulierten PnL-Pfad; das Band sind die Quantile über alle Pfade,
    gekappt auf die gemeinsame Mindestlänge. {} wenn kein CPCV-Artefakt."""
    entry = _strategy_entry(cpcv_result)
    if entry is None:
        return {}
    tlog = entry.get("combined_oos_tlog")
    if tlog is None or tlog.is_empty() or "combo_id" not in tlog.columns \
            or "pnl" not in tlog.columns:
        return {}

    paths = [
        part["pnl"].cast(pl.Float64).cum_sum().to_numpy()
        for _, part in tlog.group_by("combo_id", maintain_order=True)
    ]
    paths = [p for p in paths if len(p) > 0]
    if not paths:
        return {}

    min_length = min(len(p) for p in paths)
    matrix = np.vstack([p[:min_length] for p in paths])

    band = {"trade_index": list(range(1, min_length + 1))}
    for q in quantiles:
        band[f"q{int(round(q * 100)):02d}"] = \
            np.quantile(matrix, q, axis=0).tolist()
    return band


def decay_status(
    *,
    live_trades: pl.DataFrame,
    cpcv_result: "dict | None",
    window: int = 20,
) -> dict:
    """Ampel-Status des Live-Tests.

      ok      — rollierende Trade-Sharpe ≥ 5%-Perzentil der CPCV-OOS-Sharpes
      fail    — darunter (Strategie liefert schlechter als das plausible Band)
      warn    — noch < window Live-Trades (Aussagekraft begrenzt)
      unknown — kein CPCV-Artefakt oder keine Live-Trades
    """
    result = {"status": "unknown", "live_sharpe": None, "threshold": None,
              "n_trades": 0, "window": window}

    entry = _strategy_entry(cpcv_result)
    has_trades = live_trades is not None and not live_trades.is_empty() \
                 and "pnl" in live_trades.columns
    if entry is None or not has_trades:
        return result

    threshold = entry.get("pct5_sharpe")
    if threshold is None or not np.isfinite(threshold):
        sharpes = np.asarray(entry.get("oos_sharpes", []), dtype=float)
        sharpes = sharpes[np.isfinite(sharpes)]
        if len(sharpes) == 0:
            return result
        threshold = float(np.percentile(sharpes, 5))
    result["threshold"] = float(threshold)

    ordered = live_trades.sort("exit_t") if "exit_t" in live_trades.columns \
              else live_trades
    pnl = ordered["pnl"].cast(pl.Float64).to_numpy()
    result["n_trades"] = int(len(pnl))

    if len(pnl) < window:
        result["status"] = "warn"
        return result

    recent = pnl[-window:]
    std = float(np.std(recent, ddof=1))
    live_sharpe = float(np.mean(recent) / std) if std > 0 \
                  else (np.inf if float(np.mean(recent)) > 0 else -np.inf)
    result["live_sharpe"] = live_sharpe if np.isfinite(live_sharpe) else None
    result["status"] = "ok" if live_sharpe >= threshold else "fail"
    if result["live_sharpe"] is None:
        result["live_sharpe"] = float(np.mean(recent))
    return result


def rolling_window_stats(
    *,
    live_trades: pl.DataFrame,
    window_days: int,
    now: "datetime | None" = None,
) -> dict:
    """PnL/Win-Rate/Sharpe der Live-Trades der letzten `window_days`
    Kalendertage (Cutoff auf `exit_t`, ein aware oder naives Polars-Datetime
    — je nach Herkunft der Trades). Basis für die paper<->deployed
    Auto-Promotion in gates.py. Leer/zu wenig Daten → n_trades=0, pnl=0.0,
    win_rate=0.0, sharpe=0.0."""
    result = {"n_trades": 0, "pnl": 0.0, "win_rate": 0.0, "sharpe": 0.0,
              "window_days": window_days}

    has_trades = live_trades is not None and not live_trades.is_empty() \
                 and "pnl" in live_trades.columns and "exit_t" in live_trades.columns
    if not has_trades:
        return result

    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=window_days)
    exit_dtype = live_trades.schema["exit_t"]
    if getattr(exit_dtype, "time_zone", None) is None:
        cutoff = cutoff.replace(tzinfo=None)

    recent = live_trades.filter(pl.col("exit_t") >= pl.lit(cutoff))
    if recent.is_empty():
        return result

    pnl = recent["pnl"].cast(pl.Float64).to_numpy()
    result["n_trades"] = int(len(pnl))
    result["pnl"] = float(np.sum(pnl))
    result["win_rate"] = float(np.mean(pnl > 0) * 100.0)
    result["sharpe"] = trade_array_stats(pnl)["sharpe"]
    return result
