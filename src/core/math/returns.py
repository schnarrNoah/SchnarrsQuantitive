"""
returns.py — Reine Python/NumPy Rendite-Kennzahlen.

Zwei kanonische Funktionen für alle nicht-JIT-Pfade im System:

  equity_quick_stats(arr)     — Sharpe/Sortino/MaxDD aus einer Equity-Kurve
                                 (filtert Null-Return-Perioden heraus)
                                 Genutzt von: formatter.py, quick_backtest.py

  trade_array_stats(pnl_arr)  — Sharpe/Sortino/MaxDD/Calmar aus Per-Trade-PnL
                                 (kumulativer Trade-Drawdown als Proxy)
                                 Genutzt von: regime_optimizer.py, research-Tools
"""
from __future__ import annotations

import numpy as np

from src.core.math.constants import SQRT252


def equity_quick_stats(arr: np.ndarray) -> dict:
    """
    Kennzahlen aus einer Equity-Kurve (kumulativer PnL-Array).

    Filtert Null-Return-Perioden heraus (sinnvoll für Intraday-Strategien
    mit langen Flat-Phasen, bei denen der naive Sharpe sonst zu klein wäre).

    Returns:
        {"sharpe": float, "sortino": float, "max_dd": float}
        Alle Werte 0.0 wenn unzureichend Daten.
    """
    if len(arr) < 2:
        return {"sharpe": 0.0, "sortino": 0.0, "max_dd": 0.0}

    returns = np.diff(arr) / np.where(arr[:-1] == 0.0, 1.0, arr[:-1])
    active  = returns[np.isfinite(returns) & (returns != 0.0)]

    if len(active) < 2:
        peak   = np.maximum.accumulate(arr)
        max_dd = float(np.max((peak - arr) / np.where(peak == 0.0, 1.0, peak))) * 100.0
        return {"sharpe": 0.0, "sortino": 0.0, "max_dd": max_dd}

    mean_r = float(np.mean(active))
    std_r  = float(np.std(active, ddof=1))
    sharpe = (mean_r / std_r * SQRT252) if std_r > 0.0 else 0.0

    neg     = active[active < 0.0]
    std_dn  = float(np.std(neg, ddof=1)) if len(neg) > 1 else std_r
    sortino = (mean_r / std_dn * SQRT252) if std_dn > 0.0 else 0.0

    peak   = np.maximum.accumulate(arr)
    max_dd = float(np.max((peak - arr) / np.where(peak == 0.0, 1.0, peak))) * 100.0

    return {"sharpe": sharpe, "sortino": sortino, "max_dd": max_dd}


def trade_array_stats(pnl_arr: np.ndarray) -> dict:
    """
    Kennzahlen aus einem Per-Trade-PnL-Array.

    Nützlich wenn keine vollständige Equity-Kurve vorliegt (z.B. regime-
    gefilterter Trade-Log). Drawdown auf kumulativer Trade-PnL-Kurve.

    Returns:
        {"sharpe": float, "sortino": float, "max_dd": float, "calmar": float}
    """
    n = len(pnl_arr)
    if n == 0:
        return {"sharpe": 0.0, "sortino": 0.0, "max_dd": 100.0, "calmar": 0.0}

    avg = float(np.mean(pnl_arr))
    std = float(np.std(pnl_arr, ddof=1)) if n > 1 else 0.0

    sharpe = (avg / std * SQRT252) if std > 0.0 else 0.0

    neg     = pnl_arr[pnl_arr < avg]
    dstd    = float(np.std(neg, ddof=1)) if len(neg) > 1 else std
    sortino = (avg / dstd * SQRT252) if dstd > 0.0 else sharpe

    cum    = np.cumsum(pnl_arr)
    peak   = np.maximum.accumulate(cum)
    dd     = (peak - cum) / np.where(peak == 0.0, 1.0, peak)
    max_dd = float(np.max(dd)) * 100.0 if len(dd) > 0 else 0.0

    calmar = (avg * 252.0) / max_dd if max_dd > 0.0 else float("inf")

    return {"sharpe": sharpe, "sortino": sortino, "max_dd": max_dd, "calmar": calmar}
