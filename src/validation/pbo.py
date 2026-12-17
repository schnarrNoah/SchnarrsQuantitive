"""
Probability of Backtest Overfitting (PBO) — src/validation/pbo.py

Basiert auf: Bailey & López de Prado (2014) — "The Deflated Sharpe Ratio".
Methode:     CSCV (Combinatorial Symmetric Cross-Validation).

Algorithmus:
  1. WFO-Splits als Sub-Perioden nehmen (N Splits).
  2. Alle C(N, N/2) Kombinationen als IS/OOS-Paare erzeugen.
  3. Je Kombination: IS-Gruppe → bester Split (höchster IS-Sharpe).
     OOS-Rang dieses Splits unter den OOS-Sharpes der OOS-Gruppe bestimmen.
     ω = OOS-Rang / |OOS-Gruppe|   (0 = schlechtester, 1 = bester)
  4. PBO = Anteil der Kombinationen mit ω < 0.5 (IS-Gewinner schlechter als Median OOS).

Interpretation:
  PBO < 10 %    → sehr geringes Overfitting-Risiko
  PBO 10–25 %   → geringes Risiko
  PBO 25–50 %   → moderates Risiko
  PBO > 50 %    → hohes Overfitting-Risiko — Ergebnisse kritisch hinterfragen

Einschränkungen:
  - Verwendet IS/OOS-Sharpe des besten WFO-Trials (nicht alle Trials).
  - Für trial-level CSCV mit allen Optuna-Trials: run_full() (teurer).
  - Benötigt N ≥ 4 Splits für sinnvolle C(N, N/2)-Statistik.
"""
from __future__ import annotations


from itertools import combinations

import numpy as np


def compute_pbo(split_stats: list[dict], strategy_key: str) -> dict:
    """
    Berechnet PBO aus WFO-Split-Statistiken.

    Schnell: verwendet nur die pro-Split IS/OOS-Sharpes aus split_stats.
    Keine Strategy-Neu-Runs nötig.

    Args:
        split_stats:   Direkt aus WalkForwardOrchestrator.run()["splits"].
        strategy_key:  Name der Strategie (z.B. "smc_htf_fvg").

    Returns:
        {
          "pbo":            float,       # Overfitting-Wahrscheinlichkeit [0, 1]
          "omega":          np.ndarray,  # ω-Werte aller Kombinationen
          "n_combinations": int,
          "n_splits":       int,
          "interpretation": str,
        }
        Gibt {"pbo": nan, ...} zurück wenn zu wenige Splits.
    """
    N = len(split_stats)
    if N < 4:
        return {
            "pbo":            float("nan"),
            "omega":          np.array([]),
            "n_combinations": 0,
            "n_splits":       N,
            "interpretation": "Zu wenige Splits (min. 4 erforderlich)",
        }

    is_sharpes  = np.array([
        s["is_metrics"].get(strategy_key, {}).get("sharpe", 0.0)
        for s in split_stats
    ])
    oos_sharpes = np.array([
        s["oos_metrics"].get(strategy_key, {}).get("sharpe", 0.0)
        for s in split_stats
    ])

    half    = N // 2
    all_idx = list(range(N))
    combos  = list(combinations(all_idx, half))

    omega_list: list[float] = []
    for is_idx in combos:
        oos_idx = [i for i in all_idx if i not in is_idx]

        # IS-Gewinner: Split mit höchstem IS-Sharpe in IS-Gruppe
        is_winner = max(is_idx, key=lambda i: is_sharpes[i])

        # OOS-Rang des IS-Gewinners in der OOS-Gruppe
        # ω = Anteil OOS-Splits die schlechter oder gleich sind
        oos_vals     = oos_sharpes[oos_idx]
        winner_oos   = oos_sharpes[is_winner]
        omega        = float(np.mean(oos_vals <= winner_oos))
        omega_list.append(omega)

    omega_arr = np.array(omega_list)
    pbo       = float(np.mean(omega_arr < 0.5))

    return {
        "pbo":            pbo,
        "omega":          omega_arr,
        "n_combinations": len(combos),
        "n_splits":       N,
        "interpretation": _interpret_pbo(pbo),
    }


def _interpret_pbo(pbo: float) -> str:
    if not np.isfinite(pbo):
        return "Nicht berechenbar"
    if pbo < 0.10:
        return "Sehr geringes Overfitting-Risiko"
    if pbo < 0.25:
        return "Geringes Overfitting-Risiko"
    if pbo < 0.50:
        return "Moderates Overfitting-Risiko"
    if pbo < 0.75:
        return "Erhöhtes Overfitting-Risiko"
    return "Hohes Overfitting-Risiko — Ergebnisse kritisch hinterfragen"


def compute_pbo_all_strategies(split_stats: list[dict]) -> dict[str, dict]:
    """
    Berechnet PBO für alle Strategien in split_stats.

    Returns:
        {strategy_key: pbo_result_dict}
    """
    if not split_stats:
        return {}

    keys = set()
    for s in split_stats:
        keys.update(s.get("is_metrics", {}).keys())

    return {key: compute_pbo(split_stats, key) for key in sorted(keys)}
