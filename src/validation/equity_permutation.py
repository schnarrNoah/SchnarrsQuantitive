"""
Equity Permutation Test — src/validation/equity_permutation.py

Testet ob die FORM der Equity-Kurve statistisch signifikant ist.

Unterschied zum Trade-Permutation-MC:
  MC (Permutation): mischt Trade-PnL-Reihenfolge → testet ob Trade-Sequenz zufällig ist
  Equity Perm:      vergleicht Kurven-Form vs. N Gaussian Random Walks mit gleichem µ/σ →
                    testet ob Drawdown-Timing, Recovery-Speed, Calmar signifikant besser sind

Metriken die verglichen werden:
  - Calmar Ratio    (Ertrag / Max-Drawdown)
  - Max Drawdown %  (kleiner = besser)
  - Gain-to-Pain    (Summe Gewinne / |Summe Verluste|)

p-Wert je Metrik: Anteil Random-Walks mit BESSERER Metrik als die reale Kurve.
Aggregierter p-Wert: max() der drei — konservativ.

Verwendung:
    test   = EquityPermutationTest(daily_pnl, initial_balance=10_000)
    result = test.run()
    # result["p_combined"]  → 0.03  (signifikant auf 5%-Niveau)
    # result["verdict"]     → "PASS"
"""
from __future__ import annotations


import numpy as np


_MIN_DAYS = 20


class EquityPermutationTest:
    """
    Vergleicht Equity-Kurven-Metriken der realen Strategie gegen N Gaussian Random Walks.

    Args:
        daily_pnl:       Array täglicher PnL-Werte (absolute Beträge, nicht Renditen).
        initial_balance: Startkapital (für Equity-Kurven-Berechnung).
        n_simulations:   Anzahl generierter Random Walks (Default 5000).
    """

    def __init__(
        self,
        daily_pnl: np.ndarray,
        initial_balance: float = 10_000.0,
        n_simulations: int = 5_000,
    ):
        self.daily_pnl       = np.asarray(daily_pnl, dtype=np.float64)
        self.initial_balance = initial_balance
        self.n_simulations   = n_simulations

    # ── Metriken ──────────────────────────────────────────────────────────────

    @staticmethod
    def _max_drawdown(equity: np.ndarray) -> float:
        """Max Drawdown in % (0–100). Kleiner = besser."""
        peak = np.maximum.accumulate(equity)
        denom = np.where(peak == 0, 1.0, peak)
        dd = (peak - equity) / denom
        return float(np.max(dd)) * 100.0

    @staticmethod
    def _calmar(equity: np.ndarray, initial_balance: float) -> float:
        """Calmar = total_return / max_drawdown. Größer = besser."""
        total_ret = (equity[-1] - initial_balance) / initial_balance * 100.0
        peak  = np.maximum.accumulate(equity)
        denom = np.where(peak == 0, 1.0, peak)
        max_dd = float(np.max((peak - equity) / denom)) * 100.0
        if max_dd <= 0:
            return float("inf") if total_ret > 0 else 0.0
        return total_ret / max_dd

    @staticmethod
    def _gain_to_pain(pnl: np.ndarray) -> float:
        """Gain-to-Pain = sum(positive) / |sum(negative)|. Größer = besser."""
        gains  = float(np.sum(pnl[pnl > 0]))
        losses = float(abs(np.sum(pnl[pnl < 0])))
        if losses == 0:
            return float("inf") if gains > 0 else 0.0
        return gains / losses

    # ── Haupt-Methode ─────────────────────────────────────────────────────────

    def run(self) -> dict:
        """
        Führt den Equity Permutation Test durch.

        Returns:
            Dict mit p-Werten, Verdikt, Equity-Bändern (für Dashboard-Chart).
            Gibt {"verdict": "NA"} zurück wenn zu wenige Datenpunkte.
        """
        pnl = self.daily_pnl
        n   = len(pnl)

        if n < _MIN_DAYS:
            return {"verdict": "NA", "n_days": n}

        # Reale Equity-Kurve
        real_equity = self.initial_balance + np.cumsum(pnl)

        # Reale Metriken
        real_calmar = self._calmar(real_equity, self.initial_balance)
        real_maxdd  = self._max_drawdown(real_equity)
        real_gtp    = self._gain_to_pain(pnl)

        # Random Walks: N × T Matrix aus N(µ, σ)
        mu  = float(np.mean(pnl))
        sig = float(np.std(pnl, ddof=1)) if n > 1 else 1.0

        rng    = np.random.default_rng(seed=42)
        random_pnl    = rng.normal(loc=mu, scale=sig, size=(self.n_simulations, n))
        random_equity = self.initial_balance + np.cumsum(random_pnl, axis=1)

        # Metriken für alle Random Walks (vektorisiert)
        peaks    = np.maximum.accumulate(random_equity, axis=1)
        denom    = np.where(peaks == 0, 1.0, peaks)
        dd_mat   = (peaks - random_equity) / denom
        sim_maxdd = np.max(dd_mat, axis=1) * 100.0

        total_ret  = (random_equity[:, -1] - self.initial_balance) / self.initial_balance * 100.0
        sim_calmar = np.where(sim_maxdd > 0, total_ret / sim_maxdd, 0.0)

        sim_gains  = np.sum(np.maximum(random_pnl, 0), axis=1)
        sim_losses = np.abs(np.sum(np.minimum(random_pnl, 0), axis=1))
        sim_gtp    = np.where(sim_losses > 0, sim_gains / sim_losses, 0.0)

        # p-Werte: Anteil Simulationen mit BESSERER Metrik
        p_calmar = float(np.mean(sim_calmar > real_calmar))
        p_maxdd  = float(np.mean(sim_maxdd  < real_maxdd))   # kleiner MaxDD = besser
        p_gtp    = float(np.mean(sim_gtp    > real_gtp))

        p_combined = max(p_calmar, p_maxdd, p_gtp)  # konservativ

        # Verdikt
        if p_combined < 0.05:
            verdict = "PASS"
        elif p_combined < 0.10:
            verdict = "WARN"
        else:
            verdict = "FAIL"

        # Percentile-Bänder der Random-Walk-Equity (für Dashboard-Chart)
        p05 = np.percentile(random_equity, 5,  axis=0)
        p25 = np.percentile(random_equity, 25, axis=0)
        p75 = np.percentile(random_equity, 75, axis=0)
        p95 = np.percentile(random_equity, 95, axis=0)

        return {
            "p_calmar":      p_calmar,
            "p_maxdd":       p_maxdd,
            "p_gtp":         p_gtp,
            "p_combined":    p_combined,
            "verdict":       verdict,
            "real_equity":   real_equity,
            "real_calmar":   real_calmar,
            "real_maxdd":    real_maxdd,
            "real_gtp":      real_gtp,
            "p05":           p05,
            "p25":           p25,
            "p75":           p75,
            "p95":           p95,
            "n_days":        n,
            "n_simulations": self.n_simulations,
        }
