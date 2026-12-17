"""
Monte Carlo Validator — src/validation/montecarlo.py

Vier Modi:
  permutation      — Permutation ohne Zurücklegen.
                     Beantwortet: "Ist die Reihenfolge der Trades zufällig?"
  resample         — Bootstrap mit Zurücklegen (breitere, realistischere Bänder).
                     Beantwortet: "Wie stark schwankt Performance bei realistischen Stichproben?"
  block_bootstrap  — Politis & Romano Block-Bootstrap.
                     Erhält serielle Abhängigkeiten (Momentum, Mean-Reversion).
                     Ehrlichere Bänder als resample — breitere, realistischere CIs.
  cost_stress      — Equity-Kurven bei skalierten Kosten (1×, 1.5×, 2×, 3×).
                     Beantwortet: "Überlebt die Strategie höhere Gebühren/Slippage?"
"""
from __future__ import annotations


import numpy as np
import polars as pl

from src.core.log import get_logger
_log = get_logger("pipeline.montecarlo")


class MonteCarloValidator:
    def __init__(
        self,
        trade_log: pl.DataFrame,
        initial_balance: float,
        n_simulations: int = 1000,
        mode: str = "permutation",
        cost_multipliers: list | None = None,
        block_length: int | None = None,
    ):
        self.trade_log        = trade_log
        self.initial_balance  = initial_balance
        self.n_simulations    = n_simulations
        self.mode             = mode
        self.cost_multipliers = cost_multipliers or [1.0, 1.5, 2.0, 3.0]
        # Blocklänge für block_bootstrap: None = auto (Politis & Romano: T^(1/3))
        self.block_length     = block_length

    # ── Öffentliche Schnittstelle ──────────────────────────────────────────────

    def run(self) -> dict:
        if self.trade_log.height < 5:
            _log.info("[MC] Übersprungen — weniger als 5 Trades (%s-Modus).", self.mode)
            return {}
        _log.info("[MC] Starte %s mit %d Sims, %d Trades.", self.mode, self.n_simulations, self.trade_log.height)
        try:
            if self.mode == "permutation":
                return self._run_simulation(replace=False)
            if self.mode == "resample":
                return self._run_simulation(replace=True)
            if self.mode == "block_bootstrap":
                return self._run_block_bootstrap()
            if self.mode == "cost_stress":
                return self._run_cost_stress()
            raise ValueError(f"Unbekannter MC-Modus: {self.mode!r}")
        except Exception as e:
            _log.error("[MC] Fehlgeschlagen (%s-Modus): %s", self.mode, e, exc_info=True)
            raise

    # ── Shared Output-Berechnung ───────────────────────────────────────────────

    @staticmethod
    def _finalise_sim(
        sim_matrix: np.ndarray,
        real_equity: np.ndarray,
        initial_balance: float,
        n_simulations: int,
    ) -> dict:
        """
        Berechnet Percentile-Bänder, Density-Heatmap und Risk-Metriken
        aus der fertigen Simulations-Matrix (n_sims × n_trades).
        Gemeinsame Logik für permutation, resample und block_bootstrap.
        """
        n_trades = sim_matrix.shape[1]

        p05 = np.percentile(sim_matrix, 5,  axis=0)
        p25 = np.percentile(sim_matrix, 25, axis=0)
        p75 = np.percentile(sim_matrix, 75, axis=0)
        p95 = np.percentile(sim_matrix, 95, axis=0)

        ruin_probability = float(np.mean(np.any(sim_matrix <= 0.0, axis=1)))

        sim_end_equities = sim_matrix[:, -1]
        real_end_equity  = float(real_equity[-1])
        percentile_rank  = float(np.mean(sim_end_equities <= real_end_equity) * 100)

        best_idx    = int(np.argmax(sim_end_equities))
        worst_idx   = int(np.argmin(sim_end_equities))
        best_trail  = sim_matrix[best_idx]
        worst_trail = sim_matrix[worst_idx]

        y_min  = float(min(sim_matrix.min(), real_equity.min())) * 0.95
        y_max  = float(max(sim_matrix.max(), real_equity.max())) * 1.05
        n_bins = 60
        bins   = np.linspace(y_min, y_max, n_bins + 1)

        # Vektorisierte Density: np.digitize + flat-index accumulation
        bin_idx  = np.clip(np.digitize(sim_matrix, bins) - 1, 0, n_bins - 1)
        density  = np.zeros((n_bins, n_trades), dtype=np.float64)
        flat_idx = (bin_idx * n_trades + np.arange(n_trades)[None, :]).ravel()
        np.add.at(density.ravel(), flat_idx, 1.0)
        density[density == 0] = np.nan

        return {
            "real_equity":      real_equity,
            "p05": p05, "p25": p25, "p75": p75, "p95": p95,
            "best_trail":       best_trail,
            "worst_trail":      worst_trail,
            "density":          density,
            "density_bins":     (bins[:-1] + bins[1:]) / 2,
            "ruin_probability": ruin_probability,
            "percentile_rank":  percentile_rank,
            "n_trades":         n_trades,
            "n_simulations":    n_simulations,
        }

    # ── Simulation (Permutation + Resample) ───────────────────────────────────

    def _run_simulation(self, replace: bool) -> dict:
        pnl_arr  = self.trade_log["pnl"].to_numpy().astype(np.float64)
        n_trades = len(pnl_arr)
        n_sims   = self.n_simulations

        real_equity = self.initial_balance + np.cumsum(pnl_arr)

        rng = np.random.default_rng(seed=42)

        # Vektorisiert: kein Python-Loop über Simulationen
        if replace:
            samples = rng.choice(pnl_arr, size=(n_sims, n_trades), replace=True)
        else:
            # rng.permuted permutiert jede Zeile unabhängig — vektorisiert
            samples = rng.permuted(np.tile(pnl_arr, (n_sims, 1)), axis=1)

        sim_matrix = self.initial_balance + np.cumsum(samples, axis=1)

        return self._finalise_sim(sim_matrix, real_equity, self.initial_balance, n_sims)

    # ── Block-Bootstrap (Politis & Romano 1994) ────────────────────────────────

    def _run_block_bootstrap(self) -> dict:
        """
        Block-Bootstrap erhält serielle Abhängigkeiten der Trade-PnL-Sequenz.

        Optimale Blocklänge nach Politis & Romano: b = T^(1/3).
        Jede Simulation: ceil(T/b) Blöcke zufällig sampeln → zusammensetzen → auf T kürzen.
        Vollständig vektorisiert (keine Python-Loops über Simulationen).
        """
        pnl_arr  = self.trade_log["pnl"].to_numpy().astype(np.float64)
        n_trades = len(pnl_arr)
        n_sims   = self.n_simulations

        real_equity = self.initial_balance + np.cumsum(pnl_arr)

        b = self.block_length or max(2, int(round(n_trades ** (1.0 / 3.0))))
        max_start = n_trades - b

        # Fallback: zu wenige Trades für sinnvolle Blöcke → resample
        if max_start < 1:
            return self._run_simulation(replace=True)

        n_blocks = int(np.ceil(n_trades / b))

        rng = np.random.default_rng(seed=42)

        # (n_sims, n_blocks) Startindizes — vollständig vektorisiert
        starts = rng.integers(0, max_start + 1, size=(n_sims, n_blocks))

        # (n_sims, n_blocks, b) → (n_sims, n_blocks * b) → trim auf n_trades
        offsets = np.arange(b, dtype=np.intp)
        idx     = (starts[:, :, None] + offsets[None, None, :]).reshape(n_sims, -1)
        idx     = idx[:, :n_trades]

        samples    = pnl_arr[idx]  # (n_sims, n_trades)
        sim_matrix = self.initial_balance + np.cumsum(samples, axis=1)

        return self._finalise_sim(sim_matrix, real_equity, self.initial_balance, n_sims)

    # ── Cost Stress ───────────────────────────────────────────────────────────

    def _run_cost_stress(self) -> dict:
        """
        Equity-Kurven bei skalierten Kosten.
        adj_pnl[i] = pnl[i] - (mult - 1) × cost_notional[i]
        """
        if "cost_notional" not in self.trade_log.columns:
            return {}

        pnl_arr  = self.trade_log["pnl"].to_numpy().astype(np.float64)
        cost_arr = self.trade_log["cost_notional"].to_numpy().astype(np.float64)
        n_trades = len(pnl_arr)

        results = {}
        for mult in self.cost_multipliers:
            adj_pnl = pnl_arr - (mult - 1.0) * cost_arr
            equity  = self.initial_balance + np.cumsum(adj_pnl)
            net     = float(equity[-1]) - self.initial_balance
            roi     = net / self.initial_balance * 100 if self.initial_balance != 0 else 0.0
            peak    = np.maximum.accumulate(equity)
            max_dd  = float(np.max((peak - equity) / np.where(peak == 0, 1, peak))) * 100
            results[mult] = {
                "equity": equity,
                "net":    net,
                "roi":    roi,
                "max_dd": max_dd,
            }

        return {
            "multipliers": self.cost_multipliers,
            "results":     results,
            "n_trades":    n_trades,
        }


# ── Regime-konditionierter MC ──────────────────────────────────────────────────

def run_regime_mc(
    trade_log: pl.DataFrame,
    ohlcv: pl.DataFrame,
    initial_balance: float,
    n_simulations: int = 1000,
    min_trades: int = 15,
) -> dict[str, dict | None]:
    """
    Führt Monte Carlo separat pro Volatilitätsregime durch.

    Beantwortet: "Ist mein Edge in Low-Vol-Märkten robust? Oder nur in High-Vol?"

    Regime-Klassifikation via Rolling-Realized-Volatility (RegimeValidator).
    Regime mit weniger als `min_trades` Trades werden übersprungen (None).

    Args:
        trade_log:       Trade-Log mit "entry_time" und "pnl" Spalten.
        ohlcv:           OHLCV-Daten für Regime-Klassifikation.
        initial_balance: Startkapital für MC-Simulation.
        n_simulations:   Anzahl Simulationen je Regime (Default 1000).
        min_trades:      Minimale Trades je Regime (weniger → None, kein MC).

    Returns:
        Dict mit Schlüsseln "low_vol", "mid_vol", "high_vol".
        Wert: Standard-MC-Result dict (gleiche Struktur wie MonteCarloValidator.run())
              oder None wenn zu wenige Trades.
    """
    from src.validation.regime_validator import RegimeValidator

    if trade_log is None or trade_log.height < min_trades:
        return {"low_vol": None, "mid_vol": None, "high_vol": None}

    rv       = RegimeValidator(ohlcv)
    enriched = rv.enrich_trades(trade_log)

    result: dict[str, dict | None] = {}
    for regime in ("low_vol", "mid_vol", "high_vol"):
        subset = enriched.filter(pl.col("regime") == regime)
        if subset.height < min_trades:
            result[regime] = None
            _log.debug(f"regime_mc: {regime} übersprungen ({subset.height} Trades < {min_trades})")
            continue
        mc = MonteCarloValidator(
            subset,
            initial_balance,
            n_simulations=n_simulations,
            mode="permutation",
        )
        result[regime] = mc.run()
        _log.debug(f"regime_mc: {regime} → {subset.height} Trades, Ruin={result[regime]['ruin_probability']:.2%}")

    return result
