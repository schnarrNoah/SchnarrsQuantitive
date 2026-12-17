"""
Regime-Conditional Optimizer.

Optimiert Strategie-Parameter NUR für ein Volatilitäts-Regime.

Die Strategie läuft auf dem vollen Datensatz — Indikatoren, Look-Ahead-Schutz
und Session-Filter bleiben korrekt. Die Ziel-Metriken werden ausschließlich
aus Trades berechnet, die im Ziel-Regime stattfanden.

    opt = RegimeConditionalOptimizer(
        strat, shared_data, filter_settings,
        regime_filter = "high_vol",   # "low_vol" | "mid_vol" | "high_vol"
        objective     = "sharpe",
        n_trials      = 50,
    )
    best_params, best_val, front, study, dsr = opt.optimize()

Gibt dieselbe Tuple-Signatur zurück wie OptunaOptimizer.

Regime-Klassifikation: rolling realized vol (20 Tage) → Perzentile 33/67.
Für equity-basierte Objectives (sharpe, calmar) wird ein Trade-basierter
Proxy verwendet: Sharpe = mean(trade_pnl) / std(trade_pnl) * sqrt(252).
"""

from __future__ import annotations

import warnings
import numpy as np
import polars as pl
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

from src.core.log import get_logger
from src.core.math.returns import trade_array_stats as _trade_metrics
from src.analytics.metrics import compute_metrics
from src.view.metrics import compute_trade_metrics
from src.validation.optimizer import (
    _TRADE_OBJECTIVES,
    _deflated_sharpe_ratio,
    _pareto_utility,
)

_log = get_logger("pipeline.regime_optimizer")

_VALID_REGIMES = frozenset({"low_vol", "mid_vol", "high_vol"})


# ── Regime-Array bauen ────────────────────────────────────────────────────────

def _build_regime_array(
    shared_data: pl.DataFrame,
    vol_window: int = 20,
    price_col: str = "c",
) -> np.ndarray:
    """
    Gibt ein string-Array der Länge len(shared_data) zurück.
    Element i → "low_vol" / "mid_vol" / "high_vol" / "unknown".

    Identische Klassifikation wie RegimeValidator (Rolling-Realized-Vol,
    33/67-Perzentil-Split). Wird einmalig im __init__ berechnet.
    """
    daily = (
        shared_data
        .with_columns(pl.col("t").dt.date().alias("_date"))
        .group_by("_date")
        .agg(pl.col(price_col).last().alias("_c"))
        .sort("_date")
        .with_columns(pl.col("_c").pct_change().alias("_ret"))
        .with_columns(
            pl.col("_ret")
            .rolling_std(window_size=vol_window, min_samples=2)
            .alias("_rvol")
        )
        .drop_nulls("_rvol")
    )

    if daily.is_empty():
        return np.full(len(shared_data), "unknown", dtype=object)

    p33 = float(daily["_rvol"].quantile(0.33))
    p67 = float(daily["_rvol"].quantile(0.67))

    daily = daily.with_columns(
        pl.when(pl.col("_rvol") <= p33).then(pl.lit("low_vol"))
        .when(pl.col("_rvol") >= p67).then(pl.lit("high_vol"))
        .otherwise(pl.lit("mid_vol"))
        .alias("regime")
    ).select("_date", "regime")

    enriched = (
        shared_data
        .with_row_index("_idx")
        .with_columns(pl.col("t").dt.date().alias("_date"))
        .join(daily, on="_date", how="left")
        .with_columns(pl.col("regime").fill_null("unknown"))
        .sort("_idx")
    )
    return enriched["regime"].to_numpy()


# ── Optimizer ─────────────────────────────────────────────────────────────────

class RegimeConditionalOptimizer:
    """
    Wrapper um OptunaOptimizer der Ziel-Metriken nur auf Trades eines
    bestimmten Volatilitäts-Regimes berechnet.

    Args:
        strategy_instance: Initialisierte Strategie-Instanz mit PARAMS.
        shared_data:       OHLCV-DataFrame (voller IS-Zeitraum).
        filter_settings:   Filter-Dict (Session-Filter etc.).
        regime_filter:     Ziel-Regime: "low_vol" | "mid_vol" | "high_vol".
        vol_window:        Fenstergröße Rolling-Vol für Regime-Klassifikation (Tage).
        n_trials:          Anzahl Optuna-Trials.
        objective:         "sharpe" | "sortino" | "calmar" |
                           "expectancy" | "payoff_ratio" | "profit_factor" | "pareto"
        pareto_select:     Pareto-Auswahlmodus ("best_calmar" | "best_sharpe" | "min_dd")
        dd_constraint:     Hard DD-Limit (% — volle Equity-Kurve als Referenz).
        dd_penalty:        Soft DD-Penalty (0 = aus).
        min_regime_trades: Mindest-Trades im Ziel-Regime pro Trial (default 5).
    """

    def __init__(
        self,
        strategy_instance,
        shared_data: pl.DataFrame,
        filter_settings: dict,
        regime_filter: str = "high_vol",
        vol_window: int = 20,
        n_trials: int = 50,
        objective: str = "sharpe",
        pareto_select: str = "best_calmar",
        dd_constraint: float | None = None,
        dd_penalty: float = 0.0,
        min_regime_trades: int = 5,
    ):
        if regime_filter not in _VALID_REGIMES:
            raise ValueError(
                f"regime_filter muss einer von {sorted(_VALID_REGIMES)} sein, "
                f"nicht {regime_filter!r}."
            )

        self.strat             = strategy_instance
        self.shared_data       = shared_data
        self.filter            = filter_settings
        self.regime_filter     = regime_filter
        self.n_trials          = n_trials
        self.objective         = objective
        self.pareto_select     = pareto_select
        self.dd_constraint     = dd_constraint
        self.dd_penalty        = dd_penalty
        self.min_regime_trades = min_regime_trades

        # Regime-Array einmalig vorberechnen
        self._regime_by_bar: np.ndarray = _build_regime_array(
            shared_data, vol_window
        )
        self.n_is_days = int(shared_data["t"].dt.date().n_unique())

    # ── Hilfsmethoden ─────────────────────────────────────────────────────────

    def _regime_pnl(self, trade_log: pl.DataFrame) -> np.ndarray | None:
        """
        Gibt PnL-Array der Trades im Ziel-Regime zurück.
        None wenn weniger als min_regime_trades Trades im Regime.
        """
        if trade_log.is_empty():
            return None
        entry_idxs = trade_log["entry_idx"].to_numpy().astype(int)
        entry_idxs = np.clip(entry_idxs, 0, len(self._regime_by_bar) - 1)
        mask = self._regime_by_bar[entry_idxs] == self.regime_filter
        if mask.sum() < self.min_regime_trades:
            return None
        return trade_log["pnl"].to_numpy()[mask].astype(np.float64)

    def _regime_tlog(self, trade_log: pl.DataFrame) -> pl.DataFrame | None:
        """Gibt gefilterten Trade-Log als DataFrame zurück."""
        if trade_log.is_empty():
            return None
        entry_idxs = trade_log["entry_idx"].to_numpy().astype(int)
        entry_idxs = np.clip(entry_idxs, 0, len(self._regime_by_bar) - 1)
        mask = self._regime_by_bar[entry_idxs] == self.regime_filter
        if mask.sum() < self.min_regime_trades:
            return None
        return trade_log.filter(pl.Series(mask))

    def _full_max_dd(self, result) -> float:
        """Max DD der vollen Equity-Kurve für dd_constraint."""
        m = compute_metrics(result.equity_df, self.strat.pnl_col)
        return float(m.get("max_dd", 100.0)) if m else 100.0

    # ── Single-Objective ──────────────────────────────────────────────────────

    def _run_single(self) -> tuple:
        strat         = self.strat
        objective     = self.objective
        dd_constraint = self.dd_constraint
        dd_penalty    = self.dd_penalty

        def objective_fn(trial) -> float:
            params    = strat.optuna_space(trial)
            candidate = strat.clone(params)
            result    = candidate.run(self.shared_data, self.filter)

            if objective in _TRADE_OBJECTIVES:
                rtlog = self._regime_tlog(result.trade_log)
                if rtlog is None:
                    trial.set_user_attr("max_dd", 100.0)
                    return float("-inf")
                max_dd = self._full_max_dd(result)
                trial.set_user_attr("max_dd", max_dd)
                tm  = compute_trade_metrics(rtlog)
                val = tm.get(objective, 0.0)
            else:
                pnl = self._regime_pnl(result.trade_log)
                if pnl is None:
                    trial.set_user_attr("max_dd", 100.0)
                    return float("-inf")
                rm     = _trade_metrics(pnl)
                max_dd = rm["max_dd"]
                trial.set_user_attr("max_dd", max_dd)
                val = rm.get(objective, rm["sharpe"])

            if dd_penalty > 0 and np.isfinite(val):
                val = val - dd_penalty * max_dd
            return float(val) if np.isfinite(val) else float("-inf")

        def _constraints_func(trial) -> list[float]:
            return [trial.user_attrs.get("max_dd", 100.0) - dd_constraint]

        sampler_kwargs: dict = {"seed": 42}
        if dd_constraint is not None:
            sampler_kwargs["constraints_func"] = _constraints_func

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(**sampler_kwargs),
        )
        study.optimize(objective_fn, n_trials=self.n_trials, show_progress_bar=False)

        best_val = study.best_value
        if not np.isfinite(best_val) or best_val == float("-inf"):
            return {}, float("-inf"), None, study, float("nan")

        sr_for_dsr = float(best_val) if objective == "sharpe" else float("nan")
        dsr = _deflated_sharpe_ratio(sr_for_dsr, self.n_is_days, self.n_trials)

        return study.best_params, float(best_val), None, study, dsr

    # ── Multi-Objective (Pareto) ───────────────────────────────────────────────

    def _run_pareto(self) -> tuple:
        strat       = self.strat
        select_mode = self.pareto_select

        def objective_fn(trial) -> tuple[float, float]:
            params    = strat.optuna_space(trial)
            candidate = strat.clone(params)
            result    = candidate.run(self.shared_data, self.filter)

            pnl = self._regime_pnl(result.trade_log)
            if pnl is None:
                return float("-inf"), float("inf")

            rm     = _trade_metrics(pnl)
            sharpe = rm["sharpe"]
            max_dd = rm["max_dd"]

            if not np.isfinite(sharpe):
                return float("-inf"), float("inf")
            return sharpe, max_dd

        study = optuna.create_study(
            directions=["maximize", "minimize"],
            sampler=optuna.samplers.TPESampler(seed=42, multivariate=True),
        )
        study.optimize(objective_fn, n_trials=self.n_trials, show_progress_bar=False)

        front = [
            {"sharpe": t.values[0], "max_dd": t.values[1], "params": t.params}
            for t in study.best_trials
            if np.isfinite(t.values[0]) and np.isfinite(t.values[1])
            and (self.dd_constraint is None or t.values[1] <= self.dd_constraint)
        ]
        if not front:
            return {}, float("-inf"), [], study, float("nan")

        selected = max(
            front, key=lambda p: _pareto_utility(p["sharpe"], p["max_dd"], select_mode)
        )
        utility = _pareto_utility(selected["sharpe"], selected["max_dd"], select_mode)

        if not np.isfinite(utility) or utility == float("-inf"):
            return {}, float("-inf"), front, study, float("nan")

        dsr = _deflated_sharpe_ratio(selected["sharpe"], self.n_is_days, self.n_trials)
        return selected["params"], float(utility), front, study, dsr

    # ── Öffentliche API ───────────────────────────────────────────────────────

    def optimize(self) -> tuple:
        """
        Returns:
            (best_params, best_value, pareto_front, study, dsr)
            Identische Signatur wie OptunaOptimizer.optimize().
            best_value bezieht sich auf das gefilterte Ziel-Regime.
        """
        resolved = self.strat.resolved_params()
        if not any(p.optimize for p in resolved.values()):
            _log.info(
                "[REGIME-OPT] '%s' hat keine optimierbaren Parameter.", self.strat.name
            )
            return {}, float("-inf"), None, None, float("nan")

        _log.info(
            "[REGIME-OPT] '%s' — %d Trials, Objective: %s, Regime: %s.",
            self.strat.name, self.n_trials, self.objective, self.regime_filter,
        )

        try:
            result = self._run_pareto() if self.objective == "pareto" else self._run_single()
        except Exception as e:
            _log.error(
                "[REGIME-OPT] Fehlgeschlagen für '%s': %s", self.strat.name, e, exc_info=True
            )
            raise

        best_val = result[1]
        _log.info(
            "[REGIME-OPT] '%s' — bester Wert (%s): %.4f.",
            self.strat.name, self.regime_filter,
            best_val if np.isfinite(best_val) else float("nan"),
        )
        return result
