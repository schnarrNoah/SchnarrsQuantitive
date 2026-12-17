"""
Optuna-basierte Hyperparameter-Optimierung.

Drei Modi:
  Single-objective  objective: sharpe | sortino | calmar | pnl
                               expectancy | payoff_ratio | profit_factor
    → maximize(metric), TPE Sampler
    → gibt (best_params, best_value, None, study, dsr) zurück

  Multi-objective   objective: pareto
    → maximize(Sharpe), minimize(MaxDD) gleichzeitig
    → TPE Sampler mit multivariate=True (lernt Parameterkorrelationen)
    → gibt Pareto-Front zurück, wählt besten Punkt via pareto_select-Utility
    → gibt (best_params, utility_score, pareto_front, study, dsr) zurück

  Constrained / Penalty  (kombinierbar mit beiden Modi oben)
    dd_constraint=15.0
      → Trials mit max_dd > 15 % werden als infeasibel markiert
      → TPE lernt den feasiblen Bereich — primary objective bleibt unverändert
    dd_penalty=0.2
      → score = primary_metric − 0.2 × max_dd  (weiche Bestrafung)
    Beide können kombiniert werden: hart + weich gleichzeitig.
    Im Pareto-Modus filtert dd_constraint die Front post-hoc.

pareto_select:
  "best_calmar"  →  sharpe / (1 + max_dd/100)   [Default — natürliche Risk/Reward-Balance]
  "best_sharpe"  →  höchster Sharpe auf der Front
  "min_dd"       →  niedrigstes MaxDD mit Sharpe > 0

DSR (Deflated Sharpe Ratio, Bailey & López de Prado 2014):
  Korrigiert den besten IS-Sharpe für Multiple-Testing-Inflation durch n_trials.
  DSR ∈ [0, 1] — nahe 0 = Overfitting-Verdacht, nahe 1 = robuster Edge.
"""
from __future__ import annotations


import math
import warnings
import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

from src.core.log import get_logger
_log = get_logger("pipeline.optimizer")

from src.analytics.metrics import compute_metrics
from src.view.metrics import compute_trade_metrics

# Objectives die Trade-Log-Metriken benötigen (nicht Equity-Kurven-basiert)
_TRADE_OBJECTIVES = {"expectancy", "payoff_ratio", "profit_factor"}

# Execution-Params: ändern nur den Simulator, nicht Feature-/Signal-Berechnung.
# Wenn alle optimierten Params hier drin sind, lohnt sich die Batch-Simulation.
_BASE_EXEC_PARAMS = frozenset({"break_even_r", "trailing_r", "tp1_r", "tp1_size"})

from src.core.math_utils import SQRT252, EULER_MASCHERONI, norm_ppf, norm_cdf


def _deflated_sharpe_ratio(
    sharpe_annual: float,
    n_is_days: int,
    n_trials: int,
) -> float:
    """
    Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

    Gibt die Wahrscheinlichkeit an, dass der beste IS-Sharpe echt ist
    und nicht durch Multiple-Testing-Inflation entstand.

    Args:
        sharpe_annual: Bester annualisierter IS-Sharpe (winner's Sharpe).
        n_is_days:     Anzahl Handelstage im IS-Fenster.
        n_trials:      Anzahl Optuna-Trials (Anzahl getesteter Kombinationen).

    Returns:
        DSR ∈ [0, 1].  nan wenn Eingaben ungültig.
    """
    if n_is_days < 2 or n_trials < 2 or not np.isfinite(sharpe_annual):
        return float("nan")

    T = float(n_is_days)
    S = float(n_trials)
    g = EULER_MASCHERONI

    # Erwarteter maximaler Sharpe unter H₀ (Bailey & López de Prado, Eq. 8)
    # Approximiert den Erwartungswert des Maximums aus S unabhängigen SR-Schätzern
    e_max = ((1.0 - g) * norm_ppf(1.0 - 1.0 / S)
             + g         * norm_ppf(1.0 - 1.0 / (S * math.e)))

    # Standardfehler des IS-Sharpe (Lo 2002)
    sr_daily = sharpe_annual / SQRT252
    se = np.sqrt((1.0 + 0.5 * sr_daily ** 2) / T) * SQRT252

    if se < 1e-10:
        return float("nan")

    return float(norm_cdf((sharpe_annual - e_max) / se))


def _pareto_utility(sharpe: float, max_dd: float, mode: str) -> float:
    """Utility-Funktion zur Auswahl eines Punktes von der Pareto-Front."""
    if mode == "best_sharpe":
        return sharpe
    if mode == "min_dd":
        return -max_dd if sharpe > 0 else float("-inf")
    # Default: best_calmar — Sharpe normiert durch Drawdown-Straf-Term
    if sharpe <= 0:
        return float("-inf")
    return sharpe / (1.0 + max_dd / 100.0)


class BatchOptunaOptimizer:
    """
    Paralleler Optimizer für reine Execution-Param-Sweeps.

    Applicable wenn ALLE optimierbaren Parameter Execution-Params sind
    (break_even_r, trailing_r, tp1_r, tp1_size). In diesem Fall können
    Signal-Arrays einmal berechnet und dann N Simulationen parallel
    via jit_batch_simulate() + prange ausgeführt werden.

    Optuna ask/tell-Pattern: BATCH_SIZE Trials werden pro Runde vorgeschlagen,
    alle parallel simuliert, dann die Ergebnisse zurückgemeldet.
    TPE aktualisiert sein Modell nach jedem Batch.

    Returns gleiche Tuple-Signatur wie OptunaOptimizer:
        (best_params, best_value, pareto_front, study, dsr)
    """

    BATCH_SIZE = 32

    def __init__(
        self,
        strategy_instance,
        shared_data,
        filter_settings: dict,
        n_trials: int = 50,
        objective: str = "sharpe",
        dd_constraint: float | None = None,
        dd_penalty: float = 0.0,
    ):
        self.strat         = strategy_instance
        self.shared_data   = shared_data
        self.filter        = filter_settings
        self.n_trials      = n_trials
        self.objective     = objective
        self.dd_constraint = dd_constraint
        self.dd_penalty    = dd_penalty
        self.n_is_days     = int(shared_data["t"].dt.date().n_unique())

    @classmethod
    def is_applicable(cls, strat_class) -> bool:
        """
        True wenn alle optimierbaren Parameter Execution-Params sind.
        In diesem Fall lohnt sich die Batch-Simulation.
        """
        resolved   = strat_class._resolved_params()
        opt_params = {name for name, p in resolved.items() if p.optimize}
        return bool(opt_params) and opt_params.issubset(_BASE_EXEC_PARAMS)

    def optimize(self) -> tuple:
        from src.simulation.executor import jit_batch_simulate

        strat    = self.strat
        resolved = strat.resolved_params()

        # Signal-Arrays einmal berechnen — teuer, aber nur 1×
        _result   = strat.run_strategy(self.shared_data, self.filter)
        result_df = _result.equity_df
        if result_df.height == 0:
            return {}, float("-inf"), None, None, float("nan")

        v = result_df["v"].to_numpy() if "v" in result_df.columns else np.ones(result_df.height)
        slip = strat.slippage_model.jit_params

        arrays = dict(
            o             = result_df["o"].to_numpy().astype(np.float64),
            h             = result_df["h"].to_numpy().astype(np.float64),
            l             = result_df["l"].to_numpy().astype(np.float64),
            c             = result_df["c"].to_numpy().astype(np.float64),
            v             = v.astype(np.float64),
            buy_vol       = result_df["buy_vol"].to_numpy().astype(np.float64)  if "buy_vol"  in result_df.columns else np.zeros(len(result_df), dtype=np.float64),
            sell_vol      = result_df["sell_vol"].to_numpy().astype(np.float64) if "sell_vol" in result_df.columns else np.zeros(len(result_df), dtype=np.float64),
            long_entries  = result_df["long_sig"].to_numpy(),
            short_entries = result_df["short_sig"].to_numpy(),
            entry_long    = result_df["entry_long"].to_numpy().astype(np.float64),
            entry_short   = result_df["entry_short"].to_numpy().astype(np.float64),
            sl_long       = result_df["sl_long"].to_numpy().astype(np.float64),
            sl_short      = result_df["sl_short"].to_numpy().astype(np.float64),
            tp_long       = result_df["tp_long"].to_numpy().astype(np.float64),
            tp_short      = result_df["tp_short"].to_numpy().astype(np.float64),
        )
        fixed = dict(
            balance           = float(strat.initial_balance),
            risk_pc           = float(strat.risk_percent),
            max_concurrent    = int(strat.max_concurrent_trades),
            max_trade_candles = int(strat.max_trade_candles),
            max_leverage          = float(strat.max_leverage),
            stagnation_exit_bars  = int(strat.stagnation_exit_bars),
            delta_exit_bars       = int(strat.delta_exit_bars),
            slippage              = float(slip["slippage"]),
            spread_rate       = float(slip["spread_rate"]),
            impact_factor     = float(slip["impact_factor"]),
            sqrt_mode         = int(slip["sqrt_mode"]),
            entry_fee_rate       = float(strat.entry_fee_rate),
            exit_fee_rate        = float(strat.exit_fee_rate),
            limit_wait_bars      = int(result_df["_limit_wait_bars"][0]) if "_limit_wait_bars" in result_df.columns else 0,
            limit_entry_fee_rate = float(strat.limit_entry_fee_rate),
        )

        # Defaults für nicht-optimierte Execution-Params
        def _default(name):
            return float(resolved[name].default) if name in resolved else 0.0

        opt_exec = {n: resolved[n] for n in _BASE_EXEC_PARAMS if n in resolved and resolved[n].optimize}

        dd_constraint = self.dd_constraint
        dd_penalty    = self.dd_penalty

        def _constraints_func(trial) -> list[float]:
            # Optuna-Konvention: positiver Wert = Constraint verletzt
            return [trial.user_attrs.get("max_dd", 100.0) - dd_constraint]

        sampler_kwargs: dict = {"seed": 42}
        if dd_constraint is not None:
            sampler_kwargs["constraints_func"] = _constraints_func

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(**sampler_kwargs),
        )

        remaining = self.n_trials
        while remaining > 0:
            batch_n = min(self.BATCH_SIZE, remaining)
            trials  = [study.ask() for _ in range(batch_n)]

            # exec_params: shape (batch_n, 4) — [break_even_r, trailing_r, tp1_r, tp1_size]
            ep = np.zeros((batch_n, 4), dtype=np.float64)
            for j, trial in enumerate(trials):
                ep[j, 0] = opt_exec["break_even_r"].suggest(trial, "break_even_r") \
                           if "break_even_r" in opt_exec else _default("break_even_r")
                ep[j, 1] = opt_exec["trailing_r"].suggest(trial, "trailing_r") \
                           if "trailing_r" in opt_exec else _default("trailing_r")
                ep[j, 2] = opt_exec["tp1_r"].suggest(trial, "tp1_r") \
                           if "tp1_r" in opt_exec else _default("tp1_r")
                ep[j, 3] = opt_exec["tp1_size"].suggest(trial, "tp1_size") \
                           if "tp1_size" in opt_exec else _default("tp1_size")

            # Alle batch_n Simulationen parallel ausführen
            metrics = jit_batch_simulate(**arrays, **fixed, exec_params=ep)
            # metrics shape: (batch_n, 4) — [final_balance, sharpe_annual, max_dd_pct, n_trades]

            for j, trial in enumerate(trials):
                n_trades = int(metrics[j, 3])
                sharpe   = float(metrics[j, 1])
                max_dd   = float(metrics[j, 2])
                trial.set_user_attr("max_dd", max_dd)

                if n_trades < OptunaOptimizer.MIN_TRADES or not np.isfinite(sharpe) or sharpe <= -999.0:
                    study.tell(trial, float("-inf"))
                    continue

                if self.objective == "sharpe":
                    obj_val = sharpe
                elif self.objective == "sortino":
                    # Sortino nicht direkt verfügbar aus batch — Sharpe als Proxy
                    obj_val = sharpe
                elif self.objective == "calmar":
                    obj_val = sharpe / (1.0 + max_dd / 100.0) if max_dd < 100.0 else float("-inf")
                else:
                    obj_val = sharpe

                if dd_penalty > 0 and np.isfinite(obj_val) and obj_val != float("-inf"):
                    obj_val = obj_val - dd_penalty * max_dd

                study.tell(trial, float(obj_val) if np.isfinite(obj_val) else float("-inf"))

            remaining -= batch_n

        best_val = study.best_value
        if not np.isfinite(best_val) or best_val == float("-inf"):
            return {}, float("-inf"), None, study, float("nan")

        sr_for_dsr = float(best_val) if self.objective == "sharpe" else float("nan")
        dsr = _deflated_sharpe_ratio(sr_for_dsr, self.n_is_days, self.n_trials)

        return study.best_params, float(best_val), None, study, dsr


class OptunaOptimizer:
    """
    Optimiert eine einzelne Strategie-Instanz auf einem IS-Slice.

    Suchraum: strat_class.optuna_space(trial) — auto-generiert aus PARAMS.
    Gibt ({}, -inf, None, None, nan) zurück wenn kein optimierbarer Parameter
    oder kein valider Trial.

    Returns: (best_params, best_value, pareto_front, study, dsr)
      pareto_front: None im Single-Objective-Modus
                    list[{"sharpe", "max_dd", "params"}] im Pareto-Modus
      study:        Optuna Study-Objekt mit allen Trials (für Optimizer-Tab)
                    None wenn kein Suchraum vorhanden
      dsr:          Deflated Sharpe Ratio ∈ [0, 1], nan wenn nicht berechenbar
    """

    MIN_TRADES = 10

    def __init__(
        self,
        strategy_instance,
        shared_data,
        filter_settings: dict,
        n_trials: int = 50,
        objective: str = "sharpe",
        pareto_select: str = "best_calmar",
        dd_constraint: float | None = None,
        dd_penalty: float = 0.0,
        min_trades: int | None = None,
    ):
        self.strat         = strategy_instance
        self.filter        = filter_settings
        self.n_trials      = n_trials
        self.objective     = objective
        self.pareto_select = pareto_select
        self.dd_constraint = dd_constraint
        self.dd_penalty    = dd_penalty
        if min_trades is not None:
            self.MIN_TRADES = min_trades

        # Pre-compute fixed Hurst columns once so every trial finds them ready.
        cls_params = strategy_instance.resolved_params()
        if "hurst_period" in cls_params and not cls_params["hurst_period"].optimize:
            period   = cls_params["hurst_period"].default
            col_name = f"__hurst_{period}"
            if col_name not in shared_data.columns:
                from src.indicators.momentum import hurst as _hurst
                import polars as pl
                shared_data = shared_data.with_columns(
                    _hurst(period, "c").alias(col_name)
                )

        self.shared_data = shared_data

        # IS-Länge in Handelstagen — einmalig berechnet, wird für DSR gebraucht
        self.n_is_days = int(shared_data["t"].dt.date().n_unique())

    # ── Single-Objective ──────────────────────────────────────────────────────

    def _run_single(self) -> tuple[dict, float, None, object, float]:
        strat         = self.strat
        objective     = self.objective
        dd_constraint = self.dd_constraint
        dd_penalty    = self.dd_penalty

        def objective_fn(trial) -> float:
            params    = strat.optuna_space(trial)
            candidate = strat.clone(params)
            result    = candidate.run(self.shared_data, self.filter)
            if result.trade_log.height < self.MIN_TRADES:
                trial.set_user_attr("max_dd", 100.0)  # 100% → constraints_func markiert Trial als infeasibel
                return float("-inf")
            m = compute_metrics(result.equity_df, candidate.pnl_col)
            if not m:
                trial.set_user_attr("max_dd", 100.0)
                return float("-inf")
            max_dd = float(m.get("max_dd", 100.0))
            trial.set_user_attr("max_dd", max_dd)
            if objective in _TRADE_OBJECTIVES:
                tm  = compute_trade_metrics(result.trade_log)
                val = tm.get(objective, 0.0)
            else:
                val = m.get(objective, 0.0)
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

        # DSR: objective == "sharpe" → best_val ist direkt der IS-Sharpe
        # Für sortino/calmar: best_val ist nicht der Sharpe → DSR = nan
        sr_for_dsr = float(best_val) if objective == "sharpe" else float("nan")
        dsr = _deflated_sharpe_ratio(sr_for_dsr, self.n_is_days, self.n_trials)

        return study.best_params, float(best_val), None, study, dsr

    # ── Multi-Objective (Pareto) ───────────────────────────────────────────────

    def _run_pareto(self) -> tuple[dict, float, list, object, float]:
        strat       = self.strat
        select_mode = self.pareto_select

        def objective_fn(trial) -> tuple[float, float]:
            """Returns (sharpe, max_dd). Optuna: maximize sharpe, minimize max_dd."""
            params    = strat.optuna_space(trial)
            candidate = strat.clone(params)
            result    = candidate.run(self.shared_data, self.filter)
            if result.trade_log.height < self.MIN_TRADES:
                return float("-inf"), float("inf")
            m = compute_metrics(result.equity_df, candidate.pnl_col)
            if not m:
                return float("-inf"), float("inf")
            sharpe = float(m.get("sharpe", 0.0))
            max_dd = float(m.get("max_dd", 100.0))
            if not np.isfinite(sharpe):
                return float("-inf"), float("inf")
            return sharpe, max_dd

        study = optuna.create_study(
            directions=["maximize", "minimize"],
            sampler=optuna.samplers.TPESampler(seed=42, multivariate=True),
        )
        study.optimize(objective_fn, n_trials=self.n_trials, show_progress_bar=False)

        # Pareto-Front: nur valide Trials, optional durch dd_constraint gefiltert
        front = [
            {"sharpe": t.values[0], "max_dd": t.values[1], "params": t.params}
            for t in study.best_trials
            if np.isfinite(t.values[0]) and np.isfinite(t.values[1])
            and (self.dd_constraint is None or t.values[1] <= self.dd_constraint)
        ]
        if not front:
            return {}, float("-inf"), [], study, float("nan")

        selected = max(front, key=lambda p: _pareto_utility(p["sharpe"], p["max_dd"], select_mode))
        utility  = _pareto_utility(selected["sharpe"], selected["max_dd"], select_mode)

        if not np.isfinite(utility) or utility == float("-inf"):
            return {}, float("-inf"), front, study, float("nan")

        # DSR basiert auf dem Sharpe des ausgewählten Pareto-Punkts
        dsr = _deflated_sharpe_ratio(selected["sharpe"], self.n_is_days, self.n_trials)

        return selected["params"], float(utility), front, study, dsr

    # ── Öffentliche API ───────────────────────────────────────────────────────

    def optimize(self) -> tuple[dict, float, list | None, object | None, float]:
        """
        Returns:
            (best_params, best_value, pareto_front, study, dsr)
            best_params:  {} wenn kein Suchraum oder kein valider Trial
            best_value:   -inf wenn kein valider Trial
            pareto_front: None im Single-Objective-Modus
                          list[{"sharpe", "max_dd", "params"}] im Pareto-Modus
            study:        Optuna Study-Objekt, None wenn kein Suchraum
            dsr:          Deflated Sharpe Ratio, nan wenn nicht berechenbar
        """
        resolved = self.strat.resolved_params()
        if not any(p.optimize for p in resolved.values()):
            _log.info("[OPTIMIZER] '%s' hat keine optimierbaren Parameter — übersprungen.", self.strat.name)
            return {}, float("-inf"), None, None, float("nan")

        _log.info(
            "[OPTIMIZER] '%s' startet — %d Trials, Objective: %s.",
            self.strat.name, self.n_trials, self.objective,
        )
        try:
            # Batch-Simulator wenn nur Execution-Params optimiert werden
            if BatchOptunaOptimizer.is_applicable(type(self.strat)):
                result = BatchOptunaOptimizer(
                    self.strat, self.shared_data, self.filter,
                    self.n_trials, self.objective,
                    self.dd_constraint, self.dd_penalty,
                ).optimize()
            elif self.objective == "pareto":
                result = self._run_pareto()
            else:
                result = self._run_single()
        except Exception as e:
            _log.error(
                "[OPTIMIZER] Fehlgeschlagen für '%s': %s", self.strat.name, e, exc_info=True
            )
            raise

        best_val = result[1]
        _log.info(
            "[OPTIMIZER] '%s' abgeschlossen — bester Wert: %.4f.",
            self.strat.name, best_val if np.isfinite(best_val) else float("nan"),
        )
        return result
