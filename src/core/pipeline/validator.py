"""
validator.py — ValidationOrchestrator

Kapselt die gesamte Validierungslogik, die früher als Inline-Closures
in Pipeline._run_asset() lebte:
  - Walk-Forward-Optimierung (WFO)
  - Monte-Carlo-Simulation  (MC)
  - Sensitivitätsanalyse + Auto-Refine

WFO läuft zuerst (liefert best_params für Sensitivity).
MC + Sensitivity laufen danach parallel.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from src.core.log import get_logger
from src.core.errors import ValidationError

_log = get_logger("pipeline.validator")


class ValidationOrchestrator:
    """
    Führt alle Validierungsschritte für ein Asset/Strategie-Paar aus.

    Args:
        wfo_config:         Walk-Forward-Config-Dict oder None
        mc_config:          Monte-Carlo-Config-Dict  oder None
        sensitivity_config: Sensitivity-Config-Dict  oder None
        optimizer_config:   Optimizer-Config-Dict    oder None (für WFO)
        cpcv_config:        CPCV-Config-Dict         oder None
    """

    def __init__(self, wfo_config, mc_config, sensitivity_config, optimizer_config,
                 cpcv_config=None, regime_optimizer_config=None, min_trades: int = 5,
                 sessions: list[str] | None = None, wfo_inner_workers: int = 1):
        self._wfo_config               = wfo_config
        self._mc_config                = mc_config
        self._sensitivity_config       = sensitivity_config
        self._optimizer_config         = optimizer_config
        self._cpcv_config              = cpcv_config
        self._regime_optimizer_config  = regime_optimizer_config
        self._min_trades               = min_trades
        self._sessions                 = sessions
        self._wfo_inner_workers        = wfo_inner_workers

    def run(
        self,
        *,
        strat,
        l2_shared,
        wfo_raw_data,
        filter_settings: dict,
        build_strategy,        # () -> BaseStrategy — erzeugt frische Instanz
        ticker: str,
        _inherit_buf=None,     # () -> None — setzt TLS-Buffer in Child-Threads
    ) -> dict:
        """
        Führt WFO → (MC + Sensitivity + Regime) aus.
        MC, Sensitivity und Regime laufen nach WFO parallel.
        _inherit_buf() wird in jedem Child-Thread aufgerufen, damit deren
        print()-Ausgaben in den Buffer des Parent-Workers landen.
        """
        wfo_result = None
        if self._wfo_config:
            wfo_result = self._run_wfo(strat, l2_shared, wfo_raw_data, filter_settings, build_strategy)

        def _wrap(fn):
            """Injiziert den Parent-Buffer in den Child-Thread vor Ausführung."""
            def _inner():
                if _inherit_buf:
                    _inherit_buf()
                return fn()
            return _inner

        tasks: dict[str, callable] = {}
        if self._mc_config:
            tasks["mc"] = lambda: self._run_mc(strat, ticker)
        if self._sensitivity_config and self._sensitivity_config.get("enabled"):
            tasks["sensitivity"] = lambda: self._run_sensitivity(
                l2_shared, filter_settings, build_strategy, ticker, wfo_result, strat
            )
        tasks["regime"] = lambda: self._run_regime(strat, l2_shared)
        if self._cpcv_config and self._cpcv_config.get("enabled"):
            tasks["cpcv"] = lambda: self._run_cpcv(wfo_raw_data, build_strategy, filter_settings)
        if self._regime_optimizer_config and self._regime_optimizer_config.get("enabled"):
            tasks["regime_optimizer"] = lambda: self._run_regime_optimizer(strat, l2_shared, filter_settings)

        results = self._execute_stages(tasks, wrap=_wrap)

        mc_result               = results.get("mc")
        sens                    = results.get("sensitivity") or (None, None)
        sensitivity_result      = sens[0] if isinstance(sens, tuple) else None
        refine_result           = sens[1] if isinstance(sens, tuple) else None
        regime_result           = results.get("regime") or {}
        cpcv_result             = results.get("cpcv")
        regime_optimizer_result = results.get("regime_optimizer")

        return dict(
            wfo_result=wfo_result,
            mc_result=mc_result,
            sensitivity_result=sensitivity_result,
            refine_result=refine_result,
            regime_result=regime_result,
            cpcv_result=cpcv_result,
            regime_optimizer_result=regime_optimizer_result,
        )

    # ── Shared Stage Runner ───────────────────────────────────────────────────

    def _execute_stages(self, tasks: dict, wrap=None) -> dict:
        """Führt Tasks parallel aus, sammelt Ergebnisse, loggt Fehler."""
        results: dict[str, object] = {}
        with ThreadPoolExecutor(max_workers=max(len(tasks), 1)) as pool:
            futures = {
                k: pool.submit(wrap(fn) if wrap else fn)
                for k, fn in tasks.items()
            }
            for k, fut in futures.items():
                try:
                    results[k] = fut.result()
                except Exception as e:
                    _log.error(
                        "[VALIDATOR] Stage '%s' fehlgeschlagen: %s", k, e, exc_info=True
                    )
                    results[k] = None
        return results

    # ── Einzelne Stages ───────────────────────────────────────────────────────

    def _run_wfo(self, strat, l2_shared, wfo_raw_data, filter_settings, build_strategy) -> dict:
        from src.validation.walk_forward import WalkForwardOrchestrator
        _log.info("[WFO] Starte Walk-Forward für '%s'.", strat.name)
        try:
            result = WalkForwardOrchestrator(
                raw_data=wfo_raw_data,
                shared_data=l2_shared,
                strategies=[build_strategy()],
                filter_settings=filter_settings,
                wfo_config=self._wfo_config,
                optimizer_config=self._optimizer_config,
                sessions=self._sessions,
                inner_workers=self._wfo_inner_workers,
            ).run()
        except Exception as e:
            _log.error("[WFO] Fehlgeschlagen für '%s': %s", strat.name, e, exc_info=True)
            raise ValidationError(f"WFO fehlgeschlagen: {e}") from e
        _log.info("[WFO] Abgeschlossen für '%s'.", strat.name)
        return result

    def _run_mc(self, strat, ticker: str) -> dict:
        from src.validation.montecarlo import MonteCarloValidator
        if strat.trade_log.height < 5:
            _log.info("[MC] '%s' übersprungen — weniger als 5 Trades.", strat.name)
            print(f"\n  Monte Carlo  — übersprungen (< 5 Trades)")
            return {}
        n_sims = self._mc_config["simulations"]
        key    = strat.pnl_col.removeprefix("pnl_")
        mc_entry = {}
        for mode in ("permutation", "block_bootstrap", "cost_stress"):
            mc_entry[mode] = MonteCarloValidator(
                trade_log=strat.trade_log,
                initial_balance=strat.initial_balance,
                n_simulations=n_sims,
                mode=mode,
            ).run()
        perm  = mc_entry["permutation"]
        ruin  = perm["ruin_probability"] * 100
        rank  = perm["percentile_rank"]
        label = "robust" if rank >= 75 else ("grenzwertig" if rank >= 50 else "instabil")
        print(f"\n  Monte Carlo  Ruin {ruin:.1f}%\t{rank:.0f}. Pz.  [{label}]")
        return {key: mc_entry}

    def _run_regime(self, strat, ohlcv) -> dict:
        from src.validation.regime_validator import RegimeValidator
        import polars as pl
        tl = strat.trade_log
        if tl.height < 3:
            return {}
        # Nur t + c — RegimeValidator braucht keine Indikatoren-Spalten.
        # l2_shared kann 50+ Spalten haben; .select() verhindert teures group_by
        # auf einem breiten DataFrame mit Millionen Zeilen.
        price_col = "c" if "c" in ohlcv.columns else ohlcv.columns[-1]
        slim = ohlcv.select(["t", price_col])
        # entry_idx → datetime für Regime-Join
        if "entry_time" not in tl.columns:
            t_arr = slim["t"].to_numpy()
            e_idx = tl["entry_idx"].to_numpy().astype(int).clip(0, len(t_arr) - 1)
            tl = tl.with_columns(pl.Series("entry_time", t_arr[e_idx]))
        result = RegimeValidator(ohlcv=slim, price_col=price_col).run(tl)
        return result

    def _run_cpcv(self, raw_data, build_strategy, filter_settings) -> dict:
        from src.validation.cpcv import CPCVOrchestrator
        strat = build_strategy()
        _log.info("[CPCV] Starte für '%s'.", strat.name)
        try:
            result = CPCVOrchestrator(
                raw_data=raw_data,
                strategies=[strat],
                filter_settings=filter_settings,
                cpcv_config=self._cpcv_config,
            ).run()
        except Exception as e:
            _log.error("[CPCV] Fehlgeschlagen für '%s': %s", strat.name, e, exc_info=True)
            return {}
        _log.info("[CPCV] Abgeschlossen für '%s'.", strat.name)
        return result

    def _run_sensitivity(self, l2_shared, filter_settings, build_strategy, ticker, wfo_result, strat):
        from src.validation.sensitivity import (
            SensitivityAnalyzer, SensitivityRefiner, interpret_sensitivity,
        )
        best_params: dict = {}
        if wfo_result:
            key_s       = strat.pnl_col.removeprefix("pnl_")
            rec         = wfo_result.get("aggregated_params", {}).get(key_s, {})
            best_params = rec.get("values", {}) if isinstance(rec, dict) else {}

        min_trades = self._sensitivity_config.get("min_trades", self._min_trades)
        sens = SensitivityAnalyzer(
            strategy_instance=build_strategy(),
            shared_data=l2_shared,
            filter_settings=filter_settings,
            best_params=best_params,
            min_trades=min_trades,
        ).run(deltas=self._sensitivity_config.get("deltas"))

        n_params     = len(sens)
        n_runs       = sum(len(v["results"]) for v in sens.values())
        cliff_labels = [interpret_sensitivity(k, v)["label"] for k, v in sens.items()]
        n_cliff      = sum(1 for lb in cliff_labels if "CLIFF" in lb or "SCHMALES" in lb)

        ref = None
        if self._sensitivity_config.get("auto_refine") and n_cliff > 0:
            n_trials = self._sensitivity_config.get("refine_trials", 30)
            ref = SensitivityRefiner(
                strategy_instance=build_strategy(),
                shared_data=l2_shared,
                filter_settings=filter_settings,
                n_trials=n_trials,
                min_trades=min_trades,
            ).refine(sens)
        return sens, ref

    def run_for_multi_asset(
        self,
        strat,
        primary_ohlcv,
        ticker: str,
    ) -> dict:
        """
        Validation für Multi-Asset-Strategien: nur MC + Regime.
        WFO / Sensitivity / CPCV erfordern per-Leg-Splits über alle Assets — Phase 2.
        """
        if self._wfo_config:
            print("\n  WFO          — übersprungen (Multi-Asset: per-Leg-Splits, Phase 2)")
        if self._sensitivity_config and self._sensitivity_config.get("enabled"):
            print("  Sensitivity  — übersprungen (Multi-Asset)")
        if self._cpcv_config and self._cpcv_config.get("enabled"):
            print("  CPCV         — übersprungen (Multi-Asset)")

        tasks: dict[str, callable] = {}
        if self._mc_config:
            tasks["mc"] = lambda: self._run_mc(strat, ticker)
        tasks["regime"] = lambda: self._run_regime(strat, primary_ohlcv)

        results = self._execute_stages(tasks)

        return dict(
            wfo_result=None,
            mc_result=results.get("mc"),
            sensitivity_result=None,
            refine_result=None,
            regime_result=results.get("regime") or {},
            cpcv_result=None,
            regime_optimizer_result=None,
        )

    def _run_regime_optimizer(self, strat, l2_shared, filter_settings) -> dict:
        from src.validation.regime_optimizer import RegimeConditionalOptimizer
        cfg = self._regime_optimizer_config
        opt = RegimeConditionalOptimizer(
            strategy_instance=strat,
            shared_data=l2_shared,
            filter_settings=filter_settings,
            regime_filter=cfg.get("regime_filter", "high_vol"),
            vol_window=cfg.get("vol_window", 20),
            n_trials=cfg.get("n_trials", 50),
            objective=cfg.get("objective", "sharpe"),
            pareto_select=cfg.get("pareto_select", "best_calmar"),
            dd_constraint=cfg.get("dd_constraint"),
            dd_penalty=cfg.get("dd_penalty", 0.0),
            min_regime_trades=cfg.get("min_trades", self._min_trades),
        )
        best_params, best_val, front, study, dsr = opt.optimize()
        return {
            "best_params": best_params,
            "best_value":  best_val,
            "pareto_front": front,
            "dsr":          dsr,
            "regime_filter": cfg.get("regime_filter", "high_vol"),
        }
