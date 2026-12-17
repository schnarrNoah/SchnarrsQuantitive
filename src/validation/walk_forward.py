from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

from tqdm import tqdm as _tqdm

import numpy as np
import polars as pl

from src.analytics.metrics import compute_metrics, compute_mtrl
from src.core.log import get_logger

_log = get_logger("pipeline.wfo")

def _compute_mtrl_worker(is_sharpe: float, trade_log: pl.DataFrame) -> dict:
    default = {"mtrl_days": float("inf"), "mtrl_months": float("inf")}
    if is_sharpe <= 0 or trade_log is None or trade_log.height <= 3:
        return default
    pnl_arr = trade_log["pnl"].to_numpy().astype(np.float64)
    if len(pnl_arr) <= 3:
        return default
    m = pnl_arr.mean()
    d = pnl_arr - m
    s = pnl_arr.std(ddof=1)
    if s > 1e-12:
        skewness = float((d ** 3).mean() / s ** 3)
        exc_kurt = float((d ** 4).mean() / s ** 4) - 3.0
    else:
        skewness, exc_kurt = 0.0, 0.0
    return compute_mtrl(is_sharpe, skewness, exc_kurt)


def _run_strategy_task(args: tuple) -> dict:
    """
    One (strategy × split) unit of work. is_shared/oos_shared are passed
    directly (no module-global dict lookup) — threads share the module
    namespace, so a global written by one task and read by another would
    be a race, unlike the old fork+COW _WFO_SHARED dict.
    Exceptions werden gefangen und als error-Feld zurückgegeben — der
    Task stirbt nie still.
    """
    (split_idx, strat, is_shared, oos_shared, filter_settings, use_optimizer,
     n_trials, objective, pareto_select, is_pareto, kelly_fraction) = args

    buf  = io.StringIO()
    pcol = strat.pnl_col
    key  = pcol.removeprefix("pnl_")

    _empty_result = {
        "split_idx":    split_idx,
        "key":          key,
        "is_m":         {},
        "oos_m":        {},
        "best_p":       {},
        "pareto_front": [],
        "dsr":          float("nan"),
        "mtrl":         {"mtrl_days": float("inf"), "mtrl_months": float("inf")},
        "oos_piece":    None,
        "oos_tlog":     None,
        "study":        None,
        "output":       "",
        "error":        None,
    }

    try:

        study        = None
        best_params  = {}
        pareto_front = []
        dsr          = float("nan")
        run_strat    = strat

        if use_optimizer:
            from src.validation.optimizer import OptunaOptimizer
            opt = OptunaOptimizer(
                strategy_instance=strat,
                shared_data=is_shared,
                filter_settings=filter_settings,
                n_trials=n_trials,
                objective=objective,
                pareto_select=pareto_select,
            )
            best_params, best_val, pareto_front, study, dsr = opt.optimize()
            pareto_front = pareto_front or []

            if best_params:
                dsr_str = f"{dsr:.2f}" if np.isfinite(dsr) else "n/a"
                if is_pareto and pareto_front:
                    sel = next(p for p in pareto_front if p["params"] == best_params)
                    buf.write(f"      {strat.name}  Sharpe {sel['sharpe']:+.2f}  DD {sel['max_dd']:.1f}%  DSR {dsr_str}\n")
                else:
                    buf.write(f"      {strat.name}  {objective} {best_val:+.2f}  DSR {dsr_str}\n")
                run_strat = strat.clone(best_params)
            else:
                buf.write(f"      {strat.name}  kein valider Trial\n")

        is_result = run_strat.run_strategy(is_shared, filter_settings)
        is_m      = compute_metrics(is_result.equity_df, pcol)
        mtrl      = _compute_mtrl_worker(is_m.get("sharpe", 0.0) if is_m else 0.0, is_result.trade_log)

        oos_strat = run_strat
        if kelly_fraction > 0:
            from src.risk.kelly import KellySizer
            kelly   = KellySizer(fraction=kelly_fraction)
            kelly_f = kelly.compute(is_result.trade_log)
            if kelly_f is not None:
                info = kelly.describe(is_result.trade_log)
                buf.write(
                    f"      {strat.name}  Kelly {info['fraction_label']}:  "
                    f"WR={info['win_rate']:.1%}  b={info['win_loss_ratio']:.2f}  "
                    f"f*={info['f_star']:.3f}  → risk={kelly_f:.3f} "
                    f"(war: {strat.risk_percent:.3f})\n"
                )
                oos_strat = run_strat.clone(best_params, override_risk_percent=kelly_f)

        oos_result = oos_strat.run_strategy(oos_shared, filter_settings)
        oos_m      = compute_metrics(oos_result.equity_df, pcol)

        oos_piece = None
        oos_res   = oos_result.equity_df.filter(pl.col(pcol).is_not_null())
        if oos_res.height > 0:
            oos_piece = (oos_res["t"].to_numpy(), oos_res[pcol].to_numpy())

        # Trade log mit split_id und absoluten Timestamps
        oos_tlog = None
        tlog = oos_result.trade_log if oos_result.trade_log.height > 0 else None
        if tlog is not None and "t" in oos_shared.columns:
            t_arr = oos_shared["t"].to_numpy()
            n     = len(t_arr)

            def _safe_ts(idx_series: pl.Series) -> pl.Series:
                idxs = idx_series.cast(pl.Int64).to_numpy().clip(0, n - 1)
                return pl.Series(t_arr[idxs])

            oos_tlog = (
                tlog
                .with_columns([
                    pl.lit(split_idx + 1).cast(pl.Int32).alias("split_id"),
                    _safe_ts(tlog["entry_idx"]).alias("entry_t"),
                    _safe_ts(tlog["exit_idx"]).alias("exit_t"),
                ])
            )

        return {
            "split_idx":    split_idx,
            "key":          key,
            "is_m":         is_m,
            "oos_m":        oos_m,
            "best_p":       best_params or {},
            "pareto_front": pareto_front,
            "dsr":          dsr,
            "mtrl":         mtrl,
            "oos_piece":    oos_piece,
            "oos_tlog":     oos_tlog,
            "study":        study,
            "output":       buf.getvalue(),
            "error":        None,
        }

    except Exception as e:
        _log.error(
            "[WFO] Split %d / '%s' fehlgeschlagen: %s",
            split_idx + 1, strat.name, e, exc_info=True,
        )
        err_msg = f"      [FEHLER] Split {split_idx + 1} / '{strat.name}': {e}\n"
        result          = dict(_empty_result)
        result["output"] = buf.getvalue() + err_msg
        result["error"]  = str(e)
        return result


# ── Orchestrator ──────────────────────────────────────────────────────────────

class WalkForwardOrchestrator:
    """
    Walk-Forward Validierung (WFO).

    Teilt den Zeitraum in N gleich große Blöcke. Jeder Block hat eine
    In-Sample (IS) und eine Out-of-Sample (OOS) Periode. Strategien werden
    auf IS-Daten optimiert, OOS-Ergebnisse werden zur ehrlichen Equity-Kurve
    zusammengenäht.

    Parallelisierung: alle (Split × Strategie)-Kombinationen laufen als
    flache Task-Liste über einen ThreadPoolExecutor (Größe: inner_workers,
    vom Aufrufer budgetiert). Polars/Numba geben die GIL während der
    eigentlichen Rechenarbeit frei — echte Parallelität ohne Fork-Risiko,
    DataFrames werden direkt als Task-Argumente übergeben (ein Adressraum,
    kein Pickling nötig).
    """

    def __init__(
        self,
        raw_data: pl.DataFrame,
        strategies: list,
        filter_settings: dict,
        wfo_config: dict,
        optimizer_config: dict | None = None,
        shared_data: pl.DataFrame | None = None,
        sessions: list[str] | None = None,
        inner_workers: int = 1,
    ):
        self.raw_data         = raw_data
        self.strategies       = strategies
        self.filter_settings  = filter_settings
        self.n_splits         = wfo_config["splits"]
        self.train_ratio      = wfo_config["train_ratio"]
        self.holdout_ratio    = wfo_config.get("holdout_ratio", 0.0)
        self.holdout_seed     = wfo_config.get("holdout_seed",  42)
        self.n_seeds          = wfo_config.get("n_seeds",       0)
        self.optimizer_config = optimizer_config
        self.shared_data      = shared_data
        self.sessions         = sessions
        self.inner_workers    = max(1, inner_workers)

        kelly_fraction = wfo_config.get("kelly_fraction", 0.0)
        if kelly_fraction > 0:
            from src.risk.kelly import KellySizer
            self._kelly = KellySizer(fraction=kelly_fraction)
        else:
            self._kelly = None

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _split_periods(self) -> list[dict]:
        import random
        start = datetime.fromisoformat(self.filter_settings["start_date"]).replace(tzinfo=None)
        end   = datetime.fromisoformat(self.filter_settings["end_date"]).replace(tzinfo=None)
        total = (end - start).total_seconds()
        block = total / self.n_splits
        train = block * self.train_ratio
        hold  = block * self.holdout_ratio
        splits = []
        for i in range(self.n_splits):
            b0 = start + timedelta(seconds=i * block)
            if self.holdout_ratio > 0:
                # Holdout window: random position within [train, block - hold]
                rng    = random.Random(self.holdout_seed + i)
                offset = rng.uniform(train, block - hold)
                h_start = b0 + timedelta(seconds=offset)
                h_end   = h_start + timedelta(seconds=hold)
            else:
                h_start = b0 + timedelta(seconds=block)
                h_end   = b0 + timedelta(seconds=block)
            splits.append({
                "is":      (b0, b0 + timedelta(seconds=train)),
                "oos":     (b0 + timedelta(seconds=train), b0 + timedelta(seconds=block)),
                "holdout": (h_start, h_end),
            })
        return splits

    @staticmethod
    def _filter_df(df: pl.DataFrame, start: datetime, end: datetime) -> pl.DataFrame:
        return df.filter((pl.col("t") >= start) & (pl.col("t") < end))

    @staticmethod
    def _filter_df_exclude(
        df: pl.DataFrame,
        start: datetime,
        end: datetime,
        excl_start: datetime,
        excl_end: datetime,
    ) -> pl.DataFrame:
        """Like _filter_df but removes the [excl_start, excl_end) window (holdout)."""
        return df.filter(
            (pl.col("t") >= start) & (pl.col("t") < end) &
            ~((pl.col("t") >= excl_start) & (pl.col("t") < excl_end))
        )

    def _make_optimized_strategy(self, strat, best_params: dict, risk_percent: float | None = None):
        return strat.clone(best_params, override_risk_percent=risk_percent)

    # ── Main run ──────────────────────────────────────────────────────────────

    def run(self) -> dict:
        use_optimizer = bool(self.optimizer_config)
        n_trials      = self.optimizer_config.get("n_trials",       50)            if use_optimizer else 0
        objective     = self.optimizer_config.get("objective",      "sharpe")      if use_optimizer else ""
        pareto_select = self.optimizer_config.get("pareto_select",  "best_calmar") if use_optimizer else "best_calmar"
        is_pareto     = objective == "pareto"

        strat_names = " + ".join(s.name for s in self.strategies)
        is_pct   = int(self.train_ratio * 100)
        hold_pct = int(self.holdout_ratio * 100)
        oos_pct  = 100 - is_pct - hold_pct
        hold_str = f"  Holdout {hold_pct}%" if hold_pct > 0 else ""
        print(f"\n  Walk-Forward  {strat_names}\t{self.n_splits} Splits\t{is_pct}/{oos_pct}{hold_str}")

        kelly_fraction = self._kelly.fraction if self._kelly else 0.0

        split_periods, split_shared = self._prepare_splits()

        pareto_fronts = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}
        split_studies = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}

        if not split_periods:
            msg = (
                "[WFO] Kein einziger Split hatte genug Daten — WFO abgebrochen.\n"
                "  Ursache: Zeitraum zu kurz oder splits-Wert in config.yaml zu hoch."
            )
            _log.warning(msg)
            print(f"\n  Walk-Forward  —  {msg.splitlines()[0]}")
            return {
                "splits": [], "oos_equity": {}, "degradation": {},
                "aggregated_params": {}, "pareto_fronts": pareto_fronts,
                "is_pareto": is_pareto, "split_studies": split_studies,
                "oos_trade_logs": {},
            }

        all_results = self._execute_tasks(
            split_periods, split_shared,
            use_optimizer, n_trials, objective, pareto_select, is_pareto, kelly_fraction,
        )
        split_stats, oos_pieces, oos_trade_logs, pareto_fronts, split_studies = \
            self._aggregate_split_results(split_periods, all_results, pareto_fronts, split_studies)

        # Warnung wenn alle Splits Fehler hatten oder 0 OOS-Trades produziert haben
        strat_keys = [s.pnl_col.removeprefix("pnl_") for s in self.strategies]
        total_oos_trades = sum(
            s["oos_metrics"].get(k, {}).get("n_trades", 0)
            for s in split_stats
            for k in strat_keys
        )
        if total_oos_trades == 0:
            _log.warning(
                "[WFO] Alle %d Splits abgeschlossen, aber 0 OOS-Trades — "
                "Parameter oder Zeitraum prüfen.", len(split_stats),
            )
            print("  Walk-Forward  ⚠  0 OOS-Trades über alle Splits — Ergebnisse nicht valide.")

        degradation_map   = self._build_degradation_report(split_stats)
        aggregated_params = self._aggregate_param_statistics(split_stats)
        oos_equity        = self._stitch_oos_equity(oos_pieces)
        combined_oos_tlogs = self._combine_oos_trade_logs(oos_trade_logs)

        return {
            "splits":            split_stats,
            "oos_equity":        oos_equity,
            "degradation":       degradation_map,
            "aggregated_params": aggregated_params,
            "pareto_fronts":     pareto_fronts,
            "is_pareto":         is_pareto,
            "split_studies":     split_studies,
            "oos_trade_logs":    combined_oos_tlogs,
            "holdout_ratio":     self.holdout_ratio,
            "holdout_seed":      self.holdout_seed,
        }

    # ── run() Teilschritte ────────────────────────────────────────────────────

    def _prepare_splits(self) -> tuple[list[dict], dict[int, tuple]]:
        """
        Phase 1: schneidet jeden Split in IS/OOS (abzüglich Holdout) und
        berechnet die geteilten Features einmal pro Split.

        Splits mit zu wenig Daten (< 10 Kerzen IS oder OOS) werden übersprungen
        und geloggt statt die ganze WFO abzubrechen.

        Returns:
            split_periods: [{"idx": i, "sp": split_dict}, ...] — nur valide Splits
            split_shared:  {split_idx: (is_shared_df, oos_shared_df)}
        """
        splits = self._split_periods()
        split_periods: list[dict] = []
        split_shared:  dict[int, tuple] = {}

        for i, sp in enumerate(splits):
            is_start,   is_end   = sp["is"]
            oos_start,  oos_end  = sp["oos"]
            hold_start, hold_end = sp["holdout"]

            is_df  = self._filter_df(self.raw_data, is_start, is_end)
            oos_df = self._filter_df_exclude(self.raw_data, oos_start, oos_end, hold_start, hold_end)

            if is_df.height < 10 or oos_df.height < 10:
                msg = (
                    f"[WFO] Split {i+1}/{self.n_splits} übersprungen — "
                    f"zu wenig Daten (IS={is_df.height}, OOS={oos_df.height} Kerzen). "
                    f"splits-Wert in config.yaml reduzieren oder Zeitraum vergrößern."
                )
                _log.warning(msg)
                continue

            if self.shared_data is not None:
                is_shared  = self._filter_df(self.shared_data, is_start, is_end)
                oos_shared = self._filter_df_exclude(self.shared_data, oos_start, oos_end, hold_start, hold_end)
            else:
                from src.core.pipeline.runner import Pipeline
                is_shared  = Pipeline._precompute_shared_features(is_df,  self.sessions)
                oos_shared = Pipeline._precompute_shared_features(oos_df, self.sessions)

            split_periods.append({"idx": i, "sp": sp})
            split_shared[i] = (is_shared, oos_shared)

        return split_periods, split_shared

    def _execute_tasks(
        self,
        split_periods: list[dict],
        split_shared: dict[int, tuple],
        use_optimizer: bool,
        n_trials: int,
        objective: str,
        pareto_select: str,
        is_pareto: bool,
        kelly_fraction: float,
    ) -> list[dict]:
        """
        Phase 2: flache (Split × Strategie)-Task-Liste, ein Thread-Pool.

        Splits sind unabhängig (fixer kelly_fraction, is/oos_shared aus festen
        Zeitgrenzen) — sicher parallelisierbar. `_run_strategy_task()` ist
        bewusst eine Modul-Funktion ohne Klassenzugriff (Thread-Sicherheit).
        """
        tasks = [
            (entry["idx"], strat, *split_shared[entry["idx"]], self.filter_settings,
             use_optimizer, n_trials, objective, pareto_select, is_pareto, kelly_fraction)
            for entry in split_periods
            for strat in self.strategies
        ]

        _BAR = "  {desc:<12}  {bar}  {n}/{total}"
        if self.inner_workers > 1 and tasks:
            with ThreadPoolExecutor(max_workers=self.inner_workers) as ex:
                return list(_tqdm(
                    ex.map(_run_strategy_task, tasks), total=len(tasks),
                    desc="WFO", ncols=60, bar_format=_BAR, leave=True,
                ))
        return [
            _run_strategy_task(t) for t in
            _tqdm(tasks, desc="WFO", ncols=60, bar_format=_BAR, leave=True)
        ]

    def _aggregate_split_results(
        self,
        split_periods: list[dict],
        all_results: list[dict],
        pareto_fronts: dict[str, list],
        split_studies: dict[str, list],
    ) -> tuple[list[dict], dict[str, list], dict[str, list], dict[str, list], dict[str, list]]:
        """
        Phase 3: gruppiert die flache Ergebnisliste zurück nach Split und baut
        split_stats sowie die über alle Splits akkumulierten oos_pieces/
        oos_trade_logs/pareto_fronts/split_studies.

        Reihenfolge: `split_periods` wird chronologisch durchlaufen (nicht
        `all_results` direkt) — ThreadPoolExecutor.map() erhält zwar die
        Submission-Reihenfolge, aber so bleibt das ein expliziter, geprüfter
        Vertrag statt einer impliziten Annahme (siehe Test
        test_parallel_wfo_matches_serial_wfo_and_preserves_split_order).
        """
        oos_pieces     = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}
        oos_trade_logs = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}
        split_stats    = []

        results_by_split: dict[int, list[dict]] = {}
        for r in all_results:
            results_by_split.setdefault(r["split_idx"], []).append(r)

        for entry in split_periods:
            i  = entry["idx"]
            sp = entry["sp"]
            is_start,   is_end   = sp["is"]
            oos_start,  oos_end  = sp["oos"]
            hold_start, hold_end = sp["holdout"]
            task_results = results_by_split.get(i, [])

            is_m         = {}
            oos_m        = {}
            best_p_map   = {}
            split_fronts = {}
            dsr_map      = {}
            mtrl_map     = {}

            failed_tasks = [r for r in task_results if r.get("error")]
            for r in failed_tasks:
                _log.warning(
                    "[WFO] Split %d / '%s' mit Fehler: %s",
                    r["split_idx"] + 1, r["key"], r["error"],
                )

            for r in task_results:
                if r.get("error"):
                    continue
                key = r["key"]
                is_m[key]         = r["is_m"]
                oos_m[key]        = r["oos_m"]
                best_p_map[key]   = r["best_p"]
                split_fronts[key] = r["pareto_front"]
                dsr_map[key]      = r["dsr"]
                mtrl_map[key]     = r["mtrl"]
                if r["oos_piece"] is not None:
                    oos_pieces[key].append(r["oos_piece"])
                if r.get("oos_tlog") is not None:
                    oos_trade_logs[key].append(r["oos_tlog"])
                if r["study"] is not None:
                    split_studies[key].append(r["study"])

            split_stats.append({
                "split":          i + 1,
                "is_period":      (is_start.date().isoformat(),   is_end.date().isoformat()),
                "oos_period":     (oos_start.date().isoformat(),  oos_end.date().isoformat()),
                "holdout_period": (hold_start.date().isoformat(), hold_end.date().isoformat()) if self.holdout_ratio > 0 else None,
                "is_metrics":     is_m,
                "oos_metrics":    oos_m,
                "best_params":    best_p_map,
                "pareto_front":   split_fronts,
                "dsr":            dsr_map,
                "mtrl":           mtrl_map,
            })
            for key, front in split_fronts.items():
                if front:
                    pareto_fronts[key].append(front)

        return split_stats, oos_pieces, oos_trade_logs, pareto_fronts, split_studies

    @staticmethod
    def _combine_oos_trade_logs(oos_trade_logs: dict[str, list]) -> dict:
        """
        Phase 4 (Teil): fasst die Trade-Logs aller Splits pro Strategie zu
        einem sortierten DataFrame zusammen. Spalten die nicht in jedem
        Split-Log vorkommen werden mit dem Dtype aus dem ersten Log das sie
        enthält aufgefüllt, bevor concat() läuft (sonst Dtype-Mismatch bei
        z.B. optionalen Kelly-Spalten).
        """
        combined = {}
        for key, logs in oos_trade_logs.items():
            if not logs:
                continue
            col_dtype: dict = {}
            for log in logs:
                for col, dtype in zip(log.columns, log.dtypes):
                    if col not in col_dtype:
                        col_dtype[col] = dtype
            all_cols = sorted(col_dtype)
            normalized = [
                log.with_columns([
                    pl.lit(None).cast(col_dtype[c]).alias(c)
                    for c in all_cols if c not in log.columns
                ]).select(all_cols)
                for log in logs
            ]
            combined[key] = pl.concat(normalized).sort("entry_idx")
        return combined

    # ── Post-processing ───────────────────────────────────────────────────────

    def _compute_mtrl_stats(self, is_sharpe: float, trade_log: pl.DataFrame) -> dict:
        return _compute_mtrl_worker(is_sharpe, trade_log)

    def _build_degradation_report(self, split_stats: list) -> dict:
        degradation_map = {}
        for strat in self.strategies:
            key         = strat.pnl_col.removeprefix("pnl_")
            is_sharpes  = [s["is_metrics"].get(key,  {}).get("sharpe", 0) for s in split_stats]
            oos_sharpes = [s["oos_metrics"].get(key, {}).get("sharpe", 0) for s in split_stats]
            mean_is     = float(np.mean(is_sharpes))  if is_sharpes  else 0.0
            mean_oos    = float(np.mean(oos_sharpes)) if oos_sharpes else 0.0
            deg         = mean_is / mean_oos if mean_oos > 0 else float("inf")
            deg_str     = f"{deg:.2f}x" if np.isfinite(deg) else "n/a"
            label       = "robust" if deg < 1.5 else ("überangepasst" if mean_oos > 0 else "kein OOS-Profit")
            dsrs        = [s["dsr"].get(key, float("nan")) for s in split_stats]
            valid_dsrs  = [d for d in dsrs if np.isfinite(d)]
            mean_dsr    = float(np.mean(valid_dsrs)) if valid_dsrs else float("nan")
            dsr_str     = f"{mean_dsr:.2f}" if np.isfinite(mean_dsr) else "n/a"
            degradation_map[key] = deg
            name_t = strat.name[:12]
            print(f"    {name_t:<12}  IS {mean_is:+.2f}  OOS {mean_oos:+.2f}  Deg {deg_str}  [{label}]")
        return degradation_map

    def _aggregate_param_statistics(self, split_stats: list) -> dict:
        aggregated_params = {}
        for strat in self.strategies:
            key = strat.pnl_col.removeprefix("pnl_")
            param_values: dict[str, list] = {}
            for s in split_stats:
                for pname, pval in (s.get("best_params", {}).get(key) or {}).items():
                    param_values.setdefault(pname, []).append(pval)
            if not param_values:
                continue
            rec       = {}
            stability = {}
            for pname, vals in param_values.items():
                try:
                    arr = np.array(vals, dtype=float)
                except (ValueError, TypeError):
                    from collections import Counter
                    most_common = Counter(vals).most_common(1)[0][0]
                    rec[pname]       = most_common
                    stability[pname] = round(sum(v == most_common for v in vals) / len(vals), 3)
                    continue
                med      = float(np.median(arr))
                std      = float(np.std(arr))
                mean_abs = abs(float(np.mean(arr)))
                cv       = (std / mean_abs) if mean_abs > 1e-9 else 0.0
                stability[pname] = max(0.0, round(1.0 - cv, 3))
                rec[pname] = int(round(med)) if all(float(v) == int(v) for v in vals) else round(med, 4)
            aggregated_params[key] = {"values": rec, "stability": stability}
            if rec:
                name_t  = strat.name[:12]
                rec_str = "\t".join(
                    f"{k}={v}(s={stability.get(k, 0):.2f})"
                    for k, v in rec.items()
                )
                print(f"    {name_t:<12}  {rec_str}")
        return aggregated_params

    def _stitch_oos_equity(self, oos_pieces: dict) -> dict:
        oos_equity = {}
        for strat in self.strategies:
            key    = strat.pnl_col.removeprefix("pnl_")
            pieces = oos_pieces[key]
            if not pieces:
                continue
            t_arrays   = []
            pnl_arrays = []
            current    = float(strat.initial_balance)
            for t_arr, pnl_arr in pieces:
                shifted = current + (pnl_arr - pnl_arr[0])
                t_arrays.append(t_arr)
                pnl_arrays.append(shifted)
                current = float(shifted[-1])
            oos_equity[key] = {
                "t":   np.concatenate(t_arrays),
                "pnl": np.concatenate(pnl_arrays),
            }
        return oos_equity

    # ── Holdout & Multi-Seed ──────────────────────────────────────────────────

    def run_holdout(self, wfo_result: dict) -> dict:
        """
        Evaluiert die gesperrten Holdout-Slices mit den eingesperrten Best-Params.

        Nur einmal aufrufen — nach endgültigem Einfrieren der Strategie-Parameter.
        Wer diese Methode iterativ während der Entwicklung aufruft, macht Holdout zu OOS.
        """
        if not self.holdout_ratio:
            return {"error": "holdout_ratio == 0 — kein Holdout konfiguriert."}

        splits      = self._split_periods()
        split_stats = wfo_result.get("splits", [])
        if len(splits) != len(split_stats):
            return {"error": "splits-Länge stimmt nicht mit wfo_result überein — andere Config?"}

        holdout_pieces     = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}
        holdout_trade_logs = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}

        for sp, ss in zip(splits, split_stats):
            hold_start, hold_end = sp["holdout"]
            hold_df = self._filter_df(self.raw_data, hold_start, hold_end)
            if hold_df.height < 10:
                continue
            best_p_map = ss.get("best_params", {})
            for strat in self.strategies:
                key       = strat.pnl_col.removeprefix("pnl_")
                opt_strat = self._make_optimized_strategy(strat, best_p_map.get(key) or {})
                try:
                    piece, tlog, _ = opt_strat.run_strategy(hold_df)
                except Exception as e:
                    _log.warning("[WFO Holdout] Split fehlgeschlagen: %s", e)
                    continue
                if piece is not None:
                    holdout_pieces[key].append(piece)
                if tlog is not None:
                    holdout_trade_logs[key].append(tlog)

        return {
            "holdout_equity":     self._stitch_oos_equity(holdout_pieces),
            "holdout_trade_logs": holdout_trade_logs,
        }

    def run_multi_seed(self) -> dict:
        """
        Läuft WFO n_seeds mal mit verschiedenen holdout_seeds.

        Gibt Verteilung der OOS-Kennzahlen zurück (p10 / median / p90) statt eines
        einzelnen Punktwerts. Sinnvoll ab n_seeds >= 5.
        """
        if self.n_seeds < 2:
            return self.run()

        original_seed = self.holdout_seed
        all_results   = []
        for i in range(self.n_seeds):
            self.holdout_seed = original_seed + i * 1000
            all_results.append(self.run())
        self.holdout_seed = original_seed

        keys = [s.pnl_col.removeprefix("pnl_") for s in self.strategies]
        distribution: dict[str, dict] = {}
        metric_keys = ("sharpe", "sortino", "max_dd", "calmar")
        for key in keys:
            dist: dict[str, float] = {}
            for mk in metric_keys:
                vals = [
                    r["oos_equity"].get(key, {}).get(mk, float("nan"))
                    for r in all_results
                ]
                vals = [v for v in vals if np.isfinite(v)]
                if vals:
                    dist[f"{mk}_p10"]    = float(np.percentile(vals, 10))
                    dist[f"{mk}_median"] = float(np.median(vals))
                    dist[f"{mk}_p90"]    = float(np.percentile(vals, 90))
            dist["n_seeds"] = self.n_seeds
            distribution[key] = dist

        return {"distribution": distribution, "seed_results": all_results}
