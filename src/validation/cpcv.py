"""
cpcv.py — Combinatorial Purged Cross-Validation (CPCV)

Lopez de Prado, Advances in Financial ML, Chapter 12.

Unterschied zu WFO + PBO:
  WFO:  sequentielle IS/OOS-Splits → ein OOS-Sharpe pro Split
  PBO:  nutzt WFO-Splits um Overfitting-Wahrscheinlichkeit zu schätzen (keine neuen Runs)
  CPCV: C(N, k) frische Backtest-Kombinationen — jede Kerze erscheint in OOS
        genau C(N-1, k-1) mal → echte Verteilung der OOS-Sharpes

Algorithmus:
  1. Daten in N gleich große Gruppen (Candle-Indizes, keine Timestamps)
  2. Alle C(N, k) Kombinationen — jede = IS-Gruppen-Set, Rest = OOS
  3. Pro Kombination:
       IS-DF  = Union der IS-Gruppen, purge_gap Candles vor jedem OOS-Start entfernt
       OOS-DF = Union der OOS-Gruppen (kein Purging auf OOS-Seite)
       Strategie mit Default-Params auf IS, dann OOS evaluieren
       OOS-Sharpe aufzeichnen
  4. Verteilung der OOS-Sharpes: P(>0), Median, p5/p95-Band

Config:
  validation:
    cpcv:
      enabled: false      # opt-in — C(6,2)=15 Runs pro Strategie
      n_groups:  6        # N
      k_test:    2        # k — OOS-Gruppen pro Kombination
      purge_gap: 10       # Candles an IS/OOS-Grenze entfernt
      max_workers: null
"""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm as _tqdm

import numpy as np
import polars as pl

from src.analytics.metrics import compute_metrics
from src.core.log import get_logger

_log = get_logger("pipeline.cpcv")

# Shared group DataFrames — populated in parent before fork → workers inherit via COW.
# Keys: "group_0" .. "group_{N-1}"
_CPCV_SHARED: dict[str, pl.DataFrame] = {}


def _worker_init() -> None:
    os.environ["POLARS_MAX_THREADS"] = "2"


def _cpcv_worker(args: tuple) -> dict:
    """
    Module-level worker für ProcessPoolExecutor (fork-safe).
    Liest Gruppen aus _CPCV_SHARED (fork-vererbt per COW, kein Pickle-Overhead).

    Args:
        args: (combo_idx, is_group_indices, group_boundaries, purge_gap, strat, filter_settings)

    Returns:
        {combo_idx, key, oos_sharpe, oos_tlog, error}
    """
    (combo_idx, is_group_indices, group_boundaries, purge_gap, strat, _filter) = args

    n_groups   = len(group_boundaries)
    all_indices = set(range(n_groups))
    oos_indices = sorted(all_indices - set(is_group_indices))
    key         = strat.pnl_col.removeprefix("pnl_")

    _empty = {
        "combo_idx":  combo_idx,
        "key":        key,
        "oos_sharpe": float("nan"),
        "oos_tlog":   None,
        "error":      None,
    }

    try:
        # ── Assemble IS and OOS DataFrames ────────────────────────────────────
        is_parts  = [_CPCV_SHARED[f"group_{i}"] for i in is_group_indices]
        oos_parts = [_CPCV_SHARED[f"group_{i}"] for i in oos_indices]

        if not is_parts or not oos_parts:
            return {**_empty, "error": "Leere IS oder OOS-Gruppe"}

        is_df  = pl.concat(is_parts)
        oos_df = pl.concat(oos_parts)

        # ── Purging: IS-Zeilen nahe OOS-Gruppen-Starts entfernen ─────────────
        if purge_gap > 0:
            oos_starts = [group_boundaries[i][0] for i in oos_indices]
            is_df = _purge_is_df(is_df, oos_starts, purge_gap)

        if is_df.height < 50 or oos_df.height < 10:
            return {**_empty, "error": f"Zu wenig Daten nach Purge: IS={is_df.height}, OOS={oos_df.height}"}

        # ── Strategie auf IS ausführen (fixed Default-Params) ─────────────────
        is_result  = strat.run_strategy(is_df, {})
        oos_result = strat.run_strategy(oos_df, {})

        pcol   = strat.pnl_col
        oos_m  = compute_metrics(oos_result.equity_df, pcol)
        sharpe = oos_m.get("sharpe", float("nan")) if oos_m else float("nan")

        # ── OOS Trade-Log mit Timestamps anreichern ────────────────────────────
        oos_tlog = None
        tlog = oos_result.trade_log
        if tlog is not None and tlog.height > 0 and "t" in oos_df.columns:
            t_arr = oos_df["t"].to_numpy()
            n_t   = len(t_arr)

            def _safe_ts(idx_series: pl.Series) -> pl.Series:
                idxs = idx_series.cast(pl.Int64).to_numpy().clip(0, n_t - 1)
                return pl.Series(t_arr[idxs])

            oos_tlog = tlog.with_columns([
                pl.lit(combo_idx).cast(pl.Int32).alias("combo_id"),
                _safe_ts(tlog["entry_idx"]).alias("entry_t"),
                _safe_ts(tlog["exit_idx"]).alias("exit_t"),
            ])

        return {
            "combo_idx":  combo_idx,
            "key":        key,
            "oos_sharpe": float(sharpe) if np.isfinite(sharpe) else float("nan"),
            "oos_tlog":   oos_tlog,
            "error":      None,
        }

    except Exception as exc:
        _log.error("[CPCV] Combo %d / '%s' fehlgeschlagen: %s", combo_idx, key, exc, exc_info=True)
        return {**_empty, "error": str(exc)}


def _purge_is_df(
    is_df: pl.DataFrame,
    oos_starts: list[int],
    purge_gap: int,
) -> pl.DataFrame:
    """
    Entfernt IS-Zeilen deren _row_idx innerhalb von purge_gap Candles vor einem
    OOS-Gruppen-Start liegt.

    Verhindert Look-Ahead-Bias: IS-Samples die zeitlich zu nah am OOS-Beginn
    liegen teilen Indikator-Lookback-Fenster mit OOS-Samples.
    """
    if "_row_idx" not in is_df.columns or not oos_starts:
        return is_df

    # Baue eine Maske: True = behalten
    keep_expr = pl.lit(True)
    for oos_start in oos_starts:
        near = (
            (pl.col("_row_idx") >= (oos_start - purge_gap))
            & (pl.col("_row_idx") < oos_start)
        )
        keep_expr = keep_expr & ~near

    return is_df.filter(keep_expr)


class CPCVOrchestrator:
    """
    Combinatorial Purged Cross-Validation.

    Läuft C(n_groups, k_test) Backtest-Kombinationen und liefert eine
    Verteilung der OOS-Sharpe-Ratios anstatt eines einzelnen Punktschätzers.

    Args:
        raw_data:       Vollständiger L2-DataFrame (shared features, already collected)
        strategies:     Liste von ValidationTarget-Instanzen (normalerweise 1 Strategie)
        filter_settings: Filter-Dict (wird an run_strategy weitergegeben)
        cpcv_config:    Dict mit n_groups, k_test, purge_gap, max_workers
    """

    def __init__(
        self,
        raw_data: pl.DataFrame,
        strategies: list,
        filter_settings: dict,
        cpcv_config: dict,
    ) -> None:
        self._data           = raw_data
        self._strategies     = strategies
        self._filter         = filter_settings
        self._n_groups       = int(cpcv_config.get("n_groups",    6))
        self._k_test         = int(cpcv_config.get("k_test",      2))
        self._purge_gap      = int(cpcv_config.get("purge_gap",   10))
        self._max_workers    = cpcv_config.get("max_workers", None)

        if self._k_test >= self._n_groups:
            raise ValueError(
                f"k_test ({self._k_test}) muss kleiner als n_groups ({self._n_groups}) sein."
            )

    def run(self) -> dict:
        """
        Führt alle C(n_groups, k_test) Kombinationen aus.

        Rückgabe:
        {
          "n_groups":       int,
          "k_test":         int,
          "n_combinations": int,
          "results": {
            strategy_key: {
              "oos_sharpes":       np.ndarray,
              "p_positive_sharpe": float,
              "mean_oos_sharpe":   float,
              "std_oos_sharpe":    float,
              "pct5_sharpe":       float,
              "pct25_sharpe":      float,
              "pct75_sharpe":      float,
              "pct95_sharpe":      float,
              "combined_oos_tlog": pl.DataFrame | None,
              "n_valid":           int,
              "n_errors":          int,
            }
          }
        }
        """
        n      = len(self._data)
        groups = self._make_groups(n)
        combos = list(itertools.combinations(range(self._n_groups), self._n_groups - self._k_test))
        n_combos = len(combos)

        _log.info(
            "[CPCV] N=%d  k=%d  C(%d,%d)=%d Kombinationen  purge_gap=%d",
            self._n_groups, self._k_test, self._n_groups, self._n_groups - self._k_test,
            n_combos, self._purge_gap,
        )

        # ── Gruppen-DataFrames in _CPCV_SHARED laden (COW nach fork) ──────────
        global _CPCV_SHARED
        _CPCV_SHARED.clear()

        # Zeilen-Index Spalte hinzufügen (für Purging)
        data_with_idx = self._data.with_row_index("_row_idx")

        group_boundaries: list[tuple[int, int]] = []
        for i, (start, end) in enumerate(groups):
            group_df = data_with_idx.slice(start, end - start)
            _CPCV_SHARED[f"group_{i}"] = group_df
            group_boundaries.append((start, end))

        # ── Worker-Tasks aufbauen ──────────────────────────────────────────────
        tasks = []
        for combo_idx, is_group_indices in enumerate(combos):
            for strat in self._strategies:
                tasks.append((
                    combo_idx,
                    list(is_group_indices),
                    group_boundaries,
                    self._purge_gap,
                    strat,
                    self._filter,
                ))

        cpu_count    = os.cpu_count() or 2
        max_workers  = self._max_workers or max(1, cpu_count // 2)
        max_workers  = min(max_workers, len(tasks))

        # ── Parallel ausführen ────────────────────────────────────────────────
        raw_results: list[dict] = []
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_worker_init,
            mp_context=__import__("multiprocessing").get_context("fork"),
        ) as pool:
            futures = {pool.submit(_cpcv_worker, t): t for t in tasks}
            _bar = "  {desc:<12}  {bar}  {n}/{total}"
            for fut in _tqdm(as_completed(futures), total=len(futures), desc="CPCV",
                             ncols=60, bar_format=_bar, leave=True):
                try:
                    raw_results.append(fut.result())
                except Exception as exc:
                    _log.error("[CPCV] Worker exception: %s", exc, exc_info=True)
                    raw_results.append({"combo_idx": -1, "key": "?", "oos_sharpe": float("nan"),
                                        "oos_tlog": None, "error": str(exc)})

        _CPCV_SHARED.clear()

        # ── Ergebnisse aggregieren ────────────────────────────────────────────
        results: dict[str, dict] = {}
        for strat in self._strategies:
            key = strat.pnl_col.removeprefix("pnl_")
            strat_results = [r for r in raw_results if r.get("key") == key]

            sharpes    = [r["oos_sharpe"] for r in strat_results if np.isfinite(r.get("oos_sharpe", float("nan")))]
            n_valid    = len(sharpes)
            n_errors   = len(strat_results) - n_valid
            sharpe_arr = np.array(sharpes) if sharpes else np.array([float("nan")])

            tlog_parts = [r["oos_tlog"] for r in strat_results if r.get("oos_tlog") is not None]
            combined_tlog: pl.DataFrame | None = None
            if tlog_parts:
                try:
                    combined_tlog = (
                        pl.concat(tlog_parts)
                        .sort("combo_id", "entry_idx")
                    )
                except Exception:
                    combined_tlog = None

            p_positive = float(np.mean(sharpe_arr > 0)) if n_valid > 0 else float("nan")

            results[key] = {
                "oos_sharpes":       sharpe_arr,
                "p_positive_sharpe": p_positive,
                "mean_oos_sharpe":   float(np.nanmean(sharpe_arr)),
                "std_oos_sharpe":    float(np.nanstd(sharpe_arr)) if n_valid > 1 else float("nan"),
                "pct5_sharpe":       float(np.nanpercentile(sharpe_arr, 5))  if n_valid > 0 else float("nan"),
                "pct25_sharpe":      float(np.nanpercentile(sharpe_arr, 25)) if n_valid > 0 else float("nan"),
                "pct75_sharpe":      float(np.nanpercentile(sharpe_arr, 75)) if n_valid > 0 else float("nan"),
                "pct95_sharpe":      float(np.nanpercentile(sharpe_arr, 95)) if n_valid > 0 else float("nan"),
                "combined_oos_tlog": combined_tlog,
                "n_valid":           n_valid,
                "n_errors":          n_errors,
            }

            mean_s = results[key]["mean_oos_sharpe"]
            ppos   = results[key]["p_positive_sharpe"]
            p5     = results[key]["pct5_sharpe"]
            p95    = results[key]["pct95_sharpe"]
            _log.info(
                "[CPCV] '%s'  %d/%d gültig  mean=%.2f  P(>0)=%.0f%%  [%.2f, %.2f]",
                key, n_valid, len(strat_results), mean_s, ppos * 100, p5, p95,
            )
            print(
                f"\n  CPCV  {n_combos} Kombinationen  ({n_valid}/{len(strat_results)} gültig)\n"
                f"    Mean OOS Sharpe {mean_s:+.2f}  P(>0) {ppos:.0%}"
                f"  [p5={p5:+.2f}, p95={p95:+.2f}]"
            )
            if n_errors > 0:
                print(f"    Fehler: {n_errors}")

        return {
            "n_groups":       self._n_groups,
            "k_test":         self._k_test,
            "n_combinations": n_combos,
            "results":        results,
        }

    def _make_groups(self, n_rows: int) -> list[tuple[int, int]]:
        """
        Teilt n_rows Candles in n_groups gleich große Gruppen.
        Letzte Gruppe bekommt den Rest.
        Returns: list of (start_idx, end_idx) — exklusive end.
        """
        size   = n_rows // self._n_groups
        groups = []
        for i in range(self._n_groups):
            start = i * size
            end   = start + size if i < self._n_groups - 1 else n_rows
            groups.append((start, end))
        return groups
