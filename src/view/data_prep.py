"""
data_prep.py — AssetContext → Strat-Dict (StratView).

Zentrale Datenaufbereitung für alle Dashboard-Backends: verwandelt die
Pipeline-Ergebnisse (ResultChannel.snapshot() → list[AssetContext]) in das
Strat-Dict-Format, das ChartBuilder, callbacks.py und die v3-Tabs
konsumieren. Extrahiert 1:1 aus VisualizerV2 (vorher hing v3 per
VisualizerV2.__new__-Hack an diesen Methoden).

Vertrag: siehe StratView + tests/view/test_data_prep.py.
"""
from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
import polars as pl

from src.view.metrics import compute_metrics, compute_trade_metrics
from src.view.theme import to_pct_return
from src.view.trade_drawings import batch_extract_contexts


class StratView(TypedDict):
    """Der Strat-Dict-Vertrag — exakt diese Keys liefert make_strat_dict()."""
    name:           str
    role:           str                  # "superstrat" | "leg"
    hypothesis_id:  str                  # Herkunfts-Hypothese (Kanban-Card-ID), "" = keine
    pnl_key:        str                  # pnl_col ohne "pnl_"-Prefix
    sharpe:         float
    win_rate:       float                # in Prozent
    pf:             float
    max_dd:         float
    net_pnl:        float
    n_trades:       int
    eq_ds:          np.ndarray           # downsampled Equity (% Return)
    t_ds:           np.ndarray           # downsampled Timestamps (int64 µs)
    eq_df:          pl.DataFrame         # Spalten: t, eq
    tlog:           "pl.DataFrame | None"
    wfo:            "dict | None"
    mc:             dict                 # {"boot": ..., "perm": ...}
    regime:         "dict | None"
    cpcv:           "dict | None"        # CPCV-OOS (M7: Decay-Wächter-Band)
    kpis:           dict
    tm:             dict
    final_df:       pl.DataFrame         # Original-OHLC/Equity-DF
    raw_t:          np.ndarray           # alle Timestamps (int64 µs)
    trade_contexts: list
    fingerprint:    Any


def downsample_equity(
    *,
    equity:    np.ndarray,
    timestamps: np.ndarray,
) -> "tuple[np.ndarray, np.ndarray]":
    """
    Downsamples an equity curve (already in % return form) and its matching
    timestamps via stride slicing (step = n // 8000), yielding roughly 8000
    points (up to 8001 for large n). Shared by make_strat_dict() and the
    result_store loader so both codepaths produce identical eq_ds/t_ds.
    """
    step = max(1, len(equity) // 8_000)
    return equity[::step], timestamps[::step]


def make_strat_dict(
    *,
    name:      str,
    df:        "pl.DataFrame",
    pnl_col:   str,
    tlog,
    mc_result: dict,
    wfo,
    regime,
    cpcv=None,
    role:      str = "superstrat",
    hypothesis_id: str = "",
    include_derived_artifacts: bool = True,
) -> "StratView | None":
    if df is None or df.is_empty() or pnl_col not in df.columns:
        return None

    pnl_key = pnl_col.removeprefix("pnl_")
    kpis    = compute_metrics(df, pnl_col)
    tm      = compute_trade_metrics(tlog)

    eq_df  = df.filter(pl.col(pnl_col).is_not_null()).select(
        ["t", pl.col(pnl_col).alias("eq")]
    )
    eq_arr = eq_df["eq"].to_numpy().astype(np.float64)
    t_arr  = eq_df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()

    start  = float(eq_arr[0]) if len(eq_arr) > 0 and eq_arr[0] != 0.0 else 1.0
    eq_pct = to_pct_return(eq_arr, start)

    eq_ds, t_ds = downsample_equity(equity=eq_pct, timestamps=t_arr)

    mc_raw  = mc_result.get(pnl_key) or {}
    mc_data = {
        "boot": mc_raw.get("block_bootstrap") or mc_raw.get("resample"),
        "perm": mc_raw.get("permutation"),
    }

    raw_t = df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    entry_indices = (
        tlog["entry_idx"].to_list()
        if tlog is not None and not tlog.is_empty()
        else []
    )
    trade_contexts = (
        batch_extract_contexts(df, entry_indices)
        if entry_indices and include_derived_artifacts else []
    )

    fingerprint = None
    if include_derived_artifacts and tlog is not None and tlog.height >= 10:
        try:
            from src.research.market_fingerprint import MarketFingerprint
            fingerprint = MarketFingerprint(df).analyze(tlog)
        except Exception:
            pass

    return {
        "name":           name,
        "role":           role,
        "hypothesis_id":  hypothesis_id,
        "pnl_key":        pnl_key,
        "sharpe":         kpis.get("sharpe",     0.0),
        "win_rate":       tm.get("win_rate",      0.0) * 100.0,
        "pf":             tm.get("profit_factor", 0.0),
        "max_dd":         kpis.get("max_dd",      0.0),
        "net_pnl":        kpis.get("net_profit",  0.0),
        "n_trades":       tlog.height if tlog is not None else 0,
        "eq_ds":          eq_ds,
        "t_ds":           t_ds,
        "eq_df":          eq_df,
        "tlog":           tlog,
        "wfo":            wfo,
        "mc":             mc_data,
        "regime":         regime,
        "cpcv":           cpcv,
        "kpis":           kpis,
        "tm":             tm,
        "final_df":       df,
        "raw_t":          raw_t,
        "trade_contexts": trade_contexts,
        "fingerprint":    fingerprint,
    }


def collect_multi_asset(ctx, *, include_derived_artifacts: bool = True) -> "list[StratView]":
    """Expandiert ein Multi-Asset-Result in N Leg-Einträge + 1 Portfolio-Eintrag."""
    entries = []
    ma = ctx.multi_asset_result

    # Ein Eintrag pro Leg (eigener Chart, korrekte entry_idx)
    for ticker, leg_res in ma.leg_results.items():
        if leg_res.equity_df is None or leg_res.equity_df.is_empty():
            continue
        tlog = (
            leg_res.trade_log
            if leg_res.trade_log is not None and leg_res.trade_log.height > 0
            else None
        )
        leg_val = (ctx.leg_validations or {}).get(ticker, {})
        entry = make_strat_dict(
            name      = f"{ctx.strategy_name} [{ticker}]",
            df        = leg_res.equity_df,
            pnl_col   = leg_res.pnl_col,
            tlog      = tlog,
            mc_result = leg_val.get("mc_result") or {},
            wfo       = None,
            regime    = leg_val.get("regime_result"),
            cpcv      = leg_val.get("cpcv_result"),
            role      = "leg",
            hypothesis_id = ctx.hypothesis_id,
            include_derived_artifacts = include_derived_artifacts,
        )
        if entry is not None:
            entries.append(entry)

    # Portfolio-Eintrag (summierte Equity + MC-Ergebnis)
    strat = ctx.strategy
    tlog  = (
        strat.trade_log
        if hasattr(strat, "trade_log") and not strat.trade_log.is_empty()
        else None
    )
    port_entry = make_strat_dict(
        name      = f"{ctx.strategy_name} [Portfolio]",
        df        = ctx.final_df,
        pnl_col   = strat.pnl_col,
        tlog      = tlog,
        mc_result = ctx.mc_result or {},
        wfo       = ctx.wfo_result,
        regime    = ctx.regime_result,
        cpcv      = ctx.cpcv_result,
        hypothesis_id = ctx.hypothesis_id,
        include_derived_artifacts = include_derived_artifacts,
    )
    if port_entry is not None:
        entries.append(port_entry)

    return entries


def collect_strats(contexts: list, *, include_derived_artifacts: bool = True) -> "list[StratView]":
    """Baut aus AssetContext-Objekten die Strat-Dict-Liste für die Viewer."""
    strats: list[StratView] = []
    for ctx in contexts:
        if ctx.multi_asset_result is not None:
            strats.extend(collect_multi_asset(ctx, include_derived_artifacts=include_derived_artifacts))
        else:
            strat = ctx.strategy
            entry = make_strat_dict(
                name     = ctx.strategy_name,
                df       = ctx.final_df,
                pnl_col  = strat.pnl_col,
                tlog     = (
                    strat.trade_log
                    if hasattr(strat, "trade_log") and not strat.trade_log.is_empty()
                    else None
                ),
                mc_result = ctx.mc_result or {},
                wfo       = ctx.wfo_result,
                regime    = ctx.regime_result,
                cpcv      = ctx.cpcv_result,
                hypothesis_id = ctx.hypothesis_id,
                include_derived_artifacts = include_derived_artifacts,
            )
            if entry is not None:
                strats.append(entry)
    return strats
