"""
Charakterisierungstest für die Strat-Dict-Datenaufbereitung.

Ursprünglich gegen VisualizerV2._make_strat_dict geschrieben (Commit
b077a78), dann nur der Import auf src/view/data_prep.py umgestellt —
identische Asserts beweisen die Parität der Extraktion.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest


# Vertrag: exakt diese Keys liefert ein Strat-Dict (Konsumenten:
# ChartBuilder, callbacks.py, tabs/*, research_api.set_scan_data).
EXPECTED_KEYS = {
    "name", "role", "hypothesis_id", "pnl_key",
    "sharpe", "win_rate", "pf", "max_dd", "net_pnl", "n_trades",
    "eq_ds", "t_ds", "eq_df", "tlog", "wfo", "mc", "regime", "cpcv",
    "kpis", "tm", "final_df", "raw_t", "trade_contexts", "fingerprint",
}


def _make(**kwargs):
    from src.view.data_prep import make_strat_dict
    return make_strat_dict(**kwargs)


def _sample_df(*, n_days: int = 5, bars_per_day: int = 4) -> pl.DataFrame:
    ts, pnl = [], []
    balance = 10_000.0
    for d in range(n_days):
        for b in range(bars_per_day):
            ts.append(datetime(2026, 1, 5) + timedelta(days=d, hours=b))
            balance += 10.0 * (1 if (d + b) % 3 else -1)
            pnl.append(balance)
    return pl.DataFrame({
        "t":     pl.Series(ts, dtype=pl.Datetime("us")),
        "pnl_x": pl.Series(pnl, dtype=pl.Float64),
    })


def test_returns_exact_key_set():
    entry = _make(
        name="Strat A", df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None,
    )
    assert entry is not None
    assert set(entry.keys()) == EXPECTED_KEYS


def test_none_on_missing_pnl_col_or_empty_df():
    df = _sample_df()
    assert _make(name="x", df=None, pnl_col="pnl_x",
                 tlog=None, mc_result={}, wfo=None, regime=None) is None
    assert _make(name="x", df=df.clear(), pnl_col="pnl_x",
                 tlog=None, mc_result={}, wfo=None, regime=None) is None
    assert _make(name="x", df=df, pnl_col="pnl_missing",
                 tlog=None, mc_result={}, wfo=None, regime=None) is None


def test_pnl_key_and_role_passthrough():
    entry = _make(
        name="Strat A", df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None, role="leg",
    )
    assert entry["pnl_key"] == "x"
    assert entry["role"] == "leg"
    # Default-Rolle
    entry2 = _make(
        name="Strat A", df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None,
    )
    assert entry2["role"] == "superstrat"


def test_mc_structure_bootstrap_and_resample_fallback():
    boot = {"p_value": 0.03}
    perm = {"p_value": 0.02}
    entry = _make(
        name="s", df=_sample_df(), pnl_col="pnl_x", tlog=None,
        mc_result={"x": {"block_bootstrap": boot, "permutation": perm}},
        wfo=None, regime=None,
    )
    assert entry["mc"] == {"boot": boot, "perm": perm}

    # "resample" ist der Fallback-Key für "block_bootstrap"
    entry = _make(
        name="s", df=_sample_df(), pnl_col="pnl_x", tlog=None,
        mc_result={"x": {"resample": boot}},
        wfo=None, regime=None,
    )
    assert entry["mc"] == {"boot": boot, "perm": None}


def test_equity_arrays_and_raw_t():
    df = _sample_df()
    entry = _make(
        name="s", df=df, pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None,
    )
    assert entry["eq_df"].columns == ["t", "eq"]
    assert len(entry["eq_ds"]) == len(entry["t_ds"])
    assert len(entry["eq_ds"]) <= 8_000
    # Prozent-Returns starten bei 0
    assert entry["eq_ds"][0] == pytest.approx(0.0)
    assert entry["raw_t"].dtype == np.int64
    assert len(entry["raw_t"]) == df.height
    assert entry["final_df"] is df


def test_no_tlog_means_zero_trade_stats():
    entry = _make(
        name="s", df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None,
    )
    assert entry["n_trades"] == 0
    assert entry["win_rate"] == 0.0
    assert entry["pf"] == 0.0
    assert entry["tm"] == {}
    assert entry["trade_contexts"] == []
    assert entry["fingerprint"] is None
    assert entry["tlog"] is None


def test_wfo_and_regime_passthrough():
    wfo    = {"splits": []}
    regime = {"labels": []}
    entry = _make(
        name="s", df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=wfo, regime=regime,
    )
    assert entry["wfo"] is wfo
    assert entry["regime"] is regime


# ── downsample_equity() — shared helper (Writer/Loader/make_strat_dict) ────────

def test_downsample_equity_matches_make_strat_dict_output():
    from src.view.data_prep import downsample_equity

    df = _sample_df()
    entry = _make(
        name="s", df=df, pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None,
    )

    eq_df = entry["eq_df"]
    eq_arr = eq_df["eq"].to_numpy().astype(np.float64)
    t_arr  = eq_df["t"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    start  = float(eq_arr[0]) if len(eq_arr) > 0 and eq_arr[0] != 0.0 else 1.0
    from src.view.theme import to_pct_return
    eq_pct = to_pct_return(eq_arr, start)

    eq_ds, t_ds = downsample_equity(equity=eq_pct, timestamps=t_arr)
    np.testing.assert_array_equal(eq_ds, entry["eq_ds"])
    np.testing.assert_array_equal(t_ds, entry["t_ds"])


def test_downsample_equity_caps_at_8000_points():
    from src.view.data_prep import downsample_equity

    # step = max(1, n // 8_000); for large n the result stays close to (but
    # can exceed by an integer-division remainder) the 8_000 target — this
    # matches the original 4-line block verbatim, not a hard cap.
    n = 1_000_000
    equity = np.linspace(0.0, 10.0, n)
    timestamps = np.arange(n, dtype=np.int64)
    eq_ds, t_ds = downsample_equity(equity=equity, timestamps=timestamps)
    assert len(eq_ds) == len(t_ds)
    assert len(eq_ds) <= 8_001


def test_downsample_equity_step_one_when_small():
    from src.view.data_prep import downsample_equity

    equity = np.array([0.0, 1.0, 2.0, 3.0])
    timestamps = np.array([10, 20, 30, 40], dtype=np.int64)
    eq_ds, t_ds = downsample_equity(equity=equity, timestamps=timestamps)
    np.testing.assert_array_equal(eq_ds, equity)
    np.testing.assert_array_equal(t_ds, timestamps)


def test_downsample_equity_handles_empty_input():
    from src.view.data_prep import downsample_equity

    equity = np.array([], dtype=np.float64)
    timestamps = np.array([], dtype=np.int64)
    eq_ds, t_ds = downsample_equity(equity=equity, timestamps=timestamps)
    assert len(eq_ds) == 0
    assert len(t_ds) == 0


# ── include_derived_artifacts flag — skips batch_extract_contexts + MarketFingerprint ──

def test_include_derived_artifacts_default_true_computes_contexts_and_fingerprint():
    entry = _make(
        name="s", df=_sample_df(), pnl_col="pnl_x",
        tlog=pl.DataFrame({
            "entry_idx":   list(range(10)),
            "direction":   [1] * 10,
            "pnl":         [1.0] * 10,
            "exit_reason": [0] * 10,
        }),
        mc_result={}, wfo=None, regime=None,
    )
    assert set(entry.keys()) == EXPECTED_KEYS
    assert entry["trade_contexts"] != []


def test_include_derived_artifacts_false_skips_expensive_calls_but_keeps_keys():
    tlog = pl.DataFrame({
        "entry_idx":   list(range(10)),
        "direction":   [1] * 10,
        "pnl":         [1.0] * 10,
        "exit_reason": [0] * 10,
    })
    entry = _make(
        name="s", df=_sample_df(), pnl_col="pnl_x",
        tlog=tlog, mc_result={}, wfo=None, regime=None,
        include_derived_artifacts=False,
    )
    assert set(entry.keys()) == EXPECTED_KEYS
    assert entry["trade_contexts"] == []
    assert entry["fingerprint"] is None


def test_collect_strats_accepts_include_derived_artifacts_flag():
    import src.view.data_prep as data_prep

    class _FakeStrategy:
        pnl_col = "pnl_x"
        trade_log = pl.DataFrame({
            "entry_idx":   list(range(10)),
            "direction":   [1] * 10,
            "pnl":         [1.0] * 10,
            "exit_reason": [0] * 10,
        })

    class _FakeCtx:
        multi_asset_result = None
        strategy_name = "s"
        final_df = _sample_df()
        strategy = _FakeStrategy()
        mc_result = {}
        wfo_result = None
        regime_result = None
        cpcv_result = None
        hypothesis_id = ""

    strats = data_prep.collect_strats([_FakeCtx()], include_derived_artifacts=False)
    assert len(strats) == 1
    assert strats[0]["trade_contexts"] == []
    assert strats[0]["fingerprint"] is None
