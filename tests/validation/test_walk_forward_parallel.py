from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest

from src.validation.walk_forward import _run_strategy_task

_T0 = datetime(2024, 1, 1)


def _ohlcv(n: int, pnl_col: str, start: datetime = _T0) -> pl.DataFrame:
    ts = [start + timedelta(minutes=i) for i in range(n)]
    return pl.DataFrame({
        "t": ts,
        "o": [100.0] * n, "h": [101.0] * n, "l": [99.0] * n, "c": [100.5] * n,
        pnl_col: [float(i) for i in range(n)],
    }).with_columns(pl.col("t").cast(pl.Datetime("ms")))


class _DummyStrategy:
    """No-optimizer, no-kelly strategy stub: run_strategy just returns the
    input frame as the equity curve (pnl_col already present) and an empty
    trade log — enough to exercise _run_strategy_task's plumbing."""

    def __init__(self, name: str):
        self.name = name
        self.pnl_col = f"pnl_{name.lower()}"
        self.initial_balance = 100_000.0

    def run_strategy(self, df: pl.DataFrame, settings: dict):
        return SimpleNamespace(
            equity_df=df,
            trade_log=pl.DataFrame({"entry_idx": [], "exit_idx": []}),
            pnl_col=self.pnl_col,
        )


def test_run_strategy_task_takes_shared_frames_as_args_not_global_lookup():
    strat = _DummyStrategy("Dummy")
    is_shared  = _ohlcv(20, strat.pnl_col)
    oos_shared = _ohlcv(10, strat.pnl_col, start=_T0 + timedelta(minutes=20))

    args = (0, strat, is_shared, oos_shared, {"start_date": "2024-01-01", "end_date": "2024-01-02"},
            False, 0, "", "best_calmar", False, 0.0)

    result = _run_strategy_task(args)

    assert result["error"] is None
    assert result["split_idx"] == 0
    assert result["key"] == "dummy"
    assert result["oos_piece"] is not None


from src.validation.walk_forward import WalkForwardOrchestrator


def _make_raw_data(n_days: int) -> pl.DataFrame:
    n = n_days * 24 * 60  # 1-minute bars
    ts = [_T0 + timedelta(minutes=i) for i in range(n)]
    return pl.DataFrame({
        "t": ts,
        "o": [100.0] * n, "h": [101.0] * n, "l": [99.0] * n,
        "c": [100.5 + (i % 5) for i in range(n)],
        "pnl_dummy": [float(i) for i in range(n)],
    }).with_columns(pl.col("t").cast(pl.Datetime("ms")))


def test_run_with_no_valid_splits_returns_empty_shape():
    """Range zu kurz fuer 10-Kerzen-Mindestgroesse pro Split -> frueher Ausstieg
    in run() (Zweig, der bei der WFO-Aufteilung von `if not split_stats`
    auf `if not split_periods` umgestellt wurde)."""
    raw = _make_raw_data(n_days=1)
    strat = _DummyStrategy("Dummy")
    wfo_config = {"splits": 50, "train_ratio": 0.7}  # jeder Split < 10 Kerzen
    filter_settings = {
        "start_date": _T0.isoformat(),
        "end_date": (_T0 + timedelta(days=1)).isoformat(),
    }

    result = WalkForwardOrchestrator(
        raw_data=raw, strategies=[strat], filter_settings=filter_settings,
        wfo_config=wfo_config, shared_data=raw,
    ).run()

    assert result["splits"] == []
    assert result["oos_equity"] == {}
    assert result["degradation"] == {}
    assert result["aggregated_params"] == {}
    assert result["oos_trade_logs"] == {}
    assert result["pareto_fronts"] == {"dummy": []}
    assert result["split_studies"] == {"dummy": []}


def test_run_without_shared_data_computes_features_per_split():
    """shared_data=None -> _prepare_splits() muss Pipeline._precompute_shared_features()
    aufrufen statt nur zu filtern. Dieser Zweig wird vom Parallel-Vergleichstest
    nicht beruehrt, weil der dort immer shared_data=raw uebergibt."""
    raw = _make_raw_data(n_days=10).with_columns(
        # t_int in Python-Semantik nachbilden (dt.hour()*3600 in Polars
        # ueberlaeuft ab 09:06 UTC, siehe CLAUDE.md Gotchas) — SessionProcessor
        # braucht die Spalte fuer precompute_shared_features().
        (pl.col("t").dt.hour().cast(pl.Int32) * 3600
         + pl.col("t").dt.minute().cast(pl.Int32) * 60
         + pl.col("t").dt.second().cast(pl.Int32)).alias("t_int")
    )
    strat = _DummyStrategy("Dummy")
    wfo_config = {"splits": 5, "train_ratio": 0.7}
    filter_settings = {
        "start_date": _T0.isoformat(),
        "end_date": (_T0 + timedelta(days=10)).isoformat(),
    }

    result = WalkForwardOrchestrator(
        raw_data=raw, strategies=[strat], filter_settings=filter_settings,
        wfo_config=wfo_config,  # kein shared_data
    ).run()

    assert len(result["splits"]) == 5
    assert "dummy" in result["oos_equity"]


def test_parallel_wfo_matches_serial_wfo_and_preserves_split_order():
    raw = _make_raw_data(n_days=10)
    strat = _DummyStrategy("Dummy")
    wfo_config = {"splits": 5, "train_ratio": 0.7}
    filter_settings = {
        "start_date": _T0.isoformat(),
        "end_date": (_T0 + timedelta(days=10)).isoformat(),
    }

    serial = WalkForwardOrchestrator(
        raw_data=raw, strategies=[strat], filter_settings=filter_settings,
        wfo_config=wfo_config, shared_data=raw, inner_workers=1,
    ).run()

    parallel = WalkForwardOrchestrator(
        raw_data=raw, strategies=[strat], filter_settings=filter_settings,
        wfo_config=wfo_config, shared_data=raw, inner_workers=4,
    ).run()

    assert len(serial["splits"]) == len(parallel["splits"])
    # Split order must match exactly — proves sort-by-split_idx works even
    # though ThreadPoolExecutor results can arrive out of submission order.
    serial_periods   = [s["oos_period"] for s in serial["splits"]]
    parallel_periods = [s["oos_period"] for s in parallel["splits"]]
    assert serial_periods == parallel_periods

    for key in serial["oos_equity"]:
        s_t, s_pnl = serial["oos_equity"][key]
        p_t, p_pnl = parallel["oos_equity"][key]
        assert list(s_t) == list(p_t)
        assert list(s_pnl) == list(p_pnl)


class TestCombineOosTradeLogs:
    """Direkter Unit-Test fuer _combine_oos_trade_logs() — die einzige der vier
    aus run() extrahierten Methoden mit echter Logik (nicht nur Umsortieren).
    Der Dummy-Strategy-Stub oben liefert immer ein leeres Trade-Log, deshalb
    laeuft dieser Pfad in den anderen WFO-Tests nie tatsaechlich durch."""

    def test_empty_list_produces_no_key(self):
        out = WalkForwardOrchestrator._combine_oos_trade_logs({"dummy": []})
        assert out == {}

    def test_concatenates_and_sorts_by_entry_idx(self):
        log_a = pl.DataFrame({"entry_idx": [5, 1], "exit_idx": [6, 2]})
        log_b = pl.DataFrame({"entry_idx": [3], "exit_idx": [4]})

        out = WalkForwardOrchestrator._combine_oos_trade_logs({"dummy": [log_a, log_b]})

        assert list(out["dummy"]["entry_idx"]) == [1, 3, 5]

    def test_fills_missing_column_with_source_dtype(self):
        log_with_extra = pl.DataFrame({
            "entry_idx": [1],
            "split_id":  pl.Series([1], dtype=pl.Int32),
        })
        log_without_extra = pl.DataFrame({"entry_idx": [2]})

        out = WalkForwardOrchestrator._combine_oos_trade_logs(
            {"dummy": [log_with_extra, log_without_extra]}
        )["dummy"]

        assert out.schema["split_id"] == pl.Int32
        by_entry = dict(zip(out["entry_idx"], out["split_id"]))
        assert by_entry[1] == 1
        assert by_entry[2] is None
