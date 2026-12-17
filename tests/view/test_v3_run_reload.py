"""
tests/view/test_v3_run_reload.py — in-place artifact reload after a UI-triggered run.

Covers the private VisualizerV3._reload_latest_run() helper: after a headless
backtest subprocess finishes, the RUN-button poll callback calls this method
to pick up the newest results/<run_id>/ directory without restarting the app.

Must mutate self._strats / self._manifest IN PLACE (dict.clear()/update()) —
the Dash callbacks registered in _register_callbacks() hold closure
references to these exact dict objects, so rebinding them would leave the
callbacks pointing at stale data.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest


def _sample_df(*, offset: float = 0.0) -> pl.DataFrame:
    ts, pnl = [], []
    balance = 10_000.0 + offset
    for d in range(5):
        for b in range(4):
            ts.append(datetime(2026, 1, 5) + timedelta(days=d, hours=b))
            balance += 10.0 * (1 if (d + b) % 3 else -1)
            pnl.append(balance)
    return pl.DataFrame({
        "t":     pl.Series(ts, dtype=pl.Datetime("us")),
        "pnl_x": pl.Series(pnl, dtype=pl.Float64),
    })


def _make_strat_view(*, name: str):
    from src.view.data_prep import make_strat_dict
    return make_strat_dict(
        name=name, df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None, role="superstrat",
    )


def _save(*, name: str, results_root):
    from src.view.result_store import save_run
    return save_run(
        strategy_views=[_make_strat_view(name=name)],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )


def test_reload_latest_run_mutates_strats_and_manifest_in_place(tmp_path, monkeypatch):
    """A newer run on disk -> _reload_latest_run() loads it into the SAME dict objects."""
    from src.view.webviewer_v3 import VisualizerV3

    results_root = tmp_path / "results"
    run_a = _save(name="Run A Strat", results_root=results_root)

    v = VisualizerV3(run_directory=run_a)
    v._build_app()
    assert "Run A Strat" in v._strats

    strats_id = id(v._strats)
    manifest_id = id(v._manifest)

    # Run B persisted with a strictly later run_id (timestamp-based directory name).
    import time
    time.sleep(0.01)
    run_b = _save(name="Run B Strat", results_root=results_root)

    monkeypatch.setattr(
        "src.view.webviewer_v3.latest_run_directory",
        lambda *, results_root: run_b,
    )

    new_run_id = v._reload_latest_run()

    assert new_run_id == run_b.name
    assert "Run B Strat" in v._strats
    assert "Run A Strat" not in v._strats
    assert v._manifest["_run_id"] == run_b.name

    # Identity check: the dict OBJECTS must be unchanged (closures rely on this).
    assert id(v._strats) == strats_id
    assert id(v._manifest) == manifest_id


def test_reload_latest_run_same_run_id_returns_none_and_does_not_mutate(tmp_path, monkeypatch):
    """No newer run on disk -> returns None, _strats/_manifest stay untouched."""
    from src.view.webviewer_v3 import VisualizerV3

    results_root = tmp_path / "results"
    run_a = _save(name="Run A Strat", results_root=results_root)

    v = VisualizerV3(run_directory=run_a)
    v._build_app()

    monkeypatch.setattr(
        "src.view.webviewer_v3.latest_run_directory",
        lambda *, results_root: run_a,
    )

    result = v._reload_latest_run()

    assert result is None
    assert "Run A Strat" in v._strats
    assert list(v._strats.keys()) == ["Run A Strat"]


def test_reload_latest_run_works_in_channel_mode_too(tmp_path, monkeypatch):
    """Channel-mode instances must also be able to pick up disk artifacts on reload
    (intentional — the brief says reload works in BOTH modes)."""
    from src.view.webviewer_v3 import VisualizerV3

    results_root = tmp_path / "results"
    run_b = _save(name="Run B Strat", results_root=results_root)

    v = VisualizerV3(channel=object())
    v._strats = {"Old Channel Strat": {}}
    v._manifest = {}

    monkeypatch.setattr(
        "src.view.webviewer_v3.latest_run_directory",
        lambda *, results_root: run_b,
    )

    new_run_id = v._reload_latest_run()

    assert new_run_id == run_b.name
    assert "Run B Strat" in v._strats
    assert "Old Channel Strat" not in v._strats
