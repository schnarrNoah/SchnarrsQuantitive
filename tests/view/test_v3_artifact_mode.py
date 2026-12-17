"""
v3 artifact mode: VisualizerV3 starts without a pipeline channel by loading
the latest persisted run from results/ via the artifact layer (result_store).

Covers:
  - save_run -> VisualizerV3(run_directory=tmp_run) -> _build_app() builds a
    layout and _strats contains the loaded strategies.
  - no results directory -> app still builds (empty state, no crash).
  - portfolio tab layouts (analyse/trades/compare) render with artifact
    StratViews (final_df=None) without raising.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest
from dash import Dash, html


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


def _sample_tlog() -> pl.DataFrame:
    return pl.DataFrame({
        "entry_idx":   [0, 4, 8],
        "direction":   [1, -1, 1],
        "pnl":         [12.5, -8.0, 20.0],
        "exit_reason": [0, 1, 0],
    })


def _make_strat_view(*, name: str = "Strat A", role: str = "superstrat"):
    from src.view.data_prep import make_strat_dict
    return make_strat_dict(
        name=name,
        df=_sample_df(),
        pnl_col="pnl_x",
        tlog=_sample_tlog(),
        mc_result={},
        wfo=None,
        regime=None,
        role=role,
    )


@pytest.fixture()
def tmp_run(tmp_path):
    """Persists one strategy view via save_run() and returns the run directory."""
    from src.view.result_store import save_run
    view = _make_strat_view()
    return save_run(
        strategy_views=[view],
        portfolio_validation={},
        orchestrator_state={},
        results_root=tmp_path / "results",
    )


def test_artifact_mode_builds_app_and_loads_strats(tmp_run):
    """VisualizerV3(run_directory=tmp_run) loads the persisted run at show()-build time."""
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3(run_directory=tmp_run)
    app = v._build_app()

    assert isinstance(app, Dash)
    assert "Strat A" in v._strats
    assert v._strats["Strat A"]["final_df"] is None


def test_artifact_mode_without_channel_or_run_directory_uses_latest(monkeypatch, tmp_run):
    """No explicit run_directory -> falls back to latest_run_directory(results_root=Path('results'))."""
    from src.view import webviewer_v3
    from src.view.webviewer_v3 import VisualizerV3

    monkeypatch.setattr(
        webviewer_v3, "latest_run_directory",
        lambda *, results_root: tmp_run,
    )

    v = VisualizerV3()
    app = v._build_app()

    assert isinstance(app, Dash)
    assert "Strat A" in v._strats


def test_artifact_mode_no_results_directory_still_builds_empty(monkeypatch, tmp_path):
    """No run found -> app still builds with empty _strats (existing layouts show "(no data)")."""
    from src.view import webviewer_v3
    from src.view.webviewer_v3 import VisualizerV3

    monkeypatch.setattr(
        webviewer_v3, "latest_run_directory",
        lambda *, results_root: None,
    )

    v = VisualizerV3()
    app = v._build_app()

    assert isinstance(app, Dash)
    assert v._strats == {}


def test_artifact_mode_final_df_none_does_not_crash_set_scan_data(tmp_run):
    """set_scan_data must not be fed final_df=None — it should be skipped cleanly."""
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3(run_directory=tmp_run)
    v._build_app()  # must not raise


def test_portfolio_tab_layouts_render_with_artifact_strats(tmp_run):
    """analyse/trades must render without exception when final_df=None."""
    from src.view.result_store import load_run
    from src.view.tabs.analyse import analyse_layout
    from src.view.tabs.trades import trades_layout

    views = load_run(run_directory=tmp_run)
    strats = {s["name"]: s for s in views}
    assert strats["Strat A"]["final_df"] is None

    assert isinstance(analyse_layout(strats), html.Div)
    assert isinstance(trades_layout(strats), html.Div)
