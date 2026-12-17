"""
M1: Trade-Chart-Panel (Candles + Entries + Drawings) im v3 TRADES-Tab.

Beim v4→v3-Refactor ist das Chart-Panel aus dem Layout gefallen und die
Chart-Callbacks aus callbacks.py wurden in v3 nie registriert. Diese Tests
sichern die Wiederherstellung:

  - trades_layout enthält Graph + Prev/Next/Jump/Overview-Controls + Stores
  - ohne Chart-Daten (alter Run ohne candles.parquet) erscheint ein Hinweis
  - register_trades_callbacks(app, strats) registriert Render/Nav/Sync
  - der Render-Callback liefert Overview- und Focused-Chart und lädt im
    Artifact-Modus die Candles lazy über ensure_chart_data()
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from src.view.data_prep import make_strat_dict


def _ohlc_df(*, n: int = 40) -> pl.DataFrame:
    t0 = datetime(2026, 1, 5)
    base = [100.0 + i for i in range(n)]
    return pl.DataFrame({
        "t":               pl.Series([t0 + timedelta(minutes=i) for i in range(n)],
                                     dtype=pl.Datetime("us")),
        "o":               pl.Series(base, dtype=pl.Float32),
        "h":               pl.Series([p + 1.0 for p in base], dtype=pl.Float32),
        "l":               pl.Series([p - 1.0 for p in base], dtype=pl.Float32),
        "c":               pl.Series([p + 0.5 for p in base], dtype=pl.Float32),
        "last_swing_high": pl.Series([p + 2.0 for p in base], dtype=pl.Float32),
        "pnl_x":           pl.Series([10_000.0 + 10.0 * i for i in range(n)],
                                     dtype=pl.Float64),
    })


def _tlog() -> pl.DataFrame:
    return pl.DataFrame({
        "entry_idx":   [5, 20],
        "exit_idx":    [10, 30],
        "direction":   [1, -1],
        "entry_price": [105.0, 120.0],
        "sl_price":    [103.0, 123.0],
        "tp_price":    [110.0, 115.0],
        "exit_price":  [110.0, 115.0],
        "pnl":         [50.0, 50.0],
        "exit_reason": [1, 1],
    })


@pytest.fixture
def strats_dict() -> dict:
    entry = make_strat_dict(
        name="Chart Strat", df=_ohlc_df(), pnl_col="pnl_x",
        tlog=_tlog(), mc_result={}, wfo=None, regime=None,
    )
    return {entry["name"]: entry}


@pytest.fixture
def artifact_strats_dict(tmp_path) -> dict:
    """StratView wie im Artifact-Modus: final_df=None, candles auf Platte."""
    from src.view.result_store import save_run, load_run

    entry = make_strat_dict(
        name="Chart Strat", df=_ohlc_df(), pnl_col="pnl_x",
        tlog=_tlog(), mc_result={}, wfo=None, regime=None,
    )
    run_dir = save_run(
        strategy_views=[entry], portfolio_validation={},
        orchestrator_state={}, results_root=tmp_path / "results",
    )
    view = load_run(run_directory=run_dir)[0]
    assert view["final_df"] is None
    return {view["name"]: view}


# ── Layout ────────────────────────────────────────────────────────────────────

def test_trades_layout_contains_chart_panel(strats_dict):
    from src.view.tabs.trades import trades_layout
    out = str(trades_layout(strats_dict, strategy_name="Chart Strat"))
    for component_id in ("v3-trade-chart", "v3-chart-prev", "v3-chart-next",
                         "v3-chart-jump", "v3-chart-all", "v3-chart-counter",
                         "v3-chart-idx", "v3-trade-chart-meta"):
        assert component_id in out, f"{component_id} fehlt im TRADES-Layout"


def test_trades_layout_shows_hint_without_chart_data(strats_dict):
    """Alter Run ohne candles.parquet: Hinweis statt leerem Chart."""
    from src.view.tabs.trades import trades_layout
    view = strats_dict["Chart Strat"]
    view["final_df"] = None
    view["candles_path"] = None
    out = str(trades_layout(strats_dict, strategy_name="Chart Strat"))
    assert "v3-trade-chart" not in out
    assert "Keine Chart-Daten" in out


# ── Callback-Registrierung ────────────────────────────────────────────────────

def _make_app(strats: dict):
    from dash import Dash
    from src.view.tabs.trades import register_trades_callbacks
    app = Dash(__name__, suppress_callback_exceptions=True)
    register_trades_callbacks(app, strats)
    return app


def test_register_trades_callbacks_registers_outputs(strats_dict):
    app = _make_app(strats_dict)
    keys = set(app.callback_map)
    assert any("v3-trade-chart.figure" in k for k in keys)
    assert any("v3-chart-idx.data" in k for k in keys)


def test_v3_build_app_wires_trades_chart_callbacks(strats_dict):
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()
    assert any("v3-trade-chart.figure" in k for k in app.callback_map)


# ── Render-Callback-Verhalten ─────────────────────────────────────────────────

def _render_fn(app):
    key = next(k for k in app.callback_map if "v3-trade-chart.figure" in k)
    return app.callback_map[key]["callback"].__wrapped__


def _has_candlestick(fig) -> bool:
    return any(trace.type == "candlestick" for trace in fig.data)


def test_render_overview_chart(strats_dict):
    fn = _render_fn(_make_app(strats_dict))
    fig, counter, _meta = fn(-1, "Chart Strat")
    assert _has_candlestick(fig)
    assert "OVERVIEW" in counter


def test_render_focused_chart(strats_dict):
    fn = _render_fn(_make_app(strats_dict))
    fig, counter, _meta = fn(0, "Chart Strat")
    assert _has_candlestick(fig)
    assert "TRADE 1 / 2" in counter
    assert "LONG" in counter


def test_render_lazy_loads_artifact_candles(artifact_strats_dict):
    """Artifact-Modus: erster Render lädt candles.parquet via ensure_chart_data."""
    fn = _render_fn(_make_app(artifact_strats_dict))
    fig, counter, _meta = fn(-1, "Chart Strat")
    assert _has_candlestick(fig)
    view = artifact_strats_dict["Chart Strat"]
    assert view["final_df"] is not None
    assert len(view["trade_contexts"]) == 2


def test_render_without_selection_returns_empty_figure(strats_dict):
    """Ohne Auswahl (z.B. direktes Routing auf /portfolio/trades) darf der
    Chart-Callback nicht stillschweigend die erste Strategie zeigen — er muss
    eine leere Figure liefern, analog zum branding_placeholder() in
    trades_layout()."""
    fn = _render_fn(_make_app(strats_dict))
    fig, counter, meta = fn(-1, None)
    assert not _has_candlestick(fig)
    assert counter == ""
    assert meta is None


def test_render_degrades_without_chart_data(strats_dict):
    view = strats_dict["Chart Strat"]
    view["final_df"] = None
    view["candles_path"] = None
    fn = _render_fn(_make_app(strats_dict))
    fig, counter, _meta = fn(-1, "Chart Strat")
    assert not _has_candlestick(fig)


# ── Navigations-Callback ──────────────────────────────────────────────────────

def _nav_fn(app):
    key = next(k for k in app.callback_map if "v3-chart-idx.data" in k)
    return app.callback_map[key]["callback"].__wrapped__


def test_nav_next_clamps_to_last_trade(strats_dict):
    import dash
    fn = _nav_fn(_make_app(strats_dict))
    ctx = dash.callback_context
    # next von Trade 2/2 aus bleibt bei Index 1
    with _triggered(ctx, "v3-chart-next"):
        assert fn(0, 1, 0, None, 1, "Chart Strat") == 1


def test_nav_prev_from_first_goes_to_overview(strats_dict):
    import dash
    fn = _nav_fn(_make_app(strats_dict))
    ctx = dash.callback_context
    with _triggered(ctx, "v3-chart-prev"):
        assert fn(1, 0, 0, None, 0, "Chart Strat") == -1


class _triggered:
    """Setzt dash.callback_context.triggered für einen rohen Callback-Aufruf."""
    def __init__(self, ctx, component_id: str):
        self._id = component_id

    def __enter__(self):
        from dash._callback_context import context_value
        from dash._utils import AttributeDict
        self._token = context_value.set(AttributeDict(
            triggered_inputs=[{"prop_id": f"{self._id}.n_clicks"}]
        ))
        return self

    def __exit__(self, *exc):
        from dash._callback_context import context_value
        context_value.reset(self._token)
