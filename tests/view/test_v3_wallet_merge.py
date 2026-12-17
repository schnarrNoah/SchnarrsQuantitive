"""
M3.5: COMPARE in WALLET auflösen + Wallet-Strategie-Tabelle klickbar.

WALLET und COMPARE zeigten fast dasselbe (Strategie-Tabelle + Equity-
Overlay). COMPARE wird aufgelöst: die Korrelations-Heatmap zieht in die
WALLET um, der Tab verschwindet aus _MODE_TABS, das Modul
src.view.tabs.compare wird gelöscht. Ergebnis-Hierarchie:
WALLET (Portfolio) → ANALYSE (Strategie) → TRADES (Trade).

Klickbare Tabelle: register_wallet_callbacks(app) verdrahtet
wallet-strategy-table.active_cell → v3-selected-strategy + Sprung nach
ANALYSE (gleiche Semantik wie der Sidebar-Klick).
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from src.view.data_prep import make_strat_dict


def _sample_df(*, seed: float = 0.0) -> pl.DataFrame:
    n = 40
    ts = [datetime(2026, 1, 5) + timedelta(hours=i) for i in range(n)]
    pnl = [10_000.0 + (7.0 + seed) * i * (1 if i % 3 else -1) for i in range(n)]
    return pl.DataFrame({
        "t":     pl.Series(ts, dtype=pl.Datetime("us")),
        "pnl_x": pl.Series(pnl, dtype=pl.Float64),
    })


def _view(*, name: str, seed: float = 0.0) -> dict:
    return make_strat_dict(
        name=name, df=_sample_df(seed=seed), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None, role="superstrat",
    )


_MANIFEST = {"config": {"backtest": {"balance": 10_000}}, "portfolio_validation": {}}


# ── COMPARE entfernt ─────────────────────────────────────────────────────────

def test_portfolio_mode_tabs_without_compare():
    from src.view.webviewer_v3 import _MODE_TABS
    tab_ids = [tab_id for _, tab_id in _MODE_TABS["portfolio"]]
    assert tab_ids == ["wallet", "analyse", "trades"]


def test_url_compare_falls_back_to_default():
    """Alte Lesezeichen /portfolio/compare dürfen die App nicht brechen —
    landet auf dem SCS-Placeholder (kein Auto-Default-Tab mehr)."""
    from src.view.webviewer_v3 import parse_url_state
    mode, tab, selected = parse_url_state(
        pathname="/portfolio/compare", search="", strategy_names=[],
    )
    assert (mode, tab, selected) == ("portfolio", None, None)


def test_compare_tab_module_deleted():
    with pytest.raises(ModuleNotFoundError):
        import src.view.tabs.compare  # noqa: F401


# ── Korrelations-Heatmap in der WALLET ───────────────────────────────────────

def test_wallet_layout_contains_correlation_heatmap():
    from src.view.tabs.wallet import wallet_layout
    strats = [_view(name="Strat A"), _view(name="Strat B", seed=3.0)]
    out = str(wallet_layout(strats, manifest=_MANIFEST))
    assert "wallet-correlation-chart" in out
    assert "KORRELATION" in out


def test_wallet_layout_skips_correlation_with_single_strategy():
    from src.view.tabs.wallet import wallet_layout
    out = str(wallet_layout([_view(name="Solo")], manifest=_MANIFEST))
    assert "wallet-correlation-chart" not in out


# ── Klickbare Strategie-Tabelle ──────────────────────────────────────────────

def _make_app():
    from dash import Dash
    from src.view.tabs.wallet import register_wallet_callbacks
    app = Dash(__name__, suppress_callback_exceptions=True)
    register_wallet_callbacks(app)
    return app


def _select_fn(app):
    key = next(k for k in app.callback_map if "v3-selected-strategy.data" in k)
    return app.callback_map[key]["callback"].__wrapped__


def test_register_wallet_callbacks_registers_selection_output():
    app = _make_app()
    keys = set(app.callback_map)
    assert any("v3-selected-strategy.data" in k for k in keys)
    assert any("v3-active-tab.data" in k for k in keys)


def test_wallet_table_click_selects_strategy_and_jumps_to_analyse():
    fn = _select_fn(_make_app())
    viewport = [{"name": "Strat B", "sharpe": 1.2}, {"name": "Strat A", "sharpe": 0.4}]
    selected, tab = fn({"row": 0, "column_id": "name"}, viewport)
    assert selected == "Strat B"      # Zeile 0 der SORTIERTEN Ansicht
    assert tab == "analyse"


def test_wallet_table_click_without_cell_is_no_update():
    from dash import no_update
    fn = _select_fn(_make_app())
    assert fn(None, [{"name": "Strat A"}]) == (no_update, no_update)


def test_wallet_table_click_out_of_range_is_no_update():
    from dash import no_update
    fn = _select_fn(_make_app())
    assert fn({"row": 5, "column_id": "name"}, [{"name": "Strat A"}]) \
        == (no_update, no_update)


def test_v3_build_app_wires_wallet_callbacks():
    from src.view.webviewer_v3 import VisualizerV3
    entry = _view(name="Strat A")
    v = VisualizerV3()
    v._strats = {entry["name"]: entry}
    app = v._build_app()
    # callback_map-Keys sind Output-basiert — den Tabellen-Klick-Callback
    # erkennt man an seinem Input wallet-strategy-table.active_cell.
    assert any(
        any(inp.get("id") == "wallet-strategy-table"
            and inp.get("property") == "active_cell"
            for inp in spec.get("inputs", []))
        for spec in app.callback_map.values()
    )
