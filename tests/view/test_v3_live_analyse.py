"""
M6: LIVE-Tabs ANALYSE + TRADES — Layout-Bausteine und Kern-IDs.
Datenzugriff läuft über src/live/results.py (dort separat getestet).
"""
from __future__ import annotations

import pytest


def _collect_ids(component, found: set) -> None:
    comp_id = getattr(component, "id", None)
    if isinstance(comp_id, str):
        found.add(comp_id)
    children = getattr(component, "children", None)
    if children is None:
        return
    if isinstance(children, (list, tuple)):
        for child in children:
            _collect_ids(child, found)
    elif hasattr(children, "id") or hasattr(children, "children"):
        _collect_ids(children, found)


def _ids(component) -> set:
    found: set = set()
    _collect_ids(component, found)
    return found


def test_live_analyse_layout_core_components():
    from src.view.tabs.live_analyse import live_analyse_layout
    ids = _ids(live_analyse_layout())
    for required in ("v3-live-analyse-metrics", "v3-live-analyse-equity",
                     "v3-live-analyse-status", "v3-live-analyse-poll"):
        assert required in ids, required


def test_live_trades_layout_core_components():
    from src.view.tabs.live_trades import live_trades_layout
    ids = _ids(live_trades_layout())
    for required in ("v3-live-trades-table", "v3-live-trades-poll"):
        assert required in ids, required


# ── M7: Erwartungsband ────────────────────────────────────────────────────────

def test_live_analyse_layout_has_band_graph():
    from src.view.tabs.live_analyse import live_analyse_layout
    assert "v3-live-analyse-band" in _ids(live_analyse_layout())


def test_band_figure_with_band_and_live_curve():
    import polars as pl
    from datetime import datetime, timedelta
    from src.view.tabs.live_analyse import band_figure
    band = {"trade_index": [1, 2, 3],
            "q05": [5.0, 10.0, 15.0],
            "q50": [10.0, 20.0, 30.0],
            "q95": [15.0, 30.0, 45.0]}
    base = datetime(2026, 7, 12, 10, 0)
    trades = pl.DataFrame({
        "entry_t": [base, base + timedelta(minutes=1)],
        "exit_t":  [base, base + timedelta(minutes=1)],
        "pnl": [8.0, 9.0],
    })
    fig = band_figure(band=band, live_trades=trades)
    # Band (2 Grenzen + Median) + Live-Kurve
    assert len(fig.data) >= 4


def test_band_figure_without_cpcv_shows_hint():
    import polars as pl
    from src.view.tabs.live_analyse import band_figure
    fig = band_figure(band={}, live_trades=pl.DataFrame())
    assert len(fig.data) == 0
    assert "CPCV" in str(fig.layout.annotations)


# ── Strategie-Vergleichstabelle (Live-Wallet) ─────────────────────────────────

def test_live_analyse_layout_has_strategy_table():
    from src.view.tabs.live_analyse import live_analyse_layout
    assert "v3-live-strategy-table" in _ids(live_analyse_layout())


def test_strategy_rows_empty_without_strats():
    from src.view.tabs.live_analyse import _strategy_rows
    assert _strategy_rows(None) == []
    assert _strategy_rows({}) == []


def test_strategy_rows_skips_leg_role():
    from src.view.tabs.live_analyse import _strategy_rows
    strats = {"A||BTCUSDT": {"name": "A||BTCUSDT", "role": "leg", "status": "paper"}}
    assert _strategy_rows(strats) == []


def test_strategy_rows_uses_rolling_live_metrics(monkeypatch):
    import polars as pl
    from datetime import datetime, timedelta
    from src.view.tabs.live_analyse import _strategy_rows

    now = datetime.now()
    trades = pl.DataFrame({
        "entry_t": [now - timedelta(days=1, minutes=5)] * 6,
        "exit_t":  [now - timedelta(days=1)] * 6,
        "pnl": [10.0, 10.0, 10.0, 10.0, -5.0, -5.0],
    })
    monkeypatch.setattr("src.view.tabs.live_analyse.load_live_trades",
                        lambda **_kw: trades)

    strats = {"Strat A": {"name": "Strat A", "role": "superstrat",
                          "status": "paper", "sharpe": 1.1}}
    rows = _strategy_rows(strats)
    assert len(rows) == 1
    row = rows[0]
    assert row["name"] == "Strat A"
    assert row["status"] == "PAPER"
    assert row["n_trades"] == 6
    assert row["live_pnl"] == pytest.approx(30.0)
    assert row["live_win_rate"] == pytest.approx(200.0 / 3.0, rel=1e-3)
