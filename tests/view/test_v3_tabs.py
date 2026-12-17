"""
Regression: v3 übergibt sein strats-Dict (name → StratView) an ChartBuilder,
der eine Liste erwartet — der komplette PORTFOLIO-Modus zeigte dadurch nur
"(sidebar error)" bzw. "Keine Backtest-Daten verfügbar".
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from src.view.data_prep import make_strat_dict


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


@pytest.fixture()
def strats_dict() -> dict:
    entry = make_strat_dict(
        name="Strat A", df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None,
    )
    assert entry is not None
    return {entry["name"]: entry}


def test_analyse_layout_renders_with_dict(strats_dict):
    from src.view.tabs.analyse import analyse_layout
    out = str(analyse_layout(strats_dict))
    assert "Keine Backtest-Daten" not in out


def test_trades_layout_renders_with_dict(strats_dict):
    from src.view.tabs.trades import trades_layout
    out = str(trades_layout(strats_dict))
    assert "Keine Backtest-Daten" not in out


def test_sidebar_renders_from_dict_values(strats_dict):
    """Muster für den v3-Sidebar-Aufruf: ChartBuilder braucht die Liste."""
    from src.view.chart_builder import ChartBuilder
    out = str(ChartBuilder(list(strats_dict.values())).build_sidebar())
    assert "Strat A" in out


def _render_main_fn(strats_dict):
    """Extrahiert die rohe `_render_main`-Closure aus dem registrierten
    Dash-Callback (über `.__wrapped__`, das den Context-Wrapper umgeht)."""
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()
    return app.callback_map["v3-main-content.children"]["callback"].__wrapped__


def test_portfolio_tab_layout_is_cached(strats_dict):
    """ANALYSE/TRADES/COMPARE-Daten sind nach dem Run unveränderlich —
    ein zweiter Aufruf für denselben Tab muss dasselbe Objekt liefern."""
    fn = _render_main_fn(strats_dict)
    first = fn("portfolio", "analyse")
    second = fn("portfolio", "analyse")
    assert first is second


def test_dev_tab_layout_is_not_cached(strats_dict):
    """Research/Dev-Tabs halten eigenen State — bewusst nicht gecacht.
    editor_file muss gesetzt sein, sonst zeigt EDITOR nur den
    SCS-Platzhalter (siehe test_v3_sidebar_docs.py) und dieser Test würde
    versehentlich dessen Nicht-Caching statt das des echten Editors prüfen.
    """
    fn = _render_main_fn(strats_dict)
    first = fn("dev", "editor", None, "strategy_foo.py")
    second = fn("dev", "editor", None, "strategy_foo.py")
    assert first is not second


def test_portfolio_tab_builder_runs_only_once(strats_dict, monkeypatch):
    """Der Cache muss den Neubau überspringen, nicht nur dasselbe Objekt
    liefern — sonst ist der Tab-Wechsel weiterhin langsam."""
    import src.view.tabs.analyse as analyse_mod

    calls = {"n": 0}
    real_layout = analyse_mod.analyse_layout

    def counting_layout(strats, **kwargs):
        calls["n"] += 1
        return real_layout(strats, **kwargs)

    monkeypatch.setattr(analyse_mod, "analyse_layout", counting_layout)
    fn = _render_main_fn(strats_dict)
    fn("portfolio", "analyse")
    fn("portfolio", "analyse")
    assert calls["n"] == 1
