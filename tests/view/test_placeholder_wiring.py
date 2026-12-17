from __future__ import annotations

from src.view.tabs.analyse import analyse_layout
from src.view.tabs.trades import trades_layout


def test_analyse_layout_shows_placeholder_without_selection():
    strats = {"Strat A": {"name": "Strat A"}}
    out = str(analyse_layout(strats, strategy_name=None))
    assert "scs-placeholder" in out


def test_analyse_layout_shows_placeholder_when_no_strats():
    out = str(analyse_layout({}, strategy_name=None))
    assert "scs-placeholder" in out


def test_trades_layout_shows_placeholder_without_selection():
    strats = {"Strat A": {"name": "Strat A"}}
    out = str(trades_layout(strats, strategy_name=None))
    assert "scs-placeholder" in out
