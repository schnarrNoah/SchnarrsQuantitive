"""
Tests für PortfolioValidator.run() — insbesondere das n=1-Verhalten.

Bug-Kontext: Die Portfolio-Analyse im Webviewer zeigte keine Daten, wenn nur
eine einzige Strategie aktiv war. Ursache war ein künstliches "< 2 Strategien"
Gate in run() (und ein gleichlautendes Gate in runner.py), obwohl alle
Formeln (Sharpe/Sortino/MaxDD/Calmar/Diversification Ratio) für n=1 korrekt
auf den Strategie-eigenen Wert degradieren und die Korrelationsmatrix bei
n=1 einfach leer bleibt (kein Crash). Das Gate war unnötig restriktiv.
"""
from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import polars as pl

from src.validation.portfolio_validator import PortfolioValidator


def _make_ctx(name: str, pnl_values: list[float]) -> SimpleNamespace:
    t0 = date(2024, 1, 1)
    trade_log = pl.DataFrame({
        "exit_t": [t0 + timedelta(days=i) for i in range(len(pnl_values))],
        "pnl": pnl_values,
    })
    strategy = SimpleNamespace(trade_log=trade_log, pnl_col=f"pnl_{name.lower()}")
    return SimpleNamespace(strategy_name=name, wfo_result=None, strategy=strategy)


class TestSingleStrategyPortfolio:
    def test_run_returns_result_for_single_strategy(self):
        ctx = _make_ctx("Hoss", [100.0, -50.0, 30.0, -20.0, 80.0, -10.0])
        result = PortfolioValidator(
            asset_results=[ctx], total_capital=100_000.0, capital_slices={"Hoss": 100_000.0},
        ).run()
        assert result is not None
        assert result["n_strategies"] == 1
        assert result["strategies_included"] == ["Hoss"]

    def test_portfolio_metrics_equal_strategy_metrics_for_single_strategy(self):
        pnl = [100.0, -50.0, 30.0, -20.0, 80.0, -10.0]
        ctx = _make_ctx("Hoss", pnl)
        result = PortfolioValidator(
            asset_results=[ctx], total_capital=100_000.0, capital_slices={"Hoss": 100_000.0},
        ).run()
        assert abs(result["portfolio_sharpe"] - result["individual_sharpes"]["Hoss"]) < 1e-9

    def test_diversification_ratio_is_one_for_single_strategy(self):
        ctx = _make_ctx("Hoss", [100.0, -50.0, 30.0, -20.0, 80.0, -10.0])
        result = PortfolioValidator(
            asset_results=[ctx], total_capital=100_000.0, capital_slices={"Hoss": 100_000.0},
        ).run()
        assert abs(result["diversification_ratio"] - 1.0) < 1e-9

    def test_correlation_matrix_empty_for_single_strategy(self):
        ctx = _make_ctx("Hoss", [100.0, -50.0, 30.0, -20.0, 80.0, -10.0])
        result = PortfolioValidator(
            asset_results=[ctx], total_capital=100_000.0, capital_slices={"Hoss": 100_000.0},
        ).run()
        assert result["correlation_matrix"] == {}

    def test_run_returns_none_for_zero_strategies(self):
        result = PortfolioValidator(
            asset_results=[], total_capital=100_000.0, capital_slices={},
        ).run()
        assert result is None


class TestTwoStrategyPortfolioStillWorks:
    def test_correlation_matrix_has_one_pair_for_two_strategies(self):
        ctx_a = _make_ctx("A", [10.0, -5.0, 3.0, -2.0, 8.0, -1.0])
        ctx_b = _make_ctx("B", [-10.0, 5.0, -3.0, 2.0, -8.0, 1.0])
        result = PortfolioValidator(
            asset_results=[ctx_a, ctx_b], total_capital=100_000.0,
            capital_slices={"A": 50_000.0, "B": 50_000.0},
        ).run()
        assert result is not None
        assert set(result["correlation_matrix"].keys()) == {("A", "B")}
