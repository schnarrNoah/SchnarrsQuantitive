"""
Paper-Trading-Konditionen des Live-Tests (live.paper in config.yaml).

Vererbungsprinzip: jeder fehlende Key erbt aus backtest:, nur Abweichungen
werden eingetragen. resolve_paper_config ist pure und hier isoliert getestet;
Runner und ANALYSE-Tab beziehen die Werte ausschließlich daraus.
"""
from __future__ import annotations

import pytest


_BACKTEST = {
    "balance": 100_000.0,
    "risk_percent": 0.02,
    "entry_fee_rate": 0.0005,
    "exit_fee_rate": 0.0005,
    "slippage": 0.0001,
    "max_trade_candles": 14_400,
    "max_leverage": 3.0,
}


# ── resolve_paper_config ──────────────────────────────────────────────────────

def test_paper_overrides_win_missing_keys_inherit():
    from src.config.config import resolve_paper_config
    resolved = resolve_paper_config(
        backtest=_BACKTEST,
        paper={"balance": 10_000, "risk_percent": 0.01},
    )
    assert resolved["balance"] == 10_000
    assert resolved["risk_percent"] == 0.01
    # Nicht überschriebene Keys erben den Backtest-Wert.
    assert resolved["entry_fee_rate"] == 0.0005
    assert resolved["slippage"] == 0.0001
    assert resolved["max_trade_candles"] == 14_400
    assert resolved["max_leverage"] == 3.0


def test_empty_paper_section_equals_backtest():
    from src.config.config import resolve_paper_config
    assert resolve_paper_config(backtest=_BACKTEST, paper={}) == {
        k: _BACKTEST[k] for k in _BACKTEST
    }
    assert resolve_paper_config(backtest=_BACKTEST, paper=None) \
           == resolve_paper_config(backtest=_BACKTEST, paper={})


def test_unknown_paper_keys_are_ignored():
    from src.config.config import resolve_paper_config
    resolved = resolve_paper_config(
        backtest=_BACKTEST,
        paper={"balance": 5_000, "start_date": "2020-01-01", "wfo": True},
    )
    assert "start_date" not in resolved
    assert "wfo" not in resolved
    assert resolved["balance"] == 5_000


def test_live_config_exposes_resolved_paper():
    from src.config.config import LIVE_CONFIG
    paper = LIVE_CONFIG["paper"]
    # Alle 7 Konstruktor-Parameter sind immer aufgelöst vorhanden.
    assert set(paper) == {"balance", "risk_percent", "entry_fee_rate",
                          "exit_fee_rate", "slippage", "max_trade_candles",
                          "max_leverage"}


# ── Runner nutzt die Paper-Konditionen ────────────────────────────────────────

def test_start_default_runner_builds_with_paper_config(monkeypatch, tmp_path):
    import src.live.runner as runner

    captured = {}

    def _fake_build(*, active_strategies, backtest_config):
        captured["config"] = backtest_config
        return []   # keine Strategien → Runner startet nicht (kein Thread)

    monkeypatch.setattr(runner, "build_live_strategies", _fake_build)
    monkeypatch.setattr(runner, "_default_runner", None)

    import src.config.config as cfg
    monkeypatch.setattr(cfg, "LIVE_CONFIG", {
        "enabled": True, "warmup_days": 30, "poll_seconds": 2,
        "paper": {"balance": 10_000, "risk_percent": 0.01,
                  "entry_fee_rate": 0.001, "exit_fee_rate": 0.001,
                  "slippage": 0.0002, "max_trade_candles": 500,
                  "max_leverage": 2.0},
    })

    runner.start_default_runner(project_root=tmp_path)
    assert captured["config"]["balance"] == 10_000
    assert captured["config"]["risk_percent"] == 0.01
    assert captured["config"]["slippage"] == 0.0002


# ── ANALYSE-Tab rechnet mit dem Paper-Kapital ─────────────────────────────────

def test_analyse_balance_uses_paper_balance(monkeypatch):
    import src.config.config as cfg
    monkeypatch.setattr(cfg, "LIVE_CONFIG",
                        {**cfg.LIVE_CONFIG, "paper": {**cfg.LIVE_CONFIG["paper"],
                                                      "balance": 10_000.0}})
    monkeypatch.setattr(cfg, "ACTIVE_STRATEGIES", [
        {"active": True}, {"active": True}, {"active": False},
    ])
    from src.view.tabs.live_analyse import _initial_balance_per_strategy
    assert _initial_balance_per_strategy() == pytest.approx(5_000.0)
