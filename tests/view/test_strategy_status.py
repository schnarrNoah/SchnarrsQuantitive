"""
M4: Strategie-Status & Promotion-Empfehlung.

Jede Strategie trägt einen Lebenszyklus-Status (candidate → validated →
paper → deployed, retired als manuelle Endstation), persistiert in
meta.json des Runs:

  - result_store: save_run schreibt status (Default candidate), load_run
    liest ihn zurück; set_strategy_status() ändert ihn nachträglich.
  - gates: DEFAULT_GATE_TARGETS["strategy"] (min_sharpe / max_drawdown_percent
    / min_trades, Backtest-Metriken) für candidate→validated→paper.
    DEFAULT_GATE_TARGETS["deployment_transition"] (window_days / min_trades /
    min_pnl / min_win_rate / min_sharpe, rollierende Live-Paper-Performance)
    für paper<->deployed. recommend_promotion() ist reine Logik, empfiehlt
    die nächste Stufe oder nennt die verfehlten Checks; bei auto_apply wird
    paper<->deployed direkt geschrieben (wallet._strategy_table). retired
    bleibt eine rein manuelle Entscheidung.
  - wallet: Strategie-Tabelle zeigt STATUS-, EMPFEHLUNG- und RANK-Spalte.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from src.view.data_prep import make_strat_dict


def _sample_df() -> pl.DataFrame:
    n = 40
    ts = [datetime(2026, 1, 5) + timedelta(hours=i) for i in range(n)]
    pnl = [10_000.0 + 12.0 * i for i in range(n)]
    return pl.DataFrame({
        "t":     pl.Series(ts, dtype=pl.Datetime("us")),
        "pnl_x": pl.Series(pnl, dtype=pl.Float64),
    })


def _view(*, name: str = "Strat A") -> dict:
    return make_strat_dict(
        name=name, df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None, role="superstrat",
    )


def _save(tmp_path, views):
    from src.view.result_store import save_run
    return save_run(
        strategy_views=views, portfolio_validation={},
        orchestrator_state={}, results_root=tmp_path / "results",
    )


# ── Persistenz in meta.json ──────────────────────────────────────────────────

def test_save_run_defaults_status_to_candidate(tmp_path):
    from src.view.result_store import load_run
    run_dir = _save(tmp_path, [_view()])
    view = load_run(run_directory=run_dir)[0]
    assert view["status"] == "candidate"


def test_save_run_preserves_view_status(tmp_path):
    from src.view.result_store import load_run
    view = _view()
    view["status"] = "paper"
    run_dir = _save(tmp_path, [view])
    assert load_run(run_directory=run_dir)[0]["status"] == "paper"


def test_set_strategy_status_updates_meta(tmp_path):
    from src.view.result_store import load_run, set_strategy_status
    run_dir = _save(tmp_path, [_view(name="Strat A")])
    set_strategy_status(run_directory=run_dir, strategy_name="Strat A",
                        status="validated")
    assert load_run(run_directory=run_dir)[0]["status"] == "validated"


def test_set_strategy_status_rejects_invalid_status(tmp_path):
    from src.view.result_store import set_strategy_status
    run_dir = _save(tmp_path, [_view(name="Strat A")])
    with pytest.raises(ValueError):
        set_strategy_status(run_directory=run_dir, strategy_name="Strat A",
                            status="moonshot")


def test_set_strategy_status_unknown_strategy_raises(tmp_path):
    from src.view.result_store import set_strategy_status
    run_dir = _save(tmp_path, [_view(name="Strat A")])
    with pytest.raises(ValueError):
        set_strategy_status(run_directory=run_dir, strategy_name="Gibt Es Nicht",
                            status="validated")


# ── Gate-Targets für die Strategie-Ebene ─────────────────────────────────────

def test_strategy_targets_have_defaults_and_merge():
    from src.view.gates import resolve_gate_targets
    targets = resolve_gate_targets(config={})
    assert targets["strategy"]["min_sharpe"] > 0
    assert targets["strategy"]["max_drawdown_percent"] > 0
    assert targets["strategy"]["min_trades"] >= 1

    merged = resolve_gate_targets(config={
        "gates": {"strategy": {"min_trades": 100}},
    })
    assert merged["strategy"]["min_trades"] == 100
    assert merged["strategy"]["min_sharpe"] == targets["strategy"]["min_sharpe"]


# ── recommend_promotion ──────────────────────────────────────────────────────

def _targets():
    from src.view.gates import resolve_gate_targets
    return resolve_gate_targets(config={
        "gates": {"strategy": {"min_sharpe": 1.0,
                               "max_drawdown_percent": 25.0,
                               "min_trades": 30}},
    })


def _passing_view(*, status: str) -> dict:
    return {"name": "S", "status": status,
            "sharpe": 1.5, "max_dd": 10.0, "n_trades": 50}


def test_recommend_promotion_candidate_passes_to_validated():
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(view=_passing_view(status="candidate"),
                              targets=_targets())
    assert rec["current"] == "candidate"
    assert rec["recommended"] == "validated"
    assert rec["reasons"] == []


def test_recommend_promotion_validated_passes_to_paper():
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(view=_passing_view(status="validated"),
                              targets=_targets())
    assert rec["recommended"] == "paper"


def test_recommend_promotion_missing_status_counts_as_candidate():
    from src.view.gates import recommend_promotion
    view = _passing_view(status="candidate")
    del view["status"]
    rec = recommend_promotion(view=view, targets=_targets())
    assert rec["current"] == "candidate"
    assert rec["recommended"] == "validated"


def test_recommend_promotion_fail_names_reasons():
    from src.view.gates import recommend_promotion
    view = {"name": "S", "status": "candidate",
            "sharpe": 0.2, "max_dd": 40.0, "n_trades": 5}
    rec = recommend_promotion(view=view, targets=_targets())
    assert rec["recommended"] is None
    assert len(rec["reasons"]) == 3   # Sharpe, MaxDD, Trades alle verfehlt


def test_recommend_promotion_retired_gets_no_recommendation():
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(view=_passing_view(status="retired"), targets=_targets())
    assert rec["current"] == "retired"
    assert rec["recommended"] is None


@pytest.mark.parametrize("status", ["paper", "deployed"])
def test_recommend_promotion_paper_deployed_without_rolling_data_no_recommendation(status):
    """Ohne rollierende Live-Daten (rolling=None) darf paper<->deployed nicht
    auto-flippen — sonst würde ein fehlendes Argument still eine Promotion/
    Demotion vortäuschen."""
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(view=_passing_view(status=status), targets=_targets())
    assert rec["current"] == status
    assert rec["recommended"] is None
    assert rec["reasons"]


# ── recommend_promotion: paper <-> deployed (rollierende Live-Performance) ───

def test_recommend_promotion_paper_to_deployed_when_all_criteria_pass():
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(
        view=_passing_view(status="paper"), targets=_targets(),
        rolling={"n_trades": 8, "pnl": 120.0, "win_rate": 62.0, "sharpe": 1.2, "window_days": 14},
    )
    assert rec["recommended"] == "deployed"
    assert rec["reasons"] == []


def test_recommend_promotion_paper_stays_without_enough_live_trades():
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(
        view=_passing_view(status="paper"), targets=_targets(),
        rolling={"n_trades": 2, "pnl": 50.0, "win_rate": 60.0, "sharpe": 1.0, "window_days": 14},
    )
    assert rec["recommended"] is None
    assert rec["reasons"]


def test_recommend_promotion_paper_stays_when_win_rate_too_low():
    """Direkt das Nutzer-Beispiel: Win-Rate < 50% blockiert die Promotion,
    obwohl PnL und Sharpe passen würden."""
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(
        view=_passing_view(status="paper"), targets=_targets(),
        rolling={"n_trades": 8, "pnl": 120.0, "win_rate": 35.0, "sharpe": 1.2, "window_days": 14},
    )
    assert rec["recommended"] is None
    assert any("Winrate" in r for r in rec["reasons"])


def test_recommend_promotion_deployed_to_paper_demotion_on_non_positive_pnl():
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(
        view=_passing_view(status="deployed"), targets=_targets(),
        rolling={"n_trades": 6, "pnl": -30.0, "win_rate": 60.0, "sharpe": 1.0, "window_days": 14},
    )
    assert rec["recommended"] == "paper"
    assert rec["reasons"]


def test_recommend_promotion_deployed_to_paper_demotion_on_low_win_rate():
    """Nutzer-Beispiel: Win-Rate der letzten X Trades < 50% -> Demotion,
    selbst wenn PnL/Sharpe noch positiv sind."""
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(
        view=_passing_view(status="deployed"), targets=_targets(),
        rolling={"n_trades": 6, "pnl": 40.0, "win_rate": 30.0, "sharpe": 0.8, "window_days": 14},
    )
    assert rec["recommended"] == "paper"
    assert any("Winrate" in r for r in rec["reasons"])


def test_recommend_promotion_deployed_stays_when_all_criteria_pass():
    from src.view.gates import recommend_promotion
    rec = recommend_promotion(
        view=_passing_view(status="deployed"), targets=_targets(),
        rolling={"n_trades": 6, "pnl": 40.0, "win_rate": 55.0, "sharpe": 0.8, "window_days": 14},
    )
    assert rec["recommended"] is None
    assert rec["reasons"] == []


# ── collect_live_rolling ──────────────────────────────────────────────────────

def test_collect_live_rolling_only_covers_paper_and_deployed_strategies(monkeypatch):
    from src.view.gates import collect_live_rolling

    calls = []

    def _fake_load(*, strategy_name):
        calls.append(strategy_name)
        return pl.DataFrame()

    def _fake_rolling(*, live_trades, window_days):
        return {"n_trades": 3, "pnl": 10.0, "win_rate": 60.0, "sharpe": 0.5,
                "window_days": window_days}

    monkeypatch.setattr("src.live.results.load_live_trades", _fake_load)
    monkeypatch.setattr("src.live.decay.rolling_window_stats", _fake_rolling)

    strats = {
        "A": {"status": "paper", "role": "superstrat"},
        "B": {"status": "candidate", "role": "superstrat"},
        "C": {"status": "deployed", "role": "leg"},
    }
    result = collect_live_rolling(strats=strats, window_days=14)
    assert set(result.keys()) == {"A"}
    assert calls == ["A"]


# ── Wallet-Tabelle zeigt Status + Empfehlung ─────────────────────────────────

def test_wallet_table_shows_status_and_recommendation():
    from src.view.tabs.wallet import wallet_layout
    view = _view(name="Strat A")
    view["status"] = "candidate"
    view["sharpe"] = 1.5
    view["max_dd"] = 10.0
    view["n_trades"] = 50
    out = str(wallet_layout([view], manifest={
        "config": {"backtest": {"balance": 10_000}},
        "portfolio_validation": {},
    }))
    assert "STATUS" in out
    assert "CANDIDATE" in out
    assert "VALIDATED" in out     # Empfehlungs-Spalte: → VALIDATED


# ── M6: Status per Dropdown setzen ───────────────────────────────────────────

def test_wallet_status_column_is_editable_dropdown():
    from src.view.gates import STRATEGY_STATUSES
    from src.view.tabs.wallet import _strategy_table
    view = _view(name="Strat A")
    view.update({"status": "candidate", "sharpe": 1.5,
                 "max_dd": 10.0, "n_trades": 50})
    from src.view.gates import resolve_gate_targets
    table = _strategy_table([view], targets=resolve_gate_targets(config={}))
    status_col = next(c for c in table.columns if c["id"] == "status")
    assert status_col.get("presentation") == "dropdown"
    assert status_col.get("editable") is True
    options = {o["value"] for o in table.dropdown["status"]["options"]}
    assert options == {s.upper() for s in STRATEGY_STATUSES}


def test_apply_status_change_calls_result_store(monkeypatch, tmp_path):
    import src.view.tabs.wallet as wallet
    calls = {}

    def _fake_set(*, run_directory, strategy_name, status):
        calls.update(run_directory=run_directory,
                     strategy_name=strategy_name, status=status)

    monkeypatch.setattr("src.view.result_store.set_strategy_status", _fake_set)
    monkeypatch.setattr("src.view.result_store.latest_run_directory",
                        lambda **_kw: tmp_path)

    changed = wallet.apply_status_change(
        rows=[{"name": "Strat A", "status": "PAPER"}],
        previous_rows=[{"name": "Strat A", "status": "CANDIDATE"}],
    )
    assert changed == "Strat A → paper"
    assert calls["strategy_name"] == "Strat A"
    assert calls["status"] == "paper"
    assert calls["run_directory"] == tmp_path


def test_apply_status_change_ignores_no_diff():
    import src.view.tabs.wallet as wallet
    rows = [{"name": "Strat A", "status": "CANDIDATE"}]
    assert wallet.apply_status_change(rows=rows, previous_rows=rows) is None


# ── RANK-Spalte + paper<->deployed Auto-Flip in der Wallet-Tabelle ───────────

def _rolling(*, n_trades: int, pnl: float, win_rate: float = 60.0, sharpe: float = 1.0) -> dict:
    return {"n_trades": n_trades, "pnl": pnl, "win_rate": win_rate, "sharpe": sharpe,
            "window_days": 14}


def test_strategy_table_has_rank_column_sorted_by_default():
    from src.view.gates import resolve_gate_targets
    from src.view.tabs.wallet import _strategy_table
    view = _view(name="Strat A")
    view.update({"status": "candidate", "sharpe": 1.5, "max_dd": 10.0, "n_trades": 50})
    table = _strategy_table([view], targets=resolve_gate_targets(config={}))
    assert any(c["id"] == "score" for c in table.columns)
    assert table.sort_by == [{"column_id": "score", "direction": "desc"}]


def test_strategy_table_auto_applies_paper_to_deployed(monkeypatch, tmp_path):
    import src.view.tabs.wallet as wallet
    from src.view.gates import resolve_gate_targets

    calls = {}
    monkeypatch.setattr("src.view.result_store.set_strategy_status",
                        lambda **kw: calls.update(kw))
    monkeypatch.setattr("src.view.result_store.latest_run_directory",
                        lambda **_kw: tmp_path)

    view = _view(name="Strat A")
    view.update({"status": "paper", "sharpe": 1.5, "max_dd": 10.0, "n_trades": 50})
    targets = resolve_gate_targets(config={})
    rolling_by_strategy = {"Strat A": _rolling(n_trades=8, pnl=120.0)}

    table = wallet._strategy_table([view], targets=targets,
                                   rolling_by_strategy=rolling_by_strategy)
    assert calls == {"run_directory": tmp_path, "strategy_name": "Strat A", "status": "deployed"}
    assert table.data[0]["status"] == "DEPLOYED"
    assert "AUTO" in table.data[0]["promotion"]


def test_strategy_table_does_not_auto_apply_when_disabled(monkeypatch, tmp_path):
    import src.view.tabs.wallet as wallet
    from src.view.gates import resolve_gate_targets

    called = []
    monkeypatch.setattr("src.view.result_store.set_strategy_status",
                        lambda **kw: called.append(kw))
    monkeypatch.setattr("src.view.result_store.latest_run_directory",
                        lambda **_kw: tmp_path)

    view = _view(name="Strat A")
    view.update({"status": "paper", "sharpe": 1.5, "max_dd": 10.0, "n_trades": 50})
    targets = resolve_gate_targets(
        config={"gates": {"deployment_transition": {"auto_apply": False}}})
    rolling_by_strategy = {"Strat A": _rolling(n_trades=8, pnl=120.0)}

    table = wallet._strategy_table([view], targets=targets,
                                   rolling_by_strategy=rolling_by_strategy)
    assert called == []
    assert table.data[0]["status"] == "PAPER"
    assert table.data[0]["promotion"] == "→ DEPLOYED"
