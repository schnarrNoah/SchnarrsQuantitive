"""Smoke tests for src/view/tabs/lifecycle.py — vereinheitlichtes
Lifecycle-Board (Hypothese-Kanban + gecodete Strategien), Nachfolger des
früheren research.py::kanban_layout."""
from __future__ import annotations

import src.research.signal_registry as sr
from src.view.tabs.lifecycle import (
    lifecycle_layout,
    register_lifecycle_callbacks,
    _lifecycle_entries,
    _retire_card,
)
from dash import Dash, html


def _ids(component, acc=None):
    """Sammelt rekursiv alle component-ids eines Dash-Trees."""
    acc = acc if acc is not None else set()
    cid = getattr(component, "id", None)
    if isinstance(cid, str):
        acc.add(cid)
    elif isinstance(cid, dict) and "type" in cid:
        acc.add(cid["type"])
    children = getattr(component, "children", None)
    if children is not None and not isinstance(children, (list, tuple)):
        children = [children]
    for child in children or []:
        if hasattr(child, "to_plotly_json"):
            _ids(child, acc)
    return acc


def _collect_ids(component, found: set) -> None:
    if hasattr(component, "id"):
        cid = component.id
        if isinstance(cid, str):
            found.add(cid)
    children = getattr(component, "children", None)
    if children is None:
        return
    if isinstance(children, (list, tuple)):
        for child in children:
            _collect_ids(child, found)
    elif hasattr(children, "id") or hasattr(children, "children"):
        _collect_ids(children, found)


def _isolate_board(tmp_path, monkeypatch):
    import src.research.signal_registry as _sr_mod
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    monkeypatch.setattr(_sr_mod, "SIGNALS_DIR", tmp_path)


def _isolate_config(tmp_path, monkeypatch):
    import src.view.api.config_api as config_api
    config_path = tmp_path / "config.yaml"
    config_path.write_text("active_strategies: []\n")
    monkeypatch.setattr(config_api, "CONFIG_PATH", config_path)
    return config_path


# ── lifecycle_layout ─────────────────────────────────────────────────────────

def test_lifecycle_layout_returns_div(tmp_path, monkeypatch):
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    result = lifecycle_layout({})
    assert isinstance(result, html.Div)


def test_lifecycle_layout_required_ids(tmp_path, monkeypatch):
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    layout = lifecycle_layout({})
    ids: set[str] = set()
    _collect_ids(layout, ids)
    required = {"v3-res-card-pending-delete", "v3-res-card-confirm-delete"}
    missing = required - ids
    assert not missing, f"Missing IDs: {sorted(missing)}"


def test_lifecycle_layout_has_no_new_hypothesis_controls(tmp_path, monkeypatch):
    """Anlegen ("+ NEUE HYPOTHESE") lebt seit der Sidebar-Vereinheitlichung in
    der RESEARCH-Sidebar (siehe tests/view/test_research_tab.py) — LIFECYCLE
    ist reine Übersicht und darf nichts anlegen."""
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    layout = lifecycle_layout({})
    ids: set[str] = set()
    _collect_ids(layout, ids)
    moved_away = {
        "v3-res-new-card", "v3-res-new-modal", "v3-res-new-label",
        "v3-res-new-save", "v3-res-new-cancel", "v3-res-board-refresh",
    }
    assert not (moved_away & ids)


def test_lifecycle_layout_empty_board(tmp_path, monkeypatch):
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    layout = lifecycle_layout({})
    assert isinstance(layout, html.Div)


def test_lifecycle_layout_places_card_in_idea_column_by_default(tmp_path, monkeypatch):
    """Eine neue Karte ohne scan_config/PASS/Config-Eintrag landet in der
    IDEA-Spalte (abgeleitet, nicht mehr über ein gespeichertes "phase"-Feld)."""
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [{"id": "card-aaa", "label": "CVD @ London", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    })
    layout = lifecycle_layout({})
    layout_str = str(layout)
    assert "CVD @ London" in layout_str
    idea_idx = layout_str.index("IDEA")
    label_idx = layout_str.index("CVD @ London")
    assert idea_idx < label_idx  # Karte steht nach der IDEA-Spaltenüberschrift


def test_lifecycle_layout_places_card_in_scanning_column(tmp_path, monkeypatch):
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [{"id": "card-bbb", "label": "VWAP Bounce", "notes": "",
                   "scan_config": {"templates": ["bullish_candle"], "combine": 2},
                   "retired": False}],
    })
    layout_str = str(lifecycle_layout({}))
    assert "VWAP Bounce" in layout_str
    scanning_idx = layout_str.index("SCANNING")
    label_idx = layout_str.index("VWAP Bounce")
    assert scanning_idx < label_idx


def test_lifecycle_card_has_delete_button(tmp_path, monkeypatch):
    """Jede Hypothesen-Karte trägt einen "×"-Löschen-Button (pattern-id
    v3-res-card-delete), damit sie über den Bestätigungsdialog löschbar ist."""
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [{"id": "card-aaa", "label": "CVD @ London", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    })
    ids = _ids(lifecycle_layout({}))
    assert "v3-res-card-delete" in ids


def test_lifecycle_card_shows_derived_pass_count(tmp_path, monkeypatch):
    """Der Grün-Rahmen/PASS-Text einer Karte wird live aus PASS-SignalCards
    der Registry abgeleitet, gefiltert nach hypothesis_id."""
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [
            {"id": "card-with-pass", "label": "Has Signal", "notes": "",
             "scan_config": {"templates": [], "combine": 1}, "retired": False},
            {"id": "card-without-pass", "label": "No Signal", "notes": "",
             "scan_config": {"templates": [], "combine": 1}, "retired": False},
        ],
    })
    reg = sr.SignalRegistry(directory=tmp_path)
    reg.add(sr.SignalCard(
        label="Sig", instrument="BTCUSDT", timeframe="1m", raw_expr="x",
        expr="asset.is_bullish()", p_corrected=0.01, status="PASS",
        n_total=100, n_signals=10, signal_rate=0.1, horizons=[],
        hypothesis_id="card-with-pass", run_id="2026-07-21T12:00:00+00:00",
    ))

    layout_str = str(lifecycle_layout({}))
    assert "1 PASS · zuletzt 2026-07-21T12:00:00+00:00" in layout_str
    no_signal_idx = layout_str.index("No Signal")
    assert "PASS" not in layout_str[no_signal_idx:no_signal_idx + 200]

    validated_idx = layout_str.index("VALIDATED SIGNAL")
    has_signal_idx = layout_str.index("Has Signal")
    assert validated_idx < has_signal_idx  # in der VALIDATED SIGNAL-Spalte


def test_lifecycle_card_shows_code_strategy_button_only_with_pass(tmp_path, monkeypatch):
    """"🔗 Als Strategie coden" darf nur auf Karten mit ≥1 PASS-Signal
    erscheinen, sonst könnte man eine unvalidierte Idee direkt in den
    DEV-Trichter schieben."""
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [
            {"id": "card-with-pass", "label": "Has Signal", "notes": "",
             "scan_config": {"templates": [], "combine": 1}, "retired": False},
            {"id": "card-without-pass", "label": "No Signal", "notes": "",
             "scan_config": {"templates": [], "combine": 1}, "retired": False},
        ],
    })
    reg = sr.SignalRegistry(directory=tmp_path)
    reg.add(sr.SignalCard(
        label="Sig", instrument="BTCUSDT", timeframe="1m", raw_expr="x",
        expr="asset.is_bullish()", p_corrected=0.01, status="PASS",
        n_total=100, n_signals=10, signal_rate=0.1, horizons=[],
        hypothesis_id="card-with-pass", run_id="2026-07-21T12:00:00+00:00",
    ))

    ids = _ids(lifecycle_layout({}))
    assert "v3-res-code-strategy" in ids

    layout_str = str(lifecycle_layout({}))
    has_signal_idx = layout_str.index("Has Signal")
    no_signal_idx = layout_str.index("No Signal")
    assert "v3-res-code-strategy" in layout_str[has_signal_idx:has_signal_idx + 1500]
    assert "v3-res-code-strategy" not in layout_str[no_signal_idx:no_signal_idx + 1500]


def test_lifecycle_card_hides_actions_when_retired(tmp_path, monkeypatch):
    """Eine bereits verworfene Karte zeigt weder "Verwerfen" noch "Als
    Strategie coden" nochmal an — retired ist ein Terminal-Zustand."""
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [{"id": "card-x", "label": "Given Up", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": True}],
    })
    layout_str = str(lifecycle_layout({}))
    assert "Given Up" in layout_str
    assert "🗑 Verwerfen" not in layout_str
    retired_idx = layout_str.index("RETIRED")
    label_idx = layout_str.index("Given Up")
    assert retired_idx < label_idx


def test_lifecycle_layout_shows_coded_strategy_from_config(tmp_path, monkeypatch):
    """Eine Hypothese mit config.yaml-Eintrag (hypothesis_id gesetzt), aber
    ohne echten Run, landet in der CODED-Spalte statt weiter als offene
    Hypothese-Karte zu erscheinen."""
    _isolate_board(tmp_path, monkeypatch)
    config_path = _isolate_config(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [{"id": "card-x", "label": "CVD @ London", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    })
    config_path.write_text(
        "active_strategies:\n"
        "  - active: false\n"
        "    module_name: src.strategy.cvd_london\n"
        "    class_name: StrategyNameStrategy\n"
        "    display_name: CVD @ London\n"
        "    hypothesis_id: card-x\n"
    )
    layout_str = str(lifecycle_layout({}))
    coded_idx = layout_str.index("'CODED'")
    label_idx = layout_str.index("CVD @ London")
    assert coded_idx < label_idx


def test_lifecycle_entries_strategy_entry_from_strats(tmp_path, monkeypatch):
    """Eine bereits gelaufene Strategie (mit hypothesis_id in strats) taucht
    als Strategie-Eintrag unter ihrem echten Status auf, nicht mehr als
    offene Hypothese-Karte — auch wenn die Board-Karte noch existiert."""
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [{"id": "card-x", "label": "CVD @ London", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    })
    strats = {"CVD Strat": {"name": "CVD Strat", "role": "superstrat",
                             "hypothesis_id": "card-x", "status": "validated",
                             "sharpe": 1.4}}
    entries = _lifecycle_entries(strats)
    kinds = [(e["kind"], e["stage"]) for e in entries]
    assert ("strategy", "validated") in kinds
    assert not any(e["kind"] == "hypothesis" and e["card"]["id"] == "card-x"
                   for e in entries)


def test_lifecycle_entries_strategy_without_hypothesis_still_shown(tmp_path, monkeypatch):
    """Bestehende Strategien ohne hypothesis_id (der Normalfall vor Phase 2)
    dürfen nicht verschwinden — sie erscheinen weiterhin unter ihrem Status."""
    _isolate_board(tmp_path, monkeypatch)
    _isolate_config(tmp_path, monkeypatch)
    strats = {"Legacy Strat": {"name": "Legacy Strat", "role": "superstrat",
                                "hypothesis_id": "", "status": "paper",
                                "sharpe": 0.9}}
    entries = _lifecycle_entries(strats)
    assert any(e["kind"] == "strategy" and e["name"] == "Legacy Strat"
               and e["stage"] == "paper" for e in entries)


# ── _retire_card ─────────────────────────────────────────────────────────────

def test_retire_card_sets_flag(tmp_path, monkeypatch):
    _isolate_board(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [{"id": "card-x", "label": "X", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    })
    assert _retire_card("card-x") is True
    board = sr.load_board()
    assert board["cards"][0]["retired"] is True


def test_retire_card_returns_false_for_unknown_card(tmp_path, monkeypatch):
    _isolate_board(tmp_path, monkeypatch)
    sr.save_board({"cards": []})
    assert _retire_card("does-not-exist") is False


# ── _code_strategy_from_card (moved from research.py) ────────────────────────

def _strategy_api_env(tmp_path, monkeypatch):
    import src.view.api.strategy_api as strategy_api
    import src.view.api.config_api as config_api

    strategy_dir = tmp_path / "strategy"
    strategy_dir.mkdir()
    (strategy_dir / "_template.py").write_text(
        "from src.strategy.base_strategy import BaseStrategy\n\n"
        "class StrategyNameStrategy(BaseStrategy):\n    pass\n"
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text("active_strategies: []\n")

    monkeypatch.setattr(strategy_api, "STRATEGY_DIR", strategy_dir)
    monkeypatch.setattr(config_api, "CONFIG_PATH", config_path)
    _isolate_board(tmp_path, monkeypatch)
    return strategy_dir, config_path


def test_code_strategy_from_card_scaffolds_file_and_config_entry(tmp_path, monkeypatch):
    strategy_dir, config_path = _strategy_api_env(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [{"id": "card-x", "label": "CVD @ London", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    })

    from src.view.tabs.lifecycle import _code_strategy_from_card
    final_name = _code_strategy_from_card("card-x")

    assert final_name == "cvd_london.py"
    assert (strategy_dir / final_name).exists()
    assert "class StrategyNameStrategy" in (strategy_dir / final_name).read_text()

    import yaml
    config = yaml.safe_load(config_path.read_text())
    entries = config["active_strategies"]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["active"] is False
    assert entry["module_name"] == "src.strategy.cvd_london"
    assert entry["display_name"] == "CVD @ London"
    assert entry["hypothesis_id"] == "card-x"


def test_code_strategy_from_card_dedupes_filename_on_repeat_click(tmp_path, monkeypatch):
    _strategy_api_env(tmp_path, monkeypatch)
    sr.save_board({
        "cards": [{"id": "card-x", "label": "CVD @ London", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    })

    from src.view.tabs.lifecycle import _code_strategy_from_card
    first = _code_strategy_from_card("card-x")
    second = _code_strategy_from_card("card-x")

    assert first == "cvd_london.py"
    assert second == "cvd_london_2.py"


def test_code_strategy_from_card_returns_none_for_unknown_card(tmp_path, monkeypatch):
    _strategy_api_env(tmp_path, monkeypatch)
    sr.save_board({"cards": []})

    from src.view.tabs.lifecycle import _code_strategy_from_card
    assert _code_strategy_from_card("does-not-exist") is None


# ── register_lifecycle_callbacks ──────────────────────────────────────────────

def test_register_lifecycle_callbacks_no_raise():
    """register_lifecycle_callbacks must wire to a Dash app without raising."""
    app = Dash(__name__, suppress_callback_exceptions=True)
    register_lifecycle_callbacks(app, {})


def test_register_lifecycle_callbacks_idempotent_import():
    import importlib
    import src.view.tabs.lifecycle as mod
    importlib.reload(mod)
    assert hasattr(mod, "lifecycle_layout")
    assert hasattr(mod, "register_lifecycle_callbacks")
