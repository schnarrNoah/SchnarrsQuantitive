"""Tests for src/research/signal_registry.py"""
from __future__ import annotations

import json
import yaml
import pytest

import src.research.signal_registry as sr
from src.research.signal_registry import (
    SignalCard,
    SignalRegistry,
    load_board,
    save_board,
)


def _sample_dict():
    return {
        "label":       "CVD-Ratio>2.0",
        "instrument":  "BTCUSDT",
        "timeframe":   "1m",
        "raw_expr":    "pl.col('buy_vol') > pl.col('sell_vol') * 2.0",
        "l4_hint":     "asset.cvd_imbalance(2.0)",
        "p_corrected": 0.012,
        "status":      "PASS",
        "n_total":     1000,
        "n_signals":   142,
        "signal_rate": 0.142,
        "horizons": [
            {"n_bars": 1, "n": 142, "mean_ret": 0.0008, "std_ret": 0.001,
             "t_stat": 9.5, "p_value": 0.0001, "win_rate": 0.58, "ic": 0.12},
            {"n_bars": 3, "n": 140, "mean_ret": 0.0011, "std_ret": 0.0014,
             "t_stat": 9.3, "p_value": 0.0001, "win_rate": 0.61, "ic": 0.18},
        ],
    }


def test_signal_card_roundtrip():
    card = SignalCard.from_dict(_sample_dict())
    assert card.label == "CVD-Ratio>2.0"
    assert card.instrument == "BTCUSDT"
    out = card.to_dict()
    assert out["raw_expr"] == _sample_dict()["raw_expr"]
    assert out["horizons"][0]["ic"] == 0.12


def test_card_id_stable():
    card = SignalCard.from_dict(_sample_dict())
    # card_id should be deterministic from label+instrument+timeframe
    assert "btcusdt" in card.card_id.lower() or "cvd" in card.card_id.lower()
    assert card.card_id == SignalCard.from_dict(_sample_dict()).card_id


def test_registry_add_and_list(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    reg = SignalRegistry()
    reg.add(SignalCard.from_dict(_sample_dict()))
    cards = reg.list_cards()
    assert len(cards) == 1
    assert cards[0].label == "CVD-Ratio>2.0"


def test_registry_get(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    reg = SignalRegistry()
    card = SignalCard.from_dict(_sample_dict())
    reg.add(card)
    found = reg.get(card.card_id)
    assert found is not None
    assert found.label == card.label
    assert reg.get("nonexistent") is None


def test_registry_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    reg = SignalRegistry()
    card = SignalCard.from_dict(_sample_dict())
    reg.add(card)
    assert reg.delete(card.card_id) is True
    assert reg.list_cards() == []
    assert reg.delete(card.card_id) is False


@pytest.mark.parametrize("bad_id", [
    "../evil",
    "..",
    "a/b",
    "a\\b",
    "CARD",        # Großbuchstaben — kein gültiger Slug
    "card_1",      # Unterstrich — kein gültiger Slug
    "",
])
def test_registry_rejects_invalid_card_ids(tmp_path, monkeypatch, bad_id):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    reg = SignalRegistry()
    with pytest.raises(ValueError):
        reg.get(bad_id)
    with pytest.raises(ValueError):
        reg.delete(bad_id)


def test_registry_traversal_writes_nothing_outside_dir(tmp_path, monkeypatch):
    signals = tmp_path / "signals"
    monkeypatch.setattr(sr, "SIGNALS_DIR", signals)
    reg = SignalRegistry()
    with pytest.raises(ValueError):
        reg._path("../escape")
    assert not (tmp_path / "escape.yaml").exists()


def test_signals_dir_is_absolute():
    assert sr.SIGNALS_DIR.is_absolute()


def test_registry_list_cards_filter_by_status(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    reg = SignalRegistry()

    # Add a card with status "PASS"
    card1_dict = _sample_dict()
    card1_dict["status"] = "PASS"
    reg.add(SignalCard.from_dict(card1_dict))

    # Add a card with status "validated"
    card2_dict = _sample_dict()
    card2_dict["status"] = "validated"
    card2_dict["label"] = "Different-Signal"
    reg.add(SignalCard.from_dict(card2_dict))

    # All cards
    all_cards = reg.list_cards()
    assert len(all_cards) == 2

    # Filter by status="validated"
    validated = reg.list_cards(status="validated")
    assert len(validated) == 1
    assert validated[0].status == "validated"

    # Filter by status="PASS"
    passed = reg.list_cards(status="PASS")
    assert len(passed) == 1
    assert passed[0].status == "PASS"


def test_load_board_default(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    board = load_board()
    assert board == {"cards": []}


def test_save_and_load_board(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    board = {
        "cards": [{
            "id": "card-001",
            "label": "CVD @ London",
            "notes": "",
            "scan_config": {"templates": ["cvd_imbalance"], "combine": 2},
            "retired": False,
        }],
    }
    save_board(board)
    loaded = load_board()
    assert loaded["cards"][0]["id"] == "card-001"
    assert loaded["cards"][0]["scan_config"]["combine"] == 2


def test_load_board_migrates_legacy_phases_schema(tmp_path, monkeypatch):
    """Ein Board im alten Format (phases-Array, card["phase"]/
    ["last_scan_passed"]) darf beim Laden nicht crashen — phases entfällt,
    last_scan_passed entfällt, retired defaultet zu False."""
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    legacy_path = tmp_path / "board.json"
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(json.dumps({
        "phases": ["Idea", "Research", "Validated", "In Strategy", "Production-ready"],
        "cards": [{
            "id": "card-001", "label": "CVD @ London", "phase": "Production-ready",
            "notes": "", "scan_config": {"templates": [], "combine": 1},
            "last_scan_passed": None,
        }],
    }))
    board = load_board()
    assert "phases" not in board
    assert board["cards"] == [{
        "id": "card-001", "label": "CVD @ London", "notes": "",
        "scan_config": {"templates": [], "combine": 1}, "retired": False,
    }]


# ── Scanner-v2-Felder ────────────────────────────────────────────────────────

def _v2_card_dict():
    return {
        "label": "CVD 2.0x", "instrument": "BTCUSDT", "timeframe": "1m",
        "raw_expr": "asset.cvd_imbalance(ratio=2.0)",
        "expr": "asset.cvd_imbalance(ratio=2.0)",
        "p_corrected": 0.01, "status": "PASS",
        "n_total": 1000, "n_signals": 50, "signal_rate": 0.05,
        "horizons": [],
        "direction": "short", "ev_net": 0.0012, "cost_assumption": 0.0012,
        "split_halves": [0.001, 0.0014],
        "template": "cvd_imbalance", "params": {"ratio": 2.0},
    }


def test_card_v2_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    card = SignalCard.from_dict(_v2_card_dict())
    reg = SignalRegistry(tmp_path)
    reg.add(card)
    loaded = reg.get(card.card_id)
    assert loaded.direction == "short"
    assert loaded.ev_net == 0.0012
    assert loaded.split_halves == [0.001, 0.0014]
    assert loaded.template == "cvd_imbalance"
    assert loaded.params == {"ratio": 2.0}
    assert loaded.expr == "asset.cvd_imbalance(ratio=2.0)"


def test_old_card_without_v2_fields_still_loads():
    old = {
        "label": "Alt", "instrument": "BTCUSDT", "timeframe": "1m",
        "raw_expr": "(A) & (B)", "l4_hint": "asset.is_bullish()",
        "p_corrected": 0.02, "status": "PASS",
        "n_total": 100, "n_signals": 10, "signal_rate": 0.1, "horizons": [],
    }
    card = SignalCard.from_dict(old)
    assert card.direction == "long"
    assert card.ev_net == 0.0
    assert card.expr == "asset.is_bullish()"   # Fallback auf l4_hint
    assert card.hypothesis_id == ""            # neue Felder defaulten leer
    assert card.run_id == ""


# ── Hypothese-Herkunft (hypothesis_id/run_id) ───────────────────────────────

def test_card_with_hypothesis_id_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    card = SignalCard.from_dict({**_v2_card_dict(),
                                 "hypothesis_id": "card-a1b2c3d4",
                                 "run_id": "2026-07-22T14:00:00+00:00"})
    reg = SignalRegistry(tmp_path)
    reg.add(card)
    loaded = reg.get(card.card_id)
    assert loaded.hypothesis_id == "card-a1b2c3d4"
    assert loaded.run_id == "2026-07-22T14:00:00+00:00"


def test_card_without_hypothesis_id_defaults_empty():
    """Freier Scan ohne ausgewählte Hypothese ("ALLE") -> leere Strings,
    nicht None (einfachere Vergleiche in der Registry-Filterung)."""
    card = SignalCard.from_dict(_v2_card_dict())
    assert card.hypothesis_id == ""
    assert card.run_id == ""
