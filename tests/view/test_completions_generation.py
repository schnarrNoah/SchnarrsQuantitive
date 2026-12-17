"""Tests für src/view/tooling/completions.py — Introspektion der L3-DSL zu
Completion-Daten. Läuft gegen Fixture-Klassen, nicht gegen die echten
L3-Klassen, damit der Test nicht bei jeder neuen L3-Methode angefasst
werden muss."""
from __future__ import annotations

import json

import src.view.tooling.completions as completions_module
from src.view.tooling.completions import collect_methods, generate_completions


class _FixtureCondition:
    pass


class _FixtureAsset:
    """Fixture-Klasse — testet nur die Introspektions-Logik."""

    def __init__(self, prefix: str = ""):
        self.prefix = prefix

    @property
    def close(self) -> "float":
        """Schlusskurs dieser Kerze."""
        return 0.0

    def is_above(self, level) -> "_FixtureCondition":
        """Close liegt über dem angegebenen Level."""
        return _FixtureCondition()

    def between(self, x: int, y: "_FixtureCondition | None" = None) -> "_FixtureCondition":
        """Testet plain- und PEP-563-quoted Parameter-Annotationen."""
        return _FixtureCondition()

    def _internal_helper(self) -> None:
        """Darf nicht auftauchen — beginnt mit Unterstrich."""
        return None


class _FixtureRiskLike:
    """Klasse ohne öffentliche Dot-Methoden — nur Konstruktor (analog RiskProfile)."""

    def __init__(self, value: int = 0):
        self.value = value


def test_collect_methods_extracts_method_entry():
    entries = collect_methods([_FixtureAsset])
    is_above = next(e for e in entries if e["name"] == "is_above")
    assert is_above["owner_class"] == "_FixtureAsset"
    assert is_above["kind"] == "method"
    assert is_above["signature"] == "(level)"
    assert is_above["return_type"] == "_FixtureCondition"
    assert is_above["doc"] == "Close liegt über dem angegebenen Level."


def test_collect_methods_cleans_parameter_annotations():
    """PEP 563 (from __future__ import annotations) macht Parameter-
    Annotationen zu Strings -- str(p) rendert dabei die rohen, noch
    gequoteten Anführungszeichen mit (z.B. "x: 'int'" statt "x: int").
    Die Signatur muss dieselbe Anführungszeichen-Bereinigung durchlaufen
    wie schon der Rückgabetyp (_clean_annotation)."""
    entries = collect_methods([_FixtureAsset])
    between = next(e for e in entries if e["name"] == "between")
    assert between["signature"] == "(x: int, y: _FixtureCondition | None = None)"
    assert "'" not in between["signature"]
    assert '"' not in between["signature"]


def test_collect_methods_extracts_property_entry():
    entries = collect_methods([_FixtureAsset])
    close = next(e for e in entries if e["name"] == "close")
    assert close["kind"] == "property"
    assert close["signature"] == ""
    assert close["return_type"] == "float"
    assert close["doc"] == "Schlusskurs dieser Kerze."


def test_collect_methods_skips_underscore_names():
    entries = collect_methods([_FixtureAsset])
    names = {e["name"] for e in entries}
    assert "_internal_helper" not in names
    assert "__init__" not in names


def test_collect_methods_handles_class_without_public_methods():
    assert collect_methods([_FixtureRiskLike]) == []


def test_generate_completions_writes_methods_and_snippets(tmp_path):
    output = tmp_path / "completions.json"
    snippets = [{"trigger": "demo", "name": "Demo", "body": "demo()", "meta": "Snippet"}]
    generate_completions(output, classes=[_FixtureAsset], snippets=snippets)
    data = json.loads(output.read_text(encoding="utf-8"))
    assert any(m["name"] == "is_above" for m in data["methods"])
    assert data["snippets"] == snippets


def test_generate_completions_defaults_to_editor_snippets(tmp_path):
    from src.view.tooling.editor_snippets import EDITOR_SNIPPETS

    output = tmp_path / "completions.json"
    generate_completions(output, classes=[_FixtureAsset])
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["snippets"] == EDITOR_SNIPPETS


def test_generate_completions_keeps_last_good_file_on_failure(tmp_path, monkeypatch):
    output = tmp_path / "completions.json"
    output.write_text('{"methods": [], "snippets": []}', encoding="utf-8")

    def _broken_loader():
        raise ImportError("kaputter Import in signals/")

    monkeypatch.setattr(completions_module, "_load_default_classes", _broken_loader)
    generate_completions(output)
    assert output.read_text(encoding="utf-8") == '{"methods": [], "snippets": []}'
