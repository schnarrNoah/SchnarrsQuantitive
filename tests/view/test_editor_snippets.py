"""Tests für src/view/tooling/editor_snippets.py."""
from __future__ import annotations

from src.view.tooling.editor_snippets import EDITOR_SNIPPETS


def test_editor_snippets_not_empty():
    assert len(EDITOR_SNIPPETS) >= 3


def test_editor_snippets_have_required_keys():
    for entry in EDITOR_SNIPPETS:
        assert set(entry.keys()) == {"trigger", "name", "body", "meta"}
        assert entry["trigger"]
        assert entry["body"]
        assert entry["meta"] == "Snippet"


def test_editor_snippets_triggers_are_unique():
    triggers = [entry["trigger"] for entry in EDITOR_SNIPPETS]
    assert len(triggers) == len(set(triggers))
