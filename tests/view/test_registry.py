"""Tests für src/view/registry.py — Backend-Auswahl per Version-String."""
from __future__ import annotations

import pytest

import src.view.registry as registry
from src.view.interfaces import VisualizerBackend


class _DummyChannel:
    def snapshot(self):
        return []


def test_available_versions_contains_all_active():
    assert {"v2", "v3"} <= set(registry.available_versions())


@pytest.mark.parametrize("version, class_name", [
    ("v2", "VisualizerV2"),
    ("v3", "VisualizerV3"),
])
def test_create_visualizer_returns_correct_backend(version, class_name):
    viz = registry.create_visualizer(version=version, channel=_DummyChannel())
    assert isinstance(viz, VisualizerBackend)
    assert type(viz).__name__ == class_name


def test_unknown_version_raises_with_available_list():
    with pytest.raises(ValueError) as exc:
        registry.create_visualizer(version="v9", channel=_DummyChannel())
    msg = str(exc.value)
    assert "v9" in msg
    for v in ("v2", "v3"):
        assert v in msg


def test_register_backend_roundtrip(monkeypatch):
    # Registry-Mutation auf Testdauer begrenzen
    monkeypatch.setattr(registry, "_BACKENDS", dict(registry._BACKENDS))

    class _VisualizerVX(VisualizerBackend):
        def show(self) -> None:
            pass

    registry.register_backend(version="vx", loader=lambda: _VisualizerVX)
    viz = registry.create_visualizer(version="vx", channel=_DummyChannel())
    assert isinstance(viz, _VisualizerVX)
    assert "vx" in registry.available_versions()
