"""
registry.py — zentrale Registrierung aller Dashboard-Backends.

Die Pipeline wählt das Backend über config.yaml (dashboard: v2|v3);
neue Versionen brauchen nur eine Klasse + einen Loader-Eintrag hier.
Loader statt direkter Klassen-Referenzen, damit ein Backend erst beim
tatsächlichen Start importiert wird.

Rezept für eine neue Version: siehe docs/view_architecture.md.

Nicht zu verwechseln mit src/research/signal_registry.py (SignalRegistry —
Persistenz für Hypothesen/Signal-Karten) — ähnlicher Name, unabhängiger Zweck.
"""
from __future__ import annotations

from typing import Callable

from src.view.interfaces import VisualizerBackend


def _load_v2() -> type[VisualizerBackend]:
    from src.view.webviewer_v2 import VisualizerV2
    return VisualizerV2


def _load_v3() -> type[VisualizerBackend]:
    from src.view.webviewer_v3 import VisualizerV3
    return VisualizerV3


_BACKENDS: dict[str, Callable[[], type[VisualizerBackend]]] = {
    "v2": _load_v2,
    "v3": _load_v3,
}


def available_versions() -> list[str]:
    return sorted(_BACKENDS)


def register_backend(
    *,
    version: str,
    loader: Callable[[], type[VisualizerBackend]],
) -> None:
    """Registriert ein zusätzliches Backend (z.B. experimentelles v5)."""
    _BACKENDS[version] = loader


def create_visualizer(*, version: str, channel) -> VisualizerBackend:
    loader = _BACKENDS.get(version)
    if loader is None:
        raise ValueError(
            f"Unbekannte Dashboard-Version {version!r} in config.yaml — "
            f"verfügbar: {', '.join(available_versions())}"
        )
    return loader()(channel=channel)
