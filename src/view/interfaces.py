from __future__ import annotations

from abc import ABC, abstractmethod


class VisualizerBackend(ABC):
    """
    Interface für alle Visualisierungs-Backends.

    Neue Implementierungen (z.B. statischer HTML-Export, CLI-Tabelle, Notebook)
    erben von dieser Klasse und implementieren show().

    Verwendung in runner.py:
        viz: VisualizerBackend = Visualizer(channel=channel)
        viz.show()

    channel muss eine .snapshot() -> list[AssetContext] Methode besitzen.
    """

    def __init__(self, channel) -> None:
        self._channel = channel

    @property
    def asset_results(self) -> list:
        return self._channel.snapshot()

    @abstractmethod
    def show(self) -> None:
        """Startet die Visualisierung (blockierend oder non-blockierend)."""
        ...