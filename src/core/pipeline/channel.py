from __future__ import annotations

import threading
from collections.abc import Callable

from src.core.pipeline.context import AssetContext


class ResultChannel:
    """
    Thread-sicherer Pub/Sub-Bus für fertige AssetContext-Ergebnisse.

    Aufruf-Reihenfolge:
      subscribe() — im Haupt-Thread, vor run()
      publish()   — im Haupt-Thread, nach as_completed()
      snapshot()  — aus Flask-Worker-Threads des Dashboards

    Der Lock schützt _results gegen concurrent reads (Flask) während
    der Haupt-Thread noch publisht. Callbacks werden NACH dem Lock-Release
    gefeuert, damit ein Callback publish() aufrufen kann ohne Deadlock.
    """

    def __init__(self) -> None:
        self._lock:      threading.Lock = threading.Lock()
        self._results:   list[AssetContext] = []
        self._callbacks: list[Callable[[AssetContext], None]] = []
        self.portfolio_validation: dict | None = None
        self.orchestrator_state:   dict | None = None

    def subscribe(self, fn: Callable[[AssetContext], None]) -> None:
        """Registriert einen Subscriber. Nicht thread-safe — vor run() aufrufen."""
        self._callbacks.append(fn)

    def publish(self, result: AssetContext) -> None:
        """Fügt ein Ergebnis hinzu und benachrichtigt alle Subscriber synchron."""
        with self._lock:
            self._results.append(result)
        for fn in self._callbacks:
            fn(result)

    def snapshot(self) -> list[AssetContext]:
        """Gibt eine Kopie der aktuellen Ergebnisliste zurück."""
        with self._lock:
            return list(self._results)

    def __len__(self) -> int:
        with self._lock:
            return len(self._results)
