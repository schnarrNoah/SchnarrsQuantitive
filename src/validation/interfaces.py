from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
import polars as pl

from src.simulation.interfaces import BacktestResult


@dataclass
class ValidationResult:
    """Ergebnis einer Validierung."""
    metrics: dict[str, Any] = field(default_factory=dict)
    trades: pl.DataFrame | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ValidationTarget(Protocol):
    """
    Strukturelles Protokoll für alles was WFO und Optimizer optimieren können.

    WFO und Optimizer importieren nur dieses Protokoll — kein BaseStrategy.
    Jede Klasse die diese vier Methoden + zwei Attribute hat, ist kompatibel.

    Implementiert von BaseStrategy via run(), clone(), resolved_params().
    """

    name:    str
    pnl_col: str

    def run(
        self,
        data: pl.DataFrame,
        filter_settings: dict,
    ) -> BacktestResult:
        """Führt Backtest durch und gibt BacktestResult zurück."""
        ...

    def clone(
        self,
        params: dict,
        *,
        override_risk_percent: float | None = None,
    ) -> "ValidationTarget":
        """Gibt neue Instanz mit überschriebenen Params zurück."""
        ...

    def optuna_space(self, trial) -> dict:
        """Gibt den Optuna-Suchraum als {param_name: suggested_value} zurück."""
        ...

    def resolved_params(self) -> dict:
        """Gibt alle PARAMS-Definitionen (inkl. MRO) zurück."""
        ...


class Validator(ABC):
    """Interface für alle Validierungs-Backends (WFO, MC, Sensitivity, etc.)."""

    @abstractmethod
    def validate(
        self,
        strategy,
        data: pl.DataFrame,
        config: dict[str, Any],
    ) -> ValidationResult:
        """Führt die Validierung durch und gibt ein strukturiertes Ergebnis zurück."""