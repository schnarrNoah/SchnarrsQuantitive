from __future__ import annotations

class PipelineConfigError(Exception):
    """Config ist ungültig — wird vor jeder Berechnung geworfen."""

class StrategyLoadError(Exception):
    """Strategie konnte nicht geladen oder initialisiert werden."""

class AssetLoadError(Exception):
    """Asset-Daten konnten nicht geladen werden."""

class ValidationError(Exception):
    """Fehler während WFO, Monte Carlo oder Sensitivitätsanalyse."""

class SimulationIndexError(Exception):
    """JIT-Simulator hat Indizes außerhalb [0, n-1] zurückgegeben."""