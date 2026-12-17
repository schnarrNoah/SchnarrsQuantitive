"""
context.py — AssetContext

Typisierter Datenbehälter der durch die Pipeline-Stages fließt.
Ersetzt das untypisierte Dict das _run_asset() früher zurückgab.

Vorteile:
  - Attribute-Zugriff statt Dict-Lookups (r.final_df statt r["final_df"])
  - Klar definiertes Schema — neue Stages fügen Felder hinzu, kein versteckter State
  - PortfolioStage empfängt list[AssetContext] ohne Downstream-Code zu ändern
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from src.core.engine.multi_asset import MultiAssetResult


@dataclass
class AssetContext:
    """
    Ergebnis eines vollständigen per-Asset-Durchlaufs.

    Pflichtfelder (immer gesetzt):
        ticker:           Rohes Ticker-Kürzel, z.B. "BTCUSDT"
        strategy_name:    Display-Name aus config.yaml
        final_df:         Polars-DataFrame nach run_strategy()
        strategy:         Strategie-Instanz (für trade_log, pnl_col, etc.)

    Validierungsfelder (None wenn jeweiliger Pass deaktiviert):
        wfo_result:         Ergebnis WalkForwardOrchestrator.run()
        mc_result:          Ergebnis MonteCarloValidator pro Modus
        sensitivity_result: Ergebnis SensitivityAnalyzer.run()
        refine_result:      Ergebnis SensitivityRefiner.refine() oder None

    hypothesis_id: optionale Herkunfts-ID (Kanban-Karte in signals/board.json,
        siehe active_strategies[i].hypothesis_id in config.yaml) — "" wenn die
        Strategie ohne Research-Tab-Hypothese angelegt wurde.
    """
    ticker:           str
    strategy_name:    str
    final_df:         pl.DataFrame
    strategy:         object

    wfo_result:              dict | None               = field(default=None)
    hypothesis_id:           str                       = field(default="")
    mc_result:               dict | None               = field(default=None)
    sensitivity_result:      dict | None               = field(default=None)
    refine_result:           dict | None               = field(default=None)
    regime_result:           dict | None               = field(default=None)
    cpcv_result:             dict | None               = field(default=None)
    regime_optimizer_result: dict | None               = field(default=None)
    multi_asset_result:      "MultiAssetResult | None" = field(default=None)
    leg_validations:         dict | None               = field(default=None)
