"""
config.py — Pipeline-Konfigurations-Datenklassen

SimulationConfig  — Execution-Parameter (Balance, Fees, Slippage, Leverage)
ValidationConfig  — Validierungs- und Cache-Parameter (WFO, MC, Sensitivity)
PortfolioConfig   — Portfolio-weite Risk-Parameter (Exposure, State Machine, Allocation)

Trennung nach Verantwortung:
  SimulationConfig  → unveränderlich während eines Backtests
  ValidationConfig  → komplett optional; None-Felder deaktivieren den jeweiligen Pass
  PortfolioConfig   → optional; None deaktiviert Portfolio-Management
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SimulationConfig:
    """
    Alle Parameter die die Simulation selbst steuern.

    Args:
        balance:           Startkapital in USD
        risk_percent:      Risiko pro Trade in % des Kapitals
        entry_fee_rate:    Maker/Taker-Fee beim Einstieg (z.B. 0.0005 = 0.05 %)
        exit_fee_rate:     Maker/Taker-Fee beim Ausstieg
        slippage:          Slippage-Scalar (wird zu SlippageModel.flat() konvertiert)
        max_trade_candles: Maximale Haltedauer in 1-Minuten-Kerzen
        max_leverage:      Maximaler Hebel (Clamp in der Positionsberechnung)
    """
    balance:           float
    risk_percent:      float
    entry_fee_rate:    float
    exit_fee_rate:     float
    slippage:          float
    max_trade_candles: int
    max_leverage:      float


@dataclass
class ValidationConfig:
    """
    Alle optionalen Validierungs- und Cache-Parameter.

    Jedes Feld ist None = deaktiviert.

    Args:
        wfo_config:         Walk-Forward-Config-Dict oder None
        mc_config:          Monte-Carlo-Config-Dict  oder None
        optimizer_config:   Optuna-Optimizer-Config  oder None (für WFO)
        sensitivity_config: Sensitivity-Config-Dict  oder None
        cache_config:       Cache-Config-Dict        oder None
    """
    wfo_config:                  dict | None = field(default=None)
    mc_config:                   dict | None = field(default=None)
    optimizer_config:            dict | None = field(default=None)
    sensitivity_config:          dict | None = field(default=None)
    cache_config:                dict | None = field(default=None)
    cpcv_config:                  dict | None = field(default=None)
    portfolio_validation_config:  dict | None = field(default=None)
    regime_optimizer_config:      dict | None = field(default=None)
    wfo_allocation_enabled:       bool        = False
    correlation_blocking_enabled: bool        = False
    min_trades:                   int         = 5
    sessions:                     list[str] | None = field(default=None)


@dataclass
class PortfolioConfig:
    """
    Portfolio-weite Risk-Parameter.

    Wird von Pipeline und PortfolioOrchestrator genutzt um:
    - PortfolioExposureManager zu konfigurieren
    - RiskStateMachine zu konfigurieren
    - StrategyAllocator zu konfigurieren

    Alle Felder haben vernünftige Defaults — PortfolioConfig() ist sofort nutzbar.

    Args:
        max_exposure_per_asset: Max. Gesamt-Exposure pro Asset über alle Strategien (default 6%)
        max_total_concurrent:   Max. gleichzeitige Positionen portfolio-weit (default 5)
        correlation_threshold:  ρ-Schwelle für Korrelations-Blockierung (default 0.7)
        reduce_risk_dd:         Portfolio-DD für REDUCE_RISK  (default 10%)
        block_entries_dd:       Portfolio-DD für BLOCK_ENTRIES (default 20%)
        kill_switch_dd:         Portfolio-DD für KILL_SWITCH  (default 30%)
        daily_heat_reduce:      Tagesverlust für REDUCE_RISK  (default 3%)
        daily_heat_block:       Tagesverlust für BLOCK_ENTRIES (default 5%)
        weekly_kill:            Wochenverlust für KILL_SWITCH  (default 15%)
        recovery_dd:            DD-Schwelle für Recovery-Zähler (default 5%)
        recovery_days:          Aufeinanderfolgende Tage für Recovery (default 3)
        allocation_mode:        "inverse_vol" | "sharpe" | "equal" (default "inverse_vol")
        allocation_lookback:    Rolling-Fenster für Sharpe/Vol in Handelstagen (default 30)
        min_sharpe_to_trade:    Strategien unter diesem Sharpe bekommen 0 Kapital (default 0.0)
    """
    # Exposure
    max_exposure_per_asset: float = 0.06
    max_total_concurrent:   int   = 5
    correlation_threshold:  float = 0.7
    # State Machine
    reduce_risk_dd:         float = 0.10
    block_entries_dd:       float = 0.20
    kill_switch_dd:         float = 0.30
    daily_heat_reduce:      float = 0.03
    daily_heat_block:       float = 0.05
    weekly_kill:            float = 0.15
    recovery_dd:            float = 0.05
    recovery_days:          int   = 3
    # Allocation
    allocation_mode:             str   = "inverse_vol"
    allocation_lookback:         int   = 30
    min_sharpe_to_trade:         float = 0.0
    use_wfo_allocation:          bool  = False
    correlation_blocking_enabled: bool = False
