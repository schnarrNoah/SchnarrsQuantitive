"""
orchestrator.py — PortfolioOrchestrator

Zentrales Bindeglied zwischen Strategien, Risk-State-Machine und
Kapitalallokation. Koordiniert mehrere Strategien so dass sie:

  - denselben PortfolioExposureManager teilen (kein Klumpenrisiko)
  - dieselbe RiskStateMachine teilen (portfolio-weite Kill-Switches)
  - dynamisch Kapital via StrategyAllocator verteilt bekommen
  - nach schlechter Performance pausiert oder reduziert werden
  - bei hoher Korrelation gegenseitig geblockt werden

Zwei Betriebsmodi:

  Backtest (run_all):
    Jede Strategie läuft auf ihren Daten, der Orchestrator tracked die
    kombinierte Equity. Nach jedem Run wird der Allocator + State Machine
    aktualisiert. Beim nächsten Run fließt das in effective_risk_percent() ein.

  Live Trading (register / request_entry / on_trade_close):
    Stateful. Strategien prüfen via can_trade() ob sie handeln dürfen.
    Der Orchestrator verwaltet portfolio-weite Equity + HWM.

Typische Verwendung:

    from src.portfolio.orchestrator import PortfolioOrchestrator
    from src.portfolio.manager import PortfolioExposureManager
    from src.risk.state import RiskStateMachine
    from src.risk.allocator import StrategyAllocator

    orch = PortfolioOrchestrator.from_config(portfolio_config, total_capital=100_000)

    orch.register(london_strat)
    orch.register(nyse_strat)
    orch.register(zscore_strat)

    results = orch.run_all(data)                # Backtest-Modus
    orch.update_equity(results)                 # Equity + Allocator updaten
    print(orch.summary())
"""

from __future__ import annotations

import numpy as np
import polars as pl

from src.portfolio.manager import PortfolioExposureManager
from src.risk.allocator    import StrategyAllocator
from src.risk.state        import RiskState, RiskStateMachine

if False:
    from src.core.engine.base import BaseStrategy
    from src.core.pipeline.config import PortfolioConfig


class PortfolioOrchestrator:
    """
    Koordiniert mehrere Strategien mit geteiltem Risk-Management.

    Verwaltet:
    - PortfolioExposureManager (geteiltes Asset-Exposure-Limit)
    - RiskStateMachine         (portfolio-weite Kill-Switch-Logik)
    - StrategyAllocator        (dynamische Kapitalverteilung)
    - Equity-Tracking          (HWM, portfolio-weiter Drawdown)

    Args:
        total_capital:         Gesamtkapital in USD
        exposure_manager:      Geteilter PortfolioExposureManager
        allocator:             StrategyAllocator für Kapitalgewichtung
        state_machine:         Portfolio-weite RiskStateMachine
        min_sharpe_to_trade:   Sharpe-Schwelle; Strategien darunter werden pausiert
        correlation_threshold: ρ-Schwelle für Korrelations-Blockierung
    """

    def __init__(
        self,
        *,
        total_capital:         float = 100_000.0,
        exposure_manager:      PortfolioExposureManager,
        allocator:             StrategyAllocator,
        state_machine:         RiskStateMachine,
        min_sharpe_to_trade:   float = 0.0,
        correlation_threshold: float = 0.7,
    ):
        if total_capital <= 0:
            raise ValueError(f"total_capital muss > 0 sein, got {total_capital}")
        if not 0.0 < correlation_threshold <= 1.0:
            raise ValueError(f"correlation_threshold muss in (0, 1] liegen, got {correlation_threshold}")

        self.total_capital         = float(total_capital)
        self.exposure_manager      = exposure_manager
        self.allocator             = allocator
        self.state_machine         = state_machine
        self.min_sharpe_to_trade   = float(min_sharpe_to_trade)
        self.correlation_threshold = float(correlation_threshold)

        self._strategies:   list["BaseStrategy"] = []
        self._equity:       dict[str, float]     = {}   # strategy_name → current equity
        self._hwm:          float                = float(total_capital)
        self._daily_open:   float                = float(total_capital)
        self._weekly_open:  float                = float(total_capital)
        self._paused:       set[str]             = set()
        self._corr_blocked: set[str]             = set()

    # ── Klassenmethoden ───────────────────────────────────────────────────────

    @classmethod
    def from_config(
        cls,
        portfolio_config: "PortfolioConfig",
        *,
        total_capital: float = 100_000.0,
    ) -> "PortfolioOrchestrator":
        """
        Erzeugt einen PortfolioOrchestrator aus einer PortfolioConfig Dataclass.

        Args:
            portfolio_config: PortfolioConfig aus src.core.pipeline.config
            total_capital:    Gesamtkapital (überschreibt keinen Config-Wert —
                              kommt aus SimulationConfig.balance)

        Returns:
            Fertig konfigurierter PortfolioOrchestrator
        """
        pc = portfolio_config

        exposure_manager = PortfolioExposureManager(
            max_exposure_per_asset=pc.max_exposure_per_asset,
            max_total_concurrent=pc.max_total_concurrent,
        )
        allocator = StrategyAllocator(
            total_capital=total_capital,
            mode=pc.allocation_mode,
            lookback_days=pc.allocation_lookback,
        )
        state_machine = RiskStateMachine(
            reduce_risk_dd=pc.reduce_risk_dd,
            block_entries_dd=pc.block_entries_dd,
            kill_switch_dd=pc.kill_switch_dd,
            daily_heat_reduce=pc.daily_heat_reduce,
            daily_heat_block=pc.daily_heat_block,
            weekly_kill=pc.weekly_kill,
            recovery_dd=pc.recovery_dd,
            recovery_days=pc.recovery_days,
        )
        return cls(
            total_capital=total_capital,
            exposure_manager=exposure_manager,
            allocator=allocator,
            state_machine=state_machine,
            min_sharpe_to_trade=pc.min_sharpe_to_trade,
            correlation_threshold=pc.correlation_threshold,
        )

    # ── Strategy-Registrierung ────────────────────────────────────────────────

    def register(self, strategy: "BaseStrategy") -> "PortfolioOrchestrator":
        """
        Registriert eine Strategie im Orchestrator.

        Injiziert automatisch:
        - exposure_manager → strategy._portfolio_manager
        - state_machine    → strategy.risk._state_machine

        Args:
            strategy: Fertig konfigurierte BaseStrategy-Instanz

        Returns:
            self (für Chaining)
        """
        strategy._portfolio_manager = self.exposure_manager
        strategy.risk.attach_state_machine(self.state_machine)
        # Korrelations-Gate: Lambda referenziert _corr_blocked-Set per Referenz (kein Snapshot).
        # True = handeln erlaubt, False = korrelations-blockiert.
        strategy._corr_block_gate = lambda s=strategy: s.name not in self._corr_blocked
        self._strategies.append(strategy)
        self._equity[strategy.name] = self.total_capital / max(1, len(self._strategies))
        return self

    # ── Live Trading API ──────────────────────────────────────────────────────

    def can_trade(self, strategy_name: str) -> bool:
        """
        Prüft ob eine Strategie handeln darf.

        False wenn:
        - State Machine im BLOCK_ENTRIES oder KILL_SWITCH Zustand
        - Strategie ist pausiert (Sharpe < min_sharpe_to_trade)
        - Strategie ist korrelations-geblockt

        Args:
            strategy_name: Name der Strategie (BaseStrategy.name)
        """
        if not self.state_machine.can_enter():
            return False
        if strategy_name in self._paused:
            return False
        if strategy_name in self._corr_blocked:
            return False
        return True

    def on_trade_open(self, *, strategy_name: str, asset: str, risk_fraction: float) -> bool:
        """
        Registriert einen neuen Trade (Live Trading).

        Prüft State Machine, Pause-Status und Exposure-Limit.

        Returns:
            True  wenn Trade erlaubt und registriert
            False wenn blockiert
        """
        if not self.can_trade(strategy_name):
            return False
        return self.exposure_manager.request_entry(
            asset=asset,
            direction=1,   # PortfolioExposureManager ignoriert direction aktuell
            risk_fraction=risk_fraction,
        )

    def on_trade_close(self, *, asset: str, risk_fraction: float) -> None:
        """Gibt Exposure nach Trade-Close frei (Live Trading)."""
        self.exposure_manager.register_exit(
            asset=asset,
            direction=1,
            risk_fraction=risk_fraction,
        )

    def update_live_equity(
        self,
        strategy_name: str,
        new_equity: float,
        *,
        date_label:   str   = "",
        daily_pnl:    float = 0.0,
        weekly_pnl:   float = 0.0,
    ) -> RiskState:
        """
        Aktualisiert Equity einer Strategie und gibt neuen Risk-State zurück (Live).

        Args:
            strategy_name: Name der Strategie
            new_equity:    Neuer Equity-Wert der Strategie
            date_label:    Optionaler Datums-Label für State-History
            daily_pnl:     Kumulierter PnL des aktuellen Handelstags
            weekly_pnl:    Kumulierter PnL der aktuellen Woche

        Returns:
            Neuer RiskState des Portfolios
        """
        self._equity[strategy_name] = float(new_equity)
        portfolio_eq = self.portfolio_equity()
        self._hwm = max(self._hwm, portfolio_eq)

        return self.state_machine.update(
            portfolio_equity=portfolio_eq,
            high_water_mark=self._hwm,
            daily_pnl=daily_pnl,
            daily_open_equity=self._daily_open,
            weekly_pnl=weekly_pnl,
            date_label=date_label,
        )

    # ── Backtest API ──────────────────────────────────────────────────────────

    def update_equity(
        self,
        results: dict,
        *,
        date_label: str = "",
    ) -> RiskState:
        """
        Aktualisiert Equity + Allocator nach einem Backtest-Run.

        Typischer Aufruf nach Pipeline.run() oder WFO-Split.

        Args:
            results: {strategy_name: AssetContext} oder {strategy_name: pnl_float}
            date_label: Optionaler Datums-Label für State-History

        Returns:
            Neuer RiskState
        """
        for name, result in results.items():
            if hasattr(result, "strategy") and result.strategy is not None:
                strat = result.strategy
                if strat.trade_log is not None and strat.trade_log.height > 0:
                    final_pnl = float(strat.trade_log["pnl"].sum())
                else:
                    final_pnl = 0.0
                self._equity[name] = self.total_capital + final_pnl
                # Allocator aktualisieren
                if result.final_df is not None and "pnl" in result.final_df.columns:
                    self.allocator.update_from_equity(name, result.final_df, pnl_col="pnl")
            elif isinstance(result, (int, float)):
                self._equity[name] = float(result)

        portfolio_eq = self.portfolio_equity()
        self._hwm    = max(self._hwm, portfolio_eq)

        # Korrelationscheck aktualisieren
        self._update_correlation_blocks(results)

        # Pause-Check: Strategien mit Sharpe < min_sharpe_to_trade pausieren
        self._update_paused_strategies()

        # State Machine aktualisieren
        portfolio_pnl = portfolio_eq - self.total_capital
        daily_pnl     = portfolio_pnl   # Bei Backtest: Gesamt-PnL als Tages-Proxy
        weekly_pnl    = portfolio_pnl

        return self.state_machine.update(
            portfolio_equity=portfolio_eq,
            high_water_mark=self._hwm,
            daily_pnl=daily_pnl,
            daily_open_equity=self.total_capital,
            weekly_pnl=weekly_pnl,
            date_label=date_label,
        )

    # ── Portfolio-Metriken ────────────────────────────────────────────────────

    def portfolio_equity(self) -> float:
        """Summe der Equities aller registrierten Strategien."""
        if not self._equity:
            return self.total_capital
        return sum(self._equity.values())

    def drawdown(self) -> float:
        """
        Aktueller Portfolio-Drawdown relativ zum HWM.

        Positiv wenn unter HWM. Z.B. 0.12 = 12% unter dem Höchststand.
        """
        eq = self.portfolio_equity()
        if self._hwm <= 0:
            return 0.0
        return max(0.0, (self._hwm - eq) / self._hwm)

    def capital_allocations(self) -> dict[str, float]:
        """
        Absolutes Kapital pro Strategie basierend auf aktuellem Allocator-Stand.

        Pausierte und korrelations-geblockte Strategien bekommen 0.
        """
        weights = self.allocator.allocations()
        total   = self.allocator.total_capital

        result = {}
        for strat in self._strategies:
            name = strat.name
            if name in self._paused or name in self._corr_blocked:
                result[name] = 0.0
            else:
                result[name] = round(weights.get(name, 1.0 / max(1, len(self._strategies))) * total, 2)
        return result

    def paused_strategies(self) -> list[str]:
        """Strategien die wegen Sharpe < min_sharpe_to_trade pausiert sind."""
        return sorted(self._paused)

    def corr_blocked_strategies(self) -> list[str]:
        """Strategien die wegen hoher Korrelation mit einer stärkeren Strategie blockiert sind."""
        return sorted(self._corr_blocked)

    def risk_state(self) -> RiskState:
        """Aktueller Risk-State des Portfolios."""
        return self.state_machine.state

    # ── Diagnostik ────────────────────────────────────────────────────────────

    def summary(self) -> str:
        """Gibt einen lesbaren Überblick des Portfolio-Zustands zurück."""
        lines = [
            f"── PortfolioOrchestrator ──",
            f"  Kapital:     {self.total_capital:>12,.0f}",
            f"  Portfolio:   {self.portfolio_equity():>12,.0f}",
            f"  Drawdown:    {self.drawdown():.1%}",
            f"  Risk State:  {self.state_machine.state.value}  (×{self.state_machine.risk_multiplier():.0%})",
            f"  Strategien:  {len(self._strategies)}",
        ]
        if self._paused:
            lines.append(f"  Pausiert:    {', '.join(sorted(self._paused))}")
        if self._corr_blocked:
            lines.append(f"  Korr-Block:  {', '.join(sorted(self._corr_blocked))}")

        allocs = self.capital_allocations()
        sharpes = self.allocator.sharpes()
        for strat in self._strategies:
            name   = strat.name
            cap    = allocs.get(name, 0.0)
            sharpe = sharpes.get(name, float("nan"))
            s_str  = f"Sharpe={sharpe:+.2f}" if np.isfinite(sharpe) else "Sharpe=n/a"
            eq_str = f"Equity={self._equity.get(name, 0.0):>10,.0f}"
            note   = " [PAUSIERT]" if name in self._paused else (
                     " [KORR-BLOCK]" if name in self._corr_blocked else "")
            lines.append(f"  {name:<28} {s_str}  {eq_str}  → {cap:>10,.0f}{note}")

        return "\n".join(lines)

    def describe(self) -> dict:
        """Vollständiger Zustand als Dict — für Dashboard und Logging."""
        return {
            "total_capital":     self.total_capital,
            "portfolio_equity":  self.portfolio_equity(),
            "drawdown":          round(self.drawdown(), 4),
            "high_water_mark":   self._hwm,
            "risk_state":        self.state_machine.state.value,
            "risk_multiplier":   self.state_machine.risk_multiplier(),
            "can_enter":         self.state_machine.can_enter(),
            "n_strategies":      len(self._strategies),
            "paused":            list(self._paused),
            "corr_blocked":      list(self._corr_blocked),
            "equity_per_strat":  dict(self._equity),
            "allocations":       self.capital_allocations(),
        }

    def __repr__(self) -> str:
        return (
            f"PortfolioOrchestrator("
            f"capital={self.total_capital:,.0f}, "
            f"strategies={len(self._strategies)}, "
            f"state={self.state_machine.state.value}, "
            f"dd={self.drawdown():.1%})"
        )

    # ── Interne Logik ─────────────────────────────────────────────────────────

    def _update_paused_strategies(self) -> None:
        """Pausiert Strategien deren Allocator-Sharpe unter min_sharpe_to_trade liegt."""
        if self.min_sharpe_to_trade <= 0.0:
            self._paused.clear()
            return

        sharpes = self.allocator.sharpes()
        new_paused = set()
        for strat in self._strategies:
            s = sharpes.get(strat.name, float("nan"))
            if np.isfinite(s) and s < self.min_sharpe_to_trade:
                new_paused.add(strat.name)
        self._paused = new_paused

    def _update_correlation_blocks(self, results: dict) -> None:
        """
        Blockiert die schwächere Strategie eines hochkorrelierten Paares.

        Verwendet den Allocator-Sharpe um zu entscheiden welche der zwei
        korrelierten Strategien weniger Kapital verdient.
        """
        # Equity-Kurven extrahieren
        curves: dict[str, np.ndarray] = {}
        for name, result in results.items():
            if hasattr(result, "strategy") and result.strategy is not None:
                tl = result.strategy.trade_log
                if tl is not None and tl.height > 0:
                    curves[name] = np.cumsum(tl["pnl"].to_numpy())

        if len(curves) < 2:
            self._corr_blocked.clear()
            return

        corr_pairs = self.exposure_manager.correlation_check(
            curves, threshold=self.correlation_threshold
        )

        sharpes = self.allocator.sharpes()
        blocked: set[str] = set()

        for (a, b), rho in corr_pairs.items():
            s_a = sharpes.get(a, float("nan"))
            s_b = sharpes.get(b, float("nan"))

            # Wenn beide valid: schwächere blockieren
            if np.isfinite(s_a) and np.isfinite(s_b):
                blocked.add(a if s_a < s_b else b)
            elif not np.isfinite(s_a):
                blocked.add(a)
            elif not np.isfinite(s_b):
                blocked.add(b)

        self._corr_blocked = blocked
