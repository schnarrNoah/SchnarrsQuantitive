"""
manager.py — RiskManager: L4-API für Strategien

Der RiskManager ist das zentrale Objekt über das L4-Strategien ihr
Risk-Profil konfigurieren. Er orchestriert PositionSizer und ExitRules
und liefert via build_sim_params() den typisierten Parameter-Container
für den JIT-Simulator.

Verwendung in Strategien (L4):

    class MyStrategy(BaseStrategy):
        PARAMS = {
            "break_even_r": Param(1.0, low=0.5, high=2.0, step=0.5),
            "stagnation":   Param(30,  low=10,  high=90),
        }

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            # RiskManager befüllen — vollständige L4-Ownership
            (self.risk
                .break_even_at(self.break_even_r)
                .exit_on_stagnation(self.stagnation))

Feste (nicht optimierbare) Werte:

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.risk.break_even_at(1.0).trailing_stop(1.0)
"""

from __future__ import annotations

import numpy as np
import polars as pl

from src.risk.exits import ExitRules
from src.risk.heat import HeatManager
from src.risk.sizer import PositionSizer

if False:
    from src.risk.state import RiskStateMachine  # TYPE_CHECKING only


class RiskManager:
    """
    Orchestriert Position-Sizing (PositionSizer) und Exit-Regeln (ExitRules).

    Wird von BaseStrategy als self.risk bereitgestellt.
    Strategien befüllen ihn in __init__ über die fluente API.

    Alle Methoden geben self zurück für Chaining:
        self.risk.break_even_at(1.0).trailing_stop(1.0).exit_on_stagnation(30)

    Subkomponenten:
        self.risk.sizer   → PositionSizer (risk_percent, max_leverage, kelly)
        self.risk.exits   → ExitRules     (alle Exit-Trigger)
    """

    def __init__(
        self,
        risk_percent:      float,
        *,
        max_leverage:      float = 10.0,
        max_concurrent:    int   = 1,
        max_trade_candles: int   = 390,
    ):
        self.sizer = PositionSizer(
            risk_percent,
            max_leverage=max_leverage,
            max_concurrent=max_concurrent,
        )
        self.exits = ExitRules(max_trade_candles=max_trade_candles)
        self.heat  = HeatManager()
        self._state_machine: "RiskStateMachine | None" = None

    # ── Dynamic Exit API ─────────────────────────────────────────────────────

    def break_even_at(self, r: float, *, long: bool = True, short: bool = True) -> "RiskManager":
        """SL auf Entry verschieben sobald der Trade N×R im Profit ist."""
        self.exits.break_even_at(float(r), long=long, short=short)
        return self

    def trailing_stop(self, r: float, *, long: bool = True, short: bool = True) -> "RiskManager":
        """SL wandert N×R hinter dem besten erreichten Preis."""
        self.exits.trailing_stop(float(r), long=long, short=short)
        return self

    def take_profit_partial(
        self, r: float, size: float = 0.5, *, long: bool = True, short: bool = True
    ) -> "RiskManager":
        """Teilposition bei N×R Profit schließen. Rest läuft mit SL auf Entry weiter."""
        self.exits.take_profit_partial(float(r), size, long=long, short=short)
        return self

    # ── Force Exit API ────────────────────────────────────────────────────────

    def max_hold(self, candles: int) -> "RiskManager":
        """Force-Close nach N Kerzen (Timeout). Überschreibt max_trade_candles."""
        self.exits.max_hold(int(candles))
        return self

    def exit_on_stagnation(self, bars: int) -> "RiskManager":
        """Exit wenn N Kerzen in Folge der Close gegen die Entry-Seite läuft."""
        self.exits.exit_on_stagnation(int(bars))
        return self

    def exit_on_adverse_delta(self, bars: int) -> "RiskManager":
        """Exit wenn N Kerzen in Folge der Order-Flow gegen den Trade läuft."""
        self.exits.exit_on_adverse_delta(int(bars))
        return self

    def close_at_session_end(self, session: str) -> "RiskManager":
        """
        Force-Close aller offenen Positionen auf der letzten Kerze der Session.
        exit_reason=9. Schützt vor Overnight-Gaps.

        Args:
            session: Session-Key ('as', 'lo', 'ny', 'sy')
        """
        self.exits.close_at_session_end(session)
        return self

    # ── Account Heat API ──────────────────────────────────────────────────────

    def daily_loss_limit(self, max_loss_pct: float) -> "RiskManager":
        """
        Tägliche Verlust-Bremse: keine neuen Entries wenn Tagesverlust
        max_loss_pct × Tagesstart-Kapital überschreitet.

        Für Live-Trading: prüfe risk.heat.can_enter(daily_pnl, day_open_balance).

        Args:
            max_loss_pct: z.B. 0.05 = 5% tägliche Verlust-Bremse
        """
        self.heat.daily_loss_limit(max_loss_pct)
        return self

    def weekly_drawdown_limit(self, max_dd_pct: float) -> "RiskManager":
        """
        Wöchentliche Drawdown-Bremse.

        Args:
            max_dd_pct: z.B. 0.10 = 10% wöchentlicher Drawdown-Limit
        """
        self.heat.weekly_drawdown_limit(max_dd_pct)
        return self

    def heat_params(self) -> dict[str, float]:
        """
        Gibt Account-Heat-Grenzen zurück für Live-Trading-Checks.

        Beispiel (Live Trading):
            params = strat.risk.heat_params()
            if current_daily_pnl < -params["daily_loss_limit"] * day_open_balance:
                skip_entry()
        """
        return self.heat.params()

    # ── State Machine API ─────────────────────────────────────────────────────

    def attach_state_machine(self, sm: "RiskStateMachine") -> "RiskManager":
        """
        Injiziert eine portfolio-weite RiskStateMachine.

        Danach berücksichtigt effective_risk_percent() den risk_multiplier.
        Typisch vom PortfolioOrchestrator aufgerufen — nicht direkt in Strategien.
        """
        self._state_machine = sm
        return self

    def effective_risk_percent(self) -> float:
        """
        risk_percent × risk_multiplier der State Machine.

        Ohne State Machine identisch zu sizer.risk_percent.
        """
        mult = self._state_machine.risk_multiplier() if self._state_machine else 1.0
        return self.sizer.risk_percent * mult

    def can_enter(self) -> bool:
        """
        True wenn die State Machine neue Entries erlaubt.

        Ohne State Machine immer True.
        """
        if self._state_machine is None:
            return True
        return self._state_machine.can_enter()

    # ── Scalping API ──────────────────────────────────────────────────────────

    def velocity_exit(self, *, atr_fraction: float, bars: int) -> "RiskManager":
        """
        Fast-Exit wenn Momentum für N Kerzen unter atr_fraction × ATR fällt.
        exit_reason=7. Benötigt 'atr'-Spalte im DataFrame.

        Args:
            atr_fraction: Minimale price velocity relativ zur ATR (z.B. 0.3 = 30% ATR/Bar)
            bars:         Konsekutive stall-Bars bis zum Exit
        """
        self.exits.velocity_exit(atr_fraction=atr_fraction, bars=bars)
        return self

    def dynamic_tp(
        self,
        *,
        tp2_r:                      float,
        rsi_long_max:               float = 0.0,
        rsi_short_min:              float = 0.0,
        tp_extend_absorption_ratio: float = 0.0,
    ) -> "RiskManager":
        """
        Zweites TP-Ziel (TP2) in R. Aktiviert via Trigger-Bedingungen.
        exit_reason=8 wenn TP2 getroffen.

        Args:
            tp2_r:                      Erweitertes TP-Ziel in R
            rsi_long_max:               Long-Trigger wenn RSI < Schwelle (0 = ignorieren)
            rsi_short_min:              Short-Trigger wenn RSI > Schwelle (0 = ignorieren)
            tp_extend_absorption_ratio: Vol-Ratio für Absorptions-Trigger (0 = ignorieren)
        """
        self.exits.dynamic_tp(
            tp2_r=tp2_r,
            rsi_long_max=rsi_long_max,
            rsi_short_min=rsi_short_min,
            tp_extend_absorption_ratio=tp_extend_absorption_ratio,
        )
        return self

    def absorption_wait(self, *, ratio: float, max_bars: int) -> "RiskManager":
        """
        Bei TP: Warte auf Gegenseite-Absorption bevor geschlossen wird.
        Benötigt buy_vol/sell_vol-Spalten.

        Args:
            ratio:    Vol-Ratio Schwelle (z.B. 2.5 = buy_vol 2.5× sell_vol)
            max_bars: Maximale Wartezeit in Kerzen
        """
        self.exits.absorption_wait(ratio=ratio, max_bars=max_bars)
        return self

    def build_sim_params(self, df: pl.DataFrame, force_exit_arr: np.ndarray) -> "SimParams":
        """
        Baut den typisierten Parameter-Container für run_simulation().

        Ersetzt to_jit_params() + compute_risk_signals(): liest alle Skalare
        direkt von sizer/exits/scalping (typisierter Attributzugriff statt
        Dict-Strings) und berechnet die Per-Bar-Trigger-Arrays inline.

        Sitzt zwischen generate_signals() und jit_simulator() in run_backtest().
        """
        from src.simulation.executor import SimParams

        cfg = self.exits._scalping
        n   = len(df)

        if not cfg.active:
            velocity_stall          = np.zeros(n, dtype=np.bool_)
            tp_extend_trigger_long  = np.zeros(n, dtype=np.bool_)
            tp_extend_trigger_short = np.zeros(n, dtype=np.bool_)
        else:
            from src.risk.scalping import RiskLayer
            scalping_signals        = RiskLayer(cfg).compute(df)
            velocity_stall          = scalping_signals["velocity_stall"]
            tp_extend_trigger_long  = scalping_signals["tp_extend_trigger_long"]
            tp_extend_trigger_short = scalping_signals["tp_extend_trigger_short"]

        session_key = self.exits._session_end_key
        if session_key and "t" in df.columns:
            from src.indicators.session_extrema import SessionProcessor
            start_sec, end_sec = SessionProcessor.SESSIONS[session_key]
            t_int = (
                df["t"].dt.hour().cast(pl.Int32) * 3600 +
                df["t"].dt.minute().cast(pl.Int32) * 60 +
                df["t"].dt.second().cast(pl.Int32)
            ).to_numpy()
            if start_sec > end_sec:  # Mitternacht-überspannende Session (z.B. Sydney)
                active = (t_int >= start_sec) | (t_int <= end_sec)
            else:
                active = (t_int >= start_sec) & (t_int <= end_sec)
            session_end_arr               = np.zeros(n, dtype=np.bool_)
            session_end_arr[:-1]          = active[:-1] & ~active[1:]
            session_end_arr[-1]           = active[-1]
        else:
            session_end_arr = np.zeros(n, dtype=np.bool_)

        return SimParams(
            max_concurrent          = self.sizer.max_concurrent,
            max_trade_candles       = self.exits.max_trade_candles,
            max_leverage            = self.sizer.max_leverage,
            risk_per_trade_cap      = self.sizer.risk_per_trade_cap,
            stagnation_exit_bars    = self.exits.stagnation_exit_bars,
            delta_exit_bars         = self.exits.delta_exit_bars,
            break_even_r_long       = self.exits.break_even_r_long,
            break_even_r_short      = self.exits.break_even_r_short,
            trailing_r_long         = self.exits.trailing_r_long,
            trailing_r_short        = self.exits.trailing_r_short,
            tp1_r_long              = self.exits.tp1_r_long,
            tp1_r_short             = self.exits.tp1_r_short,
            tp1_size                = self.exits.tp1_size,
            tp2_r_long              = cfg.tp2_r,
            tp2_r_short             = cfg.tp2_r,
            absorption_ratio        = cfg.absorption_ratio,
            absorption_max_bars     = cfg.absorption_max_bars,
            velocity_stall          = velocity_stall,
            tp_extend_trigger_long  = tp_extend_trigger_long,
            tp_extend_trigger_short = tp_extend_trigger_short,
            session_end_arr         = session_end_arr,
            force_exit_arr          = force_exit_arr,
        )

    # ── Sizing API ────────────────────────────────────────────────────────────

    def fixed_fraction(self, percent: float) -> "RiskManager":
        """
        Überschreibt risk_percent mit einem festen Wert.

        Nützlich wenn eine Strategie ein anderes Risiko als das
        Framework-Default aus config.yaml nutzen soll.
        """
        if not 0 < percent <= 1.0:
            raise ValueError(f"fixed_fraction: percent muss in (0, 1] liegen, got {percent}")
        self.sizer.risk_percent = float(percent)
        return self

    def risk_per_trade_cap(self, cap: float) -> "RiskManager":
        """
        Absoluter Geld-Cap auf das Risiko pro Trade.

        Verhindert dass ein einzelner Trade mehr als N USD riskiert —
        unabhängig davon was risk_percent * Kapital ergeben würde.

        Beispiel: Bei 100.000 € Kapital und risk_percent=2% wäre das Risiko
        normalerweise 2.000 €. Mit risk_per_trade_cap(500) wird es auf 500 €
        gecappt — das entspricht effektiv 0.5% Risiko auf dem aktuellen Konto.

        Nützlich wenn das Konto stark gewachsen ist und absolute Verluste
        kontrolliert werden sollen, nicht nur prozentuale.

        Args:
            cap: Maximales Dollar-Risiko pro Trade (z.B. 500.0). 0 = deaktiviert.
        """
        if cap < 0:
            raise ValueError(f"risk_per_trade_cap muss >= 0 sein, got {cap}")
        self.sizer.risk_per_trade_cap = float(cap)
        return self

    def kelly_fraction(self, fraction: float = 0.5) -> "RiskManager":
        """
        Aktiviert Kelly-basiertes adaptives Sizing für WFO.

        Nach dem IS-Lauf: strat.risk.sizer.apply_kelly(is_trade_log)
        → risk_percent wird für den OOS-Lauf automatisch angepasst.

        Args:
            fraction: Kelly-Fraktion (0.5 = Half-Kelly empfohlen)
        """
        self.sizer.use_kelly(fraction)
        return self

    def __repr__(self) -> str:
        sm_str   = f"\n  state={self._state_machine.state.value}" if self._state_machine else ""
        heat_str = f"\n  {self.heat!r}" if (self.heat._daily_loss_limit or self.heat._weekly_loss_limit) else ""
        return f"RiskManager(\n  {self.sizer!r}\n  {self.exits!r}{heat_str}{sm_str}\n)"
