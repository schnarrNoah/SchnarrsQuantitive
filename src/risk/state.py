"""
state.py — Risk State Machine

Vierstufiges Zustandsmodell das das Portfolio-Risiko dynamisch anpasst:

    NORMAL        → Voller Einsatz (risk_multiplier = 1.0)
    REDUCE_RISK   → Halber Einsatz (risk_multiplier = 0.5)
    BLOCK_ENTRIES → Keine neuen Entries (risk_multiplier = 0.0)
    KILL_SWITCH   → Keine Entries, alle Positionen schließen (risk_multiplier = 0.0)

Übergänge werden durch portfolio-weite Drawdown-Grenzen und tägliche/
wöchentliche Verlust-Limits ausgelöst. Recovery setzt erst ein wenn das
Portfolio mehrere aufeinanderfolgende Tage unter dem Recovery-Threshold bleibt.

Typische Verwendung (Backtest-Post-Hoc):
    sm = RiskStateMachine()
    for day in trading_days:
        sm.update(
            portfolio_equity=equity[day],
            high_water_mark=hwm,
            daily_pnl=pnl[day],
            daily_open_equity=open_equity[day],
            weekly_pnl=weekly_pnl[day],
        )
        if not sm.can_enter():
            skip_all_entries()
        risk_percent = base_risk * sm.risk_multiplier()

Typische Verwendung (Live Trading):
    sm = RiskStateMachine(reduce_risk_dd=0.08, kill_switch_dd=0.25)
    if not sm.can_enter():
        return  # kein Order absenden
    effective_risk = strat.risk.sizer.risk_percent * sm.risk_multiplier()
"""

from __future__ import annotations

from enum import Enum


# ── State Enum ────────────────────────────────────────────────────────────────

class RiskState(Enum):
    NORMAL        = "normal"
    REDUCE_RISK   = "reduce_risk"
    BLOCK_ENTRIES = "block_entries"
    KILL_SWITCH   = "kill_switch"


_MULTIPLIERS: dict[RiskState, float] = {
    RiskState.NORMAL:        1.0,
    RiskState.REDUCE_RISK:   0.5,
    RiskState.BLOCK_ENTRIES: 0.0,
    RiskState.KILL_SWITCH:   0.0,
}


# ── RiskStateMachine ──────────────────────────────────────────────────────────

class RiskStateMachine:
    """
    Portfolio-weite Risk State Machine.

    Wechselt Zustände basierend auf Portfolio-Drawdown und täglichen/
    wöchentlichen Verlusten. Recovery erfordert mehrere aufeinanderfolgende
    Tage unter dem Recovery-Threshold.

    Args:
        reduce_risk_dd:    Portfolio-DD-Schwelle für REDUCE_RISK  (default 10%)
        block_entries_dd:  Portfolio-DD-Schwelle für BLOCK_ENTRIES (default 20%)
        kill_switch_dd:    Portfolio-DD-Schwelle für KILL_SWITCH   (default 30%)
        daily_heat_reduce: Tagesverlust-Schwelle für REDUCE_RISK   (default 3%)
        daily_heat_block:  Tagesverlust-Schwelle für BLOCK_ENTRIES (default 5%)
        weekly_kill:       Wochenverlust-Schwelle für KILL_SWITCH  (default 15%)
        recovery_dd:       Portfolio-DD muss unter diesem Wert sein für Recovery (default 5%)
        recovery_days:     Aufeinanderfolgende Tage unter recovery_dd bis zu NORMAL (default 3)
    """

    def __init__(
        self,
        *,
        reduce_risk_dd:    float = 0.10,
        block_entries_dd:  float = 0.20,
        kill_switch_dd:    float = 0.30,
        daily_heat_reduce: float = 0.03,
        daily_heat_block:  float = 0.05,
        weekly_kill:       float = 0.15,
        recovery_dd:       float = 0.05,
        recovery_days:     int   = 3,
    ):
        _validate_thresholds(
            reduce_risk_dd, block_entries_dd, kill_switch_dd,
            daily_heat_reduce, daily_heat_block, weekly_kill,
            recovery_dd, recovery_days,
        )

        self.reduce_risk_dd    = float(reduce_risk_dd)
        self.block_entries_dd  = float(block_entries_dd)
        self.kill_switch_dd    = float(kill_switch_dd)
        self.daily_heat_reduce = float(daily_heat_reduce)
        self.daily_heat_block  = float(daily_heat_block)
        self.weekly_kill       = float(weekly_kill)
        self.recovery_dd       = float(recovery_dd)
        self.recovery_days     = int(recovery_days)

        self._state:              RiskState = RiskState.NORMAL
        self._recovery_streak:    int       = 0
        self._state_history:      list[tuple[str, RiskState]] = []

    # ── Core API ─────────────────────────────────────────────────────────────

    def update(
        self,
        *,
        portfolio_equity:  float,
        high_water_mark:   float,
        daily_pnl:         float,
        daily_open_equity: float,
        weekly_pnl:        float,
        date_label:        str = "",
    ) -> RiskState:
        """
        Berechnet den neuen Zustand basierend auf aktuellen Portfolio-Werten.

        Reihenfolge: Eskalation hat Vorrang vor Recovery.
        Tägliche Limits können nur bis BLOCK_ENTRIES eskalieren (nicht KILL_SWITCH).

        Args:
            portfolio_equity:  Aktueller Portfolio-Wert
            high_water_mark:   Höchster bisheriger Portfolio-Wert (HWM)
            daily_pnl:         Kumulierter PnL des aktuellen Handelstags
            daily_open_equity: Portfolio-Wert zu Beginn des Handelstags
            weekly_pnl:        Kumulierter PnL der aktuellen Woche
            date_label:        Optionaler Label für State-History (z.B. "2025-01-15")

        Returns:
            Neuer RiskState
        """
        portfolio_dd   = _drawdown(portfolio_equity, high_water_mark)
        daily_loss_pct = _loss_pct(daily_pnl, daily_open_equity)
        weekly_loss_pct = _loss_pct(weekly_pnl, high_water_mark)

        # ── Eskalation (Vorrang vor Recovery) ────────────────────────────────
        new_state = self._compute_target_state(portfolio_dd, daily_loss_pct, weekly_loss_pct)

        # ── Recovery: nur wenn kein Eskalationsgrund ──────────────────────────
        if new_state == self._state:
            if portfolio_dd <= self.recovery_dd:
                self._recovery_streak += 1
            else:
                self._recovery_streak = 0

            if (self._recovery_streak >= self.recovery_days
                    and self._state != RiskState.NORMAL):
                new_state = _one_step_down(self._state)
                self._recovery_streak = 0
        else:
            # Zustandsänderung durch Eskalation — Reset Recovery
            self._recovery_streak = 0

        if new_state != self._state:
            self._state_history.append((date_label, new_state))
            self._state = new_state

        return self._state

    def can_enter(self) -> bool:
        """True wenn neue Entries erlaubt sind (NORMAL oder REDUCE_RISK)."""
        return self._state in (RiskState.NORMAL, RiskState.REDUCE_RISK)

    def risk_multiplier(self) -> float:
        """
        Faktor der auf risk_percent angewendet wird.

        NORMAL=1.0, REDUCE_RISK=0.5, BLOCK_ENTRIES=0.0, KILL_SWITCH=0.0
        """
        return _MULTIPLIERS[self._state]

    @property
    def state(self) -> RiskState:
        """Aktueller Zustand."""
        return self._state

    @property
    def state_history(self) -> list[tuple[str, RiskState]]:
        """Liste aller (date_label, new_state) Übergänge — älteste zuerst."""
        return list(self._state_history)

    def reset(self) -> None:
        """Setzt State Machine zurück auf NORMAL (z.B. zwischen Backtest-Runs)."""
        self._state           = RiskState.NORMAL
        self._recovery_streak = 0
        self._state_history   = []

    # ── Diagnostik ────────────────────────────────────────────────────────────

    def describe(self) -> dict:
        """
        Gibt aktuellen Zustand und alle Schwellwerte als Dict zurück.

        Nützlich für Dashboards und Logging.
        """
        return {
            "state":              self._state.value,
            "risk_multiplier":    self.risk_multiplier(),
            "can_enter":          self.can_enter(),
            "recovery_streak":    self._recovery_streak,
            "thresholds": {
                "reduce_risk_dd":    self.reduce_risk_dd,
                "block_entries_dd":  self.block_entries_dd,
                "kill_switch_dd":    self.kill_switch_dd,
                "daily_heat_reduce": self.daily_heat_reduce,
                "daily_heat_block":  self.daily_heat_block,
                "weekly_kill":       self.weekly_kill,
                "recovery_dd":       self.recovery_dd,
                "recovery_days":     self.recovery_days,
            },
        }

    def __repr__(self) -> str:
        mult = self.risk_multiplier()
        return (
            f"RiskStateMachine(state={self._state.value}, "
            f"multiplier={mult:.0%}, "
            f"recovery_streak={self._recovery_streak}/{self.recovery_days})"
        )

    # ── Interne Logik ─────────────────────────────────────────────────────────

    def _compute_target_state(
        self,
        portfolio_dd:    float,
        daily_loss_pct:  float,
        weekly_loss_pct: float,
    ) -> RiskState:
        """
        Bestimmt Ziel-State basierend auf aktuellen Werten.

        Eskalation: KILL_SWITCH schlägt BLOCK_ENTRIES schlägt REDUCE_RISK.
        Tägliche Limits eskalieren maximal bis BLOCK_ENTRIES (kein Kill via Daily).
        Wöchentlicher Kill oder Portfolio-Kill → KILL_SWITCH.
        """
        # KILL_SWITCH: Portfolio-DD oder Wochenverlust
        if portfolio_dd >= self.kill_switch_dd or weekly_loss_pct >= self.weekly_kill:
            return RiskState.KILL_SWITCH

        # BLOCK_ENTRIES: Portfolio-DD oder Tagesverlust
        if portfolio_dd >= self.block_entries_dd or daily_loss_pct >= self.daily_heat_block:
            return RiskState.BLOCK_ENTRIES

        # REDUCE_RISK: Portfolio-DD oder Tagesverlust
        if portfolio_dd >= self.reduce_risk_dd or daily_loss_pct >= self.daily_heat_reduce:
            return RiskState.REDUCE_RISK

        # Keine Eskalation → aktueller State bleibt (Recovery wird separat berechnet)
        return self._state


# ── Hilfsfunktionen ───────────────────────────────────────────────────────────

def _drawdown(equity: float, hwm: float) -> float:
    """(hwm - equity) / hwm — positiv wenn unter HWM."""
    if hwm <= 0:
        return 0.0
    return max(0.0, (hwm - equity) / hwm)


def _loss_pct(pnl: float, reference: float) -> float:
    """Verlust als positiver Anteil des Referenzwerts. 0 wenn Gewinn."""
    if reference <= 0:
        return 0.0
    return max(0.0, -pnl / reference)


def _one_step_down(state: RiskState) -> RiskState:
    """Recovery: einen Schritt Richtung NORMAL."""
    steps = {
        RiskState.KILL_SWITCH:   RiskState.BLOCK_ENTRIES,
        RiskState.BLOCK_ENTRIES: RiskState.REDUCE_RISK,
        RiskState.REDUCE_RISK:   RiskState.NORMAL,
        RiskState.NORMAL:        RiskState.NORMAL,
    }
    return steps[state]


def _validate_thresholds(
    reduce_dd, block_dd, kill_dd,
    heat_reduce, heat_block, weekly_kill,
    recovery_dd, recovery_days,
) -> None:
    if not (0 < reduce_dd < block_dd < kill_dd <= 1.0):
        raise ValueError(
            f"DD-Schwellen müssen aufsteigend sein: "
            f"0 < reduce_risk_dd ({reduce_dd}) < block_entries_dd ({block_dd}) "
            f"< kill_switch_dd ({kill_dd}) ≤ 1.0"
        )
    if not (0 < heat_reduce < heat_block <= 1.0):
        raise ValueError(
            f"Heat-Schwellen müssen aufsteigend sein: "
            f"0 < daily_heat_reduce ({heat_reduce}) < daily_heat_block ({heat_block}) ≤ 1.0"
        )
    if not (0 < weekly_kill <= 1.0):
        raise ValueError(f"weekly_kill muss in (0, 1] liegen, got {weekly_kill}")
    if not (0 < recovery_dd < reduce_dd):
        raise ValueError(
            f"recovery_dd ({recovery_dd}) muss in (0, reduce_risk_dd={reduce_dd}) liegen"
        )
    if recovery_days < 1:
        raise ValueError(f"recovery_days muss >= 1 sein, got {recovery_days}")
