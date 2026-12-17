"""Tests für RiskStateMachine (src/risk/state.py)."""

import pytest
from src.risk.state import RiskState, RiskStateMachine, _drawdown, _loss_pct


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sm():
    return RiskStateMachine(
        reduce_risk_dd=0.10,
        block_entries_dd=0.20,
        kill_switch_dd=0.30,
        daily_heat_reduce=0.03,
        daily_heat_block=0.05,
        weekly_kill=0.15,
        recovery_dd=0.05,
        recovery_days=3,
    )


def _update(sm, *, portfolio_dd=0.0, daily_loss=0.0, weekly_loss=0.0, equity=100_000.0):
    """Hilfsfunktion: Übergänge mit einfachen %-Werten auslösen."""
    hwm      = equity / (1.0 - portfolio_dd) if portfolio_dd < 1.0 else equity * 10
    day_open = equity / (1.0 - daily_loss)   if daily_loss  < 1.0 else equity * 10
    week_ref = hwm
    return sm.update(
        portfolio_equity  = equity,
        high_water_mark   = hwm,
        daily_pnl         = -(daily_loss * day_open),
        daily_open_equity = day_open,
        weekly_pnl        = -(weekly_loss * week_ref),
        date_label        = "test",
    )


# ── Grundzustand ──────────────────────────────────────────────────────────────

def test_initial_state(sm):
    assert sm.state == RiskState.NORMAL
    assert sm.risk_multiplier() == 1.0
    assert sm.can_enter() is True


# ── Validation ────────────────────────────────────────────────────────────────

def test_invalid_thresholds_not_ascending():
    with pytest.raises(ValueError, match="aufsteigend"):
        RiskStateMachine(reduce_risk_dd=0.20, block_entries_dd=0.10, kill_switch_dd=0.30)

def test_invalid_recovery_dd_too_high():
    with pytest.raises(ValueError, match="recovery_dd"):
        RiskStateMachine(reduce_risk_dd=0.10, recovery_dd=0.12)

def test_invalid_recovery_days():
    with pytest.raises(ValueError, match="recovery_days"):
        RiskStateMachine(recovery_days=0)


# ── Eskalation: Portfolio-DD ──────────────────────────────────────────────────

def test_escalate_to_reduce_risk_via_dd(sm):
    state = _update(sm, portfolio_dd=0.11)
    assert state == RiskState.REDUCE_RISK
    assert sm.risk_multiplier() == 0.5
    assert sm.can_enter() is True


def test_escalate_to_block_entries_via_dd(sm):
    state = _update(sm, portfolio_dd=0.21)
    assert state == RiskState.BLOCK_ENTRIES
    assert sm.risk_multiplier() == 0.0
    assert sm.can_enter() is False


def test_escalate_to_kill_switch_via_dd(sm):
    state = _update(sm, portfolio_dd=0.31)
    assert state == RiskState.KILL_SWITCH
    assert sm.risk_multiplier() == 0.0
    assert sm.can_enter() is False


# ── Eskalation: Tägliche Heat ─────────────────────────────────────────────────

def test_escalate_to_reduce_risk_via_daily_heat(sm):
    state = _update(sm, daily_loss=0.04)
    assert state == RiskState.REDUCE_RISK


def test_escalate_to_block_entries_via_daily_heat(sm):
    state = _update(sm, daily_loss=0.06)
    assert state == RiskState.BLOCK_ENTRIES


def test_daily_heat_cannot_trigger_kill_switch(sm):
    # Täglicher Heat eskaliert maximal bis BLOCK_ENTRIES
    state = _update(sm, daily_loss=0.99)
    assert state == RiskState.BLOCK_ENTRIES


# ── Eskalation: Wöchentlicher Kill ────────────────────────────────────────────

def test_escalate_to_kill_switch_via_weekly(sm):
    state = _update(sm, weekly_loss=0.16)
    assert state == RiskState.KILL_SWITCH


# ── Recovery ──────────────────────────────────────────────────────────────────

def test_recovery_requires_multiple_days(sm):
    # Erst eskalieren
    _update(sm, portfolio_dd=0.11)
    assert sm.state == RiskState.REDUCE_RISK

    # Einen Tag Recovery — noch nicht genug
    _update(sm, portfolio_dd=0.02)
    assert sm.state == RiskState.REDUCE_RISK

    # Zweiten Tag
    _update(sm, portfolio_dd=0.02)
    assert sm.state == RiskState.REDUCE_RISK

    # Dritten Tag → Recovery
    _update(sm, portfolio_dd=0.02)
    assert sm.state == RiskState.NORMAL


def test_recovery_resets_on_new_escalation(sm):
    _update(sm, portfolio_dd=0.11)
    assert sm.state == RiskState.REDUCE_RISK

    _update(sm, portfolio_dd=0.02)  # 1 Tag Recovery-Streak
    assert sm._recovery_streak == 1

    # Neuer Druck — Streak wird zurückgesetzt
    _update(sm, portfolio_dd=0.11)
    assert sm._recovery_streak == 0


def test_recovery_is_step_by_step(sm):
    # Direkt zu KILL_SWITCH
    _update(sm, portfolio_dd=0.31)
    assert sm.state == RiskState.KILL_SWITCH

    # 3 Tage Recovery → BLOCK_ENTRIES (nicht direkt NORMAL)
    for _ in range(3):
        _update(sm, portfolio_dd=0.02)
    assert sm.state == RiskState.BLOCK_ENTRIES

    # Nochmals 3 Tage → REDUCE_RISK
    for _ in range(3):
        _update(sm, portfolio_dd=0.02)
    assert sm.state == RiskState.REDUCE_RISK

    # Nochmals 3 Tage → NORMAL
    for _ in range(3):
        _update(sm, portfolio_dd=0.02)
    assert sm.state == RiskState.NORMAL


# ── Priorität: Eskalation > Recovery ─────────────────────────────────────────

def test_escalation_beats_recovery(sm):
    _update(sm, portfolio_dd=0.11)  # REDUCE_RISK
    _update(sm, portfolio_dd=0.02)  # Recovery streak = 1
    # Aber nächster Tag eskaliert → kein Recovery
    _update(sm, portfolio_dd=0.25)  # → BLOCK_ENTRIES
    assert sm.state == RiskState.BLOCK_ENTRIES
    assert sm._recovery_streak == 0


# ── State History ─────────────────────────────────────────────────────────────

def test_state_history_tracks_transitions(sm):
    _update(sm, portfolio_dd=0.11)
    _update(sm, portfolio_dd=0.21)
    history = sm.state_history
    assert len(history) == 2
    assert history[0][1] == RiskState.REDUCE_RISK
    assert history[1][1] == RiskState.BLOCK_ENTRIES


def test_state_history_empty_when_no_transition(sm):
    _update(sm, portfolio_dd=0.02)  # Kein Übergang
    assert sm.state_history == []


# ── Reset ─────────────────────────────────────────────────────────────────────

def test_reset(sm):
    _update(sm, portfolio_dd=0.31)
    assert sm.state == RiskState.KILL_SWITCH

    sm.reset()
    assert sm.state == RiskState.NORMAL
    assert sm._recovery_streak == 0
    assert sm.state_history == []


# ── Describe ──────────────────────────────────────────────────────────────────

def test_describe_returns_dict(sm):
    info = sm.describe()
    assert info["state"] == "normal"
    assert info["risk_multiplier"] == 1.0
    assert info["can_enter"] is True
    assert "thresholds" in info
    assert info["thresholds"]["reduce_risk_dd"] == 0.10


# ── Hilfsfunktionen ───────────────────────────────────────────────────────────

def test_drawdown_helper():
    assert _drawdown(90_000, 100_000) == pytest.approx(0.10)
    assert _drawdown(100_000, 100_000) == 0.0
    assert _drawdown(110_000, 100_000) == 0.0  # kein negativer DD
    assert _drawdown(50_000, 0) == 0.0          # HWM=0 Guard


def test_loss_pct_helper():
    assert _loss_pct(-3_000, 100_000) == pytest.approx(0.03)
    assert _loss_pct(1_000, 100_000) == 0.0    # Gewinn → 0
    assert _loss_pct(-5_000, 0) == 0.0          # Referenz=0 Guard


# ── RiskManager Integration ──────────────────────────────────────────────────

def test_risk_manager_attach_and_effective_risk():
    from src.risk.manager import RiskManager
    rm = RiskManager(0.02)
    assert rm.can_enter() is True
    assert rm.effective_risk_percent() == pytest.approx(0.02)

    sm = RiskStateMachine()
    rm.attach_state_machine(sm)

    # NORMAL → risk bleibt 0.02
    assert rm.effective_risk_percent() == pytest.approx(0.02)

    # REDUCE_RISK → Halbierung
    sm.update(
        portfolio_equity=88_000, high_water_mark=100_000,
        daily_pnl=0, daily_open_equity=100_000, weekly_pnl=0,
    )
    assert sm.state == RiskState.REDUCE_RISK
    assert rm.effective_risk_percent() == pytest.approx(0.01)
    assert rm.can_enter() is True


def test_risk_manager_block_entries():
    from src.risk.manager import RiskManager
    rm = RiskManager(0.02)
    sm = RiskStateMachine()
    rm.attach_state_machine(sm)

    sm.update(
        portfolio_equity=75_000, high_water_mark=100_000,
        daily_pnl=0, daily_open_equity=100_000, weekly_pnl=0,
    )
    assert sm.state == RiskState.BLOCK_ENTRIES
    assert rm.can_enter() is False
    assert rm.effective_risk_percent() == pytest.approx(0.0)
