"""
Gate-Berechnungslogik (PORTFOLIO) und Live-Decay (M7).

src/view/gates.py:
  resolve_gate_targets(config=...)   — merged config["gates"] über Defaults
  compute_gate_status(...)           — pure Logik: Ist/Ziel/pass/fail/unknown
                                        (nur noch mode="portfolio")
  compute_live_gates(...)            — pure Logik: Decay-Status → Gate-State

Der frühere research/dev-Anteil (Phasen-Zählung im Signal-Board bzw.
active_strategies-Zählung) ist mit dem vereinheitlichten Lifecycle-Modell
entfallen — siehe compute_lifecycle_stage() weiter unten sowie
tests/view/test_lifecycle_tab.py für den heutigen Ersatz.
"""
from __future__ import annotations


# ── resolve_gate_targets ──────────────────────────────────────────────────────

def test_resolve_targets_returns_defaults_without_config():
    from src.view.gates import resolve_gate_targets
    targets = resolve_gate_targets(config={})
    assert targets["portfolio"]["min_sharpe"] > 0
    assert targets["portfolio"]["max_drawdown_percent"] > 0


def test_resolve_targets_config_overrides_defaults():
    from src.view.gates import resolve_gate_targets
    targets = resolve_gate_targets(config={
        "gates": {"portfolio": {"min_sharpe": 2.5}},
    })
    assert targets["portfolio"]["min_sharpe"] == 2.5
    # Nicht überschriebene Werte bleiben Defaults.
    assert targets["portfolio"]["max_drawdown_percent"] > 0


# ── compute_gate_status ───────────────────────────────────────────────────────

def _targets():
    from src.view.gates import resolve_gate_targets
    return resolve_gate_targets(config={
        "gates": {
            "portfolio": {"min_sharpe": 1.0,
                          "max_drawdown_percent": 25.0,
                          "min_strategies": 2},
        },
    })


def _by_key(statuses):
    return {s["key"]: s for s in statuses}


def test_portfolio_gates_pass_and_fail():
    from src.view.gates import compute_gate_status
    pv = {"portfolio_sharpe": 1.5, "portfolio_max_dd": 30.0, "n_strategies": 3}
    got = _by_key(compute_gate_status(
        mode="portfolio", targets=_targets(), portfolio_validation=pv,
    ))
    assert got["sharpe"]["state"] == "pass"          # 1.5 >= 1.0
    assert got["max_drawdown"]["state"] == "fail"    # 30 % > 25 %
    assert got["strategies"]["state"] == "pass"      # 3 >= 2


def test_portfolio_gates_unknown_without_validation_data():
    from src.view.gates import compute_gate_status
    got = _by_key(compute_gate_status(
        mode="portfolio", targets=_targets(), portfolio_validation={},
    ))
    assert got["sharpe"]["state"] == "unknown"
    assert got["sharpe"]["current"] is None


def test_unknown_mode_returns_no_gates():
    from src.view.gates import compute_gate_status
    assert compute_gate_status(
        mode="live", targets=_targets(), portfolio_validation={},
    ) == []


# ── LIFECYCLE_STAGES / compute_lifecycle_stage ────────────────────────────────

def _card(*, retired=False, templates=None, card_id="card-x"):
    return {"id": card_id, "label": "X", "notes": "",
            "scan_config": {"templates": templates or [], "combine": 1},
            "retired": retired}


def test_lifecycle_stages_are_unique_and_end_in_retired():
    from src.view.gates import LIFECYCLE_STAGES
    assert len(set(LIFECYCLE_STAGES)) == len(LIFECYCLE_STAGES)
    assert LIFECYCLE_STAGES[-1] == "retired"
    assert LIFECYCLE_STAGES[:4] == ("idea", "scanning", "validated_signal", "coded")


def test_lifecycle_stage_defaults_to_idea():
    from src.view.gates import compute_lifecycle_stage
    stage = compute_lifecycle_stage(
        card=_card(), pass_cards=None,
        coded_hypothesis_ids=set(), strategy_status_by_hypothesis={},
    )
    assert stage == "idea"


def test_lifecycle_stage_scanning_when_templates_selected():
    from src.view.gates import compute_lifecycle_stage
    stage = compute_lifecycle_stage(
        card=_card(templates=["bullish_candle"]), pass_cards=None,
        coded_hypothesis_ids=set(), strategy_status_by_hypothesis={},
    )
    assert stage == "scanning"


def test_lifecycle_stage_validated_signal_when_pass_cards_exist():
    from src.view.gates import compute_lifecycle_stage
    stage = compute_lifecycle_stage(
        card=_card(), pass_cards=["fake-pass-card"],
        coded_hypothesis_ids=set(), strategy_status_by_hypothesis={},
    )
    assert stage == "validated_signal"


def test_lifecycle_stage_coded_when_hypothesis_id_in_config():
    from src.view.gates import compute_lifecycle_stage
    stage = compute_lifecycle_stage(
        card=_card(), pass_cards=["fake-pass-card"],
        coded_hypothesis_ids={"card-x"}, strategy_status_by_hypothesis={},
    )
    assert stage == "coded"   # coded schlägt validated_signal


def test_lifecycle_stage_uses_real_run_status_over_coded():
    from src.view.gates import compute_lifecycle_stage
    stage = compute_lifecycle_stage(
        card=_card(), pass_cards=None,
        coded_hypothesis_ids={"card-x"},
        strategy_status_by_hypothesis={"card-x": "paper"},
    )
    assert stage == "paper"   # echter Run-Status schlägt "coded"


def test_lifecycle_stage_retired_overrides_everything():
    from src.view.gates import compute_lifecycle_stage
    stage = compute_lifecycle_stage(
        card=_card(retired=True), pass_cards=["fake-pass-card"],
        coded_hypothesis_ids={"card-x"},
        strategy_status_by_hypothesis={"card-x": "deployed"},
    )
    assert stage == "retired"


# ── M7: LIVE-Gates (Decay-Wächter) ────────────────────────────────────────────

def _decay(status, *, live_sharpe=0.8, threshold=0.1, n_trades=25):
    return {"status": status, "live_sharpe": live_sharpe,
            "threshold": threshold, "n_trades": n_trades, "window": 20}


def test_compute_live_gates_maps_decay_statuses():
    from src.view.gates import compute_live_gates
    gates = compute_live_gates(decay_by_strategy={
        "A": _decay("ok"),
        "B": _decay("fail", live_sharpe=-0.5),
        "C": _decay("warn", live_sharpe=None, n_trades=3),
        "D": _decay("unknown", live_sharpe=None, threshold=None),
    })
    states = {g["label"]: g["state"] for g in gates}
    assert states == {"A": "pass", "B": "fail", "C": "warn", "D": "unknown"}
    a = next(g for g in gates if g["label"] == "A")
    assert a["current"] == 0.8
    assert a["target"] == 0.1
