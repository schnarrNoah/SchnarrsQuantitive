"""
Tests für src/config/config.py — _validate_config()

Stellt sicher dass fehlerhafte config.yaml sofort mit klarer Meldung
abgebrochen wird, bevor die Pipeline startet.
"""

import pytest
from src.core.errors import PipelineConfigError


def _validate(data: dict) -> None:
    from src.config.config import _validate_config
    _validate_config(data)


def _valid_base() -> dict:
    return {
        "backtest": {
            "start_date":   "2024-01-01",
            "end_date":     "2024-12-31",
            "balance":      10_000,
            "risk_percent": 0.01,
        },
        "active_strategies": [],
        "validation": {"wfo": {"splits": 5}},
    }


# ── Gültige Config ────────────────────────────────────────────────────────────

def test_valid_config_passes():
    _validate(_valid_base())


def test_valid_config_float_balance():
    d = _valid_base()
    d["backtest"]["balance"] = 50_000.0
    _validate(d)


def test_valid_config_risk_percent_boundary():
    d = _valid_base()
    d["backtest"]["risk_percent"] = 1.0  # Maximum erlaubt
    _validate(d)


# ── Fehlende Sections ─────────────────────────────────────────────────────────

def test_missing_backtest_section():
    with pytest.raises(PipelineConfigError, match="backtest"):
        _validate({"active_strategies": []})


def test_empty_yaml():
    with pytest.raises(PipelineConfigError):
        _validate(None)


def test_missing_active_strategies():
    d = _valid_base()
    del d["active_strategies"]
    with pytest.raises(PipelineConfigError, match="active_strategies"):
        _validate(d)


def test_active_strategies_not_list():
    d = _valid_base()
    d["active_strategies"] = "btc"
    with pytest.raises(PipelineConfigError, match="Liste"):
        _validate(d)


# ── Fehlende Pflicht-Keys in backtest ────────────────────────────────────────

@pytest.mark.parametrize("key", ["start_date", "end_date", "balance", "risk_percent"])
def test_missing_required_backtest_key(key):
    d = _valid_base()
    del d["backtest"][key]
    with pytest.raises(PipelineConfigError, match=key):
        _validate(d)


# ── Ungültige Werte ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("balance", [0, -100, -0.01])
def test_balance_not_positive(balance):
    d = _valid_base()
    d["backtest"]["balance"] = balance
    with pytest.raises(PipelineConfigError, match="balance"):
        _validate(d)


@pytest.mark.parametrize("rp", [0, -0.01, 1.01, 2.0])
def test_risk_percent_out_of_range(rp):
    d = _valid_base()
    d["backtest"]["risk_percent"] = rp
    with pytest.raises(PipelineConfigError, match="risk_percent"):
        _validate(d)


@pytest.mark.parametrize("splits", [1, 0, -3])
def test_wfo_splits_too_low(splits):
    d = _valid_base()
    d["validation"]["wfo"]["splits"] = splits
    with pytest.raises(PipelineConfigError, match="splits"):
        _validate(d)


def test_wfo_splits_minimum_valid():
    d = _valid_base()
    d["validation"]["wfo"]["splits"] = 2
    _validate(d)  # Kein Fehler


# ── Edge Cases ────────────────────────────────────────────────────────────────

def test_missing_validation_section_is_ok():
    """Validation-Sektion ist optional."""
    d = _valid_base()
    del d["validation"]
    _validate(d)  # Kein Fehler — splits hat Default-Wert 5
