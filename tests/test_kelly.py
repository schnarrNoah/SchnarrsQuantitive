"""
Tests für src/utils/kelly.py — compute_kelly + KellySizer
"""

import numpy as np
import polars as pl
import pytest

from src.risk.kelly import compute_kelly, KellySizer


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _log(pnl: list[float]) -> pl.DataFrame:
    """Minimales Trade-Log mit pnl-Spalte."""
    return pl.DataFrame({"pnl": pnl})


def _log_n(n_wins: int, n_losses: int, avg_win: float = 200.0, avg_loss: float = 100.0) -> pl.DataFrame:
    """Trade-Log mit n_wins Gewinn- und n_losses Verlust-Trades."""
    rng = np.random.default_rng(42)
    wins = rng.normal(avg_win, avg_win * 0.1, n_wins).tolist()
    loss = rng.normal(-avg_loss, avg_loss * 0.1, n_losses).tolist()
    return pl.DataFrame({"pnl": wins + loss})


# ─────────────────────────────────────────────────────────────
# compute_kelly
# ─────────────────────────────────────────────────────────────

class TestComputeKelly:

    def test_returns_float_for_valid_log(self):
        log = _log_n(20, 20)
        result = compute_kelly(log)
        assert isinstance(result, float)

    def test_none_when_log_is_none(self):
        assert compute_kelly(None) is None

    def test_none_when_too_few_trades(self):
        log = _log_n(10, 10)   # 20 Trades < min_trades=30
        assert compute_kelly(log, min_trades=30) is None

    def test_none_when_all_wins(self):
        log = _log([100.0] * 40)
        assert compute_kelly(log) is None

    def test_none_when_all_losses(self):
        log = _log([-100.0] * 40)
        assert compute_kelly(log) is None

    def test_none_when_negative_edge(self):
        # Win Rate 30%, b=1 → f* = 0.3 - 0.7 = -0.4 (negativ)
        log = _log_n(9, 21, avg_win=100.0, avg_loss=100.0)
        result = compute_kelly(log, min_trades=10)
        assert result is None

    def test_capped_at_max_f(self):
        # Extremer Edge: 90% WR, b=5 → f* wäre sehr hoch
        log = _log_n(90, 10, avg_win=500.0, avg_loss=100.0)
        result = compute_kelly(log, min_trades=10, max_f=0.25)
        assert result <= 0.25

    def test_floor_at_min_f(self):
        # Schwacher aber positiver Edge — Ergebnis darf nicht unter min_f fallen
        log = _log_n(16, 14, avg_win=105.0, avg_loss=100.0)
        result = compute_kelly(log, min_trades=10, min_f=0.005)
        if result is not None:
            assert result >= 0.005

    def test_half_kelly_smaller_than_full(self):
        log = _log_n(30, 20)
        full = compute_kelly(log, fraction=1.0, min_trades=10)
        half = compute_kelly(log, fraction=0.5, min_trades=10)
        if full is not None and half is not None:
            assert half <= full

    def test_better_edge_higher_kelly(self):
        good = _log_n(35, 15, avg_win=200.0, avg_loss=100.0)  # 70% WR, b=2
        bad  = _log_n(17, 13, avg_win=100.0, avg_loss=100.0)  # ~57% WR, b=1
        f_good = compute_kelly(good, min_trades=10)
        f_bad  = compute_kelly(bad,  min_trades=10)
        if f_good and f_bad:
            assert f_good > f_bad

    def test_custom_min_trades(self):
        log = _log_n(10, 10)  # 20 Trades
        assert compute_kelly(log, min_trades=10) is not None
        assert compute_kelly(log, min_trades=25) is None

    def test_result_in_bounds(self):
        log = _log_n(25, 15)
        result = compute_kelly(log, min_trades=10, min_f=0.005, max_f=0.25)
        if result is not None:
            assert 0.005 <= result <= 0.25


# ─────────────────────────────────────────────────────────────
# KellySizer
# ─────────────────────────────────────────────────────────────

class TestKellySizer:

    def test_default_half_kelly(self):
        sizer = KellySizer()
        assert sizer.fraction == 0.5

    def test_invalid_fraction_raises(self):
        with pytest.raises(ValueError):
            KellySizer(fraction=0.0)
        with pytest.raises(ValueError):
            KellySizer(fraction=1.5)

    def test_invalid_bounds_raise(self):
        with pytest.raises(ValueError):
            KellySizer(min_f=0.3, max_f=0.1)

    def test_invalid_min_trades_raises(self):
        with pytest.raises(ValueError):
            KellySizer(min_trades=0)

    def test_compute_returns_float(self):
        sizer = KellySizer(min_trades=10)
        log   = _log_n(20, 10)
        assert isinstance(sizer.compute(log), float)

    def test_compute_none_on_no_data(self):
        sizer = KellySizer()
        assert sizer.compute(None) is None
        assert sizer.compute(pl.DataFrame({"pnl": []})) is None

    def test_quarter_kelly_vs_half(self):
        log    = _log_n(30, 20)
        half   = KellySizer(fraction=0.5,  min_trades=10).compute(log)
        quarter= KellySizer(fraction=0.25, min_trades=10).compute(log)
        if half and quarter:
            assert quarter <= half

    # ── describe ──────────────────────────────────────────────

    def test_describe_empty(self):
        sizer  = KellySizer()
        result = sizer.describe(None)
        assert result["active"] is False
        assert result["n_trades"] == 0

    def test_describe_below_min_trades(self):
        sizer  = KellySizer(min_trades=50)
        result = sizer.describe(_log_n(10, 10))
        assert result["active"] is False

    def test_describe_valid_fields(self):
        sizer  = KellySizer(min_trades=10)
        result = sizer.describe(_log_n(20, 10))
        for key in ["win_rate", "avg_win", "avg_loss", "win_loss_ratio", "f_star", "recommended"]:
            assert key in result

    def test_describe_win_rate_range(self):
        sizer  = KellySizer(min_trades=10)
        result = sizer.describe(_log_n(20, 10))
        assert 0.0 <= result["win_rate"] <= 1.0

    def test_describe_fraction_label(self):
        sizer  = KellySizer(fraction=0.5,  min_trades=10)
        result = sizer.describe(_log_n(20, 10))
        assert "50%" in result["fraction_label"]

    def test_describe_recommended_in_bounds(self):
        sizer  = KellySizer(fraction=0.5, min_trades=10, min_f=0.005, max_f=0.25)
        result = sizer.describe(_log_n(20, 10))
        if result["recommended"] is not None:
            assert 0.005 <= result["recommended"] <= 0.25

    def test_describe_active_true_when_enough_trades_positive_edge(self):
        sizer  = KellySizer(min_trades=10)
        result = sizer.describe(_log_n(20, 10))
        assert result["active"] is True


# ─────────────────────────────────────────────────────────────
# Kelly-Mathematik: Formel-Verifikation
# ─────────────────────────────────────────────────────────────

class TestKellyMath:

    def test_classic_example(self):
        # p=0.6, b=2 (avg_win=200, avg_loss=100) → f* = (0.6×2 - 0.4)/2 = 0.4
        # Half-Kelly = 0.2  — max_f=1.0 um den theoretischen Wert ungedeckelt zu prüfen
        log = _log([200.0] * 60 + [-100.0] * 40)
        full = compute_kelly(log, fraction=1.0, min_trades=10, max_f=1.0)
        half = compute_kelly(log, fraction=0.5, min_trades=10, max_f=1.0)
        assert full == pytest.approx(0.4, abs=0.01)
        assert half == pytest.approx(0.2, abs=0.01)

    def test_breakeven_edge_returns_none(self):
        # p=0.5, b=1 → f* = (0.5×1 - 0.5)/1 = 0
        log = _log([100.0] * 50 + [-100.0] * 50)
        assert compute_kelly(log, min_trades=10) is None

    def test_higher_win_ratio_increases_kelly(self):
        # p=0.5 → f* < p=0.6 for same b — max_f=1.0 damit der Cap nicht beide egalisiert
        log_50 = _log([200.0] * 50 + [-100.0] * 50)
        log_60 = _log([200.0] * 60 + [-100.0] * 40)
        f_50 = compute_kelly(log_50, fraction=1.0, min_trades=10, max_f=1.0) or 0
        f_60 = compute_kelly(log_60, fraction=1.0, min_trades=10, max_f=1.0) or 0
        assert f_60 > f_50

    def test_higher_win_loss_ratio_increases_kelly(self):
        # b=2 → f* > b=1.5 for same p
        log_b2  = _log([200.0] * 50 + [-100.0] * 50)
        log_b15 = _log([150.0] * 50 + [-100.0] * 50)
        f_b2  = compute_kelly(log_b2,  fraction=1.0, min_trades=10) or 0
        f_b15 = compute_kelly(log_b15, fraction=1.0, min_trades=10) or 0
        assert f_b2 > f_b15


# ─────────────────────────────────────────────────────────────
# WFO-Integration: KellySizer mit WFO_CONFIG
# ─────────────────────────────────────────────────────────────

class TestKellyConfig:

    def test_wfo_config_loads_kelly_fraction(self):
        from src.config.config import WFO_CONFIG
        assert "kelly_fraction" in WFO_CONFIG
        assert isinstance(WFO_CONFIG["kelly_fraction"], float)

    def test_wfo_config_kelly_fraction_valid_range(self):
        from src.config.config import WFO_CONFIG
        kf = WFO_CONFIG["kelly_fraction"]
        assert 0.0 <= kf <= 1.0

    def test_orchestrator_creates_kelly_sizer(self):
        from src.validation.walk_forward import WalkForwardOrchestrator
        dummy_config = {"splits": 2, "train_ratio": 0.7, "kelly_fraction": 0.5}
        orch = WalkForwardOrchestrator(
            raw_data=pl.DataFrame(),
            strategies=[],
            filter_settings={"start_date": "2020-01-01T00:00:00", "end_date": "2021-01-01T00:00:00"},
            wfo_config=dummy_config,
        )
        assert orch._kelly is not None
        assert orch._kelly.fraction == 0.5

    def test_orchestrator_no_kelly_when_fraction_zero(self):
        from src.validation.walk_forward import WalkForwardOrchestrator
        dummy_config = {"splits": 2, "train_ratio": 0.7, "kelly_fraction": 0.0}
        orch = WalkForwardOrchestrator(
            raw_data=pl.DataFrame(),
            strategies=[],
            filter_settings={"start_date": "2020-01-01T00:00:00", "end_date": "2021-01-01T00:00:00"},
            wfo_config=dummy_config,
        )
        assert orch._kelly is None
