"""Tests für den Scalping Risk Stack.

Drei Schichten:
  1. ScalpingConfig / RiskLayer  — Unit-Tests, kein JIT
  2. ExitRules / RiskManager API — Konfigurations-Tests
  3. JIT-Integration             — velocity_exit, dynamic_tp, absorption_wait
"""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from src.risk.scalping import (
    ScalpingConfig,
    RiskLayer,
    _compute_velocity_stall,
    _compute_tp_extend_triggers,
)
from src.risk.exits import ExitRules
from src.risk.manager import RiskManager
from src.simulation.executor import jit_simulator, SimParams


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_sim(
    n=20,
    entry_bar=2,
    entry=100.0,
    sl=99.0,
    tp=102.0,
    *,
    buy_vol_val=500.0,
    sell_vol_val=500.0,
):
    """
    Minimale JIT-Arrays. Alle Bars: o=h=c=entry, l=entry-1.
    Kein SL/TP-Hit ausser was der Test explizit setzt.
    Entry-Bar: long_entries[entry_bar]=True.
    """
    o  = np.full(n, entry,       dtype=np.float64)
    h  = np.full(n, entry + 0.4, dtype=np.float64)   # unter TP (102), kein accidenteller Hit
    l  = np.full(n, entry - 0.4, dtype=np.float64)   # über SL (99), kein accidenteller Hit
    c  = np.full(n, entry,       dtype=np.float64)
    v  = np.full(n, 1000.0,    dtype=np.float64)
    bv = np.full(n, buy_vol_val,  dtype=np.float64)
    sv = np.full(n, sell_vol_val, dtype=np.float64)

    long_sig  = np.zeros(n, dtype=np.bool_)
    short_sig = np.zeros(n, dtype=np.bool_)
    long_sig[entry_bar] = True

    entry_long  = np.full(n, entry, dtype=np.float64)
    entry_short = np.full(n, entry, dtype=np.float64)
    sl_long     = np.full(n, sl,    dtype=np.float64)
    sl_short    = np.full(n, entry + (entry - sl), dtype=np.float64)
    tp_long     = np.full(n, tp,    dtype=np.float64)
    tp_short    = np.full(n, entry - (tp - entry), dtype=np.float64)

    return dict(
        o=o, h=h, l=l, c=c, v=v,
        buy_vol=bv, sell_vol=sv,
        long_entries=long_sig, short_entries=short_sig,
        entry_long=entry_long, entry_short=entry_short,
        sl_long=sl_long, sl_short=sl_short,
        tp_long=tp_long, tp_short=tp_short,
    )


def _sim(arrays, **kwargs):
    """Ruft jit_simulator mit sinnvollen Defaults auf."""
    n          = len(arrays["c"])
    no_trigger = np.zeros(n, dtype=np.bool_)
    no_limit   = np.zeros(n, dtype=np.int32)
    return jit_simulator(
        arrays["o"], arrays["h"], arrays["l"], arrays["c"], arrays["v"],
        arrays["buy_vol"], arrays["sell_vol"],
        arrays["long_entries"], arrays["short_entries"],
        arrays["entry_long"], arrays["entry_short"],
        arrays["sl_long"], arrays["sl_short"],
        arrays["tp_long"], arrays["tp_short"],
        no_limit,
        10_000.0, 0.01,
        slippage=0.0,
        entry_fee_rate=0.0,
        exit_fee_rate=0.0,
        velocity_stall=kwargs.pop("velocity_stall", no_trigger),
        tp_extend_trigger_long=kwargs.pop("tp_extend_trigger_long", no_trigger),
        tp_extend_trigger_short=kwargs.pop("tp_extend_trigger_short", no_trigger),
        **kwargs,
    )


# ── 1. ScalpingConfig ─────────────────────────────────────────────────────────

class TestScalpingConfig:
    def test_inactive_by_default(self):
        assert ScalpingConfig().active is False

    def test_active_when_velocity_set(self):
        cfg = ScalpingConfig()
        cfg.velocity_exit_bars = 3
        assert cfg.active is True

    def test_active_when_tp2_set(self):
        cfg = ScalpingConfig()
        cfg.tp2_r = 4.0
        assert cfg.active is True

    def test_active_when_absorption_set(self):
        cfg = ScalpingConfig()
        cfg.absorption_ratio = 2.0
        cfg.absorption_max_bars = 3
        assert cfg.active is True


# ── 2. _compute_velocity_stall ────────────────────────────────────────────────

class TestVelocityStall:
    def test_no_stall_when_fast(self):
        close = np.array([100.0, 101.5, 103.0, 104.5, 106.0])
        atr   = np.ones(5)
        stall = _compute_velocity_stall(close, atr, fraction=0.3, bars=2)
        assert not stall.any()

    def test_stall_after_n_slow_bars(self):
        # velocity = |close[i] - close[i-1]| / atr = 0.1 < 0.3 für alle Bars
        close = np.array([100.0, 100.1, 100.2, 100.3, 100.4])
        atr   = np.ones(5)
        stall = _compute_velocity_stall(close, atr, fraction=0.3, bars=2)
        # Ab Bar 2 (Index 2) sind 2 konsekutive Bars unter threshold
        assert stall[2] is np.bool_(True)
        assert stall[3] is np.bool_(True)
        assert stall[4] is np.bool_(True)

    def test_stall_resets_after_fast_bar(self):
        close = np.array([100.0, 100.1, 100.2, 102.0, 102.1, 102.2])
        atr   = np.ones(6)
        stall = _compute_velocity_stall(close, atr, fraction=0.3, bars=2)
        # Bar 4 (102.0→102.1=0.1) und Bar 3 (100.2→102.0=1.8) → kein 2-Bar-Stall nach dem Jump
        assert not stall[3]   # Bar 3: schnell → kein Stall
        assert not stall[4]   # Bar 4: bar3 war schnell → Fenster nicht komplett langsam

    def test_zero_atr_handled(self):
        close = np.array([100.0, 100.0, 100.0])
        atr   = np.zeros(3)
        stall = _compute_velocity_stall(close, atr, fraction=0.3, bars=2)
        assert stall.dtype == np.bool_

    def test_bars_larger_than_n_returns_all_false(self):
        close = np.array([100.0, 100.1])
        atr   = np.ones(2)
        stall = _compute_velocity_stall(close, atr, fraction=0.3, bars=10)
        assert not stall.any()

    def test_output_shape(self):
        close = np.linspace(100, 110, 50)
        atr   = np.ones(50)
        stall = _compute_velocity_stall(close, atr, fraction=0.3, bars=3)
        assert stall.shape == (50,)
        assert stall.dtype == np.bool_


# ── 3. _compute_tp_extend_triggers ───────────────────────────────────────────

class TestTpExtendTriggers:
    def test_all_true_when_no_conditions(self):
        long, short = _compute_tp_extend_triggers(
            5, rsi=None, buy_vol=None, sell_vol=None,
            rsi_long_max=0.0, rsi_short_min=0.0, absorption_ratio=0.0,
        )
        assert long.all() and short.all()

    def test_rsi_long_max_filters(self):
        rsi = np.array([30.0, 40.0, 50.0, 60.0])
        long, _ = _compute_tp_extend_triggers(
            4, rsi=rsi, buy_vol=None, sell_vol=None,
            rsi_long_max=45.0, rsi_short_min=0.0, absorption_ratio=0.0,
        )
        assert long[0] and long[1]    # RSI < 45
        assert not long[2] and not long[3]  # RSI >= 45

    def test_rsi_short_min_filters(self):
        rsi = np.array([30.0, 50.0, 65.0, 75.0])
        _, short = _compute_tp_extend_triggers(
            4, rsi=rsi, buy_vol=None, sell_vol=None,
            rsi_long_max=0.0, rsi_short_min=60.0, absorption_ratio=0.0,
        )
        assert not short[0] and not short[1]
        assert short[2] and short[3]

    def test_absorption_ratio_long(self):
        # ratio=2.0 → threshold = 2/3 ≈ 0.667
        # buy_frac muss > 0.667 sein
        bv = np.array([750.0, 250.0])   # fracs: 0.75, 0.25
        sv = np.array([250.0, 750.0])
        long, _ = _compute_tp_extend_triggers(
            2, rsi=None, buy_vol=bv, sell_vol=sv,
            rsi_long_max=0.0, rsi_short_min=0.0, absorption_ratio=2.0,
        )
        assert long[0]       # buy_frac=0.75 > 0.667
        assert not long[1]   # buy_frac=0.25 < 0.667

    def test_absorption_ratio_short(self):
        bv = np.array([250.0, 750.0])
        sv = np.array([750.0, 250.0])
        _, short = _compute_tp_extend_triggers(
            2, rsi=None, buy_vol=bv, sell_vol=sv,
            rsi_long_max=0.0, rsi_short_min=0.0, absorption_ratio=2.0,
        )
        assert short[0]       # sell_frac=0.75 > 0.667
        assert not short[1]

    def test_and_logic_rsi_and_absorption(self):
        rsi = np.array([30.0, 30.0])
        bv  = np.array([750.0, 100.0])
        sv  = np.array([250.0, 900.0])
        long, _ = _compute_tp_extend_triggers(
            2, rsi=rsi, buy_vol=bv, sell_vol=sv,
            rsi_long_max=40.0, rsi_short_min=0.0, absorption_ratio=2.0,
        )
        assert long[0]        # RSI ok + absorption ok
        assert not long[1]    # RSI ok aber absorption schwach


# ── 4. RiskLayer.compute ──────────────────────────────────────────────────────

class TestRiskLayer:
    def _cfg(self, **kwargs) -> ScalpingConfig:
        cfg = ScalpingConfig()
        for k, v in kwargs.items():
            setattr(cfg, k, v)
        return cfg

    def test_inactive_returns_all_false(self):
        cfg = ScalpingConfig()   # inactive
        df  = pl.DataFrame({"c": [100.0, 101.0, 102.0]})
        out = RiskLayer(cfg).compute(df)
        assert not out["velocity_stall"].any()
        assert not out["tp_extend_trigger_long"].any()
        assert not out["tp_extend_trigger_short"].any()

    def test_velocity_stall_needs_atr_column(self):
        cfg = self._cfg(velocity_atr_fraction=0.3, velocity_exit_bars=2)
        df  = pl.DataFrame({"c": [100.0, 100.0, 100.0]})   # kein atr
        out = RiskLayer(cfg).compute(df)
        assert not out["velocity_stall"].any()   # deaktiviert

    def test_velocity_stall_with_atr_column(self):
        cfg = self._cfg(velocity_atr_fraction=0.3, velocity_exit_bars=2)
        df  = pl.DataFrame({
            "c":   [100.0, 100.0, 100.0, 100.0, 100.0],
            "atr": [1.0, 1.0, 1.0, 1.0, 1.0],
        })
        out = RiskLayer(cfg).compute(df)
        # velocity=0 < 0.3 für alle Bars → Stall ab Bar 2
        assert out["velocity_stall"][2]

    def test_tp_extend_trigger_without_conditions_all_true(self):
        cfg = self._cfg(tp2_r=4.0)   # keine Trigger-Bedingungen
        df  = pl.DataFrame({"c": [100.0, 101.0, 102.0]})
        out = RiskLayer(cfg).compute(df)
        assert out["tp_extend_trigger_long"].all()
        assert out["tp_extend_trigger_short"].all()

    def test_output_shapes_match_dataframe(self):
        cfg = self._cfg(tp2_r=4.0, velocity_atr_fraction=0.3, velocity_exit_bars=2)
        n   = 50
        df  = pl.DataFrame({
            "c":   np.linspace(100, 110, n),
            "atr": np.ones(n),
        })
        out = RiskLayer(cfg).compute(df)
        for arr in out.values():
            assert len(arr) == n


# ── 5. ExitRules Scalping API ─────────────────────────────────────────────────

class TestExitRulesScalpingAPI:
    def test_velocity_exit_stores_config(self):
        rules = ExitRules().velocity_exit(atr_fraction=0.3, bars=3)
        assert rules._scalping.velocity_atr_fraction == pytest.approx(0.3)
        assert rules._scalping.velocity_exit_bars == 3

    def test_velocity_exit_invalid_fraction(self):
        with pytest.raises(ValueError):
            ExitRules().velocity_exit(atr_fraction=0.0, bars=3)

    def test_velocity_exit_invalid_bars(self):
        with pytest.raises(ValueError):
            ExitRules().velocity_exit(atr_fraction=0.3, bars=0)

    def test_dynamic_tp_stores_config(self):
        rules = ExitRules().dynamic_tp(tp2_r=4.0, rsi_long_max=40.0)
        assert rules._scalping.tp2_r == pytest.approx(4.0)
        assert rules._scalping.tp_extend_rsi_long_max == pytest.approx(40.0)

    def test_dynamic_tp_invalid_r(self):
        with pytest.raises(ValueError):
            ExitRules().dynamic_tp(tp2_r=0.0)

    def test_absorption_wait_stores_config(self):
        rules = ExitRules().absorption_wait(ratio=2.5, max_bars=5)
        assert rules._scalping.absorption_ratio == pytest.approx(2.5)
        assert rules._scalping.absorption_max_bars == 5

    def test_absorption_wait_invalid_ratio(self):
        with pytest.raises(ValueError):
            ExitRules().absorption_wait(ratio=0.0, max_bars=3)

    def test_absorption_wait_invalid_bars(self):
        with pytest.raises(ValueError):
            ExitRules().absorption_wait(ratio=2.0, max_bars=0)

    def test_chaining_works(self):
        rules = (ExitRules()
                 .velocity_exit(atr_fraction=0.3, bars=3)
                 .dynamic_tp(tp2_r=4.0)
                 .absorption_wait(ratio=2.0, max_bars=5))
        assert rules._scalping.active is True

    def test_repr_shows_scalping(self):
        r = ExitRules().velocity_exit(atr_fraction=0.3, bars=3).dynamic_tp(tp2_r=4.0)
        assert "velocity_exit" in repr(r)
        assert "dynamic_tp" in repr(r)


# ── 6. RiskManager Scalping API ───────────────────────────────────────────────

class TestRiskManagerScalpingAPI:
    def test_velocity_exit_delegates(self):
        rm = RiskManager(0.01).velocity_exit(atr_fraction=0.25, bars=3)
        assert rm.exits._scalping.velocity_atr_fraction == pytest.approx(0.25)

    def test_dynamic_tp_delegates(self):
        rm = RiskManager(0.01).dynamic_tp(tp2_r=4.0, rsi_long_max=40.0)
        assert rm.exits._scalping.tp2_r == pytest.approx(4.0)

    def test_absorption_wait_delegates(self):
        rm = RiskManager(0.01).absorption_wait(ratio=2.5, max_bars=5)
        assert rm.exits._scalping.absorption_ratio == pytest.approx(2.5)

    def test_build_sim_params_returns_sim_params(self):
        rm = RiskManager(0.01)
        df = pl.DataFrame({"c": np.ones(10)})
        force_exit = np.zeros(10, dtype=np.bool_)
        params = rm.build_sim_params(df, force_exit)
        assert isinstance(params, SimParams)

    def test_build_sim_params_inactive_scalping_all_false(self):
        rm = RiskManager(0.01)
        df = pl.DataFrame({"c": np.ones(10)})
        force_exit = np.zeros(10, dtype=np.bool_)
        params = rm.build_sim_params(df, force_exit)
        assert not params.velocity_stall.any()
        assert len(params.velocity_stall) == 10

    def test_build_sim_params_active_scalping_triggers(self):
        rm = RiskManager(0.01).dynamic_tp(tp2_r=4.0)
        df = pl.DataFrame({"c": np.ones(10)})
        force_exit = np.zeros(10, dtype=np.bool_)
        params = rm.build_sim_params(df, force_exit)
        assert params.tp_extend_trigger_long.all()   # keine Bedingungen → immer True
        assert len(params.tp_extend_trigger_long) == 10

    def test_build_sim_params_scalping_scalars(self):
        rm = RiskManager(0.01).dynamic_tp(tp2_r=4.0).absorption_wait(ratio=2.0, max_bars=3)
        df = pl.DataFrame({"c": np.ones(5)})
        force_exit = np.zeros(5, dtype=np.bool_)
        params = rm.build_sim_params(df, force_exit)
        assert params.tp2_r_long == pytest.approx(4.0)
        assert params.tp2_r_short == pytest.approx(4.0)   # gleicher Wert für beide Seiten
        assert params.absorption_ratio == pytest.approx(2.0)
        assert params.absorption_max_bars == 3

    def test_build_sim_params_scalping_scalar_defaults(self):
        rm = RiskManager(0.01)
        df = pl.DataFrame({"c": np.ones(5)})
        force_exit = np.zeros(5, dtype=np.bool_)
        params = rm.build_sim_params(df, force_exit)
        assert params.tp2_r_long == 0.0
        assert params.tp2_r_short == 0.0
        assert params.absorption_ratio == 0.0
        assert params.absorption_max_bars == 0

    def test_build_sim_params_sizer_and_exit_scalars(self):
        rm = RiskManager(0.01, max_leverage=5.0, max_concurrent=2).break_even_at(0.5).trailing_stop(1.0)
        df = pl.DataFrame({"c": np.ones(5)})
        force_exit = np.zeros(5, dtype=np.bool_)
        params = rm.build_sim_params(df, force_exit)
        assert params.max_leverage == pytest.approx(5.0)
        assert params.max_concurrent == 2
        assert params.break_even_r_long == pytest.approx(0.5)
        assert params.trailing_r_long == pytest.approx(1.0)

    def test_build_sim_params_passes_force_exit_arr_through(self):
        rm = RiskManager(0.01)
        df = pl.DataFrame({"c": np.ones(5)})
        force_exit = np.array([False, False, True, False, False])
        params = rm.build_sim_params(df, force_exit)
        assert params.force_exit_arr is force_exit

    def test_build_sim_params_session_end_across_9am_boundary(self):
        """
        Regression: t_int wird in build_sim_params() ohne Int32-Cast berechnet
        (dt.hour() ist Int8, das Produkt kippt in Int16) — ab 09:06:08 UTC
        entstehen negative t_int-Werte, die jede Session-Aktivitätsprüfung nach
        diesem Zeitpunkt falsch machen. "lo"-Session (08:00-16:30 UTC) reicht
        weit über diese Grenze hinaus, ist also ein reales Reproduktionsbeispiel.
        """
        rm = RiskManager(0.01).close_at_session_end("lo")
        day = dt.date(2024, 1, 2)
        # Bars alle 30 Minuten von 07:00 bis 17:00 UTC — deckt die 09:06-Grenze ab
        times = [
            dt.datetime.combine(day, dt.time(0, 0)) + dt.timedelta(minutes=30 * i)
            for i in range(14, 35)  # 07:00 .. 17:00
        ]
        df = pl.DataFrame({"t": times, "c": np.ones(len(times))})
        force_exit = np.zeros(len(times), dtype=np.bool_)

        params = rm.build_sim_params(df, force_exit)

        expected = np.zeros(len(times), dtype=np.bool_)
        last_active_idx = times.index(dt.datetime.combine(day, dt.time(16, 30)))
        expected[last_active_idx] = True

        assert params.session_end_arr.sum() == 1, (
            f"Erwarte genau 1 Session-Ende-Flag, bekam {params.session_end_arr.sum()} "
            f"(t_int-Overflow-Verdacht bei Stunden >= 9)"
        )
        assert params.session_end_arr[last_active_idx], "Session-Ende sollte bei 16:30 UTC liegen"
        np.testing.assert_array_equal(params.session_end_arr, expected)


# ── 7. JIT: Velocity Exit ─────────────────────────────────────────────────────

class TestJITVelocityExit:
    def test_velocity_stall_exits_with_reason_7(self):
        arrays = _make_sim(n=15, entry_bar=2)
        stall  = np.zeros(15, dtype=np.bool_)
        stall[6] = True   # Stall an Bar 6 → Exit

        _, log = _sim(arrays, velocity_stall=stall)

        assert log.shape[0] == 1
        assert log[0, 5] == pytest.approx(7.0)   # exit_reason=7
        assert log[0, 1] == pytest.approx(6.0)   # exit_idx=6

    def test_no_stall_no_velocity_exit(self):
        arrays = _make_sim(n=15, entry_bar=2)
        # SL bei 99 → setze l[10] unter SL damit Trade irgendwann schliesst
        arrays["l"][10] = 98.5

        _, log = _sim(arrays)

        assert log.shape[0] == 1
        assert log[0, 5] != pytest.approx(7.0)   # kein velocity exit

    def test_velocity_exit_beats_timeout(self):
        # Stall bei Bar 5, Timeout bei Bar 50 → Stall tritt zuerst auf
        arrays = _make_sim(n=60, entry_bar=2)
        stall  = np.zeros(60, dtype=np.bool_)
        stall[5] = True

        _, log = _sim(arrays, velocity_stall=stall, max_trade_candles=50)

        assert log[0, 5] == pytest.approx(7.0)
        assert log[0, 1] == pytest.approx(5.0)

    def test_velocity_exit_not_triggered_before_entry(self):
        # Stall vor dem Entry → kein aktiver Trade → kein Exit durch Stall
        n = 25
        arrays = _make_sim(n=n, entry_bar=5)
        stall  = np.zeros(n, dtype=np.bool_)
        stall[2] = True   # vor Entry — kein aktiver Trade, kein Effekt

        _, log = _sim(arrays, velocity_stall=stall, max_trade_candles=10)

        # Trade öffnet bei 5, Stall nach Entry nie True → Timeout (5+10=15)
        assert log.shape[0] == 1
        assert log[0, 5] == pytest.approx(0.0)   # reason=0 (Timeout)
        assert log[0, 1] == pytest.approx(15.0)


# ── 8. JIT: Dynamic TP (TP2 Extension) ───────────────────────────────────────

class TestJITDynamicTP:
    def test_tp2_hit_gives_reason_8(self):
        arrays = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0)
        # tp2 = entry + sl_dist * tp2_r = 100 + 1*4 = 104
        # Trigger immer True → TP wird auf 104 erweitert
        # h[12] = 104.5 → TP2 trifft
        arrays["h"][12] = 104.5

        trigger = np.ones(20, dtype=np.bool_)
        _, log = _sim(arrays, tp_extend_trigger_long=trigger, tp2_r_long=4.0, tp2_r_short=4.0)

        assert log.shape[0] == 1
        assert log[0, 5] == pytest.approx(8.0)   # exit_reason=8
        assert log[0, 1] == pytest.approx(12.0)  # exit_idx=12

    def test_no_trigger_gives_normal_tp(self):
        arrays = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0)
        arrays["h"][7] = 102.5   # TP1 trifft

        trigger = np.zeros(20, dtype=np.bool_)   # Trigger nie aktiv
        _, log = _sim(arrays, tp_extend_trigger_long=trigger, tp2_r_long=4.0, tp2_r_short=4.0)

        assert log[0, 5] == pytest.approx(1.0)   # reason=1 (normaler TP)
        assert log[0, 1] == pytest.approx(7.0)

    def test_tp2_not_hit_before_trigger(self):
        # TP1 bei 102, TP2 bei 104
        # h[5]=103 (über TP1 aber unter TP2) und Trigger noch False → normaler TP1-Exit
        arrays = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0)
        arrays["h"][5] = 103.0   # TP1-Level überschritten

        trigger = np.zeros(20, dtype=np.bool_)
        _, log = _sim(arrays, tp_extend_trigger_long=trigger, tp2_r_long=4.0, tp2_r_short=4.0)

        assert log[0, 5] == pytest.approx(1.0)   # TP1, nicht TP2

    def test_tp2_pnl_higher_than_tp1(self):
        # Trade der TP2 trifft hat mehr PnL als einer der TP1 trifft
        arrays_tp1 = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0)
        arrays_tp1["h"][7] = 102.5

        arrays_tp2 = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0)
        arrays_tp2["h"][12] = 104.5

        trigger = np.ones(20, dtype=np.bool_)

        _, log1 = _sim(arrays_tp1, tp_extend_trigger_long=np.zeros(20, dtype=np.bool_))
        _, log2 = _sim(arrays_tp2, tp_extend_trigger_long=trigger, tp2_r_long=4.0, tp2_r_short=4.0)

        assert log2[0, 6] > log1[0, 6]   # TP2 PnL > TP1 PnL

    def test_tp2_disabled_when_tp2_r_zero(self):
        arrays = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0)
        arrays["h"][7] = 102.5

        trigger = np.ones(20, dtype=np.bool_)
        _, log = _sim(arrays, tp_extend_trigger_long=trigger, tp2_r_long=0.0, tp2_r_short=0.0)

        assert log[0, 5] == pytest.approx(1.0)   # normaler TP, kein TP2


# ── 9. JIT: Absorption Wait ───────────────────────────────────────────────────

class TestJITAbsorptionWait:
    def test_absorption_delays_tp_close(self):
        # TP bei h[5], starke Absorption für 2 Bars, dann close
        arrays = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0,
                           buy_vol_val=750.0, sell_vol_val=250.0)
        arrays["h"][5:12] = 103.0   # TP immer erreichbar ab Bar 5

        _, log_no_abs = _sim(arrays, absorption_ratio=0.0, absorption_max_bars=0)
        _, log_abs    = _sim(arrays, absorption_ratio=2.0, absorption_max_bars=2)

        # Ohne Absorption: Exit bei Bar 5
        assert log_no_abs[0, 1] == pytest.approx(5.0)
        # Mit Absorption (ratio=2.0, max=2): wartet 2 Bars → Exit bei Bar 7
        assert log_abs[0, 1] == pytest.approx(7.0)

    def test_absorption_closes_when_max_bars_reached(self):
        arrays = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0,
                           buy_vol_val=750.0, sell_vol_val=250.0)
        arrays["h"][5:] = 103.0   # TP dauerhaft erreichbar

        _, log = _sim(arrays, absorption_ratio=2.0, absorption_max_bars=3)

        # Wartet 3 Bars (Bars 5, 6, 7) → close bei Bar 8
        assert log.shape[0] == 1
        assert log[0, 1] == pytest.approx(8.0)

    def test_weak_absorption_closes_immediately(self):
        # buy_vol < sell_vol → Absorption schwach → sofort schliessen
        arrays = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0,
                           buy_vol_val=200.0, sell_vol_val=800.0)
        arrays["h"][5] = 103.0

        _, log = _sim(arrays, absorption_ratio=2.0, absorption_max_bars=5)

        # Absorption schwach (buy_frac=0.2 < threshold=0.667) → kein Warten
        assert log[0, 1] == pytest.approx(5.0)

    def test_absorption_exit_reason_unchanged(self):
        # Absorption-Wait ändert nicht die exit_reason — es ist immer noch ein TP
        arrays = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0,
                           buy_vol_val=750.0, sell_vol_val=250.0)
        arrays["h"][5:] = 103.0

        _, log = _sim(arrays, absorption_ratio=2.0, absorption_max_bars=2)

        assert log[0, 5] == pytest.approx(1.0)   # reason=1 (TP), nicht 7 oder 8

    def test_absorption_disabled_no_wait(self):
        arrays = _make_sim(n=20, entry_bar=2, entry=100.0, sl=99.0, tp=102.0,
                           buy_vol_val=750.0, sell_vol_val=250.0)
        arrays["h"][5] = 103.0

        _, log = _sim(arrays, absorption_ratio=0.0, absorption_max_bars=0)

        assert log[0, 1] == pytest.approx(5.0)   # sofort geschlossen


# ── 10. Keine Regression bei deaktivierten Scalping-Features ─────────────────

class TestNoRegressionWithDisabledScalping:
    def test_normal_sl_exit_unchanged(self):
        arrays = _make_sim(n=15, entry_bar=2, entry=100.0, sl=99.0, tp=102.0)
        arrays["l"][6] = 98.5   # SL getroffen

        _, log = _sim(arrays)

        assert log[0, 5] == pytest.approx(-1.0)   # reason=-1 (SL)
        assert log[0, 1] == pytest.approx(6.0)

    def test_normal_tp_exit_unchanged(self):
        arrays = _make_sim(n=15, entry_bar=2, entry=100.0, sl=99.0, tp=102.0)
        arrays["h"][7] = 102.5

        _, log = _sim(arrays)

        assert log[0, 5] == pytest.approx(1.0)   # reason=1 (TP)
        assert log[0, 1] == pytest.approx(7.0)

    def test_timeout_unchanged(self):
        # Entry bar=2, timeout bei 2+10=12
        arrays = _make_sim(n=30, entry_bar=2, entry=100.0, sl=99.0, tp=102.0)

        _, log = _sim(arrays, max_trade_candles=10)

        assert log[0, 5] == pytest.approx(0.0)    # reason=0 (Timeout)
        assert log[0, 1] == pytest.approx(12.0)
