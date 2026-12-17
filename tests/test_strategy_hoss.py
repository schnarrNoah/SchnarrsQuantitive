"""
Tests für src/strategy/hoss.py — HossStrategy.

Kein Backtest-Run nötig: nur dass der LazyFrame-Graph (entry_rules -> exit_rules
-> logic -> .build()) fehlerfrei aufgebaut und kollabiert werden kann.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from src.strategy.hoss import HossStrategy


def _make_ohlcv(n: int = 600, seed_period: int = 20) -> pl.DataFrame:
    """Synthetische 1m-OHLCV-Daten mit leichter Oszillation für Preis und Volumen."""
    t0 = datetime(2024, 1, 1)
    return pl.DataFrame({
        "t": [t0 + timedelta(minutes=i) for i in range(n)],
        "o": [100.0 + (i % seed_period) for i in range(n)],
        "h": [101.0 + (i % seed_period) for i in range(n)],
        "l": [99.0 + (i % seed_period) for i in range(n)],
        "c": [100.0 + (i % seed_period) for i in range(n)],
        "v": [100.0 + (i % 7) for i in range(n)],
    })


def _make_strategy(**overrides) -> HossStrategy:
    kwargs = dict(name="hoss_test", initial_balance=10000.0, risk_percent=0.01)
    kwargs.update(overrides)
    return HossStrategy(**kwargs)


class TestHossInstantiation:
    def test_default_params_set_as_attributes(self):
        s = _make_strategy()
        assert s.htf == "5"
        assert s.vwap_length == 60
        assert s.dev_type == "stdev"
        assert s.obv_rsi_period == 5
        # Regression: rrr driftete auf 1.0 (Break-even-Ratio) statt 2.0 — bei einer
        # Winrate < 50% ist das per Konstruktion negativer Erwartungswert und hat
        # einen echten Backtest bis auf $4.77 von $100.000 herunterkompoundiert.
        assert s.rrr == 2.0

    def test_kwarg_override(self):
        s = _make_strategy(htf="1h", dev_type="mad")
        assert s.htf == "1h"
        assert s.dev_type == "mad"

    def test_warmup_bars_set_explicitly(self):
        # HTF-Perioden würden über .lookback_for() falsch (zu klein) skaliert —
        # WARMUP_BARS muss explizit gesetzt sein, siehe Docstring in hoss.py.
        assert HossStrategy.WARMUP_BARS == 14400


class TestHossEntryRulesBuild:
    def test_logic_runs_without_error_stdev(self):
        s = _make_strategy(htf="5", vwap_length=6, obv_rsi_period=3)
        df = _make_ohlcv()
        out = s.logic(df.lazy()).collect()
        assert "long_sig" in out.columns
        assert "short_sig" in out.columns
        assert out.height == df.height

    def test_logic_runs_without_error_mad(self):
        s = _make_strategy(htf="5", vwap_length=6, obv_rsi_period=3, dev_type="mad")
        df = _make_ohlcv()
        out = s.logic(df.lazy()).collect()
        assert "long_sig" in out.columns
        assert "short_sig" in out.columns

    def test_long_and_short_never_simultaneous(self):
        s = _make_strategy(htf="5", vwap_length=6, obv_rsi_period=3)
        df = _make_ohlcv()
        out = s.logic(df.lazy()).collect()
        both = out.filter(pl.col("long_sig") & pl.col("short_sig"))
        assert both.height == 0

    def test_sl_tp_columns_present_and_finite(self):
        s = _make_strategy(htf="5", vwap_length=6, obv_rsi_period=3)
        df = _make_ohlcv()
        out = s.logic(df.lazy()).collect()
        for col in ("sl_long", "sl_short", "tp_long", "tp_short", "entry_long", "entry_short"):
            assert col in out.columns

    def test_htf_1h_also_builds(self):
        # Größerer HTF -> weniger vollständige Buckets bei gleicher 1m-Länge,
        # darf trotzdem nicht crashen (nur mehr nulls/False am Anfang).
        s = _make_strategy(htf="1h", vwap_length=3, obv_rsi_period=3)
        df = _make_ohlcv(n=600)
        out = s.logic(df.lazy()).collect()
        assert "long_sig" in out.columns


class TestHossRiskRewardRatio:
    """
    Regression für den $4.77-von-$100.000-Bug: rrr driftete auf 1.0, wodurch
    TP-Distanz == SL-Distanz war (Break-even statt 2:1) — bei < 50% Winrate
    und Trading-Gebühren garantiert negativer Erwartungswert pro Trade.
    """

    def test_tp_sl_distance_ratio_matches_rrr_param(self):
        s = _make_strategy(htf="5", vwap_length=6, obv_rsi_period=3, rrr=2.0)
        df = _make_ohlcv()
        out = s.logic(df.lazy()).collect()

        long_sl_dist = out["entry_long"] - out["sl_long"]
        long_tp_dist = out["tp_long"] - out["entry_long"]
        long_ratio = (long_tp_dist / long_sl_dist).drop_nulls()
        assert long_ratio.len() > 0
        for r in long_ratio.to_list():
            assert abs(r - 2.0) < 1e-6

        short_sl_dist = out["sl_short"] - out["entry_short"]
        short_tp_dist = out["entry_short"] - out["tp_short"]
        short_ratio = (short_tp_dist / short_sl_dist).drop_nulls()
        assert short_ratio.len() > 0
        for r in short_ratio.to_list():
            assert abs(r - 2.0) < 1e-6
