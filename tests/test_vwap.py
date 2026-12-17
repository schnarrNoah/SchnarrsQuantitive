"""
Tests für src/processor/vwap.py und Asset VWAP-Methoden.
"""

import pytest
import polars as pl
from datetime import datetime, timedelta

from src.indicators.vwap import vwap_daily
from src.signals.asset import Asset


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def make_ohlcv(*rows: tuple, base_time: datetime | None = None) -> pl.DataFrame:
    """
    rows: (open, high, low, close, volume)
    t startet bei base_time (default: 2024-01-01 00:00) mit 1-Minuten-Schritten.
    """
    t0 = base_time or datetime(2024, 1, 1)
    return pl.DataFrame({
        "t": [t0 + timedelta(minutes=i) for i in range(len(rows))],
        "o": [float(r[0]) for r in rows],
        "h": [float(r[1]) for r in rows],
        "l": [float(r[2]) for r in rows],
        "c": [float(r[3]) for r in rows],
        "v": [float(r[4]) for r in rows],
    })


def run_vwap(df: pl.DataFrame) -> pl.DataFrame:
    return vwap_daily(df.lazy()).collect()


# ─────────────────────────────────────────────────────────────
# vwap_daily — Korrektheit
# ─────────────────────────────────────────────────────────────

class TestVwapCalculation:
    def test_single_candle_equals_typical_price(self):
        # typical = (110 + 90 + 100) / 3 = 100 → vwap = 100
        df = run_vwap(make_ohlcv((100, 110, 90, 100, 200)))
        assert abs(df["vwap"][0] - 100.0) < 0.01

    def test_two_equal_candles_vwap_unchanged(self):
        # Beide Kerzen identisch → vwap bleibt 100
        df = run_vwap(make_ohlcv(
            (100, 110, 90, 100, 100),
            (100, 110, 90, 100, 100),
        ))
        assert abs(df["vwap"][1] - 100.0) < 0.01

    def test_two_candles_volume_weighted(self):
        # typical1 = 100, v1 = 100 → tp_vol = 10000
        # typical2 = 110, v2 = 200 → tp_vol = 22000
        # vwap = (10000 + 22000) / (100 + 200) = 32000 / 300 ≈ 106.667
        df = run_vwap(make_ohlcv(
            (100, 110,  90, 100, 100),
            (110, 120, 100, 110, 200),
        ))
        assert abs(df["vwap"][1] - (32000 / 300)) < 0.01

    def test_higher_volume_candle_pulls_vwap(self):
        # v2 >> v1 → vwap nähert sich typical2
        df = run_vwap(make_ohlcv(
            (100, 110, 90, 100,    10),
            (110, 120, 100, 110, 1000),
        ))
        # vwap muss näher bei 110 als bei 100 liegen
        assert df["vwap"][1] > 109.0


# ─────────────────────────────────────────────────────────────
# vwap_daily — Daily Reset
# ─────────────────────────────────────────────────────────────

class TestVwapDailyReset:
    def test_resets_at_midnight(self):
        # Tag 1: typical=100, Tag 2: typical=120 → vwap Tag 2 startet bei 120
        t_day1 = datetime(2024, 1, 1, 23, 59)
        t_day2 = datetime(2024, 1, 2,  0,  0)
        df = pl.DataFrame({
            "t": [t_day1, t_day2],
            "o": [100.0, 120.0],
            "h": [110.0, 130.0],
            "l": [ 90.0, 110.0],
            "c": [100.0, 120.0],
            "v": [100.0, 100.0],
        })
        result = vwap_daily(df.lazy()).collect()
        # typical Tag 1 = 100, typical Tag 2 = 120 → nach Reset = 120
        assert abs(result["vwap"][0] - 100.0) < 0.01
        assert abs(result["vwap"][1] - 120.0) < 0.01

    def test_accumulation_within_day(self):
        # 3 Kerzen am selben Tag → VWAP akkumuliert durchgehend
        df = make_ohlcv(
            (100, 110,  90, 100, 100),
            (100, 110,  90, 100, 100),
            (100, 110,  90, 100, 100),
        )
        result = run_vwap(df)
        # Alle Kerzen identisch → vwap bleibt konstant 100
        assert all(abs(v - 100.0) < 0.01 for v in result["vwap"].to_list())


# ─────────────────────────────────────────────────────────────
# vwap_std
# ─────────────────────────────────────────────────────────────

class TestVwapStd:
    def test_single_candle_std_is_zero(self):
        # Eine Kerze → keine Varianz → std = 0
        df = run_vwap(make_ohlcv((100, 110, 90, 100, 200)))
        assert abs(df["vwap_std"][0]) < 0.01

    def test_std_positive_with_price_variance(self):
        # typical1 = 100, typical2 = 110, gleiche Volumen
        # vwap = 105, vwap_var = (100²+110²)/2 - 105² = (10000+12100)/2 - 11025 = 11050 - 11025 = 25
        # vwap_std = 5
        df = run_vwap(make_ohlcv(
            (100, 110,  90, 100, 100),
            (110, 120, 100, 110, 100),
        ))
        assert abs(df["vwap_std"][1] - 5.0) < 0.1

    def test_std_non_negative(self):
        # Floating-Point-Fehler darf nicht zu negativem std führen
        df = run_vwap(make_ohlcv(
            (100, 100, 100, 100, 100),
            (100, 100, 100, 100, 100),
            (100, 100, 100, 100, 100),
        ))
        assert all(v >= 0 for v in df["vwap_std"].to_list())


# ─────────────────────────────────────────────────────────────
# vwap_daily — Graceful & Column-Guard
# ─────────────────────────────────────────────────────────────

class TestVwapGuards:
    def test_graceful_without_volume_column(self):
        # Kein v → unverändert zurück, keine vwap-Spalte
        df = pl.DataFrame({
            "t": [datetime(2024, 1, 1)],
            "o": [100.0], "h": [110.0], "l": [90.0], "c": [100.0],
        })
        result = vwap_daily(df.lazy()).collect()
        assert "vwap" not in result.columns

    def test_column_guard_does_not_overwrite(self):
        # vwap bereits vorhanden → nicht überschreiben
        df = make_ohlcv((100, 110, 90, 100, 200))
        df = df.with_columns(pl.lit(999.0).alias("vwap"))
        result = run_vwap(df)
        assert result["vwap"][0] == 999.0

    def test_output_is_float32(self):
        df = run_vwap(make_ohlcv((100, 110, 90, 100, 200)))
        assert df["vwap"].dtype == pl.Float32
        assert df["vwap_std"].dtype == pl.Float32


# ─────────────────────────────────────────────────────────────
# Asset VWAP-Methoden
# ─────────────────────────────────────────────────────────────

class TestAssetVwap:
    def _make_df(self, close: float, vwap: float, vwap_std: float) -> pl.DataFrame:
        return pl.DataFrame({
            "t": [datetime(2024, 1, 1)],
            "o": [close], "h": [close], "l": [close], "c": [close],
            "v": [100.0], "vwap": [vwap], "vwap_std": [vwap_std],
        })

    def test_above_vwap_true(self):
        df = self._make_df(close=105.0, vwap=100.0, vwap_std=5.0)
        asset = Asset()
        result = df.with_columns(asset.above_vwap().expr.alias("r"))["r"].to_list()
        assert result == [True]

    def test_above_vwap_false_when_below(self):
        df = self._make_df(close=95.0, vwap=100.0, vwap_std=5.0)
        asset = Asset()
        result = df.with_columns(asset.above_vwap().expr.alias("r"))["r"].to_list()
        assert result == [False]

    def test_below_vwap_true(self):
        df = self._make_df(close=95.0, vwap=100.0, vwap_std=5.0)
        asset = Asset()
        result = df.with_columns(asset.below_vwap().expr.alias("r"))["r"].to_list()
        assert result == [True]

    def test_distance_from_vwap_positive(self):
        # close=110, vwap=100 → distance = 10%
        df = self._make_df(close=110.0, vwap=100.0, vwap_std=5.0)
        asset = Asset()
        result = df.with_columns(asset.distance_from_vwap().alias("r"))["r"].to_list()
        assert abs(result[0] - 10.0) < 0.01

    def test_distance_from_vwap_negative(self):
        # close=90, vwap=100 → distance = -10%
        df = self._make_df(close=90.0, vwap=100.0, vwap_std=5.0)
        asset = Asset()
        result = df.with_columns(asset.distance_from_vwap().alias("r"))["r"].to_list()
        assert abs(result[0] - (-10.0)) < 0.01

    def test_vwap_upper_band(self):
        # vwap=100, std=5, dev=2 → 110
        df = self._make_df(close=100.0, vwap=100.0, vwap_std=5.0)
        asset = Asset()
        result = df.with_columns(asset.vwap_upper_band(dev=2.0).alias("r"))["r"].to_list()
        assert abs(result[0] - 110.0) < 0.01

    def test_vwap_lower_band(self):
        # vwap=100, std=5, dev=2 → 90
        df = self._make_df(close=100.0, vwap=100.0, vwap_std=5.0)
        asset = Asset()
        result = df.with_columns(asset.vwap_lower_band(dev=2.0).alias("r"))["r"].to_list()
        assert abs(result[0] - 90.0) < 0.01

    def test_vwap_property_returns_expr(self):
        asset = Asset()
        assert isinstance(asset.vwap, pl.Expr)
        assert isinstance(asset.vwap_std, pl.Expr)

    def test_context_asset_uses_prefix(self):
        # Kontext-Asset muss auf btcusdt_vwap / btcusdt_c zeigen
        asset = Asset("btcusdt")
        df = pl.DataFrame({
            "t": [datetime(2024, 1, 1)],
            "btcusdt_o": [100.0], "btcusdt_h": [100.0],
            "btcusdt_l": [100.0], "btcusdt_c": [105.0],
            "btcusdt_vwap": [100.0], "btcusdt_vwap_std": [5.0],
        })
        result = df.with_columns(asset.above_vwap().expr.alias("r"))["r"].to_list()
        assert result == [True]
