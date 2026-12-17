"""
Tests für MTFProcessor (join_asof Kausalität) und fvg_zones (Mitigation + Zeitverfall).
"""

import polars as pl
import pytest
from datetime import datetime, timedelta

from src.indicators.mtf import MTFProcessor
from src.indicators.fvg import fvg_1min, fvg_zones, FVG_MAX_AGE


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────────────────────────

def _make_1min_lf(n_hours: int = 3, start: datetime = None) -> pl.LazyFrame:
    """Erstellt synthetischen 1-Min-LazyFrame (n_hours × 60 Zeilen)."""
    if start is None:
        start = datetime(2024, 1, 1, 0, 0, 0)
    rows = n_hours * 60
    timestamps = [start + timedelta(minutes=i) for i in range(rows)]
    return pl.DataFrame({
        "t": timestamps,
        "o": [100.0 + i * 0.1 for i in range(rows)],
        "h": [101.0 + i * 0.1 for i in range(rows)],
        "l": [99.0  + i * 0.1 for i in range(rows)],
        "c": [100.5 + i * 0.1 for i in range(rows)],
    }).sort("t").lazy()


# ─────────────────────────────────────────────────────────────────────────────
# MTFProcessor — Kausalitätsgarantie
# ─────────────────────────────────────────────────────────────────────────────

class TestMTFProcessorCausality:

    def test_columns_added(self):
        """Alle htf_1h_* Spalten werden hinzugefügt."""
        lf = _make_1min_lf(3)
        result = MTFProcessor.resample(lf, "1h").collect()
        for col in ["htf_1h_open", "htf_1h_high", "htf_1h_low", "htf_1h_close", "htf_1h_bull"]:
            assert col in result.columns, f"Spalte {col} fehlt"

    def test_first_hour_is_null(self):
        """Vor Abschluss des ersten HTF-Candles sind alle htf_* Spalten null."""
        lf = _make_1min_lf(3)
        result = MTFProcessor.resample(lf, "1h").collect()
        # Erste 60 Minuten: erster 1h-Candle noch nicht abgeschlossen → null
        first_hour = result.filter(
            pl.col("t") < datetime(2024, 1, 1, 1, 0, 0)
        )
        assert first_hour["htf_1h_close"].is_null().all(), \
            "Erste Stunde sollte null sein (kein abgeschlossener HTF-Candle)"

    def test_second_hour_sees_first_htf_candle(self):
        """Ab t=01:00 ist der erste 1h-Candle [00:00–01:00) sichtbar."""
        lf = _make_1min_lf(3)
        result = MTFProcessor.resample(lf, "1h").collect()
        second_hour = result.filter(
            (pl.col("t") >= datetime(2024, 1, 1, 1, 0, 0)) &
            (pl.col("t") < datetime(2024, 1, 1, 2, 0, 0))
        )
        assert second_hour["htf_1h_close"].is_not_null().all(), \
            "Zweite Stunde sollte HTF-Daten haben"

    def test_candle_open_at_boundary_uses_previous_htf(self):
        """Bei t=01:00 (exakt) sieht man Candle [00:00–01:00), nicht [01:00–02:00)."""
        start = datetime(2024, 1, 1, 0, 0, 0)
        # Erstelle Daten mit bekannten Close-Werten
        rows = 120  # 2 Stunden
        timestamps = [start + timedelta(minutes=i) for i in range(rows)]
        # Erste Stunde: c = 1.0, Zweite Stunde: c = 2.0
        closes = [1.0] * 60 + [2.0] * 60
        lf = pl.DataFrame({
            "t": timestamps,
            "o": closes,
            "h": [v + 0.5 for v in closes],
            "l": [v - 0.5 for v in closes],
            "c": closes,
        }).sort("t").lazy()

        result = MTFProcessor.resample(lf, "1h").collect()

        # Bei t=01:00 muss htf_close = 1.0 sein (Close des [00:00–01:00) Candle)
        row_at_boundary = result.filter(pl.col("t") == datetime(2024, 1, 1, 1, 0, 0))
        assert len(row_at_boundary) == 1
        assert float(row_at_boundary["htf_1h_close"][0]) == pytest.approx(1.0), \
            "Bei t=01:00 muss der [00:00-01:00) Candle (Close=1.0) sichtbar sein, nicht [01:00-02:00)"

    def test_no_look_ahead_during_htf_candle(self):
        """Innerhalb eines HTF-Candles ändert sich der HTF-Wert nicht."""
        lf = _make_1min_lf(3)
        result = MTFProcessor.resample(lf, "1h").collect()
        # Alle Rows in der zweiten Stunde sollen denselben htf_1h_close haben
        second_hour = result.filter(
            (pl.col("t") >= datetime(2024, 1, 1, 1, 0, 0)) &
            (pl.col("t") < datetime(2024, 1, 1, 2, 0, 0))
        )
        unique_closes = second_hour["htf_1h_close"].n_unique()
        assert unique_closes == 1, \
            f"Innerhalb einer Stunde sollte htf_close konstant sein, got {unique_closes} unique"

    def test_column_guard_no_double_compute(self):
        """Zweimaliger Aufruf mit demselben Timeframe berechnet nicht neu."""
        lf = _make_1min_lf(2)
        lf1 = MTFProcessor.resample(lf, "1h")
        lf2 = MTFProcessor.resample(lf1, "1h")  # sollte identisch zurückgeben
        result = lf2.collect()
        # Nur ein Satz htf_1h_* Spalten (kein Duplikat)
        htf_cols = [c for c in result.columns if c.startswith("htf_1h_")]
        assert len(htf_cols) == 7  # open, high, low, close, high_ts, low_ts, bull

    def test_htf_bull_flag_correct(self):
        """htf_bull = True wenn close > open des HTF-Candles."""
        start = datetime(2024, 1, 1, 0, 0, 0)
        rows = 180  # 3 Stunden — Stunde 3 sieht den Stunde-2-Candle
        timestamps = [start + timedelta(minutes=i) for i in range(rows)]
        # Stunde 0: bullish (c > o), Stunde 1: bearish (c < o), Stunde 2: ruhig
        opens  = [100.0] * 60 + [200.0] * 60 + [190.0] * 60
        closes = [110.0] * 60 + [190.0] * 60 + [191.0] * 60  # Stunde 0: bull, Stunde 1: bear
        lf = pl.DataFrame({
            "t": timestamps,
            "o": opens,
            "h": [max(o, c) + 1 for o, c in zip(opens, closes)],
            "l": [min(o, c) - 1 for o, c in zip(opens, closes)],
            "c": closes,
        }).sort("t").lazy()

        result = MTFProcessor.resample(lf, "1h").collect()

        # Zweite Stunde (sieht Stunde-1-Candle: bull)
        second = result.filter(pl.col("t") == datetime(2024, 1, 1, 1, 0, 0))
        assert bool(second["htf_1h_bull"][0]) is True

        # Dritte Stunde (sieht Stunde-2-Candle: bear)
        third = result.filter(pl.col("t") == datetime(2024, 1, 1, 2, 0, 0))
        assert bool(third["htf_1h_bull"][0]) is False

    def test_gap_handling(self):
        """Lücken in den Daten werden via backward strategy überbrückt."""
        # Daten mit 1h Lücke in der Mitte
        start = datetime(2024, 1, 1, 0, 0, 0)
        # Stunde 0 und Stunde 2 (Stunde 1 fehlt komplett)
        ts_h0 = [start + timedelta(minutes=i) for i in range(60)]
        ts_h2 = [start + timedelta(hours=2, minutes=i) for i in range(60)]
        timestamps = ts_h0 + ts_h2
        lf = pl.DataFrame({
            "t": timestamps,
            "o": [100.0] * 120,
            "h": [101.0] * 120,
            "l": [99.0]  * 120,
            "c": [100.5] * 120,
        }).sort("t").lazy()

        result = MTFProcessor.resample(lf, "1h").collect()
        # Stunde-2-Daten sollten HTF-Werte haben (aus Stunde 0, Lücke überbrückt)
        h2_data = result.filter(pl.col("t") >= datetime(2024, 1, 1, 2, 0, 0))
        assert h2_data["htf_1h_close"].is_not_null().all(), \
            "Lücke sollte via backward strategy überbrückt werden"

    def test_multiple_timeframes_independent(self):
        """1h und 4h Timeframes werden unabhängig und korrekt berechnet."""
        lf = _make_1min_lf(5)
        lf = MTFProcessor.resample(lf, "1h")
        lf = MTFProcessor.resample(lf, "4h")
        result = lf.collect()
        for col in ["htf_1h_close", "htf_4h_close", "htf_1h_bull", "htf_4h_bull"]:
            assert col in result.columns


# ─────────────────────────────────────────────────────────────────────────────
# MTFProcessor.resample_session — Completed Session Candles
# ─────────────────────────────────────────────────────────────────────────────

def _make_session_lf() -> pl.LazyFrame:
    """
    Zwei Handelstage (2024-01-02 und 2024-01-03) mit je einigen Bars
    um und innerhalb der London-Session (08:00–16:30 UTC).

    Day 1 London:  open=100 (08:00), high=120 (12:00), low=98 (08:00), close=111 (16:30)
    Day 2 London:  open=112 (08:00), high=130 (12:00), low=110 (08:00), close=122 (16:30)
    """
    from datetime import date

    base = datetime(2024, 1, 2)

    def ts(day_offset: int, hour: int, minute: int = 0) -> datetime:
        return base + timedelta(days=day_offset, hours=hour, minutes=minute)

    # (datetime, o, h, l, c)
    rows = [
        # Day 1 pre-London
        (ts(0, 7,  0),  99.0, 100.0,  98.0,  99.5),
        # Day 1 London
        (ts(0, 8,  0), 100.0, 102.0,  98.0, 101.0),  # open bar (h=102, l=98)
        (ts(0, 12, 0), 104.0, 120.0, 103.0, 105.0),  # high bar (h=120)
        (ts(0, 16, 30), 110.0, 112.0, 109.0, 111.0), # close bar
        # Day 1 post-London
        (ts(0, 17, 0), 111.0, 113.0, 110.0, 112.0),
        # Day 2 pre-London
        (ts(1, 7,  0), 112.0, 113.0, 111.0, 112.0),
        # Day 2 London
        (ts(1, 8,  0), 112.0, 114.0, 110.0, 113.0),  # open bar
        (ts(1, 12, 0), 116.0, 130.0, 115.0, 117.0),  # high bar (h=130)
        (ts(1, 16, 30), 120.0, 122.0, 119.0, 122.0), # close bar
        # Day 2 post-London
        (ts(1, 17, 0), 122.0, 124.0, 121.0, 123.0),
    ]

    df = pl.DataFrame({
        "t":     [r[0] for r in rows],
        "o":     [r[1] for r in rows],
        "h":     [r[2] for r in rows],
        "l":     [r[3] for r in rows],
        "c":     [r[4] for r in rows],
        "t_int": [r[0].hour * 3600 + r[0].minute * 60 for r in rows],
    })
    return df.sort("t").lazy()


class TestResampleSession:

    def test_all_columns_present(self):
        """resample_session produziert alle 7 Session-Spalten."""
        lf = _make_session_lf()
        result = MTFProcessor.resample_session(lf, "lo").collect()
        for col in ["lo_open", "lo_high", "lo_low", "lo_close", "lo_bull",
                    "lo_high_ts", "lo_low_ts"]:
            assert col in result.columns, f"Spalte {col} fehlt"

    def test_pre_london_is_null(self):
        """Vor dem ersten abgeschlossenen London-Candle sind alle lo_* Spalten null."""
        lf = _make_session_lf()
        result = MTFProcessor.resample_session(lf, "lo").collect()
        pre = result.filter(pl.col("t") < datetime(2024, 1, 2, 16, 31, 0))
        assert pre["lo_close"].is_null().all(), \
            "Vor Sessionende sollte lo_close null sein"

    def test_post_london_day1_sees_completed_session(self):
        """Nach London-Ende (Tag 1) zeigt lo_high das finale London-High von Tag 1."""
        lf = _make_session_lf()
        result = MTFProcessor.resample_session(lf, "lo").collect()
        post = result.filter(pl.col("t") == datetime(2024, 1, 2, 17, 0, 0))
        assert len(post) == 1
        assert float(post["lo_high"][0]) == pytest.approx(120.0), \
            "lo_high nach London Tag 1 sollte 120.0 sein"
        assert float(post["lo_low"][0]) == pytest.approx(98.0)
        assert float(post["lo_open"][0]) == pytest.approx(100.0)
        assert float(post["lo_close"][0]) == pytest.approx(111.0)

    def test_bull_flag(self):
        """lo_bull = True wenn lo_close > lo_open (Tag 1: close=111 > open=100)."""
        lf = _make_session_lf()
        result = MTFProcessor.resample_session(lf, "lo").collect()
        post = result.filter(pl.col("t") == datetime(2024, 1, 2, 17, 0, 0))
        assert bool(post["lo_bull"][0]) is True

    def test_day2_pre_london_sees_day1_session(self):
        """Vor London Tag 2 ist noch Tag 1 Session sichtbar (forward-fill)."""
        lf = _make_session_lf()
        result = MTFProcessor.resample_session(lf, "lo").collect()
        pre2 = result.filter(pl.col("t") == datetime(2024, 1, 3, 7, 0, 0))
        assert float(pre2["lo_high"][0]) == pytest.approx(120.0)

    def test_day2_post_london_sees_day2_session(self):
        """Nach London Tag 2 zeigt lo_high das High von Tag 2 (130.0)."""
        lf = _make_session_lf()
        result = MTFProcessor.resample_session(lf, "lo").collect()
        post2 = result.filter(pl.col("t") == datetime(2024, 1, 3, 17, 0, 0))
        assert float(post2["lo_high"][0]) == pytest.approx(130.0)

    def test_column_guard(self):
        """Zweimaliger Aufruf produziert keine duplizierten Spalten."""
        lf = _make_session_lf()
        lf = MTFProcessor.resample_session(lf, "lo")
        lf = MTFProcessor.resample_session(lf, "lo")
        result = lf.collect()
        lo_cols = [c for c in result.columns if c.startswith("lo_")]
        assert len(lo_cols) == 7

    def test_unknown_session_raises(self):
        """Unbekannter Session-Name wirft ValueError."""
        lf = _make_session_lf()
        with pytest.raises(ValueError, match="Unknown session"):
            MTFProcessor.resample_session(lf, "xx").collect()


# ─────────────────────────────────────────────────────────────────────────────
# FVG Zones — Mitigation + Zeitverfall
# ─────────────────────────────────────────────────────────────────────────────

def _make_fvg_lf(prices: list[tuple]) -> pl.LazyFrame:
    """
    Erstellt LazyFrame aus (open, high, low, close) Tuples.
    Fügt t und t_int hinzu.
    """
    n = len(prices)
    start = datetime(2024, 1, 1, 14, 30, 0)
    return pl.DataFrame({
        "t":   [start + timedelta(minutes=i) for i in range(n)],
        "o":   [p[0] for p in prices],
        "h":   [p[1] for p in prices],
        "l":   [p[2] for p in prices],
        "c":   [p[3] for p in prices],
    }).lazy()


class TestFvgZones:

    def test_column_guard(self):
        """Bereits berechnete active_* Spalten werden nicht überschrieben."""
        lf = _make_fvg_lf([(100, 101, 99, 100)] * 10)
        lf = fvg_1min(lf)
        lf = lf.with_columns(pl.lit(999.0).alias("active_bull_fvg_top"))
        lf = fvg_zones(lf)
        result = lf.collect()
        # Wert darf nicht überschrieben worden sein
        assert float(result["active_bull_fvg_top"][0]) == pytest.approx(999.0)

    def test_bull_fvg_zone_active_after_signal(self):
        """Nach einem Bull-FVG bleibt die Zone aktiv (forward-filled)."""
        # Candle 0: h=100 (wird shift(2) für candle 2)
        # Candle 1: beliebig
        # Candle 2: l=105 > h[0]=100 → Bull FVG
        prices = [
            (98, 100, 97, 99),   # candle 0: h=100
            (99, 102, 98, 101),  # candle 1: beliebig
            (104, 108, 105, 107),# candle 2: l=105 > h[0]=100 → Bull FVG ✓
            (106, 109, 104, 107),# candle 3: kein neues FVG, Zone sollte aktiv sein
            (105, 108, 103, 106),# candle 4: kein neues FVG
        ]
        lf = _make_fvg_lf(prices)
        lf = fvg_1min(lf)
        lf = fvg_zones(lf)
        result = lf.collect()

        # Candle 3+4: active_bull_fvg_top sollte gesetzt sein
        assert result["active_bull_fvg_top"][3] is not None
        assert result["active_bull_fvg_top"][4] is not None

    def test_bull_fvg_mitigated_when_price_breaks_bottom(self):
        """Zone wird null wenn Preis die Bottom-Grenze der Zone unterschreitet."""
        prices = [
            (98, 100, 97, 99),    # candle 0: h=100
            (99, 102, 98, 101),   # candle 1
            (104, 108, 105, 107), # candle 2: bull FVG, bottom=100, top=105
            (103, 107, 99, 105),  # candle 3: l=99 < bottom=100 → mitigiert ✓
            (102, 106, 101, 104), # candle 4: Zone sollte null sein
        ]
        lf = _make_fvg_lf(prices)
        lf = fvg_1min(lf)
        lf = fvg_zones(lf)
        result = lf.collect()

        # Candle 4: Zone sollte nach Mitigation null sein
        assert result["active_bull_fvg_top"][4] is None, \
            "Zone sollte nach Mitigation null sein"

    def test_bear_fvg_mitigated_when_price_breaks_top(self):
        """Bear-FVG wird null wenn High die Top-Grenze überschreitet."""
        prices = [
            (102, 105, 101, 103), # candle 0: l=101
            (101, 104, 100, 102), # candle 1
            (97, 99, 95, 96),     # candle 2: h=99 < l[0]=101 → Bear FVG, top=101
            (98, 102, 97, 100),   # candle 3: h=102 > top=101 → mitigiert ✓
            (99, 103, 98, 101),   # candle 4: Zone sollte null sein
        ]
        lf = _make_fvg_lf(prices)
        lf = fvg_1min(lf)
        lf = fvg_zones(lf)
        result = lf.collect()

        assert result["active_bear_fvg_top"][4] is None, \
            "Bear-Zone sollte nach Mitigation null sein"

    def test_zone_expires_after_max_age(self):
        """Zone wird null nach FVG_MAX_AGE Kerzen."""
        # Erstelle FVG, dann FVG_MAX_AGE + 10 ruhige Kerzen
        base_prices = [
            (98, 100, 97, 99),
            (99, 102, 98, 101),
            (104, 108, 105, 107),  # Bull FVG hier
        ]
        # Ruhige Kerzen die Zone nicht mitigieren (l bleibt > bottom=100)
        quiet = [(103, 107, 102, 105)] * (FVG_MAX_AGE + 10)
        prices = base_prices + quiet
        lf = _make_fvg_lf(prices)
        lf = fvg_1min(lf)
        lf = fvg_zones(lf)
        result = lf.collect()

        # Kurz vor dem Ablauf: Zone sollte noch aktiv sein
        idx_before = FVG_MAX_AGE + 1  # noch innerhalb der Grenze (age=FVG_MAX_AGE)
        assert result["active_bull_fvg_top"][idx_before] is not None, \
            f"Zone sollte bei age={FVG_MAX_AGE} noch aktiv sein"

        # Nach dem Ablauf: Zone sollte null sein
        idx_after = FVG_MAX_AGE + 5
        assert result["active_bull_fvg_top"][idx_after] is None, \
            f"Zone sollte nach {FVG_MAX_AGE} Kerzen abgelaufen sein"

    def test_epoch_columns_present(self):
        """_bull_epoch und _bear_epoch Spalten existieren nach fvg_zones."""
        prices = [(100, 101, 99, 100)] * 10
        lf = _make_fvg_lf(prices)
        lf = fvg_1min(lf)
        lf = fvg_zones(lf)
        result = lf.collect()
        assert "_bull_epoch" in result.columns
        assert "_bear_epoch" in result.columns

    def test_new_fvg_resets_epoch(self):
        """Neues FVG in derselben Richtung startet neue Epoche."""
        prices = [
            (98, 100, 97, 99),    # c0: h=100
            (99, 102, 98, 101),   # c1
            (104, 108, 105, 107), # c2: Bull FVG #1 (bottom=100, top=105)
            (106, 110, 103, 108), # c3: h=110
            (109, 114, 112, 113), # c4
            (113, 117, 115, 116), # c5: Bull FVG #2 (l=115 > h[3]=110)
        ]
        lf = _make_fvg_lf(prices)
        lf = fvg_1min(lf)
        lf = fvg_zones(lf)
        result = lf.collect()

        # Epoch sollte bei FVG #2 hochgezählt haben
        assert result["_bull_epoch"][5] > result["_bull_epoch"][2]
