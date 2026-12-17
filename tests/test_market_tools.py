"""
Unit Tests für src/utils/market_tools.py

Jeder Test prüft genau eine Funktion mit:
  - Happy Path (erwartetes Verhalten)
  - Gegenbeweis (was NICHT True sein soll)
  - Edge Cases wo relevant (Division durch 0, ValueError, etc.)

Testdaten sind synthetische Mini-DataFrames — kein Parquet-I/O.
"""

import pytest
import polars as pl
from datetime import datetime, timedelta

from tests.conftest import make_ohlc, evaluate
from src.analytics.market_tools import (
    # Candle
    is_bullish, is_bearish, body_size, candle_range,
    upper_wick, lower_wick, body_ratio,
    is_engulfing_bull, is_engulfing_bear,
    is_pin_bar_bull, is_pin_bar_bear,
    # Structure
    swing_high, swing_low, higher_high, lower_low,
    break_of_structure_bull, break_of_structure_bear,
    bos_bull_active, bos_bear_active,
    # Momentum
    ema, atr, rsi, sma,
    # Signal
    crossed_above, crossed_below,
    above_level, below_level, in_zone,
    price_broke_above, price_broke_below,
    # SMC
    touched_bull_fvg, touched_bear_fvg, in_active_fvg,
    liquidity_sweep_high, liquidity_sweep_low,
    sl, tp,
)


# ──────────────────────────────────────────────────────────���──
# CANDLE
# ─────────────────────────────────────────────────────────────

class TestIsBullish:
    def test_bullish(self):
        df = make_ohlc((100, 110, 90, 105))     # c > o
        assert evaluate(df, is_bullish()) == [True]

    def test_bearish_candle_returns_false(self):
        df = make_ohlc((100, 110, 90, 95))      # c < o
        assert evaluate(df, is_bullish()) == [False]

    def test_doji_returns_false(self):
        df = make_ohlc((100, 110, 90, 100))     # c == o
        assert evaluate(df, is_bullish()) == [False]


class TestIsBearish:
    def test_bearish(self):
        df = make_ohlc((100, 110, 90, 95))      # c < o
        assert evaluate(df, is_bearish()) == [True]

    def test_bullish_candle_returns_false(self):
        df = make_ohlc((100, 110, 90, 105))
        assert evaluate(df, is_bearish()) == [False]


class TestBodySize:
    def test_bullish_body(self):
        df = make_ohlc((100, 115, 90, 106))     # |106 - 100| = 6
        result = evaluate(df, body_size())
        assert abs(result[0] - 6.0) < 1e-4

    def test_bearish_body(self):
        df = make_ohlc((110, 115, 90, 104))     # |104 - 110| = 6
        result = evaluate(df, body_size())
        assert abs(result[0] - 6.0) < 1e-4

    def test_doji_body_is_zero(self):
        df = make_ohlc((100, 110, 90, 100))
        result = evaluate(df, body_size())
        assert abs(result[0]) < 1e-4


class TestCandleRange:
    def test_range(self):
        df = make_ohlc((100, 115, 90, 105))     # 115 - 90 = 25
        result = evaluate(df, candle_range())
        assert abs(result[0] - 25.0) < 1e-4


class TestUpperWick:
    def test_bullish_upper_wick(self):
        # O=100, H=115, L=90, C=110 → wick = 115 - max(100,110) = 5
        df = make_ohlc((100, 115, 90, 110))
        result = evaluate(df, upper_wick())
        assert abs(result[0] - 5.0) < 1e-4

    def test_bearish_upper_wick(self):
        # O=110, H=115, L=90, C=100 → wick = 115 - max(110,100) = 5
        df = make_ohlc((110, 115, 90, 100))
        result = evaluate(df, upper_wick())
        assert abs(result[0] - 5.0) < 1e-4


class TestLowerWick:
    def test_bullish_lower_wick(self):
        # O=100, H=115, L=88, C=110 → wick = min(100,110) - 88 = 12
        df = make_ohlc((100, 115, 88, 110))
        result = evaluate(df, lower_wick())
        assert abs(result[0] - 12.0) < 1e-4

    def test_bearish_lower_wick(self):
        # O=110, H=115, L=88, C=100 → wick = min(110,100) - 88 = 12
        df = make_ohlc((110, 115, 88, 100))
        result = evaluate(df, lower_wick())
        assert abs(result[0] - 12.0) < 1e-4


class TestBodyRatio:
    def test_ratio(self):
        # O=100, H=120, L=80, C=110 → body=10, range=40, ratio=0.25
        df = make_ohlc((100, 120, 80, 110))
        result = evaluate(df, body_ratio())
        assert abs(result[0] - 0.25) < 1e-4

    def test_zero_range_returns_null(self):
        df = make_ohlc((100, 100, 100, 100))    # H==L → range=0 → division by null
        result = evaluate(df, body_ratio())
        assert result[0] is None


class TestEngulfingBull:
    def test_detects_bull_engulfing(self):
        # Row 0: bearish (O=110, C=100)
        # Row 1: bullish engulfing — C=112 > prevO=110, O=98 < prevC=100
        df = make_ohlc(
            (110, 115, 95, 100),
            (98,  120, 95, 112),
        )
        result = evaluate(df, is_engulfing_bull())
        assert result[1] == True

    def test_no_engulfing_when_prev_was_bullish(self):
        # Kein Engulfing wenn vorherige Kerze bullish war
        df = make_ohlc(
            (100, 115, 95, 110),    # bullish
            (98,  120, 95, 115),    # bullish — kein bearish predecessor
        )
        result = evaluate(df, is_engulfing_bull())
        assert result[1] != True

    def test_no_engulfing_when_not_fully_engulfed(self):
        # C=108 < prevO=110 → kein Engulfing
        df = make_ohlc(
            (110, 115, 95, 100),
            (98,  112, 95, 108),
        )
        result = evaluate(df, is_engulfing_bull())
        assert result[1] != True


class TestEngulfingBear:
    def test_detects_bear_engulfing(self):
        # Row 0: bullish (O=100, C=110)
        # Row 1: bearish engulfing — C=98 < prevO=100, O=112 > prevC=110
        df = make_ohlc(
            (100, 115, 95, 110),
            (112, 120, 95, 98),
        )
        result = evaluate(df, is_engulfing_bear())
        assert result[1] == True

    def test_no_engulfing_when_prev_was_bearish(self):
        df = make_ohlc(
            (110, 115, 95, 100),    # bearish
            (112, 120, 95, 98),
        )
        result = evaluate(df, is_engulfing_bear())
        assert result[1] != True


class TestPinBar:
    def test_bull_pin_bar(self):
        # lower_wick = min(100,105) - 80 = 20, body = 5 → 20 >= 5*2 → True
        df = make_ohlc((100, 106, 80, 105))
        assert evaluate(df, is_pin_bar_bull(wick_ratio=2.0)) == [True]

    def test_bull_pin_bar_fails_without_wick(self):
        # Normaler Body, kleiner Wick
        df = make_ohlc((100, 115, 98, 110))     # lower_wick = 2, body = 10
        assert evaluate(df, is_pin_bar_bull(wick_ratio=2.0)) == [False]

    def test_bear_pin_bar(self):
        # upper_wick = 125 - max(105,100) = 20, body = 5 → 20 >= 5*2 → True
        df = make_ohlc((105, 125, 100, 100))
        assert evaluate(df, is_pin_bar_bear(wick_ratio=2.0)) == [True]

    def test_bear_pin_bar_fails_without_wick(self):
        df = make_ohlc((100, 102, 85, 95))      # upper_wick = 2, body = 5
        assert evaluate(df, is_pin_bar_bear(wick_ratio=2.0)) == [False]


# ─────────────────────────────────────────────────────────────
# STRUCTURE
# ─────────────────────────────────────────────────────────────

# Hilfsfunktion: DataFrame mit schrittweise steigenden Highs
def _rising_highs(n=8):
    """h = [100, 102, 104, 106, 108, 110, 112, 114], c=h-2"""
    return make_ohlc(*[(h - 2, h, h - 6, h - 2) for h in range(100, 100 + n * 2, 2)])


def _falling_lows(n=8):
    """l = [100, 98, 96, 94, 92, 90, 88, 86], c=l+2"""
    return make_ohlc(*[(l + 4, l + 6, l, l + 2) for l in range(100, 100 - n * 2, -2)])


class TestSwingHighLow:
    def test_swing_high(self):
        df = _rising_highs()
        result = evaluate(df, swing_high(3))
        # Index 4: max(h[1], h[2], h[3]) = max(102, 104, 106) = 106
        # h[i] = 100 + i*2
        assert abs(result[4] - 106.0) < 1e-3

    def test_swing_low(self):
        df = _falling_lows()
        result = evaluate(df, swing_low(3))
        # Index 4: min(l[1], l[2], l[3]) = min(98, 96, 94) = 94
        # l[i] = 100 - i*2
        assert abs(result[4] - 94.0) < 1e-3

    def test_swing_high_null_at_start(self):
        df = _rising_highs()
        result = evaluate(df, swing_high(3))
        assert result[0] is None


class TestHigherHighLowerLow:
    def test_higher_high(self):
        df = _rising_highs()
        result = evaluate(df, higher_high(3))
        # Index 4: h[4]=108 > swing_high(3)=106 → True
        assert result[4] == True

    def test_not_higher_high(self):
        # Konstante Highs → kein HH
        df = make_ohlc(*[(99, 100, 95, 99)] * 8)
        result = evaluate(df, higher_high(3))
        assert result[4] == False

    def test_lower_low(self):
        df = _falling_lows()
        result = evaluate(df, lower_low(3))
        assert result[4] == True

    def test_not_lower_low(self):
        df = make_ohlc(*[(99, 105, 100, 99)] * 8)
        result = evaluate(df, lower_low(3))
        assert result[4] == False


class TestBreakOfStructure:
    def test_bos_bull(self):
        # Index 4: c=120 >> swing_high(3)=106
        df = make_ohlc(
            (98, 100, 94, 98),
            (98, 102, 94, 98),
            (98, 104, 94, 98),
            (98, 106, 94, 98),
            (98, 125, 94, 120),   # BOS
            (98, 108, 94, 98),
        )
        result = evaluate(df, break_of_structure_bull(3))
        assert result[4] == True
        assert result[5] == False

    def test_bos_bear(self):
        # Index 4: c=75 << swing_low(3)=94
        df = make_ohlc(
            (102, 106, 100, 102),
            (102, 106, 98, 102),
            (102, 106, 96, 102),
            (102, 106, 94, 102),
            (102, 106, 70, 75),    # BOS bear
            (102, 106, 94, 102),
        )
        result = evaluate(df, break_of_structure_bear(3))
        assert result[4] == True
        assert result[5] == False


class TestBosActive:
    def test_bos_bull_active_stays_on_for_window(self):
        # BOS bei Index 4, window=3 → aktiv bei 4, 5, 6 — aus bei 7
        df = make_ohlc(
            (98, 100, 94, 98),
            (98, 102, 94, 98),
            (98, 104, 94, 98),
            (98, 106, 94, 98),
            (98, 125, 94, 120),   # BOS hier
            (98, 108, 94, 98),
            (98, 108, 94, 98),
            (98, 108, 94, 98),    # window abgelaufen
        )
        result = evaluate(df, bos_bull_active(lookback=3, window=3))
        assert result[4] == True
        assert result[5] == True
        assert result[6] == True
        assert result[7] == False

    def test_bos_bear_active_stays_on_for_window(self):
        df = make_ohlc(
            (102, 106, 100, 102),
            (102, 106, 98,  102),
            (102, 106, 96,  102),
            (102, 106, 94,  102),
            (102, 106, 70,  75),   # BOS bear
            (102, 106, 94,  102),
            (102, 106, 94,  102),
            (102, 106, 94,  102),  # window abgelaufen
        )
        result = evaluate(df, bos_bear_active(lookback=3, window=3))
        assert result[4] == True
        assert result[5] == True
        assert result[6] == True
        assert result[7] == False

    def test_bos_bull_false_when_no_bos(self):
        df = make_ohlc(*[(98, 100, 94, 98)] * 8)
        result = evaluate(df, bos_bull_active(lookback=3, window=3))
        assert all(v in (False, None) for v in result)


# ─────────────────────────────────────────────────────────────
# MOMENTUM
# ─────────────────────────────────────────────────────────────

def _constant_close(value: float, n: int = 30) -> pl.DataFrame:
    t0 = datetime(2024, 1, 1)
    return pl.DataFrame({
        "t": [t0 + timedelta(minutes=i) for i in range(n)],
        "o": [value] * n,
        "h": [value + 5] * n,
        "l": [value - 5] * n,
        "c": [value] * n,
    })


class TestEma:
    def test_constant_series_converges_to_value(self):
        df = _constant_close(100.0)
        result = evaluate(df, ema(5))
        assert abs(result[-1] - 100.0) < 0.01

    def test_rising_close_ema_below_close(self):
        # EMA ist träger als Close → bei steigenden Preisen liegt EMA darunter
        n = 30
        t0 = datetime(2024, 1, 1)
        closes = [float(100 + i) for i in range(n)]
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(n)],
            "o": closes, "h": closes, "l": closes, "c": closes,
        })
        result = evaluate(df, ema(5))
        assert result[-1] < closes[-1]


class TestSma:
    def test_sma_average(self):
        # c = [1, 2, 3, 4, 5], sma(3): index 2 = 2.0, index 4 = 4.0
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(5)],
            "o": [1.0] * 5, "h": [6.0] * 5, "l": [0.0] * 5,
            "c": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        result = evaluate(df, sma(3))
        assert result[2] == pytest.approx(2.0, abs=1e-4)
        assert result[4] == pytest.approx(4.0, abs=1e-4)

    def test_sma_null_before_warmup(self):
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(5)],
            "o": [1.0] * 5, "h": [6.0] * 5, "l": [0.0] * 5,
            "c": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        result = evaluate(df, sma(3))
        assert result[0] is None
        assert result[1] is None


class TestAtr:
    def test_constant_candles_converge_to_hl_range(self):
        # H-L = 10 jede Kerze, prev_c = c → TR = 10, ATR → 10
        df = make_ohlc(*[(100, 105, 95, 100)] * 30)
        result = evaluate(df, atr(14))
        assert abs(result[-1] - 10.0) < 0.5

    def test_atr_positive(self):
        df = make_ohlc(*[(100, 110, 90, 100)] * 30)
        result = evaluate(df, atr(14))
        assert all(v > 0 for v in result if v is not None)


class TestRsi:
    def test_all_gains_approaches_100(self):
        n = 30
        t0 = datetime(2024, 1, 1)
        closes = [float(100 + i * 2) for i in range(n)]
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(n)],
            "o": closes, "h": [c + 1 for c in closes],
            "l": [c - 1 for c in closes], "c": closes,
        })
        result = evaluate(df, rsi(14))
        assert result[-1] > 90

    def test_all_losses_approaches_0(self):
        n = 30
        t0 = datetime(2024, 1, 1)
        closes = [float(300 - i * 2) for i in range(n)]
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(n)],
            "o": closes, "h": [c + 1 for c in closes],
            "l": [c - 1 for c in closes], "c": closes,
        })
        result = evaluate(df, rsi(14))
        assert result[-1] < 10

    def test_rsi_range_0_to_100(self):
        # Abwechselnd steigende und fallende Closes → RSI im Bereich 0–100
        import math
        closes = [100.0 + (5 if i % 2 == 0 else -3) * (i + 1) for i in range(30)]
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(30)],
            "o": closes, "h": [c + 2 for c in closes],
            "l": [c - 2 for c in closes], "c": closes,
        })
        result = [v for v in evaluate(df, rsi(14)) if v is not None and not math.isnan(v)]
        assert len(result) > 0
        assert all(0 <= v <= 100 for v in result)


# ─────────────────────────────────────────────────────────────
# SIGNAL
# ─────────────────────────────────────────────────────────────

def _two_series_df(fast: list, slow: list) -> pl.DataFrame:
    t0 = datetime(2024, 1, 1)
    n = len(fast)
    return pl.DataFrame({
        "t":    [t0 + timedelta(minutes=i) for i in range(n)],
        "o":    [100.0] * n, "h": [110.0] * n, "l": [90.0] * n, "c": [100.0] * n,
        "fast": [float(v) for v in fast],
        "slow": [float(v) for v in slow],
    })


class TestCrossedAbove:
    def test_detects_cross(self):
        # fast: 90 → 95 → 105 → 110 (kreuzt slow=100 zwischen index 1 und 2)
        df = _two_series_df([90, 95, 105, 110], [100, 100, 100, 100])
        result = evaluate(df, crossed_above(pl.col("fast"), pl.col("slow")))
        assert result[2] == True

    def test_no_cross_when_already_above(self):
        df = _two_series_df([105, 108, 110, 115], [100, 100, 100, 100])
        result = evaluate(df, crossed_above(pl.col("fast"), pl.col("slow")))
        assert result[2] == False
        assert result[3] == False

    def test_no_cross_when_below(self):
        df = _two_series_df([90, 92, 94, 96], [100, 100, 100, 100])
        result = evaluate(df, crossed_above(pl.col("fast"), pl.col("slow")))
        assert all(v in (False, None) for v in result)


class TestCrossedBelow:
    def test_detects_cross(self):
        # fast: 110 → 105 → 95 → 90 (kreuzt slow=100 zwischen index 1 und 2)
        df = _two_series_df([110, 105, 95, 90], [100, 100, 100, 100])
        result = evaluate(df, crossed_below(pl.col("fast"), pl.col("slow")))
        assert result[2] == True

    def test_no_cross_when_already_below(self):
        df = _two_series_df([95, 93, 91, 89], [100, 100, 100, 100])
        result = evaluate(df, crossed_below(pl.col("fast"), pl.col("slow")))
        assert result[2] == False


class TestAboveBelowLevel:
    def test_above_level(self):
        df = make_ohlc((100, 110, 90, 105)).with_columns(pl.lit(100.0).alias("lvl"))
        assert evaluate(df, above_level("c", "lvl")) == [True]

    def test_not_above_level(self):
        df = make_ohlc((100, 110, 90, 95)).with_columns(pl.lit(100.0).alias("lvl"))
        assert evaluate(df, above_level("c", "lvl")) == [False]

    def test_below_level(self):
        df = make_ohlc((100, 110, 90, 95)).with_columns(pl.lit(100.0).alias("lvl"))
        assert evaluate(df, below_level("c", "lvl")) == [True]

    def test_not_below_level(self):
        df = make_ohlc((100, 110, 90, 105)).with_columns(pl.lit(100.0).alias("lvl"))
        assert evaluate(df, below_level("c", "lvl")) == [False]


class TestInZone:
    def test_price_inside_zone(self):
        df = make_ohlc((100, 110, 90, 95)).with_columns([
            pl.lit(100.0).alias("top"), pl.lit(90.0).alias("bottom"),
        ])
        assert evaluate(df, in_zone("c", "top", "bottom")) == [True]

    def test_price_above_zone(self):
        df = make_ohlc((100, 115, 90, 105)).with_columns([
            pl.lit(100.0).alias("top"), pl.lit(90.0).alias("bottom"),
        ])
        assert evaluate(df, in_zone("c", "top", "bottom")) == [False]

    def test_price_on_zone_boundary(self):
        df = make_ohlc((100, 110, 90, 100)).with_columns([
            pl.lit(100.0).alias("top"), pl.lit(90.0).alias("bottom"),
        ])
        assert evaluate(df, in_zone("c", "top", "bottom")) == [True]


class TestPriceBroke:
    def test_broke_above(self):
        df = make_ohlc(
            (99, 105, 95, 98),    # c=98 < 100
            (99, 105, 95, 99),    # c=99 < 100
            (99, 110, 95, 105),   # c=105 > 100, prev=99 ≤ 100 → Breakout
            (99, 110, 95, 108),   # schon drüber, kein neuer Break
        ).with_columns(pl.lit(100.0).alias("level"))
        result = evaluate(df, price_broke_above("level"))
        assert result[2] == True
        assert result[3] == False

    def test_broke_below(self):
        df = make_ohlc(
            (99, 105, 95, 102),
            (99, 105, 95, 101),
            (99, 105, 95, 98),    # c=98 < 100, prev=101 ≥ 100 → Breakdown
            (99, 105, 95, 97),
        ).with_columns(pl.lit(100.0).alias("level"))
        result = evaluate(df, price_broke_below("level"))
        assert result[2] == True
        assert result[3] == False


# ─────────────────────────────────────────────────────────────
# SMC
# ─────────────────────────────────────────────────────────────

class TestTouchedFvg:
    def test_touched_bull_fvg(self):
        # l=95 liegt in Bull-FVG [93, 100]
        df = make_ohlc((100, 110, 95, 105)).with_columns([
            pl.lit(100.0).alias("bull_fvg_top"),
            pl.lit(93.0).alias("bull_fvg_bottom"),
        ])
        assert evaluate(df, touched_bull_fvg()) == [True]

    def test_not_touched_bull_fvg(self):
        # l=80 liegt unter Bull-FVG [93, 100]
        df = make_ohlc((100, 110, 80, 105)).with_columns([
            pl.lit(100.0).alias("bull_fvg_top"),
            pl.lit(93.0).alias("bull_fvg_bottom"),
        ])
        assert evaluate(df, touched_bull_fvg()) == [False]

    def test_touched_bear_fvg(self):
        # h=108 liegt in Bear-FVG [106, 112]
        df = make_ohlc((100, 108, 90, 95)).with_columns([
            pl.lit(112.0).alias("bear_fvg_top"),
            pl.lit(106.0).alias("bear_fvg_bottom"),
        ])
        assert evaluate(df, touched_bear_fvg()) == [True]

    def test_not_touched_bear_fvg(self):
        # h=104 liegt unter Bear-FVG [106, 112]
        df = make_ohlc((100, 104, 90, 95)).with_columns([
            pl.lit(112.0).alias("bear_fvg_top"),
            pl.lit(106.0).alias("bear_fvg_bottom"),
        ])
        assert evaluate(df, touched_bear_fvg()) == [False]


class TestInActiveFvg:
    def test_bull_close_mode_inside(self):
        # c=97 in [93, 100]
        df = make_ohlc((100, 110, 90, 97)).with_columns([
            pl.lit(100.0).alias("active_bull_fvg_top"),
            pl.lit(93.0).alias("active_bull_fvg_bottom"),
        ])
        assert evaluate(df, in_active_fvg("bull", mode="close")) == [True]

    def test_bull_close_mode_outside(self):
        # c=105 > 100 → außerhalb
        df = make_ohlc((100, 110, 90, 105)).with_columns([
            pl.lit(100.0).alias("active_bull_fvg_top"),
            pl.lit(93.0).alias("active_bull_fvg_bottom"),
        ])
        assert evaluate(df, in_active_fvg("bull", mode="close")) == [False]

    def test_bull_wick_mode(self):
        # l=95 in [93, 100] — mode="wick" nutzt l für bull
        df = make_ohlc((100, 115, 95, 110)).with_columns([
            pl.lit(100.0).alias("active_bull_fvg_top"),
            pl.lit(93.0).alias("active_bull_fvg_bottom"),
        ])
        assert evaluate(df, in_active_fvg("bull", mode="wick")) == [True]

    def test_bear_close_mode_inside(self):
        # c=108 in [105, 112]
        df = make_ohlc((100, 115, 90, 108)).with_columns([
            pl.lit(112.0).alias("active_bear_fvg_top"),
            pl.lit(105.0).alias("active_bear_fvg_bottom"),
        ])
        assert evaluate(df, in_active_fvg("bear", mode="close")) == [True]

    def test_bear_wick_mode(self):
        # h=109 in [105, 112] — mode="wick" nutzt h für bear
        df = make_ohlc((100, 109, 90, 95)).with_columns([
            pl.lit(112.0).alias("active_bear_fvg_top"),
            pl.lit(105.0).alias("active_bear_fvg_bottom"),
        ])
        assert evaluate(df, in_active_fvg("bear", mode="wick")) == [True]

    def test_invalid_direction_raises(self):
        with pytest.raises(ValueError):
            in_active_fvg("invalid", mode="close")


class TestLiquiditySweep:
    def test_sweep_high(self):
        # Index 4: h=120 > swing_high(3)=106, c=102 < 106 → Sweep
        df = make_ohlc(
            (98, 100, 94, 98),
            (98, 102, 94, 98),
            (98, 104, 94, 98),
            (98, 106, 94, 98),
            (98, 120, 94, 102),   # Sweep: h>swing, c<swing
        )
        result = evaluate(df, liquidity_sweep_high(3))
        assert result[4] == True

    def test_no_sweep_high_when_close_above(self):
        # c=115 > swing_high=106 → kein Sweep (kein Rejection)
        df = make_ohlc(
            (98, 100, 94, 98),
            (98, 102, 94, 98),
            (98, 104, 94, 98),
            (98, 106, 94, 98),
            (98, 120, 94, 115),
        )
        result = evaluate(df, liquidity_sweep_high(3))
        assert result[4] == False

    def test_sweep_low(self):
        # Index 4: l=70 < swing_low(3)=94, c=96 > 94 → Sweep
        df = make_ohlc(
            (102, 106, 100, 102),
            (102, 106, 98, 102),
            (102, 106, 96, 102),
            (102, 106, 94, 102),
            (102, 106, 70, 96),    # Sweep: l<swing, c>swing
        )
        result = evaluate(df, liquidity_sweep_low(3))
        assert result[4] == True

    def test_no_sweep_low_when_close_below(self):
        # c=88 < swing_low=94 → kein Sweep
        df = make_ohlc(
            (102, 106, 100, 102),
            (102, 106, 98,  102),
            (102, 106, 96,  102),
            (102, 106, 94,  102),
            (102, 106, 70,  88),
        )
        result = evaluate(df, liquidity_sweep_low(3))
        assert result[4] == False


class TestSlAndTp:
    def test_sl_atr_long(self):
        # H-L=10, ATR→10, atr=1.0, entry=1000 → sl ≈ 990
        df = make_ohlc(*[(995, 1005, 995, 1000)] * 30).with_columns(
            pl.lit(1000.0).alias("entry_long")
        )
        result = evaluate(df, sl("long", atr=1.0, period=14))
        assert abs(result[-1] - 990.0) < 0.5

    def test_sl_atr_short(self):
        # sl = entry + ATR*atr = 1000 + 10 = 1010
        df = make_ohlc(*[(995, 1005, 995, 1000)] * 30).with_columns(
            pl.lit(1000.0).alias("entry_short")
        )
        result = evaluate(df, sl("short", atr=1.0, period=14))
        assert abs(result[-1] - 1010.0) < 0.5

    def test_sl_swing_long(self):
        # rolling_min(l, 3) of [90,91,92] = 90, buffer=0 → sl=90
        df = make_ohlc(*[(100, 110, 90, 100), (100, 110, 91, 100), (100, 110, 92, 100)])
        df = df.with_columns(pl.lit(100.0).alias("entry_long"))
        result = evaluate(df, sl("long", swing=3))
        assert result[-1] == 90.0

    def test_sl_swing_short(self):
        # rolling_max(h, 3) of [110,111,112] = 112, buffer=1 → sl=113
        df = make_ohlc(*[(100, 110, 90, 100), (100, 111, 90, 100), (100, 112, 90, 100)])
        df = df.with_columns(pl.lit(100.0).alias("entry_short"))
        result = evaluate(df, sl("short", swing=3, buffer=1.0))
        assert result[-1] == 113.0

    def test_sl_invalid_direction(self):
        with pytest.raises(ValueError):
            sl("invalid", atr=1.5)

    def test_sl_no_mode_raises(self):
        with pytest.raises(ValueError):
            sl("long")

    def test_sl_two_modes_raises(self):
        with pytest.raises(ValueError):
            sl("long", atr=1.5, swing=20)

    def test_tp_rrr_long(self):
        # entry=100, sl=90, rrr=2 → tp = 100 + (100-90)*2 = 120
        df = make_ohlc((100, 110, 90, 100)).with_columns([
            pl.lit(100.0).alias("entry_long"),
            pl.lit(90.0).alias("sl_long"),
        ])
        result = evaluate(df, tp("long", rrr=2.0))
        assert abs(result[0] - 120.0) < 1e-4

    def test_tp_rrr_short(self):
        # entry=100, sl=110, rrr=2 → tp = 100 - (110-100)*2 = 80
        df = make_ohlc((100, 110, 90, 100)).with_columns([
            pl.lit(100.0).alias("entry_short"),
            pl.lit(110.0).alias("sl_short"),
        ])
        result = evaluate(df, tp("short", rrr=2.0))
        assert abs(result[0] - 80.0) < 1e-4

    def test_tp_invalid_direction(self):
        with pytest.raises(ValueError):
            tp("invalid")

    def test_tp_two_modes_raises(self):
        with pytest.raises(ValueError):
            tp("long", session="lo", htf="1h")
