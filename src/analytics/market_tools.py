"""
market_tools.py — Re-Export-Hub

Alle Funktionen sind jetzt in spezialisierte Module aufgeteilt:

    indicators/candle.py      — Kerzeneigenschaften & Patterns (body, wicks, engulfing, pin bar)
    indicators/momentum.py    — Technische Indikatoren (EMA, SMA, ATR, RSI)
    indicators/structure.py   — Marktstruktur (Swing, BOS, Crossover, Level-Checks, HTF, Trigger)
    indicators/liquidity.py   — SMC & Liquidität (FVG, Liquidity Sweeps, SL/TP)
    indicators/orderflow.py   — Order Flow & Delta (Delta, Divergenz, Absorption, real_buy/sell)

Direkte Imports aus den Modulen werden empfohlen:

    from src.indicators.liquidity  import liquidity_sweep_high, in_active_fvg
    from src.indicators.orderflow  import real_buy, delta_divergence_bull
    from src.indicators.momentum   import atr, rsi
    from src.indicators.structure  import bos_bull_active, crossed_above
    from src.indicators.candle     import is_engulfing_bull, is_pin_bar_bull

Dieser Hub bleibt für Rückwärtskompatibilität bestehen.
"""
from __future__ import annotations


from src.indicators.candle import (
    is_bullish,
    is_bearish,
    body_size,
    candle_range,
    upper_wick,
    lower_wick,
    body_ratio,
    is_engulfing_bull,
    is_engulfing_bear,
    is_pin_bar_bull,
    is_pin_bar_bear,
)

from src.indicators.momentum import (
    ema,
    sma,
    atr,
    rsi,
)

from src.indicators.structure import (
    rolling_high,
    rolling_low,
    swing_high,
    swing_low,
    higher_high,
    lower_low,
    break_of_structure_bull,
    break_of_structure_bear,
    bos_bull_active,
    bos_bear_active,
    crossed_above,
    crossed_below,
    above_level,
    below_level,
    in_zone,
    price_broke_above,
    price_broke_below,
    htf_bull,
    htf_bear,
    htf_open,
    htf_close,
    htf_high,
    htf_low,
    htf_level_swept_high,
    htf_level_swept_low,
    trigger_long,
    trigger_short,
)

from src.indicators.liquidity import (
    touched_bull_fvg,
    touched_bear_fvg,
    in_active_fvg,
    liquidity_sweep_high,
    liquidity_sweep_low,
    sl,
    tp,
)

from src.indicators.orderflow import (
    delta,
    delta_norm,
    delta_ema,
    cumulative_delta,
    delta_positive,
    delta_negative,
    delta_divergence_bull,
    delta_divergence_bear,
    delta_absorption_bull,
    delta_absorption_bear,
    real_buy,
    real_sell,
)

# Interner Alias — verhindert Shadowing durch den `atr=`-Parameter in sl()
_atr = atr

__all__ = [
    # candle
    "is_bullish", "is_bearish", "body_size", "candle_range",
    "upper_wick", "lower_wick", "body_ratio",
    "is_engulfing_bull", "is_engulfing_bear",
    "is_pin_bar_bull", "is_pin_bar_bear",
    # momentum
    "ema", "sma", "atr", "rsi",
    # structure
    "rolling_high", "rolling_low", "swing_high", "swing_low",
    "higher_high", "lower_low",
    "break_of_structure_bull", "break_of_structure_bear",
    "bos_bull_active", "bos_bear_active",
    "crossed_above", "crossed_below",
    "above_level", "below_level", "in_zone",
    "price_broke_above", "price_broke_below",
    "htf_bull", "htf_bear", "htf_open", "htf_close", "htf_high", "htf_low",
    "htf_level_swept_high", "htf_level_swept_low",
    "trigger_long", "trigger_short",
    # liquidity
    "touched_bull_fvg", "touched_bear_fvg", "in_active_fvg",
    "liquidity_sweep_high", "liquidity_sweep_low",
    "sl", "tp",
    # orderflow
    "delta", "delta_norm", "delta_ema", "cumulative_delta",
    "delta_positive", "delta_negative",
    "delta_divergence_bull", "delta_divergence_bear",
    "delta_absorption_bull", "delta_absorption_bear",
    "real_buy", "real_sell",
]
