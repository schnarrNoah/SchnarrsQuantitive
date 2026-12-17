"""
TF — Timeframe-Konstanten

Typsichere Strings für alle Timeframe-Angaben.
Ersetzt Magic Strings in asset.tf() und PARAMS choices.

Verwendung:
    from src.signals.tf import TF

    asset.tf(TF.H4).is_bullish()
    Param("5", choices=[TF.M1, TF.M5, TF.M15])
"""
from __future__ import annotations



class TF:
    M1  = "1"
    M3  = "3"
    M5  = "5"
    M10 = "10"
    M15 = "15"
    M30 = "30"
    H1  = "1h"
    H4  = "4h"
    D1  = "1d"
