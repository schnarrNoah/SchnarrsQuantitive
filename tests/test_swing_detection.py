"""
Swing High / Low Erkennung — Visualisierungstest

Gibt aus wo SwingDetector bestätigte Pivot-Highs und -Lows setzt.
Aufruf: pytest tests/test_swing_detection.py -s
"""

import polars as pl
import pytest
from src.indicators.swing import _swing_levels


def _raw_pivots(df: pl.DataFrame, *, left: int, right: int):
    """Gibt Liste von (bar_idx, 'SH'|'SL', price) zurück — ohne Kausalitäts-Shift."""
    highs = df["h"].to_list()
    lows  = df["l"].to_list()
    n = len(highs)
    result = []
    for i in range(left, n - right):
        if highs[i] > max(highs[i-left:i]) and highs[i] > max(highs[i+1:i+right+1]):
            result.append((i, "SH", highs[i]))
        if lows[i] < min(lows[i-left:i]) and lows[i] < min(lows[i+1:i+right+1]):
            result.append((i, "SL", lows[i]))
    return result

RAW = [
    (100.12, 101.34, 99.45,  100.89, 520), (100.89, 101.56, 100.12, 101.01, 480),
    (101.01, 102.15, 100.45, 101.78, 510), (101.78, 102.34, 101.12, 101.95, 490),
    (101.95, 102.56, 101.23, 102.34, 500), (102.34, 103.01, 101.78, 102.67, 530),
    (102.67, 103.45, 102.12, 103.12, 550), (103.12, 103.78, 102.56, 103.23, 520),
    (103.23, 103.89, 102.89, 103.45, 510), (103.45, 104.12, 103.01, 103.78, 540),
    (103.78, 104.56, 103.34, 104.23, 560), (104.23, 104.89, 103.78, 104.45, 530),
    (104.45, 105.12, 104.01, 104.78, 550), (104.78, 105.45, 104.34, 105.01, 570),
    (105.01, 105.67, 104.56, 105.23, 540), (105.23, 105.89, 104.89, 105.45, 560),
    (105.45, 106.12, 105.01, 105.78, 580), (105.78, 106.45, 105.34, 106.01, 550),
    (106.01, 106.67, 105.56, 106.23, 570), (106.23, 106.89, 105.89, 106.45, 590),
    (106.45, 107.12, 106.01, 106.78, 560), (106.78, 107.45, 106.34, 107.01, 580),
    (107.01, 107.67, 106.56, 107.23, 600), (107.23, 107.89, 106.89, 107.45, 570),
    (107.45, 108.12, 107.01, 107.78, 590), (107.78, 108.45, 107.34, 108.01, 610),
    (108.01, 108.67, 107.56, 108.23, 580), (108.23, 108.89, 107.89, 108.45, 600),
    (108.45, 109.12, 108.01, 108.78, 620), (108.78, 109.45, 108.34, 109.01, 590),
    (109.01, 109.67, 108.56, 109.23, 610), (109.23, 109.89, 108.89, 109.45, 630),
    (109.45, 110.12, 109.01, 109.78, 600), (109.78, 110.45, 109.34, 110.01, 620),
    (110.01, 110.67, 109.56, 110.23, 640), (110.23, 110.89, 109.89, 110.45, 610),
    (110.45, 111.12, 110.01, 110.78, 630), (110.78, 111.45, 110.34, 111.01, 650),
    (111.01, 111.67, 110.56, 111.23, 620), (111.23, 111.89, 110.89, 111.45, 640),
    (111.45, 112.12, 111.01, 111.78, 660), (111.78, 112.45, 111.34, 112.01, 630),
    (112.01, 112.67, 111.56, 112.23, 650), (112.23, 112.89, 111.89, 112.45, 670),
    (112.45, 113.12, 112.01, 112.78, 640), (112.78, 113.45, 112.34, 113.01, 660),
    (113.01, 113.67, 112.56, 113.23, 680), (113.23, 113.89, 112.89, 113.45, 650),
    (113.45, 114.12, 113.01, 113.78, 670), (113.78, 114.45, 113.34, 114.01, 690),
    (114.01, 114.67, 113.56, 114.23, 660), (114.23, 114.89, 113.89, 114.45, 680),
    (114.45, 115.12, 114.01, 114.78, 700), (114.78, 115.45, 114.34, 115.01, 670),
    (115.01, 115.67, 114.56, 115.23, 690), (115.23, 115.89, 114.89, 115.45, 710),
    (115.45, 116.12, 115.01, 115.78, 680), (115.78, 116.45, 115.34, 116.01, 700),
    (116.01, 116.67, 115.56, 116.23, 720), (116.23, 116.89, 115.89, 116.45, 690),
    (116.45, 117.12, 116.01, 116.78, 710), (116.78, 117.45, 116.34, 117.01, 730),
    (117.01, 117.67, 116.56, 117.23, 700), (117.23, 117.89, 116.89, 117.45, 720),
    (117.45, 118.12, 117.01, 117.78, 740), (117.78, 118.45, 117.34, 118.01, 710),
    (118.01, 118.67, 117.56, 118.23, 730), (118.23, 118.89, 117.89, 118.45, 750),
    (118.45, 119.12, 118.01, 118.78, 720), (118.78, 119.45, 118.34, 119.01, 740),
    (119.01, 119.67, 118.56, 119.23, 760), (119.23, 119.89, 118.89, 119.45, 730),
    (119.45, 120.12, 119.01, 119.78, 750), (119.78, 120.45, 119.34, 120.01, 770),
    (120.01, 120.67, 119.56, 120.23, 740), (120.23, 120.89, 119.89, 120.45, 760),
    (120.45, 121.12, 120.01, 120.78, 780), (120.78, 121.45, 120.34, 121.01, 750),
    (121.01, 121.67, 120.56, 121.23, 770), (121.23, 121.89, 120.89, 121.45, 790),
]


def _make_frame() -> pl.LazyFrame:
    return pl.DataFrame({
        "o": [r[0] for r in RAW],
        "h": [r[1] for r in RAW],
        "l": [r[2] for r in RAW],
        "c": [r[3] for r in RAW],
        "v": [r[4] for r in RAW],
    }).lazy()


@pytest.mark.parametrize("left,right", [(2, 2), (3, 3)])
def test_print_swing_levels_original(left, right):
    """Originaldata — monotoner Aufwärtstrend, erwartet: keine Swings."""
    lf = _make_frame()
    result = _swing_levels(
        lf,
        high_col="h",
        low_col="l",
        left=left,
        right=right,
        out_high="swing_h",
        out_low="swing_l",
    ).collect()

    # Pivot-Bars: wo sich der forward-filled Level ändert
    prev_sh = result["swing_h"].shift(1)
    prev_sl = result["swing_l"].shift(1)
    new_sh = result["swing_h"] != prev_sh
    new_sl = result["swing_l"] != prev_sl

    print(f"\n{'─'*70}")
    print(f"left={left}  right={right}  (Bestätigung nach {right} Bars)")
    print(f"{'─'*70}")
    print(f"{'Bar':>4}  {'High':>7}  {'Low':>7}  {'last_SH':>8}  {'last_SL':>8}  {'':6}")
    print(f"{'─'*70}")

    for i, row in enumerate(result.iter_rows(named=True)):
        tag = ""
        if new_sh[i] and i > 0:
            tag += "▲ SH"
        if new_sl[i] and i > 0:
            tag += "  ▼ SL" if tag else "▼ SL"

        sh = f"{row['swing_h']:.2f}" if row["swing_h"] is not None else "  —  "
        sl = f"{row['swing_l']:.2f}" if row["swing_l"] is not None else "  —  "
        print(f"{i:>4}  {row['h']:>7.2f}  {row['l']:>7.2f}  {sh:>8}  {sl:>8}  {tag}")

    sh_bars = [i for i in range(1, len(result)) if new_sh[i]]
    sl_bars = [i for i in range(1, len(result)) if new_sl[i]]
    print(f"\nSwing Highs bestätigt an Bar: {sh_bars}")
    print(f"Swing Lows  bestätigt an Bar: {sl_bars}")

    # Rohpivots (kein Kausalitäts-Shift) zur manuellen Verifikation
    pivots = _raw_pivots(result, left=left, right=right)
    if pivots:
        print(f"\nRohpivots (bar, typ, preis):")
        for bar, kind, price in pivots:
            print(f"  Bar {bar:>3}  {kind}  {price:.2f}  → kausal sichtbar ab Bar {bar + right}")
    else:
        print("\n⚠ Keine Pivots in diesem Datensatz (monotoner Trend — kein Rücksetzer).")


# ── Zweiter Test mit Daten die echte Swings haben ────────────────────────────

ZIGZAG = [
    # o        h        l       c       v       ← Bar
    (100.0, 101.0,  99.5, 100.5,  500),   #  0  aufwärts
    (100.5, 102.0, 100.0, 101.5,  510),   #  1
    (101.5, 103.5, 101.0, 103.0,  520),   #  2
    (103.0, 104.8, 102.5, 104.5,  530),   #  3  ← Swing High Kandidat
    (104.5, 104.6, 102.0, 102.5,  540),   #  4
    (102.5, 103.0, 100.5, 101.0,  510),   #  5
    (101.0, 101.5,  99.0, 99.5,   500),   #  6  ← Swing Low Kandidat
    ( 99.5, 100.5,  99.2, 100.0,  490),   #  7
    (100.0, 102.0,  99.8, 101.5,  510),   #  8
    (101.5, 103.5, 101.0, 103.0,  525),   #  9
    (103.0, 105.5, 102.5, 105.0,  540),   # 10
    (105.0, 106.8, 104.0, 106.5,  555),   # 11  ← Swing High Kandidat
    (106.5, 107.0, 104.5, 105.0,  530),   # 12
    (105.0, 105.5, 103.0, 103.5,  510),   # 13
    (103.5, 104.0, 101.5, 102.0,  495),   # 14  ← Swing Low Kandidat
    (102.0, 103.0, 101.8, 102.5,  500),   # 15
    (102.5, 104.5, 102.0, 104.0,  515),   # 16
    (104.0, 106.0, 103.5, 105.5,  530),   # 17
    (105.5, 108.0, 105.0, 107.5,  550),   # 18
    (107.5, 109.2, 107.0, 109.0,  565),   # 19  ← Swing High Kandidat
    (109.0, 109.5, 106.5, 107.0,  535),   # 20
    (107.0, 107.5, 104.5, 105.0,  510),   # 21
    (105.0, 105.5, 103.0, 103.5,  490),   # 22  ← Swing Low Kandidat
    (103.5, 105.0, 103.2, 104.5,  505),   # 23
    (104.5, 106.5, 104.0, 106.0,  520),   # 24
]


@pytest.mark.parametrize("left,right", [(2, 2), (3, 3)])
def test_print_swing_levels_zigzag(left, right):
    """Zickzack-Daten mit klaren Pivots — zum manuellen Verifizieren der Preise."""
    df = pl.DataFrame({
        "o": [r[0] for r in ZIGZAG],
        "h": [r[1] for r in ZIGZAG],
        "l": [r[2] for r in ZIGZAG],
        "c": [r[3] for r in ZIGZAG],
        "v": [r[4] for r in ZIGZAG],
    })
    lf = df.lazy()
    result = _swing_levels(
        lf, high_col="h", low_col="l", left=left, right=right,
        out_high="swing_h", out_low="swing_l",
    ).collect()

    prev_sh = result["swing_h"].shift(1)
    prev_sl = result["swing_l"].shift(1)
    new_sh = result["swing_h"] != prev_sh
    new_sl = result["swing_l"] != prev_sl

    print(f"\n{'─'*72}")
    print(f"ZIGZAG  left={left}  right={right}")
    print(f"{'─'*72}")
    print(f"{'Bar':>4}  {'High':>7}  {'Low':>7}  {'last_SH':>8}  {'last_SL':>8}  {'':10}")
    print(f"{'─'*72}")
    for i, row in enumerate(result.iter_rows(named=True)):
        tag = ""
        if new_sh[i] and i > 0:
            tag += f"▲ SH={row['swing_h']:.2f}"
        if new_sl[i] and i > 0:
            tag += f"  ▼ SL={row['swing_l']:.2f}" if tag else f"▼ SL={row['swing_l']:.2f}"
        sh = f"{row['swing_h']:.2f}" if row["swing_h"] is not None else "   —  "
        sl = f"{row['swing_l']:.2f}" if row["swing_l"] is not None else "   —  "
        print(f"{i:>4}  {row['h']:>7.2f}  {row['l']:>7.2f}  {sh:>8}  {sl:>8}  {tag}")

    print()
    pivots = _raw_pivots(result, left=left, right=right)
    print(f"Rohpivots (bar wo High/Low Pivot liegt, BEVOR Kausalitäts-Shift):")
    for bar, kind, price in pivots:
        print(f"  Bar {bar:>3}  {kind}  {price:.2f}  → kausal sichtbar ab Bar {bar + right}")
