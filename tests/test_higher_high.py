"""
Higher High / Lower Low — Console-Test

Verifiziert dass higher_high / lower_low korrekt auf bestätigten Swing-Pivots feuern.
Verwendet _swing_levels() direkt — kein Asset-Objekt, kein Engine-Start.

Aufruf: pytest tests/test_higher_high.py -s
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


# Klares Zickzack: aufwärts → abwärts → höher aufwärts → höher abwärts
#
# Pivot-Kandidaten (left=2, right=2):
#   SH bei Bar  3 (h=105.0): max(h[1..2])=103.8 < 105.0, max(h[4..5])=104.6 < 105.0 ✓
#   SL bei Bar  6 (l= 98.0): min(l[4..5])= 99.5 > 98.0, min(l[7..8])= 98.2 > 98.0 ✓
#   SH bei Bar 11 (h=109.0): max(h[9..10])=105.5 < 109.0, max(h[12..13])=107.0 < 109.0 ✓ → HH
#   SL bei Bar 14 (l= 96.5): min(l[12..13])=103.0 > 96.5, min(l[15..16])= 97.0 > 96.5 ✓ → LL
#   SH bei Bar 19 (h=113.0): max(h[17..18])=107.5 < 113.0, max(h[20..21])=109.0 < 113.0 ✓ → HH
#   SL bei Bar 22 (l= 93.5): min(l[20..21])=103.0 > 93.5, min(l[23..24])= 94.0 > 93.5 ✓ → LL
#
# Kausal sichtbar (right=2): SH3→Bar5, SL6→Bar8, SH11→Bar13, SL14→Bar16, SH19→Bar21, SL22→Bar24
ZIGZAG = [
    # o       h       l       c      v       ← Bar
    (100.0, 101.0,  99.5, 100.5,  500),   #  0  aufwärts
    (100.5, 102.5, 100.0, 102.0,  510),   #  1
    (102.0, 103.8, 101.5, 103.5,  520),   #  2
    (103.5, 105.0, 102.8, 104.5,  530),   #  3  ← SH Kandidat h=105.0
    (104.5, 104.6, 101.5, 102.0,  540),   #  4
    (102.0, 102.5,  99.5, 100.0,  510),   #  5  ← Bestätigung SH Bar 3  (right=2 → last confirmed bar)
    (100.0, 100.8,  98.0,  98.5,  500),   #  6  ← SL Kandidat l=98.0
    ( 98.5,  99.5,  98.2,  99.0,  490),   #  7
    ( 99.0, 101.0,  98.8, 100.5,  510),   #  8  ← Bestätigung SL Bar 6
    (100.5, 102.5, 100.0, 102.0,  520),   #  9
    (102.0, 105.5, 101.5, 105.0,  540),   # 10
    (105.0, 109.0, 104.0, 108.0,  560),   # 11  ← SH Kandidat h=109.0 → HH vs 105.0
    (108.0, 107.0, 104.5, 105.5,  535),   # 12
    (105.5, 106.5, 103.0, 103.5,  510),   # 13  ← Bestätigung SH Bar 11
    (103.5, 104.2,  96.5,  97.0,  495),   # 14  ← SL Kandidat l=96.5 → LL vs 98.0
    ( 97.0,  98.5,  97.0,  98.0,  500),   # 15
    ( 98.0, 100.0,  97.5,  99.5,  515),   # 16  ← Bestätigung SL Bar 14
    ( 99.5, 102.5,  99.0, 102.0,  530),   # 17
    (102.0, 107.5, 101.5, 107.0,  550),   # 18
    (107.0, 113.0, 106.5, 112.0,  570),   # 19  ← SH Kandidat h=113.0 → HH vs 109.0
    (112.0, 109.0, 103.5, 108.0,  540),   # 20
    (108.0, 108.5, 103.0, 105.0,  510),   # 21  ← Bestätigung SH Bar 19
    (105.0, 105.8,  93.5,  94.5,  490),   # 22  ← SL Kandidat l=93.5 → LL vs 96.5
    ( 94.5,  96.0,  94.0,  95.5,  505),   # 23
    ( 95.5,  98.0,  95.0,  97.5,  520),   # 24  ← Bestätigung SL Bar 22
]


@pytest.mark.parametrize("left,right", [(2, 2), (3, 3)])
def test_higher_high_lower_low(left, right):
    """
    Tabellen-Ausgabe: bar | high | low | last_SH | last_SL | HH? | LL?

    Assertions:
    - HH feuert genau dort wo last_swing_high gegenüber Vorbar ansteigt
    - LL feuert genau dort wo last_swing_low gegenüber Vorbar sinkt
    """
    df = pl.DataFrame({
        "o": [r[0] for r in ZIGZAG],
        "h": [r[1] for r in ZIGZAG],
        "l": [r[2] for r in ZIGZAG],
        "c": [r[3] for r in ZIGZAG],
        "v": [r[4] for r in ZIGZAG],
    })

    result = _swing_levels(
        df.lazy(),
        high_col="h",
        low_col="l",
        left=left,
        right=right,
        out_high="last_swing_high",
        out_low="last_swing_low",
    ).collect()

    # HH / LL direkt auf Columns berechnen (wie asset_structure.py)
    last_sh = result["last_swing_high"]
    last_sl = result["last_swing_low"]
    prev_sh = last_sh.shift(1)
    prev_sl = last_sl.shift(1)

    hh = (last_sh > prev_sh).fill_null(False)
    ll = (last_sl < prev_sl).fill_null(False)

    # ── Tabelle ausgeben ──────────────────────────────────────────────────────
    print(f"\n{'─'*78}")
    print(f"HIGHER HIGH / LOWER LOW   left={left}  right={right}  (Bestätigung nach {right} Bars)")
    print(f"{'─'*78}")
    print(f"{'Bar':>4}  {'High':>7}  {'Low':>7}  {'last_SH':>9}  {'last_SL':>9}  {'HH?':>4}  {'LL?':>4}  Pivot")
    print(f"{'─'*78}")

    pivots = _raw_pivots(result, left=left, right=right)
    pivot_map: dict[int, list] = {}
    for bar, kind, price in pivots:
        pivot_map.setdefault(bar, []).append((kind, price))

    for i, row in enumerate(result.iter_rows(named=True)):
        sh_str = f"{row['last_swing_high']:.2f}" if row["last_swing_high"] is not None else "    —"
        sl_str = f"{row['last_swing_low']:.2f}"  if row["last_swing_low"]  is not None else "    —"
        hh_str = "HH" if hh[i] else "  "
        ll_str = "LL" if ll[i] else "  "

        raw_tag = " | ".join(f"{k} {p:.2f}" for k, p in pivot_map.get(i, []))
        conf_tag = ""
        if hh[i] and i > 0:
            conf_tag += f"✓HH={row['last_swing_high']:.2f}"
        if ll[i] and i > 0:
            conf_tag += ("  " if conf_tag else "") + f"✓LL={row['last_swing_low']:.2f}"
        tag = raw_tag or conf_tag

        print(f"{i:>4}  {row['h']:>7.2f}  {row['l']:>7.2f}  {sh_str:>9}  {sl_str:>9}  {hh_str:>4}  {ll_str:>4}  {tag}")

    hh_bars = [i for i in range(1, len(result)) if hh[i]]
    ll_bars = [i for i in range(1, len(result)) if ll[i]]
    print(f"\nHH bestätigt an Bar: {hh_bars}")
    print(f"LL bestätigt an Bar: {ll_bars}")

    print(f"\nRohpivots (bar, typ, preis):")
    for bar, kind, price in pivots:
        print(f"  Bar {bar:>3}  {kind}  {price:.2f}  → kausal sichtbar ab Bar {bar + right}")

    # ── Assertions ────────────────────────────────────────────────────────────

    # HH feuert genau dann (und nur dann) wenn last_swing_high gestiegen ist
    for i in range(1, len(result)):
        sh_now  = last_sh[i]
        sh_prev = prev_sh[i]
        if sh_now is not None and sh_prev is not None:
            expected_hh = sh_now > sh_prev
            assert bool(hh[i]) == expected_hh, (
                f"Bar {i}: HH={hh[i]} aber erwartet {expected_hh} "
                f"(last_SH: {sh_prev:.2f} → {sh_now:.2f})"
            )

    # LL feuert genau dann (und nur dann) wenn last_swing_low gefallen ist
    for i in range(1, len(result)):
        sl_now  = last_sl[i]
        sl_prev = prev_sl[i]
        if sl_now is not None and sl_prev is not None:
            expected_ll = sl_now < sl_prev
            assert bool(ll[i]) == expected_ll, (
                f"Bar {i}: LL={ll[i]} aber erwartet {expected_ll} "
                f"(last_SL: {sl_prev:.2f} → {sl_now:.2f})"
            )

    # Mindestens ein HH und ein LL müssen gefunden werden (Datensatz-Sanity)
    assert len(hh_bars) >= 1, f"Kein HH-Signal in Datensatz (left={left}, right={right})"
    assert len(ll_bars) >= 1, f"Kein LL-Signal in Datensatz (left={left}, right={right})"

    # Erstes HH muss nach dem ersten bestätigten SH liegen
    first_sh_pivot_bar = min(b for b, k, _ in pivots if k == "SH")
    assert hh_bars[0] > first_sh_pivot_bar + right - 1, (
        f"Erstes HH zu früh: Bar {hh_bars[0]} — erster SH-Pivot erst Bar {first_sh_pivot_bar}"
    )
