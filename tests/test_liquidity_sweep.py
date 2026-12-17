"""
Liquidity Sweep — Konsolentest

Testet beide Varianten der Liquidity-Sweep-Erkennung:
  1. Indikatoren-Variante (rolling_high/rolling_low): feuert auf einfachem Rolling-Maximum-Bruch
  2. Signals-Variante (last_swing_high/last_swing_low): feuert gegen bestätigten Pivot-Level

Key-Unterschied:
  - liquidity_sweep_high/low (indicators): rolling_max der letzten N Bars — kein bestätigter Pivot
  - swept_high/low (signals): last_swing_high/low aus SwingDetector — beidseitig bestätigter Pivot

Aufruf: pytest tests/test_liquidity_sweep.py -s
"""

import polars as pl
import pytest

from src.indicators.structure import rolling_high, rolling_low
from src.indicators.swing import _swing_levels


# ─── Synthetische OHLC-Daten mit klaren Sweep-Setups ─────────────────────────
#
# Design-Intention:
#   - Bar 0–4: Aufbau — Preise steigen moderat auf ~105
#   - Bar 5:   Sweep HIGH — Wick schießt über das vorige Hoch (105.5 > 105.0),
#              Close fällt zurück unter das Level → bearisher Sweep (swept_high)
#   - Bar 6–9: Rückgang auf ~100
#   - Bar 10:  Sweep LOW — Wick bricht unter das vorige Tief (99.0 < 99.5),
#              Close steigt zurück über das Level → bullisher Sweep (swept_low)
#   - Bar 11–14: Erholung

OHLC = [
    # o       h       l       c       v      ← Bar  Kommentar
    (100.0, 101.0,  99.5, 100.5,  500),   #   0
    (100.5, 102.0, 100.0, 101.5,  510),   #   1
    (101.5, 103.0, 101.0, 102.5,  520),   #   2
    (102.5, 104.0, 102.0, 103.5,  530),   #   3
    (103.5, 105.0, 103.0, 104.5,  540),   #   4  ← Swing High Kandidat (h=105.0)
    (104.5, 105.5, 102.0, 102.5,  520),   #   5  ← SWEEP HIGH: h=105.5 > 105.0, c=102.5 < 105.0
    (102.5, 103.0, 101.5, 102.0,  490),   #   6
    (102.0, 102.5, 100.5, 101.0,  480),   #   7
    (101.0, 101.5, 100.0, 100.5,  470),   #   8
    (100.5, 101.0,  99.5, 100.0,  460),   #   9  ← Swing Low Kandidat (l=99.5)
    (100.0, 101.5,  99.0, 101.0,  490),   #  10  ← SWEEP LOW: l=99.0 < 99.5, c=101.0 > 99.5
    (101.0, 102.5, 100.5, 102.0,  510),   #  11
    (102.0, 103.5, 101.5, 103.0,  525),   #  12
    (103.0, 104.5, 102.5, 104.0,  540),   #  13
    (104.0, 105.5, 103.5, 105.0,  560),   #  14
]

LOOKBACK = 5


def _make_df() -> pl.DataFrame:
    return pl.DataFrame({
        "o": [r[0] for r in OHLC],
        "h": [r[1] for r in OHLC],
        "l": [r[2] for r in OHLC],
        "c": [r[3] for r in OHLC],
        "v": [r[4] for r in OHLC],
    })


# ─── Test 1: Rolling-basierte Sweep-Erkennung (Indikatoren) ──────────────────

def test_rolling_sweep():
    """
    Prüft liquidity_sweep_high/low auf Basis von rolling_high/rolling_low.

    Erwartet:
      - Bar 5: sweep_high=True  (h=105.5 > rolling_high(5)=105.0, c=102.5 < 105.0)
      - Bar 10: sweep_low=True  (l=99.0 < rolling_low(5)=99.5, c=101.0 > 99.5)
    """
    df = _make_df()

    result = df.with_columns([
        rolling_high(LOOKBACK).alias("rh"),
        rolling_low(LOOKBACK).alias("rl"),
    ]).with_columns([
        ((pl.col("h") > pl.col("rh")) & (pl.col("c") < pl.col("rh"))).alias("sweep_h"),
        ((pl.col("l") < pl.col("rl")) & (pl.col("c") > pl.col("rl"))).alias("sweep_l"),
    ])

    rows = result.to_dicts()

    print(f"\n{'─'*80}")
    print(f"ROLLING SWEEP — lookback={LOOKBACK}")
    print(f"{'─'*80}")
    print(f"{'Bar':>4}  {'High':>7}  {'Low':>7}  {'Close':>7}  {'Roll_SH':>8}  {'Roll_SL':>8}  {'SweepH?':>8}  {'SweepL?':>8}")
    print(f"{'─'*80}")

    for i, row in enumerate(rows):
        rh  = f"{row['rh']:.2f}"  if row["rh"]  is not None else "     —"
        rl  = f"{row['rl']:.2f}"  if row["rl"]  is not None else "     —"
        sh  = "  YES" if row["sweep_h"] else "   no"
        sl  = "  YES" if row["sweep_l"] else "   no"
        tag = ""
        if row["sweep_h"]:
            tag += " ← SWEEP HIGH"
        if row["sweep_l"]:
            tag += " ← SWEEP LOW"
        print(f"{i:>4}  {row['h']:>7.2f}  {row['l']:>7.2f}  {row['c']:>7.2f}  {rh:>8}  {rl:>8}  {sh:>8}  {sl:>8}  {tag}")

    sweep_h_bars = [i for i, r in enumerate(rows) if r["sweep_h"]]
    sweep_l_bars = [i for i, r in enumerate(rows) if r["sweep_l"]]
    print(f"\nSweep High gefeuert an Bar: {sweep_h_bars}")
    print(f"Sweep Low  gefeuert an Bar: {sweep_l_bars}")

    assert 5 in sweep_h_bars, f"Sweep High erwartet an Bar 5, erhalten: {sweep_h_bars}"
    assert 10 in sweep_l_bars, f"Sweep Low erwartet an Bar 10, erhalten: {sweep_l_bars}"

    # Kerzen ohne klares Sweep-Setup dürfen nicht feuern
    false_sh = [i for i in sweep_h_bars if i != 5]
    false_sl = [i for i in sweep_l_bars if i != 10]
    assert not false_sh, f"Unerwartete Sweep Highs an Bars: {false_sh}"
    assert not false_sl, f"Unerwartete Sweep Lows an Bars: {false_sl}"


# ─── Test 2: Bestätigter Pivot — Sweep gegen last_swing_high/low ─────────────

@pytest.mark.parametrize("left,right", [(2, 2)])
def test_pivot_sweep(left, right):
    """
    Prüft Sweep gegen bestätigte Swing-Levels aus _swing_levels().

    Key-Unterschied zu test_rolling_sweep:
      - last_swing_high/low stammt aus SwingDetector (beidseitig bestätigter Pivot)
      - Erkennung hat einen Bestätigungs-Lag von `right` Bars
      - Sweep feuert erst wenn der Pivot bestätigt ist UND eine neue Bar dagegen swept

    Erwartetes Verhalten (left=2, right=2):
      - Pivot an Bar 4 (h=105.0) wird bestätigt an Bar 4+right=6
      - Sweep gegen diesen Level kann erst ab Bar 6 auftreten
      - In diesen Daten: kein Sweep, weil Bar 5 (die Sweep-Bar) vor der Bestätigung liegt
      - → Zeigt den fundamentalen Unterschied zur Rolling-Variante
    """
    df = _make_df()
    lf = df.lazy()

    result = _swing_levels(
        lf,
        high_col="h",
        low_col="l",
        left=left,
        right=right,
        out_high="last_sh",
        out_low="last_sl",
    ).with_columns([
        ((pl.col("h") > pl.col("last_sh")) & (pl.col("c") < pl.col("last_sh"))).alias("swept_h"),
        ((pl.col("l") < pl.col("last_sl")) & (pl.col("c") > pl.col("last_sl"))).alias("swept_l"),
    ]).collect()

    rows = result.to_dicts()

    print(f"\n{'─'*90}")
    print(f"PIVOT SWEEP — left={left}  right={right}  (Bestätigungslag: {right} Bars)")
    print(f"Key-Unterschied: swept_high/low feuert erst nach Pivot-Bestätigung")
    print(f"{'─'*90}")
    print(f"{'Bar':>4}  {'High':>7}  {'Low':>7}  {'Close':>7}  {'last_SH':>8}  {'last_SL':>8}  {'SweptH?':>8}  {'SweptL?':>8}")
    print(f"{'─'*90}")

    for i, row in enumerate(rows):
        sh  = f"{row['last_sh']:.2f}" if row["last_sh"] is not None else "      —"
        sl  = f"{row['last_sl']:.2f}" if row["last_sl"] is not None else "      —"
        swh = "  YES" if row["swept_h"] else "   no"
        swl = "  YES" if row["swept_l"] else "   no"
        tag = ""
        if row["swept_h"]:
            tag += " ← SWEPT HIGH"
        if row["swept_l"]:
            tag += " ← SWEPT LOW"
        print(f"{i:>4}  {row['h']:>7.2f}  {row['l']:>7.2f}  {row['c']:>7.2f}  {sh:>8}  {sl:>8}  {swh:>8}  {swl:>8}  {tag}")

    swept_h_bars = [i for i, r in enumerate(rows) if r["swept_h"]]
    swept_l_bars = [i for i, r in enumerate(rows) if r["swept_l"]]
    print(f"\nSwept High gefeuert an Bar: {swept_h_bars}")
    print(f"Swept Low  gefeuert an Bar: {swept_l_bars}")
    print(f"\nDifferenz zu Rolling: Bar 5 liegt VOR Pivot-Bestätigung (Bar {4+right})")
    print(f"→ Rolling feuert an Bar 5, Pivot-Sweep nicht (Kausalitäts-Garantie)")

    # Kausalitäts-Guarantee: kein Sweep darf VOR Pivot-Bestätigung feuern
    # Pivot an Bar 4 bestätigt an Bar 4+right → kein Swept vor diesem Bar
    for i in swept_h_bars:
        assert i >= 4 + right, (
            f"swept_h an Bar {i} feuert vor Pivot-Bestätigung "
            f"(erwartet: frühestens Bar {4 + right})"
        )

    # Sweep gegen last_sh darf nicht feuern wenn last_sh noch None ist
    for i, row in enumerate(rows):
        if row["last_sh"] is None:
            assert not row["swept_h"], f"swept_h=True obwohl last_sh=None an Bar {i}"
        if row["last_sl"] is None:
            assert not row["swept_l"], f"swept_l=True obwohl last_sl=None an Bar {i}"


# ─── Test 3: Vergleichs-Tabelle — Rolling vs Pivot ───────────────────────────

def test_rolling_vs_pivot_comparison():
    """
    Druckt eine direkte Gegenüberstellung beider Methoden.

    Demonstriert den Key-Unterschied:
      - Rolling: feuert sofort wenn Wick über/unter Rolling-Max/Min bricht
      - Pivot:   feuert erst gegen bestätigte Swing-Levels (mit Lag)
    """
    left = right = 2
    df = _make_df()

    # Rolling-Methode
    rolling_result = df.with_columns([
        rolling_high(LOOKBACK).alias("rh"),
        rolling_low(LOOKBACK).alias("rl"),
    ]).with_columns([
        ((pl.col("h") > pl.col("rh")) & (pl.col("c") < pl.col("rh"))).alias("roll_sweep_h"),
        ((pl.col("l") < pl.col("rl")) & (pl.col("c") > pl.col("rl"))).alias("roll_sweep_l"),
    ])

    # Pivot-Methode
    pivot_result = _swing_levels(
        df.lazy(),
        high_col="h",
        low_col="l",
        left=left,
        right=right,
        out_high="last_sh",
        out_low="last_sl",
    ).with_columns([
        ((pl.col("h") > pl.col("last_sh")) & (pl.col("c") < pl.col("last_sh"))).alias("piv_sweep_h"),
        ((pl.col("l") < pl.col("last_sl")) & (pl.col("c") > pl.col("last_sl"))).alias("piv_sweep_l"),
    ]).collect()

    roll_rows  = rolling_result.to_dicts()
    pivot_rows = pivot_result.to_dicts()

    print(f"\n{'─'*92}")
    print(f"VERGLEICH: Rolling (lookback={LOOKBACK}) vs. Pivot (left={left}, right={right})")
    print(f"{'─'*92}")
    print(f"{'Bar':>4}  {'H':>7}  {'L':>7}  {'C':>7}  {'RollSH':>7}  {'RollSwH':>8}  {'RollSwL':>8}  {'PivSH':>7}  {'PivSwH':>8}  {'PivSwL':>8}")
    print(f"{'─'*92}")

    for i, (rr, pr) in enumerate(zip(roll_rows, pivot_rows)):
        rsh = f"{rr['rh']:.1f}" if rr["rh"] is not None else "    —"
        psh = f"{pr['last_sh']:.1f}" if pr["last_sh"] is not None else "    —"
        rsw_h = "YES" if rr["roll_sweep_h"] else " no"
        rsw_l = "YES" if rr["roll_sweep_l"] else " no"
        psw_h = "YES" if pr["piv_sweep_h"] else " no"
        psw_l = "YES" if pr["piv_sweep_l"] else " no"
        tag = ""
        if rr["roll_sweep_h"] and not pr["piv_sweep_h"]:
            tag = " ← Rolling fires, Pivot doesn't (lag)"
        elif rr["roll_sweep_h"] and pr["piv_sweep_h"]:
            tag = " ← both fire"
        elif pr["piv_sweep_h"] and not rr["roll_sweep_h"]:
            tag = " ← only Pivot fires"
        print(
            f"{i:>4}  {rr['h']:>7.2f}  {rr['l']:>7.2f}  {rr['c']:>7.2f}"
            f"  {rsh:>7}  {rsw_h:>8}  {rsw_l:>8}"
            f"  {psh:>7}  {psw_h:>8}  {psw_l:>8}  {tag}"
        )

    # Zusammenfassung
    roll_sh = [i for i, r in enumerate(roll_rows) if r["roll_sweep_h"]]
    roll_sl = [i for i, r in enumerate(roll_rows) if r["roll_sweep_l"]]
    piv_sh  = [i for i, r in enumerate(pivot_rows) if r["piv_sweep_h"]]
    piv_sl  = [i for i, r in enumerate(pivot_rows) if r["piv_sweep_l"]]

    print(f"\nRolling sweep_h: Bars {roll_sh}")
    print(f"Pivot  swept_h: Bars {piv_sh}")
    print(f"Rolling sweep_l: Bars {roll_sl}")
    print(f"Pivot  swept_l: Bars {piv_sl}")
    print(f"\nKonklusion: Rolling feuert aggressiver (kein Pivot nötig, kein Lag).")
    print(f"Pivot-Methode ist konservativer — nur gegen bestätigte Struktur-Levels.")
