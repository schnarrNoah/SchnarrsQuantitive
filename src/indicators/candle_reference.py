"""
CandleReference — N-Candle Scanner mit Rückreferenz

Berechnet für jede Zeile die "Referenz-Candle" innerhalb der letzten N
abgeschlossenen Candles (kausal, kein Look-Ahead) und speichert deren
OHLCV+Timestamp als flache Spalten.

Konzept:
    Bei jeder Zeile i wird das Fenster [i-window .. i-1] gescannt.
    Die Candle mit dem höchsten H (bzw. tiefsten L für lowest_low_ref)
    wird als Referenz gespeichert — alle Felder (H, L, O, C, T, Idx).

    Diese Spalten sind danach wie normale Indikator-Spalten verwendbar:
        - ref_high_h  → Preislevel für breaks_above() oder stop_loss_at()
        - ref_high_l  → Low der Referenz-Candle als Stop-Level
        - ref_high_idx → wie viele Bars zurück die Candle liegt (1 = letzte Bar)

Verwendung in prepare_features():
    from src.indicators.candle_reference import highest_high_ref, lowest_low_ref

    lf = highest_high_ref(lf, window=3, prefix="ref_high")
    lf = lowest_low_ref(lf, window=3,  prefix="ref_low")

Verwendung in logic() — via Asset-Accessor (kein Polars auf L4):
    ref = asset.highest_high_ref(window=3)
    strat.enter_long_when(
        asset.breaks_above(ref.price())
        & ref.is_fresh(max_bars=2)
    )
    strat.stop_loss_at(long=ref.field("l"))
"""

from __future__ import annotations

import polars as pl


def highest_high_ref(
    lf: pl.LazyFrame,
    window: int,
    *,
    prefix: str = "ref_high",
) -> pl.LazyFrame:
    """
    Findet pro Zeile die Candle mit dem höchsten H in den letzten `window`
    abgeschlossenen Bars und speichert sie als Referenz-Spalten.

    Kausal: Fenster endet bei shift(1) — aktuelle Candle nie eingeschlossen.

    Erzeugte Spalten:
        {prefix}_h    — Höchstkurs der Referenz-Candle
        {prefix}_l    — Tiefstkurs der Referenz-Candle
        {prefix}_o    — Eröffnung der Referenz-Candle
        {prefix}_c    — Schluss der Referenz-Candle
        {prefix}_t    — Timestamp der Referenz-Candle (wenn Spalte "t" vorhanden)
        {prefix}_idx  — Wie viele Bars zurück (1 = letzte Bar, window = älteste)

    Args:
        lf:     LazyFrame mit mindestens h, l, o, c Spalten (sortiert nach t)
        window: Anzahl zurückzuschauender Bars (exkl. aktueller Candle)
        prefix: Prefix für Ausgabe-Spalten
    """
    guard = f"{prefix}_h"
    if guard in lf.collect_schema().names():
        return lf

    schema_names = set(lf.collect_schema().names())
    has_t = "t" in schema_names

    # Vollständiges Fenster: älteste benötigte Bar (shift(window)) muss existieren
    full_window = pl.col("h").shift(window).is_not_null()

    # Liste der H-Werte für das Fenster → argmax gibt Position des Maximums (0-basiert)
    h_list = pl.concat_list([pl.col("h").shift(i) for i in range(1, window + 1)])

    lf = lf.with_columns([
        h_list.alias("_cr_hl"),
        pl.when(full_window).then(h_list.list.arg_max()).alias("_cr_am"),
    ])

    # Für jedes Feld: Liste bauen → Element an argmax-Position holen
    field_exprs = []
    for col in ("h", "l", "o", "c"):
        lst = pl.concat_list([pl.col(col).shift(i) for i in range(1, window + 1)])
        field_exprs.append(
            pl.when(pl.col("_cr_am").is_not_null())
              .then(lst.list.get(pl.col("_cr_am")))
              .alias(f"{prefix}_{col}")
        )

    if has_t:
        t_lst = pl.concat_list([pl.col("t").shift(i) for i in range(1, window + 1)])
        field_exprs.append(
            pl.when(pl.col("_cr_am").is_not_null())
              .then(t_lst.list.get(pl.col("_cr_am")))
              .alias(f"{prefix}_t")
        )

    field_exprs.append(
        pl.when(pl.col("_cr_am").is_not_null())
          .then((pl.col("_cr_am") + 1).cast(pl.Int32))
          .alias(f"{prefix}_idx")
    )

    return lf.with_columns(field_exprs).drop(["_cr_hl", "_cr_am"])


def lowest_low_ref(
    lf: pl.LazyFrame,
    window: int,
    *,
    prefix: str = "ref_low",
) -> pl.LazyFrame:
    """
    Findet pro Zeile die Candle mit dem tiefsten L in den letzten `window`
    abgeschlossenen Bars und speichert sie als Referenz-Spalten.

    Kausal: Fenster endet bei shift(1) — aktuelle Candle nie eingeschlossen.

    Erzeugte Spalten: identisch zu highest_high_ref (mit anderem Prefix).
        {prefix}_h/_l/_o/_c/_t/_idx

    Typischer Einsatz:
        ref_low = asset.lowest_low_ref(window=5)
        strat.enter_short_when(asset.breaks_below(ref_low.price()))
        strat.stop_loss_at(short=ref_low.field("h"))
    """
    guard = f"{prefix}_l"
    if guard in lf.collect_schema().names():
        return lf

    schema_names = set(lf.collect_schema().names())
    has_t = "t" in schema_names

    full_window = pl.col("l").shift(window).is_not_null()

    # Tiefster L-Wert → arg_min
    l_list = pl.concat_list([pl.col("l").shift(i) for i in range(1, window + 1)])

    lf = lf.with_columns([
        l_list.alias("_cr_ll"),
        pl.when(full_window).then(l_list.list.arg_min()).alias("_cr_am"),
    ])

    field_exprs = []
    for col in ("h", "l", "o", "c"):
        lst = pl.concat_list([pl.col(col).shift(i) for i in range(1, window + 1)])
        field_exprs.append(
            pl.when(pl.col("_cr_am").is_not_null())
              .then(lst.list.get(pl.col("_cr_am")))
              .alias(f"{prefix}_{col}")
        )

    if has_t:
        t_lst = pl.concat_list([pl.col("t").shift(i) for i in range(1, window + 1)])
        field_exprs.append(
            pl.when(pl.col("_cr_am").is_not_null())
              .then(t_lst.list.get(pl.col("_cr_am")))
              .alias(f"{prefix}_t")
        )

    field_exprs.append(
        pl.when(pl.col("_cr_am").is_not_null())
          .then((pl.col("_cr_am") + 1).cast(pl.Int32))
          .alias(f"{prefix}_idx")
    )

    return lf.with_columns(field_exprs).drop(["_cr_ll", "_cr_am"])
