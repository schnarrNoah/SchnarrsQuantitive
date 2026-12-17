"""
CVDProcessor — Kumuliertes Volumen-Delta mit Tages-Reset
=========================================================

Berechnet das Cumulative Volume Delta (CVD) — die laufende Summe der
Differenz zwischen aggressivem Kauf- und Verkaufsvolumen pro Kerze.

    CVD = Σ(buy_vol − sell_vol)   reset täglich um Mitternacht

Steigendes CVD   → Netto-Kaufdruck dominiert
Fallendes CVD    → Netto-Verkaufsdruck dominiert

Verwendung in prepare_features():
    from src.indicators.cvd import cvd_daily

    def prepare_features(self, lf):
        return cvd_daily(lf)

Voraussetzung:
    Tick-Daten via TickReader — buy_vol und sell_vol müssen vorhanden sein.
    Graceful: kein Eingriff wenn delta-Spalte fehlt.

Ausgabe-Spalten:
    cvd  — Kumuliertes Delta, täglich zurückgesetzt (Float32)
"""
from __future__ import annotations


import polars as pl


def cvd_daily(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Fügt die cvd-Spalte (kumuliertes Delta, Daily-Reset) hinzu.

    Graceful: gibt lf unverändert zurück wenn delta fehlt
    (z.B. bei OHLCV-only Daten ohne Tick-Quelle).

    Column-Guard: bereits vorhandene cvd-Spalte wird nicht überschrieben.
    """
    schema = lf.collect_schema().names()

    if "delta" not in schema:
        return lf

    if "cvd" in schema:
        return lf

    return lf.with_columns(
        pl.col("delta")
          .fill_null(0.0)
          .cum_sum()
          .over(pl.col("t").dt.date())
          .cast(pl.Float32)
          .alias("cvd")
    )
