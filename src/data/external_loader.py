"""
external_loader.py — Join externer Marktdaten in die L1-Pipeline

Jointed verfügbare externe Parquets (funding_rate, hashrate, difficulty)
per join_asof(strategy="backward") in das 1-Minuten-OHLCV-LazyFrame.

Look-ahead-sicher: jede 1m-Kerze bekommt den letzten bekannten Wert
(8-stündlich für Funding, täglich für Hashrate/Difficulty).

Graceful Degradation: fehlt eine Datei oder das external/-Verzeichnis,
wird der betreffende Schritt einfach übersprungen.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl


_EXTERNAL_COLUMNS = [
    ("funding_rate", "funding_rate.parquet"),
    ("hashrate",     "hashrate.parquet"),
    ("difficulty",   "difficulty.parquet"),
]


def join_external_data(lf: pl.LazyFrame, asset_dir: Path) -> pl.LazyFrame:
    """
    Joined externe Marktdaten-Parquets in das LazyFrame.

    Für jede verfügbare Datei in asset_dir/external/ wird ein
    join_asof(strategy="backward") auf die t-Spalte durchgeführt.
    Columns die bereits im LazyFrame existieren werden übersprungen.
    """
    ext_dir = asset_dir / "external"
    if not ext_dir.exists():
        return lf

    existing_cols = set(lf.collect_schema().names())
    files_to_join = [
        (col, fname)
        for col, fname in _EXTERNAL_COLUMNS
        if col not in existing_cols and (ext_dir / fname).exists()
    ]

    if not files_to_join:
        return lf

    # join_asof erfordert sortierte t-Spalte auf beiden Seiten
    lf = lf.sort("t")

    for col_name, filename in files_to_join:
        ext_lf = (
            pl.scan_parquet(ext_dir / filename)
            .select(["t", col_name])
            .sort("t")
        )
        lf = lf.join_asof(ext_lf, on="t", strategy="backward")

    return lf
