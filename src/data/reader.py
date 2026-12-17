"""
TickReader — Lädt Tick- oder OHLCV-Parquets, gibt immer OHLCV zurück
======================================================================
Drop-in-Replacement für ParquetReader.

Unterstützte Pfade:
  - Verzeichnis  → data/BTCUSD/        (monatliche Parquets via *.parquet-Glob)
  - Einzeldatei  → data/btc_1m.parquet (legacy)

Schema-Erkennung (automatisch):
  - Tick-Parquet  (Spalten: price, qty, is_buyer_maker)
    → on-the-fly Aggregation zu OHLCV + buy_vol + sell_vol, mit Fortschrittsanzeige
  - OHLCV-Parquet (Spalten: o, h, l, c)
    → direktes Laden, Float32-Cast

Verwendung:
    reader = TickReader("data/BTCUSD")
    df = reader.load_range("2025-01-01", "2025-12-31")       # 1m (default)
    df = reader.load_range("2025-01-01", "2025-12-31", "5m") # 5m Kerzen aus Ticks
"""

from __future__ import annotations

import re
import polars as pl
import datetime as dt
import calendar
from pathlib import Path

_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})\.parquet$")


class TickReader:
    def __init__(self, parquet_path: str | Path):
        path = Path(parquet_path)

        if path.is_dir():
            files = sorted(path.glob("*.parquet"))
            if not files:
                raise FileNotFoundError(f"Keine .parquet-Dateien in {path}")
            self._dir  = path
            self._glob = str(path / "*.parquet")
            self._single = None
        elif path.exists():
            self._dir  = None
            self._glob = None
            self._single = path
        else:
            raise FileNotFoundError(f"Pfad nicht gefunden: {path}")

        probe = pl.scan_parquet(self._glob or self._single)
        self._is_tick = "price" in probe.collect_schema().names() and "o" not in probe.collect_schema().names()

    def load_range(self, start: str, end: str, interval: str = "1m") -> pl.DataFrame:
        """
        Lädt einen Zeitbereich als OHLCV-DataFrame.

        Bei Tick-Daten: Aggregation zum angegebenen Interval (default 1m).
        Bei OHLCV-Daten: direktes Laden (interval wird ignoriert).

        Rückgabe: t, o, h, l, c, v, [buy_vol, sell_vol], t_int
        """
        start_dt = dt.datetime.fromisoformat(str(start)).replace(tzinfo=None)
        end_dt   = dt.datetime.fromisoformat(str(end)).replace(tzinfo=None)

        if self._is_tick:
            if self._dir:
                return self._load_ticks_dir(self._dir, start_dt, end_dt, interval)
            else:
                return self._load_ticks_single(self._single, start_dt, end_dt, interval)
        else:
            return self._load_ohlcv(self._glob or self._single, start_dt, end_dt)

    def load_month(self, year: int, month: int, interval: str = "1m") -> pl.DataFrame:
        """
        Lädt und aggregiert einen einzelnen Kalendermonat.

        Wird vom FeatureStore pro Monat aufgerufen — ermöglicht inkrementelles Caching.
        Gibt einen leeren DataFrame zurück wenn keine Source-Datei für diesen Monat
        existiert (z.B. Lücke in den Daten).

        Parameters
        ----------
        year     : Kalenderjahr  (z.B. 2024)
        month    : Kalendermonat (1–12)
        interval : Kerzen-Interval für Tick-Aggregation (default "1m")
        """
        if not self._dir:
            raise ValueError("load_month() erfordert einen Verzeichnis-basierten TickReader.")

        src = self._dir / f"{year:04d}-{month:02d}.parquet"
        if not src.exists():
            return pl.DataFrame()

        last_day = calendar.monthrange(year, month)[1]
        start_dt = dt.datetime(year, month, 1)
        end_dt   = dt.datetime(year, month, last_day, 23, 59, 59)

        if self._is_tick:
            return self._load_ticks_single(src, start_dt, end_dt, interval)
        else:
            return self._load_ohlcv(src, start_dt, end_dt)

    def get_metadata(self) -> dict:
        """Schema, Zeitraum und Zeilenanzahl — ohne vollständiges Laden."""
        src = self._glob or self._single
        q = pl.scan_parquet(src)
        stats = q.select([
            pl.col("t").min().alias("start"),
            pl.col("t").max().alias("end"),
            pl.len().alias("rows"),
        ]).collect().to_dicts()[0]
        return {
            "schema": q.collect_schema(),
            "is_tick": self._is_tick,
            "source": str(src),
            **stats,
        }

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _load_ticks_dir(directory: Path, start_dt: dt.datetime, end_dt: dt.datetime, interval: str) -> pl.DataFrame:
        """Lädt monatliche Tick-Parquets mit Fortschrittsanzeige, aggregiert zu OHLCV."""

        # Nur Dateien im relevanten Zeitraum laden
        relevant = []
        for f in sorted(directory.glob("*.parquet")):
            m = _MONTH_RE.match(f.name)
            if not m:
                continue
            year, month = int(m.group(1)), int(m.group(2))
            last_day = calendar.monthrange(year, month)[1]
            month_start = dt.datetime(year, month, 1)
            month_end   = dt.datetime(year, month, last_day, 23, 59, 59)
            if month_end >= start_dt and month_start <= end_dt:
                relevant.append(f)

        if not relevant:
            return pl.DataFrame()

        # Aggregations-Expressions (wiederverwendet pro Datei)
        agg_exprs = [
            pl.col("price").first().alias("o"),
            pl.col("price").max().alias("h"),
            pl.col("price").min().alias("l"),
            pl.col("price").last().alias("c"),
            pl.col("qty").sum().alias("v"),
            pl.col("qty").filter(~pl.col("is_buyer_maker")).sum().alias("buy_vol"),
            pl.col("qty").filter(pl.col("is_buyer_maker")).sum().alias("sell_vol"),
        ]

        chunks = []
        total = len(relevant)
        bar_width = 28

        for i, f in enumerate(relevant, 1):
            filled = int(bar_width * i / total)
            bar = "█" * filled + "░" * (bar_width - filled)
            print(f"  [{bar}] {i:>2}/{total}  {f.name}", end="\r", flush=True)

            chunk = (
                pl.scan_parquet(f)
                .filter(pl.col("t").is_between(start_dt, end_dt))
                .sort("t")
                .group_by_dynamic("t", every=interval, label="left")
                .agg(agg_exprs)
                .collect()
            )
            if chunk.height > 0:
                chunks.append(chunk)

        print(" " * 70, end="\r", flush=True)  # Zeile löschen

        if not chunks:
            return pl.DataFrame()

        return (
            pl.concat(chunks)
            .with_columns([
                pl.col("o").cast(pl.Float32),
                pl.col("h").cast(pl.Float32),
                pl.col("l").cast(pl.Float32),
                pl.col("c").cast(pl.Float32),
                pl.col("v").cast(pl.Float32),
                pl.col("buy_vol").cast(pl.Float32),
                pl.col("sell_vol").cast(pl.Float32),
                (pl.col("buy_vol") - pl.col("sell_vol")).cast(pl.Float32).alias("delta"),
                (
                    pl.col("t").dt.hour().cast(pl.Int32) * 3600 +
                    pl.col("t").dt.minute().cast(pl.Int32) * 60 +
                    pl.col("t").dt.second().cast(pl.Int32)
                ).alias("t_int"),
            ])
            .drop_nulls(subset=["o", "h", "l", "c"])
        )

    @staticmethod
    def _load_ticks_single(src, start_dt, end_dt, interval) -> pl.DataFrame:
        """Lädt eine einzelne Tick-Datei ohne Fortschrittsanzeige."""
        return (
            pl.scan_parquet(src)
            .filter(pl.col("t").is_between(start_dt, end_dt))
            .sort("t")
            .group_by_dynamic("t", every=interval, label="left")
            .agg([
                pl.col("price").first().alias("o"),
                pl.col("price").max().alias("h"),
                pl.col("price").min().alias("l"),
                pl.col("price").last().alias("c"),
                pl.col("qty").sum().alias("v"),
                pl.col("qty").filter(~pl.col("is_buyer_maker")).sum().alias("buy_vol"),
                pl.col("qty").filter(pl.col("is_buyer_maker")).sum().alias("sell_vol"),
            ])
            .sort("t")
            .with_columns([
                pl.col("o").cast(pl.Float32),
                pl.col("h").cast(pl.Float32),
                pl.col("l").cast(pl.Float32),
                pl.col("c").cast(pl.Float32),
                pl.col("v").cast(pl.Float32),
                pl.col("buy_vol").cast(pl.Float32),
                pl.col("sell_vol").cast(pl.Float32),
                (pl.col("buy_vol") - pl.col("sell_vol")).cast(pl.Float32).alias("delta"),
                (
                    pl.col("t").dt.hour().cast(pl.Int32) * 3600 +
                    pl.col("t").dt.minute().cast(pl.Int32) * 60 +
                    pl.col("t").dt.second().cast(pl.Int32)
                ).alias("t_int"),
            ])
            .drop_nulls(subset=["o", "h", "l", "c"])
            .collect()
        )

    @staticmethod
    def _load_ohlcv(src, start_dt, end_dt) -> pl.DataFrame:
        q = pl.scan_parquet(src)
        float_cols = [
            c for c in ["o", "h", "l", "c", "v", "buy_vol", "sell_vol"]
            if c in q.collect_schema().names()
        ]
        return (
            q.filter(pl.col("t").is_between(start_dt, end_dt))
            .with_columns([
                *[pl.col(c).cast(pl.Float32) for c in float_cols],
                (
                    pl.col("t").dt.hour().cast(pl.Int32) * 3600 +
                    pl.col("t").dt.minute().cast(pl.Int32) * 60 +
                    pl.col("t").dt.second().cast(pl.Int32)
                ).alias("t_int"),
            ])
            .drop_nulls(subset=["o", "h", "l", "c"])
            .sort("t")
            .collect()
        )
