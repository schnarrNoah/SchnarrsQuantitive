"""
Binance aggTrades → Parquet (inkrementell)
==========================================

Haupt-Klasse: BinanceTickManager
---------------------------------
Verwaltet die Konvertierung von Binance aggTrades CSVs zu Tick-Parquets.
Pro Ticker ein Ordner, pro Monat eine Parquet-Datei → einfaches Anhängen
ohne RAM-Probleme, kein Überschreiben bestehender Daten.

    from src.data.ingest import BinanceTickManager

    mgr = BinanceTickManager()          # base_dir = QuantProjects/
    mgr.sync("BTCUSD")                  # neuen Monat anhängen + CSVs löschen
    mgr.sync_all()                      # alle Ticker verarbeiten

Ordner-Mapping (automatisch):
    CSV-Quelle:   Cryptocurrencies/Binance/{TICKER}/{TICKER}-aggTrades-YYYY-MM.csv
    Parquet-Ziel: data/{TICKER}/YYYY-MM.parquet

Inkrementell:
    - Bereits vorhandene Monatsdateien werden übersprungen
    - Aktueller Monat wird nie gelöscht (CSV bleibt für Nachträge)
    - Vergangene Monate: CSV nach erfolgreichem Schreiben gelöscht

Schema: t (Datetime[ms]), price (Float32), qty (Float32), is_buyer_maker (Bool)

Legacy: AggTradesIngest.sync_folder() für OHLCV-Aggregation (weiter verfügbar)
"""
from __future__ import annotations


import re
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from datetime import datetime


# ── Helpers ───────────────────────────────────────────────────────────────────

_FNAME_RE = re.compile(r"-aggTrades-(\d{4})-(\d{2})\.csv$", re.IGNORECASE)
_PARQUET_RE = re.compile(r"^(\d{4})-(\d{2})\.parquet$")

_TICK_SCHEMA = pa.schema([
    ("t",              pa.timestamp("ms")),
    ("price",          pa.float32()),
    ("qty",            pa.float32()),
    ("is_buyer_maker", pa.bool_()),
])


def _parse_month(path: Path) -> tuple[int, int] | None:
    m = _FNAME_RE.search(path.name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _sorted_csvs(csv_dir: Path) -> list[Path]:
    return sorted(
        [p for p in csv_dir.glob("*.csv") if _parse_month(p)],
        key=_parse_month,
    )


_RAW_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]


def _has_header(csv_path: Path) -> bool:
    """Erkennt ob die CSV eine Headerzeile hat (neueres Binance-Format)."""
    with open(csv_path, "r") as f:
        first = f.readline()
    return first.startswith("agg_trade_id")


def _csv_to_ticks(csv_path: Path, after_ts: datetime | None) -> pl.DataFrame:
    has_hdr = _has_header(csv_path)
    q = (
        pl.scan_csv(csv_path, has_header=has_hdr,
                    new_columns=None if has_hdr else _RAW_COLS)
        .with_columns(
            pl.from_epoch("transact_time", time_unit="ms").alias("t"),
            pl.col("price").cast(pl.Float32),
            pl.col("quantity").cast(pl.Float32).alias("qty"),
            (pl.col("is_buyer_maker").cast(pl.Utf8).str.to_lowercase() == "true").alias("is_buyer_maker"),
        )
        .select(["t", "price", "qty", "is_buyer_maker"])
    )
    if after_ts is not None:
        q = q.filter(pl.col("t") > pl.lit(after_ts))
    return q.collect()


def _csv_to_ohlcv(csv_path: Path, interval: str, after_ts: datetime | None) -> pl.DataFrame:
    q = (
        pl.scan_csv(csv_path, has_header=True)
        .rename({"quantity": "qty", "transact_time": "timestamp"})
        .with_columns(
            pl.from_epoch("timestamp", time_unit="ms").alias("t"),
            pl.col("price").cast(pl.Float32),
            pl.col("qty").cast(pl.Float32),
            (pl.col("is_buyer_maker").cast(pl.Utf8).str.to_lowercase() == "true").alias("is_buyer_maker"),
        )
    )
    if after_ts is not None:
        q = q.filter(pl.col("t") > pl.lit(after_ts))
    return (
        q.group_by_dynamic("t", every=interval, label="left")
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
        .collect()
    )


def _last_timestamp(parquet: Path) -> datetime | None:
    try:
        return (
            pl.scan_parquet(parquet)
            .select(pl.col("t").max())
            .collect()
            .item()
        )
    except Exception:
        return None


# ── Haupt-Klasse ──────────────────────────────────────────────────────────────

class BinanceTickManager:
    """
    Verwaltet Binance aggTrades CSVs → Tick-Parquets (ein Parquet pro Monat).

    Ordner-Mapping:
        CSV-Quelle:   {base_dir}/Cryptocurrencies/Binance/{TICKER}/
        Parquet-Ziel: {base_dir}/data/{TICKER}/YYYY-MM.parquet

    Verwendung:
        mgr = BinanceTickManager()
        mgr.sync("BTCUSD")     # verarbeitet neue CSVs, löscht alte
        mgr.sync_all()         # alle Ticker auf einmal
        mgr.status()           # Übersicht über alle Ticker
    """

    def __init__(self, base_dir: str | Path = "."):
        self.base_dir = Path(base_dir)
        self.csv_root = self.base_dir / "binance_csv"
        self.data_dir = self.base_dir / "data"

    # ── Public API ────────────────────────────────────────────────────────────

    def list_tickers(self) -> list[str]:
        """Gibt alle Ticker-Ordner zurück die CSV-Dateien enthalten."""
        if not self.csv_root.exists():
            return []
        return sorted(
            p.name for p in self.csv_root.iterdir()
            if p.is_dir() and any(p.glob("*.csv"))
        )

    def sync(self, ticker: str, delete_after: bool = True) -> None:
        """
        Verarbeitet alle neuen CSVs für einen Ticker.

        - Bereits vorhandene Monatsdateien werden übersprungen
        - Aktueller Monat: CSV bleibt erhalten (Daten noch unvollständig)
        - Vergangene Monate: CSV wird nach Schreiben gelöscht (delete_after=True)

        Parameters
        ----------
        ticker       : Ticker-Name (= Ordnername, z.B. "BTCUSD", "ETHUSDT")
        delete_after : CSVs vergangener Monate nach Schreiben löschen
        """
        csv_dir = self._find_csv_dir(ticker)
        if csv_dir is None:
            print(f"[{ticker}] Kein CSV-Ordner in {self.csv_root}")
            return

        csvs = _sorted_csvs(csv_dir)
        if not csvs:
            print(f"[{ticker}] Keine aggTrades-CSVs gefunden.")
            return

        parquet_dir = self.data_dir / ticker
        parquet_dir.mkdir(parents=True, exist_ok=True)

        current_ym = (datetime.now().year, datetime.now().month)
        written, deleted = 0, 0

        for csv_path in csvs:
            ym = _parse_month(csv_path)
            if ym is None:
                continue

            month_file = parquet_dir / f"{ym[0]:04d}-{ym[1]:02d}.parquet"
            is_current = ym >= current_ym

            # Bereits verarbeitet — überspringen (außer aktueller Monat)
            if month_file.exists() and not is_current:
                continue

            label = "(aktueller Monat — CSV bleibt)" if is_current else "(vollständig)"
            print(f"  [{ticker}] {csv_path.name}  {label}", end="", flush=True)

            chunk = _csv_to_ticks(csv_path, after_ts=None)
            if chunk.height == 0:
                print("  → 0 Zeilen, übersprungen.")
                continue

            pq.write_table(
                chunk.to_arrow().cast(_TICK_SCHEMA),
                month_file,
                compression="snappy",
            )
            print(f"  →  {chunk.height:,} Ticks  →  {month_file.name}")
            written += 1

            # CSV vergangener Monate löschen
            if delete_after and not is_current:
                csv_path.unlink()
                deleted += 1

        if written == 0:
            print(f"[{ticker}] Kein Update nötig — alle Monate bereits verarbeitet.")
            return

        # Zusammenfassung
        month_files = sorted(parquet_dir.glob("*.parquet"))
        total_rows = sum(
            pq.read_metadata(p).num_rows for p in month_files
        )
        print(f"\n  [{ticker}]  {total_rows:,} Ticks gesamt")
        print(f"  [{ticker}]  {len(month_files)} Monatsdateien  |  {written} neu  |  {deleted} CSVs gelöscht")
        print(f"  [{ticker}]  Pfad: {parquet_dir}/")

    def sync_all(self, delete_after: bool = True) -> None:
        """Verarbeitet alle Ticker-Ordner in Cryptocurrencies/Binance/."""
        tickers = self.list_tickers()
        if not tickers:
            print(f"Keine Ticker-Ordner mit CSVs in {self.csv_root}")
            return
        print(f"Ticker gefunden: {', '.join(tickers)}\n")
        for ticker in tickers:
            self.sync(ticker, delete_after=delete_after)
            print()

    def status(self) -> None:
        """
        Zeigt Übersicht über alle verarbeiteten Ticker in data/.
        Meldet fehlende Monate (Lücken) und übersprungene Duplikate.
        """
        if not self.data_dir.exists():
            print("data/ Ordner existiert noch nicht.")
            return

        ticker_dirs = sorted(p for p in self.data_dir.iterdir() if p.is_dir())
        if not ticker_dirs:
            print("Keine Ticker-Daten in data/ vorhanden.")
            return

        for td in ticker_dirs:
            files = sorted(td.glob("*.parquet"))
            if not files:
                continue

            total = sum(pq.read_metadata(f).num_rows for f in files)
            months = []
            for f in files:
                m = _PARQUET_RE.match(f.name)
                if m:
                    months.append((int(m.group(1)), int(m.group(2))))

            # Lücken ermitteln: alle Monate zwischen erstem und letztem
            gaps = []
            if months:
                year, month = months[0]
                last = months[-1]
                while (year, month) <= last:
                    if (year, month) not in months:
                        gaps.append(f"{year}-{month:02d}")
                    month += 1
                    if month > 12:
                        month = 1
                        year += 1

            # Duplikate: CSVs für bereits vorhandene Monate in binance_csv/
            skipped = []
            csv_dir = self._find_csv_dir(td.name)
            if csv_dir:
                current_ym = (datetime.now().year, datetime.now().month)
                for csv in _sorted_csvs(csv_dir):
                    ym = _parse_month(csv)
                    if ym and ym in months and ym < current_ym:
                        skipped.append(f"{ym[0]}-{ym[1]:02d}")

            bounds = (
                pl.scan_parquet(str(td / "*.parquet"))
                .select(pl.col("t").min().alias("s"), pl.col("t").max().alias("e"))
                .collect()
                .to_dicts()[0]
            )

            print(f"\n  {td.name}")
            print(f"    Monate:  {len(months)}   |   Ticks: {total:,}")
            print(f"    Von:     {str(bounds['s'])[:19]}")
            print(f"    Bis:     {str(bounds['e'])[:19]}")
            if gaps:
                print(f"    LÜCKEN:  {', '.join(gaps)}  ← CSVs fehlen!")
            else:
                print(f"    Lücken:  keine")
            if skipped:
                print(f"    Duplikat-CSVs (übersprungen): {', '.join(skipped)}")

    # ── Internal ──────────────────────────────────────────────────────────────

    def _find_csv_dir(self, ticker: str) -> Path | None:
        """Findet den CSV-Ordner — case-insensitiv."""
        if not self.csv_root.exists():
            return None
        for p in self.csv_root.iterdir():
            if p.is_dir() and p.name.upper() == ticker.upper():
                return p
        return None


# ── Legacy ────────────────────────────────────────────────────────────────────

class AggTradesIngest:
    """Legacy — für OHLCV-Aggregation. Neue Projekte: BinanceTickManager nutzen."""

    @staticmethod
    def sync_ticks(
        csv_dir: str | Path,
        output_parquet: str | Path,
    ) -> None:
        """Schreibt rohe Ticks in ein einzelnes Parquet (monatsweise, RAM-sicher)."""
        csv_dir = Path(csv_dir)
        output_parquet = Path(output_parquet)

        csvs = _sorted_csvs(csv_dir)
        if not csvs:
            print(f"Keine aggTrades-CSVs in {csv_dir} gefunden.")
            return

        last_t = _last_timestamp(output_parquet) if output_parquet.exists() else None
        last_ym = (last_t.year, last_t.month) if last_t else None
        to_process = [p for p in csvs if last_ym is None or _parse_month(p) >= last_ym]

        if not to_process:
            print("Kein Update nötig.")
            return

        if last_t:
            print(f"Bestehend: letzter Tick {last_t}  →  verarbeite ab {last_t}")

        output_parquet.parent.mkdir(parents=True, exist_ok=True)
        writer = None
        total_rows = 0

        try:
            for csv_path in to_process:
                ym = _parse_month(csv_path)
                after = last_t if (last_ym and ym == last_ym) else None
                print(f"  {csv_path.name}  {'(ab ' + str(after) + ')' if after else '(vollständig)'}", end="", flush=True)

                chunk = _csv_to_ticks(csv_path, after)
                if chunk.height == 0:
                    print("  → 0 Zeilen.")
                    continue

                if writer is None:
                    writer = pq.ParquetWriter(output_parquet, _TICK_SCHEMA, compression="snappy")
                writer.write_table(chunk.to_arrow().cast(_TICK_SCHEMA))
                total_rows += chunk.height
                print(f"  →  {chunk.height:,} Ticks")
        finally:
            if writer:
                writer.close()

        if total_rows == 0:
            print("Keine neuen Daten.")
            return

        meta = pl.scan_parquet(output_parquet).select([
            pl.col("t").min().alias("start"),
            pl.col("t").max().alias("end"),
            pl.len().alias("rows"),
        ]).collect().to_dicts()[0]
        print(f"\nFertig: {meta['rows']:,} Ticks  |  {meta['start']} → {meta['end']}")

    @staticmethod
    def sync_folder(
        csv_dir: str | Path,
        output_parquet: str | Path,
        interval: str = "1m",
    ) -> None:
        """Aggregiert aggTrades-CSVs zu OHLCV und schreibt in ein Parquet."""
        csv_dir = Path(csv_dir)
        output_parquet = Path(output_parquet)

        csvs = _sorted_csvs(csv_dir)
        if not csvs:
            print(f"Keine aggTrades-CSVs in {csv_dir} gefunden.")
            return

        last_t = _last_timestamp(output_parquet) if output_parquet.exists() else None
        last_ym = (last_t.year, last_t.month) if last_t else None

        if last_t:
            print(f"Bestehend: letzter Timestamp {last_t}  →  verarbeite ab {last_t}")

        to_process = [p for p in csvs if last_ym is None or _parse_month(p) >= last_ym]
        if not to_process:
            print("Kein Update nötig.")
            return

        print(f"\n{len(to_process)} CSV(s) werden verarbeitet:")
        new_chunks = []
        for csv_path in to_process:
            ym = _parse_month(csv_path)
            after = last_t if (last_ym and ym == last_ym) else None
            print(f"  {csv_path.name}  {'(ab ' + str(after) + ')' if after else '(vollständig)'}")
            chunk = _csv_to_ohlcv(csv_path, interval, after)
            if chunk.height > 0:
                new_chunks.append(chunk)

        if not new_chunks:
            print("Keine neuen Daten.")
            return

        new_data = pl.concat(new_chunks)
        if output_parquet.exists() and last_t is not None:
            existing = pl.read_parquet(output_parquet)
            combined = pl.concat([existing, new_data])
        else:
            combined = new_data

        combined = combined.unique(subset=["t"]).sort("t")
        output_parquet.parent.mkdir(parents=True, exist_ok=True)
        combined.write_parquet(output_parquet, compression="snappy")

        print(f"\nFertig: {combined.height:,} Zeilen gesamt → {output_parquet}")
        print(f"  Zeitraum: {combined['t'].min()}  →  {combined['t'].max()}")
