"""
FeatureStore — Inkrementeller Monat-basierter Cache für Pipeline-Berechnungen.

Cache-Struktur:
    data/BTCUSDT/
        2023-01.parquet          ← Source (Ticks, von BinanceTickManager)
        2023-02.parquet
        .cache/
            L0/
                2023-01.arrow    ← OHLCV für diesen Monat (Arrow IPC, uncompressed)
                2023-02.arrow
            L1/
                2023-01.arrow    ← L0 + FVG + Session, boundary-korrekt gecacht
                2023-02.arrow
            L2/
                StrategyName_a1b2c3d4.parquet  ← prepare_features()-Ergebnis (lz4)

Invalidierungskette (automatisch):
    1. BinanceTickManager schreibt neuen/aktualisierten Source-Monat M
    2. L0/M: source.mtime > cache.mtime → Cache-Miss → Monat neu aggregieren
    3. L1/M: L0/M oder L0/(M-1) neuer als L1/M → L1/M neu berechnen
    4. L2:   max(L1.mtime) > L2.mtime → L2 ungültig → prepare_features() neu

Boundary-Behandlung (FVG shift(2)):
    Beim Berechnen von L1/M werden die letzten 2 Kerzen von L0/(M-1) als
    Kontext vorangestellt. Nach der Feature-Berechnung wird der Overlap
    abgeschnitten — gecacht wird nur der saubere Monatsbereich.

Performance:
    - L0/L1: Arrow IPC uncompressed (zero-copy memory-mapped reads)
    - L2:    Parquet lz4 (kleinere Dateien bei häufiger Invalidierung)
    - L0/L1 Monate werden parallel geladen/berechnet (ThreadPoolExecutor)
"""

from __future__ import annotations

import calendar
import datetime as dt
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import polars as pl

from src.core.log import get_logger

_log         = get_logger("pipeline.cache")
_FVG_OVERLAP = 2          # Kerzen aus Vormonat für FVG-Kontext (shift(2))
_IPC_SUFFIX  = ".arrow"   # Arrow IPC uncompressed — zero-copy reads


def _months_in_range(start: str, end: str) -> list[tuple[int, int]]:
    """Alle (year, month)-Paare zwischen start und end (inklusiv)."""
    start_d = dt.date.fromisoformat(start[:10])
    end_d   = dt.date.fromisoformat(end[:10])
    months: list[tuple[int, int]] = []
    year, month = start_d.year, start_d.month
    while (year, month) <= (end_d.year, end_d.month):
        months.append((year, month))
        month += 1
        if month > 12:
            month, year = 1, year + 1
    return months


def _prev_month(year: int, month: int) -> tuple[int, int]:
    if month == 1:
        return year - 1, 12
    return year, month - 1


def evict_l2_lru(project_root: Path, max_bytes: int) -> None:
    """
    Löscht älteste L2-Cache-Dateien über alle Assets bis Gesamtgröße <= max_bytes.

    Wird nach jedem L2-Write aufgerufen um das globale Disk-Budget einzuhalten.
    LRU = ältestes last-modified Datum zuerst löschen.
    """
    all_files = sorted(
        project_root.glob("data/*/.cache/L2/*.parquet"),
        key=lambda p: p.stat().st_mtime,
    )
    if not all_files:
        return
    total = sum(p.stat().st_size for p in all_files)
    for p in all_files:
        if total <= max_bytes:
            break
        total -= p.stat().st_size
        p.unlink(missing_ok=True)


class FeatureStore:
    """
    Inkrementeller Cache für L0 (OHLCV), L1 (OHLCV + Features) und
    L2 (strategy-spezifische Features aus prepare_features()).

    L0/L1 werden pro Kalendermonat als Arrow IPC (uncompressed) gecacht.
    L2 wird als Parquet lz4 pro Strategie × Feature-Hash gecacht.

    L1 nutzt einen 2-Kerzen-Overlap aus dem Vormonat für korrekte FVG-Berechnung
    an Monatsgrenzen — der Overlap wird vor dem Cachen abgeschnitten.

    Alle Schreiboperationen in L0/L1 löschen das zugehörige alte .parquet-File
    (Migration von früheren lz4-Parquet-Caches).
    """

    def __init__(self, asset_dir: Path):
        self._src_dir = asset_dir
        self._l0_dir  = asset_dir / ".cache" / "L0"
        self._l1_dir  = asset_dir / ".cache" / "L1"
        self._l2_dir  = asset_dir / ".cache" / "L2"
        self._l0_dir.mkdir(parents=True, exist_ok=True)
        self._l1_dir.mkdir(parents=True, exist_ok=True)
        self._l2_dir.mkdir(parents=True, exist_ok=True)

    # ── Pfade ─────────────────────────────────────────────────────────────────

    def _l0_month_path(self, year: int, month: int) -> Path:
        return self._l0_dir / f"{year:04d}-{month:02d}{_IPC_SUFFIX}"

    def _l1_month_path(self, year: int, month: int) -> Path:
        return self._l1_dir / f"{year:04d}-{month:02d}{_IPC_SUFFIX}"

    # ── Validierung ───────────────────────────────────────────────────────────

    def _is_month_l0_valid(self, year: int, month: int) -> bool:
        """Cache gültig wenn Source-Parquet existiert und Cache nicht älter ist."""
        src   = self._src_dir / f"{year:04d}-{month:02d}.parquet"
        cache = self._l0_month_path(year, month)
        if not src.exists() or not cache.exists():
            return False
        return cache.stat().st_mtime >= src.stat().st_mtime

    def _is_month_l1_valid(self, year: int, month: int) -> bool:
        """
        L1/M gültig wenn:
          - L1/M existiert
          - L0/M nicht neuer als L1/M
          - L0/(M-1) nicht neuer als L1/M  (FVG-Overlap aus Vormonat)
          - kein external/*.parquet neuer als L1/M
        """
        l1_path = self._l1_month_path(year, month)
        if not l1_path.exists():
            return False
        l1_mtime = l1_path.stat().st_mtime

        l0_path = self._l0_month_path(year, month)
        if l0_path.exists() and l0_path.stat().st_mtime > l1_mtime:
            return False

        prev_y, prev_m = _prev_month(year, month)
        prev_l0 = self._l0_month_path(prev_y, prev_m)
        if prev_l0.exists() and prev_l0.stat().st_mtime > l1_mtime:
            return False

        ext_dir = self._src_dir / "external"
        if ext_dir.exists():
            for ext_file in ext_dir.glob("*.parquet"):
                if ext_file.stat().st_mtime > l1_mtime:
                    return False

        return True

    def is_cached(self, start: str, end: str, interval: str) -> bool:
        """True wenn L0 und L1 für alle Monate im Range gecacht und aktuell sind."""
        months = _months_in_range(start, end)
        return all(
            self._is_month_l0_valid(y, m) and self._is_month_l1_valid(y, m)
            for y, m in months
        )

    # ── Public API — L0 / L1 ──────────────────────────────────────────────────

    def get_l0(
        self,
        start: str,
        end: str,
        interval: str,
        compute_month: Callable[[int, int], pl.DataFrame],
    ) -> pl.DataFrame:
        """
        Level 0: OHLCV aus monatlichen Cache-Dateien assemblieren.

        compute_month(year, month) → DataFrame
            Wird nur für Monate aufgerufen bei denen kein gültiger Cache existiert.
            Monate werden parallel geladen/berechnet.
        """
        months = _months_in_range(start, end)

        def _load_or_compute(ym: tuple[int, int]) -> pl.DataFrame:
            year, month = ym
            cache_path = self._l0_month_path(year, month)
            if self._is_month_l0_valid(year, month):
                return pl.read_ipc(cache_path)
            _log.debug("L0 Cache-Miss: %04d-%02d — berechne neu.", year, month)
            try:
                chunk = compute_month(year, month)
            except Exception as e:
                _log.error("L0 Berechnung fehlgeschlagen für %04d-%02d: %s", year, month, e, exc_info=True)
                raise
            if chunk.height > 0:
                chunk.write_ipc(cache_path, compression="uncompressed")
                cache_path.with_suffix(".parquet").unlink(missing_ok=True)
            return chunk

        n = min(len(months), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(_load_or_compute, months))

        chunks = [r for r in results if r.height > 0]
        return pl.concat(chunks) if chunks else pl.DataFrame()

    def get_l1(
        self,
        start: str,
        end: str,
        interval: str,
        compute_features: Callable[[pl.DataFrame], pl.DataFrame],
    ) -> pl.DataFrame:
        """
        Level 1: OHLCV + FVG + Session-Extrema, monatlich gecacht.

        compute_features(df) → df_with_features
            Wird pro Monat mit leicht erweitertem L0 aufgerufen (Vormonat-Overlap).
            Der Overlap wird vor dem Cachen und vor der Rückgabe abgeschnitten.

        Monate werden parallel geladen/berechnet.
        Invalidiert automatisch wenn L0/M oder L0/(M-1) neuer ist als L1/M.
        """
        months = _months_in_range(start, end)

        def _compute_l1_month(ym: tuple[int, int]) -> pl.DataFrame:
            year, month = ym
            l1_path = self._l1_month_path(year, month)

            if self._is_month_l1_valid(year, month):
                return pl.read_ipc(l1_path)

            l0_path = self._l0_month_path(year, month)
            if not l0_path.exists():
                return pl.DataFrame()   # Kein Parquet für diesen Monat — überspringen

            _log.debug("L1 Cache-Miss: %04d-%02d — berechne neu.", year, month)

            l0_month = pl.read_ipc(l0_path)

            prev_y, prev_m = _prev_month(year, month)
            prev_l0_path = self._l0_month_path(prev_y, prev_m)
            if prev_l0_path.exists():
                overlap      = pl.read_ipc(prev_l0_path).tail(_FVG_OVERLAP)
                l0_extended  = pl.concat([overlap, l0_month])
                overlap_rows = overlap.height
            else:
                l0_extended  = l0_month
                overlap_rows = 0

            l1_full  = compute_features(l0_extended)
            l1_month = l1_full.slice(overlap_rows)
            l1_month.write_ipc(l1_path, compression="uncompressed")
            # Migration: altes lz4-Parquet entfernen wenn vorhanden
            l1_path.with_suffix(".parquet").unlink(missing_ok=True)
            return l1_month

        n = min(len(months), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(_compute_l1_month, months))

        chunks = [r for r in results if r.height > 0]
        return pl.concat(chunks) if chunks else pl.DataFrame()

    # ── Public API — L2 ───────────────────────────────────────────────────────

    def _max_l1_mtime(self, start: str, end: str) -> float:
        """Maximale mtime aller L1-Arrow-Dateien im Datumsbereich."""
        months = _months_in_range(start, end)
        mtimes = [
            p.stat().st_mtime
            for y, m in months
            if (p := self._l1_month_path(y, m)).exists()
        ]
        return max(mtimes) if mtimes else 0.0

    def get_l2(
        self,
        start: str,
        end: str,
        strategy_name: str,
        feature_hash: str,
        compute_fn: Callable[[pl.DataFrame], pl.DataFrame],
        l1_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """
        Level 2: Ergebnis von prepare_features(), persistent gecacht.

        Cache-Pfad: .cache/L2/{strategy_name}_{feature_hash}.parquet
        Gültig solange kein L1-File neuer ist als das L2-File.

        Nach einem Cache-Write: alle anderen L2-Files derselben Strategie
        (anderer Hash = veraltete Feature-Konfiguration) werden gelöscht.

        Args:
            strategy_name: Klassenname der Strategie (für Dateiname + Cleanup)
            feature_hash:  SHA1-Hash der Feature-Parameter (16 Zeichen)
            compute_fn:    Funktion die l1_df → l2_df berechnet
            l1_df:         Vollständiger L1-DataFrame für den gesamten Range
        """
        l2_path  = self._l2_dir / f"{strategy_name}_{feature_hash}.parquet"
        l1_mtime = self._max_l1_mtime(start, end)

        if l2_path.exists() and l1_mtime <= l2_path.stat().st_mtime:
            return pl.read_parquet(l2_path)

        # Cache-Miss: berechnen, schreiben, veraltete Hashes für diese Strategie löschen
        _log.debug("L2 Cache-Miss für '%s' (hash=%s) — berechne neu.", strategy_name, feature_hash[:8])
        try:
            result = compute_fn(l1_df)
        except Exception as e:
            _log.error(
                "L2 prepare_features() für '%s' fehlgeschlagen: %s",
                strategy_name, e, exc_info=True,
            )
            raise

        result.write_parquet(l2_path, compression="lz4")
        _log.info("L2 gecacht: '%s_%s.parquet'.", strategy_name, feature_hash[:8])

        for stale in self._l2_dir.glob(f"{strategy_name}_*.parquet"):
            if stale != l2_path:
                _log.debug("L2 veralteter Cache gelöscht: %s", stale.name)
                stale.unlink(missing_ok=True)

        return result
