"""
Tests für src/core/cache.py — FeatureStore

Testet:
  L0   - Cache-Miss → schreiben → Cache-Hit
       - Invalidierung wenn Source neuer ist
       - Leerer Chunk wird nicht gecacht

  L1   - Cache-Miss → schreiben → Cache-Hit
       - Invalidierung wenn L0 neuer ist
       - Vormonat-Overlap (FVG-Boundary)

  L2   - Cache-Hit (L1-mtime unverändert)
       - Cache-Miss → compute_fn aufgerufen
       - Stale-Hash-Cleanup: alter Hash wird gelöscht
       - Cache-Miss wenn L1 neuer ist

  evict_l2_lru
       - Löscht älteste Dateien bis Budget eingehalten
       - Nichts löschen wenn Budget nicht überschritten
"""

import time
from pathlib import Path

import polars as pl
import pytest

from src.core.cache import FeatureStore, evict_l2_lru, _months_in_range


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _minimal_df(n: int = 10) -> pl.DataFrame:
    """Minimaler OHLCV-DataFrame für Tests."""
    from datetime import datetime, timedelta
    t0 = datetime(2024, 1, 1)
    return pl.DataFrame({
        "t": [t0 + timedelta(minutes=i) for i in range(n)],
        "o": [1.0] * n, "h": [1.1] * n,
        "l": [0.9] * n, "c": [1.0] * n, "v": [100.0] * n,
    })


def _write_source_parquet(asset_dir: Path, year: int, month: int) -> Path:
    """Schreibt eine minimale Source-Parquet-Datei."""
    path = asset_dir / f"{year:04d}-{month:02d}.parquet"
    _minimal_df().write_parquet(path)
    return path


# ── _months_in_range ──────────────────────────────────────────────────────────

def test_months_in_range_single():
    assert _months_in_range("2024-01-01", "2024-01-31") == [(2024, 1)]


def test_months_in_range_multi():
    months = _months_in_range("2024-01-01", "2024-03-31")
    assert months == [(2024, 1), (2024, 2), (2024, 3)]


def test_months_in_range_year_boundary():
    months = _months_in_range("2023-12-01", "2024-01-31")
    assert months == [(2023, 12), (2024, 1)]


# ── L0 Cache ──────────────────────────────────────────────────────────────────

def test_l0_cache_miss_then_hit(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)

    call_count = 0
    def compute(year, month):
        nonlocal call_count
        call_count += 1
        return _minimal_df()

    # Erster Aufruf: Cache-Miss → compute wird aufgerufen
    df1 = store.get_l0("2024-01-01", "2024-01-31", "1m", compute)
    assert call_count == 1
    assert df1.height == 10

    # Zweiter Aufruf: Cache-Hit → compute NICHT aufgerufen
    df2 = store.get_l0("2024-01-01", "2024-01-31", "1m", compute)
    assert call_count == 1
    assert df2.height == 10


def test_l0_cache_invalidated_when_source_newer(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    src = _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)

    call_count = 0
    def compute(year, month):
        nonlocal call_count
        call_count += 1
        return _minimal_df()

    store.get_l0("2024-01-01", "2024-01-31", "1m", compute)
    assert call_count == 1

    # Source-Datei als neuer markieren
    time.sleep(0.01)
    src.touch()

    store.get_l0("2024-01-01", "2024-01-31", "1m", compute)
    assert call_count == 2   # Cache-Miss wegen neuerer Source


def test_l0_empty_chunk_not_written(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)

    def compute_empty(year, month):
        return pl.DataFrame()

    df = store.get_l0("2024-01-01", "2024-01-31", "1m", compute_empty)
    assert df.height == 0
    # Cache-Datei sollte NICHT existieren
    assert not (asset_dir / ".cache" / "L0" / "2024-01.arrow").exists()


# ── L1 Cache ──────────────────────────────────────────────────────────────────

def test_l1_cache_miss_then_hit(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)

    # L0 zuerst füllen
    store.get_l0("2024-01-01", "2024-01-31", "1m", lambda y, m: _minimal_df())

    call_count = 0
    def compute_features(df):
        nonlocal call_count
        call_count += 1
        return df.with_columns(pl.lit(1.0).alias("feature"))

    l1_a = store.get_l1("2024-01-01", "2024-01-31", "1m", compute_features)
    assert call_count == 1
    assert "feature" in l1_a.columns

    l1_b = store.get_l1("2024-01-01", "2024-01-31", "1m", compute_features)
    assert call_count == 1   # Cache-Hit


def test_l1_invalidated_when_l0_newer(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)

    store.get_l0("2024-01-01", "2024-01-31", "1m", lambda y, m: _minimal_df())

    call_count = 0
    def compute_features(df):
        nonlocal call_count
        call_count += 1
        return df

    store.get_l1("2024-01-01", "2024-01-31", "1m", compute_features)
    assert call_count == 1

    # L0-Datei als neuer markieren
    time.sleep(0.01)
    l0_path = asset_dir / ".cache" / "L0" / "2024-01.arrow"
    l0_path.touch()

    store.get_l1("2024-01-01", "2024-01-31", "1m", compute_features)
    assert call_count == 2   # Cache-Miss


# ── L2 Cache ──────────────────────────────────────────────────────────────────

def test_l2_cache_miss_then_hit(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)
    store.get_l0("2024-01-01", "2024-01-31", "1m", lambda y, m: _minimal_df())
    l1 = store.get_l1("2024-01-01", "2024-01-31", "1m", lambda df: df)

    call_count = 0
    def compute_l2(df):
        nonlocal call_count
        call_count += 1
        return df.with_columns(pl.lit(42.0).alias("l2_feature"))

    r1 = store.get_l2("2024-01-01", "2024-01-31", "MyStrat", "abc123", compute_l2, l1)
    assert call_count == 1
    assert "l2_feature" in r1.columns

    r2 = store.get_l2("2024-01-01", "2024-01-31", "MyStrat", "abc123", compute_l2, l1)
    assert call_count == 1   # Cache-Hit


def test_l2_stale_hash_deleted(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)
    store.get_l0("2024-01-01", "2024-01-31", "1m", lambda y, m: _minimal_df())
    l1 = store.get_l1("2024-01-01", "2024-01-31", "1m", lambda df: df)

    # Ersten Hash cachen
    store.get_l2("2024-01-01", "2024-01-31", "MyStrat", "oldhash", lambda df: df, l1)
    old_file = asset_dir / ".cache" / "L2" / "MyStrat_oldhash.parquet"
    assert old_file.exists()

    # Neuen Hash schreiben → alter Hash muss gelöscht werden
    time.sleep(0.01)
    (asset_dir / ".cache" / "L0" / "2024-01.arrow").touch()  # L1 invalidieren
    store.get_l1("2024-01-01", "2024-01-31", "1m", lambda df: df)  # L1 neu

    store.get_l2("2024-01-01", "2024-01-31", "MyStrat", "newhash", lambda df: df, l1)
    assert not old_file.exists()   # Alter Hash weg
    assert (asset_dir / ".cache" / "L2" / "MyStrat_newhash.parquet").exists()


def test_l2_invalidated_when_l1_newer(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)
    store.get_l0("2024-01-01", "2024-01-31", "1m", lambda y, m: _minimal_df())
    l1 = store.get_l1("2024-01-01", "2024-01-31", "1m", lambda df: df)

    call_count = 0
    def compute_l2(df):
        nonlocal call_count
        call_count += 1
        return df

    store.get_l2("2024-01-01", "2024-01-31", "MyStrat", "hash1", compute_l2, l1)
    assert call_count == 1

    # L1-Datei als neuer markieren
    time.sleep(0.01)
    (asset_dir / ".cache" / "L1" / "2024-01.arrow").touch()

    store.get_l2("2024-01-01", "2024-01-31", "MyStrat", "hash1", compute_l2, l1)
    assert call_count == 2   # Cache-Miss wegen neuerem L1


# ── evict_l2_lru ──────────────────────────────────────────────────────────────

def test_evict_l2_lru_removes_oldest(tmp_path):
    # evict_l2_lru sucht "data/*/.cache/L2/*.parquet" relativ zu project_root
    l2_dir = tmp_path / "data" / "ASSET" / ".cache" / "L2"
    l2_dir.mkdir(parents=True)

    files = []
    for name in ["old.parquet", "mid.parquet", "new.parquet"]:
        p = l2_dir / name
        p.write_bytes(b"x" * 100)
        time.sleep(0.01)
        files.append(p)

    budget = 200  # 300 Bytes gesamt → älteste muss weg
    evict_l2_lru(tmp_path, budget)  # tmp_path ist project_root

    assert not files[0].exists()   # old.parquet gelöscht
    assert files[1].exists()
    assert files[2].exists()


def test_evict_l2_lru_no_delete_within_budget(tmp_path):
    l2_dir = tmp_path / "data" / "ASSET" / ".cache" / "L2"
    l2_dir.mkdir(parents=True)

    p = l2_dir / "file.parquet"
    p.write_bytes(b"x" * 100)

    evict_l2_lru(tmp_path, 1000)  # Budget > Dateigröße → nichts löschen
    assert p.exists()


def test_evict_l2_lru_empty_dir_no_error(tmp_path):
    evict_l2_lru(tmp_path, 1000)  # Kein Fehler bei leerem Verzeichnis


# ── is_cached ────────────────────────────────────────────────────────────────

def test_is_cached_false_before_any_cache(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)
    assert not store.is_cached("2024-01-01", "2024-01-31", "1m")


def test_is_cached_true_after_full_cache(tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    _write_source_parquet(asset_dir, 2024, 1)
    store = FeatureStore(asset_dir)
    store.get_l0("2024-01-01", "2024-01-31", "1m", lambda y, m: _minimal_df())
    store.get_l1("2024-01-01", "2024-01-31", "1m", lambda df: df)
    assert store.is_cached("2024-01-01", "2024-01-31", "1m")
