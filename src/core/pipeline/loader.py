"""
loader.py — AssetDataLoader

Verantwortlich für:
  - L0/L1-Laden via FeatureStore (monatlich gecacht, Arrow IPC)
  - L2-Precomputation (prepare_features(), persistent gecacht)
  - Feature-Hash-Berechnung (SHA1 über Feature-Parameter + L1-mtime)
  - Shared-Feature-Berechnung (FVG + Session-Extrema, einmalig pro Asset)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import polars as pl

from src.core.cache import FeatureStore
from src.core.errors import AssetLoadError
from src.core.log import get_logger
from src.indicators.fvg import fvg_1min
from src.indicators.session_extrema import SessionProcessor
from src.data.reader import TickReader as ParquetReader
from src.data.external_loader import join_external_data

_log = get_logger("pipeline.loader")


def _earliest_available(asset_dir: Path) -> str | None:
    """Frühester YYYY-MM aus vorhandenen *.parquet-Dateien im Asset-Verzeichnis."""
    months = sorted(p.stem for p in asset_dir.glob("*.parquet") if len(p.stem) == 7)
    return months[0] if months else None


_DEFAULT_SESSIONS = ["as", "lo", "ny", "sy"]


class AssetDataLoader:
    """
    Lädt und cached Marktdaten auf allen drei Cache-Levels (L0/L1/L2).

    L0 — rohe OHLCV, monatlich gecacht (Arrow IPC, uncompressed)
    L1 — OHLCV + FVG + Session-Extrema, monatlich gecacht
    L2 — strategy-spezifische Features aus prepare_features(), gecacht per Hash

    Args:
        project_root: Absoluter Pfad zum Projekt-Root (für Asset-Pfadauflösung)
        cache_config:  Optional — {'l2_max_gb': float}
        sessions:      Optional — Liste der Sessions für SessionProcessor.extrema().
                       Fallback: ['as', 'lo', 'ny', 'sy']
    """

    def __init__(
        self,
        project_root: Path,
        cache_config: dict | None = None,
        sessions: list[str] | None = None,
    ):
        self._project_root = project_root
        self._cache_config = cache_config or {}
        self._sessions = sessions if sessions else _DEFAULT_SESSIONS

    # ── L0/L1 Loading ─────────────────────────────────────────────────────────

    def load_single_asset(
        self, rel: str, start: str, end: str
    ) -> tuple[str, str, pl.DataFrame, pl.DataFrame, bool]:
        """
        Lädt L0 + L1 für ein Asset — thread-safe, kein shared state.

        L0 wird monatlich gecacht: nur Monate mit verändertem Source-Parquet
        werden neu aggregiert. L1 wird invalidiert sobald ein L0-Monat neuer ist.
        """
        ticker    = Path(rel).name
        asset_dir = self._project_root / rel
        store     = FeatureStore(asset_dir)
        reader    = ParquetReader(asset_dir)
        cached    = store.is_cached(start, end, "1m")
        try:
            l0 = store.get_l0(
                start, end, "1m",
                lambda year, month: reader.load_month(year, month),
            )
        except Exception as e:
            msg = f"[LOADER] L0 für '{ticker}' konnte nicht geladen werden: {e}"
            _log.error(msg, exc_info=True)
            raise AssetLoadError(msg) from e

        if l0.height == 0:
            earliest = _earliest_available(asset_dir)
            if earliest and start[:7] < earliest:
                msg = (
                    f"[LOADER] '{ticker}': Keine Daten für den Zeitraum ab {start[:10]}.\n"
                    f"  Frühester verfügbarer Monat: {earliest}.\n"
                    f"  Bitte start_date in config.yaml auf mindestens {earliest}-01 setzen."
                )
                _log.error(msg)
                raise AssetLoadError(msg)
            msg = f"[LOADER] '{ticker}': L0 ist leer im Zeitraum {start} – {end}. Daten vorhanden?"
            _log.warning(msg)

        def _compute_l1(df: pl.DataFrame) -> pl.DataFrame:
            lf = df.lazy()
            lf = fvg_1min(lf)
            lf = SessionProcessor.extrema(lf, self._sessions)
            lf = join_external_data(lf, asset_dir)
            return lf.collect()

        try:
            l1 = store.get_l1(
                start, end, "1m",
                _compute_l1,
            )
        except Exception as e:
            msg = f"[LOADER] L1 für '{ticker}' konnte nicht berechnet werden: {e}"
            _log.error(msg, exc_info=True)
            raise AssetLoadError(msg) from e

        _log.info("Asset '%s' geladen — %d Kerzen (cached=%s).", ticker, l1.height, cached)
        return rel, ticker, l0, l1, cached

    # ── Shared Feature Computation ─────────────────────────────────────────────

    @staticmethod
    def precompute_shared_features(
        df: pl.DataFrame,
        sessions: list[str] | None = None,
    ) -> pl.DataFrame:
        """
        Berechnet Features die von mehreren Strategien geteilt werden — einmalig.
        Strategien nutzen Column-Guards um doppelte Berechnung zu vermeiden.

        Alle vier Sessions werden immer vorberechnet — strat.trade_window (Zeilenfilter)
        und benötigte Session-Extrema (Preis-Level) sind unabhängige Konzepte.
        Eine LondonBreakout-Strategie handelt in "lo" aber nutzt "as"-Extrema als SL.

        Args:
            sessions: Sessions für SessionProcessor.extrema(). Fallback: _DEFAULT_SESSIONS.
        """
        lf = df.lazy()
        lf = fvg_1min(lf)
        lf = SessionProcessor.extrema(lf, sessions if sessions else _DEFAULT_SESSIONS)
        return lf.collect()

    # ── L2 Feature Hash ────────────────────────────────────────────────────────

    @staticmethod
    def compute_feature_hash(strat, l1_mtime: float) -> str:
        """
        SHA1-Hash über Feature-Parameter + L1-mtime.

        Execution-Params (break_even_r, trailing_r, tp1_r, tp1_size) werden
        NICHT in den Hash einbezogen — sie ändern nur den Simulator, nicht die
        Features. So kann der L2-Cache bei Execution-Param-Sweeps wiederverwendet
        werden.
        """
        from src.core.engine.base import BaseStrategy
        exec_keys = set(BaseStrategy.__dict__["PARAMS"].keys())
        resolved  = type(strat)._resolved_params()
        feat_params = {
            name: getattr(strat, name)
            for name in sorted(resolved)
            if name not in exec_keys
        }
        payload = json.dumps(
            {"class": type(strat).__name__, "params": feat_params,
             "l1_mtime": round(l1_mtime, 3), "l2_version": 2},
            sort_keys=True,
        )
        return hashlib.sha1(payload.encode()).hexdigest()[:16]

    # ── L2 Precomputation ─────────────────────────────────────────────────────

    def precompute_l2(
        self,
        strat,
        shared: pl.DataFrame,
        store: "FeatureStore",
        start: str,
        end: str,
    ) -> pl.DataFrame:
        """
        Berechnet prepare_features() einmalig und cacht das Ergebnis auf Disk.

        Cache-Key: SHA1(strategy_class + feature_params + max_L1_mtime).
        Execution-Params fließen nicht in den Key ein → L2-Cache bleibt gültig
        bei Sweeps über break_even_r / trailing_r / tp1_r / tp1_size.

        Cleanup:
          - Veraltete L2-Files derselben Strategie (anderer Hash) → sofort gelöscht
          - Globales LRU-Eviction wenn Gesamtgröße > cache_config.l2_max_gb
        """
        l1_mtime   = store._max_l1_mtime(start, end)
        feat_hash  = self.compute_feature_hash(strat, l1_mtime)
        strat_name = type(strat).__name__

        def _compute(df: pl.DataFrame) -> pl.DataFrame:
            return strat.prepare_features(df.lazy()).collect()

        try:
            result = store.get_l2(start, end, strat_name, feat_hash, _compute, shared)
        except Exception as e:
            msg = f"[LOADER] L2-Berechnung für '{strat_name}' fehlgeschlagen: {e}"
            _log.error(msg, exc_info=True)
            raise AssetLoadError(msg) from e

        _log.info("L2 für '%s' bereit (hash=%s, %d Zeilen).", strat_name, feat_hash[:8], result.height)

        max_gb = self._cache_config.get("l2_max_gb", 2.0)
        from src.core.cache import evict_l2_lru
        evict_l2_lru(self._project_root, int(max_gb * 1024 ** 3))

        return result
