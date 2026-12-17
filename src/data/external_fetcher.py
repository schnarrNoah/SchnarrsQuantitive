"""
external_fetcher.py — Funding Rate & Blockchain.com Fetcher

Kostenlose, auth-freie Marktdaten:
  - Binance Futures: /fapi/v1/fundingRate  (8-stündlich, seit 2019)
  - Blockchain.com:  hash-rate, difficulty (täglich, mehrere Jahre)

Inkrementell: bestehende Parquets werden nur um neue Einträge erweitert.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import polars as pl

from src.core.log import get_logger

_log = get_logger("pipeline.external")

_BINANCE_FR_URL  = "https://fapi.binance.com/fapi/v1/fundingRate"
_BLOCKCHAIN_URL  = "https://api.blockchain.info/charts/{chart}?timespan=all&format=json&sampled=false"
_FR_START_MS     = 1_567_296_000_000   # 2019-09-01 00:00:00 UTC


def _http_get(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": "QuantProjects/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


class FundingRateFetcher:
    """Binance Perpetual Funding Rate — 8-stündlich seit 2019, kein API-Key."""

    def sync(self, symbol: str, output_dir: Path) -> int:
        """
        Lädt alle Funding Rates für symbol und speichert als Parquet.
        Inkrementell: wenn Datei existiert, nur neue Einträge ab letztem t.

        Returns: Anzahl neu geladener Einträge.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "funding_rate.parquet"

        start_ms: int  = _FR_START_MS
        existing: pl.DataFrame | None = None

        if out_path.exists():
            existing = pl.read_parquet(out_path)
            if existing.height > 0:
                # Convert datetime → ms epoch for Binance startTime parameter
                last_ms  = existing["t"].cast(pl.Datetime("ms")).cast(pl.Int64).max()
                start_ms = int(last_ms) + 1

        _log.info("Lade Funding Rates für %s ab %d ms ...", symbol, start_ms)
        all_rows: list[dict] = []

        while True:
            url = f"{_BINANCE_FR_URL}?symbol={symbol}&limit=1000&startTime={start_ms}"
            try:
                data = _http_get(url)
            except Exception as e:
                _log.error("Funding Rate Fetch fehlgeschlagen: %s", e)
                break

            if not data:
                break

            all_rows.extend(data)
            last_ts  = int(data[-1]["fundingTime"])
            if len(data) < 1000:
                break
            start_ms = last_ts + 1
            time.sleep(0.05)   # Binance Rate-Limit: freundlich bleiben

        if not all_rows:
            return 0

        def _to_float(s: str) -> float | None:
            try:
                return float(s) if s else None
            except (ValueError, TypeError):
                return None

        new_df = pl.DataFrame({
            "t":            [int(r["fundingTime"])      for r in all_rows],
            "funding_rate": [float(r["fundingRate"])    for r in all_rows],
            "mark_price":   [_to_float(r["markPrice"])  for r in all_rows],
        }).with_columns(
            pl.from_epoch("t", time_unit="ms").cast(pl.Datetime("ms")).alias("t"),
            pl.col("funding_rate").cast(pl.Float32),
            pl.col("mark_price").cast(pl.Float32),
        )

        if existing is not None and existing.height > 0:
            combined = pl.concat([existing, new_df]).unique("t").sort("t")
        else:
            combined = new_df.sort("t")

        combined.write_parquet(out_path, compression="lz4")
        _log.info(
            "Funding Rates: %d Einträge gespeichert (%d neu).", combined.height, len(all_rows)
        )
        return len(all_rows)


class BlockchainChartFetcher:
    """Blockchain.com Charts — hash-rate und difficulty (täglich, kein API-Key)."""

    _CHARTS = {
        "hashrate":   "hash-rate",
        "difficulty": "difficulty",
    }

    def sync(self, output_dir: Path) -> dict[str, int]:
        """
        Lädt hashrate und difficulty und speichert je als Parquet.
        Kein inkrementeller Modus — Single-Request liefert die vollständige Historie.

        Returns: dict {col_name: gespeicherte_einträge}
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, int] = {}

        for col_name, chart in self._CHARTS.items():
            url = _BLOCKCHAIN_URL.format(chart=chart)
            try:
                data = _http_get(url)
            except Exception as e:
                _log.error("Blockchain.com '%s' Fetch fehlgeschlagen: %s", chart, e)
                results[col_name] = 0
                continue

            values = data.get("values", [])
            if not values:
                _log.warning("Blockchain.com '%s': keine Daten empfangen.", chart)
                results[col_name] = 0
                continue

            df = pl.DataFrame({
                "t":      [int(v["x"])   for v in values],
                col_name: [float(v["y"]) for v in values],
            }).with_columns(
                pl.from_epoch("t", time_unit="s").cast(pl.Datetime("ms")).alias("t"),
                pl.col(col_name).cast(pl.Float32),
            ).sort("t")

            out_path = output_dir / f"{col_name}.parquet"
            df.write_parquet(out_path, compression="lz4")
            _log.info("Blockchain.com '%s': %d Einträge gespeichert.", chart, df.height)
            results[col_name] = df.height

        return results


class ExternalDataManager:
    """Koordiniert den Sync aller externen Datenquellen für alle aktiven Assets."""

    @staticmethod
    def sync_all(
        project_root: Path,
        active_strategies: list[dict],
        config: dict,
    ) -> None:
        """Synchronisiert externe Daten für jedes Asset der aktiven Strategien."""
        assets: set[str] = set()
        for s in active_strategies:
            if s.get("active", False):
                pa = s.get("primary_asset", "")
                if pa:
                    assets.add(pa)

        if not assets:
            return

        do_fr         = config.get("funding_rate",  True)
        do_blockchain = config.get("hashrate",       True) or config.get("difficulty", True)

        fr_fetcher = FundingRateFetcher()
        bc_fetcher = BlockchainChartFetcher()

        for asset_rel in sorted(assets):
            asset_dir = project_root / asset_rel
            if not asset_dir.exists():
                continue

            ticker  = asset_rel.rstrip("/").split("/")[-1].upper()
            ext_dir = asset_dir / "external"

            if do_fr:
                try:
                    n = fr_fetcher.sync(ticker, ext_dir)
                    if n > 0:
                        print(f"  {ticker} Funding Rates: +{n} neue Einträge")
                except Exception as e:
                    _log.warning("Funding Rate Sync für %s fehlgeschlagen: %s", ticker, e)

            if do_blockchain:
                try:
                    r = bc_fetcher.sync(ext_dir)
                    for name, n in r.items():
                        if n > 0:
                            print(f"  {ticker} {name}: {n} Einträge geladen")
                except Exception as e:
                    _log.warning("Blockchain.com Sync für %s fehlgeschlagen: %s", ticker, e)
