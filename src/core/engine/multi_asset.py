"""
multi_asset.py — MultiAssetResult + Hilfsfunktionen

MultiAssetResult: Datenbehälter für N-Leg-Ergebnisse (wird vom Runner befüllt).
combine_trade_logs: fasst alle Leg-Trade-Logs zusammen.

MultiAssetStrategy bleibt als Basisklasse für Backward-Kompatibilität —
die Ausführungslogik liegt jetzt vollständig im Pipeline-Runner.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

from src.core.engine.base import BaseStrategy
from src.simulation.interfaces import BacktestResult


@dataclass
class MultiAssetResult:
    """Ergebnis eines Multi-Asset-Strategie-Durchlaufs."""
    leg_results:        dict[str, BacktestResult]
    portfolio_metrics:  dict         = field(default_factory=dict)
    combined_trade_log: pl.DataFrame = field(default_factory=pl.DataFrame)


def combine_trade_logs(leg_results: dict[str, BacktestResult]) -> pl.DataFrame:
    """Fasst alle Leg-Trade-Logs zusammen; fügt 'asset'-Spalte hinzu."""
    frames = []
    for ticker, res in leg_results.items():
        if res.trade_log is not None and res.trade_log.height > 0:
            frames.append(res.trade_log.with_columns(pl.lit(ticker).alias("asset")))
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal")


_OHLCV_COLS = ("o", "h", "l", "c", "v")


class MultiAssetStrategy(BaseStrategy):
    """
    Basisklasse für Strategien die auf mehreren Assets handeln.

    Subklassen deklarieren welche Assets getradet werden.
    Alle geladenen Assets sind in entry_rules() als self.{ticker} verfügbar.

        class MeinStrategy(MultiAssetStrategy):
            TRADE_ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

    Die Ausführungslogik (per-Leg-Loop, Kapital-Splitting, Validation)
    liegt vollständig im Pipeline-Runner — nicht in dieser Klasse.
    """

    TRADEABLE_ASSETS: list[str] = []

    @staticmethod
    def _build_leg_df(df: pl.DataFrame, prefix: str) -> pl.DataFrame:
        """
        Setzt die primären OHLCV-Spalten auf die Werte des angegebenen Legs.

        Wenn prefix leer ist, wird df unverändert zurückgegeben.
        Wenn prefix="bbb", werden bbb_o→o, bbb_h→h, ... ersetzt und die
        bbb_*-Spalten aus dem DataFrame entfernt.
        Unbekannte Prefixes (keine Treffer) geben df unverändert zurück.
        """
        if not prefix:
            return df

        prefixed = {col: f"{prefix}_{col}" for col in _OHLCV_COLS}
        found    = {col: pcol for col, pcol in prefixed.items() if pcol in df.columns}
        if not found:
            return df

        replacements = [pl.col(pcol).alias(col) for col, pcol in found.items()]
        drop_cols    = list(found.values())
        return df.with_columns(replacements).drop(drop_cols)

    @staticmethod
    def _combine_trade_logs(leg_results: dict) -> pl.DataFrame:
        """Delegiert an das Modul-Level `combine_trade_logs`."""
        return combine_trade_logs(leg_results)

    def run_multi_asset(self, df: pl.DataFrame, filter_settings: dict) -> list:
        """
        Führt die Strategie per-Leg aus, teilt das Kapital gleichmäßig auf
        und stellt initial_balance + pnl_col danach wieder her.

        Gibt eine Liste von BacktestResult-Objekten zurück (eines pro Leg).
        """
        legs         = self.TRADEABLE_ASSETS or getattr(self, "TRADE_ASSETS", [])
        n_legs       = max(1, len(legs))
        orig_balance = self.initial_balance
        orig_pnl_col = self.pnl_col

        results = []
        try:
            for i, leg in enumerate(legs):
                prefix      = leg.lower() if i > 0 else ""
                leg_df      = self._build_leg_df(df, prefix)
                self.initial_balance = orig_balance / n_legs
                self.pnl_col         = f"pnl_{self.name.lower()}_{leg.lower()}"
                result = self.run_strategy(leg_df, filter_settings)
                results.append(result)
        finally:
            self.initial_balance = orig_balance
            self.pnl_col         = orig_pnl_col

        return results
