"""
QuickBacktest — Research-Interface für schnelle Signal-Tests.

Trennt Feature-Loading (teuer, gecacht) von Signal-Testing (schnell, wiederholt).
Features werden einmalig aus dem FeatureStore geladen — alle run()-Aufrufe
auf derselben Instanz teilen denselben DataFrame (kein Re-Load, kein Re-Compute).

Verwendung:
    from src.research.quick_backtest import QuickBacktest
    from src.strategy.zscore_mean_reversion import ZScoreMeanReversionStrategy

    qb = QuickBacktest("data/BTCUSDT", start="2023-01-01", end="2024-12-31")

    # Einzelner Run — Features werden beim ersten Aufruf geladen/gecacht
    r = qb.run(ZScoreMeanReversionStrategy(period=20))

    # Mehrere Runs teilen denselben gecachten Feature-DataFrame
    r1 = qb.run(ZScoreMeanReversionStrategy(period=20, entry_sigma=2.0))
    r2 = qb.run(ZScoreMeanReversionStrategy(period=30, entry_sigma=1.5))

    # Grid-Sweep: alle Kombinationen, mit Auto-Kill bei schlechten Ergebnissen
    results = qb.sweep(
        ZScoreMeanReversionStrategy,
        grid={"period": [10, 20, 30, 40], "entry_sigma": [1.5, 2.0, 2.5]},
        min_trades=30,
        min_sharpe=0.5,
    )
    print(results)
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Type

import polars as pl

from src.core.cache import FeatureStore
from src.core.math.returns import equity_quick_stats
from src.indicators.fvg import fvg_1min
from src.indicators.session_extrema import SessionProcessor
from src.core.engine.base import BaseStrategy
from src.data.reader import TickReader


class QuickBacktest:
    """
    Research-Interface: Feature-Cache + schnelles Signal-Testing.

    Features (L1) werden beim ersten features()-Aufruf geladen und
    in-memory gehalten. Alle folgenden run()-Aufrufe auf derselben
    Instanz verursachen keinen erneuten I/O oder Feature-Compute.
    """

    def __init__(
        self,
        asset_path: str,
        *,
        start: str,
        end: str,
        interval: str = "1m",
        initial_balance: float = 100_000,
        risk_percent: float = 0.02,
        entry_fee_rate: float = 0.0005,
        exit_fee_rate: float = 0.0005,
        slippage: float = 0.0001,
        max_trade_candles: int = 390,
    ):
        self._asset_dir = Path(asset_path)
        self._interval  = interval
        self._filter    = {
            "start_date": start if "T" in start else start + "T00:00:00",
            "end_date":   end   if "T" in end   else end   + "T23:59:59",
        }
        self._exec = dict(
            initial_balance=initial_balance,
            risk_percent=risk_percent,
            entry_fee_rate=entry_fee_rate,
            exit_fee_rate=exit_fee_rate,
            slippage=slippage,
            max_trade_candles=max_trade_candles,
        )
        self._store: FeatureStore = FeatureStore(self._asset_dir)
        self._l1: pl.DataFrame | None = None

    # ── Feature Loading ───────────────────────────────────────────────────────

    def features(self) -> pl.DataFrame:
        """
        Level-1-Features laden (L0 OHLCV + FVG + Sessions).

        Beim ersten Aufruf: aus FeatureStore (Cache oder Neuberechnung).
        Alle weiteren Aufrufe: sofort aus In-Memory-Cache.
        """
        if self._l1 is not None:
            return self._l1

        start = self._filter["start_date"]
        end   = self._filter["end_date"]
        ticker = self._asset_dir.name

        l0 = self._store.get_l0(
            start, end, self._interval,
            lambda year, month: self._compute_l0(ticker, year, month),
        )
        self._l1 = self._store.get_l1(
            start, end, self._interval,
            self._compute_l1,
        )
        return self._l1

    def _compute_l0(self, ticker: str, year: int, month: int) -> pl.DataFrame:
        df = TickReader(self._asset_dir).load_month(year, month, self._interval)
        print(f"  Loading  [{ticker}]  {year}-{month:02d}  ·  {df.height:,} rows")
        return df

    @staticmethod
    def _compute_l1(df: pl.DataFrame) -> pl.DataFrame:
        lf = df.lazy()
        lf = fvg_1min(lf)
        lf = SessionProcessor.extrema(lf, ["as", "lo", "ny", "sy"])
        return lf.collect()

    # ── Single Run ────────────────────────────────────────────────────────────

    def run(self, strategy: BaseStrategy) -> dict:
        """
        Führt eine Strategie-Instanz auf gecachten Features aus.

        Gibt ein Dict mit Performance-Kennzahlen zurück.
        Die Strategie muss bereits vollständig initialisiert sein.
        """
        df        = self.features()
        br        = strategy.run_strategy(df, self._filter)
        processed = br.equity_df
        tl        = br.trade_log

        result = {"strategy": strategy.name, "trades": tl.height}

        if tl.height > 0 and strategy.pnl_col in processed.columns:
            arr    = processed[strategy.pnl_col].to_numpy()
            net    = float(arr[-1]) - float(arr[0])
            roi    = net / float(arr[0]) * 100 if arr[0] != 0 else 0.0
            stats  = equity_quick_stats(arr)
            result.update(net=net, roi=roi, **stats)

        return result

    # ── Grid Sweep ────────────────────────────────────────────────────────────

    def sweep(
        self,
        strategy_class: Type[BaseStrategy],
        *,
        grid: dict[str, list],
        min_trades: int = 0,
        min_sharpe: float = float("-inf"),
    ) -> pl.DataFrame:
        """
        Grid-Search über Parameter-Kombinationen auf gecachten Features.

        Kombinationen die min_trades oder min_sharpe nicht erfüllen werden
        sofort verworfen — kein Overhead für hoffnungslose Varianten.

        Args:
            strategy_class: Strategie-Klasse (nicht Instanz)
            grid:           {param_name: [wert1, wert2, ...]}
            min_trades:     Mindest-Trades — weniger → übersprungen
            min_sharpe:     Mindest-Sharpe — schlechter → übersprungen

        Returns:
            Polars DataFrame, sortiert nach Sharpe (absteigend)
        """
        keys   = list(grid.keys())
        combos = list(itertools.product(*[grid[k] for k in keys]))
        name   = strategy_class.__name__

        print(f"\n  Sweep  {name}  ·  {len(combos)} Kombinationen\n")

        rows = []
        for i, values in enumerate(combos, 1):
            params = dict(zip(keys, values))
            strat  = strategy_class(name=name, **self._exec, **params)
            result = self.run(strat)

            n_trades = result["trades"]
            sharpe   = result.get("sharpe", float("-inf"))

            if n_trades < min_trades or sharpe < min_sharpe:
                continue

            rows.append({**params, **result})
            print(
                f"  [{i:>3}/{len(combos)}]  {params}"
                f"  →  Sharpe {sharpe:>+.2f}  Trades {n_trades:>4}"
            )

        if not rows:
            print("  Kein Ergebnis — Filter zu streng oder keine Signale.")
            return pl.DataFrame()

        return pl.DataFrame(rows).sort("sharpe", descending=True)
