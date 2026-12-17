"""
runner.py — Pipeline (dünn)

Orchestriert:
  - Asset-Laden (AssetDataLoader)    — ThreadPoolExecutor (I/O-bound, korrekt)
  - Strategie-Ausführung             — ThreadPoolExecutor (Polars/Numba geben GIL frei)
  - Terminal-Output (ResultFormatter)
  - Visualisierung (Visualizer)
  - Validierung delegiert an ValidationOrchestrator
"""

from __future__ import annotations

import importlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl

from src.core.errors import PipelineConfigError, StrategyLoadError
from src.core.log import get_logger
from src.core.cache import FeatureStore

_log = get_logger("pipeline.runner")
from src.core.pipeline.channel import ResultChannel
from src.core.pipeline.config import SimulationConfig, ValidationConfig
from src.core.pipeline.context import AssetContext
from src.core.pipeline.loader import AssetDataLoader
from src.core.pipeline.formatter import ResultFormatter
from src.core.pipeline.validator import ValidationOrchestrator

# werkzeug wird jetzt in src/core/log.py global ruhiggestellt


from src.core.pipeline.buffer import capture_stdout, install_thread_local_stdout


def _run_pipeline_task(conf_idx: int, pipeline, raw_cache: dict, processed_cache: dict, confs: list):
    """
    Worker-Funktion für ThreadPoolExecutor — bekommt Pipeline-Instanz und
    Caches als explizite Argumente statt aus Modul-Globals zu lesen.

    Threads teilen sich einen Modul-Namensraum — anders als bei Fork+COW
    wäre ein Modul-Global hier eine Race Condition zwischen gleichzeitig
    laufenden Workern, kein sicherer Zustands-Transport.

    Gibt (conf_idx, result, output_str, error) zurück.
    """
    conf = confs[conf_idx]
    with capture_stdout() as buf:
        try:
            result = pipeline._run_asset(conf, raw_cache, processed_cache)
            return conf_idx, result, buf.getvalue(), None
        except Exception as e:
            return conf_idx, None, buf.getvalue(), e


def _save_run_artifacts(channel: ResultChannel, *, results_root: Path = Path("results")) -> None:
    """
    Persists the finished run's strategy views + portfolio validation +
    orchestrator state to results_root/<run_id>/ (see src/view/result_store.py).

    Runs BEFORE visualize() so it executes regardless of the license/dashboard
    gate. Must never raise — an artifact-save failure is not allowed to kill
    an otherwise-successful backtest run.
    """
    try:
        import src.config.config as _cfg
        from src.view.data_prep import collect_strats
        from src.view.result_store import save_run

        views = collect_strats(channel.snapshot(), include_derived_artifacts=False)
        run_dir = save_run(
            strategy_views=views,
            portfolio_validation=channel.portfolio_validation or {},
            orchestrator_state=channel.orchestrator_state or {},
            results_root=results_root,
            config_snapshot=_cfg._data,
        )
        _log.info("Run-Artefakte gespeichert: %s", run_dir)
    except Exception as _save_exc:
        _log.error("Artefakt-Speicherung fehlgeschlagen: %s", _save_exc, exc_info=True)


class Pipeline:
    def __init__(
        self,
        strategy_configs,      # list[dict] — aktive ACTIVE_STRATEGIES-Dicts
        sim_config: SimulationConfig,
        val_config: ValidationConfig,
        filter_settings: dict,
        *,
        orchestrator=None,     # PortfolioOrchestrator | None
    ):
        self.strategy_configs   = strategy_configs
        self.sim                = sim_config
        self.val                = val_config
        self.filter             = filter_settings
        self._orchestrator      = orchestrator
        self._portfolio_manager = orchestrator.exposure_manager if orchestrator else None
        self._state_machine     = orchestrator.state_machine     if orchestrator else None
        # Equal-weight capital slice per strategy — no equity data available pre-backtest.
        # Allocator is updated with real equity curves after each strategy run so that
        # subsequent runs and live trading can use dynamic (inverse_vol/sharpe) weights.
        self._initial_allocs    = self._allocate_capital()
        self.asset_results: list[AssetContext] = []

        self._project_root = Path(__file__).resolve().parent.parent.parent.parent
        self._loader       = AssetDataLoader(
            self._project_root,
            val_config.cache_config,
            sessions=getattr(val_config, "sessions", None),
        )

        n_strats = max(1, len(self.strategy_configs))
        self._wfo_inner_workers = max(1, (os.cpu_count() or 4) // n_strats)
        # POLARS_MAX_THREADS is process-wide and read once when Polars first
        # spins up its internal thread pool (not thread-local) — must be set
        # before the first real Polars operation, which happens in .run(),
        # never before __init__ completes. n_strats outer threads x this
        # many Polars threads each stays within cpu_count().
        os.environ.setdefault("POLARS_MAX_THREADS", str(self._wfo_inner_workers))

        self._validator    = ValidationOrchestrator(
            wfo_config=val_config.wfo_config,
            mc_config=val_config.mc_config,
            sensitivity_config=val_config.sensitivity_config,
            optimizer_config=val_config.optimizer_config,
            cpcv_config=val_config.cpcv_config,
            regime_optimizer_config=val_config.regime_optimizer_config,
            min_trades=val_config.min_trades,
            sessions=getattr(val_config, "sessions", None),
            wfo_inner_workers=self._wfo_inner_workers,
        )
        self.portfolio_validation: dict | None = None
        self._validate_asset_paths()

    # ── Validation ────────────────────────────────────────────────────────────

    def _validate_asset_paths(self):
        """
        Prüft alle Assets aller aktiven Strategien bevor irgendeine Berechnung
        startet. Unterstützt neues Format (assets: [...]) und altes Format
        (primary_asset / context_assets / tradeable_assets).
        """
        for conf in self.strategy_configs:
            name = conf.get("display_name", conf.get("class_name", "?"))

            # Neues Format: assets-Liste
            asset_list = conf.get("assets") or []
            if asset_list:
                for rel in asset_list:
                    self._check_asset_path(name, rel, role="asset")
                continue

            # Backward-Compat: primary_asset ist Pflicht im alten Format
            primary_rel = conf.get("primary_asset")
            if not primary_rel:
                raise PipelineConfigError(
                    f'Strategie "{name}": assets fehlt in config.yaml.\n'
                    f'  Füge "assets: [\"data/DEINASSET\"]" zum Strategie-Eintrag hinzu.'
                )
            self._check_asset_path(name, primary_rel, role="primary_asset")

            for ctx_rel in conf.get("context_assets") or []:
                self._check_asset_path(name, ctx_rel, role="context_asset")
                if ctx_rel == primary_rel:
                    raise PipelineConfigError(
                        f'Strategie "{name}": context_asset "{ctx_rel}" ist '
                        f"identisch mit primary_asset — das ergibt keinen Sinn."
                    )

            for ta_rel in conf.get("tradeable_assets") or []:
                self._check_asset_path(name, ta_rel, role="tradeable_asset")

    def _check_asset_path(self, strategy_name: str, relative_path: str, role: str):
        """Stellt sicher dass ein Asset-Pfad existiert und Parquet-Dateien enthält."""
        path = self._project_root / relative_path
        if not path.exists():
            raise PipelineConfigError(
                f'Strategie "{strategy_name}": {role} "{relative_path}" nicht gefunden.\n'
                f"  Erwarteter Pfad: {path}\n"
                f"  Ordner anlegen oder Pfad in config.yaml korrigieren."
            )
        parquets = list(path.glob("*.parquet"))
        if not parquets:
            raise PipelineConfigError(
                f'Strategie "{strategy_name}": {role} "{relative_path}" existiert,\n'
                f"  enthält aber keine .parquet-Dateien. Daten zuerst einlesen."
            )

    # ── Capital Allocation ────────────────────────────────────────────────────

    def _allocate_capital(self) -> dict[str, float]:
        """
        Verteilt Kapital gleichmäßig auf alle Strategien als Backtest-Start.

        Equal-weights sind der ehrliche Ausgangspunkt: vor dem Lauf ist keine
        Performance bekannt. Nach dem Lauf füllt _run_asset() den Allocator
        mit echten Equity-Kurven — diese Gewichte fließen in Folge-Runs
        und Live-Trading ein.

        Ohne Orchestrator bekommt jede Strategie das volle Simulationskapital
        (Einzel-Strategie-Modus, keine Teilung).
        """
        if self._orchestrator is None:
            return {conf["display_name"]: self.sim.balance for conf in self.strategy_configs}
        total = self._orchestrator.total_capital
        n     = max(1, len(self.strategy_configs))
        # Wenn WFO-Allocation aktiviert und Allocator bereits Daten hat (Folge-Lauf):
        # inverse_vol/sharpe-Gewichte aus vorherigem OOS-Run nutzen.
        if (
            getattr(self.val, "wfo_allocation_enabled", False)
            and self._orchestrator.allocator.sharpes()
        ):
            allocs    = self._orchestrator.allocator.capital_allocations()
            eq_slice  = total / n
            return {
                conf["display_name"]: allocs.get(conf["display_name"], eq_slice)
                for conf in self.strategy_configs
            }
        slice_ = total / n
        return {conf["display_name"]: slice_ for conf in self.strategy_configs}

    # ── Strategy Factory ──────────────────────────────────────────────────────

    def _build_strategies(self, conf: dict) -> object:
        """
        Erzeugt eine frische Strategy-Instanz aus einem Config-Dict.
        Wirft StrategyLoadError wenn Modul oder Klasse nicht geladen werden kann.
        """
        name = conf["display_name"]
        module_name = conf["module_name"]
        class_name  = conf["class_name"]

        try:
            module = importlib.import_module(module_name)
        except SyntaxError as e:
            msg = (
                f"[STRATEGY LOADER] '{name}': Syntax-Fehler in {e.filename}, "
                f"Zeile {e.lineno} — Strategie wird übersprungen."
            )
            _log.warning(msg)
            print(f"  ⚠  {msg}")
            raise StrategyLoadError(msg) from e
        except (ImportError, ModuleNotFoundError) as e:
            msg = (
                f"[STRATEGY LOADER] '{name}': Modul '{module_name}' nicht gefunden "
                f"({e}) — Strategie wird übersprungen."
            )
            _log.warning(msg)
            print(f"  ⚠  {msg}")
            raise StrategyLoadError(msg) from e

        try:
            cls = getattr(module, class_name)
        except AttributeError:
            msg = (
                f"[STRATEGY LOADER] '{name}': Klasse '{class_name}' nicht in "
                f"'{module_name}' gefunden — Strategie wird übersprungen."
            )
            _log.warning(msg)
            print(f"  ⚠  {msg}")
            raise StrategyLoadError(msg)

        try:
            strat = cls(
                name=name,
                initial_balance=self._initial_allocs[name],
                risk_percent=self.sim.risk_percent,
                entry_fee_rate=self.sim.entry_fee_rate,
                exit_fee_rate=self.sim.exit_fee_rate,
                slippage=self.sim.slippage,
                max_trade_candles=self.sim.max_trade_candles,
                max_leverage=self.sim.max_leverage,
                session=conf.get("session"),
                exclude_times=conf.get("exclude_times"),
                portfolio_manager=self._portfolio_manager,
            )
        except Exception as e:
            msg = (
                f"[STRATEGY LOADER] '{name}': Initialisierung fehlgeschlagen "
                f"({type(e).__name__}: {e}) — Strategie wird übersprungen."
            )
            _log.error(msg, exc_info=True)
            print(f"  ✗  {msg}")
            raise StrategyLoadError(msg) from e

        if self._state_machine is not None:
            strat.risk.attach_state_machine(self._state_machine)

        # Korrelations-Gate injizieren wenn Orchestrator vorhanden und Blocking aktiviert.
        # Lambda referenziert _corr_blocked-Set per Referenz — reagiert auf Änderungen.
        if (
            self._orchestrator is not None
            and getattr(self.val, "correlation_blocking_enabled", False)
            and hasattr(self._orchestrator, "_corr_blocked")
        ):
            strat._corr_block_gate = (
                lambda s=strat: s.name not in self._orchestrator._corr_blocked
            )

        _log.info("Strategie '%s' (%s) geladen.", name, class_name)
        return strat

    def _build_strategy_for_validation(self, conf: dict, pnl_col: str) -> object:
        """
        Wie _build_strategies(), aber mit an den Leg-suffixierten pnl_col des
        Original-Runs angeglichenem pnl_col.

        Grund: WalkForwardOrchestrator/CPCVOrchestrator/SensitivityAnalyzer
        erhalten über build_strategy() eine FRISCHE Instanz (Default-Konstruktor
        → unsuffixierter pnl_col, base.py). Sie keyen ihre internen Ergebnis-Dicts
        (oos_metrics, best_params, oos_equity, aggregated_params, ...) intern über
        genau diesen pnl_col. Ohne Angleichung laufen diese Dicts unter dem
        unsuffixierten Namen (z.B. "hoss"), während der Viewer und
        _run_sensitivity() unter dem Leg-suffixierten Namen nachschlagen
        (z.B. "hoss_btcusdt", siehe Zeile ~448) — Lookup läuft ins Leere,
        Split-Analyse und WFO-gestützte Sensitivity-Baseline bleiben leer.
        """
        fresh = self._build_strategies(conf)
        fresh.pnl_col = pnl_col
        return fresh

    # ── Data Loading ──────────────────────────────────────────────────────────

    def _join_context_assets(
        self,
        primary_df: pl.DataFrame,
        context_rels: list[str],
        processed_cache: dict,
    ) -> pl.DataFrame:
        """
        Joined context-Assets auf den primären DataFrame per Timestamp.
        Spalten werden mit dem Ticker-Prefix versehen: eth_close, eth_delta, …
        Fehlende Timestamps werden forward-filled (unterschiedliche Handelszeiten).
        Context-DataFrames kommen aus dem pre-built Cache — kein erneutes Laden.
        """
        result = primary_df
        for rel in context_rels:
            ticker   = Path(rel).name.lower()   # "data/ETHUSDT" → "ethusdt"
            ctx_df   = processed_cache[rel]          # bereits geladen + vorverarbeitet
            rename   = {c: f"{ticker}_{c}" for c in ctx_df.columns if c != "t"}
            ctx_df   = ctx_df.rename(rename)
            result   = result.join(ctx_df, on="t", how="left")
            ctx_cols = list(rename.values())
            result   = result.with_columns([
                pl.col(c).forward_fill() for c in ctx_cols
            ])
        return result

    # ── Per-Asset Execution ───────────────────────────────────────────────────

    def _run_asset(self, conf: dict, raw_cache: dict, processed_cache: dict,
                   *, _inherit_buf=None) -> AssetContext:
        import numpy as np
        from src.core.engine.multi_asset import MultiAssetResult, combine_trade_logs
        from src.analytics.multi_asset_metrics import compute_multi_asset_metrics

        name = conf["display_name"]
        hypothesis_id = conf.get("hypothesis_id", "")

        # ── Asset-Pfade aus Config ─────────────────────────────────────────────
        # Neues Format: assets: [...]
        # Backward-Compat: primary_asset / context_assets / tradeable_assets
        asset_paths: list[str] = list(conf.get("assets") or [])
        if not asset_paths:
            tradeable = conf.get("tradeable_assets") or []
            primary   = conf.get("primary_asset", "")
            context   = conf.get("context_assets") or []
            asset_paths = tradeable if tradeable else ([primary] + list(context) if primary else [])

        if not asset_paths:
            raise PipelineConfigError(f"Strategie '{name}': keine Assets konfiguriert.")

        ticker_to_path = {Path(p).name.upper(): p for p in asset_paths}
        strat = self._build_strategies(conf)

        # ── Trade-Assets aus Strategie-Klasse; alle geladenen Assets als Kontext ─
        all_tickers   = [Path(p).name.upper() for p in asset_paths]
        trade_tickers = list(getattr(type(strat), "TRADE_ASSETS", [])) or all_tickers[:1]

        strat._setup_asset_properties(all_tickers)

        n_legs       = len(trade_tickers)
        orig_balance = strat.initial_balance
        orig_pnl_col = strat.pnl_col
        start        = self.filter["start_date"]
        end          = self.filter["end_date"]

        _log.info("Starte '%s' — %d Leg(s), %d Kontext-Asset(s)",
                  name, n_legs, len(all_tickers) - 1)

        leg_results:     dict[str, object] = {}
        leg_validations: dict[str, dict]   = {}

        # ── Per-Leg Loop ────────────────────────────────────────────────────────
        for leg_ticker in trade_tickers:
            asset_path = ticker_to_path.get(leg_ticker)
            if not asset_path:
                _log.warning("'%s': '%s' nicht in assets — übersprungen.", name, leg_ticker)
                continue

            context_paths = [ticker_to_path[t] for t in all_tickers if t != leg_ticker and t in ticker_to_path]
            df = processed_cache[asset_path]
            if context_paths:
                df = self._join_context_assets(df, context_paths, processed_cache)

            strat.pnl_col         = f"pnl_{strat.name.lower()}_{leg_ticker.lower()}"
            strat.initial_balance = orig_balance / n_legs
            strat.trade_log       = pl.DataFrame()

            asset_dir = self._project_root / asset_path
            store     = FeatureStore(asset_dir)
            l2        = self._loader.precompute_l2(strat, df, store, start, end)

            lookbacks = strat.get_lookback_periods()
            if lookbacks:
                required_warmup = 3 * max(lookbacks)
                if l2.height < required_warmup:
                    _log.warning(
                        "'%s' (%s): Datenlänge %d Bars < Warmup %d Bars — "
                        "erste Signale sind möglicherweise ungültig.",
                        name, leg_ticker, l2.height, required_warmup,
                    )

            result = strat.run_strategy(l2, self.filter)
            leg_results[leg_ticker] = result

            if self._orchestrator is not None and result.pnl_col in result.equity_df.columns:
                self._orchestrator.allocator.update_from_equity(
                    strat.name, result.equity_df, pnl_col=result.pnl_col,
                )

            raw_leg = raw_cache[asset_path]
            if context_paths:
                raw_leg = self._join_context_assets(raw_leg, context_paths, processed_cache)

            val = self._validator.run(
                strat=strat,
                l2_shared=l2,
                wfo_raw_data=raw_leg,
                filter_settings=self.filter,
                build_strategy=lambda c=conf, p=strat.pnl_col: self._build_strategy_for_validation(c, p),
                ticker=leg_ticker,
                _inherit_buf=_inherit_buf,
            )
            leg_validations[leg_ticker] = val

        strat.initial_balance = orig_balance
        strat.pnl_col         = orig_pnl_col

        # ── Single-Leg: direkt zurückgeben ────────────────────────────────────
        if n_legs == 1:
            leg_ticker = trade_tickers[0]
            result     = leg_results.get(leg_ticker)
            if result is None:
                raise PipelineConfigError(f"'{name}': kein Ergebnis für '{leg_ticker}'.")
            val = leg_validations.get(leg_ticker, {})

            # Invariante für die Viewer: strategy.pnl_col muss die Spalte in
            # final_df benennen. result.equity_df trägt den Leg-suffixierten
            # Namen (Zeile 369), und auch die Validierung lief unter diesem
            # Key — der unsuffixierte Restore von oben gilt nur für Multi-Leg.
            strat.pnl_col = result.pnl_col

            # WFO-OOS-Sharpe → Allocator
            if (
                self._orchestrator is not None
                and getattr(self.val, "wfo_allocation_enabled", False)
                and val.get("wfo_result")
            ):
                wfo_r = val["wfo_result"]
                key_s = result.pnl_col.removeprefix("pnl_")
                oos_sharpes = [
                    s.get("oos_metrics", {}).get(key_s, {}).get("sharpe", float("nan"))
                    for s in wfo_r.get("splits", [])
                ]
                valid_s = [s for s in oos_sharpes if np.isfinite(s)]
                if valid_s:
                    self._orchestrator.allocator.update(
                        strat.name, oos_sharpe=float(np.mean(valid_s))
                    )

            _log.info("'%s' abgeschlossen.", name)
            return AssetContext(
                ticker=leg_ticker,
                strategy_name=name,
                final_df=result.equity_df,
                strategy=strat,
                hypothesis_id=hypothesis_id,
                **val,
            )

        # ── Multi-Leg: Portfolio aggregieren ─────────────────────────────────
        port_arr: "np.ndarray | None" = None
        port_len: int = 0
        for res in leg_results.values():
            if res.pnl_col in res.equity_df.columns:
                arr = res.equity_df[res.pnl_col].to_numpy()
                if port_arr is None:
                    port_arr, port_len = arr.copy(), len(arr)
                else:
                    ln = min(port_len, len(arr))
                    port_arr[:ln] += arr[:ln]
                    port_len = ln

        first_res = next(iter(leg_results.values()))
        if port_arr is not None:
            trim      = min(first_res.equity_df.height, port_len)
            processed = first_res.equity_df.head(trim).with_columns(
                pl.Series(strat.pnl_col, port_arr[:trim])
            )
        else:
            processed = pl.DataFrame()

        if self._orchestrator is not None and strat.pnl_col in processed.columns:
            self._orchestrator.allocator.update_from_equity(
                strat.name, processed, pnl_col=strat.pnl_col,
            )

        equity_curves = {
            t: res.equity_df[res.pnl_col].to_numpy()
            for t, res in leg_results.items()
            if res.pnl_col in res.equity_df.columns
        }
        portfolio_metrics = compute_multi_asset_metrics(equity_curves) if len(equity_curves) >= 2 else {}

        combined_tlog   = combine_trade_logs(leg_results)
        strat.trade_log = combined_tlog

        ma_result = MultiAssetResult(
            leg_results=leg_results,
            portfolio_metrics=portfolio_metrics,
            combined_trade_log=combined_tlog,
        )

        # Portfolio-Validation auf combined_trade_log
        primary_ohlcv = processed_cache[ticker_to_path[trade_tickers[0]]]
        port_val      = self._validator.run_for_multi_asset(strat, primary_ohlcv, name)

        ctx_ticker = Path(asset_paths[0]).name
        _log.info("'%s' (%d Legs) abgeschlossen.", name, n_legs)
        return AssetContext(
            ticker=ctx_ticker,
            strategy_name=name,
            final_df=processed,
            strategy=strat,
            hypothesis_id=hypothesis_id,
            multi_asset_result=ma_result,
            leg_validations=leg_validations,
            **port_val,
        )

    # ── Visualization ─────────────────────────────────────────────────────────

    def visualize(self, channel: ResultChannel) -> None:
        import src.config.config as _cfg
        from src.core.license import LicenseError
        try:
            _cfg.LICENSE.validate()
        except LicenseError:
            return

        valid = [r for r in channel.snapshot() if r.final_df is not None and r.final_df.height > 0]
        if not valid:
            print("!!! Keine Daten zum Visualisieren — Zeitraum oder Datenpfad prüfen.")
            return
        from src.view.registry import create_visualizer
        viz = create_visualizer(version=_cfg.DASHBOARD_VERSION, channel=channel)
        viz.show()

    # ── Orchestration ─────────────────────────────────────────────────────────

    def run(self, *, open_dashboard: bool = True):
        from tqdm import tqdm
        from src.indicators.momentum import clear_hurst_cache
        clear_hurst_cache()

        # ── 1. Asset-Cache: jedes unique Asset parallel laden + vorverarbeiten ──
        all_paths: set[str] = set()
        for conf in self.strategy_configs:
            for p in conf.get("assets") or []:
                all_paths.add(p)
            # Backward-Compat für altes Config-Format
            if conf.get("primary_asset"):
                all_paths.add(conf["primary_asset"])
            for p in conf.get("context_assets") or []:
                all_paths.add(p)
            for p in conf.get("tradeable_assets") or []:
                all_paths.add(p)

        start = self.filter["start_date"]
        end   = self.filter["end_date"]

        sorted_paths = sorted(all_paths)
        raw_cache: dict[str, pl.DataFrame] = {}
        processed_cache: dict[str, pl.DataFrame] = {}

        n_asset_workers = min(len(sorted_paths), os.cpu_count() or 4)
        loaded_tickers: list[str] = []
        with ThreadPoolExecutor(max_workers=n_asset_workers) as pool:
            futures = {
                pool.submit(self._loader.load_single_asset, rel, start, end): rel
                for rel in sorted_paths
            }
            _bar = "  {desc:<12}  {bar}  {n}/{total}"
            with tqdm(total=len(sorted_paths), desc="Marktdaten", ncols=60,
                      bar_format=_bar, leave=True) as pbar:
                for future in as_completed(futures):
                    rel, ticker, l0, l1, cached = future.result()
                    raw_cache[rel]       = l0
                    processed_cache[rel] = l1
                    loaded_tickers.append(ticker)
                    pbar.update(1)
        ticker_str = ", ".join(sorted(loaded_tickers))
        print(f"\n  Marktdaten  {len(loaded_tickers)}/{len(sorted_paths)}\t{ticker_str}")

        # ── 2. Strategien parallel ausführen (ThreadPoolExecutor) ──────────────
        # Polars (.collect()) und Numba (nopython) geben die GIL während der
        # eigentlichen Rechenarbeit frei — echte Parallelität über Threads,
        # ohne das Fork+Polars/Numba-Deadlock-Risiko (auf macOS zuvor deshalb
        # ganz deaktiviert) und ohne Pickling-Overhead für große DataFrames.
        n_workers = min(len(self.strategy_configs), os.cpu_count() or 4)
        n_strats  = len(self.strategy_configs)

        install_thread_local_stdout()

        # JIT-Warmup im Parent-Thread — läuft vor Pool-Erstellung, kompilierter
        # Code liegt danach prozessweit im Speicher für alle Threads bereit.
        from src.simulation.warmup import warmup_jit
        warmup_jit()

        channel = ResultChannel()
        channel.subscribe(lambda r: _log.info("'%s' abgeschlossen.", r.strategy_name))

        errors: list[tuple[str, Exception]] = []
        results_buffer: list[tuple[int, object, str, object]] = []

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {
                pool.submit(_run_pipeline_task, i, self, raw_cache, processed_cache, self.strategy_configs): i
                for i in range(n_strats)
            }
            with tqdm(total=n_strats, desc="Strategien", ncols=60,
                      bar_format="  {desc:<12}  {bar}  {n}/{total}", leave=True) as pbar:
                for future in as_completed(futures):
                    conf_idx, result, output, err = future.result()
                    results_buffer.append((conf_idx, result, output, err))
                    pbar.update(1)

        for conf_idx, result, output, err in results_buffer:
            sys.stdout.write(output)
            if result is not None:
                ResultFormatter.print_summary(result.strategy, result.final_df, self.filter)
                channel.publish(result)
            else:
                errors.append((self.strategy_configs[conf_idx]["display_name"], err))

        if errors:
            print()
            for name, err in errors:
                print(f"  [FEHLER] '{name}' übersprungen: {err}")

        self.asset_results = channel.snapshot()

        if len(self.asset_results) > 1:
            ResultFormatter.print_global_summary(self.asset_results)

        # Portfolio-Level Validation: kombinierter OOS-Sharpe, Korrelation, MC, DR
        pv_config = getattr(self.val, "portfolio_validation_config", None)
        if (
            len(self.asset_results) >= 1
            and pv_config
            and pv_config.get("enabled", True)
        ):
            try:
                from src.validation.portfolio_validator import PortfolioValidator
                self.portfolio_validation = PortfolioValidator(
                    asset_results=self.asset_results,
                    total_capital=self.sim.balance,
                    capital_slices=self._initial_allocs,
                    n_mc_simulations=pv_config.get("mc_simulations", 1000),
                ).run()
            except Exception as _pv_exc:
                _log.error("[PortfolioValidator] fehlgeschlagen: %s", _pv_exc, exc_info=True)
                self.portfolio_validation = None

        channel.portfolio_validation  = self.portfolio_validation
        channel.orchestrator_state    = (
            self._orchestrator.describe() if self._orchestrator is not None else None
        )

        _save_run_artifacts(channel)

        if open_dashboard:
            self.visualize(channel)

    @staticmethod
    def _precompute_shared_features(
        df: pl.DataFrame,
        sessions: list[str] | None = None,
    ) -> pl.DataFrame:
        return AssetDataLoader.precompute_shared_features(df, sessions=sessions)
