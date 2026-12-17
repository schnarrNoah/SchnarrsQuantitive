from __future__ import annotations

import sys
from dotenv import load_dotenv

from src.core.log import setup_logging, get_logger
setup_logging()
_log = get_logger("pipeline.main")

import src.config.config as cfg
from src.core.pipeline.runner import Pipeline
from src.core.pipeline.config import SimulationConfig, ValidationConfig, PortfolioConfig
from src.core.errors import PipelineConfigError
from src.core.license import LicenseError

_GOLD  = "\033[95m"
_RED   = "\033[91m"
_DIM   = "\033[2m"
_RESET = "\033[0m"

_ART = [
    r"_____/\\\\\\\\\\\__________/\\\\\\\\\_____/\\\\\\\\\\\___        ",
    r" ___/\\\/////////\\\_____/\\\////////____/\\\/////////\\\_       ",
    r"  __\//\\\______\///____/\\\/____________\//\\\______\///__      ",
    r"   ___\////\\\__________/\\\_______________\////\\\_________     ",
    r"    ______\////\\\______\/\\\__________________\////\\\______    ",
    r"     _________\////\\\___\//\\\____________________\////\\\___   ",
    r"      __/\\\______\//\\\___\///\\\___________/\\\______\//\\\__  ",
    r"       _\///\\\\\\\\\\\/______\////\\\\\\\\\_\///\\\\\\\\\\\/___ ",
    r"        ___\///////////___________\/////////____\///////////_____",
]
_LOGO = "\n" + "\n".join(f"{_GOLD}{line}{_RESET}" for line in _ART) + f"\n{_DIM}  Schnarr Capital Systems{_RESET}\n"


def _print_banner():
    print(_LOGO)
    try:
        cfg.LICENSE.validate()
    except LicenseError as e:
        msg = (
            "Kein Lizenzkey hinterlegt — Oberfläche nicht verfügbar."
            if str(e) == "missing"
            else f"Ungültiger Lizenzkey — Oberfläche nicht verfügbar."
        )
        print(f"{_RED}  {msg}")
        print(f"  Einen Key kaufen: https://quantprojects.io/license{_RESET}\n")


def run_pipeline(*, headless: bool = False):
    filter_settings = {
        "start_date": cfg.START_DATE,
        "end_date":   cfg.END_DATE,
    }

    active_configs = [s for s in cfg.ACTIVE_STRATEGIES if s.get("active", False)]
    if not active_configs:
        print("Abbruch: Keine aktiven Strategien gefunden.")
        return

    sim = SimulationConfig(
        balance=cfg.BALANCE,
        risk_percent=cfg.RISK_PERCENT,
        entry_fee_rate=cfg.ENTRY_FEE_RATE,
        exit_fee_rate=cfg.EXIT_FEE_RATE,
        slippage=cfg.SLIPPAGE,
        max_trade_candles=cfg.MAX_TRADE_CANDLES,
        max_leverage=cfg.MAX_LEVERAGE,
    )
    _alloc_cfg = cfg.ALLOCATION_CONFIG or {}
    val = ValidationConfig(
        wfo_config=cfg.WFO_CONFIG if cfg.WFO_ENABLED else None,
        mc_config=cfg.MC_CONFIG,
        optimizer_config=cfg.OPTIMIZER_CONFIG,
        sensitivity_config=cfg.SENSITIVITY_CONFIG,
        cache_config=cfg.CACHE_CONFIG,
        cpcv_config=cfg.CPCV_CONFIG,
        portfolio_validation_config=cfg.PORTFOLIO_VALIDATION_CONFIG,
        wfo_allocation_enabled=_alloc_cfg.get("use_wfo_allocation", False),
        correlation_blocking_enabled=cfg.PORTFOLIO_CONFIG.get("correlation_blocking_enabled", False) if cfg.PORTFOLIO_CONFIG else False,
        sessions=cfg.SESSIONS_CONFIG,
    )

    # Portfolio-Orchestrator aufbauen wenn config.yaml portfolio/risk_state/allocation gesetzt
    orch = None
    if len(active_configs) > 1 and cfg.PORTFOLIO_CONFIG and cfg.RISK_STATE_CONFIG:
        from src.portfolio.orchestrator import PortfolioOrchestrator
        from src.core.pipeline.config import PortfolioConfig
        pc = PortfolioConfig(
            max_exposure_per_asset        = cfg.PORTFOLIO_CONFIG["max_exposure_per_asset"],
            max_total_concurrent          = cfg.PORTFOLIO_CONFIG["max_total_concurrent"],
            correlation_threshold         = cfg.PORTFOLIO_CONFIG["correlation_threshold"],
            correlation_blocking_enabled  = cfg.PORTFOLIO_CONFIG.get("correlation_blocking_enabled", False),
            reduce_risk_dd                = cfg.RISK_STATE_CONFIG["reduce_risk_dd"],
            block_entries_dd              = cfg.RISK_STATE_CONFIG["block_entries_dd"],
            kill_switch_dd                = cfg.RISK_STATE_CONFIG["kill_switch_dd"],
            daily_heat_reduce             = cfg.RISK_STATE_CONFIG["daily_heat_reduce"],
            daily_heat_block              = cfg.RISK_STATE_CONFIG["daily_heat_block"],
            weekly_kill                   = cfg.RISK_STATE_CONFIG["weekly_kill"],
            recovery_dd                   = cfg.RISK_STATE_CONFIG["recovery_dd"],
            recovery_days                 = cfg.RISK_STATE_CONFIG["recovery_days"],
            allocation_mode               = _alloc_cfg.get("mode",          "inverse_vol"),
            allocation_lookback           = _alloc_cfg.get("lookback_days", 30),
            min_sharpe_to_trade           = _alloc_cfg.get("min_sharpe",    0.0),
            use_wfo_allocation            = _alloc_cfg.get("use_wfo_allocation", False),
        )
        orch = PortfolioOrchestrator.from_config(pc, total_capital=cfg.BALANCE)
        n    = len(active_configs)
        slice_per_strat = cfg.BALANCE / n
        print(
            f"  Portfolio  {n} Str\t{pc.allocation_mode}\t"
            f"{slice_per_strat:,.0f} USD\tKill {pc.kill_switch_dd:.0%}"
        )
    else:
        orch = None

    try:
        pipe = Pipeline(
            strategy_configs=active_configs,
            sim_config=sim,
            val_config=val,
            filter_settings=filter_settings,
            orchestrator=orch,
        )
        pipe.run(open_dashboard=not headless)
    except PipelineConfigError as e:
        _log.error("[CONFIG] %s", e)
        print(f"\nKonfigurationsfehler: {e}")
        print("Backtest abgebrochen.\n")
    except Exception as e:
        _log.critical("[PIPELINE] Unerwarteter Fehler: %s", e, exc_info=True)
        print(f"\n[CRITICAL] Unerwarteter Pipeline-Fehler: {e}")
        print("Backtest abgebrochen. Details in logs/errors.log\n")
        raise


def run_view():
    """Standalone wallet dashboard — loads the latest persisted run, no backtest."""
    try:
        cfg.LICENSE.validate()
    except LicenseError as e:
        msg = (
            "Kein Lizenzkey hinterlegt — Oberfläche nicht verfügbar."
            if str(e) == "missing"
            else "Ungültiger Lizenzkey — Oberfläche nicht verfügbar."
        )
        print(f"{_RED}  {msg}")
        print(f"  Einen Key kaufen: https://quantprojects.io/license{_RESET}\n")
        return

    from src.view.webviewer_v3 import VisualizerV3
    VisualizerV3(run_directory=None).show()


def main():
    load_dotenv(cfg.PROJECT_ROOT / ".env")
    _print_banner()

    # CLI-Logik: Wallet-Dashboard, Datenstatus oder Backtest?
    if len(sys.argv) > 1 and sys.argv[1] == "view":
        run_view()
        return

    if len(sys.argv) > 1 and sys.argv[1] == "data":
        from src.data.ingest import BinanceTickManager
        mgr = BinanceTickManager(base_dir=cfg.PROJECT_ROOT)
        if mgr.csv_root.exists() and mgr.list_tickers():
            mgr.sync_all(delete_after=True)
        mgr.status()
    else:
        # Neue CSVs in binance_csv/ automatisch verarbeiten
        from src.data.ingest import BinanceTickManager
        mgr = BinanceTickManager(base_dir=cfg.PROJECT_ROOT)
        if mgr.csv_root.exists() and mgr.list_tickers():
            print("Status: Neue CSV-Daten gefunden — verarbeite...")
            mgr.sync_all(delete_after=True)
            print()

        # Externe Marktdaten synchronisieren (Funding Rates, Hashrate, Difficulty)
        ext_cfg = cfg.EXTERNAL_DATA_CONFIG
        if ext_cfg and ext_cfg.get("sync_on_start", True):
            from src.data.external_fetcher import ExternalDataManager
            print("Status: Synchronisiere externe Marktdaten...")
            ExternalDataManager.sync_all(
                project_root=cfg.PROJECT_ROOT,
                active_strategies=cfg.ACTIVE_STRATEGIES,
                config=ext_cfg,
            )
            print()

        active_count = sum(1 for s in cfg.ACTIVE_STRATEGIES if s.get("active", False))
        print(f"\n  Backtest\t{active_count} Strategien\t{cfg.START_DATE[:10]} → {cfg.END_DATE[:10]}")
        headless = "--headless" in sys.argv
        run_pipeline(headless=headless)


if __name__ == "__main__":
    main()