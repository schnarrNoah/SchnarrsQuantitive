"""
Tests für src/core/fast_pipeline.py — Pfad-Validierung und Multi-Asset-Logik.
"""
from datetime import datetime

import pytest
import polars as pl
from pathlib import Path

from src.core.errors import PipelineConfigError
from src.core.pipeline.channel import ResultChannel
from src.core.pipeline.context import AssetContext
from src.core.pipeline.runner import Pipeline, _save_run_artifacts


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_pipeline(strategy_configs: list, monkeypatch, project_root: Path) -> Pipeline:
    """Erzeugt eine Pipeline-Instanz mit gepatchtem _project_root."""
    p = Pipeline.__new__(Pipeline)
    p.strategy_configs = strategy_configs
    p._project_root    = project_root
    return p


def _asset_dir(base: Path, name: str) -> str:
    """Erstellt ein Asset-Verzeichnis mit einer Dummy-Parquet-Datei."""
    d = base / name
    d.mkdir(parents=True)
    pl.DataFrame({"t": [1], "c": [100.0]}).write_parquet(d / "2024-01.parquet")
    return name


# ── Pfad-Validierung ─────────────────────────────────────────────────────────

def test_validate_primary_asset_missing(tmp_path):
    """PipelineConfigError wenn primary_asset-Verzeichnis nicht existiert."""
    configs = [{"display_name": "Test", "primary_asset": "data/MISSING"}]
    p = Pipeline.__new__(Pipeline)
    p.strategy_configs = configs
    p._project_root    = tmp_path

    with pytest.raises(PipelineConfigError, match="primary_asset"):
        p._validate_asset_paths()


def test_validate_primary_asset_no_parquet(tmp_path):
    """PipelineConfigError wenn Verzeichnis existiert aber keine .parquet-Dateien enthält."""
    (tmp_path / "data" / "EMPTY").mkdir(parents=True)
    configs = [{"display_name": "Test", "primary_asset": "data/EMPTY"}]
    p = Pipeline.__new__(Pipeline)
    p.strategy_configs = configs
    p._project_root    = tmp_path

    with pytest.raises(PipelineConfigError, match=r"\.parquet"):
        p._validate_asset_paths()


def test_validate_primary_asset_ok(tmp_path):
    """Keine Exception wenn primary_asset existiert und Parquet enthält."""
    rel = _asset_dir(tmp_path, "data/BTCUSDT")
    configs = [{"display_name": "Test", "primary_asset": rel}]
    p = Pipeline.__new__(Pipeline)
    p.strategy_configs = configs
    p._project_root    = tmp_path
    p._validate_asset_paths()   # darf keine Exception werfen


def test_validate_context_asset_missing(tmp_path):
    """PipelineConfigError wenn context_asset nicht existiert."""
    primary_rel = _asset_dir(tmp_path, "data/BTCUSDT")
    configs = [{
        "display_name": "Test",
        "primary_asset":  primary_rel,
        "context_assets": ["data/MISSING"],
    }]
    p = Pipeline.__new__(Pipeline)
    p.strategy_configs = configs
    p._project_root    = tmp_path

    with pytest.raises(PipelineConfigError, match="context_asset"):
        p._validate_asset_paths()


def test_validate_self_reference_context(tmp_path):
    """PipelineConfigError wenn context_asset identisch mit primary_asset ist."""
    rel = _asset_dir(tmp_path, "data/BTCUSDT")
    configs = [{
        "display_name":   "Test",
        "primary_asset":  rel,
        "context_assets": [rel],
    }]
    p = Pipeline.__new__(Pipeline)
    p.strategy_configs = configs
    p._project_root    = tmp_path

    with pytest.raises(PipelineConfigError, match="identisch"):
        p._validate_asset_paths()


def test_validate_multiple_assets_ok(tmp_path):
    """Zwei Strategien mit je eigenem primary_asset — keine Exception."""
    rel_btc = _asset_dir(tmp_path, "data/BTCUSDT")
    rel_eth = _asset_dir(tmp_path, "data/ETHUSDT")
    configs = [
        {"display_name": "BTC-Strat", "primary_asset": rel_btc},
        {"display_name": "ETH-Strat", "primary_asset": rel_eth},
    ]
    p = Pipeline.__new__(Pipeline)
    p.strategy_configs = configs
    p._project_root    = tmp_path
    p._validate_asset_paths()   # darf keine Exception werfen


# ── Context-Asset Column-Prefix ───────────────────────────────────────────────

def test_context_asset_ticker_prefix():
    """Spalten des Context-Assets werden korrekt mit Ticker-Prefix versehen."""
    rel    = "data/ETHUSDT"
    ticker = rel.split("/")[-1].lower()   # "ethusdt"
    ctx_df = pl.DataFrame({"t": [1, 2], "c": [1.0, 2.0], "delta": [0.1, -0.1]})

    rename = {col: f"{ticker}_{col}" for col in ctx_df.columns if col != "t"}
    result = ctx_df.rename(rename)

    assert "ethusdt_c"     in result.columns
    assert "ethusdt_delta" in result.columns
    assert "t"             in result.columns
    assert "c"         not in result.columns


def test_single_leg_ctx_pnl_col_matches_final_df(tmp_path, monkeypatch):
    """
    Regression pnl-Suffix-Bug: _run_asset setzt strat.pnl_col pro Leg
    suffixiert (pnl_<name>_<ticker>), restauriert danach den unsuffixierten
    Namen — im Single-Leg-Zweig zeigte ctx.strategy.pnl_col dadurch auf eine
    Spalte, die in ctx.final_df nicht existiert. Alle Viewer verwarfen die
    Strategie still (v1 crashte).
    """
    from datetime import datetime
    from src.simulation.interfaces import BacktestResult

    class _DummyStrategy:
        name = "DemoStrat"

        def __init__(self):
            self.initial_balance = 1000.0
            self.pnl_col   = f"pnl_{self.name.lower()}"
            self.trade_log = pl.DataFrame()

        def _setup_asset_properties(self, tickers):
            pass

        def get_lookback_periods(self):
            return []

        def run_strategy(self, df, filter_settings):
            # Engine-Verhalten: PnL landet unter dem AKTUELL gesetzten pnl_col
            eq = df.with_columns(pl.lit(1000.0).alias(self.pnl_col))
            return BacktestResult(equity_df=eq, trade_log=pl.DataFrame(),
                                  pnl_col=self.pnl_col)

    class _DummyLoader:
        def precompute_l2(self, strat, df, store, start, end):
            return df

    class _DummyValidator:
        def run(self, **kwargs):
            return {}

    df = pl.DataFrame({
        "t": pl.Series([datetime(2026, 1, 1), datetime(2026, 1, 2)],
                       dtype=pl.Datetime("us")),
        "c": [1.0, 2.0],
    })

    (tmp_path / "data" / "BTCUSDT").mkdir(parents=True)

    p = Pipeline.__new__(Pipeline)
    p.filter        = {"start_date": "2026-01-01", "end_date": "2026-01-02"}
    p._loader       = _DummyLoader()
    p._validator    = _DummyValidator()
    p._orchestrator = None
    p._project_root = tmp_path
    monkeypatch.setattr(Pipeline, "_build_strategies",
                        lambda self, conf: _DummyStrategy())

    ctx = p._run_asset(
        {"display_name": "Demo", "assets": ["data/BTCUSDT"]},
        raw_cache={"data/BTCUSDT": df},
        processed_cache={"data/BTCUSDT": df},
    )

    # Invariante: der pnl_col der Strategie muss im final_df existieren
    assert ctx.strategy.pnl_col in ctx.final_df.columns


def test_build_strategy_for_wfo_gets_leg_suffixed_pnl_col(tmp_path, monkeypatch):
    """
    Regression: WalkForwardOrchestrator/CPCVOrchestrator/SensitivityAnalyzer
    erhalten über den build_strategy()-Callback eine FRISCHE Strategie-Instanz
    (Default-Konstruktor -> unsuffixierter pnl_col). Sie keyen ihre internen
    Ergebnis-Dicts (oos_metrics, best_params, oos_equity, aggregated_params)
    über genau diesen pnl_col. Ohne Angleichung an den Leg-suffixierten Namen
    (den der Viewer und _run_sensitivity() zum Nachschlagen benutzen) laufen
    WFO-Ergebnisse unter dem falschen Key — Split-Analyse und WFO-gestützte
    Sensitivity-Baseline bleiben leer, obwohl die Daten existieren.
    """
    from datetime import datetime
    from src.simulation.interfaces import BacktestResult

    class _DummyStrategy:
        name = "DemoStrat"

        def __init__(self):
            self.initial_balance = 1000.0
            self.pnl_col   = f"pnl_{self.name.lower()}"
            self.trade_log = pl.DataFrame()

        def _setup_asset_properties(self, tickers):
            pass

        def get_lookback_periods(self):
            return []

        def run_strategy(self, df, filter_settings):
            eq = df.with_columns(pl.lit(1000.0).alias(self.pnl_col))
            return BacktestResult(equity_df=eq, trade_log=pl.DataFrame(),
                                  pnl_col=self.pnl_col)

    class _DummyLoader:
        def precompute_l2(self, strat, df, store, start, end):
            return df

    captured_build_strategy = {}

    class _DummyValidator:
        def run(self, **kwargs):
            captured_build_strategy["fn"] = kwargs["build_strategy"]
            captured_build_strategy["strat_pnl_col"] = kwargs["strat"].pnl_col
            return {}

    df = pl.DataFrame({
        "t": pl.Series([datetime(2026, 1, 1), datetime(2026, 1, 2)],
                       dtype=pl.Datetime("us")),
        "c": [1.0, 2.0],
    })

    (tmp_path / "data" / "BTCUSDT").mkdir(parents=True)

    p = Pipeline.__new__(Pipeline)
    p.filter        = {"start_date": "2026-01-01", "end_date": "2026-01-02"}
    p._loader       = _DummyLoader()
    p._validator    = _DummyValidator()
    p._orchestrator = None
    p._project_root = tmp_path
    monkeypatch.setattr(Pipeline, "_build_strategies",
                        lambda self, conf: _DummyStrategy())

    p._run_asset(
        {"display_name": "Demo", "assets": ["data/BTCUSDT"]},
        raw_cache={"data/BTCUSDT": df},
        processed_cache={"data/BTCUSDT": df},
    )

    fresh_for_wfo = captured_build_strategy["fn"]()
    assert fresh_for_wfo.pnl_col == captured_build_strategy["strat_pnl_col"]


def test_context_asset_forward_fill():
    """Context-Asset-Spalten werden nach Left-Join forward-gefüllt."""
    primary = pl.DataFrame({
        "t": [1, 2, 3, 4],
        "c": [100.0, 101.0, 102.0, 103.0],
    })
    ctx = pl.DataFrame({
        "t":           [1, 3],
        "ethusdt_ctx": [50.0, 52.0],
    })

    joined = primary.join(ctx, on="t", how="left")
    filled = joined.with_columns(pl.col("ethusdt_ctx").forward_fill())

    vals = filled["ethusdt_ctx"].to_list()
    # Row 2 (t=2) hat kein Match → forward_fill von Row 1 (50.0)
    assert vals[0] == 50.0
    assert vals[1] == 50.0   # forward_fill
    assert vals[2] == 52.0
    assert vals[3] == 52.0   # forward_fill


# ── Artifact-Save-Hook (_save_run_artifacts) ──────────────────────────────────

class _DummyStrategyForSave:
    """Minimal stand-in for a strategy object as required by collect_strats/make_strat_dict."""
    name = "SaveHookStrat"
    pnl_col = "pnl_savehookstrat"

    def __init__(self):
        self.trade_log = pl.DataFrame()


def _make_asset_context_for_save() -> AssetContext:
    df = pl.DataFrame({
        "t": pl.Series(
            [datetime(2026, 1, 1), datetime(2026, 1, 2), datetime(2026, 1, 3)],
            dtype=pl.Datetime("us"),
        ),
        "pnl_savehookstrat": [1000.0, 1010.0, 1005.0],
    })
    return AssetContext(
        ticker="BTCUSDT",
        strategy_name="SaveHookStrat",
        final_df=df,
        strategy=_DummyStrategyForSave(),
    )


def _make_channel_for_save() -> ResultChannel:
    channel = ResultChannel()
    channel.publish(_make_asset_context_for_save())
    channel.portfolio_validation = {"note": "portfolio ok"}
    channel.orchestrator_state = {"seed": 42}
    return channel


def test_save_run_artifacts_writes_manifest_and_strategy(tmp_path):
    """Happy path: hook persists exactly one run directory with the channel's data."""
    from src.view.result_store import load_manifest

    channel = _make_channel_for_save()
    results_root = tmp_path / "results"

    _save_run_artifacts(channel, results_root=results_root)

    run_dirs = list(results_root.iterdir())
    assert len(run_dirs) == 1
    manifest = load_manifest(run_directory=run_dirs[0])
    assert manifest["portfolio_validation"] == {"note": "portfolio ok"}
    assert manifest["orchestrator_state"] == {"seed": 42}
    assert [s["name"] for s in manifest["strategies"]] == ["SaveHookStrat"]


def test_save_run_artifacts_defaults_none_fields_to_empty_dict(tmp_path):
    """channel.portfolio_validation / orchestrator_state may be None — must not crash save_run."""
    from src.view.result_store import load_manifest

    channel = ResultChannel()
    channel.publish(_make_asset_context_for_save())
    channel.portfolio_validation = None
    channel.orchestrator_state = None
    results_root = tmp_path / "results"

    _save_run_artifacts(channel, results_root=results_root)

    run_dir = next(results_root.iterdir())
    manifest = load_manifest(run_directory=run_dir)
    assert manifest["portfolio_validation"] == {}
    assert manifest["orchestrator_state"] == {}


def test_save_run_artifacts_never_raises_on_internal_failure(tmp_path, monkeypatch):
    """Artifact-save failures must never propagate — run() must survive them."""
    import src.view.result_store as result_store_mod

    def _boom(*args, **kwargs):
        raise RuntimeError("disk on fire")

    # save_run is now imported lazily inside _save_run_artifacts (fixes the
    # core->view circular import), so there's no module-level symbol on
    # runner_mod to patch anymore — patch it at the source module instead.
    monkeypatch.setattr(result_store_mod, "save_run", _boom)
    channel = _make_channel_for_save()

    # Must not raise.
    _save_run_artifacts(channel, results_root=tmp_path / "results")


def test_save_run_artifacts_uses_default_results_root(tmp_path, monkeypatch):
    """Without an explicit results_root, the hook writes under ./results (CWD)."""
    monkeypatch.chdir(tmp_path)
    channel = _make_channel_for_save()

    _save_run_artifacts(channel)

    assert (tmp_path / "results").exists()
    assert len(list((tmp_path / "results").iterdir())) == 1


# ── Headless mode (Pipeline.run(open_dashboard=...)) ──────────────────────────

def _make_runnable_pipeline(monkeypatch, project_root: Path) -> Pipeline:
    """
    Builds a Pipeline instance whose heavy internals (asset loading, worker
    execution, JIT warmup) are stubbed out so run() can be exercised as a
    fast unit test. Runs sequentially since sys.platform == "darwin" makes
    Pipeline.run() take the non-parallel path (no real ProcessPoolExecutor).
    """
    conf = {
        "display_name": "HeadlessStrat",
        "class_name":   "Dummy",
        "module_name":  "dummy.module",
        "assets":       ["data/DUMMY"],
    }
    p = Pipeline.__new__(Pipeline)
    p.strategy_configs   = [conf]
    p.sim                = type("Sim", (), {"balance": 10_000.0})()
    p.val                = type("Val", (), {"portfolio_validation_config": None})()
    p.filter              = {"start_date": "2026-01-01", "end_date": "2026-01-02"}
    p._orchestrator       = None
    p._initial_allocs     = {"HeadlessStrat": 10_000.0}
    p.asset_results       = []
    p.portfolio_validation = None
    p._project_root        = project_root

    ctx = _make_asset_context_for_save()

    def _fake_load_single_asset(rel, start, end):
        return rel, "DUMMY", pl.DataFrame(), pl.DataFrame(), False

    p._loader = type("Loader", (), {
        "load_single_asset": staticmethod(_fake_load_single_asset),
    })()

    monkeypatch.setattr(Pipeline, "_run_asset", lambda self, conf, raw, proc: ctx)
    monkeypatch.setattr("src.simulation.warmup.warmup_jit", lambda: None)
    monkeypatch.setattr("src.indicators.momentum.clear_hurst_cache", lambda: None)
    # ResultFormatter.print_summary expects a fully-fledged strategy object
    # (trade_window etc.) — irrelevant to the open_dashboard gate under test.
    monkeypatch.setattr(
        "src.core.pipeline.formatter.ResultFormatter.print_summary",
        staticmethod(lambda *a, **kw: None),
    )
    return p


def test_run_with_open_dashboard_false_skips_visualize_but_saves_artifacts(monkeypatch, tmp_path):
    """open_dashboard=False must skip visualize() while _save_run_artifacts still runs."""
    import src.core.pipeline.runner as runner_mod

    p = _make_runnable_pipeline(monkeypatch, tmp_path)

    save_calls: list = []
    visualize_calls: list = []
    monkeypatch.setattr(runner_mod, "_save_run_artifacts", lambda channel: save_calls.append(channel))
    monkeypatch.setattr(Pipeline, "visualize", lambda self, channel: visualize_calls.append(channel))

    p.run(open_dashboard=False)

    assert len(save_calls) == 1
    assert visualize_calls == []


def test_run_with_open_dashboard_true_calls_visualize(monkeypatch, tmp_path):
    """Default behavior (open_dashboard=True) must still call visualize() — no regression."""
    import src.core.pipeline.runner as runner_mod

    p = _make_runnable_pipeline(monkeypatch, tmp_path)

    save_calls: list = []
    visualize_calls: list = []
    monkeypatch.setattr(runner_mod, "_save_run_artifacts", lambda channel: save_calls.append(channel))
    monkeypatch.setattr(Pipeline, "visualize", lambda self, channel: visualize_calls.append(channel))

    p.run(open_dashboard=True)

    assert len(save_calls) == 1
    assert len(visualize_calls) == 1
