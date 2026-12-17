from __future__ import annotations

import os
from types import SimpleNamespace

from src.core.pipeline.runner import Pipeline, _run_pipeline_task


class _FakePipeline:
    def __init__(self, fail_on: set[int] = frozenset()):
        self.fail_on = fail_on
        self.calls: list[int] = []

    def _run_asset(self, conf, raw_cache, processed_cache):
        self.calls.append(conf["idx"])
        if conf["idx"] in self.fail_on:
            raise RuntimeError(f"boom-{conf['idx']}")
        print(f"ran-{conf['idx']}")
        return SimpleNamespace(name=conf["display_name"])


def test_run_pipeline_task_takes_explicit_args_not_globals():
    pipe  = _FakePipeline()
    confs = [{"idx": 0, "display_name": "Strat0"}, {"idx": 1, "display_name": "Strat1"}]

    conf_idx, result, output, err = _run_pipeline_task(1, pipe, {}, {}, confs)

    assert conf_idx == 1
    assert result.name == "Strat1"
    assert "ran-1" in output
    assert err is None
    assert pipe.calls == [1]


def test_run_pipeline_task_captures_exception_without_raising():
    pipe  = _FakePipeline(fail_on={0})
    confs = [{"idx": 0, "display_name": "Strat0"}]

    conf_idx, result, output, err = _run_pipeline_task(0, pipe, {}, {}, confs)

    assert conf_idx == 0
    assert result is None
    assert isinstance(err, RuntimeError)
    assert "boom-0" in str(err)


def test_pipeline_init_computes_inner_worker_budget(monkeypatch):
    """4 active strategies on an 8-core machine -> inner budget = 2 per
    strategy (8 // 4), so WFO splits get real parallelism without
    oversubscribing alongside the 4 concurrently running strategy threads."""
    monkeypatch.setattr(os, "cpu_count", lambda: 8)

    from src.core.pipeline.config import SimulationConfig, ValidationConfig

    sim = SimulationConfig(balance=1000, risk_percent=0.01, entry_fee_rate=0.0,
                            exit_fee_rate=0.0, slippage=0.0, max_trade_candles=10,
                            max_leverage=1.0)
    val = ValidationConfig()
    confs = [{"display_name": f"S{i}", "assets": ["data/FAKE"]} for i in range(4)]

    # _validate_asset_paths() runs in __init__ and needs the path to exist —
    # point it at a real, harmless directory with no parquet files skipped
    # via monkeypatching the check itself, since we only care about the
    # worker-budget arithmetic here, not asset loading.
    monkeypatch.setattr(Pipeline, "_validate_asset_paths", lambda self: None)

    pipe = Pipeline(strategy_configs=confs, sim_config=sim, val_config=val,
                     filter_settings={"start_date": "2024-01-01", "end_date": "2024-01-02"})

    assert pipe._wfo_inner_workers == 2


def test_pipeline_passes_inner_worker_budget_to_validator(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    from src.core.pipeline.config import SimulationConfig, ValidationConfig

    sim = SimulationConfig(balance=1000, risk_percent=0.01, entry_fee_rate=0.0,
                            exit_fee_rate=0.0, slippage=0.0, max_trade_candles=10,
                            max_leverage=1.0)
    val = ValidationConfig()
    confs = [{"display_name": f"S{i}", "assets": ["data/FAKE"]} for i in range(2)]
    monkeypatch.setattr(Pipeline, "_validate_asset_paths", lambda self: None)

    pipe = Pipeline(strategy_configs=confs, sim_config=sim, val_config=val,
                     filter_settings={"start_date": "2024-01-01", "end_date": "2024-01-02"})

    assert pipe._validator._wfo_inner_workers == 4  # 8 cores // 2 strategies


def test_pipeline_completes_within_timeout_no_hang():
    """Runs the real backtest entry point against the currently configured
    active strategies, headless, with a hard wall-clock timeout. A fork/
    thread deadlock manifests as this test timing out, not as an exception
    — that's exactly the failure mode this test exists to catch.

    Uses sys.executable rather than a hardcoded "./venv/bin/python3" path
    so it works whether pytest itself is running from the main checkout or
    an isolated worktree (worktrees don't have their own venv/ — they share
    the main checkout's interpreter, which is what launched this test).
    Invoked as `-m src.Quant` rather than the bare script path `src/Quant.py`
    — running a script directly puts its own directory on sys.path, not the
    cwd, which breaks `from src...` imports; `-m` resolves them correctly."""
    import subprocess
    import sys as _sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [_sys.executable, "-m", "src.Quant", "--headless"],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=600,  # generous — this is a real backtest run, not a unit test
    )
    assert result.returncode == 0, (
        f"Pipeline exited {result.returncode}.\n"
        f"stdout tail:\n{result.stdout[-2000:]}\n"
        f"stderr tail:\n{result.stderr[-2000:]}"
    )
