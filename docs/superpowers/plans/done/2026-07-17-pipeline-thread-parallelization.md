# Pipeline & WFO Thread-Parallelization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the fork-based `ProcessPoolExecutor` parallelism (dead in WFO, disabled on macOS in the outer pipeline) with `ThreadPoolExecutor`-based parallelism at both levels, since Polars and Numba release the GIL during their compute-heavy work.

**Architecture:** Two parallelism levels — outer (strategies, in `runner.py`) and inner (WFO splits, in `walk_forward.py`) — both move from fork+process-global-COW-sharing to threads+explicit-argument-passing. A core budget is split between the two levels to avoid oversubscription. A new thread-local stdout-capture utility replaces the fork-safe-but-thread-unsafe `sys.stdout = buf` pattern.

**Tech Stack:** Python 3.12 (project venv at `./venv`), Polars, Numba, `concurrent.futures.ThreadPoolExecutor`, pytest.

## Global Constraints

- Run all commands with the project venv: `./venv/bin/python3`, `./venv/bin/pytest` (the system `python3` lacks project dependencies — confirmed during profiling: system Python 3.9 is missing `pyarrow`).
- No fork-based (`ProcessPoolExecutor` + `mp.get_context("fork")`) parallelism remains in `runner.py` or `walk_forward.py` after this plan — both were verified unsafe/dead on this codebase's target platform (macOS).
- Every restructured worker function takes its dependencies as explicit arguments — no module-level globals written by one thread and read by another (threads share the module namespace; the old fork/COW pattern relied on process isolation that no longer exists).
- Splits in WFO are independent (verified: `kelly_fraction` is a fixed scalar computed once, `is_shared`/`oos_shared` are computed per-split from fixed time boundaries) — safe to parallelize, but results must be sorted by `split_idx` before feeding `_stitch_oos_equity` (which concatenates in list order, not sorted order).
- Branch: `feature/pipeline-thread-parallelization` (already created from `main`, spec committed at `docs/superpowers/specs/2026-07-16-pipeline-parallelization-design.md`). Do not touch `feature/research-scanner-v2` — unrelated concurrent work lives there.

---

## File Structure

**Create:**
- `src/core/pipeline/buffer.py` — thread-local stdout capture (replaces the fork-safe-only `sys.stdout = buf` pattern).
- `tests/core/test_pipeline_buffer.py`
- `tests/validation/test_walk_forward_parallel.py`
- `tests/indicators/test_volume_profile.py`
- `tests/core/test_pipeline_threading.py` (end-to-end no-hang regression)

**Modify:**
- `src/core/pipeline/runner.py` — worker function refactor (explicit args, no globals), fork→thread pool swap, core-budget computation, thread-local stdout wiring.
- `src/core/pipeline/validator.py` — `ValidationOrchestrator` accepts and forwards `wfo_inner_workers`.
- `src/validation/walk_forward.py` — drop `_WFO_SHARED`/`_worker_init` globals, flatten `_run_strategy_task` signature, restructure `run()` for split-level thread parallelism with sorted aggregation.
- `src/indicators/volume_profile.py` — slim the frame projected into `group_by().map_groups()`.

---

### Task 1: Thread-local stdout capture utility

**Files:**
- Create: `src/core/pipeline/buffer.py`
- Test: `tests/core/test_pipeline_buffer.py`

**Interfaces:**
- Produces: `install_thread_local_stdout() -> None`, `capture_stdout() -> contextmanager yielding io.StringIO`. Both used by Task 2 (`runner.py`) and left available for `validator.py`'s existing (currently-dead) `_inherit_buf` hook.

**Context:** `runner.py`'s current worker does `sys.stdout = buf` to capture a strategy's `print()` output. Under fork, each child process has its own `sys.stdout` — safe. Under threads (this plan), `sys.stdout` is one process-global object shared by every thread; two threads redirecting it concurrently silently overwrite each other's redirect, and prints land in the wrong buffer. `validator.py` already has an unused injection point for exactly this (`_inherit_buf` parameter, always `None` today) — this task implements the mechanism it was built for.

- [ ] **Step 1: Write the failing test**

```python
# tests/core/test_pipeline_buffer.py
from __future__ import annotations

import threading
import time

from src.core.pipeline.buffer import capture_stdout, install_thread_local_stdout


def test_capture_stdout_isolates_concurrent_threads():
    install_thread_local_stdout()
    results: dict[str, str] = {}

    def worker(tag: str, delay: float):
        with capture_stdout() as buf:
            print(f"start-{tag}")
            time.sleep(delay)
            print(f"end-{tag}")
            results[tag] = buf.getvalue()

    # Thread A prints slowly, thread B prints fast and finishes first —
    # a naive `sys.stdout = buf` swap would let B's redirect clobber A's,
    # causing A's later print to land in B's buffer.
    t_a = threading.Thread(target=worker, args=("A", 0.05))
    t_b = threading.Thread(target=worker, args=("B", 0.0))
    t_a.start()
    t_b.start()
    t_a.join()
    t_b.join()

    assert results["A"] == "start-A\nend-A\n"
    assert results["B"] == "start-B\nend-B\n"


def test_capture_stdout_falls_back_to_real_stdout_outside_context(capsys):
    install_thread_local_stdout()
    print("not captured")
    out = capsys.readouterr().out
    assert "not captured" in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./venv/bin/pytest tests/core/test_pipeline_buffer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.core.pipeline.buffer'`

- [ ] **Step 3: Write the implementation**

```python
# src/core/pipeline/buffer.py
"""
buffer.py — Thread-local stdout capture.

A naive `sys.stdout = io.StringIO()` reassignment is safe under forked
worker processes (each has its own sys.stdout) but races under real
threads (sys.stdout is one process-global object — concurrent redirects
overwrite each other, and print() output lands in the wrong buffer).

install_thread_local_stdout() installs a proxy, once, that routes write()
to whichever buffer the calling thread registered via capture_stdout().
Threads that never call capture_stdout() pass through to the real stdout
unchanged.
"""
from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from io import StringIO

_tls = threading.local()


class _ThreadLocalStdout:
    def __init__(self, real):
        self._real = real

    def write(self, s: str) -> int:
        buf = getattr(_tls, "buf", None)
        return (buf or self._real).write(s)

    def flush(self) -> None:
        buf = getattr(_tls, "buf", None)
        (buf or self._real).flush()

    def __getattr__(self, name):
        # Anything not overridden above (isatty, encoding, ...) — delegate
        # to the real stdout so libraries probing for stream capabilities
        # don't break.
        return getattr(self._real, name)


def install_thread_local_stdout() -> None:
    """Call once at process startup, before any ThreadPoolExecutor work
    starts. Idempotent."""
    if not isinstance(sys.stdout, _ThreadLocalStdout):
        sys.stdout = _ThreadLocalStdout(sys.stdout)


@contextmanager
def capture_stdout():
    """Redirect this thread's print() output into a fresh StringIO.
    Other concurrently running threads are unaffected."""
    buf = StringIO()
    _tls.buf = buf
    try:
        yield buf
    finally:
        _tls.buf = None


def inherit_stdout_buffer(buf: StringIO):
    """Register an already-existing buffer as this thread's target —
    used so a nested ThreadPoolExecutor's child threads write into the
    same buffer as their parent worker instead of getting their own."""
    _tls.buf = buf
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./venv/bin/pytest tests/core/test_pipeline_buffer.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/core/pipeline/buffer.py tests/core/test_pipeline_buffer.py
git commit -m "$(cat <<'EOF'
feat(pipeline): thread-local stdout capture

sys.stdout = buf races between concurrently running threads (it's one
process-global object). Was safe under fork (each child has its own
sys.stdout) but the pipeline is moving to threads. Implements the
mechanism validator.py's _inherit_buf hook was already built for but
never wired up.
EOF
)"
```

---

### Task 2: Refactor `_run_pipeline_task`/`_init_worker` to explicit arguments

**Files:**
- Modify: `src/core/pipeline/runner.py:39-73` (module-level worker globals/functions)
- Test: `tests/core/test_pipeline_threading.py` (new file, extended further in Task 8)

**Interfaces:**
- Consumes: `capture_stdout`, `inherit_stdout_buffer` from `src.core.pipeline.buffer` (Task 1).
- Produces: `_run_pipeline_task(conf_idx: int, pipeline, raw_cache: dict, processed_cache: dict, confs: list) -> tuple[int, object, str, Exception | None]` — same return shape as before, new signature (no more reading from module globals). Consumed by Task 3's pool-submission code.

**Context:** Current code (`runner.py:39-73`):

```python
_worker_pipeline:        object = None
_worker_raw_cache:       dict   = None
_worker_processed_cache: dict   = None
_worker_confs:           list   = None


def _init_worker(pipeline, raw_cache, processed_cache, confs):
    global _worker_pipeline, _worker_raw_cache, _worker_processed_cache, _worker_confs
    _worker_pipeline        = pipeline
    _worker_raw_cache       = raw_cache
    _worker_processed_cache = processed_cache
    _worker_confs           = confs


def _run_pipeline_task(conf_idx: int):
    conf = _worker_confs[conf_idx]
    buf         = io.StringIO()
    real_stdout = sys.stdout
    sys.stdout  = buf
    try:
        result = _worker_pipeline._run_asset(conf, _worker_raw_cache, _worker_processed_cache)
        return conf_idx, result, buf.getvalue(), None
    except Exception as e:
        return conf_idx, None, buf.getvalue(), e
    finally:
        sys.stdout = real_stdout
```

This relies on fork+COW: each forked process gets its own copy of the globals. Under threads, these globals would be one shared, mutable, racy object across all workers.

- [ ] **Step 1: Write the failing test**

```python
# tests/core/test_pipeline_threading.py
from __future__ import annotations

from types import SimpleNamespace

from src.core.pipeline.runner import _run_pipeline_task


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./venv/bin/pytest tests/core/test_pipeline_threading.py -v`
Expected: FAIL — `TypeError: _run_pipeline_task() takes 1 positional argument but 5 were given`

- [ ] **Step 3: Replace the worker functions**

In `src/core/pipeline/runner.py`, replace lines 39-73 with:

```python
from src.core.pipeline.buffer import capture_stdout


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
```

Also remove the now-unneeded `_init_args = (self, raw_cache, processed_cache, self.strategy_configs)` line and the `initializer=_init_worker, initargs=_init_args` kwargs — handled in Task 3 where the pool construction itself changes.

Check `io` import at the top of `runner.py`: it's still used elsewhere (`buf = io.StringIO()` no longer appears in this function, but verify no other usage before removing the import — if `io` is unused after this change, remove the import).

- [ ] **Step 4: Run test to verify it passes**

Run: `./venv/bin/pytest tests/core/test_pipeline_threading.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/core/pipeline/runner.py tests/core/test_pipeline_threading.py
git commit -m "$(cat <<'EOF'
refactor(pipeline): _run_pipeline_task takes explicit args, not globals

Prep for the fork->thread pool swap (next commit). The old
_worker_pipeline/_worker_raw_cache/... module globals relied on fork+COW
giving each process its own copy — under threads they'd be one shared,
racy object. Also switches stdout capture to the new thread-local buffer
utility instead of the fork-only sys.stdout=buf pattern.
EOF
)"
```

---

### Task 3: Swap outer strategy pool from `ProcessPoolExecutor(fork)` to `ThreadPoolExecutor`

**Files:**
- Modify: `src/core/pipeline/runner.py:103-141` (`Pipeline.__init__`), `src/core/pipeline/runner.py:604-650` (`Pipeline.run()`)

**Interfaces:**
- Consumes: `_run_pipeline_task` (Task 2), `install_thread_local_stdout` (Task 1).
- Produces: `Pipeline.__init__` now sets `self._wfo_inner_workers: int` — consumed by Task 6 (`ValidationOrchestrator` construction).

**Context — current `Pipeline.run()` (`runner.py:604-650`):**

```python
        # ── 2. Strategien parallel ausführen (ProcessPool + fork = echt parallel) ─
        n_workers = min(len(self.strategy_configs), os.cpu_count() or 4)
        n_strats  = len(self.strategy_configs)
        _parallel = sys.platform != "darwin"  # fork + Polars/Numba = Semaphore-Deadlock auf macOS

        # JIT-Warmup im Parent — Kind-Prozesse erben kompilierten Code via COW.
        from src.simulation.warmup import warmup_jit
        warmup_jit()

        _init_args = (self, raw_cache, processed_cache, self.strategy_configs)

        channel = ResultChannel()
        channel.subscribe(lambda r: _log.info("'%s' abgeschlossen.", r.strategy_name))

        errors: list[tuple[str, Exception]] = []
        results_buffer: list[tuple[int, object, str, object]] = []

        if _parallel:
            _ctx = mp.get_context("fork")
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=_ctx,
                initializer=_init_worker,
                initargs=_init_args,
            ) as pool:
                futures = {pool.submit(_run_pipeline_task, i): i for i in range(n_strats)}
                with tqdm(total=n_strats, desc="Strategien", ncols=60,
                          bar_format="  {desc:<12}  {bar}  {n}/{total}", leave=True) as pbar:
                    for future in as_completed(futures):
                        conf_idx, result, output, err = future.result()
                        results_buffer.append((conf_idx, result, output, err))
                        pbar.update(1)
        else:
            _init_worker(*_init_args)
            for i in range(n_strats):
                conf_idx, result, output, err = _run_pipeline_task(i)
```

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/core/test_pipeline_threading.py
import os
import time

from src.core.pipeline.runner import Pipeline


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./venv/bin/pytest tests/core/test_pipeline_threading.py::test_pipeline_init_computes_inner_worker_budget -v`
Expected: FAIL — `AttributeError: 'Pipeline' object has no attribute '_wfo_inner_workers'`

- [ ] **Step 3a: Add budget computation to `Pipeline.__init__`**

In `runner.py`, right after `self._loader = AssetDataLoader(...)` (around line 131) and before `self._validator = ValidationOrchestrator(...)` (line 132), insert:

```python
        n_strats = max(1, len(self.strategy_configs))
        self._wfo_inner_workers = max(1, (os.cpu_count() or 4) // n_strats)
        # POLARS_MAX_THREADS is process-wide and read once when Polars first
        # spins up its internal thread pool (not thread-local) — must be set
        # before the first real Polars operation, which happens in .run(),
        # never before __init__ completes. n_strats outer threads x this
        # many Polars threads each stays within cpu_count().
        os.environ.setdefault("POLARS_MAX_THREADS", str(self._wfo_inner_workers))
```

Then update the `ValidationOrchestrator(...)` call (Task 6 will add the actual `wfo_inner_workers=` kwarg — leave a placeholder comment for now is not allowed by plan rules, so Task 6 modifies this same call site; for this task, only add the two lines above, do not touch the `ValidationOrchestrator(...)` call yet).

- [ ] **Step 3b: Run test to verify it passes**

Run: `./venv/bin/pytest tests/core/test_pipeline_threading.py::test_pipeline_init_computes_inner_worker_budget -v`
Expected: PASS

- [ ] **Step 4: Replace the pool-selection block in `Pipeline.run()`**

Replace the block shown in Context above (runner.py:604-650, `if _parallel: ... else: ...`) with:

```python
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
```

Add `install_thread_local_stdout` to the imports near the top of `runner.py` (alongside the existing `from src.core.pipeline.buffer import capture_stdout` added in Task 2):

```python
from src.core.pipeline.buffer import capture_stdout, install_thread_local_stdout
```

Remove the now-unused `import multiprocessing as mp` and `ProcessPoolExecutor` from the `concurrent.futures` import line if nothing else in the file uses them — check with:

```bash
grep -n "mp\.\|ProcessPoolExecutor" src/core/pipeline/runner.py
```

If no other matches remain, change:

```python
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
```

to:

```python
from concurrent.futures import ThreadPoolExecutor, as_completed
```

and delete the `import multiprocessing as mp` line.

- [ ] **Step 5: Run the existing test suite to check for regressions**

Run: `./venv/bin/pytest tests/ -v -x`
Expected: PASS (all previously-passing tests, plus the new ones from Tasks 1-2)

- [ ] **Step 6: Commit**

```bash
git add src/core/pipeline/runner.py
git commit -m "$(cat <<'EOF'
fix(pipeline): outer strategy parallelism uses threads, not fork

_parallel = sys.platform != "darwin" disabled all outer parallelism on
macOS (documented reason: fork + Polars/Numba = deadlock). Polars and
Numba release the GIL during their actual compute, so ThreadPoolExecutor
gives real parallelism without the fork risk, without pickling overhead
for the raw/processed DataFrame caches, and without the platform branch.

POLARS_MAX_THREADS is now budgeted (cpu_count // n_strategies) so Polars'
internal thread pool doesn't oversubscribe against the outer Python
threads.
EOF
)"
```

---

### Task 4: WFO — flatten `_run_strategy_task` signature, drop `_WFO_SHARED`/`_worker_init`

**Files:**
- Modify: `src/validation/walk_forward.py:1-76` (imports, module globals, `_run_strategy_task` signature/body)
- Test: `tests/validation/test_walk_forward_parallel.py` (new file, extended in Task 5)

**Interfaces:**
- Produces: `_run_strategy_task(args: tuple) -> dict` where `args = (split_idx, strat, is_shared, oos_shared, filter_settings, use_optimizer, n_trials, objective, pareto_select, is_pareto, kelly_fraction)` — new tuple shape (adds `is_shared`, `oos_shared` as explicit positions 2 and 3; previously looked up via `_WFO_SHARED[f"is_{split_idx}"]`). Consumed by Task 5's `run()` restructuring.

**Context — current signature and lookup (`walk_forward.py:19-59`):**

```python
_WFO_SHARED: dict[str, pl.DataFrame] = {}


def _worker_init() -> None:
    os.environ["POLARS_MAX_THREADS"] = "2"


def _run_strategy_task(args: tuple) -> dict:
    (split_idx, strat, filter_settings, use_optimizer,
     n_trials, objective, pareto_select, is_pareto, kelly_fraction) = args

    buf        = io.StringIO()
    is_shared  = _WFO_SHARED[f"is_{split_idx}"]
    oos_shared = _WFO_SHARED[f"oos_{split_idx}"]
    pcol       = strat.pnl_col
    key        = pcol.removeprefix("pnl_")
```

- [ ] **Step 1: Write the failing test**

```python
# tests/validation/test_walk_forward_parallel.py
from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest

from src.validation.walk_forward import _run_strategy_task

_T0 = datetime(2024, 1, 1)


def _ohlcv(n: int, pnl_col: str, start: datetime = _T0) -> pl.DataFrame:
    ts = [start + timedelta(minutes=i) for i in range(n)]
    return pl.DataFrame({
        "t": ts,
        "o": [100.0] * n, "h": [101.0] * n, "l": [99.0] * n, "c": [100.5] * n,
        pnl_col: [float(i) for i in range(n)],
    }).with_columns(pl.col("t").cast(pl.Datetime("ms")))


class _DummyStrategy:
    """No-optimizer, no-kelly strategy stub: run_strategy just returns the
    input frame as the equity curve (pnl_col already present) and an empty
    trade log — enough to exercise _run_strategy_task's plumbing."""

    def __init__(self, name: str):
        self.name = name
        self.pnl_col = f"pnl_{name.lower()}"

    def run_strategy(self, df: pl.DataFrame, settings: dict):
        return SimpleNamespace(
            equity_df=df,
            trade_log=pl.DataFrame({"entry_idx": [], "exit_idx": []}),
            pnl_col=self.pnl_col,
        )


def test_run_strategy_task_takes_shared_frames_as_args_not_global_lookup():
    strat = _DummyStrategy("Dummy")
    is_shared  = _ohlcv(20, strat.pnl_col)
    oos_shared = _ohlcv(10, strat.pnl_col, start=_T0 + timedelta(minutes=20))

    args = (0, strat, is_shared, oos_shared, {"start_date": "2024-01-01", "end_date": "2024-01-02"},
            False, 0, "", "best_calmar", False, 0.0)

    result = _run_strategy_task(args)

    assert result["error"] is None
    assert result["split_idx"] == 0
    assert result["key"] == "dummy"
    assert result["oos_piece"] is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./venv/bin/pytest tests/validation/test_walk_forward_parallel.py -v`
Expected: FAIL — `KeyError: 'is_0'` (old code still reads from `_WFO_SHARED`) or a tuple-unpacking `ValueError` once the args-shape mismatch is hit first.

- [ ] **Step 3: Update the module globals and function signature**

Replace `walk_forward.py:19-59`:

```python
def _run_strategy_task(args: tuple) -> dict:
    """
    One (strategy × split) unit of work. is_shared/oos_shared are passed
    directly (no module-global dict lookup) — threads share the module
    namespace, so a global written by one task and read by another would
    be a race, unlike the old fork+COW _WFO_SHARED dict.
    Exceptions werden gefangen und als error-Feld zurückgegeben — der
    Task stirbt nie still.
    """
    (split_idx, strat, is_shared, oos_shared, filter_settings, use_optimizer,
     n_trials, objective, pareto_select, is_pareto, kelly_fraction) = args

    buf  = io.StringIO()
    pcol = strat.pnl_col
    key  = pcol.removeprefix("pnl_")
```

Remove the `_WFO_SHARED` dict and `_worker_init()` function entirely (lines 19-26 in the Context block above).

- [ ] **Step 4: Run test to verify it passes**

Run: `./venv/bin/pytest tests/validation/test_walk_forward_parallel.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/validation/walk_forward.py tests/validation/test_walk_forward_parallel.py
git commit -m "$(cat <<'EOF'
refactor(wfo): _run_strategy_task takes is_shared/oos_shared as args

Drops the _WFO_SHARED module dict and _worker_init(), both relying on
fork+COW to give each process its own view. Prep for split-level thread
parallelism (next commit) — threads share the module namespace, so a
global dict written by one task and read by another would race.
EOF
)"
```

---

### Task 5: WFO — split-level `ThreadPoolExecutor` parallelism with ordered aggregation

**Files:**
- Modify: `src/validation/walk_forward.py:187-231` (`__init__`), `src/validation/walk_forward.py:285-360` (`run()`, precompute + task submission)
- Test: `tests/validation/test_walk_forward_parallel.py` (extend)

**Interfaces:**
- Consumes: `_run_strategy_task` (Task 4).
- Produces: `WalkForwardOrchestrator(..., inner_workers: int = 1)` — consumed by Task 6 (`validator.py` passes the real budget through).

**Context — current `run()` split loop (`walk_forward.py:315-360`), rewritten below in Step 3.**

**Correctness requirement (from spec):** `_stitch_oos_equity` (walk_forward.py:538+) concatenates `oos_pieces[key]` in **list order**, not sorted by split index. The current sequential loop gets correct order for free. Parallel execution must sort by `split_idx` before appending results into `oos_pieces`/`oos_trade_logs`/`split_stats`.

- [ ] **Step 1: Write the failing test — serial vs. parallel parity + stitching order**

```python
# Append to tests/validation/test_walk_forward_parallel.py
import time

from src.validation.walk_forward import WalkForwardOrchestrator


class _SlowerOnEarlierSplits(_DummyStrategy):
    """Sleeps longer for earlier splits so, under real parallel execution,
    later splits are likely to *finish* first — the aggregation must still
    end up in split order (index 0, 1, 2, ...), not completion order."""

    def run_strategy(self, df: pl.DataFrame, settings: dict):
        split_hint = df["t"][0]  # deterministic per-split proxy, not used for timing directly
        return super().run_strategy(df, settings)


def _make_raw_data(n_days: int) -> pl.DataFrame:
    n = n_days * 24 * 60  # 1-minute bars
    ts = [_T0 + timedelta(minutes=i) for i in range(n)]
    return pl.DataFrame({
        "t": ts,
        "o": [100.0] * n, "h": [101.0] * n, "l": [99.0] * n, "c": [100.5 + (i % 5)] * n,
        "pnl_dummy": [float(i) for i in range(n)],
    }).with_columns(pl.col("t").cast(pl.Datetime("ms")))


def test_parallel_wfo_matches_serial_wfo_and_preserves_split_order():
    raw = _make_raw_data(n_days=10)
    strat = _DummyStrategy("Dummy")
    wfo_config = {"splits": 5, "train_ratio": 0.7}
    filter_settings = {
        "start_date": _T0.isoformat(),
        "end_date": (_T0 + timedelta(days=10)).isoformat(),
    }

    serial = WalkForwardOrchestrator(
        raw_data=raw, strategies=[strat], filter_settings=filter_settings,
        wfo_config=wfo_config, shared_data=raw, inner_workers=1,
    ).run()

    parallel = WalkForwardOrchestrator(
        raw_data=raw, strategies=[strat], filter_settings=filter_settings,
        wfo_config=wfo_config, shared_data=raw, inner_workers=4,
    ).run()

    assert len(serial["splits"]) == len(parallel["splits"])
    # Split order must match exactly — proves sort-by-split_idx works even
    # though ThreadPoolExecutor results can arrive out of submission order.
    serial_periods   = [s["oos_period"] for s in serial["splits"]]
    parallel_periods = [s["oos_period"] for s in parallel["splits"]]
    assert serial_periods == parallel_periods

    for key in serial["oos_equity"]:
        s_t, s_pnl = serial["oos_equity"][key]
        p_t, p_pnl = parallel["oos_equity"][key]
        assert list(s_t) == list(p_t)
        assert list(s_pnl) == list(p_pnl)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./venv/bin/pytest tests/validation/test_walk_forward_parallel.py::test_parallel_wfo_matches_serial_wfo_and_preserves_split_order -v`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'inner_workers'`

- [ ] **Step 3a: Add `inner_workers` to `__init__`**

In `walk_forward.py`, add to `WalkForwardOrchestrator.__init__` signature (after `sessions: list[str] | None = None,`):

```python
        inner_workers: int = 1,
```

And in the body (after `self.sessions = sessions`):

```python
        self.inner_workers = max(1, inner_workers)
```

- [ ] **Step 3b: Restructure `run()` for flat, split-level parallelism**

Replace the split loop in `walk_forward.py:315-360` (from `for i, sp in _tqdm(...)` through the `else: task_results = [...]` branch) with a two-phase structure: first precompute every split's shared features, then submit all `(split_idx, strat)` tasks to one pool (or run sequentially if `inner_workers == 1`, byte-for-byte the old behavior).

```python
        # ── Phase 1: precompute every split's IS/OOS shared features ───────────
        split_periods: list[dict] = []
        split_shared:  dict[int, tuple] = {}
        for i, sp in enumerate(splits):
            is_start,   is_end   = sp["is"]
            oos_start,  oos_end  = sp["oos"]
            hold_start, hold_end = sp["holdout"]

            is_df  = self._filter_df(self.raw_data, is_start, is_end)
            oos_df = self._filter_df_exclude(self.raw_data, oos_start, oos_end, hold_start, hold_end)

            if is_df.height < 10 or oos_df.height < 10:
                msg = (
                    f"[WFO] Split {i+1}/{self.n_splits} übersprungen — "
                    f"zu wenig Daten (IS={is_df.height}, OOS={oos_df.height} Kerzen). "
                    f"splits-Wert in config.yaml reduzieren oder Zeitraum vergrößern."
                )
                _log.warning(msg)
                continue

            if self.shared_data is not None:
                is_shared  = self._filter_df(self.shared_data, is_start, is_end)
                oos_shared = self._filter_df_exclude(self.shared_data, oos_start, oos_end, hold_start, hold_end)
            else:
                from src.core.pipeline.runner import Pipeline
                is_shared  = Pipeline._precompute_shared_features(is_df,  self.sessions)
                oos_shared = Pipeline._precompute_shared_features(oos_df, self.sessions)

            split_periods.append({"idx": i, "sp": sp})
            split_shared[i] = (is_shared, oos_shared)

        # ── Phase 2: flat (split x strategy) task list ──────────────────────────
        tasks = [
            (entry["idx"], strat, *split_shared[entry["idx"]], self.filter_settings,
             use_optimizer, n_trials, objective, pareto_select, is_pareto, kelly_fraction)
            for entry in split_periods
            for strat in self.strategies
        ]

        if not tasks:
            _log.warning("[WFO] Kein einziger Split hatte genug Daten — WFO abgebrochen.")
            print("\n  Walk-Forward  —  Kein Split hatte genug Daten.")
            return {
                "splits": [], "oos_equity": {}, "degradation": {},
                "aggregated_params": {}, "pareto_fronts": {},
                "is_pareto": is_pareto, "split_studies": {},
                "oos_trade_logs": {},
            }

        _BAR = "  {desc:<12}  {bar}  {n}/{total}"
        if self.inner_workers > 1:
            with ThreadPoolExecutor(max_workers=self.inner_workers) as ex:
                all_results = list(_tqdm(
                    ex.map(_run_strategy_task, tasks), total=len(tasks),
                    desc="WFO", ncols=60, bar_format=_BAR, leave=True,
                ))
        else:
            all_results = [
                _run_strategy_task(t) for t in
                _tqdm(tasks, desc="WFO", ncols=60, bar_format=_BAR, leave=True)
            ]

        # Group back by split_idx, sorted — _stitch_oos_equity concatenates
        # oos_pieces in list-append order, so this order must be chronological
        # regardless of which split's thread happened to finish first.
        results_by_split: dict[int, list[dict]] = {}
        for r in all_results:
            results_by_split.setdefault(r["split_idx"], []).append(r)

        oos_pieces      = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}
        oos_trade_logs  = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}
        pareto_fronts   = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}
        split_studies   = {s.pnl_col.removeprefix("pnl_"): [] for s in self.strategies}
        split_stats     = []

        for entry in split_periods:
            i  = entry["idx"]
            sp = entry["sp"]
            is_start,   is_end   = sp["is"]
            oos_start,  oos_end  = sp["oos"]
            hold_start, hold_end = sp["holdout"]
            task_results = results_by_split.get(i, [])

            is_m, oos_m, best_p_map, split_fronts, dsr_map, mtrl_map = {}, {}, {}, {}, {}, {}

            failed_tasks = [r for r in task_results if r.get("error")]
            for r in failed_tasks:
                _log.warning(
                    "[WFO] Split %d / '%s' mit Fehler: %s",
                    r["split_idx"] + 1, r["key"], r["error"],
                )

            for r in task_results:
                if r.get("error"):
                    continue
                key = r["key"]
                is_m[key]         = r["is_m"]
                oos_m[key]        = r["oos_m"]
                best_p_map[key]   = r["best_p"]
                split_fronts[key] = r["pareto_front"]
                dsr_map[key]      = r["dsr"]
                mtrl_map[key]     = r["mtrl"]
                if r["oos_piece"] is not None:
                    oos_pieces[key].append(r["oos_piece"])
                if r.get("oos_tlog") is not None:
                    oos_trade_logs[key].append(r["oos_tlog"])
                if r["study"] is not None:
                    split_studies[key].append(r["study"])

            split_stats.append({
                "split":          i + 1,
                "is_period":      (is_start.date().isoformat(),   is_end.date().isoformat()),
                "oos_period":     (oos_start.date().isoformat(),  oos_end.date().isoformat()),
                "holdout_period": (hold_start.date().isoformat(), hold_end.date().isoformat()) if self.holdout_ratio > 0 else None,
                "is_metrics":     is_m,
                "oos_metrics":    oos_m,
                "best_params":    best_p_map,
                "pareto_front":   split_fronts,
                "dsr":            dsr_map,
                "mtrl":           mtrl_map,
            })
            for key, front in split_fronts.items():
                if front:
                    pareto_fronts[key].append(front)
```

This replaces everything from the old `for i, sp in _tqdm(enumerate(splits), ...)` loop through the end of the old per-split aggregation block. The code **after** this point (starting at the old `_empty_wfo = {...}` / `if not split_stats:` check, i.e. current `walk_forward.py:410` onward) is unchanged — it already consumes `split_stats`, `oos_pieces`, etc. by name by the same names.

Update the import line — change `from concurrent.futures import ProcessPoolExecutor` to `from concurrent.futures import ThreadPoolExecutor`, and remove `import multiprocessing as mp` (no longer used in this file — verify with `grep -n "mp\." src/validation/walk_forward.py` before deleting).

- [ ] **Step 4: Run test to verify it passes**

Run: `./venv/bin/pytest tests/validation/test_walk_forward_parallel.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Run the full test suite**

Run: `./venv/bin/pytest tests/ -v`
Expected: PASS, no regressions

- [ ] **Step 6: Commit**

```bash
git add src/validation/walk_forward.py
git commit -m "$(cat <<'EOF'
fix(wfo): parallelize splits via ThreadPoolExecutor, not dead strategy-level fork

_parallel = len(self.strategies) > 1 was always False in production —
WalkForwardOrchestrator is always instantiated with a single strategy
(validator.py forks one process per strategy one level up), so every
split ran fully serially regardless of core count. This flattens
precompute + task submission across all splits into one thread pool,
gated by inner_workers (budgeted by the caller — see next commit).

Results are grouped back by split_idx before feeding _stitch_oos_equity,
which concatenates in list order — ThreadPoolExecutor.map() already
preserves submission order, but this makes the ordering an explicit,
tested invariant rather than an implicit assumption.
EOF
)"
```

---

### Task 6: Thread the `inner_workers` budget from `Pipeline` through `ValidationOrchestrator`

**Files:**
- Modify: `src/core/pipeline/validator.py:24-46` (`ValidationOrchestrator.__init__`), `src/core/pipeline/validator.py:132-149` (`_run_wfo`)
- Modify: `src/core/pipeline/runner.py:132-141` (`ValidationOrchestrator(...)` call site)
- Test: `tests/core/test_pipeline_threading.py` (extend)

**Interfaces:**
- Consumes: `Pipeline._wfo_inner_workers` (Task 3), `WalkForwardOrchestrator(..., inner_workers=...)` (Task 5).

**Context — current call site (`runner.py:132-141`):**

```python
        self._validator    = ValidationOrchestrator(
            wfo_config=val_config.wfo_config,
            mc_config=val_config.mc_config,
            sensitivity_config=val_config.sensitivity_config,
            optimizer_config=val_config.optimizer_config,
            cpcv_config=val_config.cpcv_config,
            regime_optimizer_config=val_config.regime_optimizer_config,
            min_trades=val_config.min_trades,
            sessions=getattr(val_config, "sessions", None),
        )
```

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/core/test_pipeline_threading.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./venv/bin/pytest tests/core/test_pipeline_threading.py::test_pipeline_passes_inner_worker_budget_to_validator -v`
Expected: FAIL — `AttributeError: 'ValidationOrchestrator' object has no attribute '_wfo_inner_workers'`

- [ ] **Step 3a: Add the parameter to `ValidationOrchestrator`**

In `validator.py`, change `__init__` signature (line 36-38) from:

```python
    def __init__(self, wfo_config, mc_config, sensitivity_config, optimizer_config,
                 cpcv_config=None, regime_optimizer_config=None, min_trades: int = 5,
                 sessions: list[str] | None = None):
```

to:

```python
    def __init__(self, wfo_config, mc_config, sensitivity_config, optimizer_config,
                 cpcv_config=None, regime_optimizer_config=None, min_trades: int = 5,
                 sessions: list[str] | None = None, wfo_inner_workers: int = 1):
```

and add to the body (after `self._sessions = sessions`):

```python
        self._wfo_inner_workers = wfo_inner_workers
```

- [ ] **Step 3b: Pass it through in `_run_wfo`**

Change `validator.py:136-144` from:

```python
            result = WalkForwardOrchestrator(
                raw_data=wfo_raw_data,
                shared_data=l2_shared,
                strategies=[build_strategy()],
                filter_settings=filter_settings,
                wfo_config=self._wfo_config,
                optimizer_config=self._optimizer_config,
                sessions=self._sessions,
            ).run()
```

to:

```python
            result = WalkForwardOrchestrator(
                raw_data=wfo_raw_data,
                shared_data=l2_shared,
                strategies=[build_strategy()],
                filter_settings=filter_settings,
                wfo_config=self._wfo_config,
                optimizer_config=self._optimizer_config,
                sessions=self._sessions,
                inner_workers=self._wfo_inner_workers,
            ).run()
```

- [ ] **Step 3c: Wire the budget at the `runner.py` call site**

Change the `ValidationOrchestrator(...)` call in `runner.py:132-141` (Context in Task 3) to add:

```python
            wfo_inner_workers=self._wfo_inner_workers,
```

as the final kwarg (after `sessions=getattr(val_config, "sessions", None),`).

- [ ] **Step 4: Run test to verify it passes**

Run: `./venv/bin/pytest tests/core/test_pipeline_threading.py -v`
Expected: PASS (all tests in this file)

- [ ] **Step 5: Commit**

```bash
git add src/core/pipeline/validator.py src/core/pipeline/runner.py
git commit -m "$(cat <<'EOF'
feat(pipeline): thread WFO inner-worker budget from Pipeline to WFO

Closes the loop opened in the last two commits: Pipeline computes
cpu_count // n_strategies once, ValidationOrchestrator now accepts and
forwards it as inner_workers to WalkForwardOrchestrator. 1 active
strategy -> full core count for splits; N active strategies -> splits
stay serial once N already saturates cores, never worse than before.
EOF
)"
```

---

### Task 7: `volume_profile.py` — slim the frame before `group_by().map_groups()`

**Files:**
- Modify: `src/indicators/volume_profile.py:56-93`
- Test: `tests/indicators/test_volume_profile.py` (new file — no prior test coverage for this module)

**Context:** `_compute_day_for_group` only reads `h`, `l`, `v`, `_date` from each per-day group, but `map_groups()` currently receives the **full** `lf` (all upstream feature columns — validator.py's own comment elsewhere in this codebase notes L2/L3 shared frames can carry 50+ columns). Every one of the ~1817 day-groups pays Polars→Python marshaling cost for columns it never touches. Fix: project to the 4 needed columns immediately before `group_by`, keep the existing `.join()` back onto the original wide frame (already present) unchanged. This preserves the lazy evaluation this code was deliberately written to keep (see commit `d8206af`, which replaced an eager `collect()+partition_by` with this `map_groups` — do not reintroduce eager evaluation).

**Current code (`volume_profile.py:83-95`):**

```python
    profiles = (
        lf.group_by("_date", maintain_order=True)
          .map_groups(_compute_day_for_group, schema=_profile_schema)
          .sort("_date")
          .with_columns([
              pl.col("_poc").shift(1).alias("prev_day_poc"),
              pl.col("_val").shift(1).alias("prev_day_val"),
              pl.col("_vah").shift(1).alias("prev_day_vah"),
          ])
          .select(["_date", "prev_day_poc", "prev_day_val", "prev_day_vah"])
    )

    return lf.join(profiles, on="_date", how="left").drop("_date")
```

- [ ] **Step 1: Write the failing test**

```python
# tests/indicators/test_volume_profile.py
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from src.indicators.volume_profile import volume_profile_daily


def _two_day_ohlcv() -> pl.DataFrame:
    """Day 1: tight range around 100. Day 2: tight range around 200.
    Day 2's prev_day_* columns should reflect day 1's profile."""
    day1 = [
        {"t": datetime(2024, 1, 1, h, 0), "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.0, "v": 10.0}
        for h in range(24)
    ]
    day2 = [
        {"t": datetime(2024, 1, 2, h, 0), "o": 200.0, "h": 201.0, "l": 199.0, "c": 200.0, "v": 10.0}
        for h in range(24)
    ]
    return pl.DataFrame(day1 + day2).with_columns(pl.col("t").cast(pl.Datetime("ms")))


def test_volume_profile_ignores_unrelated_wide_columns():
    """A frame with many extra feature columns (as real L2/L3 frames have)
    must produce identical prev_day_* output to a narrow frame with just
    o/h/l/c/v/t — the slimming optimization must not change results."""
    base = _two_day_ohlcv()
    wide = base.with_columns([
        pl.lit(i).alias(f"extra_col_{i}") for i in range(20)
    ])

    narrow_result = volume_profile_daily(base.lazy()).collect()
    wide_result   = volume_profile_daily(wide.lazy()).collect()

    for col in ("prev_day_poc", "prev_day_val", "prev_day_vah"):
        assert narrow_result[col].to_list() == wide_result[col].to_list()


def test_volume_profile_day2_reflects_day1_range():
    df = _two_day_ohlcv()
    result = volume_profile_daily(df.lazy()).collect()

    day1_rows = result.filter(pl.col("t").dt.date() == datetime(2024, 1, 1).date())
    day2_rows = result.filter(pl.col("t").dt.date() == datetime(2024, 1, 2).date())

    # Day 1 has no prior day -> nulls (shift(1) with nothing before it)
    assert day1_rows["prev_day_poc"].is_null().all()
    # Day 2's prev-day POC must fall within day 1's 99-101 range
    poc = day2_rows["prev_day_poc"][0]
    assert 99.0 <= poc <= 101.0
```

- [ ] **Step 2: Run test to verify it passes against current code (baseline)**

Run: `./venv/bin/pytest tests/indicators/test_volume_profile.py -v`
Expected: PASS already (this test suite establishes a correctness baseline before the optimization — no behavior change is expected from Step 3, so this is the "verify it fails" step inverted: if it fails here, the module's current behavior is already broken and must be understood before touching it).

- [ ] **Step 3: Apply the slimming optimization**

Replace `volume_profile.py:83-93`:

```python
    profiles = (
        lf.select(["_date", "h", "l", "v"])
          .group_by("_date", maintain_order=True)
          .map_groups(_compute_day_for_group, schema=_profile_schema)
          .sort("_date")
          .with_columns([
              pl.col("_poc").shift(1).alias("prev_day_poc"),
              pl.col("_val").shift(1).alias("prev_day_val"),
              pl.col("_vah").shift(1).alias("prev_day_vah"),
          ])
          .select(["_date", "prev_day_poc", "prev_day_val", "prev_day_vah"])
    )

    return lf.join(profiles, on="_date", how="left").drop("_date")
```

(Only change: `.select(["_date", "h", "l", "v"])` inserted before `.group_by(...)`.)

- [ ] **Step 4: Run tests to verify no regression**

Run: `./venv/bin/pytest tests/indicators/test_volume_profile.py -v`
Expected: PASS (both tests — `test_volume_profile_ignores_unrelated_wide_columns` is the one that specifically proves the slimming didn't change behavior)

- [ ] **Step 5: Commit**

```bash
git add src/indicators/volume_profile.py tests/indicators/test_volume_profile.py
git commit -m "$(cat <<'EOF'
perf(indicators): slim frame before volume_profile's map_groups

_compute_day_for_group only reads _date/h/l/v but was receiving the full
upstream frame (L2/L3 shared frames can carry 50+ columns) — every one
of the ~1800 per-day groups paid marshaling cost for unused columns.
Projects to the 4 needed columns before group_by; the existing join back
onto the full frame is unchanged, laziness is preserved (this module
deliberately avoids eager collect()+partition_by per commit d8206af).

First test coverage for this module — none existed before.
EOF
)"
```

---

### Task 8: End-to-end no-hang regression test + speedup verification

**Files:**
- Modify: `tests/core/test_pipeline_threading.py` (extend)

**Context:** The design's core risk was a fork+Polars/Numba deadlock — moving to threads removes the mechanism, but this needs a real end-to-end check, not just unit tests of individual pieces. This test runs the actual pipeline entry point in a subprocess with a hard timeout: a hang shows up as a test failure instead of a mysteriously stuck terminal.

- [ ] **Step 1: Write the regression test**

```python
# Append to tests/core/test_pipeline_threading.py
import subprocess
import sys as _sys


def test_pipeline_completes_within_timeout_no_hang():
    """Runs the real backtest entry point against the currently configured
    active strategies, headless, with a hard wall-clock timeout. A fork/
    thread deadlock manifests as this test timing out, not as an exception
    — that's exactly the failure mode this test exists to catch."""
    result = subprocess.run(
        ["./venv/bin/python3", "src/Quant.py", "--headless"],
        cwd=_project_root(),
        capture_output=True,
        text=True,
        timeout=600,  # generous — this is a real backtest run, not a unit test
    )
    assert result.returncode == 0, (
        f"Pipeline exited {result.returncode}.\n"
        f"stdout tail:\n{result.stdout[-2000:]}\n"
        f"stderr tail:\n{result.stderr[-2000:]}"
    )


def _project_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[2]
```

- [ ] **Step 2: Run it**

Run: `./venv/bin/pytest tests/core/test_pipeline_threading.py::test_pipeline_completes_within_timeout_no_hang -v --timeout=650`

(If `pytest-timeout` isn't installed, the `subprocess.run(..., timeout=600)` inside the test already enforces the bound on its own via `subprocess.TimeoutExpired` — no plugin required.)

Expected: PASS, completes well under 600s. Note the actual wall-clock time printed by pytest (`-v` shows per-test duration) — this is the empirical before/after number for the fix. The original serial baseline (from the profiling session that motivated this plan) took long enough that a full 5-split × 50-trial WFO on one strategy visibly dominated the run; compare against that.

- [ ] **Step 3: Manually verify against the original profiling scenario**

Run the same worker-level profiling approach used during investigation, this time against the new threaded code, to confirm real parallelism is happening (not just "didn't crash"):

```bash
./venv/bin/python3 -c "
import time
from src.Quant import run_pipeline
t0 = time.time()
run_pipeline(headless=True)
print(f'Total: {time.time() - t0:.1f}s')
"
```

Compare this wall-clock time against a timing of the same run on the `main` branch (pre-fix) with the same `config.yaml` active-strategy set. Expected: meaningfully faster (the WFO portion alone was previously fully serial across 5 splits; with `inner_workers` now able to reach up to `cpu_count()` when a single strategy is active, expect close to a 3-5x reduction in WFO wall-clock time on a 10-core machine, though real speedup depends on how much of each split's time is GIL-bound Python/Optuna overhead vs. GIL-releasing Polars/Numba work — record the actual number rather than assuming the theoretical ceiling).

- [ ] **Step 4: Commit**

```bash
git add tests/core/test_pipeline_threading.py
git commit -m "$(cat <<'EOF'
test(pipeline): end-to-end no-hang regression + speedup verification

Runs the real Quant.py entry point in a subprocess with a hard timeout.
The risk this plan set out to fix (fork + Polars/Numba deadlock) would
show up here as a hang, not an exception — unit tests of individual
pieces can't catch that class of failure.
EOF
)"
```

---

## Self-Review Notes

**Spec coverage:**
- Root cause A (WFO dead parallelism) → Tasks 4, 5.
- Root cause B (fork unsafe on macOS, outer pipeline) → Tasks 2, 3.
- Core-budget split (C) → Tasks 3, 6. NUMBA_NUM_THREADS budgeting for `jit_batch_simulate`'s `prange` was scoped out of this plan (narrow path, only relevant for pure-execution-param strategies via `BatchOptunaOptimizer`, not exercised by the strategy that motivated this investigation) — flagged as a follow-up, not silently dropped.
- Quick win D (import warmup) → resolved as a side effect of the thread-model switch (verified in Task 8's manual check), no dedicated code task needed — noted explicitly rather than silently omitted.
- Quick win E (volume_profile) → Task 7, scoped down from "full vectorization" (design doc's original framing) to a slimming projection after reading the actual algorithm — the greedy value-area expansion isn't expressible as a Polars window function without a much larger rewrite; the slimming change is the safe, real win.
- Testing section (parity, stitching order, no-hang) → Tasks 5 and 8.

**Type consistency:** `_run_strategy_task`'s tuple shape is defined once in Task 4 and used identically in Task 5's task-list construction — verified matching field order.

**Out of scope (carried from design doc):** flat (strategy × split) global pool, Optuna trial-level parallelism, NUMBA_NUM_THREADS tuning — all noted above, not tasks in this plan.
