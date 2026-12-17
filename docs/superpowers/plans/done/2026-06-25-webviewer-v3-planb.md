# webviewer_v3 Plan B — Research Backend + Layout Rebuild

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend `webviewer_v3` with a full Research workflow (`SignalScanner`, `SignalRegistry`, BarStudy `Condition` support) and rebuild the v3 layout in the v2 visual style — Banner + Sidebar + Mode switcher + custom Tab strip — so PORTFOLIO mode is visually identical to v2 while RESEARCH and DEV modes get their own tab strips and sidebars.

**Architecture:**
- **Three modes** in the banner: `RESEARCH` (Kanban + Scanner + Registry), `DEV` (Editor + Config), `PORTFOLIO` (Analyse + Trades + Compare).
- Mode switches the visible Sidebar content and the Tab strip; main content is rendered per `(mode, tab)`.
- Research backend modules under `src/research/`: `bar_study.py` (modified to accept `Condition`), new `signal_scanner.py` + `signal_registry.py`.
- Scanner runs on a background thread; UI polls a Flask status endpoint via `dcc.Interval`.
- Registry persists validated cards as `signals/*.yaml`; Kanban state lives in `signals/board.json`.

**Tech Stack:** Dash, Flask (embedded), Polars, NumPy, PyYAML, Python `threading`, `dataclasses`.

## Global Constraints

- Python 3.11+
- All Dash component `id` values prefixed `v3-`. Research tab IDs additionally prefixed `v3-res-*` (e.g. `v3-res-board`, `v3-res-scan-start`, `v3-res-poll`).
- Dark theme colors are defined as a single constants block in every new module — no hardcoded color literals outside that block. Exact values:
  - `_C_BG     = "#0f0f0f"`
  - `_C_LINE   = "#2a2a2a"`
  - `_C_GRAY   = "#8a8a8a"`
  - `_C_GREEN  = "#4caf7d"`
  - `_C_TEXT   = "#cccccc"`
  - `_C_RED    = "#e05c5c"`
  - `_FONT     = "'JetBrains Mono', monospace"`
  - `_FS       = "14px"`
  - `_FS_SM    = "11px"`
- `webviewer_v2.py` must remain untouched.
- No new pip dependencies — PyYAML, NumPy, Polars, Dash, Flask are already present.
- PORTFOLIO mode must be visually identical to v2 (re-uses `ChartBuilder(self._strats).build_sidebar()` plus the existing v3 analyse/trades/compare layouts which already mirror v2).
- All Dash callbacks that touch cross-tab state must read from top-level `dcc.Store` components — no hidden state in tab layouts.
- `STRATEGY_DIR = Path("src/strategy")`, `SIGNALS_DIR = Path("signals")`, `CONFIG_PATH = Path("config.yaml")`.
- All YAML writes go through `yaml.safe_dump`; all reads through `yaml.safe_load`.
- Polars `Condition` extraction must use `isinstance(x, Condition)` from `src.signals.builder` — never duck-type on `_expr`.

---

## File Map

**Create:**
- `src/research/signal_scanner.py` — `SignalBlock`, `ScanResult`, `_bh_correct`, `_FEATURE_SETS`, `SignalScanner`
- `src/research/signal_registry.py` — `SignalCard`, `SignalRegistry`, `load_board`, `save_board`
- `src/view/api/research_api.py` — `set_scan_data`, `register_research_routes`, scan thread management
- `src/view/tabs/research.py` — `kanban_layout`, `scanner_layout`, `registry_layout`, `register_research_callbacks`
- `tests/test_signal_scanner.py`
- `tests/test_signal_registry.py`

**Modify:**
- `src/research/bar_study.py` — accept `Condition | pl.Expr` in `study()`, add `StudyResult.to_signal_card`
- `src/research/__init__.py` — export new public classes
- `src/view/webviewer_v3.py` — replace `dcc.Tabs` with v2-style Banner + Sidebar + Tab strip, add mode callbacks, register research API
- `src/view/tabs/editor.py` — remove the internal "STRATEGIES" file list panel (moves to Sidebar), move `v3-editor-file` + `v3-editor-new-mode` Stores to top-level layout
- `tests/test_bar_study.py` — add `Condition` input + `to_signal_card` tests

**Created at runtime (no commit):**
- `signals/board.json` — Kanban state, created on first board save
- `signals/<card_id>.yaml` — one file per validated signal card

---

### Task 1: BarStudy — accept Condition + `to_signal_card`

**Files:**
- Modify: `src/research/bar_study.py`
- Modify: `src/research/__init__.py`
- Modify: `tests/test_bar_study.py`

**Interfaces:**
- `BarStudy.study(condition: pl.Expr | Condition, ...)` — accepts both
- `StudyResult.to_signal_card(raw_expr: str, l4_hint: str, instrument: str, timeframe: str, p_corrected: float, status: str) -> dict`
- `src.research` exports: `BarStudy`, `StudyResult`, `HorizonStats`, `ICDecayResult`, `quick_study`

- [ ] **Step 1: Write failing tests for Condition input + to_signal_card**

Append to `tests/test_bar_study.py`:
```python
# ── Plan B Extensions ────────────────────────────────────────────────────────

from src.signals.builder import Condition


def test_study_accepts_condition():
    df = make_df_with_known_edge()
    bs = BarStudy(df)
    cond = Condition(pl.col("buy_vol") > pl.col("sell_vol") * 2.0)
    result = bs.study(condition=cond, label="cvd", horizons=[1, 3])
    assert result.n_signals > 0
    assert len(result.horizons) == 2


def test_study_accepts_plain_expr():
    df = make_df_with_known_edge()
    bs = BarStudy(df)
    expr = pl.col("buy_vol") > pl.col("sell_vol") * 2.0
    result = bs.study(condition=expr, label="cvd", horizons=[1, 3])
    assert result.n_signals > 0


def test_study_rejects_other_types():
    df = make_df_with_known_edge()
    bs = BarStudy(df)
    with pytest.raises(TypeError):
        bs.study(condition="buy_vol > sell_vol", label="bad")


def test_to_signal_card_shape():
    df = make_df_with_known_edge()
    bs = BarStudy(df)
    result = bs.study(
        condition=pl.col("buy_vol") > pl.col("sell_vol") * 2.0,
        label="CVD-Imbalance>2",
        horizons=[1, 3, 5],
    )
    card = result.to_signal_card(
        raw_expr="pl.col('buy_vol') > pl.col('sell_vol') * 2.0",
        l4_hint="asset.cvd_imbalance(2.0)",
        instrument="BTCUSDT",
        timeframe="1m",
        p_corrected=0.012,
        status="PASS",
    )
    assert card["label"] == "CVD-Imbalance>2"
    assert card["instrument"] == "BTCUSDT"
    assert card["timeframe"] == "1m"
    assert card["raw_expr"] == "pl.col('buy_vol') > pl.col('sell_vol') * 2.0"
    assert card["l4_hint"] == "asset.cvd_imbalance(2.0)"
    assert card["p_corrected"] == 0.012
    assert card["status"] == "PASS"
    assert card["n_signals"] == result.n_signals
    assert "horizons" in card
    assert isinstance(card["horizons"], list)
    assert len(card["horizons"]) == 3
    assert card["horizons"][0]["n_bars"] == 1
    assert "ic" in card["horizons"][0]
    assert "p_value" in card["horizons"][0]
```

- [ ] **Step 2: Run failing tests**

```bash
pytest tests/test_bar_study.py -v -k "condition or signal_card"
```

Expected: 4 failures (`TypeError` not raised, `to_signal_card` missing).

- [ ] **Step 3: Add `_unwrap` helper + update `study()`**

In `src/research/bar_study.py`, replace the `study(...)` signature region. Just above the `class BarStudy` definition (around line 120, after the `ICDecayResult` dataclass), add:

```python
def _unwrap(condition):
    """Accept Condition (from src.signals.builder) or raw pl.Expr; return pl.Expr."""
    from src.signals.builder import Condition as _C
    if isinstance(condition, _C):
        return condition._expr
    if isinstance(condition, pl.Expr):
        return condition
    raise TypeError(
        f"Expected pl.Expr or Condition, got {type(condition).__name__}"
    )
```

Update the `study` method signature and body. Find:
```python
    def study(
        self,
        condition: pl.Expr,
        label: str = "Signal",
        ...
    ) -> StudyResult:
        ...
        mask = self._eval_condition(condition)
```
and replace with:
```python
    def study(
        self,
        condition,  # pl.Expr | Condition
        label: str = "Signal",
        horizons: Sequence[int] = (1, 3, 5, 10, 20),
        segment_by: str | None = None,
    ) -> StudyResult:
        expr = _unwrap(condition)
        mask = self._eval_condition(expr)
```

- [ ] **Step 4: Add `StudyResult.to_signal_card`**

Inside the `@dataclass` block for `StudyResult` (right after `is_significant`), append:
```python
    def to_signal_card(
        self,
        raw_expr: str,
        l4_hint: str,
        instrument: str,
        timeframe: str,
        p_corrected: float,
        status: str,
    ) -> dict:
        """Serialize this StudyResult as a registry YAML dict."""
        return {
            "label":       self.label,
            "instrument":  instrument,
            "timeframe":   timeframe,
            "raw_expr":    raw_expr,
            "l4_hint":     l4_hint,
            "p_corrected": float(p_corrected),
            "status":      status,
            "n_total":     int(self.n_total),
            "n_signals":   int(self.n_signals),
            "signal_rate": float(self.signal_rate),
            "horizons": [
                {
                    "n_bars":   int(h.n_bars),
                    "n":        int(h.n),
                    "mean_ret": float(h.mean_ret),
                    "std_ret":  float(h.std_ret),
                    "t_stat":   float(h.t_stat),
                    "p_value":  float(h.p_value),
                    "win_rate": float(h.win_rate),
                    "ic":       float(h.ic),
                }
                for h in self.horizons
            ],
        }
```

- [ ] **Step 5: Export from `src/research/__init__.py`**

Replace contents of `src/research/__init__.py`:
```python
"""Research package — pre-strategy hypothesis validation."""
from src.research.bar_study import (
    BarStudy,
    HorizonStats,
    StudyResult,
    ICDecayResult,
    quick_study,
)

__all__ = [
    "BarStudy",
    "HorizonStats",
    "StudyResult",
    "ICDecayResult",
    "quick_study",
]
```

- [ ] **Step 6: Run tests — verify pass**

```bash
pytest tests/test_bar_study.py -v
```

Expected: all tests PASS (existing + 4 new).

- [ ] **Step 7: Commit**

```bash
git add src/research/bar_study.py src/research/__init__.py tests/test_bar_study.py
git commit -m "feat(research): BarStudy accepts Condition + StudyResult.to_signal_card()"
```

---

### Task 2: SignalScanner — block sweep with BH-FDR correction

**Files:**
- Create: `src/research/signal_scanner.py`
- Create: `tests/test_signal_scanner.py`

**Interfaces:**
- `SignalBlock(label: str, expr: pl.Expr, group: str, l4_hint: str = "")` — frozen dataclass
- `ScanResult(label, block_labels, raw_expr, l4_hint, study_result, p_corrected, passed)` — dataclass
- `_bh_correct(p_values: list[float], alpha: float) -> list[float]`
- `_FEATURE_SETS: dict[str, list[SignalBlock]]`
- `SignalScanner(df, feature_sets=("orderflow", "sessions"), combine=1, alpha=0.05, horizons=(1,3,5,10,20), peak_horizon=3)`
  - `.scan(progress: callable | None = None) -> list[ScanResult]`
  - `.add_block(block)`, `.add_template(label, expr, group, l4_hint)`, `.add_feature_set(name)`
  - `.to_registry(registry, instrument: str, timeframe: str) -> int` — appends passing results, returns count

- [ ] **Step 1: Write failing tests**

Create `tests/test_signal_scanner.py`:
```python
"""Tests for src/research/signal_scanner.py"""
from datetime import datetime, timedelta
import numpy as np
import polars as pl
import pytest

from src.research.signal_scanner import (
    SignalBlock,
    ScanResult,
    SignalScanner,
    _bh_correct,
    _FEATURE_SETS,
)


def make_df(n: int = 800, seed: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = datetime(2024, 1, 1)
    prices = 100.0 * np.cumprod(1 + rng.normal(0.0001, 0.001, n))
    return pl.DataFrame({
        "t":        [t0 + timedelta(minutes=i) for i in range(n)],
        "o":        prices * 0.999,
        "h":        prices * 1.001,
        "l":        prices * 0.998,
        "c":        prices,
        "v":        rng.uniform(20, 200, n),
        "buy_vol":  rng.uniform(10, 100, n),
        "sell_vol": rng.uniform(10, 100, n),
    })


def test_bh_correct_basic():
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.276]
    adj = _bh_correct(p, alpha=0.05)
    assert len(adj) == 10
    assert all(0 <= x <= 1 for x in adj)
    # Smallest p should remain smallest after BH
    assert adj.index(min(adj)) == 0


def test_bh_correct_empty():
    assert _bh_correct([], alpha=0.05) == []


def test_feature_sets_keys():
    assert set(_FEATURE_SETS.keys()) == {
        "orderflow", "sessions", "price_structure", "volatility"
    }
    for blocks in _FEATURE_SETS.values():
        assert all(isinstance(b, SignalBlock) for b in blocks)
        assert all(b.label and b.group for b in blocks)


def test_scanner_combine_1():
    df = make_df()
    scanner = SignalScanner(
        df, feature_sets=("orderflow",), combine=1, alpha=0.05, horizons=[1, 3, 5]
    )
    results = scanner.scan()
    assert len(results) == len(_FEATURE_SETS["orderflow"])
    assert all(isinstance(r, ScanResult) for r in results)
    assert all(0 <= r.p_corrected <= 1 for r in results)


def test_scanner_combine_2_cross_group_only():
    df = make_df()
    scanner = SignalScanner(
        df, feature_sets=("orderflow", "sessions"), combine=2, horizons=[1, 3, 5]
    )
    results = scanner.scan()
    # combine=2 with cross-group filter: only orderflow x sessions pairs
    of = len(_FEATURE_SETS["orderflow"])
    se = len(_FEATURE_SETS["sessions"])
    assert len(results) == of * se
    for r in results:
        assert len(r.block_labels) == 2


def test_scanner_progress_callback():
    df = make_df()
    progress_calls = []
    scanner = SignalScanner(
        df, feature_sets=("orderflow",), combine=1, horizons=[1, 3]
    )
    scanner.scan(progress=lambda done, total, result: progress_calls.append((done, total)))
    assert len(progress_calls) == len(_FEATURE_SETS["orderflow"])
    assert progress_calls[-1][0] == progress_calls[-1][1]


def test_scanner_add_block():
    df = make_df()
    scanner = SignalScanner(df, feature_sets=(), combine=1, horizons=[1])
    scanner.add_block(SignalBlock(
        "custom", pl.col("c") > pl.col("o"), "user", ""
    ))
    results = scanner.scan()
    assert len(results) == 1
    assert results[0].block_labels == ["custom"]


def test_scanner_to_registry(tmp_path, monkeypatch):
    import src.research.signal_registry as sr
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)

    df = make_df()
    scanner = SignalScanner(df, feature_sets=("orderflow",), combine=1, horizons=[1, 3])
    reg = sr.SignalRegistry()
    scanner.scan()
    count = scanner.to_registry(reg, instrument="BTCUSDT", timeframe="1m")
    assert count >= 0
    assert count <= len(_FEATURE_SETS["orderflow"])
```

- [ ] **Step 2: Run failing tests**

```bash
pytest tests/test_signal_scanner.py -v
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement `signal_scanner.py`**

Create `src/research/signal_scanner.py`:
```python
"""
SignalScanner — sweeps blocks of pl.Expr feature definitions against a
DataFrame, calls BarStudy.study() per block (or combined pair), applies
Benjamini-Hochberg FDR correction across all p-values, and reports
which signals survive at α.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Iterable

import numpy as np
import polars as pl

from src.research.bar_study import BarStudy, StudyResult


# ── Datenstrukturen ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SignalBlock:
    label:   str
    expr:    pl.Expr
    group:   str
    l4_hint: str = ""


@dataclass
class ScanResult:
    label:        str
    block_labels: list[str]
    raw_expr:     str
    l4_hint:      str
    study_result: StudyResult
    p_corrected:  float
    passed:       bool


# ── BH-FDR correction ────────────────────────────────────────────────────────

def _bh_correct(p_values: list[float], alpha: float) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted p-values, same order as input."""
    n = len(p_values)
    if n == 0:
        return []
    arr = np.asarray(p_values, dtype=float)
    order = np.argsort(arr)
    ranked = arr[order]
    adjusted = np.minimum.accumulate(
        (ranked * n / np.arange(1, n + 1))[::-1]
    )[::-1]
    out = np.empty(n)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out.tolist()


# ── Predefined feature sets ──────────────────────────────────────────────────

_FEATURE_SETS: dict[str, list[SignalBlock]] = {
    "orderflow": [
        SignalBlock("CVD-Ratio>1.5",
                    pl.col("buy_vol") > pl.col("sell_vol") * 1.5,
                    "orderflow", "asset.cvd_imbalance(1.5)"),
        SignalBlock("CVD-Ratio>2.0",
                    pl.col("buy_vol") > pl.col("sell_vol") * 2.0,
                    "orderflow", "asset.cvd_imbalance(2.0)"),
        SignalBlock("CVD-Ratio>2.5",
                    pl.col("buy_vol") > pl.col("sell_vol") * 2.5,
                    "orderflow", "asset.cvd_imbalance(2.5)"),
        SignalBlock("Net-Buy-Vol",
                    (pl.col("buy_vol") - pl.col("sell_vol")) > 0,
                    "orderflow", "asset.cvd_rising()"),
    ],
    "sessions": [
        SignalBlock("London-Active",
                    (pl.col("t").dt.hour() >= 8) & (pl.col("t").dt.hour() < 16),
                    "sessions", 'Session("lo").is_active()'),
        SignalBlock("NY-Active",
                    (pl.col("t").dt.hour() >= 13) & (pl.col("t").dt.hour() < 21),
                    "sessions", 'Session("ny").is_active()'),
        SignalBlock("Asia-Active",
                    (pl.col("t").dt.hour() >= 0) & (pl.col("t").dt.hour() < 8),
                    "sessions", 'Session("as").is_active()'),
    ],
    "price_structure": [
        SignalBlock("Bullish-Candle",
                    pl.col("c") > pl.col("o"),
                    "price_structure", "asset.is_bullish()"),
        SignalBlock("Bearish-Candle",
                    pl.col("c") < pl.col("o"),
                    "price_structure", "asset.is_bearish()"),
        SignalBlock("Upper-Wick",
                    (pl.col("h") - pl.col("c")) > (pl.col("c") - pl.col("l")),
                    "price_structure", ""),
    ],
    "volatility": [
        SignalBlock("Wide-Body",
                    (pl.col("c") - pl.col("o")).abs() > (pl.col("h") - pl.col("l")) * 0.5,
                    "volatility", ""),
        SignalBlock("Narrow-Body",
                    (pl.col("c") - pl.col("o")).abs() < (pl.col("h") - pl.col("l")) * 0.3,
                    "volatility", ""),
    ],
}


# ── Scanner ──────────────────────────────────────────────────────────────────

class SignalScanner:
    def __init__(
        self,
        df: pl.DataFrame,
        feature_sets: Iterable[str] = ("orderflow", "sessions"),
        combine: int = 1,
        alpha: float = 0.05,
        horizons: Iterable[int] = (1, 3, 5, 10, 20),
        peak_horizon: int = 3,
    ):
        if combine not in (1, 2):
            raise ValueError("combine must be 1 or 2")
        self._df           = df
        self._study        = BarStudy(df)
        self._combine      = combine
        self._alpha        = float(alpha)
        self._horizons     = list(horizons)
        self._peak_horizon = int(peak_horizon)
        self._blocks: list[SignalBlock] = []
        for name in feature_sets:
            self.add_feature_set(name)
        self._results: list[ScanResult] = []

    # ── Block management ─────────────────────────────────────────────────────

    def add_block(self, block: SignalBlock) -> None:
        self._blocks.append(block)

    def add_template(self, label: str, expr: pl.Expr, group: str, l4_hint: str = "") -> None:
        self.add_block(SignalBlock(label, expr, group, l4_hint))

    def add_feature_set(self, name: str) -> None:
        if name not in _FEATURE_SETS:
            raise KeyError(f"Unknown feature set: {name!r}")
        for b in _FEATURE_SETS[name]:
            self._blocks.append(b)

    # ── Scan ─────────────────────────────────────────────────────────────────

    def _pairs(self) -> list[tuple[SignalBlock, ...]]:
        if self._combine == 1:
            return [(b,) for b in self._blocks]
        # combine=2: cross-group only (skip same-group pairs to avoid trivial overlaps)
        pairs = []
        for a, b in product(self._blocks, self._blocks):
            if a.label >= b.label:           # uniqueness — alphabetic ordering
                continue
            if a.group == b.group:           # skip same-group pairs
                continue
            pairs.append((a, b))
        return pairs

    def scan(
        self,
        progress: Callable[[int, int, ScanResult], None] | None = None,
    ) -> list[ScanResult]:
        pairs = self._pairs()
        total = len(pairs)
        raw: list[tuple[ScanResult, float]] = []

        for i, combo in enumerate(pairs, start=1):
            label = " + ".join(b.label for b in combo)
            expr  = combo[0].expr
            for b in combo[1:]:
                expr = expr & b.expr
            l4_hint = " AND ".join(b.l4_hint for b in combo if b.l4_hint)
            raw_expr = " & ".join(f"({b.label})" for b in combo)

            sr = self._study.study(
                condition=expr, label=label, horizons=self._horizons
            )
            # Pick peak-horizon p-value as the test statistic
            p_raw = next(
                (h.p_value for h in sr.horizons if h.n_bars == self._peak_horizon),
                1.0,
            )
            result = ScanResult(
                label        = label,
                block_labels = [b.label for b in combo],
                raw_expr     = raw_expr,
                l4_hint      = l4_hint,
                study_result = sr,
                p_corrected  = 1.0,   # filled after BH below
                passed       = False,
            )
            raw.append((result, p_raw))
            if progress is not None:
                progress(i, total, result)

        # BH-FDR correction across the full sweep
        adjusted = _bh_correct([p for _, p in raw], alpha=self._alpha)
        for (result, _), p_adj in zip(raw, adjusted):
            ev_pos = any(
                h.n_bars == self._peak_horizon and h.mean_ret > 0
                for h in result.study_result.horizons
            )
            result.p_corrected = float(p_adj)
            result.passed      = bool(p_adj < self._alpha and ev_pos)

        self._results = [r for r, _ in raw]
        return self._results

    # ── Registry export ──────────────────────────────────────────────────────

    def to_registry(self, registry, instrument: str, timeframe: str) -> int:
        from src.research.signal_registry import SignalCard
        n = 0
        for r in self._results:
            if not r.passed:
                continue
            card = SignalCard.from_dict(r.study_result.to_signal_card(
                raw_expr    = r.raw_expr,
                l4_hint     = r.l4_hint,
                instrument  = instrument,
                timeframe   = timeframe,
                p_corrected = r.p_corrected,
                status      = "PASS",
            ))
            registry.add(card)
            n += 1
        return n
```

- [ ] **Step 4: Run tests — verify pass**

```bash
pytest tests/test_signal_scanner.py -v
```

Expected: all 8 tests PASS. (The `to_registry` test imports `SignalRegistry` which doesn't exist yet — it will FAIL with `ImportError`. Mark it `xfail` for now with a `# noqa` or skip it; remove the skip after Task 3.)

Adjust if needed: change `test_scanner_to_registry` to use `pytest.importorskip("src.research.signal_registry")` for now.

- [ ] **Step 5: Commit**

```bash
git add src/research/signal_scanner.py tests/test_signal_scanner.py
git commit -m "feat(research): SignalScanner with BH-FDR correction and 4 feature sets"
```

---

### Task 3: SignalRegistry + Board

**Files:**
- Create: `src/research/signal_registry.py`
- Create: `tests/test_signal_registry.py`
- Modify: `src/research/__init__.py` — export `SignalCard`, `SignalRegistry`, `load_board`, `save_board`

**Interfaces:**
- `SignalCard` dataclass with `from_dict`, `to_dict`, `card_id` property
- `SignalRegistry`:
  - `.add(card) -> None` (writes `signals/<card_id>.yaml`)
  - `.list() -> list[SignalCard]` (reads all yaml files)
  - `.get(card_id) -> SignalCard | None`
  - `.delete(card_id) -> bool`
- `load_board() -> dict` — reads `signals/board.json` (creates default if missing)
- `save_board(board: dict) -> None` — writes to `signals/board.json`

- [ ] **Step 1: Write failing tests**

Create `tests/test_signal_registry.py`:
```python
"""Tests for src/research/signal_registry.py"""
import json
import yaml
import pytest

import src.research.signal_registry as sr
from src.research.signal_registry import (
    SignalCard,
    SignalRegistry,
    load_board,
    save_board,
)


def _sample_dict():
    return {
        "label":       "CVD-Ratio>2.0",
        "instrument":  "BTCUSDT",
        "timeframe":   "1m",
        "raw_expr":    "pl.col('buy_vol') > pl.col('sell_vol') * 2.0",
        "l4_hint":     "asset.cvd_imbalance(2.0)",
        "p_corrected": 0.012,
        "status":      "PASS",
        "n_total":     1000,
        "n_signals":   142,
        "signal_rate": 0.142,
        "horizons": [
            {"n_bars": 1, "n": 142, "mean_ret": 0.0008, "std_ret": 0.001,
             "t_stat": 9.5, "p_value": 0.0001, "win_rate": 0.58, "ic": 0.12},
            {"n_bars": 3, "n": 140, "mean_ret": 0.0011, "std_ret": 0.0014,
             "t_stat": 9.3, "p_value": 0.0001, "win_rate": 0.61, "ic": 0.18},
        ],
    }


def test_signal_card_roundtrip():
    card = SignalCard.from_dict(_sample_dict())
    assert card.label == "CVD-Ratio>2.0"
    assert card.instrument == "BTCUSDT"
    out = card.to_dict()
    assert out["raw_expr"] == _sample_dict()["raw_expr"]
    assert out["horizons"][0]["ic"] == 0.12


def test_card_id_stable():
    card = SignalCard.from_dict(_sample_dict())
    # card_id should be deterministic from label+instrument+timeframe
    assert "btcusdt" in card.card_id.lower() or "cvd" in card.card_id.lower()
    assert card.card_id == SignalCard.from_dict(_sample_dict()).card_id


def test_registry_add_and_list(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    reg = SignalRegistry()
    reg.add(SignalCard.from_dict(_sample_dict()))
    cards = reg.list()
    assert len(cards) == 1
    assert cards[0].label == "CVD-Ratio>2.0"


def test_registry_get(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    reg = SignalRegistry()
    card = SignalCard.from_dict(_sample_dict())
    reg.add(card)
    found = reg.get(card.card_id)
    assert found is not None
    assert found.label == card.label
    assert reg.get("nonexistent") is None


def test_registry_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    reg = SignalRegistry()
    card = SignalCard.from_dict(_sample_dict())
    reg.add(card)
    assert reg.delete(card.card_id) is True
    assert reg.list() == []
    assert reg.delete(card.card_id) is False


def test_load_board_default(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    board = load_board()
    assert "phases" in board
    assert board["phases"] == ["Idea", "Research", "Validated", "In Strategy", "Production-ready"]
    assert board["cards"] == []


def test_save_and_load_board(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    board = {
        "phases": ["Idea", "Research", "Validated", "In Strategy", "Production-ready"],
        "cards": [{
            "id": "card-001",
            "label": "CVD @ London",
            "phase": "Idea",
            "notes": "",
            "scan_config": {"feature_sets": ["orderflow", "sessions"], "combine": 2},
            "last_scan_passed": None,
        }],
    }
    save_board(board)
    loaded = load_board()
    assert loaded["cards"][0]["id"] == "card-001"
    assert loaded["cards"][0]["scan_config"]["combine"] == 2
```

- [ ] **Step 2: Run failing tests**

```bash
pytest tests/test_signal_registry.py -v
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement `signal_registry.py`**

Create `src/research/signal_registry.py`:
```python
"""
SignalRegistry — persistence layer for validated signal cards (one YAML per card)
plus board.json which holds the Kanban state.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


SIGNALS_DIR = Path("signals")
BOARD_FILE  = "board.json"

_DEFAULT_PHASES = ["Idea", "Research", "Validated", "In Strategy", "Production-ready"]


# ── SignalCard ──────────────────────────────────────────────────────────────

@dataclass
class SignalCard:
    label:       str
    instrument:  str
    timeframe:   str
    raw_expr:    str
    l4_hint:     str
    p_corrected: float
    status:      str
    n_total:     int
    n_signals:   int
    signal_rate: float
    horizons:    list[dict] = field(default_factory=list)

    @property
    def card_id(self) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-",
                      f"{self.label}-{self.instrument}-{self.timeframe}".lower()).strip("-")
        h = hashlib.sha1(
            f"{self.label}|{self.instrument}|{self.timeframe}|{self.raw_expr}".encode()
        ).hexdigest()[:6]
        return f"{slug}-{h}"

    def to_dict(self) -> dict:
        return {
            "label":       self.label,
            "instrument":  self.instrument,
            "timeframe":   self.timeframe,
            "raw_expr":    self.raw_expr,
            "l4_hint":     self.l4_hint,
            "p_corrected": float(self.p_corrected),
            "status":      self.status,
            "n_total":     int(self.n_total),
            "n_signals":   int(self.n_signals),
            "signal_rate": float(self.signal_rate),
            "horizons":    list(self.horizons),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SignalCard":
        return cls(
            label       = d["label"],
            instrument  = d["instrument"],
            timeframe   = d["timeframe"],
            raw_expr    = d["raw_expr"],
            l4_hint     = d.get("l4_hint", ""),
            p_corrected = float(d.get("p_corrected", 1.0)),
            status      = d.get("status", "PASS"),
            n_total     = int(d.get("n_total", 0)),
            n_signals   = int(d.get("n_signals", 0)),
            signal_rate = float(d.get("signal_rate", 0.0)),
            horizons    = list(d.get("horizons", [])),
        )


# ── SignalRegistry ──────────────────────────────────────────────────────────

class SignalRegistry:
    def __init__(self, directory: Path | None = None):
        self._dir = Path(directory) if directory else SIGNALS_DIR

    def _ensure(self) -> Path:
        self._dir.mkdir(parents=True, exist_ok=True)
        return self._dir

    def _path(self, card_id: str) -> Path:
        return self._ensure() / f"{card_id}.yaml"

    def add(self, card: SignalCard) -> None:
        path = self._path(card.card_id)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(card.to_dict(), f, sort_keys=False)

    def list(self) -> list[SignalCard]:
        if not self._dir.exists():
            return []
        out: list[SignalCard] = []
        for f in sorted(self._dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(f.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    out.append(SignalCard.from_dict(data))
            except Exception:
                continue
        return out

    def get(self, card_id: str) -> SignalCard | None:
        path = self._path(card_id)
        if not path.exists():
            return None
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return SignalCard.from_dict(data) if isinstance(data, dict) else None

    def delete(self, card_id: str) -> bool:
        path = self._path(card_id)
        if not path.exists():
            return False
        path.unlink()
        return True


# ── Board (Kanban state) ────────────────────────────────────────────────────

def _board_path() -> Path:
    return SIGNALS_DIR / BOARD_FILE


def load_board() -> dict:
    path = _board_path()
    if not path.exists():
        return {"phases": list(_DEFAULT_PHASES), "cards": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"phases": list(_DEFAULT_PHASES), "cards": []}


def save_board(board: dict) -> None:
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    _board_path().write_text(
        json.dumps(board, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
```

- [ ] **Step 4: Re-export from `src/research/__init__.py`**

Replace the file with:
```python
"""Research package — pre-strategy hypothesis validation."""
from src.research.bar_study import (
    BarStudy,
    HorizonStats,
    StudyResult,
    ICDecayResult,
    quick_study,
)
from src.research.signal_scanner import (
    SignalBlock,
    ScanResult,
    SignalScanner,
)
from src.research.signal_registry import (
    SignalCard,
    SignalRegistry,
    load_board,
    save_board,
)

__all__ = [
    "BarStudy", "HorizonStats", "StudyResult", "ICDecayResult", "quick_study",
    "SignalBlock", "ScanResult", "SignalScanner",
    "SignalCard", "SignalRegistry", "load_board", "save_board",
]
```

- [ ] **Step 5: Run tests — verify pass**

```bash
pytest tests/test_signal_registry.py tests/test_signal_scanner.py -v
```

Expected: all registry tests PASS; `test_scanner_to_registry` now also PASSes.

- [ ] **Step 6: Commit**

```bash
git add src/research/signal_registry.py src/research/__init__.py tests/test_signal_registry.py
git commit -m "feat(research): SignalRegistry + Kanban board JSON persistence"
```

---

### Task 4: Research Flask API + background scan thread

**Files:**
- Create: `src/view/api/research_api.py`

**Interfaces:**
- `set_scan_data(df: pl.DataFrame) -> None` — module-level setter
- `register_research_routes(server: Flask) -> None` — registers:
  - `GET  /api/research/board` → board JSON
  - `PUT  /api/research/board` → save board JSON
  - `GET  /api/research/signals` → list of card dicts
  - `POST /api/research/scan` → launches background thread, returns 202
  - `GET  /api/research/status` → `{running, done, total, log: [...], summary}`

- [ ] **Step 1: Create the module**

Create `src/view/api/research_api.py`:
```python
"""
Research API — Flask routes for Kanban board, signal registry,
and background-thread scanner with live log streaming.
"""
from __future__ import annotations

import threading
import traceback
from typing import Any

from flask import Flask, jsonify, request

import polars as pl

from src.research.signal_registry import (
    SignalRegistry,
    load_board,
    save_board,
)
from src.research.signal_scanner import SignalScanner


# ── Module-level state ──────────────────────────────────────────────────────

_scan_data: pl.DataFrame | None = None

_scan_state: dict[str, Any] = {
    "running": False,
    "done":    0,
    "total":   0,
    "log":     [],          # list[str]   — protocol lines
    "summary": "",           # final BH summary line
    "error":   None,
}

_scan_lock = threading.Lock()


def set_scan_data(df: pl.DataFrame) -> None:
    """Called by VisualizerV3._prepare() to expose a DataFrame to the scanner."""
    global _scan_data
    _scan_data = df


def _reset_state() -> None:
    _scan_state["running"] = True
    _scan_state["done"]    = 0
    _scan_state["total"]   = 0
    _scan_state["log"]     = []
    _scan_state["summary"] = ""
    _scan_state["error"]   = None


def _append_log(line: str) -> None:
    with _scan_lock:
        _scan_state["log"].append(line)


def _run_scan(
    feature_sets: list[str],
    combine: int,
    alpha: float,
    instrument: str,
    timeframe: str,
) -> None:
    try:
        df = _scan_data
        if df is None:
            raise RuntimeError("No DataFrame loaded — run a backtest first.")

        scanner = SignalScanner(
            df,
            feature_sets=tuple(feature_sets),
            combine=combine,
            alpha=alpha,
        )

        # Header
        _append_log(f"{'Feature':<30} {'n':>5} {'p_raw':>8} "
                    f"{'IC_peak':>8} {'horizon':>8}  Status")
        _append_log("─" * 75)

        def _progress(done: int, total: int, result):
            with _scan_lock:
                _scan_state["done"]  = done
                _scan_state["total"] = total
            sr = result.study_result
            n  = sr.n_signals
            peak = max(sr.horizons, key=lambda h: abs(h.ic)) if sr.horizons else None
            ic_peak = f"{peak.ic:+.3f}" if peak else "  n/a"
            h_lbl   = f"h={peak.n_bars}" if peak else "  -"
            p_raw   = f"{(peak.p_value if peak else 1.0):.3f}"
            _append_log(
                f"{result.label[:30]:<30} {n:>5} {p_raw:>8} "
                f"{ic_peak:>8} {h_lbl:>8}  …"
            )

        results = scanner.scan(progress=_progress)

        # Replace the "…" with PASS/FAIL after BH correction
        with _scan_lock:
            _scan_state["log"] = (
                _scan_state["log"][:2]  # header + separator
                + [
                    f"{r.label[:30]:<30} "
                    f"{r.study_result.n_signals:>5} "
                    f"{(max(r.study_result.horizons, key=lambda h: abs(h.ic)).p_value if r.study_result.horizons else 1.0):.3f}".rjust(8 + 31)
                    + " " + ("✓ PASS" if r.passed else "✗ FAIL")
                    for r in results
                ]
            )

        n_pass = sum(1 for r in results if r.passed)
        _scan_state["summary"] = (
            f"BH-Korrektur: {len(results)} Tests, α={alpha} → {n_pass} passed"
        )
        _append_log("─" * 75)
        _append_log(_scan_state["summary"])

        # Persist passing cards
        if n_pass:
            reg = SignalRegistry()
            scanner.to_registry(reg, instrument=instrument, timeframe=timeframe)
    except Exception as exc:
        _scan_state["error"] = f"{type(exc).__name__}: {exc}"
        _append_log(f"ERROR: {_scan_state['error']}")
        traceback.print_exc()
    finally:
        _scan_state["running"] = False


# ── Routes ──────────────────────────────────────────────────────────────────

def register_research_routes(server: Flask) -> None:

    @server.route("/api/research/board", methods=["GET"])
    def _board_get():
        return jsonify(load_board())

    @server.route("/api/research/board", methods=["PUT"])
    def _board_put():
        data = request.get_json(silent=True) or {}
        if "phases" not in data or "cards" not in data:
            return jsonify({"error": "invalid board"}), 400
        save_board(data)
        return jsonify({"ok": True})

    @server.route("/api/research/signals", methods=["GET"])
    def _signals_get():
        reg = SignalRegistry()
        return jsonify([c.to_dict() | {"id": c.card_id} for c in reg.list()])

    @server.route("/api/research/scan", methods=["POST"])
    def _scan_post():
        if _scan_state["running"]:
            return jsonify({"error": "scan already running"}), 409
        body = request.get_json(silent=True) or {}
        feature_sets = body.get("feature_sets", ["orderflow", "sessions"])
        combine      = int(body.get("combine", 1))
        alpha        = float(body.get("alpha", 0.05))
        instrument   = body.get("instrument", "UNKNOWN")
        timeframe    = body.get("timeframe", "1m")

        _reset_state()
        t = threading.Thread(
            target=_run_scan,
            args=(feature_sets, combine, alpha, instrument, timeframe),
            daemon=True,
        )
        t.start()
        return jsonify({"ok": True}), 202

    @server.route("/api/research/status", methods=["GET"])
    def _scan_status():
        with _scan_lock:
            return jsonify({
                "running": _scan_state["running"],
                "done":    _scan_state["done"],
                "total":   _scan_state["total"],
                "log":     list(_scan_state["log"]),
                "summary": _scan_state["summary"],
                "error":   _scan_state["error"],
            })
```

- [ ] **Step 2: Smoke-test the imports**

```bash
python -c "from src.view.api.research_api import register_research_routes, set_scan_data; print('ok')"
```

Expected: `ok`.

- [ ] **Step 3: Add small endpoint test (optional)**

Add `tests/test_research_api.py`:
```python
from flask import Flask
import polars as pl
from datetime import datetime, timedelta

from src.view.api.research_api import register_research_routes, set_scan_data


def test_board_get_default(tmp_path, monkeypatch):
    import src.research.signal_registry as sr
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    app = Flask(__name__)
    register_research_routes(app)
    with app.test_client() as c:
        rsp = c.get("/api/research/board")
        assert rsp.status_code == 200
        data = rsp.get_json()
        assert "phases" in data and "cards" in data


def test_signals_get_empty(tmp_path, monkeypatch):
    import src.research.signal_registry as sr
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    app = Flask(__name__)
    register_research_routes(app)
    with app.test_client() as c:
        rsp = c.get("/api/research/signals")
        assert rsp.status_code == 200
        assert rsp.get_json() == []


def test_scan_no_data():
    app = Flask(__name__)
    register_research_routes(app)
    set_scan_data(None)
    with app.test_client() as c:
        rsp = c.post("/api/research/scan", json={"feature_sets": ["orderflow"]})
        # Will start and immediately fail; status reports error
        assert rsp.status_code == 202
```

Run:
```bash
pytest tests/test_research_api.py -v
```

Expected: all PASS.

- [ ] **Step 4: Commit**

```bash
git add src/view/api/research_api.py tests/test_research_api.py
git commit -m "feat(v3): research Flask API with background scanner thread"
```

---

### Task 5: v3 Layout Rebuild — Banner + Sidebar + Mode/Tab strip

**Files:**
- Modify: `src/view/webviewer_v3.py`
- Modify: `src/view/tabs/editor.py`

**Interfaces:**
- New v3 IDs (additions, all top-level): `v3-mode`, `v3-active-tab`, `v3-banner`, `v3-sidebar`, `v3-sidebar-content`, `v3-sidebar-collapse`, `v3-tab-strip`, `v3-main-content`
- Mode buttons: `v3-mode-research`, `v3-mode-dev`, `v3-mode-portfolio`
- Tab buttons: pattern `{"type": "v3-tab-btn", "tab": <id>}`
- Top-level Stores moved out of editor: `v3-editor-file`, `v3-editor-new-mode`

- [ ] **Step 1: Replace `_layout()` in `webviewer_v3.py`**

Open `src/view/webviewer_v3.py` and replace the entire constants + `_layout` + `_register_callbacks` block (lines ~10–165). Keep the imports section but add `Input`, `Output`, `State`, `ALL`, `MATCH`, `no_update`, `callback_context`. Add the v2 button-style constants at top.

Add new constants block (replace the existing `_C_*` constants):
```python
_C_BG     = "#0f0f0f"
_C_LINE   = "#2a2a2a"
_C_GRAY   = "#8a8a8a"
_C_GREEN  = "#4caf7d"
_C_TEXT   = "#cccccc"
_C_RED    = "#e05c5c"
_FONT     = "'JetBrains Mono', monospace"
_FS       = "14px"
_FS_SM    = "11px"

_TAB_BTN_BASE = {
    "fontFamily": _FONT, "fontSize": _FS_SM, "cursor": "pointer",
    "border": "none", "background": "transparent", "padding": "10px 18px",
    "color": _C_GRAY, "letterSpacing": "0.06em",
}
_TAB_BTN_ACTIVE = {**_TAB_BTN_BASE, "color": "#f18e00",
                   "borderBottom": "2px solid #f18e00"}

_MODE_BTN_BASE = {
    "fontFamily": _FONT, "fontSize": _FS_SM, "cursor": "pointer",
    "border": f"1px solid {_C_LINE}", "background": "transparent",
    "padding": "5px 14px", "color": _C_GRAY,
    "letterSpacing": "0.08em", "marginRight": "6px",
}
_MODE_BTN_ACTIVE = {**_MODE_BTN_BASE, "color": _C_GREEN,
                    "borderColor": _C_GREEN}

_MODE_TABS = {
    "research":  [("HYPOTHESEN", "board"), ("SCANNER", "scanner"), ("REGISTRY", "registry")],
    "dev":       [("EDITOR", "editor"), ("CONFIG", "config")],
    "portfolio": [("ANALYSE", "analyse"), ("TRADES", "trades"), ("COMPARE", "compare")],
}

_DEFAULT_MODE = "portfolio"
_DEFAULT_TAB  = {"research": "board", "dev": "editor", "portfolio": "analyse"}
```

Replace `_layout(self)`:
```python
def _layout(self) -> html.Div:
    # ── Banner ────────────────────────────────────────────────────────────
    banner = html.Div([
        html.Span("Schnarr's Quantitative",
                  style={"fontFamily": _FONT, "fontSize": _FS,
                         "color": _C_GRAY, "letterSpacing": "0.1em"}),
        html.Div([
            html.Button("RESEARCH",  id="v3-mode-research",
                        n_clicks=0, style=_MODE_BTN_BASE),
            html.Button("DEV",       id="v3-mode-dev",
                        n_clicks=0, style=_MODE_BTN_BASE),
            html.Button("PORTFOLIO", id="v3-mode-portfolio",
                        n_clicks=0, style=_MODE_BTN_ACTIVE),
            html.Span(style={"display": "inline-block", "width": "24px"}),
            html.Button("DOCS", id="v3-docs-open",
                        style={**_MODE_BTN_BASE, "marginRight": "0"}),
        ]),
    ], id="v3-banner", style={
        "display": "flex", "justifyContent": "space-between",
        "alignItems": "center", "padding": "12px 20px",
        "borderBottom": f"1px solid {_C_LINE}",
    })

    # ── Sidebar (content populated by callback) ───────────────────────────
    sidebar = html.Div(
        html.Div(id="v3-sidebar-content"),
        id="v3-sidebar",
        style={
            "width": "220px", "minWidth": "220px",
            "display": "flex", "flexDirection": "column",
            "borderRight": f"1px solid {_C_LINE}",
            "background": _C_BG, "opacity": "1",
            "transition": "opacity 0.12s ease, width 0.25s ease 0.08s, min-width 0.25s ease 0.08s",
            "overflow": "hidden", "flexShrink": "0",
        },
    )

    collapse_btn = html.Button(
        "◀", id="v3-sidebar-collapse", n_clicks=0,
        style={
            "position": "absolute", "right": "-11px", "top": "50%",
            "transform": "translateY(-50%)",
            "width": "16px", "height": "30px",
            "borderRadius": "0 4px 4px 0",
            "border": f"1px solid {_C_LINE}", "borderLeft": "none",
            "background": "#1c1c1c", "color": _C_GRAY,
            "cursor": "pointer", "fontFamily": _FONT, "fontSize": "8px",
            "zIndex": "10",
        },
    )

    # ── Tab strip (rebuilt per mode by callback) ─────────────────────────
    tab_strip = html.Div(id="v3-tab-strip", style={
        "borderBottom": f"1px solid {_C_LINE}",
        "marginBottom": "20px",
    })

    return html.Div(
        style={"backgroundColor": _C_BG, "minHeight": "100vh",
               "fontFamily": _FONT, "color": _C_TEXT, "overflow": "hidden"},
        children=[
            # ── Top-level stores (cross-tab state) ───────────────────────
            dcc.Store(id="v3-mode",            data=_DEFAULT_MODE),
            dcc.Store(id="v3-active-tab",      data=_DEFAULT_TAB[_DEFAULT_MODE]),
            dcc.Store(id="v3-editor-file",     data=None),
            dcc.Store(id="v3-editor-new-mode", data=False),
            dcc.Store(id="v3-scan-running",    data=False),

            banner,

            html.Div([
                html.Div([sidebar, collapse_btn],
                         style={"position": "relative",
                                "flexShrink": "0", "display": "flex"}),
                html.Div([
                    tab_strip,
                    html.Div(id="v3-main-content",
                             style={"padding": "0 20px 20px"}),
                ], style={"flex": "1", "overflow": "auto",
                          "padding": "20px 0 0"}),
            ], style={"display": "flex", "height": "calc(100vh - 43px)"}),

            # Hidden poller — disabled by default, enabled in scanner tab
            dcc.Interval(id="v3-res-poll", interval=750, disabled=True),
        ],
    )
```

- [ ] **Step 2: Replace `_register_callbacks` and add helpers**

Replace the existing `_register_callbacks` with:
```python
def _register_callbacks(self, app: Dash) -> None:
    from dash import Input, Output, State, ALL, callback_context, no_update

    strats = self._strats

    # ── Mode switch ──────────────────────────────────────────────────────
    @app.callback(
        Output("v3-mode",       "data"),
        Output("v3-active-tab", "data"),
        Input("v3-mode-research",  "n_clicks"),
        Input("v3-mode-dev",       "n_clicks"),
        Input("v3-mode-portfolio", "n_clicks"),
        State("v3-mode", "data"),
        prevent_initial_call=True,
    )
    def _switch_mode(_r, _d, _p, current):
        trig = callback_context.triggered_id
        new = {"v3-mode-research": "research",
               "v3-mode-dev": "dev",
               "v3-mode-portfolio": "portfolio"}.get(trig, current)
        return new, _DEFAULT_TAB[new]

    # ── Mode button styles ───────────────────────────────────────────────
    @app.callback(
        Output("v3-mode-research",  "style"),
        Output("v3-mode-dev",       "style"),
        Output("v3-mode-portfolio", "style"),
        Input("v3-mode", "data"),
    )
    def _mode_styles(mode):
        return (
            _MODE_BTN_ACTIVE if mode == "research"  else _MODE_BTN_BASE,
            _MODE_BTN_ACTIVE if mode == "dev"       else _MODE_BTN_BASE,
            _MODE_BTN_ACTIVE if mode == "portfolio" else _MODE_BTN_BASE,
        )

    # ── Tab strip render ─────────────────────────────────────────────────
    @app.callback(
        Output("v3-tab-strip", "children"),
        Input("v3-mode",       "data"),
        Input("v3-active-tab", "data"),
    )
    def _render_tabs(mode, active):
        tabs = _MODE_TABS.get(mode, [])
        return [
            html.Button(
                label, n_clicks=0,
                id={"type": "v3-tab-btn", "tab": tab_id},
                style=_TAB_BTN_ACTIVE if tab_id == active else _TAB_BTN_BASE,
            )
            for label, tab_id in tabs
        ]

    # ── Tab click → active-tab store ─────────────────────────────────────
    @app.callback(
        Output("v3-active-tab", "data", allow_duplicate=True),
        Input({"type": "v3-tab-btn", "tab": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _tab_click(_clicks):
        trig = callback_context.triggered_id
        if not isinstance(trig, dict):
            return no_update
        return trig.get("tab", no_update)

    # ── Sidebar content per mode ─────────────────────────────────────────
    @app.callback(
        Output("v3-sidebar-content", "children"),
        Input("v3-mode", "data"),
    )
    def _sidebar(mode):
        if mode == "portfolio":
            try:
                from src.view.chart_builder import ChartBuilder
                return ChartBuilder(strats).build_sidebar() if strats \
                       else html.Div("(no data)", style={
                           "color": _C_GRAY, "padding": "12px",
                           "fontSize": _FS_SM,
                       })
            except Exception:
                return html.Div("(sidebar error)", style={
                    "color": _C_RED, "padding": "12px",
                })
        if mode == "dev":
            from src.view.api.strategy_api import list_strategy_files
            files = list_strategy_files()
            return html.Div([
                html.Div("STRATEGIES",
                         style={"color": _C_GRAY, "fontSize": "10px",
                                "letterSpacing": "1px", "padding": "12px",
                                "borderBottom": f"1px solid {_C_LINE}"}),
                *[
                    html.Div(
                        name,
                        id={"type": "v3-dev-file", "name": name},
                        style={"padding": "6px 12px", "cursor": "pointer",
                               "color": _C_TEXT, "fontSize": _FS_SM},
                    )
                    for name in files
                ],
            ])
        if mode == "research":
            from src.research.signal_registry import load_board
            board = load_board()
            return html.Div([
                html.Div("HYPOTHESEN",
                         style={"color": _C_GRAY, "fontSize": "10px",
                                "letterSpacing": "1px", "padding": "12px",
                                "borderBottom": f"1px solid {_C_LINE}"}),
                *[
                    html.Div(card["label"],
                             id={"type": "v3-res-card", "id": card["id"]},
                             style={"padding": "6px 12px", "cursor": "pointer",
                                    "color": _C_TEXT, "fontSize": _FS_SM})
                    for card in board.get("cards", [])
                ] or [html.Div("(keine Karten)", style={
                    "color": _C_GRAY, "padding": "12px", "fontSize": _FS_SM,
                })],
            ])
        return html.Div()

    # ── Sidebar collapse ─────────────────────────────────────────────────
    @app.callback(
        Output("v3-sidebar", "style"),
        Output("v3-sidebar-collapse", "children"),
        Input("v3-sidebar-collapse", "n_clicks"),
        State("v3-sidebar", "style"),
        prevent_initial_call=True,
    )
    def _toggle_sidebar(n, style):
        style = dict(style or {})
        collapsed = style.get("width") == "0px"
        if collapsed:
            style.update({"width": "220px", "minWidth": "220px", "opacity": "1"})
            return style, "◀"
        style.update({"width": "0px", "minWidth": "0px", "opacity": "0"})
        return style, "▶"

    # ── Main content router ──────────────────────────────────────────────
    @app.callback(
        Output("v3-main-content", "children"),
        Input("v3-mode",       "data"),
        Input("v3-active-tab", "data"),
    )
    def _render_main(mode, tab):
        if mode == "research":
            from src.view.tabs.research import (
                kanban_layout, scanner_layout, registry_layout,
            )
            if tab == "board":    return kanban_layout()
            if tab == "scanner":  return scanner_layout(strats)
            if tab == "registry": return registry_layout()
        if mode == "dev":
            if tab == "editor":
                from src.view.tabs.editor import editor_layout
                return editor_layout()
            if tab == "config":
                from src.view.tabs.config_tab import config_layout
                return config_layout()
        if mode == "portfolio":
            if tab == "compare":
                from src.view.tabs.compare import compare_layout
                return compare_layout(strats)
            if tab == "analyse":
                from src.view.tabs.analyse import analyse_layout
                return analyse_layout(strats)
            if tab == "trades":
                from src.view.tabs.trades import trades_layout
                return trades_layout(strats)
        return html.Div("…")

    # ── Sidebar DEV-file click → editor file store ───────────────────────
    @app.callback(
        Output("v3-editor-file", "data", allow_duplicate=True),
        Input({"type": "v3-dev-file", "name": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _open_dev_file(_clicks):
        trig = callback_context.triggered_id
        if not isinstance(trig, dict):
            return no_update
        return trig.get("name", no_update)

    # ── Tab callbacks of inner modules ──────────────────────────────────
    try:
        from src.view.tabs.editor import register_editor_callbacks
        register_editor_callbacks(app)
    except ImportError:
        pass
    try:
        from src.view.tabs.config_tab import register_config_callbacks
        register_config_callbacks(app)
    except ImportError:
        pass
    try:
        from src.view.tabs.research import register_research_callbacks
        register_research_callbacks(app)
    except ImportError:
        pass
```

- [ ] **Step 3: Register the research API + push DataFrame**

In `_register_api`, append:
```python
from src.view.api.research_api import register_research_routes, set_scan_data
register_research_routes(app.server)
```

In `_prepare` (after `self._strats = {s["name"]: s for s in built}` succeeds), append:
```python
        # Expose first strategy's DataFrame to the scanner
        if built:
            try:
                from src.view.api.research_api import set_scan_data
                set_scan_data(built[0]["final_df"])
            except Exception:
                pass
```

- [ ] **Step 4: Strip the file-list panel from `editor.py`**

In `src/view/tabs/editor.py`, change `editor_layout()` to drop the sidebar `html.Div` containing the file list (since the v3 outer Sidebar now owns it). Keep the right-hand ACE editor + button bar. Remove the local `dcc.Store(id="v3-editor-file")` and `dcc.Store(id="v3-editor-new-mode")` if present — they live at top-level now. Concretely:

- Delete the first sidebar `html.Div` (200px wide, "STRATEGIES" label, the `file_items` block, and the "+ NEW STRATEGY" button row).
- Wrap the editor section as the only child of the returned `html.Div`.
- Keep the existing `register_editor_callbacks(app)` intact — callbacks still operate on `v3-editor-file` and `v3-editor-new-mode` which now live at top level.

Verify by reading the file with the `Read` tool first; then make the surgical edits.

- [ ] **Step 5: Smoke-test the rebuilt layout**

```bash
python -c "from src.view.webviewer_v3 import VisualizerV3; v = VisualizerV3(); print(v._build_app())"
```

Expected: prints a Dash app object, no exceptions.

Then run an interactive smoke test (no backtest data):
```bash
python -m src.view.webviewer_v3 &
sleep 3 && curl -s http://127.0.0.1:8050/ | head -30 || true
```

Expected: HTML returned (the port may differ — check stdout). Stop the process.

- [ ] **Step 6: Commit**

```bash
git add src/view/webviewer_v3.py src/view/tabs/editor.py
git commit -m "feat(v3): v2-style layout with Mode switcher + Sidebar + Tab strip"
```

---

### Task 6: Research Tab — Kanban (HYPOTHESEN)

**Files:**
- Create: `src/view/tabs/research.py`

**Interfaces:**
- `kanban_layout() -> html.Div`
- `scanner_layout(strats: dict) -> html.Div` (stub here, fleshed out in Task 7)
- `registry_layout() -> html.Div` (stub here, fleshed out in Task 8)
- `register_research_callbacks(app: Dash) -> None`

- [ ] **Step 1: Create `research.py` with Kanban shell**

Create `src/view/tabs/research.py`:
```python
"""Research tab — Kanban + Scanner + Registry."""
from __future__ import annotations

import uuid

import requests
from dash import Dash, html, dcc, Input, Output, State, ALL, callback_context, no_update

from src.research.signal_registry import load_board, save_board


_C_BG    = "#0f0f0f"
_C_LINE  = "#2a2a2a"
_C_GRAY  = "#8a8a8a"
_C_GREEN = "#4caf7d"
_C_TEXT  = "#cccccc"
_C_RED   = "#e05c5c"
_FONT    = "'JetBrains Mono', monospace"
_FS      = "14px"
_FS_SM   = "11px"

_FEATURE_SET_OPTIONS = [
    {"label": "orderflow",       "value": "orderflow"},
    {"label": "sessions",        "value": "sessions"},
    {"label": "price_structure", "value": "price_structure"},
    {"label": "volatility",      "value": "volatility"},
]


# ── Kanban layout ───────────────────────────────────────────────────────────

def kanban_layout() -> html.Div:
    board = load_board()
    columns = []
    for phase in board["phases"]:
        cards = [c for c in board["cards"] if c.get("phase") == phase]
        columns.append(html.Div([
            html.Div(phase.upper(), style={
                "color": _C_GRAY, "fontSize": "10px",
                "letterSpacing": "1px", "padding": "8px 4px",
                "borderBottom": f"1px solid {_C_LINE}",
            }),
            *[_render_card(c, board["phases"]) for c in cards],
        ], style={
            "flex": "1", "minWidth": "200px", "padding": "8px",
            "borderRight": f"1px solid {_C_LINE}",
        }))

    return html.Div([
        html.Div([
            html.Button("+ NEUE HYPOTHESE", id="v3-res-new-card",
                        n_clicks=0, style={
                            "fontFamily": _FONT, "fontSize": _FS_SM,
                            "background": "transparent", "color": _C_GREEN,
                            "border": f"1px solid {_C_GREEN}",
                            "padding": "5px 14px", "cursor": "pointer",
                            "marginBottom": "12px",
                        }),
        ]),
        html.Div(columns, style={"display": "flex"}),

        # ── New card modal ──────────────────────────────────────────────
        html.Div([
            html.Div([
                html.Div("NEUE HYPOTHESE",
                         style={"color": _C_TEXT, "fontSize": _FS,
                                "marginBottom": "12px"}),
                dcc.Input(id="v3-res-new-label", type="text",
                          placeholder="Label, z.B. CVD @ London",
                          style={
                              "fontFamily": _FONT, "fontSize": _FS_SM,
                              "background": "#1a1a1a", "color": _C_TEXT,
                              "border": f"1px solid {_C_LINE}",
                              "padding": "6px 10px", "width": "100%",
                              "marginBottom": "10px",
                          }),
                html.Div("Feature-Sets",
                         style={"color": _C_GRAY, "fontSize": _FS_SM,
                                "marginBottom": "4px"}),
                dcc.Checklist(
                    id="v3-res-new-fsets",
                    options=_FEATURE_SET_OPTIONS,
                    value=["orderflow"],
                    style={"color": _C_TEXT, "fontSize": _FS_SM,
                           "marginBottom": "10px"},
                ),
                html.Div("Combine",
                         style={"color": _C_GRAY, "fontSize": _FS_SM,
                                "marginBottom": "4px"}),
                dcc.RadioItems(
                    id="v3-res-new-combine",
                    options=[{"label": "1 (Einzelblock)", "value": 1},
                             {"label": "2 (Paare)",       "value": 2}],
                    value=1,
                    style={"color": _C_TEXT, "fontSize": _FS_SM,
                           "marginBottom": "16px"},
                ),
                html.Div([
                    html.Button("ANLEGEN", id="v3-res-new-save",
                                n_clicks=0, style={
                                    "background": _C_GREEN, "color": _C_BG,
                                    "border": "none", "padding": "6px 16px",
                                    "fontFamily": _FONT, "fontSize": _FS_SM,
                                    "cursor": "pointer", "marginRight": "8px",
                                }),
                    html.Button("ABBRECHEN", id="v3-res-new-cancel",
                                n_clicks=0, style={
                                    "background": "transparent", "color": _C_GRAY,
                                    "border": f"1px solid {_C_LINE}",
                                    "padding": "6px 16px",
                                    "fontFamily": _FONT, "fontSize": _FS_SM,
                                    "cursor": "pointer",
                                }),
                ]),
            ], style={
                "background": "#161616", "padding": "20px",
                "border": f"1px solid {_C_LINE}", "borderRadius": "4px",
                "width": "420px",
            }),
        ], id="v3-res-new-modal", style={
            "display": "none",
            "position": "fixed", "top": "0", "left": "0",
            "width": "100vw", "height": "100vh",
            "background": "rgba(0,0,0,0.7)",
            "alignItems": "center", "justifyContent": "center",
            "zIndex": "1000",
        }),

        dcc.Store(id="v3-res-board-refresh", data=0),
    ])


def _render_card(card: dict, phases: list[str]) -> html.Div:
    phase = card.get("phase", phases[0])
    try:
        idx = phases.index(phase)
        next_phase = phases[idx + 1] if idx + 1 < len(phases) else None
    except ValueError:
        next_phase = None
    border = _C_GREEN if card.get("last_scan_passed") else _C_LINE
    return html.Div([
        html.Div(card.get("label", "(unnamed)"),
                 style={"color": _C_TEXT, "fontSize": _FS_SM,
                        "marginBottom": "4px"}),
        html.Div(", ".join(card.get("scan_config", {}).get("feature_sets", [])),
                 style={"color": _C_GRAY, "fontSize": "10px",
                        "marginBottom": "6px"}),
        html.Button(f"→ {next_phase}" if next_phase else "✓ END",
                    id={"type": "v3-res-advance", "id": card["id"]},
                    n_clicks=0, disabled=next_phase is None,
                    style={
                        "background": "transparent", "color": _C_GRAY,
                        "border": f"1px solid {_C_LINE}",
                        "padding": "3px 10px", "fontSize": "10px",
                        "cursor": "pointer" if next_phase else "default",
                        "fontFamily": _FONT,
                    }),
    ], style={
        "padding": "10px", "marginBottom": "8px",
        "border": f"1px solid {border}", "borderRadius": "3px",
        "background": "#161616",
    })


# ── Stubs (Tasks 7/8) ───────────────────────────────────────────────────────

def scanner_layout(strats: dict) -> html.Div:
    return html.Div("Scanner — Task 7",
                    style={"color": _C_GRAY, "fontFamily": _FONT})


def registry_layout() -> html.Div:
    return html.Div("Registry — Task 8",
                    style={"color": _C_GRAY, "fontFamily": _FONT})


# ── Callbacks ───────────────────────────────────────────────────────────────

def register_research_callbacks(app: Dash) -> None:

    # Open / close "new card" modal
    @app.callback(
        Output("v3-res-new-modal", "style"),
        Input("v3-res-new-card",   "n_clicks"),
        Input("v3-res-new-cancel", "n_clicks"),
        Input("v3-res-new-save",   "n_clicks"),
        State("v3-res-new-modal",  "style"),
        prevent_initial_call=True,
    )
    def _toggle_modal(n_open, n_cancel, n_save, style):
        trig = callback_context.triggered_id
        style = dict(style or {})
        if trig == "v3-res-new-card":
            style["display"] = "flex"
        else:
            style["display"] = "none"
        return style

    # Save new card
    @app.callback(
        Output("v3-res-board-refresh", "data"),
        Input("v3-res-new-save", "n_clicks"),
        State("v3-res-new-label",   "value"),
        State("v3-res-new-fsets",   "value"),
        State("v3-res-new-combine", "value"),
        State("v3-res-board-refresh", "data"),
        prevent_initial_call=True,
    )
    def _save_new(_n, label, fsets, combine, tick):
        if not label or not fsets:
            return no_update
        board = load_board()
        board["cards"].append({
            "id":     f"card-{uuid.uuid4().hex[:8]}",
            "label":  label,
            "phase":  board["phases"][0],
            "notes":  "",
            "scan_config": {
                "feature_sets": list(fsets),
                "combine":      int(combine or 1),
            },
            "last_scan_passed": None,
        })
        save_board(board)
        return (tick or 0) + 1

    # Advance phase
    @app.callback(
        Output("v3-res-board-refresh", "data", allow_duplicate=True),
        Input({"type": "v3-res-advance", "id": ALL}, "n_clicks"),
        State("v3-res-board-refresh", "data"),
        prevent_initial_call=True,
    )
    def _advance(_clicks, tick):
        trig = callback_context.triggered_id
        if not isinstance(trig, dict):
            return no_update
        cid = trig.get("id")
        board = load_board()
        phases = board["phases"]
        for c in board["cards"]:
            if c["id"] == cid:
                try:
                    idx = phases.index(c["phase"])
                    if idx + 1 < len(phases):
                        c["phase"] = phases[idx + 1]
                except ValueError:
                    pass
                break
        save_board(board)
        return (tick or 0) + 1

    # Re-render main content when board mutates
    @app.callback(
        Output("v3-main-content", "children", allow_duplicate=True),
        Input("v3-res-board-refresh", "data"),
        State("v3-mode",       "data"),
        State("v3-active-tab", "data"),
        prevent_initial_call=True,
    )
    def _refresh_after_board_change(_tick, mode, tab):
        if mode == "research" and tab == "board":
            return kanban_layout()
        return no_update
```

- [ ] **Step 2: Smoke-test imports**

```bash
python -c "from src.view.tabs.research import kanban_layout, scanner_layout, registry_layout, register_research_callbacks; print('ok')"
```

Expected: `ok`.

- [ ] **Step 3: Smoke-test Kanban round-trip**

```bash
rm -rf /tmp/qp_signals && SIGNALS_DIR=/tmp/qp_signals python - <<'PY'
import src.research.signal_registry as sr
from pathlib import Path
sr.SIGNALS_DIR = Path("/tmp/qp_signals")
from src.view.tabs.research import kanban_layout
print(kanban_layout())
PY
```

Expected: A Dash `Div` object printed.

- [ ] **Step 4: Commit**

```bash
git add src/view/tabs/research.py
git commit -m "feat(v3): Kanban research board with new-card modal and phase advance"
```

---

### Task 7: Research Tab — Scanner UI

**Files:**
- Modify: `src/view/tabs/research.py`

**Interfaces:**
- `scanner_layout(strats: dict) -> html.Div`
- Live protocol log polled via `dcc.Interval(id="v3-res-poll")`
- POSTs to `/api/research/scan` on "Scan starten"

- [ ] **Step 1: Replace `scanner_layout` stub**

In `src/view/tabs/research.py`, replace the stub:
```python
def scanner_layout(strats: dict) -> html.Div:
    instrument_default = "BTCUSDT"
    if strats:
        first = next(iter(strats.values()))
        instrument_default = first.get("name", "BTCUSDT").split(" [")[-1].rstrip("]") or "BTCUSDT"

    return html.Div([
        html.Div("SCANNER", style={
            "color": _C_GRAY, "fontSize": "10px", "letterSpacing": "1px",
            "marginBottom": "12px",
        }),

        html.Div([
            html.Div([
                html.Div("Feature-Sets",
                         style={"color": _C_GRAY, "fontSize": _FS_SM}),
                dcc.Checklist(
                    id="v3-res-scan-fsets",
                    options=_FEATURE_SET_OPTIONS,
                    value=["orderflow", "sessions"],
                    style={"color": _C_TEXT, "fontSize": _FS_SM,
                           "marginBottom": "10px"},
                ),
                html.Div("Combine",
                         style={"color": _C_GRAY, "fontSize": _FS_SM}),
                dcc.RadioItems(
                    id="v3-res-scan-combine",
                    options=[{"label": "1", "value": 1},
                             {"label": "2", "value": 2}],
                    value=1, inline=True,
                    style={"color": _C_TEXT, "fontSize": _FS_SM,
                           "marginBottom": "10px"},
                ),
                html.Div("Instrument",
                         style={"color": _C_GRAY, "fontSize": _FS_SM}),
                dcc.Input(id="v3-res-scan-instr",
                          type="text", value=instrument_default,
                          style={"fontFamily": _FONT, "fontSize": _FS_SM,
                                 "background": "#1a1a1a", "color": _C_TEXT,
                                 "border": f"1px solid {_C_LINE}",
                                 "padding": "4px 8px", "marginBottom": "8px"}),
                html.Div("Timeframe",
                         style={"color": _C_GRAY, "fontSize": _FS_SM}),
                dcc.Input(id="v3-res-scan-tf",
                          type="text", value="1m",
                          style={"fontFamily": _FONT, "fontSize": _FS_SM,
                                 "background": "#1a1a1a", "color": _C_TEXT,
                                 "border": f"1px solid {_C_LINE}",
                                 "padding": "4px 8px", "marginBottom": "12px"}),
                html.Button("SCAN STARTEN", id="v3-res-scan-start",
                            n_clicks=0, style={
                                "background": _C_GREEN, "color": _C_BG,
                                "border": "none", "padding": "8px 18px",
                                "fontFamily": _FONT, "fontSize": _FS_SM,
                                "cursor": "pointer",
                            }),
            ], style={"width": "240px", "marginRight": "20px"}),

            html.Div([
                html.Div(id="v3-res-scan-progress",
                         style={"color": _C_GRAY, "fontSize": _FS_SM,
                                "marginBottom": "8px"}),
                dcc.Textarea(id="v3-res-scan-log",
                             value="",
                             readOnly=True,
                             style={
                                 "width": "100%", "height": "360px",
                                 "fontFamily": _FONT, "fontSize": "11px",
                                 "background": "#0a0a0a", "color": _C_TEXT,
                                 "border": f"1px solid {_C_LINE}",
                                 "padding": "10px", "resize": "none",
                                 "whiteSpace": "pre",
                             }),
                html.Div(id="v3-res-scan-summary",
                         style={"color": _C_GREEN, "fontSize": _FS_SM,
                                "marginTop": "10px"}),
            ], style={"flex": "1"}),
        ], style={"display": "flex"}),
    ])
```

- [ ] **Step 2: Add scanner callbacks (append in `register_research_callbacks`)**

Inside the existing `register_research_callbacks(app)` body, append:
```python
    # Trigger scan
    @app.callback(
        Output("v3-scan-running", "data"),
        Output("v3-res-poll",     "disabled"),
        Input("v3-res-scan-start", "n_clicks"),
        State("v3-res-scan-fsets",   "value"),
        State("v3-res-scan-combine", "value"),
        State("v3-res-scan-instr",   "value"),
        State("v3-res-scan-tf",      "value"),
        prevent_initial_call=True,
    )
    def _start_scan(_n, fsets, combine, instr, tf):
        try:
            requests.post(
                "http://127.0.0.1:8050/api/research/scan",
                json={
                    "feature_sets": fsets or ["orderflow"],
                    "combine":      int(combine or 1),
                    "instrument":   (instr or "UNKNOWN").upper(),
                    "timeframe":    tf or "1m",
                    "alpha":        0.05,
                },
                timeout=3,
            )
        except Exception:
            pass
        return True, False

    # Poll
    @app.callback(
        Output("v3-res-scan-log",      "value"),
        Output("v3-res-scan-progress", "children"),
        Output("v3-res-scan-summary",  "children"),
        Output("v3-res-poll",          "disabled", allow_duplicate=True),
        Input("v3-res-poll", "n_intervals"),
        prevent_initial_call=True,
    )
    def _poll(_n):
        try:
            rsp = requests.get("http://127.0.0.1:8050/api/research/status",
                               timeout=1)
            data = rsp.json()
        except Exception:
            return no_update, no_update, no_update, no_update
        log     = "\n".join(data.get("log", []))
        running = bool(data.get("running"))
        done    = data.get("done", 0)
        total   = data.get("total", 0)
        progress = (f"{done}/{total} Tests …" if running and total
                    else (f"{done}/{total} Tests · fertig" if total else ""))
        summary = data.get("summary", "")
        return log, progress, summary, (not running)
```

Note: the poll endpoint URL hardcodes `127.0.0.1:8050` because Dash and Flask share the same server in `_build_app`. The actual port may be chosen by `_find_free_port` at runtime — replace the hardcode with a relative path via `dash.callback_context.request` is awkward; safer is to use a clientside callback. For the first cut, swap both `requests.*` calls to use `flask.request.host_url` plus the path, retrieved via a hidden `dcc.Store` populated by a clientside callback. As a simpler first version, accept the limitation that the scanner runs on the same origin and use `window.location.origin` from a clientside helper — see Step 3.

- [ ] **Step 3: Replace hardcoded URL with clientside helper**

Append after the inner callbacks above (still inside `register_research_callbacks`):
```python
    app.clientside_callback(
        """
        function(n, fsets, combine, instr, tf) {
            if (!n) { return [window.dash_clientside.no_update,
                              window.dash_clientside.no_update]; }
            fetch(window.location.origin + "/api/research/scan", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({
                    feature_sets: fsets || ["orderflow"],
                    combine:      parseInt(combine || 1),
                    instrument:   (instr || "UNKNOWN").toUpperCase(),
                    timeframe:    tf || "1m",
                    alpha:        0.05,
                }),
            });
            return [true, false];
        }
        """,
        Output("v3-scan-running", "data", allow_duplicate=True),
        Output("v3-res-poll",     "disabled", allow_duplicate=True),
        Input("v3-res-scan-start", "n_clicks"),
        State("v3-res-scan-fsets",   "value"),
        State("v3-res-scan-combine", "value"),
        State("v3-res-scan-instr",   "value"),
        State("v3-res-scan-tf",      "value"),
        prevent_initial_call=True,
    )
```

And replace the `_poll` callback's `requests.get` line with a clientside-fetched variant — but for simplicity, keep the Python `requests.get`. Replace only the hardcoded host:
```python
        from flask import has_request_context, request as _req
        base = _req.host_url.rstrip("/") if has_request_context() else "http://127.0.0.1:8050"
        rsp = requests.get(f"{base}/api/research/status", timeout=1)
```

Remove the now-redundant Python `_start_scan` callback (keep only the clientside one).

- [ ] **Step 4: Smoke-test**

```bash
python -c "from src.view.tabs.research import scanner_layout; print(scanner_layout({}))"
```

Expected: prints a `Div`.

End-to-end (manual): start the app, switch to RESEARCH → SCANNER, click "SCAN STARTEN". The log textarea should populate over ~5–15 seconds with one line per block. The progress text shows `X/Y Tests · fertig` once done.

- [ ] **Step 5: Commit**

```bash
git add src/view/tabs/research.py
git commit -m "feat(v3): scanner UI with live protocol log + BH summary"
```

---

### Task 8: Research Tab — IC Viz + Registry view

**Files:**
- Modify: `src/view/tabs/research.py`

**Interfaces:**
- `registry_layout() -> html.Div` — lists cards, shows detail panel with IC-decay + BH-rejection plots
- Detail panel renders on click, populated from card's stored horizons

- [ ] **Step 1: Replace `registry_layout` stub**

In `src/view/tabs/research.py`, replace the stub:
```python
def registry_layout() -> html.Div:
    from src.research.signal_registry import SignalRegistry
    reg = SignalRegistry()
    cards = reg.list()

    rows = []
    for c in cards:
        peak = max(c.horizons, key=lambda h: abs(h.get("ic", 0.0))) if c.horizons else None
        ic   = peak.get("ic", 0.0) if peak else 0.0
        p    = c.p_corrected
        rows.append(html.Tr([
            html.Td(c.label, style={"padding": "6px 10px"}),
            html.Td(c.instrument, style={"padding": "6px 10px"}),
            html.Td(c.timeframe,  style={"padding": "6px 10px"}),
            html.Td(f"{c.n_signals}", style={"padding": "6px 10px",
                                              "textAlign": "right"}),
            html.Td(f"{ic:+.3f}", style={"padding": "6px 10px",
                                          "textAlign": "right",
                                          "color": _C_GREEN if ic > 0 else _C_RED}),
            html.Td(f"{p:.4f}", style={"padding": "6px 10px",
                                        "textAlign": "right"}),
            html.Td(html.Button("⌄", id={"type": "v3-res-detail",
                                          "id": c.card_id},
                                  n_clicks=0, style={
                                      "background": "transparent",
                                      "color": _C_GRAY,
                                      "border": f"1px solid {_C_LINE}",
                                      "padding": "2px 8px",
                                      "cursor": "pointer",
                                      "fontFamily": _FONT,
                                  })),
        ]))

    table = html.Table([
        html.Thead(html.Tr([
            html.Th("Label",      style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "left"}),
            html.Th("Instrument", style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "left"}),
            html.Th("TF",         style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "left"}),
            html.Th("n",          style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "right"}),
            html.Th("IC_peak",    style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "right"}),
            html.Th("p_BH",       style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "right"}),
            html.Th(""),
        ])),
        html.Tbody(rows),
    ], style={"width": "100%", "borderCollapse": "collapse",
              "color": _C_TEXT, "fontFamily": _FONT, "fontSize": _FS_SM,
              "border": f"1px solid {_C_LINE}"})

    return html.Div([
        html.Div("REGISTRY", style={"color": _C_GRAY, "fontSize": "10px",
                                     "letterSpacing": "1px",
                                     "marginBottom": "12px"}),
        table if cards else html.Div("(keine validierten Karten — Scanner ausführen)",
                                       style={"color": _C_GRAY,
                                              "fontSize": _FS_SM}),
        html.Div(id="v3-res-detail-panel",
                 style={"marginTop": "20px"}),
    ])
```

- [ ] **Step 2: Add detail-panel callback**

Append to `register_research_callbacks`:
```python
    @app.callback(
        Output("v3-res-detail-panel", "children"),
        Input({"type": "v3-res-detail", "id": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _show_detail(_clicks):
        trig = callback_context.triggered_id
        if not isinstance(trig, dict):
            return no_update
        from src.research.signal_registry import SignalRegistry
        reg = SignalRegistry()
        card = reg.get(trig.get("id"))
        if card is None:
            return html.Div("(card not found)",
                            style={"color": _C_RED, "fontSize": _FS_SM})
        return _render_card_detail(card)


def _render_card_detail(card) -> html.Div:
    import plotly.graph_objects as go
    horizons = card.horizons
    xs = [h["n_bars"] for h in horizons]
    ic = [h["ic"]      for h in horizons]
    p  = [h["p_value"] for h in horizons]

    # IC-decay
    ic_fig = go.Figure([go.Bar(x=xs, y=ic, marker_color=_C_GREEN)])
    ic_fig.update_layout(
        title=dict(text=f"IC-Decay — {card.label}",
                   font=dict(color=_C_TEXT, family=_FONT, size=12)),
        paper_bgcolor=_C_BG, plot_bgcolor=_C_BG,
        font=dict(color=_C_TEXT, family=_FONT, size=11),
        xaxis=dict(title="Horizont (bars)", gridcolor=_C_LINE),
        yaxis=dict(title="IC",              gridcolor=_C_LINE,
                   zerolinecolor=_C_LINE),
        margin=dict(l=50, r=20, t=40, b=40),
        height=260,
    )

    # BH-rejection: sorted p-values + α/m * k line
    sp = sorted(p)
    n  = max(len(sp), 1)
    alpha = 0.05
    bh_line = [(k + 1) * alpha / n for k in range(n)]
    bh_fig = go.Figure([
        go.Scatter(x=list(range(1, n + 1)), y=sp, mode="markers+lines",
                   marker=dict(color=_C_TEXT), line=dict(color=_C_TEXT)),
        go.Scatter(x=list(range(1, n + 1)), y=bh_line, mode="lines",
                   line=dict(color=_C_GREEN, dash="dot"),
                   name="BH threshold"),
    ])
    bh_fig.update_layout(
        title=dict(text="BH-Rejection-Plot",
                   font=dict(color=_C_TEXT, family=_FONT, size=12)),
        paper_bgcolor=_C_BG, plot_bgcolor=_C_BG,
        font=dict(color=_C_TEXT, family=_FONT, size=11),
        xaxis=dict(title="Rank", gridcolor=_C_LINE),
        yaxis=dict(title="p",    gridcolor=_C_LINE,
                   zerolinecolor=_C_LINE),
        showlegend=False,
        margin=dict(l=50, r=20, t=40, b=40),
        height=260,
    )

    return html.Div([
        html.Div(card.label,
                 style={"color": _C_GREEN, "fontSize": _FS,
                        "marginBottom": "4px"}),
        html.Div(f"{card.instrument} · {card.timeframe} · "
                 f"p_BH={card.p_corrected:.4f} · n={card.n_signals}",
                 style={"color": _C_GRAY, "fontSize": _FS_SM,
                        "marginBottom": "4px"}),
        html.Div(card.l4_hint,
                 style={"color": _C_TEXT, "fontSize": _FS_SM,
                        "fontFamily": _FONT, "marginBottom": "16px"}),
        html.Div([
            dcc.Graph(figure=ic_fig,
                      config={"displayModeBar": False},
                      style={"width": "50%"}),
            dcc.Graph(figure=bh_fig,
                      config={"displayModeBar": False},
                      style={"width": "50%"}),
        ], style={"display": "flex"}),
    ], style={"border": f"1px solid {_C_LINE}", "padding": "16px",
              "borderRadius": "3px"})
```

- [ ] **Step 3: Smoke-test**

```bash
python -c "from src.view.tabs.research import registry_layout; print(registry_layout())"
```

Expected: prints a `Div` (no cards → shows fallback text).

- [ ] **Step 4: Commit**

```bash
git add src/view/tabs/research.py
git commit -m "feat(v3): registry view with IC-decay + BH-rejection plots"
```

---

### Task 9: Integration smoke test + Sidebar wiring polish

**Files:**
- Modify: `src/view/webviewer_v3.py` (final polish)

- [ ] **Step 1: Verify the dev sidebar opens files in the editor**

Open `src/view/tabs/editor.py` and confirm `register_editor_callbacks` listens to `Input("v3-editor-file", "data")` and loads the file content into the ACE editor when that store changes. If it currently triggers off a local file-list click, refactor to read from the top-level store. Run:

```bash
grep -n "v3-editor-file" src/view/tabs/editor.py
```

If the callback is keyed off the pattern `{"type": "v3-strat-item", "name": ALL}`, replace its `Input` with `Input("v3-editor-file", "data")` and read the file with `read_strategy_file(name)`.

- [ ] **Step 2: Verify the portfolio sidebar matches v2**

Manually navigate to PORTFOLIO mode. Sidebar should show v2's `build_sidebar()` (strategy radio + chart/section toggles). All three tabs (ANALYSE / TRADES / COMPARE) must render content identical to v2.

```bash
# Run a real backtest with v3 to ensure the prepared strats reach the tabs
python -m src.core.pipeline.runner --once
```

(or whatever the project's "run once" entry point is — see `feedback_l4_rules.md` / `run` skill).

- [ ] **Step 3: Full smoke test — three modes**

Start the app:
```bash
python -m src.view.webviewer_v3
```

In the browser:
1. Banner shows three mode buttons + DOCS, with PORTFOLIO highlighted in green by default.
2. PORTFOLIO mode: tab strip shows [ANALYSE] [TRADES] [COMPARE]; sidebar shows v2 ChartBuilder.
3. Click DEV: tab strip changes to [EDITOR] [CONFIG]; sidebar shows the strategy file list. Click a strategy → editor populates.
4. Click RESEARCH: tab strip [HYPOTHESEN] [SCANNER] [REGISTRY].
   - HYPOTHESEN: Kanban with 5 columns. "+ NEUE HYPOTHESE" opens the modal.
   - SCANNER: form on the left, log textarea on the right. Click "SCAN STARTEN" → log fills as blocks complete; BH summary appears at bottom; passing cards persisted under `signals/`.
   - REGISTRY: table populates from `signals/*.yaml`; click "⌄" → detail panel with IC and BH plots.
5. Sidebar collapse button (◀) hides the sidebar; ▶ restores.

- [ ] **Step 4: Verify v2 untouched**

```bash
git diff --stat HEAD~9 -- src/view/webviewer_v2.py src/view/chart_builder.py src/view/callbacks.py
```

Expected: empty output.

- [ ] **Step 5: Final commit**

If any polish edits were needed in this task:
```bash
git add -p src/view/webviewer_v3.py src/view/tabs/editor.py
git commit -m "fix(v3): cross-tab editor file store wiring + smoke-test polish"
```

If no further edits were needed, skip the commit and move on.

---

## Summary

After completing all 9 tasks:

- `src/research/` exposes `BarStudy` (Condition-aware), `SignalScanner` (BH-FDR), `SignalRegistry` (YAML cards + Kanban JSON).
- `src/view/api/research_api.py` provides 5 endpoints with a background scanner thread.
- `src/view/webviewer_v3.py` matches v2's visual blueprint with 3 modes and per-mode sidebar/tab strips.
- `src/view/tabs/research.py` provides Kanban, Scanner (live log + BH summary), and Registry (table + IC-decay + BH-rejection plots).
- PORTFOLIO mode is visually identical to v2 (re-uses `ChartBuilder` and the existing analyse/trades/compare layouts).
- DEV mode keeps the editor and config tabs; the strategy file list is now in the global sidebar.

All commits are independent, each accompanied by tests where the artifact is testable (TDD) and smoke tests where the UI is involved.
