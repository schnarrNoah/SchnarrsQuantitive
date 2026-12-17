# Research-Scanner v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Der Research-Scanner testet Signal-Ideen als deklarative L4-Templates (ohne Strategie-Coding) mit Kosten-EV, Block-Bootstrap, Zeitsplit-Stabilität und eigener Datenauswahl.

**Architecture:** Neue Schicht `signal_templates.py` (YAML-Templates → CandidateSpecs → restricted eval gegen L4-Namespace, FeatureDep-Auflösung), gehärtete Statistik in `bar_study.py` + neuem `src/core/math/bootstrap.py`, Scanner-Rewrite orchestriert beides. API lädt Daten selbst via `QuickBacktest.features()` (FeatureStore-Cache), UI bekommt Datenauswahl + Template-Verwaltung.

**Tech Stack:** Python 3.12 (venv), Polars, NumPy, PyYAML, Flask, Dash, pytest.

**Spec:** `docs/superpowers/specs/2026-07-16-research-scanner-v2-design.md`

## Global Constraints

- Tests IMMER mit `venv/bin/python -m pytest` ausführen (System-Python 3.9 kann die Syntax nicht).
- Alle neuen Funktions-Parameter keyword-only, keine Abkürzungen in Namen (User-Konvention).
- Template-Ausdrücke sind reine L4-Sprache: nur `asset`/`Session` im Namespace, kein `pl`, keine Builtins.
- Ein einziges `collect()` im Scanner (nach der FeatureDep-Auflösung) — keine internen collects.
- Docstrings/Kommentare auf Deutsch, im Stil der bestehenden Dateien.
- Commit-Messages enden mit `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.
- **Abweichung vom Spec-Beispiel (bewusst):** Parameter-Platzhalter stehen auch im `expr` in geschweiften Klammern (`asset.cvd_imbalance(ratio={ratio})`), Substitution per `repr()` — so ist der auf der Karte gespeicherte Ausdruck konkret und copy-paste-fertig.

## File Structure

| Datei | Verantwortung |
|---|---|
| `src/core/math/bootstrap.py` (neu) | Moving-Block-Bootstrap-Mitteltest (wiederverwendbar, Math-Roadmap) |
| `src/signals/asset.py`, `src/signals/asset_divergence.py` | 4 fehlende Kerzen-/CVD-Methoden für die Migration der Alt-Blöcke |
| `src/research/bar_study.py` | + Netto-EV je Richtung, `forward_returns()`, `peak_net()` |
| `src/research/signal_templates.py` (neu) | Template-Persistenz, Grid-Expansion, restricted eval, Dep-Auflösung |
| `src/research/signal_registry.py` | SignalCard-Erweiterung (direction, ev_net, split, template, expr) |
| `src/research/signal_scanner.py` | Rewrite: CandidateSpecs statt `_FEATURE_SETS`, neue Statistik-Pipeline |
| `signals/templates/*.yaml` (neu) | 7 Migrations-Templates (ersetzen die 12 Hardcoded-Blöcke) |
| `src/view/api/research_api.py` | Scan mit Datenauswahl, Template-CRUD, Assets-Route; `set_scan_data` entfällt |
| `src/view/webviewer_v3.py` | `set_scan_data`-Aufruf entfernen (Zeilen ~244–248) |
| `src/view/tabs/research.py` | Scanner-UI v2, Registry-Spalten, Kanban-Modal auf Templates |

---

### Task 1: Moving-Block-Bootstrap in `src/core/math/bootstrap.py`

**Files:**
- Create: `src/core/math/bootstrap.py`
- Modify: `src/core/math/__init__.py`
- Test: `tests/test_math_bootstrap.py`

**Interfaces:**
- Consumes: nichts (nur NumPy).
- Produces: `block_bootstrap_mean_test(values, *, block_length: int, n_resamples: int = 2000, seed: int | None = None) -> BlockBootstrapResult` mit Feldern `mean: float, ci_low: float, ci_high: float, p_value: float, n_resamples: int`. Task 6 ruft das mit Netto-Forward-Returns auf.

- [ ] **Step 1: Failing Tests schreiben**

```python
# tests/test_math_bootstrap.py
"""Moving-Block-Bootstrap — Kalibrierung und Randfälle."""
from __future__ import annotations

import numpy as np


def test_zero_mean_noise_is_not_significant():
    rng = np.random.default_rng(7)
    values = rng.normal(0.0, 1.0, size=500)
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test(values, block_length=5, seed=42)
    assert result.p_value > 0.05
    assert result.ci_low <= result.mean <= result.ci_high


def test_strong_shift_is_significant():
    rng = np.random.default_rng(7)
    values = rng.normal(1.0, 0.1, size=200)
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test(values, block_length=5, seed=42)
    assert result.p_value < 0.01
    assert result.mean > 0.9


def test_short_input_returns_degenerate_result():
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test([0.1, 0.2, 0.3], block_length=5, seed=42)
    assert result.p_value == 1.0
    assert result.n_resamples == 0


def test_nan_values_are_dropped():
    values = [0.5] * 50 + [float("nan")] * 5
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test(values, block_length=3, seed=42)
    assert abs(result.mean - 0.5) < 1e-9


def test_seed_makes_result_deterministic():
    rng = np.random.default_rng(3)
    values = rng.normal(0.01, 0.5, size=300)
    from src.core.math.bootstrap import block_bootstrap_mean_test
    a = block_bootstrap_mean_test(values, block_length=10, seed=1)
    b = block_bootstrap_mean_test(values, block_length=10, seed=1)
    assert a.p_value == b.p_value and a.ci_low == b.ci_low


def test_block_length_longer_than_series_is_clamped():
    rng = np.random.default_rng(5)
    values = rng.normal(0.0, 1.0, size=30)
    from src.core.math.bootstrap import block_bootstrap_mean_test
    result = block_bootstrap_mean_test(values, block_length=100, seed=42)
    assert 0.0 <= result.p_value <= 1.0
```

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/test_math_bootstrap.py -v`
Expected: FAIL / ERROR mit `ModuleNotFoundError: No module named 'src.core.math.bootstrap'`

- [ ] **Step 3: Implementierung**

```python
# src/core/math/bootstrap.py
"""
Moving-Block-Bootstrap — Mitteltest für autokorrelierte Reihen.

Überlappende Forward-Returns verletzen die iid-Annahme des t-Tests;
der Block-Bootstrap resampelt zusammenhängende Blöcke und erhält so
die Autokorrelationsstruktur. p-Wert zweiseitig gegen H₀: E[x] = 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlockBootstrapResult:
    mean: float
    ci_low: float
    ci_high: float
    p_value: float
    n_resamples: int


def block_bootstrap_mean_test(
    values,
    *,
    block_length: int,
    n_resamples: int = 2000,
    seed: int | None = None,
) -> BlockBootstrapResult:
    """
    Testet ob der Mittelwert von `values` signifikant von 0 abweicht.

    Args:
        values:       Zeitlich geordnete Werte (Nulls/NaN werden entfernt).
        block_length: Blocklänge in Beobachtungen — für Forward-Returns
                      mit Horizont h ist h die natürliche Wahl.
        n_resamples:  Anzahl Bootstrap-Wiederholungen.
        seed:         Seed für Reproduzierbarkeit (Tests/Scanner).
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    observed = float(np.mean(arr)) if n else 0.0
    if n < 10:
        return BlockBootstrapResult(observed, observed, observed, 1.0, 0)

    length   = max(1, min(int(block_length), n))
    n_blocks = int(np.ceil(n / length))
    rng      = np.random.default_rng(seed)
    starts   = rng.integers(0, n - length + 1, size=(n_resamples, n_blocks))
    offsets  = np.arange(length)
    idx      = (starts[:, :, None] + offsets[None, None, :]) \
                   .reshape(n_resamples, -1)[:, :n]
    means    = arr[idx].mean(axis=1)

    # Zentrieren = Verteilung unter H₀ (Mittelwert 0)
    deltas  = means - observed
    p_value = (1.0 + np.sum(np.abs(deltas) >= abs(observed))) / (n_resamples + 1.0)
    ci_low, ci_high = np.percentile(means, [2.5, 97.5])
    return BlockBootstrapResult(
        mean=observed,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=float(min(p_value, 1.0)),
        n_resamples=n_resamples,
    )
```

In `src/core/math/__init__.py` ergänzen:

```python
from src.core.math.bootstrap import block_bootstrap_mean_test, BlockBootstrapResult
```

und beide Namen in `__all__` aufnehmen.

- [ ] **Step 4: Tests laufen lassen — müssen passen**

Run: `venv/bin/python -m pytest tests/test_math_bootstrap.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/core/math/bootstrap.py src/core/math/__init__.py tests/test_math_bootstrap.py
git commit -m "feat(math): moving-block bootstrap mean test for autocorrelated series"
```

---

### Task 2: BarStudy — Netto-EV, `forward_returns()`, `peak_net()`

**Files:**
- Modify: `src/research/bar_study.py` (HorizonStats ~Zeile 63, StudyResult ~Zeile 76, `study()` ~Zeile 193, `_compute_horizons()` ~Zeile 314)
- Test: `tests/test_bar_study.py` (ergänzen)

**Interfaces:**
- Consumes: nichts Neues.
- Produces (für Task 6):
  - `HorizonStats` neue Felder `ev_net_long: float = 0.0`, `ev_net_short: float = 0.0`
  - `BarStudy.study(condition, label="Signal", horizons=(1,3,5,10,20), segment_by=None, roundtrip_cost: float = 0.0) -> StudyResult`
  - `BarStudy.forward_returns(condition, *, horizon: int) -> np.ndarray` — Occurrence-Level-Forward-Returns (brutto, Long-Sicht)
  - `StudyResult.peak_net(self) -> tuple[HorizonStats, str] | None` — (Stats am Peak-Horizont, `"long"`/`"short"`); Peak = max. Netto-EV über beide Richtungen; `None` wenn kein Horizont ≥ 5 Occurrences hat.

- [ ] **Step 1: Failing Tests schreiben** (an `tests/test_bar_study.py` anhängen)

```python
# ── Netto-EV & peak_net (Scanner v2) ─────────────────────────────────────────

def _drift_df(n: int = 400, step: float = 1.0) -> pl.DataFrame:
    """Monoton steigender Preis → Forward-Return bei jedem Horizont positiv."""
    return pl.DataFrame({
        "c":    [100.0 + step * i for i in range(n)],
        "flag": [True] * n,
    })


def test_study_computes_net_ev_both_directions():
    from src.research.bar_study import BarStudy
    bs = BarStudy(_drift_df())
    result = bs.study(pl.col("flag"), horizons=[5], roundtrip_cost=0.001)
    h = result.horizons[0]
    assert abs(h.ev_net_long - (h.mean_ret - 0.001)) < 1e-12
    assert abs(h.ev_net_short - (-h.mean_ret - 0.001)) < 1e-12


def test_net_ev_defaults_to_gross_when_cost_zero():
    from src.research.bar_study import BarStudy
    bs = BarStudy(_drift_df())
    h = bs.study(pl.col("flag"), horizons=[5]).horizons[0]
    assert abs(h.ev_net_long - h.mean_ret) < 1e-12


def test_peak_net_picks_direction_and_horizon():
    from src.research.bar_study import BarStudy
    bs = BarStudy(_drift_df())
    result = bs.study(pl.col("flag"), horizons=[1, 5, 20], roundtrip_cost=0.0001)
    stats, direction = result.peak_net()
    assert direction == "long"
    assert stats.n_bars == 20  # steigender Preis → längster Horizont = größter EV


def test_peak_net_detects_short_edge():
    from src.research.bar_study import BarStudy
    df = pl.DataFrame({
        "c":    [100.0 - 0.5 * i for i in range(400)],
        "flag": [True] * 400,
    })
    result = BarStudy(df).study(pl.col("flag"), horizons=[5], roundtrip_cost=0.0001)
    stats, direction = result.peak_net()
    assert direction == "short"
    assert stats.ev_net_short > 0


def test_peak_net_none_when_too_few_occurrences():
    from src.research.bar_study import BarStudy
    df = pl.DataFrame({
        "c":    [100.0 + i for i in range(50)],
        "flag": [True, True] + [False] * 48,
    })
    result = BarStudy(df).study(pl.col("flag"), horizons=[5])
    assert result.peak_net() is None


def test_forward_returns_matches_manual_computation():
    from src.research.bar_study import BarStudy
    df = _drift_df(n=20, step=1.0)
    fwd = BarStudy(df).forward_returns(pl.col("flag"), horizon=3)
    assert len(fwd) == 17
    assert abs(fwd[0] - (103.0 - 100.0) / 100.0) < 1e-12
```

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/test_bar_study.py -v -k "net_ev or peak_net or forward_returns"`
Expected: FAIL mit `TypeError: ... unexpected keyword argument 'roundtrip_cost'` bzw. `AttributeError: ... 'peak_net'`

- [ ] **Step 3: Implementierung**

`HorizonStats` erweitern (Felder mit Default anhängen):

```python
@dataclass
class HorizonStats:
    """Statistiken für einen Forward-Horizont."""
    n_bars: int
    n: int
    mean_ret: float
    std_ret: float
    t_stat: float
    p_value: float
    win_rate: float
    ic: float
    ev_net_long: float = 0.0    # mean_ret − Roundtrip-Kosten
    ev_net_short: float = 0.0   # −mean_ret − Roundtrip-Kosten
```

`study()` bekommt `roundtrip_cost: float = 0.0` und reicht es an `_compute_horizons(mask, list(horizons), roundtrip_cost)` durch (auch im `segment_by`-Zweig). In `_compute_horizons(self, mask, horizons, roundtrip_cost: float = 0.0)`:

```python
# im Degenerat-Fall (nv < 5):
stats.append(HorizonStats(
    n_bars=h, n=nv,
    mean_ret=0.0, std_ret=0.0, t_stat=0.0, p_value=1.0,
    win_rate=0.0, ic=0.0,
    ev_net_long=-roundtrip_cost, ev_net_short=-roundtrip_cost,
))

# im Normalfall zusätzlich:
stats.append(HorizonStats(
    n_bars=h, n=nv,
    mean_ret=mean_r, std_ret=std_r,
    t_stat=t_stat, p_value=p_value,
    win_rate=win_rate, ic=ic,
    ev_net_long=mean_r - roundtrip_cost,
    ev_net_short=-mean_r - roundtrip_cost,
))
```

Neue Methode auf `BarStudy` (unter `study()`):

```python
def forward_returns(self, condition, *, horizon: int) -> np.ndarray:
    """Brutto-Forward-Returns (Long-Sicht) aller Signal-Occurrences."""
    mask    = self._eval_condition(_unwrap(condition))
    indices = np.where(mask)[0]
    valid   = indices[indices + horizon < len(self._prices)]
    return (self._prices[valid + horizon] - self._prices[valid]) / self._prices[valid]
```

Neue Methode auf `StudyResult`:

```python
def peak_net(self) -> "tuple[HorizonStats, str] | None":
    """(Stats, Richtung) am Horizont mit maximalem Netto-EV — None wenn überall n < 5."""
    best: tuple[HorizonStats, str, float] | None = None
    for h in self.horizons:
        if h.n < 5:
            continue
        for direction, ev in (("long", h.ev_net_long), ("short", h.ev_net_short)):
            if best is None or ev > best[2]:
                best = (h, direction, ev)
    return (best[0], best[1]) if best else None
```

- [ ] **Step 4: Alle BarStudy-Tests laufen lassen**

Run: `venv/bin/python -m pytest tests/test_bar_study.py -v`
Expected: alle passed (auch die Bestandstests — neue Felder haben Defaults)

- [ ] **Step 5: Commit**

```bash
git add src/research/bar_study.py tests/test_bar_study.py
git commit -m "feat(research): net EV per direction, forward_returns and peak_net in BarStudy"
```

---

### Task 3: Fehlende Asset-Methoden (`cvd_imbalance`, Kerzen-Body/Wick)

Die Migration der 12 Alt-Blöcke braucht 4 Methoden, die es im Builder noch nicht gibt (die alten `l4_hint`s wie `asset.cvd_imbalance(1.5)` waren aspirational).

**Files:**
- Modify: `src/signals/asset_divergence.py` (neben `cvd_rising`, ~Zeile 126)
- Modify: `src/signals/asset.py` (neben `is_bullish`, ~Zeile 158)
- Test: `tests/test_asset_candle_methods.py` (neu)

**Interfaces:**
- Produces (für Task 6-Migrations-Templates):
  - `Asset.cvd_imbalance(*, ratio: float = 1.5) -> Condition` — `buy_vol > sell_vol * ratio`
  - `Asset.has_wide_body(*, threshold: float = 0.5) -> Condition` — |Body| > threshold × Range
  - `Asset.has_narrow_body(*, threshold: float = 0.3) -> Condition` — |Body| < threshold × Range
  - `Asset.has_upper_wick() -> Condition` — oberer Docht länger als unterer

- [ ] **Step 1: Failing Tests schreiben**

```python
# tests/test_asset_candle_methods.py
"""Kerzen-Body/Wick- und CVD-Imbalance-Methoden (Scanner-v2-Migration)."""
from __future__ import annotations

import polars as pl

from src.signals.asset import Asset


def _df() -> pl.DataFrame:
    return pl.DataFrame({
        #        wide-bull   narrow      upper-wick
        "o":       [100.0,    100.0,      100.0],
        "h":       [111.0,    110.0,      110.0],
        "l":       [ 99.0,     98.0,       99.0],
        "c":       [110.0,    101.0,      100.5],
        "buy_vol": [200.0,    100.0,      100.0],
        "sell_vol":[100.0,    100.0,      300.0],
    })


def test_cvd_imbalance_ratio():
    cond = Asset().cvd_imbalance(ratio=1.5)
    out = _df().select(cond.expr.alias("x"))["x"].to_list()
    assert out == [True, False, False]


def test_has_wide_body():
    cond = Asset().has_wide_body(threshold=0.5)
    out = _df().select(cond.expr.alias("x"))["x"].to_list()
    assert out == [True, False, False]


def test_has_narrow_body():
    cond = Asset().has_narrow_body(threshold=0.3)
    out = _df().select(cond.expr.alias("x"))["x"].to_list()
    assert out == [False, True, True]


def test_has_upper_wick():
    cond = Asset().has_upper_wick()
    out = _df().select(cond.expr.alias("x"))["x"].to_list()
    # Kerze 3: oberer Docht 9.5 > unterer 1.0 → True; Kerze 1: 1.0 vs 1.0 → False
    assert out == [False, True, True]


def test_methods_return_condition():
    from src.signals.builder import Condition
    a = Asset()
    for cond in (a.cvd_imbalance(ratio=2.0), a.has_wide_body(),
                 a.has_narrow_body(), a.has_upper_wick()):
        assert isinstance(cond, Condition)
```

Hinweis zur Testlogik: Kerze 2 (o=100, h=110, l=98, c=101) hat oberen Docht 9.0 > unteren 2.0 → `has_upper_wick` True; Body 1.0 < 0.3 × 12.0 → `has_narrow_body` True.

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/test_asset_candle_methods.py -v`
Expected: FAIL mit `AttributeError: 'Asset' object has no attribute 'cvd_imbalance'`

- [ ] **Step 3: Implementierung**

In `src/signals/asset_divergence.py` (neben `cvd_rising`):

```python
def cvd_imbalance(self, *, ratio: float = 1.5) -> "Condition":
    """True wenn das Buy-Volumen das Sell-Volumen um Faktor `ratio` übersteigt."""
    return Condition(
        pl.col(self._col("buy_vol")) > pl.col(self._col("sell_vol")) * ratio
    )
```

In `src/signals/asset.py` (neben `is_bullish`/`is_bearish`):

```python
def has_wide_body(self, *, threshold: float = 0.5) -> Condition:
    """True wenn der Kerzen-Body mehr als `threshold` × Range ausmacht."""
    body = (self._c() - self._o()).abs()
    return Condition(body > (self._h() - self._l()) * threshold)

def has_narrow_body(self, *, threshold: float = 0.3) -> Condition:
    """True wenn der Kerzen-Body weniger als `threshold` × Range ausmacht."""
    body = (self._c() - self._o()).abs()
    return Condition(body < (self._h() - self._l()) * threshold)

def has_upper_wick(self) -> Condition:
    """True wenn der obere Docht länger ist als der untere."""
    upper = self._h() - pl.max_horizontal(self._o(), self._c())
    lower = pl.min_horizontal(self._o(), self._c()) - self._l()
    return Condition(upper > lower)
```

- [ ] **Step 4: Tests laufen lassen — müssen passen**

Run: `venv/bin/python -m pytest tests/test_asset_candle_methods.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/signals/asset.py src/signals/asset_divergence.py tests/test_asset_candle_methods.py
git commit -m "feat(signals): cvd_imbalance and candle body/wick conditions for scanner templates"
```

---

### Task 4: `src/research/signal_templates.py` — Templates, Expansion, Eval, Deps

**Files:**
- Create: `src/research/signal_templates.py`
- Test: `tests/test_signal_templates.py`

**Interfaces:**
- Consumes: `SIGNALS_DIR` aus `signal_registry`, `Asset`/`Session`/`Condition` aus `src.signals`.
- Produces (für Tasks 6/7/8):
  - `TEMPLATES_DIR: Path` (= `SIGNALS_DIR / "templates"`)
  - `class TemplateError(ValueError)`
  - `SignalTemplate(name: str, label: str, group: str, expr: str, params: dict[str, list])` (frozen dataclass)
  - `CandidateSpec(label: str, group: str, expr_text: str, template: str, params: dict)` (frozen dataclass; `expr_text` ist der konkrete, formatierte Ausdruck)
  - `load_templates(*, directory: Path | None = None) -> list[SignalTemplate]`
  - `save_template(template: SignalTemplate, *, directory: Path | None = None) -> Path`
  - `delete_template(name: str, *, directory: Path | None = None) -> bool`
  - `expand_template(template: SignalTemplate) -> list[CandidateSpec]`
  - `evaluate_expression(expr_text: str) -> Condition` (wirft `TemplateError`)
  - `resolve_feature_deps(lf: pl.LazyFrame, conditions: Iterable[Condition]) -> pl.LazyFrame`
  - `parse_params_text(text: str) -> dict[str, list]` — UI-Helfer, Format `"ratio=1.5,2.0; period=10,20"`

- [ ] **Step 1: Failing Tests schreiben**

```python
# tests/test_signal_templates.py
"""Signal-Templates — Persistenz, Grid-Expansion, restricted eval, Dep-Auflösung."""
from __future__ import annotations

import polars as pl
import pytest


def _template(**overrides):
    from src.research.signal_templates import SignalTemplate
    base = dict(
        name="cvd_test", label="CVD {ratio}x", group="orderflow",
        expr="asset.cvd_imbalance(ratio={ratio})", params={"ratio": [1.5, 2.0]},
    )
    base.update(overrides)
    return SignalTemplate(**base)


# ── Expansion ────────────────────────────────────────────────────────────────

def test_expand_builds_cartesian_grid():
    from src.research.signal_templates import expand_template
    specs = expand_template(_template(params={"ratio": [1.5, 2.0], "x": [1]}))
    assert len(specs) == 2
    assert specs[0].expr_text == "asset.cvd_imbalance(ratio=1.5)"
    assert specs[0].params == {"ratio": 1.5, "x": 1}


def test_expand_substitutes_label_and_repr_strings():
    from src.research.signal_templates import expand_template
    t = _template(label="Session {code}", expr="Session({code}).is_active()",
                  params={"code": ["lo", "ny"]})
    specs = expand_template(t)
    assert specs[0].label == "Session lo"
    assert specs[0].expr_text == "Session('lo').is_active()"


def test_expand_without_params_returns_single_spec():
    from src.research.signal_templates import expand_template
    specs = expand_template(_template(label="Bullish", expr="asset.is_bullish()",
                                      params={}))
    assert len(specs) == 1
    assert specs[0].expr_text == "asset.is_bullish()"
    assert specs[0].template == "cvd_test"


# ── Evaluation ───────────────────────────────────────────────────────────────

def test_evaluate_valid_expression_returns_condition():
    from src.research.signal_templates import evaluate_expression
    from src.signals.builder import Condition
    cond = evaluate_expression('asset.is_bullish() & Session("lo").is_active()')
    assert isinstance(cond, Condition)


def test_evaluate_rejects_syntax_error():
    from src.research.signal_templates import TemplateError, evaluate_expression
    with pytest.raises(TemplateError):
        evaluate_expression("asset.is_bullish((")


def test_evaluate_rejects_unknown_names_and_builtins():
    from src.research.signal_templates import TemplateError, evaluate_expression
    with pytest.raises(TemplateError):
        evaluate_expression("__import__('os').getcwd()")
    with pytest.raises(TemplateError):
        evaluate_expression("pl.col('c') > 0")


def test_evaluate_rejects_non_condition_result():
    from src.research.signal_templates import TemplateError, evaluate_expression
    with pytest.raises(TemplateError):
        evaluate_expression("asset.close")   # pl.Expr (Float) ist keine Bedingung


# ── FeatureDep-Auflösung ─────────────────────────────────────────────────────

def test_resolve_feature_deps_applies_and_dedupes():
    from src.research.signal_templates import resolve_feature_deps
    from src.signals.builder import Condition, FeatureDep

    calls = []
    def add_col(lf):
        calls.append(1)
        return lf.with_columns(pl.lit(1).alias("dep_col"))

    dep = FeatureDep("dep_key", add_col)
    c1 = Condition(pl.col("c") > 0, _feature_deps=[dep])
    c2 = Condition(pl.col("c") < 0, _feature_deps=[dep])

    lf = resolve_feature_deps(pl.DataFrame({"c": [1.0]}).lazy(), [c1, c2])
    assert "dep_col" in lf.collect().columns
    assert len(calls) == 1  # dedupliziert über dep.key


# ── Persistenz ───────────────────────────────────────────────────────────────

def test_save_load_delete_roundtrip(tmp_path):
    from src.research.signal_templates import (
        delete_template, load_templates, save_template,
    )
    t = _template()
    save_template(t, directory=tmp_path)
    loaded = load_templates(directory=tmp_path)
    assert loaded == [t]
    assert delete_template("cvd_test", directory=tmp_path) is True
    assert load_templates(directory=tmp_path) == []


def test_save_rejects_invalid_name(tmp_path):
    from src.research.signal_templates import TemplateError, save_template
    with pytest.raises(TemplateError):
        save_template(_template(name="../evil"), directory=tmp_path)


# ── parse_params_text ────────────────────────────────────────────────────────

def test_parse_params_text_types_and_groups():
    from src.research.signal_templates import parse_params_text
    out = parse_params_text("ratio=1.5,2.0; period=10,20; code=lo,ny")
    assert out == {"ratio": [1.5, 2.0], "period": [10, 20], "code": ["lo", "ny"]}


def test_parse_params_text_empty():
    from src.research.signal_templates import parse_params_text
    assert parse_params_text("") == {}
```

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/test_signal_templates.py -v`
Expected: ERROR mit `ModuleNotFoundError: No module named 'src.research.signal_templates'`

- [ ] **Step 3: Implementierung**

```python
# src/research/signal_templates.py
"""
Signal-Templates — deklarative Signal-Blöcke für den Scanner.

Ein Template ist eine YAML-Datei in signals/templates/ mit einem
L4-Ausdruck (asset/Session-Sprache) und optionalem Parameter-Grid.
{param}-Platzhalter in expr und label werden bei der Expansion ersetzt
(expr per repr(), label per str()).
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import polars as pl
import yaml

from src.research.signal_registry import SIGNALS_DIR
from src.signals.asset import Asset
from src.signals.builder import Condition
from src.signals.session import Session


TEMPLATES_DIR = SIGNALS_DIR / "templates"

_NAME_RE = re.compile(r"^[a-z0-9_]+$")


class TemplateError(ValueError):
    """Ungültiges Template oder nicht auswertbarer Ausdruck."""


@dataclass(frozen=True)
class SignalTemplate:
    name: str                       # Dateiname-Stem, [a-z0-9_]
    label: str
    group: str
    expr: str                       # L4-Ausdruck mit {param}-Platzhaltern
    params: dict = field(default_factory=dict)   # {param: [wert, ...]}

    def __post_init__(self):
        if not _NAME_RE.fullmatch(self.name or ""):
            raise TemplateError(f"Ungültiger Template-Name: {self.name!r}")


@dataclass(frozen=True)
class CandidateSpec:
    label: str
    group: str
    expr_text: str                  # konkreter, formatierter Ausdruck
    template: str                   # Herkunfts-Template ("" für Ad-hoc)
    params: dict = field(default_factory=dict)


# ── Persistenz ────────────────────────────────────────────────────────────────

def _resolve_directory(directory: "Path | None") -> Path:
    return Path(directory) if directory is not None else TEMPLATES_DIR


def save_template(template: SignalTemplate, *, directory: "Path | None" = None) -> Path:
    base = _resolve_directory(directory)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{template.name}.yaml"
    data = {
        "label":  template.label,
        "group":  template.group,
        "expr":   template.expr,
        "params": dict(template.params),
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                    encoding="utf-8")
    return path


def load_templates(*, directory: "Path | None" = None) -> list[SignalTemplate]:
    base = _resolve_directory(directory)
    if not base.exists():
        return []
    out: list[SignalTemplate] = []
    for f in sorted(base.glob("*.yaml")):
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                out.append(SignalTemplate(
                    name=f.stem,
                    label=data.get("label", f.stem),
                    group=data.get("group", ""),
                    expr=data["expr"],
                    params=dict(data.get("params") or {}),
                ))
        except (TemplateError, KeyError, yaml.YAMLError):
            continue
    return out


def delete_template(name: str, *, directory: "Path | None" = None) -> bool:
    if not _NAME_RE.fullmatch(name or ""):
        raise TemplateError(f"Ungültiger Template-Name: {name!r}")
    path = _resolve_directory(directory) / f"{name}.yaml"
    if not path.exists():
        return False
    path.unlink()
    return True


# ── Expansion ─────────────────────────────────────────────────────────────────

def expand_template(template: SignalTemplate) -> list[CandidateSpec]:
    """Kartesisches Parameter-Grid → ein CandidateSpec pro Kombination."""
    if not template.params:
        return [CandidateSpec(
            label=template.label, group=template.group,
            expr_text=template.expr, template=template.name, params={},
        )]
    keys = list(template.params.keys())
    out: list[CandidateSpec] = []
    for values in itertools.product(*(template.params[k] for k in keys)):
        combo = dict(zip(keys, values))
        out.append(CandidateSpec(
            label=template.label.format(**combo),
            group=template.group,
            expr_text=template.expr.format(**{k: repr(v) for k, v in combo.items()}),
            template=template.name,
            params=combo,
        ))
    return out


# ── Evaluation (restricted) ───────────────────────────────────────────────────

def evaluate_expression(expr_text: str) -> Condition:
    """
    Wertet einen L4-Ausdruck im eingeschränkten Namespace aus.

    Erlaubt: asset (Asset()), Session. Keine Builtins, kein Polars —
    L4-Regel 1 gilt auch für Templates.
    """
    namespace = {"asset": Asset(), "Session": Session}
    try:
        result = eval(compile(expr_text, "<signal-template>", "eval"),
                      {"__builtins__": {}}, namespace)
    except Exception as exc:
        raise TemplateError(f"Ausdruck nicht auswertbar: {exc}") from exc
    if isinstance(result, Condition):
        return result
    if isinstance(result, pl.Expr):
        return Condition(result)
    raise TemplateError(
        f"Ausdruck ergibt {type(result).__name__} — erwartet eine Bedingung "
        f"(Condition), z.B. asset.is_bullish()."
    )


# ── FeatureDep-Auflösung ──────────────────────────────────────────────────────

def resolve_feature_deps(
    lf: pl.LazyFrame, conditions: Iterable[Condition]
) -> pl.LazyFrame:
    """Wendet alle FeatureDeps der Conditions dedupliziert auf den LazyFrame an."""
    seen: set[str] = set()
    for cond in conditions:
        for dep in cond._feature_deps:
            if dep.key not in seen:
                seen.add(dep.key)
                lf = dep.fn(lf)
    return lf


# ── UI-Helfer ─────────────────────────────────────────────────────────────────

def _coerce(raw: str):
    raw = raw.strip()
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_params_text(text: str) -> dict[str, list]:
    """Parst 'ratio=1.5,2.0; period=10,20' → {"ratio": [1.5, 2.0], ...}."""
    out: dict[str, list] = {}
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise TemplateError(f"Parameter ohne '=': {part!r}")
        key, values = part.split("=", 1)
        out[key.strip()] = [_coerce(v) for v in values.split(",") if v.strip()]
    return out
```

- [ ] **Step 4: Tests laufen lassen — müssen passen**

Run: `venv/bin/python -m pytest tests/test_signal_templates.py -v`
Expected: 13 passed

- [ ] **Step 5: Commit**

```bash
git add src/research/signal_templates.py tests/test_signal_templates.py
git commit -m "feat(research): declarative signal templates with grid expansion and restricted L4 eval"
```

---

### Task 5: SignalCard-Erweiterung (direction, ev_net, split, template, expr)

**Files:**
- Modify: `src/research/signal_registry.py` (SignalCard ~Zeile 29)
- Test: `tests/test_signal_registry.py` (ergänzen)

**Interfaces:**
- Produces (für Tasks 6/8): `SignalCard` neue Felder (alle mit Default → alte YAMLs bleiben lesbar):
  - `expr: str = ""` — ersetzt `l4_hint` (Attribut `l4_hint` wird ENTFERNT; `from_dict` fällt auf altes `l4_hint`-Feld zurück)
  - `direction: str = "long"`, `ev_net: float = 0.0`, `cost_assumption: float = 0.0`
  - `split_halves: list = []`, `template: str = ""`, `params: dict = {}`
- `card_id` unverändert (hasht weiter `raw_expr`).

- [ ] **Step 1: Failing Tests schreiben** (an `tests/test_signal_registry.py` anhängen)

```python
# ── Scanner-v2-Felder ────────────────────────────────────────────────────────

def _v2_card_dict():
    return {
        "label": "CVD 2.0x", "instrument": "BTCUSDT", "timeframe": "1m",
        "raw_expr": "asset.cvd_imbalance(ratio=2.0)",
        "expr": "asset.cvd_imbalance(ratio=2.0)",
        "p_corrected": 0.01, "status": "PASS",
        "n_total": 1000, "n_signals": 50, "signal_rate": 0.05,
        "horizons": [],
        "direction": "short", "ev_net": 0.0012, "cost_assumption": 0.0012,
        "split_halves": [0.001, 0.0014],
        "template": "cvd_imbalance", "params": {"ratio": 2.0},
    }


def test_card_v2_roundtrip(tmp_path):
    from src.research.signal_registry import SignalCard, SignalRegistry
    card = SignalCard.from_dict(_v2_card_dict())
    reg = SignalRegistry(tmp_path)
    reg.add(card)
    loaded = reg.get(card.card_id)
    assert loaded.direction == "short"
    assert loaded.ev_net == 0.0012
    assert loaded.split_halves == [0.001, 0.0014]
    assert loaded.template == "cvd_imbalance"
    assert loaded.params == {"ratio": 2.0}
    assert loaded.expr == "asset.cvd_imbalance(ratio=2.0)"


def test_old_card_without_v2_fields_still_loads():
    from src.research.signal_registry import SignalCard
    old = {
        "label": "Alt", "instrument": "BTCUSDT", "timeframe": "1m",
        "raw_expr": "(A) & (B)", "l4_hint": "asset.is_bullish()",
        "p_corrected": 0.02, "status": "PASS",
        "n_total": 100, "n_signals": 10, "signal_rate": 0.1, "horizons": [],
    }
    card = SignalCard.from_dict(old)
    assert card.direction == "long"
    assert card.ev_net == 0.0
    assert card.expr == "asset.is_bullish()"   # Fallback auf l4_hint
```

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/test_signal_registry.py -v -k "v2 or old_card"`
Expected: FAIL mit `TypeError` (unbekannte Felder) bzw. `AttributeError`

- [ ] **Step 3: Implementierung**

`SignalCard` umbauen — `l4_hint` durch `expr` ersetzen, neue Felder mit Defaults anhängen:

```python
@dataclass
class SignalCard:
    label:       str
    instrument:  str
    timeframe:   str
    raw_expr:    str
    expr:        str
    p_corrected: float
    status:      str
    n_total:     int
    n_signals:   int
    signal_rate: float
    horizons:    list[dict] = field(default_factory=list)
    direction:       str   = "long"
    ev_net:          float = 0.0
    cost_assumption: float = 0.0
    split_halves:    list  = field(default_factory=list)
    template:        str   = ""
    params:          dict  = field(default_factory=dict)
```

`to_dict()` um alle neuen Felder ergänzen (`"expr": self.expr` statt `"l4_hint"`); `from_dict()`:

```python
expr        = d.get("expr") or d.get("l4_hint", ""),
direction   = d.get("direction", "long"),
ev_net      = float(d.get("ev_net", 0.0)),
cost_assumption = float(d.get("cost_assumption", 0.0)),
split_halves = list(d.get("split_halves") or []),
template    = d.get("template", ""),
params      = dict(d.get("params") or {}),
```

Danach alle `l4_hint`-Zugriffe im Repo prüfen: `grep -rn "l4_hint" src/ tests/` — Treffer in `signal_scanner.py`/`bar_study.py` werden in Task 6 entfernt, Treffer in `src/view/tabs/research.py` in Task 8. Treffer in bestehenden Tests auf `expr` umstellen.

- [ ] **Step 4: Tests laufen lassen**

Run: `venv/bin/python -m pytest tests/test_signal_registry.py -v`
Expected: alle passed

- [ ] **Step 5: Commit**

```bash
git add src/research/signal_registry.py tests/test_signal_registry.py
git commit -m "feat(research): extend SignalCard with direction, net EV, split, template origin"
```

---

### Task 6: Scanner-Rewrite + Migrations-Templates

**Files:**
- Rewrite: `src/research/signal_scanner.py`
- Modify: `src/research/bar_study.py` (`to_signal_card()` entfernen, ~Zeile 96–130 — wird nach dem Rewrite von niemandem mehr benutzt)
- Create: `signals/templates/cvd_imbalance.yaml`, `session_active.yaml`, `bullish_candle.yaml`, `bearish_candle.yaml`, `upper_wick.yaml`, `wide_body.yaml`, `narrow_body.yaml`
- Rewrite: `tests/test_signal_scanner.py`

**Interfaces:**
- Consumes: Tasks 1–5 (`block_bootstrap_mean_test`, `roundtrip_cost`/`peak_net`/`forward_returns`, `CandidateSpec`/`evaluate_expression`/`resolve_feature_deps`, `SignalCard`).
- Produces (für Task 7):
  - `DEFAULT_ROUNDTRIP_COST: float` (aus config: `ENTRY_FEE_RATE + EXIT_FEE_RATE + 2 * SLIPPAGE`)
  - `SignalScanner(df, *, candidates: Sequence[CandidateSpec], combine: int = 1, alpha: float = 0.05, horizons=(1, 3, 5, 10, 20), roundtrip_cost: float | None = None, n_resamples: int = 2000, seed: int | None = None)`
  - `SignalScanner.scan(progress=None) -> list[ScanResult]` — progress-Callback `(done, total, result)` wie bisher
  - `ScanResult`-Felder: `label, group, expr_text, template, params, direction, peak_horizon, ev_net, split_halves, split_stable, study_result, p_raw, p_corrected, passed, fail_reason`
  - `SignalScanner.to_registry(registry, *, instrument: str, timeframe: str) -> int`

- [ ] **Step 1: Failing Tests schreiben** (`tests/test_signal_scanner.py` komplett ersetzen)

```python
# tests/test_signal_scanner.py
"""SignalScanner v2 — Kandidaten-Pipeline, Kosten, Split, Bootstrap, BH."""
from __future__ import annotations

import numpy as np
import polars as pl

from src.research.signal_templates import CandidateSpec


def _df(n: int = 600, *, drift: float = 0.5, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    prices = 100.0 + drift * np.arange(n) + rng.normal(0, 0.05, n)
    return pl.DataFrame({
        "o": prices, "h": prices + 1.0, "l": prices - 1.0, "c": prices,
        "buy_vol":  np.full(n, 200.0),
        "sell_vol": np.full(n, 100.0),
    })


def _cand(expr="asset.cvd_imbalance(ratio=1.5)", label="CVD", group="orderflow"):
    return CandidateSpec(label=label, group=group, expr_text=expr,
                         template="cvd_imbalance", params={"ratio": 1.5})


def test_scan_passes_strong_edge_with_low_cost():
    from src.research.signal_scanner import SignalScanner
    scanner = SignalScanner(_df(), candidates=[_cand()],
                            roundtrip_cost=0.0001, seed=42)
    results = scanner.scan()
    assert len(results) == 1
    r = results[0]
    assert r.passed is True
    assert r.direction == "long"
    assert r.ev_net > 0
    assert r.split_stable is True
    assert r.fail_reason == ""


def test_scan_fails_when_costs_eat_the_edge():
    from src.research.signal_scanner import SignalScanner
    scanner = SignalScanner(_df(drift=0.0001), candidates=[_cand()],
                            roundtrip_cost=0.05, seed=42)
    r = scanner.scan()[0]
    assert r.passed is False
    assert "EV netto" in r.fail_reason


def test_scan_detects_short_edge():
    from src.research.signal_scanner import SignalScanner
    scanner = SignalScanner(_df(drift=-0.5), candidates=[_cand()],
                            roundtrip_cost=0.0001, seed=42)
    r = scanner.scan()[0]
    assert r.direction == "short"
    assert r.passed is True


def test_scan_fails_split_unstable_signal():
    # 1. Hälfte steigt, 2. Hälfte fällt → Long-EV nur in Hälfte 1
    up   = 100.0 + 0.5 * np.arange(300)
    down = up[-1] - 0.5 * np.arange(300)
    prices = np.concatenate([up, down])
    df = pl.DataFrame({
        "o": prices, "h": prices + 1.0, "l": prices - 1.0, "c": prices,
        "buy_vol": np.full(600, 200.0), "sell_vol": np.full(600, 100.0),
    })
    from src.research.signal_scanner import SignalScanner
    r = SignalScanner(df, candidates=[_cand()],
                      roundtrip_cost=0.0001, seed=42).scan()[0]
    assert r.passed is False
    assert r.split_stable is False


def test_eval_error_is_reported_not_raised():
    from src.research.signal_scanner import SignalScanner
    bad = CandidateSpec(label="Kaputt", group="x",
                        expr_text="asset.does_not_exist()", template="", params={})
    results = SignalScanner(_df(), candidates=[bad, _cand()], seed=42).scan()
    broken = next(r for r in results if r.label == "Kaputt")
    assert broken.passed is False
    assert broken.fail_reason.startswith("eval-error")
    assert any(r.label == "CVD" for r in results)   # Scan läuft weiter


def test_combine_two_crosses_groups_only():
    from src.research.signal_scanner import SignalScanner
    cands = [
        _cand(label="A1", group="g1"), _cand(label="A2", group="g1"),
        _cand(label="B1", group="g2", expr="asset.is_bullish()"),
    ]
    results = SignalScanner(_df(), candidates=cands, combine=2, seed=42).scan()
    labels = {r.label for r in results}
    assert labels == {"A1 + B1", "A2 + B1"}   # keine Paare innerhalb g1


def test_to_registry_writes_v2_cards(tmp_path):
    from src.research.signal_registry import SignalRegistry
    from src.research.signal_scanner import SignalScanner
    scanner = SignalScanner(_df(), candidates=[_cand()],
                            roundtrip_cost=0.0001, seed=42)
    scanner.scan()
    reg = SignalRegistry(tmp_path)
    n = scanner.to_registry(reg, instrument="BTCUSDT", timeframe="1m")
    assert n == 1
    card = reg.list_cards()[0]
    assert card.direction == "long"
    assert card.expr == "asset.cvd_imbalance(ratio=1.5)"
    assert card.template == "cvd_imbalance"
    assert card.ev_net > 0
    assert len(card.split_halves) == 2


def test_migration_templates_expand_and_evaluate():
    from src.research.signal_templates import (
        evaluate_expression, expand_template, load_templates,
    )
    templates = load_templates()   # echtes signals/templates/
    names = {t.name for t in templates}
    assert {"cvd_imbalance", "session_active", "bullish_candle",
            "bearish_candle", "upper_wick", "wide_body",
            "narrow_body"} <= names
    for t in templates:
        for spec in expand_template(t):
            evaluate_expression(spec.expr_text)   # darf nicht werfen
```

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/test_signal_scanner.py -v`
Expected: FAIL (`TypeError: __init__() got an unexpected keyword argument 'candidates'` u.ä.)

- [ ] **Step 3: Scanner implementieren** (`src/research/signal_scanner.py` komplett ersetzen)

```python
"""
SignalScanner v2 — testet CandidateSpecs gegen einen DataFrame.

Pipeline pro Kandidat: L4-Ausdruck evaluieren → FeatureDeps auflösen (einmal,
über alle Kandidaten) → Netto-EV je Richtung/Horizont → Peak-Horizont wählen →
Block-Bootstrap-p am Peak → Zeitsplit-Stabilität → BH-FDR über den Sweep.

PASS = Netto-EV > 0 UND p_BH < α UND Split-stabil.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Iterable, Sequence

import numpy as np
import polars as pl

from src.config.config import ENTRY_FEE_RATE, EXIT_FEE_RATE, SLIPPAGE
from src.core.math.bootstrap import block_bootstrap_mean_test
from src.research.bar_study import BarStudy, StudyResult
from src.research.signal_templates import (
    CandidateSpec,
    TemplateError,
    evaluate_expression,
    resolve_feature_deps,
)

DEFAULT_ROUNDTRIP_COST = ENTRY_FEE_RATE + EXIT_FEE_RATE + 2 * SLIPPAGE

_MIN_HALF_ROWS = 50   # unterhalb: Split-Prüfung entfällt (gilt als stabil)


# ── BH-FDR (unverändert aus v1) ──────────────────────────────────────────────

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


# ── Ergebnis ─────────────────────────────────────────────────────────────────

@dataclass
class ScanResult:
    label:        str
    group:        str
    expr_text:    str
    template:     str
    params:       dict
    direction:    str = "long"
    peak_horizon: int = 0
    ev_net:       float = 0.0
    split_halves: list = field(default_factory=list)
    split_stable: bool = False
    study_result: "StudyResult | None" = None
    p_raw:        float = 1.0
    p_corrected:  float = 1.0
    passed:       bool = False
    fail_reason:  str = ""


# ── Scanner ──────────────────────────────────────────────────────────────────

class SignalScanner:
    def __init__(
        self,
        df: pl.DataFrame,
        *,
        candidates: Sequence[CandidateSpec],
        combine: int = 1,
        alpha: float = 0.05,
        horizons: Iterable[int] = (1, 3, 5, 10, 20),
        roundtrip_cost: "float | None" = None,
        n_resamples: int = 2000,
        seed: "int | None" = None,
    ):
        if combine not in (1, 2):
            raise ValueError("combine must be 1 or 2")
        self._df          = df
        self._candidates  = list(candidates)
        self._combine     = combine
        self._alpha       = float(alpha)
        self._horizons    = list(horizons)
        self._cost        = (DEFAULT_ROUNDTRIP_COST if roundtrip_cost is None
                             else float(roundtrip_cost))
        self._n_resamples = int(n_resamples)
        self._seed        = seed
        self._results: list[ScanResult] = []

    # ── interne Schritte ─────────────────────────────────────────────────────

    def _evaluate_candidates(self):
        """Alle Ausdrücke evaluieren; Fehler werden zu FAIL-Results."""
        evaluated, failed = [], []
        for cand in self._candidates:
            try:
                evaluated.append((cand, evaluate_expression(cand.expr_text)))
            except TemplateError as exc:
                failed.append(ScanResult(
                    label=cand.label, group=cand.group,
                    expr_text=cand.expr_text, template=cand.template,
                    params=dict(cand.params),
                    fail_reason=f"eval-error: {exc}",
                ))
        return evaluated, failed

    def _pairs(self, evaluated):
        if self._combine == 1:
            return [(entry,) for entry in evaluated]
        pairs = []
        for a, b in product(evaluated, evaluated):
            if a[0].label >= b[0].label:      # Eindeutigkeit
                continue
            if a[0].group == b[0].group:      # nur Cross-Group
                continue
            pairs.append((a, b))
        return pairs

    def _study_candidate(self, result, cond, study_full, study_h1, study_h2):
        """Füllt result mit EV/Richtung/Split/Bootstrap-p. Gibt True zurück wenn testbar."""
        sr = study_full.study(cond, label=result.label,
                              horizons=self._horizons,
                              roundtrip_cost=self._cost)
        result.study_result = sr

        peak = sr.peak_net()
        if peak is None:
            result.fail_reason = "zu wenige Occurrences"
            return False
        stats, direction = peak
        ev = stats.ev_net_long if direction == "long" else stats.ev_net_short
        result.direction    = direction
        result.peak_horizon = stats.n_bars
        result.ev_net       = ev
        if ev <= 0:
            result.fail_reason = "EV netto ≤ 0"
            return False

        # Zeitsplit
        if study_h1 is not None and study_h2 is not None:
            halves = []
            for study_half in (study_h1, study_h2):
                sr_half = study_half.study(cond, horizons=[stats.n_bars],
                                           roundtrip_cost=self._cost)
                h = sr_half.horizons[0]
                halves.append(h.ev_net_long if direction == "long"
                              else h.ev_net_short)
            result.split_halves = halves
            result.split_stable = halves[0] > 0 and halves[1] > 0
        else:
            result.split_stable = True   # zu wenig Daten für Split-Aussage

        # Block-Bootstrap auf Netto-Returns (richtungsbereinigt)
        fwd = study_full.forward_returns(cond, horizon=stats.n_bars)
        if direction == "short":
            fwd = -fwd
        boot = block_bootstrap_mean_test(
            fwd - self._cost,
            block_length=stats.n_bars,
            n_resamples=self._n_resamples,
            seed=self._seed,
        )
        result.p_raw = boot.p_value
        return True

    # ── Scan ─────────────────────────────────────────────────────────────────

    def scan(
        self,
        progress: "Callable[[int, int, ScanResult], None] | None" = None,
    ) -> list[ScanResult]:
        evaluated, failed = self._evaluate_candidates()

        # Feature-Deps EINMAL über alle Kandidaten auflösen, ein collect()
        lf = resolve_feature_deps(
            self._df.lazy(), [cond for _, cond in evaluated]
        )
        df = lf.collect()

        study_full = BarStudy(df)
        half       = df.height // 2
        has_split  = half >= _MIN_HALF_ROWS
        study_h1   = BarStudy(df.head(half)) if has_split else None
        study_h2   = BarStudy(df.tail(df.height - half)) if has_split else None

        combos = self._pairs(evaluated)
        total  = len(combos)
        tested: list[ScanResult] = []

        for i, combo in enumerate(combos, start=1):
            single = len(combo) == 1
            cand0  = combo[0][0]
            result = ScanResult(
                label     = " + ".join(c.label for c, _ in combo),
                group     = cand0.group if single
                            else "+".join(sorted({c.group for c, _ in combo})),
                expr_text = cand0.expr_text if single
                            else " & ".join(f"({c.expr_text})" for c, _ in combo),
                template  = cand0.template if single else "",
                params    = dict(cand0.params) if single else {},
            )
            cond = combo[0][1]
            for _, other in combo[1:]:
                cond = cond & other

            self._study_candidate(result, cond, study_full, study_h1, study_h2)
            tested.append(result)
            if progress is not None:
                progress(i, total, result)

        # BH über alle Kandidaten, die einen Bootstrap-Test bekommen haben
        significance_tested = [r for r in tested if r.p_raw < 1.0 or r.ev_net > 0]
        adjusted = _bh_correct([r.p_raw for r in significance_tested],
                               alpha=self._alpha)
        for r, p_adj in zip(significance_tested, adjusted):
            r.p_corrected = float(p_adj)
            if r.fail_reason:
                continue
            if p_adj >= self._alpha:
                r.fail_reason = f"p_BH {p_adj:.3f} ≥ α"
            elif not r.split_stable:
                r.fail_reason = "Split instabil"
            else:
                r.passed = True

        self._results = tested + failed
        return self._results

    # ── Registry-Export ──────────────────────────────────────────────────────

    def to_registry(self, registry, *, instrument: str, timeframe: str) -> int:
        from src.research.signal_registry import SignalCard
        n = 0
        for r in self._results:
            if not r.passed or r.study_result is None:
                continue
            sr = r.study_result
            registry.add(SignalCard(
                label       = r.label,
                instrument  = instrument,
                timeframe   = timeframe,
                raw_expr    = r.expr_text,
                expr        = r.expr_text,
                p_corrected = r.p_corrected,
                status      = "PASS",
                n_total     = sr.n_total,
                n_signals   = sr.n_signals,
                signal_rate = sr.signal_rate,
                horizons    = [
                    {
                        "n_bars":       int(h.n_bars),
                        "n":            int(h.n),
                        "mean_ret":     float(h.mean_ret),
                        "std_ret":      float(h.std_ret),
                        "t_stat":       float(h.t_stat),
                        "p_value":      float(h.p_value),
                        "win_rate":     float(h.win_rate),
                        "ic":           float(h.ic),
                        "ev_net_long":  float(h.ev_net_long),
                        "ev_net_short": float(h.ev_net_short),
                    }
                    for h in sr.horizons
                ],
                direction       = r.direction,
                ev_net          = r.ev_net,
                cost_assumption = self._cost,
                split_halves    = list(r.split_halves),
                template        = r.template,
                params          = dict(r.params),
            ))
            n += 1
        return n
```

**Achtung BH-Selektion:** `significance_tested` soll genau die Results enthalten, die einen Bootstrap-Test durchlaufen haben (`_study_candidate` gab True zurück). Sauberer als die p/ev-Heuristik oben: `_study_candidate`-Rückgabewert in einer Liste mitführen — bei der Implementierung so machen:

```python
had_test = self._study_candidate(result, cond, study_full, study_h1, study_h2)
tested.append(result)
if had_test:
    significance_pool.append(result)
```

und BH nur über `significance_pool` laufen lassen.

- [ ] **Step 4: `to_signal_card()` aus `bar_study.py` entfernen**

Methode `StudyResult.to_signal_card()` (~Zeile 96–130) löschen — einziger Aufrufer war der alte Scanner. Danach: `grep -rn "to_signal_card" src/ tests/` muss leer sein (Treffer in Tests: die betroffenen Tests auf den neuen `to_registry`-Pfad umstellen oder löschen).

- [ ] **Step 5: Migrations-Templates anlegen**

```yaml
# signals/templates/cvd_imbalance.yaml
label: "CVD-Imbalance {ratio}x"
group: orderflow
expr: "asset.cvd_imbalance(ratio={ratio})"
params:
  ratio: [1.0, 1.5, 2.0, 2.5]
```

```yaml
# signals/templates/session_active.yaml
label: "Session {code} aktiv"
group: sessions
expr: "Session({code}).is_active()"
params:
  code: [lo, ny, as]
```

```yaml
# signals/templates/bullish_candle.yaml
label: "Bullish Candle"
group: price_structure
expr: "asset.is_bullish()"
params: {}
```

```yaml
# signals/templates/bearish_candle.yaml
label: "Bearish Candle"
group: price_structure
expr: "asset.is_bearish()"
params: {}
```

```yaml
# signals/templates/upper_wick.yaml
label: "Upper Wick dominant"
group: price_structure
expr: "asset.has_upper_wick()"
params: {}
```

```yaml
# signals/templates/wide_body.yaml
label: "Wide Body >{threshold}"
group: volatility
expr: "asset.has_wide_body(threshold={threshold})"
params:
  threshold: [0.5, 0.7]
```

```yaml
# signals/templates/narrow_body.yaml
label: "Narrow Body <{threshold}"
group: volatility
expr: "asset.has_narrow_body(threshold={threshold})"
params:
  threshold: [0.2, 0.3]
```

- [ ] **Step 6: Tests laufen lassen**

Run: `venv/bin/python -m pytest tests/test_signal_scanner.py tests/test_bar_study.py -v`
Expected: alle passed (inkl. `test_migration_templates_expand_and_evaluate`)

- [ ] **Step 7: Commit**

```bash
git add src/research/signal_scanner.py src/research/bar_study.py \
        signals/templates/ tests/test_signal_scanner.py tests/test_bar_study.py
git commit -m "feat(research): scanner v2 — template candidates, net EV, bootstrap, split stability"
```

---

### Task 7: API v2 — Datenauswahl, Template-CRUD, Entkopplung vom Backtest

**Files:**
- Modify: `src/view/api/research_api.py`
- Modify: `src/view/webviewer_v3.py` (~Zeile 244–248: `set_scan_data`-Import + Aufruf + Fehler-Log entfernen)
- Test: `tests/view/test_backtest_api.py` bleibt; `tests/test_research_api.py` erweitern/umbauen

**Interfaces:**
- Consumes: Task 6 (`SignalScanner`, `DEFAULT_ROUNDTRIP_COST`), Task 4 (Template-Funktionen), `QuickBacktest.features()` (bestehend), `PROJECT_ROOT` aus `src.config.config`.
- Produces (für Task 8, alle unter `/api/research/`):
  - `POST /scan` — Body `{asset, start, end, interval, templates: [name], adhoc_expr: str, combine, alpha, roundtrip_cost: float|null}` → 202; 409 wenn läuft; 400 wenn `asset`/`start`/`end` fehlen
  - `GET /status` — unverändert `{running, done, total, log, summary, error}`
  - `GET /templates` — `[{name, label, group, expr, params}]`
  - `POST /templates` — Body `{name, label, group, expr, params}` → validiert (Name-Regex + Probe-Expansion + Probe-Eval), 400 mit `{"error": ...}` bei TemplateError
  - `DELETE /templates/<name>` — `{"ok": true}` / 404
  - `GET /assets` — `["BTCUSDT", "ETHUSDT", ...]` (Unterverzeichnisse von `data/`)
  - `set_scan_data` wird GELÖSCHT.

- [ ] **Step 1: Failing Tests schreiben** (`tests/test_research_api.py` — `test_scan_no_data` ersetzen, Rest behalten)

```python
def _app(tmp_path, monkeypatch):
    import src.research.signal_registry as sr
    import src.research.signal_templates as st
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path / "templates")
    app = Flask(__name__)
    register_research_routes(app)
    return app


def test_scan_requires_data_selection(tmp_path, monkeypatch):
    app = _app(tmp_path, monkeypatch)
    with app.test_client() as c:
        rsp = c.post("/api/research/scan", json={"templates": ["x"]})
        assert rsp.status_code == 400
        assert "asset" in rsp.get_json()["error"]


def test_template_crud_roundtrip(tmp_path, monkeypatch):
    app = _app(tmp_path, monkeypatch)
    body = {"name": "my_test", "label": "T {r}", "group": "g",
            "expr": "asset.cvd_imbalance(ratio={r})", "params": {"r": [1.5]}}
    with app.test_client() as c:
        assert c.post("/api/research/templates", json=body).status_code == 200
        listed = c.get("/api/research/templates").get_json()
        assert [t["name"] for t in listed] == ["my_test"]
        assert c.delete("/api/research/templates/my_test").status_code == 200
        assert c.get("/api/research/templates").get_json() == []


def test_template_post_rejects_bad_expression(tmp_path, monkeypatch):
    app = _app(tmp_path, monkeypatch)
    body = {"name": "bad", "label": "B", "group": "g",
            "expr": "asset.nope()", "params": {}}
    with app.test_client() as c:
        rsp = c.post("/api/research/templates", json=body)
        assert rsp.status_code == 400
        assert "error" in rsp.get_json()


def test_assets_lists_data_directories(tmp_path, monkeypatch):
    import src.view.api.research_api as ra
    monkeypatch.setattr(ra, "DATA_DIR", tmp_path)
    (tmp_path / "BTCUSDT").mkdir()
    (tmp_path / "ETHUSDT").mkdir()
    app = Flask(__name__)
    register_research_routes(app)
    with app.test_client() as c:
        assert c.get("/api/research/assets").get_json() == ["BTCUSDT", "ETHUSDT"]


def test_set_scan_data_is_gone():
    import src.view.api.research_api as ra
    assert not hasattr(ra, "set_scan_data")
```

(Import oben anpassen: `from src.view.api.research_api import register_research_routes` — ohne `set_scan_data`.)

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/test_research_api.py -v`
Expected: FAIL (Routen existieren nicht, `set_scan_data` existiert noch)

- [ ] **Step 3: `research_api.py` umbauen**

Kopfbereich: `set_scan_data`/`_scan_data` löschen, stattdessen:

```python
from src.config.config import PROJECT_ROOT
from src.research.signal_templates import (
    SignalTemplate, TemplateError,
    delete_template, evaluate_expression, expand_template,
    load_templates, save_template,
)
from src.research.signal_scanner import SignalScanner
from src.research.quick_backtest import QuickBacktest

DATA_DIR = PROJECT_ROOT / "data"
```

`_run_scan` neu (ersetzt die alte Funktion vollständig; `_scan_state`/`_scan_lock`/`_reset_state`/`_append_log` bleiben):

```python
def _run_scan(
    asset: str,
    start: str,
    end: str,
    interval: str,
    template_names: list[str],
    adhoc_expr: str,
    combine: int,
    alpha: float,
    roundtrip_cost: "float | None",
) -> None:
    try:
        _append_log(f"Lade {asset}  {start} → {end}  ({interval}) …")
        qb = QuickBacktest(str(DATA_DIR / asset), start=start, end=end,
                           interval=interval)
        df = qb.features()
        _append_log(f"{df.height:,} Bars geladen.")
        if df.height < 500:
            _append_log(f"⚠ Nur {df.height} Bars ({interval}) — Statistik "
                        "wenig belastbar, Zeitraum verlängern oder feineres "
                        "Interval wählen.")

        candidates = []
        by_name = {t.name: t for t in load_templates()}
        for name in template_names:
            if name in by_name:
                candidates.extend(expand_template(by_name[name]))
            else:
                _append_log(f"Template unbekannt, übersprungen: {name}")
        if adhoc_expr and adhoc_expr.strip():
            from src.research.signal_templates import CandidateSpec
            candidates.append(CandidateSpec(
                label="Ad-hoc", group="adhoc",
                expr_text=adhoc_expr.strip(), template="", params={},
            ))
        if not candidates:
            raise RuntimeError("Keine Kandidaten — Templates wählen oder Ausdruck eingeben.")

        scanner = SignalScanner(
            df, candidates=candidates, combine=combine,
            alpha=alpha, roundtrip_cost=roundtrip_cost,
        )

        _append_log(f"{'Kandidat':<34} {'n':>5} {'Dir':>5} {'EVnet%':>8} "
                    f"{'p_raw':>7}  Status")
        _append_log("─" * 78)

        def _progress(done: int, total: int, result):
            with _scan_lock:
                _scan_state["done"], _scan_state["total"] = done, total
            n = result.study_result.n_signals if result.study_result else 0
            _append_log(
                f"{result.label[:34]:<34} {n:>5} {result.direction:>5} "
                f"{result.ev_net * 100:>+8.4f} {result.p_raw:>7.3f}  …"
            )

        results = scanner.scan(progress=_progress)

        # Log finalisieren: PASS/FAIL mit Grund
        with _scan_lock:
            header = _scan_state["log"][:4]   # Lade-Zeilen + Tabellenkopf
        lines = [
            f"{r.label[:34]:<34} "
            f"{(r.study_result.n_signals if r.study_result else 0):>5} "
            f"{r.direction:>5} {r.ev_net * 100:>+8.4f} {r.p_corrected:>7.3f}  "
            + ("✓ PASS" if r.passed else f"✗ {r.fail_reason}")
            for r in results
        ]
        n_pass = sum(1 for r in results if r.passed)
        summary = (f"BH-Korrektur: {len(results)} Kandidaten, α={alpha}, "
                   f"Kosten={scanner._cost:.4%} → {n_pass} PASS")
        with _scan_lock:
            _scan_state["log"] = header + lines + ["─" * 78, summary]
            _scan_state["summary"] = summary

        if n_pass:
            reg = SignalRegistry()
            scanner.to_registry(reg, instrument=asset, timeframe=interval)
    except Exception as exc:
        with _scan_lock:
            _scan_state["error"] = f"{type(exc).__name__}: {exc}"
        _append_log(f"ERROR: {_scan_state['error']}")
        traceback.print_exc()
    finally:
        with _scan_lock:
            _scan_state["running"] = False
```

Routen in `register_research_routes` — `/scan` ersetzen, neue Routen anhängen:

```python
@server.route("/api/research/scan", methods=["POST"])
def _scan_post():
    body = request.get_json(silent=True) or {}
    for key in ("asset", "start", "end"):
        if not body.get(key):
            return jsonify({"error": f"'{key}' fehlt"}), 400
    with _scan_lock:
        if _scan_state["running"]:
            return jsonify({"error": "scan already running"}), 409
        _reset_state()
    cost = body.get("roundtrip_cost")
    t = threading.Thread(
        target=_run_scan,
        args=(
            body["asset"], body["start"], body["end"],
            body.get("interval", "1m"),
            list(body.get("templates") or []),
            body.get("adhoc_expr", ""),
            int(body.get("combine", 1)),
            float(body.get("alpha", 0.05)),
            float(cost) if cost is not None else None,
        ),
        daemon=True,
    )
    t.start()
    return jsonify({"ok": True}), 202

@server.route("/api/research/templates", methods=["GET"])
def _templates_get():
    return jsonify([
        {"name": t.name, "label": t.label, "group": t.group,
         "expr": t.expr, "params": t.params}
        for t in load_templates()
    ])

@server.route("/api/research/templates", methods=["POST"])
def _templates_post():
    body = request.get_json(silent=True) or {}
    try:
        template = SignalTemplate(
            name=body.get("name", ""), label=body.get("label", ""),
            group=body.get("group", ""), expr=body.get("expr", ""),
            params=dict(body.get("params") or {}),
        )
        for spec in expand_template(template):
            evaluate_expression(spec.expr_text)   # Probe-Eval vor dem Speichern
        save_template(template)
    except TemplateError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"ok": True})

@server.route("/api/research/templates/<name>", methods=["DELETE"])
def _templates_delete(name):
    try:
        deleted = delete_template(name)
    except TemplateError as exc:
        return jsonify({"error": str(exc)}), 400
    return (jsonify({"ok": True}) if deleted
            else (jsonify({"error": "not found"}), 404))

@server.route("/api/research/assets", methods=["GET"])
def _assets_get():
    if not DATA_DIR.exists():
        return jsonify([])
    return jsonify(sorted(
        d.name for d in DATA_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ))
```

- [ ] **Step 4: `webviewer_v3.py` entkoppeln**

Zeilen ~244–248 (Import `set_scan_data`, Aufruf, zugehöriges try/except mit Log-Meldung) ersatzlos löschen. `register_research_routes`-Aufruf (~Zeile 271) bleibt.

- [ ] **Step 5: Tests laufen lassen**

Run: `venv/bin/python -m pytest tests/test_research_api.py tests/view/ -v`
Expected: alle passed (View-Tests dürfen nicht auf `set_scan_data` verweisen — sonst dort ebenfalls anpassen)

- [ ] **Step 6: Commit**

```bash
git add src/view/api/research_api.py src/view/webviewer_v3.py tests/test_research_api.py
git commit -m "feat(view): research scan API v2 — own data selection, template CRUD, decoupled from backtest run"
```

---

### Task 8: Research-Tab-UI v2

**Files:**
- Modify: `src/view/tabs/research.py`
- Test: `tests/view/test_research_tab.py` (ergänzen/anpassen)

**Interfaces:**
- Consumes: Task 4 (`load_templates`, `save_template`, `parse_params_text`, `SignalTemplate`, `TemplateError`), Task 7 (Scan-Body-Format), `PROJECT_ROOT`.
- Produces: Component-IDs `v3-res-scan-asset`, `v3-res-scan-start-date`, `v3-res-scan-end-date`, `v3-res-scan-preset-3m/-6m/-12m/-all` (Preset-Chips), `v3-res-scan-interval` (Dropdown `1m/5m/15m/1h/4h/1d`), `v3-res-scan-cost`, `v3-res-scan-alpha` (in `html.Details` „ERWEITERT"), Block-Checklisten per Pattern-ID `{"type": "v3-res-scan-templates", "group": <gruppe>}` (eine Checklist je Template-Gruppe, Zeilen mit Varianten-Anzahl), `v3-res-scan-adhoc`, `v3-res-tpl-name`, `v3-res-tpl-label`, `v3-res-tpl-group`, `v3-res-tpl-expr`, `v3-res-tpl-params`, `v3-res-tpl-save`, `v3-res-tpl-feedback` (in `html.Details` „NEUER BLOCK"). Bestehende IDs `v3-res-scan-combine` (zieht in „ERWEITERT" um) und `v3-res-scan-start` (Button-Text zeigt Kandidaten-Zahl), Log/Progress/Summary/Poll unverändert.
- **Layout-Vorgabe (mit User abgestimmt, siehe Spec Abschnitt 5):** linkes Panel feste ~300px Breite, Console rechts daneben volle Restbreite (`display:flex`); Sektions-Überschriften DATEN / BLÖCKE; ERWEITERT und NEUER BLOCK als eingeklappte `html.Details`.

- [ ] **Step 1: Failing Tests schreiben** (an `tests/view/test_research_tab.py` anhängen; Bestandstests, die `v3-res-scan-fsets`/`l4_hint` referenzieren, auf die neuen IDs/Felder umstellen)

```python
# ── Scanner-Layout v2 ────────────────────────────────────────────────────────

def _ids(component, acc=None):
    """Sammelt rekursiv alle component-ids eines Dash-Trees.

    String-IDs landen direkt im Set, Pattern-IDs (dict) als ihr "type"-Wert —
    so lässt sich auch die Gruppen-Checklist prüfen.
    """
    acc = acc if acc is not None else set()
    cid = getattr(component, "id", None)
    if isinstance(cid, str):
        acc.add(cid)
    elif isinstance(cid, dict) and "type" in cid:
        acc.add(cid["type"])
    children = getattr(component, "children", None)
    if children is not None and not isinstance(children, (list, tuple)):
        children = [children]
    for child in children or []:
        if hasattr(child, "to_plotly_json"):
            _ids(child, acc)
    return acc


def test_scanner_layout_has_data_selection_and_templates(monkeypatch, tmp_path):
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)  # leeres Template-Verz.
    from src.view.tabs.research import scanner_layout
    ids = _ids(scanner_layout({}))
    for expected in ("v3-res-scan-asset", "v3-res-scan-start-date",
                     "v3-res-scan-end-date", "v3-res-scan-preset-3m",
                     "v3-res-scan-preset-6m", "v3-res-scan-preset-12m",
                     "v3-res-scan-preset-all", "v3-res-scan-interval",
                     "v3-res-scan-cost", "v3-res-scan-alpha",
                     "v3-res-scan-adhoc", "v3-res-tpl-expr",
                     "v3-res-tpl-save"):
        assert expected in ids, f"{expected} fehlt im Layout"
    assert "v3-res-scan-fsets" not in ids   # alte Feature-Set-Checkboxen weg


def test_preset_range_computes_from_data_end(monkeypatch, tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    for name in ("2024-01.parquet", "2024-02.parquet", "2024-06.parquet"):
        (asset_dir / name).touch()
    from src.view.tabs.research import _preset_range
    start, end = _preset_range(data_dir=tmp_path, asset="BTCUSDT", months=3)
    assert end == "2024-06-30"
    assert start == "2024-04-01"
    start_all, end_all = _preset_range(data_dir=tmp_path, asset="BTCUSDT",
                                       months=None)   # None = ALLES
    assert (start_all, end_all) == ("2024-01-01", "2024-06-30")


def test_candidate_count_sums_variants_and_adhoc(monkeypatch, tmp_path):
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    from src.research.signal_templates import SignalTemplate, save_template
    save_template(SignalTemplate(
        name="cvd", label="CVD {r}x", group="orderflow",
        expr="asset.cvd_imbalance(ratio={r})", params={"r": [1.5, 2.0, 2.5]},
    ))
    from src.view.tabs.research import _candidate_count
    assert _candidate_count(selected=["cvd"], adhoc_expr="") == 3
    assert _candidate_count(selected=["cvd"],
                            adhoc_expr="asset.is_bullish()") == 4
    assert _candidate_count(selected=[], adhoc_expr="") == 0


def test_save_template_callback_writes_yaml(monkeypatch, tmp_path):
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    from src.view.tabs.research import _save_template_from_form
    feedback, options = _save_template_from_form(
        name="my_block", label="Block {r}", group="g",
        expr="asset.cvd_imbalance(ratio={r})", params_text="r=1.5,2.0",
    )
    assert "gespeichert" in feedback.lower()
    assert (tmp_path / "my_block.yaml").exists()
    assert any(o["value"] == "my_block" for o in options)


def test_save_template_callback_reports_error(monkeypatch, tmp_path):
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    from src.view.tabs.research import _save_template_from_form
    feedback, _ = _save_template_from_form(
        name="bad", label="B", group="g",
        expr="asset.nope()", params_text="",
    )
    assert "fehler" in feedback.lower() or "nicht" in feedback.lower()
```

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/view/test_research_tab.py -v`
Expected: FAIL (`ImportError: cannot import name '_save_template_from_form'`, fehlende IDs)

- [ ] **Step 3: Layout umbauen**

`_FEATURE_SET_OPTIONS` löschen. Neue Modul-Helfer:

```python
def _asset_options() -> list[dict]:
    from src.config.config import PROJECT_ROOT
    data_dir = PROJECT_ROOT / "data"
    if not data_dir.exists():
        return []
    return [{"label": d.name, "value": d.name}
            for d in sorted(data_dir.iterdir())
            if d.is_dir() and not d.name.startswith(".")]


def _templates_by_group() -> "dict[str, list]":
    """Templates nach Gruppe sortiert; jede Zeile trägt die Varianten-Anzahl."""
    from src.research.signal_templates import expand_template, load_templates
    grouped: dict[str, list] = {}
    for template in sorted(load_templates(), key=lambda t: (t.group, t.label)):
        count = len(expand_template(template))
        grouped.setdefault(template.group, []).append(
            {"label": f"{template.label} ({count} "
                      f"{'Variante' if count == 1 else 'Varianten'})",
             "value": template.name})
    return grouped


def _template_options() -> list[dict]:
    """Flache Options-Liste (Kanban-Modal + Save-Callback-Rückgabe)."""
    return [opt for opts in _templates_by_group().values() for opt in opts]


def _preset_range(*, data_dir, asset: str,
                  months: "int | None") -> "tuple[str, str]":
    """Start/Ende aus den Monats-Parquets in data/<asset>/ ableiten.

    months=None → gesamter Datenbestand. Ende = letzter Tag des letzten
    Monats, Start = erster Tag des Monats `months-1` vor dem Endmonat.
    """
    import calendar
    from datetime import date
    stems = sorted(p.stem for p in (data_dir / asset).glob("*-*.parquet"))
    if not stems:
        today = date.today().isoformat()
        return today, today
    last_year, last_month = map(int, stems[-1].split("-"))
    end = date(last_year, last_month,
               calendar.monthrange(last_year, last_month)[1])
    if months is None:
        first_year, first_month = map(int, stems[0].split("-"))
        return date(first_year, first_month, 1).isoformat(), end.isoformat()
    total = last_year * 12 + (last_month - 1) - (months - 1)
    return date(total // 12, total % 12 + 1, 1).isoformat(), end.isoformat()


def _candidate_count(*, selected: list, adhoc_expr: str) -> int:
    """Anzahl expandierter Kandidaten für den Scan-Button-Text."""
    from src.research.signal_templates import expand_template, load_templates
    by_name = {t.name: t for t in load_templates()}
    count = sum(len(expand_template(by_name[n]))
                for n in selected if n in by_name)
    if adhoc_expr and adhoc_expr.strip():
        count += 1
    return count
```

`scanner_layout(strats)` — linkes Panel ersetzen (Stil-Dicts wie im Bestand, `_C_*`/`_FONT`/`_FS_SM`):

```python
# Panel-Rahmen: linkes Bedien-Panel fest ~300px, Console rechts daneben —
# der umgebende Container des Scanner-Bereichs wird auf
# {"display": "flex", "gap": "12px"} gestellt, das linke Panel auf
# {"width": "300px", "flex": "none"}, der Log/Progress/Summary-Block
# (bestehende IDs) auf {"flex": "1"}.

# ── Sektion DATEN ──────────────────────────────────────────────────────
html.Div("▎DATEN", style=_SECTION),
html.Div("Asset", style=_LBL),
dcc.Dropdown(id="v3-res-scan-asset", options=_asset_options(),
             value=(_asset_options() or [{"value": None}])[0]["value"],
             clearable=False, style={"marginBottom": "8px"}),
html.Div("Zeitraum", style=_LBL),
html.Div([
    html.Button("3M",    id="v3-res-scan-preset-3m",  n_clicks=0, style=_CHIP),
    html.Button("6M",    id="v3-res-scan-preset-6m",  n_clicks=0, style=_CHIP),
    html.Button("12M",   id="v3-res-scan-preset-12m", n_clicks=0, style=_CHIP),
    html.Button("ALLES", id="v3-res-scan-preset-all", n_clicks=0, style=_CHIP),
], style={"display": "flex", "gap": "4px", "marginBottom": "4px"}),
dcc.Input(id="v3-res-scan-start-date", type="text", value="2024-01-01",
          placeholder="YYYY-MM-DD", style=_INPUT),
dcc.Input(id="v3-res-scan-end-date", type="text", value="2024-06-30",
          placeholder="YYYY-MM-DD", style=_INPUT),
html.Div("Interval", style=_LBL),
dcc.Dropdown(id="v3-res-scan-interval",
             options=[{"label": v, "value": v}
                      for v in ("1m", "5m", "15m", "1h", "4h", "1d")],
             value="1m", clearable=False, style={"marginBottom": "8px"}),

# ── Sektion BLÖCKE ─────────────────────────────────────────────────────
html.Div("▎BLÖCKE", style=_SECTION),
html.Div([
    element
    for group, options in _templates_by_group().items()
    for element in (
        html.Div(group, style=_GROUP_LBL),
        dcc.Checklist(
            id={"type": "v3-res-scan-templates", "group": group},
            options=options, value=[o["value"] for o in options],
            style={"color": _C_TEXT, "fontSize": _FS_SM,
                   "marginBottom": "6px"}),
    )
]),
html.Div("Ad-hoc-Ausdruck (optional)", style=_LBL),
dcc.Input(id="v3-res-scan-adhoc", type="text",
          placeholder='asset.is_bullish() & Session("lo").is_active()',
          style=_INPUT),

# ── Sektion ERWEITERT (eingeklappt) ────────────────────────────────────
html.Details([
    html.Summary("ERWEITERT", style=_LBL),
    html.Div("Roundtrip-Kosten (leer = config)", style=_LBL),
    dcc.Input(id="v3-res-scan-cost", type="number", placeholder="0.0012",
              style=_INPUT),
    html.Div("α", style=_LBL),
    dcc.Input(id="v3-res-scan-alpha", type="number", value=0.05,
              style=_INPUT),
    # bestehendes Combine-Dropdown hierher verschieben (ID unverändert)
], open=False),
```

`_SECTION`, `_CHIP` und `_GROUP_LBL` als neue Modul-Konstanten im Stil der bestehenden Farben (`_C_*`): Sektions-Überschrift mit `borderBottom`, Chip-Buttons klein mit `border: 1px solid`, Gruppen-Label kleiner/grau. Der Scan-Button (`v3-res-scan-start`, ID unverändert) bekommt als initialen Text `f"SCAN STARTEN ({n} KANDIDATEN)"` mit `n = _candidate_count(selected=<alle Templates>, adhoc_expr="")`.

(`_LBL`/`_INPUT` als Modul-Konstanten aus den bisherigen Inline-Stilen extrahieren — dieselben Werte wie bei den alten Inputs.)

Unter dem Scan-Button das „Neuer Block"-Formular:

```python
html.Details([
    html.Summary("NEUER BLOCK", style=_LBL),
    dcc.Input(id="v3-res-tpl-name",  type="text", placeholder="name (a-z, 0-9, _)", style=_INPUT),
    dcc.Input(id="v3-res-tpl-label", type="text", placeholder="Label, z.B. CVD {ratio}x", style=_INPUT),
    dcc.Input(id="v3-res-tpl-group", type="text", placeholder="Gruppe, z.B. orderflow", style=_INPUT),
    dcc.Input(id="v3-res-tpl-expr",  type="text",
              placeholder="asset.cvd_imbalance(ratio={ratio})", style=_INPUT),
    dcc.Input(id="v3-res-tpl-params", type="text",
              placeholder="ratio=1.5,2.0,2.5  (leer = keine Parameter)", style=_INPUT),
    html.Button("BLOCK SPEICHERN", id="v3-res-tpl-save", n_clicks=0, style={...wie SCAN-Button...}),
    html.Div(id="v3-res-tpl-feedback", style={"color": _C_GRAY, "fontSize": _FS_SM}),
], open=False),
```

Erfolgs-Feedback im Save-Callback zeigt die Varianten-Anzahl: `f"✓ '{template.name}' gespeichert · {n} Varianten"`.

- [ ] **Step 4: Callbacks umbauen**

Clientside-Fetch (Scan-Start) ersetzen — neue States, neuer Body:

```python
app.clientside_callback(
    """
    async function(n, asset, start, end, interval, cost, alpha,
                   template_groups, adhoc, combine) {
        if (!n) { return [window.dash_clientside.no_update,
                          window.dash_clientside.no_update]; }
        await fetch(window.location.origin + "/api/research/scan", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
                asset:          asset,
                start:          start,
                end:            end,
                interval:       interval || "1m",
                roundtrip_cost: (cost === null || cost === undefined || cost === "")
                                ? null : parseFloat(cost),
                alpha:          parseFloat(alpha || 0.05),
                // Pattern-Matching-State: Array der Gruppen-Checklisten → flach
                templates:      (template_groups || []).flat().filter(Boolean),
                adhoc_expr:     adhoc || "",
                combine:        parseInt(combine || 1),
            }),
        });
        return [true, false];
    }
    """,
    Output("v3-scan-running", "data"),
    Output("v3-res-poll",     "disabled"),
    Input("v3-res-scan-start", "n_clicks"),
    State("v3-res-scan-asset",      "value"),
    State("v3-res-scan-start-date", "value"),
    State("v3-res-scan-end-date",   "value"),
    State("v3-res-scan-interval",   "value"),
    State("v3-res-scan-cost",       "value"),
    State("v3-res-scan-alpha",      "value"),
    State({"type": "v3-res-scan-templates", "group": ALL}, "value"),
    State("v3-res-scan-adhoc",      "value"),
    State("v3-res-scan-combine",    "value"),
    prevent_initial_call=True,
)
```

(`ALL` aus `dash.dependencies` importieren.)

Preset-Chips füllen die Datumsfelder (Server-Callback, nutzt `_preset_range`):

```python
@app.callback(
    Output("v3-res-scan-start-date", "value"),
    Output("v3-res-scan-end-date",   "value"),
    Input("v3-res-scan-preset-3m",  "n_clicks"),
    Input("v3-res-scan-preset-6m",  "n_clicks"),
    Input("v3-res-scan-preset-12m", "n_clicks"),
    Input("v3-res-scan-preset-all", "n_clicks"),
    State("v3-res-scan-asset", "value"),
    prevent_initial_call=True,
)
def _apply_preset(_n3, _n6, _n12, _nall, asset):
    from dash import ctx
    from src.config.config import PROJECT_ROOT
    months = {"v3-res-scan-preset-3m": 3, "v3-res-scan-preset-6m": 6,
              "v3-res-scan-preset-12m": 12,
              "v3-res-scan-preset-all": None}[ctx.triggered_id]
    return _preset_range(data_dir=PROJECT_ROOT / "data", asset=asset,
                         months=months)
```

Kandidaten-Zähler im Scan-Button (Server-Callback, nutzt `_candidate_count`):

```python
@app.callback(
    Output("v3-res-scan-start", "children"),
    Input({"type": "v3-res-scan-templates", "group": ALL}, "value"),
    Input("v3-res-scan-adhoc", "value"),
)
def _update_scan_button(template_groups, adhoc):
    selected = [name for values in (template_groups or [])
                for name in (values or [])]
    count = _candidate_count(selected=selected, adhoc_expr=adhoc or "")
    return f"SCAN STARTEN ({count} KANDIDATEN)"
```

Template-Speichern als testbare Modul-Funktion + dünner Callback:

```python
def _save_template_from_form(*, name, label, group, expr, params_text):
    """Gibt (feedback_text, neue_checklist_options) zurück."""
    from src.research.signal_templates import (
        SignalTemplate, TemplateError, evaluate_expression,
        expand_template, parse_params_text, save_template,
    )
    try:
        template = SignalTemplate(
            name=(name or "").strip(), label=(label or "").strip() or name,
            group=(group or "").strip(), expr=(expr or "").strip(),
            params=parse_params_text(params_text or ""),
        )
        specs = expand_template(template)
        for spec in specs:
            evaluate_expression(spec.expr_text)
        save_template(template)
    except TemplateError as exc:
        return f"Fehler: {exc}", _template_options()
    return (f"✓ '{template.name}' gespeichert · {len(specs)} "
            f"{'Variante' if len(specs) == 1 else 'Varianten'}",
            _template_options())
```

```python
@app.callback(
    Output("v3-res-tpl-feedback",   "children"),
    Output("v3-res-scan-templates", "options"),
    Input("v3-res-tpl-save", "n_clicks"),
    State("v3-res-tpl-name",   "value"),
    State("v3-res-tpl-label",  "value"),
    State("v3-res-tpl-group",  "value"),
    State("v3-res-tpl-expr",   "value"),
    State("v3-res-tpl-params", "value"),
    prevent_initial_call=True,
)
def _save_template_callback(_n, name, label, group, expr, params_text):
    return _save_template_from_form(name=name, label=label, group=group,
                                    expr=expr, params_text=params_text)
```

- [ ] **Step 5: Registry-Ansicht + Kanban-Modal anpassen**

`registry_layout()`: zwei neue Spalten nach „TF" — `DIR` (`card.direction`, grün bei long / rot bei short) und `EV net` (`f"{card.ev_net * 100:+.4f}%"`, grün/rot nach Vorzeichen). `_render_card_detail()`: `card.l4_hint` → `card.expr`; darunter neue Meta-Zeile:

```python
html.Div(
    f"{card.direction.upper()} · EV netto {card.ev_net * 100:+.4f}% · "
    f"Kosten {card.cost_assumption * 100:.4f}% · "
    f"Split {' / '.join(f'{h * 100:+.4f}%' for h in card.split_halves) or '—'}",
    style={"color": _C_GRAY, "fontSize": _FS_SM, "marginBottom": "4px"},
),
```

Kanban-Modal (`v3-res-new-fsets`): `options=_FEATURE_SET_OPTIONS` → `options=_template_options()`; im `_save_new`-Callback `"feature_sets": list(fsets)` → `"templates": list(fsets)`; `_render_card` Zeile 140: `card.get("scan_config", {}).get("templates") or card.get("scan_config", {}).get("feature_sets", [])` (Alt-Karten-Fallback).

- [ ] **Step 6: Tests laufen lassen**

Run: `venv/bin/python -m pytest tests/view/ -v`
Expected: alle passed

- [ ] **Step 7: Manueller Smoke-Test**

Dashboard starten, RESEARCH → SCANNER: Panel links (~300px) mit Console rechts daneben prüfen. Preset-Chip „3M" klicken → Datumsfelder füllen sich ab Datenende. Asset wählen, Scan starten — Button zeigt Kandidaten-Zahl, Log zeigt Kandidaten mit Richtung/EVnet/Status; PASS-Karten erscheinen in REGISTRY mit DIR/EV-Spalten. ERWEITERT und NEUER BLOCK sind initial eingeklappt. „Neuer Block" mit `asset.is_bullish()` speichern → Feedback „✓ … · 1 Variante", erscheint in der Gruppen-Checklist, Kandidaten-Zähler erhöht sich. Ergebnis dem User berichten (kein Selbst-Abhaken ohne Lauf).

- [ ] **Step 8: Commit**

```bash
git add src/view/tabs/research.py tests/view/test_research_tab.py
git commit -m "feat(view): research tab v2 — data selection, template management, net-EV registry columns"
```

---

### Task 9: Dokumentation

**Files:**
- Modify: `docs/dashboard.md` (RESEARCH-Tab-Abschnitt)
- Modify: `docs/roadmap.md` (Eintrag als erledigt markieren bzw. ergänzen)

**Interfaces:** keine — reine Doku.

- [ ] **Step 1: `docs/dashboard.md` — Scanner-Abschnitt ersetzen**

Den bestehenden Scanner-Absatz im RESEARCH-Abschnitt durch Folgendes ersetzen (EVA-Struktur beibehalten, falls der Abschnitt sie nutzt):

```markdown
### Scanner (v2)

Der Scanner testet Signal-Ideen statistisch, bevor eine Strategie gecodet wird.
Signal-Blöcke sind YAML-Templates in `signals/templates/` (L4-Ausdrücke mit
Parameter-Grid) und können direkt im Tab angelegt werden („Neuer Block").

Datenauswahl im Tab (Asset / Zeitraum / Interval, gecacht über den FeatureStore)
— unabhängig vom letzten Backtest-Run.

PASS-Kriterium: **Netto-EV > 0** (nach Roundtrip-Kosten aus config.yaml, im Tab
überschreibbar) **UND Bootstrap-p (BH-korrigiert) < α** (Moving-Block-Bootstrap,
robust gegen überlappende Forward-Returns) **UND Zeitsplit-Stabilität**
(Netto-EV in beiden Zeithälften positiv). Jedes Signal wird in beide Richtungen
getestet — stark negativer EV wird zur Short-Karte.

Validierte Karten enthalten den copy-paste-fertigen L4-Ausdruck (`expr`) für die
spätere Strategie-Implementierung.
```

- [ ] **Step 2: `docs/roadmap.md`** — unter den Research-/Math-Einträgen ergänzen: „Block-Bootstrap (Math-Roadmap) ✅ als `src/core/math/bootstrap.py` im Zuge Scanner v2 (2026-07)". Falls ein Scanner-/Research-Eintrag existiert, dort v2 als erledigt vermerken.

- [ ] **Step 3: Volle Suite + Commit**

Run: `venv/bin/python -m pytest`
Expected: alle passed, keine neuen Failures gegenüber Task 8

```bash
git add docs/dashboard.md docs/roadmap.md
git commit -m "docs: research scanner v2 — templates, net-EV/bootstrap/split PASS criteria"
```

---

## Self-Review (durchgeführt beim Schreiben)

- **Spec-Abdeckung:** Templates+Textfeld (T4/T8), eigene Datenauswahl (T7/T8), Short-Karten (T2/T6), Kosten-EV (T2/T6), Block-Bootstrap (T1/T6), Zeitsplit (T6), BH über Sweep (T6), Karten-Felder (T5), FeatureDep-Auflösung (T4/T6), Migration der 12 Blöcke (T6 Step 5), Fehler-Handling im Scan-Log (T6/T7), UI-Umbau (T8), `set_scan_data`-Entkopplung (T7). Peak-Horizont per max |Netto-EV| (T2 `peak_net`).
- **Bekannte bewusste Abweichungen:** (1) `{param}`-Platzhalter auch im `expr` (siehe Global Constraints). (2) `has_upper_wick` nutzt die korrekte Docht-Definition statt der alten `(h−c)>(c−l)`-Näherung. (3) Bei zu wenig Daten für den Split (< 100 Bars) gilt das Signal als split-stabil — der Scan bleibt nutzbar, die Karte zeigt leere `split_halves`.
- **Typ-Konsistenz:** `CandidateSpec.expr_text` überall; `ScanResult.split_stable: bool` + `split_halves: list`; `SignalCard.expr` ersetzt `l4_hint` repo-weit (T5 greppt, T6/T8 räumen die Aufrufer).
