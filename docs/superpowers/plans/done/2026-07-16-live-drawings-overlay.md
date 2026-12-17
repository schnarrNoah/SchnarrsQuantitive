# LIVE-Tab Drawing-Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Zeichnet die im DEV-Tab bereits vorhandenen Level-Drawings (FVG, Swings, Sessions, HTF, Volume-Profile) auch im LIVE-Tab-Chart ein — ohne die Drawing-Logik ein zweites Mal zu implementieren.

**Architecture:** `LiveTestRunner` berechnet pro Poll-Zyklus bereits `result.equity_df` — denselben vollständig indikator-angereicherten DataFrame, den der Backtest-Pfad für `chart_builder.build_focused_chart()` nutzt (inkl. `active_bull_fvg_top`, `lo_high`, `htf_1h_high`, `prev_day_poc`, …). Dieser DataFrame wird aktuell nach jedem Poll verworfen. Der Runner cached künftig einen begrenzten Tail dieses DataFrames pro (Strategie, Ticker); der LIVE-Chart-Callback liest ihn aus und ruft `batch_extract_contexts()` + `draw_trade_context()` aus `src/view/trade_drawings.py` auf — exakt dieselben Funktionen, die der DEV-Tab verwendet. Kein neuer Drawing-Code, keine zweite Implementierung.

**Tech Stack:** Python, Polars, Plotly (`go.Figure`), Dash-Callbacks, pytest.

## Global Constraints

- Zero-duplication: Es wird ausschließlich `batch_extract_contexts` / `draw_trade_context` aus `src/view/trade_drawings.py` wiederverwendet — keine neue Drawing-Funktion für Level-Overlays.
- Level-Overlay nur bei `interval == "1m"`: Die Level-Spalten werden von `LiveTestRunner` ausschließlich auf 1-Minuten-Daten berechnet (`_INTERVAL = "1m"` in `src/live/runner.py`). `draw_trade_context` sucht Origin-Bars per exaktem Werte-Vergleich in `window_df` — auf resampelten 5m/15m/1h/4h-Kerzen gibt es diese Bars nicht 1:1, das Overlay würde falsch oder gar nicht zeichnen. Andere Timeframes zeigen weiterhin nur Candles + Trade-Marker (unverändert).
- Overlay nur wenn ein Live-Leg ausgewählt ist (`selected_leg.ticker == symbol`) — identische Guard-Bedingung wie das bestehende `add_trade_overlay`, kein Overlay auf dem bloßen Symbol-Chart ohne Strategie-Kontext.
- Fehler im Overlay dürfen den Chart nie zum Absturz bringen — try/except mit Logging, exakt wie beim bestehenden Trade-Overlay.
- Gecachte Kontext-DataFrames werden auf `_CONTEXT_TAIL_ROWS` (600 Zeilen) begrenzt — der Live-Chart zeigt maximal 500 Kerzen (`_MAX_BUFFER_CANDLES` in `src/live/feed.py`), 600 gibt Marge für Origin-Lookups nahe dem linken Fensterrand. Keine unbegrenzte Speicherung von 30 Tagen Warmup-Historie pro Poll-Zyklus.

---

### Task 1: LiveTestRunner cached den Indikator-Kontext pro Leg

**Files:**
- Modify: `src/live/runner.py:149-376` (Klasse `LiveTestRunner` + Modul-Ende)
- Test: `tests/live/test_runner.py`

**Interfaces:**
- Produces: `LiveTestRunner.get_context(*, strategy_name: str, ticker: str) -> "pl.DataFrame | None"` — letzter gecachter `equity_df`-Tail, `None` falls noch kein Poll-Zyklus für dieses Leg lief.
- Produces: `get_default_runner() -> "LiveTestRunner | None"` (Modul-Funktion in `src/live/runner.py`) — liefert die von `start_default_runner()` gestartete Singleton-Instanz, `None` falls noch nicht gestartet oder `live.enabled: false`.
- Produces: `_CONTEXT_TAIL_ROWS = 600` (Modul-Konstante in `src/live/runner.py`).

- [ ] **Step 1: Write the failing tests**

In `tests/live/test_runner.py`, ergänze im Abschnitt "── Kontext-Joins" (ans Dateiende anhängen):

```python
# ── Kontext-Cache für LIVE-Chart-Overlay ──────────────────────────────────────

def test_get_context_returns_none_before_first_run(tmp_path):
    strategy = _DummyStrategy("S1")
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(5)]}))
    assert runner.get_context(strategy_name="S1", ticker="BTCUSDT") is None


def test_get_context_caches_equity_df_after_run_once(tmp_path):
    strategy = _DummyStrategy("S1")
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(5)]}))
    runner.run_once()
    ctx = runner.get_context(strategy_name="S1", ticker="BTCUSDT")
    assert ctx is not None
    assert ctx.height == 4   # nur die geschlossenen Kerzen (letzte ist offen)


def test_get_context_returns_none_for_unknown_leg(tmp_path):
    strategy = _DummyStrategy("S1")
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(5)]}))
    runner.run_once()
    assert runner.get_context(strategy_name="S1", ticker="ETHUSDT") is None
    assert runner.get_context(strategy_name="Unbekannt", ticker="BTCUSDT") is None


def test_get_context_bounded_to_tail_rows(tmp_path):
    from src.live.runner import _CONTEXT_TAIL_ROWS
    strategy = _DummyStrategy("S1")
    big = _l0_frame(_CONTEXT_TAIL_ROWS + 200)
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [big]}))
    runner.run_once()
    ctx = runner.get_context(strategy_name="S1", ticker="BTCUSDT")
    assert ctx.height == _CONTEXT_TAIL_ROWS


def test_get_default_runner_none_before_start(monkeypatch):
    import src.live.runner as runner_mod
    monkeypatch.setattr(runner_mod, "_default_runner", None)
    assert runner_mod.get_default_runner() is None


def test_get_default_runner_returns_started_instance(monkeypatch, tmp_path):
    import src.live.runner as runner_mod
    strategy = _DummyStrategy("S1")
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(5)]}))
    monkeypatch.setattr(runner_mod, "_default_runner", runner)
    assert runner_mod.get_default_runner() is runner
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/live/test_runner.py -k "get_context or get_default_runner" -v`
Expected: FAIL — `AttributeError: 'LiveTestRunner' object has no attribute 'get_context'` (und `ImportError`/`AttributeError` für `get_default_runner`, `_CONTEXT_TAIL_ROWS`).

- [ ] **Step 3: Implement the cache in LiveTestRunner**

In `src/live/runner.py`, ergänze nach der bestehenden Konstante `_INTERVAL = "1m"` (Zeile 38):

```python
_INTERVAL = "1m"   # Pipeline läuft wie der Backtest immer auf 1m.

# Bounds den gecachten Kontext-DataFrame pro Leg — der LIVE-Chart zeigt max.
# 500 Kerzen (_MAX_BUFFER_CANDLES in feed.py), 600 gibt Marge für
# Origin-Lookups nahe dem linken Fensterrand.
_CONTEXT_TAIL_ROWS = 600
```

Im `LiveTestRunner.__init__` (nach Zeile `self._thread: "threading.Thread | None" = None`, vor Ende der Methode):

```python
        self._last_closed: dict[str, object] = {}
        self._status: dict = {"strategies": {}}
        self._context_lock = threading.Lock()
        self._contexts: "dict[tuple[str, str], pl.DataFrame]" = {}
        self._thread: "threading.Thread | None" = None
```

In `_run_entry`, direkt nach der Zeile `result = strategy.run_strategy(frame, {})`:

```python
                result = strategy.run_strategy(frame, {})
                with self._context_lock:
                    self._contexts[(name, ticker)] = \
                        result.equity_df.tail(_CONTEXT_TAIL_ROWS)
```

Neue öffentliche Methode, direkt nach `_symbols()` (vor dem `# ── Lifecycle` Kommentar):

```python
    def get_context(self, *, strategy_name: str, ticker: str) -> "pl.DataFrame | None":
        """Letzter gecachter equity_df-Tail (≤ _CONTEXT_TAIL_ROWS Zeilen) für
        (strategy_name, ticker) — None falls noch kein Poll-Zyklus lief.
        Für das LIVE-Chart-Level-Overlay (tabs/live.py)."""
        with self._context_lock:
            return self._contexts.get((strategy_name, ticker))
```

Am Dateiende, nach `start_default_runner(...)`:

```python
def get_default_runner() -> "LiveTestRunner | None":
    """Die von start_default_runner() gestartete Singleton-Instanz — None
    falls noch nicht gestartet oder live.enabled: false. tabs/live.py nutzt
    dies, um den Indikator-Kontext für das Level-Overlay zu lesen."""
    return _default_runner
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/live/test_runner.py -v`
Expected: PASS — alle bestehenden und neuen Tests grün.

- [ ] **Step 5: Commit**

```bash
git add src/live/runner.py tests/live/test_runner.py
git commit -m "feat(live): cache indicator context per leg for chart overlay reuse"
```

---

### Task 2: LIVE-Chart zeichnet den gecachten Kontext über bestehende Drawing-Funktionen

**Files:**
- Modify: `src/view/tabs/live.py`
- Test: `tests/view/test_v3_live_tab.py`

**Interfaces:**
- Consumes: `LiveTestRunner.get_context(*, strategy_name: str, ticker: str) -> "pl.DataFrame | None"` und `get_default_runner() -> "LiveTestRunner | None"` (Task 1).
- Consumes: `batch_extract_contexts(final_df, entry_indices) -> list[dict]` und `draw_trade_context(fig, context, window_df, t_win_end, *, row=None, draw_htf=True, skip_sessions=False) -> None` aus `src/view/trade_drawings.py` (bestehend, unverändert).
- Produces: `add_context_overlay(*, fig: go.Figure, context_df: "pl.DataFrame | None") -> None` in `src/view/tabs/live.py`.

- [ ] **Step 1: Write the failing tests**

In `tests/view/test_v3_live_tab.py`, ergänze nach dem Abschnitt "── Trade-Overlay (M6)" (nach `test_trade_overlay_empty_is_noop`, vor "── Tab-Navigation beim Leg-Klick"):

```python
# ── Level-Overlay (Kontext-Drawings, wiederverwendet von trade_drawings.py) ──

def test_add_context_overlay_draws_fvg_shape():
    import plotly.graph_objects as go
    from datetime import datetime, timedelta
    from src.view.tabs.live import add_context_overlay
    t0 = datetime(2026, 7, 12, 10, 0)
    ts = [t0 + timedelta(minutes=i) for i in range(5)]
    df = pl.DataFrame({
        "t": ts,
        "o": [100.0] * 5, "h": [101.0] * 5, "l": [99.0] * 5, "c": [100.5] * 5,
        "active_bull_fvg_top":    [None, None, 101.5, 101.5, 101.5],
        "active_bull_fvg_bottom": [None, None, 100.5, 100.5, 100.5],
    })
    fig = go.Figure(go.Candlestick(
        x=df["t"].to_list(), open=df["o"].to_list(), high=df["h"].to_list(),
        low=df["l"].to_list(), close=df["c"].to_list()))
    add_context_overlay(fig=fig, context_df=df)
    assert len(fig.layout.shapes) >= 1


def test_add_context_overlay_no_level_columns_is_noop():
    import plotly.graph_objects as go
    from datetime import datetime
    from src.view.tabs.live import add_context_overlay
    df = pl.DataFrame({
        "t": [datetime(2026, 7, 12, 10, 0)],
        "o": [100.0], "h": [101.0], "l": [99.0], "c": [100.5],
    })
    fig = go.Figure()
    add_context_overlay(fig=fig, context_df=df)
    assert len(fig.layout.shapes) == 0


def test_add_context_overlay_none_is_noop():
    import plotly.graph_objects as go
    from src.view.tabs.live import add_context_overlay
    fig = go.Figure()
    add_context_overlay(fig=fig, context_df=None)
    assert len(fig.layout.shapes) == 0


def test_add_context_overlay_empty_df_is_noop():
    import plotly.graph_objects as go
    from src.view.tabs.live import add_context_overlay
    fig = go.Figure()
    add_context_overlay(fig=fig, context_df=pl.DataFrame())
    assert len(fig.layout.shapes) == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/view/test_v3_live_tab.py -k add_context_overlay -v`
Expected: FAIL — `ImportError: cannot import name 'add_context_overlay' from 'src.view.tabs.live'`.

- [ ] **Step 3: Implement add_context_overlay and wire it into the render callback**

In `src/view/tabs/live.py`, Imports ergänzen (nach den bestehenden Imports, Zeile 16-28):

```python
from dash import ALL, Input, Output, State, callback_context, dcc, html, no_update
import pandas as pd
import plotly.graph_objects as go
import polars as pl

from src.core.log import get_logger
from src.live.feed import VALID_INTERVALS, BinanceFeed
from src.live.results import load_live_trades
from src.live.runner import get_default_runner
from src.view.sidebar_nav import resolve_sidebar_click
from src.view.theme import (
    C_GRAY as _C_GRAY, C_GREEN as _C_GREEN, C_LINE as _C_LINE,
    C_RED as _C_RED, FONT as _FONT, FS_SM as _FS_SM,
    empty_figure, style_trade,
)
from src.view.trade_drawings import batch_extract_contexts, draw_trade_context
```

Neue Funktion direkt nach `add_trade_overlay` (nach Zeile 136, vor `def live_symbols`):

```python
def add_context_overlay(*, fig: go.Figure, context_df: "pl.DataFrame | None") -> None:
    """Zeichnet die aktuell aktiven Level (FVG/Sessions/Swings/HTF/VP) auf den
    Live-Chart — ruft dieselben Drawing-Funktionen wie der DEV-Tab
    (src/view/trade_drawings.py) auf, nur mit dem letzten Kerzen-Index statt
    einem historischen Trade-Entry als Referenzpunkt."""
    if context_df is None or context_df.is_empty():
        return
    last_idx = context_df.height - 1
    context  = batch_extract_contexts(context_df, [last_idx])[0]
    if not context:
        return
    t_us      = context_df["t"].cast(pl.Datetime("us")).cast(pl.Int64)[last_idx]
    t_win_end = pd.Timestamp(int(t_us), unit="us")
    draw_trade_context(fig, context, context_df, t_win_end)
```

In `register_live_callbacks`, innerhalb `_render_live_chart`, den bestehenden Trade-Overlay-Block erweitern (Zeile 242-250):

```python
        if selected_leg and selected_leg.get("ticker") == symbol:
            try:
                trades = load_live_trades(strategy_name=selected_leg["strategy"])
                if not trades.is_empty() and "leg" in trades.columns:
                    add_trade_overlay(
                        fig=fig,
                        trades=trades.filter(pl.col("leg") == symbol))
            except Exception:
                _log.warning("Trade-Overlay fehlgeschlagen.", exc_info=True)
            # Level-Overlay nur auf 1m: die Kontext-Spalten werden vom
            # LiveTestRunner ausschließlich auf 1m-Daten berechnet — auf
            # resampelten Timeframes gäbe es keine passenden Origin-Bars.
            if interval == "1m":
                try:
                    runner = get_default_runner()
                    if runner is not None:
                        context_df = runner.get_context(
                            strategy_name=selected_leg["strategy"], ticker=symbol)
                        add_context_overlay(fig=fig, context_df=context_df)
                except Exception:
                    _log.warning("Level-Overlay fehlgeschlagen.", exc_info=True)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/view/test_v3_live_tab.py -v`
Expected: PASS — alle bestehenden und neuen Tests grün.

- [ ] **Step 5: Run the full test suite to check for regressions**

Run: `pytest tests/live/ tests/view/ -v`
Expected: PASS — keine Regressionen in Live- oder View-Tests.

- [ ] **Step 6: Commit**

```bash
git add src/view/tabs/live.py tests/view/test_v3_live_tab.py
git commit -m "feat(live): overlay FVG/session/swing/HTF/VP levels on LIVE chart via existing trade_drawings"
```

---

## Manual Verification (nach beiden Tasks)

1. `LIVE_CONFIG.enabled: true` in der Config sicherstellen und den Webviewer starten.
2. Im LIVE-Tab ein Leg mit aktiver Strategie auswählen (Sidebar-Klick), Timeframe auf `1m` lassen.
3. Nach dem ersten abgeschlossenen 1m-Poll-Zyklus des Runners (siehe `results/live/status.json` → `last_run_t`) sollten FVG-Boxen, Session-Linien, Swing-Marker etc. im Chart erscheinen, sofern die gewählte Strategie entsprechende Indikator-Spalten führt.
4. Auf einen anderen Timeframe (z. B. `5m`) wechseln → Level-Overlay verschwindet, nur Candles + Trade-Marker bleiben (erwartetes Verhalten laut Global Constraints).
