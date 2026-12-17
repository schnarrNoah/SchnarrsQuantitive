# M5 LIVE-Mode Stufe 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** LIVE als vierte Trichterstufe im v3-Dashboard mit Live-Candlestick-Chart aus Binance-Spot-Klines (REST-Polling, 1,5 s).

**Architecture:** Neues Paket `src/live/` mit `BinanceFeed` (REST `GET /api/v3/klines` via `urllib`, In-Memory-Buffer pro (symbol, interval), inkrementeller Merge). Neues Tab-Modul `src/view/tabs/live.py` nach dem Muster von `tabs/trades.py` (`live_layout()` + `register_live_callbacks(app)`). Integration in `webviewer_v3.py` über `_MODE_TABS`-Erweiterung — URL-Routing und Tab-Strip fallen automatisch mit.

**Tech Stack:** Python 3, Polars (Float32-Standard), Dash/Plotly, `urllib.request` (keine neue Dependency), pytest.

## Global Constraints

- Alle öffentlichen Funktionen: keyword-only Parameter, ausgeschriebene Namen (kein `df`, `cfg` in Signaturen).
- Indikator-/Datenspalten Float32 (Haus-Standard), `t` als `pl.Datetime("ms")`.
- Kein WebSocket, kein Hintergrund-Thread, keine Persistenz des Live-Buffers (M5-Scope).
- Tests mocken HTTP komplett — kein echter Netzwerkzugriff in der Suite.
- Spec: `docs/superpowers/specs/2026-07-11-m5-live-mode-stage1-design.md`.

---

### Task 1: BinanceFeed (`src/live/feed.py`)

**Files:**
- Create: `src/live/__init__.py` (leer)
- Create: `src/live/feed.py`
- Test: `tests/live/__init__.py` (leer), `tests/live/test_feed.py`

**Interfaces:**
- Produces: `VALID_INTERVALS: tuple[str, ...]`, `klines_to_frame(raw: list) -> pl.DataFrame`, `fetch_klines(*, symbol, interval, limit=500, start_time_ms=None) -> pl.DataFrame`, `class BinanceFeed` mit `update(*, symbol: str, interval: str) -> dict` (Rückgabe `{"candles": pl.DataFrame | None, "error": str | None}`).

- [ ] **Step 1: Failing Tests schreiben** — `tests/live/test_feed.py`:

```python
"""
M5: BinanceFeed — Spot-Klines via REST, In-Memory-Buffer, inkrementeller Merge.
HTTP ist komplett gemockt (monkeypatch auf src.live.feed._http_get_json).
"""
from __future__ import annotations

import polars as pl
import pytest


def _kline(t_ms: int, o: float, h: float, l: float, c: float, v: float = 1.0) -> list:
    # Binance-Kline-Row: [openTime, open, high, low, close, volume, closeTime, ...]
    return [t_ms, str(o), str(h), str(l), str(c), str(v),
            t_ms + 59_999, "0", 0, "0", "0", "0"]


# ── klines_to_frame ───────────────────────────────────────────────────────────

def test_klines_to_frame_schema_and_dtypes():
    from src.live.feed import klines_to_frame
    frame = klines_to_frame([_kline(1_700_000_000_000, 100, 101, 99, 100.5)])
    assert frame.columns == ["t", "o", "h", "l", "c", "v"]
    assert frame["t"].dtype == pl.Datetime("ms")
    for col in ("o", "h", "l", "c", "v"):
        assert frame[col].dtype == pl.Float32
    assert frame["c"][0] == pytest.approx(100.5)


def test_klines_to_frame_empty_input():
    from src.live.feed import klines_to_frame
    frame = klines_to_frame([])
    assert frame.is_empty()
    assert frame.columns == ["t", "o", "h", "l", "c", "v"]


# ── fetch_klines ──────────────────────────────────────────────────────────────

def test_fetch_klines_builds_url_with_params(monkeypatch):
    import src.live.feed as feed
    captured = {}

    def _fake(url):
        captured["url"] = url
        return [_kline(1_700_000_000_000, 1, 2, 0.5, 1.5)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    frame = feed.fetch_klines(symbol="BTCUSDT", interval="1m",
                              start_time_ms=1_700_000_000_000)
    assert "symbol=BTCUSDT" in captured["url"]
    assert "interval=1m" in captured["url"]
    assert "startTime=1700000000000" in captured["url"]
    assert frame.height == 1


# ── BinanceFeed.update ────────────────────────────────────────────────────────

def test_update_first_call_fetches_history(monkeypatch):
    import src.live.feed as feed
    calls = []

    def _fake(url):
        calls.append(url)
        return [_kline(1_700_000_000_000 + i * 60_000, 100, 101, 99, 100)
                for i in range(3)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    result = feed.BinanceFeed().update(symbol="BTCUSDT", interval="1m")
    assert result["error"] is None
    assert result["candles"].height == 3
    assert "startTime" not in calls[0]


def test_update_incremental_replaces_open_candle(monkeypatch):
    import src.live.feed as feed
    t0 = 1_700_000_000_000
    responses = [
        [_kline(t0, 100, 101, 99, 100), _kline(t0 + 60_000, 100, 102, 100, 101)],
        # Zweiter Poll: letzte Kerze (t0+60k) abgeschlossen mit neuem Close,
        # plus eine neue offene Kerze.
        [_kline(t0 + 60_000, 100, 103, 100, 102.5),
         _kline(t0 + 120_000, 102.5, 104, 102, 103)],
    ]
    urls = []

    def _fake(url):
        urls.append(url)
        return responses[len(urls) - 1]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    binance_feed = feed.BinanceFeed()
    binance_feed.update(symbol="BTCUSDT", interval="1m")
    result = binance_feed.update(symbol="BTCUSDT", interval="1m")

    candles = result["candles"]
    assert f"startTime={t0 + 60_000}" in urls[1]
    assert candles.height == 3
    # Die vormals offene Kerze wurde durch die frische Version ersetzt.
    assert candles.filter(
        pl.col("t").cast(pl.Int64) == t0 + 60_000)["c"][0] == pytest.approx(102.5)


def test_update_caps_buffer(monkeypatch):
    import src.live.feed as feed
    monkeypatch.setattr(feed, "_MAX_BUFFER_CANDLES", 5)

    def _fake(url):
        return [_kline(1_700_000_000_000 + i * 60_000, 1, 2, 0.5, 1)
                for i in range(8)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    result = feed.BinanceFeed().update(symbol="BTCUSDT", interval="1m")
    assert result["candles"].height == 5


def test_update_keeps_buffer_on_error(monkeypatch):
    import src.live.feed as feed
    state = {"fail": False}

    def _fake(url):
        if state["fail"]:
            raise OSError("network down")
        return [_kline(1_700_000_000_000, 100, 101, 99, 100)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    binance_feed = feed.BinanceFeed()
    first = binance_feed.update(symbol="BTCUSDT", interval="1m")
    state["fail"] = True
    second = binance_feed.update(symbol="BTCUSDT", interval="1m")
    assert second["error"] is not None
    assert second["candles"].height == first["candles"].height


def test_buffers_are_isolated_per_symbol_and_interval(monkeypatch):
    import src.live.feed as feed

    def _fake(url):
        return [_kline(1_700_000_000_000, 100, 101, 99, 100)]

    monkeypatch.setattr(feed, "_http_get_json", _fake)
    binance_feed = feed.BinanceFeed()
    binance_feed.update(symbol="BTCUSDT", interval="1m")
    result = binance_feed.update(symbol="ETHUSDT", interval="5m")
    assert result["candles"].height == 1
```

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `pytest tests/live/test_feed.py -v`
Expected: FAIL/ERROR mit `ModuleNotFoundError: No module named 'src.live'`

- [ ] **Step 3: Implementierung** — `src/live/__init__.py` (leer) und `src/live/feed.py`:

```python
"""
feed.py — BinanceFeed: Spot-Klines via REST-Polling für den LIVE-Mode (M5).

Kein WebSocket, kein Hintergrund-Thread: jeder Fetch läuft synchron im
Dash-Callback-Tick (dcc.Interval). Der Buffer pro (symbol, interval) wird
inkrementell aktualisiert — die letzte gepufferte Kerze war beim vorherigen
Poll noch offen und wird durch die frische Version ersetzt (unique keep=last),
neuere Kerzen werden angehängt.
"""
from __future__ import annotations

import json
import threading
import urllib.request
from urllib.parse import urlencode

import polars as pl

from src.core.log import get_logger

_log = get_logger("live.feed")

_KLINES_URL         = "https://api.binance.com/api/v3/klines"
_MAX_BUFFER_CANDLES = 500

# Von Binance direkt lieferbare Timeframes des LIVE-Charts (kein Resampling).
VALID_INTERVALS = ("1m", "5m", "15m", "1h", "4h")

_EMPTY_FRAME = pl.DataFrame(schema={
    "t": pl.Datetime("ms"),
    "o": pl.Float32, "h": pl.Float32, "l": pl.Float32,
    "c": pl.Float32, "v": pl.Float32,
})


def _http_get_json(url: str) -> list:
    request = urllib.request.Request(
        url, headers={"User-Agent": "QuantProjects/1.0"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode())


def klines_to_frame(raw: list) -> pl.DataFrame:
    """Binance-Kline-Rows → DataFrame t/o/h/l/c/v (Datetime ms, Float32)."""
    if not raw:
        return _EMPTY_FRAME.clone()
    return pl.DataFrame({
        "t": [int(row[0])   for row in raw],
        "o": [float(row[1]) for row in raw],
        "h": [float(row[2]) for row in raw],
        "l": [float(row[3]) for row in raw],
        "c": [float(row[4]) for row in raw],
        "v": [float(row[5]) for row in raw],
    }).with_columns(
        pl.from_epoch("t", time_unit="ms").cast(pl.Datetime("ms")).alias("t"),
        pl.col("o").cast(pl.Float32), pl.col("h").cast(pl.Float32),
        pl.col("l").cast(pl.Float32), pl.col("c").cast(pl.Float32),
        pl.col("v").cast(pl.Float32),
    )


def fetch_klines(
    *,
    symbol: str,
    interval: str,
    limit: int = _MAX_BUFFER_CANDLES,
    start_time_ms: "int | None" = None,
) -> pl.DataFrame:
    """Ein REST-Aufruf GET /api/v3/klines → geparster Kerzen-Frame."""
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_time_ms is not None:
        params["startTime"] = start_time_ms
    return klines_to_frame(_http_get_json(f"{_KLINES_URL}?{urlencode(params)}"))


def _merge_candles(
    buffered: "pl.DataFrame | None",
    fresh: pl.DataFrame,
) -> pl.DataFrame:
    if buffered is None or buffered.is_empty():
        merged = fresh
    elif fresh.is_empty():
        merged = buffered
    else:
        merged = pl.concat([buffered, fresh]) \
                   .unique(subset="t", keep="last").sort("t")
    if merged.height > _MAX_BUFFER_CANDLES:
        merged = merged.tail(_MAX_BUFFER_CANDLES)
    return merged


class BinanceFeed:
    """Hält pro (symbol, interval) einen Kerzen-Buffer und aktualisiert ihn
    inkrementell. Der Lock schützt die Buffer-Map — Dash-Callbacks können
    parallel laufen."""

    def __init__(self):
        self._buffers: "dict[tuple[str, str], pl.DataFrame]" = {}
        self._lock = threading.Lock()

    def update(self, *, symbol: str, interval: str) -> dict:
        """Ein Poll-Tick: Erst-Fetch der Historie, danach inkrementell ab der
        Open-Time der letzten gepufferten (noch offenen) Kerze. Bei Fehlern
        bleibt der alte Buffer stehen und `error` trägt die Meldung."""
        key = (symbol, interval)
        with self._lock:
            buffered = self._buffers.get(key)

        try:
            if buffered is None or buffered.is_empty():
                fresh = fetch_klines(symbol=symbol, interval=interval)
            else:
                last_open_ms = int(buffered["t"].cast(pl.Int64)[-1])
                fresh = fetch_klines(symbol=symbol, interval=interval,
                                     start_time_ms=last_open_ms)
        except Exception as error:
            _log.warning("BinanceFeed-Update %s/%s fehlgeschlagen: %s",
                         symbol, interval, error)
            return {"candles": buffered, "error": str(error)}

        merged = _merge_candles(buffered, fresh)
        with self._lock:
            self._buffers[key] = merged
        return {"candles": merged, "error": None}
```

- [ ] **Step 4: Tests laufen lassen — müssen grün sein**

Run: `pytest tests/live/test_feed.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add src/live tests/live
git commit -m "feat(live): BinanceFeed — Spot-Klines via REST-Polling mit inkrementellem Buffer (M5)"
```

---

### Task 2: LIVE-Tab (`src/view/tabs/live.py`)

**Files:**
- Create: `src/view/tabs/live.py`
- Test: `tests/view/test_v3_live_tab.py`

**Interfaces:**
- Consumes: `src.live.feed.BinanceFeed`, `VALID_INTERVALS` (Task 1).
- Produces: `live_symbols(*, active_strategies=None) -> list[str]`, `live_layout() -> html.Div`, `build_live_chart(*, candles, symbol, interval) -> go.Figure`, `register_live_callbacks(app) -> None`.

- [ ] **Step 1: Failing Tests schreiben** — `tests/view/test_v3_live_tab.py`:

```python
"""
M5: LIVE-Tab — Symbol-Dropdown aus config-Assets, Timeframe-Buttons,
Candlestick-Chart mit uirevision (Zoom übersteht Polling-Ticks).
"""
from __future__ import annotations

import polars as pl


def _ids(component, found=None):
    found = found if found is not None else set()
    comp_id = getattr(component, "id", None)
    if comp_id is not None:
        found.add(str(comp_id))
    for child in getattr(component, "children", None) or [] \
            if isinstance(getattr(component, "children", None), list) \
            else ([component.children] if getattr(component, "children", None) is not None else []):
        _ids(child, found)
    return found


# ── live_symbols ──────────────────────────────────────────────────────────────

def test_live_symbols_derived_from_assets():
    from src.view.tabs.live import live_symbols
    symbols = live_symbols(active_strategies=[
        {"assets": ["data/BTCUSDT"]},
        {"assets": ["data/ETHUSDT", "data/BTCUSDT"]},
    ])
    assert symbols == ["BTCUSDT", "ETHUSDT"]


def test_live_symbols_fallback_btcusdt():
    from src.view.tabs.live import live_symbols
    assert live_symbols(active_strategies=[]) == ["BTCUSDT"]
    assert live_symbols(active_strategies=[{"assets": []}]) == ["BTCUSDT"]


# ── live_layout ───────────────────────────────────────────────────────────────

def test_live_layout_contains_core_components():
    from src.view.tabs.live import live_layout
    ids = _ids(live_layout())
    assert "v3-live-symbol" in ids
    assert "v3-live-chart" in ids
    assert "v3-live-poll" in ids
    assert "v3-live-status" in ids
    assert "v3-live-tf-store" in ids


def test_live_layout_has_all_timeframe_buttons():
    from src.live.feed import VALID_INTERVALS
    from src.view.tabs.live import live_layout
    ids = _ids(live_layout())
    for interval in VALID_INTERVALS:
        assert any(f"'tf': '{interval}'" in i or f'"tf": "{interval}"' in i
                   for i in ids), interval


# ── build_live_chart ──────────────────────────────────────────────────────────

def _candles():
    return pl.DataFrame({
        "t": [1_700_000_000_000, 1_700_000_060_000],
        "o": [100.0, 101.0], "h": [102.0, 103.0],
        "l": [99.0, 100.0],  "c": [101.0, 102.0], "v": [1.0, 2.0],
    }).with_columns(pl.from_epoch("t", time_unit="ms").alias("t"))


def test_build_live_chart_is_candlestick_with_uirevision():
    from src.view.tabs.live import build_live_chart
    fig = build_live_chart(candles=_candles(), symbol="BTCUSDT", interval="1m")
    assert fig.data[0].type == "candlestick"
    # Zoom/Pan muss Polling-Ticks überleben.
    assert fig.layout.uirevision == "BTCUSDT-1m"
```

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `pytest tests/view/test_v3_live_tab.py -v`
Expected: FAIL mit `ModuleNotFoundError: No module named 'src.view.tabs.live'`

- [ ] **Step 3: Implementierung** — `src/view/tabs/live.py`:

```python
"""
tabs/live.py — LIVE-Tab (M5): Live-Candlestick-Chart mit Binance-Spot-Daten.

Symbol-Dropdown (aus den assets: der active_strategies abgeleitet),
Timeframe-Buttons (1m/5m/15m/1h/4h), Polling per dcc.Interval (1,5 s).
Das Interval existiert nur innerhalb dieses Layouts — verlässt der User den
LIVE-Mode, verschwindet die Komponente aus dem DOM und das Polling stoppt.
Keine Signale, keine Paper-Trades (M6), keine Auswertung (M7).
"""
from __future__ import annotations

from datetime import datetime, timezone

from dash import ALL, Input, Output, callback_context, dcc, html, no_update
import plotly.graph_objects as go

from src.core.log import get_logger
from src.live.feed import VALID_INTERVALS, BinanceFeed
from src.view.theme import (
    C_GRAY as _C_GRAY, C_GREEN as _C_GREEN, C_LINE as _C_LINE,
    C_RED as _C_RED, FONT as _FONT, FS_SM as _FS_SM,
    empty_figure, style_trade,
)

_log = get_logger("view.tabs.live")

_FEED = BinanceFeed()

_POLL_INTERVAL_MS = 1500
_DEFAULT_SYMBOL   = "BTCUSDT"
_DEFAULT_INTERVAL = "1m"

_TF_BTN_BASE = {
    "fontFamily": _FONT, "fontSize": _FS_SM, "cursor": "pointer",
    "border": f"1px solid {_C_LINE}", "background": "transparent",
    "padding": "4px 12px", "color": _C_GRAY, "letterSpacing": "0.05em",
}
_TF_BTN_ACTIVE = {**_TF_BTN_BASE, "color": _C_GREEN, "borderColor": _C_GREEN}

_STATUS_STYLE = {
    "fontFamily": _FONT, "fontSize": _FS_SM, "color": _C_GRAY,
    "marginLeft": "auto",
}
_STATUS_STYLE_ERROR = {**_STATUS_STYLE, "color": _C_RED}


def live_symbols(*, active_strategies: "list[dict] | None" = None) -> list[str]:
    """Dropdown-Symbole aus den assets: der active_strategies —
    'data/BTCUSDT' → 'BTCUSDT'. Fallback BTCUSDT."""
    if active_strategies is None:
        try:
            from src.config.config import ACTIVE_STRATEGIES
            active_strategies = ACTIVE_STRATEGIES
        except Exception:
            _log.warning("Config nicht ladbar — Symbol-Fallback %s.",
                         _DEFAULT_SYMBOL, exc_info=True)
            active_strategies = []
    symbols = sorted({
        asset.rstrip("/").split("/")[-1].upper()
        for strategy in active_strategies
        for asset in (strategy.get("assets") or [])
        if asset
    })
    return symbols or [_DEFAULT_SYMBOL]


def live_layout() -> html.Div:
    symbols = live_symbols()
    default_symbol = _DEFAULT_SYMBOL if _DEFAULT_SYMBOL in symbols else symbols[0]
    return html.Div([
        html.Div([
            dcc.Dropdown(
                id="v3-live-symbol",
                options=[{"label": s, "value": s} for s in symbols],
                value=default_symbol, clearable=False,
                className="live-symbol-dropdown",
                style={"width": "160px"},
            ),
            html.Div([
                html.Button(
                    interval, n_clicks=0,
                    id={"type": "v3-live-tf", "tf": interval},
                    style=_TF_BTN_ACTIVE if interval == _DEFAULT_INTERVAL
                          else _TF_BTN_BASE,
                )
                for interval in VALID_INTERVALS
            ], style={"display": "flex", "gap": "6px"}),
            html.Span("", id="v3-live-status", style=_STATUS_STYLE),
        ], style={"display": "flex", "gap": "16px", "alignItems": "center",
                  "marginBottom": "12px"}),
        dcc.Graph(
            id="v3-live-chart",
            figure=empty_figure("Warte auf Live-Daten …"),
            config={"displayModeBar": False, "scrollZoom": True},
        ),
        dcc.Store(id="v3-live-tf-store", data=_DEFAULT_INTERVAL),
        dcc.Interval(id="v3-live-poll", interval=_POLL_INTERVAL_MS),
    ])


def build_live_chart(*, candles, symbol: str, interval: str) -> go.Figure:
    """Candlestick-Figure im Trade-Theme. uirevision hält Zoom/Pan über
    Polling-Ticks stabil, solange Symbol+Timeframe gleich bleiben."""
    fig = go.Figure(go.Candlestick(
        x=candles["t"].to_list(),
        open=candles["o"].to_list(), high=candles["h"].to_list(),
        low=candles["l"].to_list(), close=candles["c"].to_list(),
        increasing_line_color=_C_GREEN, decreasing_line_color=_C_RED,
        showlegend=False,
    ))
    style_trade(fig, title=f"{symbol} · {interval} · BINANCE SPOT · LIVE",
                height=560)
    fig.update_layout(uirevision=f"{symbol}-{interval}")
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def register_live_callbacks(app) -> None:
    """Registriert Polling-Render und Timeframe-Umschaltung des LIVE-Tabs."""

    @app.callback(
        Output("v3-live-chart",  "figure"),
        Output("v3-live-status", "children"),
        Output("v3-live-status", "style"),
        Input("v3-live-poll",     "n_intervals"),
        Input("v3-live-symbol",   "value"),
        Input("v3-live-tf-store", "data"),
    )
    def _render_live_chart(_tick, symbol, interval):
        if not symbol:
            return empty_figure("Kein Symbol gewählt"), "", _STATUS_STYLE
        interval = interval if interval in VALID_INTERVALS else _DEFAULT_INTERVAL
        result   = _FEED.update(symbol=symbol, interval=interval)
        candles  = result["candles"]
        stamp    = datetime.now(timezone.utc).strftime("%H:%M:%S")

        if candles is None or candles.is_empty():
            message = f"OFFLINE — {result['error']}" if result["error"] \
                      else "Keine Daten"
            return empty_figure("Keine Live-Daten"), message, _STATUS_STYLE_ERROR

        fig = build_live_chart(candles=candles, symbol=symbol, interval=interval)
        if result["error"]:
            return fig, f"OFFLINE — letzter Stand {stamp} UTC", _STATUS_STYLE_ERROR
        last_price = float(candles["c"][-1])
        return fig, f"{last_price:,.2f} · {stamp} UTC", _STATUS_STYLE

    @app.callback(
        Output("v3-live-tf-store", "data"),
        Output({"type": "v3-live-tf", "tf": ALL}, "style"),
        Input({"type": "v3-live-tf", "tf": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _switch_timeframe(_clicks):
        trig = callback_context.triggered_id
        if not isinstance(trig, dict) or trig.get("tf") not in VALID_INTERVALS:
            return no_update, [no_update] * len(VALID_INTERVALS)
        active = trig["tf"]
        styles = [
            _TF_BTN_ACTIVE if out["id"]["tf"] == active else _TF_BTN_BASE
            for out in callback_context.outputs_list[1]
        ]
        return active, styles
```

- [ ] **Step 4: Tests laufen lassen — müssen grün sein**

Run: `pytest tests/view/test_v3_live_tab.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add src/view/tabs/live.py tests/view/test_v3_live_tab.py
git commit -m "feat(view): LIVE-Tab — Symbol-Dropdown, Timeframe-Buttons, Live-Candlestick (M5)"
```

---

### Task 3: Integration in `webviewer_v3.py` + Dropdown-CSS

**Files:**
- Modify: `src/view/webviewer_v3.py` (`_MODE_TABS`, `_DEFAULT_TAB`, Banner, `_switch_mode`, `_mode_styles`, `_render_main`, Callback-Registrierung)
- Modify: `src/view/assets/style.css` (Dark-Theme für `.live-symbol-dropdown`; Pfad prüfen — `assets_folder="assets"` relativ zu `src/view/`)
- Test: `tests/view/test_v3_live_tab.py` (Integrations-Tests ergänzen)

**Interfaces:**
- Consumes: `live_layout()`, `register_live_callbacks(app)` (Task 2).
- Produces: Mode `live` mit Tab `chart` in `_MODE_TABS`; URL `/live/chart`.

- [ ] **Step 1: Failing Integrations-Tests ergänzen** — an `tests/view/test_v3_live_tab.py` anhängen:

```python
# ── v3-Integration ────────────────────────────────────────────────────────────

def test_mode_tabs_contain_live_chart():
    from src.view.webviewer_v3 import _DEFAULT_TAB, _MODE_TABS
    assert _MODE_TABS["live"] == [("CHART", "chart")]
    assert _DEFAULT_TAB["live"] == "chart"


def test_url_routing_accepts_live_chart():
    from src.view.webviewer_v3 import parse_url_state
    mode, tab, selected = parse_url_state(
        pathname="/live/chart", search="", strategy_names=[])
    assert (mode, tab, selected) == ("live", "chart", None)


def test_banner_has_live_mode_button():
    from src.view.webviewer_v3 import VisualizerV3
    layout = VisualizerV3(run_directory=None)._layout()
    assert "v3-mode-live" in _ids(layout)
```

- [ ] **Step 2: Tests laufen lassen — müssen fehlschlagen**

Run: `pytest tests/view/test_v3_live_tab.py -v -k "mode_tabs or url_routing or banner"`
Expected: 3 FAIL (`KeyError: 'live'` bzw. Assertion)

- [ ] **Step 3: `webviewer_v3.py` erweitern** — sechs Stellen:

3a. `_MODE_TABS` / `_DEFAULT_TAB`:

```python
_MODE_TABS = {
    "research":  [("HYPOTHESEN", "board"), ("SCANNER", "scanner"), ("REGISTRY", "registry")],
    "dev":       [("EDITOR", "editor"), ("CONFIG", "config")],
    # COMPARE wurde in WALLET aufgelöst (M3.5) — Hierarchie:
    # WALLET (Portfolio) → ANALYSE (Strategie) → TRADES (Trade).
    "portfolio": [("WALLET", "wallet"), ("ANALYSE", "analyse"),
                  ("TRADES", "trades")],
    # M5: Live-Chart (Binance-Spot). M6 ergänzt Paper-Trades im selben Mode.
    "live":      [("CHART", "chart")],
}

_DEFAULT_MODE = "portfolio"
_DEFAULT_TAB  = {"research": "board", "dev": "editor",
                 "portfolio": "wallet", "live": "chart"}
```

3b. Banner (nach dem PORTFOLIO-Button, vor dem Spacer-`html.Span`):

```python
                html.Button("PORTFOLIO", id="v3-mode-portfolio",
                            n_clicks=0, style=_MODE_BTN_ACTIVE),
                html.Span("→", style=_FUNNEL_ARROW_STYLE),
                html.Button("LIVE",      id="v3-mode-live",
                            n_clicks=0, style=_MODE_BTN_BASE),
```

Achtung: `_FUNNEL_ARROW_STYLE` hat `marginRight: 6px`, die Buttons ebenso — vor dem Pfeil nach PORTFOLIO nichts weiter nötig.

3c. `_switch_mode` — Input + Mapping ergänzen:

```python
        @app.callback(
            Output("v3-mode",       "data"),
            Output("v3-active-tab", "data"),
            Input("v3-mode-research",  "n_clicks"),
            Input("v3-mode-dev",       "n_clicks"),
            Input("v3-mode-portfolio", "n_clicks"),
            Input("v3-mode-live",      "n_clicks"),
            State("v3-mode", "data"),
            prevent_initial_call=True,
        )
        def _switch_mode(_r, _d, _p, _l, current):
            trig = callback_context.triggered_id
            new = {"v3-mode-research": "research",
                   "v3-mode-dev": "dev",
                   "v3-mode-portfolio": "portfolio",
                   "v3-mode-live": "live"}.get(trig, current)
            return new, _DEFAULT_TAB[new]
```

3d. `_mode_styles` — vierten Output ergänzen:

```python
        @app.callback(
            Output("v3-mode-research",  "style"),
            Output("v3-mode-dev",       "style"),
            Output("v3-mode-portfolio", "style"),
            Output("v3-mode-live",      "style"),
            Input("v3-mode", "data"),
        )
        def _mode_styles(mode):
            return (
                _MODE_BTN_ACTIVE if mode == "research"  else _MODE_BTN_BASE,
                _MODE_BTN_ACTIVE if mode == "dev"       else _MODE_BTN_BASE,
                _MODE_BTN_ACTIVE if mode == "portfolio" else _MODE_BTN_BASE,
                _MODE_BTN_ACTIVE if mode == "live"      else _MODE_BTN_BASE,
            )
```

3e. `_render_main` — vor dem abschließenden `return html.Div("…")`:

```python
            if mode == "live" and tab == "chart":
                # Layout ist statisch (alle Dynamik läuft über Callbacks) —
                # cachen wie die Portfolio-Tabs.
                if "live" not in layout_cache:
                    from src.view.tabs.live import live_layout
                    layout_cache["live"] = live_layout()
                return layout_cache["live"]
```

3f. Callback-Registrierung (an den bestehenden try/except-Block anhängen):

```python
        try:
            from src.view.tabs.live import register_live_callbacks
            register_live_callbacks(app)
        except ImportError:
            pass
```

- [ ] **Step 4: Dropdown-CSS** — an `src/view/assets/style.css` anhängen (Datei-Pfad zuerst mit `ls src/view/assets/` verifizieren; existiert `style.css` nicht, den tatsächlichen CSS-Dateinamen der docs-Panel-Klassen verwenden):

```css
/* ── LIVE-Tab: Symbol-Dropdown im Dark-Theme (M5) ─────────────────────────── */
.live-symbol-dropdown .Select-control,
.live-symbol-dropdown .Select-menu-outer {
  background: #1a1a1a !important;
  border-color: #2a2a2a !important;
  color: #cccccc !important;
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
}
.live-symbol-dropdown .Select-value-label,
.live-symbol-dropdown .Select-option {
  color: #cccccc !important;
  background: #1a1a1a;
}
.live-symbol-dropdown .Select-option.is-focused {
  background: #2a2a2a !important;
}
```

- [ ] **Step 5: Tests laufen lassen — müssen grün sein**

Run: `pytest tests/view/test_v3_live_tab.py tests/view/test_v3_layout.py tests/view/test_v3_tabs.py tests/view/test_v3_url_routing.py -v`
Expected: alle passed (bestehende v3-Tests dürfen nicht brechen — insb. prüfen, ob ein Test die Mode-Button-Liste oder `_mode_styles`-Arity festnagelt; falls ja, dort LIVE ergänzen)

- [ ] **Step 6: Commit**

```bash
git add src/view/webviewer_v3.py src/view/assets/style.css tests/view/test_v3_live_tab.py
git commit -m "feat(view): LIVE als vierte Trichterstufe — Mode-Button, Routing, Tab-Registrierung (M5)"
```

---

### Task 4: Verifikation & Abschluss

**Files:**
- Modify: keine (nur Verifikation); ggf. `docs/roadmap.md` via doc-agent separat

- [ ] **Step 1: Volle Suite**

Run: `pytest -q`
Expected: 988 + ~17 neue = alle passed, 0 failed

- [ ] **Step 2: Smoke-Test ohne Netz-Abhängigkeit**

Run: `python -c "from src.view.webviewer_v3 import VisualizerV3; app = VisualizerV3()._build_app(); print('OK', len(app.callback_map))"`
Expected: `OK <n>` ohne Traceback (Feed wird erst beim ersten Interval-Tick angesprochen)

- [ ] **Step 3: Memory/Meilenstein-Status aktualisieren** (M5 ✅ in `project_dashboard_milestones.md`)
