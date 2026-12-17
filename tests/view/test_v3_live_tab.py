"""
M5: LIVE-Tab — Symbol-Dropdown aus config-Assets, Timeframe-Buttons,
Candlestick-Chart mit uirevision (Zoom übersteht Polling-Ticks) und
Integration als vierte Trichterstufe in webviewer_v3.
"""
from __future__ import annotations

import polars as pl


def _collect_ids(component, found: set[str]) -> None:
    """Sammelt String- und Pattern-Matching-IDs (dicts, stringifiziert)."""
    comp_id = getattr(component, "id", None)
    if isinstance(comp_id, str):
        found.add(comp_id)
    elif isinstance(comp_id, dict):
        found.add(str(sorted(comp_id.items())))
    children = getattr(component, "children", None)
    if children is None:
        return
    if isinstance(children, (list, tuple)):
        for child in children:
            _collect_ids(child, found)
    elif hasattr(children, "id") or hasattr(children, "children"):
        _collect_ids(children, found)


def _ids(component) -> set[str]:
    found: set[str] = set()
    _collect_ids(component, found)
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
    for required in ("v3-live-symbol", "v3-live-chart", "v3-live-poll",
                     "v3-live-status", "v3-live-tf-store"):
        assert required in ids, required


def test_live_layout_has_all_timeframe_buttons():
    from src.live.feed import VALID_INTERVALS
    from src.view.tabs.live import live_layout
    ids = _ids(live_layout())
    for interval in VALID_INTERVALS:
        expected = str(sorted({"type": "v3-live-tf", "tf": interval}.items()))
        assert expected in ids, interval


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


# ── v3-Integration ────────────────────────────────────────────────────────────

def test_mode_tabs_contain_live_chart_analyse_trades():
    from src.view.webviewer_v3 import _DEFAULT_TAB, _MODE_TABS
    assert _MODE_TABS["live"] == [("CHART", "chart"), ("ANALYSE", "analyse"),
                                  ("TRADES", "trades")]
    # Kein Auto-Default mehr — LIVE landet wie alle Modi auf dem
    # SCS-Placeholder, bis der Nutzer explizit einen Tab klickt.
    assert _DEFAULT_TAB["live"] is None


def test_url_routing_accepts_live_chart():
    from src.view.webviewer_v3 import parse_url_state
    mode, tab, selected = parse_url_state(
        pathname="/live/chart", search="", strategy_names=[])
    assert (mode, tab, selected) == ("live", "chart", None)


def test_banner_has_live_mode_button():
    from src.view.webviewer_v3 import VisualizerV3
    layout = VisualizerV3()._layout()
    assert "v3-mode-live" in _ids(layout)


def test_layout_has_live_leg_store():
    from src.view.webviewer_v3 import VisualizerV3
    assert "v3-live-selected-leg" in _ids(VisualizerV3()._layout())


# ── Sidebar-Legs (M6) ─────────────────────────────────────────────────────────

_SIDEBAR_STRATEGIES = [
    {"active": True, "display_name": "Alpha", "module_name": "nope.alpha",
     "class_name": "Alpha", "assets": ["data/BTCUSDT"]},
    {"active": False, "display_name": "Beta", "module_name": "nope.beta",
     "class_name": "Beta", "assets": ["data/ETHUSDT", "data/BTCUSDT"]},
]


def test_live_sidebar_legs_only_legs_all_strategies():
    from src.view.tabs.live import live_sidebar_legs
    legs = live_sidebar_legs(active_strategies=_SIDEBAR_STRATEGIES)
    # Alle Strategien (auch inaktive), genau ein Leg pro Trade-Asset,
    # Modul nicht importierbar → Fallback erstes Asset.
    assert [l["label"] for l in legs] == ["Alpha [BTCUSDT]", "Beta [ETHUSDT]"]
    assert legs[0]["active"] is True
    assert legs[1]["active"] is False
    assert legs[1]["ticker"] == "ETHUSDT"


def test_live_sidebar_legs_uses_trade_assets_when_importable(monkeypatch):
    import sys
    import types

    class _Cls:
        TRADE_ASSETS = ["ETHUSDT"]

    module = types.ModuleType("tests_fake_sidebar_module")
    module.Cls = _Cls
    monkeypatch.setitem(sys.modules, "tests_fake_sidebar_module", module)

    from src.view.tabs.live import live_sidebar_legs
    legs = live_sidebar_legs(active_strategies=[
        {"active": True, "display_name": "Gamma",
         "module_name": "tests_fake_sidebar_module", "class_name": "Cls",
         "assets": ["data/BTCUSDT", "data/ETHUSDT"]},
    ])
    assert [l["ticker"] for l in legs] == ["ETHUSDT"]


# ── Trade-Overlay (M6) ────────────────────────────────────────────────────────

def test_trade_overlay_adds_marker_traces():
    import plotly.graph_objects as go
    from datetime import datetime
    from src.view.tabs.live import add_trade_overlay
    fig = go.Figure()
    trades = pl.DataFrame({
        "entry_t": [datetime(2026, 7, 12, 10, 0)],
        "exit_t":  [datetime(2026, 7, 12, 10, 5)],
        "entry_price": [100.0], "exit_price": [101.0],
        "direction": [1], "pnl": [5.0],
        "sl_price": [99.0], "tp_price": [102.0],
    })
    add_trade_overlay(fig=fig, trades=trades)
    assert len(fig.data) >= 2   # Entry- und Exit-Marker


def test_trade_overlay_empty_is_noop():
    import plotly.graph_objects as go
    from src.view.tabs.live import add_trade_overlay
    fig = go.Figure()
    add_trade_overlay(fig=fig, trades=pl.DataFrame())
    assert len(fig.data) == 0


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


# ── Tab-Navigation beim Leg-Klick ────────────────────────────────────────────

def _select_leg_fn(app):
    """Findet den echten _select_leg-Callback über seine Output-IDs.

    app.callback_map-Keys werden aus den Output-IDs gebaut, nicht aus den
    Input-IDs — "v3-live-leg" (das Pattern-Matching-Input) taucht dort nie
    auf. "v3-live-selected-leg" ist dagegen ein echter Output von
    _select_leg und eignet sich als eindeutiger Marker.
    """
    key = next(k for k in app.callback_map if "v3-live-selected-leg" in k)
    return app.callback_map[key]["callback"].__wrapped__


def _make_live_app():
    from dash import Dash
    from src.view.tabs.live import register_live_callbacks
    app = Dash(__name__, suppress_callback_exceptions=True)
    register_live_callbacks(app)
    return app


class _triggered_leg:
    """Setzt dash.callback_context.triggered_id auf eine Pattern-Matching-ID
    ({"type": "v3-live-leg", "name": ...}), wie es _select_leg per
    callback_context.triggered_id konsumiert."""

    def __init__(self, strategy: str, ticker: str):
        from src.view.tabs.live import LEG_SEPARATOR
        self._name = f"{strategy}{LEG_SEPARATOR}{ticker}"

    def __enter__(self):
        import json
        from dash._callback_context import context_value
        from dash._utils import AttributeDict
        comp_id = {"type": "v3-live-leg", "name": self._name}
        prop_id = json.dumps(comp_id, sort_keys=True, separators=(",", ":")) + ".n_clicks"
        self._token = context_value.set(AttributeDict(
            triggered_inputs=[{"prop_id": prop_id}]
        ))
        return self

    def __exit__(self, *exc):
        from dash._callback_context import context_value
        context_value.reset(self._token)


def test_select_leg_lands_on_home_tab_from_placeholder():
    """Beim ersten Klick aus dem Placeholder-Zustand (active_tab=None)
    sollte der Home-Tab gesetzt werden."""
    from src.view.tabs.live import _LIVE_HOME_TAB

    fn = _select_leg_fn(_make_live_app())
    with _triggered_leg("MyStrategy", "AAPL"):
        leg_data, new_tab = fn([1], None, None)
    assert new_tab == _LIVE_HOME_TAB
    assert leg_data == {"strategy": "MyStrategy", "ticker": "AAPL"}


def test_select_leg_stays_on_current_live_tab():
    """Ist bereits ein LIVE-Tab aktiv, bleibt dieser stehen (sticky)."""
    fn = _select_leg_fn(_make_live_app())
    with _triggered_leg("MyStrategy", "AAPL"):
        _leg_data, new_tab = fn([1], "trades", None)
    assert new_tab == "trades"


def test_select_leg_click_on_already_selected_leg_deselects():
    """Erneuter Klick auf das bereits ausgewählte Leg -> abwählen (None),
    Tab bleibt sticky stehen (kein Zurück-zum-Platzhalter-Navigieren)."""
    fn = _select_leg_fn(_make_live_app())
    already_selected = {"strategy": "MyStrategy", "ticker": "AAPL"}
    with _triggered_leg("MyStrategy", "AAPL"):
        leg_data, new_tab = fn([1], "trades", already_selected)
    assert leg_data is None
    assert new_tab == "trades"


def test_select_leg_has_no_output_on_not_yet_mounted_component():
    """v3-live-symbol existiert erst innerhalb von live_layout(), das selbst
    erst NACH der Leg-Auswahl gemountet wird. Ein Output-Ziel auf ein noch
    nicht existierendes Element lässt Dash den kompletten Callback beim
    allerersten Klick aus dem Placeholder-Zustand verwerfen (kein einziger
    der drei Outputs wird angewendet) — der Leg-Klick reagierte dadurch
    überhaupt nicht. _select_leg darf deshalb nur noch auf bereits beim
    App-Start existierende Stores zielen (v3-live-selected-leg,
    v3-active-tab), nicht auf v3-live-symbol."""
    app = _make_live_app()
    key = next(k for k in app.callback_map if "v3-live-selected-leg" in k)
    assert "v3-live-symbol" not in str(app.callback_map[key]["output"])


# ── Sidebar: inaktive Legs ausgeblendet, nicht ausgegraut ───────────────────

def _live_sidebar_fn(strats: dict):
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = strats
    app = v._build_app()
    return app.callback_map["v3-sidebar-content.children"]["callback"].__wrapped__


def test_live_sidebar_hides_inactive_legs(monkeypatch):
    from src.view.tabs import live as live_mod
    monkeypatch.setattr(live_mod, "_load_active_strategies_config",
                         lambda: _SIDEBAR_STRATEGIES)
    fn = _live_sidebar_fn({})
    out = str(fn("live"))
    assert "Alpha" in out
    assert "Beta" not in out
    assert "#555555" not in out
