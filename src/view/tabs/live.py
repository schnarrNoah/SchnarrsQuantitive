"""
tabs/live.py — LIVE-Tab (M5): Live-Candlestick-Chart mit Binance-Spot-Daten.

Symbol-Dropdown (aus den assets: der active_strategies abgeleitet),
Timeframe-Buttons (1m/5m/15m/1h/4h), Polling per dcc.Interval (1,5 s).
Das Interval existiert nur innerhalb dieses Layouts — verlässt der User den
LIVE-Mode, verschwindet die Komponente aus dem DOM und das Polling stoppt.
Keine Signale, keine Paper-Trades (M6), keine Auswertung (M7).
"""
from __future__ import annotations

import importlib
from datetime import datetime, timezone
from pathlib import Path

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


LEG_SEPARATOR = "||"   # Pattern-ID-Encoding: "Strategie||TICKER"

# Tab-IDs des LIVE-Modus + Home-Tab — dupliziert aus webviewer_v3.py's
# _MODE_TABS["live"]/_HOME_TAB["live"], da live.py nicht aus webviewer_v3.py
# importieren darf (umgekehrte Importrichtung existiert bereits).
_LIVE_TAB_IDS = {"chart", "analyse", "trades"}
_LIVE_HOME_TAB = "chart"


def _load_active_strategies_config() -> list[dict]:
    try:
        from src.config.config import ACTIVE_STRATEGIES
        return ACTIVE_STRATEGIES
    except Exception:
        _log.warning("Config nicht ladbar.", exc_info=True)
        return []


def live_sidebar_legs(*, active_strategies: "list[dict] | None" = None) -> list[dict]:
    """Sidebar-Einträge des LIVE-Modes: ALLE Strategien der config, aber nur
    ihre Legs (Trade-Assets) — keine Portfolio-Aggregate. Trade-Assets kommen
    aus TRADE_ASSETS der Klasse (falls importierbar), sonst erstes Asset."""
    if active_strategies is None:
        active_strategies = _load_active_strategies_config()

    legs: list[dict] = []
    for conf in active_strategies:
        name = conf.get("display_name", conf.get("class_name", "?"))
        all_tickers = [Path(p).name.upper() for p in (conf.get("assets") or [])]
        if not all_tickers:
            continue
        tickers: "list[str] | None" = None
        try:
            module = importlib.import_module(conf["module_name"])
            cls = getattr(module, conf["class_name"])
            declared = [t for t in getattr(cls, "TRADE_ASSETS", [])
                        if t in all_tickers]
            tickers = declared or None
        except Exception:
            tickers = None
        for ticker in (tickers or all_tickers[:1]):
            legs.append({
                "label": f"{name} [{ticker}]",
                "strategy": name,
                "ticker": ticker,
                "active": bool(conf.get("active", False)),
            })
    return legs


def add_trade_overlay(*, fig: go.Figure, trades: pl.DataFrame) -> None:
    """Zeichnet Live-Trades in den Candlestick-Chart: Entry-Marker (▲ long /
    ▼ short), Exit-Marker (✕, grün/rot nach PnL) und SL/TP-Segmente."""
    if trades is None or trades.is_empty():
        return
    entry_symbols = ["triangle-up" if d == 1 else "triangle-down"
                     for d in trades["direction"].to_list()]
    fig.add_trace(go.Scatter(
        x=trades["entry_t"].to_list(), y=trades["entry_price"].to_list(),
        mode="markers", name="Entry", showlegend=False,
        marker=dict(symbol=entry_symbols, size=11, color=_C_GREEN,
                    line=dict(color="#0f0f0f", width=1)),
        hovertemplate="Entry %{y:.2f}<extra></extra>",
    ))
    exit_colors = [_C_GREEN if p > 0 else _C_RED
                   for p in trades["pnl"].to_list()]
    fig.add_trace(go.Scatter(
        x=trades["exit_t"].to_list(), y=trades["exit_price"].to_list(),
        mode="markers", name="Exit", showlegend=False,
        marker=dict(symbol="x", size=9, color=exit_colors),
        hovertemplate="Exit %{y:.2f}<extra></extra>",
    ))
    for column, color in (("sl_price", _C_RED), ("tp_price", _C_GREEN)):
        if column not in trades.columns:
            continue
        xs: list = []
        ys: list = []
        for row in trades.iter_rows(named=True):
            xs += [row["entry_t"], row["exit_t"], None]
            ys += [row[column], row[column], None]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines", showlegend=False,
            line=dict(color=color, width=0.8, dash="dot"),
            hoverinfo="skip",
        ))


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


def live_symbols(*, active_strategies: "list[dict] | None" = None) -> list[str]:
    """Dropdown-Symbole aus den assets: der active_strategies —
    'data/BTCUSDT' → 'BTCUSDT'. Fallback BTCUSDT."""
    if active_strategies is None:
        active_strategies = _load_active_strategies_config()
    symbols = sorted({
        asset.rstrip("/").split("/")[-1].upper()
        for strategy in active_strategies
        for asset in (strategy.get("assets") or [])
        if asset
    })
    return symbols or [_DEFAULT_SYMBOL]


def live_layout(*, initial_symbol: "str | None" = None) -> html.Div:
    """initial_symbol: das Ticker des gerade ausgewählten Legs — _render_main
    (webviewer_v3.py) cached diesen Layout pro Ticker (wie die PORTFOLIO-
    Tabs pro Strategie), sonst würde ein Leg-Wechsel bei bereits aktivem
    CHART-Tab (v3-active-tab wird von _select_leg immer explizit gesetzt,
    auch wenn der Tab unverändert bleibt) einen alten, gecachten Layout mit
    dem FALSCHEN Default-Symbol zurückliefern und das Ergebnis von
    _select_leg's v3-live-symbol-Output überschreiben."""
    symbols = live_symbols()
    if initial_symbol and initial_symbol in symbols:
        default_symbol = initial_symbol
    else:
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
        Input("v3-live-poll",         "n_intervals"),
        Input("v3-live-symbol",       "value"),
        Input("v3-live-tf-store",     "data"),
        Input("v3-live-selected-leg", "data"),
    )
    def _render_live_chart(_tick, symbol, interval, selected_leg):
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
        # Live-Trades des gewählten Legs einzeichnen — nur wenn das Chart
        # gerade dessen Asset zeigt, sonst wären die Marker irreführend.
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
    def _switch_timeframe(n_clicks_list):
        trig = callback_context.triggered_id
        if not is_real_click(n_clicks_list, trig) \
                or trig.get("tf") not in VALID_INTERVALS:
            return no_update, [no_update] * len(VALID_INTERVALS)
        active = trig["tf"]
        styles = [
            _TF_BTN_ACTIVE if out["id"]["tf"] == active else _TF_BTN_BASE
            for out in callback_context.outputs_list[1]
        ]
        return active, styles

    # ── Sidebar-Leg-Klick → Leg-Store + Tab-Navigation ───────────────────────
    # Erster Klick aus dem Placeholder-Zustand → Home-Tab (CHART). Ist
    # bereits ein LIVE-Tab aktiv, bleibt er stehen (sticky).
    #
    # Kein direkter Output auf v3-live-symbol.value hier (mehr): dieses
    # Element existiert erst INNERHALB von live_layout(), das selbst erst
    # nach der Leg-Auswahl gemountet wird. Ein Output auf ein noch nicht
    # existierendes Element lässt Dash den GESAMTEN Callback (alle drei
    # Outputs) beim allerersten Klick aus dem Placeholder-Zustand
    # verwerfen — der Leg-Klick reagierte dadurch überhaupt nicht.
    # _render_main baut live_layout(initial_symbol=ticker) stattdessen
    # direkt mit dem richtigen Symbol (siehe live_layout()-Doku).
    @app.callback(
        Output("v3-live-selected-leg", "data"),
        Output("v3-active-tab", "data", allow_duplicate=True),
        Input({"type": "v3-live-leg", "name": ALL}, "n_clicks"),
        State("v3-active-tab", "data"),
        State("v3-live-selected-leg", "data"),
        prevent_initial_call=True,
    )
    def _select_leg(n_clicks_list, active_tab, selected_leg):
        selected_key = (f"{selected_leg['strategy']}{LEG_SEPARATOR}{selected_leg['ticker']}"
                        if selected_leg else None)
        resolved = resolve_sidebar_click(
            n_clicks_list=n_clicks_list,
            triggered_id=callback_context.triggered_id,
            active_tab=active_tab, mode_tab_ids=_LIVE_TAB_IDS,
            home_tab=_LIVE_HOME_TAB,
            is_selected=lambda t: t.get("name") == selected_key)
        if resolved is None:
            return no_update, no_update
        trig, new_tab = resolved
        if trig is None:
            # Bereits ausgewähltes Leg erneut geklickt → abwählen, zurück
            # auf den SCS-Platzhalter (Tab bleibt sticky stehen).
            return None, new_tab
        if LEG_SEPARATOR not in str(trig.get("name", "")):
            return no_update, no_update
        strategy, ticker = str(trig["name"]).split(LEG_SEPARATOR, 1)
        return {"strategy": strategy, "ticker": ticker}, new_tab
