"""
tabs/trades.py — TRADES-Tab (v3): KPIs, Trade-Tabelle, Equity + das
Trade-Chart-Panel (Candles, Entries, Level-Drawings, Prev/Next-Navigation).

Layout: trades_layout() hängt das Chart-Panel unter tab_trades_content().
Callbacks: register_trades_callbacks(app, strats) — strats ist das v3-Dict
(name → StratView), das _reload_latest_run() IN PLACE mutiert; die Callbacks
halten es als Closure. Im Artifact-Modus lädt ensure_chart_data() die
persistierten Candles lazy beim ersten Chart-Render nach.
"""
from __future__ import annotations

from dash import Input, Output, State, callback_context, dcc, html, no_update
import plotly.graph_objects as go

from src.view.theme import (
    C_GRAY as _C_GRAY, C_LINE as _C_LINE,
    FONT as _FONT, FS_SM as _FS_SM,
    branding_placeholder, empty_figure,
)

_BTN_STYLE = {
    "fontFamily": _FONT, "fontSize": _FS_SM,
    "background": "#161b22", "color": "#cccccc",
    "border": "1px solid #2a2a2a", "padding": "4px 14px",
    "cursor": "pointer", "letterSpacing": "0.05em",
}

_HINT_STYLE = {
    "color": _C_GRAY, "fontFamily": _FONT, "fontSize": _FS_SM,
    "padding": "24px 0",
}


def trades_layout(strats: dict, *, strategy_name: str | None = None) -> html.Div:
    if not strats:
        return branding_placeholder(message="Kein Run geladen — RUN starten")
    if strategy_name is None or strategy_name not in strats:
        return branding_placeholder(message="Strategie in der Sidebar wählen")
    try:
        from src.view.chart_builder import ChartBuilder
        # ChartBuilder erwartet die StratView-Liste, v3 hält ein Dict by name
        builder = ChartBuilder(list(strats.values()))
        return html.Div([
            builder.tab_trades_content(strategy_name),
            _chart_panel(strats[strategy_name]),
        ])
    except Exception as e:
        return html.Div(
            f"Keine Backtest-Daten verfügbar. ({e})",
            style={"color": "#666", "fontFamily": "'JetBrains Mono', monospace", "padding": "40px"},
        )


def _has_chart_data(view: dict) -> bool:
    return view.get("final_df") is not None or view.get("candles_path") is not None


def _chart_panel(view: dict) -> html.Div:
    if not _has_chart_data(view):
        return html.Div(
            "Keine Chart-Daten für diesen Run persistiert — "
            "Backtest erneut ausführen (RUN), um Candles zu speichern.",
            style=_HINT_STYLE,
        )
    return html.Div([
        html.Div(style={"height": "1px", "background": _C_LINE,
                        "margin": "28px 0 20px"}),
        html.Div("CHART  ·  PRO TRADE", style={
            "fontSize": _FS_SM, "color": _C_GRAY,
            "letterSpacing": "0.08em", "marginBottom": "8px",
        }),
        html.Div([
            html.Button("◀", id="v3-chart-prev", n_clicks=0, style=_BTN_STYLE),
            html.Span("", id="v3-chart-counter", style={
                "fontFamily": _FONT, "fontSize": _FS_SM,
                "color": _C_GRAY, "minWidth": "200px", "textAlign": "center",
                "display": "inline-block",
            }),
            html.Button("▶", id="v3-chart-next", n_clicks=0, style=_BTN_STYLE),
            dcc.Input(
                id="v3-chart-jump", type="number", placeholder="# ...",
                debounce=True, min=1,
                style={
                    "fontFamily": _FONT, "fontSize": _FS_SM,
                    "background": "#1a1a1a", "color": _C_GRAY,
                    "border": f"1px solid {_C_LINE}", "borderRadius": "3px",
                    "padding": "4px 8px", "width": "72px",
                    "marginLeft": "12px",
                },
            ),
            html.Button("OVERVIEW", id="v3-chart-all", n_clicks=0,
                        style={**_BTN_STYLE, "marginLeft": "8px",
                               "color": _C_GRAY}),
        ], style={"display": "flex", "gap": "8px", "alignItems": "center",
                  "marginBottom": "12px"}),
        dcc.Graph(id="v3-trade-chart",
                  config={"displayModeBar": False, "scrollZoom": True}),
        dcc.Store(id="v3-chart-idx", data=-1),
        dcc.Store(id="v3-trade-chart-meta", data=None),
    ])


def register_trades_callbacks(app, strats: dict) -> None:
    """Registriert Navigation, Render und HTF-Achsen-Sync des Chart-Panels."""

    def _resolve(selected):
        if selected in strats:
            return strats[selected]
        return next(iter(strats.values()), None)

    @app.callback(
        Output("v3-chart-idx", "data", allow_duplicate=True),
        Input("v3-chart-prev", "n_clicks"),
        Input("v3-chart-next", "n_clicks"),
        Input("v3-chart-all",  "n_clicks"),
        Input("v3-chart-jump", "value"),
        State("v3-chart-idx", "data"),
        State("v3-selected-strategy", "data"),
        prevent_initial_call=True,
    )
    def _update_chart_idx(_prev, _next, _all, jump_val, idx, selected):
        trig = callback_context.triggered_id
        if trig == "v3-chart-all":
            return -1
        s    = _resolve(selected)
        tlog = s.get("tlog") if s else None
        n    = tlog.height if tlog is not None else 0
        cur  = idx if idx is not None else -1
        if trig == "v3-chart-prev":
            return max(-1, cur - 1)
        if trig == "v3-chart-next":
            return min(n - 1, cur + 1)
        if trig == "v3-chart-jump" and jump_val is not None:
            return min(n - 1, max(0, int(jump_val) - 1))
        return -1

    @app.callback(
        Output("v3-trade-chart", "figure"),
        Output("v3-chart-counter", "children"),
        Output("v3-trade-chart-meta", "data"),
        Input("v3-chart-idx", "data"),
        Input("v3-selected-strategy", "data"),
    )
    def _render_trade_chart(idx, selected):
        from src.core.log import get_logger
        from src.view.chart_builder import build_focused_chart, build_overview_chart
        from src.view.result_store import ensure_chart_data

        if selected is None or selected not in strats:
            return empty_figure(), "", None
        s = _resolve(selected)
        if s is None or not ensure_chart_data(view=s):
            return go.Figure(), "", None

        final_df = s["final_df"]
        tlog     = s["tlog"]
        raw_t    = s["raw_t"]
        contexts = s["trade_contexts"]
        n        = tlog.height if tlog is not None else 0
        if idx is None or idx < 0 or tlog is None or tlog.is_empty():
            fig = build_overview_chart(final_df, tlog, raw_t)
            return fig, f"OVERVIEW  ·  {n} Trades", None
        trade_idx = int(min(max(int(idx), 0), max(n - 1, 0)))
        try:
            direction = int(tlog["direction"][trade_idx])
            dir_label = "LONG" if direction == 1 else "SHORT"
            fig, meta = build_focused_chart(final_df, tlog, raw_t, contexts, trade_idx, n)
            return fig, f"TRADE {trade_idx + 1} / {n}  ·  {dir_label}", meta
        except Exception:
            get_logger("view.tabs.trades").exception(
                "build_focused_chart failed: trade_idx=%d n=%d", trade_idx, n)
            try:
                return build_overview_chart(final_df, tlog, raw_t), \
                       f"TRADE {trade_idx + 1} / {n}", None
            except Exception:
                get_logger("view.tabs.trades").exception("build_overview_chart also failed")
                return go.Figure(), f"TRADE {trade_idx + 1} / {n}", None

    @app.callback(
        Output("v3-trade-chart", "figure", allow_duplicate=True),
        Input("v3-trade-chart", "relayoutData"),
        State("v3-trade-chart-meta", "data"),
        prevent_initial_call=True,
    )
    def _sync_chart_axes(relayout_data, meta):
        from src.view.callbacks import compute_axis_sync_patch
        return compute_axis_sync_patch(relayout_data, meta)
