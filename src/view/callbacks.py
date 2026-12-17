"""
callbacks.py — Dash-Callback-Registrierung für Dashboard V2.

Einstiegspunkt: register_callbacks(app, data_ref)

data_ref ist ein Dict mit:
  "strats"  — list[dict]  (alle Strategie-Einträge)
  "default" — str         (Name der ersten/default Strategie)

Alle @app.callback-Dekorationen landen hier, kein Chart-Code.
"""

from __future__ import annotations

import pandas as pd
from dash import Input, Output, State, ctx, Patch, no_update, ALL, MATCH
import plotly.graph_objects as go

from src.view.chart_builder import (
    ChartBuilder,
    build_overview_chart,
    build_focused_chart,
    _find,
)
from src.view.theme import (
    C_BG as _C_BG, C_GRAY as _C_GRAY, C_LINE as _C_LINE,
    FONT as _FONT, FS_SM as _FS_SM,
)

# ── Docs-Tab-Liste (einzelne Quelle der Wahrheit) ──────────────────────────────
_DOCS = [
    ("ASSET API",  "asset_api",  "Welche Signal-Methoden hat die Asset-API?"),
    ("STRATEGIE",  "api",        "Wie programmiere ich Strategien?"),
    ("DASHBOARD",  "dashboard",  "Wie interpretiere ich Metriken und Validierungs-Charts?"),
    ("REFERENZ",   "reference",  "Konfiguration, Parameter & Datenstrukturen"),
    ("ROADMAP",    "roadmap",    "Was ist erledigt, was ist noch offen?"),
]


def compute_axis_sync_patch(relayout_data, meta):
    """Zoom/Pan auf dem 1m-Panel zentriert die HTF-Panels des Focused-Charts.

    Gemeinsame Logik für v2 (_sync_chart_axes) und den v3 TRADES-Tab.
    meta kommt aus build_focused_chart ({"all_axes": [{key, span_ms}, …]}).
    Returns einen dash.Patch oder no_update.
    """
    if not relayout_data or not meta:
        return no_update
    all_axes = meta.get("all_axes", [])
    if len(all_axes) < 2:
        return no_update
    # Find which panel was zoomed/panned
    changed_key = new_r0 = new_r1 = None
    for ax in all_axes:
        k = ax["key"]
        if f"{k}.range[0]" in relayout_data and f"{k}.range[1]" in relayout_data:
            changed_key = k
            new_r0 = relayout_data[f"{k}.range[0]"]
            new_r1 = relayout_data[f"{k}.range[1]"]
            break
    if changed_key is None:
        return no_update
    # Nur 1m-Panel (Index 0) treibt die HTF-Panels — nicht umgekehrt
    if changed_key != all_axes[0]["key"]:
        return no_update
    try:
        r0 = pd.Timestamp(new_r0)
        r1 = pd.Timestamp(new_r1)
    except Exception:
        return no_update
    center_ns = (r0.value + r1.value) // 2
    center    = pd.Timestamp(center_ns)
    patch = Patch()
    for ax in all_axes:
        if ax["key"] == changed_key:
            continue
        half_td = pd.Timedelta(milliseconds=ax["span_ms"] // 2)
        patch["layout"][ax["key"]]["range"] = [
            str(center - half_td),
            str(center + half_td),
        ]
    return patch


def register_callbacks(app, data_ref: dict) -> None:
    """
    Registriert alle Dash-Callbacks für VisualizerV2.

    Parameters
    ----------
    app:      Dash-App-Instanz
    data_ref: {"strats": list[dict], "default": str}
    """

    strats  = data_ref["strats"]
    default = data_ref["default"]
    builder = ChartBuilder(strats)

    # ── Tab-Strip Styles (lokal definiert, werden in Callbacks benötigt) ────────
    _tab_btn_base = {
        "fontFamily": _FONT, "fontSize": _FS_SM, "cursor": "pointer",
        "border": "none", "background": "transparent", "padding": "10px 18px",
        "color": _C_GRAY, "letterSpacing": "0.06em",
    }
    _tab_btn_active = {**_tab_btn_base, "color": "#f18e00",
                       "borderBottom": "2px solid #f18e00"}

    # ── Sidebar-Item Styles ─────────────────────────────────────────────────────
    _si_base    = {"fontFamily": _FONT, "fontSize": _FS_SM, "cursor": "pointer",
                   "display": "block", "width": "100%", "textAlign": "left",
                   "border": "none", "borderRadius": "0", "padding": "7px 16px",
                   "background": "transparent", "color": _C_GRAY,
                   "letterSpacing": "0.04em"}
    _si_active  = {**_si_base, "color": "#f18e00", "background": "#0d1013"}
    _si_compare = {**_si_base, "color": "#aabbcc", "marginBottom": "4px",
                   "borderBottom": f"1px solid {_C_LINE}"}
    _si_compare_active = {**_si_compare, "color": "#f18e00", "background": "#0d1013"}
    _si_child   = {**_si_base, "paddingLeft": "28px", "fontSize": "10px"}
    _si_child_active = {**_si_child, "color": "#f18e00", "background": "#0d1013"}

    # ── Sidebar-Panel Styles ────────────────────────────────────────────────────
    _sb_open = {
        "opacity": "1",
        "width": "220px", "minWidth": "220px",
        "display": "flex", "flexDirection": "column",
        "borderRight": f"1px solid {_C_LINE}",
        "background": _C_BG,
        "transition": "opacity 0.12s ease, width 0.25s ease 0.08s, min-width 0.25s ease 0.08s",
        "overflow": "hidden", "flexShrink": "0",
    }
    _sb_closed = {
        "opacity": "0",
        "width": "0px", "minWidth": "0px",
        "display": "flex", "flexDirection": "column",
        "borderRight": "none",
        "background": _C_BG,
        "transition": "opacity 0.12s ease, width 0.25s ease 0.08s, min-width 0.25s ease 0.08s",
        "overflow": "hidden", "flexShrink": "0",
    }

    # ── _DOCS ist Modul-Level definiert (oben in dieser Datei) ────────────────

    # ── Sidebar: Item-Klick → sel-strat ────────────────────────────────────────
    @app.callback(
        Output("sel-strat", "data"),
        Output("v2-chart-idx", "data"),
        Input({"type": "sidebar-item", "name": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _on_sidebar_item(n_clicks_list):
        if not any(n for n in (n_clicks_list or []) if n):
            return no_update, no_update
        tid = ctx.triggered_id
        if tid and isinstance(tid, dict):
            return tid["name"], -1
        return no_update, no_update

    # ── Sidebar: Folder-Klick → auf/zuklappen ──────────────────────────────────
    @app.callback(
        Output({"type": "sidebar-folder-children", "name": MATCH}, "style"),
        Output({"type": "sidebar-folder", "name": MATCH}, "children"),
        Input({"type": "sidebar-folder", "name": MATCH}, "n_clicks"),
        State({"type": "sidebar-folder-children", "name": MATCH}, "style"),
        prevent_initial_call=True,
    )
    def _on_folder_click(n, current_style):
        if not n:
            return no_update, no_update
        name    = ctx.triggered_id["name"]
        is_open = current_style and current_style.get("display") != "none"
        if is_open:
            return {"display": "none"}, "▶  " + name
        return {
            "display": "block",
            "borderLeft": f"2px solid {_C_LINE}",
            "marginLeft": "16px",
        }, "▼  " + name

    # ── Sidebar: Collapse-Button ────────────────────────────────────────────────
    @app.callback(
        Output("sidebar", "style"),
        Output("btn-sidebar-collapse", "children"),
        Input("btn-sidebar-collapse", "n_clicks"),
        State("sidebar", "style"),
        prevent_initial_call=True,
    )
    def _on_sidebar_collapse(n, current_style):
        is_collapsed = current_style and current_style.get("width") == "0px"
        return (_sb_open, "◀") if is_collapsed else (_sb_closed, "▶")

    # ── Tab-Buttons: Klick → active-tab ────────────────────────────────────────
    @app.callback(
        Output("active-tab", "data"),
        Output("btn-tab-analyse", "style"),
        Output("btn-tab-trades",  "style"),
        Input("btn-tab-analyse", "n_clicks"),
        Input("btn-tab-trades",  "n_clicks"),
        prevent_initial_call=True,
    )
    def _on_tab_click(_a, _t):
        if ctx.triggered_id == "btn-tab-trades":
            return "trades", _tab_btn_base, _tab_btn_active
        return "analyse", _tab_btn_active, _tab_btn_base

    # ── Sidebar-Item Highlighting ───────────────────────────────────────────────
    @app.callback(
        Output({"type": "sidebar-item", "name": ALL}, "style"),
        Input("sel-strat", "data"),
    )
    def _update_sidebar_highlight(sel):
        results = []
        for out in ctx.outputs_list:
            name = out["id"]["name"]
            is_active = name == sel
            if name == "compare":
                results.append(_si_compare_active if is_active else _si_compare)
            elif "[" in name:
                results.append(_si_child_active if is_active else _si_child)
            else:
                results.append(_si_active if is_active else _si_base)
        return results

    # ── Main Content + Tab-Strip + Chart-Panel ─────────────────────────────────
    @app.callback(
        Output("main-content", "children"),
        Output("tab-strip", "style"),
        Output("chart-panel", "style"),
        Input("sel-strat", "data"),
        Input("active-tab", "data"),
    )
    def _render_main(sel, tab):
        _strip_show = {"display": "flex", "borderBottom": f"1px solid {_C_LINE}",
                       "marginBottom": "20px"}
        _strip_hide = {"display": "none"}
        _chart_show = {"display": "block", "padding": "0 20px 20px"}
        _chart_hide = {"display": "none"}

        if not sel or sel == "compare":
            return builder.tab_compare(), _strip_hide, _chart_hide

        show_chart = tab == "trades"
        try:
            if tab == "trades":
                content = builder.tab_trades_content(sel)
            else:
                content = builder.tab_analyse_content(sel)
        except Exception:
            import logging as _lg
            from dash import html
            _lg.getLogger(__name__).exception(
                "_render_main failed: sel=%s tab=%s", sel, tab)
            content = html.Div("Fehler — Details in logs/errors.log",
                               style={"color": "#e05c5c", "fontSize": _FS_SM})

        return content, _strip_show, (_chart_show if show_chart else _chart_hide)

    # ── Chart-Navigation ───────────────────────────────────────────────────────
    @app.callback(
        Output("v2-chart-idx", "data", allow_duplicate=True),
        Input("v2-chart-prev", "n_clicks"),
        Input("v2-chart-next", "n_clicks"),
        Input("v2-chart-all",  "n_clicks"),
        Input("v2-chart-jump", "value"),
        State("v2-chart-idx", "data"),
        State("sel-strat", "data"),
        prevent_initial_call=True,
    )
    def _update_chart_idx(prev_n, next_n, all_n, jump_val, idx, name):
        trig = ctx.triggered_id
        if trig == "v2-chart-all":
            return -1
        s   = _find(strats, name or default)
        n   = len(s["trade_contexts"]) if s else 0
        cur = idx if idx is not None else -1
        if trig == "v2-chart-prev":
            return max(-1, cur - 1)
        if trig == "v2-chart-next":
            return min(n - 1, cur + 1)
        if trig == "v2-chart-jump" and jump_val is not None:
            return min(n - 1, max(0, int(jump_val) - 1))
        return -1

    @app.callback(
        Output("v2-trade-chart", "figure"),
        Output("v2-chart-counter", "children"),
        Output("trade-chart-meta", "data"),
        Input("v2-chart-idx", "data"),
        Input("sel-strat", "data"),
    )
    def _render_trade_chart(idx, name):
        s = _find(strats, name or default)
        if s is None or s.get("final_df") is None:
            return go.Figure(), "", None
        final_df = s["final_df"]
        tlog     = s["tlog"]
        raw_t    = s["raw_t"]
        contexts = s["trade_contexts"]
        n        = len(contexts)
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
            import logging as _logging
            _logging.getLogger(__name__).exception(
                "_build_focused_chart failed: trade_idx=%d n=%d", trade_idx, n)
            try:
                return build_overview_chart(final_df, tlog, raw_t), \
                       f"TRADE {trade_idx + 1} / {n}", None
            except Exception:
                _logging.getLogger(__name__).exception("build_overview_chart also failed")
                return go.Figure(), f"TRADE {trade_idx + 1} / {n}", None

    @app.callback(
        Output("v2-trade-chart", "figure", allow_duplicate=True),
        Input("v2-trade-chart", "relayoutData"),
        State("trade-chart-meta", "data"),
        prevent_initial_call=True,
    )
    def _sync_chart_axes(relayout_data, meta):
        return compute_axis_sync_patch(relayout_data, meta)

    @app.callback(
        Output("docs-panel", "className"),
        Input("btn-docs-open",  "n_clicks"),
        Input("btn-docs-close", "n_clicks"),
        prevent_initial_call=True,
    )
    def _toggle_docs(_open, _close):
        return "docs-panel" if ctx.triggered_id == "btn-docs-open" else "docs-panel docs-panel-hidden"

    @app.callback(
        output=Output("docs-active-doc", "data"),
        inputs=[Input(f"doc-tab-{key}", "n_clicks") for _, key, _ in _DOCS],
        prevent_initial_call=True,
    )
    def _set_active_doc(*_):
        for _, key, _ in _DOCS:
            if ctx.triggered_id == f"doc-tab-{key}":
                return key
        return "asset_api"

    @app.callback(
        output=[Output("docs-iframe", "src"), Output("docs-subtitle", "children")]
               + [Output(f"doc-tab-{key}", "className") for _, key, _ in _DOCS],
        inputs=Input("docs-active-doc", "data"),
    )
    def _update_docs_view(active):
        subtitle = next(q for _, k, q in _DOCS if k == active)
        classes  = ["doc-tab doc-tab-active" if key == active else "doc-tab"
                    for _, key, _ in _DOCS]
        return [f"/docs/{active}.html", subtitle] + classes
