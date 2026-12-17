"""
webviewer_v2.py — Dashboard V2  (dünne Fassade)

Diagnose-First Design: sofort sehen, woran eine Strategie scheitert.

  VERGLEICH  — STATUS + Strategie-Tabelle + überlagerte Equity + Korrelations-Heatmap
  ANALYSE    — EDGE (OOS+MC) · PARAMETER-QUALITÄT · WFO-Splits · MARKTBEDINGUNGEN
  TRADES     — Equity · Monatliche Returns · MAE/MFE · Trade-Tabelle

Design: JetBrains Mono, 14px/11px, #4caf7d/#e05c5c/#8a8a8a, Hintergrund #0f0f0f.

Split-Struktur:
  data_prep.py     — Datenvorbereitung (collect_strats → StratView-Dicts)
  chart_builder.py — alle Chart-Methoden (ChartBuilder-Klasse + Modul-Funktionen)
  callbacks.py     — alle @app.callback-Definitionen (register_callbacks)
  webviewer_v2.py  — Layout + App-Start (diese Datei)
"""

from __future__ import annotations

import os

from dash import Dash, dcc, html, Input, Output

from flask import send_from_directory

from src.core.pipeline.channel import ResultChannel
from src.view.data_prep import collect_strats
from src.view.interfaces import VisualizerBackend
from src.view.animations import register_animations
from src.view.chart_builder import ChartBuilder
from src.view.callbacks import register_callbacks, _DOCS
from src.view.serve import load_index_string, serve
from src.view.theme import (
    C_BG as _C_BG, C_GRAY as _C_GRAY, C_LINE as _C_LINE,
    FONT as _FONT, FS as _FS, FS_SM as _FS_SM,
)


# ── Abgeleitete Styles (Design-Konstanten kommen aus theme.py) ─────────────────

_BTN_STYLE = {
    "fontFamily": _FONT, "fontSize": _FS_SM,
    "background": "#161b22", "color": "#cccccc",
    "border": f"1px solid #2a2a2a", "padding": "4px 14px",
    "cursor": "pointer", "letterSpacing": "0.05em",
}

# _DOCS is imported from callbacks.py (single source of truth)


# ── Hauptklasse ────────────────────────────────────────────────────────────────

class VisualizerV2(VisualizerBackend):
    """
    Dashboard V2 — Diagnose-First Dash-Frontend.

    Gestartet via config.yaml: dashboard: v2
    """

    def __init__(self, channel: ResultChannel) -> None:
        super().__init__(channel)
        self._assets_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "assets"
        )
        self._strats: list[dict] = []

    # ── App ────────────────────────────────────────────────────────────────────

    def show(self) -> None:
        self._strats = collect_strats(self._channel.snapshot())
        if not self._strats:
            print("!!! Keine Daten zum Visualisieren.")
            return

        names    = [s["name"] for s in self._strats]
        default  = names[0]
        app      = Dash(__name__, assets_folder=self._assets_path,
                        suppress_callback_exceptions=True)

        load_index_string(app)

        @app.server.route("/_ping")
        def _ping():
            from flask import Response
            return Response("ok", status=200, mimetype="text/plain")

        docs_root = os.path.normpath(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs"))

        @app.server.route("/docs/<path:filename>")
        def _serve_docs(filename):
            return send_from_directory(docs_root, filename)

        # ── Tab-Strip ──────────────────────────────────────────────────────────
        _tab_btn_base = {
            "fontFamily": _FONT, "fontSize": _FS_SM, "cursor": "pointer",
            "border": "none", "background": "transparent", "padding": "10px 18px",
            "color": _C_GRAY, "letterSpacing": "0.06em",
        }
        _tab_btn_active = {**_tab_btn_base, "color": "#f18e00",
                           "borderBottom": "2px solid #f18e00"}

        _tab_strip = html.Div([
            html.Button("ANALYSE", id="btn-tab-analyse", n_clicks=0,
                        style=_tab_btn_active),
            html.Button("TRADES",  id="btn-tab-trades",  n_clicks=0,
                        style=_tab_btn_base),
        ], id="tab-strip", style={
            "display": "none",
            "borderBottom": f"1px solid {_C_LINE}",
            "marginBottom": "20px",
        })

        # ── Chart-Panel (static — always in DOM, shown only for TRADES) ───────
        _chart_panel = html.Div([
            html.Div(style={"height": "1px", "background": _C_LINE,
                            "margin": "28px 0 20px"}),
            _label("CHART  ·  PRO TRADE"),
            html.Div([
                html.Button("◀", id="v2-chart-prev", n_clicks=0, style=_BTN_STYLE),
                html.Span("", id="v2-chart-counter", style={
                    "fontFamily": _FONT, "fontSize": _FS_SM,
                    "color": _C_GRAY, "minWidth": "200px", "textAlign": "center",
                    "display": "inline-block",
                }),
                html.Button("▶", id="v2-chart-next", n_clicks=0, style=_BTN_STYLE),
                dcc.Input(
                    id="v2-chart-jump", type="number", placeholder="# ...",
                    debounce=True, min=1,
                    style={
                        "fontFamily": _FONT, "fontSize": _FS_SM,
                        "background": "#1a1a1a", "color": _C_GRAY,
                        "border": f"1px solid {_C_LINE}", "borderRadius": "3px",
                        "padding": "4px 8px", "width": "72px",
                        "marginLeft": "12px",
                    },
                ),
                html.Button("OVERVIEW", id="v2-chart-all", n_clicks=0,
                            style={**_BTN_STYLE, "marginLeft": "8px",
                                   "color": _C_GRAY}),
            ], style={"display": "flex", "gap": "8px", "alignItems": "center",
                      "marginBottom": "12px"}),
            dcc.Graph(id="v2-trade-chart",
                      config={"displayModeBar": False, "scrollZoom": True}),
        ], id="chart-panel", style={"display": "none"})

        # ── Banner ─────────────────────────────────────────────────────────────
        _banner = html.Div([
            html.Span("Schnarr's Quantitative", className="banner-title", style={
                "fontFamily": _FONT, "fontSize": _FS, "color": _C_GRAY,
                "letterSpacing": "0.1em", "transition": "font-size 0.22s ease",
            }),
            html.Button("DOCS", id="btn-docs-open", className="docs-btn"),
        ], id="top-banner", style={
            "display": "flex", "justifyContent": "space-between", "alignItems": "center",
            "padding": "12px 20px", "borderBottom": f"1px solid {_C_LINE}",
        })
        _sticky_top = html.Div(
            [_banner, dcc.Store(id="scroll-listener")],
            id="sticky-top",
        )

        # ── Sidebar ────────────────────────────────────────────────────────────
        builder = ChartBuilder(self._strats)
        _sidebar = html.Div([
            builder.build_sidebar(),
        ], id="sidebar", style={
            "width": "220px", "minWidth": "220px",
            "display": "flex", "flexDirection": "column",
            "borderRight": f"1px solid {_C_LINE}",
            "background": _C_BG,
            "opacity": "1",
            "transition": "opacity 0.12s ease, width 0.25s ease 0.08s, min-width 0.25s ease 0.08s",
            "overflow": "hidden",
            "flexShrink": "0",
        })

        # Collapse-Button: floating Pill an der rechten Sidebar-Kante
        _collapse_btn = html.Button(
            "◀", id="btn-sidebar-collapse", n_clicks=0,
            style={
                "position": "absolute", "right": "-11px", "top": "50%",
                "transform": "translateY(-50%)",
                "width": "16px", "height": "30px",
                "borderRadius": "0 4px 4px 0",
                "border": f"1px solid {_C_LINE}", "borderLeft": "none",
                "background": "#1c1c1c", "color": _C_GRAY,
                "cursor": "pointer", "fontFamily": _FONT, "fontSize": "8px",
                "zIndex": "10", "flexShrink": "0",
            },
        )

        app.layout = html.Div([
            # ── Stores ─────────────────────────────────────────────────────────
            dcc.Store(id="sel-strat",        data="compare"),
            dcc.Store(id="active-tab",       data="analyse"),
            dcc.Store(id="v2-chart-idx",     data=-1),
            dcc.Store(id="trade-chart-meta", data=None),

            _sticky_top,

            # ── Body: Sidebar + Toggle + Main ──────────────────────────────────
            html.Div([
                html.Div([_sidebar, _collapse_btn],
                         style={"position": "relative", "flexShrink": "0", "display": "flex"}),
                html.Div([
                    _tab_strip,
                    html.Div(id="main-content",
                             style={"padding": "0 20px 20px"}),
                    _chart_panel,
                ], id="main-area", style={"flex": "1", "overflow": "auto",
                                          "padding": "20px 0 0"}),
            ], style={"display": "flex", "height": "calc(100vh - 43px)"}),

            # ── Docs-Panel ──────────────────────────────────────────────────────
            html.Div([
                html.Div([
                    html.Div(
                        [html.Button(
                            lbl, id=f"doc-tab-{key}", n_clicks=0,
                            className="doc-tab doc-tab-active" if key == "asset_api" else "doc-tab",
                        ) for lbl, key, _ in _DOCS],
                        className="docs-nav",
                    ),
                    html.Button("✕ CLOSE", id="btn-docs-close", className="docs-close-btn"),
                ], className="docs-panel-header"),
                html.Div(_DOCS[0][2], id="docs-subtitle", className="docs-subtitle"),
                html.Iframe(id="docs-iframe", src="/docs/asset_api.html", className="docs-iframe"),
                dcc.Store(id="docs-active-doc", data="asset_api"),
            ], id="docs-panel", className="docs-panel docs-panel-hidden"),

            dcc.Interval(id="surface3d-init", interval=800, max_intervals=1),

        ], style={"backgroundColor": _C_BG, "minHeight": "100vh",
                  "fontFamily": _FONT, "overflow": "hidden"})

        register_animations(app)

        app.clientside_callback(
            """
            function(_) {
                if (!window._bannerScrollInit) {
                    window._bannerScrollInit = true;
                    var main = document.getElementById('main-area');
                    if (main) {
                        main.addEventListener('scroll', function() {
                            var el = document.getElementById('top-banner');
                            if (!el) return;
                            if (main.scrollTop > 40) {
                                el.classList.add('banner-shrunk');
                            } else {
                                el.classList.remove('banner-shrunk');
                            }
                        }, {passive: true});
                    }
                }
                return window.dash_clientside.no_update;
            }
            """,
            Output("scroll-listener", "data"),
            Input("v2-chart-idx", "data"),
        )

        register_callbacks(app, {"strats": self._strats, "default": default})

        serve(app, label="Dashboard V2", debug=True)


# ── Hilfsfunktionen (Layout-Helfer, werden in show() gebraucht) ────────────────

def _label(text: str) -> html.Div:
    return html.Div(text, style={
        "fontSize": _FS_SM, "color": _C_GRAY,
        "letterSpacing": "0.08em", "marginBottom": "8px",
    })
