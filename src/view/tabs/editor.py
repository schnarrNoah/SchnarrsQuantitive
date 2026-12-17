from __future__ import annotations

from dash import html, dcc, Input, Output, State, callback_context, no_update
import dash_ace

from src.view.api.strategy_api import (
    read_strategy_file,
    write_strategy_file,
)
from src.view.api.backtest_api import trigger_backtest, backtest_status
from src.view.theme import (
    C_GREEN as _C_GREEN, C_LINE as _C_LINE, C_MUTED as _C_MUTED,
    C_SURFACE as _C_SURFACE, C_TEXT as _C_TEXT, FONT as _FONT,
)


def editor_layout(*, initial_file: "str | None" = None) -> html.Div:
    """initial_file: wird direkt beim Bauen gelesen und als Ace-Editor-Value
    eingebettet — _render_main (webviewer_v3.py) baut diesen Layout bei
    jedem Datei-Klick neu auf (v3-active-tab wird von _open_dev_file immer
    explizit gesetzt, auch wenn der Tab unverändert bleibt). Ohne das würde
    der neu gebaute Editor immer den Platzhaltertext zeigen und das
    Ergebnis des separaten load_file-Callbacks (Input v3-editor-file)
    überschreiben — die Strategie würde nie sichtbar geladen."""
    initial_value = "# Wähle eine Strategie aus der Liste"
    initial_status = ""
    if initial_file:
        try:
            initial_value = read_strategy_file(initial_file)
            initial_status = f"Geladen: {initial_file}"
        except Exception as error:
            initial_status = f"Fehler: {error}"
    return html.Div(
        style={"display": "flex", "gap": "16px", "height": "calc(100vh - 100px)"},
        children=[
            # Editor area (file list lives in v3 outer sidebar)
            html.Div(
                id="v3-editor-area",
                # position:relative -- Anker fuer den Draft-Banner-Overlay
                # (draft_persistence.js), der ueber dem oberen Rand des
                # Editors schwebt statt Hoehe im Flex-Layout zu verbrauchen.
                style={"flex": "1", "display": "flex", "flexDirection": "column", "gap": "8px", "minWidth": "0", "position": "relative"},
                children=[
                    dash_ace.DashAceEditor(
                        id="v3-ace-editor",
                        value=initial_value,
                        theme="monokai",
                        mode="python",
                        tabSize=4,
                        style={"flex": "1", "minHeight": "0", "height": "100%"},
                        enableSnippets=True,
                        enableBasicAutocompletion=True,
                        enableLiveAutocompletion=True,
                        placeholder="Strategy Code",
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "8px", "alignItems": "center", "flexShrink": "0"},
                        children=[
                            html.Button(
                                "💾 Speichern",
                                id="v3-save-btn",
                                n_clicks=0,
                                style={"backgroundColor": _C_SURFACE, "color": _C_GREEN, "border": f"1px solid {_C_LINE}", "padding": "6px 16px", "fontFamily": _FONT, "cursor": "pointer"},
                            ),
                            html.Button(
                                "▶ Backtest",
                                id="v3-run-btn",
                                n_clicks=0,
                                style={"backgroundColor": _C_SURFACE, "color": _C_TEXT, "border": f"1px solid {_C_LINE}", "padding": "6px 16px", "fontFamily": _FONT, "cursor": "pointer"},
                            ),
                            html.Span(initial_status, id="v3-editor-status", style={"color": _C_MUTED, "fontSize": "12px"}),
                        ],
                    ),
                    dcc.Textarea(
                        id="v3-backtest-log",
                        value="",
                        readOnly=True,
                        style={
                            "height": "100px",
                            "flexShrink": "0",
                            "backgroundColor": _C_SURFACE,
                            "color": _C_MUTED,
                            "fontFamily": _FONT,
                            "fontSize": "11px",
                            "border": f"1px solid {_C_LINE}",
                            "padding": "8px",
                            "resize": "none",
                        },
                    ),
                    dcc.Interval(id="v3-backtest-poll", interval=1000, n_intervals=0, disabled=True),
                ],
            ),
        ],
    )


def register_editor_callbacks(app) -> None:
    # File selection is driven by v3-editor-file store (written by v3 sidebar callback)
    @app.callback(
        Output("v3-ace-editor", "value"),
        Output("v3-editor-status", "children"),
        Input("v3-editor-file", "data"),
        prevent_initial_call=True,
    )
    def load_file(name):
        if not name:
            return no_update, no_update
        try:
            content = read_strategy_file(name)
            return content, f"Geladen: {name}"
        except Exception as e:
            return no_update, f"Fehler: {e}"

    @app.callback(
        Output("v3-editor-status", "children", allow_duplicate=True),
        Input("v3-save-btn", "n_clicks"),
        State("v3-editor-file", "data"),
        State("v3-ace-editor", "value"),
        prevent_initial_call=True,
    )
    def save_file(n_clicks, filename, content):
        if not filename:
            return "Keine Datei ausgewählt"
        err = write_strategy_file(filename, content or "")
        if err:
            return f"Syntax-Fehler: {err}"
        return f"✓ Gespeichert: {filename}"

    @app.callback(
        Output("v3-backtest-poll", "disabled"),
        Output("v3-editor-status", "children", allow_duplicate=True),
        Input("v3-run-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def start_backtest(n_clicks):
        result = trigger_backtest()
        if "error" in result:
            return True, f"Fehler: {result['error']}"
        return False, f"▶ Backtest gestartet (PID {result['pid']})"

    @app.callback(
        Output("v3-backtest-log", "value"),
        Output("v3-backtest-poll", "disabled", allow_duplicate=True),
        Input("v3-backtest-poll", "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_backtest(n):
        status = backtest_status()
        log = status.get("log", "")
        still_running = status.get("running", False)
        return log, not still_running  # disable interval when done