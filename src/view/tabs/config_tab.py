from __future__ import annotations

from dash import html, dcc, Input, Output, State, no_update
import yaml

from src.view.api.config_api import read_config, write_config
from src.view.theme import (
    C_GREEN as _C_GREEN, C_LINE as _C_LINE, C_MUTED as _C_MUTED, C_RED as _C_RED,
    C_SURFACE as _C_SURFACE, C_TEXT as _C_TEXT, FONT as _FONT, FS_SM as _FS_SM,
)

_LABEL_STYLE = {"color": _C_MUTED, "fontSize": "11px", "letterSpacing": "0.5px", "marginBottom": "4px"}
_INPUT_STYLE = {"backgroundColor": _C_SURFACE, "color": _C_TEXT, "border": f"1px solid {_C_LINE}", "padding": "6px 10px", "fontFamily": _FONT, "fontSize": "12px", "width": "100%", "boxSizing": "border-box"}
_SECTION_STYLE = {"marginBottom": "24px"}
_RUN_STATUS_STYLE_DEFAULT = {"color": _C_MUTED, "fontSize": _FS_SM, "marginTop": "8px"}
_RUN_STATUS_STYLE_ERROR = {**_RUN_STATUS_STYLE_DEFAULT, "color": _C_RED}


def _field(label: str, component) -> html.Div:
    return html.Div(style=_SECTION_STYLE, children=[html.Div(label, style=_LABEL_STYLE), component])


def config_layout() -> html.Div:
    try:
        return _config_layout_inner()
    except Exception as e:
        return html.Div(
            f"config.yaml nicht gefunden oder ungültig. ({e})",
            style={"color": "#666", "fontFamily": "'JetBrains Mono', monospace", "padding": "40px"},
        )


def _config_layout_inner() -> html.Div:
    cfg = read_config()
    bt = cfg.get("backtest", {})
    strategies = cfg.get("active_strategies", [])

    strat_options = [
        {"label": s.get("display_name", s.get("class_name", "?")), "value": i}
        for i, s in enumerate(strategies)
    ]
    strat_values = [i for i, s in enumerate(strategies) if s.get("active", True)]

    yaml_preview = yaml.dump(cfg, default_flow_style=False, allow_unicode=True)

    return html.Div(
        style={"display": "flex", "gap": "24px", "height": "calc(100vh - 100px)"},
        children=[
            # Left: form
            html.Div(
                style={"width": "320px", "flexShrink": "0", "overflowY": "auto", "paddingRight": "16px", "borderRight": f"1px solid {_C_LINE}"},
                children=[
                    html.Div("BACKTEST", style={"color": _C_MUTED, "fontSize": "10px", "letterSpacing": "1px", "marginBottom": "16px"}),
                    _field("START DATE", dcc.Input(id="v3-cfg-start", value=bt.get("start_date", ""), style=_INPUT_STYLE, placeholder="2023-01-01")),
                    _field("END DATE", dcc.Input(id="v3-cfg-end", value=bt.get("end_date", ""), style=_INPUT_STYLE, placeholder="2024-12-31")),
                    _field("BALANCE (USD)", dcc.Input(id="v3-cfg-balance", value=bt.get("balance", 10000), type="number", style=_INPUT_STYLE)),
                    _field("RISK % (z.B. 0.01)", dcc.Input(id="v3-cfg-risk", value=bt.get("risk_percent", 0.01), type="number", step=0.001, style=_INPUT_STYLE)),
                    _field("ENTRY FEE", dcc.Input(id="v3-cfg-fee-entry", value=bt.get("entry_fee_rate", 0.0005), type="number", step=0.0001, style=_INPUT_STYLE)),
                    _field("EXIT FEE", dcc.Input(id="v3-cfg-fee-exit", value=bt.get("exit_fee_rate", 0.0005), type="number", step=0.0001, style=_INPUT_STYLE)),
                    html.Div("ACTIVE STRATEGIES", style={"color": _C_MUTED, "fontSize": "10px", "letterSpacing": "1px", "marginBottom": "8px", "marginTop": "8px"}),
                    dcc.Checklist(
                        id="v3-cfg-strats",
                        options=strat_options,
                        value=strat_values,
                        style={"color": _C_TEXT, "fontSize": "12px"},
                        inputStyle={"marginRight": "8px", "accentColor": _C_GREEN},
                        labelStyle={"display": "block", "marginBottom": "6px"},
                    ),
                    html.Div(style={"marginTop": "20px"}),
                    html.Button(
                        "💾 SPEICHERN & RUN",
                        id="v3-cfg-save-btn",
                        n_clicks=0,
                        title="Config speichern und den Backtest mit den aktiven "
                              "Strategien starten",
                        style={"backgroundColor": _C_SURFACE, "color": _C_GREEN, "border": f"1px solid {_C_LINE}", "padding": "8px 20px", "fontFamily": _FONT, "cursor": "pointer", "width": "100%"},
                    ),
                    html.Div(id="v3-cfg-status", style={"color": _C_MUTED, "fontSize": "12px", "marginTop": "8px"}),
                    # RUN-Feedback (PID/Fortschritt/Fertig) — der Poll-
                    # Callback lebt weiterhin in webviewer_v3.py (braucht
                    # Zugriff auf self._reload_latest_run/layout_cache),
                    # nur die Anzeige zieht hierher, näher am Auslöser.
                    html.Div(id="v3-run-status", style=_RUN_STATUS_STYLE_DEFAULT),
                ],
            ),
            # Right: YAML preview
            html.Div(
                style={"flex": "1", "display": "flex", "flexDirection": "column", "gap": "8px", "minWidth": "0"},
                children=[
                    html.Div(
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center"},
                        children=[
                            html.Div("YAML PREVIEW", style={"color": _C_MUTED, "fontSize": "10px", "letterSpacing": "1px"}),
                            html.Button(
                                "✎ Raw bearbeiten",
                                id="v3-cfg-raw-toggle",
                                n_clicks=0,
                                style={"backgroundColor": "transparent", "border": "none", "color": _C_MUTED, "cursor": "pointer", "fontSize": "11px", "fontFamily": _FONT},
                            ),
                        ],
                    ),
                    dcc.Store(id="v3-cfg-raw-mode", data=False),
                    dcc.Textarea(
                        id="v3-cfg-yaml",
                        value=yaml_preview,
                        readOnly=True,
                        style={"flex": "1", "backgroundColor": _C_SURFACE, "color": _C_TEXT, "border": f"1px solid {_C_LINE}", "fontFamily": _FONT, "fontSize": "12px", "padding": "12px", "resize": "none"},
                    ),
                ],
            ),
        ],
    )


def register_config_callbacks(app) -> None:

    # SPEICHERN & RUN in einem Klick: niemand ändert die Config, ohne danach
    # den Backtest laufen zu lassen — der frühere separate RUN-Button in der
    # Modus-Leiste war ohne diesen Kontext (was führt er eigentlich aus?)
    # nicht verständlich. trigger_backtest/backtest_status werden direkt
    # importiert und aufgerufen (kein HTTP-Self-Call — der würde den
    # hardcodierten Dash-Port treffen, was bricht sobald die App auf einem
    # anderen Port läuft). Die Poll-Seite (v3-run-poll) bleibt in
    # webviewer_v3.py, siehe dortiger Kommentar.
    @app.callback(
        Output("v3-cfg-yaml", "value"),
        Output("v3-cfg-status", "children"),
        Output("v3-run-status", "children"),
        Output("v3-run-poll", "disabled"),
        Output("v3-run-active", "data"),
        Input("v3-cfg-save-btn", "n_clicks"),
        State("v3-cfg-start", "value"),
        State("v3-cfg-end", "value"),
        State("v3-cfg-balance", "value"),
        State("v3-cfg-risk", "value"),
        State("v3-cfg-fee-entry", "value"),
        State("v3-cfg-fee-exit", "value"),
        State("v3-cfg-strats", "value"),
        prevent_initial_call=True,
    )
    def save_config_and_run(n, start, end, balance, risk, fee_in, fee_out, active_indices):
        cfg = read_config()
        bt = cfg.setdefault("backtest", {})
        if start: bt["start_date"] = start
        if end:   bt["end_date"] = end
        if balance is not None: bt["balance"] = float(balance)
        if risk is not None:    bt["risk_percent"] = float(risk)
        if fee_in is not None:  bt["entry_fee_rate"] = float(fee_in)
        if fee_out is not None: bt["exit_fee_rate"] = float(fee_out)

        for i, strat in enumerate(cfg.get("active_strategies", [])):
            strat["active"] = i in (active_indices or [])

        err = write_config(cfg)
        if err:
            return no_update, f"Fehler: {err}", no_update, no_update, no_update
        preview = yaml.dump(cfg, default_flow_style=False, allow_unicode=True)

        from src.view.api.backtest_api import trigger_backtest
        result = trigger_backtest()
        if "error" in result:
            # Nur den Status-Text aktualisieren — nie den Poll-Zustand
            # anfassen. Ein zweiter Klick während eines laufenden Runs würde
            # sonst das Interval deaktivieren und v3-run-active für den
            # URSPRÜNGLICHEN Lauf zurücksetzen, sodass _run_poll dessen
            # Ende nie beobachtet.
            return (preview, "✓ Gespeichert",
                    f"Läuft bereits (PID {result.get('pid')})", no_update, no_update)
        return (preview, "✓ Gespeichert",
                f"Läuft … (PID {result['pid']})", False, True)

    @app.callback(
        Output("v3-cfg-yaml", "readOnly"),
        Output("v3-cfg-raw-mode", "data"),
        Input("v3-cfg-raw-toggle", "n_clicks"),
        State("v3-cfg-raw-mode", "data"),
        prevent_initial_call=True,
    )
    def toggle_raw(n, is_raw):
        new_mode = not is_raw
        return not new_mode, new_mode  # readOnly = not raw_mode