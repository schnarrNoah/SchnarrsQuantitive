"""Research tab — Scanner + Registry.

Der Hypothese-Kanban lebt seit dem vereinheitlichten Lifecycle-Modell in
src/view/tabs/lifecycle.py (siehe dortiges Modul-Docstring) — hier bleiben
nur noch Scanner (Blöcke → Kandidaten scannen) und Registry (PASS-Signale
einsehen). Das Anlegen einer neuen Hypothese ("+ NEUE HYPOTHESE") lebt
dagegen hier in der Sidebar (hypothesis_sidebar_header()), nicht mehr im
LIFECYCLE-Board: RESEARCH ist der Funnel-Einstieg, wo Hypothesen entstehen —
LIFECYCLE ist reine Übersicht über alle Stufen und legt nichts an."""
from __future__ import annotations

import uuid

from dash.dependencies import ALL
from dash import Dash, html, dcc, Input, Output, State, callback_context, no_update

from src.research.signal_registry import load_board, save_board
from src.view.sidebar_nav import is_real_click
from src.view.theme import (
    C_BG as _C_BG, C_GRAY as _C_GRAY, C_GREEN as _C_GREEN,
    C_INPUT_BG as _C_INPUT_BG, C_LINE as _C_LINE, C_LOG_BG as _C_LOG_BG,
    C_MODAL_BG as _C_MODAL_BG, C_ORANGE as _C_ORANGE, C_RED as _C_RED,
    C_TEXT as _C_TEXT, FONT as _FONT, FS as _FS, FS_SM as _FS_SM,
)

_CHECK_INPUT = {"marginRight": "8px", "accentColor": _C_ORANGE}
_CHECK_LABEL = {"display": "block", "marginBottom": "4px",
                "color": _C_TEXT, "fontSize": _FS_SM}

_LBL = {"color": _C_GRAY, "fontSize": _FS_SM}
_INPUT = {
    "fontFamily": _FONT, "fontSize": _FS_SM,
    "background": _C_INPUT_BG, "color": _C_TEXT,
    "border": f"1px solid {_C_LINE}",
    "padding": "4px 8px", "marginBottom": "8px",
    "width": "100%", "boxSizing": "border-box",
}

# Sektions-Überschrift (▎DATEN / ▎BLÖCKE) — dezente Trennlinie im Terminal-Look.
_SECTION = {
    "color": _C_GRAY, "fontSize": "10px", "letterSpacing": "1px",
    "borderBottom": f"1px solid {_C_LINE}", "paddingBottom": "4px",
    "marginTop": "14px", "marginBottom": "8px",
}
# Preset-Chip-Buttons (3M/6M/12M/ALLES) — klein, Orange-Outline wie andere Akzente.
_CHIP = {
    "background": "transparent", "color": _C_ORANGE,
    "border": f"1px solid {_C_ORANGE}", "padding": "3px 10px",
    "fontFamily": _FONT, "fontSize": "10px", "cursor": "pointer",
}
# Gruppen-Label über einer Block-Checklist — kleiner/grauer als _LBL.
_GROUP_LBL = {
    "color": _C_GRAY, "fontSize": "10px", "letterSpacing": "0.5px",
    "marginTop": "6px", "marginBottom": "2px",
}
# Eine Block-Karte (Checkbox+Label + aufklappbarer Details-Block darunter),
# eckig umrandet ("eckige Klammer") damit ein Block als Einheit erkennbar ist.
# Groß über Innenabstand/Mindestbreite, nicht über Schriftgröße — die Karte
# soll wirken, der Text bleibt wie sonst im Panel.
_BLOCK_CARD = {
    "position": "relative",
    "border": f"1px solid {_C_LINE}", "borderRadius": "0",
    "padding": "20px 22px",
}
# Grid aus Block-Karten je Gruppe — so viele Spalten wie bei min. 300px je
# Karte in die verfügbare Breite passen, so viele Zeilen wie nötig.
_BLOCK_GRID = {
    "display": "grid",
    "gridTemplateColumns": "repeat(auto-fill, minmax(300px, 1fr))",
    "gap": "14px", "marginBottom": "16px",
}
# "Details"-Aufklapper unter einer Block-Karte — zeigt L4-Code + Parameter
# nur auf Klick, damit die Karte im Ruhezustand kompakt bleibt.
_BLOCK_SUMMARY = {
    "color": _C_GRAY, "fontSize": "9px", "cursor": "pointer",
    "marginLeft": "20px", "marginTop": "4px", "userSelect": "none",
}
_BLOCK_CODE = {
    "color": _C_GRAY, "fontSize": "10px", "fontFamily": _FONT,
    "marginLeft": "20px", "marginTop": "4px", "marginBottom": "2px",
    "whiteSpace": "pre-wrap", "wordBreak": "break-word",
}
# "×"-Löschen-Button oben rechts auf einer Karte (Hypothese/Block). Erwartet
# einen Eltern-Container mit "position": "relative".
_DELETE_X_BTN = {
    "position": "absolute", "top": "4px", "right": "4px",
    "background": "transparent", "color": _C_GRAY,
    "border": "none", "width": "18px", "height": "18px",
    "lineHeight": "1", "fontFamily": _FONT, "fontSize": "13px",
    "cursor": "pointer", "padding": "0",
}
# "+"-Button neben ▎BLÖCKE, öffnet das NEUER-BLOCK-Modal.
_PLUS_BTN = {
    "background": "transparent", "color": _C_ORANGE,
    "border": f"1px solid {_C_ORANGE}", "width": "20px", "height": "20px",
    "lineHeight": "1", "fontFamily": _FONT, "fontSize": "13px",
    "cursor": "pointer", "padding": "0",
}
# Modal-Overlay + Box — gemeinsames Muster für das NEUE-BLOCK-Modal (unten)
# und das NEUE-HYPOTHESE-Modal (hypothesis_sidebar_header()).
_MODAL_OVERLAY = {
    "display": "none",
    "position": "fixed", "top": "0", "left": "0",
    "width": "100vw", "height": "100vh",
    "background": "rgba(0,0,0,0.7)",
    "alignItems": "center", "justifyContent": "center",
    "zIndex": "1000",
}
_MODAL_BOX = {
    "background": _C_MODAL_BG, "padding": "20px",
    "border": f"1px solid {_C_LINE}", "borderRadius": "4px",
    "width": "420px",
}
_MODAL_INPUT = {
    "fontFamily": _FONT, "fontSize": _FS_SM,
    "background": _C_INPUT_BG, "color": _C_TEXT,
    "border": f"1px solid {_C_LINE}",
    "padding": "6px 10px", "width": "100%",
    "marginBottom": "10px", "boxSizing": "border-box",
}
# Der L4-Ausdruck ist der eigentliche Inhalt des Blocks — eigenes, deutlich
# größeres Eingabefeld (Textarea statt Input) in Grün abgesetzt, damit er
# sich vom Rest des Formulars abhebt. Größer heißt hier: die Box selbst
# (mehrzeilig, mehr Höhe), nicht nur die Schrift darin.
_MODAL_EXPR_INPUT = {
    **_MODAL_INPUT,
    "fontSize": "15px", "color": _C_GREEN, "padding": "10px 12px",
    "height": "72px", "resize": "vertical",
}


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


def _render_block_rows(*, selected: "list[str] | None" = None) -> list:
    """Baut die Children des Block-Containers: Gruppen-Überschrift + eine Zeile
    je Block (Checkbox+Name kompakt, L4-Code+Parameter hinter "Details").

    `selected` ist `None` → alle Blöcke angehakt (Initial-Layout). Sonst nur
    die übergebenen Namen.
    """
    from src.research.signal_templates import load_templates
    templates = sorted(load_templates(), key=lambda t: (t.group, t.label))
    selected_set = ({t.name for t in templates} if selected is None
                     else set(selected))

    children: list = []
    current_group = None
    group_cards: list = []
    for template in templates:
        if template.group != current_group:
            if group_cards:
                children.append(html.Div(group_cards, style=_BLOCK_GRID))
                group_cards = []
            children.append(html.Div(template.group, style=_GROUP_LBL))
            current_group = template.group

        detail_children = [html.Div(template.expr, style=_BLOCK_CODE)]
        if template.params:
            params_line = "; ".join(
                f"{key}: " + " / ".join(str(v) for v in values)
                for key, values in template.params.items())
            detail_children.append(html.Div(params_line, style=_BLOCK_CODE))

        group_cards.append(html.Div([
            html.Button("×", id={"type": "v3-res-block-delete", "name": template.name},
                        n_clicks=0, title="Block löschen", style=_DELETE_X_BTN),
            dcc.Checklist(
                id={"type": "v3-res-scan-templates", "name": template.name},
                options=[{"label": template.label, "value": template.name}],
                value=[template.name] if template.name in selected_set else [],
                inputStyle=_CHECK_INPUT, labelStyle=_CHECK_LABEL,
            ),
            html.Details([
                html.Summary("Details", style=_BLOCK_SUMMARY),
                *detail_children,
            ], style={"marginBottom": "0"}),
        ], style=_BLOCK_CARD))
    if group_cards:
        children.append(html.Div(group_cards, style=_BLOCK_GRID))
    return children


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


def _candidate_count(*, selected: list) -> int:
    """Anzahl expandierter Kandidaten für den Scan-Button-Text."""
    from src.research.signal_templates import expand_template, load_templates
    by_name = {t.name: t for t in load_templates()}
    return sum(len(expand_template(by_name[n]))
               for n in selected if n in by_name)


def _hypothesis_banner(label: "str | None") -> html.Div:
    """Zeigt, für welche Hypothese Scanner/Registry aktuell gefiltert sind —
    dieselbe Sidebar-Auswahl (v3-res-selected-hypothesis) wirkt sonst
    unsichtbar auf beide Tabs."""
    text = f"HYPOTHESE: {label}" if label else "HYPOTHESE: keine gewählt (ALLE)"
    return html.Div(text, style={
        "color": _C_ORANGE if label else _C_GRAY, "fontSize": _FS_SM,
        "marginBottom": "12px",
    })


def hypothesis_sidebar_header() -> list:
    """"HYPOTHESEN"-Header mit rechtsbündigem "+" (öffnet das NEUE-HYPOTHESE-
    Modal) für die RESEARCH-Sidebar, plus das Modal selbst. Vom Kanban
    (lifecycle.py) hierher verschoben: eine Hypothese entsteht im Research-
    Funnel-Schritt, nicht im LIFECYCLE-Board (das zeigt nur die Übersicht).
    Siehe register_research_callbacks() für Toggle/Save."""
    from src.view.chart_builder import sidebar_header_with_add
    return [
        sidebar_header_with_add(
            "HYPOTHESEN", button_id="v3-res-new-card",
            title="Neue Hypothese anlegen"),
        html.Div([
            html.Div([
                html.Div("NEUE HYPOTHESE",
                         style={"color": _C_TEXT, "fontSize": _FS,
                                "marginBottom": "12px"}),
                dcc.Input(id="v3-res-new-label", type="text",
                          placeholder="Label, z.B. CVD @ London",
                          style=_MODAL_INPUT),
                html.Div(
                    "Blöcke werden im Scanner ausgewählt und von dort "
                    "gespeichert — hier nur das Label anlegen.",
                    style={"color": _C_GRAY, "fontSize": _FS_SM,
                           "marginBottom": "16px"},
                ),
                html.Div([
                    html.Button("ANLEGEN", id="v3-res-new-save",
                                n_clicks=0, style={
                                    "background": _C_ORANGE, "color": "#0f0f0f",
                                    "border": "none", "padding": "6px 16px",
                                    "fontFamily": _FONT, "fontSize": _FS_SM,
                                    "cursor": "pointer", "marginRight": "8px",
                                }),
                    html.Button("ABBRECHEN", id="v3-res-new-cancel",
                                n_clicks=0, style={
                                    "background": "transparent", "color": _C_GRAY,
                                    "border": f"1px solid {_C_LINE}",
                                    "padding": "6px 16px",
                                    "fontFamily": _FONT, "fontSize": _FS_SM,
                                    "cursor": "pointer",
                                }),
                ]),
            ], style=_MODAL_BOX),
        ], id="v3-res-new-modal", style=_MODAL_OVERLAY),
    ]


# ── Scanner layout (Task 7) ─────────────────────────────────────────────────

def scanner_layout(selected_hypothesis: "str | None" = None) -> html.Div:
    """Scanner-Tab: oben DATEN|Console nebeneinander (gleiche Höhe),
    darunter BLÖCKE über die volle Breite.

    Ist eine Hypothese in der Sidebar gewählt, wird ihr gespeichertes
    scan_config (Blöcke + Combine) vorbelegt statt immer alle Blöcke
    anzuhaken."""
    all_template_names = [o["value"] for o in _template_options()]

    hyp_label = None
    scan_config: dict = {}
    if selected_hypothesis:
        for card in load_board().get("cards", []):
            if card.get("id") == selected_hypothesis:
                hyp_label = card.get("label")
                scan_config = card.get("scan_config") or {}
                break

    # Hinweis: scan_config["feature_sets"] (Legacy-Key, s. _render_card) sind
    # Gruppennamen, keine Template-Namen — hier bewusst nicht als Fallback
    # genutzt, sonst matcht kein template.name und alle Boxen blieben leer
    # statt "alle angehakt".
    preselected = scan_config.get("templates") or None
    initial_combine = scan_config.get("combine", 1)
    initial_count = _candidate_count(selected=preselected or all_template_names)

    return html.Div([
        html.Div("SCANNER", style={
            "color": _C_GRAY, "fontSize": "10px", "letterSpacing": "1px",
            "marginBottom": "4px",
        }),
        _hypothesis_banner(hyp_label),

        # ── Obere Zeile: Dateneingabe (links) | Console (rechts) ─────────
        html.Div([
            # ── Linke Spalte: Dateneingabe ─────────────────────────────
            html.Div([
                html.Div("▎DATEN", style=_SECTION),
                html.Div([
                    html.Div([
                        html.Div("Asset", style=_LBL),
                        dcc.Dropdown(id="v3-res-scan-asset",
                                     options=(_asset_opts := _asset_options()),
                                     value=(_asset_opts or [{"value": None}])[0]["value"],
                                     clearable=False),
                    ], style={"flex": "1", "minWidth": "160px"}),
                    html.Div([
                        html.Div("Zeitraum", style=_LBL),
                        html.Div([
                            html.Button("3M",    id="v3-res-scan-preset-3m",  n_clicks=0, style=_CHIP),
                            html.Button("6M",    id="v3-res-scan-preset-6m",  n_clicks=0, style=_CHIP),
                            html.Button("12M",   id="v3-res-scan-preset-12m", n_clicks=0, style=_CHIP),
                            html.Button("ALLES", id="v3-res-scan-preset-all", n_clicks=0, style=_CHIP),
                        ], style={"display": "flex", "gap": "4px", "marginBottom": "4px"}),
                        html.Div([
                            dcc.Input(id="v3-res-scan-start-date", type="text", value="2024-01-01",
                                      placeholder="YYYY-MM-DD",
                                      style={**_INPUT, "marginBottom": "0"}),
                            dcc.Input(id="v3-res-scan-end-date", type="text", value="2024-06-30",
                                      placeholder="YYYY-MM-DD",
                                      style={**_INPUT, "marginBottom": "0"}),
                        ], style={"display": "flex", "gap": "8px"}),
                    ], style={"flex": "2", "minWidth": "240px"}),
                    html.Div([
                        html.Div("Interval", style=_LBL),
                        dcc.Dropdown(id="v3-res-scan-interval",
                                     options=[{"label": v, "value": v}
                                              for v in ("1m", "5m", "15m", "1h", "4h", "1d")],
                                     value="1m", clearable=False),
                    ], style={"flex": "1", "minWidth": "120px"}),
                ], style={"display": "flex", "gap": "16px", "alignItems": "flex-start",
                           "marginBottom": "8px"}),

                # ── Sektion ERWEITERT (eingeklappt) ────────────────────
                html.Details([
                    html.Summary("ERWEITERT", style=_LBL),
                    html.Div([
                        html.Div([
                            html.Div("Roundtrip-Kosten (leer = config)", style=_LBL),
                            dcc.Input(id="v3-res-scan-cost", type="number", placeholder="0.0012",
                                      style=_INPUT),
                        ], style={"flex": "1", "minWidth": "180px"}),
                        html.Div([
                            html.Div("α", style=_LBL),
                            dcc.Input(id="v3-res-scan-alpha", type="number", value=0.05,
                                      min=0.001, max=0.5, step=0.01, style=_INPUT),
                        ], style={"flex": "1", "minWidth": "120px"}),
                        html.Div([
                            html.Div("Combine", style={"color": _C_GRAY, "fontSize": _FS_SM}),
                            dcc.RadioItems(
                                id="v3-res-scan-combine",
                                options=[{"label": "1", "value": 1},
                                         {"label": "2", "value": 2}],
                                value=initial_combine, inline=True,
                                inputStyle=_CHECK_INPUT,
                                labelStyle={"marginRight": "12px", "color": _C_TEXT,
                                            "fontSize": _FS_SM},
                            ),
                        ], style={"flex": "1", "minWidth": "120px"}),
                    ], style={"display": "flex", "gap": "16px", "alignItems": "flex-start"}),
                ], open=False, style={"marginBottom": "10px"}),

                html.Button(f"SCAN STARTEN ({initial_count} KANDIDATEN)",
                            id="v3-res-scan-start",
                            n_clicks=0, style={
                                "background": _C_ORANGE, "color": _C_BG,
                                "border": "none", "padding": "8px 18px",
                                "fontFamily": _FONT, "fontSize": _FS_SM,
                                "cursor": "pointer",
                            }),
            ], style={"flex": "1", "minWidth": "0"}),

            # ── Rechte Spalte: Console (Log + Progress + Summary) ─────────
            html.Div([
                html.Div("▎CONSOLE", style=_SECTION),
                html.Div(id="v3-res-scan-progress",
                         style={"color": _C_GRAY, "fontSize": _FS_SM,
                                "marginBottom": "8px"}),
                dcc.Textarea(id="v3-res-scan-log",
                             value="",
                             readOnly=True,
                             style={
                                 "width": "100%", "height": "220px",
                                 "fontFamily": _FONT, "fontSize": "11px",
                                 "background": _C_LOG_BG, "color": _C_TEXT,
                                 "border": f"1px solid {_C_LINE}",
                                 "padding": "10px", "resize": "none",
                                 "whiteSpace": "pre", "boxSizing": "border-box",
                             }),
                html.Div(id="v3-res-scan-summary",
                         style={"color": _C_GREEN, "fontSize": _FS_SM,
                                "marginTop": "10px"}),
            ], style={"flex": "1", "minWidth": "0"}),
        ], style={"display": "flex", "gap": "24px", "alignItems": "flex-start",
                   "marginBottom": "8px"}),

        # ── Sektion BLÖCKE — volle Breite, große Karten ──────────────────
        html.Div([
            html.Div("▎BLÖCKE", style={
                "color": _C_GRAY, "fontSize": "10px", "letterSpacing": "1px",
            }),
            html.Button("+", id="v3-res-tpl-add", n_clicks=0,
                        title="Neuen Block anlegen", style=_PLUS_BTN),
        ], style={
            "display": "flex", "alignItems": "center",
            "justifyContent": "space-between",
            "borderBottom": f"1px solid {_C_LINE}",
            "paddingBottom": "4px",
            "marginTop": "14px", "marginBottom": "8px",
        }),
        html.Div(_render_block_rows(selected=preselected),
                 id="v3-res-block-groups"),

        # ── Modal: Neuer Block ──────────────────────────────────────────
        html.Div([
            html.Div([
                html.Div("NEUER BLOCK",
                         style={"color": _C_TEXT, "fontSize": _FS,
                                "marginBottom": "12px"}),
                dcc.Input(id="v3-res-tpl-name",  type="text",
                          placeholder="name (a-z, 0-9, _)", style=_MODAL_INPUT),
                dcc.Input(id="v3-res-tpl-label", type="text",
                          placeholder="Label, z.B. CVD {ratio}x", style=_MODAL_INPUT),
                dcc.Input(id="v3-res-tpl-group", type="text",
                          placeholder="Gruppe, z.B. orderflow", style=_MODAL_INPUT),
                dcc.Textarea(id="v3-res-tpl-expr",
                             placeholder="asset.cvd_imbalance(ratio={ratio})",
                             style=_MODAL_EXPR_INPUT),
                dcc.Input(id="v3-res-tpl-params", type="text",
                          placeholder="ratio=1.5,2.0,2.5  (leer = keine Parameter)",
                          style=_MODAL_INPUT),
                html.Div(id="v3-res-tpl-feedback",
                         style={"color": _C_GRAY, "fontSize": _FS_SM,
                                "marginBottom": "12px"}),
                html.Div([
                    html.Button("SPEICHERN", id="v3-res-tpl-save",
                                n_clicks=0, style={
                                    "background": _C_ORANGE, "color": _C_BG,
                                    "border": "none", "padding": "6px 16px",
                                    "fontFamily": _FONT, "fontSize": _FS_SM,
                                    "cursor": "pointer", "marginRight": "8px",
                                }),
                    html.Button("ABBRECHEN", id="v3-res-tpl-cancel",
                                n_clicks=0, style={
                                    "background": "transparent", "color": _C_GRAY,
                                    "border": f"1px solid {_C_LINE}",
                                    "padding": "6px 16px",
                                    "fontFamily": _FONT, "fontSize": _FS_SM,
                                    "cursor": "pointer",
                                }),
                ]),
            ], style=_MODAL_BOX),
        ], id="v3-res-tpl-modal", style=_MODAL_OVERLAY),

        # ── Löschen mit Bestätigung ──────────────────────────────────────
        dcc.Store(id="v3-res-block-pending-delete", data=None),
        dcc.ConfirmDialog(id="v3-res-block-confirm-delete",
                          message="Block wirklich löschen?"),
    ])


def registry_layout(*, selected_hypothesis: "str | None" = None) -> html.Div:
    from src.research.signal_registry import SignalRegistry
    reg = SignalRegistry()
    cards = reg.list_cards(status="PASS")

    hyp_labels = {c["id"]: c["label"] for c in load_board().get("cards", [])}
    if selected_hypothesis is not None:
        cards = [c for c in cards if c.hypothesis_id == selected_hypothesis]

    rows = []
    for c in cards:
        peak = max(c.horizons, key=lambda h: abs(h.get("ic", 0.0))) if c.horizons else None
        ic   = peak.get("ic", 0.0) if peak else 0.0
        p    = c.p_corrected
        hyp_label = hyp_labels.get(c.hypothesis_id, "—") if c.hypothesis_id else "—"
        rows.append(html.Tr([
            html.Td(c.label,       style={"padding": "6px 10px"}),
            html.Td(hyp_label,     style={"padding": "6px 10px", "color": _C_GRAY}),
            html.Td(c.instrument,  style={"padding": "6px 10px"}),
            html.Td(c.timeframe,   style={"padding": "6px 10px"}),
            html.Td(c.direction.upper(), style={"padding": "6px 10px",
                                                 "color": _C_GREEN if c.direction == "long" else _C_RED}),
            html.Td(f"{c.ev_net * 100:+.4f}%", style={"padding": "6px 10px",
                                                        "textAlign": "right",
                                                        "color": _C_GREEN if c.ev_net > 0 else _C_RED}),
            html.Td(f"{c.n_signals}", style={"padding": "6px 10px",
                                              "textAlign": "right"}),
            html.Td(f"{ic:+.3f}", style={"padding": "6px 10px",
                                          "textAlign": "right",
                                          "color": _C_GREEN if ic > 0 else _C_RED}),
            html.Td(f"{p:.4f}", style={"padding": "6px 10px",
                                        "textAlign": "right"}),
            html.Td(html.Button("⌄", id={"type": "v3-res-detail",
                                          "id": c.card_id},
                                  n_clicks=0, style={
                                      "background": "transparent",
                                      "color": _C_GRAY,
                                      "border": f"1px solid {_C_LINE}",
                                      "padding": "2px 8px",
                                      "cursor": "pointer",
                                      "fontFamily": _FONT,
                                  })),
        ]))

    table = html.Table([
        html.Thead(html.Tr([
            html.Th("Label",      style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "left"}),
            html.Th("Hypothese",  style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "left"}),
            html.Th("Instrument", style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "left"}),
            html.Th("TF",         style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "left"}),
            html.Th("DIR",        style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "left"}),
            html.Th("EV net",     style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "right"}),
            html.Th("n",          style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "right"}),
            html.Th("IC_peak",    style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "right"}),
            html.Th("p_BH",       style={"padding": "8px 10px",
                                          "color": _C_GRAY, "textAlign": "right"}),
            html.Th(""),
        ])),
        html.Tbody(rows),
    ], style={"width": "100%", "borderCollapse": "collapse",
              "color": _C_TEXT, "fontFamily": _FONT, "fontSize": _FS_SM,
              "border": f"1px solid {_C_LINE}"})

    filter_label = (hyp_labels.get(selected_hypothesis, selected_hypothesis)
                    if selected_hypothesis else None)
    return html.Div([
        html.Div("REGISTRY", style={"color": _C_GRAY, "fontSize": "10px",
                                     "letterSpacing": "1px",
                                     "marginBottom": "4px"}),
        _hypothesis_banner(filter_label),
        table if cards else html.Div("(keine validierten Karten — Scanner ausführen)",
                                       style={"color": _C_GRAY,
                                              "fontSize": _FS_SM}),
        html.Div(id="v3-res-detail-panel",
                 style={"marginTop": "20px"}),
    ])


def _render_card_detail(card) -> html.Div:
    import plotly.graph_objects as go
    horizons = card.horizons
    xs = [h["n_bars"] for h in horizons]
    ic = [h["ic"]      for h in horizons]
    p  = [h["p_value"] for h in horizons]

    # IC-decay
    ic_fig = go.Figure([go.Bar(x=xs, y=ic, marker_color=_C_GREEN)])
    ic_fig.update_layout(
        title=dict(text=f"IC-Decay — {card.label}",
                   font=dict(color=_C_TEXT, family=_FONT, size=12)),
        paper_bgcolor=_C_BG, plot_bgcolor=_C_BG,
        font=dict(color=_C_TEXT, family=_FONT, size=11),
        xaxis=dict(title="Horizont (bars)", gridcolor=_C_LINE),
        yaxis=dict(title="IC",              gridcolor=_C_LINE,
                   zerolinecolor=_C_LINE),
        margin=dict(l=50, r=20, t=40, b=40),
        height=260,
    )

    # BH-rejection: sorted p-values + α/m * k line
    sp = sorted(p)
    n  = max(len(sp), 1)
    alpha = 0.05
    bh_line = [(k + 1) * alpha / n for k in range(n)]
    bh_fig = go.Figure([
        go.Scatter(x=list(range(1, n + 1)), y=sp, mode="markers+lines",
                   marker=dict(color=_C_TEXT), line=dict(color=_C_TEXT)),
        go.Scatter(x=list(range(1, n + 1)), y=bh_line, mode="lines",
                   line=dict(color=_C_GREEN, dash="dot"),
                   name="BH threshold"),
    ])
    bh_fig.update_layout(
        title=dict(text="BH-Rejection-Plot",
                   font=dict(color=_C_TEXT, family=_FONT, size=12)),
        paper_bgcolor=_C_BG, plot_bgcolor=_C_BG,
        font=dict(color=_C_TEXT, family=_FONT, size=11),
        xaxis=dict(title="Rank", gridcolor=_C_LINE),
        yaxis=dict(title="p",    gridcolor=_C_LINE,
                   zerolinecolor=_C_LINE),
        showlegend=False,
        margin=dict(l=50, r=20, t=40, b=40),
        height=260,
    )

    return html.Div([
        html.Div(card.label,
                 style={"color": _C_GREEN, "fontSize": _FS,
                        "marginBottom": "4px"}),
        html.Div(f"{card.instrument} · {card.timeframe} · "
                 f"p_BH={card.p_corrected:.4f} · n={card.n_signals}",
                 style={"color": _C_GRAY, "fontSize": _FS_SM,
                        "marginBottom": "4px"}),
        html.Div(
            f"{card.direction.upper()} · EV netto {card.ev_net * 100:+.4f}% · "
            f"Kosten {card.cost_assumption * 100:.4f}% · "
            f"Split {' / '.join(f'{h * 100:+.4f}%' for h in card.split_halves) or '—'}",
            style={"color": _C_GRAY, "fontSize": _FS_SM, "marginBottom": "4px"},
        ),
        html.Div(card.expr,
                 style={"color": _C_TEXT, "fontSize": _FS_SM,
                        "fontFamily": _FONT, "marginBottom": "16px"}),
        html.Div([
            dcc.Graph(figure=ic_fig,
                      config={"displayModeBar": False},
                      style={"width": "50%"}),
            dcc.Graph(figure=bh_fig,
                      config={"displayModeBar": False},
                      style={"width": "50%"}),
        ], style={"display": "flex"}),
    ], style={"border": f"1px solid {_C_LINE}", "padding": "16px",
              "borderRadius": "3px"})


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
        specs = list(expand_template(template))
        for spec in specs:
            evaluate_expression(spec.expr_text)
        save_template(template)
        n_variants = len(specs)
        variant_word = "Variante" if n_variants == 1 else "Varianten"
    except TemplateError as exc:
        return f"Fehler: {exc}", _template_options()
    return f"✓ '{template.name}' gespeichert · {n_variants} {variant_word}", _template_options()


def _states_list_to_selected(states_list) -> "list[str]":
    """Wandelt `dash.ctx.states_list` (Pattern-Match-State über die einzelnen
    Block-Checklisten) in eine flache Liste aktuell angehakter Block-Namen um.

    `states_list` hat pro registriertem `State(...)` ein Element; für
    Pattern-IDs ist das Element selbst eine Liste von Dicts mit `value`
    (leer oder `[block_name]`, da jede Checklist genau eine Option trägt).
    Nicht-Pattern-States (einzelnes Dict) werden ignoriert.
    """
    selected: list[str] = []
    for entry in states_list or []:
        if not isinstance(entry, list):
            continue
        for state in entry:
            selected.extend(state.get("value") or [])
    return selected


def _save_template_and_render(*, name, label, group, expr, params_text,
                               selected: "list[str]"):
    """Speichert einen neuen Block, rendert den Block-Container neu und
    schließt bei Erfolg das Modal.

    Bestehende Häkchen (aus `selected`, typischerweise via
    `_states_list_to_selected` aus `dash.ctx.states_list` gewonnen) bleiben
    erhalten; der neu gespeicherte Block wird angehakt ergänzt. Bei
    `TemplateError` (erkennbar am Feedback-Text von `_save_template_from_form`)
    bleiben Container und Modal unverändert (`dash.no_update`), damit die
    Fehlermeldung sichtbar bleibt.
    """
    from dash import no_update as _no_update

    feedback, _options = _save_template_from_form(
        name=name, label=label, group=group, expr=expr,
        params_text=params_text)
    if feedback.lower().startswith("fehler"):
        return feedback, _no_update, _no_update

    updated = list(selected or []) + [(name or "").strip()]
    closed_modal = {**_MODAL_OVERLAY, "display": "none"}
    return feedback, _render_block_rows(selected=updated), closed_modal


# ── Callbacks ───────────────────────────────────────────────────────────────

def register_research_callbacks(app: Dash) -> None:

    # ── Sidebar "+": NEUE-HYPOTHESE-Modal öffnen/schließen ───────────────────
    # Von lifecycle.py hierher verschoben, siehe hypothesis_sidebar_header().
    @app.callback(
        Output("v3-res-new-modal", "style"),
        Input("v3-res-new-card",   "n_clicks"),
        Input("v3-res-new-cancel", "n_clicks"),
        Input("v3-res-new-save",   "n_clicks"),
        State("v3-res-new-modal",  "style"),
        prevent_initial_call=True,
    )
    def _toggle_new_hypothesis_modal(_n_open, _n_cancel, _n_save, style):
        style = dict(style or {})
        style["display"] = ("flex" if callback_context.triggered_id
                             == "v3-res-new-card" else "none")
        return style

    # ── Sidebar "+": neue Hypothese anlegen ───────────────────────────────────
    # Bumpt v3-res-board-refresh (top-level Store) — stößt sowohl den
    # RESEARCH-Sidebar-Rebuild an (neue Karte erscheint sofort) als auch den
    # LIFECYCLE-Board-Rerender (register_lifecycle_callbacks::
    # _refresh_after_board_change).
    @app.callback(
        Output("v3-res-board-refresh", "data"),
        Input("v3-res-new-save", "n_clicks"),
        State("v3-res-new-label",     "value"),
        State("v3-res-board-refresh", "data"),
        prevent_initial_call=True,
    )
    def _save_new_hypothesis(_n, label, tick):
        if not label:
            return no_update
        board = load_board()
        board["cards"].append({
            "id":     f"card-{uuid.uuid4().hex[:8]}",
            "label":  label,
            "notes":  "",
            # Templates/Combine kommen aus dem Scanner (dort wird scan_config
            # beim Scan-Start zurückgeschrieben), nicht aus diesem Modal —
            # leer bis zum ersten Scan.
            "scan_config": {"templates": [], "combine": 1},
            "retired": False,
        })
        save_board(board)
        return (tick or 0) + 1

    # ── Registry: neu rendern, wenn die Sidebar-Hypothesen-Auswahl wechselt ──
    # Eigener Callback statt Input auf _render_main: ein Hypothesen-Klick soll
    # NUR die Registry (falls gerade aktiv) filtern, nicht auch das Board neu
    # bauen.
    @app.callback(
        Output("v3-main-content", "children", allow_duplicate=True),
        Input("v3-res-selected-hypothesis", "data"),
        State("v3-mode",       "data"),
        State("v3-active-tab", "data"),
        prevent_initial_call=True,
    )
    def _refresh_registry_on_hypothesis_change(selected_hypothesis, mode, tab):
        if mode == "research" and tab == "registry":
            return registry_layout(selected_hypothesis=selected_hypothesis)
        return no_update

    # ── Scanner: neu rendern, wenn die Sidebar-Hypothesen-Auswahl wechselt ───
    # Bewusster Verhaltenswechsel: eine gewählte Hypothese soll ihr
    # gespeichertes scan_config (Blöcke + Combine) vorbelegen, statt wie
    # zuvor unsichtbar nur den hypothesis_id-Tag des nächsten Scans zu setzen.
    # Überschreibt dabei manuell angehakte, noch nicht gestartete Blöcke —
    # das ist gewollt (Hypothese wechseln = ihre Blöcke laden), nicht versehentlich.
    @app.callback(
        Output("v3-main-content", "children", allow_duplicate=True),
        Input("v3-res-selected-hypothesis", "data"),
        State("v3-mode",       "data"),
        State("v3-active-tab", "data"),
        prevent_initial_call=True,
    )
    def _refresh_scanner_on_hypothesis_change(selected_hypothesis, mode, tab):
        if mode == "research" and tab == "scanner":
            return scanner_layout(selected_hypothesis=selected_hypothesis)
        return no_update

    # ── Scanner: trigger scan via clientside fetch ───────────────────────────
    app.clientside_callback(
        """
        async function(n, asset, start, end, interval, cost, alpha,
                       template_values, combine, hypothesis_id) {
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
                    // Pattern-Matching-State: eine Checklist je Block (0/1 Wert) → flach
                    templates:      (template_values || []).flat().filter(Boolean),
                    combine:        parseInt(combine || 1),
                    // Sidebar-Auswahl ("ALLE" = null) — Herkunft der Registry-Karten.
                    hypothesis_id:  hypothesis_id || null,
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
        State({"type": "v3-res-scan-templates", "name": ALL}, "value"),
        State("v3-res-scan-combine",    "value"),
        State("v3-res-selected-hypothesis", "data"),
        prevent_initial_call=True,
    )

    # ── Scanner: Preset-Chips füllen Datumsfelder ab Datenende ───────────────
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

    # ── Scanner: Kandidaten-Zähler im Scan-Button ────────────────────────────
    @app.callback(
        Output("v3-res-scan-start", "children"),
        Input({"type": "v3-res-scan-templates", "name": ALL}, "value"),
    )
    def _update_scan_button(template_values):
        selected = [name for values in (template_values or [])
                    for name in (values or [])]
        count = _candidate_count(selected=selected)
        return f"SCAN STARTEN ({count} KANDIDATEN)"

    # ── Scanner: open/close "new block" modal ────────────────────────────────
    @app.callback(
        Output("v3-res-tpl-modal", "style"),
        Input("v3-res-tpl-add",    "n_clicks"),
        Input("v3-res-tpl-cancel", "n_clicks"),
        State("v3-res-tpl-modal",  "style"),
        prevent_initial_call=True,
    )
    def _toggle_tpl_modal(_n_open, _n_cancel, style):
        style = dict(style or {})
        style["display"] = ("flex" if callback_context.triggered_id
                             == "v3-res-tpl-add" else "none")
        return style

    # ── Scanner: save a new template block ───────────────────────────────────
    # Der neue Block wird sofort angehakt sichtbar (Container-Rerender),
    # bestehende Häkchen bleiben über den States_list-Rundtrip erhalten. Der
    # Kandidaten-Zähler-Callback hört auf die Pattern-Checklisten selbst und
    # zieht dadurch automatisch nach. Bei Erfolg schließt sich das Modal; bei
    # TemplateError bleibt es offen, damit die Fehlermeldung sichtbar bleibt.
    @app.callback(
        Output("v3-res-tpl-feedback",   "children"),
        Output("v3-res-block-groups",   "children"),
        Output("v3-res-tpl-modal",      "style", allow_duplicate=True),
        Input("v3-res-tpl-save", "n_clicks"),
        State("v3-res-tpl-name",   "value"),
        State("v3-res-tpl-label",  "value"),
        State("v3-res-tpl-group",  "value"),
        State("v3-res-tpl-expr",   "value"),
        State("v3-res-tpl-params", "value"),
        State({"type": "v3-res-scan-templates", "name": ALL}, "value"),
        prevent_initial_call=True,
    )
    def _save_template_callback(_n, name, label, group, expr, params_text,
                                 _template_values):
        from dash import ctx
        selected = _states_list_to_selected(ctx.states_list)
        return _save_template_and_render(
            name=name, label=label, group=group, expr=expr,
            params_text=params_text, selected=selected)

    # ── Block löschen: Klick auf "×" → Bestätigungsdialog ────────────────────
    @app.callback(
        Output("v3-res-block-pending-delete", "data"),
        Output("v3-res-block-confirm-delete", "displayed"),
        Input({"type": "v3-res-block-delete", "name": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _ask_delete_block(n_clicks_list):
        trig = callback_context.triggered_id
        if not is_real_click(n_clicks_list, trig):
            return no_update, no_update
        return trig.get("name"), True

    # ── Block löschen: Dialog bestätigt → Template-Datei entfernen ───────────
    # Bestehende Häkchen der übrigen Blöcke bleiben erhalten (States_list-
    # Rundtrip wie beim Speichern eines neuen Blocks), nur der gelöschte
    # Name fällt aus der Selektion.
    @app.callback(
        Output("v3-res-block-groups", "children", allow_duplicate=True),
        Input("v3-res-block-confirm-delete", "submit_n_clicks"),
        State("v3-res-block-pending-delete", "data"),
        State({"type": "v3-res-scan-templates", "name": ALL}, "value"),
        prevent_initial_call=True,
    )
    def _delete_block(_n, block_name, _template_values):
        from dash import ctx
        from src.research.signal_templates import delete_template
        if not block_name:
            return no_update
        delete_template(block_name)
        selected = [n for n in _states_list_to_selected(ctx.states_list)
                    if n != block_name]
        return _render_block_rows(selected=selected)

    # ── Registry: show detail panel on row-button click ─────────────────────
    @app.callback(
        Output("v3-res-detail-panel", "children"),
        Input({"type": "v3-res-detail", "id": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _show_detail(n_clicks_list):
        trig = callback_context.triggered_id
        if not is_real_click(n_clicks_list, trig):
            return no_update
        from src.research.signal_registry import SignalRegistry
        reg = SignalRegistry()
        try:
            card = reg.get(trig.get("id"))
        except ValueError:
            card = None
        if card is None:
            return html.Div("(card not found)",
                            style={"color": _C_RED, "fontSize": _FS_SM})
        return _render_card_detail(card)

    # ── Scanner: poll status and update log/progress/summary ────────────────
    @app.callback(
        Output("v3-res-scan-log",      "value"),
        Output("v3-res-scan-progress", "children"),
        Output("v3-res-scan-summary",  "children"),
        Output("v3-res-poll",          "disabled", allow_duplicate=True),
        Input("v3-res-poll", "n_intervals"),
        prevent_initial_call=True,
    )
    def _poll_scan_status(_n):
        try:
            from src.view.api.research_api import _scan_state, _scan_lock
            with _scan_lock:
                data = {
                    "running": _scan_state["running"],
                    "done":    _scan_state["done"],
                    "total":   _scan_state["total"],
                    "log":     list(_scan_state["log"]),
                    "summary": _scan_state["summary"],
                    "error":   _scan_state["error"],
                }
        except Exception:
            return no_update, no_update, no_update, no_update
        log      = "\n".join(data.get("log", []))
        running  = bool(data.get("running"))
        done     = data.get("done", 0)
        total    = data.get("total", 0)
        progress = (f"{done}/{total} Tests …" if running and total
                    else (f"{done}/{total} Tests · fertig" if total else ""))
        summary  = data.get("summary", "")
        return log, progress, summary, (not running)
