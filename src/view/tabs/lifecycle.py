"""Lifecycle tab — vereinheitlichte Ansicht einer Hypothese/Strategie über
den gesamten Trichter (Idea → Scanning → Validated-Signal → Coded →
candidate → validated → paper → deployed → retired), siehe
gates.LIFECYCLE_STAGES/compute_lifecycle_stage.

Ersetzt den früheren, in sich abgeschlossenen Kanban-Tab von research.py:
eine Hypothese ist nichts anderes als der Vor-Code-Zustand einer Strategie,
also lebt ihre Board-Karte hier zusammen mit den bereits gecodeten/
gelaufenen Strategien in einer Spaltenansicht statt in zwei getrennten UIs.
"""
from __future__ import annotations

from dash.dependencies import ALL
from dash import Dash, html, dcc, Input, Output, State, callback_context, no_update

from src.research.signal_registry import load_board, save_board
from src.view.gates import LIFECYCLE_STAGES, compute_lifecycle_stage
from src.view.sidebar_nav import is_real_click
from src.view.theme import (
    C_GRAY as _C_GRAY, C_GREEN as _C_GREEN,
    C_LINE as _C_LINE, C_MODAL_BG as _C_MODAL_BG, C_ORANGE as _C_ORANGE,
    C_TEXT as _C_TEXT, FONT as _FONT, FS as _FS, FS_SM as _FS_SM,
)

# "×"-Löschen-Button oben rechts auf einer Karte. Erwartet einen
# Eltern-Container mit "position": "relative" (identisch zu research.py,
# absichtlich dupliziert statt cross-modul importiert — reines Styling,
# keine Logik).
_DELETE_X_BTN = {
    "position": "absolute", "top": "4px", "right": "4px",
    "background": "transparent", "color": _C_GRAY,
    "border": "none", "width": "18px", "height": "18px",
    "lineHeight": "1", "fontFamily": _FONT, "fontSize": "13px",
    "cursor": "pointer", "padding": "0",
}


def _pass_cards_by_hypothesis() -> "dict[str, list]":
    """Gruppiert PASS-Karten der SignalRegistry nach hypothesis_id — einmal
    pro Board-Render statt einer Registry-Query pro Karte."""
    from src.research.signal_registry import SignalRegistry
    grouped: dict[str, list] = {}
    for c in SignalRegistry().list_cards(status="PASS"):
        if c.hypothesis_id:
            grouped.setdefault(c.hypothesis_id, []).append(c)
    return grouped


def _coded_hypothesis_ids() -> "set[str]":
    """hypothesis_id-Werte aus config.yaml active_strategies — Hypothesen,
    die bereits einen Strategie-Dateientwurf haben (evtl. noch ohne Run)."""
    from src.view.api.config_api import read_config
    config = read_config()
    return {
        e.get("hypothesis_id") for e in (config.get("active_strategies") or [])
        if isinstance(e, dict) and e.get("hypothesis_id")
    }


def _strategy_status_by_hypothesis(strats: dict) -> "dict[str, str]":
    """hypothesis_id -> STRATEGY_STATUSES-Wert aus dem letzten Run. Bevorzugt
    einen Nicht-Leg-Eintrag (Portfolio/Single-Asset) falls beide existieren."""
    result: dict[str, str] = {}
    for v in (strats or {}).values():
        hyp_id = v.get("hypothesis_id")
        if not hyp_id:
            continue
        if hyp_id not in result or v.get("role") != "leg":
            result[hyp_id] = v.get("status") or "candidate"
    return result


def _lifecycle_entries(strats: dict) -> "list[dict]":
    """Baut alle Lifecycle-Einträge (offene Hypothese-Karten + gecodete/
    gelaufene Strategien) mit bereits abgeleiteter Stufe. Eine I/O-Runde
    (Board, Registry, config.yaml, strats) pro Render statt pro Karte."""
    board = load_board()
    pass_by_hyp = _pass_cards_by_hypothesis()
    coded_ids = _coded_hypothesis_ids()
    status_by_hyp = _strategy_status_by_hypothesis(strats)

    entries: list[dict] = []
    for card in board.get("cards", []):
        hyp_id = card.get("id")
        if hyp_id in status_by_hyp:
            # Hat bereits einen echten Run — wird unten als Strategie-Eintrag
            # dargestellt, nicht doppelt als offene Hypothese-Karte.
            continue
        stage = compute_lifecycle_stage(
            card=card, pass_cards=pass_by_hyp.get(hyp_id),
            coded_hypothesis_ids=coded_ids,
            strategy_status_by_hypothesis=status_by_hyp,
        )
        entries.append({
            "kind": "hypothesis", "stage": stage, "card": card,
            "pass_cards": pass_by_hyp.get(hyp_id),
        })

    seen_names: set[str] = set()
    for v in (strats or {}).values():
        if v.get("role") == "leg":
            continue
        name = v.get("name", "").split(" [")[0]
        if name in seen_names:
            continue
        seen_names.add(name)
        entries.append({
            "kind": "strategy", "stage": v.get("status") or "candidate",
            "name": name, "sharpe": v.get("sharpe", 0.0),
        })

    return entries


def _render_hypothesis_entry(entry: dict) -> html.Div:
    card = entry["card"]
    pass_cards = entry["pass_cards"]
    retired = bool(card.get("retired"))
    border = _C_GRAY if retired else (_C_GREEN if pass_cards else _C_LINE)

    summary_children = [
        html.Div(", ".join((card.get("scan_config") or {}).get("templates", [])),
                 style={"color": _C_GRAY, "fontSize": "10px", "marginBottom": "2px"}),
    ]
    if pass_cards:
        last_run = max(c.run_id for c in pass_cards)
        summary_children.append(html.Div(
            f"{len(pass_cards)} PASS · zuletzt {last_run}",
            style={"color": _C_GREEN, "fontSize": "10px", "marginBottom": "4px"},
        ))

    action_buttons = []
    if not retired:
        action_buttons.append(html.Button(
            "🗑 Verwerfen", id={"type": "v3-res-retire", "id": card["id"]},
            n_clicks=0, style={
                "background": "transparent", "color": _C_GRAY,
                "border": f"1px solid {_C_LINE}", "padding": "3px 10px",
                "fontSize": "10px", "cursor": "pointer", "fontFamily": _FONT,
            },
        ))
        if pass_cards:
            # Nur sichtbar, wenn die Hypothese ≥1 PASS-Signal hat — schließt
            # Schritt 1+2 des sonst manuellen 3-Schritt-Flows (Editor
            # speichern + config.yaml editieren) zu einem Klick zusammen.
            action_buttons.append(html.Button(
                "🔗 Als Strategie coden",
                id={"type": "v3-res-code-strategy", "id": card["id"]},
                n_clicks=0, style={
                    "background": "transparent", "color": _C_ORANGE,
                    "border": f"1px solid {_C_ORANGE}", "padding": "3px 10px",
                    "fontSize": "10px", "cursor": "pointer", "fontFamily": _FONT,
                    "marginLeft": "6px",
                },
            ))

    return html.Div([
        html.Button("×", id={"type": "v3-res-card-delete", "id": card["id"]},
                    n_clicks=0, title="Hypothese löschen", style=_DELETE_X_BTN),
        html.Div(card.get("label", "(unnamed)"),
                 style={"color": _C_TEXT, "fontSize": _FS_SM,
                        "marginBottom": "4px", "paddingRight": "16px"}),
        *summary_children,
        html.Div(action_buttons),
    ], style={
        "position": "relative",
        "padding": "10px", "marginBottom": "8px",
        "border": f"1px solid {border}", "borderRadius": "3px",
        "background": _C_MODAL_BG,
    })


def _render_strategy_entry(entry: dict) -> html.Div:
    from src.view.chart_builder import SIDEBAR_STATUS_COLORS
    border = SIDEBAR_STATUS_COLORS.get(entry["stage"], _C_GRAY)
    return html.Div([
        html.Div(entry["name"],
                 style={"color": _C_TEXT, "fontSize": _FS_SM, "marginBottom": "4px"}),
        html.Div(f"Sharpe {entry.get('sharpe', 0.0):.2f}",
                 style={"color": _C_GRAY, "fontSize": "10px"}),
    ], style={
        "padding": "10px", "marginBottom": "8px",
        "border": f"1px solid {border}", "borderRadius": "3px",
        "background": _C_MODAL_BG,
    })


def _render_lifecycle_card(entry: dict) -> html.Div:
    if entry["kind"] == "strategy":
        return _render_strategy_entry(entry)
    return _render_hypothesis_entry(entry)


def lifecycle_layout(strats: "dict | None" = None) -> html.Div:
    entries = _lifecycle_entries(strats or {})
    entries_by_stage: dict = {}
    for e in entries:
        entries_by_stage.setdefault(e["stage"], []).append(e)

    columns = []
    for stage in LIFECYCLE_STAGES:
        stage_entries = entries_by_stage.get(stage, [])
        columns.append(html.Div([
            html.Div(stage.upper().replace("_", " "), style={
                "color": _C_GRAY, "fontSize": "10px",
                "letterSpacing": "1px", "padding": "8px 4px",
                "borderBottom": f"1px solid {_C_LINE}",
            }),
            *[_render_lifecycle_card(e) for e in stage_entries],
        ], style={
            "flex": "1", "minWidth": "200px", "padding": "8px",
            "borderRight": f"1px solid {_C_LINE}",
        }))

    # Anlegen ("+ NEUE HYPOTHESE") lebt in der RESEARCH-Sidebar (siehe
    # src/view/tabs/research.py::hypothesis_sidebar_header) — LIFECYCLE ist
    # reine Übersicht über alle Stufen, hier entsteht nichts Neues.
    # v3-res-board-refresh ist deshalb ein top-level Store
    # (webviewer_v3.py::_layout), nicht mehr Teil dieses Layouts.
    return html.Div([
        html.Div(columns, style={"display": "flex", "overflowX": "auto"}),

        # ── Löschen mit Bestätigung ───────────────────────────────────────
        dcc.Store(id="v3-res-card-pending-delete", data=None),
        dcc.ConfirmDialog(id="v3-res-card-confirm-delete",
                          message="Hypothese wirklich löschen?"),
    ])


def _code_strategy_from_card(card_id: str) -> "str | None":
    """Scaffoldet eine Strategie-Datei + config.yaml-Eintrag für die gegebene
    Hypothese-Karte. Gibt den finalen Dateinamen zurück, oder None wenn die
    Karte nicht existiert oder das Scaffolding fehlschlägt (z.B. ungültiger
    Dateiname). Kollidierende Dateinamen werden dedupliziert (_2, _3, …)
    statt einen Fehler zu werfen — ein zweiter Klick auf denselben Button
    darf nicht stillschweigend nichts tun."""
    board = load_board()
    card = next((c for c in board.get("cards", []) if c.get("id") == card_id), None)
    if card is None:
        return None

    from src.view.api.strategy_api import list_strategy_files, new_strategy_file
    from src.view.api.config_api import read_config, write_config
    from src.view.result_store import _slugify

    base_stem = _slugify(name=card.get("label") or "strategy")
    existing_stems = {f[:-3] for f in list_strategy_files() if f.endswith(".py")}
    stem, n = base_stem, 2
    while stem in existing_stems:
        stem = f"{base_stem}_{n}"
        n += 1
    final_name, err = new_strategy_file(stem)
    if err:
        return None

    module_stem = final_name.removesuffix(".py")
    config = read_config()
    active_strategies = config.setdefault("active_strategies", [])
    active_strategies.append({
        "active":        False,
        "module_name":   f"src.strategy.{module_stem}",
        "class_name":    "StrategyNameStrategy",
        "display_name":  card.get("label") or stem,
        "hypothesis_id": card_id,
        "assets":        [],
        "session":       None,
    })
    write_config(config)
    return final_name


def _retire_card(card_id: str) -> bool:
    """Setzt card["retired"]=True — die einzige verbleibende manuelle
    Lifecycle-Transition (siehe gates.compute_lifecycle_stage). Kaskadiert
    bewusst NICHT auf set_strategy_status(): eine Hypothese-Karte, die hier
    landet, hat per Konstruktion von _lifecycle_entries() noch keinen echten
    Run (sonst würde sie schon als Strategie-Eintrag dargestellt) — es gibt
    also nie ein meta.json, das mitgezogen werden müsste. Retiring einer
    bereits gecodeten/gelaufenen Strategie läuft weiterhin über die
    bestehende STATUS-Dropdown in wallet.py (einzige Schreibstelle für
    STRATEGY_STATUSES, siehe dortiger Kommentar)."""
    board = load_board()
    card = next((c for c in board.get("cards", []) if c.get("id") == card_id), None)
    if card is None:
        return False
    card["retired"] = True
    save_board(board)
    return True


# ── Callbacks ───────────────────────────────────────────────────────────────

def register_lifecycle_callbacks(app: Dash, strats: "dict | None" = None) -> None:

    # Modal-Toggle + Speichern einer neuen Hypothese leben in
    # src/view/tabs/research.py::register_research_callbacks (siehe
    # hypothesis_sidebar_header() — RESEARCH ist der Funnel-Einstieg).

    # ── Hypothese verwerfen ("🗑 Verwerfen") — einzige manuelle Transition ───
    @app.callback(
        Output("v3-res-board-refresh", "data", allow_duplicate=True),
        Input({"type": "v3-res-retire", "id": ALL}, "n_clicks"),
        State("v3-res-board-refresh", "data"),
        prevent_initial_call=True,
    )
    def _retire(n_clicks_list, tick):
        trig = callback_context.triggered_id
        if not is_real_click(n_clicks_list, trig):
            return no_update
        _retire_card(trig.get("id"))
        return (tick or 0) + 1

    # ── Hypothese löschen: Klick auf "×" → Bestätigungsdialog ────────────────
    @app.callback(
        Output("v3-res-card-pending-delete",   "data"),
        Output("v3-res-card-confirm-delete",   "displayed"),
        Input({"type": "v3-res-card-delete", "id": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _ask_delete_card(n_clicks_list):
        trig = callback_context.triggered_id
        if not is_real_click(n_clicks_list, trig):
            return no_update, no_update
        return trig.get("id"), True

    # ── Hypothese löschen: Dialog bestätigt → Karte aus Board entfernen ──────
    @app.callback(
        Output("v3-res-board-refresh", "data", allow_duplicate=True),
        Input("v3-res-card-confirm-delete", "submit_n_clicks"),
        State("v3-res-card-pending-delete", "data"),
        State("v3-res-board-refresh", "data"),
        prevent_initial_call=True,
    )
    def _delete_card(_n, card_id, tick):
        if not card_id:
            return no_update
        board = load_board()
        board["cards"] = [c for c in board["cards"] if c["id"] != card_id]
        save_board(board)
        return (tick or 0) + 1

    # ── Hypothese → Strategie coden: Editor-Datei + config.yaml-Eintrag ──────
    # Nur auf Karten mit ≥1 PASS-Signal sichtbar (siehe _render_hypothesis_
    # entry). Schließt Schritt 1+2 des sonst manuellen 3-Schritt-Flows
    # (Editor-Datei anlegen + config.yaml von Hand erweitern) zu einem Klick
    # zusammen — active bleibt False, class_name/assets/session muss der
    # Mensch noch ausfüllen.
    @app.callback(
        Output("v3-editor-file",       "data", allow_duplicate=True),
        Output("v3-active-tab",        "data", allow_duplicate=True),
        Output("v3-mode",              "data", allow_duplicate=True),
        Output("v3-dev-files-refresh", "data", allow_duplicate=True),
        Input({"type": "v3-res-code-strategy", "id": ALL}, "n_clicks"),
        State("v3-dev-files-refresh", "data"),
        prevent_initial_call=True,
    )
    def _code_strategy_from_hypothesis(n_clicks_list, refresh_count):
        trig = callback_context.triggered_id
        if not is_real_click(n_clicks_list, trig):
            return no_update, no_update, no_update, no_update
        final_name = _code_strategy_from_card(trig.get("id"))
        if final_name is None:
            return no_update, no_update, no_update, no_update
        return final_name, "editor", "dev", (refresh_count or 0) + 1

    # Re-render main content when board mutates
    @app.callback(
        Output("v3-main-content", "children", allow_duplicate=True),
        Input("v3-res-board-refresh", "data"),
        State("v3-mode",       "data"),
        State("v3-active-tab", "data"),
        prevent_initial_call=True,
    )
    def _refresh_after_board_change(_tick, mode, tab):
        if mode == "lifecycle" and tab == "board":
            return lifecycle_layout(strats)
        return no_update
