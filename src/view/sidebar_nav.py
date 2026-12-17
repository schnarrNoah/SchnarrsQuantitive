"""Guard gegen Spurious-Fires von Pattern-Matching-(ALL)-Callbacks, plus die
gemeinsame Sticky-Tab-Regel für Sidebar-Klicks (PORTFOLIO/DEV/RESEARCH/
LIVE) — extrahiert, nachdem der Guard in zwei von fünf fast identischen
Callbacks in webviewer_v3.py/live.py gefehlt hatte (_open_dev_file,
_tab_click): Dash feuert Pattern-Matching-(ALL)-Callbacks nicht nur bei
echten Klicks, sondern auch wenn neue Buttons eingefügt werden (Sidebar-
Rebuild bei Moduswechsel, Tab-Strip-Rebuild bei jedem Tab-/Moduswechsel —
alle n_clicks=0). Ohne Guard wählt das automatisch den erstbesten Button
aus und überspringt den SCS-Platzhalter, auch für Tabs, die (anders als
EDITOR/CHART) kein zweites Gate über einen Auswahl-Store haben (RESEARCH-
Tabs, LIVE ANALYSE/TRADES, DEV CONFIG). Leeres Modul ohne Projekt-Imports,
damit sowohl webviewer_v3.py als auch live.py (die nicht von
webviewer_v3.py importieren darf) es nutzen können.
"""
from __future__ import annotations


def is_real_click(n_clicks_list: list, triggered_id) -> bool:
    """False bei einem strukturellen Pattern-Matching-Fire (Button gerade
    erst eingefügt, kein n_clicks > 0) oder wenn triggered_id keine
    Pattern-Matching-ID ist."""
    if not any(n for n in (n_clicks_list or []) if n):
        return False
    return isinstance(triggered_id, dict)


def resolve_sidebar_click(
    *,
    n_clicks_list: list,
    triggered_id,
    active_tab: "str | None",
    mode_tab_ids: set,
    home_tab: str,
    is_selected=None,
):
    """Erster Klick aus dem Placeholder-Zustand → home_tab. Ist bereits ein
    Tab des Modus aktiv, bleibt er stehen (sticky).

    `is_selected` (optional): callable(triggered_id) -> bool, das der
    Aufrufer übergibt um zu prüfen, ob der geklickte Eintrag bereits die
    aktuelle Auswahl ist (z.B. `lambda t: t["name"] == current_file`).
    Trifft das zu, gilt der Klick als Abwählen: `triggered_id` im
    Rückgabe-Tupel wird durch `None` ersetzt (der Aufrufer setzt seinen
    Auswahl-Store dann auf `None`), `new_tab` bleibt unverändert (sticky —
    Abwählen navigiert nicht weg). Ohne `is_selected` (Standard) unverändertes
    Verhalten wie zuvor: jeder echte Klick liefert triggered_id zurück.

    Returns None bei einem Spurious-Fire (siehe is_real_click) — der
    Aufrufer soll dann no_update für alle Outputs zurückgeben. Sonst
    (triggered_id_or_none, new_tab)."""
    if not is_real_click(n_clicks_list, triggered_id):
        return None
    new_tab = active_tab if active_tab in mode_tab_ids else home_tab
    if is_selected is not None and is_selected(triggered_id):
        return None, new_tab
    return triggered_id, new_tab
