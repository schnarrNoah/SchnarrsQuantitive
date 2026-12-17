"""resolve_sidebar_click() — gemeinsame Sticky-Tab-Regel für Sidebar-Klicks,
extrahiert aus _select_sidebar_strategy/_open_dev_file/_select_research_card
(webviewer_v3.py) und _select_leg (live.py). Siehe src/view/sidebar_nav.py."""
from __future__ import annotations

from src.view.sidebar_nav import resolve_sidebar_click


def test_ignores_fire_with_no_real_click():
    """Alle n_clicks None/0 -> Pattern-Matching-Insert, kein echter Klick."""
    result = resolve_sidebar_click(
        n_clicks_list=[None, 0, None], triggered_id={"type": "x", "name": "a"},
        active_tab=None, mode_tab_ids={"editor", "config"}, home_tab="editor")
    assert result is None


def test_ignores_non_pattern_matching_trigger():
    result = resolve_sidebar_click(
        n_clicks_list=[1], triggered_id="v3-some-button",
        active_tab=None, mode_tab_ids={"editor", "config"}, home_tab="editor")
    assert result is None


def test_real_click_from_placeholder_lands_on_home_tab():
    trig = {"type": "v3-dev-file", "name": "strat.py"}
    result = resolve_sidebar_click(
        n_clicks_list=[1], triggered_id=trig,
        active_tab=None, mode_tab_ids={"editor", "config"}, home_tab="editor")
    assert result == (trig, "editor")


def test_real_click_stays_on_current_tab_of_same_mode():
    trig = {"type": "v3-dev-file", "name": "strat.py"}
    result = resolve_sidebar_click(
        n_clicks_list=[1], triggered_id=trig,
        active_tab="config", mode_tab_ids={"editor", "config"}, home_tab="editor")
    assert result == (trig, "config")


def test_real_click_from_other_modes_tab_lands_on_home_tab():
    trig = {"type": "v3-dev-file", "name": "strat.py"}
    result = resolve_sidebar_click(
        n_clicks_list=[1], triggered_id=trig,
        active_tab="wallet", mode_tab_ids={"editor", "config"}, home_tab="editor")
    assert result == (trig, "editor")


def test_click_on_already_selected_item_deselects():
    """is_selected=True -> triggered_id wird durch None ersetzt (Abwählen),
    new_tab bleibt trotzdem sticky berechnet."""
    trig = {"type": "v3-dev-file", "name": "strat.py"}
    result = resolve_sidebar_click(
        n_clicks_list=[1], triggered_id=trig,
        active_tab="config", mode_tab_ids={"editor", "config"}, home_tab="editor",
        is_selected=lambda t: t["name"] == "strat.py")
    assert result == (None, "config")


def test_click_on_different_item_does_not_deselect():
    """is_selected=False (anderer Eintrag bereits ausgewählt) -> normales
    Verhalten, triggered_id wird zurückgegeben."""
    trig = {"type": "v3-dev-file", "name": "strat.py"}
    result = resolve_sidebar_click(
        n_clicks_list=[1], triggered_id=trig,
        active_tab="config", mode_tab_ids={"editor", "config"}, home_tab="editor",
        is_selected=lambda t: t["name"] == "other.py")
    assert result == (trig, "config")


def test_without_is_selected_behaves_as_before():
    """Kein is_selected übergeben -> unverändertes Alt-Verhalten (Rückwärts-
    kompatibilität für Aufrufer ohne Abwähl-Unterstützung)."""
    trig = {"type": "v3-dev-file", "name": "strat.py"}
    result = resolve_sidebar_click(
        n_clicks_list=[1], triggered_id=trig,
        active_tab="config", mode_tab_ids={"editor", "config"}, home_tab="editor")
    assert result == (trig, "config")
