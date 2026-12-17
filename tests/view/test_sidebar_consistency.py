"""
Sidebar-Vereinheitlichung (2026-07-21, revidiert 2026-07-24): ein gemeinsamer
Header-/Item-Stil für DEV/RESEARCH/LIVE/PORTFOLIO statt vier verschiedener
Implementierungen, plus eine sinnvolle Default-Sortierung (PORTFOLIO nach
Status-Rang, LIVE nach Asset).

Die Lebenszyklus-Status-Farbpunkte (sidebar_status_dot) und die WALLET-
Sonderoptik (sidebar_header_button) wurden am 2026-07-24 wieder entfernt:
die Punkte wirkten in PORTFOLIO/LIVE wie eine unmotivierte Aufzählung,
WALLET ist jetzt ein ganz normaler Sidebar-Eintrag (nur an erster Stelle).
strategy_status_by_base_name() war ausschließlich für diese Punkte da und
ist mit ihnen zusammen entfallen.
"""
from __future__ import annotations

import pytest


# ── sidebar_header_with_add ───────────────────────────────────────────────────

def test_sidebar_header_with_add_matches_section_label_typography():
    from src.view.chart_builder import (
        sidebar_header_with_add, SIDEBAR_SECTION_LABEL_STYLE,
    )
    header = sidebar_header_with_add("HYPOTHESEN", button_id="v3-res-new-card")
    assert header.style["fontSize"] == SIDEBAR_SECTION_LABEL_STYLE["fontSize"]
    assert header.style["letterSpacing"] == SIDEBAR_SECTION_LABEL_STYLE["letterSpacing"]
    assert header.style["color"] == SIDEBAR_SECTION_LABEL_STYLE["color"]


def test_sidebar_header_with_add_button_has_given_id():
    from src.view.chart_builder import sidebar_header_with_add
    header = sidebar_header_with_add("STRATEGIES", button_id="v3-dev-new-btn")
    btn = header.children[1]
    assert btn.id == "v3-dev-new-btn"
    assert btn.children == "+"
    assert btn.n_clicks == 0


# ── build_sidebar(): Status-Sortierung ────────────────────────────────────────

def _sidebar_item_labels(items) -> list:
    """Extrahiert die Strategie-Labels aus build_sidebar()'s Item-Liste —
    Button für Einzelstrategien, Div[Button, Div] für Gruppen mit Legs.
    Überspringt WALLET/COMPARE."""
    from dash import html
    labels = []
    for item in items:
        if isinstance(item, html.Button):
            btn = item
        elif isinstance(item, html.Div):
            btn = item.children[0]
        else:
            continue
        btn_id = getattr(btn, "id", None) or {}
        if not isinstance(btn_id, dict) or btn_id.get("name") in ("wallet", "compare"):
            continue
        labels.append(btn.children)
    return labels


def test_build_sidebar_sorts_by_status_rank_deployed_first():
    from src.view.chart_builder import ChartBuilder
    strats = [
        {"name": "Candidate Strat", "role": "superstrat", "status": "candidate"},
        {"name": "Deployed Strat", "role": "superstrat", "status": "deployed"},
        {"name": "Paper Strat", "role": "superstrat", "status": "paper"},
    ]
    sidebar = ChartBuilder(strats).build_sidebar(show_compare_button=False,
                                                 show_wallet_button=True)
    labels = _sidebar_item_labels(sidebar.children)
    assert labels == ["Deployed Strat", "Paper Strat", "Candidate Strat"]


def test_build_sidebar_wallet_is_plain_item_first_in_list():
    """WALLET bekommt keine Sonderoptik mehr — ein ganz normaler
    Sidebar-Eintrag, nur an erster Stelle der Liste."""
    from src.view.chart_builder import ChartBuilder, SIDEBAR_ITEM_STYLE
    sidebar = ChartBuilder([{"name": "Alpha", "role": "superstrat", "status": "paper"}]) \
        .build_sidebar(show_compare_button=False, show_wallet_button=True)
    wallet_btn = sidebar.children[0]
    assert wallet_btn.children == "WALLET"
    assert wallet_btn.style == SIDEBAR_ITEM_STYLE
    assert "aabbcc" not in str(wallet_btn.style.get("color", ""))


# ── _toggle_sidebar_folder: Label bleibt beim Auf-/Zuklappen erhalten ─────────

def _triggered(comp_id: dict):
    """Context-Manager: setzt dash.callback_context.triggered_id — Vorbild
    in tests/view/test_v3_sidebar_tab_navigation.py."""
    import json
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    class _Ctx:
        def __enter__(self):
            prop_id = json.dumps(comp_id, sort_keys=True, separators=(",", ":")) + ".n_clicks"
            self._token = context_value.set(AttributeDict(
                triggered_inputs=[{"prop_id": prop_id}]))
            return self

        def __exit__(self, *exc):
            context_value.reset(self._token)

    return _Ctx()


def test_toggle_sidebar_folder_preserves_label():
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = {
        "Momentum [BTCUSDT]": {"name": "Momentum [BTCUSDT]", "role": "leg", "status": "paper"},
        "Momentum": {"name": "Momentum", "role": "superstrat", "status": "deployed"},
    }
    app = v._build_app()
    key = next(k for k in app.callback_map
              if 'sidebar-folder"' in k and ".children" in k)
    toggle = app.callback_map[key]["callback"].__wrapped__

    with _triggered({"type": "sidebar-folder", "name": "Momentum"}):
        _style, label = toggle(1, None)  # zuklappen -> aufklappen

    assert label == "Momentum"
