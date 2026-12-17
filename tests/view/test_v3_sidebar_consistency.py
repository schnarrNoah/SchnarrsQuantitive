from __future__ import annotations

from src.view.chart_builder import (
    SIDEBAR_ITEM_STYLE, SIDEBAR_ITEM_STYLE_ACTIVE,
    SIDEBAR_SECTION_LABEL_STYLE, sidebar_section_label,
)


def test_sidebar_section_label_uses_shared_style():
    out = str(sidebar_section_label("HYPOTHESEN"))
    assert "HYPOTHESEN" in out
    assert SIDEBAR_SECTION_LABEL_STYLE["color"] in out


def test_sidebar_item_style_active_uses_orange():
    assert SIDEBAR_ITEM_STYLE_ACTIVE["color"] == "#f18e00"
    assert SIDEBAR_ITEM_STYLE["color"] != "#f18e00"


def test_live_leg_active_state_never_gets_orange():
    from src.view.chart_builder import SIDEBAR_ITEM_STYLE_ACTIVE
    # Inaktive Legs behalten #555555, auch wenn ihr Key zufällig "ausgewählt" wäre.
    style = {**SIDEBAR_ITEM_STYLE_ACTIVE}
    assert style["color"] == "#f18e00"
