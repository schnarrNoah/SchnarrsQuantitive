"""Smoke test: v3 layout renders without error and exposes required IDs."""
from __future__ import annotations

import pytest
from dash import html


def _collect_ids(component, found: set[str]) -> None:
    """Recursively collect all string component IDs from a Dash component tree."""
    if hasattr(component, "id") and isinstance(component.id, str):
        found.add(component.id)
    children = getattr(component, "children", None)
    if children is None:
        return
    if isinstance(children, (list, tuple)):
        for child in children:
            _collect_ids(child, found)
    elif hasattr(children, "id") or hasattr(children, "children"):
        _collect_ids(children, found)


def test_v3_layout_smoke():
    """VisualizerV3()._layout() returns a Div and contains all required top-level IDs."""
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3()
    layout = v._layout()

    assert isinstance(layout, html.Div), "layout must be html.Div"

    ids: set[str] = set()
    _collect_ids(layout, ids)

    required = {
        "v3-mode",
        "v3-active-tab",
        "v3-editor-file",
        "v3-dev-files-refresh",
        "v3-scan-running",
        "v3-banner",
        "v3-sidebar",
        "v3-sidebar-content",
        "v3-sidebar-collapse",
        "v3-tab-strip",
        "v3-main-content",
        "v3-mode-research",
        "v3-mode-dev",
        "v3-mode-portfolio",
        "v3-docs-open",
        "v3-docs-panel",
        "v3-selected-strategy",
        "v3-res-poll",
    }

    missing = required - ids
    assert not missing, f"Missing component IDs: {sorted(missing)}"


def test_v3_build_app_smoke():
    """VisualizerV3()._build_app() returns a Dash app without raising."""
    from dash import Dash
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3()
    app = v._build_app()

    assert isinstance(app, Dash), "_build_app must return a Dash instance"
