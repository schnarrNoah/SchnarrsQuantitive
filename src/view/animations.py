"""
animations.py — UI-Animationen für WebViewer V2.

Wird in WebViewerV2.show() via register_animations(app) eingebunden.

  register_animations(app)
    ├─ _register_surface_rotation   — 3D-Chart dreht sich langsam, pausiert bei Interaktion
    └─ _register_tab_wipe           — Tab-Inhalte wischen beim Switch von links nach rechts ein
"""

from __future__ import annotations

from dash import Output, Input


# ── 3D Surface Auto-Rotation ──────────────────────────────────────────────────

_ROTATION_JS = """
function(_tab) {
    if (window._surface3dStarted) return window.dash_clientside.no_update;
    window._surface3dStarted = true;
    var listenerAdded = false;

    window.setInterval(function() {
        /* 30s Pause nach Benutzer-Interaktion */
        if (window._surface3dLastTouch &&
            Date.now() - window._surface3dLastTouch < 30000) return;

        var wrapper = document.getElementById('surface3d-graph');
        if (!wrapper) { listenerAdded = false; return; }

        /* Listener einmalig pro DOM-Element binden */
        if (!listenerAdded) {
            listenerAdded = true;
            var pause = function() { window._surface3dLastTouch = Date.now(); };
            wrapper.addEventListener('mousedown',  pause);
            wrapper.addEventListener('touchstart', pause);
        }

        /* Public Plotly-API statt _fullLayout (intern, breaking-change-prone) */
        var el = wrapper.querySelector('.js-plotly-plot') || wrapper;
        if (!el || !el.layout) return;
        var scene = el.layout.scene;
        if (!scene || !scene.camera || !scene.camera.eye) return;

        /* Kamerawinkel lesen, Step addieren → nahtloser Resume nach manueller Drehung */
        var eye = scene.camera.eye;
        var cur = Math.atan2(eye.y, eye.x);
        var nxt = cur + 0.7 * Math.PI / 180;
        var r   = Math.sqrt(eye.x * eye.x + eye.y * eye.y) || 2.2;

        try {
            Plotly.relayout(el, {
                'scene.camera.eye.x': r * Math.cos(nxt),
                'scene.camera.eye.y': r * Math.sin(nxt),
                'scene.camera.eye.z': eye.z || 0.8
            });
        } catch(e) {}
    }, 50);
    return window.dash_clientside.no_update;
}
"""


# ── Registrierung ─────────────────────────────────────────────────────────────
# Chart-Linien-Animation läuft über assets/chart_draw.js (MutationObserver),
# kein Dash-Callback nötig.

def register_animations(app) -> None:
    """Alle UI-Animationen für WebViewer V2 registrieren."""
    _register_surface_rotation(app)


def _register_surface_rotation(app) -> None:
    app.clientside_callback(
        _ROTATION_JS,
        Output("surface3d-init", "disabled"),
        Input("surface3d-init", "n_intervals"),
    )
