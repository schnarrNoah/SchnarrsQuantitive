from __future__ import annotations

from dash import no_update

from src.view.webviewer_v3 import _HOME_TAB, _MODE_TABS


def test_home_tab_covers_all_modes():
    assert set(_HOME_TAB.keys()) == set(_MODE_TABS.keys())


def test_home_tab_values_are_real_tabs_of_their_mode():
    for mode, home in _HOME_TAB.items():
        tab_ids = {tab_id for _, tab_id in _MODE_TABS[mode]}
        assert home in tab_ids


def test_home_tab_exact_values():
    assert _HOME_TAB == {
        "research": "scanner", "dev": "editor",
        "portfolio": "analyse", "live": "chart", "deployed": "overview",
        "lifecycle": "board",
    }


def test_research_card_callback_registered():
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = {}
    app = v._build_app()
    # Check that the research card callback is registered by looking for a
    # callback with v3-active-tab output and v3-res-card input
    found = False
    for key, value in app.callback_map.items():
        if "v3-active-tab" not in str(key):
            continue
        inputs = value.get("inputs", [])
        if any("v3-res-card" in str(inp.get("id", "")) for inp in inputs):
            found = True
            break
    assert found, "Research-Karten-Klick-Callback fehlt"


def test_all_modes_start_with_no_active_tab():
    """App-Start / Moduswechsel dürfen NIE automatisch auf einen Tab
    springen — nur ein Sidebar-Klick darf das (siehe die drei
    _select_*-Callback-Tests weiter unten)."""
    from src.view.webviewer_v3 import _DEFAULT_TAB
    assert _DEFAULT_TAB == {"research": None, "dev": None, "portfolio": None,
                            "live": None, "deployed": None, "lifecycle": None}


def test_render_main_shows_placeholder_for_every_mode_without_tab():
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = {}
    app = v._build_app()
    key = [k for k in app.callback_map if "v3-main-content.children" in k][0]
    render_main = app.callback_map[key]["callback"].__wrapped__
    for mode in ("research", "dev", "portfolio", "live"):
        out = str(render_main(mode, None, None))
        assert "scs-placeholder" in out, f"Placeholder fehlt für Modus {mode}"


# ── Sticky/Home-Regel — echte Callbacks (portfolio/dev/research) ───────────
#
# Mirrors the fixed pattern from tests/view/test_v3_live_tab.py
# (_select_leg): app.callback_map-Keys werden aus den Output-IDs gebaut,
# nicht aus den (Pattern-Matching-)Input-IDs. Für jeden Callback wählen wir
# daher einen Output, der ausschließlich von diesem einen Callback bedient
# wird, um ihn eindeutig zu finden. callback_context.triggered_id wird über
# dash._callback_context.context_value gesetzt, damit die echten Guards in
# den Callbacks (z. B. "trig.get('name') not in strats") tatsächlich
# durchlaufen werden.

def _triggered(comp_id: dict):
    """Context-Manager: setzt dash.callback_context.triggered_id auf eine
    Pattern-Matching-ID, wie sie ein echter Sidebar-Klick liefert."""
    import json

    class _Ctx:
        def __enter__(self):
            from dash._callback_context import context_value
            from dash._utils import AttributeDict
            prop_id = json.dumps(comp_id, sort_keys=True, separators=(",", ":")) + ".n_clicks"
            self._token = context_value.set(AttributeDict(
                triggered_inputs=[{"prop_id": prop_id}]
            ))
            return self

        def __exit__(self, *exc):
            from dash._callback_context import context_value
            context_value.reset(self._token)

    return _Ctx()


def _build_v3_app(strats: dict):
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = strats
    return v._build_app()


def _callback_by_output(app, *, output_substring: str):
    """Findet einen Callback eindeutig über einen Output-Marker.

    app.callback_map-Keys werden aus den Output-IDs gebaut — ein
    Input-Substring (z. B. "sidebar-item") taucht dort nie auf. Siehe
    test_v3_live_tab.py::_select_leg_fn für das Vorbild dieses Musters.
    """
    key = next(k for k in app.callback_map if output_substring in k)
    return app.callback_map[key]["callback"].__wrapped__


# ── PORTFOLIO: _select_sidebar_strategy ─────────────────────────────────────

def _select_sidebar_strategy_fn(app):
    # "v3-selected-strategy" is a real Output of _select_sidebar_strategy
    # (no allow_duplicate on that one). Other callbacks (_apply_url) also
    # write "v3-selected-strategy" but always as their *third* Output, which
    # Dash suffixes with a content hash ("@...") right after the id --
    # anchoring on "...v3-selected-strategy.data..." (no hash immediately
    # after) disambiguates _select_sidebar_strategy's own key, whose first
    # Output is exactly this one.
    return _callback_by_output(app, output_substring="..v3-selected-strategy.data...")


def test_select_sidebar_strategy_lands_on_home_tab_from_placeholder():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _select_sidebar_strategy_fn(app)
    with _triggered({"type": "sidebar-item", "name": "Alpha"}):
        selected, new_tab = fn([1], None, None)
    assert selected == "Alpha"
    assert new_tab == "analyse"


def test_select_sidebar_strategy_stays_on_current_portfolio_tab():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _select_sidebar_strategy_fn(app)
    with _triggered({"type": "sidebar-item", "name": "Alpha"}):
        selected, new_tab = fn([1], "trades", None)
    assert selected == "Alpha"
    assert new_tab == "trades"


def test_select_sidebar_wallet_clears_selection_and_sets_tab():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _select_sidebar_strategy_fn(app)
    with _triggered({"type": "sidebar-item", "name": "wallet"}):
        selected, new_tab = fn([1], "analyse", "Alpha")
    assert selected is None
    assert new_tab == "wallet"


def test_select_sidebar_strategy_from_wallet_lands_on_analyse():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _select_sidebar_strategy_fn(app)
    with _triggered({"type": "sidebar-item", "name": "Alpha"}):
        selected, new_tab = fn([1], "wallet", None)
    assert selected == "Alpha"
    assert new_tab == "analyse"


def test_select_sidebar_strategy_click_on_already_selected_deselects():
    """Erneuter Klick auf die bereits ausgewählte Strategie -> abwählen
    (None), Tab bleibt sticky stehen (zurück zum SCS-Platzhalter im
    Content, aber kein Tab-Wechsel)."""
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _select_sidebar_strategy_fn(app)
    with _triggered({"type": "sidebar-item", "name": "Alpha"}):
        selected, new_tab = fn([1], "trades", "Alpha")
    assert selected is None
    assert new_tab == "trades"


# ── DEV: _open_dev_file ──────────────────────────────────────────────────────

def _open_dev_file_fn(app):
    # Output("v3-editor-file", "data", allow_duplicate=True) is unique to
    # _open_dev_file.
    return _callback_by_output(app, output_substring="v3-editor-file.data")


def test_open_dev_file_lands_on_home_tab_from_placeholder():
    app = _build_v3_app({})
    fn = _open_dev_file_fn(app)
    with _triggered({"type": "v3-dev-file", "name": "strategy_foo.py"}):
        selected_file, new_tab = fn([1], None, None)
    assert selected_file == "strategy_foo.py"
    assert new_tab == "editor"


def test_open_dev_file_stays_on_current_dev_tab():
    app = _build_v3_app({})
    fn = _open_dev_file_fn(app)
    with _triggered({"type": "v3-dev-file", "name": "strategy_foo.py"}):
        selected_file, new_tab = fn([1], "config", None)
    assert selected_file == "strategy_foo.py"
    assert new_tab == "config"


def test_open_dev_file_ignores_spurious_trigger_from_fresh_buttons():
    """Pattern-Matching-Inputs (ALL) feuern nicht nur bei echten Klicks,
    sondern auch wenn die Sidebar neue v3-dev-file-Buttons einfügt (Modus-
    wechsel nach DEV rendert die Dateiliste frisch, alle n_clicks=0/None).
    Ohne Guard wählt das den erstbesten Button automatisch aus und
    überspringt den SCS-Platzhalter — genau der vom User gemeldete Bug.
    _select_sidebar_strategy/_select_leg/_select_research_card haben diesen
    Guard bereits, _open_dev_file hatte ihn nicht."""
    app = _build_v3_app({})
    fn = _open_dev_file_fn(app)
    with _triggered({"type": "v3-dev-file", "name": "strategy_foo.py"}):
        selected_file, new_tab = fn([None, 0, None], None, None)
    assert selected_file is no_update
    assert new_tab is no_update


def test_open_dev_file_click_on_already_open_file_deselects():
    """Erneuter Klick auf die bereits geöffnete Datei -> abwählen (None),
    Tab bleibt sticky stehen (zurück zum SCS-Platzhalter im Content)."""
    app = _build_v3_app({})
    fn = _open_dev_file_fn(app)
    with _triggered({"type": "v3-dev-file", "name": "strategy_foo.py"}):
        selected_file, new_tab = fn([1], "config", "strategy_foo.py")
    assert selected_file is None
    assert new_tab == "config"


# ── DEV: _render_main muss den Datei-Inhalt direkt einbetten ────────────────
#
# _open_dev_file setzt v3-editor-file UND v3-active-tab immer explizit (auch
# wenn der Tab-Wert unverändert bleibt, siehe Test oben) — dadurch feuert
# _render_main bei JEDEM Datei-Klick neu und baut editor_layout() neu auf.
# editor.py's load_file-Callback (Input v3-editor-file) läuft parallel dazu.
# Baut _render_main die Ace-Editor-Komponente ohne den aktuellen Datei-
# Inhalt neu auf (nur der hartkodierte Platzhaltertext), überschreibt dieser
# Rebuild das Ergebnis von load_file im Browser — die Strategie "lädt nicht".

def _render_main_fn(app):
    key = next(k for k in app.callback_map if "v3-main-content.children" in k)
    return app.callback_map[key]["callback"].__wrapped__


def test_render_main_embeds_selected_file_content_in_editor(monkeypatch):
    import src.view.tabs.editor as editor_mod
    monkeypatch.setattr(editor_mod, "read_strategy_file",
                         lambda name: f"# Inhalt von {name}")

    app = _build_v3_app({})
    fn = _render_main_fn(app)
    out = str(fn("dev", "editor", None, "strategy_foo.py", None))
    assert "# Inhalt von strategy_foo.py" in out


# ── LIVE: _render_main muss dasselbe Muster für das Symbol-Dropdown zeigen ──
#
# Gleicher Bug wie bei DEV: _select_leg (live.py) setzt v3-active-tab immer
# explizit, auch wenn der Tab unverändert bleibt (sticky). Ein zweites Leg
# bei bereits aktivem CHART-Tab würde also _render_main erneut feuern. Ohne
# Cache-Key pro Ticker läge in layout_cache["live"] noch der ERSTE Ticker
# und würde v3-live-symbol beim Re-Render auf den falschen Wert zurücksetzen.

def test_render_main_embeds_selected_leg_ticker_in_live_chart():
    app = _build_v3_app({})
    fn = _render_main_fn(app)
    leg = {"strategy": "AAA_Trade", "ticker": "ETHUSDT"}
    out = str(fn("live", "chart", None, None, leg))
    assert "id='v3-live-symbol'" in out
    assert "value='ETHUSDT'" in out


def test_render_main_caches_live_layout_per_ticker_not_globally():
    """Zwei verschiedene Legs (unterschiedliche Ticker) dürfen sich nicht
    denselben Cache-Eintrag teilen — sonst gewinnt immer der zuerst
    angeklickte Ticker."""
    app = _build_v3_app({})
    fn = _render_main_fn(app)
    leg_a = {"strategy": "AAA_Trade", "ticker": "BTCUSDT"}
    leg_b = {"strategy": "BBB_Trade", "ticker": "ETHUSDT"}
    out_a = str(fn("live", "chart", None, None, leg_a))
    out_b = str(fn("live", "chart", None, None, leg_b))
    assert "value='BTCUSDT'" in out_a
    assert "value='ETHUSDT'" in out_b


# ── RESEARCH: _select_research_card ──────────────────────────────────────────

def _select_research_card_fn(app):
    # _select_research_card is the only callback whose Output is
    # "v3-active-tab" combined with a "v3-res-card" Input — but callback_map
    # keys are built from Outputs only, and "v3-active-tab.data" is shared
    # by several callbacks (allow_duplicate=True). We disambiguate by
    # checking the registered Input ids, same approach as
    # test_research_card_callback_registered above.
    for key, value in app.callback_map.items():
        if "v3-active-tab" not in key:
            continue
        inputs = value.get("inputs", [])
        if any("v3-res-card" in str(inp.get("id", "")) for inp in inputs):
            return value["callback"].__wrapped__
    raise AssertionError("Research-Karten-Klick-Callback fehlt")


def test_select_research_card_lands_on_home_tab_from_placeholder():
    app = _build_v3_app({})
    fn = _select_research_card_fn(app)
    with _triggered({"type": "v3-res-card", "id": "hyp-1"}):
        selected, new_tab = fn([1], None, None)
    assert selected == "hyp-1"
    assert new_tab == "scanner"


def test_select_research_card_stays_on_current_research_tab():
    app = _build_v3_app({})
    fn = _select_research_card_fn(app)
    with _triggered({"type": "v3-res-card", "id": "hyp-1"}):
        selected, new_tab = fn([1], "scanner", None)
    assert selected == "hyp-1"
    assert new_tab == "scanner"


def test_select_research_card_click_on_already_selected_deselects():
    """Erneuter Klick auf die bereits gewählte Hypothese -> abwählen (None),
    Tab bleibt sticky stehen."""
    app = _build_v3_app({})
    fn = _select_research_card_fn(app)
    with _triggered({"type": "v3-res-card", "id": "hyp-1"}):
        selected, new_tab = fn([1], "scanner", "hyp-1")
    assert selected is None
    assert new_tab == "scanner"




# ── PORTFOLIO: _render_tabs (WALLET ist kein Top-Tab mehr) ─────────────────

def _render_tabs_fn(app):
    # "v3-tab-strip.children" ist ein einzigartiger Output — nur
    # _render_tabs schreibt dorthin.
    return app.callback_map["v3-tab-strip.children"]["callback"].__wrapped__


def test_render_tabs_empty_when_wallet_active():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _render_tabs_fn(app)
    assert fn("portfolio", "wallet") == []


def test_render_tabs_never_shows_wallet_button():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _render_tabs_fn(app)
    out = str(fn("portfolio", "analyse"))
    assert "WALLET" not in out
    assert "ANALYSE" in out
    assert "TRADES" in out


# ── PORTFOLIO: _highlight_sidebar_item ──────────────────────────────────────

def _with_outputs_list(ids: list):
    """Context-Manager: setzt dash.callback_context.outputs_list, wie es
    ein echtes Pattern-Matching-Output (ALL) zur Laufzeit liefert."""
    class _Ctx:
        def __enter__(self):
            from dash._callback_context import context_value
            from dash._utils import AttributeDict
            self._token = context_value.set(AttributeDict(
                outputs_list=[{"id": comp_id} for comp_id in ids]
            ))
            return self

        def __exit__(self, *exc):
            from dash._callback_context import context_value
            context_value.reset(self._token)

    return _Ctx()


def _highlight_sidebar_item_fn(app):
    # Einzige Output-Signatur, die "sidebar-item" enthält (Pattern-Matching
    # ALL-Output der Highlight-Callback).
    return _callback_by_output(app, output_substring="sidebar-item")


def test_highlight_sidebar_wallet_active_when_tab_is_wallet():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _highlight_sidebar_item_fn(app)
    ids = [{"type": "sidebar-item", "name": "wallet"},
           {"type": "sidebar-item", "name": "Alpha"}]
    with _with_outputs_list(ids):
        wallet_style, alpha_style = fn(None, "wallet")
    assert wallet_style["color"] == "#f18e00"
    assert alpha_style["color"] != "#f18e00"


def test_highlight_sidebar_strategy_active_when_selected():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _highlight_sidebar_item_fn(app)
    ids = [{"type": "sidebar-item", "name": "wallet"},
           {"type": "sidebar-item", "name": "Alpha"}]
    with _with_outputs_list(ids):
        wallet_style, alpha_style = fn("Alpha", "analyse")
    assert wallet_style["color"] != "#f18e00"
    assert alpha_style["color"] == "#f18e00"


# ── Top-Tab-Strip: _tab_click ────────────────────────────────────────────────
#
# Der eigentliche Root-Cause hinter "SCS erscheint nicht in RESEARCH/LIVE":
# _render_tabs baut den Tab-Streifen (HYPOTHESEN/SCANNER/REGISTRY etc.) bei
# JEDEM Moduswechsel frisch — neue {"type":"v3-tab-btn",...}-Buttons mit
# n_clicks=0. _tab_click hatte (wie vorher _open_dev_file) keinen Guard
# gegen diesen strukturellen Spurious-Fire und sprang deshalb sofort auf
# einen Tab, ohne dass irgendwer geklickt hat — EDITOR/CHART überleben das
# nur, weil sie zusätzlich auf editor_file/live_selected_leg gaten; die
# RESEARCH-Tabs (board/scanner/registry) und LIVE ANALYSE/TRADES haben kein
# zweites Gate und zeigten den Klick-Ziel-Tab sofort statt des Platzhalters.

def _tab_click_fn(app):
    # "v3-active-tab.data" ist ein von mehreren Callbacks geteilter
    # (allow_duplicate) Output — eindeutig identifizierbar über das
    # v3-tab-btn-Pattern-Matching-Input, das nur _tab_click registriert.
    for key, value in app.callback_map.items():
        if "v3-active-tab" not in key:
            continue
        inputs = value.get("inputs", [])
        if any("v3-tab-btn" in str(inp.get("id", "")) for inp in inputs):
            return value["callback"].__wrapped__
    raise AssertionError("_tab_click-Callback fehlt")


def test_tab_click_ignores_spurious_fire_from_freshly_rendered_strip():
    app = _build_v3_app({})
    fn = _tab_click_fn(app)
    with _triggered({"type": "v3-tab-btn", "tab": "board"}):
        result = fn([None, 0, None])
    assert result is no_update


def test_tab_click_navigates_on_real_click():
    app = _build_v3_app({})
    fn = _tab_click_fn(app)
    with _triggered({"type": "v3-tab-btn", "tab": "board"}):
        result = fn([1, 0, 0])
    assert result == "board"
