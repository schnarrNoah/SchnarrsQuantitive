"""Smoke tests for src/view/tabs/research.py — Scanner + Registry.

Der Hypothese-Kanban lebt seit dem vereinheitlichten Lifecycle-Modell in
src/view/tabs/lifecycle.py — siehe tests/view/test_lifecycle_tab.py."""
from __future__ import annotations

import src.research.signal_registry as sr
from src.view.tabs.research import (
    scanner_layout,
    registry_layout,
    register_research_callbacks,
)
from dash import Dash, html


def _ids(component, acc=None):
    """Sammelt rekursiv alle component-ids eines Dash-Trees.

    String-IDs landen direkt im Set, Pattern-IDs (dict) als ihr "type"-Wert —
    so lässt sich auch die Gruppen-Checklist prüfen.
    """
    acc = acc if acc is not None else set()
    cid = getattr(component, "id", None)
    if isinstance(cid, str):
        acc.add(cid)
    elif isinstance(cid, dict) and "type" in cid:
        acc.add(cid["type"])
    children = getattr(component, "children", None)
    if children is not None and not isinstance(children, (list, tuple)):
        children = [children]
    for child in children or []:
        if hasattr(child, "to_plotly_json"):
            _ids(child, acc)
    return acc


# ── Helpers ──────────────────────────────────────────────────────────────────

def _collect_ids(component, found: set) -> None:
    """Recursively collect all string component IDs from a Dash component tree."""
    if hasattr(component, "id"):
        cid = component.id
        if isinstance(cid, str):
            found.add(cid)
    children = getattr(component, "children", None)
    if children is None:
        return
    if isinstance(children, (list, tuple)):
        for child in children:
            _collect_ids(child, found)
    elif hasattr(children, "id") or hasattr(children, "children"):
        _collect_ids(children, found)


def _collect_types(component, found: set) -> None:
    """Recursively collect component type names."""
    found.add(type(component).__name__)
    children = getattr(component, "children", None)
    if children is None:
        return
    if isinstance(children, (list, tuple)):
        for child in children:
            _collect_types(child, found)
    elif hasattr(children, "children"):
        _collect_types(children, found)


# ── scanner_layout v2 ────────────────────────────────────────────────────────

def test_scanner_layout_returns_div():
    """scanner_layout returns an html.Div."""
    result = scanner_layout()
    assert isinstance(result, html.Div)


def test_scanner_layout_has_data_selection_and_templates(monkeypatch, tmp_path):
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)  # leeres Template-Verz.
    from src.view.tabs.research import scanner_layout as _scanner_layout
    ids = _ids(_scanner_layout())
    for expected in ("v3-res-scan-asset", "v3-res-scan-start-date",
                     "v3-res-scan-end-date", "v3-res-scan-preset-3m",
                     "v3-res-scan-preset-6m", "v3-res-scan-preset-12m",
                     "v3-res-scan-preset-all", "v3-res-scan-interval",
                     "v3-res-scan-cost", "v3-res-scan-alpha",
                     "v3-res-tpl-expr", "v3-res-tpl-save"):
        assert expected in ids, f"{expected} fehlt im Layout"
    assert "v3-res-scan-fsets" not in ids   # alte Feature-Set-Checkboxen weg
    assert "v3-res-scan-adhoc" not in ids   # Ad-hoc entfernt, Blöcke steuern alles


def test_preset_range_computes_from_data_end(monkeypatch, tmp_path):
    asset_dir = tmp_path / "BTCUSDT"
    asset_dir.mkdir()
    for name in ("2024-01.parquet", "2024-02.parquet", "2024-06.parquet"):
        (asset_dir / name).touch()
    from src.view.tabs.research import _preset_range
    start, end = _preset_range(data_dir=tmp_path, asset="BTCUSDT", months=3)
    assert end == "2024-06-30"
    assert start == "2024-04-01"
    start_all, end_all = _preset_range(data_dir=tmp_path, asset="BTCUSDT",
                                       months=None)   # None = ALLES
    assert (start_all, end_all) == ("2024-01-01", "2024-06-30")


def test_candidate_count_sums_variants(monkeypatch, tmp_path):
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    from src.research.signal_templates import SignalTemplate, save_template
    save_template(SignalTemplate(
        name="cvd", label="CVD {r}x", group="orderflow",
        expr="asset.cvd_imbalance(ratio={r})", params={"r": [1.5, 2.0, 2.5]},
    ))
    from src.view.tabs.research import _candidate_count
    assert _candidate_count(selected=["cvd"]) == 3
    assert _candidate_count(selected=[]) == 0


def test_scanner_layout_ignores_unknown_hypothesis():
    """Unbekannte hypothesis_id darf nicht crashen — degradiert zu 'keine
    Auswahl' (kein Banner-Highlight, keine Pre-Selection)."""
    result = scanner_layout(selected_hypothesis="does-not-exist")
    assert isinstance(result, html.Div)
    assert "HYPOTHESE: keine gewählt (ALLE)" in str(result)


def test_scanner_layout_scan_button_present():
    """SCAN STARTEN button is present in the layout."""
    layout = scanner_layout()
    assert "SCAN STARTEN" in str(layout)


def test_scanner_layout_preselects_from_hypothesis_scan_config(monkeypatch, tmp_path):
    """Eine gewählte Hypothese mit gespeichertem scan_config muss im Scanner
    genau ihre Blöcke anhaken und den Combine-Wert vorbelegen (Task: Scanner
    liest scan_config statt immer 'alle Blöcke' zu zeigen)."""
    import src.research.signal_registry as _sr_mod
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    monkeypatch.setattr(_sr_mod, "SIGNALS_DIR", tmp_path)
    sr.save_board({
        "cards": [{"id": "card-x", "label": "X", "notes": "",
                   "scan_config": {"templates": ["bullish_candle"], "combine": 2},
                   "retired": False}],
    })
    layout = scanner_layout(selected_hypothesis="card-x")
    layout_str = str(layout)
    assert "HYPOTHESE: X" in layout_str

    def _checked_template_names(node, out=None):
        out = out if out is not None else []
        if type(node).__name__ == "Checklist" and node.value:
            out.extend(node.value)
        children = getattr(node, "children", None)
        if children is not None and not isinstance(children, (list, tuple)):
            children = [children]
        for child in children or []:
            _checked_template_names(child, out)
        return out

    assert _checked_template_names(layout) == ["bullish_candle"]


def test_save_template_callback_writes_yaml(monkeypatch, tmp_path):
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    from src.view.tabs.research import _save_template_from_form
    feedback, options = _save_template_from_form(
        name="my_block", label="Block {r}", group="g",
        expr="asset.cvd_imbalance(ratio={r})", params_text="r=1.5,2.0",
    )
    # expect: "✓ 'my_block' gespeichert · 2 Varianten"
    assert feedback == "✓ 'my_block' gespeichert · 2 Varianten"
    assert (tmp_path / "my_block.yaml").exists()
    assert any(o["value"] == "my_block" for o in options)


def test_save_template_callback_single_variant(monkeypatch, tmp_path):
    """When exactly 1 variant, expect singular 'Variante'."""
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    from src.view.tabs.research import _save_template_from_form
    feedback, options = _save_template_from_form(
        name="simple", label="Simple", group="g",
        expr="asset.is_bullish()", params_text="",
    )
    # expect: "✓ 'simple' gespeichert · 1 Variante"
    assert feedback == "✓ 'simple' gespeichert · 1 Variante"
    assert (tmp_path / "simple.yaml").exists()


def test_save_template_callback_reports_error(monkeypatch, tmp_path):
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    from src.view.tabs.research import _save_template_from_form
    feedback, _ = _save_template_from_form(
        name="bad", label="B", group="g",
        expr="asset.nope()", params_text="",
    )
    assert "fehler" in feedback.lower() or "nicht" in feedback.lower()


# ── _render_block_rows ───────────────────────────────────────────────────────

def _checklists_in(children):
    """Sucht rekursiv alle Checklist-Komponenten (Block-Zeilen sind
    html.Div([Checklist, Details]) — die id sitzt eine Ebene tiefer)."""
    found = []
    for child in children:
        cid = getattr(child, "id", None)
        if isinstance(cid, dict) and cid.get("type") == "v3-res-scan-templates":
            found.append(child)
        found.extend(_checklists_in(getattr(child, "children", None) or []))
    return found


def test_render_block_rows_default_all_checked(monkeypatch, tmp_path):
    """Ohne `selected` sind alle Blöcke angehakt."""
    import src.research.signal_templates as st
    from src.research.signal_templates import SignalTemplate, save_template
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    save_template(SignalTemplate(
        name="cvd", label="CVD", group="orderflow", expr="asset.is_bullish()",
    ))
    save_template(SignalTemplate(
        name="fvg", label="FVG", group="structure", expr="asset.is_bullish()",
    ))
    from src.view.tabs.research import _render_block_rows
    children = _render_block_rows()

    checklists = _checklists_in(children)
    assert len(checklists) == 2
    names = {c.id["name"] for c in checklists}
    assert names == {"cvd", "fvg"}
    for checklist in checklists:
        assert checklist.id["type"] == "v3-res-scan-templates"
        assert checklist.value == [o["value"] for o in checklist.options]


def test_render_block_rows_respects_selection(monkeypatch, tmp_path):
    """`selected` steuert, welche Blöcke angehakt sind."""
    import src.research.signal_templates as st
    from src.research.signal_templates import SignalTemplate, save_template
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    save_template(SignalTemplate(
        name="cvd", label="CVD", group="orderflow", expr="asset.is_bullish()",
    ))
    save_template(SignalTemplate(
        name="delta", label="Delta", group="orderflow", expr="asset.is_bullish()",
    ))
    from src.view.tabs.research import _render_block_rows
    children = _render_block_rows(selected=["cvd"])

    checklists = {c.id["name"]: c for c in _checklists_in(children)}
    assert checklists["cvd"].value == ["cvd"]
    assert checklists["delta"].value == []


def test_render_block_rows_shows_expr_in_details(monkeypatch, tmp_path):
    """Der L4-Ausdruck (und ggf. Parameter) steckt im aufklappbaren Details-Block."""
    import src.research.signal_templates as st
    from src.research.signal_templates import SignalTemplate, save_template
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    save_template(SignalTemplate(
        name="cvd", label="CVD {ratio}x", group="orderflow",
        expr="asset.cvd_imbalance(ratio={ratio})", params={"ratio": [1.5, 2.0]},
    ))
    from src.view.tabs.research import _render_block_rows
    rendered = str(_render_block_rows())
    assert "asset.cvd_imbalance(ratio={ratio})" in rendered
    assert "1.5" in rendered and "2.0" in rendered


def test_render_block_rows_has_delete_button(monkeypatch, tmp_path):
    """Jede Block-Karte trägt einen "×"-Löschen-Button (pattern-id
    v3-res-block-delete), damit sie über den Bestätigungsdialog löschbar ist."""
    import src.research.signal_templates as st
    from src.research.signal_templates import SignalTemplate, save_template
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    save_template(SignalTemplate(
        name="cvd", label="CVD", group="orderflow", expr="asset.is_bullish()",
    ))
    from src.view.tabs.research import _render_block_rows
    ids = _ids(html.Div(_render_block_rows()))
    assert "v3-res-block-delete" in ids


def test_scanner_layout_wraps_block_groups_in_stable_container():
    """Die Block-Checklisten hängen unter einem Container mit fester ID."""
    layout = scanner_layout()
    ids: set[str] = set()
    _collect_ids(layout, ids)
    assert "v3-res-block-groups" in ids


# ── Save-Pfad: neuer Block erscheint sofort angehakt ─────────────────────────

def test_states_list_to_selected_extracts_pattern_state():
    """dash.ctx.states_list-Form → flache Liste angehakter Block-Namen."""
    from src.view.tabs.research import _states_list_to_selected
    states_list = [
        [
            {"id": {"type": "v3-res-scan-templates", "name": "cvd"},
             "property": "value", "value": ["cvd"]},
            {"id": {"type": "v3-res-scan-templates", "name": "fvg"},
             "property": "value", "value": []},
        ],
    ]
    result = _states_list_to_selected(states_list)
    assert result == ["cvd"]


def test_save_template_and_render_adds_new_block_checked(monkeypatch, tmp_path):
    """Nach erfolgreichem Speichern ist der neue Block angehakt, bestehende
    (auch abgewählte) Häkchen bleiben erhalten, und das Modal schließt sich."""
    import dash
    import src.research.signal_templates as st
    from src.research.signal_templates import SignalTemplate, save_template
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    save_template(SignalTemplate(
        name="cvd", label="CVD", group="orderflow", expr="asset.is_bullish()",
    ))
    from src.view.tabs.research import _save_template_and_render
    # Nutzer hat "cvd" in der bestehenden Checklist abgewählt.
    previous: list = []

    feedback, container_children, modal_style = _save_template_and_render(
        name="delta", label="Delta", group="orderflow",
        expr="asset.is_bullish()", params_text="",
        selected=previous,
    )

    assert feedback == "✓ 'delta' gespeichert · 1 Variante"
    checklists = {c.id["name"]: c for c in _checklists_in(container_children)}
    assert checklists["delta"].value == ["delta"]
    assert checklists["cvd"].value == []
    assert modal_style["display"] == "none"


def test_save_template_and_render_error_returns_no_update(monkeypatch, tmp_path):
    """Bei TemplateError bleiben Container und Modal unverändert (dash.no_update)."""
    import dash
    import src.research.signal_templates as st
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path)
    from src.view.tabs.research import _save_template_and_render
    feedback, container_children, modal_style = _save_template_and_render(
        name="bad", label="B", group="g",
        expr="asset.nope()", params_text="",
        selected=[],
    )
    assert "fehler" in feedback.lower() or "nicht" in feedback.lower()
    assert container_children is dash.no_update
    assert modal_style is dash.no_update


# ── registry_layout ──────────────────────────────────────────────────────────

def test_registry_layout_returns_div(tmp_path, monkeypatch):
    """registry_layout returns an html.Div."""
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    import src.research.signal_registry as _sr_mod
    monkeypatch.setattr(_sr_mod, "SIGNALS_DIR", tmp_path)
    result = registry_layout()
    assert isinstance(result, html.Div)


def test_registry_layout_empty_fallback(tmp_path, monkeypatch):
    """With no validated cards, registry_layout shows fallback text."""
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    import src.research.signal_registry as _sr_mod
    monkeypatch.setattr(_sr_mod, "SIGNALS_DIR", tmp_path)
    result = registry_layout()
    result_str = str(result)
    assert "Scanner" in result_str or "keine" in result_str


def test_registry_layout_required_ids(tmp_path, monkeypatch):
    """registry_layout always contains the detail-panel placeholder div."""
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    import src.research.signal_registry as _sr_mod
    monkeypatch.setattr(_sr_mod, "SIGNALS_DIR", tmp_path)
    layout = registry_layout()
    ids: set[str] = set()
    _collect_ids(layout, ids)
    assert "v3-res-detail-panel" in ids


def test_registry_layout_with_cards(tmp_path, monkeypatch):
    """With validated signal cards, registry_layout renders a table with card data."""
    import src.research.signal_registry as _sr_mod
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    monkeypatch.setattr(_sr_mod, "SIGNALS_DIR", tmp_path)

    card = sr.SignalCard(
        label="CVD London",
        instrument="BTCUSDT",
        timeframe="1m",
        raw_expr="cvd > 0",
        expr="signal.cvd_positive()",
        p_corrected=0.01,
        status="PASS",
        n_total=1000,
        n_signals=120,
        signal_rate=0.12,
        horizons=[
            {"n_bars": 5,  "ic": 0.08,  "p_value": 0.02},
            {"n_bars": 10, "ic": 0.05,  "p_value": 0.04},
        ],
    )
    reg = sr.SignalRegistry(directory=tmp_path)
    reg.add(card)

    layout = registry_layout()
    layout_str = str(layout)
    assert "CVD London" in layout_str
    assert "BTCUSDT"    in layout_str
    assert "REGISTRY"   in layout_str


def test_registry_layout_filters_by_selected_hypothesis(tmp_path, monkeypatch):
    """Die Brücke: Registry zeigt nur Karten der Hypothese, die in der
    Sidebar ausgewählt ist ("ALLE" = None = ungefiltert), und löst
    hypothesis_id über das Board zu einem lesbaren Label auf."""
    import src.research.signal_registry as _sr_mod
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    monkeypatch.setattr(_sr_mod, "SIGNALS_DIR", tmp_path)

    sr.save_board({
        "cards": [{"id": "card-aaa", "label": "CVD @ London", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    })

    def _card(label, hyp_id):
        return sr.SignalCard(
            label=label, instrument="BTCUSDT", timeframe="1m",
            raw_expr="x", expr="asset.is_bullish()", p_corrected=0.01,
            status="PASS", n_total=100, n_signals=10, signal_rate=0.1,
            horizons=[], hypothesis_id=hyp_id,
        )

    reg = sr.SignalRegistry(directory=tmp_path)
    reg.add(_card("Matching",   "card-aaa"))
    reg.add(_card("Other Hyp",  "card-zzz"))
    reg.add(_card("Free Scan",  ""))

    all_str = str(registry_layout(selected_hypothesis=None))
    assert "Matching" in all_str and "Other Hyp" in all_str and "Free Scan" in all_str
    assert "HYPOTHESE: keine gewählt (ALLE)" in all_str

    filtered_str = str(registry_layout(selected_hypothesis="card-aaa"))
    assert "Matching" in filtered_str
    assert "Other Hyp" not in filtered_str
    assert "Free Scan" not in filtered_str
    assert "CVD @ London" in filtered_str   # Hypothese-Label aufgelöst
    assert "HYPOTHESE: CVD @ London" in filtered_str


# ── register_research_callbacks ──────────────────────────────────────────────

def test_register_research_callbacks_no_raise():
    """register_research_callbacks must wire to a Dash app without raising."""
    app = Dash(__name__, suppress_callback_exceptions=True)
    # No exception expected
    register_research_callbacks(app)


def test_register_research_callbacks_idempotent_import():
    """Importing the module twice does not raise errors."""
    import importlib
    import src.view.tabs.research as mod
    importlib.reload(mod)
    assert hasattr(mod, "scanner_layout")
    assert hasattr(mod, "register_research_callbacks")


# ── hypothesis_sidebar_header (moved from lifecycle.py's Kanban) ────────────
# RESEARCH ist der Funnel-Einstieg, in dem Hypothesen entstehen — LIFECYCLE
# (siehe tests/view/test_lifecycle_tab.py) zeigt nur die Übersicht.

def test_hypothesis_sidebar_header_has_required_ids():
    from src.view.tabs.research import hypothesis_sidebar_header
    ids: set[str] = set()
    _collect_ids(html.Div(hypothesis_sidebar_header()), ids)
    required = {
        "v3-res-new-card", "v3-res-new-modal", "v3-res-new-label",
        "v3-res-new-save", "v3-res-new-cancel",
    }
    missing = required - ids
    assert not missing, f"Missing IDs: {sorted(missing)}"


def test_hypothesis_sidebar_header_shows_label_and_add_button():
    from src.view.tabs.research import hypothesis_sidebar_header
    out = str(html.Div(hypothesis_sidebar_header()))
    assert "HYPOTHESEN" in out


def _isolate_board(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    import src.research.signal_registry as _sr_mod
    monkeypatch.setattr(_sr_mod, "SIGNALS_DIR", tmp_path)


def test_save_new_hypothesis_appends_card_and_bumps_refresh(tmp_path, monkeypatch):
    _isolate_board(tmp_path, monkeypatch)
    sr.save_board({"cards": []})

    app = Dash(__name__, suppress_callback_exceptions=True)
    register_research_callbacks(app)
    key = next(k for k in app.callback_map if "v3-res-board-refresh.data" in k)
    fn = app.callback_map[key]["callback"].__wrapped__

    new_tick = fn(1, "CVD @ London", 0)
    assert new_tick == 1
    board = sr.load_board()
    assert len(board["cards"]) == 1
    assert board["cards"][0]["label"] == "CVD @ London"


def test_save_new_hypothesis_without_label_is_no_update(tmp_path, monkeypatch):
    import dash
    _isolate_board(tmp_path, monkeypatch)
    sr.save_board({"cards": []})

    app = Dash(__name__, suppress_callback_exceptions=True)
    register_research_callbacks(app)
    key = next(k for k in app.callback_map if "v3-res-board-refresh.data" in k)
    fn = app.callback_map[key]["callback"].__wrapped__

    assert fn(1, "", 0) is dash.no_update


def test_toggle_new_hypothesis_modal_opens_on_add_click():
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    app = Dash(__name__, suppress_callback_exceptions=True)
    register_research_callbacks(app)
    key = next(k for k in app.callback_map if "v3-res-new-modal.style" in k)
    fn = app.callback_map[key]["callback"].__wrapped__

    token = context_value.set(AttributeDict(
        triggered_inputs=[{"prop_id": "v3-res-new-card.n_clicks"}]))
    try:
        style = fn(1, 0, 0, {"display": "none"})
    finally:
        context_value.reset(token)
    assert style["display"] == "flex"
