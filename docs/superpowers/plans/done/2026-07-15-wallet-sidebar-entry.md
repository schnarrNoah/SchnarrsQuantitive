# WALLET-als-Sidebar-Eintrag Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** WALLET wird vom Top-Tab-Streifen im PORTFOLIO-Modus zu einem eigenen Sidebar-Eintrag oberhalb der Strategie-Liste, damit die Hierarchie (WALLET = portfolioweit, ANALYSE/TRADES = strategieabhängig) auch strukturell sichtbar wird.

**Architecture:** URL/Backend-Dispatch (`parse_url_state`/`build_url_state`/`_render_main`/`wallet_layout()`) bleiben unverändert — `"wallet"` bleibt ein gültiger `tab`-Wert. Nur der Zugriffsweg ändert sich: ein neuer Sidebar-Button (analog zum alten v2-COMPARE-Button-Muster in `build_sidebar()`) ersetzt den WALLET-Top-Tab. Vier gezielte Callback-Änderungen in `webviewer_v3.py` verdrahten den neuen Button (Auswahl leeren, Tab-Streifen ausblenden, Highlight, Sticky-Ausnahme).

**Tech Stack:** Python, Dash (Pattern-Matching-Callbacks), pytest.

## Global Constraints

- v2 (`webviewer_v2.py`) darf sich nicht ändern — `show_wallet_button` in `build_sidebar()` bekommt Default `False`, v2 ruft ohne diesen Parameter.
- URL-Schema `/portfolio/wallet` bleibt exakt wie heute funktionsfähig (keine Änderung an `_MODE_TABS["portfolio"]`, `parse_url_state`, `build_url_state`).
- `wallet_layout()` selbst (`src/view/tabs/wallet.py`) wird nicht angefasst.
- Komplette Testsuite muss am Ende grün sein: `venv/bin/python -m pytest tests/view/ -q`.

---

### Task 1: `build_sidebar()` bekommt einen optionalen WALLET-Button

**Files:**
- Modify: `src/view/chart_builder.py:1235-1250`
- Test: `tests/view/test_v3_sidebar_docs.py`

**Interfaces:**
- Produces: `ChartBuilder.build_sidebar(*, show_compare_button: bool = True, show_wallet_button: bool = False) -> html.Div`. Wenn `show_wallet_button=True`, enthält der zurückgegebene String `"WALLET"` und ein `html.Button` mit `id={"type": "sidebar-item", "name": "wallet"}`.

- [ ] **Step 1: Failing Tests schreiben**

In `tests/view/test_v3_sidebar_docs.py`, direkt nach `test_build_sidebar_keeps_compare_for_v2` (Zeile 157) einfügen:

```python
def test_build_sidebar_wallet_button_default_off(strats_dict):
    """v2 ruft build_sidebar() ohne show_wallet_button — WALLET darf dort
    nie auftauchen (Default muss False bleiben)."""
    from src.view.chart_builder import ChartBuilder
    builder = ChartBuilder(list(strats_dict.values()))
    assert "WALLET" not in str(builder.build_sidebar(show_compare_button=False))


def test_build_sidebar_wallet_button_when_enabled(strats_dict):
    from src.view.chart_builder import ChartBuilder
    builder = ChartBuilder(list(strats_dict.values()))
    out = str(builder.build_sidebar(show_compare_button=False,
                                     show_wallet_button=True))
    assert "WALLET" in out
    assert '"name":"wallet"' in out.replace(" ", "")
```

- [ ] **Step 2: Tests laufen lassen, müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_docs.py -k wallet_button -v`
Expected: FAIL — `build_sidebar() got an unexpected keyword argument 'show_wallet_button'`

- [ ] **Step 3: `build_sidebar()` erweitern**

In `src/view/chart_builder.py`, die Methode (aktuell Zeile 1235-1250):

```python
    def build_sidebar(self, *, show_compare_button: bool = True) -> html.Div:
        _si = SIDEBAR_ITEM_STYLE
        _si_compare = {**_si, "color": "#aabbcc",  "marginBottom": "4px",
                       "borderBottom": f"1px solid {_C_LINE}"}
        _si_folder  = {**_si, "color": "#ccd6f6", "fontWeight": "500", "paddingTop": "12px"}
        _si_child   = {**SIDEBAR_CHILD_STYLE, "lineHeight": "1.8"}

        # v2 erreicht COMPARE über die Sidebar; v3 hat den Tab-Strip dafür
        # und ruft mit show_compare_button=False auf.
        items: list = []
        if show_compare_button:
            items.append(html.Button(
                "COMPARE",
                id={"type": "sidebar-item", "name": "compare"},
                style=_si_compare, n_clicks=0,
            ))
```

ersetzen durch:

```python
    def build_sidebar(self, *, show_compare_button: bool = True,
                       show_wallet_button: bool = False) -> html.Div:
        _si = SIDEBAR_ITEM_STYLE
        _si_compare = {**_si, "color": "#aabbcc",  "marginBottom": "4px",
                       "borderBottom": f"1px solid {_C_LINE}"}
        _si_wallet  = {**_si, "color": "#aabbcc",  "marginBottom": "4px",
                       "borderBottom": f"1px solid {_C_LINE}"}
        _si_folder  = {**_si, "color": "#ccd6f6", "fontWeight": "500", "paddingTop": "12px"}
        _si_child   = {**SIDEBAR_CHILD_STYLE, "lineHeight": "1.8"}

        # v2 erreicht COMPARE über die Sidebar; v3 hat den Tab-Strip dafür
        # und ruft mit show_compare_button=False auf.
        # WALLET ist das v3-Gegenstück: kein Top-Tab mehr, sondern der
        # oberste Sidebar-Eintrag (show_wallet_button=True, nur von v3
        # gesetzt — v2 kennt WALLET nicht und lässt den Default False).
        items: list = []
        if show_wallet_button:
            items.append(html.Button(
                "WALLET",
                id={"type": "sidebar-item", "name": "wallet"},
                style=_si_wallet, n_clicks=0,
            ))
        if show_compare_button:
            items.append(html.Button(
                "COMPARE",
                id={"type": "sidebar-item", "name": "compare"},
                style=_si_compare, n_clicks=0,
            ))
```

- [ ] **Step 4: Tests laufen lassen, müssen passen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_docs.py -v`
Expected: alle PASS (inkl. der beiden neuen und der bestehenden `test_build_sidebar_keeps_compare_for_v2`)

- [ ] **Step 5: Commit**

```bash
git add src/view/chart_builder.py tests/view/test_v3_sidebar_docs.py
git commit -m "feat(view): add optional WALLET button to build_sidebar()"
```

---

### Task 2: v3-Portfolio-Sidebar rendert den WALLET-Button

**Files:**
- Modify: `src/view/webviewer_v3.py:623-639` (Funktion `_sidebar`, Portfolio-Zweig)
- Test: `tests/view/test_v3_sidebar_docs.py`

**Interfaces:**
- Consumes: `ChartBuilder.build_sidebar(*, show_compare_button, show_wallet_button)` aus Task 1.
- Produces: Der `v3-sidebar-content.children`-Callback rendert im PORTFOLIO-Modus einen `"WALLET"`-Eintrag oberhalb der Strategie-Liste.

- [ ] **Step 1: Failing Test schreiben**

In `tests/view/test_v3_sidebar_docs.py`, direkt nach `test_v3_sidebar_has_no_compare_entry` (Zeile 140-149) einfügen:

```python
def test_v3_sidebar_contains_wallet_entry(strats_dict):
    """WALLET ist jetzt der oberste Sidebar-Eintrag im PORTFOLIO-Modus,
    kein Top-Tab mehr."""
    app = _build_app(strats_dict)
    sidebar_fn = app.callback_map["v3-sidebar-content.children"]["callback"].__wrapped__
    out = str(sidebar_fn("portfolio"))
    assert "WALLET" in out
    assert "Alpha" in out
    assert "Beta" in out
```

- [ ] **Step 2: Test laufen lassen, muss fehlschlagen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_docs.py::test_v3_sidebar_contains_wallet_entry -v`
Expected: FAIL — `assert "WALLET" in out` schlägt fehl (WALLET noch nicht im Sidebar-Output)

- [ ] **Step 3: `_sidebar()` in webviewer_v3.py anpassen**

Die aktuelle Stelle (Zeile 623-639):

```python
        def _sidebar(mode):
            if mode == "portfolio":
                try:
                    from src.view.chart_builder import ChartBuilder
                    # ChartBuilder erwartet die StratView-Liste (dict by name hier).
                    # COMPARE existiert in v3 nicht mehr (in WALLET aufgelöst).
                    return ChartBuilder(list(strats.values())) \
                               .build_sidebar(show_compare_button=False) if strats \
                           else html.Div("(no data)", style={
                               "color": _C_GRAY, "padding": "12px",
                               "fontSize": _FS_SM,
                           })
```

ersetzen durch:

```python
        def _sidebar(mode):
            if mode == "portfolio":
                try:
                    from src.view.chart_builder import ChartBuilder
                    # ChartBuilder erwartet die StratView-Liste (dict by name hier).
                    # COMPARE existiert in v3 nicht mehr (in WALLET aufgelöst).
                    # WALLET ist hier der oberste Sidebar-Eintrag (kein
                    # Top-Tab mehr) — siehe _render_tabs/_select_sidebar_strategy
                    # weiter unten.
                    return ChartBuilder(list(strats.values())) \
                               .build_sidebar(show_compare_button=False,
                                              show_wallet_button=True) if strats \
                           else html.Div("(no data)", style={
                               "color": _C_GRAY, "padding": "12px",
                               "fontSize": _FS_SM,
                           })
```

- [ ] **Step 4: Test laufen lassen, muss passen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_docs.py -v`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add src/view/webviewer_v3.py tests/view/test_v3_sidebar_docs.py
git commit -m "feat(view): v3 portfolio sidebar shows WALLET entry above strategies"
```

---

### Task 3: Tab-Streifen blendet WALLET aus und leert sich, wenn WALLET aktiv ist

**Files:**
- Modify: `src/view/webviewer_v3.py:595-604` (Funktion `_render_tabs`)
- Test: `tests/view/test_v3_sidebar_tab_navigation.py`

**Interfaces:**
- Produces: `_render_tabs(mode, active)` gibt `[]` zurück, wenn `mode == "portfolio" and active == "wallet"`; ansonsten enthält die Button-Liste für `mode == "portfolio"` nie einen `"WALLET"`-Eintrag.

- [ ] **Step 1: Failing Tests schreiben**

In `tests/view/test_v3_sidebar_tab_navigation.py`, nach dem Import-Block (nach Zeile 3) folgenden Helper ergänzen, und die beiden Tests ans Ende der Datei anhängen:

Nach Zeile 3 (`from src.view.webviewer_v3 import _HOME_TAB, _MODE_TABS`) — Import bleibt, kein neuer Import nötig, `_build_v3_app` existiert bereits weiter unten in der Datei (Zeile 95-99) und wird wiederverwendet.

Am Ende der Datei anhängen:

```python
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
```

- [ ] **Step 2: Tests laufen lassen, müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py -k render_tabs -v`
Expected: `test_render_tabs_empty_when_wallet_active` FAILS (gibt drei Buttons statt `[]` zurück); `test_render_tabs_never_shows_wallet_button` FAILS (`"WALLET" in out`)

- [ ] **Step 3: `_render_tabs()` anpassen**

Aktuelle Stelle (Zeile 595-604):

```python
        def _render_tabs(mode, active):
            tabs = _MODE_TABS.get(mode, [])
            return [
                html.Button(
                    label, n_clicks=0,
                    id={"type": "v3-tab-btn", "tab": tab_id},
                    style=_TAB_BTN_ACTIVE if tab_id == active else _TAB_BTN_BASE,
                )
                for label, tab_id in tabs
            ]
```

ersetzen durch:

```python
        def _render_tabs(mode, active):
            if mode == "portfolio" and active == "wallet":
                # WALLET ist ein Sidebar-Eintrag, kein Top-Tab mehr — bei
                # aktivem WALLET bleibt der Tab-Streifen leer.
                return []
            tabs = [
                (label, tab_id) for label, tab_id in _MODE_TABS.get(mode, [])
                # WALLET taucht nie als Top-Tab-Button auf — nur
                # ANALYSE/TRADES bleiben im Streifen sichtbar.
                if not (mode == "portfolio" and tab_id == "wallet")
            ]
            return [
                html.Button(
                    label, n_clicks=0,
                    id={"type": "v3-tab-btn", "tab": tab_id},
                    style=_TAB_BTN_ACTIVE if tab_id == active else _TAB_BTN_BASE,
                )
                for label, tab_id in tabs
            ]
```

- [ ] **Step 4: Tests laufen lassen, müssen passen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py -v`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add src/view/webviewer_v3.py tests/view/test_v3_sidebar_tab_navigation.py
git commit -m "feat(view): hide WALLET from top-tab strip, empty strip while WALLET active"
```

---

### Task 4: Sidebar-Klick auf WALLET leert die Auswahl; Strategie-Klick von WALLET aus landet auf ANALYSE

**Files:**
- Modify: `src/view/webviewer_v3.py:727-743` (Funktion `_select_sidebar_strategy`)
- Test: `tests/view/test_v3_sidebar_tab_navigation.py`

**Interfaces:**
- Consumes: `_triggered(comp_id)`, `_build_v3_app(strats)`, `_select_sidebar_strategy_fn(app)` — alle bereits in der Testdatei vorhanden (Zeile 73-123).
- Produces: `_select_sidebar_strategy(n_clicks_list, active_tab)` gibt `(None, "wallet")` zurück, wenn der WALLET-Sidebar-Eintrag geklickt wurde; gibt `(strategy_name, "analyse")` zurück, wenn eine Strategie geklickt wird während `active_tab == "wallet"` war (kein Sticky-Verbleib auf WALLET).

- [ ] **Step 1: Failing Tests schreiben**

In `tests/view/test_v3_sidebar_tab_navigation.py`, direkt nach `test_select_sidebar_strategy_stays_on_current_portfolio_tab` (Zeile 135-141) einfügen:

```python
def test_select_sidebar_wallet_clears_selection_and_sets_tab():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _select_sidebar_strategy_fn(app)
    with _triggered({"type": "sidebar-item", "name": "wallet"}):
        selected, new_tab = fn([1], "analyse")
    assert selected is None
    assert new_tab == "wallet"


def test_select_sidebar_strategy_from_wallet_lands_on_analyse():
    app = _build_v3_app({"Alpha": {"name": "Alpha"}})
    fn = _select_sidebar_strategy_fn(app)
    with _triggered({"type": "sidebar-item", "name": "Alpha"}):
        selected, new_tab = fn([1], "wallet")
    assert selected == "Alpha"
    assert new_tab == "analyse"
```

- [ ] **Step 2: Tests laufen lassen, müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py -k "wallet_clears or from_wallet" -v`
Expected: `test_select_sidebar_wallet_clears_selection_and_sets_tab` FAILS (`"wallet" not in strats` → `no_update, no_update` statt `None, "wallet"`); `test_select_sidebar_strategy_from_wallet_lands_on_analyse` FAILS (`new_tab == "wallet"` statt `"analyse"`, weil `"wallet"` aktuell noch im Sticky-Set liegt)

- [ ] **Step 3: `_select_sidebar_strategy()` anpassen**

Aktuelle Stelle (Zeile 734-743):

```python
        def _select_sidebar_strategy(n_clicks_list, active_tab):
            if not any(n for n in (n_clicks_list or []) if n):
                return no_update, no_update
            trig = callback_context.triggered_id
            if not isinstance(trig, dict) or trig.get("name") not in strats:
                return no_update, no_update
            portfolio_tab_ids = {tab_id for _, tab_id in _MODE_TABS["portfolio"]}
            new_tab = active_tab if active_tab in portfolio_tab_ids \
                      else _HOME_TAB["portfolio"]
            return trig["name"], new_tab
```

ersetzen durch:

```python
        def _select_sidebar_strategy(n_clicks_list, active_tab):
            if not any(n for n in (n_clicks_list or []) if n):
                return no_update, no_update
            trig = callback_context.triggered_id
            if not isinstance(trig, dict):
                return no_update, no_update
            name = trig.get("name")
            if name == "wallet":
                # WALLET ist keine Strategie — leert die Auswahl und springt
                # direkt auf den WALLET-Tab, kein Sticky-Verhalten nötig.
                return None, "wallet"
            if name not in strats:
                return no_update, no_update
            # "wallet" zählt nicht als sticky Portfolio-Tab: kommt man von
            # WALLET und wählt eine echte Strategie, landet man immer auf
            # dem Home-Tab (ANALYSE), nie auf WALLET.
            portfolio_tab_ids = {tab_id for _, tab_id in _MODE_TABS["portfolio"]
                                  if tab_id != "wallet"}
            new_tab = active_tab if active_tab in portfolio_tab_ids \
                      else _HOME_TAB["portfolio"]
            return name, new_tab
```

- [ ] **Step 4: Tests laufen lassen, müssen passen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py -v`
Expected: alle PASS (inkl. der bestehenden `test_select_sidebar_strategy_lands_on_home_tab_from_placeholder` und `test_select_sidebar_strategy_stays_on_current_portfolio_tab`, die unverändert weiter grün bleiben müssen)

- [ ] **Step 5: Commit**

```bash
git add src/view/webviewer_v3.py tests/view/test_v3_sidebar_tab_navigation.py
git commit -m "feat(view): WALLET sidebar click clears strategy selection, never sticky"
```

---

### Task 5: Sidebar-Highlight unterscheidet WALLET (Tab-basiert) von Strategien (Auswahl-basiert)

**Files:**
- Modify: `src/view/webviewer_v3.py:746-765` (Funktion `_highlight_sidebar_item`)
- Test: `tests/view/test_v3_sidebar_tab_navigation.py`

**Interfaces:**
- Produces: `_highlight_sidebar_item(selected, active_tab)` — WALLET-Eintrag wird aktiv gestylt, wenn `active_tab == "wallet"`; alle anderen Einträge wie bisher über `name == selected`.

- [ ] **Step 1: Failing Tests schreiben**

In `tests/view/test_v3_sidebar_tab_navigation.py` ans Ende der Datei anhängen:

```python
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
```

Hinweis: `"#f18e00"` ist die bestehende Highlight-Farbe aus `SIDEBAR_ITEM_STYLE_ACTIVE` (siehe `chart_builder.py`) — falls sich der Farbwert dort je ändert, müssen diese beiden Asserts mitziehen.

- [ ] **Step 2: Tests laufen lassen, müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py -k highlight_sidebar -v`
Expected: beide FAIL mit `TypeError: _highlight_sidebar_item() takes 1 positional argument but 2 were given`

- [ ] **Step 3: `_highlight_sidebar_item()` anpassen**

Aktuelle Stelle (Zeile 746-765):

```python
        @app.callback(
            Output({"type": "sidebar-item", "name": ALL}, "style"),
            Input("v3-selected-strategy", "data"),
        )
        def _highlight_sidebar_item(selected):
            from src.view.chart_builder import (
                SIDEBAR_CHILD_STYLE, SIDEBAR_CHILD_STYLE_ACTIVE,
                SIDEBAR_ITEM_STYLE, SIDEBAR_ITEM_STYLE_ACTIVE,
            )
            styles = []
            for out in callback_context.outputs_list:
                name      = out["id"]["name"]
                is_active = name == selected
                if "[" in name:
                    styles.append(SIDEBAR_CHILD_STYLE_ACTIVE if is_active
                                  else SIDEBAR_CHILD_STYLE)
                else:
                    styles.append(SIDEBAR_ITEM_STYLE_ACTIVE if is_active
                                  else SIDEBAR_ITEM_STYLE)
            return styles
```

ersetzen durch:

```python
        @app.callback(
            Output({"type": "sidebar-item", "name": ALL}, "style"),
            Input("v3-selected-strategy", "data"),
            Input("v3-active-tab",        "data"),
        )
        def _highlight_sidebar_item(selected, active_tab):
            from src.view.chart_builder import (
                SIDEBAR_CHILD_STYLE, SIDEBAR_CHILD_STYLE_ACTIVE,
                SIDEBAR_ITEM_STYLE, SIDEBAR_ITEM_STYLE_ACTIVE,
            )
            styles = []
            for out in callback_context.outputs_list:
                name = out["id"]["name"]
                # WALLET hat keine Strategie-Auswahl (v3-selected-strategy
                # ist None, sobald WALLET aktiv ist) — sein Highlight hängt
                # stattdessen am aktiven Tab.
                is_active = (active_tab == "wallet") if name == "wallet" \
                            else name == selected
                if "[" in name:
                    styles.append(SIDEBAR_CHILD_STYLE_ACTIVE if is_active
                                  else SIDEBAR_CHILD_STYLE)
                else:
                    styles.append(SIDEBAR_ITEM_STYLE_ACTIVE if is_active
                                  else SIDEBAR_ITEM_STYLE)
            return styles
```

- [ ] **Step 4: Tests laufen lassen, müssen passen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py -v`
Expected: alle PASS

- [ ] **Step 5: Commit**

```bash
git add src/view/webviewer_v3.py tests/view/test_v3_sidebar_tab_navigation.py
git commit -m "feat(view): highlight WALLET sidebar entry by active tab, not selection"
```

---

### Task 6: Vollständige View-Testsuite grün + Spec/Plan-Abschluss dokumentieren

**Files:**
- None (Verifikations-Task, keine Code-Änderungen)

**Interfaces:**
- Consumes: alle vorherigen Tasks.

- [ ] **Step 1: Komplette View-Suite laufen lassen**

Run: `venv/bin/python -m pytest tests/view/ -q`
Expected: alle Tests PASS, keine Regressionen in bestehenden Sidebar-/Tab-/Wallet-Tests (insbesondere `test_v3_wallet_merge.py`, `test_v3_tabs.py`, `test_v3_sidebar_docs.py`, `test_v3_sidebar_tab_navigation.py`)

- [ ] **Step 2: Manuelle Browser-QA vormerken**

Kein automatisierter Browser-Zugriff in dieser Session verfügbar (wie bereits bei der UI-Konsistenz-Runde vom 2026-07-13 vermerkt). Vor dem nächsten Live-Einsatz sollte der Nutzer kurz bestätigen: WALLET-Klick in der Sidebar zeigt die aggregierte Ansicht ohne Tab-Streifen, Strategie-Klick bringt Tab-Streifen + ANALYSE zurück, Highlight wechselt sauber zwischen WALLET und Strategie.

- [ ] **Step 3: Commit (falls noch offene Doku-Reste)**

Nur falls Step 1 Anpassungen an bereits committeten Dateien nötig macht — sonst entfällt dieser Schritt, da jede Task bereits einzeln committet hat.
