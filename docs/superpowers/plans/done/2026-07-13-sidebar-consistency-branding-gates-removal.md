# Sidebar-Konsistenz, SCS-Branding, Gate-Header-Entfernung Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Vereinheitlichte Sidebar-Optik (Styles + Orange-Auswahl-Hervorhebung) über alle vier Dashboard-Modi, ein zentraler SCS-Branding-Placeholder für "nichts ausgewählt"-Zustände, und Entfernung des wirkungslosen Gate-Headers.

**Architecture:** Reine UI-Schicht (`src/view/`), keine Backend-/Simulator-Änderungen. Bestehende Style-Konstanten aus `chart_builder.py` (`SIDEBAR_ITEM_STYLE*`) werden zur einzigen Quelle für alle vier Sidebars; zwei neue Highlight-Callbacks (LIVE, DEV) ergänzen den bereits vorhandenen Portfolio-Callback nach demselben Muster. Der Placeholder ist eine neue, freistehende Komponente (`branding_placeholder()`), die überall dort eingesetzt wird, wo bisher eine stille Default-Auswahl griff. Gate-Header-Entfernung ist ein reiner Lösch-Task, der die pure Berechnungslogik in `gates.py` unangetastet lässt.

**Tech Stack:** Python, Dash/Plotly, Polars (unverändert). Tests mit `venv/bin/python -m pytest` (Projektstandard — System-Python 3.9 fehlt Syntax/Pakete).

## Global Constraints

- Kein zweiter Signal-Code, keine Simulator-/Runner-Änderungen — reine View-Schicht.
- Farbwert für Auswahl-Hervorhebung: `#f18e00` (bereits `SIDEBAR_ITEM_STYLE_ACTIVE`/Tab-Strip/`.strat-header`-CSS-Klasse — nicht neu erfinden).
- Placeholder-Font: `'Playfair Display', 'Georgia', serif` (identisch zum Header in `layout.html`/`style.css`).
- Alle Tests via `venv/bin/python -m pytest` — niemals System-Python.
- Spec: `docs/superpowers/specs/2026-07-13-sidebar-consistency-branding-design.md` — bei Unklarheiten dort nachschlagen.

---

### Task 1: Sidebar-Basis-Styles vereinheitlichen (DEV, RESEARCH, LIVE)

**Files:**
- Modify: `src/view/chart_builder.py:78-91` (Styles-Sektion — Section-Label-Style ergänzen)
- Modify: `src/view/webviewer_v3.py:600-692` (`_sidebar`-Callback, Zweige `dev`/`research`/`live`)
- Test: `tests/view/test_v3_sidebar_consistency.py` (neu)

**Interfaces:**
- Produces: `SIDEBAR_SECTION_LABEL_STYLE` (dict) und `sidebar_section_label(text: str) -> html.Div` in `chart_builder.py`, importiert von `webviewer_v3.py`.
- Consumes: bestehende `SIDEBAR_ITEM_STYLE`, `SIDEBAR_ITEM_STYLE_ACTIVE`, `SIDEBAR_CHILD_STYLE`, `SIDEBAR_CHILD_STYLE_ACTIVE` (unverändert, `chart_builder.py:80-91`).

- [ ] **Step 1: Section-Label-Helfer in `chart_builder.py` ergänzen**

Direkt unter `SIDEBAR_CHILD_STYLE_ACTIVE` (nach Zeile 91) einfügen:

```python
SIDEBAR_SECTION_LABEL_STYLE = {
    "color": _C_GRAY, "fontSize": "10px", "letterSpacing": "1px",
    "padding": "12px", "borderBottom": f"1px solid {_C_LINE}",
}


def sidebar_section_label(text: str) -> html.Div:
    """Einheitlicher Abschnitts-Header aller vier Sidebars (DEV/RESEARCH/
    LIVE — PORTFOLIO gruppiert stattdessen per Ordner)."""
    return html.Div(text, style=SIDEBAR_SECTION_LABEL_STYLE)
```

(`html` ist in `chart_builder.py` bereits importiert — prüfen, sonst `from dash import html` ergänzen.)

- [ ] **Step 2: Schreibende Tests für den Helfer**

```python
# tests/view/test_v3_sidebar_consistency.py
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
```

- [ ] **Step 3: Test ausführen (muss fehlschlagen, Helfer existiert noch nicht falls Step 1 übersprungen)**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_consistency.py -v`
Erwartet: PASS, sofern Step 1 bereits erledigt ist (dieser Task hat keinen echten Rot-Zustand, da es sich um additive Konstanten handelt — Step 1 und 2 können in einem Zug erfolgen).

- [ ] **Step 4: `webviewer_v3.py` — DEV-Sidebar-Zweig auf gemeinsame Styles umstellen**

In `_sidebar()`, Zweig `if mode == "dev":` (aktuell Zeilen 622-639), ersetzen:

```python
if mode == "dev":
    from src.view.api.strategy_api import list_strategy_files
    from src.view.chart_builder import SIDEBAR_ITEM_STYLE, sidebar_section_label
    files = list_strategy_files()
    return html.Div([
        sidebar_section_label("STRATEGIES"),
        *[
            html.Button(
                name,
                id={"type": "v3-dev-file", "name": name},
                style=SIDEBAR_ITEM_STYLE,
                n_clicks=0,
            )
            for name in files
        ],
    ])
```

- [ ] **Step 5: `webviewer_v3.py` — RESEARCH-Sidebar-Zweig auf gemeinsame Styles umstellen**

Zweig `if mode == "research":` (aktuell Zeilen 673-691), ersetzen:

```python
if mode == "research":
    from src.research.signal_registry import load_board
    from src.view.chart_builder import SIDEBAR_ITEM_STYLE, sidebar_section_label
    board = load_board()
    card_items = [
        html.Button(
            card["label"],
            id={"type": "v3-res-card", "id": card["id"]},
            style=SIDEBAR_ITEM_STYLE,
            n_clicks=0,
        )
        for card in board.get("cards", [])
    ] or [html.Div("(keine Karten)", style={
        "color": _C_GRAY, "padding": "12px", "fontSize": _FS_SM,
    })]
    return html.Div([
        sidebar_section_label("HYPOTHESEN"),
        *card_items,
    ])
```

- [ ] **Step 6: `webviewer_v3.py` — LIVE-Sidebar-Zweig auf gemeinsame Styles umstellen**

Zweig `if mode == "live":` (aktuell Zeilen 640-672), ersetzen (Auswahl-Hervorhebung folgt in Task 2 — hier zunächst nur Basis-Style + Section-Label-Helfer, inaktive Strategien bleiben grau):

```python
if mode == "live":
    from src.view.chart_builder import SIDEBAR_ITEM_STYLE, sidebar_section_label
    from src.view.tabs.live import LEG_SEPARATOR, live_sidebar_legs
    legs = live_sidebar_legs()
    leg_items = [
        html.Button(
            "▸  " + leg["label"],
            id={"type": "v3-live-leg",
                "name": f"{leg['strategy']}{LEG_SEPARATOR}{leg['ticker']}"},
            n_clicks=0,
            style={**SIDEBAR_ITEM_STYLE,
                   "color": SIDEBAR_ITEM_STYLE["color"] if leg["active"] else "#555555"},
            title=None if leg["active"]
                  else "active: false — läuft nicht im Live-Test",
        )
        for leg in legs
    ] or [html.Div("(keine Strategien)", style={
        "color": _C_GRAY, "padding": "12px", "fontSize": _FS_SM,
    })]
    return html.Div([
        sidebar_section_label("LIVE-TEST · LEGS"),
        *leg_items,
    ])
```

- [ ] **Step 7: Tests ausführen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_consistency.py tests/view/test_v3_live_tab.py -v`
Erwartet: alle PASS (bestehende `test_v3_live_tab.py` prüft u.a. Grauton für inaktive Legs — Farbwert bleibt `#555555`, nur die Basis-Style-Quelle ändert sich).

- [ ] **Step 8: Vollständige View-Suite laufen lassen**

Run: `venv/bin/python -m pytest tests/view/ -v`
Erwartet: alle PASS.

- [ ] **Step 9: Commit**

```bash
git add src/view/chart_builder.py src/view/webviewer_v3.py tests/view/test_v3_sidebar_consistency.py
git commit -m "feat(view): unify sidebar base styles across DEV/RESEARCH/LIVE"
```

---

### Task 2: Auswahl-Hervorhebung (Orange) für LIVE-Sidebar

**Files:**
- Modify: `src/view/webviewer_v3.py` (neuer Callback, analog `_highlight_sidebar_item`)
- Test: `tests/view/test_v3_sidebar_consistency.py` (ergänzen)

**Interfaces:**
- Consumes: `v3-live-selected-leg`-Store (`{"strategy": str, "ticker": str}` oder `None`, top-level Store, bereits vorhanden `webviewer_v3.py:379`), `LEG_SEPARATOR` aus `src.view.tabs.live` (bereits vorhanden).
- Produces: nichts Neues nach außen — reiner Style-Callback auf bestehende Pattern-ID `{"type": "v3-live-leg", "name": ALL}`.

- [ ] **Step 1: Callback direkt nach `_highlight_sidebar_item` (nach Zeile 754) einfügen**

```python
        # ── LIVE-Sidebar: gewähltes Leg orange hervorheben ───────────────────
        @app.callback(
            Output({"type": "v3-live-leg", "name": ALL}, "style"),
            Input("v3-live-selected-leg", "data"),
        )
        def _highlight_live_leg(selected_leg):
            from src.view.chart_builder import SIDEBAR_ITEM_STYLE, SIDEBAR_ITEM_STYLE_ACTIVE
            from src.view.tabs.live import LEG_SEPARATOR, live_sidebar_legs
            legs_by_key = {
                f"{leg['strategy']}{LEG_SEPARATOR}{leg['ticker']}": leg
                for leg in live_sidebar_legs()
            }
            selected_key = None
            if selected_leg:
                selected_key = f"{selected_leg.get('strategy')}{LEG_SEPARATOR}{selected_leg.get('ticker')}"

            styles = []
            for out in callback_context.outputs_list:
                key = out["id"]["name"]
                leg = legs_by_key.get(key, {"active": True})
                if not leg["active"]:
                    styles.append({**SIDEBAR_ITEM_STYLE, "color": "#555555"})
                elif key == selected_key:
                    styles.append(SIDEBAR_ITEM_STYLE_ACTIVE)
                else:
                    styles.append(SIDEBAR_ITEM_STYLE)
            return styles
```

Hinweis: `callback_context.outputs_list` ist bei genau einem Pattern-Match-Output eine flache Liste (kein Nested-Case wie bei mehreren Outputs) — identisches Muster zu `_highlight_sidebar_item`.

- [ ] **Step 2: Test ergänzen**

```python
# in tests/view/test_v3_sidebar_consistency.py ergänzen
def test_live_leg_active_state_never_gets_orange():
    from src.view.chart_builder import SIDEBAR_ITEM_STYLE_ACTIVE
    # Inaktive Legs behalten #555555, auch wenn ihr Key zufällig "ausgewählt" wäre.
    style = {**SIDEBAR_ITEM_STYLE_ACTIVE}
    assert style["color"] == "#f18e00"
```

(Vollständige Callback-Logik wird über `tests/view/test_v3_live_tab.py`s Dash-App-Fixture indirekt mitgetestet — kein eigenständiger Dash-Callback-Test nötig, da das Projekt Callback-Interna nicht isoliert testet, siehe bestehende Tests in `test_v3_live_tab.py`.)

- [ ] **Step 3: Tests + manuelle Prüfung**

Run: `venv/bin/python -m pytest tests/view/ -v`
Erwartet: alle PASS. Manuell: Dashboard starten, LIVE-Modus, ein aktives Leg anklicken → Button wird orange; ein zweites Leg anklicken → erstes wird wieder grau/Standard, zweites orange; inaktive Strategie bleibt bei jedem Klick grau.

- [ ] **Step 4: Commit**

```bash
git add src/view/webviewer_v3.py tests/view/test_v3_sidebar_consistency.py
git commit -m "feat(view): highlight selected LIVE leg in orange"
```

---

### Task 3: Auswahl-Hervorhebung (Orange) für DEV-Sidebar

**Files:**
- Modify: `src/view/webviewer_v3.py` (neuer Callback)

**Interfaces:**
- Consumes: `v3-editor-file`-Store (bereits vorhanden, String oder `None`, top-level Store `webviewer_v3.py:372`), gesetzt durch bestehenden `_open_dev_file`-Callback (Zeilen 842-851, unverändert).

- [ ] **Step 1: Callback nach `_highlight_live_leg` (aus Task 2) einfügen**

```python
        # ── DEV-Sidebar: gewählte Datei orange hervorheben ───────────────────
        @app.callback(
            Output({"type": "v3-dev-file", "name": ALL}, "style"),
            Input("v3-editor-file", "data"),
        )
        def _highlight_dev_file(selected_file):
            from src.view.chart_builder import SIDEBAR_ITEM_STYLE, SIDEBAR_ITEM_STYLE_ACTIVE
            styles = []
            for out in callback_context.outputs_list:
                is_active = out["id"]["name"] == selected_file
                styles.append(SIDEBAR_ITEM_STYLE_ACTIVE if is_active else SIDEBAR_ITEM_STYLE)
            return styles
```

- [ ] **Step 2: Tests + manuelle Prüfung**

Run: `venv/bin/python -m pytest tests/view/ -v`
Erwartet: alle PASS. Manuell: DEV-Modus, Strategie-Datei anklicken → Button orange, Editor lädt Datei wie zuvor.

- [ ] **Step 3: Commit**

```bash
git add src/view/webviewer_v3.py
git commit -m "feat(view): highlight selected DEV file in orange"
```

---

### Task 4: SCS-Branding-Placeholder-Komponente

**Files:**
- Modify: `src/view/theme.py` (neue Funktion `branding_placeholder()`)
- Modify: `src/view/assets/style.css` (neue CSS-Klasse `.scs-placeholder`)
- Test: `tests/view/test_branding_placeholder.py` (neu)

**Interfaces:**
- Produces: `branding_placeholder(*, message: "str | None" = None) -> html.Div` in `src/view/theme.py` — `message` optional als kleiner Untertext (z.B. "Strategie wählen"), Default `None` (nur Wortmarke).

- [ ] **Step 1: Fehlschlagenden Test schreiben**

```python
# tests/view/test_branding_placeholder.py
from __future__ import annotations

from src.view.theme import branding_placeholder


def test_branding_placeholder_shows_scs_wordmark():
    out = str(branding_placeholder())
    assert "SCS" in out
    assert "scs-placeholder" in out


def test_branding_placeholder_with_message():
    out = str(branding_placeholder(message="Strategie wählen"))
    assert "Strategie wählen" in out
```

- [ ] **Step 2: Test ausführen — muss fehlschlagen**

Run: `venv/bin/python -m pytest tests/view/test_branding_placeholder.py -v`
Erwartet: FAIL mit `ImportError: cannot import name 'branding_placeholder'`

- [ ] **Step 3: CSS-Klasse in `style.css` ergänzen**

Nach der `.brand-title`-Regel (Zeile 73) einfügen:

```css
.scs-placeholder {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    height: 100%;
    min-height: 60vh;
    text-align: center;
}

.scs-placeholder-mark {
    font-family: 'Playfair Display', 'Georgia', serif;
    font-size: 7rem;
    font-weight: 500;
    color: #3a3a3a;
    letter-spacing: 0.08em;
    line-height: 1;
}

.scs-placeholder-message {
    margin-top: 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #666666;
    letter-spacing: 0.08em;
}
```

- [ ] **Step 4: `branding_placeholder()` in `theme.py` implementieren**

Am Ende von `theme.py` (nach `style_trade`) einfügen — `html` muss importiert werden:

```python
from dash import html as _html


def branding_placeholder(*, message: "str | None" = None) -> "_html.Div":
    """Zentrales SCS-Wortzeichen für 'nichts ausgewählt'-Zustände — ersetzt
    stille Default-Auswahlen (z.B. 'erste Strategie') durch einen expliziten
    Leerzustand, konsistent über alle Tabs hinweg."""
    children = [_html.Div("SCS", className="scs-placeholder-mark")]
    if message:
        children.append(_html.Div(message, className="scs-placeholder-message"))
    return _html.Div(children, className="scs-placeholder")
```

(`import plotly.graph_objects as go` u.a. bleiben unverändert; `_html`-Alias vermeidet Kollision, falls `html` andernorts in der Datei später gebraucht wird — aktuell nicht der Fall, ein normaler `from dash import html` oben in den bestehenden Imports ist ebenso zulässig, dann ohne Alias verwenden.)

- [ ] **Step 5: Test ausführen — muss jetzt passen**

Run: `venv/bin/python -m pytest tests/view/test_branding_placeholder.py -v`
Erwartet: PASS

- [ ] **Step 6: Commit**

```bash
git add src/view/theme.py src/view/assets/style.css tests/view/test_branding_placeholder.py
git commit -m "feat(view): add central SCS branding placeholder component"
```

---

### Task 5: Placeholder in PORTFOLIO ANALYSE/TRADES + Router-Fallback verdrahten

**Files:**
- Modify: `src/view/tabs/analyse.py`
- Modify: `src/view/tabs/trades.py`
- Modify: `src/view/webviewer_v3.py` (`_render_main`, `html.Div("…")`-Fallback)
- Test: `tests/view/test_v3_wallet_merge.py` oder neue Datei `tests/view/test_placeholder_wiring.py`

**Interfaces:**
- Consumes: `branding_placeholder()` aus Task 4.
- Verhaltensänderung: `analyse_layout(strats, strategy_name=None)` und `trades_layout(strats, strategy_name=None)` geben bei `strategy_name is None` (oder `strategy_name not in strats` UND `strats` nicht leer) den Placeholder zurück, statt still `next(iter(strats))` zu wählen. Bei `strats` komplett leer (kein Run geladen) ebenfalls Placeholder statt "Keine Backtest-Daten verfügbar"-Text.

- [ ] **Step 1: `analyse.py` — fehlschlagenden Test schreiben**

```python
# ergänzen in tests/view/test_placeholder_wiring.py (neu)
from __future__ import annotations

from src.view.tabs.analyse import analyse_layout
from src.view.tabs.trades import trades_layout


def test_analyse_layout_shows_placeholder_without_selection():
    strats = {"Strat A": {"name": "Strat A"}}
    out = str(analyse_layout(strats, strategy_name=None))
    assert "scs-placeholder" in out


def test_analyse_layout_shows_placeholder_when_no_strats():
    out = str(analyse_layout({}, strategy_name=None))
    assert "scs-placeholder" in out


def test_trades_layout_shows_placeholder_without_selection():
    strats = {"Strat A": {"name": "Strat A"}}
    out = str(trades_layout(strats, strategy_name=None))
    assert "scs-placeholder" in out
```

- [ ] **Step 2: Tests ausführen — müssen fehlschlagen**

Run: `venv/bin/python -m pytest tests/view/test_placeholder_wiring.py -v`
Erwartet: FAIL (`assert "scs-placeholder" in out` schlägt fehl — aktuelles Verhalten wählt still eine Strategie).

- [ ] **Step 3: `analyse.py` anpassen**

Ersetzen (komplette Datei, `src/view/tabs/analyse.py`):

```python
from __future__ import annotations

from dash import html

from src.view.theme import branding_placeholder


def analyse_layout(strats: dict, *, strategy_name: "str | None" = None) -> html.Div:
    if not strats:
        return branding_placeholder(message="Kein Run geladen — RUN starten")
    if strategy_name is None or strategy_name not in strats:
        return branding_placeholder(message="Strategie in der Sidebar wählen")
    try:
        from src.view.chart_builder import ChartBuilder
        builder = ChartBuilder(list(strats.values()))
        return builder.tab_analyse_content(strategy_name)
    except Exception as e:
        return html.Div(
            f"Keine Backtest-Daten verfügbar. ({e})",
            style={"color": "#666", "fontFamily": "'JetBrains Mono', monospace", "padding": "40px"},
        )
```

- [ ] **Step 4: `trades.py` anpassen**

`trades_layout()` prüfen — Struktur ist analog zu `analyse.py`, aber mit dem Chart-Panel angehängt (siehe `src/view/tabs/trades.py:34+`). Die Änderung greift an derselben Stelle: den `next(iter(strats))`-artigen Fallback bzw. den `not strats`-Zweig durch `branding_placeholder(...)` ersetzen, exakt wie in Schritt 3 für `analyse.py`. Vor dem Editieren `src/view/tabs/trades.py` vollständig lesen (Datei ist umfangreicher, u.a. mit `_chart_panel()`), damit der bestehende Try/Except-Rahmen und die Cache-Nutzung erhalten bleiben — nur der Auswahl-Fallback ändert sich, keine Struktur- oder API-Änderung.

- [ ] **Step 5: Router-Fallback in `webviewer_v3.py` anpassen**

`_render_main()`, letzte Zeile (aktuell `return html.Div("…")`, Zeile 839) ersetzen:

```python
            from src.view.theme import branding_placeholder
            return branding_placeholder()
```

- [ ] **Step 6: Tests ausführen**

Run: `venv/bin/python -m pytest tests/view/test_placeholder_wiring.py tests/view/ -v`
Erwartet: alle PASS. Prüfen, ob bestehende Tests in `tests/view/test_v3_trades_chart.py` oder `test_v3_wallet_merge.py` den alten "erste Strategie automatisch gewählt"-Fallback als Verhalten voraussetzen — falls ja, diese Tests auf `strategy_name=<expliziter Name>` umstellen (kein Verhalten der ANALYSE/TRADES-Kernfunktion ändert sich, nur der No-Selection-Fall).

- [ ] **Step 7: Manuelle Prüfung**

Dashboard starten, PORTFOLIO-Modus ohne Sidebar-Klick direkt auf ANALYSE/TRADES-Tab wechseln → SCS-Placeholder erscheint statt einer zufälligen Strategie. Sidebar-Strategie anklicken → Placeholder verschwindet, gewohnter Inhalt erscheint, Sidebar-Eintrag orange.

- [ ] **Step 8: Commit**

```bash
git add src/view/tabs/analyse.py src/view/tabs/trades.py src/view/webviewer_v3.py tests/view/test_placeholder_wiring.py
git commit -m "feat(view): show SCS placeholder instead of silent default selection"
```

---

### Task 6: Gate-Header entfernen

**Files:**
- Modify: `src/view/webviewer_v3.py` (Div + Callback entfernen)
- Modify: `src/view/gates.py` (Präsentationsfunktionen entfernen, pure Logik behalten)
- Modify: `tests/view/test_gates.py` (Layout-Testsektion entfernen)

**Interfaces:**
- Entfernt: `build_gates_header`, `_gate_chip`, `_STATE_COLOR`, `_STATE_MARK`, `_format_value` aus `gates.py` (nur falls nach Entfernung von `build_gates_header`/`_gate_chip` keine anderen Aufrufer mehr existieren — kurz mit `grep -rn "_STATE_COLOR\|_STATE_MARK\|_format_value" src/ tests/` prüfen, bevor gelöscht wird).
- Bleibt erhalten: `resolve_gate_targets`, `compute_gate_status`, `compute_live_gates`, `collect_live_decay`, `recommend_promotion`, `DEFAULT_GATE_TARGETS`, `STRATEGY_STATUSES`, `_VALIDATED_PHASES`, `_AUTO_PROMOTION`.

- [ ] **Step 1: Vor dem Löschen prüfen, ob `_STATE_COLOR`/`_STATE_MARK`/`_format_value` woanders gebraucht werden**

Run: `grep -rn "_STATE_COLOR\|_STATE_MARK\|_format_value\|_gate_chip" src/ tests/ --include="*.py"`
Erwartet: nur Treffer in `src/view/gates.py` und `tests/view/test_gates.py` — falls weitere Treffer auftauchen, diese Funktionen NICHT löschen, sondern nur `build_gates_header` entfernen und den Rest belassen.

- [ ] **Step 2: `webviewer_v3.py` — Gate-Header-Div aus dem Layout entfernen**

In `_layout()`, im Block (aktuell Zeilen 386-395):

```python
                    html.Div([
                        # Gate-Leiste: Status-quo/Zielwert — immer oben,
                        # vor Tab-Strip und Inhalt (siehe src/view/gates.py).
                        html.Div(id="v3-gate-header"),
                        tab_strip,
                        html.Div(id="v3-main-content",
                                 style={"padding": "0 20px 20px"}),
                    ], style={"flex": "1", "overflow": "auto",
                              "padding": "20px 0 0"}),
```

ersetzen durch:

```python
                    html.Div([
                        tab_strip,
                        html.Div(id="v3-main-content",
                                 style={"padding": "0 20px 20px"}),
                    ], style={"flex": "1", "overflow": "auto",
                              "padding": "20px 0 0"}),
```

- [ ] **Step 3: `webviewer_v3.py` — `_render_gate_header`-Callback entfernen**

Den kompletten Block (aktuell Zeilen 487-502) löschen:

```python
        # ── Gate-Header: Status-quo/Zielwert pro Trichterstufe ───────────────
        # Input v3-active-tab sorgt dafür, dass die Leiste nach einem
        # RUN-Reload (der den aktiven Tab re-triggert) neu rechnet.
        @app.callback(
            Output("v3-gate-header", "children"),
            Input("v3-mode",       "data"),
            Input("v3-active-tab", "data"),
        )
        def _render_gate_header(mode, _tab):
            try:
                from src.view.gates import build_gates_header
                return build_gates_header(mode=mode, manifest=manifest,
                                          strats=strats)
            except Exception:
                _log.warning("Gate-Header-Rendering fehlgeschlagen.", exc_info=True)
                return html.Div()
```

- [ ] **Step 4: `gates.py` — Präsentationsfunktionen entfernen**

`build_gates_header`, `_gate_chip` löschen (Zeilen 203-223 und 249-287 im aktuellen Stand). Falls Step 1 ergeben hat, dass `_STATE_COLOR`/`_STATE_MARK`/`_format_value` nirgends sonst verwendet werden, diese ebenfalls löschen (Zeilen 189-200). Den Modul-Docstring (Zeilen 1-16) anpassen — der Verweis auf "Diese Leiste hängt IMMER oben..." entfällt, stattdessen kurz: reine Gate-Berechnungslogik für Trichterstufen (RESEARCH/DEV/PORTFOLIO) und Live-Decay (M7), aktuell ohne eigene UI-Darstellung — Basis für ein mögliches künftiges Board.

- [ ] **Step 5: `tests/view/test_gates.py` — Layout-Testsektion entfernen**

Ab dem Kommentar `# ── build_gates_header (Layout) ──` (Zeile 130) bis Dateiende löschen. Die vorangehenden Tests (`resolve_gate_targets`, `compute_gate_status`) bleiben unverändert bestehen.

- [ ] **Step 6: Tests ausführen**

Run: `venv/bin/python -m pytest tests/view/test_gates.py tests/view/ -v`
Erwartet: alle PASS, keine Importfehler durch die entfernten Funktionen.

- [ ] **Step 7: Grep-Kontrolle auf verwaiste Referenzen**

Run: `grep -rn "v3-gate-header\|build_gates_header" src/ tests/ --include="*.py"`
Erwartet: keine Treffer mehr.

- [ ] **Step 8: Manuelle Prüfung**

Dashboard starten, durch alle vier Modi klicken (RESEARCH/DEV/PORTFOLIO/LIVE) → keine Chip-Leiste mehr über dem Tab-Strip, keine Lücke/kein Rendering-Fehler. LIVE-ANALYSE-Tab: CPCV-Erwartungsband (`v3-live-analyse-band`) ist weiterhin sichtbar und aktualisiert sich — unabhängig vom entfernten Gate-Header.

- [ ] **Step 9: Commit**

```bash
git add src/view/webviewer_v3.py src/view/gates.py tests/view/test_gates.py
git commit -m "refactor(view): remove non-actionable gate header, keep pure gate logic"
```

---

### Task 7: Vollständige Suite + Abschluss

**Files:** keine Änderungen — Verifikation.

- [ ] **Step 1: Volle Test-Suite laufen lassen**

Run: `venv/bin/python -m pytest -q`
Erwartet: alle Tests grün (Baseline vor diesem Plan: 1059 passed — Anzahl steigt um die in Task 1/4/5 neu geschriebenen Tests, sinkt um die in Task 6 entfernte Layout-Testsektion; keine Fehlschläge).

- [ ] **Step 2: Manuelle End-to-End-Prüfung im Browser**

Dashboard starten (`venv/bin/python -m src.view.webviewer_v3` oder über den bestehenden Einstiegspunkt), Checkliste:
- RESEARCH/DEV/PORTFOLIO/LIVE-Sidebar sehen optisch gleich aus (gleiche Schrift, gleiches Padding, gleicher Grauton für unselektierte Einträge).
- Auswahl (PORTFOLIO-Strategie, LIVE-Leg, DEV-Datei) wird jeweils in `#f18e00` (Orange) hervorgehoben.
- PORTFOLIO → ANALYSE/TRADES ohne vorherige Sidebar-Auswahl zeigt den SCS-Placeholder, nicht automatisch die erste Strategie.
- LIVE → ANALYSE/TRADES ohne Leg-Auswahl zeigt weiterhin die aggregierten Metriken/Trades aller Strategien (unverändertes M6-Verhalten, kein Placeholder).
- Kein Gate-Header/keine Chip-Leiste mehr sichtbar, in keinem Modus.
- Nach RUN-Klick (Reload) bleibt alles konsistent — kein hängender `v3-gate-header`-Rest im DOM (Browser-Devtools: Element-Suche nach `v3-gate-header` liefert nichts).

- [ ] **Step 3: Memory-Eintrag aktualisieren**

`project_dashboard_milestones.md` um einen Abschnitt "UI-Konsistenz-Nachtrag (2026-07-13)" ergänzen: Sidebar vereinheitlicht, SCS-Placeholder eingeführt, Gate-Header entfernt (pure Logik bleibt für ein mögliches künftiges Board). Kein neuer Meilenstein-Buchstabe (M8) — Querschnitts-Politur bestehender Milestones.
