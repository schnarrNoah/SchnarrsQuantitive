# Sidebar-Klick → Tab-Navigation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Jeder Modus (RESEARCH/DEV/PORTFOLIO/LIVE) bekommt einen Home-Tab, der beim ersten Sidebar-Klick aus dem Placeholder-Zustand erscheint; sobald ein echter Tab aktiv ist, bleibt ein weiterer Sidebar-Klick auf diesem Tab stehen (sticky), statt zurückzuspringen.

**Architecture:** Reine View-Schicht-Änderung. Ein neues Modul-Level-Dict `_HOME_TAB` in `webviewer_v3.py` definiert den Landing-Tab pro Modus. Die vier bestehenden bzw. neuen Sidebar-Klick-Callbacks (PORTFOLIO: `_select_sidebar_strategy`, DEV: `_open_dev_file`, LIVE: `_select_leg` in `live.py`, RESEARCH: neuer `_select_research_card`) folgen alle demselben Muster: `State("v3-active-tab", ...)` lesen, wenn der aktuelle Tab zu diesem Modus gehört → dortbleiben (sticky), sonst → Home-Tab des Modus setzen. `_DEFAULT_TAB` (alle Werte `None`, aus der letzten Session-Runde) bleibt unverändert die Quelle für App-Start/Moduswechsel/URL-Fallback — **das darf durch diesen Plan nicht verändert werden**, sonst verschwindet der SCS-Placeholder beim Start wieder.

**Tech Stack:** Python, Dash (Pattern-Matching Callbacks), Polars (unverändert). Tests via `venv/bin/python -m pytest`.

## Global Constraints

- **App-Start und jeder Moduswechsel zeigen weiterhin den SCS-Placeholder zuerst** (`_DEFAULT_TAB` bleibt `{"research": None, "dev": None, "portfolio": None, "live": None}`, unverändert aus der letzten Session-Runde) — dieser Plan darf das NICHT rückgängig machen. Der Home-Tab-Sprung passiert ausschließlich als Reaktion auf einen Sidebar-Klick, nie automatisch beim Moduswechsel selbst.
- Home-Tab pro Modus (exakte Werte): `{"research": "board", "dev": "editor", "portfolio": "wallet", "live": "chart"}`.
- Sticky-Regel: Ist der aktuell aktive Tab (`v3-active-tab`) einer der Tabs des Modus, in dem gerade geklickt wurde, bleibt er unverändert. Nur wenn der aktive Tab `None` ist (oder zu einem anderen Modus gehört), springt die App auf den Home-Tab.
- Kein zweiter Signal-Code, keine Simulator-/Runner-Änderungen — reine View-Schicht.
- Alle Tests via `venv/bin/python -m pytest` — niemals System-Python.
- Die WALLET-Tabellen-Zeilen-Klick-Logik (`register_wallet_callbacks` in `src/view/tabs/wallet.py`, springt fest nach ANALYSE) ist NICHT Teil dieses Plans — sie bleibt unverändert (eigene, bewusst andere Semantik: "in diese Strategie hineinbohren", kein Sidebar-Klick).
- RESEARCH-Karten bekommen durch diesen Plan NUR die Tab-Navigation (Klick → Modus verlässt den Placeholder, landet auf HYPOTHESEN). Eine "ausgewählte Karte"-Markierung/-Funktion existiert weiterhin nicht — das ist eine vorbestehende, hier nicht zu schließende Lücke.

---

### Task 1: `_HOME_TAB`-Dict + PORTFOLIO-Sidebar-Klick korrigieren

**Files:**
- Modify: `src/view/webviewer_v3.py:56-61` (nach `_DEFAULT_TAB`)
- Modify: `src/view/webviewer_v3.py:687-704` (`_select_sidebar_strategy`)
- Test: `tests/view/test_v3_sidebar_tab_navigation.py` (neu)

**Interfaces:**
- Produces: `_HOME_TAB: dict[str, str]` in `webviewer_v3.py`, Modul-Level-Konstante — `{"research": "board", "dev": "editor", "portfolio": "wallet", "live": "chart"}`. Wird von Task 2 und Task 3 importiert/verwendet.

- [ ] **Step 1: `_HOME_TAB` in `webviewer_v3.py` ergänzen**

Direkt nach der bestehenden `_DEFAULT_TAB`-Definition (aktuell Zeilen 56-61) einfügen:

```python
_DEFAULT_MODE = "portfolio"
# Kein Default-Tab mehr — App-Start und jeder Moduswechsel landen auf dem
# SCS-Placeholder (kein Tab-Button orange), bis der Nutzer explizit einen
# Tab oder eine Sidebar-Zeile klickt.
_DEFAULT_TAB: dict = {"research": None, "dev": None,
                      "portfolio": None, "live": None}

# Der Tab, der beim ERSTEN Sidebar-Klick nach dem Placeholder-Zustand
# erscheint (Klick auf eine Research-Karte / Dev-Datei / Portfolio-
# Strategie / Live-Leg). Ist bereits ein Tab des jeweiligen Modus aktiv,
# bleibt dieser stattdessen stehen (sticky) — siehe die vier
# Sidebar-Klick-Callbacks weiter unten.
_HOME_TAB = {"research": "board", "dev": "editor",
             "portfolio": "wallet", "live": "chart"}
```

(Die bestehenden Zeilen 56-61 bleiben unverändert — `_HOME_TAB` ist rein additiv.)

- [ ] **Step 2: Fehlschlagenden Test schreiben**

```python
# tests/view/test_v3_sidebar_tab_navigation.py
from __future__ import annotations

from dash import no_update

from src.view.webviewer_v3 import _HOME_TAB, _MODE_TABS


def test_home_tab_covers_all_four_modes():
    assert set(_HOME_TAB.keys()) == set(_MODE_TABS.keys())


def test_home_tab_values_are_real_tabs_of_their_mode():
    for mode, home in _HOME_TAB.items():
        tab_ids = {tab_id for _, tab_id in _MODE_TABS[mode]}
        assert home in tab_ids


def test_home_tab_exact_values():
    assert _HOME_TAB == {
        "research": "board", "dev": "editor",
        "portfolio": "wallet", "live": "chart",
    }
```

- [ ] **Step 3: Test ausführen — muss fehlschlagen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py -v`
Erwartet: FAIL mit `ImportError: cannot import name '_HOME_TAB'`

- [ ] **Step 4: Step 1 umsetzen, Test erneut ausführen — muss passen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py -v`
Erwartet: PASS (3/3)

- [ ] **Step 5: `_select_sidebar_strategy` korrigieren (PORTFOLIO)**

Aktueller Code (`webviewer_v3.py:687-704`):

```python
        # ── Sidebar: Item-Klick → Strategie wählen ───────────────────────────
        # WALLET ist portfolio-weit; von dort springt die Auswahl nach
        # ANALYSE, sonst bleibt der aktive Tab stehen.
        @app.callback(
            Output("v3-selected-strategy", "data"),
            Output("v3-active-tab", "data", allow_duplicate=True),
            Input({"type": "sidebar-item", "name": ALL}, "n_clicks"),
            State("v3-active-tab", "data"),
            prevent_initial_call=True,
        )
        def _select_sidebar_strategy(n_clicks_list, active_tab):
            if not any(n for n in (n_clicks_list or []) if n):
                return no_update, no_update
            trig = callback_context.triggered_id
            if not isinstance(trig, dict) or trig.get("name") not in strats:
                return no_update, no_update
            new_tab = active_tab if active_tab in ("analyse", "trades") else "analyse"
            return trig["name"], new_tab
```

Ersetzen durch:

```python
        # ── Sidebar: Item-Klick → Strategie wählen ───────────────────────────
        # Erster Klick aus dem Placeholder-Zustand (active_tab ist None oder
        # gehört zu einem anderen Modus) → Home-Tab (WALLET). Ist bereits ein
        # PORTFOLIO-Tab aktiv, bleibt er stehen (sticky).
        @app.callback(
            Output("v3-selected-strategy", "data"),
            Output("v3-active-tab", "data", allow_duplicate=True),
            Input({"type": "sidebar-item", "name": ALL}, "n_clicks"),
            State("v3-active-tab", "data"),
            prevent_initial_call=True,
        )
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

- [ ] **Step 6: Pure-Logik-Test für die neue Sticky/Home-Regel ergänzen**

An `tests/view/test_v3_sidebar_tab_navigation.py` anhängen:

```python
def _resolve_new_tab(*, mode: str, active_tab: "str | None") -> str:
    """Testet die Sticky/Home-Regel isoliert von Dash — dieselbe Logik wie
    in _select_sidebar_strategy / _open_dev_file / _select_research_card /
    live.py::_select_leg."""
    tab_ids = {tab_id for _, tab_id in _MODE_TABS[mode]}
    return active_tab if active_tab in tab_ids else _HOME_TAB[mode]


def test_sticky_rule_first_click_from_placeholder_goes_home():
    assert _resolve_new_tab(mode="portfolio", active_tab=None) == "wallet"


def test_sticky_rule_stays_on_current_tab_of_same_mode():
    assert _resolve_new_tab(mode="portfolio", active_tab="trades") == "trades"


def test_sticky_rule_ignores_tab_from_other_mode():
    assert _resolve_new_tab(mode="portfolio", active_tab="chart") == "wallet"
```

- [ ] **Step 7: Tests ausführen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py tests/view/ -v`
Erwartet: alle PASS.

- [ ] **Step 8: Bestehenden Test auf das alte Verhalten prüfen**

Run: `grep -rn "analyse.*trades\|_select_sidebar_strategy" tests/view/test_v3_wallet_merge.py tests/view/test_wallet_tab.py`

Falls ein Test explizit voraussetzt, dass ein Sidebar-Klick bei `active_tab=None` nach `"analyse"` statt `"wallet"` springt, diesen Test auf das neue, korrekte Verhalten anpassen (Assertion auf `"wallet"` statt `"analyse"`). Sollte kein solcher Test existieren (wahrscheinlich, da dieses Detail bisher nirgends isoliert getestet war), keine Änderung nötig.

- [ ] **Step 9: Volle Suite**

Run: `venv/bin/python -m pytest tests/view/ -v`
Erwartet: alle PASS.

- [ ] **Step 10: Commit**

```bash
git add src/view/webviewer_v3.py tests/view/test_v3_sidebar_tab_navigation.py
git commit -m "fix(view): portfolio sidebar click lands on home tab, stays sticky"
```

---

### Task 2: DEV-Sidebar-Klick löst Tab-Navigation aus

**Files:**
- Modify: `src/view/webviewer_v3.py:855-865` (`_open_dev_file`)

**Interfaces:**
- Consumes: `_HOME_TAB`, `_MODE_TABS` (aus Task 1).
- Ändert die Signatur von `_open_dev_file`: zusätzlicher `Output("v3-active-tab", ...)` und `State("v3-active-tab", "data")`. Kein anderer Callback greift auf `_open_dev_file` selbst zu (es ist keine benannte, exportierte Funktion — nur ein Callback-Closure), daher keine Auswirkung auf andere Tasks.

- [ ] **Step 1: Aktuellen Code lesen und ersetzen**

Aktueller Code (`webviewer_v3.py:855-865`):

```python
        # ── Sidebar DEV-file click → editor file store ───────────────────────
        @app.callback(
            Output("v3-editor-file", "data", allow_duplicate=True),
            Input({"type": "v3-dev-file", "name": ALL}, "n_clicks"),
            prevent_initial_call=True,
        )
        def _open_dev_file(_clicks):
            trig = callback_context.triggered_id
            if not isinstance(trig, dict):
                return no_update
            return trig.get("name", no_update)
```

Ersetzen durch:

```python
        # ── Sidebar DEV-file click → editor file store + Tab-Navigation ──────
        # Erster Klick aus dem Placeholder-Zustand → Home-Tab (EDITOR). Ist
        # bereits ein DEV-Tab aktiv (EDITOR oder CONFIG), bleibt er stehen.
        @app.callback(
            Output("v3-editor-file", "data", allow_duplicate=True),
            Output("v3-active-tab",  "data", allow_duplicate=True),
            Input({"type": "v3-dev-file", "name": ALL}, "n_clicks"),
            State("v3-active-tab", "data"),
            prevent_initial_call=True,
        )
        def _open_dev_file(_clicks, active_tab):
            trig = callback_context.triggered_id
            if not isinstance(trig, dict):
                return no_update, no_update
            dev_tab_ids = {tab_id for _, tab_id in _MODE_TABS["dev"]}
            new_tab = active_tab if active_tab in dev_tab_ids else _HOME_TAB["dev"]
            return trig.get("name", no_update), new_tab
```

- [ ] **Step 2: Bestehende Tests prüfen**

Run: `grep -rln "_open_dev_file\|v3-dev-file" tests/view/*.py`

Für jede gefundene Datei prüfen, ob ein Test die alte 1-Output-Signatur voraussetzt (z.B. über `app.callback_map[...]["callback"].__wrapped__` mit nur einem erwarteten Rückgabewert). Falls ja, den Testaufruf auf zwei erwartete Rückgabewerte (`file, tab`) anpassen — die eigentliche Assertion zum Dateinamen bleibt unverändert, es kommt nur ein zweiter Wert (`tab`) hinzu.

- [ ] **Step 3: Volle Suite**

Run: `venv/bin/python -m pytest tests/view/ -v`
Erwartet: alle PASS, keine Duplicate-Callback-Output-Fehler beim App-Build.

- [ ] **Step 4: Commit**

```bash
git add src/view/webviewer_v3.py
git commit -m "fix(view): dev sidebar file click lands on home tab, stays sticky"
```

---

### Task 3: RESEARCH-Sidebar-Klick löst Tab-Navigation aus (neuer Callback)

**Files:**
- Modify: `src/view/webviewer_v3.py` (neuer Callback, direkt nach `_open_dev_file`, vor dem Docs-Panel-Abschnitt — aktuell Zeile ~867 `# ── Docs panel`)

**Interfaces:**
- Consumes: `_HOME_TAB`, `_MODE_TABS` (aus Task 1), bestehende Pattern-ID `{"type": "v3-res-card", "id": ALL}` (aus der Sidebar-Renderfunktion, unverändert).
- Produces: keine neue Store — nur `Output("v3-active-tab", ...)`. Es existiert bewusst KEIN "ausgewählte Karte"-State (vorbestehende Lücke, siehe Global Constraints).

- [ ] **Step 1: Callback einfügen**

Direkt vor dem Kommentar `# ── Docs panel ───...` (aktuell nach `_open_dev_file`, Zeile ~866) einfügen:

```python
        # ── Sidebar: Research-Karte klickt → Tab-Navigation ──────────────────
        # Karten haben (noch) keinen eigenen Auswahl-State — der Klick löst
        # nur die Placeholder→Home-Tab-Navigation aus (HYPOTHESEN), damit
        # RESEARCH nicht dauerhaft auf dem SCS-Placeholder hängen bleibt.
        @app.callback(
            Output("v3-active-tab", "data", allow_duplicate=True),
            Input({"type": "v3-res-card", "id": ALL}, "n_clicks"),
            State("v3-active-tab", "data"),
            prevent_initial_call=True,
        )
        def _select_research_card(n_clicks_list, active_tab):
            if not any(n for n in (n_clicks_list or []) if n):
                return no_update
            research_tab_ids = {tab_id for _, tab_id in _MODE_TABS["research"]}
            return active_tab if active_tab in research_tab_ids \
                   else _HOME_TAB["research"]
```

- [ ] **Step 2: Test ergänzen**

An `tests/view/test_v3_sidebar_tab_navigation.py` anhängen:

```python
def test_research_card_callback_registered():
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = {}
    app = v._build_app()
    assert any("v3-res-card" in key and "v3-active-tab" in key
               for key in app.callback_map), \
        "Research-Karten-Klick-Callback fehlt"
```

- [ ] **Step 3: Test ausführen — muss vor Step 1 fehlschlagen, danach passen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py::test_research_card_callback_registered -v`
Erwartet (vor Step 1): FAIL (Assertion). Nach Step 1: PASS.

- [ ] **Step 4: Volle Suite**

Run: `venv/bin/python -m pytest tests/view/ -v`
Erwartet: alle PASS.

- [ ] **Step 5: Commit**

```bash
git add src/view/webviewer_v3.py tests/view/test_v3_sidebar_tab_navigation.py
git commit -m "feat(view): research card click lands on home tab (HYPOTHESEN)"
```

---

### Task 4: LIVE-Leg-Klick löst Tab-Navigation aus

**Files:**
- Modify: `src/view/tabs/live.py:256-270` (`_select_leg`)
- Test: `tests/view/test_v3_live_tab.py` (ergänzen)

**Interfaces:**
- `live.py` importiert NICHT aus `webviewer_v3.py` (Zirkularitätsrisiko — `webviewer_v3.py` importiert bereits `register_live_callbacks` aus `live.py`). Die LIVE-Tab-IDs und der Home-Tab werden daher direkt in `live.py` als lokale Konstanten definiert, nicht aus `_MODE_TABS`/`_HOME_TAB` importiert.
- Ändert die Signatur von `_select_leg`: zusätzlicher `Output("v3-active-tab", ..., allow_duplicate=True)` und `State("v3-active-tab", "data")`.

- [ ] **Step 1: Lokale Konstante in `live.py` ergänzen**

Nach `LEG_SEPARATOR = "||"` (aktuell Zeile 51) einfügen:

```python
LEG_SEPARATOR = "||"   # Pattern-ID-Encoding: "Strategie||TICKER"

# Tab-IDs des LIVE-Modus + Home-Tab — dupliziert aus webviewer_v3.py's
# _MODE_TABS["live"]/_HOME_TAB["live"], da live.py nicht aus webviewer_v3.py
# importieren darf (umgekehrte Importrichtung existiert bereits).
_LIVE_TAB_IDS = {"chart", "analyse", "trades"}
_LIVE_HOME_TAB = "chart"
```

- [ ] **Step 2: `_select_leg` anpassen**

Aktueller Code (`live.py:256-270`):

```python
    # ── Sidebar-Leg-Klick → Leg-Store + Chart-Symbol ─────────────────────────
    @app.callback(
        Output("v3-live-selected-leg", "data"),
        Output("v3-live-symbol", "value", allow_duplicate=True),
        Input({"type": "v3-live-leg", "name": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def _select_leg(n_clicks_list):
        if not any(n for n in (n_clicks_list or []) if n):
            return no_update, no_update
        trig = callback_context.triggered_id
        if not isinstance(trig, dict) or LEG_SEPARATOR not in str(trig.get("name", "")):
            return no_update, no_update
        strategy, ticker = str(trig["name"]).split(LEG_SEPARATOR, 1)
        return {"strategy": strategy, "ticker": ticker}, ticker
```

Ersetzen durch:

```python
    # ── Sidebar-Leg-Klick → Leg-Store + Chart-Symbol + Tab-Navigation ────────
    # Erster Klick aus dem Placeholder-Zustand → Home-Tab (CHART). Ist
    # bereits ein LIVE-Tab aktiv, bleibt er stehen (sticky).
    @app.callback(
        Output("v3-live-selected-leg", "data"),
        Output("v3-live-symbol", "value", allow_duplicate=True),
        Output("v3-active-tab", "data", allow_duplicate=True),
        Input({"type": "v3-live-leg", "name": ALL}, "n_clicks"),
        State("v3-active-tab", "data"),
        prevent_initial_call=True,
    )
    def _select_leg(n_clicks_list, active_tab):
        if not any(n for n in (n_clicks_list or []) if n):
            return no_update, no_update, no_update
        trig = callback_context.triggered_id
        if not isinstance(trig, dict) or LEG_SEPARATOR not in str(trig.get("name", "")):
            return no_update, no_update, no_update
        strategy, ticker = str(trig["name"]).split(LEG_SEPARATOR, 1)
        new_tab = active_tab if active_tab in _LIVE_TAB_IDS else _LIVE_HOME_TAB
        return {"strategy": strategy, "ticker": ticker}, ticker, new_tab
```

- [ ] **Step 3: Bestehende Tests auf die neue 3-Output-Signatur prüfen**

Run: `grep -n "_select_leg" tests/view/test_v3_live_tab.py`

Falls ein Test die Callback-Funktion direkt aufruft und ein 2-Tupel erwartet, auf ein 3-Tupel (`leg, symbol, tab`) umstellen. Die bestehenden Assertions zu `leg`/`symbol` bleiben unverändert.

- [ ] **Step 4: Test für die neue Tab-Navigation ergänzen**

An `tests/view/test_v3_live_tab.py` anhängen:

```python
def test_select_leg_lands_on_home_tab_from_placeholder():
    from src.view.tabs.live import LEG_SEPARATOR, _LIVE_HOME_TAB, register_live_callbacks
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3()
    v._strats = {}
    app = v._build_app()
    key = next(k for k in app.callback_map
               if "v3-live-leg" in k and "v3-active-tab" in k)
    fn = app.callback_map[key]["callback"].__wrapped__

    out = fn([1], None)  # active_tab=None → Placeholder-Zustand
    assert out[2] == _LIVE_HOME_TAB


def test_select_leg_stays_on_current_live_tab():
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3()
    v._strats = {}
    app = v._build_app()
    key = next(k for k in app.callback_map
               if "v3-live-leg" in k and "v3-active-tab" in k)
    fn = app.callback_map[key]["callback"].__wrapped__

    out = fn([1], "trades")  # bereits auf TRADES
    assert out[2] == "trades"
```

- [ ] **Step 5: Tests ausführen**

Run: `venv/bin/python -m pytest tests/view/test_v3_live_tab.py -v`
Erwartet: alle PASS.

- [ ] **Step 6: Volle Suite**

Run: `venv/bin/python -m pytest tests/view/ -v`
Erwartet: alle PASS, keine Duplicate-Callback-Output-Fehler.

- [ ] **Step 7: Commit**

```bash
git add src/view/tabs/live.py tests/view/test_v3_live_tab.py
git commit -m "fix(view): live leg click lands on home tab, stays sticky"
```

---

### Task 5: Verifikation — SCS-Start-Verhalten bleibt erhalten + volle Suite

**Files:** keine Änderungen — reine Verifikation.

- [ ] **Step 1: Regressionstest für den SCS-Start explizit schreiben**

An `tests/view/test_v3_sidebar_tab_navigation.py` anhängen — dieser Test ist der explizite Wächter für die Anforderung "App-Start zeigt SCS in allen vier Modi, unabhängig vom Sidebar-Klick-Fix":

```python
def test_all_modes_start_with_no_active_tab():
    """App-Start / Moduswechsel dürfen NIE automatisch auf einen Tab
    springen — nur ein Sidebar-Klick darf das (siehe _resolve_new_tab)."""
    from src.view.webviewer_v3 import _DEFAULT_TAB
    assert _DEFAULT_TAB == {"research": None, "dev": None,
                            "portfolio": None, "live": None}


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
```

- [ ] **Step 2: Test ausführen**

Run: `venv/bin/python -m pytest tests/view/test_v3_sidebar_tab_navigation.py -v`
Erwartet: alle PASS (insgesamt 9 Tests in dieser Datei: 3 aus Task 1 Step 2, 3 aus Task 1 Step 6, 1 aus Task 3 Step 2, 2 aus diesem Task).

- [ ] **Step 3: Volle Suite**

Run: `venv/bin/python -m pytest -q`
Erwartet: alle Tests grün, keine Regressionen gegenüber dem Stand vor diesem Plan (1062 passed, 5 deselected + die neu hinzugekommenen Tests aus diesem Plan).

- [ ] **Step 4: Manuelle Prüfung (Checkliste für den Nutzer, da kein Browser-Zugriff in der Session)**

- App neu starten (Dash läuft mit `use_reloader=False` — kein Hot-Reload).
- App öffnen → SCS-Placeholder erscheint sofort in PORTFOLIO (Default-Modus), kein Tab orange.
- Zu RESEARCH wechseln → SCS-Placeholder, kein Tab orange. Eine Karte klicken → HYPOTHESEN erscheint.
- Zu DEV wechseln → SCS-Placeholder. Eine Datei klicken → EDITOR erscheint.
- Zu PORTFOLIO wechseln → SCS-Placeholder (nicht mehr WALLET automatisch!). Eine Strategie in der Sidebar klicken → WALLET erscheint.
- Auf ANALYSE-Tab klicken (manuell) → bleibt auf ANALYSE. Jetzt eine ANDERE Strategie in der Sidebar klicken → bleibt auf ANALYSE (springt NICHT zurück zu WALLET).
- Auf TRADES-Tab klicken → bleibt auf TRADES bei weiteren Sidebar-Klicks.
- Zu LIVE wechseln → SCS-Placeholder. Ein aktives Leg klicken → CHART erscheint. Auf ANALYSE klicken, dann ein anderes Leg klicken → bleibt auf ANALYSE.
- Zurück zu PORTFOLIO wechseln → wieder SCS-Placeholder (Moduswechsel resettet immer, das ist gewollt).

- [ ] **Step 5: Memory-Eintrag ergänzen**

`project_dashboard_milestones.md`, Abschnitt "Nachtrag 2026-07-13" um einen Satz ergänzen: Sidebar-Klick-Navigation korrigiert — `_HOME_TAB` pro Modus + Sticky-Regel (aktueller Tab bleibt bei weiteren Sidebar-Klicks im selben Modus stehen, nur der erste Klick aus dem Placeholder-Zustand springt zum Home-Tab). `_DEFAULT_TAB` (App-Start/Moduswechsel → SCS) bleibt davon unberührt.
