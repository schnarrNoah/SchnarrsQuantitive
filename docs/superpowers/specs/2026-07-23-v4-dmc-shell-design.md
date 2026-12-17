# V4 — Dash Mantine Components Hülle (2026-07-23)

> **ABGEBROCHEN (2026-07-23):** Nach Implementierung + mehreren Fix-Runden
> (Selektor-Kollisionen, `position:fixed`-Konflikte mit dem statischen
> SCS-Header, Inline-Style-Überschreibung von Mantines eigenem CSS) hat sich
> gezeigt, dass dmc/AppShell strukturell schlecht mit dem bestehenden,
> handgeschriebenen `style.css` harmoniert — jede Diagnose musste blind per
> Screenshot-Runde erfolgen (kein Browser/DevTools-Zugriff in der Agent-Umgebung).
> v4-Code wurde vollständig entfernt, `config.yaml` zurück auf `v3`. Der
> eigentliche Zoom/Resize-Clipping-Bug (Anlass dieser Spec) wird stattdessen
> mit reinem CSS Grid direkt auf v3 gelöst (kein Drittanbieter-Layout-System).
> Diese Spec bleibt als Dokumentation des gescheiterten Ansatzes stehen.

## Problem

Die v3-Hülle (Banner + Sidebar + Main-Area) ist ein handgerollter
Flex-Container mit `height: calc(100vh - 43px)` als Magic-Number-Hack.
Browser-Zoom (Cmd +/-) und Fenster-Resize bringen Inhalte zum Clippen —
konkret beobachtet an der Expectancy Surface
(`chart_builder.py::section_fingerprint`, Flex-Row `flex:"1"` ohne
`minWidth:0`). Das Muster (`flex:"1"` ohne `minWidth`) kommt 5x in
`chart_builder.py` vor, keiner der 11 `dcc.Graph`-Aufrufe im Projekt hat
`config={"responsive": True}`. Es gibt aktuell 0 CSS-Grid-Nutzung im
Projekt.

## Entscheidung

Statt v3 selbst umzubauen: **neue Version v4**, die nur die äußere Hülle
auf `dash-mantine-components` (dmc) umstellt — Tab-Inhalte, Karten,
Charts bleiben unverändert. `VisualizerV4` erbt von `VisualizerV3` und
überschreibt ausschließlich `_layout()`; `_register_callbacks()` (~850
Zeilen: URL-Routing, Mode-Switching, DEV-Editor, RUN-Button) wird
unverändert geerbt, weil Dash-Callbacks nur an Element-IDs binden, nicht
an Elterncontainer. v3 bleibt zu 100% unangetastet — Fallback über
`config.yaml: dashboard: v3`.

`dmc.AppShell` (`AppShellHeader`/`AppShellNavbar`/`AppShellMain`) ersetzt
den Flex-Container: Banner → Header, Sidebar → Navbar, Tab-Strip+Main-
Content → Main. Alle bestehenden IDs (`v3-banner`, `v3-sidebar-content`,
`v3-tab-strip`, `v3-main-content`, alle Mode-Buttons, Stores) bleiben
identisch. Der bestehende Collapse-Button schreibt künftig auf
`Output("v4-shell", "navbar")` (dmc's eingebauter `collapsed`-State)
statt manuell Breite/Opacity zu animieren.

**Kompatibilitäts-Risiko:** dmc ≥1.0.0 garantiert offiziell nur Dash
2.x/3.x, installiert ist Dash 4.4.1. Erster Implementierungsschritt ist
ein Smoke-Test (`pip install` + minimaler `dmc.AppShell`-Testlauf) —
schlägt der fehl, wird dieser Plan gestoppt und neu bewertet, statt
mitten in der Umstellung zu improvisieren.

## Betroffene Komponenten

1. **`requirements.txt`** — `dash-mantine-components` ergänzen.
2. **`src/view/theme.py`** — neues `DMC_THEME`-Dict, das `C_BG`/
   `C_TEXT`/`C_GRAY`/`C_LINE`/`FONT` in Mantines Theme-Struktur einspeist
   (`forceColorScheme="dark"`, custom `colors`, `fontFamily`), damit dmc
   nicht mit Standard-Indigo/Hell-Look rendert.
3. **`src/view/webviewer_v3.py::VisualizerV3`** — kleiner Refactor:
   `serve(app, label="Dashboard V3", ...)` wird zu
   `serve(app, label=self._LABEL, ...)` mit neuem Klassenattribut
   `_LABEL = "Dashboard V3"`. Einzige Änderung an v3.
4. **`src/view/webviewer_v4.py`** (neu) — `class VisualizerV4(VisualizerV3)`:
   - `_LABEL = "Dashboard V4"`
   - `_layout()` überschrieben: baut Banner/Sidebar/Docs-Panel-Inhalte
     bewusst als Kopie der v3-Bausteine (gleiche IDs), nicht als
     gemeinsam extrahierte Helper — hält den Diff auf v4 beschränkt und
     v3 bei nur einer Zeile Änderung. Wrapped in
     `dmc.AppShell(..., id="v4-shell")` statt `html.Div`, ganzes Layout
     in `dmc.MantineProvider(theme=DMC_THEME, forceColorScheme="dark",
     ...)`. Extraktion gemeinsamer Helper ist ein möglicher Folge-Schritt,
     falls sich v4 bewährt — nicht Teil dieses MVP.
   - Collapse-Callback-Override für `Output("v4-shell", "navbar")`.
5. **`src/view/registry.py`** — `_load_v4()` + Eintrag `"v4"` in
   `_BACKENDS`.
6. **`config.yaml`** — `dashboard: v4` zum Testen (Rückfall auf `v3` ist
   ein Einzeiler).

## Out of Scope

- v3 bleibt inhaltlich unangetastet (nur das `_LABEL`-Refactor).
- v2 bleibt unangetastet.
- Tab-Inhalte/Karten/Charts bleiben `html.Div`/`dcc.Graph` — keine
  Migration der Panel-Innereien auf dmc-Komponenten.
- Der Expectancy-Surface-Clipping-Bug (`minWidth:0` fehlt, `dcc.Graph`
  ohne `responsive:True`) ist ein Content-Bug innerhalb eines Panels,
  kein Hüllen-Bug — wird durch den Shell-Tausch NICHT automatisch
  behoben. Separater Fix, nicht Teil dieser Umstellung.

## Tests

Keine bestehenden automatisierten Tests für View-Callbacks (nur
`tests/view/test_data_prep.py` für den Daten-Contract). Manuell: v4
starten, alle 6 Modi durchklicken, Sidebar ein-/ausklappen, Docs-Panel
öffnen, Browser-Zoom (Cmd +/-) und Fenster-Resize prüfen — insbesondere
dass Banner/Sidebar/Main nicht mehr clippen.
