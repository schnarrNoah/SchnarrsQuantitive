# CSS Grid für v3-Hülle + Chart-Reihen (2026-07-23)

Ersetzt den dmc-Ansatz aus `2026-07-23-v4-dmc-shell-design.md` (abgebrochen) —
gleiches Ziel (Zoom/Resize-Clipping beheben), diesmal mit reinem, selbst
geschriebenem CSS statt einer Drittanbieter-Library.

## Problem

- v3-Hülle (`webviewer_v3.py`, Body-Row) ist `display:flex` mit dem
  Magic-Number-Hack `height: calc(100vh - 43px)`.
- 4 Stellen in `chart_builder.py` haben `flex:"1"`/`flex:"0 0 42%"` ohne
  `minWidth:0` — Flex-Items verweigern per Default das Schrumpfen unter
  ihre Content-Breite (`min-width:auto`), dadurch Clipping bei Zoom/
  schmalem Fenster. Sichtbarster Fall: Expectancy Surface
  (`section_fingerprint`, Zeile 1046-1057).
- 0 der ~20 `dcc.Graph`-Aufrufe im Projekt haben `config={"responsive": True}`
  — Plotly reagiert nicht auf Container-Breitenänderungen.
- 0 CSS-Grid-Nutzung im Projekt bisher.

## Entscheidung

CSS Grid mit `minmax(0, ...)`-Spalten statt Flexbox an den betroffenen
Stellen — der Kern-Vorteil: die Schrumpf-Grenze wird EINMAL auf der
Grid-Spalte deklariert (`minmax(0, 1fr)`) statt auf jedem Kind einzeln
(`minWidth:0`), das ist robuster gegen zukünftig vergessene Einzelfixes.

1. **`.v3-body-grid`** (neue CSS-Klasse) ersetzt den `display:flex`-Body-Row
   in `webviewer_v3.py`: `grid-template-columns: auto minmax(0, 1fr)`
   (Sidebar-Spalte / Main-Spalte). `height: calc(100vh - 43px)` bleibt —
   das ist v3s bestehender, funktionierender Mechanismus fürs Banner-Offset,
   wird nicht anders gelöst.
2. **`.chart-row-grid`** (neue CSS-Klasse) ersetzt `display:flex;gap:16px`
   für 2-Graph-Reihen mit Gleichverteilung (`section_fingerprint`):
   `grid-auto-flow:column; grid-auto-columns:minmax(0, 1fr)`.
3. **EDGE-Row** (OOS Equity 58% / Monte Carlo 42%) behält ihre asymmetrische
   Aufteilung, dafür inline `gridTemplateColumns` statt einer generischen
   Klasse (einziger Call-Site mit Nicht-50/50-Split).
4. Betroffene `dcc.Graph`-Aufrufe bekommen `config={"responsive": True}`
   ergänzt (Höhe bleibt fix über `_style_fig(height=...)`, nur Breite wird
   responsive — das ist der eigentliche Clipping-Fix bei Zoom/Resize).
5. `sidebar-inner` (`flex:"1"` in einer `flexDirection:column`-Sidebar)
   bekommt `minHeight:"0"` ergänzt — Analogon zu `minWidth:0`, aber für die
   vertikale Achse.

## Betroffene Komponenten

- `src/view/assets/style.css` — 2 neue Klassen (`.v3-body-grid`,
  `.chart-row-grid`).
- `src/view/webviewer_v3.py` — Body-Row-`style=` → `className="v3-body-grid"`.
- `src/view/chart_builder.py` — 3 Stellen: EDGE-Row (inline Grid), 
  `section_fingerprint` (`className="chart-row-grid"` + 2×
  `responsive:True`), `sidebar-inner` (`minHeight:"0"`), `_build_oos_chart`/
  `_build_mc_block` Graphs (`responsive:True`).

## Out of Scope

- v2 bleibt unangetastet.
- Kein Python-Helper (`grid_row()`) — nur 2 Call-Sites, eine generische
  Klasse plus ein inline Sonderfall reichen, eine Abstraktion dafür wäre
  verfrüht.
- Restliche Tab-Inhalte (Sidebar-Items, Docs-Panel, etc.) unverändert.

## Tests

Keine automatisierten UI-Tests für Layout/CSS. Verifikation: bestehende
`tests/view/`-Suite muss grün bleiben (reine Struktur-/Style-Änderung,
keine ID-/Callback-Änderung). Visuell: Screenshot-Checkpoint nach der
Hüllen-Umstellung (Schritt 1, höchstes Risiko), bevor die kleineren
Graph-Fixes folgen.
