# CSS Grid v3-Hülle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Zoom/Resize-Clipping in v3 beheben (Ursache: Flex-Items ohne `min-width:0`), mit eigenem CSS Grid statt Flexbox — kein Drittanbieter.

**Architektur:** Siehe `docs/superpowers/specs/2026-07-23-css-grid-v3-shell-design.md`.

## Global Constraints

- v2 bleibt unangetastet.
- Keine ID-/Callback-Änderungen — reine Style-/Struktur-Änderung.
- `tests/view/` muss nach jedem Schritt grün bleiben.

---

### Task 1: `.v3-body-grid` — Hülle auf Grid (höchstes Risiko, Checkpoint danach)

**Files:** `src/view/assets/style.css`, `src/view/webviewer_v3.py:413-423`

- [ ] CSS-Klasse ergänzen:
```css
/* ── v3-body-grid: Sidebar/Main als Grid statt Flex ─────────────
   minmax(0, 1fr) statt 1fr: Main-Spalte darf unter ihre
   Content-Breite schrumpfen (Flex/Grid-Default waere min-width:auto,
   das Zoom/Resize-Clipping verursacht). */
.v3-body-grid {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    height: calc(100vh - 43px);
}
```
- [ ] In `webviewer_v3.py` Zeile 423 `style={"display": "flex", "height": "calc(100vh - 43px)"}` → `className="v3-body-grid"`.
- [ ] `venv/bin/python3 -m pytest tests/view/ -q` — muss grün bleiben.
- [ ] Commit.
- [ ] **Checkpoint:** v3 starten (`config.yaml` steht schon auf `v3`), Nutzer um Screenshot bitten (Sidebar links, Main-Content rechts, kein Stacking) bevor Task 2 beginnt.

### Task 2: `.chart-row-grid` + EDGE-Row + responsive Graphs

**Files:** `src/view/assets/style.css`, `src/view/chart_builder.py`

- [ ] CSS-Klasse ergänzen:
```css
.chart-row-grid {
    display: grid;
    grid-auto-flow: column;
    grid-auto-columns: minmax(0, 1fr);
    gap: 16px;
}
```
- [ ] `section_fingerprint` (chart_builder.py ~1045-1057): äußeres `style={"display":"flex","gap":"16px"}` → `className="chart-row-grid"`, beide inneren `style={"flex":"1"}`-Wrapper entfernen (Grid regelt Breite über die Spalte). Beide `dcc.Graph`-`config`-Dicts bekommen `"responsive": True`.
- [ ] EDGE-Row (`_build_analyse_content_row`-ähnliche Methode um Zeile 702): `style={"display":"flex","gap":"16px"}` → `style={"display":"grid","gridTemplateColumns": "minmax(0, 1fr) minmax(0, 42%)" if len(row_items) == 2 else "minmax(0, 1fr)","gap":"16px"}`.
- [ ] `_build_oos_chart` (Zeile ~733-736): `style={"flex":"1"}` → entfernen (Grid-Spalte regelt Breite); `dcc.Graph`-`config` bekommt `"responsive": True`.
- [ ] `_build_mc_block` (Zeile ~787-790): `style={"flex": "0 0 42%"}` → entfernen; `dcc.Graph`-`config` bekommt `"responsive": True`.
- [ ] `sidebar-inner` (Zeile ~1378): `style={"overflowY": "auto", "flex": "1"}` → `style={"overflowY": "auto", "flex": "1", "minHeight": "0"}`.
- [ ] `venv/bin/python3 -m pytest tests/view/ -q` — muss grün bleiben.
- [ ] Commit.
- [ ] Nutzer um finalen Screenshot bitten (Browser-Zoom Cmd+/- auf PORTFOLIO→ANALYSE mit Expectancy Surface testen).
