# Sidebar-Konsistenz, SCS-Branding-Placeholder, Gate-Header-Entfernung — Design

**Datum:** 2026-07-13
**Kontext:** Nutzer-Review nach M1–M7 (Dashboard v3): Sidebar sieht in jedem Modus (RESEARCH/DEV/PORTFOLIO/LIVE) anders aus (Farben, Formatierung, keine einheitliche Auswahl-Hervorhebung). Der Gate-Header ("Status-quo/Zielwert" über dem Tab-Strip) liefert im aktuellen Zustand keinen Mehrwert und soll entfernt werden. Beim Start bzw. wenn nichts ausgewählt ist, soll statt einer stillen Default-Auswahl ein zentrales SCS-Branding erscheinen.

## 1. Sidebar-Konsistenz

**Ist-Zustand (verifiziert im Code):**
- PORTFOLIO (`ChartBuilder.build_sidebar`): nutzt `SIDEBAR_ITEM_STYLE`/`_ACTIVE` aus `chart_builder.py` — einzige Sidebar mit Auswahl-Hervorhebung (Orange `#f18e00`, Callback `_highlight_sidebar_item` in `webviewer_v3.py`, Pattern-ID `{"type": "sidebar-item"}`).
- LIVE (`webviewer_v3._sidebar`, Zweig `mode=="live"`): ad-hoc Style-Dict, keine Auswahl-Hervorhebung — nur aktiv/inaktiv (Grauton `#555555`) für `active: false`-Strategien.
- DEV (Datei-Liste): ad-hoc Style-Dict, keine Auswahl-Hervorhebung, obwohl `v3-editor-file` den gewählten Dateinamen bereits trägt.
- RESEARCH (Signal-Karten): ad-hoc Style-Dict, kein Auswahl-Store vorhanden — Klick auf eine Karte tut aktuell nichts (vorbestehende Lücke, nicht Teil dieses Tasks).

**Ziel:** Alle vier Sidebars nutzen dieselben Basis-Styles (`SIDEBAR_ITEM_STYLE`, `SIDEBAR_ITEM_STYLE_ACTIVE`, `SIDEBAR_CHILD_STYLE`, `SIDEBAR_CHILD_STYLE_ACTIVE` aus `chart_builder.py`) und denselben Abschnitts-Header-Stil (die "STRATEGIES"/"LIVE-TEST · LEGS"/"HYPOTHESEN"-Labels sind bereits identisch formatiert, aber dreifach dupliziert — wird zu einem Helfer extrahiert). Wo ein Auswahl-Store existiert (LIVE: `v3-live-selected-leg`, DEV: `v3-editor-file`), wird die Auswahl in Orange (`#f18e00`, identisch zu Portfolio) hervorgehoben. Die LIVE-Sidebar kombiniert das mit dem bestehenden Grauton für `active: false`-Strategien (inaktive Strategie bleibt grau, unabhängig von Auswahl — Auswahl-Hervorhebung gilt nur für `active: true`-Legs).

RESEARCH-Karten erhalten nur die einheitliche Basis-Optik (Font/Padding/Farbe wie die anderen Sidebars); eine Auswahl-Hervorhebung entfällt mangels Store — keine Funktionsänderung.

## 2. SCS-Branding-Placeholder ("nichts ausgewählt")

**Optik:** Wortmarke "SCS" in derselben Schriftart wie der Header (`'Playfair Display', 'Georgia', serif`), groß (deutlich größer als der Header, z.B. 7rem), grau (`#3a3a3a` — sichtbar, aber zurückhaltend auf dem dunklen Hintergrund `#0f0f0f`), horizontal und vertikal zentriert über die volle verfügbare Höhe des Hauptinhalts.

**Wo:**
- PORTFOLIO → ANALYSE und TRADES: bisher wählt `analyse_layout`/`trades_layout` bei `selected_strategy=None` still `next(iter(strats))` — eine für den Nutzer unsichtbare Rate-Entscheidung. Wird ersetzt: kein Auswahl → Placeholder statt stiller Erst-Strategie.
- Initialzustand / unbekannte Mode-Tab-Kombination im Router (`_render_main`s `html.Div("…")`-Fallback) sowie der "Keine Backtest-Daten verfügbar"-Zweig bei leerem `strats`: einheitlich derselbe Placeholder statt Klartext-Fehlermeldung bzw. Auslassungspunkten.

**Wo explizit NICHT:**
- LIVE → ANALYSE/TRADES: aggregiert bei fehlender Leg-Auswahl bewusst über alle Strategien (explizite Anforderung aus der M6-Klärung: "alle Strats werden live getestet... Trades Tab... damit alle dort dokumentiert sind"). Das bleibt unverändert — hier ist "nichts ausgewählt" = "alles anzeigen", kein Leerzustand.
- LIVE → CHART: hat immer ein Symbol über das Dropdown (Default aus Config) — kein "nichts ausgewählt"-Zustand.
- WALLET: portfolio-weit, kein Auswahlkonzept.

## 3. Gate-Header entfernen

Der Gate-Header (`v3-gate-header`-Div + `_render_gate_header`-Callback in `webviewer_v3.py`, gerendert über `gates.build_gates_header`) wird komplett entfernt — für alle Modi, keine Sonderfälle. Grund (Nutzer-Zitat): "so in diesem Zustand bringt diese Information überhaupt nichts."

**Was bleibt:** Die reine Berechnungslogik in `gates.py` (`resolve_gate_targets`, `compute_gate_status`, `compute_live_gates`, `collect_live_decay`, `recommend_promotion`) wird NICHT gelöscht — `recommend_promotion` wird aktiv von `wallet.py` für die STATUS/EMPFEHLUNG-Spalte genutzt, und die übrige Logik ist eine mögliche Grundlage für eine spätere, bessere Darstellung (vom Nutzer offen gelassen: "vielleicht kann da was Besseres hin"). Nur die Präsentationsschicht (`build_gates_header`, `_gate_chip`, `_STATE_COLOR`, `_STATE_MARK`, `_format_value` — sofern nicht anderweitig genutzt) und deren Layout-Tests entfallen.

**Nicht betroffen:** Das CPCV-Erwartungsband im LIVE-ANALYSE-Tab (`band_figure` in `live_analyse.py`) nutzt `expected_band`/`decay` unabhängig vom Gate-Header und bleibt vollständig erhalten — der Nutzer verliert keine der M7-Decay-Visualisierung, nur die Chip-Leiste oben verschwindet.

## Out of Scope

- Keine neue "bessere" Darstellung für den freigewordenen Platz über dem Tab-Strip — der Nutzer hat das explizit offengelassen; wird bei Bedarf als eigener Task nachgezogen.
- Research-Sidebar-Klickbarkeit (Signal-Karten aktuell ohne Wirkung) — vorbestehende Lücke, nicht Teil dieses Tasks.
