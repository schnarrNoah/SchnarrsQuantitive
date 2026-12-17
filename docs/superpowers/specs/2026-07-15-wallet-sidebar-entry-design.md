# WALLET als Sidebar-Eintrag statt Top-Tab (2026-07-15)

## Problem

WALLET ist aktuell ein gleichrangiger Top-Tab neben ANALYSE/TRADES im
PORTFOLIO-Modus, unabhängig von der Strategie-Auswahl in der Sidebar. Das
fühlt sich strukturell falsch an: WALLET ist portfolioweit (aggregiert alle
Strategien), ANALYSE/TRADES sind strategieabhängig — beide Ebenen im selben
Tab-Streifen zu zeigen verwischt die Hierarchie.

Nebenbefund: Der zentrale SCS-Platzhalter (`branding_placeholder()`), der in
ANALYSE/TRADES erscheint solange keine Strategie gewählt ist, taucht in
WALLET nie auf — weil WALLET nie eine Auswahl braucht und immer sofort
Inhalt zeigt. Das wurde als Inkonsistenz wahrgenommen ("SCS-Bild fehlt bei
Wallet"), ist aber kein Bug, sondern eine Folge der Top-Tab-Platzierung.

## Entscheidung

WALLET wird aus dem Top-Tab-Streifen entfernt und stattdessen ein
eigenständiger Sidebar-Eintrag, oberhalb der Strategie-Liste im
PORTFOLIO-Modus (analog zum alten COMPARE-Button aus v2). Klick darauf
zeigt die volle aggregierte WALLET-Ansicht ohne sichtbaren Tab-Streifen.

- WALLET-Klick → `v3-selected-strategy` = `None`, `v3-active-tab` = `"wallet"`.
- Strategie-Klick → wie heute (Sprung zu ANALYSE), aber: War zuvor WALLET
  aktiv, gilt das NICHT als sticky Portfolio-Tab — die Auswahl landet
  garantiert auf ANALYSE, nie auf WALLET.
- Tab-Streifen ist leer, solange `tab == "wallet"`. Sobald eine Strategie
  gewählt ist, erscheinen ANALYSE/TRADES wieder normal.
- URL/Backend-Dispatch bleiben unverändert: `wallet` bleibt gültiger
  `tab`-Wert in `_MODE_TABS["portfolio"]`, `/portfolio/wallet` funktioniert
  weiter über `parse_url_state`/`build_url_state`/`_render_main` wie heute.
  `wallet_layout()` selbst wird nicht verändert.

Der SCS-Platzhalter-Nebenbefund braucht keinen eigenen Fix: WALLET wird
jetzt wie eine getroffene Auswahl behandelt (genau wie eine Strategie),
nicht wie ein tab-loser Zwischenzustand — der Platzhalter erscheint dort
konsequent nie, so wie er in ANALYSE/TRADES nach einer Auswahl auch nicht
mehr erscheint.

## Betroffene Komponenten

1. **`src/view/chart_builder.py::ChartBuilder.build_sidebar()`** — neuer
   Parameter `show_wallet_button: bool = False` (Default aus, damit v2 mit
   seinem COMPARE-Button unangetastet bleibt). Wenn `True`: WALLET-Button
   (`id={"type": "sidebar-item", "name": "wallet"}`) ganz oben in der Liste,
   eigener Stil (angelehnt an den bisherigen COMPARE-Stil).
2. **`src/view/webviewer_v3.py::_sidebar()`** (PORTFOLIO-Zweig) — ruft
   `build_sidebar(show_compare_button=False, show_wallet_button=True)`.
3. **`src/view/webviewer_v3.py::_render_tabs()`** — blendet den WALLET-
   Eintrag im Streifen für `mode == "portfolio"` immer aus; gibt `[]`
   zurück, wenn `mode == "portfolio" and active == "wallet"`.
4. **`src/view/webviewer_v3.py::_select_sidebar_strategy()`** — neuer Zweig
   für `trig.get("name") == "wallet"`: Rückgabe `(None, "wallet")`. Das
   bestehende Sticky-Tab-Set für echte Strategie-Klicks schließt `"wallet"`
   aus (`portfolio_tab_ids` ohne `"wallet"`), damit ein Strategie-Klick von
   WALLET aus immer auf ANALYSE landet.
5. **`src/view/webviewer_v3.py::_highlight_sidebar_item()`** — zusätzlicher
   `Input("v3-active-tab", "data")`. Für den WALLET-Eintrag:
   `is_active = (active_tab == "wallet")`. Für alle anderen Einträge wie
   bisher: `is_active = (name == selected_strategy)`.

Keine neuen `dcc.Store`s, keine Änderungen an `wallet_layout()`, keine
Änderungen an Manifest/Datenhaltung.

## Tests

- `tests/view/test_v3_sidebar_tab_navigation.py`: bestehende Top-Tab-
  WALLET-Assertions anpassen (WALLET ist kein Top-Tab-Button mehr).
- Neue Fälle: WALLET-Sidebar-Klick leert Auswahl und Tab-Streifen;
  Strategie-Klick von WALLET aus landet sicher auf ANALYSE (kein Sticky-
  Verbleib auf WALLET); Highlight schaltet korrekt zwischen WALLET- und
  Strategie-Einträgen um; ANALYSE/TRADES-Streifen erscheint nach
  Strategie-Wahl wieder normal.

## Out of Scope

- DEV-Tab-Bug (Anzeige/Coding/Neuanlage von Strategien funktioniert nicht)
  — separates, unabhängiges Debugging, nicht Teil dieser Umstellung.
- v2 (`webviewer_v2.py`) bleibt unangetastet (Default-Parameter sorgt
  dafür, dass `show_wallet_button` dort nie aktiv wird).
