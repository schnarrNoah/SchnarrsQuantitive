# Kontext-sensitive Code-Vervollständigung im Strategie-Editor (2026-09-17)

## Problem

Der DEV-Tab-Editor (`src/view/tabs/editor.py`) ist ein `dash_ace.DashAceEditor`
mit `enableBasicAutocompletion=True` und `enableSnippets=True`, aber
`enableLiveAutocompletion=False` — es gibt bereits generische Python-
Vervollständigung (Keywords, bereits getippte Identifier), aber nichts, das
die L3-DSL (`Asset`/`Session`/`Sequence`/`Signal`/`RiskProfile`/`Condition`)
kennt. Wer eine Strategie schreibt, muss Methodennamen und Signaturen aus dem
Kopf oder aus `docs/api.md` kennen. Ziel: Während des Tippens werden die im
aktuellen Kontext gültigen nächsten Methoden vorgeschlagen — z.B. nach
`asset.is_above(x)` (gibt `Condition` zurück) nur noch `Condition`s eigene
öffentliche Member (`remember_for()`, `expr`), nicht wieder `Asset`-Methoden.
Verknüpfung mehrerer Conditions bleibt über `&`/`|`/`~` (Python-Operatoren,
keine Dot-Methoden wie `.and_()`/`.or_()` — die gibt es auf `Condition`
nicht).

## Entscheidung

1. **`generate_completions()`** (neues Modul `src/view/tooling/completions.py`)
   introspektiert `Asset`, `Session`, `Sequence`, `Signal`, `RiskProfile`,
   `Condition` (`src/signals/`) via `inspect`: pro öffentlicher Methode
   Name, Signatur, Docstring-Kurzfassung, Owner-Klasse, **Rückgabetyp**
   (aus Type-Hint, Fallback: Docstring-Parsing, sonst `"unknown"`). Der
   Rückgabetyp ist der Schlüssel für die Kontext-Filterung im Completer.
   Schreibt `src/view/assets/generated/completions.json`.
2. **Snippets** (PARAMS-Block, `entry_rules()`-Grundgerüst,
   `configure_risk()`-Vorlage) sind nicht introspektierbar — dafür eine
   kleine handgepflegte Liste (~5-6 Einträge) in
   `src/view/tooling/editor_snippets.py`, die `generate_completions()` mit
   in dieselbe JSON schreibt. Bewusst hand­gepflegt: kein echtes API-Surface,
   ändert sich selten, kein Drift-Risiko wie bei echten L3-Methoden.
3. **Ace Custom Completer** (`src/view/assets/completer.js`, gleiches Muster
   wie das bestehende `chart_draw.js`) lädt `completions.json` einmal beim
   Editor-Start (`fetch()`, In-Memory-Cache für die Session) und registriert
   sich via `ace.require("ace/ext/language_tools").addCompleter(...)`.
   Pro Tastenanschlag:
   - Scannt die sichtbaren Zeilen oberhalb des Cursors nach
     `name = ClassName(...)`-Zuweisungen und pflegt eine lokale
     `{varName: typeName}`-Tabelle (z.B. `asset = Asset()` → `asset:Asset`,
     `ny = Session("ny")` → `ny:Session`).
   - Löst den Empfängertyp direkt vor dem Cursor auf: Konstruktor-Aufruf →
     dessen Klasse; bekannte Variable → ihr Typ; verkettetes `.methode(...)`
     → Rückgabetyp dieser Methode aus `completions.json`.
   - Filtert die Completion-Liste auf `owner_class == Empfängertyp` und gibt
     sie mit Signatur + Docstring als Ace-`meta`/`docText` zurück.
   - Kein Empfängertyp auflösbar (z.B. Zeilenanfang) → Klassen-Namen +
     Snippet-Trigger als Vorschläge.
4. **Dash-Wiring**: `enableLiveAutocompletion` in `editor.py` von `False`
   auf `True`.

**Fehlerfall Introspektion:** Schlägt `generate_completions()` beim
Server-Start fehl (z.B. kaputter Import in `signals/`), wird die zuletzt
erzeugte `completions.json` weiterverwendet statt den Webviewer-Start
abzubrechen — analog zum bestehenden Fehler-Handling-Prinzip
(`StrategyLoadError` etc. in `src/core/errors.py`).

**Regenerierung:** Nur beim Webviewer-Start, keine Live-Regenerierung
während der Session (Änderungen an L3-Methoden während eines laufenden
Editor-Prozesses erfordern einen Neustart des Webviewers — akzeptabel, das
ist kein Hot-Path). Der Aufruf sitzt in `webviewer_v3.py` direkt neben der
bestehenden `register_editor_callbacks()`-Verdrahtung, nicht im geteilten
`serve()` (das läuft für alle Dashboard-Versionen inkl. solcher ohne
DEV-Editor-Tab — dort wäre die Generierung unnötiger Overhead).

## Betroffene Komponenten

- `src/view/tooling/completions.py` (neu) — Introspektion + JSON-Writer.
- `src/view/tooling/editor_snippets.py` (neu) — handgepflegte Snippet-Liste.
- `src/view/assets/completer.js` (neu) — Ace Custom Completer.
- `src/view/assets/generated/completions.json` (generiert, nicht committet).
- `src/view/tabs/editor.py` — `enableLiveAutocompletion=True`.
- `src/view/webviewer_v3.py` — Aufruf von `generate_completions()` direkt
  vor dem bestehenden `register_editor_callbacks()`-Block (Zeile ~1211).

## Out of Scope

- Kein serverseitiger Roundtrip pro Tastenanschlag — rein client-seitige
  Filterung gegen die statische JSON, keine Latenz durch Netzwerk-Calls.
- Keine echte Python-Typinferenz (Jedi o.ä.) — die Variablen-Tracking-
  Heuristik ist bewusst einfach (Zuweisungs-Regex auf sichtbare Zeilen),
  deckt den in `_template.py` etablierten Schreibstil ab, aber keine
  komplexeren Fälle (z.B. Typ durch Funktionsrückgabe von außerhalb L3).
- Keine kompletten Strategie-Skelette als Snippet (das leistet bereits
  `/new-strategy` beim Datei-Anlegen) — nur DSL-Methoden + kleine
  Boilerplate-Blöcke.
- Keine automatisierte JS-Testinfrastruktur — Projekt hat aktuell keine
  (auch `chart_draw.js` ist ungetestet im klassischen Sinn). Verifikation
  der Completer-Logik bleibt manuell im Browser.
- Keine generische Python-Autocompletion wird verändert
  (`enableBasicAutocompletion` bleibt aktiv, läuft parallel).

## Tests

- `tests/view/test_completions_generation.py` — Introspektion gegen eine
  kleine Fixture-Klasse (nicht gegen die echten L3-Klassen, damit der Test
  nicht bei jeder neuen L3-Methode angefasst werden muss): prüft
  Methodenname/Signatur/Docstring/Rückgabetyp-Extraktion sowie den
  Fehlerfall (Introspektion schlägt fehl → altes JSON bleibt bestehen).
- `tests/view/` bestehende Suite muss grün bleiben (Editor-Callback-IDs
  unverändert, nur ein Prop-Flag geändert).
- JS-Completer-Logik: manueller Browser-Checkpoint nach Implementierung
  (Variablen-Tracking, Ketten-Auflösung, Fallback ohne Empfängertyp).
