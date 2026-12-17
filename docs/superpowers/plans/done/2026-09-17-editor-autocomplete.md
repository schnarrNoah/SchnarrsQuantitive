# Editor-Autocomplete Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Kontext-sensitive Code-Vervollständigung im DEV-Tab-Editor (`v3-ace-editor`) — nach Konstruktor-Aufrufen/Variablen/Methodenketten der L3-DSL werden nur die dort gültigen nächsten Methoden vorgeschlagen, plus ein paar Boilerplate-Snippets.

**Architektur:** Ein Python-Introspektionsmodul liest die 6 L3-DSL-Klassen via `inspect` aus und schreibt Name/Signatur/Docstring/Rückgabetyp als JSON. Ein Ace Custom Completer (Browser-JS) lädt dieses JSON, trackt lokale Variablen im sichtbaren Code und löst die Methodenkette vor dem Cursor Schritt für Schritt über die Rückgabetypen auf, um die passende Vorschlagsliste zu filtern.

**Tech Stack:** Python `inspect` (Introspektion), `dash_ace` (bereits verwendeter Ace-Editor-Wrapper), Ace `ace/ext/language_tools` Custom-Completer-API (Vanilla JS, kein Build-Step — Projekt hat kein `package.json`).

**Spec:** `docs/superpowers/specs/2026-09-17-editor-autocomplete-design.md`

## Global Constraints

- Nur diese 6 Klassen werden introspektiert: `Asset`, `Session`, `Sequence`, `Signal`, `RiskProfile`, `Condition` (aus `src/signals/asset.py`, `session.py`, `sequence.py`, `builder.py`).
- Projektweit aktives `from __future__ import annotations` (PEP 563) bedeutet: Rückgabetyp-Annotationen sind zur Introspektionszeit bereits Strings (z.B. `'Condition'` oder `'"Signal"'` bei im Quelltext gequoteten Forward-Refs) — kein `typing.get_type_hints()`, nur Anführungszeichen normalisieren.
- Kein serverseitiger Roundtrip pro Tastenanschlag — der Completer filtert rein client-seitig gegen eine einmal geladene JSON.
- Keine echte Python-Typinferenz (Jedi o.ä.) — nur die im Spec beschriebene Zuweisungs-Heuristik (`name = ClassName(...)`) plus Rückgabetyp-Verkettung.
- `src/view/assets/generated/completions.json` wird generiert, nicht committet.
- Snippets bleiben handgepflegt (`editor_snippets.py`), Methoden werden ausschließlich introspektiert — keine Doppelpflege.
- `tests/view/` muss nach jedem Task grün bleiben.
- Logging über `src.core.log.get_logger`, nicht `logging.getLogger` direkt (Projektkonvention).

---

### Task 1: Snippet-Registry

**Files:**
- Create: `src/view/tooling/__init__.py`
- Create: `src/view/tooling/editor_snippets.py`
- Test: `tests/view/test_editor_snippets.py`

**Interfaces:**
- Produces: `EDITOR_SNIPPETS: list[dict]` — jeder Eintrag hat exakt die Keys `trigger` (str, eindeutig), `name` (str, Anzeigename), `body` (str, Ace-Snippet-Syntax mit `${1:...}`-Tabstops), `meta` (str, immer `"Snippet"`). Wird von Task 2 (`completions.py`) importiert.

- [ ] **Step 1: Write the failing test**

```python
# tests/view/test_editor_snippets.py
"""Tests für src/view/tooling/editor_snippets.py."""
from __future__ import annotations

from src.view.tooling.editor_snippets import EDITOR_SNIPPETS


def test_editor_snippets_not_empty():
    assert len(EDITOR_SNIPPETS) >= 3


def test_editor_snippets_have_required_keys():
    for entry in EDITOR_SNIPPETS:
        assert set(entry.keys()) == {"trigger", "name", "body", "meta"}
        assert entry["trigger"]
        assert entry["body"]
        assert entry["meta"] == "Snippet"


def test_editor_snippets_triggers_are_unique():
    triggers = [entry["trigger"] for entry in EDITOR_SNIPPETS]
    assert len(triggers) == len(set(triggers))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `venv/bin/pytest tests/view/test_editor_snippets.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.view.tooling'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/view/tooling/__init__.py
from __future__ import annotations
```

```python
# src/view/tooling/editor_snippets.py
"""
Handgepflegte Snippet-Liste für den Strategie-Editor — Boilerplate, die
sich nicht aus der L3-DSL introspektieren lässt (siehe completions.py für
die introspektierten Methoden). Bewusst klein und manuell erweitert, kein
API-Surface mit Drift-Risiko.
"""
from __future__ import annotations

EDITOR_SNIPPETS: "list[dict]" = [
    {
        "trigger": "params",
        "name": "PARAMS-Block",
        "body": (
            "PARAMS = {\n"
            "    \"${1:name}\": Param(${2:0.0}, low=${3:0.0}, high=${4:1.0}, step=${5:0.1}),\n"
            "}"
        ),
        "meta": "Snippet",
    },
    {
        "trigger": "entryrules",
        "name": "entry_rules()-Grundgerüst",
        "body": (
            "def entry_rules(self, lf):\n"
            "    asset = Asset()\n"
            "    strat = Signal(lf)\n"
            "\n"
            "    strat.long(\n"
            "        when=${1:setup},\n"
            "        sl=${2:asset.low},\n"
            "        tp_rrr=${3:2.0},\n"
            "    )\n"
            "    return strat"
        ),
        "meta": "Snippet",
    },
    {
        "trigger": "configurerisk",
        "name": "configure_risk()-Vorlage",
        "body": (
            "def configure_risk(self):\n"
            "    self.risk.${1:daily_loss_limit}(${2:0.03})"
        ),
        "meta": "Snippet",
    },
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `venv/bin/pytest tests/view/test_editor_snippets.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add src/view/tooling/__init__.py src/view/tooling/editor_snippets.py tests/view/test_editor_snippets.py
git commit -m "feat(view): editor snippet registry for autocomplete"
```

---

### Task 2: Introspektions-Core (`completions.py`)

**Files:**
- Create: `src/view/tooling/completions.py`
- Test: `tests/view/test_completions_generation.py`
- Modify: `.gitignore` (Zeile hinzufügen: `src/view/assets/generated/`)

**Interfaces:**
- Consumes: `EDITOR_SNIPPETS` aus Task 1 (`src.view.tooling.editor_snippets`).
- Produces:
  - `collect_methods(classes: list[type]) -> list[dict]` — jeder Eintrag:
    `{"name": str, "owner_class": str, "kind": "method"|"property", "signature": str, "return_type": str, "doc": str}`.
  - `generate_completions(output_path: Path, *, classes: list[type] | None = None, snippets: list[dict] | None = None) -> None` — schreibt `{"methods": [...], "snippets": [...]}` nach `output_path`. Wird von Task 3 (`webviewer_v3.py`) mit dem Zielpfad `src/view/assets/generated/completions.json` aufgerufen.

- [ ] **Step 1: Write the failing tests**

```python
# tests/view/test_completions_generation.py
"""Tests für src/view/tooling/completions.py — Introspektion der L3-DSL zu
Completion-Daten. Läuft gegen Fixture-Klassen, nicht gegen die echten
L3-Klassen, damit der Test nicht bei jeder neuen L3-Methode angefasst
werden muss."""
from __future__ import annotations

import json

import src.view.tooling.completions as completions_module
from src.view.tooling.completions import collect_methods, generate_completions


class _FixtureCondition:
    pass


class _FixtureAsset:
    """Fixture-Klasse — testet nur die Introspektions-Logik."""

    def __init__(self, prefix: str = ""):
        self.prefix = prefix

    @property
    def close(self) -> "float":
        """Schlusskurs dieser Kerze."""
        return 0.0

    def is_above(self, level) -> "_FixtureCondition":
        """Close liegt über dem angegebenen Level."""
        return _FixtureCondition()

    def _internal_helper(self) -> None:
        """Darf nicht auftauchen — beginnt mit Unterstrich."""
        return None


class _FixtureRiskLike:
    """Klasse ohne öffentliche Dot-Methoden — nur Konstruktor (analog RiskProfile)."""

    def __init__(self, value: int = 0):
        self.value = value


def test_collect_methods_extracts_method_entry():
    entries = collect_methods([_FixtureAsset])
    is_above = next(e for e in entries if e["name"] == "is_above")
    assert is_above["owner_class"] == "_FixtureAsset"
    assert is_above["kind"] == "method"
    assert is_above["signature"] == "(level)"
    assert is_above["return_type"] == "_FixtureCondition"
    assert is_above["doc"] == "Close liegt über dem angegebenen Level."


def test_collect_methods_extracts_property_entry():
    entries = collect_methods([_FixtureAsset])
    close = next(e for e in entries if e["name"] == "close")
    assert close["kind"] == "property"
    assert close["signature"] == ""
    assert close["return_type"] == "float"
    assert close["doc"] == "Schlusskurs dieser Kerze."


def test_collect_methods_skips_underscore_names():
    entries = collect_methods([_FixtureAsset])
    names = {e["name"] for e in entries}
    assert "_internal_helper" not in names
    assert "__init__" not in names


def test_collect_methods_handles_class_without_public_methods():
    assert collect_methods([_FixtureRiskLike]) == []


def test_generate_completions_writes_methods_and_snippets(tmp_path):
    output = tmp_path / "completions.json"
    snippets = [{"trigger": "demo", "name": "Demo", "body": "demo()", "meta": "Snippet"}]
    generate_completions(output, classes=[_FixtureAsset], snippets=snippets)
    data = json.loads(output.read_text(encoding="utf-8"))
    assert any(m["name"] == "is_above" for m in data["methods"])
    assert data["snippets"] == snippets


def test_generate_completions_defaults_to_editor_snippets(tmp_path):
    from src.view.tooling.editor_snippets import EDITOR_SNIPPETS

    output = tmp_path / "completions.json"
    generate_completions(output, classes=[_FixtureAsset])
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["snippets"] == EDITOR_SNIPPETS


def test_generate_completions_keeps_last_good_file_on_failure(tmp_path, monkeypatch):
    output = tmp_path / "completions.json"
    output.write_text('{"methods": [], "snippets": []}', encoding="utf-8")

    def _broken_loader():
        raise ImportError("kaputter Import in signals/")

    monkeypatch.setattr(completions_module, "_load_default_classes", _broken_loader)
    generate_completions(output)
    assert output.read_text(encoding="utf-8") == '{"methods": [], "snippets": []}'
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `venv/bin/pytest tests/view/test_completions_generation.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.view.tooling.completions'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/view/tooling/completions.py
"""
completions.py — introspektiert die L3-DSL-Klassen (Asset/Session/Sequence/
Signal/RiskProfile/Condition) zu Completion-Daten für den Strategie-Editor.

Projektweit aktives `from __future__ import annotations` (PEP 563) macht
Rückgabetyp-Annotationen bereits zu Strings — kein typing.get_type_hints()
nötig, nur Anführungszeichen normalisieren (siehe _clean_annotation).
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

from src.core.log import get_logger
from src.view.tooling.editor_snippets import EDITOR_SNIPPETS

logger = get_logger("view.completions")


def _clean_annotation(annotation) -> str:
    if annotation is inspect.Signature.empty:
        return "unknown"
    text = str(annotation).strip().strip('"').strip("'")
    return text or "unknown"


def _doc_summary(fn) -> str:
    doc = inspect.getdoc(fn)
    if not doc:
        return ""
    return doc.strip().splitlines()[0]


def _method_entry(owner_class: str, name: str, fn) -> dict:
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.name not in ("self", "cls")]
    signature = "(" + ", ".join(str(p) for p in params) + ")"
    return {
        "name": name,
        "owner_class": owner_class,
        "kind": "method",
        "signature": signature,
        "return_type": _clean_annotation(sig.return_annotation),
        "doc": _doc_summary(fn),
    }


def _property_entry(owner_class: str, name: str, prop: property) -> dict:
    return_type = "unknown"
    doc = ""
    if prop.fget is not None:
        return_type = _clean_annotation(inspect.signature(prop.fget).return_annotation)
        doc = _doc_summary(prop.fget)
    return {
        "name": name,
        "owner_class": owner_class,
        "kind": "property",
        "signature": "",
        "return_type": return_type,
        "doc": doc,
    }


def collect_methods(classes: "list[type]") -> "list[dict]":
    """Introspektiert öffentliche Methoden/Properties der gegebenen Klassen
    (inkl. geerbter, z.B. Asset-Mixins) via inspect.getmembers — durchläuft
    die volle MRO. Namen mit führendem Unterstrich (privat, Dunder-
    Operatoren wie __and__) werden übersprungen: die DSL nutzt dafür
    Python-Operatoren (&, |, ~), keine Dot-Methoden."""
    entries: "list[dict]" = []
    for cls in classes:
        for name, member in inspect.getmembers(cls):
            if name.startswith("_"):
                continue
            if isinstance(member, property):
                entries.append(_property_entry(cls.__name__, name, member))
            elif inspect.isfunction(member):
                entries.append(_method_entry(cls.__name__, name, member))
    return entries


def _load_default_classes() -> "list[type]":
    from src.signals.asset import Asset
    from src.signals.session import Session
    from src.signals.sequence import Sequence
    from src.signals.builder import Signal, RiskProfile, Condition
    return [Asset, Session, Sequence, Signal, RiskProfile, Condition]


def generate_completions(
    output_path: Path,
    *,
    classes: "list[type] | None" = None,
    snippets: "list[dict] | None" = None,
) -> None:
    """Schreibt introspektierte Methoden + Snippets als JSON nach
    output_path. Schlägt die Introspektion fehl (z.B. kaputter Import in
    signals/), bleibt eine bereits vorhandene Datei unverändert — der
    Webviewer startet trotzdem, nur mit veralteten Completions."""
    try:
        resolved_classes = classes if classes is not None else _load_default_classes()
        resolved_snippets = snippets if snippets is not None else EDITOR_SNIPPETS
        methods = collect_methods(resolved_classes)
    except Exception:
        logger.exception(
            "Completion-Generierung fehlgeschlagen — behalte vorhandene %s",
            output_path,
        )
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"methods": methods, "snippets": resolved_snippets}, indent=2),
        encoding="utf-8",
    )
```

```
# .gitignore — Zeile ergänzen
src/view/assets/generated/
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `venv/bin/pytest tests/view/test_completions_generation.py -v`
Expected: PASS (7 passed)

- [ ] **Step 5: Commit**

```bash
git add src/view/tooling/completions.py tests/view/test_completions_generation.py .gitignore
git commit -m "feat(view): introspect L3-DSL classes into completion data"
```

---

### Task 3: Wiring — Live-Autocompletion aktivieren + Generierung beim Server-Start

**Files:**
- Modify: `src/view/tabs/editor.py:49` (`enableLiveAutocompletion=False` → `True`)
- Modify: `src/view/webviewer_v3.py:1210-1215` (Aufruf von `generate_completions()` vor `register_editor_callbacks`)
- Test: `tests/view/test_editor_autocompletion_flag.py`

**Interfaces:**
- Consumes: `generate_completions` aus Task 2 (`src.view.tooling.completions`).
- Produces: nichts Neues für spätere Tasks — Task 4 (`completer.js`) greift zur Laufzeit per `fetch()` auf die von hier erzeugte `src/view/assets/generated/completions.json` zu (URL-Konvention, keine Python-Schnittstelle).

- [ ] **Step 1: Write the failing test**

```python
# tests/view/test_editor_autocompletion_flag.py
"""TDD: v3-ace-editor muss Live-Autocompletion aktiviert haben, damit der
in completer.js registrierte Custom-Completer (Task 4) während des Tippens
triggert, nicht erst bei explizitem Ctrl+Space."""
from __future__ import annotations

from src.view.tabs.editor import editor_layout


def test_ace_editor_has_live_autocompletion_enabled():
    layout = editor_layout()
    editor_area = layout.children[0]
    ace_editor = editor_area.children[0]
    assert ace_editor.enableLiveAutocompletion is True
    assert ace_editor.enableBasicAutocompletion is True
    assert ace_editor.enableSnippets is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `venv/bin/pytest tests/view/test_editor_autocompletion_flag.py -v`
Expected: FAIL — `assert False is True` (aktuell `enableLiveAutocompletion=False`)

- [ ] **Step 3: Write minimal implementation**

In `src/view/tabs/editor.py`, im `dash_ace.DashAceEditor(...)`-Aufruf (aktuell Zeile 49):

```python
                        enableLiveAutocompletion=True,
```

In `src/view/webviewer_v3.py`, direkt vor dem bestehenden `register_editor_callbacks`-Block (aktuell Zeile 1211-1215):

```python
        try:
            from src.view.tooling.completions import generate_completions
            completions_path = (
                Path(__file__).resolve().parent
                / "assets" / "generated" / "completions.json"
            )
            generate_completions(completions_path)
        except Exception:
            _log.exception("Editor-Completions konnten nicht generiert werden")
        try:
            from src.view.tabs.editor import register_editor_callbacks
            register_editor_callbacks(app)
        except ImportError:
            pass
```

(`Path` und `_log` sind in `webviewer_v3.py` bereits importiert/definiert — siehe Zeile 4 bzw. Zeile 20.)

- [ ] **Step 4: Run test to verify it passes**

Run: `venv/bin/pytest tests/view/test_editor_autocompletion_flag.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Full view-suite regression check**

Run: `venv/bin/pytest tests/view/ -q`
Expected: alle bisherigen Tests weiterhin grün (reine Prop-Änderung + zusätzlicher try/except-Block, keine Callback-ID geändert).

- [ ] **Step 6: Commit**

```bash
git add src/view/tabs/editor.py src/view/webviewer_v3.py tests/view/test_editor_autocompletion_flag.py
git commit -m "feat(view): enable live autocompletion, generate completions on startup"
```

---

### Task 4: Ace Custom Completer (`completer.js`)

**Files:**
- Create: `src/view/assets/completer.js`

**Interfaces:**
- Consumes: `src/view/assets/generated/completions.json` (von Task 3 zur Laufzeit erzeugt, Schema aus Task 2: `{"methods": [{"name", "owner_class", "kind", "signature", "return_type", "doc"}], "snippets": [{"trigger", "name", "body", "meta"}]}`).
- Produces: nichts (Endpunkt der Kette — registriert sich selbst bei Ace beim Laden).

Kein automatisiertes JS-Testing im Projekt (auch `chart_draw.js` ist ungetestet im klassischen Sinn) — Verifikation über den manuellen Browser-Checkpoint in Step 3.

- [ ] **Step 1: Implementierung schreiben**

```javascript
// src/view/assets/completer.js
/* completer.js — kontextsensitive Code-Vervollstaendigung fuer den
   Strategie-Editor (v3-ace-editor). Laedt die introspektierten L3-DSL-
   Methoden aus assets/generated/completions.json und filtert sie anhand
   des Typs vor dem Cursor: Konstruktor-Aufruf, getrackte lokale Variable,
   oder Rueckgabetyp der vorherigen Methode in der Kette. */
(function () {
    var COMPLETIONS_URL = "assets/generated/completions.json";
    var KNOWN_CLASSES = ["Asset", "Session", "Sequence", "Signal", "RiskProfile", "Condition"];

    var byOwner = null;   // { "Asset": [entry, ...], ... } -- null = noch nicht geladen
    var snippetEntries = [];

    function loadCompletions() {
        return fetch(COMPLETIONS_URL)
            .then(function (res) { return res.json(); })
            .then(function (data) {
                byOwner = {};
                (data.methods || []).forEach(function (entry) {
                    if (!byOwner[entry.owner_class]) byOwner[entry.owner_class] = [];
                    byOwner[entry.owner_class].push(entry);
                });
                snippetEntries = data.snippets || [];
            })
            .catch(function () {
                byOwner = {};
                snippetEntries = [];
            });
    }

    /* Zerlegt eine Kette wie "asset.is_above(x).remember_for(bars=1)" in
       Top-Level-Segmente ["asset", "is_above(x)", "remember_for(bars=1)"] --
       Klammertiefe wird respektiert, damit Punkte in Argumenten nicht
       faelschlich als Kettentrenner zaehlen. Der letzte Segment-Push ist
       UNBEDINGT (nicht nur wenn current nicht leer ist): endet expr auf
       "." (Cursor direkt nach einem frisch getippten Punkt), muss ein
       leeres Abschluss-Segment entstehen -- sonst kann getCompletions()
       in resolveReceiverType() nicht zwischen "kein Punkt vorhanden" und
       "Punkt getippt, noch nichts danach" unterscheiden und schneidet in
       segments.slice(0, -1) faelschlich das letzte VOLLSTAENDIGE Segment
       ab statt sich durch die Kette hindurchzuloesen. */
    function splitChain(expr) {
        var segments = [];
        var current = "";
        var depth = 0;
        for (var i = 0; i < expr.length; i++) {
            var ch = expr[i];
            if (ch === "(" || ch === "[") depth++;
            if (ch === ")" || ch === "]") depth--;
            if (ch === "." && depth === 0) {
                segments.push(current);
                current = "";
            } else {
                current += ch;
            }
        }
        segments.push(current);
        return segments;
    }

    /* Findet die zusammenhaengende Ausdruckskette unmittelbar vor dem
       Cursor, rueckwaerts gescannt: identifier-Zeichen und "." werden auf
       Klammertiefe 0 konsumiert, bei "(" / "[" wird in die Argumente
       hineingegangen (dort zaehlt jedes Zeichen), bei Whitespace/Operator
       auf Tiefe 0 (z.B. "&", "|", "=", ",") endet der Scan. Ein
       UNGESCHLOSSENES "(" auf Tiefe 0 (die Klammer des Aufrufs, in dem
       der Cursor gerade ein Argument tippt) ist ebenfalls eine harte
       Grenze -- der Scan stoppt davor, statt den Methodennamen davor mit
       einzuschliessen. Das isoliert bei
       "when = a.foo() & asset.breaks_above(x." nur noch "x." (nicht
       "asset.breaks_above(x.") -- der & -verknuepfte erste Clause wird
       so oder so nicht erfasst; der aeussere Aufrufkontext
       (breaks_above) geht dabei bewusst verloren, das getippte Argument
       "x." wird trotzdem korrekt fuer sich aufgeloest. */
    function extractChainBeforeCursor(lineToCursor) {
        var depth = 0;
        var start = lineToCursor.length;
        for (var i = lineToCursor.length - 1; i >= 0; i--) {
            var ch = lineToCursor[i];
            if (ch === ")" || ch === "]") { depth++; start = i; continue; }
            if (ch === "(" || ch === "[") {
                if (depth === 0) break;
                depth--; start = i; continue;
            }
            if (depth > 0) { start = i; continue; }
            if (/[A-Za-z0-9_.]/.test(ch)) { start = i; continue; }
            break;
        }
        return lineToCursor.slice(start).trim();
    }

    /* Baut eine {varName: ClassName}-Tabelle aus Zuweisungen wie
       "asset = Asset()" oder "ny = Session(\"ny\")" in den Zeilen
       oberhalb des Cursors. */
    function trackLocalVariables(session, row) {
        var vars = {};
        var assignPattern = new RegExp(
            "^\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*=\\s*(" + KNOWN_CLASSES.join("|") + ")\\s*\\("
        );
        for (var r = 0; r < row; r++) {
            var m = session.getLine(r).match(assignPattern);
            if (m) vars[m[1]] = m[2];
        }
        return vars;
    }

    /* Loest den Empfaengertyp am Ende einer Kette auf: erstes Segment ->
       Basistyp (Konstruktor-Name oder getrackte Variable), jedes weitere
       Segment -> Rueckgabetyp der gleichnamigen Methode/Property im
       aktuellen Typ. Nicht auflösbar -> null (Fallback: keine Vorschlaege). */
    function resolveReceiverType(chainSegments, localVars) {
        if (!chainSegments.length) return null;
        var first = chainSegments[0].replace(/\(.*$/, "").trim();
        var currentType;
        if (KNOWN_CLASSES.indexOf(first) !== -1) {
            currentType = first;
        } else if (localVars[first]) {
            currentType = localVars[first];
        } else {
            return null;
        }
        for (var i = 1; i < chainSegments.length; i++) {
            var segmentName = chainSegments[i].replace(/\(.*$/, "").trim();
            var entries = byOwner[currentType] || [];
            var found = null;
            for (var j = 0; j < entries.length; j++) {
                if (entries[j].name === segmentName) { found = entries[j]; break; }
            }
            if (!found) return null;
            currentType = found.return_type;
        }
        return currentType;
    }

    function toAceCompletion(entry) {
        var isProperty = entry.kind === "property";
        return {
            caption: entry.name + (isProperty ? "" : entry.signature),
            value: entry.name + (isProperty ? "" : "()"),
            meta: entry.owner_class,
            docText: entry.doc,
            score: 1000,
        };
    }

    function toAceSnippet(entry) {
        /* caption = trigger, damit Ace's Prefix-Filter beim Tippen von
           z.B. "params" ueberhaupt matcht -- der Anzeigename steht als
           docText daneben. */
        return {
            caption: entry.trigger,
            snippet: entry.body,
            meta: entry.meta || "Snippet",
            docText: entry.name,
            score: 900,
        };
    }

    var dslCompleter = {
        getCompletions: function (editor, session, pos, prefix, callback) {
            if (byOwner === null) {
                loadCompletions().then(function () { callback(null, []); });
                return;
            }
            var lineToCursor = session.getLine(pos.row).slice(0, pos.column);
            var chainText = extractChainBeforeCursor(lineToCursor);
            var segments = splitChain(chainText);

            if (segments.length <= 1) {
                /* Kein "." in der Kette -> Klassen-Namen + Snippets
                   anbieten. enableBasicAutocompletion laeuft parallel
                   fuer generische Python-Vervollstaendigung weiter. */
                var classSuggestions = KNOWN_CLASSES.map(function (name) {
                    return { caption: name, value: name, meta: "L3-Klasse", score: 800 };
                });
                callback(null, classSuggestions.concat(snippetEntries.map(toAceSnippet)));
                return;
            }

            var localVars = trackLocalVariables(session, pos.row);
            var receiverType = resolveReceiverType(segments.slice(0, -1), localVars);
            if (!receiverType || !byOwner[receiverType]) {
                callback(null, []);
                return;
            }
            callback(null, byOwner[receiverType].map(toAceCompletion));
        },
    };

    function registerWhenReady() {
        if (window.ace) {
            var langTools = window.ace.require("ace/ext/language_tools");
            langTools.addCompleter(dslCompleter);
            loadCompletions();
        } else {
            setTimeout(registerWhenReady, 100);
        }
    }

    registerWhenReady();
})();
```

- [ ] **Step 2: Automatisierte Regression**

Run: `venv/bin/pytest tests/view/ -q`
Expected: unverändert grün (statische JS-Datei, keine Python-/Callback-Änderung).

- [ ] **Step 3: Manueller Browser-Checkpoint**

Webviewer starten (`python3 -m src.Quant` bzw. den in `docs/view_architecture.md` beschriebenen Start-Weg), DEV-Tab öffnen, eine Strategie laden und im Editor prüfen:

1. `asset = Asset()` tippen, neue Zeile, `asset.` tippen → Popup zeigt `Asset`-Methoden/Properties (u.a. `close`, `is_above`, `breaks_above`) mit Signatur + Docstring.
2. `asset.is_above(asset.close).` tippen → Popup zeigt `Condition`s beide öffentlichen Dot-Symbole: `remember_for` (Methode) und `expr` (Property, `src/signals/builder.py`) — nicht "nur remember_for", wie eine frühere Fassung dieses Checkpoints fälschlich annahm.
3. `ny = Session("ny")`, neue Zeile, `ny.` tippen → Popup zeigt `Session`-Methoden/Properties (u.a. `high`, `low`, `is_active`).
4. Leere Zeile, Tippen ohne vorangehenden Punkt → Popup zeigt die 6 Klassen-Namen + die 3 Snippet-Trigger aus Task 1; ein Snippet auswählen fügt den Block mit Tabstops ein.
5. Unbekannte Variable `foo.` tippen → kein Crash, Popup bleibt leer oder zeigt nur generische Ace-Vorschläge.

Bei Abweichungen: Fix direkt in `completer.js`, Schritt 3 wiederholen, bevor committet wird.

- [ ] **Step 4: Commit**

```bash
git add src/view/assets/completer.js
git commit -m "feat(view): Ace custom completer for L3-DSL editor autocomplete"
```
