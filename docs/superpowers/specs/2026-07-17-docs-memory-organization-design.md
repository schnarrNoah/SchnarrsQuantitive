# Docs & Memory Organisation (2026-07-17)

## Problem

Das Projekt hat mehrere parallel gepflegte "Wahrheiten" ohne klare
Zuständigkeit, die auseinanderdriften:

- Ein repo-getracktes `memory/`-Verzeichnis existiert seit dem
  ursprünglichen Architektur-Commit (`d8206af`), enthält aber nur eine
  Kopie einer Claude-Auto-Memory-Datei und wurde seitdem nie skaliert
  oder gepflegt — reine Duplikat-Altlast.
- Claudes eigenes Auto-Memory-System (`~/.claude/projects/.../memory/`)
  enthält mehrere Projekt-Dateien, die Architektur und Feature-Status
  eigenständig zusammenfassen — z.B. `project_roadmap.md` (9 Tage alt,
  referenziert `src/utils/asset.py`, `src/processor/swing.py` — Pfade,
  die die Architektur-Refactors längst ersetzt haben) und
  `project_quantprojects.md`. Beide überschneiden sich stark mit dem
  neuen `CLAUDE.md` bzw. `docs/roadmap.md`, sind aber unabhängig davon
  gepflegt worden und laufen dadurch aus dem Takt.
- `.claude/agents/doc-agent.md` (Subagent-Definition) referenziert
  `docs/strategy_guide.md`, das nicht mehr existiert (Inhalt ist in
  `docs/api.md`/`docs/reference.md` aufgegangen), und listet veraltete
  Modulpfade (`src/utils/`, `src/core/fast_pipeline.py`).
- `docs/superpowers/plans/` sammelt Implementierungspläne unbegrenzt an
  (11 Dateien), ohne Unterscheidung zwischen bereits gemergten und noch
  offenen Features — man muss jede Datei einzeln öffnen, um den Status
  zu erkennen.

**Kernproblem ist nicht fehlende Dokumentation, sondern zu viele
parallele Kopien ohne definierte Zuständigkeit.**

## Entscheidung

Eine Quelle der Wahrheit pro Fragetyp, keine inhaltlichen Duplikate:

| Frage | Zuständig |
|---|---|
| Architektur, bindende Regeln | `CLAUDE.md` |
| Feature-Status (fertig/offen) | `docs/roadmap.md` |
| API-Nutzung | `docs/api.md` + `docs/reference.md` |
| Warum wurde X so gebaut (Design-Rationale) | `docs/superpowers/specs/*.md` — permanent archiviert, nie verschoben oder gelöscht |
| Wie wird X umgesetzt (Schritt für Schritt) | `docs/superpowers/plans/*.md` — nach Merge nach `docs/superpowers/plans/done/` verschoben |
| Wie arbeitet dieser User mit Claude, Cross-Session-Kontext | Claudes Auto-Memory (`~/.claude/projects/.../memory/`) — nur Kommunikationsstil, Feedback, laufende Koordination, Domänen-Wissen das NICHT in CLAUDE.md/roadmap.md steht. Kein Duplikat von Architektur/Status. |

Konkret bedeutet das:

1. **Repo-`memory/`-Verzeichnis löschen** — vollständig redundant zu
   Claudes eigenem Auto-Memory-System, seit Monaten unskaliert.
2. **`.claude/agents/doc-agent.md` korrigieren** — `strategy_guide.md`-
   Referenzen entfernen, Modulpfade auf aktuellen Stand bringen,
   `plans/done/`-Konvention aufnehmen.
3. **`docs/superpowers/plans/done/`-Ordner einführen**, alle Pläne für
   bereits gemergte Features dorthin verschieben (10 von 11 aktuellen
   Plänen — nur `2026-07-16-research-scanner-v2.md` bleibt offen).
4. **`CLAUDE.md` um einen Satz ergänzen**, der die `plans/done/`-
   Konvention als Teil des Merge-Schritts festschreibt.
5. **Claudes Auto-Memory trimmen**: `project_quantprojects.md` und
   `project_roadmap.md` — beide stark veraltet (referenzieren gelöschte
   Modulpfade, duplizieren jetzt `CLAUDE.md`/`roadmap.md`) — auf kurze
   Verweise auf die autoritativen Dateien kürzen. Andere Memory-Dateien
   (`project_dashboard_milestones.md` etc.) bleiben unverändert — sie
   enthalten Wiedereinstiegs-Fakten (Commit-Hashes, spezifische
   Bugfixes), die nirgendwo sonst stehen und keine Duplikate sind.

## Betroffene Komponenten

1. `memory/` (Repo-Root) — löschen
2. `.claude/agents/doc-agent.md` — Text-Korrektur
3. `docs/superpowers/plans/done/` — neuer Ordner, 10 Dateien verschoben
4. `CLAUDE.md` — ein Satz ergänzt
5. `~/.claude/projects/-Users-n-Code-QuantProjects/memory/project_quantprojects.md` — gekürzt
6. `~/.claude/projects/-Users-n-Code-QuantProjects/memory/project_roadmap.md` — gekürzt
7. `~/.claude/projects/-Users-n-Code-QuantProjects/memory/MEMORY.md` — Index-Zeilen für die zwei gekürzten Dateien angepasst

## Out of Scope

- Keine Änderung an `docs/superpowers/specs/*.md` — bleiben permanent,
  keine Lifecycle-Verschiebung nötig (Design-Rationale bleibt immer
  relevant, unabhängig vom Implementierungsstatus).
- Keine inhaltliche Überarbeitung der anderen ~20 Auto-Memory-Dateien —
  nur die zwei nachweislich duplikativen/veralteten werden angefasst.
- Kein automatisierter Hook für die `plans/done/`-Verschiebung in dieser
  Runde — bleibt manuelle Konvention, dokumentiert in `CLAUDE.md`.
