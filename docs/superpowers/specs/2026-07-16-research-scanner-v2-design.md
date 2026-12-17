# Research-Scanner v2 — Deklarative Signal-Templates + gehärtete Statistik

**Datum:** 2026-07-16
**Status:** Design abgenommen
**Ziel:** Strategie-Ideen ohne Coding vorab validieren. Der Scanner wird auf den
L4-Signal-Builder aufgesetzt (jede Builder-Idee ist scannbar) und statistisch so
gehärtet, dass ein PASS „nach Kosten profitabel, zeitstabil, sauber getestet" bedeutet.

## Problem

Der bestehende Scanner (`src/research/signal_scanner.py`) hat fünf Schwächen:

1. **Hardcodierte Signal-Bibliothek** — `_FEATURE_SETS` ist ein Python-Dict mit 12
   Blöcken; jede neue Idee erfordert Code-Änderungen, obwohl der Signal-Builder
   (`src/signals/builder.py`) bereits eine vollständige L4-Sprache dafür bietet.
2. **Keine Kosten** — EV wird Close-zu-Close gerechnet. Auf 1m-Bars sagt der Scanner
   PASS zu Signalen, die nach Fees + Slippage real Geld verlieren.
3. **Statistisch zu optimistisch** — t-Test nimmt unabhängige Beobachtungen an,
   überlappende Forward-Returns sind aber autokorreliert → p-Werte zu klein.
   Alles läuft in-sample, keine Zeitstabilitäts-Prüfung.
4. **Nur Long, nur binär, feste Schwellen** — negativer EV wird verworfen statt als
   Short-Kandidat gewertet; Schwellen sind einzementiert.
5. **Datenabhängigkeit vom letzten Backtest-Run** — der Scanner sieht nur dessen
   Spalten und Zeitraum (`set_scan_data()`).

## Entscheidungen (mit User abgestimmt)

- **Richtung:** Option A — Builder-Integration + Statistik-Härtung. Kein Mining
  (Option C), keine Quantil-Analyse (Option B) in diesem Schritt.
- **Signal-Definition:** Textfeld im Tab + YAML-Persistenz (`signals/templates/`).
- **Datenquelle:** Eigene Auswahl im Tab (Asset/Zeitraum/Interval, via FeatureStore).
- **Short-Seite:** Jedes Signal wird in beide Richtungen getestet; negativer
  Netto-EV → Short-Karte.

## 1. Architektur & Datenfluss

```
Tab: Asset + Zeitraum + Interval wählen
  → FeatureStore lädt L1 (OHLCV + FVG + Sessions), gecacht wie QuickBacktest
  → Templates (YAML) + Ad-hoc-Ausdrücke werden zu Kandidaten expandiert
  → Statistik-Pipeline (beide Richtungen, Kosten, Zeitsplit, Bootstrap, BH-FDR)
  → PASS-Karten in SignalRegistry + Kanban
```

**Module:**

- `src/research/signal_templates.py` (neu) — Template laden/validieren/expandieren,
  Expression-Evaluation, FeatureDep-Auflösung.
- `src/core/math/` — Moving-Block-Bootstrap (neu, gemäß Math-Roadmap).
- `src/research/bar_study.py` — erweitert um Netto-EV, Bootstrap-p, Split-Statistik.
- `src/research/signal_scanner.py` — orchestriert weiter; `_FEATURE_SETS` entfällt.
- `src/view/api/research_api.py` — Scan-Route nimmt Datenauswahl entgegen,
  `set_scan_data()`-Kopplung entfällt; neue Routen für Template-CRUD.
- `src/view/tabs/research.py` — Scanner-Bereich umgebaut (siehe Abschnitt 5).

## 2. Signal-Templates

Eine Datei pro Template in `signals/templates/*.yaml`:

```yaml
label: "CVD {ratio}x + London"
group: orderflow
expr: 'asset.cvd_imbalance(ratio) & Session("lo").is_active()'
params:
  ratio: [1.5, 2.0, 2.5]
```

- **Expression-Sprache = L4.** Der `expr`-String wird in einem eingeschränkten
  Namespace ausgewertet: `asset = Asset()`, `Session`, Parameter-Namen aus `params`.
  Keine Builtins, kein `pl` — L4-Regel 1 (kein Polars auf L4) gilt auch hier.
- **Parameter-Grid:** `params` wird kartesisch expandiert; jede Kombination ist ein
  eigener Kandidat im Sweep. `{param}`-Platzhalter im Label werden ersetzt.
- **FeatureDep-Auflösung:** Die evaluierte `Condition` trägt `_feature_deps`
  (z.B. Swing-Spalten). Der Scanner wendet vor der Auswertung alle Deps
  dedupliziert auf den LazyFrame an — damit funktionieren auch Struktur-Methoden,
  die Zusatzspalten brauchen. (`BarStudy._unwrap` ignoriert Deps heute; das ist
  der technische Kernpunkt der Integration.)
- **Fehlerbehandlung:** Syntaxfehler oder unbekannte Methoden im Ausdruck →
  Kandidat wird mit Fehlermeldung im Scan-Log übersprungen, Scan läuft weiter.
- **Migration:** Die 12 Blöcke aus `_FEATURE_SETS` werden einmalig als
  Template-Dateien angelegt und aus dem Python-Code gelöscht.

## 3. Statistik-Pipeline

Pro Kandidat und Horizont (Default-Horizonte wie bisher 1/3/5/10/20):

1. **Kosten-EV (beide Richtungen):**
   `ev_net_long = mean_ret − roundtrip`, `ev_net_short = −mean_ret − roundtrip`.
   Roundtrip = Entry-Fee + Exit-Fee + 2×Slippage aus `config.yaml`,
   im Tab überschreibbar. **Peak-Horizont** = Horizont mit maximalem |Netto-EV|.
   Die Richtung mit positivem Netto-EV am Peak-Horizont wird der Kandidat;
   die andere wird verworfen (ersetzt das bisherige fixe `peak_horizon=3`).
2. **Moving-Block-Bootstrap** statt naivem t-Test: p-Wert und 95%-Konfidenzintervall
   für den mittleren Forward-Return; Blocklänge ≈ Horizont (robust gegen
   Überlappungs-Autokorrelation). Implementierung in `src/core/math/`,
   wiederverwendbar für die restliche Math-Roadmap.
3. **Zeitsplit-Stabilität:** Zeitraum wird halbiert; Netto-EV muss in beiden
   Hälften dasselbe Vorzeichen haben. Beide Hälften-Werte werden gespeichert.
4. **BH-FDR** über den gesamten Sweep inkl. Parameter-Grid und beider Richtungen —
   mehr Tests führen automatisch zu strengeren Schwellen.

**PASS-Kriterium:**
Netto-EV > 0 am Peak-Horizont **UND** Bootstrap-p (BH-korrigiert) < α
**UND** Split-Stabilität. Sonst FAIL mit Grund im Log
(z.B. „EV brutto +, netto −" oder „nur 1. Hälfte").

## 4. Karten & Registry

`SignalCard` wird erweitert:

| Feld | Inhalt |
|---|---|
| `direction` | `long` / `short` |
| `ev_net` | Netto-EV am Peak-Horizont |
| `cost_assumption` | verwendeter Roundtrip-Kostensatz |
| `split_halves` | Netto-EV je Zeithälfte |
| `template`, `params` | Herkunft (Template-Datei + Parameter-Kombination) |
| `expr` | vollständiger L4-Ausdruck (ersetzt `l4_hint`) — copy-paste-fertig für die Strategie |

Alte YAML-Karten bleiben lesbar (Defaults in `from_dict`). Kanban-Phasen und
Board-Mechanik unverändert.

## 5. UI (Scanner-Bereich im Research-Tab)

*(UI-Feinschliff mit User abgestimmt am 2026-07-18, Visual-Mockups in
`.superpowers/brainstorm/`.)*

**Grundstruktur:** Linkes Bedien-Panel mit fester Breite (~300px), rechts
daneben die Console (Progress-Zeile, Log-Stream, Summary-Zeile) über die volle
Restbreite.

- **Sektion DATEN:** Asset-Dropdown (aus `data/`-Verzeichnissen), Zeitraum mit
  Preset-Chips „3M / 6M / 12M / ALLES" (gerechnet ab Datenende; füllen zwei
  editierbare Datumsfelder), Interval-Dropdown `1m/5m/15m/1h/4h/1d`
  (Default `1m`).
- **Sektion BLÖCKE** (Begriff „Blöcke" statt „Templates/Kandidaten" — gleiche
  Sprache wie im Kanban): Checkliste der gespeicherten Signal-Blöcke, nach
  Gruppe sortiert, jede Zeile mit Varianten-Anzahl (Parameter-Grid-Größe).
  Darunter Ad-hoc-Ausdruck (optional). Der Scan-Button zeigt die Gesamtzahl
  der expandierten Kandidaten: „SCAN STARTEN (N Kandidaten)".
- **Sektion ERWEITERT** (eingeklappt): Roundtrip-Kosten (leer = config),
  α (Default 0.05), Combine (Default 1).
- **Sektion NEUER BLOCK** (eingeklappt): 5 Felder — name, Label, Gruppe,
  Ausdruck, Parameter-Grid. Speichern validiert den Ausdruck und meldet
  Erfolg mit Varianten-Anzahl („✓ 'name' gespeichert · 3 Varianten") oder den
  Fehler; schreibt YAML.
- **Console:** Log-Stream wie bisher, ein Eintrag pro Kandidat mit Richtung,
  EV netto und PASS/FAIL. Warnzeile, wenn Interval × Zeitraum zu wenige Bars
  für belastbare Statistik ergibt (relevant bei 4h/1d).
- Registry-Ansicht bekommt die neuen Spalten Richtung + EV netto;
  Kanban bleibt strukturell unverändert (Checkliste zeigt Blöcke).

## 6. Nicht im Scope

- Automatisches Alpha-Mining (Option C) — Template + Parameter-Grid ist die
  spätere Andockstelle dafür.
- Quantil-/IC-Faktor-Pipeline für kontinuierliche Signale (Option B).
- `MarketFingerprint`, `QuickBacktest` unverändert.
- Kombination `combine=2` bleibt wie bisher (Cross-Group-Paare).

## Tests

- Template-Expansion (Grid, Label-Platzhalter, Validierung).
- Expression-Eval: gültige/ungültige Ausdrücke, Namespace-Beschränkung,
  FeatureDep-Auflösung (Struktur-Methode auf nacktem OHLCV-Frame).
- Kosten-Rechnung long/short (Brutto-PASS wird zu Netto-FAIL).
- Block-Bootstrap gegen bekannte Verteilung (Kalibrierung der p-Werte).
- Zeitsplit-Logik (stabil/instabil).
- Registry-Rückwärtskompatibilität (alte Karten ohne neue Felder).
- API-Routen: Scan mit Datenauswahl, Template-CRUD, laufender Scan blockiert (409).
