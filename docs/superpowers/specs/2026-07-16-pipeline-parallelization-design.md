# Pipeline & WFO: von totem Fork-Parallelismus zu echter Thread-Parallelität (2026-07-16)

## Problem

Ausgangsfrage: "Wie optimieren wir die bestehende Infrastruktur für
Schnelligkeit, Erweiterbarkeit und Modularität?" — konkretisiert auf den
akuten Schmerzpunkt: gesamter Multi-Strategy-Pipeline-Lauf ist langsam,
WFO wird mit wachsender Split-/Trial-Zahl zunehmend langsamer.

Profiling (Worker-Level-Instrumentierung per Monkeypatch, da plain
`cProfile` auf dem Parent-Prozess die Fork-Kinder nicht sieht) hat zwei
verzahnte Root Causes aufgedeckt, keine Vermutungen:

**1. WFO-Parallelisierung ist toter Code.**
`walk_forward.py:312`: `_parallel = len(self.strategies) > 1 and hasattr(os, "fork")`.
`validator.py:139/200` instanziiert `WalkForwardOrchestrator` aber immer mit
`strategies=[eine_einzelne_strategie]` — die äußere Pipeline forkt bereits
pro Strategie einen eigenen Prozess. `len(self.strategies)` ist in
Produktion **immer 1**, die Bedingung damit **immer False**. Alle Splits ×
Optuna-Trials laufen seriell auf einem Kern, unabhängig von Kernzahl.
Skaliert linear mit Split-/Trial-Zahl — genau das gemeldete Symptom.

**2. Fork ist auf macOS bereits nachweislich unsicher.**
`runner.py:607`: `_parallel = sys.platform != "darwin"  # fork + Polars/Numba
= Semaphore-Deadlock auf macOS`. Seit dem ursprünglichen Architektur-Commit
(`d8206af`) ist die äußere Strategie-Parallelisierung auf macOS (Zielplattform
dieses Projekts: Apple Silicon) komplett deaktiviert. Ein naiver Fix von (1)
über ein zusätzliches, verschachteltes `ProcessPoolExecutor(fork)` in WFO
würde denselben Deadlock-Mechanismus in einem bisher ungetesteten Pfad
reproduzieren.

**Verifiziert, nicht angenommen:** Splits sind unabhängig (kein Zustand
wird zwischen Split *i* und *i+1* weitergereicht — `kelly_fraction` ist
fix, `is_shared`/`oos_shared` werden pro Split unabhängig aus den
Zeitgrenzen berechnet). Sicher parallelisierbar, aber `_stitch_oos_equity`
verkettet OOS-Stücke in **Anhänge-Reihenfolge**, nicht sortiert nach
Split-Index — bei paralleler Ausführung kommen Ergebnisse in
Fertigstellungs-Reihenfolge zurück, das muss beim Fix explizit behandelt
werden.

**Nebenbefund, nicht Teil des Kernproblems:** `BatchOptunaOptimizer`
(`optimizer.py:114`) batcht bereits 32 Trials pro Runde über
`jit_batch_simulate()` + `prange` — aber nur wenn ALLE optimierbaren
Parameter reine Execution-Params sind (`break_even_r`, `trailing_r`,
`tp1_r`, `tp1_size`). Die aktuell aktive Strategie (`AAA_Trade`) optimiert
Signal-Params (`delta_ratio`, `cvd_lookback`, `confirm_window`,
`hurst_thresh`) und fällt damit auf den generischen, komplett seriellen
`OptunaOptimizer`-Pfad zurück — das ist der Regelfall für die meisten
Strategien, nicht der Sonderfall.

## Entscheidung

**ProcessPoolExecutor + fork → ThreadPoolExecutor, an beiden bisher
fork-basierten Parallelisierungsstellen** (äußere Strategie-Parallelisierung
in `runner.py` UND neue Split-Parallelisierung in `walk_forward.py`).

Begründung: Sowohl Polars (`.collect()`, intern via Rayon-Thread-Pool) als
auch Numba (nopython-Modus) geben die GIL während der eigentlichen
Rechenarbeit frei — echte Parallelität ist über Threads erreichbar, ohne
Fork-Deadlock-Risiko, ohne Pickling-Overhead für große DataFrames, ohne
Oversubscription-Rechnerei zwischen zwei Prozess-Ebenen. Dasselbe Muster
nutzt `AssetDataLoader` bereits korrekt für I/O (`ThreadPoolExecutor
(I/O-bound, korrekt)` laut vorhandenem Kommentar) — wird hier auf
CPU-bound-mit-GIL-Release erweitert.

### Kern-Änderungen

**A. `src/core/pipeline/runner.py` — äußere Strategie-Parallelisierung**
- `_parallel = sys.platform != "darwin"` entfällt ersatzlos — Threads
  laufen plattformunabhängig identisch.
- `ProcessPoolExecutor(mp_context=fork, initializer=_init_worker,
  initargs=...)` → `ThreadPoolExecutor(max_workers=n_workers)`.
- Der `_init_worker`/`_worker_*`-Modul-Global-Mechanismus (nötig unter Fork,
  weil jeder Prozess über COW seine eigene Kopie bekommt) entfällt. Unter
  Threads teilen sich alle Worker denselben Modul-Namensraum — Globals
  wären hier eine Race Condition, kein Feature. Ersatz: `_run_pipeline_task`
  bekommt `pipeline`, `raw_cache`, `processed_cache`, `confs` als explizite
  Funktionsargumente statt sie aus Modul-Globals zu lesen. Sauberer als
  vorher — kein COW-Workaround mehr nötig, da kein Pickling/keine
  Prozessgrenze mehr existiert.
- JIT-Warmup (`warmup_jit()`) bleibt vor Pool-Erstellung — unter Threads
  ohnehin trivial korrekt, da kompilierter Code prozessweit im Speicher
  liegt und von allen Threads sofort genutzt wird (kein COW-Argument mehr
  nötig, aber Reihenfolge — Warmup vor erstem parallelem Zugriff — bleibt
  aus Kaltstart-Gründen sinnvoll).

**B. `src/validation/walk_forward.py` — neue Split-Parallelisierung**
- Feature-Precompute (`Pipeline._precompute_shared_features`) für alle
  Splits vorab ausführen statt pro Split-Iteration innerhalb der
  bestehenden `for i, sp in enumerate(splits)`-Schleife.
- Flache Task-Liste über alle `(split_idx, strat)`-Paare bauen und an
  **einen** `ThreadPoolExecutor` submitten (Größe: `budget`, siehe unten).
- `_WFO_SHARED`-Modul-Dict (COW-Workaround für Fork) entfällt — `is_shared`/
  `oos_shared` werden direkt als Argumente im Task-Tuple übergeben, kein
  Pickling nötig, da Threads denselben Adressraum teilen.
- **Ergebnisse vor Aggregation explizit nach `split_idx` sortieren**, bevor
  sie in `oos_pieces`/`oos_trade_logs`/`split_stats` einsortiert werden —
  `ThreadPoolExecutor.map()` liefert Ergebnisse zwar in Submission-
  Reihenfolge zurück (anders als `as_completed()`), aber das wird hier
  explizit als Invariante festgehalten und getestet statt implizit
  vorausgesetzt.

**C. Kern-Budget zwischen den beiden Ebenen aufteilen**
Die äußere Ebene (`n_outer_workers` = Anzahl aktiver Strategien, gedeckelt
auf `cpu_count()`) und die innere Ebene (Splits pro Strategie) laufen
gleichzeitig — ohne Budgetierung droht Oversubscription bei mehreren
aktiven Strategien. `runner.py` berechnet
`inner_budget = max(1, cpu_count() // n_outer_workers)` und reicht ihn über
`ValidationConfig` an `WalkForwardOrchestrator` durch. Bei 1 aktiver
Strategie (aktueller Fall): volle Kernzahl für Splits. Bei 4 aktiven
Strategien: 4 äußere Worker sättigen die Kerne bereits, `inner_budget`
tendiert Richtung 1 — Splits bleiben dann effektiv seriell, nie schlechter
als heute.

Zusätzlich zu budgetieren: `POLARS_MAX_THREADS` und `NUMBA_NUM_THREADS`.
Beides sind **prozessweite**, nicht thread-lokale Einstellungen, die beim
jeweils ersten Gebrauch von Polars/Numba initialisiert werden — der
bisherige Trick `os.environ["POLARS_MAX_THREADS"] = "2"` *innerhalb* eines
Fork-Worker-Prozesses funktioniert unter Threads nicht mehr (ein Thread
kann die für den gesamten Prozess geltende Einstellung nicht nachträglich
lokal überschreiben). Muss stattdessen **einmalig beim Prozessstart**
gesetzt werden, bevor Polars/Numba zum ersten Mal importiert werden,
basierend auf der erwarteten maximalen gleichzeitigen Thread-Zahl
(`n_outer_workers × inner_budget`).

`jit_batch_simulate` (`parallel=True`, nur im `BatchOptunaOptimizer`-Pfad
relevant) nutzt Numbas eigenen `prange`-Thread-Pool — bei gleichzeitigem
Aufruf aus mehreren äußeren Threads muss `NUMBA_NUM_THREADS` entsprechend
mit budgetiert werden, sonst Oversubscription zwischen äußerer
Thread-Parallelität und innerer prange-Parallelität in genau diesem
Sonderfall.

## Quick Wins (in derselben Spec, gleicher Umsetzungsschritt)

**D. Import-Warmup vor Pool-Erstellung.**
`scipy.stats` (über `src/analytics/multi_asset_metrics.py`) wird aktuell
lazy beim ersten `run_strategy()`-Aufruf importiert — unter dem
Fork-Modell zahlt das jeder Kind-Prozess erneut (~0.77s), weil der Import
nach dem Fork-Zeitpunkt liegt. Unter dem neuen Thread-Modell entfällt
dieses Problem ohnehin automatisch (ein Prozess, ein Modul-Namensraum,
Import passiert genau einmal für alle Threads) — kein Extra-Code nötig,
Nebeneffekt der Architekturänderung. Trotzdem: `scipy.stats` und andere
schwere Importe (`optuna`, `numba`-kompilierte Module) explizit vor
`warmup_jit()` in `runner.py` importieren, damit der Kaltstart-Import
nicht den ersten parallelen Task verzögert, sondern sichtbar im
"Marktdaten synchronisieren"-Schritt passiert.

**E. `volume_profile.py:84` — `map_groups()`-Python-Callback.**
`_compute_day_for_group` läuft aktuell über `lf.group_by("_date").
map_groups(...)` — 1817 Aufrufe, ~0.7s in einem Split. Wichtig:
laut Commit `d8206af` wurde das bewusst so gebaut, um lazy zu bleiben
(Ersatz für ein vorheriges `lf.collect()` + `partition_by`, das eager war).
Der Fix muss diese Lazy-Eigenschaft erhalten — reine Vektorisierung über
native Polars-Window-Expressions (`.over("_date")`) statt eines
Python-Callbacks, **nicht** zurück zu eager `collect()`+`partition_by`.
Scope: nur wenn sich die Tagesgruppen-Logik in `_compute_day_for_group`
tatsächlich ohne Python-Callback als Window-Funktion ausdrücken lässt —
das wird beim Implementieren verifiziert, nicht hier vorab angenommen.

## Tests

- **Serial-vs-Parallel-Parität:** Ein Regressionstest lässt dieselbe
  WFO-Config einmal mit `inner_budget=1` (seriell, heutiges Verhalten) und
  einmal mit `inner_budget>1` (parallel) laufen und vergleicht aggregierte
  Metriken (OOS-Sharpe pro Split, gestitchte Equity-Kurve) auf exakte
  Übereinstimmung. Stellt sicher, dass die Parallelisierung nur
  beschleunigt, keine Ergebnisse verändert.
- **Split-Reihenfolge:** Test, der absichtlich Splits in
  unterschiedlicher Bearbeitungsdauer simuliert (z.B. durch
  unterschiedliche `n_trials` pro Split) und prüft, dass die gestitchte
  Equity-Kurve trotzdem chronologisch korrekt ist (Split-Index-Sortierung
  vor Aggregation greift).
- **Kein Deadlock/Hang:** Ein Pipeline-Lauf mit mehreren aktiven
  Strategien (z.B. die 4 historisch aktiven: AAA_Trade, ZScoreMeanRev,
  LondonBreakout, Momentum_Basket) muss unter dem Thread-Modell
  vollständig durchlaufen, mit Timeout-Guard im Test, um ein stilles
  Hängenbleiben sichtbar zu machen statt es als "läuft halt lang" zu
  interpretieren.
- **Volume-Profile-Vektorisierung (E):** Bestehende Tests für
  `volume_profile.py` (falls vorhanden) müssen unverändert grün bleiben —
  reine Performance-Änderung, kein Verhaltensunterschied erlaubt.

## Out of Scope

- `BatchOptunaOptimizer`/`jit_batch_simulate`-Pfad (reine
  Execution-Param-Strategien) — funktioniert bereits, nicht Teil dieses
  Fixes.
- Genereller Umbau auf einen flachen Task-Pool über (Strategie × Split)
  statt der zwei-Ebenen-Struktur (früher als "Approach A" diskutiert) —
  bewusst zurückgestellt. Erst relevant, wenn die Strategie-Anzahl stark
  wächst und die Zwei-Ebenen-Budgetierung (C) an ihre Grenzen stößt.
- Optuna-Trial-Level-Parallelisierung (früher "Approach C") — würde
  shared Storage-Backend brauchen, kein Mehrwert gegenüber Split-Level-
  Parallelisierung bei diesem Workload.
