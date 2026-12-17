# QuantProjects — Dashboard & Metriken

---

## Validierung — Legende & Interpretation

Drei Gates müssen grün sein, bevor eine Strategie live geht.

### Gate 1 — Statistischer Edge

| Bedingung | Bedeutung |
| :--- | :--- |
| p < 0.05 | Return ist nicht Zufall |
| CI > 0 | Sharpe-Konfidenzintervall positiv |
| \|t\| > 2 | ~gleich p < 0.05 |

### Gate 2 — Robustheit

| Bedingung | Bedeutung |
| :--- | :--- |
| DSR > 0.5 | Optuna-Suchglück ausgeschlossen |
| PBO < 0.3 | IS-Winner gewinnt auch OOS |
| Deg < 1.5 | IS/OOS-Sharpe kaum Abfall |

### Gate 3 — Praxis

| Bedingung | Bedeutung |
| :--- | :--- |
| MTRL < 12M | Bestätigung in <1 Jahr |
| Ruin < 1% | MC zeigt kein Verlustrisiko |
| OOS > 0 | Strategie verdient OOS Geld |

### Verdikt

| Badge | Bedeutung |
| :--- | :--- |
| **BEREIT** | alle Gates bestanden |
| **ANPASSUNG NÖTIG** | mindestens ein Gate mit Warnung |
| **NICHT BEREIT** | mindestens ein Gate kritisch gescheitert |

### Grauzonen

| Wert | Bedeutung |
| :--- | :--- |
| DSR 0.3–0.5 | unklar — weder Overfit noch sicher |
| p 0.05–0.15 | schwache Evidenz — mehr Daten nötig |
| Deg 1.5–2.0 | Warnung, kein Ausschluss |
| MTRL 12–24M | vertretbar wenn Gates 1 + 2 grün |

---

## Kennzahlen im Dashboard

### Performance

| Kennzahl | Bedeutung | Gut |
| :--- | :--- | :--- |
| **Net Profit** | Absoluter Gewinn/Verlust in USD nach allen Fees und Slippage | Positiv |
| **ROI** | `(Endkapital − Startkapital) / Startkapital × 100` | > 0% |
| **Sharpe Ratio** | `Ø tägliche Rendite / Std(tägliche Renditen) × √252` | > 1.0 solide, > 2.0 sehr gut |
| **Sortino Ratio** | Wie Sharpe, aber nur negative Tage im Nenner | > 1.5 gut |
| **Calmar Ratio** | `Ann. ROI / Max Drawdown (%)` | > 1.0 gut |
| **Max Drawdown** | Größter prozentualer Rückgang vom Peak bis zum Tief | < 20% konservativ |

> **Warum tägliche Basis?** 1-Minuten-Daten haben Tausende Nullrenditen (keine offenen Trades). Sharpe auf Minuten-Basis wäre künstlich aufgebläht. Tägliche Aggregation ist der Standard.

---

## Walk-Forward Validierung (WFO)

Der Backtestzeitraum wird in N gleiche Blöcke aufgeteilt. Jeder Block hat einen **IS-Teil** (In-Sample, Training) und einen **OOS-Teil** (Out-of-Sample, Test). Die OOS-Ergebnisse werden zur **gestichten Equity-Kurve** zusammengenäht.

```
Degradation = Ø IS-Sharpe / Ø OOS-Sharpe
```

| Wert | Label | Bedeutung |
| :--- | :--- | :--- |
| < 1.5 | **ROBUST** | OOS hält nahezu mit IS mit — echtes Signal |
| 1.5 – 3.0 | **ÜBERANGEPASST** | teilweise Overfitting |
| > 3.0 / OOS negativ | **KEIN OOS PROFIT** | Strategie funktioniert nur auf historischen Daten |

---

## Monte Carlo

1000 zufällige Permutationen der Trade-Reihenfolge. Die echte Equity-Kurve wird mit der Verteilung der Zufallspfade verglichen.

| Urteil | Bedeutung |
| :--- | :--- |
| **SEQUENZ ROBUST** (≥ 75. Pz.) | Strategie hätte auch in anderer Reihenfolge gut performt — kein Glückslauf |
| **GRENZWERTIG** (≥ 50. Pz.) | Sequenz-Abhängigkeit vorhanden |
| **SEQUENZ INSTABIL** (< 50. Pz.) | Ergebnis vom Zufallsglück abhängig |

> Kein Ersatz für OOS-Validierung auf echten Zeitreihen — Monte Carlo misst nur die Reihenfolge, nicht die Zeitstruktur.

---

## Optuna Parameter-Optimierung

Nur aktiv wenn `optimizer.enabled: true` in `config.yaml` und `validation.mode: walk_forward`.

**Ablauf pro WFO-Split:**
1. Optuna durchsucht den Parameterraum auf IS-Daten (`n_trials` Versuche)
2. Bester Trial → Parameter werden auf ungesehene OOS-Daten angewendet
3. OOS-Equity fließt in die gestichte Kurve ein

Objective-Optionen: `sharpe` (Standard), `sortino`, `calmar`, `pareto` (multi-criteria Sharpe + Calmar).

> **Overfitting-Schutz:** Optuna optimiert ausschließlich auf IS-Daten. Die Degradation zeigt ehrlich, ob die gefundenen Parameter generalisieren.

### Optimizer-Tab — Charts

#### Wichtigkeit (`|r|`)

Balkendiagramm aller optimierten Parameter, sortiert nach absolutem Pearson-r zur Objective-Metrik (Sharpe/Sortino/Calmar). Zeigt welcher Parameter den größten Einfluss auf das Ergebnis hat.

| Farbe | Wert | Bedeutung |
| :--- | :--- | :--- |
| Grün | ≥ 0.30 | starker Einfluss — gut eingestellt |
| Orange | 0.15 – 0.30 | mittlerer Einfluss |
| Grau | < 0.15 | kaum Einfluss — Parameter ist unkritisch oder zu eng gewählt |

Kategorische Parameter (z.B. `session`) werden per Eta-Squared bewertet statt Pearson-r.

#### Parallel Coords

Zeigt alle Trials im **Top-20%-Bereich** des Objectives — gefärbt von Rot (schlechter) nach Grün (besser). Jede Linie ist ein Trial, jede Achse ein Parameter. Erkennbar: welche Parameterkombinationen konsistent gut abschneiden.

#### Parameterstabilität

Pro Parameter ein Punkt pro WFO-Split — der jeweils **beste gefundene Wert** in diesem IS-Fenster. Zeigt ob der Optimizer in verschiedenen Zeitfenstern zum selben Wert konvergiert.

**Farbe = Variationskoeffizient** (`1 − std/mean` über alle Splits):

| Farbe | Score | Bedeutung |
| :--- | :--- | :--- |
| Grün | ≥ 0.80 | Parameter konvergiert stabil — robust |
| Orange | 0.55 – 0.80 | leichte Drift — vertretbar |
| Rot | < 0.55 | starke Streuung — Overfitting-Verdacht |

**Wichtig:** Farbe und visuelle Linie können auseinandergehen. Ein Parameter der zwischen 28 und 32 springt (mean=30) hat CV=0.07 → grün, sieht aber trotzdem wie eine Wellenlinie aus. Maßstab ist die relative Streuung — **eine flache Linie ist immer das stärkere Signal als die Farbe allein.**

Die gestrichelte Medianlinie zeigt den empfohlenen Wert für `PARAMS`.

#### Session Performance

Nur sichtbar wenn `session` als optimierter Parameter definiert ist. Balkendiagramm: Ø Sharpe aller Trials pro Session (`as` / `lo` / `ny` / alle). Zeigt welche Handelssession am besten mit der Strategie harmoniert — unabhängig davon welchen Wert der Optimizer als Gewinner wählt.

#### Parameter-Empfehlung

Block ganz oben im Optimizer-Tab pro Strategie. Zeigt den **Median** jedes optimierten Parameters über alle WFO-Splits — fertig formatiert als Copy-Paste-Block für `PARAMS`. Nur relevant wenn Stabilität ≥ orange.

#### WFO Split-Tabelle

Zeigt pro Split: IS-Sharpe, OOS-Sharpe, IS-ROI, OOS-ROI, IS-Trades, OOS-Trades und die optimierten Parameter. Dient zum schnellen Identifizieren von Splits die OOS stark abweichen — ein einzelner schlechter Split kann den Ø OOS-Sharpe stark verzerren.

#### Pareto-Optimierung

Nur sichtbar wenn `objective: pareto` in `config.yaml`. Scatter pro Split: X = Sharpe, Y = Max Drawdown. Jeder Punkt ist ein nicht-dominierter Trial (Pareto-Front). Der ausgewählte Punkt (Utility-Funktion `best_calmar`) ist markiert. Zeigt den Trade-off zwischen Rendite und Drawdown über alle Splits.

---

### Validation-Tab — Charts

#### OOS-Equity (Walk-Forward)

Die **gestichte OOS-Kurve**: jeder Abschnitt ist das ungesehene OOS-Fenster eines WFO-Splits mit den auf dem jeweiligen IS-Fenster optimierten Parametern. Im Optimizer-Tab zusätzlich als Vergleich gegen die Fix-Parameter-Backtest-Kurve (gepunktet). Wenn die OOS-Kurve deutlich unter dem Fix-Backtest liegt, generalisieren die optimierten Parameter nicht.

#### Monte Carlo — Permutation

1000 Permutationen der Trade-Reihenfolge. Die echte Equity-Kurve liegt im Konfidenzband — gefärbt nach Strategie. Grauband = 5.–95. Perzentil, dunkleres Band = 25.–75. Perzentil.

| KPI | Bedeutung |
| :--- | :--- |
| **Real im Pz.** | Rang der echten Kurve in der Verteilung. ≥ 75. Pz. = sequenzrobust |
| **Ruin** | Anteil der 1000 Pfade die auf 0 fallen |

Permutation testet ob das **Ergebnis von der Trade-Reihenfolge abhängt** — nicht von der Zeitstruktur.

#### Monte Carlo — Block-Bootstrap (Resample)

Wie Permutation, aber Trades werden mit Zurücklegen gezogen (Bootstrap). Testet **Stabilität gegen Sampling-Variation** — robustere Schätzung der Renditeverteilung als Permutation. Blau dargestellt.

#### Cost Stress

Equity-Verlauf bei skalierten Kosten: 1× (Basis), 1.5×, 2×, 3×. Zeigt ab welchem Kostenfaktor die Strategie aufhört zu verdienen. Eine Strategie die bei 2× Kosten noch positiv ist, hat echten Edge — eine die bei 1.5× bereits bricht, lebt von engen Spreads.

#### Regime-Analyse

Tabelle: Strategie-Performance aufgeteilt nach Volatilitätsregime (Rolling 20-Tage-Volatilität). Drei Klassen: Low-Vol, Mid-Vol, High-Vol.

| Spalte | Bedeutung |
| :--- | :--- |
| **TRADES** | Anzahl Trades in diesem Regime |
| **WIN** | Win-Rate |
| **AVG PNL** | Ø PnL pro Trade |
| **SHARPE** | Trade-Sharpe (nicht annualisiert) |
| **PF** | Profit Factor |
| **MAX-DD** | Maximaler Drawdown im Regime |

Nützlich um zu verstehen ob die Strategie in ruhigen oder volatilen Phasen besser funktioniert.

---

### Sensitivity-Analyse — Charts

Nur aktiv wenn `sensitivity.enabled: true` in `config.yaml`. Testet jeden Parameter einzeln (OAT — One-At-a-Time): Wert wird in Schritten von −50% bis +50% vom Default verändert, Sharpe wird neu gemessen.

#### Gesamtverdikt-Banner

| Verdikt | Bedeutung |
| :--- | :--- |
| **ROBUST** | ≥ 60% der Parameter haben Sharpe-Varianz < 20% |
| **SENSITIV** | Gemischtes Bild — einzelne Parameter prüfen |
| **GRENZWERTIG** | ≥ 50% der Parameter haben Cliff-Edges |
| **ÜBERFIT-RISIKO** | Mindestens 1 Parameter im schmalen Fenster — OOS besonders kritisch |

#### Sensitivity Heatmap

X-Achse: Parameter. Y-Achse: Delta in % vom Default (−50% bis +50%). Farbe: Sharpe. Grün = gut, Rot = schlecht.

Erkennbar: Ist die Farbe über viele Delta-Stufen stabil grün → robuster Parameter. Bricht die Farbe bei kleiner Abweichung ein (ein roter Streifen) → Cliff-Edge, Parameter ist sehr empfindlich.

| Label | Schwelle | Bedeutung |
| :--- | :--- | :--- |
| **ROBUST** | Varianz < 20% des Basis-Sharpe | gut parametrisiert |
| **SENSITIV** | Varianz 20–40% | verfeinern |
| **CLIFF-EDGE +** | Sharpe-Abfall > 50% nach oben | obere Bound reduzieren |
| **CLIFF-EDGE −** | Sharpe-Abfall > 50% nach unten | untere Bound erhöhen |
| **SCHMALES FENSTER** | Cliff in beide Richtungen | starkes Overfitting-Risiko |
| **IRRELEVANT** | Varianz < 10% | Parameter festpinnen (kein `low`/`high`) |

#### Parameter-Feedback Tabelle

Kompakte Tabelle mit einem Eintrag pro Parameter: Label, stabile Zone `[lo, hi]`, Empfehlung. Direkt umsetzbar — zeigt welche Bounds angepasst werden sollten.

#### Zwei-Wege-Check (WFO ↔ Sensitivity)

Vergleicht den WFO-Median-Wert (aus der Parameterstabilität) mit der stabilen Zone aus der Sensitivity. Drei Statuswerte:

| Status | Bedeutung |
| :--- | :--- |
| **CONFIRMED** | WFO-Wert liegt in der Sensitivity-Stabilitätszone — doppelt bestätigt, vertrauenswürdig |
| **WARNING** | WFO-Wert nahe am Rand der Zone — kleinen Puffer in die Bounds einbauen |
| **OUTSIDE** | WFO-Wert außerhalb der stabilen Zone — kritisch: Optimizer und Sensitivity widersprechen sich |

#### Auto-Refine

Nur sichtbar wenn mindestens ein Parameter eine Cliff-Edge hat. Das System verkleinert die Suchbounds automatisch (Cliff abschneiden) und führt einen neuen Optuna-Lauf durch. Zeigt: alte Bounds vs. neue Bounds, Sharpe vorher vs. nachher. Positiver Sharpe-Delta = Bounds-Einengung hat geholfen.

## Research-Tab

### Scanner (v2)

Der Scanner testet Signal-Ideen statistisch, bevor eine Strategie gecodet wird.
Signal-Blöcke sind YAML-Templates in `signals/templates/` (L4-Ausdrücke mit
Parameter-Grid) und können direkt im Tab angelegt werden („Neuer Block").

Datenauswahl im Tab (Asset / Zeitraum / Interval, gecacht über den FeatureStore)
— unabhängig vom letzten Backtest-Run.

PASS-Kriterium: **Netto-EV > 0** (nach Roundtrip-Kosten aus config.yaml, im Tab
überschreibbar) **UND Bootstrap-p (BH-korrigiert) < α** (Moving-Block-Bootstrap,
robust gegen überlappende Forward-Returns) **UND Zeitsplit-Stabilität**
(Netto-EV in beiden Zeithälften positiv). Jedes Signal wird in beide Richtungen
getestet — stark negativer EV wird zur Short-Karte.

Validierte Karten enthalten den copy-paste-fertigen L4-Ausdruck (`expr`) für die
spätere Strategie-Implementierung.
