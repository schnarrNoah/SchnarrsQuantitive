# Strategy Reference — Parameter & Trade-Log Handbuch

Dieses Dokument erklärt alle Parameter die eine Strategie beeinflussen,
und wie der Trade-Log gelesen wird. Kein Tutorial — nur Referenz.

---

## 0. Datenpipeline — Binance aggTrades

### Ordnerstruktur

```
QuantProjects/
  binance_csv/          ← neue CSVs hier ablegen
    BTCUSDT/
      BTCUSDT-aggTrades-2024-01.csv
      BTCUSDT-aggTrades-2024-02.csv
    ETHUSDT/
      ETHUSDT-aggTrades-2025-01.csv
  data/                 ← automatisch generierte Tick-Parquets
    BTCUSDT/
      2024-01.parquet
      2024-02.parquet
      ...
    ETHUSDT/
      2025-01.parquet
```

### Automatischer Workflow

Beim Start von `Quant.py` wird `binance_csv/` automatisch geprüft. Neue CSVs werden verarbeitet und danach gelöscht — kein manueller Eingriff nötig.

```
CSV ablegen → Quant.py starten → Parquet aktualisiert → CSV gelöscht → Backtest startet
```

### Manuell ausführen

```python
from src.data.ingest import BinanceTickManager

mgr = BinanceTickManager()
mgr.sync("BTCUSDT")      # einen Ticker verarbeiten
mgr.sync_all()           # alle Ticker auf einmal
mgr.status()             # Übersicht + Lücken-Check
```

### Regeln

| Situation | Verhalten |
|---|---|
| Monat bereits als Parquet vorhanden | CSV wird übersprungen (kein Duplikat) |
| Aktueller Monat (unvollständig) | Parquet wird geschrieben, CSV bleibt erhalten |
| Vergangener Monat neu verarbeitet | Parquet geschrieben, CSV gelöscht |
| Lücke (Monat fehlt) | `status()` meldet: `LÜCKEN: 2025-02 ← CSVs fehlen!` |

### Tick-Schema

| Spalte | Typ | Beschreibung |
|---|---|---|
| `t` | Datetime[ms] | Timestamp des Trades |
| `price` | Float32 | Ausführungspreis |
| `qty` | Float32 | Handelsmenge |
| `is_buyer_maker` | Bool | `true` = Taker ist Verkäufer (Sell-Trade) |

Daraus abgeleitet beim Laden: `o, h, l, c, v, buy_vol, sell_vol` (aggregiert zum konfigurierten Interval).

```python
# buy_vol / sell_vol für Order-Flow-Imbalance:
ofi = (buy_vol - sell_vol) / v   # positiv = Kaufdruck, negativ = Verkaufsdruck
```

### Neuen Ticker hinzufügen

1. Ordner anlegen: `binance_csv/ETHUSDT/`
2. CSVs hineinlegen: `ETHUSDT-aggTrades-YYYY-MM.csv`
3. `Quant.py` starten oder `mgr.sync("ETHUSDT")` aufrufen
4. Config anpassen: `assets: ["data/ETHUSDT"]`

---

### Externe Marktdaten

Wenn `external_data.enabled: true` in `config.yaml`, lädt `ExternalDataManager.sync_all()` beim Start automatisch externe Zeitreihen und speichert sie unter `data/{TICKER}/external/`.

#### Konfiguration

```yaml
external_data:
  enabled: true
  sync_on_start: true
  funding_rate: true
  hashrate: true
  difficulty: true
```

#### Ordnerstruktur

```
data/
  BTCUSDT/
    external/
      funding_rate.parquet   ← Binance Funding Rates (8-stündlich, seit 2019-09-10)
      hashrate.parquet       ← Blockchain.com Hashrate (täglich, seit 2009-01-03)
      difficulty.parquet     ← Blockchain.com Mining-Difficulty (täglich, seit 2009-01-03)
```

#### Sync-Verhalten

| Datenquelle | Endpunkt | Auflösung | Inkrementell |
|---|---|---|---|
| Binance Funding Rate | `fapi.binance.com/fapi/v1/fundingRate` | 8-stündlich | Ja — lädt ab letztem gespeicherten `t` |
| Blockchain.com Hashrate | `api.blockchain.info/charts/hash-rate` | täglich | Nein — Single-Request, vollständige Historie |
| Blockchain.com Difficulty | `api.blockchain.info/charts/difficulty` | täglich | Nein — Single-Request, vollständige Historie |

Kein API-Key erforderlich. Funding Rate benötigt einen gültigen Binance-Ticker (z.B. `BTCUSDT`). Blockchain.com-Daten sind Bitcoin-spezifisch.

#### Parquet-Schema

**`funding_rate.parquet`:**

| Spalte | Typ | Beschreibung |
|---|---|---|
| `t` | Datetime[ms] | Funding-Zeitpunkt (UTC, 8-stündlich) |
| `funding_rate` | Float32 | Funding Rate als Dezimalzahl (positiv = Longs zahlen) |
| `mark_price` | Float32 | Mark-Preis zum Funding-Zeitpunkt |

**`hashrate.parquet` / `difficulty.parquet`:**

| Spalte | Typ | Beschreibung |
|---|---|---|
| `t` | Datetime[ms] | Datum (UTC, täglich) |
| `hashrate` / `difficulty` | Float32 | Wert des jeweiligen Charts |

#### Integration in die L1-Pipeline

`join_external_data()` (`src/data/external_loader.py`) wird während der L1-Berechnung aufgerufen und joined die Parquets via `join_asof(strategy="backward")` in den Hauptdatensatz. Das bedeutet: jede 1m-Kerze erhält den zuletzt verfügbaren externen Wert — vollständig look-ahead-safe. Der L1-Cache wird automatisch invalidiert wenn externe Parquets neuer sind.

Die resultierenden Spalten (`funding_rate`, `hashrate`, `difficulty`) sind danach direkt in `entry_rules()` via `asset.*`-Methoden verfügbar — kein `prepare_features()` nötig.

---

## 1. Simulator-Parameter

> **Öffentliche API:** Der Simulator wird über `run_simulation()` aus `src/simulation/executor.py` aufgerufen — nicht direkt über `jit_simulator`. `run_simulation()` validiert alle Inputs einmalig vor dem JIT-Aufruf und loggt Fehler nach `errors.log`. Der JIT selbst bleibt dadurch unberührt.

Globale Parameter in `config.yaml` — pro Strategie via `configure_risk()` und PARAMS anpassbar.

> **Config-Validation:** `_validate_config()` wird automatisch beim Import von `src/config/config.py` aufgerufen (direkt nach `safe_load()`). Fehlende Pflicht-Keys, ungültige Werte oder eine falsche `active_strategies`-Definition werfen sofort `PipelineConfigError` — bevor die Pipeline startet.

| Parameter | Default | Beschreibung |
|---|---|---|
| `balance` | — | Startkapital |
| `risk_percent` | — | Risiko pro Trade (0.02 = 2% des aktuellen Kapitals) |
| `entry_fee_rate` | 0.0005 | Taker-Fee auf Entry (0.05%) |
| `exit_fee_rate` | 0.0005 | Taker-Fee auf Exit (0.05%) |
| `slippage` | 0.0001 | Legacy-Flat-Slippage (wird durch `slippage_model` überschrieben) |
| `max_trade_candles` | 390 | Timeout: Force-Close nach N 1min-Kerzen (390 = 6.5h) |
| `max_leverage` | 3.0 | Maximaler Hebel (Notional als Vielfaches des Kapitals) |

### Slippage-Modell

Drei Modelle — in `config.yaml` unter `backtest.slippage_model`:

| Modell | Formel | Beschreibung |
|---|---|---|
| `flat` | `slip = flat_rate` | Pauschale — kein Bezug zu Trade-Größe oder Volumen |
| `linear_impact` | `slip = spread_rate + (order_size / candle_volume) × impact_factor` | Realistisch für kleine bis mittlere Positionen |
| `sqrt_impact` | `slip = spread_rate + sqrt(order_size / candle_volume) × impact_factor` | Almgren-Chriss — realistischer für große Orders |

```yaml
backtest:
  slippage_model:
    model: "linear_impact"
    spread_rate: 0.0005      # 0.05% Bid/Ask-Spread
    impact_factor: 0.01      # Markttiefe-Koeffizient
```

### Exit-Management — via `RiskProfile` und `configure_risk()`

Trade-spezifisches Risiko (Break-Even, Trailing Stop, Partial TP) wird über `risk=RiskProfile(...)` direkt in `long()`/`short()` gesetzt. `configure_risk()` ist nur noch für Account-Level-Limits.

**Trade-spezifisch — `RiskProfile` in `long()`/`short()`:**

| RiskProfile-Feld | Beschreibung |
|---|---|
| `break_even_at` | SL auf Entry wenn N×R im Profit |
| `trailing_stop` | SL trails N×R hinter Best-Price |
| `partial_tp` | `(r_level, size)` — Teilschließung bei N×R, `size`-Anteil, Rest läuft weiter |

**Account-Level — `configure_risk()` via RiskManager:**

| RiskManager-Methode | Beschreibung |
|---|---|
| `exit_on_stagnation(bars)` | Force-Exit wenn N Kerzen in Folge Close gegen Trade-Richtung |
| `exit_on_adverse_delta(bars)` | Force-Exit wenn N Kerzen Order-Flow gegen Trade-Richtung |
| `risk_per_trade_cap(usd)` | Absoluter Dollar-Cap auf das Risiko pro Trade |
| `daily_loss_limit(fraction)` | Stoppt neue Entries wenn Tagesverlust > fraction |
| `weekly_drawdown_limit(fraction)` | Stoppt Entries wenn wöchentlicher Drawdown > fraction |

```
Break-Even (break_even_at(1.0)):
  Entry=100, SL=90 (Risiko=10) → BE-Trigger bei High ≥ 110
  → SL springt auf 100. Danach Low ≤ 100 → Exit ~0 PnL

Trailing Stop (trailing_stop(1.0)):
  Best-Price=120 → SL = 120 - 10*1.0 = 110 (wandert mit)
  Best-Price=130 → SL = 120. SL rückwärts? Niemals.
  Low ≤ SL → exit_reason=3

Partial TP (take_profit_partial(1.0, 0.5)):
  TP1-Preis = Entry + Risiko*1.0 = 110
  High ≥ 110 → 50% der Position schließen (exit_reason=4)
  SL automatisch auf Entry gesetzt
  Restposition läuft auf TP2 (rrr×Risiko) weiter
```

> **Kombinationsregel:** `break_even_at` + `trailing_stop` gleichzeitig ist redundant — Trailing macht dasselbe und mehr. `take_profit_partial` + `trailing_stop` kann sinnvoll kombiniert werden (TP1 sichert Teilgewinn, Trailing schützt den Rest).

---

## 2. Trade-Log (`strategy.trade_log`)

Nach jedem Backtest verfügbar als `pl.DataFrame` in `strategy.trade_log`.

| Spalte | Typ | Beschreibung |
|---|---|---|
| `entry_idx` | int | Kerzen-Index des Entries |
| `exit_idx` | int | Kerzen-Index des Exits |
| `direction` | int | `1` = Long, `-1` = Short |
| `entry_price` | float | Tatsächlicher Ausführungspreis (inkl. Slippage) |
| `exit_price` | float | Tatsächlicher Exit-Preis (inkl. Slippage) |
| `exit_reason` | int | Grund des Exits — siehe Tabelle unten |
| `pnl` | float | Netto-PnL nach Entry- und Exit-Fee |
| `mae_r` | float | Maximum Adverse Excursion in R (schlechtester unrealisierter Verlust) |
| `mfe_r` | float | Maximum Favorable Excursion in R (bester unrealisierter Gewinn) |
| `sl_price` | float | Stop-Loss-Preis zum Zeitpunkt des Entries |
| `tp_price` | float | Take-Profit-Preis zum Zeitpunkt des Entries |
| `cost_notional` | float | Absolute Kosten (Entry-Fee + Exit-Fee + Slippage) in USD |

### Exit-Reason Codes

| Code | Bedeutung | PnL-Erwartung |
|---|---|---|
| `1` | **TP** — Take-Profit erreicht (voller TP oder TP2 nach Partial) | Positiv |
| `-1` | **SL** — Stop-Loss getroffen, kein Break-Even | Negativ (= 1R Verlust + Fees) |
| `0` | **Timeout** — Trade nach `max_trade_candles` force-closed | Variabel |
| `2` | **Break-Even** — SL auf Entry verschoben, dann getroffen | ~0 (nur Fees) |
| `3` | **Trailing Stop** — Trailing-SL getroffen (nach `trailing_stop` aktiv) | Positiv (gesicherter Gewinn) |
| `4` | **Partial TP1** — Teilposition bei N×R geschlossen (Restposition läuft weiter) | Positiv (Teilgewinn) |
| `5` | **Stagnation Exit** — N Kerzen Close gegen Trade-Richtung (`exit_on_stagnation`) | Variabel (oft kleiner Verlust) |
| `6` | **Delta Adverse Exit** — N Kerzen Order-Flow gegen Trade (`exit_on_adverse_delta`) | Variabel |
| `7` | **Velocity Stall Exit** — Momentum unter ATR-Schwelle für N Kerzen (`velocity_exit`) | Variabel (oft kleiner Gewinn/~0) |
| `8` | **TP2 Hit** — Erweitertes Take-Profit-Ziel nach `tp_extend_trigger` erreicht (`dynamic_tp`) | Positiv (größer als TP1) |
| `9` | **Session End Exit** — Force-Close auf letzter Kerze der Session (`close_at_session_end`) | Variabel |
| `10` | **Force Exit** — `exit_when()`-Bedingung ist True (Flash-Close) | Variabel |

### Typische Auswertung

```python
log = strategy.trade_log

# Win-Rate
wins = (log["exit_reason"] == 1).sum()
total = len(log)
win_rate = wins / total

# Wie viele Trades wurden durch BE "gerettet" (nicht als Verlust, aber auch kein Gewinn)?
be_exits = (log["exit_reason"] == 2).sum()

# Durchschnittlicher Verlust bei echten SL-Exits (exit_reason == -1)
real_sl = log.filter(pl.col("exit_reason") == -1)["pnl"].mean()

# Timeout-Quote — hohe Quote = Strategie hat kein klares Exit-Signal
timeout_rate = (log["exit_reason"] == 0).sum() / total

# Trailing-Stop-Exits — gesicherter Teilgewinn nach gutem Move
trailing_exits = (log["exit_reason"] == 3).sum()

# Partial-TP1-Exits — Teilgewinne (code 4 = erste Hälfte, dann weiterläuft)
tp1_exits = (log["exit_reason"] == 4).sum()

# Stagnation + Delta Adverse Exits (frühzeitige Exits bei schlechtem Trade-Verhalten)
early_exits = log.filter(pl.col("exit_reason").is_in([5, 6]))
```

---

## 3. Sequenz-Modellierung

`Sequence` erzwingt dass Bedingungen in der richtigen Reihenfolge auftreten.

```python
from src.signals.sequence import Sequence

# Kontext (HTF-Richtung, Session) wird AUSSEN per & kombiniert — nicht in Sequence.
# Ereignisse (Sweep, FVG, BOS, Kerzenformation) gehören in .then()-Schritte.

signal = kontext & (
    Sequence()
    .then(ereignis_1, within=50)   # Schritt 1 — innerhalb 50 Kerzen
    .then(ereignis_2, within=20)   # Schritt 2 — innerhalb 20 Kerzen nach Schritt 1
    .then(ereignis_3, within=5)    # Schritt 3 — innerhalb 5 Kerzen nach Schritt 2
    .build()
)
```

**`within=N`** ist das Zeitfenster zwischen dem vorherigen und diesem Schritt — nicht die Gesamtzeit.

### Erweiterte Optionen

```python
Sequence()
.then(ereignis_1, within=30, at_least=2)  # frühestens 2, spätestens 30 Bars
.or_(alternative_zu_1)                    # ODER-Alternative für den letzten Schritt
.then(ereignis_2, within=10)
.within_total(35)                         # Gesamtsequenz max 35 Bars
.build()
```

`Sequence.build()` gibt eine `Condition` zurück (nicht `pl.Expr`) — direkt in `enter_long_when()` verwendbar.

---

## 3b. LevelExpr

`LevelExpr` ist ein `pl.Expr` mit eingebetteten `FeatureDep`s — definiert in `src/signals/builder.py`. Wird von `Session.high` und `Session.low` zurückgegeben.

**Zweck:** Session-Extrema können direkt in `entry_rules()` verwendet werden, ohne `sessions()` zu deklarieren. Der Compute-Dep wird automatisch bei `Signal.build()` angewendet.

**Arithmetik — Deps bleiben erhalten:**

```python
ny = Session("ny")
lo = Session("lo")

ny.high + atr(14)           # → LevelExpr (NY-Dep erhalten)
(ny.high + lo.low) / 2     # → LevelExpr (beide Deps)
ny.high.shift(1)            # → LevelExpr
```

**Verwendung:**

```python
asset.breaks_above(ny.high)              # Condition — NY-Dep auto-registriert
asset.wick_above(ny.high)                # Condition — NY-Dep auto-registriert
asset.is_above(ny.high)                  # Condition — NY-Dep auto-registriert
strat.stop_loss_at(long=ny.low, short=ny.high)  # Deps auto-registriert
strat.take_profit_at(long=ny.high)       # Dep auto-registriert
```

`LevelExpr` unterstützt Vergleiche (`>`, `<`, `>=`, `<=`, `==`) die direkt `pl.Expr` zurückgeben (für rohe Polars-Ausdrücke außerhalb von Conditions). Asset-Methoden (`breaks_above`, `breaks_below`, `is_above`, `is_below`, `wick_above`, `wick_below`) und alle `stop_loss_at`/`take_profit_at`/`entry_at`-Parameter akzeptieren sowohl `pl.Expr` als auch `LevelExpr`.

---

## 4. Multi-Timeframe

```python
# In entry_rules() — kein prepare_features() nötig
from src.signals.asset import Asset

asset = Asset()
tf    = "1h"
ctx   = asset.htf(tf).is_bullish()        # Condition: letzter 1h-Candle bullisch
sweep = asset.wick_above(asset.htf(tf).high)  # Wick über HTF-High

# MTFProcessor.resample() wird automatisch als FeatureDep registriert.
# Expliziter Aufruf in prepare_features() ist weiterhin möglich (idempotent):
from src.indicators.mtf import MTFProcessor
lf = MTFProcessor.resample(lf, "1h")                   # primäres Asset
lf = MTFProcessor.resample_context(lf, "btcusdt", "5") # Kontext-Asset → btcusdt_htf_5_*
```

**Kausale Garantie**: Bei jeder 1min-Kerze `t` ist ausschließlich der letzte **abgeschlossene** HTF-Candle sichtbar. Der aktuell formende Candle ist nie zugänglich.

### Erzeugte Spalten

| Spalte | Beschreibung |
|---|---|
| `htf_{tf}_open` | Open des letzten abgeschlossenen HTF-Candles |
| `htf_{tf}_high` | High des letzten abgeschlossenen HTF-Candles |
| `htf_{tf}_low` | Low des letzten abgeschlossenen HTF-Candles |
| `htf_{tf}_close` | Close des letzten abgeschlossenen HTF-Candles |
| `htf_{tf}_bull` | `True` wenn Close > Open (bullisch) |

Für Kontext-Assets lautet das Prefix `{context_prefix}_htf_{tf}_*`.

### HTF Break — Bärischer Setup-Indikator

`src/indicators/htf_break.py` berechnet zwei zusätzliche Spalten für die Erkennung des bärischen Breaks des letzten bullischen HTF-Candle-Lows:

| Spalte | Beschreibung |
|---|---|
| `ref_low_{tf}m` | Low der zuletzt abgeschlossenen bullischen HTF-Candle. Wird nach dem bearish Break nicht aktualisiert — bleibt das gebrochene Level (= Widerstand). |
| `setup_{tf}m` | `True` auf dem ersten Basis-Bar nach Abschluss einer HTF-Candle die: (a) bärisch ist, (b) kein neues HTF-Hoch macht, (c) `ref_low_{tf}m` bricht. |

```python
# Direkte Verwendung (z.B. in prepare_features()):
from src.indicators.mtf import MTFProcessor
from src.indicators.htf_break import htf_bearish_break

lf = MTFProcessor.resample(lf, "30")
lf = htf_bearish_break(lf, "30", ny_open_filter=True)

# In entry_rules() via AssetHTF — kein prepare_features() nötig (Auto-Dep):
asset.htf("30").bearish_break_setup(ny_open_filter=True)  # → Condition
asset.htf("30").reference_low                              # → pl.Expr
```

`ny_open_filter=True`: Setup ist nur aktiv wenn die Opening-Candle der NY-Session (14:30–15:00 UTC) bullisch war, und der Zeitpunkt nach 15:00 und vor 21:00 UTC liegt.

### HTF-Conditions via `.on_timeframe()`

Boolesche HTF-Conditions können alternativ via `.on_timeframe()` auf `Condition` resampled werden:

```python
# Kein prepare_features nötig:
htf_bull = asset.is_bullish().on_timeframe("4h")
htf_bear = asset.is_bearish().on_timeframe("4h")
```

Semantisch: `any(condition)` über die abgeschlossene tf-Periode — EVENT-Aggregation. Für Kerzenpolarität und RSI `asset.htf(tf).is_bullish()` / `rsi_above()` bevorzugen.

---

## 5. Validation-Dashboard — Interpretation

Der Validation-Tab zeigt eine dreistufige Einschätzung für jede Strategie.
Alle Werte entstehen **nur wenn WFO in `config.yaml` aktiviert ist** — ohne WFO-Run stehen alle Gates auf `N/A`.

### Verdict Banner

```
[BEREIT]           Alle drei Gates bestanden — statistisch vertretbarer Edge
[ANPASSUNG NÖTIG]  Mindestens ein Gate mit Warnung — Edge vorhanden aber fragil
[NICHT BEREIT]     Mindestens ein Gate kritisch gescheitert — kein belastbarer Edge
```

Das Gesamtverdikt ist immer das **schlechteste Gate**. Ein einziges KRITISCH zieht den Verdict runter, egal wie gut die anderen zwei sind.

---

### Gate 1 — Statistischer Edge

Beantwortet: *Ist die beobachtete Performance von Zufall unterscheidbar?*

| Check | Schwelle | Was es bedeutet |
|---|---|---|
| `p < 0.05` | p-Wert des t-Tests auf Mean-Return | Weniger als 5% Wahrscheinlichkeit, dass der mittlere Trade-Return durch Zufall entstand. p = 0.3 = kein nachweisbarer Edge. |
| `CI > 0` | Untere Grenze des 95%-Sharpe-Intervalls | Selbst im schlechten Szenario ist Sharpe noch positiv. CI [−0.1, +1.5] bedeutet: dieser Sharpe könnte Null sein. |
| `\|t\| > 2` | t-Statistik des Mean-Return-Tests | Daumenregel für statistische Signifikanz (entspricht p ≈ 0.05). Redundant zu p, aber direkt ablesbar. |

**Formel dahinter:**
```
t = mean_return × √T / std_return
p = erfc(|t| / √2)

SE(Sharpe) = √((1 + Sharpe_daily² / 2) / T) × √252
CI = Sharpe ± 1.96 × SE
```
`T` = Anzahl Handelstage. Je mehr Daten, desto enger das Intervall und kleiner der p-Wert.

**Grauzone:** `p = 0.06–0.15` ist nicht eindeutig. Mehr Daten sammeln, bevor Schlüsse gezogen werden.

---

### Gate 2 — Robustheit

Beantwortet: *Ist der gefundene Edge stabil oder Ergebnis von Überanpassung?*

| Check | Schwelle | Was es bedeutet |
|---|---|---|
| `DSR > 0.5` | Deflated Sharpe Ratio | Korrigiert den IS-Sharpe für Multiple-Testing durch Optuna. DSR = 0.7 → 70% Wahrscheinlichkeit, dass der beste Trial echter Edge ist. DSR = 0.2 → Overfitting-Verdacht. |
| `PBO < 0.3` | Probability of Backtest Overfitting | Über Combinatorial CV berechnet: mit welcher Wahrscheinlichkeit gewinnt der IS-Gewinner auch OOS? PBO = 0.6 → der beste IS-Paramtersatz verliert OOS in 60% der Fälle. |
| `Deg < 1.5` | IS/OOS-Degradation | Verhältnis IS-Sharpe zu OOS-Sharpe über alle WFO-Splits. 1.0 = keine Degradation. 3.0 = IS-Sharpe dreimal so hoch wie OOS — starkes Overfitting-Signal. |

**DSR-Formel (Bailey & López de Prado 2014):**
```
E[SR_max] = (1−γ) × Φ⁻¹(1 − 1/N) + γ × Φ⁻¹(1 − 1/(N·e))
DSR = Φ((SR_IS − E[SR_max]) / SE(SR))
```
`N` = Anzahl Optuna-Trials, `γ ≈ 0.577` (Euler-Mascheroni). Je mehr Trials, desto höher `E[SR_max]` — der Zufalls-Benchmark steigt mit der Suchbreite.

**Grauzone:** `DSR 0.3–0.5` ist unklar. Nicht automatisch Overfitting, aber kein Vertrauen. `Deg 1.5–2.0` ist Warnung, nicht Ausschluss.

---

### Gate 3 — Praxistauglichkeit

Beantwortet: *Kann diese Strategie live eingesetzt werden?*

| Check | Schwelle | Was es bedeutet |
|---|---|---|
| `MTRL < 12M` | Minimum Track Record Length | Wie viele Monate Live-Trading sind nötig bis der Edge mit 95% Konfidenz bestätigt ist. MTRL = 36 Monate = Strategie braucht 3 Jahre Livetest — unrealistisch. |
| `Ruin < 1%` | Monte Carlo Ruinwahrscheinlichkeit | Anteil der MC-Simulationen die zu Ruin (Kapital < 0) führen. > 5% = strukturelles Verlustrisiko, Positionsgröße reduzieren. |
| `OOS > 0` | Ø OOS-Sharpe über alle WFO-Splits | Einfachster Check: verdient die Strategie OOS überhaupt Geld? Negatives OOS-Sharpe = Edge existiert nur IS. |

**MTRL-Formel (Bailey & López de Prado 2014):**
```
MTRL = z² × (1 − γ₃·SR_d + (γ₄+1)/4·SR_d²) / SR_d²
```
`γ₃` = Schiefe, `γ₄` = Excess-Kurtosis der täglichen Returns, `SR_d` = täglicher Sharpe.
Hohe positive Schiefe (wenige große Gewinner) verkürzt MTRL. Hohe Kurtosis (fat tails) verlängert sie.

**Grauzone:** `MTRL 12–24 Monate` ist vertretbar wenn die anderen Gates klar bestehen. Über 24 Monate ist eine Live-Bestätigung im sinnvollen Zeitrahmen schwierig.

---

### Action Queue

Unter den Gates erscheint eine priorisierte Liste konkreter Hinweise:

| Schwere | Bedeutung | Typische Ursache |
|---|---|---|
| `KRITISCH` | Strategie ist in diesem Zustand nicht einsetzbar | DSR < 0.3, PBO ≥ 0.5, Ruin ≥ 5%, p ≥ 0.05 |
| `WARNUNG` | Edge vorhanden aber ein Aspekt ist fragil | CI überspannt Null, Deg > 2×, MTRL > 24M |
| `OK` | Check bestanden — kein Handlungsbedarf | — |

Jeder Eintrag zeigt die zugrundeliegenden Zahlen und einen konkreten Verbesserungshinweis.

---

### Typische Muster

**Bild A — Echter Edge:**
```
Gate 1: BESTANDEN  p = 0.02 · CI [+0.4, +1.6] · |t| = 2.8
Gate 2: BESTANDEN  DSR = 0.71 · PBO = 0.18 · Deg 1.2×
Gate 3: BESTANDEN  MTRL 9 Mon. · Ruin 0.2% · OOS +0.82
→ Verdict: BEREIT
```

**Bild B — Overfitting:**
```
Gate 1: BESTANDEN  p = 0.03 (IS-Daten, viele Trades)
Gate 2: KRITISCH   DSR = 0.21 · PBO = 0.63 · Deg 3.4×
Gate 3: WARNUNG    OOS −0.12 (IS-Winner verliert OOS)
→ Verdict: NICHT BEREIT
→ Aktion: Parameteranzahl reduzieren, n_trials auf 20 setzen
```

**Bild C — Zu wenig Daten:**
```
Gate 1: WARNUNG    p = 0.09 · CI [−0.1, +1.5] · |t| = 1.7
Gate 2: N/A        (kein WFO aktiv oder zu wenig Splits)
Gate 3: WARNUNG    MTRL 28 Mon.
→ Verdict: ANPASSUNG NÖTIG
→ Aktion: Mehr historische Daten laden, oder Entry-Filter schärfen für mehr Trades
```

---

## 6. Was gehört wohin

| | **Im Strategy-Code** | **In config.yaml** |
|---|---|---|
| Welcher Timeframe | `tf = "1h"` in `entry_rules()` | Nie |
| Break-Even / Trailing / Partial TP | `risk=RiskProfile(...)` in `long()`/`short()` | Nie direkt |
| RRR | `self.rrr` via PARAMS | Optional als Default |
| ATR-Multiplikator | `self.atr_multiplier` via PARAMS | Optional als Default |
| Sweep-Fenster | `self.sweep_window` via PARAMS | Optional als Default |
| Globale Fees/Slippage | — | In `backtest:` Sektion |
| Aktive Strategien | — | `active_strategies:` Sektion |
| Validierung / WFO | — | `validation:` Sektion |

---

## 7. Error-Typen (`src/core/errors.py`)

Alle Pipeline-Fehler erben von `Exception` und tragen klare Entwickler-Meldungen.

| Klasse | Wann geworfen |
|---|---|
| `PipelineConfigError` | `config.yaml` fehlt, ist ungültig oder enthält inkonsistente Werte — wird beim Import von `src/config/config.py` geworfen, bevor die Pipeline startet |
| `StrategyLoadError` | Eine Strategie-Datei konnte nicht importiert oder initialisiert werden (`SyntaxError`, `ImportError`, `AttributeError`) — Strategie wird übersprungen, Pipeline läuft weiter |
| `AssetLoadError` | Asset-Daten konnten nicht geladen werden (Parquet fehlt, Schema-Fehler) |
| `ValidationError` | Fehler während WFO, Monte Carlo oder Sensitivitätsanalyse — auch von `run_simulation()` bei ungültigen JIT-Inputs geworfen |

---

## 8. Erweiterte Config-Keys

### `validation.cpcv`

Combinatorial Purged Cross-Validation (Lopez de Prado, AFML Kap. 12). Liefert eine Verteilung von OOS-Sharpes statt eines einzelnen Punktschätzers. C(n_groups, k_test) Backtest-Kombinationen — jede Kerze erscheint in OOS genau C(n_groups−1, k_test−1) mal.

| Key | Typ | Default | Beschreibung |
|---|---|---|---|
| `validation.cpcv.enabled` | bool | `false` | Opt-in — C(6,2)=15 Runs pro Strategie, teuer |
| `validation.cpcv.n_groups` | int | `6` | N — Daten werden in N gleich große Gruppen geteilt |
| `validation.cpcv.k_test` | int | `2` | k — OOS-Gruppen pro Kombination (k < N) |
| `validation.cpcv.purge_gap` | int | `10` | Candles die an IS/OOS-Grenzen aus dem IS entfernt werden (verhindert Look-Ahead-Bias) |
| `validation.cpcv.max_workers` | int\|null | `null` | Parallele Worker — null = cpu_count // 2 |

**Rückgabe** (pro Strategie im Ergebnis-Dict):

| Feld | Beschreibung |
|---|---|
| `oos_sharpes` | `np.ndarray` aller OOS-Sharpes über alle Kombinationen |
| `p_positive_sharpe` | Anteil der Kombinationen mit positivem OOS-Sharpe |
| `mean_oos_sharpe` | Mittelwert über alle validen OOS-Sharpes |
| `pct5_sharpe` / `pct95_sharpe` | 5%- / 95%-Perzentil des OOS-Sharpe-Bands |
| `combined_oos_tlog` | Kombiniertes OOS-Trade-Log aller Kombinationen (`pl.DataFrame \| None`) |
| `n_valid` / `n_errors` | Anzahl gültiger Kombinationen / fehlgeschlagene |

Dashboard: Violin-Chart im VALIDATION-Tab.

---

### `portfolio_validation`

Wertet das kombinierte Portfolio nach Backtestende aus. Läuft nach allen Strategie-Runs. Bevorzugt WFO-OOS-Trade-Logs (>= 5 Trades) — Fallback auf volle Trade-Logs.

| Key | Typ | Default | Beschreibung |
|---|---|---|---|
| `portfolio_validation.enabled` | bool | `true` | Portfolio-Level-Evaluation aktivieren |
| `portfolio_validation.mc_simulations` | int | `1000` | MC-Simulationen auf täglicher Portfolio-PnL |

**Berechnete Metriken:**

| Metrik | Beschreibung |
|---|---|
| `portfolio_sharpe` | Annualisierter Sharpe des kombinierten Portfolios (√252) |
| `portfolio_sortino` | Annualisierter Sortino (Downside-Std) |
| `portfolio_max_dd` | Maximum Drawdown des Portfolio-Equity-Kurve |
| `portfolio_calmar` | Annualisierte Rendite / MaxDD |
| `correlation_matrix` | Paarweise Korrelation der täglichen PnL-Serien: `{(strat_a, strat_b): ρ}` |
| `diversification_ratio` | DR = Σ(w_i × vol_i) / portfolio_vol — DR > 1 = echter Diversifikationsnutzen |
| `individual_sharpes` | Sharpe pro Strategie auf Basis täglicher PnL |
| `weights` | Capital-Weights: capital_slices[name] / total_capital |

Dashboard: Erweiterter PORTFOLIO-Tab mit KPI-Zeile, Korrelations-Heatmap und MC-Bändern.

---

### `allocation.use_wfo_allocation`

| Key | Typ | Default | Beschreibung |
|---|---|---|---|
| `allocation.use_wfo_allocation` | bool | `false` | Überträgt OOS-Sharpe/Vol aus dem letzten WFO-Lauf als Gewichte in den Allokator des nächsten Runs. Default false — Equal-Weight bis OOS-Strategien bestätigt sind. |

Wenn aktiv: WFO-OOS-Sharpe ersetzt die Rolling-Schätzung in `allocation.mode`. Terminal-Output via `ResultFormatter.print_allocation_report()`: Sharpe / Vol / Gewicht / Kapital pro Strategie nach dem Backtest.

---

### `portfolio.correlation_blocking_enabled`

| Key | Typ | Default | Beschreibung |
|---|---|---|---|
| `portfolio.correlation_blocking_enabled` | bool | `false` | Aktiviert Live-Korrelations-Gate zwischen Strategien via `_corr_block_gate` auf BaseStrategy. Korrelierte schwächere Strategie bekommt keine Entry-Signale mehr. Erst aktivieren wenn OOS-Strategien bestätigt sind — ändert Backtest-Verhalten. |

---

### `gates.deployment_transition`

paper↔deployed Auto-Flip einer Strategie anhand rollierender Live-Paper-Performance der letzten `window_days` Kalendertage (`src/live/decay.py::rolling_window_stats()`, Cutoff auf `exit_t`). Ausgewertet von `recommend_promotion()` (`src/view/gates.py`) für Strategien mit Status `paper` oder `deployed`; die Live-Trades je Strategie liefert der I/O-Wrapper `collect_live_rolling()`. `"deployed"` bleibt dabei ein reines Status-Label — es wird keine echte Order-Ausführung ausgelöst.

| Key | Typ | Default | Beschreibung |
|---|---|---|---|
| `gates.deployment_transition.window_days` | int | `14` | Rolling-Fenster in Kalendertagen für PnL/Win-Rate/Sharpe der Live-Paper-Trades |
| `gates.deployment_transition.min_trades` | int | `5` | Mindestanzahl Live-Trades im Fenster — darunter keine Promotion-/Demotion-Empfehlung |
| `gates.deployment_transition.min_pnl` | float | `0.0` | Fenster-PnL > Schwelle für Promotion, ≤ Schwelle → Demotion |
| `gates.deployment_transition.min_win_rate` | float | `50.0` | Fenster-Win-Rate % ≥ Schwelle für Promotion, < Schwelle → Demotion |
| `gates.deployment_transition.min_sharpe` | float | `0.0` | Fenster-Sharpe > Schwelle für Promotion, ≤ Schwelle → Demotion |
| `gates.deployment_transition.auto_apply` | bool | `true` | `true` = Empfehlung wird sofort über `result_store.set_strategy_status()` geschrieben (gleicher Pfad wie das manuelle STATUS-Dropdown); `false` = nur Anzeige, kein Auto-Write |

Promotion `paper → deployed` nur wenn ALLE drei Kriterien (PnL, Win-Rate, Sharpe) im Rolling-Fenster passen; Demotion `deployed → paper` sobald IRGENDEIN Kriterium reißt. Anders als `candidate → validated → paper` (reine Empfehlung, Backtest-Metriken aus `gates.strategy`) wird `paper ↔ deployed` bei `auto_apply: true` automatisch angewendet — sichtbar in der Wallet-Strategietabelle als „⚡ AUTO → …“ in der EMPFEHLUNG-Spalte statt „→ …“.

---

### `external_data`

Steuert das Laden und Synchronisieren externer Marktdaten (Funding Rate, Hashrate, Difficulty).

| Key | Typ | Default | Beschreibung |
|---|---|---|---|
| `external_data.enabled` | bool | `false` | Externe Daten aktivieren — Spalten werden in L1 gejoint |
| `external_data.sync_on_start` | bool | `true` | Bei jedem Start `ExternalDataManager.sync_all()` aufrufen |
| `external_data.funding_rate` | bool | `true` | Binance Funding Rates laden (`funding_rate.parquet`) |
| `external_data.hashrate` | bool | `true` | Blockchain.com Hashrate laden (`hashrate.parquet`) |
| `external_data.difficulty` | bool | `true` | Blockchain.com Mining-Difficulty laden (`difficulty.parquet`) |

Wenn `enabled: false`, werden keine externen Spalten in L1 gejoint — Methoden wie `asset.funding_rate_extreme_high()` werfen dann einen Fehler beim Zugriff auf die fehlende Spalte.

---

## 9. Logging & Observability (`src/core/log.py`)

### Setup

```python
from src.core.log import setup_logging, get_logger

setup_logging()          # einmalig beim Start — idempotent, Mehrfachaufruf sicher
setup_logging(debug=True)  # aktiviert DEBUG-Level auf Root-Logger

log = get_logger("pipeline.runner")   # beliebiger Name
log = get_logger("strategy.my_strat") # strategy.*-Prefix → landet auch in strategy.log
```

### Log-Dateien

Alle Dateien liegen in `logs/` (wird automatisch angelegt). Rotation: 2 MB × 5 Backups = max 10 MB pro Datei, 30 MB gesamt.

| Datei | Level | Inhalt |
|---|---|---|
| `logs/pipeline.log` | INFO+ | Normaler Betrieb: Asset-Loads, Strategy-Starts, WFO-Splits, Cache-Events |
| `logs/errors.log` | WARNING+ | Nur Probleme: übersprungene Strategien, Validation-Fehler, JIT-Crashes |
| `logs/strategy.log` | DEBUG+ | Ausschließlich Logger mit Prefix `strategy.*` — detailliertes Strategie-Debugging |

### Konsole

WARNING+ erscheint auf stderr mit dem Format `[WARNING] name — message`. INFO-Meldungen erscheinen nicht auf der Konsole — nur in `pipeline.log`.

### Log-Level-Bedeutung

| Level | Wann verwenden |
|---|---|
| `DEBUG` | Interne Zwischenwerte, Cache-Hits, Schritt-für-Schritt-Trace |
| `INFO` | Normaler Betrieb: "Asset X geladen", "Split 3/5 gestartet" |
| `WARNING` | Etwas Unerwartetes ist passiert, Pipeline läuft aber weiter (übersprungene Strategie, leere OOS-Ergebnisse) |
| `ERROR` | Ausnahme gefangen, Operation abgebrochen — immer mit `exc_info=True` wenn Stacktrace relevant |

### Welches Modul loggt wo

Alle Pipeline-Module verwenden `get_logger("pipeline.<name>")`. Strategie-Instanzen verwenden `get_logger("strategy.<name>")`.

| Logger-Name | Modul |
|---|---|
| `pipeline.runner` | Strategy-Laden, Asset-Runs |
| `pipeline.loader` | L0/L1/L2-Daten-Laden |
| `pipeline.simulator` | JIT-Wrapper (`run_simulation`) |
| `pipeline.wfo` | WFO-Splits, Task-Fehler |
| `pipeline.optimizer` | Optuna-Runs |
| `pipeline.montecarlo` | MC-Simulationen |
| `pipeline.sensitivity` | Sensitivitäts-Scans |
| `pipeline.cache` | Cache-Miss/-Hit/LRU-Eviction (DEBUG) |
| `strategy.<name>` | Jede Strategie-Instanz |
