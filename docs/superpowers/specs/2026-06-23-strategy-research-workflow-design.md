# Strategy Research Workflow — Design Spec
**Datum:** 2026-06-23

---

## Context

Der aktuelle Workflow ist: Idee → Signal erraten → Strategie coden → Backtest → "funktioniert nicht".
Das Problem: der Backtest vermischt zwei orthogonale Fragen — hat das Signal Edge, und ist die Execution gut?
Eine schwache Idee kann durch SL/TP-Tuning gut aussehen (Overfitting). Eine gute Idee scheitert an falscher Execution und wird verworfen.

Ziel: ein Research-Workflow, der statistische Signal-Validierung **vor** der Strategie erzwingt, und Entdeckung systematisiert statt auf Intuition zu bauen.

---

## Die wichtigste Grenze: Validation vs. Strategy

```
BarStudy fragt: "Sagt diese Condition die Richtung des Markts vorher?"
Strategy fragt: "Kann ich mit dieser Vorhersage Geld verdienen, gegeben Execution-Constraints?"
```

Das sind zwei verschiedene Fragen mit verschiedenen Werkzeugen und verschiedenen Fehlermodi.

### Was BarStudy NICHT braucht (und deshalb schneller/sicherer ist):

| Strategy braucht           | BarStudy braucht das NICHT |
|----------------------------|---------------------------|
| SL-Level                   | ❌                         |
| TP-Ratio                   | ❌                         |
| Risk Profile               | ❌                         |
| Entry Price (market/limit) | ❌                         |
| Session-Filter             | ❌ (testet es stattdessen) |
| Position Sizing            | ❌                         |

### Warum das wichtig ist

Wenn ein Backtest schlecht ist, gibt es 4 mögliche Ursachen:
1. Signal hat kein Edge
2. SL zu eng
3. Falsches Timing / Session
4. Schlechtes TP-Ratio

BarStudy isoliert Ursache 1. Ohne diese Isolation optimierst du blind alle 4 gleichzeitig.

### Was BarStudy NICHT sagt
- Ob die Strategie nach Kosten/Slippage profitabel ist
- Ob SL-Placement korrekt ist
- Walk-Forward Stabilität
- Anzahl Trades pro Tag

**Mentales Modell:** BarStudy ist eine **notwendige aber nicht hinreichende Bedingung** für eine gute Strategie.
Kein BarStudy-Edge → Strategie sinnlos. BarStudy-Edge → Strategie möglich, aber nicht garantiert.

---

## Architektur: 3-Stufen-Workflow

```
┌──────────────────────────────────────────────────────────────┐
│  SCHRITT 1: IC-Sweep                                         │
│  Welche Features/Methoden korrelieren überhaupt mit Returns? │
│  → BarStudy.ic_decay() auf alle Spalten + Asset-Methoden     │
│  → Ranking nach Peak-IC                                      │
└────────────────────┬─────────────────────────────────────────┘
                     │ Kandidaten-Features (IC > 0.05)
                     ▼
┌──────────────────────────────────────────────────────────────┐
│  SCHRITT 2: SignalScanner                                    │
│  Welche Thresholds und Kombinationen haben statistischen Edge?│
│  → Parametrisierte Templates (fn + values-range)             │
│  → Kombiniert innerhalb Hypothesen-Scope (cross=[...])       │
│  → Benjamini-Hochberg FDR Korrektur                          │
│  → Filter: p_corrected < 0.05 & IC > threshold & n > 30     │
└────────────────────┬─────────────────────────────────────────┘
                     │ ScanResult[] (ranked by IC)
                     ▼
┌──────────────────────────────────────────────────────────────┐
│  SCHRITT 3: Signal Registry                                  │
│  signals/cvd_imbalance_london.yaml                           │
│  signals/vwap_break_ny.yaml                                  │
│  → Dokumentierter "Beweis" vor dem Strategie-Code            │
└────────────────────┬─────────────────────────────────────────┘
                     │ du wählst aus, bewertest
                     ▼
┌──────────────────────────────────────────────────────────────┐
│  BESTEHENDE PIPELINE (unverändert)                           │
│  Strategie coden mit bekanntem Edge                          │
│  QuickBacktest → volle Pipeline → WFO/MC                     │
└──────────────────────────────────────────────────────────────┘
```

---

## BarStudy-Erweiterung: Layer-agnostisch

BarStudy akzeptiert heute nur `pl.Expr`. Erweiterung: auch `Condition` und `Sequence`-Output.

```python
# Heute: nur raw Polars
bs.study(pl.col("buy_vol") > pl.col("sell_vol") * 1.5, label="CVD")

# Neu: Asset/Session/Sequence direkt
asset = Asset()
london = Session("lo")

bs.study(asset.breaks_above(london.high), label="London High Breakout")
bs.study(asset.mean_reverting(), label="Regime: Mean-Reversion")

seq = (
    Sequence()
    .then(asset.breaks_below(london.low))
    .then(asset.is_bullish(), within=3)
    .build()
)
bs.study(seq, label="Failed Breakdown Recovery")
```

Da `Condition` intern eine `pl.Expr` hält, ist die Erweiterung trivial:
`isinstance(condition, Condition) → condition._expr`.

Neue Methode: `StudyResult.to_signal_card(...)` → serialisierbares Dict für YAML-Export.

---

## SignalScanner API

```python
@dataclass
class SignalBlock:
    label: str
    expr: pl.Expr
    group: str       # "orderflow" | "sessions" | "price_structure" | "volatility"
    l4_hint: str = ""

@dataclass
class ScanResult:
    label: str
    blocks: list[str]
    raw_expr: str
    l4_hint: str
    study_result: StudyResult
    p_corrected: float
    passed: bool

class SignalScanner:
    def __init__(self, df: pl.DataFrame, horizons: list[int] = [1, 3, 5, 10, 20])

    def add_block(self, label: str, expr: pl.Expr, group: str, l4_hint: str = "") -> None
    def add_template(
        self,
        label: str,
        fn: Callable[[Any], pl.Expr],
        values: list,
        group: str,
        l4_hint_fn: Callable[[Any], str] | None = None,
    ) -> None
    def add_feature_set(self, name: str) -> None   # lädt vordefinierte Gruppe

    def scan(
        self,
        *,
        combine: int = 1,
        cross: list[str] | None = None,
        segment_by: str | None = None,
        alpha: float = 0.05,
        min_signals: int = 30,
        min_ic: float = 0.05,
    ) -> list[ScanResult]

    def to_registry(
        self,
        results: list[ScanResult],
        *,
        output_dir: str = "signals/",
        instrument: str = "",
        timeframe: str = "",
    ) -> list[Path]
```

### Vordefinierte Feature-Sets

| Name | Blöcke |
|---|---|
| `"orderflow"` | CVD-Ratio Thresholds (1.0–3.0), Net-Buy-Vol positiv, Imbalance-Ratio Buckets |
| `"sessions"` | London/NY/Asia active flags |
| `"price_structure"` | Above/Below VWAP, ATR-Breakout-Levels, SMA-Bias (50/200) |
| `"volatility"` | ATR-Percentile Buckets (low/mid/high), Vol-Regime flags |

### Nutzungsbeispiel

```python
scanner = SignalScanner(df, horizons=[1, 3, 5, 10])

# Option A: vordefinierte Sets für Hypothese "London Orderflow"
scanner.add_feature_set("sessions")
scanner.add_feature_set("orderflow")

# Option B: eigene Templates ergänzen
scanner.add_template(
    "CVD-Ratio",
    fn=lambda t: pl.col("buy_vol") > pl.col("sell_vol") * t,
    values=[1.0, 1.5, 2.0, 2.5, 3.0],
    group="orderflow",
    l4_hint_fn=lambda t: f"asset.cvd_imbalance(threshold={t})",
)

# Schritt 1: einzelne Blöcke
singles = scanner.scan(combine=1)

# Schritt 2: nur sessions × orderflow kreuzen (nicht sessions × sessions)
pairs = scanner.scan(combine=2, cross=["sessions", "orderflow"])

scanner.to_registry(
    [r for r in pairs if r.passed],
    instrument="BTCUSDT",
    timeframe="1m",
)
```

---

## Registry-Format (`signals/*.yaml`)

```yaml
label: CVD-Imbalance > 1.5x @ London Open
created: 2026-06-23
instrument: BTCUSDT
timeframe: 1m
p_value: 0.012
p_corrected: 0.038
ic_peak: 0.18
ic_horizon: 3
win_rate: 0.61
mean_ret: 0.00021
n_signals: 142
segments:
  lo:
    p_value: 0.008
    ic_peak: 0.22
    n: 89
raw_expr: "pl.col('buy_vol') > pl.col('sell_vol') * 1.5"
l4_hint: "asset.cvd_imbalance(threshold=1.5)"
status: validated
```

`status` ist eines von: `validated` | `rejected` | `in_strategy`

---

## SignalRegistry API

```python
@dataclass
class SignalCard:
    label: str
    instrument: str
    timeframe: str
    p_value: float
    p_corrected: float
    ic_peak: float
    ic_horizon: int
    win_rate: float
    mean_ret: float
    n_signals: int
    raw_expr: str
    l4_hint: str
    status: str
    segments: dict[str, dict]

class SignalRegistry:
    def __init__(self, registry_dir: str = "signals/")
    def load_all(self) -> list[SignalCard]
    def query(self, *, min_ic: float = 0.0, max_p: float = 0.05, segment: str | None = None) -> list[SignalCard]
    def summary(self) -> None  # Tabelle aller Karten
```

---

## Performance

| Operation | Zeit (typisch) |
|---|---|
| `BarStudy.study()` — 1 Signal, 10k Bars | ~5ms |
| IC-Sweep — 50 Features, 10k Bars | ~250ms |
| SignalScanner — 200 Kombinationen | ~1–3s |
| SignalScanner — 1.000 Kombinationen | ~5–15s |
| Vollständiger Backtest — 1 Strategie | ~200ms–2s |
| QuickBacktest Grid — 50 Kombinationen | ~10–100s |

BarStudy ist reine numpy-Vektorisierung — keine Trade-Simulation, kein Zustand, kein Numba-Warmup.
Ein IC-Sweep über alle Features dauert weniger als ein einziger Backtest.

### Skalierungsgrenzen

- `combine=2`, 100 Blöcke → ~4.950 Tests, ~25s — ok
- `combine=2`, 200 Blöcke → ~19.900 Tests, ~100s — Grenzbereich
- `combine=3` → kombinatorisch explosiv, nur mit engem `cross=` sinnvoll
- BH-Korrektur wird schwächer bei mehr Tests → `cross=` ist Pflicht bei `combine >= 2`

**Regel:** Erst `combine=1` (Sekunden). Dann nur Top-Features pro Gruppe in `combine=2` (< 30 Blöcke pro Gruppe). Nie `combine=3` ohne explizite Hypothese.

---

## Vorteile gegenüber "direkt Strategie coden"

1. **Falsifizierung in Sekunden** — schlechte Idee stirbt in 5ms, nicht nach 2h Code
2. **Trennung von Signal und Execution** — du weißt ob das Signal das Problem ist, bevor du SL/TP tuned
3. **Kein Execution-Overfitting** — BarStudy hat keine SL/TP-Freiheitsgrade
4. **Dokumentierter Beweis** — Registry-Karte als Audit-Trail vor jeder Strategie
5. **Entdeckung statt Raten** — IC-Sweep findet Kandidaten die du nicht erraten hättest
6. **Interaktions-Entdeckung** — "ATR-Breakout allein p=0.3, & London p=0.02" — nicht offensichtlich
7. **Threshold-Kalibrierung datengetrieben** — Scanner statt "ich probiere 1.5x mal"

---

## Neue Dateien

| Datei | Inhalt |
|---|---|
| `src/research/signal_scanner.py` | `SignalBlock`, `ScanResult`, `SignalScanner`, builtin feature sets |
| `src/research/signal_registry.py` | `SignalCard`, `SignalRegistry` |
| `signals/` | YAML-Karten (generiert vom Scanner oder manuell) |

## Geänderte Dateien

| Datei | Änderung |
|---|---|
| `src/research/bar_study.py` | `study()` akzeptiert `Condition \| Sequence \| pl.Expr`; `StudyResult.to_signal_card()` |
| `src/research/__init__.py` | Exportiert neue Klassen |

---

## Verifikation

1. `pytest tests/test_bar_study.py` — bestehende Tests grün
2. `pytest tests/test_signal_scanner.py` — IC-Sweep, `scan()`, `to_registry()` testen
3. Notebook: `scanner.add_feature_set("orderflow")` → `scanner.scan(combine=1)` → mind. 1 YAML in `signals/`
4. BarStudy mit `Condition`-Input: `bs.study(Asset().breaks_above(Session("lo").high), ...)` — kein Fehler
