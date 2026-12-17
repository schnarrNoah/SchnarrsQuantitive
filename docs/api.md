# QuantProjects — Strategy API

---

## Architektur

Eine Strategie besteht aus fünf Hooks:

- **`PARAMS`** — optimierbare Parameter mit Bounds für Optuna
- **`configure_risk()`** — Account-Heat (daily_loss_limit, weekly_drawdown_limit, max_hold, exit_on_stagnation etc.)
- **`prepare_features()`** — optionaler Hook für Custom-Indikatoren (SwingDetector, Volume Profile)
- **`entry_rules(lf)`** — Entry-Bedingungen via Signal Builder; gibt den noch nicht gebauten `Signal` zurück
- **`exit_rules(strat)`** — SL, TP, Limit-Modus; nimmt den `Signal` entgegen, gibt `strat.build()` zurück

Standard-Features (FVG, HTF-Candles, HTF-Break, Session-Extrema) werden automatisch berechnet wenn die entsprechenden Asset- bzw. Session-Methoden in `entry_rules()` aufgerufen werden — via FeatureDep-System. `prepare_features()` ist nur noch nötig für SwingDetector (Multi-Pass-Lookahead-freier Algorithmus) und sehr custom Indikatoren.

Trade-spezifisches Risiko (Break-Even, Trailing Stop, Partial TP) wird direkt am Trade über `risk=RiskProfile(...)` in `long()` / `short()` gesetzt — nicht mehr in `configure_risk()`.

```python
from src.core.engine.base import BaseStrategy, Param
from src.signals.asset import Asset
from src.signals.session import Session
from src.signals.builder import Signal, RiskProfile

class MyStrategy(BaseStrategy):

    PARAMS = {
        "rrr":          Param(default=2.0, low=1.0, high=4.0, step=0.5),
        "break_even_r": Param(default=1.0, low=0.5, high=2.0),
    }

    def configure_risk(self):
        self.risk.daily_loss_limit(0.03)   # nur Account-Heat hier

    def entry_rules(self, lf):
        asia  = Session("as")
        asset = Asset()
        strat = Signal(lf)

        strat.long(when=asset.breaks_above(asia.high), sl=asia.low,
                   tp_rrr=self.rrr, risk=RiskProfile(break_even_at=self.break_even_r))
        strat.short(when=asset.breaks_below(asia.low), sl=asia.high,
                    tp_rrr=self.rrr, risk=RiskProfile(break_even_at=self.break_even_r))
        strat.one_signal_per_day()
        return strat

    def exit_rules(self, strat):
        return strat.build()
```

---

## Das `Param`-Objekt

```python
Param(default, low=None, high=None, step=None, choices=None)
```

- `low`/`high` gesetzt → Parameter erscheint im Optuna-Suchraum
- `low`/`high` fehlt → fester Wert, nur per `config.yaml` änderbar
- `choices=[...]` → kategorischer Parameter
- `.lookback_for()` / `.remember_for()` → markiert als Lookback für Warmup-Berechnung

```python
Param(14, low=7, high=28).lookback_for()   # fließt in Warmup ein (3 × max)
```

---

## WARMUP_BARS

Die ersten N Kerzen eines Backtests werden automatisch unterdrückt — Indikatoren haben in dieser Zeit noch keine vollständige History und würden fehlerhafte Signale erzeugen.

`WARMUP_BARS` als Klassenvariable ersetzt das manuelle `.lookback_for()` / `.remember_for()` auf `Param`:

```python
class MyStrategy(BaseStrategy):
    WARMUP_BARS = 200   # erste 200 Kerzen: kein Signal

    PARAMS = {
        "atr_period": Param(14, low=7, high=28),   # kein .lookback_for() nötig
        "rrr":        Param(2.0, low=1.5, high=4.0),
    }
```

**Faustregel:** größter Lookback-Parameter × 3.

| Indikator | Typischer Wert |
| :--- | :--- |
| ATR(14) | 50 |
| SMA(50) | 150 |
| SMA(200) | 600 |
| Hurst(100) | 300 |
| SwingDetector(bars=5) | 20 |

Wenn `WARMUP_BARS` nicht gesetzt ist, fällt das System auf den alten Mechanismus zurück: `3 × max` aller Parameter mit `.lookback_for()`. Beide Wege funktionieren — `WARMUP_BARS` ist einfacher.

---

## Regime-Parameter in `Asset`

`Asset` akzeptiert drei optionale Konstruktor-Parameter die von den Regime-Methoden verwendet werden:

```python
Asset(
    regime_period  = 14,    # RSI- und ATR-Periode für has_bullish/bearish_bias(), is_volatile()
    hurst_period   = 100,   # Fenstergröße für is_trending() und is_ranging()
    bias_threshold = 50.0,  # RSI-Schwelle für has_bullish/bearish_bias()
)
```

Diese Werte sollten als optimierbare `PARAMS` deklariert werden wenn sie variiert werden sollen:

```python
PARAMS = {
    'regime_period':  Param(14,  low=5,  high=30).lookback_for(),
    'hurst_period':   Param(100, low=50, high=200).lookback_for(),
    'bias_threshold': Param(50,  low=40, high=60, step=5),
}

def entry_rules(self, lf):
    asset = Asset(
        regime_period=self.regime_period,
        hurst_period=self.hurst_period,
        bias_threshold=self.bias_threshold,
    )
```

---

## Sessions verwenden

**Reiner Zeitfilter:** `session: "ny"` in `config.yaml` — kein Code nötig.

**Session-Extrema (High/Low):** `Session.high` und `Session.low` geben einen `LevelExpr` zurück, der seinen Compute-Dep automatisch registriert. `sessions()` ist **nicht** nötig — Session-Objekte können direkt in `entry_rules()` instanziiert werden:

```python
def entry_rules(self, lf):
    ny    = Session("ny")
    asset = Asset()
    strat = Signal(lf)

    strat.long(when=asset.breaks_above(ny.high), sl=ny.low, tp_rrr=self.rrr)
    return strat

def exit_rules(self, strat):
    return strat.build()
```

**`range_is_wide()`** registriert den Session-Dep ebenfalls automatisch — auch kein `sessions()` nötig.

**`sessions()` ist nur noch nötig** wenn Session-Objekte explizit vor dem ersten `Signal.build()` berechnet werden müssen — ein seltener Sonderfall.

**Registry:**

| Kürzel | Fenster | Zeitbasis |
| :--- | :--- | :--- |
| `"sy"` | 22:00 – 06:00 | UTC (kein DST) |
| `"as"` | 00:00 – 06:00 | UTC (kein DST) |
| `"lo"` | 08:00 – 16:30 | lokale Marktzeit (Europe/London, DST-korrekt) |
| `"ny"` | 09:30 – 16:00 | lokale Marktzeit (America/New_York, DST-korrekt) |

`lo` und `ny` verwenden timezone-aware Konvertierung — kein Drift zwischen Sommer- und Winterzeit.

```python
Session("ny").first(15)          # Opening Range: erste 15 Minuten
Session("ny").first(15).prev(1)  # gestrige Opening Range
```

**Volume Profile-Level** (erfordert `volume_profile_daily()` in `prepare_features()`):

```python
session.value_area_high   # obere Grenze der Value Area (70%-Volumenzone)
session.value_area_low    # untere Grenze der Value Area
session.poc               # Point of Control (Preis mit höchstem Volumen)
```

---

## Risk-Konfiguration

`configure_risk()` wird nach `__init__` aufgerufen — alle `self.*` Parameter sind verfügbar. Alle Methoden geben `self` zurück und können verkettet werden.

`configure_risk()` ist nur noch für Account-Level-Limits (daily_loss_limit, weekly_drawdown_limit, position sizing etc.). Trade-spezifisches Risiko (Break-Even, Trailing Stop, Partial TP) gehört jetzt bevorzugt als `risk=RiskProfile(...)` direkt in `long()`/`short()`.

### Trade-Risiko via RiskProfile

`RiskProfile` kapselt Break-Even, Trailing Stop und Partial TP direkt am Trade-Call:

```python
from src.signals.builder import RiskProfile

strat.long(
    when   = setup,
    sl     = asia.low,
    tp_rrr = 2.0,
    risk   = RiskProfile(break_even_at=1.0, trailing_stop=0.5),
)

# RiskProfile-Parameter:
# break_even_at = 1.0          → SL auf Entry sobald N×R im Profit
# trailing_stop = 0.5          → SL trails N×R hinter Best-Price
# partial_tp    = (1.0, 0.5)   → 50% schließen bei 1×R, Rest weiter
```

### Dynamische SL/TP-Anpassung (via RiskManager — intern)

Die folgenden Methoden existieren weiterhin im RiskManager und werden von `apply_risk_profiles()` intern aufgerufen. Direkte Verwendung in `configure_risk()` ist möglich, aber `RiskProfile` am Trade ist bevorzugt:

```python
self.risk.break_even_at(r, long=True, short=True)
# SL → Entry sobald der Trade N×R Profit erreicht

self.risk.trailing_stop(r, long=True, short=True)
# SL folgt dem Best-Price mit N×R Abstand

self.risk.take_profit_partial(r, size=0.5, long=True, short=True)
# Schließt `size`-Anteil bei N×R — Rest läuft weiter mit SL auf Entry
```

### Erzwungene Exits

```python
self.risk.max_hold(candles)
# Force-Close nach N Kerzen (Timeout)

self.risk.exit_on_stagnation(bars)
# Exit wenn N aufeinanderfolgende Kerzen gegen den Trade schließen

self.risk.exit_on_adverse_delta(bars)
# Exit wenn N aufeinanderfolgende Kerzen Order-Flow gegen den Trade zeigen

self.risk.close_at_session_end(session)
# Force-Close aller offenen Positionen auf der letzten Kerze der Session
# session: "as" | "lo" | "ny" | "sy"
```

### Skalping-Exits

```python
self.risk.velocity_exit(atr_fraction, bars)
# Exit wenn die Bewegung der letzten `bars` Kerzen < atr_fraction × ATR
# Nützlich um stagnierende Skalp-Trades früh zu schließen

self.risk.dynamic_tp(tp2_r=2.5, rsi_long_max=0.0, rsi_short_min=0.0, tp_extend_absorption_ratio=0.0)
# Zweite TP-Stufe (TP2) bei tp2_r×R, exit_reason=8. Trigger (0 = deaktiviert):
#   rsi_long_max / rsi_short_min       — RSI-Schwelle
#   tp_extend_absorption_ratio         — Vol-Ratio-Schwelle

self.risk.absorption_wait(ratio, max_bars)
# Wartet auf Volume-Absorption vor TP-Ausführung (max_bars Timeout)
```

### Position-Sizing

```python
self.risk.fixed_fraction(fraction)
# Überschreibt risk_percent mit festem Wert (z.B. 0.02 = 2%)

self.risk.risk_per_trade_cap(amount)
# Maximaler USD-Risikobetrag pro Trade — begrenzt die Positionsgröße

self.risk.kelly_fraction(f)
# Half-Kelly oder andere Fraktion (0–1) auf Basis der IS-WFO-Ergebnisse
```

### Account-Heat (Live-Trading)

```python
self.risk.daily_loss_limit(fraction)
# Stoppt neue Entries wenn der Tagesverlust > fraction des Tageseröffnungskapitals

self.risk.weekly_drawdown_limit(fraction)
# Stoppt Entries wenn der wöchentliche Drawdown > fraction
```

---

## Look-Ahead-Bias verhindern

**Regel:** Jede Feature-Spalte bei Kerze `i` darf nur Daten von Kerzen `≤ i` verwenden.

```python
# ERLAUBT
pl.col("c").shift(1)           # Vorherige Kerze
pl.col("c").rolling_mean(20)   # Gleitender Durchschnitt der letzten 20

# VERBOTEN
pl.col("c").shift(-1)                       # Nächste Kerze
df.group_by("date").agg(pl.col("c").max())  # Tages-Max kennt die Zukunft
```

---

## pl.Expr vs Condition vs LevelExpr — die drei Typen

Der Signal Builder kennt drei Typen:

- **`pl.Expr`** — ein Preis-Level oder numerischer Wert. Wird überall erwartet wo ein Preis steht: `sl=`, `tp=`, `at=` in `long()`/`short()`, als Argument von `breaks_above()` / `breaks_below()`.
- **`LevelExpr`** — ein `pl.Expr` mit eingebetteten `FeatureDep`s. Wird von `Session.high` / `Session.low` zurückgegeben. Verhält sich für Arithmetik und alle Signal-Builder-Methoden wie `pl.Expr` — Deps werden automatisch propagiert.
- **`Condition`** — ein boolescher Ja/Nein-Ausdruck. Wird ausschließlich in `long(when=...)` / `short(when=...)` verwendet, kombinierbar mit `&`, `|`, `~`.

```python
ny  = Session("ny")
lo  = Session("lo")

ny.high                          # LevelExpr  (trägt Session-Compute-Dep)
ny.high + atr(14)                # LevelExpr  (Dep bleibt erhalten)
(ny.high + lo.low) / 2          # LevelExpr  (Deps beider Sessions)

asset.breaks_above(ny.high)      # Condition  (Dep auto-registriert)
strat.stop_loss_at(short=lo.high)  # LevelExpr-Dep auto-registriert
```

**Asset-Methoden — `pl.Expr` (Preis-Level):**

| Ausdruck | Beschreibung |
| :--- | :--- |
| `asset.high`, `asset.low`, `asset.close`, `asset.open` | OHLC dieser Kerze |
| `asset.swing_high`, `asset.swing_low` | Letztes bestätigtes Swing-Level |
| `asset.bull_fvg_top`, `asset.bull_fvg_bottom`, `asset.bull_fvg_midpoint` | Kanten der aktiven Bull-FVG |
| `asset.bear_fvg_top`, `asset.bear_fvg_bottom`, `asset.bear_fvg_midpoint` | Kanten der aktiven Bear-FVG |
| `ref.price()`, `ref.field("l")`, `ref.field("idx")` | Felder der N-Candle-Referenz |
| `asset.htf("1h").high`, `asset.htf("1h").low` | HTF-OHLC des letzten abgeschlossenen Candles |
| `asset.interval_high(from_bar, to_bar)` | max High im Intervall [from_bar..to_bar] Bars zurück |
| `asset.interval_low(from_bar, to_bar)` | min Low im Intervall [from_bar..to_bar] Bars zurück |

**Asset-Methoden — `Condition` (boolesch):**

| Ausdruck | Beschreibung |
| :--- | :--- |
| `asset.is_bullish()`, `asset.is_bearish()` | Kerzenrichtung |
| `asset.is_above(level)`, `asset.is_below(level)` | Close > / < level (State, nicht Event) |
| `asset.breaks_above(level)`, `asset.breaks_below(level)` | Crossover-Event (Trigger) |
| `asset.wick_above(level)`, `asset.wick_below(level)` | High/Low berührt level |
| `asset.above_sma(period)`, `asset.below_sma(period)` | Close > / < SMA(period) |
| `asset.above_vwap()`, `asset.below_vwap()` | Close > / < VWAP (auto-dep) |
| `asset.rsi_above(threshold, period=14)`, `asset.rsi_below(threshold, period=14)` | RSI-Filter |
| `asset.is_inside_bar()`, `asset.is_engulfing_bull()`, … | Candlestick-Patterns |
| `asset.pattern("inside_bar")` | Pattern per String |
| `asset.in_bull_fvg()`, `asset.in_bear_fvg()` | Preis liegt in FVG-Zone |
| `asset.swept_high()`, `asset.swept_low()` | Liquidity Sweep |
| `asset.htf("1h").is_bullish()` | HTF-Kerzenrichtung |
| `asset.has_bullish_bias()`, `asset.has_bearish_bias()` | RSI + VWAP Kombi-Regime |
| `asset.is_trending()`, `asset.is_ranging()`, `asset.mean_reverting()` | Hurst-Regime |
| `asset.hmm_bull()`, `asset.hmm_bear()`, `asset.hmm_neutral()` | HMM-Regime |
| `ref.is_fresh(max_bars=N)` | N-Candle-Referenz frisch genug |
| `asset.funding_rate_extreme_high(sigma=2.0, period=100)` | Funding Rate > sigma Stdabw. über dem rollenden Mittelwert (≈ Top-3% bei sigma=2.0) |
| `asset.funding_rate_extreme_low(sigma=2.0, period=100)` | Funding Rate < sigma Stdabw. unter dem rollenden Mittelwert (≈ Bottom-3% bei sigma=2.0) |
| `asset.funding_rate_above(threshold)` | Funding Rate > fester Schwellwert (z.B. 0 für Long-Bias) |
| `asset.funding_rate_below(threshold)` | Funding Rate < fester Schwellwert (z.B. 0 für Short-Bias) |
| `asset.hashrate_rising(lookback=10)` | Bitcoin-Hashrate höher als vor `lookback` Tagen (tägliche Auflösung, forward-filled) |
| `asset.difficulty_rising(lookback=10)` | Bitcoin Mining-Difficulty höher als vor `lookback` Tagen (tägliche Auflösung, forward-filled) |

Die externen Methoden (`funding_rate_*`, `hashrate_rising`, `difficulty_rising`) erfordern `external_data.enabled: true` in `config.yaml` und einen vorherigen Sync. `funding_rate` und `funding_rate_zscore(period)` geben `pl.Expr` zurück (kein `Condition`).

```python
# pl.Expr → überall wo ein Preis erwartet wird
strat.long(when=..., sl=asset.bull_fvg_bottom, tp=asset.bull_fvg_top,
           at=asset.bull_fvg_midpoint)
asset.breaks_above(asset.swing_high)   # level = pl.Expr

# Condition → nur in long(when=...) / short(when=...), kombinierbar mit &
strat.long(
    when = asset.in_bull_fvg()
           & asset.is_engulfing_bull()
           & asset.htf("1h").is_bullish(),
    sl   = asset.bull_fvg_bottom,
    tp   = asset.bull_fvg_top,
)
```

---

## Signal Builder

`Signal(lf)` ist ein Fluent Builder für Entry-Bedingungen, SL, TP und Dedup. Alle Bedingungen kommen als `Condition`-Objekte von `Asset`, `Session` oder `Sequence` — kein direktes `pl.col()` in `entry_rules()`.

Mehrere `long()`-Aufrufe werden per **OR** verknüpft. `shift(1)` (Signal → Execution nächste Kerze) wird automatisch von `BaseStrategy` angewendet.

`Signal.build()` läuft in dieser Reihenfolge:
1. **Schritt 0a — Feature-Deps:** Alle `FeatureDep`-Objekte aus den Conditions werden dedupliziert und ausgeführt.
2. **Schritt 0b — HTF-Resolutions:** Alle `.on_timeframe()`-Conditions werden aufgelöst.
3. Signals, SL, TP, Dedup materialisieren.

```python
strat = Signal(lf)

# Market-Entry:
strat.long(when=cond_a | cond_b, sl=level, tp_rrr=2.0)
strat.short(when=cond_c, sl=level, tp_rrr=2.0)

# Limit-Entry:
strat.long(when=setup, at=asset.bull_fvg_midpoint, expires_after=5,
           sl=level, tp_rrr=2.0)

# ATR-SL:
strat.long(when=setup, sl_atr=1.5, sl_atr_period=14, tp_rrr=2.0)

# Fester TP:
strat.long(when=setup, sl=level, tp=session.high)

# RiskProfile am Trade:
strat.long(when=setup, sl=level, tp_rrr=2.0,
           risk=RiskProfile(break_even_at=1.0, trailing_stop=0.5))

# Dedup / Filter:
strat.confirm_with_delta(long=True, short=True)    # Order-Flow-Filter (graceful ohne Tick-Daten)
strat.one_signal_per_day()                         # max 1 Long + 1 Short pro Tag
strat.one_signal_per_epoch(long_col=..., short_col=...)  # Dedup per Epoch-Spalte
strat.exit_when(condition)                         # Flash-Close wenn Condition True
return strat.build()
```

---

## Condition

`Condition` kapselt eine `pl.Expr` und unterstützt `&`, `|`, `~`. Intern trägt sie:

- `_resolutions` — ausstehende HTF-Resolutions (von `.on_timeframe()`)
- `_feature_deps` — `FeatureDep`-Objekte die `Signal.build()` vorab anwendet

Beide Listen werden bei `&`, `|`, `~`, `.remember_for()` und `.on_timeframe()` korrekt propagiert.

```python
# .remember_for() — hält True für N Kerzen nach dem Event
swept = asset.wick_above(level).remember_for(bars=10)

# .on_timeframe() — wertet Condition auf HTF aus, kein prepare_features() nötig
htf_bull = asset.is_bullish().on_timeframe("4h")

# Asset-Methoden mit Auto-Dep — kein prepare_features() nötig
asset.above_vwap()                    # registriert vwap_daily() als FeatureDep
asset.htf("1h").is_bullish()          # registriert MTFProcessor.resample("1h") als FeatureDep
asset.swept_low()                     # registriert SwingDetector.compute() als FeatureDep
```

---

## Sequence

Erzwingt eine geordnete Abfolge von Bedingungen innerhalb von Zeitfenstern.

```python
from src.signals.sequence import Sequence

setup = (
    Sequence()
    .then(bedingung_1, within=30)                  # Schritt 1 innerhalb 30 Kerzen
    .then(bedingung_2, within=10)                  # Schritt 2 innerhalb 10 Kerzen nach Schritt 1
    .then(bedingung_3, within=10, at_least=2)      # Schritt 3: mind. 2 Kerzen nach Schritt 2
    .or_(alternative_zu_schritt_3)                 # Alternative für letzten Schritt
    .within_total(35)                              # Gesamtsequenz max 35 Kerzen
    .build()                                       # → Condition
)
strat.long(when=setup, sl=level, tp_rrr=self.rrr)
```

`within=N` ist das Fenster zwischen dem vorherigen und diesem Schritt — nicht die Gesamtzeit. `at_least=K` erzwingt einen Mindestabstand von K Kerzen zwischen zwei Schritten.

---

## TF — Timeframe-Konstanten

`TF` aus `src/signals/tf.py` liefert typsichere Strings für alle Timeframe-Angaben.

```python
from src.signals.tf import TF
```

| Konstante | Wert |
| :--- | :--- |
| `TF.M1` | `"1"` |
| `TF.M3` | `"3"` |
| `TF.M5` | `"5"` |
| `TF.M10` | `"10"` |
| `TF.M15` | `"15"` |
| `TF.M30` | `"30"` |
| `TF.H1` | `"1h"` |
| `TF.H4` | `"4h"` |
| `TF.D1` | `"1d"` |

```python
asset.htf(TF.H4).is_bullish()
Param("5", choices=[TF.M1, TF.M5, TF.M15])
```

---

## Regime-Methoden

`Asset` stellt 1m-native Regime-Methoden bereit die ohne `prepare_features()` funktionieren. Die Perioden kommen aus dem `Asset`-Konstruktor.

| Methode | Beschreibung | Auto-Dep |
| :--- | :--- | :--- |
| `has_bullish_bias()` | Close > VWAP **und** RSI > `bias_threshold` | `vwap_daily()` |
| `has_bearish_bias()` | Close ≤ VWAP **und** RSI < `bias_threshold` | `vwap_daily()` |
| `is_volatile(*, ratio=1.5)` | ATR > ATR\_rolling\_avg × `ratio` (Periode = `regime_period`) | — |
| `is_trending(*, threshold=0.55)` | Hurst > `threshold` (Fenster = `hurst_period`) | — |
| `is_ranging(*, period=None, bias_limit=0.5)` | Z-Score-Bias ≈ 0 (Fenster = `hurst_period // 2` wenn `period=None`) | — |

Daneben existieren die älteren, explizit parametrisierten Varianten:

| Methode | Beschreibung |
| :--- | :--- |
| `trending(*, period=100, threshold=0.55)` | Wie `is_trending()`, aber eigene `period` |
| `mean_reverting(*, period=100, threshold=0.45)` | Hurst < `threshold` |

**HTF-Regime** — Für Regime auf Basis echter HTF-Kerzen `asset.htf(tf)` verwenden, nicht `on_timeframe()`:

```python
asset.htf("1h").is_bullish()      # nativer 1h-Candle ist grün
asset.htf("1h").rsi_above(50)     # RSI(14) auf echten 1h-Closes > 50
asset.htf("4h").rsi_below(30)     # RSI(14) auf echten 4h-Closes < 30
```

**HMM-Regime:**

```python
asset.hmm_bull(period=60, n_states=2)    # Bull-State (Hidden Markov)
asset.hmm_bear(period=60, n_states=2)    # Bear-State
asset.hmm_neutral(period=60)             # Neutraler State (nur bei n_states=3)
```

---

## Candlestick-Patterns

Alle Patterns sind rein shift-basiert auf nativen OHLC-Spalten — kein `prepare_features()` nötig. Prefix-transparent: `Asset("btcusdt").is_inside_bar()` prüft `btcusdt_h/l/o/c`.

**Einzel-Kerze:**

| Methode | Beschreibung |
| :--- | :--- |
| `is_doji(threshold=0.1)` | Body < `threshold` × Range (Unentschlossenheit) |
| `is_pin_bar_bull(wick_ratio=2.0)` | Unterer Wick ≥ `wick_ratio` × Body (Hammer) |
| `is_pin_bar_bear(wick_ratio=2.0)` | Oberer Wick ≥ `wick_ratio` × Body (Shooting Star) |

**Zwei-Kerzen:**

| Methode | Beschreibung |
| :--- | :--- |
| `is_inside_bar()` | Aktuelle Range vollständig innerhalb der vorherigen (Kompression) |
| `is_outside_bar()` | Aktuelle Range überspannt die vorherige vollständig (Expansion) |
| `is_engulfing_bull()` | Body-basiertes bullisches Engulfing |
| `is_engulfing_bear()` | Body-basiertes bärisches Engulfing |

**Drei-Kerzen:**

| Methode | Beschreibung |
| :--- | :--- |
| `is_three_white_soldiers()` | 3 steigende bullische Kerzen, jede öffnet im vorherigen Body |
| `is_three_black_crows()` | 3 fallende bärische Kerzen |
| `is_morning_star(min_body_ratio=0.5)` | Bärisch + Doji + Bullisch — Umkehr nach unten |
| `is_evening_star(min_body_ratio=0.5)` | Bullisch + Doji + Bärisch — Umkehr nach oben |

Via `asset.pattern(name)` — gleiche Namen ohne `is_`-Präfix:

```python
asset.pattern("inside_bar")
asset.pattern("engulfing_bull").remember_for(bars=3)
asset.pattern("morning_star") & asset.htf("1h").is_bullish()
```

---

## Multi-Timeframe

Es gibt drei Wege HTF-Daten einzubinden — mit unterschiedlicher Semantik:

```python
# Weg 1: asset.htf(tf) — nativer HTF, Auto-Dep (kein prepare_features nötig)
#   Verwendet: is_bullish(), is_bearish(), high, low, close, rsi_above(), rsi_below(),
#              vwap_dev_upper(), vwap_dev_lower(), above_vwap_dev(), below_vwap_dev(),
#              obv_rsi_above(), obv_rsi_below()
asset.htf("1h").is_bullish()           # letzter abgeschlossener 1h-Candle ist grün?
asset.htf("1h").rsi_above(50)          # RSI(14) auf nativen 1h-Closes > 50?
asset.htf("5").below_vwap_dev(mult=2.0, length=60, dev_type="stdev")  # Preis unter unterem VWAP-Dev-Band ("grüne Zone")
asset.htf("5").vwap_dev_lower(mult=3.0, length=60)     # LevelExpr — nutzbar als SL: strat.long(sl=...)
asset.htf("5").obv_rsi_below(30, period=5)             # RSI auf OBV (statt Preis) < 30 — Erschöpfungssignal

# Weg 2: .on_timeframe(tf) — EVENT-Aggregation ("ist das Event in der letzten 1h passiert?")
#   Semantisch: any(condition) über abgeschlossene tf-Periode → sticky auf 1m zurückgejoint
#   Korrekt für: Sweeps, FVGs, Breakouts, Kerzenformationen
asset.swept_low().on_timeframe("1h")   # Sweep in der letzten 1h-Kerze?
asset.breaks_above(level).on_timeframe("4h")

# Weg 3: prepare_features() + Asset.htf() — explizit, weiterhin gültig
def prepare_features(self, lf):
    return MTFProcessor.resample(lf, "1h")   # → htf_1h_open/high/low/close/bull
```

**Wichtige Unterscheidung:** `on_timeframe()` ist EVENT-Aggregation — es fragt "hat diese Bedingung in der letzten abgeschlossenen tf-Kerze irgendwann True gewesen?". Das ist korrekt für Sweep- und Breakout-Events. Für indikatorbasiertes Regime (RSI, Kerzenpolarität) immer `asset.htf(tf).rsi_above()` / `asset.htf(tf).is_bullish()` verwenden.

**Kausale Garantie:** Bei jeder 1min-Kerze `t` ist ausschließlich der letzte abgeschlossene HTF-Candle sichtbar.

---

## Indikatoren in `prepare_features()`

`prepare_features()` ist nur noch nötig für Indikatoren die keinen automatischen FeatureDep haben.

```python
from src.indicators.swing import SwingDetector
from src.indicators.volume_profile import volume_profile_daily

def prepare_features(self, lf):
    lf = SwingDetector.compute(lf, left=self.swing_bars, right=self.swing_bars)
    lf = volume_profile_daily(lf)    # prev_day_vah / prev_day_val / prev_day_poc
    return lf
```

Folgende Indikatoren müssen **nicht** mehr manuell berechnet werden — die entsprechenden Asset- bzw. Session-Methoden registrieren sie automatisch:

| Indikator | Registriert durch |
| :--- | :--- |
| `vwap_daily()` | `above_vwap()`, `below_vwap()`, `has_bullish_bias()`, `has_bearish_bias()` |
| `SwingDetector.compute()` | `swept_high()`, `swept_low()` |
| `fvg_zones()` | `in_bull_fvg()`, `in_bear_fvg()` — Level-Accessors danach sicher nutzbar |
| `MTFProcessor.resample(tf)` | `asset.htf(tf).is_bullish()`, `.is_bearish()`, `.rsi_above()`, `.rsi_below()` |
| `MTFProcessor.resample(tf)` + `htf_bearish_break()` | `asset.htf(tf).bearish_break_setup()` / `.bullish_break_setup()` |
| `vwap_mean()` + `vwap_stdev()`/`vwap_mad()` (auf HTF-Close/Volumen) | `asset.htf(tf).vwap_dev_upper()`, `.vwap_dev_lower()`, `.above_vwap_dev()`, `.below_vwap_dev()` |
| `obv()` + RSI darauf (auf HTF-Close/Volumen) | `asset.htf(tf).obv_rsi_above()`, `.obv_rsi_below()` |
| Session-Compute (High/Low) | `Session.high`, `Session.low`, `Session.range_is_wide()` — kein `sessions()` nötig |
| `CandleReference` | `highest_high_ref()` / `lowest_low_ref()` — via `ref.is_fresh()` registriert |

---

## FVG-Level-Accessors

`in_bull_fvg()` / `in_bear_fvg()` registrieren `fvg_zones()` als `FeatureDep`. Sobald eine dieser Methoden in der Entry-Bedingung steht, können alle Level-Accessors der FVG-Zone in `stop_loss_at()`, `take_profit_at()` und `entry_at()` verwendet werden:

```python
# Level-Accessors (pl.Expr — für stop_loss_at, entry_at etc.)
asset.bull_fvg_top        # obere Kante der aktiven Bull-FVG
asset.bull_fvg_bottom     # untere Kante (SL-Referenz für Longs)
asset.bull_fvg_midpoint   # Mitte (Limit-Entry-Referenz)
asset.bear_fvg_top
asset.bear_fvg_bottom
asset.bear_fvg_midpoint

# in_bull_fvg() in der Entry-Bedingung registriert den FVG-Dep →
# danach sind alle Level-Accessors sicher nutzbar
strat.long(
    when = asset.in_bull_fvg() & asset.is_engulfing_bull(),
    at   = asset.bull_fvg_midpoint,
    sl   = asset.bull_fvg_bottom,
    tp   = asset.bull_fvg_top,
)
```

---

## N-Candle Scanner (CandleReference)

`asset.highest_high_ref(window=N)` und `asset.lowest_low_ref(window=N)` geben einen `CandleReferenceAccessor` zurück.

Der Scanner prüft pro Zeile das Fenster `[i-window .. i-1]` — die aktuelle Kerze ist nie Teil des Fensters (kausal). Zeilen mit unzureichender History geben `null` zurück.

**Accessor-Methoden:**

| Methode | Rückgabe | Beschreibung |
| :--- | :--- | :--- |
| `.price()` | `pl.Expr` | Preis-Level der Referenz-Kerze (H für `highest_high`, L für `lowest_low`) |
| `.field("l")` | `pl.Expr` | Beliebiges Feld der Referenz-Kerze: `"h"`, `"l"`, `"o"`, `"c"`, `"t"`, `"idx"` |
| `.is_fresh(max_bars=N)` | `Condition` | Referenz-Kerze liegt maximal N Bars zurück — registriert den `FeatureDep` automatisch |

`is_fresh()` muss in mindestens einer Entry-Bedingung erscheinen um den `FeatureDep` zu registrieren. Danach sind `.price()` und `.field()` in `stop_loss_at()` / `entry_at()` sicher.

```python
ref = asset.highest_high_ref(window=3)

strat.long(
    when = asset.breaks_above(ref.price()) & ref.is_fresh(max_bars=2),
    sl   = ref.field("l"),
    tp_rrr = self.rrr,
)

ref_low = asset.lowest_low_ref(window=5)
strat.short(
    when = asset.breaks_below(ref_low.price()) & ref_low.is_fresh(max_bars=3),
    sl   = ref_low.field("h"),
    tp_rrr = self.rrr,
)
```

---

## Einzel-Bar vs. Intervall-Referenz

```python
# Einzelne Kerze n Bars zurück
asset.high.shift(5)    # High der Kerze 5 Bars zurück
asset.low.shift(5)     # Low  der Kerze 5 Bars zurück

# Intervall: höchstes High / tiefstes Low über mehrere Bars
asset.interval_high(1, 5)    # max High der Bars 1–5 zurück
asset.interval_low(1, 5)     # min Low  der Bars 1–5 zurück
asset.interval_high(3, 7)    # versetztes Fenster: Bars 3–7 zurück

# Verwendung
strat.stop_loss_at(long=asset.interval_low(1, 5))
strat.enter_long_when(asset.breaks_above(asset.interval_high(3, 7)))
```

`interval_high(from_bar, to_bar)` — Fenster beginnt bei `from_bar` Bars zurück (jüngste Bar), endet bei `to_bar` Bars zurück (älteste Bar). Länge = `to_bar - from_bar + 1`.

---

## Strategie in `config.yaml` aktivieren

```yaml
active_strategies:
  - active: true
    module_name: "src.strategy.my_strategy"
    class_name: "MyStrategy"
    display_name: "My Strategy"
    assets:
      - "data/ETHUSDT"      # gehandeltes Asset
      - "data/BTCUSDT"      # Kontext-Asset
    session: "lo"           # null | "lo" | ["lo", "ny"]
    params:
      rrr: 2.5              # überschreibt PARAMS default
```

`assets` listet alle Asset-Pfade, die für die Strategie geladen werden. Welche(s) davon tatsächlich gehandelt wird, legt `TRADE_ASSETS` auf der Strategie-Klasse fest:

```python
class MyStrategy(BaseStrategy):
    TRADE_ASSETS = ["ETHUSDT"]   # Ticker aus assets — hier wird gehandelt
```

- Fehlt `TRADE_ASSETS`, wird das erste Asset aus `assets` gehandelt.
- Alle übrigen Einträge aus `assets` werden als Kontext-Assets geladen (`strat._setup_asset_properties(all_tickers)`) und sind in der Strategie als `self.<ticker_lowercase>` (ein `Asset`-Objekt) zugreifbar, z. B. `self.btcusdt` für `data/BTCUSDT` — siehe `entry_rules()` in `src/strategy/btc_eth_divergence.py` (`btc.is_below(btc.swing_high)`).
- Referenzbeispiele: `src/strategy/london_breakout.py` (Single-Asset, kein `TRADE_ASSETS` nötig) und `src/strategy/btc_eth_divergence.py` (Multi-Asset mit `TRADE_ASSETS = ["ETHUSDT"]`, BTC als Kontext-Asset).

**Backward-Compat:** Fehlt `assets`, fällt der Runner auf `tradeable_assets` bzw. `primary_asset` + `context_assets` zurück (Legacy-Schema, `src/core/pipeline/runner.py::_run_asset`).
