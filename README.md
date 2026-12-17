# SchnarrsQuantitive — Quant-Backtesting-Framework

Modulares Backtesting-Framework für intraday Handelsstrategien auf Krypto- und Aktienmärkten. Tick-genaue Simulation, Walk-Forward-Validierung, Monte-Carlo-Analyse und ein interaktives Dashboard.

---

## Schnellstart

```bash
# Dependencies installieren
pip install -r requirements.txt

# Backtest starten (aktive Strategien aus config.yaml)
python src/Quant.py

# Nur Datenstatus prüfen / neue CSVs einlesen
python src/Quant.py data
```

Das Dashboard öffnet sich automatisch im Browser nach dem Backtest.

---

## Projektstruktur

```
QuantProjects/
  src/
    Quant.py                  ← Entry Point
    strategy/                 ← Strategie-Dateien (london_breakout.py, nyse_orb.py, …)
    signals/                  ← Signal Builder API (asset.py, builder.py, session.py, sequence.py)
    indicators/               ← Indikatoren (fvg.py, mtf.py, swing.py, vwap.py, …)
    simulation/               ← JIT-Simulator (executor.py, slippage.py)
    core/pipeline/            ← Pipeline (runner.py, config.py, context.py, …)
    validation/               ← WFO, Monte Carlo, Optuna, Sensitivität
    data/                     ← Datenpipeline (ingest.py)
    risk/                     ← RiskManager
    analytics/                ← Metriken, Portfolio
  docs/
    strategy_guide.md         ← Developer Guide (Kennzahlen, API, Beispiele)
    reference.md              ← Referenz (Parameter, Trade-Log, Exit-Codes)
    roadmap.md                ← Feature-Roadmap
  config.yaml                 ← Alle Einstellungen (Strategien, Simulation, Validierung)
  data/                       ← Tick-Parquets (automatisch generiert)
  binance_csv/                ← Neue Binance CSVs hier ablegen
```

---

## Neue Strategie erstellen

```python
# src/strategy/my_strategy.py
from src.strategy.base import BaseStrategy, Param
from src.signals.asset import Asset
from src.signals.session import Session
from src.signals.builder import Signal

class MyStrategy(BaseStrategy):

    PARAMS = {
        "rrr":    Param(default=2.0, low=1.0, high=4.0, step=0.5),
        "period": Param(default=20,  low=5,   high=50,  step=5),
    }

    def sessions(self) -> list:
        self.asia = Session("as")
        return [self.asia]

    def prepare_features(self, lf):
        return lf  # Indikatoren hier berechnen

    def logic(self, lf):
        asset = Asset()
        strat = Signal(lf)
        strat.enter_long_when(asset.breaks_above(self.asia.high))
        strat.stop_loss_at(long=self.asia.low, short=self.asia.high)
        strat.take_profit_rrr(ratio=self.rrr)
        strat.one_signal_per_day()
        return strat.build()
```

Strategie in `config.yaml` aktivieren:

```yaml
active_strategies:
  - active: true
    module_name: "src.strategy.my_strategy"
    class_name: "MyStrategy"
    display_name: "My Strategy"
    primary_asset: "data/BTCUSDT"
    session: null
```

Detaillierte Dokumentation: `docs/strategy_guide.md` und `docs/reference.md`.

---

## Requirements / Setup

Python 3.12+ empfohlen.

```
polars
numpy
numba
plotly
dash
flask
pyyaml
python-dotenv
optuna
pyarrow
```

Vollständige Liste: `requirements.txt`

Datenpipeline: Binance aggTrades CSVs in `binance_csv/<TICKER>/` ablegen und `python src/Quant.py` starten. Parquets werden automatisch generiert.

---

## Haftungsausschluss / Disclaimer

Dieses Projekt dient ausschließlich Forschungs- und Bildungszwecken und stellt **keine Finanzberatung** dar. Backtest-Ergebnisse sind keine Garantie für zukünftige Renditen. Handel mit Kryptowährungen und anderen Finanzinstrumenten birgt ein hohes Verlustrisiko. Nutzung auf eigenes Risiko — siehe Haftungsausschluss in der [LICENSE](LICENSE).

This project is for research and educational purposes only and is **not financial advice**. Use at your own risk.

## Lizenz

[MIT](LICENSE)
