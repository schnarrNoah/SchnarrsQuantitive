# webviewer_v3 — Trading Workstation Design Spec
**Datum:** 2026-06-24

---

## Context

`webviewer_v2.py` zeigt nur Backtest-Ergebnisse passiv an. Es gibt keinen Weg Strategien zu verwalten, Config zu editieren oder Research systematisch durchzuführen — alles passiert außerhalb des Dashboards in IDE + Terminal.

Ziel: `webviewer_v3` als vollständige Trading Workstation. Der Entwickler hat einen einzigen Ort für den gesamten Workflow:
1. Hypothese formulieren → Research Board
2. Signal validieren → BarStudy + SignalScanner
3. Strategie schreiben → Editor
4. Config konfigurieren → Config Editor
5. Backtest starten + Ergebnisse sehen → Analyse/Trades/Compare

Stack: **Dash + Flask** (kein neues Frontend-Framework). Eine neue Dependency: `dash-ace`.

---

## Die wichtigste Grenze: Research vs. Strategy

```
BarStudy / SignalScanner fragt: "Hat dieses Signal statistischen Edge?"
Strategy / Backtest fragt:      "Kann ich damit Geld verdienen?"
```

BarStudy braucht kein SL, kein TP, keine Position-Sizing — daher schneller (~5ms pro Test) und ohne Execution-Overfitting-Risiko. Es ist eine **notwendige aber nicht hinreichende Bedingung** für eine gute Strategie.

---

## Architektur

```
src/view/
├── webviewer_v3.py          ← Hauptdatei (VisualizerV3, Flask routes)
├── tabs/
│   ├── editor.py            ← Strategy Editor (dash-ace)
│   ├── config_tab.py        ← Config Editor
│   ├── research.py          ← Research Monitor (Kanban + Scanner)
│   ├── compare.py           ← Migriert aus chart_builder.py
│   ├── analyse.py           ← Migriert aus chart_builder.py
│   └── trades.py            ← Migriert aus chart_builder.py
├── api/
│   ├── strategy_api.py      ← Read/write src/strategy/*.py
│   ├── config_api.py        ← Read/write config.yaml
│   └── backtest_api.py      ← subprocess.Popen + log polling
└── [bestehende Dateien unverändert]

src/research/
├── bar_study.py             ← Erweitert: Condition/Sequence-Input, to_signal_card()
├── signal_scanner.py        ← Neu: IC-Sweep + parametrisierte Templates + BH-FDR
└── signal_registry.py       ← Neu: SignalCard laden/abfragen

signals/
├── board.json               ← Kanban Board State
└── *.yaml                   ← Validierte Signal-Karten
```

---

## Tab 1: EDITOR

**Ziel:** Strategy-Dateien browsen, editieren, speichern, Backtest triggern.

```
┌─────────────────┬──────────────────────────────────────────────────┐
│  Strategy List  │  ACE Editor (Python, monokai theme)               │
│  bitcoin.py     │  class LondonBreakoutStrategy(BaseStrategy):      │
│  london_brea... │      PARAMS = { "rrr": Param(2.0, ...) }         │
│  [+ Neu]        ├──────────────────────────────────────────────────┤
│                 │  [💾 Speichern]  [▶ Backtest starten]            │
│                 │  Log: ████████░░ 78%  "Warmup complete..."       │
└─────────────────┴──────────────────────────────────────────────────┘
```

- Editor: `dash-ace`, Python Syntax, dark theme `monokai`
- Save: `ast.parse()` Syntax-Check vor Datei-Schreiben
- Neue Strategie: kopiert `src/strategy/_template.py`
- Backtest: `subprocess.Popen(["python", "-m", "src.Quant"])` + `dcc.Interval(500ms)` polling auf `logs/strategy.log`

---

## Tab 2: CONFIG

**Ziel:** `config.yaml` als Formular und Raw YAML editieren.

```
┌──────────────────────┬──────────────────────────────────┐
│  FORMULAR            │  YAML PREVIEW                    │
│  Balance: [10000]    │  backtest:                       │
│  Risk %:  [0.01]     │    balance: 10000                │
│  ✓ LondonBreakout    │    risk_percent: 0.01            │
│  [💾 Speichern]      │  [Raw bearbeiten ✎]             │
└──────────────────────┴──────────────────────────────────┘
```

- Formular: `dcc.Input` / `dcc.Checklist` für bekannte Felder
- Validation: Pydantic `SimulationConfig` / `ValidationConfig` / `PortfolioConfig`
- Sync: Formular ↔ YAML-Preview halten sich gegenseitig aktuell

---

## Tab 3: RESEARCH

**Ziel:** Strategy-Entwicklungsprozess tracken + Signale systematisch entdecken und validieren.

### Kanban Board

Phasen: `Idea → Research → Validated → In Strategy → Production-ready`

```
[ + Neue Hypothese ]

Idea          Research         Validated        In Strategy
──────        ────────         ─────────        ───────────
[CVD Idea]    [ATR+London    ] [VWAP Break   ]  [London v3 ]
              ████████ 78%...  p=0.012           Sharpe: 1.2
              [Scan starten]   IC=0.18 @h=3      WFO ✓
                               [→ Strategy]
```

### Research-Workflow (3 Stufen)

**Stufe 1 — IC-Sweep:** `BarStudy.ic_decay()` auf alle DataFrame-Spalten → Ranking nach Peak-IC (IC > 0.05 = Kandidat)

**Stufe 2 — SignalScanner:**
```python
scanner = SignalScanner(df)
scanner.add_feature_set("orderflow")   # CVD-Ratio-Thresholds, Imbalance
scanner.add_feature_set("sessions")    # London/NY/Asia Flags
scanner.add_template("CVD-Ratio", lambda t: pl.col("buy_vol") > pl.col("sell_vol") * t, [1.5, 2.0, 2.5], group="orderflow")

singles = scanner.scan(combine=1)
pairs   = scanner.scan(combine=2, cross=["sessions", "orderflow"])
# → Benjamini-Hochberg FDR Korrektur, Filter: p_corrected < 0.05 & IC > 0.05 & n > 30
```

**Stufe 3 — Registry:** `scanner.to_registry(passed_results)` → `signals/*.yaml`

### BarStudy-Erweiterung: Layer-agnostisch

```python
# Heute: nur pl.Expr
bs.study(pl.col("buy_vol") > pl.col("sell_vol") * 1.5, label="CVD")

# Neu: Asset/Session/Sequence direkt
bs.study(asset.breaks_above(london.high), label="London Breakout")
bs.study(asset.mean_reverting(), label="Regime Filter")
# Condition._expr wird intern extrahiert — keine API-Änderung für Bestehende
```

### Signal-Karten (signals/*.yaml)

```yaml
label: CVD-Imbalance > 1.5x @ London Open
created: 2026-06-24
instrument: BTCUSDT
timeframe: 1m
p_value: 0.012
p_corrected: 0.038   # Benjamini-Hochberg
ic_peak: 0.18
ic_horizon: 3
win_rate: 0.61
mean_ret: 0.00021
n_signals: 142
raw_expr: "pl.col('buy_vol') > pl.col('sell_vol') * 1.5"
l4_hint: "asset.cvd_imbalance(threshold=1.5)"
status: validated    # validated | rejected | in_strategy
```

---

## Tabs 4–6: COMPARE / ANALYSE / TRADES

Identisch zu v2 — aus `chart_builder.py` in separate `tabs/` Module aufgeteilt.
Kein funktionaler Unterschied, nur strukturelle Migration.

**16 bestehende Charts bleiben erhalten:**
- Compare: Strategy-Tabelle, Equity-Overlay, Korrelations-Heatmap
- Analyse: OOS-Equity, Monte-Carlo-Bänder, Parameter-Quality-Scatter, WFO-Splits-Tabelle, Regime-Breakdown, Trade-Forensics
- Trades: KPI-Zeile, Trade-Tabelle, Equity+Drawdown, MAE/MFE, Monthly-Heatmap, Trade-Chart (Overview + Focused)

---

## Flask API Routes

```python
GET  /api/strategies              # Liste src/strategy/*.py
GET  /api/strategy/<name>         # Datei lesen
PUT  /api/strategy/<name>         # Datei schreiben (ast.parse Validierung)
POST /api/strategy/new            # _template.py kopieren
GET  /api/config                  # config.yaml → JSON
PUT  /api/config                  # JSON → config.yaml + Pydantic Validation
POST /api/backtest/run            # subprocess.Popen
GET  /api/backtest/status         # logs/strategy.log tail → progress
GET  /api/board                   # signals/board.json
PUT  /api/board                   # signals/board.json schreiben
GET  /api/signals                 # signals/*.yaml auflisten
```

---

## Performance (Research Layer)

| Operation | Zeit |
|---|---|
| `BarStudy.study()` — 1 Signal, 10k Bars | ~5ms |
| IC-Sweep — 50 Features | ~250ms |
| Scanner — 200 Kombinationen | ~1–3s |
| Vollständiger Backtest | ~200ms–2s |

BarStudy ist reine numpy-Vektorisierung — kein Trade-Simulationszustand, kein Numba-Warmup.
`combine=2` max ~30 Blöcke pro Gruppe wegen kombinatorischer Explosion.

---

## Implementierungsreihenfolge

1. Grundgerüst (`webviewer_v3.py` + 7-Tab-Shell + config.yaml `dashboard: v3`)
2. Flask API (`api/` Modul)
3. Editor Tab (`tabs/editor.py` + dash-ace)
4. Config Tab (`tabs/config_tab.py`)
5. Tab-Migration (Compare/Analyse/Trades → `tabs/`)
6. Research Tab (`tabs/research.py` + Kanban)
7. Research Backend (`signal_scanner.py`, `signal_registry.py`, BarStudy-Erweiterung)

---

## Neue Abhängigkeiten

- `dash-ace` — ACE Editor für Dash (einzige neue Dependency)

---

## Verifikation

1. `python -m src.Quant` → webviewer_v3 öffnet, alle 6 Tabs sichtbar
2. EDITOR: Strategie laden → editieren → speichern → Datei auf Disk geändert
3. CONFIG: `balance` ändern → speichern → config.yaml aktualisiert
4. EDITOR: "Backtest starten" → Log-Polling erscheint im Dashboard
5. RESEARCH: "+ Neue Hypothese" → Karte in `signals/board.json`
6. COMPARE/ANALYSE/TRADES: Bestehende Backtest-Daten identisch zu v2
