# Live-Test: separate Paper-Trading-Konfiguration (`live.paper`)

Datum: 2026-07-12 · Status: freigegeben (User-Approval im Dialog)
Kontext: M6-Live-Runner übergibt den Strategien bisher die Backtest-Konditionen.

## Ziel

Der Live-Test bekommt eigene Handelskonditionen in `config.yaml` — eigenes
Startkapital, Risiko, Fees, Slippage — ohne die Backtest-Sektion anzufassen.

## Design

Neue Untersektion `live.paper:`. **Vererbungsprinzip:** jeder fehlende Key
erbt den Wert aus `backtest:`; nur Abweichungen werden eingetragen. Eine
fehlende/leere `paper:`-Sektion verhält sich exakt wie bisher.

Überschreibbare Keys (genau die Strategie-Konstruktor-Parameter):
`balance`, `risk_percent`, `entry_fee_rate`, `exit_fee_rate`, `slippage`,
`max_trade_candles`, `max_leverage`.

Bewusst NICHT überschreibbar (YAGNI):
- `slippage_model` — wird auch im Backtest-Pipeline-Pfad nicht an die
  Strategien durchgereicht; erst dort einheitlich lösen.
- `start_date`/`end_date`, Validierung (WFO/MC/CPCV), Optimizer,
  Sensitivity, Portfolio/Risk-State — reine Backtest-Konzepte.

## Komponenten

1. `src/config/config.py` — `LIVE_CONFIG["paper"]` = aufgelöstes Dict
   (`{**backtest_werte, **live.paper}`, beschränkt auf die 7 Keys).
2. `src/live/runner.py` — `start_default_runner()` baut die Strategien aus
   `LIVE_CONFIG["paper"]` statt aus den `cfg.*`-Backtest-Konstanten.
3. `src/view/tabs/live_analyse.py` — `_initial_balance_per_strategy()`
   rechnet mit dem Paper-Balance (Drawdown-/Metrik-Basis).

## Verhalten

- Wirkt ab dem nächsten Runner-Start (Dashboard-Neustart); persistierte
  Live-Trades unter `results/live/` bleiben unverändert.
- Unbekannte Keys in `live.paper` werden ignoriert (kein Crash).

## Tests

- config: Override greift, fehlende Keys erben, fehlende Sektion = Backtest-
  Werte, unbekannte Keys ignoriert.
- runner: Strategie-Konstruktor erhält Paper-Werte (config gemockt).
- live_analyse: Balance-Basis nutzt Paper-Balance.
