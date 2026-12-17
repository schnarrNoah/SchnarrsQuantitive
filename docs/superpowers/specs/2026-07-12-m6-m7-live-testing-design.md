# M6+M7 — LIVE-Mode Stufe 2: Live-Test aller aktiven Strategien + Decay-Wächter

Datum: 2026-07-12 · Status: freigegeben (User-Approval im Dialog, vereinfachte Fassung)
Kontext: M5 (BinanceFeed, LIVE-Chart) ist fertig. Dieser Ausbau macht den LIVE-Mode
zum Live-Testfeld: alle aktiven Strategien laufen automatisch auf Live-Daten,
Trades werden dokumentiert (kein echtes Geld), Metriken updaten sich live.

## Beschlossene Vereinfachungen gegenüber dem ursprünglichen M6/M7-Text

- **Kein Status-Gating**: ALLE Strategien mit `active: true` laufen im Live-Test
  (nicht nur Status paper/live). Der M4-Status bleibt reine Trichter-Info.
- **Kein START/STOP-Button**: Der Live-Test startet automatisch mit dem Dashboard
  (Hintergrund-Thread im Dash-Prozess) und läuft, solange das Dashboard läuft.
- **Trade-Markierungen statt voller Kontext-Drawings**: Im Live-Chart Entry/Exit-
  Marker + SL/TP-Linien aus dem Trade-Log; die schweren trade_drawings-Kontexte
  (FVG-Historie etc.) sind Backtest-Artefakte und kommen ggf. später.
- Warmup-Historie via Binance-REST paginiert (`live.warmup_days`, Default 30).
- M7-Band aus CPCV-OOS (wird ab jetzt persistiert); Alt-Runs ohne cpcv-Artefakt
  → Hinweis „Backtest neu ausführen".

## Architektur-Invariante

**Kein zweiter Signal-Code.** Der Live-Runner ruft `strat.run_strategy(l1_df, {})`
auf — exakt den Backtest-Pfad (prepare_features → logic → Guards → Security-Shift
→ jit_simulator). Der Runner repliziert nur die Datenaufbereitung des Loaders:
L0-Schema aus Klines, L1 = `fvg_1min` + `SessionProcessor.extrema` +
`join_external_data`, Kontext-Asset-Joins wie `Pipeline._join_context_assets`
(Prefix `{ticker}_`, forward_fill). `prepare_features` ist idempotent — der
Loader-L2-Cache ist reine Optimierung, L1 direkt zu übergeben ist äquivalent.

## M6 — Komponenten

### 1. `src/live/feed.py` — Erweiterung

- `klines_to_l0_frame(raw)` → volles L0-Schema wie `TickReader`:
  `t` Datetime(ms); `o/h/l/c/v/buy_vol/sell_vol/delta` Float32; `t_int` Int32
  (Stunde·3600 + Minute·60 + Sekunde, Int32-Casts wie in reader.py).
  `buy_vol` = Kline-Feld 9 (taker buy base volume), `sell_vol = v − buy_vol`.
- `fetch_history(*, symbol, interval, days, to_frame)` — paginierte klines-Loop
  (limit 1000, startTime-Fortschreibung, 0,05 s Pause wie external_fetcher).
- `BinanceFeed(*, max_candles=500, to_frame=klines_to_frame)` — Cap und Parser
  werden Konstruktor-Parameter; `seed(*, symbol, interval, candles)` setzt einen
  vorab geladenen History-Buffer. Chart-Nutzung (M5) bleibt unverändert
  (Defaults). Der Runner nutzt eine eigene Instanz mit L0-Parser und großem Cap.

### 2. `src/live/runner.py` — LiveTestRunner

- Baut beim Start alle Strategien mit `active: true` (Standalone-Variante von
  `Pipeline._build_strategies`: importlib + Konstruktor-Kwargs aus config;
  initial_balance = BALANCE / n_aktive; ohne Orchestrator/PortfolioManager).
  Ladefehler einer Strategie → Warnung, Rest läuft.
- Pro Strategie-Leg (TRADE_ASSETS × Strategie, wie im Backtest): eigenes
  pnl_col-Suffix, Kontext-Assets aus `assets:` gejoint.
- Warmup: pro benötigtem Symbol `fetch_history(days=live.warmup_days)`,
  danach inkrementelle Updates über den Feed.
- Loop (daemon-Thread, `live.poll_seconds`, Default 2 s): Buffer updaten;
  wenn neue ABGESCHLOSSENE 1m-Kerze (alle Zeilen außer der letzten, die ist
  offen): L1 rechnen, `run_strategy()` pro Leg, Trade-Log diffen.
- **Live-Trades** = Trades mit Entry-Zeit ≥ Runner-Startzeit (Warmup-Historie
  erzeugt historische Trades — die werden verworfen). Neue Live-Trades werden
  an `results/live/<strategie-slug>/trades.parquet` angehängt (dedupe über
  Entry-Zeit+Richtung); Spalte `leg` (Ticker) ergänzt.
- `results/live/status.json` (atomar via tmp+rename, jede Runde): started_at,
  je Symbol letzte verarbeitete Kerze, je Strategie letzter Lauf/Fehler/Trade-
  Anzahl. Das UI liest NUR Dateien — keine geteilten Objekte zwischen Thread
  und Callbacks.
- Fehlerbehandlung: HTTP-Fehler → Tick überspringen; Exception in einer
  Strategie → in status.json vermerken, andere laufen weiter; Thread stirbt nie.
- Start: `VisualizerV3._build_app()` startet den Runner einmalig, wenn
  `live.enabled: true` (config-Sektion `live:`); Fehlschlag beim Start
  (z. B. offline) blockiert das Dashboard nicht.

### 3. `src/live/stats.py` — pure Auswertungsfunktionen

- `live_equity_points(*, trades)` → kumulierte PnL-Kurve über Exit-Zeit.
- `live_metrics(*, trades, initial_balance)` → dict: n_trades, win_rate,
  total_pnl, avg_r, max_drawdown_percent, sharpe (aus Per-Trade-Returns,
  annualisierungsfrei ausgewiesen als „Trade-Sharpe").
- Keine Polars-Magie im View — View ruft nur diese Funktionen.

### 4. View — LIVE-Mode bekommt drei Tabs (Muster PORTFOLIO)

- `_MODE_TABS["live"] = [("CHART", "chart"), ("ANALYSE", "analyse"), ("TRADES", "trades")]`
  — Tab-IDs kollidieren nicht mit portfolio (Router ist mode-scoped).
- **Sidebar im LIVE-Mode: alle Strategien aus der config, NUR die Legs**
  (`Strat [BTCUSDT]`), keine Portfolio-Aggregate. Legs von `active: false`-
  Strategien ausgegraut (laufen nicht). Klick auf ein Leg →
  `v3-selected-strategy` + Chart-Symbol = Leg-Ticker; ANALYSE/TRADES filtern
  auf dieses Leg. Pattern-IDs kompatibel zum bestehenden sidebar-item-Muster.
- **CHART** (`tabs/live.py`): wie M5, plus Overlay der Live-Trades des
  gewählten Legs (Entry-Marker ▲/▼, Exit-Marker, SL/TP-Linien aus trades.parquet).
- **ANALYSE** (`tabs/live_analyse.py`): Metrik-Karten + Live-Equity + Drawdown
  des gewählten Legs (oder aller, wenn keins gewählt); `dcc.Interval` 5 s liest
  results/live/ neu. Runner-Status-Zeile (läuft seit, letzte Kerze, Fehler).
- **TRADES** (`tabs/live_trades.py`): DataTable aller Live-Trades (alle
  Strategien, Spalten: Zeit, Strategie, Leg, Richtung, Entry, Exit, PnL,
  Exit-Grund), neueste zuerst, `dcc.Interval` 5 s.

### 5. Wallet-Status-UI

STATUS-Zelle der Wallet-Tabelle wird Dropdown (candidate/validated/paper/live/
retired) → `set_strategy_status` auf dem letzten Run. Reine Trichter-Doku,
beeinflusst den Live-Test nicht.

## M7 — Komponenten

### 6. CPCV persistieren

- `_save_run_artifacts`/`save_run`: `validation.pkl` um Key `cpcv` erweitern
  (Kombinationsliste mit `oos_sharpe`, `oos_tlog`); Loader liest `cpcv` mit
  Fallback None (Alt-Runs). Voraussetzung: `cpcv.enabled: true` in config.

### 7. `src/live/decay.py` — pure Funktionen

- `expected_band(*, cpcv_result, quantiles=(0.05, 0.5, 0.95))` → kumulierte
  PnL-Perzentil-Pfade über Trade-Index aus den OOS-Tradelogs.
- `decay_status(*, live_trades, cpcv_result, window)` → dict(status: ok/warn/
  fail/unknown, live_sharpe, threshold): rollierende Trade-Sharpe der letzten
  `window` Live-Trades vs. 5%-Perzentil der CPCV-OOS-Sharpe-Verteilung.
  unknown wenn < window Live-Trades oder kein cpcv-Artefakt.

### 8. UI-Integration M7

- ANALYSE-Tab: Erwartungsband (5/50/95) als Fläche unter der Live-Equity
  (x-Achse Trade-Index); fehlt cpcv → Hinweis „Kein CPCV-Band — Backtest neu
  ausführen".
- Gate-Header im LIVE-Mode (bisher leer): ein Chip pro aktiver Strategie —
  grün (ok), gelb (warn: < window Trades), rot (fail: unter Schwelle),
  grau (unknown). `compute_gate_status` bekommt den Mode `live`.

## Fehlerbehandlung (Zusammenfassung)

Netzausfall → Runner überspringt Ticks, UI zeigt letzten Stand + Status;
Strategie-Exception → isoliert, in status.json + ANALYSE sichtbar;
korrupte results/live-Dateien → Tabs degradieren zu leerem Zustand, nie Crash;
kein cpcv-Artefakt → M7-Elemente zeigen unknown/Hinweis.

## Tests

- `tests/live/test_feed.py` erweitern: klines_to_l0_frame-Schema (t_int Int32,
  buy/sell_vol), fetch_history-Pagination (gemockt), seed+Cap.
- `tests/live/test_runner.py`: Strategie-Bau aus config (gemockt), Closed-
  Candle-Erkennung, Trade-Diffing (nur Entry ≥ Startzeit, dedupe), status.json-
  Schreiben, Fehler-Isolation — Feed und Strategien gemockt, kein Netz.
- `tests/live/test_stats.py`: Metriken/Equity aus synthetischen Trades.
- `tests/live/test_decay.py`: Band-Perzentile, decay_status ok/fail/unknown.
- `tests/view/test_v3_live_tab.py` erweitern: 3 Tabs, Sidebar-Legs (alle
  Strategien, nur Legs, inactive ausgegraut), Router.
- `tests/view/test_result_store_cpcv.py`: cpcv-Roundtrip + Alt-Run-Fallback.

## Bewusst außerhalb des Scopes

Echtes Order-Routing, WebSocket, 24/7-Daemon außerhalb des Dashboards,
Multi-Timeframe-Live-Pipeline (Pipeline läuft immer auf 1m wie der Backtest),
volle trade_drawings-Kontexte im Live-Chart.
