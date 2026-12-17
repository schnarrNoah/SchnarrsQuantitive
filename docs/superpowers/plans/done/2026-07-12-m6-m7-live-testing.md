# M6+M7 Live-Testing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Alle aktiven Strategien laufen automatisch live (Binance-Spot, 1m), Trades/Metriken erscheinen in CHART/ANALYSE/TRADES-Tabs des LIVE-Modes; M7 legt das CPCV-Erwartungsband und den Decay-Wächter darüber.

**Architecture:** Daemon-Thread `LiveTestRunner` im Dash-Prozess repliziert die Loader-Datenaufbereitung (L0-Schema aus Klines → L1 via fvg_1min/SessionProcessor/join_external_data → Kontext-Joins) und ruft pro abgeschlossener 1m-Kerze `strat.run_strategy()` — den unveränderten Backtest-Pfad. Kommunikation Runner→UI ausschließlich über Dateien (`results/live/`). Spec: `docs/superpowers/specs/2026-07-12-m6-m7-live-testing-design.md`.

**Tech Stack:** Python/Polars/Dash wie gehabt, `urllib` (kein neues Package), threading (daemon).

## Global Constraints

- Keyword-only-Parameter, ausgeschriebene Namen, Float32/Datetime(ms)-Standard, t_int Int32.
- Kein zweiter Signal-Code: Signale entstehen NUR in `run_strategy()`.
- Tests ohne Netz (HTTP gemockt) und ohne echte Strategie-Module (Dummy-Klassen).
- UI liest nur Dateien aus `results/live/` — keine geteilten Objekte mit dem Runner-Thread.

---

### Task 1: Feed-Ausbau — L0-Parser, History-Pagination, seedbarer Buffer

**Files:** Modify `src/live/feed.py`; Test `tests/live/test_feed.py` (erweitern)

**Interfaces (Produces):**
- `klines_to_l0_frame(raw: list) -> pl.DataFrame` — Spalten `t,o,h,l,c,v,buy_vol,sell_vol,delta,t_int`; buy_vol=Feld 9, sell_vol=v−buy_vol, t_int wie reader.py (Int32).
- `fetch_history(*, symbol, interval, days, to_frame=klines_to_frame) -> pl.DataFrame` — paginierte Loop (limit 1000, startTime-Fortschreibung ab now−days, Abbruch bei <1000 Rows, 0,05 s Pause).
- `BinanceFeed(*, max_candles: int = 500, to_frame=klines_to_frame)` + `seed(*, symbol, interval, candles)`; `update()` nutzt to_frame/max_candles.

**Steps:** Failing Tests (l0-Schema/dtypes; buy/sell-Ableitung; fetch_history-Pagination mit 2 gemockten Pages; seed→update inkrementell; bestehende Tests bleiben grün) → rot laufen lassen → implementieren (Modul-Konstante `_MAX_BUFFER_CANDLES` bleibt Default; Instanz-Attribute nutzen) → grün → Commit `feat(live): L0-Parser, History-Pagination und seedbarer Feed-Buffer (M6)`.

### Task 2: `src/live/stats.py` — Live-Metriken (pure)

**Files:** Create `src/live/stats.py`; Test `tests/live/test_stats.py`

**Interfaces (Produces):**
- `live_equity_points(*, trades: pl.DataFrame) -> pl.DataFrame` — Spalten `t` (Exit-Zeit), `equity` (kumulierte PnL), sortiert; leere Trades → leerer Frame.
- `live_metrics(*, trades: pl.DataFrame, initial_balance: float) -> dict` — n_trades, win_rate, total_pnl, avg_pnl, max_drawdown_percent (auf initial_balance+cumPnL), trade_sharpe (mean/std der Per-Trade-PnL, 0 bei std=0), letzte Trade-Zeit.

**Steps:** Failing Tests (synthetische Trades: 3 Gewinner/2 Verlierer → erwartete Werte; leer → Nullwerte) → implementieren → grün → Commit `feat(live): Live-Trade-Statistiken (M6)`.

### Task 3: `src/live/runner.py` — LiveTestRunner

**Files:** Create `src/live/runner.py`; Test `tests/live/test_runner.py`; Modify `config.yaml` (+`live:`-Sektion: enabled, warmup_days: 30, poll_seconds: 2)

**Interfaces (Produces):**
- `build_live_strategies(*, active_strategies, backtest_config) -> list[dict]` — je Eintrag {strategy, config, legs: [{ticker, asset_path, context_paths}]}; Standalone-Nachbau von `_build_strategies` (importlib, Konstruktor-Kwargs, balance/n, ohne Orchestrator); Ladefehler → Eintrag übersprungen + Warning.
- `class LiveTestRunner`: `__init__(*, project_root, config, feed=None, results_root=Path("results/live"), clock=None)` (feed/clock injizierbar für Tests); `start()` (daemon-Thread, idempotent); `run_once()` (ein Poll-Zyklus, synchron testbar); `legs()` → Liste für die Sidebar.
- Zyklus: Buffer updaten → geschlossene Kerzen = alle außer letzter Row → je Symbol mit neuer geschlossener Kerze: L1 (fvg_1min→extrema(sessions aus config)→join_external_data(data/<TICKER>))→Kontext-Joins (Prefix `{ticker}_`, forward_fill)→`run_strategy(df, {})`→Trade-Diff.
- Trade-Diff: nur Entries ≥ `started_at`; dedupe gegen persistierte per (entry_t, direction, leg); Append `results/live/<slug>/trades.parquet` (+Spalten strategy, leg).
- `status.json` atomar (tmp+`os.replace`): started_at, symbols{sym: last_closed_t}, strategies{name: {last_run_t, n_live_trades, error}}.
- Fehler-Isolation: try/except um jede Strategie und jeden Fetch; Thread-Loop fängt alles.

**Steps:** Failing Tests (build_live_strategies mit Dummy-Modul via monkeypatch/sys.modules; run_once mit FakeFeed: (a) keine neue geschlossene Kerze → kein Strategie-Aufruf, (b) neue Kerze → run_strategy einmal, (c) Trade-Diff filtert Warmup-Trades und dedupet, (d) Strategie-Exception → status.json error, zweite Strategie läuft, (e) status.json-Inhalt) → implementieren → grün → Commit `feat(live): LiveTestRunner — Live-Test aller aktiven Strategien (M6)`.

### Task 4: View — 3 LIVE-Tabs, Sidebar-Legs, Runner-Autostart

**Files:** Modify `src/view/tabs/live.py` (Chart+Trade-Overlay), `src/view/webviewer_v3.py` (_MODE_TABS live=chart/analyse/trades, Sidebar-Legs für live, Router, Runner-Autostart); Create `src/view/tabs/live_analyse.py`, `src/view/tabs/live_trades.py`; Test: `tests/view/test_v3_live_tab.py` erweitern + `tests/view/test_v3_live_analyse.py`

**Kernpunkte:**
- Sidebar live: alle config-Strategien, nur Legs (`Name [TICKER]`), `active: false` ausgegraut (Style, kein Klick-Handler-Ausschluss nötig — Klick wählt trotzdem); Klick → v3-selected-strategy + Chart-Symbol-Wechsel (Store `v3-live-symbol-override` oder direktes Dropdown-Update via allow_duplicate).
- CHART: `_trade_overlay(fig, trades)` — Entry ▲/▼, Exit ✕, SL/TP-Linien; liest `results/live/<slug>/trades.parquet` des gewählten Legs.
- ANALYSE: Metrik-Karten + Equity/DD-Chart aus `live_metrics`/`live_equity_points`, Runner-Status aus status.json, Interval 5 s.
- TRADES: DataTable aller `results/live/*/trades.parquet`, neueste zuerst, Interval 5 s.
- Autostart in `_build_app()` hinter `live.enabled` (Default true, config-lesend über try/except; Test-Modus: kein Autostart wenn config fehlt/false); Instanz als Modul-Singleton mit Startup-Guard.

**Steps:** Failing Tests (Tab-Definitionen, Sidebar-Legs-Bau als pure Funktion `live_sidebar_legs(active_strategies=...)`, Analyse-Layout-Bausteine, Trades-Aggregation über mehrere Slugs) → implementieren → grün (inkl. bestehender v3-Tests) → Commit `feat(view): LIVE-Mode Tabs CHART/ANALYSE/TRADES + Sidebar-Legs + Runner-Autostart (M6)`.

### Task 5: Wallet-Status-Dropdown

**Files:** Modify `src/view/tabs/wallet.py`; Test `tests/view/test_strategy_status.py` erweitern

**Kernpunkte:** STATUS-Spalte der DataTable wird `presentation: dropdown` (Optionen = STRATEGY_STATUSES); Callback auf `data_timestamp`+`data` → Diff gegen State → `set_strategy_status(run_directory=latest, ...)`; Fehler → still (Log), Tabelle lädt beim nächsten Render die Wahrheit.

**Steps:** Failing Test (Dropdown-Spalte vorhanden; Status-Änderung ruft set_strategy_status — result_store gemockt) → implementieren → grün → Commit `feat(view): Strategie-Status per Dropdown in der Wallet setzen (M6)`.

### Task 6: M6-Verifikation

Volle Suite (`venv/bin/python -m pytest -q`), App-Build-Smoke-Test, kurzer manueller Hinweis an den User. Kein Commit nötig außer Fixes.

---

### Task 7 (M7): CPCV persistieren

**Files:** Modify `src/view/result_store.py` (save: validation["cpcv"]; load: cpcv mit Fallback None → StratView-Key `cpcv`), prüfen ob `data_prep`/AssetContext den Key `cpcv` bis zum View trägt (validator liefert `cpcv_result`; Mapping-Stelle finden und durchreichen); Test `tests/view/test_result_store_cpcv.py`

**Steps:** Failing Test (save_run mit view["cpcv"]=Fixture → load_run liefert cpcv; Alt-Run ohne Key → None) → implementieren → grün → Commit `feat(view): CPCV-Ergebnisse persistieren (M7)`.

### Task 8 (M7): `src/live/decay.py`

**Files:** Create `src/live/decay.py`; Test `tests/live/test_decay.py`

**Interfaces (Produces):**
- `expected_band(*, cpcv_result, quantiles=(0.05, 0.5, 0.95)) -> dict` — {trade_index: [...], q05: [...], q50: [...], q95: [...]} aus kumulierten PnL der oos_tlogs (auf gemeinsame min-Länge gekappt); None/leer → {}.
- `decay_status(*, live_trades, cpcv_result, window=20) -> dict` — status ∈ {ok, warn, fail, unknown}; fail wenn rollierende Trade-Sharpe der letzten window Live-Trades < 5%-Perzentil der oos_sharpe-Verteilung; warn wenn 0 < n < window Trades; unknown ohne cpcv/ohne Trades.

**Steps:** Failing Tests (Band-Perzentile aus 3 synthetischen OOS-Tradelogs; fail/ok/warn/unknown-Fälle) → implementieren → grün → Commit `feat(live): Decay-Wächter — CPCV-Erwartungsband + Sharpe-Schwelle (M7)`.

### Task 9 (M7): UI — Band im ANALYSE-Tab + LIVE-Gate-Header

**Files:** Modify `src/view/tabs/live_analyse.py` (Band-Overlay über Trade-Index; Hinweis ohne cpcv), `src/view/gates.py` (`compute_gate_status` Mode live: Chip je aktiver Strategie aus decay_status), `src/view/webviewer_v3.py` falls Gate-Header-Callback Daten braucht; Tests: `tests/view/test_gates.py` + `test_v3_live_analyse.py` erweitern

**Steps:** Failing Tests (compute_gate_status mode=live mit gemockten decay-Ergebnissen → Chips; Analyse-Layout mit/ohne cpcv) → implementieren → grün → Commit `feat(view): CPCV-Band im LIVE-ANALYSE-Tab + Decay-Gates (M7)`.

### Task 10: Abschluss

Volle Suite + Smoke-Test; Meilenstein-Memory M6 ✅/M7 ✅; Hinweis an User (Backtest mit cpcv.enabled nötig für Band).
