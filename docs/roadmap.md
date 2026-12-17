# QuantProjects — Roadmap

**Prioritäten (bindend):** Performance → Modularität → User Experience

---

## Performance Optimierungen

- [x] **Numba Portfolio-Filter** — `apply_signal_filter()` Python-Loop O(n×k) → `@njit` O(n×max_concurrent), NumPy-Slot-State statt Python-Objektliste
- [x] **Polars `_apply_max_trades_per_day`** — Python-Loop + `to_list()` → `cum_sum().over("date")` vektorisiert
- [x] **WFO/Pipeline Thread-Parallelisierung** (2026-07-17) — `ProcessPoolExecutor`/Fork (WFO tot in Produktion, auf macOS in der äußeren Pipeline komplett deaktiviert) → `ThreadPoolExecutor` auf beiden Ebenen (Strategien in `runner.py`, WFO-Splits in `walk_forward.py`), da Polars/Numba die GIL freigeben. Kern-Budget zwischen beiden Ebenen aufgeteilt, Thread-lokaler stdout-Capture ersetzt den Fork-only `sys.stdout=buf`-Trick, `volume_profile.py` Quick-Win (Spalten-Projektion vor `map_groups`). Verifiziert am echten 4-Strategien-Lauf mit vollem WFO (254s, kein Deadlock). Design-Spec `docs/superpowers/specs/2026-07-16-pipeline-parallelization-design.md`, Implementierungsplan `docs/superpowers/plans/2026-07-17-pipeline-thread-parallelization.md`, gemerged nach `main`

---

## Erledigt

- [x] MTFProcessor, Sequence Builder, trigger_long/short, Break-Even, MAE/MFE
- [x] Walk-Forward + Optuna, Monte Carlo, Dashboard (alle Tabs)
- [x] Binance aggTrades Pipeline — Tick-Parquets in data/
- [x] TickReader — on-the-fly Aggregation, delta-Spalte automatisch
- [x] Delta-Tools — real_buy, real_sell, cvd, orderflow
- [x] real_buy/real_sell in LondonBreakout — Delta-Confirmation bei Tick-Daten
- [x] Aufräumen — smc.py, execution/exit.py, parquet_reader.py gelöscht
- [x] Per-Strategie Session-Config — `session: null | "lo" | ["lo","ny"]` pro Strategie in config.yaml
- [x] Multi-Asset (P1) — Per-Asset Loop, strategy_configs, Asset-Dropdown
- [x] Trailing Stop (P3) — `trailing_stop(r)` via RiskManager, exit_reason=3
- [x] Partial-TP (P3) — `take_profit_partial(r, size)` via RiskManager, exit_reason=4
- [x] WFO Aggregierte Parameter-Empfehlung — Median der best_params über alle Splits im Dashboard
- [x] PARAMS-System — `Param(default, low, high, step, choices, is_lookback)`, MRO-Inheritance
- [x] NYSE ORB Strategie — Opening Range Breakout 14:30 UTC
- [x] Dashboard Redesign — 3 Tabs (OVERVIEW · TRADES · VALIDATION), absolute Equity-Kurve
- [x] Terminal-Output Redesign — DATA / SIGNALS→TRADES / EXITS / PERFORMANCE
- [x] Signal Builder (`src/signals/builder.py`) — Fluent API, alle Strategien umgebaut
- [x] Pipeline-Parallelisierung — Asset-Cache + ThreadPoolExecutor, jede Strategie in eigenem Thread
- [x] L3 Architektur — Asset/Session/Sequence in `src/signals/`, saubere Import-Pfade
- [x] Asset-Klasse (`src/signals/asset.py`) — universeller Accessor, kein pl.col() auf L4
- [x] Session-Klasse (`src/signals/session.py`) — Registry, first/prev, range_is_wide, idempotent
- [x] Sequence-Erweiterungen — `.or_()`, `.within_total()`, `at_least=` Parameter
- [x] `.on_timeframe()` auf Condition — HTF-Resolutions via group_by_dynamic + join_asof, kein prepare_features nötig
- [x] VWAP — `vwap_daily()`, `vwap_std`, Bänder via `Asset.vwap_upper_band()` / `vwap_lower_band()`
- [x] Volume Profile — `volume_profile_daily()`, prev_day_vah/val/poc, Session-Accessor
- [x] Z-Score / Statistische Bänder — `Asset.zscore()`, `zscore_upper/lower()`, `is_overextended_high/low()`, `is_ranging()`
- [x] Hurst-Exponent — `Asset.hurst()`, `trending()`, `mean_reverting()` — inline, kein prepare_features
- [x] SwingDetector — `compute()` / `compute_context()`, kausal korrekt, `Asset.swept_high/low()`, `Asset.swing_sl()`
- [x] SlippageModel — flat / linear_impact / sqrt_impact (Almgren-Chriss), konfigurierbar in config.yaml
- [x] RiskManager — `configure_risk()` Hook, chainbare Methoden: break_even, trailing, partial_tp, stagnation_exit, adverse_delta_exit, risk_cap, kelly_fraction
- [x] Stagnation Exit (exit_reason=5) — N Kerzen Close gegen Trade → Force-Exit
- [x] Delta Adverse Exit (exit_reason=6) — N Kerzen Order-Flow gegen Trade → Force-Exit
- [x] Pareto-Optimierung — multi-criteria Optuna (Sharpe + Calmar), `pareto_select` konfigurierbar
- [x] Parameter-Sensitivität — OAT-Scan, Heatmap, Cliff-Edge-Erkennung + auto_refine
- [x] Absorptions-Conditions — `Asset.absorbed_sellers()` / `absorbed_buyers()`
- [x] CVD-Conditions — `Asset.cvd_rising()` / `cvd_falling()`
- [x] Cross-Asset Conditions — `Asset.aligned_bullish_with()` / `aligned_bearish_with()`
- [x] Pipeline-Architektur — `src/core/pipeline/` (runner, config, context, formatter, loader, validator)
- [x] Logging-System — `src/core/log.py`: 3 rotierende Log-Dateien (pipeline/errors/strategy), idempotentes Setup, flächendeckend in allen Pipeline-Modulen
- [x] Error-Handling — `StrategyLoadError`, `AssetLoadError`, `ValidationError` in `src/core/errors.py`; `_build_strategies()` fängt defekte Strategien und überspringt sie mit klarer Meldung
- [x] Config-Validation — `_validate_config()` in `src/config/config.py`: Pflicht-Keys, balance/risk_percent-Wertebereiche, splits >= 2 — wirft `PipelineConfigError` vor Pipeline-Start
- [x] JIT-Guards — `run_simulation()` in `src/simulation/executor.py`: Vorab-Validierung aller Inputs (leere Arrays, Längenkonsistenz, NaN/Inf, Wertebereiche) vor dem JIT-Aufruf
- [x] WFO-Fehlerbehandlung — `_run_strategy_task()` fängt Subprocess-Crashes, leeres `split_stats` Guard, Warnung bei 0 OOS-Trades
- [x] Tests — `test_config.py` (23), `test_simulator_validation.py` (21), `test_cache.py` (23) — alle 67 grün
- [x] L2-Cache — Parquet-Cache mit konfigurierbarem GB-Budget (`cache.l2_max_gb`)
- [x] BTC/ETH Divergenz-Strategie — Cross-Asset, Sequence, Swing-basiert
- [x] ZScore Mean Reversion Strategie
- [x] AAA Trade Strategie — Volume Profile + VWAP
- [x] CPCV — Combinatorial Purged Cross-Validation (Lopez de Prado AFML Kap. 12): C(N,k) OOS-Kombinationen, OOS-Sharpe-Verteilung, P(Sharpe>0), Perzentil-Band, kombiniertes OOS-Trade-Log, Violin-Chart im Dashboard
- [x] Portfolio Validator — kombinierte Portfolio-Level-Evaluation nach allen Strategie-Runs: Sharpe/Sortino/MaxDD/Calmar, paarweise Korrelationsmatrix, Diversification Ratio, MC-Bänder, erweiterter PORTFOLIO-Tab
- [x] Dynamic Allocation Completion — `use_wfo_allocation` transferiert WFO-OOS-Sharpe als Allokator-Gewichte, `correlation_blocking_enabled` aktiviert Live-Korrelations-Gate via `_corr_block_gate`, `ResultFormatter.print_allocation_report()` gibt Sharpe/Vol/Gewicht/Kapital pro Strategie im Terminal aus
- [x] View-Refactor (2026-07-09) — `src/view/registry.py`/`serve.py`/`data_prep.py`/`theme.py` extrahiert, `StratView` TypedDict als Vertrag, v1 eingefroren (Registry + serve only), Architektur-Doku in `docs/view_architecture.md`
- [x] Dashboard-Meilensteine M1–M7 (2026-07-11 bis 2026-07-13) — Trichter RESEARCH→DEV→PORTFOLIO→LIVE im v3-Dashboard: Trade-Chart-Panel (M1), Artefakt-Persistenz inkl. candles.parquet (M2), Gate-Header (M3), COMPARE→WALLET-Merge (M3.5), Strategie-Status/Promotion (M4), LIVE-Mode Stufe 1 mit BinanceFeed (M5), Live-Test-Runner + Live-Trade-Statistiken (M6), Decay-Wächter mit CPCV-Erwartungsband (M7)
- [x] Run aus der UI — Backtest-Start mit Status-Polling, Artefakt-Reload nach Abschluss (siehe `docs/view_architecture.md`)
- [x] **Research-Scanner v2** (2026-07-17) — deklarative L4-YAML-Templates (`signals/templates/`) ersetzen die hartcodierten Feature-Sets; Netto-EV nach Kosten statt Brutto, Moving-Block-Bootstrap statt naivem t-Test, Zeitsplit-Stabilität, BH-FDR über den ganzen Sweep, Long+Short automatisch. Eigene Datenauswahl im Tab (Asset/Zeitraum/Interval via QuickBacktest) statt Abhängigkeit vom letzten Backtest-Run. Design-Spec `docs/superpowers/specs/2026-07-16-research-scanner-v2-design.md`, Plan `docs/superpowers/plans/2026-07-16-research-scanner-v2.md`
- [x] Block-Bootstrap (Math-Roadmap) — `src/core/math/bootstrap.py`, im Zuge Scanner v2 gebaut (2026-07)
- [x] Research-Tab v2 Feinschliff — RESEARCH-Sidebar gruppiert Signal-Karten jetzt nach Phase (mit "ALLE"-Filter) statt Flat-Liste; `resolve_sidebar_click()` bekam ein optionales `is_selected`-Callback, damit ein Klick auf den bereits gewählten Sidebar-Eintrag abwählt (verdrahtet in LIVE-Leg-Auswahl); diverse Fixes an Template-Rendering/Scanner/Registry-Layout in `src/view/tabs/research.py`
- [x] Strategie-Ranking + paper↔deployed Auto-Promotion — `rolling_window_stats()` (`src/live/decay.py`) liefert PnL/Win-Rate/Sharpe der Live-Paper-Trades der letzten `gates.deployment_transition.window_days` Tage; `recommend_promotion()` (`src/view/gates.py`) empfiehlt/wendet paper↔deployed anhand dieser rollierenden Performance an (PnL/Win-Rate/Sharpe müssen für Promotion alle passen, Demotion sobald eins reißt; `auto_apply`-Config), Backtest-Promotion candidate→validated→paper bleibt reine Empfehlung; RANK-Spalte in der Wallet-Strategietabelle (`src/view/tabs/wallet.py`) sortiert nach rollierender Live-Sharpe (Fallback: Backtest-Sharpe). Wallet-Tabelle bekam ein `BT `-Präfix auf SHARPE/WIN RATE %/PF/MAX DD %/NET PNL/TRADES, um klarzustellen, dass das immer Backtest-Metriken sind (auch bei `deployed`); der ANALYSE-Tab im LIVE-Modus bekam eine eigene read-only Strategie-Vergleichstabelle (`src/view/tabs/live_analyse.py::_strategy_rows()`) mit STATUS/EMPFEHLUNG/RANK + LIVE PNL/WIN RATE/SHARPE/TRADES aus derselben rollierenden Fenster-Logik, ohne Auto-Write (Schreibpfad bleibt allein in `wallet.py`); neuer fünfter Trichter-Modus DEPLOYED (`src/view/webviewer_v3.py`, `_MODE_TABS["deployed"]`) als reiner Vision-Platzhalter (SCS-`branding_placeholder()`) für die letzte Lifecycle-Stufe nach LIVE, noch ohne Börsenanbindung
- [x] Sidebar-Vereinheitlichung über alle vier v3-Modi (DEV/RESEARCH/LIVE/PORTFOLIO) — neue geteilte Bausteine in `src/view/chart_builder.py`: `sidebar_header_button()` (klickbarer Header im Section-Label-Stil, ersetzt die Sonderfarbe des WALLET-Eintrags), `sidebar_status_dot()`/`SIDEBAR_STATUS_COLORS` (6px-Statuspunkt vor Strategie-Zeilen, Palette wie Wallet-Tabelle), `SIDEBAR_STATUS_SORT_RANK` (deployed zuerst) und `strategy_status_by_base_name()` (Status-Lookup über Basisnamen für Stellen ohne StratView-Zugriff, z.B. LIVE-Legs). PORTFOLIO-Sidebar sortiert jetzt nach Lebenszyklus-Status, RESEARCH-Phasen-Header nutzen `sidebar_section_label()` statt eigenem Inline-Style, LIVE-Legs sind nach Asset-Ticker sortiert und zeigen einen Status-Punkt („LIVE-TEST · LEGS · NACH ASSET"); Bugfix in `_toggle_sidebar_folder()` (`webviewer_v3.py`), das den Status-Punkt beim ersten Auf-/Zuklappen eines Ordners überschrieben hat
- [x] Kontext-sensitive Code-Vervollständigung im DEV-Editor (2026-09-17) — `enableLiveAutocompletion=True` auf `v3-ace-editor` (`src/view/tabs/editor.py`); `src/view/tooling/completions.py` introspektiert die 6 L3-DSL-Klassen (`Asset`/`Session`/`Sequence`/`Signal`/`RiskProfile`/`Condition`) via `inspect` zu `completions.json` (generiert beim Server-Start, nicht committet), `src/view/tooling/editor_snippets.py` liefert handgepflegte Boilerplate-Snippets (PARAMS-Block, `entry_rules()`-Grundgerüst, `configure_risk()`-Vorlage); `src/view/assets/completer.js` (Ace Custom Completer) trackt lokale Variablen und löst Methodenketten über Rückgabetypen auf, um nur die am Empfängertyp gültigen Vorschläge zu zeigen. Design-Spec `docs/superpowers/specs/2026-09-17-editor-autocomplete-design.md`, Plan `docs/superpowers/plans/2026-09-17-editor-autocomplete.md`, Architektur-Doku `docs/view_architecture.md`. Bekannte Lücke: Rückgabetypen wie `AssetHTF`/`LevelExpr`/`CandleReferenceAccessor` sind nicht introspektiert, Ketten dahinter liefern noch keine Vorschläge (Folgearbeit)
- [x] SimParams-Container (2026-09-18) — `SimParams`-Dataclass (`src/simulation/executor.py`, neben `SimInput`) ersetzt das lose `**risk_params`-Dict im `run_simulation()`-Aufruf; `RiskManager.build_sim_params(df, force_exit_arr)` löst `to_jit_params()`/`compute_risk_signals()` ab und liest alle Skalare typisiert direkt aus `sizer`/`exits`/`exits._scalping` statt über String-Dict-Keys, `PositionSizer.to_dict()`/`ExitRules.to_dict()`/`ScalpingConfig.to_jit_scalars()` entfernt. `jit_simulator()` selbst unverändert — kein Performance-Effekt, reiner Typsicherheits-Refactor (Tippfehler in Parameternamen jetzt IDE-sichtbar statt erst zur Laufzeit). Einzige Callsite `src/core/engine/backtest.py` angepasst; Tests in `tests/test_scalping_risk.py` auf `build_sim_params()`/`SimParams`-Felder umgestellt, volle Suite (1270 Tests) grün
- [x] DuckDB Parquet-Loading geprüft, verworfen (2026-09-18) — Ursprünglicher Punkt war veraltet: L0/L1 laufen längst über den Arrow-IPC-Monatscache (`FeatureStore`, `pl.read_ipc()`), Parquet wird nur bei Cache-Miss überhaupt angefasst; WFO-Splits (`walk_forward.py::_filter_df`) filtern ein bereits geladenes In-Memory-DataFrame, kein I/O beteiligt. Spike-Messung auf echten Daten (`data/BTCUSDT/2021-06.parquet`, 103M Tick-Zeilen, Monats-Aggregation zu 1m-OHLCV wie in `TickReader._load_ticks_single()`): Polars 1.08s, DuckDB 1.03s — kein relevanter Unterschied. Kein Umbau nötig
- [x] t_int-Overflow-Bugfix in `build_sim_params()` (2026-09-18) — `src/risk/manager.py`: Session-End-Erkennung für `close_at_session_end()` castete `dt.hour()/minute()/second()` nicht auf Int32 vor der Multiplikation, Polars promotet das Produkt nur zu Int16 → Overflow ab 09:06:08 UTC. Für die "lo"-Session (endet 16:30 = 59400s, über Int16-Max) crashte der Aufruf bisher mit `OverflowError`. Fix analog zu `src/data/reader.py` (expliziter `.cast(pl.Int32)`), Regressionstest über die 09:06-Grenze mit echter London-Session. Gefunden bei der Modularitäts-Audit-Re-Verifikation
- [x] `WalkForwardOrchestrator.run()` in vier Phasen aufgeteilt (2026-09-18) — war ~214 Zeilen, machte Splits vorbereiten/Tasks ausführen/Ergebnisse aggregieren/Report bauen inline. Extrahiert in `_prepare_splits()`, `_execute_tasks()`, `_aggregate_split_results()`, `_combine_oos_trade_logs()` — reine Extraktion, `run()` jetzt ~76 Zeilen reine Koordination. Letzter offener Punkt der Modularitäts-Audit-Re-Verifikation vom selben Tag; `_run_strategy_task()` bewusst unangetastet gelassen (bereits eigenständige Thread-sichere Modul-Funktion)

---

## Offen

### P3 — Regime & Portfolio-Mathematik

- [ ] Wasserstein-K-Means Regime-Clustering — Alternative/Ergänzung zum bereits vorhandenen HMM-Regime-Filter (`asset.hmm_bull/bear/neutral()`, `src/indicators/regime_hmm.py`): clustert Verteilungen von Return-Fenstern per Optimal-Transport-Distanz statt Momenten (Mean/Vol), dadurch robuster bei Tail-/Sprungereignissen (auf Merton-Jump-Testdaten ~99% vs. ~75% Accuracy für momentbasiertes K-Means). Referenz: Horvath/Issa/Muguruza 2021 (arXiv:2110.11848), Reproduktion in github.com/mirkovicdev/CLUSTERING-MARKET-REGIMES
- [ ] Kardinalitäts-Constraint für Portfolio-Allocation — MIQP-Erweiterung der Sharpe/inverse-vol-Gewichtung (Portfolio Validator) auf max. K aktive Strategien statt Vollallokation über alle DEPLOYED-Strategien; macht aus dem konvexen Allokations-Problem ein kombinatorisches. Referenz: github.com/mirkovicdev/Cardinality-Constrained-Portfolio-Optimization

### P4 — Strukturelle Market-Tools

- [ ] Order Blocks (OB) — `ob_1min(lf)`, `ob_zones(lf)` analog zu FVG
- [ ] `choch_bull/bear(lookback)` — Change of Character
- [ ] BOS (Break of Structure) — Bruch eines bestätigten Swing Highs/Lows

### P5 — Traditionelle Märkte (Zukunft, noch nicht aktiv)

- [ ] `src/data/equity_ingest.py` — OHLCV von Polygon/yfinance/Alpaca → Parquet
- [ ] Delta-Tools graceful degradation ohne Bid/Ask-Split

> Architektur ist bereits kompatibel (TickReader erkennt OHLCV-Schema). Nur Ingestion fehlt.
