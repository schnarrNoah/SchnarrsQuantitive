# View-Architektur

Wie die Dashboard-Versionen (v2/v3) aufgebaut sind, was sie teilen,
und wie man eine neue Version anlegt.

## Datenvertrag

```
Pipeline (runner.py)
  └─ ResultChannel.snapshot() → list[AssetContext]
       ticker, strategy_name, final_df (Polars), strategy,
       wfo_result, mc_result, sensitivity_result, regime_result,
       multi_asset_result, leg_validations
            │
            ▼
  data_prep.collect_strats(contexts) → list[StratView]
       22 Keys, dokumentiert als TypedDict in src/view/data_prep.py:
       name, role, pnl_key, sharpe, win_rate, pf, max_dd, net_pnl,
       n_trades, eq_ds, t_ds, eq_df, tlog, wfo, mc, regime, kpis, tm,
       final_df, raw_t, trade_contexts, fingerprint
            │
            ▼
  Renderer: ChartBuilder (v2+v3), tabs/* (v3)
```

Multi-Asset-Strategien expandiert `collect_strats()` automatisch in
N Leg-Einträge (`role="leg"`) + 1 Portfolio-Eintrag (`role="portfolio"`).
Der Vertrag ist durch `tests/view/test_data_prep.py` abgesichert —
wer einen Key ändert, ändert bewusst diesen Test mit.

## Geteilte Bausteine

| Modul | Zweck |
|---|---|
| `src/view/interfaces.py` | `VisualizerBackend(ABC)` — Konstruktor nimmt `channel`, `show()` startet |
| `src/view/registry.py` | Version-String → Backend-Klasse (lazy), Auswahl via `config.yaml: dashboard:` |
| `src/view/data_prep.py` | `collect_strats()` / `make_strat_dict()` → StratView-Dicts |
| `src/view/serve.py` | Freier Port, Browser-Start, `layout.html`-Index, `app.run` |
| `src/view/theme.py` | Alle Farb-/Font-Konstanten + Plotly-Style-Helfer |
| `src/view/metrics.py` | KPI-Berechnung (Sharpe, Drawdown, Trade-Metriken) |
| `src/view/chart_builder.py` | Sidebar + Analyse/Trades/Compare-Inhalte (v2 + v3) |

**Regel:** Keine lokalen Kopien von Design-Konstanten — immer aus
`theme.py` importieren (Alias-Form `C_BG as _C_BG` ist okay). Neue
UI-Farbe? Erst in `theme.py` anlegen.

### Sidebar-Bausteine (einheitlich über alle vier v3-Modi)

`chart_builder.py` stellt neben `SIDEBAR_ITEM_STYLE` und
`sidebar_section_label()` (nicht-klickbarer Abschnitts-Header) weitere
geteilte Bausteine bereit, die DEV/RESEARCH/LIVE/PORTFOLIO optisch
vereinheitlichen:

- **`sidebar_header_with_add(text, *, button_id, title=None)`** —
  Abschnitts-Header im selben visuellen Stil wie `sidebar_section_label()`
  (Border-Bottom, Farbe, Letter-Spacing), plus rechtsbündigem "+"-Button zum
  Anlegen eines neuen Eintrags (DEV: Strategie-Datei, RESEARCH: Hypothese).
  Ersetzt das frühere `sidebar_header_button()` (entfernt, war ein
  klickbarer Header ohne "+"; diente u.a. der Sonderoptik des
  WALLET-Eintrags) sowie die früheren eigenständigen Vollbreite-"+"-Buttons,
  die vorher oberhalb der jeweiligen Section-Labels standen — jetzt eine
  einzige zusammengelegte Header-Zeile.
- **`SIDEBAR_STATUS_COLORS`** — Farbe je Lebenszyklus-Stufe, alle neun
  Stufen von `gates.LIFECYCLE_STAGES` (siehe `docs/strategy_lifecycle.md`):
  `idea`=blau, `scanning`=türkis, `validated_signal`=lila, `coded`=gold,
  `candidate`=grau, `validated`=gelb, `paper`=orange, `deployed`=grün,
  `retired`=grau, unbekannt/`None`=grau — jede Stufe hat eine eigene, von
  allen anderen unterscheidbare Farbe. Bewusst ohne Kopplung an
  `gates.STRATEGY_STATUSES`/`LIFECYCLE_STAGES` selbst — nur ein String-Key,
  `gates.py` entscheidet nur *welche* Stufe zutrifft, nicht wie sie aussieht.
  Wird nicht mehr als Farbpunkt vor Sidebar-Zeilen gerendert
  (`sidebar_status_dot()` wurde ersatzlos entfernt) — die verbleibenden
  Verwendungen sind die Sortierung (`SIDEBAR_STATUS_SORT_RANK`, s.u.) und die
  Rahmenfarbe von Strategie-Karten im LIFECYCLE-Board
  (`tabs/lifecycle.py::_render_strategy_entry`).
- **`SIDEBAR_STATUS_SORT_RANK`** — Sortier-Rang „am weitesten fortgeschritten
  zuerst" über alle neun Stufen (`deployed`=0 … `idea`=7), `retired`=8 immer
  zuletzt. Bestimmt die Gruppenreihenfolge in `ChartBuilder.build_sidebar()`.

Verwendung je Modus:

- **PORTFOLIO** (`ChartBuilder.build_sidebar()`): WALLET ist ein ganz
  normaler Sidebar-Eintrag (`html.Button` mit `SIDEBAR_ITEM_STYLE`, keine
  Sonderoptik) — nur an erster Stelle der Liste (`show_wallet_button=True`).
  Strategie-Einträge (Einzel- und Ordner-Header bei Multi-Leg-Strategien)
  sind reine Textlabels ohne Status-Punkt-Präfix. Sortierung: nach
  `SIDEBAR_STATUS_SORT_RANK` (deployed zuerst), dann alphabetisch.
- **RESEARCH**: `hypothesis_sidebar_header()` (`src/view/tabs/research.py`)
  liefert den „HYPOTHESEN"-Header via `sidebar_header_with_add()` plus das
  NEUE-HYPOTHESE-Modal — Hypothesen entstehen hier (Toggle-/Save-Callbacks in
  `register_research_callbacks()`), nicht mehr im LIFECYCLE-Board (siehe
  unten: das Board ist reine Übersicht und legt nichts an). Darunter die
  Hypothesen-Auswahl (Sidebar-Buttons filtern/befüllen SCANNER + REGISTRY,
  siehe `docs/strategy_lifecycle.md`), gruppiert nach live abgeleiteter
  Lifecycle-Stufe (`gates.compute_lifecycle_stage()`, Stufen-Header z.B.
  „VALIDATED SIGNAL") statt einer gespeicherten Phase —
  `sidebar_section_label()` statt eines eigenen Inline-Styles. Kein
  separater „ALLE"-Eintrag: eine bereits gewählte Karte erneut anklicken
  wählt sie ab (Filter zurück auf ungefiltert) — dasselbe `is_selected`-
  Prinzip aus `sidebar_nav.py::resolve_sidebar_click` wie bei
  PORTFOLIO-Strategien. Das vollständige Board (inkl. bereits gecodeter/
  gelaufener Strategien) lebt seit dem vereinheitlichten Lifecycle-Modell im
  eigenen LIFECYCLE-Modus, nicht mehr als RESEARCH-Sub-Tab (siehe unten).
- **LIVE**: Legs sind nach Asset-Ticker sortiert (dann Strategiename),
  Section-Label lautet „LIVE-TEST · LEGS · NACH ASSET". Jedes Leg zeigt nur
  Klartext (`{Strategie} [{Ticker}]`), kein Status-Punkt mehr
  (`strategy_status_by_base_name()` wurde ersatzlos entfernt).
- **DEV**: `sidebar_header_with_add()` für den „STRATEGIES"-Header (ersetzt
  den früheren separaten Vollbreite-„+ NEUE STRATEGIE"-Button oberhalb eines
  eigenen „STRATEGIES"-Labels). Kein Status-Punkt — Dateien haben keinen
  Lebenszyklus-Status.
- **DEPLOYED**: reiner Platzhalter-Text, keine Sidebar-Items.

## Neue Version anlegen (v5-Rezept)

1. **Klasse** `src/view/webviewer_v5.py`:

   ```python
   from src.view.interfaces import VisualizerBackend
   from src.view.data_prep import collect_strats
   from src.view.serve import load_index_string, serve
   from src.view.theme import C_BG, C_TEXT, FONT

   class VisualizerV5(VisualizerBackend):
       def show(self) -> None:
           strats = collect_strats(self._channel.snapshot())
           app = ...   # eigenes Dash-Layout + Callbacks
           load_index_string(app)  # PFLICHT: SCS-Branding-Header (layout.html)
           serve(app, label="Dashboard V5")
   ```

   **PFLICHT — nicht weglassen:** `load_index_string(app)` direkt nach dem
   Erzeugen der Dash-App. Das lädt `src/view/layout.html` mit dem
   SCS-Header (brand-title »SCS«, Titel »Schnarr Capital Systems«,
   Connection-Dot). Dieser Schritt wurde bei v3 anfangs vergessen —
   das SCS-Branding fehlte dadurch komplett.

2. **Registrieren** in `src/view/registry.py`:

   ```python
   def _load_v5():
       from src.view.webviewer_v5 import VisualizerV5
       return VisualizerV5

   _BACKENDS["v5"] = _load_v5
   ```

3. **Aktivieren:** `config.yaml → dashboard: v5`.

Das ist alles — Datenaufbereitung, Port/Browser-Boot und Theme kommen
aus den geteilten Modulen. Ein minimales Experiment (nur eine
Equity-Kurve) ist damit in < 100 Zeilen machbar. Unbekannte Versionen
in der Config schlagen hart fehl (ValueError mit Liste der verfügbaren
Versionen) — kein stiller Fallback.

Für Wegwerf-Experimente ohne Registry-Eintrag: `register_backend()`
zur Laufzeit aufrufen (z.B. aus einem Notebook).

## Versionsstatus

| Version | Status | Beschreibung |
|---|---|---|
| v2 (`webviewer_v2.py`) | aktiv | Diagnose-First-Dashboard; Layout + App-Start, Rendering in `chart_builder.py`, Callbacks in `callbacks.py` |
| v3 (`webviewer_v3.py`) | aktiv | Multi-Mode im Trichter RESEARCH → DEV → PORTFOLIO → LIVE → DEPLOYED, plus modusübergreifender LIFECYCLE-Tab (siehe unten), mit Flask-APIs (`src/view/api/`) und Tab-Modulen (`src/view/tabs/`); PORTFOLIO öffnet standardmäßig den WALLET-Tab (`tabs/wallet.py`, ehemals Dashboard v4); DEPLOYED ist reiner Vision-Platzhalter ohne Börsenanbindung; Artefakt-Modus (kein Channel) lädt den letzten Run via `result_store` |

Pro Prozess läuft genau ein Backend (`runner.visualize()`), daher sind
Dash-Callback-IDs zwischen Versionen kein Konflikt.

### Artefakt-Modus (v3)

`VisualizerV3(channel=None, *, run_directory=None)` kann ohne Pipeline-Lauf
starten: fehlt der Channel, lädt `_build_app()` den letzten Run aus
`results/` (`result_store.latest_run_directory()` + `load_run()`), oder den
via `run_directory` explizit übergebenen. Geladene StratViews haben
`final_df=None` — `_prepare()`'s `set_scan_data()`-Aufruf wird für diesen
Fall übersprungen (Scanner meldet "No DataFrame loaded"), die restlichen
v3-Codepfade (ChartBuilder, `tabs/analyse|trades|compare`) griffen nie auf
`final_df` zu und brauchten keine Anpassung. Kein Run vorhanden → App
startet mit leerem `_strats` (bestehende "(no data)"-Zustände greifen).
`python -m src.Quant view` nutzt diesen Pfad (`VisualizerV3(run_directory=None)`).

### Wallet-Tab (v3, ehemals v4)

Der WALLET-Tab (`src/view/tabs/wallet.py`) ist erster Tab und Default des
PORTFOLIO-Modus: Gesamt-Equity, KPI-Leiste (echte flache
`portfolio_sharpe`/`portfolio_max_dd`-Overrides aus der Portfolio-Validation,
lokale Aggregate mit "Ø "-Label), überlagerte Equity-Kurven, Allokation,
Strategie- und Trades-Tabelle. Er braucht nur `eq_ds`/`t_ds` und Skalare
(nie `final_df`) und rendert daher auch im Artefakt-Modus sofort. Die
Manifest-Daten (Config-Balance, Portfolio-Validation) hält
`VisualizerV3._manifest` — im Artefakt-Modus aus `manifest.json`
(`load_manifest`), im Channel-Modus aus dem Config-Snapshot +
`channel.portfolio_validation` (dieselben Quellen wie `_save_run_artifacts`).

Die Strategie-Tabelle (`_strategy_table()`) hat neben STATUS (editierbares
Dropdown, schreibt via `apply_status_change()` → `result_store.
set_strategy_status()`) und EMPFEHLUNG (`recommend_promotion()`,
`src/view/gates.py`) eine RANK-Spalte: Score = rollierende Live-Paper-
Sharpe (`_rolling_by_strategy()` → `collect_live_rolling()` →
`src/live/decay.py::rolling_window_stats()`) sobald genug Live-Trades im
`gates.deployment_transition.window_days`-Fenster vorliegen (Default-
Sortierung der Tabelle), sonst Backtest-Sharpe als Fallback. Für Strategien
im Status `paper`/`deployed` schreibt die Tabelle eine paper↔deployed-
Empfehlung bei `gates.deployment_transition.auto_apply: true` automatisch
über denselben `_persist_status()`-Pfad wie das manuelle Dropdown —
sichtbar als „⚡ AUTO → …“ statt „→ …“ in der EMPFEHLUNG-Spalte. Promotion
`paper → deployed` prüft alle drei Rolling-Kriterien (PnL, Win-Rate,
Sharpe), Demotion `deployed → paper` greift sobald eins reißt.
`candidate → validated → paper` bleibt reine Empfehlung ohne Auto-Write.

Die sechs numerischen Spalten (SHARPE, WIN RATE %, PF, MAX DD %, NET PNL,
TRADES) tragen ein `BT `-Präfix (`BT SHARPE`, `BT WIN RATE %`, `BT PF`,
`BT MAX DD %`, `BT NET PNL`, `BT TRADES`) — Klarstellung, dass das immer
Backtest-Metriken sind, unabhängig vom Lebenszyklus-Status. Auch bei
`deployed`-Strategien zeigt die Wallet-Zeile nur den Backtest-Wert, nicht
die aktuelle Live-Performance; die steht separat im LIVE-Modus (siehe
unten).

### Live-Modus — Strategie-Tabelle im ANALYSE-Tab (v3)

Der ANALYSE-Tab im LIVE-Modus (`src/view/tabs/live_analyse.py`) zeigt neben
den bereits bestehenden aggregierten Metriken/Equity/CPCV-Erwartungsband
über alle Paper-Strategien zusätzlich eine `dash_table.DataTable`
(`id="v3-live-strategy-table"`) mit Spalten STRATEGIE/STATUS/EMPFEHLUNG/
RANK/LIVE PNL/LIVE WIN RATE %/LIVE SHARPE/TRADES — pro Strategie die
rollierende Live-Fenster-Performance (`_strategy_rows()` →
`src/live/decay.py::rolling_window_stats()`, gleiches Fenster wie
`gates.deployment_transition`) statt Backtest-Werten. Default-Sortierung
nach RANK absteigend, wie in der Wallet-Tabelle. `_strategy_rows()` nutzt
dieselben `recommend_promotion()`/`resolve_gate_targets()` aus
`src/view/gates.py` wie die Wallet-Tabelle, ist aber **read-only** — kein
Auto-Write. Der einzige Schreibpfad für paper↔deployed bleibt
`_persist_status()` in `src/view/tabs/wallet.py`, damit es nur eine
Schreibstelle gibt.

### DEPLOYED-Modus (v3, Platzhalter)

Fünfter und letzter Trichter-Modus nach LIVE (`_MODE_TABS["deployed"] =
[("OVERVIEW", "overview")]`, Mode-Button `v3-mode-deployed`). Die Sidebar
zeigt nur einen statischen Hinweistext ("Noch keine Börsenanbindung —
DEPLOYED ist die geplante letzte Trichter-Stufe."), der OVERVIEW-Tab
rendert den SCS-`branding_placeholder()` mit einer Vision-Message
("DEPLOYED — geplant: Strategien mit Status DEPLOYED laufen hier künftig
mit echtem Kapital, sobald eine Börsenanbindung existiert."). Reiner
Platzhalter — keine Börsenanbindung, keine Funktionalität, dient nur als
sichtbarer Platz in der Navigation für die letzte Lifecycle-Stufe.

### LIFECYCLE-Modus (v3)

Modusübergreifende Ansicht, bewusst kein weiterer Trichter-Schritt (kein
„→"-Pfeil davor im Banner, eigener Mode-Button `v3-mode-lifecycle` mit
Abstand statt Funnel-Anschluss) — siehe `docs/strategy_lifecycle.md` für
das Datenmodell. `_MODE_TABS["lifecycle"] = [("BOARD", "board")]`,
Home-Tab `board`. `lifecycle_layout()` (`src/view/tabs/lifecycle.py`)
rendert ein Board mit `gates.LIFECYCLE_STAGES` als Spalten: offene
Hypothese-Karten aus `signals/board.json` (Stufen `idea`…`coded`) und
bereits gelaufene Strategien aus `strats` (Stufen `candidate`…`retired`)
nebeneinander, verknüpft über `hypothesis_id`. Ersetzt den früheren
Kanban-Sub-Tab von RESEARCH (`kanban_layout()` in `research.py`, entfernt) —
RESEARCH selbst behält nur noch SCANNER + REGISTRY. Die Sidebar zeigt nur
einen statischen Hinweistext, keine eigene Filterung (das Board zeigt
ohnehin alles auf einen Blick). `lifecycle_layout()` ist bewusst reine
Übersicht — kein „+ NEUE HYPOTHESE"-Button und kein Anlege-Modal mehr (beides
in die RESEARCH-Sidebar verschoben, siehe `hypothesis_sidebar_header()`
oben): RESEARCH ist der Funnel-Einstieg, wo Hypothesen entstehen, LIFECYCLE
zeigt nur noch alle Stufen nebeneinander an. Einzige verbleibende manuelle
Aktion hier ist „🗑 Verwerfen" (`_retire_card()`) plus die
Löschen-Bestätigung; `register_lifecycle_callbacks()` registriert keine
Anlege-Callbacks mehr.

### Run aus der UI (v3)

Der RUN-Trigger sitzt nicht mehr im Banner, sondern in DEV → CONFIG,
zusammengelegt mit dem Speichern-Button: „💾 SPEICHERN & RUN"
(`v3-cfg-save-btn`, `src/view/tabs/config_tab.py`). Ein Klick schreibt im
selben Callback (`save_config_and_run()`) zuerst config.yaml
(`write_config()`) und ruft danach `trigger_backtest()`
(`src/view/api/backtest_api.py`) direkt auf — kein HTTP-Self-Call, das würde
den fest verdrahteten Dash-Port treffen. `trigger_backtest()` startet
`[sys.executable, "-m", "src.Quant", "--headless"]` als Subprozess (kein
Compute im Dash-Prozess); `--headless` sorgt dafür, dass `run_pipeline()`
mit `pipe.run(open_dashboard=False)` läuft — `_save_run_artifacts()` läuft
wie gewohnt, `self.visualize()` wird übersprungen, damit kein zweiter
Dash-Server hochkommt. Läuft bereits ein Backtest, zeigt der Callback nur
„Läuft bereits (PID …)" an, ohne den Poll-Zustand anzufassen — ein zweiter
Klick während eines laufenden Runs darf `v3-run-active` nicht auf den
ursprünglichen Lauf zurücksetzen.

Die Rückmeldung (PID/Fortschritt/Fertig/Fehler) erscheint als
`html.Div(id="v3-run-status")` unter dem Speichern-Status-Text im
CONFIG-Tab, nicht mehr im Banner. `dcc.Interval(id="v3-run-poll")` und
`dcc.Store(id="v3-run-active")` bleiben top-level Stores in
`webviewer_v3.py::_layout()`. Der Poll-Callback (`_run_poll`, weiterhin in
`webviewer_v3.py` — er braucht Zugriff auf `self._reload_latest_run`/
`layout_cache`) ist unverändert: er pollt `backtest_status()` (liefert
zusätzlich `returncode`); solange `running` True ist, aktualisiert er nur
den Statustext. Ist der Subprozess fertig, prüft er `returncode`: bei
Fehlschlag zeigt er "Fehlgeschlagen (Exit N)", sonst ruft er
`VisualizerV3._reload_latest_run()` auf. Diese Methode lädt den neuesten Run
aus `results/` und mutiert
`self._strats` / `self._manifest` IN PLACE (`dict.clear()` + `dict.update()`)
— die in `_register_callbacks()` registrierten Callbacks halten Closure-
Referenzen auf genau diese Objekte, ein Neuzuweisen würde sie auf veralteten
Daten stehen lassen. Danach leert der Poll-Callback `layout_cache` und
schreibt den aktuell aktiven Tab erneut in `v3-active-tab`, was den
bestehenden Render-Callback mit leerem Cache neu bauen lässt. Der Reload
funktioniert in beiden Modi (Artefakt- und Channel-Modus) — nach einem
UI-Run existieren die frischen Daten ohnehin nur auf der Platte.

### DEV-Editor: Kontext-sensitive Autocompletion (v3)

Der DEV-Tab-Editor (`v3-ace-editor`, `src/view/tabs/editor.py`) ist ein
`dash_ace.DashAceEditor` mit `enableLiveAutocompletion=True` (vorher
`False` — es gab nur generische Python-Vervollständigung). Zusätzlich
läuft ein Ace Custom Completer, der Methoden/Properties der L3-DSL
(`Asset`/`Session`/`Sequence`/`Signal`/`RiskProfile`/`Condition`)
kontextsensitiv vorschlägt — nur die auf dem aktuell gültigen Empfängertyp.

**Generierung (Python, Server-Start):** `src/view/tooling/completions.py`
introspektiert diese sechs Klassen via `inspect` (Name, Signatur,
Docstring-Kurzfassung, Owner-Klasse, Rückgabetyp aus Type-Hint) und
schreibt sie zusammen mit einer handgepflegten Snippet-Liste
(`src/view/tooling/editor_snippets.py` — PARAMS-Block,
`entry_rules()`-Grundgerüst, `configure_risk()`-Vorlage; kein
introspektierbares API-Surface, daher manuell statt generiert) nach
`src/view/assets/generated/completions.json` (gitignored, nicht
committet). `VisualizerV3._build_app()` (`src/view/webviewer_v3.py`) ruft
`generate_completions()` direkt vor `register_editor_callbacks()` auf,
einmalig beim Server-Start — keine Live-Regenerierung während der
Session. Schlägt die Introspektion fehl (z.B. kaputter Import in
`signals/`), bleibt eine bereits vorhandene JSON-Datei unverändert statt
den Webviewer-Start abzubrechen.

**Completer (Vanilla JS, Browser):** `src/view/assets/completer.js`
(gleiches Auto-Load-Muster wie `chart_draw.js`) lädt die JSON einmal per
`fetch()`, trackt lokale Variablen aus sichtbaren `name = ClassName(...)`-
Zuweisungen und löst die Methodenkette vor dem Cursor Segment für Segment
über die Rückgabetypen auf (`asset.is_above(x).` → `Condition`s
öffentliche Member, nicht wieder `Asset`-Methoden). Kein auflösbarer
Empfängertyp (z.B. Zeilenanfang) → die sechs Klassen-Namen + die
Snippet-Trigger als Vorschläge. Rein client-seitige Filterung gegen die
statische JSON, kein Roundtrip pro Tastenanschlag.

**Bekannte Einschränkung:** Nur die sechs oben genannten Klassen werden
introspektiert. Rückgabetypen wie `AssetHTF`, `LevelExpr` oder
`CandleReferenceAccessor`, die innerhalb dieser Klassen zurückgegeben
werden, sind selbst nicht introspektiert — Ketten, die durch sie
hindurchgehen, liefern für dieses Teilstück keine Vorschläge (kein
Crash, nur eine leere Liste an der Stelle). Bewusst außerhalb des Scopes
dieser Änderung.

## Tests

```bash
venv/bin/python -m pytest tests/view/ -q          # Registry, StratView-Vertrag, Layout-Smoke, APIs
venv/bin/python -m pytest tests/view/test_data_prep.py -q   # Datenvertrag
venv/bin/python -m pytest tests/view/test_completions_generation.py tests/view/test_editor_snippets.py tests/view/test_editor_autocompletion_flag.py -q   # Editor-Autocompletion
```
