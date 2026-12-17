# View-Architektur-Refactor — langlebige, versionierbare Webviewer

**Datum:** 2026-07-08
**Status:** ✅ Vollständig umgesetzt am 2026-07-09 (Commits 062ec35…; Ergebnis-Doku: docs/view_architecture.md)
**Ziel:** Neue Webviewer-Versionen (v4, einfache Experimente) mit minimalem Aufwand erstellen können; v1/v2/v3 bleiben parallel lauffähig und werden weiterhin über `config.yaml → dashboard:` gewählt.

## Kontext / Problem

Die drei Viewer-Versionen teilen sich heute kaum Infrastruktur:

- **Versionswahl** ist ein hartkodiertes if/elif in `src/core/pipeline/runner.py:511-531` — jede neue Version erfordert einen Eingriff in die Pipeline.
- **v3 hängt per `VisualizerV2.__new__(VisualizerV2)`-Hack** (`webviewer_v3.py:_prepare`) an privaten v2-Methoden (`_make_strat_dict`, `_collect_multi_asset`). Die Datenaufbereitung — das wertvollste wiederverwendbare Stück — ist in einer Versionsklasse gefangen.
- **Boot-Logik** (freier Port, Browser-Timer, `app.run`) existiert 3×, **Design-Konstanten** (`_C_BG` etc.) 5×, obwohl `theme.py` existiert.
- Der Vertrag „Channel → AssetContext → strat dict → Renderer" ist nirgends dokumentiert.

**Kernidee:** Eine neue Version soll nur noch bestehen aus: *eigenem Layout + eigenen Callbacks*. Datenaufbereitung, Boot, Theme und Registrierung kommen aus geteilten Modulen.

## Verifizierte Fakten

- `src/config/config.py:16` hat `PROJECT_ROOT` (bereits genutzt) — kein Import-Zyklus zu view/research.
- `theme.py` exportiert fast alle benötigten Konstanten; es fehlen nur `C_BG` (= `BG_ANALYTICS`), `C_INPUT_BG`, `C_MODAL_BG`, `C_LOG_BG`.
- Der `__new__`-Hack ist der **einzige** externe Nutzer der privaten v2-Methoden (grep-verifiziert).
- Tests monkeypatchen `sr.SIGNALS_DIR` und `strategy_api.STRATEGY_DIR` als Modul-Globals — Namen müssen erhalten bleiben.
- Strat dicts leben in Python-Closures, nicht in `dcc.Store` → kein Serialisierungsrisiko. Nur ein Backend pro Prozess → keine Callback-ID-Kollisionen zwischen Versionen.

## Phase 0 — Das Nötigste ✅ (umgesetzt am 2026-07-08)

- [x] `logs/strategy.log` enttrackt (`git rm --cached`; `.gitignore:26` deckte es bereits ab)
- [x] Path-Traversal-Fix in `signal_registry._path()`: Whitelist `^[a-z0-9-]+$` + `resolve()`-Check (der alte `is_relative_to`-Check war rein lexikalisch und ließ `../x` durch)
- [x] CWD-unabhängige Pfade: `SIGNALS_DIR = PROJECT_ROOT / "signals"`, `STRATEGY_DIR = PROJECT_ROOT / "src" / "strategy"`
- [x] Silent-Except um `set_scan_data` → `get_logger`-Warning (`webviewer_v3.py`)
- [x] Poll-Race beim Scanner-Start: Clientside-Callback ist jetzt `async` und aktiviert den Poller erst **nach** dem POST
- [x] Regressionstests in `tests/test_signal_registry.py` (Traversal, ungültige IDs, absoluter Pfad)

## Phase 1 — Backend-Registry (Kern)

**Neu: `src/view/registry.py`** — Lazy-Loader-Mapping `version → Backend-Klasse`:

```python
_BACKENDS: dict[str, Callable[[], type[VisualizerBackend]]] = {
    "v1": _load_v1, "v2": _load_v2, "v3": _load_v3,
}

def available_versions() -> list[str]: ...
def register_backend(*, version: str, loader) -> None: ...   # für v4/Experimente
def create_visualizer(*, version: str, channel) -> VisualizerBackend:
    # unbekannte Version → ValueError mit Liste der verfügbaren Versionen
```

Lazy-Loader-Funktionen (Import erst beim Aufruf) erhalten das heutige Lazy-Import-Verhalten von runner.py.

**Ändern: `runner.py:511-531`** — if/elif ersetzen durch
`viz = create_visualizer(version=_cfg.DASHBOARD_VERSION, channel=channel)`.
License-Check und `valid`-Guard bleiben. **Bewusste Verhaltensänderung:** unbekannte Version = harter Fehler statt Silent-Fallback auf v1 (Config-Tippfehler sollen auffallen).

**Neuer Test `tests/view/test_registry.py`:** Dummy-Channel, isinstance-Checks für v1/v2/v3, `ValueError` bei "v9" (Message nennt verfügbare Versionen), `register_backend`-Roundtrip.

## Phase 2 — Geteilte Boot-Runtime

**Neu: `src/view/serve.py`:**

```python
def find_free_port() -> int
def open_browser_later(*, url: str, delay: float = 1.0) -> None
def load_index_string(app) -> None          # lädt src/view/layout.html via Path(__file__)
def serve(app, *, label: str = "Dashboard", debug: bool = False) -> None
```

Migration je Backend ein Commit: v2 (`debug=True` beibehalten!), v3 (`debug=False`), v1 nur falls der Diff trivial bleibt — sonst v1 unangetastet lassen (Phase 5, Freeze).

## Phase 3 — `data_prep.py`: v2-Datenaufbereitung extrahieren

Killt den `__new__`-Hack. **Reihenfolge ist wichtig:**

1. **Charakterisierungstest zuerst** (`tests/view/test_data_prep.py`), noch gegen `VisualizerV2._make_strat_dict`: exaktes Key-Set der ~21 Keys (`name, role, pnl_key, sharpe, win_rate, pf, max_dd, net_pnl, n_trades, eq_ds, t_ds, eq_df, tlog, wfo, mc, regime, kpis, tm, final_df, raw_t, trade_contexts, fingerprint`), `None` bei fehlender pnl_col/leerem DF, `mc`-Struktur `{"boot":…, "perm":…}`. Commit.
2. **Neu `src/view/data_prep.py`** (Code 1:1 aus `webviewer_v2.py:84-236` verschieben, Params keyword-only gemäß Repo-Konvention):
   - `StratView` (TypedDict) — dokumentiert den Vertrag
   - `make_strat_dict(*, name, df, pnl_col, tlog, mc_result, wfo, regime, role="portfolio") -> StratView | None`
   - `collect_multi_asset(ctx) -> list[StratView]`
   - `collect_strats(contexts) -> list[StratView]`
3. **Aufrufer umstellen:** v2 nutzt `collect_strats()`, private Methoden löschen; v3 `_prepare()` wird zu `built = collect_strats(list(self._strats.values()))`. Test-Import auf `data_prep` umziehen → beweist Parität.

**Check:** `grep -rn "__new__(VisualizerV2)" src/` → leer.

## Phase 4 — Theme-Konsolidierung

1. `theme.py` ergänzen: `C_BG = BG_ANALYTICS`, `C_INPUT_BG = "#1a1a1a"`, `C_MODAL_BG = "#161616"`, `C_LOG_BG = "#0a0a0a"`.
2. Lokale `_C_*`-Blöcke in `webviewer_v2.py`, `webviewer_v3.py`, `chart_builder.py`, `callbacks.py`, `tabs/research.py` löschen und durch Alias-Import ersetzen (`from src.view.theme import C_BG as _C_BG, …`) — minimiert den Diff, die großen Datei-Bodies bleiben unberührt.
3. **Vor jedem Löschen Wert-für-Wert gegen theme.py abgleichen** — bei Abweichung lokalen Wert behalten und als bewusste Ausnahme kommentieren, keine stillen Farbänderungen.
4. Abgeleitete Styles (`_TAB_BTN_BASE`, `_MODE_BTN_BASE` etc.) bleiben lokal — das sind Layout-Details der Version, kein Theme.

## Phase 5 — v1-Freeze + Doku

**v1 wird eingefroren:** eigene 28-Key-Datenstruktur (inkompatibel mit `StratView`), importiert theme bereits korrekt, wird von v2/v3 abgelöst. v1 bekommt nur den Registry-Eintrag; kein weiterer Umbau. Löschung ist eine spätere, separate Entscheidung.

**Neu: `docs/view_architecture.md`** (~1 Seite):
1. Datenvertrag: `ResultChannel.snapshot() → list[AssetContext] → collect_strats() → list[StratView] → Renderer`
2. Geteilte Bausteine: `interfaces`, `registry`, `serve`, `data_prep`, `theme`, `metrics`
3. **v4-Rezept:** Klasse `VisualizerV4(VisualizerBackend)`; `show()` = `collect_strats(...)` + eigenes Layout + `serve(app)`; Loader in `registry` eintragen; `config.yaml: dashboard: v4`. Fertig — Datenaufbereitung kommt gratis.
4. v1-Freeze-Status.

## Commit-Reihenfolge (Suite nach jedem Schritt grün)

| # | Commit | Risiko |
|---|--------|--------|
| 1 | Phase 3.1 Charakterisierungstest gegen v2 | keins (nur Test) |
| 2 | Phase 1 registry.py + runner-Umbau + Test | niedrig |
| 3 | Phase 2 serve.py + Migration v2/v3 | niedrig |
| 4 | Phase 3.2/3.3 data_prep.py, Hack entfernen | mittel — durch Test abgesichert |
| 5 | Phase 4 Theme-Konsolidierung | niedrig |
| 6 | Phase 5 docs/view_architecture.md | keins |

## Verifikation

```bash
venv/bin/python -m pytest -q                    # alle grün, nach jedem Commit
grep -rn "__new__(VisualizerV2)" src/           # leer (nach Phase 3)
grep -rn "DASHBOARD_VERSION" src/               # nur config.py + runner.py
grep -rn '_C_BG\s*=\s*"' src/view/              # leer (nach Phase 4)

# Manueller Smoke je Version (config.yaml dashboard: v1/v2/v3 toggeln):
venv/bin/python src/Quant.py
# v3 zusätzlich: Research → Scanner "SCAN STARTEN", Registry-Detail-Klick
```

## Risiken

- **Harter Fehler bei unbekannter Version** statt v1-Fallback — gewollt, in Commit-Message dokumentieren.
- **Monkeypatch-Kompatibilität:** `SIGNALS_DIR`/`STRATEGY_DIR` bleiben Modul-Globals.
- **Debug-Flags nicht vereinheitlichen** (v2 `debug=True`, v3 `debug=False`).
- v3 `assets_folder="assets"` (relativ zu `src/view/`) funktioniert — optional beim serve-Umbau normalisieren, nicht kritisch.
