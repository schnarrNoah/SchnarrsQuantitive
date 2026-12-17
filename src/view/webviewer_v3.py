from __future__ import annotations

import traceback
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from dash import Dash, html, dcc, Input, Output, State, ALL, MATCH, callback_context, no_update

from src.core.log import get_logger
from src.view.interfaces import VisualizerBackend
from src.view.result_store import latest_run_directory, load_manifest, load_run
from src.view.serve import load_index_string, serve
from src.view.sidebar_nav import is_real_click, resolve_sidebar_click
from src.view.theme import (
    C_BG as _C_BG, C_GRAY as _C_GRAY, C_GREEN as _C_GREEN,
    C_LINE as _C_LINE, C_RED as _C_RED, C_TEXT as _C_TEXT,
    FONT as _FONT, FS as _FS, FS_SM as _FS_SM,
)

_log = get_logger("view.webviewer_v3")

# "×"-Löschen-Button hinter einer DEV-Strategie-Datei — gleiches Muster wie
# _DELETE_X_BTN in tabs/research.py (bewusst dupliziert statt geteilt).
_DELETE_X_BTN = {
    "position": "absolute", "top": "50%", "right": "8px",
    "transform": "translateY(-50%)",
    "background": "transparent", "color": _C_GRAY,
    "border": "none", "width": "18px", "height": "18px",
    "lineHeight": "1", "fontFamily": _FONT, "fontSize": "13px",
    "cursor": "pointer", "padding": "0",
}

_TAB_BTN_BASE = {
    "fontFamily": _FONT, "fontSize": _FS_SM, "cursor": "pointer",
    # borderBottom (nicht "border") mit transparent statt "none" —
    # ACTIVE überschreibt denselben Key mit einer anderen Farbe statt
    # ihn nur zusätzlich zu setzen. Grund: React/Dash diffed Inline-
    # Styles pro Key. "border": "none" wäre in BASE und ACTIVE identisch
    # (ACTIVE erbte es unverändert per Spread) — React sieht dann keine
    # Änderung an "border" und schickt es nie erneut, sondern löscht nur
    # das separat gesetzte "borderBottom" beim Wechsel zurück zu BASE.
    # Ergebnis: kein Fallback auf "none", sondern auf die (Browser-)
    # Default-Randfarbe — sichtbarer Rest-Rahmen nach dem ersten Mal
    # aktiv gewesen zu sein. Mit gleichem Key + unterschiedlichem Wert
    # in beiden Dicts erkennt React die Änderung zuverlässig.
    "border": "none", "borderBottom": "2px solid transparent",
    "background": "transparent", "padding": "10px 18px",
    "color": _C_GRAY, "letterSpacing": "0.06em",
}
_TAB_BTN_ACTIVE = {**_TAB_BTN_BASE, "color": "#f18e00",
                   "borderBottom": "2px solid #f18e00"}

_MODE_BTN_BASE = {
    "fontFamily": _FONT, "fontSize": _FS_SM, "cursor": "pointer",
    # Border dauerhaft sichtbar (früher _C_LINE, fast unsichtbar gegen
    # den Hintergrund — man sah den Rahmen erst beim Hover). #3a4050 war
    # bis hierhin der reine Hover-Wert (style.css .v3-mode-btn:hover),
    # jetzt der permanente Ruhezustand; Hover hebt von hier aus weiter an.
    "border": "1px solid #3a4050", "background": "transparent",
    "padding": "5px 14px", "color": _C_GRAY,
    "letterSpacing": "0.08em", "marginRight": "6px",
}
# _MODE_BTN_ACTIVE setzt "border" komplett neu (nicht nur "borderColor"
# obendrauf) — sonst exakt derselbe React-Diffing-Bug wie oben bei
# _TAB_BTN_ACTIVE beschrieben: "border" wäre in BASE/ACTIVE wortgleich
# geerbt, React reappliziert es nie, und beim Zurückwechseln zu BASE
# bleibt nur das Löschen von "borderColor" übrig — Fallback auf
# Default-Schwarz statt auf #3a4050. Reproduziert (siehe git log):
# jeder einmal aktive Modus-Button blieb danach mit schwarzem statt
# grauem Rahmen hängen.
_MODE_BTN_ACTIVE = {**_MODE_BTN_BASE, "color": _C_GREEN,
                    "border": f"1px solid {_C_GREEN}"}

_FUNNEL_ARROW_STYLE = {
    "fontFamily": _FONT, "fontSize": _FS_SM, "color": _C_GRAY,
    "marginRight": "6px", "userSelect": "none",
}

_MODE_TABS = {
    # Der Hypothese-Kanban lebt seit dem vereinheitlichten Lifecycle-Modell
    # im eigenen Top-Level-Modus "lifecycle" (siehe unten) — Research bleibt
    # bei Scanner (Blöcke → Kandidaten scannen) + Registry (PASS-Signale).
    "research":  [("SCANNER", "scanner"), ("REGISTRY", "registry")],
    "dev":       [("EDITOR", "editor"), ("CONFIG", "config")],
    # COMPARE wurde in WALLET aufgelöst (M3.5) — Hierarchie:
    # WALLET (Portfolio) → ANALYSE (Strategie) → TRADES (Trade).
    "portfolio": [("WALLET", "wallet"), ("ANALYSE", "analyse"),
                  ("TRADES", "trades")],
    # M5: Live-Chart (Binance-Spot). M6: Live-Test aller aktiven Strategien —
    # ANALYSE (Metriken/Equity) und TRADES (Dokumentation) wie im PORTFOLIO.
    "live":      [("CHART", "chart"), ("ANALYSE", "analyse"),
                  ("TRADES", "trades")],
    # Letzte Trichter-Stufe nach LIVE (Paper) — Vision-Platzhalter, solange
    # es keine echte Börsenanbindung gibt. Strategien mit Status "deployed"
    # (gates.py) sind Kandidaten dafür, siehe SCS-Placeholder in _render_main.
    "deployed":  [("OVERVIEW", "overview")],
    # Modusübergreifende Ansicht: eine Hypothese/Strategie über den ganzen
    # Trichter (Idea…Coded…candidate…deployed/retired), siehe
    # src/view/tabs/lifecycle.py + gates.LIFECYCLE_STAGES. Kein Teil der
    # Funnel-Reihenfolge RESEARCH→DEV→PORTFOLIO→LIVE — steht bewusst
    # abgesetzt in der Mode-Leiste (siehe _layout()).
    "lifecycle": [("BOARD", "board")],
}

_DEFAULT_MODE = "portfolio"
# Kein Default-Tab mehr — App-Start und jeder Moduswechsel landen auf dem
# SCS-Placeholder (kein Tab-Button orange), bis der Nutzer explizit einen
# Tab oder eine Sidebar-Zeile klickt.
_DEFAULT_TAB: dict = {"research": None, "dev": None, "portfolio": None,
                      "live": None, "deployed": None, "lifecycle": None}

# Der Tab, der beim ERSTEN Sidebar-Klick nach dem Placeholder-Zustand
# erscheint (Klick auf eine Research-Karte / Dev-Datei / Portfolio-
# Strategie / Live-Leg). Ist bereits ein Tab des jeweiligen Modus aktiv,
# bleibt dieser stattdessen stehen (sticky) — siehe die vier
# Sidebar-Klick-Callbacks weiter unten. DEPLOYED hat keine Sidebar-Klicks
# (noch keine Daten), daher nur als Fallback gesetzt.
_HOME_TAB = {"research": "scanner", "dev": "editor",
             "portfolio": "analyse", "live": "chart", "deployed": "overview",
             "lifecycle": "board"}


def parse_url_state(
    *,
    pathname: "str | None",
    search: "str | None",
    strategy_names,
) -> "tuple[str, str, str | None]":
    """/{mode}/{tab}?strategy={name} → (mode, tab, selected_strategy).

    Ungültige Segmente fallen hart auf die Defaults zurück — eine
    manipulierte oder veraltete URL darf die App nie in einen
    unbekannten Zustand bringen."""
    segments = [segment for segment in (pathname or "").split("/") if segment]

    if not segments or segments[0] not in _MODE_TABS:
        mode, tab = _DEFAULT_MODE, _DEFAULT_TAB[_DEFAULT_MODE]
    else:
        mode = segments[0]
        tab_ids = {tab_id for _, tab_id in _MODE_TABS[mode]}
        tab = segments[1] if len(segments) > 1 and segments[1] in tab_ids \
              else _DEFAULT_TAB[mode]

    query = parse_qs((search or "").lstrip("?"))
    candidates = query.get("strategy", [])
    selected = candidates[0] if candidates and candidates[0] in set(strategy_names) \
               else None
    return mode, tab, selected


def build_url_state(
    *,
    mode: str,
    tab: "str | None",
    selected_strategy: "str | None",
) -> "tuple[str, str]":
    """(mode, tab, selected_strategy) → (pathname, search) für dcc.Location.
    tab=None (kein Tab aktiv, SCS-Placeholder) → keine Pfad-Endung."""
    pathname = f"/{mode}/{tab}" if tab else f"/{mode}"
    search = f"?strategy={quote(selected_strategy)}" if selected_strategy else ""
    return pathname, search


class VisualizerV3(VisualizerBackend):
    _LABEL = "Dashboard V3"

    def __init__(self, channel=None, *, run_directory: "Path | None" = None):
        super().__init__(channel)
        self._strats: dict = {}
        # Manifest data for the wallet tab (config balance,
        # portfolio_validation) — filled in both channel and artifact mode.
        self._manifest: dict = {}
        self._run_directory = run_directory

    def show(self) -> None:
        if self._channel is not None:
            self._collect()
            self._prepare()
        app = self._build_app()
        # Live-Test-Runner (M6) — bewusst nur beim echten Serven, nicht in
        # _build_app(): Tests bauen die App ohne Netzwerk-Seiteneffekte.
        try:
            from src.live.runner import start_default_runner
            start_default_runner(project_root=Path.cwd())
        except Exception:
            _log.warning("Live-Test-Runner nicht gestartet.", exc_info=True)
        serve(app, label=self._LABEL, debug=False)

    def _collect(self) -> None:
        for ctx in self._channel.snapshot():
            key = f"{ctx.strategy_name} [{ctx.ticker}]"
            self._strats[key] = ctx

    def _prepare(self) -> None:
        try:
            from src.view.data_prep import collect_strats
            built = collect_strats(list(self._strats.values()))
            # Convert to the dict-by-name format that v3 tabs expect
            self._strats = {s["name"]: s for s in built}

        except Exception:
            traceback.print_exc()
            self._strats = {}
        # Wallet manifest — same sources as _save_run_artifacts: config
        # snapshot from the live config module, portfolio validation from
        # the channel. A failure here must not drop the built strategies,
        # the wallet degrades to empty config/validation.
        try:
            import src.config.config as _cfg
            self._manifest = {
                "config": _cfg._data,
                "portfolio_validation":
                    getattr(self._channel, "portfolio_validation", None) or {},
            }
        except Exception:
            _log.warning("Wallet-Manifest-Aufbau fehlgeschlagen.", exc_info=True)
            self._manifest = {}

    def _load_from_disk(self) -> None:
        """Artifact mode — no channel: load the persisted run instead of
        recomputing a backtest. Missing run -> empty _strats, existing
        layout paths already render "(no data)" for that case."""
        run_dir = self._run_directory or latest_run_directory(results_root=Path("results"))
        if run_dir is None or not Path(run_dir).exists():
            self._strats = {}
            return
        try:
            views = load_run(run_directory=run_dir)
            self._strats = {s["name"]: s for s in views}
        except Exception:
            _log.warning("Laden des Runs %s fehlgeschlagen.", run_dir, exc_info=True)
            self._strats = {}
            return
        # Wallet manifest — a manifest failure must not drop the loaded
        # strategies, the wallet degrades to empty config/validation.
        try:
            self._manifest = load_manifest(run_directory=run_dir)
            self._manifest["_run_id"] = Path(run_dir).name
        except Exception:
            _log.warning("Laden des Manifests %s fehlgeschlagen.", run_dir, exc_info=True)
            self._manifest = {}

    def _reload_latest_run(self) -> "str | None":
        """
        Loads the newest persisted run from results/ and mutates self._strats /
        self._manifest IN PLACE (never rebinds them) — the Dash callbacks
        registered in _register_callbacks() hold closure references to these
        exact dict objects, so a reassignment would leave them stuck on stale
        data. Returns the new run_id, or None if there's nothing newer.

        Works in both artifact and channel mode: after a UI-triggered
        headless backtest, the fresh run only exists on disk, so even a
        channel-mode instance must fall back to the persisted artifacts.
        """
        run_dir = latest_run_directory(results_root=Path("results"))
        if run_dir is None or not Path(run_dir).exists():
            return None
        run_id = Path(run_dir).name
        if run_id == self._manifest.get("_run_id"):
            return None

        try:
            views = load_run(run_directory=run_dir)
        except Exception:
            _log.warning("Reload des Runs %s fehlgeschlagen.", run_dir, exc_info=True)
            return None
        try:
            manifest = load_manifest(run_directory=run_dir)
        except Exception:
            _log.warning("Reload des Manifests %s fehlgeschlagen.", run_dir, exc_info=True)
            manifest = {}
        manifest["_run_id"] = run_id

        self._strats.clear()
        self._strats.update({s["name"]: s for s in views})
        self._manifest.clear()
        self._manifest.update(manifest)

        return run_id

    def _build_app(self) -> Dash:
        if self._channel is None and not self._strats:
            self._load_from_disk()
        app = Dash(
            __name__,
            assets_folder="assets",
            suppress_callback_exceptions=True,
        )
        # SCS-Branding-Header aus layout.html — Pflicht in jeder Version.
        load_index_string(app)
        self._register_api(app)
        app.layout = self._layout()
        self._register_callbacks(app)
        return app

    def _register_api(self, app: Dash) -> None:
        from src.view.api.strategy_api import register_strategy_routes
        from src.view.api.config_api import register_config_routes
        from src.view.api.backtest_api import register_backtest_routes
        from src.view.api.research_api import register_research_routes
        register_strategy_routes(app.server)
        register_config_routes(app.server)
        register_backtest_routes(app.server)
        register_research_routes(app.server)

        from flask import send_from_directory
        docs_root = Path(__file__).resolve().parents[2] / "docs"

        @app.server.route("/docs/<path:filename>")
        def _serve_docs(filename):
            return send_from_directory(docs_root, filename)

    def _layout(self) -> html.Div:
        # ── Banner ────────────────────────────────────────────────────────────
        banner = html.Div([
            html.Span("Schnarr's Quantitative",
                      style={"fontFamily": _FONT, "fontSize": _FS,
                             "color": _C_GRAY, "letterSpacing": "0.1em"}),
            html.Div([
                # Trichter-Reihenfolge: Idee → Bau → Validierung
                # RUN lebt nicht mehr hier — der Button war ohne Kontext
                # (was genau führt er aus?) irreführend in der Modus-Leiste.
                # Er sitzt jetzt in DEV → CONFIG, zusammengelegt mit
                # SPEICHERN (siehe config_tab.py) — man ändert die Config
                # nie ohne danach den Backtest laufen zu lassen.
                html.Button("RESEARCH",  id="v3-mode-research",
                            n_clicks=0, style=_MODE_BTN_BASE,
                            className="v3-mode-btn"),
                html.Span("→", style=_FUNNEL_ARROW_STYLE),
                html.Button("CODE",      id="v3-mode-dev",
                            n_clicks=0, style=_MODE_BTN_BASE,
                            className="v3-mode-btn"),
                html.Span("→", style=_FUNNEL_ARROW_STYLE),
                html.Button("PORTFOLIO", id="v3-mode-portfolio",
                            n_clicks=0, style=_MODE_BTN_ACTIVE,
                            className="v3-mode-btn v3-mode-btn--active"),
                html.Span("→", style=_FUNNEL_ARROW_STYLE),
                html.Button("LIVE",      id="v3-mode-live",
                            n_clicks=0, style=_MODE_BTN_BASE,
                            className="v3-mode-btn"),
                html.Span("→", style=_FUNNEL_ARROW_STYLE),
                html.Button("DEPLOY",    id="v3-mode-deployed",
                            n_clicks=0, style=_MODE_BTN_BASE,
                            className="v3-mode-btn"),
                # Kein Funnel-Pfeil davor — LIFECYCLE ist keine weitere
                # Trichterstufe, sondern eine modusübergreifende Ansicht auf
                # alle Stufen zugleich (siehe _MODE_TABS-Kommentar).
                html.Span(style={"display": "inline-block", "width": "24px"}),
                html.Button("LIFECYCLE", id="v3-mode-lifecycle",
                            n_clicks=0, style=_MODE_BTN_BASE,
                            className="v3-mode-btn"),
                html.Span(style={"display": "inline-block", "width": "24px"}),
                html.Button("DOCS", id="v3-docs-open", n_clicks=0,
                            style={**_MODE_BTN_BASE, "marginRight": "0"},
                            className="v3-mode-btn"),
            ], style={"display": "flex", "alignItems": "center"}),
        ], id="v3-banner", style={
            "display": "flex", "justifyContent": "space-between",
            "alignItems": "center", "padding": "12px 20px",
            "borderBottom": f"1px solid {_C_LINE}",
        })

        # ── Sidebar (content populated by callback) ───────────────────────────
        sidebar = html.Div(
            html.Div(id="v3-sidebar-content"),
            id="v3-sidebar",
            style={
                "width": "220px", "minWidth": "220px",
                "display": "flex", "flexDirection": "column",
                "borderRight": f"1px solid {_C_LINE}",
                "background": _C_BG, "opacity": "1",
                "transition": "opacity 0.12s ease, width 0.25s ease 0.08s, min-width 0.25s ease 0.08s",
                "overflow": "hidden", "flexShrink": "0",
            },
        )

        collapse_btn = html.Button(
            "◀", id="v3-sidebar-collapse", n_clicks=0,
            style={
                "position": "absolute", "right": "-11px", "top": "50%",
                "transform": "translateY(-50%)",
                "width": "16px", "height": "30px",
                "borderRadius": "0 4px 4px 0",
                "border": f"1px solid {_C_LINE}", "borderLeft": "none",
                "background": "#1c1c1c", "color": _C_GRAY,
                "cursor": "pointer", "fontFamily": _FONT, "fontSize": "8px",
                "zIndex": "10",
            },
        )

        # ── Tab strip (rebuilt per mode by callback) ─────────────────────────
        tab_strip = html.Div(id="v3-tab-strip", style={
            "borderBottom": f"1px solid {_C_LINE}",
            "marginBottom": "20px",
            "position": "sticky",
            "top": "0",
            "zIndex": "50",
            "backgroundColor": _C_BG,
        })

        # ── Docs panel (Overlay, CSS-Klassen aus assets/style.css) ───────────
        from src.view.callbacks import _DOCS
        docs_panel = html.Div([
            html.Div([
                html.Div(
                    [html.Button(
                        label, id=f"v3-doc-tab-{key}", n_clicks=0,
                        className="doc-tab doc-tab-active" if key == "asset_api" else "doc-tab",
                    ) for label, key, _ in _DOCS],
                    className="docs-nav",
                ),
                html.Button("✕ CLOSE", id="v3-docs-close", n_clicks=0,
                            className="docs-close-btn"),
            ], className="docs-panel-header"),
            html.Div(_DOCS[0][2], id="v3-docs-subtitle", className="docs-subtitle"),
            html.Iframe(id="v3-docs-iframe", src="/docs/asset_api.html",
                        className="docs-iframe"),
            dcc.Store(id="v3-docs-active", data="asset_api"),
        ], id="v3-docs-panel", className="docs-panel docs-panel-hidden")

        return html.Div(
            style={"backgroundColor": _C_BG, "minHeight": "100vh",
                   "fontFamily": _FONT, "color": _C_TEXT, "overflow": "hidden"},
            children=[
                # URL-Routing: /{mode}/{tab}?strategy={name} — Deep-Links,
                # Reload und Browser-Back landen im richtigen Zustand.
                dcc.Location(id="v3-url", refresh=False),

                # ── Top-level stores (cross-tab state) ───────────────────────
                dcc.Store(id="v3-mode",            data=_DEFAULT_MODE),
                dcc.Store(id="v3-active-tab",      data=_DEFAULT_TAB[_DEFAULT_MODE]),
                dcc.Store(id="v3-editor-file",     data=None),
                # Zähler statt Bool — jede neu angelegte Strategie-Datei
                # zählt hoch und stößt so einen Sidebar-Rebuild an (die
                # Dateiliste kommt aus list_strategy_files() und muss die
                # neue Datei zeigen, auch ohne Moduswechsel).
                dcc.Store(id="v3-dev-files-refresh", data=0),
                dcc.Store(id="v3-scan-running",    data=False),
                dcc.Store(id="v3-run-active",       data=False),
                dcc.Store(id="v3-selected-strategy", data=None),
                # LIVE-Mode: gewähltes Leg ({strategy, ticker}) — top-level,
                # damit CHART/ANALYSE/TRADES es über Tab-Wechsel hinweg teilen.
                dcc.Store(id="v3-live-selected-leg", data=None),
                # RESEARCH-Mode: gewählte Hypothese (card-id) — filtert/lädt
                # (sobald gebaut) Scanner-Blöcke bzw. Registry-Einträge.
                # None = ungefiltert (kein Sidebar-Eintrag ausgewählt) —
                # erreichbar, indem man eine bereits gewählte Karte erneut
                # anklickt (Abwählen), dasselbe Prinzip wie bei Strategien
                # in PORTFOLIO.
                dcc.Store(id="v3-res-selected-hypothesis", data=None),
                # Zähler, der bei jeder neu angelegten/gelöschten Hypothese
                # hochzählt — stößt sowohl den RESEARCH-Sidebar-Rebuild an
                # (neue Karte muss dort sofort erscheinen) als auch den
                # LIFECYCLE-Board-Rerender. Top-level, weil die "+"-Aktion
                # in der RESEARCH-Sidebar lebt, nicht mehr im Board selbst.
                dcc.Store(id="v3-res-board-refresh", data=0),
                # Memory-Store (resettet bei JEDEM echten Seiten-Reload) —
                # markiert, ob _apply_url den ersten Callback-Zyklus dieser
                # Browser-Session schon verarbeitet hat. Verhindert, dass
                # eine alte Adresszeile (z.B. /portfolio/wallet vom letzten
                # Besuch) den SCS-Placeholder-Start überschreibt.
                dcc.Store(id="v3-url-initialized", data=False),

                banner,

                html.Div([
                    html.Div([sidebar, collapse_btn],
                             style={"position": "relative", "display": "flex"}),
                    html.Div([
                        tab_strip,
                        html.Div(id="v3-main-content",
                                 style={"padding": "0 20px 20px"}),
                    ], style={"overflow": "auto"}),
                ], className="v3-body-grid"),

                docs_panel,

                # Hidden poller — disabled by default, enabled in scanner tab
                dcc.Interval(id="v3-res-poll", interval=750, disabled=True),
                # RUN-button poller — enabled once a headless backtest subprocess starts
                dcc.Interval(id="v3-run-poll", interval=1500, disabled=True),
            ],
        )

    def _register_callbacks(self, app: Dash) -> None:
        strats = self._strats
        manifest = self._manifest
        layout_cache: dict[str, object] = {}

        # ── URL → Stores (Seitenladen, Deep-Links, Browser-Back) ─────────────
        # Unveränderte Werte bleiben no_update — sonst würde jede von uns
        # selbst geschriebene URL eine neue Callback-Kaskade auslösen.
        #
        # Echter Seiten-Reload (Browser merkt sich die Adressleiste, z.B.
        # /portfolio/wallet vom letzten Besuch) darf den Tab NICHT aus der
        # URL wiederherstellen — sonst erscheint beim Neuladen/Wiederöffnen
        # immer wieder der zuletzt besuchte Tab statt des SCS-Placeholders.
        # dcc.Location.href wird vom Browser selbst beim allerersten Laden
        # aktiv gesetzt — das zählt für Dash als "echter" Href-Trigger,
        # daher taugt callback_context.triggered_id NICHT zur Unterscheidung
        # (anders als bei reinen Klick-Callbacks). Stattdessen: v3-url-
        # initialized ist ein memory-Store (Default False), der bei JEDEM
        # echten Seiten-Reload zurückgesetzt wird — erst der ERSTE
        # Callback-Zyklus einer Browser-Session ignoriert den Tab aus der
        # URL, alle folgenden (Sidebar-Klick über _sync_url, Zurück/Vor)
        # respektieren ihn normal (Home-Tab/Sticky-Regel bleibt unangetastet).
        @app.callback(
            Output("v3-mode",              "data", allow_duplicate=True),
            Output("v3-active-tab",        "data", allow_duplicate=True),
            Output("v3-selected-strategy", "data", allow_duplicate=True),
            Output("v3-url-initialized",   "data"),
            Input("v3-url", "href"),
            State("v3-mode",              "data"),
            State("v3-active-tab",        "data"),
            State("v3-selected-strategy", "data"),
            State("v3-url-initialized",   "data"),
            prevent_initial_call="initial_duplicate",
        )
        def _apply_url(href, current_mode, current_tab, current_strategy,
                        already_initialized):
            parts = urlsplit(href or "")
            mode, tab, selected = parse_url_state(
                pathname=parts.path,
                search=f"?{parts.query}" if parts.query else "",
                strategy_names=strats.keys(),
            )
            if not already_initialized:
                tab = _DEFAULT_TAB.get(mode)
            return (
                mode     if mode     != current_mode     else no_update,
                tab      if tab      != current_tab      else no_update,
                selected if selected != current_strategy else no_update,
                True,
            )

        # ── Stores → URL (Adresszeile folgt jeder Interaktion) ───────────────
        @app.callback(
            Output("v3-url", "pathname"),
            Output("v3-url", "search"),
            Input("v3-mode",              "data"),
            Input("v3-active-tab",        "data"),
            Input("v3-selected-strategy", "data"),
            prevent_initial_call=True,
        )
        def _sync_url(mode, tab, selected):
            if mode not in _MODE_TABS:
                return no_update, no_update
            return build_url_state(mode=mode, tab=tab, selected_strategy=selected)

        # ── Mode switch ──────────────────────────────────────────────────────
        @app.callback(
            Output("v3-mode",       "data"),
            Output("v3-active-tab", "data"),
            Input("v3-mode-research",  "n_clicks"),
            Input("v3-mode-dev",       "n_clicks"),
            Input("v3-mode-portfolio", "n_clicks"),
            Input("v3-mode-live",      "n_clicks"),
            Input("v3-mode-deployed",  "n_clicks"),
            Input("v3-mode-lifecycle", "n_clicks"),
            State("v3-mode", "data"),
            prevent_initial_call=True,
        )
        def _switch_mode(_r, _d, _p, _l, _dep, _lc, current):
            trig = callback_context.triggered_id
            new = {"v3-mode-research": "research",
                   "v3-mode-dev": "dev",
                   "v3-mode-portfolio": "portfolio",
                   "v3-mode-live": "live",
                   "v3-mode-deployed": "deployed",
                   "v3-mode-lifecycle": "lifecycle"}.get(trig, current)
            return new, _DEFAULT_TAB[new]

        # ── Mode button styles ───────────────────────────────────────────────
        @app.callback(
            Output("v3-mode-research",  "style"),
            Output("v3-mode-dev",       "style"),
            Output("v3-mode-portfolio", "style"),
            Output("v3-mode-live",      "style"),
            Output("v3-mode-deployed",  "style"),
            Output("v3-mode-lifecycle", "style"),
            Output("v3-mode-research",  "className"),
            Output("v3-mode-dev",       "className"),
            Output("v3-mode-portfolio", "className"),
            Output("v3-mode-live",      "className"),
            Output("v3-mode-deployed",  "className"),
            Output("v3-mode-lifecycle", "className"),
            Input("v3-mode", "data"),
        )
        def _mode_styles(mode):
            styles = tuple(
                _MODE_BTN_ACTIVE if mode == m else _MODE_BTN_BASE
                for m in ("research", "dev", "portfolio", "live", "deployed", "lifecycle")
            )
            classes = tuple(
                "v3-mode-btn v3-mode-btn--active" if mode == m else "v3-mode-btn"
                for m in ("research", "dev", "portfolio", "live", "deployed", "lifecycle")
            )
            return styles + classes

        # RUN wird nicht mehr hier ausgelöst — der Trigger (trigger_backtest())
        # sitzt jetzt am SPEICHERN-Button in config_tab.py::save_config
        # (register_config_callbacks), zusammengelegt mit dem Config-Save.
        # Die Poll-Seite bleibt hier, weil sie den v3-active-tab-Reload nach
        # Lauf-Ende auslöst (self._reload_latest_run/layout_cache — beides
        # Zustand dieser Klasse).
        _RUN_STATUS_STYLE_DEFAULT = {
            "fontFamily": _FONT, "fontSize": _FS_SM, "color": _C_GRAY,
            "marginLeft": "10px", "marginRight": "24px",
        }
        _RUN_STATUS_STYLE_ERROR = {**_RUN_STATUS_STYLE_DEFAULT, "color": _C_RED}

        # ── RUN poll: track subprocess status, reload artifacts when done ────
        @app.callback(
            Output("v3-run-poll",    "disabled", allow_duplicate=True),
            Output("v3-run-active",  "data",     allow_duplicate=True),
            Output("v3-run-status",  "children", allow_duplicate=True),
            Output("v3-run-status",  "style",    allow_duplicate=True),
            Output("v3-active-tab",  "data",     allow_duplicate=True),
            Input("v3-run-poll", "n_intervals"),
            State("v3-run-active",  "data"),
            State("v3-active-tab",  "data"),
            prevent_initial_call=True,
        )
        def _run_poll(_n, run_active, current_tab):
            if not run_active:
                return no_update, no_update, no_update, no_update, no_update

            from src.view.api.backtest_api import backtest_status
            status = backtest_status()

            if status["running"]:
                last_line = (status.get("log") or "").splitlines()[-1:] or [""]
                return False, True, f"Läuft … {last_line[0]}", _RUN_STATUS_STYLE_DEFAULT, no_update

            if status.get("returncode") not in (0, None):
                return (
                    True, False, f"Fehlgeschlagen (Exit {status['returncode']})",
                    _RUN_STATUS_STYLE_ERROR, no_update,
                )

            new_run_id = self._reload_latest_run()
            layout_cache.clear()
            status_text = f"Fertig · {new_run_id}" if new_run_id else "Fertig"
            # Re-trigger the render callback for the currently active tab so it
            # rebuilds from the now-empty layout_cache with the fresh strats/manifest.
            return True, False, status_text, _RUN_STATUS_STYLE_DEFAULT, current_tab

        # ── Tab strip render ─────────────────────────────────────────────────
        @app.callback(
            Output("v3-tab-strip", "children"),
            Input("v3-mode",       "data"),
            Input("v3-active-tab", "data"),
        )
        def _render_tabs(mode, active):
            if mode == "portfolio" and active == "wallet":
                # WALLET ist ein Sidebar-Eintrag, kein Top-Tab mehr — bei
                # aktivem WALLET bleibt der Tab-Streifen leer.
                return []
            tabs = [
                (label, tab_id) for label, tab_id in _MODE_TABS.get(mode, [])
                # WALLET taucht nie als Top-Tab-Button auf — nur
                # ANALYSE/TRADES bleiben im Streifen sichtbar.
                if not (mode == "portfolio" and tab_id == "wallet")
            ]
            return [
                html.Button(
                    label, n_clicks=0,
                    id={"type": "v3-tab-btn", "tab": tab_id},
                    style=_TAB_BTN_ACTIVE if tab_id == active else _TAB_BTN_BASE,
                    className=("v3-tab-btn v3-tab-btn--active" if tab_id == active
                               else "v3-tab-btn"),
                )
                for label, tab_id in tabs
            ]

        # ── Tab click → active-tab store ─────────────────────────────────────
        @app.callback(
            Output("v3-active-tab", "data", allow_duplicate=True),
            Input({"type": "v3-tab-btn", "tab": ALL}, "n_clicks"),
            prevent_initial_call=True,
        )
        def _tab_click(n_clicks_list):
            trig = callback_context.triggered_id
            if not is_real_click(n_clicks_list, trig):
                return no_update
            return trig.get("tab", no_update)

        # ── Sidebar content per mode ─────────────────────────────────────────
        @app.callback(
            Output("v3-sidebar-content", "children"),
            Input("v3-mode", "data"),
            Input("v3-dev-files-refresh", "data"),
            Input("v3-res-board-refresh", "data"),
        )
        def _sidebar(mode, _dev_files_refresh=0, _board_refresh=0):
            if mode == "portfolio":
                try:
                    from src.view.chart_builder import ChartBuilder
                    # ChartBuilder erwartet die StratView-Liste (dict by name hier).
                    # COMPARE existiert in v3 nicht mehr (in WALLET aufgelöst).
                    # WALLET ist hier der oberste Sidebar-Eintrag (kein
                    # Top-Tab mehr) — siehe _render_tabs/_select_sidebar_strategy
                    # weiter unten.
                    return ChartBuilder(list(strats.values())) \
                               .build_sidebar(show_compare_button=False,
                                              show_wallet_button=True) if strats \
                           else html.Div("(no data)", style={
                               "color": _C_GRAY, "padding": "12px",
                               "fontSize": _FS_SM,
                           })
                except Exception:
                    _log.warning("Sidebar-Rendering fehlgeschlagen.", exc_info=True)
                    return html.Div("(sidebar error)", style={
                        "color": _C_RED, "padding": "12px",
                    })
            if mode == "dev":
                from src.view.api.strategy_api import list_strategy_files
                from src.view.chart_builder import SIDEBAR_ITEM_STYLE, sidebar_header_with_add
                files = list_strategy_files()
                # Rechter Platz für den "×"-Löschen-Button, damit lange
                # Dateinamen nicht darunter liegen.
                file_style = {**SIDEBAR_ITEM_STYLE, "paddingRight": "28px"}
                return html.Div([
                    sidebar_header_with_add(
                        "STRATEGIES", button_id="v3-dev-new-btn",
                        title="Neue Strategie-Datei aus Template anlegen"),
                    # Vom Klick-Prompt (clientside) befüllt, siehe
                    # clientside_callback weiter unten.
                    dcc.Store(id="v3-dev-new-name", data=None),
                    html.Div("", id="v3-dev-new-feedback", style={
                        "fontFamily": _FONT, "fontSize": "10px",
                        "padding": "0 12px 10px",
                    }),
                    *[
                        html.Div([
                            html.Button(
                                name,
                                id={"type": "v3-dev-file", "name": name},
                                style=file_style,
                                n_clicks=0,
                            ),
                            html.Button(
                                "×",
                                id={"type": "v3-dev-file-delete", "name": name},
                                n_clicks=0, title="Strategie-Datei löschen",
                                style=_DELETE_X_BTN, className="v3-icon-btn",
                            ),
                        ], style={"position": "relative"})
                        for name in files
                    ],
                    dcc.Store(id="v3-dev-file-pending-delete", data=None),
                    dcc.ConfirmDialog(
                        id="v3-dev-file-confirm-delete",
                        message="Strategie-Datei wirklich löschen?"),
                ])
            if mode == "live":
                from src.view.chart_builder import SIDEBAR_ITEM_STYLE, sidebar_section_label
                from src.view.tabs.live import LEG_SEPARATOR, live_sidebar_legs
                # Nur Legs aktiver Strategien (active: true in config.yaml) —
                # nicht laufende Strategien werden ausgeblendet, nicht mehr
                # nur ausgegraut. Sortiert nach Asset (Ticker), dann
                # Strategie — Legs desselben Assets stehen so beieinander.
                legs = sorted(
                    (leg for leg in live_sidebar_legs() if leg["active"]),
                    key=lambda leg: (leg["ticker"], leg["strategy"]),
                )
                leg_items = [
                    html.Button(
                        leg["label"],
                        id={"type": "v3-live-leg",
                            "name": f"{leg['strategy']}{LEG_SEPARATOR}{leg['ticker']}"},
                        n_clicks=0,
                        style=SIDEBAR_ITEM_STYLE,
                    )
                    for leg in legs
                ] or [html.Div("(keine Strategien)", style={
                    "color": _C_GRAY, "padding": "12px", "fontSize": _FS_SM,
                })]
                return html.Div([
                    sidebar_section_label("LIVE-TEST · LEGS  ·  NACH ASSET"),
                    *leg_items,
                ])
            if mode == "deployed":
                # Vision-Platzhalter — keine Börsenanbindung, keine Sidebar-
                # Auswahl nötig, solange es hier keine echten Daten gibt.
                return html.Div(
                    "Noch keine Börsenanbindung — DEPLOYED ist die "
                    "geplante letzte Trichter-Stufe.",
                    style={"color": _C_GRAY, "padding": "12px", "fontSize": _FS_SM},
                )
            if mode == "lifecycle":
                # Der LIFECYCLE-Tab zeigt bereits alle Hypothesen/Strategien
                # auf einen Blick (siehe lifecycle_layout) — keine zusätzliche
                # Sidebar-Filterung nötig.
                return html.Div(
                    "Eine Hypothese ist der Vor-Code-Zustand einer Strategie "
                    "— dieses Board zeigt jede über den ganzen Trichter.",
                    style={"color": _C_GRAY, "padding": "12px", "fontSize": _FS_SM},
                )
            if mode == "research":
                from src.research.signal_registry import load_board
                from src.view.chart_builder import SIDEBAR_CHILD_STYLE, sidebar_section_label
                from src.view.gates import LIFECYCLE_STAGES, compute_lifecycle_stage
                from src.view.tabs.lifecycle import (
                    _pass_cards_by_hypothesis, _coded_hypothesis_ids,
                    _strategy_status_by_hypothesis,
                )
                from src.view.tabs.research import hypothesis_sidebar_header
                board = load_board()
                pass_by_hyp = _pass_cards_by_hypothesis()
                coded_ids = _coded_hypothesis_ids()
                status_by_hyp = _strategy_status_by_hypothesis(strats)

                cards_by_stage: dict = {}
                for card in board.get("cards", []):
                    stage = compute_lifecycle_stage(
                        card=card, pass_cards=pass_by_hyp.get(card.get("id")),
                        coded_hypothesis_ids=coded_ids,
                        strategy_status_by_hypothesis=status_by_hyp,
                    )
                    cards_by_stage.setdefault(stage, []).append(card)

                # Nach Lifecycle-Stufe gruppiert (siehe gates.LIFECYCLE_STAGES,
                # ersetzt die frühere statische Phasen-Liste), leere Stufen
                # werden übersprungen statt als leere Überschrift zu erscheinen.
                # sidebar_section_label() — derselbe Header-Stil wie
                # DEV/LIVE/HYPOTHESEN, statt eines eigenen Inline-Styles.
                # Rechter Platz für den "×"-Löschen-Button, wie im DEV-Pattern.
                card_style = {**SIDEBAR_CHILD_STYLE, "paddingRight": "28px"}
                phase_items: list = []
                for stage in LIFECYCLE_STAGES:
                    cards = cards_by_stage.get(stage, [])
                    if not cards:
                        continue
                    phase_items.append(sidebar_section_label(
                        stage.upper().replace("_", " ")))
                    phase_items.extend(
                        html.Div([
                            html.Button(
                                card["label"],
                                id={"type": "v3-res-card", "id": card["id"]},
                                style=card_style,
                                n_clicks=0,
                            ),
                            html.Button(
                                "×",
                                id={"type": "v3-res-sidebar-delete", "id": card["id"]},
                                n_clicks=0, title="Hypothese löschen",
                                style=_DELETE_X_BTN, className="v3-icon-btn",
                            ),
                        ], style={"position": "relative"})
                        for card in cards
                    )
                if not phase_items:
                    phase_items = [html.Div("(keine Karten)", style={
                        "color": _C_GRAY, "padding": "12px", "fontSize": _FS_SM,
                    })]

                return html.Div([
                    # Hypothesen werden hier angelegt (RESEARCH ist der
                    # Funnel-Einstieg) — LIFECYCLE ist reine Übersicht, legt
                    # nichts an. Abwählen einer Karte (erneuter Klick) setzt
                    # die Auswahl auf None zurück, kein separater "ALLE"-Eintrag
                    # mehr nötig — dasselbe Prinzip wie bei Strategien in
                    # PORTFOLIO.
                    *hypothesis_sidebar_header(),
                    *phase_items,
                    dcc.Store(id="v3-res-sidebar-pending-delete", data=None),
                    dcc.ConfirmDialog(
                        id="v3-res-sidebar-confirm-delete",
                        message="Hypothese wirklich löschen?"),
                ])
            return html.Div()

        # ── Sidebar: Folder-Klick → Legs auf-/zuklappen ──────────────────────
        @app.callback(
            Output({"type": "sidebar-folder-children", "name": MATCH}, "style"),
            Output({"type": "sidebar-folder", "name": MATCH}, "children"),
            Input({"type": "sidebar-folder", "name": MATCH}, "n_clicks"),
            State({"type": "sidebar-folder-children", "name": MATCH}, "style"),
            prevent_initial_call=True,
        )
        def _toggle_sidebar_folder(n, current_style):
            if not n:
                return no_update, no_update
            name    = callback_context.triggered_id["name"]
            is_open = current_style and current_style.get("display") != "none"
            label = name
            if is_open:
                return {"display": "none"}, label
            return {
                "display": "block",
                "borderLeft": f"2px solid {_C_LINE}",
                "marginLeft": "16px",
            }, label

        # ── Sidebar: Item-Klick → Strategie wählen ───────────────────────────
        # Erster Klick aus dem Placeholder-Zustand (active_tab ist None oder
        # gehört zu einem anderen Modus) → Home-Tab (ANALYSE, strategiebezogen
        # — WALLET ist portfolioweit und wird nur über den Top-Tab-Reiter
        # erreicht, nie durch eine Strategie-Auswahl). Ist bereits ein
        # PORTFOLIO-Tab aktiv, bleibt er stehen (sticky).
        @app.callback(
            Output("v3-selected-strategy", "data"),
            Output("v3-active-tab", "data", allow_duplicate=True),
            Input({"type": "sidebar-item", "name": ALL}, "n_clicks"),
            State("v3-active-tab", "data"),
            State("v3-selected-strategy", "data"),
            prevent_initial_call=True,
        )
        def _select_sidebar_strategy(n_clicks_list, active_tab, selected_strategy):
            # "wallet" zählt nicht als sticky Portfolio-Tab: kommt man von
            # WALLET und wählt eine echte Strategie, landet man immer auf
            # dem Home-Tab (ANALYSE), nie auf WALLET.
            portfolio_tab_ids = {tab_id for _, tab_id in _MODE_TABS["portfolio"]
                                  if tab_id != "wallet"}
            resolved = resolve_sidebar_click(
                n_clicks_list=n_clicks_list,
                triggered_id=callback_context.triggered_id,
                active_tab=active_tab, mode_tab_ids=portfolio_tab_ids,
                home_tab=_HOME_TAB["portfolio"],
                is_selected=lambda t: t.get("name") == selected_strategy)
            if resolved is None:
                return no_update, no_update
            trig, new_tab = resolved
            if trig is None:
                # Bereits ausgewählte Strategie erneut geklickt → abwählen,
                # zurück auf den SCS-Platzhalter (Tab bleibt sticky stehen).
                return None, new_tab
            name = trig.get("name")
            if name == "wallet":
                # WALLET ist keine Strategie — leert die Auswahl und springt
                # direkt auf den WALLET-Tab, kein Sticky-Verhalten nötig.
                return None, "wallet"
            if name not in strats:
                return no_update, no_update
            return name, new_tab

        # ── Sidebar: aktive Zeile highlighten ────────────────────────────────
        @app.callback(
            Output({"type": "sidebar-item", "name": ALL}, "style"),
            Input("v3-selected-strategy", "data"),
            Input("v3-active-tab",        "data"),
        )
        def _highlight_sidebar_item(selected, active_tab):
            from src.view.chart_builder import (
                SIDEBAR_CHILD_STYLE, SIDEBAR_CHILD_STYLE_ACTIVE,
                SIDEBAR_ITEM_STYLE, SIDEBAR_ITEM_STYLE_ACTIVE,
            )
            styles = []
            for out in callback_context.outputs_list:
                name = out["id"]["name"]
                # WALLET hat keine Strategie-Auswahl (v3-selected-strategy
                # ist None, sobald WALLET aktiv ist) — sein Highlight hängt
                # stattdessen am aktiven Tab.
                is_active = (active_tab == "wallet") if name == "wallet" \
                            else name == selected
                if "[" in name:
                    styles.append(SIDEBAR_CHILD_STYLE_ACTIVE if is_active
                                  else SIDEBAR_CHILD_STYLE)
                else:
                    styles.append(SIDEBAR_ITEM_STYLE_ACTIVE if is_active
                                  else SIDEBAR_ITEM_STYLE)
            return styles

        # ── LIVE-Sidebar: gewähltes Leg orange hervorheben ───────────────────
        @app.callback(
            Output({"type": "v3-live-leg", "name": ALL}, "style"),
            Input("v3-live-selected-leg", "data"),
        )
        def _highlight_live_leg(selected_leg):
            from src.view.chart_builder import SIDEBAR_ITEM_STYLE, SIDEBAR_ITEM_STYLE_ACTIVE
            from src.view.tabs.live import LEG_SEPARATOR
            selected_key = None
            if selected_leg:
                selected_key = f"{selected_leg.get('strategy')}{LEG_SEPARATOR}{selected_leg.get('ticker')}"

            # Inaktive Legs werden gar nicht mehr gerendert (siehe _sidebar
            # oben) — hier tauchen nur noch aktive Legs als Outputs auf.
            styles = []
            for out in callback_context.outputs_list:
                is_active = out["id"]["name"] == selected_key
                styles.append(SIDEBAR_ITEM_STYLE_ACTIVE if is_active else SIDEBAR_ITEM_STYLE)
            return styles

        # ── DEV-Sidebar: gewählte Datei orange hervorheben ───────────────────
        @app.callback(
            Output({"type": "v3-dev-file", "name": ALL}, "style"),
            Input("v3-editor-file", "data"),
        )
        def _highlight_dev_file(selected_file):
            from src.view.chart_builder import SIDEBAR_ITEM_STYLE, SIDEBAR_ITEM_STYLE_ACTIVE
            # paddingRight wie beim Initial-Render in _sidebar (Platz für "×").
            style_base = {**SIDEBAR_ITEM_STYLE, "paddingRight": "28px"}
            style_active = {**SIDEBAR_ITEM_STYLE_ACTIVE, "paddingRight": "28px"}
            styles = []
            for out in callback_context.outputs_list:
                is_active = out["id"]["name"] == selected_file
                styles.append(style_active if is_active else style_base)
            return styles

        # ── Sidebar collapse ─────────────────────────────────────────────────
        @app.callback(
            Output("v3-sidebar", "style"),
            Output("v3-sidebar-collapse", "children"),
            Input("v3-sidebar-collapse", "n_clicks"),
            State("v3-sidebar", "style"),
            prevent_initial_call=True,
        )
        def _toggle_sidebar(n, style):
            style = dict(style or {})
            collapsed = style.get("width") == "0px"
            if collapsed:
                style.update({"width": "220px", "minWidth": "220px", "opacity": "1"})
                return style, "◀"
            style.update({"width": "0px", "minWidth": "0px", "opacity": "0"})
            return style, "▶"

        # ── Main content router ──────────────────────────────────────────────
        @app.callback(
            Output("v3-main-content", "children"),
            Input("v3-mode",              "data"),
            Input("v3-active-tab",        "data"),
            Input("v3-selected-strategy", "data"),
            # State statt Input: ein Datei-/Leg-Wechsel innerhalb des
            # bereits aktiven EDITOR-/CHART-Tabs soll NICHT den ganzen
            # Main-Content neu bauen (das würde mit den content-ladenden
            # Callbacks von editor.py/live.py um dieselben Kind-Komponenten
            # wettlaufen) — nur zum Entscheiden Placeholder-vs-Inhalt beim
            # eigentlichen Tab-Wechsel bzw. bei neu angelegten Dateien gelesen.
            State("v3-editor-file",       "data"),
            State("v3-live-selected-leg", "data"),
            # State (nicht Input): nur der initiale Tab-Wechsel zu Registry/
            # Scanner soll die Auswahl übernehmen — spätere Sidebar-Klicks
            # laufen über die eigenen _refresh_registry_on_hypothesis_change/
            # _refresh_scanner_on_hypothesis_change-Callbacks in research.py,
            # sonst würde JEDER Hypothesen-Klick auch das Board neu bauen.
            State("v3-res-selected-hypothesis", "data"),
            # Echter Input (nicht State), bewusst zuletzt deklariert: wird
            # NUR beim Anlegen einer neuen Strategie-Datei hochgezählt
            # (selten, bewusste Aktion). Ohne das bliebe der SCS-Platzhalter
            # stehen, wenn eine neue Datei angelegt wird während active_tab
            # schon "editor" ist (z.B. nach direktem Klick auf den EDITOR-
            # Top-Tab ohne vorherige Datei-Auswahl) — dann ändert sich
            # v3-active-tab nicht und dieser Callback würde sonst nicht neu
            # feuern.
            Input("v3-dev-files-refresh", "data"),
        )
        def _render_main(mode, tab, selected_strategy=None,
                          editor_file=None, live_selected_leg=None,
                          selected_hypothesis=None,
                          _dev_files_refresh=0):
            if mode == "research":
                from src.view.tabs.research import scanner_layout, registry_layout
                if tab == "scanner":  return scanner_layout(
                    selected_hypothesis=selected_hypothesis)
                if tab == "registry": return registry_layout(
                    selected_hypothesis=selected_hypothesis)
            if mode == "lifecycle":
                if tab == "board":
                    from src.view.tabs.lifecycle import lifecycle_layout
                    return lifecycle_layout(strats)
            if mode == "dev":
                if tab == "editor":
                    # Kein Datei-Klick (noch) erfolgt — die alte stille
                    # Default-Anzeige (leerer Editor mit Hinweistext) wird
                    # durch den einheitlichen SCS-Platzhalter ersetzt.
                    if not editor_file:
                        from src.view.theme import branding_placeholder
                        return branding_placeholder()
                    from src.view.tabs.editor import editor_layout
                    return editor_layout(initial_file=editor_file)
                if tab == "config":
                    from src.view.tabs.config_tab import config_layout
                    return config_layout()
            if mode == "portfolio":
                # Portfolio-Tabs sind nach dem Run unveränderlich (final_df etc.
                # ändert sich nicht mehr) — Layout einmal bauen und cachen.
                # Bewusst kein setdefault: das würde den Builder bei jedem
                # Aufruf ausführen und den Cache wirkungslos machen.
                if tab == "wallet":
                    if tab not in layout_cache:
                        from src.view.tabs.wallet import wallet_layout
                        layout_cache[tab] = wallet_layout(strats, manifest=manifest)
                    return layout_cache[tab]
                if tab == "analyse":
                    # Cache-Key enthält die gewählte Strategie — pro
                    # Sidebar-Auswahl ein eigenes, unveränderliches Layout.
                    cache_key = f"analyse::{selected_strategy or ''}"
                    if cache_key not in layout_cache:
                        import src.view.tabs.analyse as _analyse_tab
                        layout_cache[cache_key] = _analyse_tab.analyse_layout(
                            strats, strategy_name=selected_strategy)
                    return layout_cache[cache_key]
                if tab == "trades":
                    cache_key = f"trades::{selected_strategy or ''}"
                    if cache_key not in layout_cache:
                        import src.view.tabs.trades as _trades_tab
                        layout_cache[cache_key] = _trades_tab.trades_layout(
                            strats, strategy_name=selected_strategy)
                    return layout_cache[cache_key]
            if mode == "live":
                # Layouts sind statisch (alle Dynamik läuft über Callbacks) —
                # cachen wie die Portfolio-Tabs.
                if tab == "chart":
                    # Kein Leg (noch) gewählt — statt stillschweigend auf ein
                    # Default-Symbol zu springen, zeigt CHART wie ANALYSE/
                    # TRADES den SCS-Platzhalter. ANALYSE/TRADES in LIVE
                    # bleiben bewusst ungegated (M6: aggregieren immer alle
                    # Strategien, keine Leg-Auswahl nötig).
                    if not live_selected_leg:
                        from src.view.theme import branding_placeholder
                        return branding_placeholder()
                    # Cache-Key enthält den Ticker (wie ANALYSE/TRADES ihn
                    # pro Strategie cachen) — sonst würde ein Leg-Wechsel bei
                    # bereits aktivem CHART-Tab einen alten Layout mit dem
                    # falschen Symbol zurückliefern, siehe live_layout()-Doku.
                    ticker = live_selected_leg.get("ticker")
                    cache_key = f"live::{ticker}"
                    if cache_key not in layout_cache:
                        from src.view.tabs.live import live_layout
                        layout_cache[cache_key] = live_layout(initial_symbol=ticker)
                    return layout_cache[cache_key]
                if tab == "analyse":
                    if "live-analyse" not in layout_cache:
                        from src.view.tabs.live_analyse import live_analyse_layout
                        layout_cache["live-analyse"] = live_analyse_layout()
                    return layout_cache["live-analyse"]
                if tab == "trades":
                    if "live-trades" not in layout_cache:
                        from src.view.tabs.live_trades import live_trades_layout
                        layout_cache["live-trades"] = live_trades_layout()
                    return layout_cache["live-trades"]
            if mode == "deployed" and tab == "overview":
                from src.view.theme import branding_placeholder
                return branding_placeholder(
                    message="DEPLOYED — geplant: Strategien mit Status "
                            "DEPLOYED laufen hier künftig mit echtem Kapital, "
                            "sobald eine Börsenanbindung existiert.")
            from src.view.theme import branding_placeholder
            return branding_placeholder()

        # ── Sidebar DEV-file click → editor file store + Tab-Navigation ──────
        # Erster Klick aus dem Placeholder-Zustand → Home-Tab (EDITOR). Ist
        # bereits ein DEV-Tab aktiv (EDITOR oder CONFIG), bleibt er stehen.
        @app.callback(
            Output("v3-editor-file", "data", allow_duplicate=True),
            Output("v3-active-tab",  "data", allow_duplicate=True),
            Input({"type": "v3-dev-file", "name": ALL}, "n_clicks"),
            State("v3-active-tab", "data"),
            State("v3-editor-file", "data"),
            prevent_initial_call=True,
        )
        def _open_dev_file(n_clicks_list, active_tab, editor_file):
            dev_tab_ids = {tab_id for _, tab_id in _MODE_TABS["dev"]}
            resolved = resolve_sidebar_click(
                n_clicks_list=n_clicks_list,
                triggered_id=callback_context.triggered_id,
                active_tab=active_tab, mode_tab_ids=dev_tab_ids,
                home_tab=_HOME_TAB["dev"],
                is_selected=lambda t: t.get("name") == editor_file)
            if resolved is None:
                return no_update, no_update
            trig, new_tab = resolved
            if trig is None:
                # Bereits geöffnete Datei erneut geklickt → abwählen, zurück
                # auf den SCS-Platzhalter (Tab bleibt sticky stehen).
                return None, new_tab
            return trig.get("name", no_update), new_tab

        # ── Sidebar DEV: "+ NEUE STRATEGIE" fragt den Namen per Browser-Prompt
        # ab (clientside — kein separates Eingabefeld nötig), legt die Datei
        # aus dem Template an, wählt sie sofort aus und stößt einen Sidebar-
        # Rebuild an, damit sie in der Dateiliste auftaucht.
        app.clientside_callback(
            """
            function(n_clicks) {
                if (!n_clicks) { return window.dash_clientside.no_update; }
                const name = window.prompt("Name der neuen Strategie-Datei:");
                if (!name || !name.trim()) { return window.dash_clientside.no_update; }
                return name.trim();
            }
            """,
            Output("v3-dev-new-name", "data"),
            Input("v3-dev-new-btn", "n_clicks"),
            prevent_initial_call=True,
        )

        @app.callback(
            Output("v3-editor-file",       "data", allow_duplicate=True),
            Output("v3-active-tab",        "data", allow_duplicate=True),
            Output("v3-dev-files-refresh", "data", allow_duplicate=True),
            Output("v3-dev-new-feedback",  "children"),
            Input("v3-dev-new-name", "data"),
            State("v3-active-tab", "data"),
            State("v3-dev-files-refresh", "data"),
            prevent_initial_call=True,
        )
        def _create_dev_file(name, active_tab, refresh_count):
            from src.view.api.strategy_api import new_strategy_file
            name = (name or "").strip()
            if not name:
                return no_update, no_update, no_update, no_update
            final_name, err = new_strategy_file(name)
            if err:
                return no_update, no_update, no_update, html.Div(
                    f"Fehler: {err}", style={"color": _C_RED})
            dev_tab_ids = {tab_id for _, tab_id in _MODE_TABS["dev"]}
            new_tab = active_tab if active_tab in dev_tab_ids else _HOME_TAB["dev"]
            return (final_name, new_tab, (refresh_count or 0) + 1,
                    html.Div(f"✓ {final_name} angelegt", style={"color": _C_GREEN}))

        # ── DEV-Sidebar: "×" klicken → Bestätigungsdialog ────────────────────
        @app.callback(
            Output("v3-dev-file-pending-delete", "data"),
            Output("v3-dev-file-confirm-delete", "displayed"),
            Input({"type": "v3-dev-file-delete", "name": ALL}, "n_clicks"),
            prevent_initial_call=True,
        )
        def _ask_delete_dev_file(n_clicks_list):
            trig = callback_context.triggered_id
            if not is_real_click(n_clicks_list, trig):
                return no_update, no_update
            return trig.get("name"), True

        # ── DEV-Sidebar: Dialog bestätigt → Datei löschen + Sidebar/Editor
        # aktualisieren. War die gelöschte Datei gerade im Editor offen, wird
        # er zurück auf den Placeholder gesetzt (v3-editor-file → None).
        @app.callback(
            Output("v3-dev-files-refresh", "data", allow_duplicate=True),
            Output("v3-editor-file", "data", allow_duplicate=True),
            Input("v3-dev-file-confirm-delete", "submit_n_clicks"),
            State("v3-dev-file-pending-delete", "data"),
            State("v3-dev-files-refresh", "data"),
            State("v3-editor-file", "data"),
            prevent_initial_call=True,
        )
        def _delete_dev_file(_n, name, refresh_count, editor_file):
            from src.view.api.strategy_api import delete_strategy_file
            if not name:
                return no_update, no_update
            delete_strategy_file(name)
            new_editor_file = None if editor_file == name else no_update
            return (refresh_count or 0) + 1, new_editor_file

        # ── Sidebar: Research-Karte klickt → Hypothesen-Auswahl + Tab-Nav ────
        # Klick auf eine bereits gewaehlte Karte waehlt sie ab (None) —
        # generisches is_selected aus resolve_sidebar_click, siehe
        # sidebar_nav.py. Kein separater "ALLE"-Eintrag mehr (siehe _sidebar):
        # Abwählen ist der einzige Weg zurück zur ungefilterten Sicht,
        # dasselbe Prinzip wie bei Strategien in PORTFOLIO.
        @app.callback(
            Output("v3-res-selected-hypothesis", "data", allow_duplicate=True),
            Output("v3-active-tab", "data", allow_duplicate=True),
            Input({"type": "v3-res-card", "id": ALL}, "n_clicks"),
            State("v3-active-tab", "data"),
            State("v3-res-selected-hypothesis", "data"),
            prevent_initial_call=True,
        )
        def _select_research_card(n_clicks_list, active_tab, selected_hypothesis):
            research_tab_ids = {tab_id for _, tab_id in _MODE_TABS["research"]}
            resolved = resolve_sidebar_click(
                n_clicks_list=n_clicks_list,
                triggered_id=callback_context.triggered_id,
                active_tab=active_tab, mode_tab_ids=research_tab_ids,
                home_tab=_HOME_TAB["research"],
                is_selected=lambda t: t.get("id") == selected_hypothesis)
            if resolved is None:
                return no_update, no_update
            trig, new_tab = resolved
            if trig is None:
                # Bereits gewaehlte Karte erneut geklickt -> abwaehlen.
                return None, new_tab
            return trig.get("id"), new_tab

        # ── Sidebar: gewaehlte Hypothese orange hervorheben ──────────────────
        @app.callback(
            Output({"type": "v3-res-card", "id": ALL}, "style"),
            Input("v3-res-selected-hypothesis", "data"),
        )
        def _highlight_research_card(selected_hypothesis):
            from src.view.chart_builder import (
                SIDEBAR_CHILD_STYLE, SIDEBAR_CHILD_STYLE_ACTIVE,
            )
            # paddingRight wie beim Initial-Render in _sidebar (Platz für "×").
            style_base = {**SIDEBAR_CHILD_STYLE, "paddingRight": "28px"}
            style_active = {**SIDEBAR_CHILD_STYLE_ACTIVE, "paddingRight": "28px"}
            styles = []
            for out in callback_context.outputs_list:
                card_id = out["id"]["id"]
                is_active = card_id == selected_hypothesis
                styles.append(style_active if is_active else style_base)
            return styles

        # ── RESEARCH-Sidebar: "×" klicken → Bestätigungsdialog ───────────────
        @app.callback(
            Output("v3-res-sidebar-pending-delete", "data"),
            Output("v3-res-sidebar-confirm-delete", "displayed"),
            Input({"type": "v3-res-sidebar-delete", "id": ALL}, "n_clicks"),
            prevent_initial_call=True,
        )
        def _ask_delete_research_sidebar_card(n_clicks_list):
            trig = callback_context.triggered_id
            if not is_real_click(n_clicks_list, trig):
                return no_update, no_update
            return trig.get("id"), True

        # ── RESEARCH-Sidebar: Dialog bestätigt → Karte aus Board entfernen ───
        # War die gelöschte Karte gerade ausgewählt, wird die Auswahl
        # zurückgesetzt (analog zum Editor-Reset bei DEV-Dateilöschung).
        @app.callback(
            Output("v3-res-board-refresh", "data", allow_duplicate=True),
            Output("v3-res-selected-hypothesis", "data", allow_duplicate=True),
            Input("v3-res-sidebar-confirm-delete", "submit_n_clicks"),
            State("v3-res-sidebar-pending-delete", "data"),
            State("v3-res-board-refresh", "data"),
            State("v3-res-selected-hypothesis", "data"),
            prevent_initial_call=True,
        )
        def _delete_research_sidebar_card(_n, card_id, tick, selected_hypothesis):
            from src.research.signal_registry import load_board, save_board
            if not card_id:
                return no_update, no_update
            board = load_board()
            board["cards"] = [c for c in board["cards"] if c["id"] != card_id]
            save_board(board)
            new_selected = None if selected_hypothesis == card_id else no_update
            return (tick or 0) + 1, new_selected

        # ── Docs panel ───────────────────────────────────────────────────────
        from src.view.callbacks import _DOCS

        @app.callback(
            Output("v3-docs-panel", "className"),
            Input("v3-docs-open",  "n_clicks"),
            Input("v3-docs-close", "n_clicks"),
            prevent_initial_call=True,
        )
        def _toggle_docs(_open, _close):
            if callback_context.triggered_id == "v3-docs-open":
                return "docs-panel"
            return "docs-panel docs-panel-hidden"

        @app.callback(
            output=Output("v3-docs-active", "data"),
            inputs=[Input(f"v3-doc-tab-{key}", "n_clicks") for _, key, _ in _DOCS],
            prevent_initial_call=True,
        )
        def _set_active_doc(*_):
            for _, key, _ in _DOCS:
                if callback_context.triggered_id == f"v3-doc-tab-{key}":
                    return key
            return no_update

        @app.callback(
            output=[Output("v3-docs-iframe", "src"),
                    Output("v3-docs-subtitle", "children")]
                   + [Output(f"v3-doc-tab-{key}", "className") for _, key, _ in _DOCS],
            inputs=Input("v3-docs-active", "data"),
        )
        def _update_docs_view(active):
            subtitle = next(q for _, k, q in _DOCS if k == active)
            classes  = ["doc-tab doc-tab-active" if key == active else "doc-tab"
                        for _, key, _ in _DOCS]
            return [f"/docs/{active}.html", subtitle] + classes

        # ── Tab callbacks of inner modules ──────────────────────────────────
        try:
            from src.view.tooling.completions import generate_completions
            completions_path = (
                Path(__file__).resolve().parent
                / "assets" / "generated" / "completions.json"
            )
            generate_completions(completions_path)
        except Exception:
            _log.exception("Editor-Completions konnten nicht generiert werden")
        try:
            from src.view.tabs.editor import register_editor_callbacks
            register_editor_callbacks(app)
        except ImportError:
            pass
        try:
            from src.view.tabs.config_tab import register_config_callbacks
            register_config_callbacks(app)
        except ImportError:
            pass
        try:
            from src.view.tabs.research import register_research_callbacks
            register_research_callbacks(app)
        except ImportError:
            pass
        try:
            from src.view.tabs.lifecycle import register_lifecycle_callbacks
            register_lifecycle_callbacks(app, strats)
        except ImportError:
            pass
        try:
            from src.view.tabs.trades import register_trades_callbacks
            register_trades_callbacks(app, strats)
        except ImportError:
            pass
        try:
            from src.view.tabs.wallet import register_wallet_callbacks
            register_wallet_callbacks(app)
        except ImportError:
            pass
        try:
            from src.view.tabs.live import register_live_callbacks
            register_live_callbacks(app)
        except ImportError:
            pass
        try:
            from src.view.tabs.live_analyse import register_live_analyse_callbacks
            register_live_analyse_callbacks(app, strats)
        except ImportError:
            pass
        try:
            from src.view.tabs.live_trades import register_live_trades_callbacks
            register_live_trades_callbacks(app)
        except ImportError:
            pass


if __name__ == "__main__":
    v = VisualizerV3()
    v.show()
