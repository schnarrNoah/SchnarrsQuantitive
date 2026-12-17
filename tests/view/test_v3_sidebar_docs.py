"""
TDD für die v3-Fixes vom 2026-07-11:

1. SCS-Header: v3 lädt layout.html via load_index_string — das SCS-Branding
   fehlte in jeder neuen Version, weil der Aufruf vergessen wurde.
2. Sidebar-Wiring: Folder-Toggle + Strategie-Auswahl existierten nur in
   callbacks.py (v2) — in v3 blieben die Legs unsichtbar und Klicks tot.
3. Doppelter COMPARE-Button: build_sidebar() rendert "◆  COMPARE", v3 hat
   COMPARE bereits im Tab-Strip.
4. Docs-Panel: v3 hatte nur den DOCS-Button, keine Route/Panel/Callbacks.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest
from dash import html

from src.view.data_prep import make_strat_dict


def _sample_df(*, n_days: int = 5, bars_per_day: int = 4) -> pl.DataFrame:
    ts, pnl = [], []
    balance = 10_000.0
    for d in range(n_days):
        for b in range(bars_per_day):
            ts.append(datetime(2026, 1, 5) + timedelta(days=d, hours=b))
            balance += 10.0 * (1 if (d + b) % 3 else -1)
            pnl.append(balance)
    return pl.DataFrame({
        "t":     pl.Series(ts, dtype=pl.Datetime("us")),
        "pnl_x": pl.Series(pnl, dtype=pl.Float64),
    })


def _make(name: str, *, role: str = "superstrat") -> dict:
    entry = make_strat_dict(
        name=name, df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None, role=role,
    )
    assert entry is not None
    return entry


@pytest.fixture()
def strats_dict() -> dict:
    """Eine Gruppe mit zwei Legs (klappbarer Folder) + eine Einzelstrategie."""
    entries = [
        _make("Alpha [BTC]", role="leg"),
        _make("Alpha [ETH]", role="leg"),
        _make("Beta"),
    ]
    return {e["name"]: e for e in entries}


def _build_app(strats_dict):
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = strats_dict
    return v._build_app()


# ── 1. SCS-Header ────────────────────────────────────────────────────────────

def test_v3_index_string_contains_scs_branding(strats_dict):
    app = _build_app(strats_dict)
    assert "SCS" in app.index_string
    assert "Schnarr Capital Systems" in app.index_string


# ── 2. Sidebar-Wiring ────────────────────────────────────────────────────────

def test_v3_registers_sidebar_folder_toggle(strats_dict):
    """Der MATCH-Callback zum Auf-/Zuklappen der Leg-Folder muss in v3
    registriert sein — sonst bleiben die Legs für immer display:none."""
    app = _build_app(strats_dict)
    assert any("sidebar-folder-children" in key for key in app.callback_map), \
        "Folder-Toggle-Callback fehlt in v3"


def test_v3_registers_sidebar_item_selection(strats_dict):
    app = _build_app(strats_dict)
    assert any("v3-selected-strategy" in key for key in app.callback_map), \
        "Sidebar-Item-Callback (Strategie-Auswahl) fehlt in v3"


def test_v3_layout_has_selected_strategy_store(strats_dict):
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = strats_dict
    layout = v._layout()
    assert "v3-selected-strategy" in str(layout)


def test_render_main_honors_selected_strategy(strats_dict, monkeypatch):
    """ANALYSE muss die per Sidebar gewählte Strategie rendern,
    nicht stur die erste."""
    import src.view.tabs.analyse as analyse_mod

    seen: list = []

    def recording_layout(strats, **kwargs):
        seen.append(kwargs.get("strategy_name"))
        return html.Div("stub")

    monkeypatch.setattr(analyse_mod, "analyse_layout", recording_layout)
    app = _build_app(strats_dict)
    fn = app.callback_map["v3-main-content.children"]["callback"].__wrapped__
    fn("portfolio", "analyse", "Alpha [ETH]")
    assert seen == ["Alpha [ETH]"]


def test_render_main_caches_per_strategy(strats_dict):
    app = _build_app(strats_dict)
    fn = app.callback_map["v3-main-content.children"]["callback"].__wrapped__
    first_eth  = fn("portfolio", "analyse", "Alpha [ETH]")
    first_btc  = fn("portfolio", "analyse", "Alpha [BTC]")
    second_eth = fn("portfolio", "analyse", "Alpha [ETH]")
    assert first_eth is second_eth
    assert first_eth is not first_btc


def test_analyse_layout_accepts_strategy_name(strats_dict):
    from src.view.tabs.analyse import analyse_layout
    out = analyse_layout(strats_dict, strategy_name="Beta")
    assert isinstance(out, html.Div)
    assert "Keine Backtest-Daten" not in str(out)


def test_trades_layout_accepts_strategy_name(strats_dict):
    from src.view.tabs.trades import trades_layout
    out = trades_layout(strats_dict, strategy_name="Beta")
    assert isinstance(out, html.Div)
    assert "Keine Backtest-Daten" not in str(out)


# ── DEV: "+ NEU" legt eine Strategie-Datei an ───────────────────────────────

def test_dev_sidebar_has_new_file_input(strats_dict):
    app = _build_app(strats_dict)
    sidebar_fn = app.callback_map["v3-sidebar-content.children"]["callback"].__wrapped__
    out = str(sidebar_fn("dev", 0))
    assert "v3-dev-new-name" in out
    assert "v3-dev-new-btn" in out


def _create_dev_file_fn(app):
    key = next(k for k in app.callback_map if "v3-dev-new-feedback" in k)
    return app.callback_map[key]["callback"].__wrapped__


def test_create_dev_file_selects_it_and_bumps_refresh(strats_dict, tmp_path, monkeypatch):
    import src.view.api.strategy_api as sapi
    monkeypatch.setattr(sapi, "STRATEGY_DIR", tmp_path)
    (tmp_path / "_template.py").write_text("# template\n")

    app = _build_app(strats_dict)
    fn = _create_dev_file_fn(app)
    editor_file, new_tab, refresh, feedback = fn("my_new_strat", None, 0)

    assert editor_file == "my_new_strat.py"
    assert new_tab == "editor"
    assert refresh == 1
    assert "angelegt" in str(feedback)
    assert (tmp_path / "my_new_strat.py").read_text() == "# template\n"


def test_create_dev_file_rejects_empty_name(strats_dict):
    from dash import no_update
    app = _build_app(strats_dict)
    fn = _create_dev_file_fn(app)
    editor_file, new_tab, refresh, feedback = fn("  ", None, 0)

    assert editor_file is no_update
    assert new_tab is no_update
    assert refresh is no_update
    assert feedback is no_update


def test_create_dev_file_reports_existing_name(strats_dict, tmp_path, monkeypatch):
    from dash import no_update
    import src.view.api.strategy_api as sapi
    monkeypatch.setattr(sapi, "STRATEGY_DIR", tmp_path)
    (tmp_path / "_template.py").write_text("")
    (tmp_path / "dup.py").write_text("")

    app = _build_app(strats_dict)
    fn = _create_dev_file_fn(app)
    editor_file, new_tab, refresh, feedback = fn("dup", None, 0)

    assert editor_file is no_update
    assert "already exists" in str(feedback)


def test_dev_new_button_prompts_via_clientside_callback(strats_dict):
    """Der Name wird per window.prompt() abgefragt (Klick auf den Button
    allein legt noch nichts an) — kein separates Eingabefeld mehr."""
    app = _build_app(strats_dict)
    cb = app.callback_map["v3-dev-new-name.data"]
    assert "callback" not in cb  # clientside — kein Python-Callable
    assert [inp["id"] for inp in cb["inputs"]] == ["v3-dev-new-btn"]


def test_render_main_refreshes_when_file_created_on_already_active_editor_tab(strats_dict):
    """Regression: Klick direkt auf den EDITOR-Top-Tab (ohne Datei-Auswahl)
    zeigt den SCS-Platzhalter, active_tab ist bereits 'editor'. Legt man von
    dort aus eine neue Datei an, ändert sich v3-active-tab NICHT (bleibt
    'editor') — ohne den v3-dev-files-refresh-Input würde _render_main nie
    neu feuern und der Platzhalter bliebe fälschlich stehen."""
    app = _build_app(strats_dict)
    fn = app.callback_map["v3-main-content.children"]["callback"].__wrapped__
    # Vorher: schon auf EDITOR, aber noch keine Datei gewählt.
    before = str(fn("dev", "editor", None, None, None, 0))
    assert "scs-placeholder" in before
    # Datei wurde angelegt: editor_file gesetzt, active_tab bleibt "editor",
    # aber refresh-Zähler wurde hochgezählt (das ist der neue Input).
    after = str(fn("dev", "editor", None, "brand_new.py", None, 1))
    assert "scs-placeholder" not in after
    assert "v3-ace-editor" in after


def test_dev_sidebar_shows_newly_created_file(strats_dict, tmp_path, monkeypatch):
    """Der Sidebar-Rebuild (v3-dev-files-refresh als Input) muss neue
    Dateien zeigen, ohne dass der Modus gewechselt wird."""
    import src.view.api.strategy_api as sapi
    monkeypatch.setattr(sapi, "STRATEGY_DIR", tmp_path)
    (tmp_path / "existing.py").write_text("")

    app = _build_app(strats_dict)
    sidebar_fn = app.callback_map["v3-sidebar-content.children"]["callback"].__wrapped__
    before = str(sidebar_fn("dev", 0))
    assert "brand_new.py" not in before

    (tmp_path / "brand_new.py").write_text("")
    after = str(sidebar_fn("dev", 1))
    assert "brand_new.py" in after


# ── SCS-Platzhalter auch in DEV/EDITOR und LIVE/CHART ───────────────────────

def test_dev_editor_shows_placeholder_without_file(strats_dict):
    """Kein Datei-Klick erfolgt (editor_file leer) → SCS statt leerem
    Editor mit Hinweistext."""
    app = _build_app(strats_dict)
    fn = app.callback_map["v3-main-content.children"]["callback"].__wrapped__
    out = str(fn("dev", "editor", None, None))
    assert "scs-placeholder" in out
    assert "v3-ace-editor" not in out


def test_dev_editor_shows_real_editor_with_file(strats_dict):
    app = _build_app(strats_dict)
    fn = app.callback_map["v3-main-content.children"]["callback"].__wrapped__
    out = str(fn("dev", "editor", None, "strategy_foo.py"))
    assert "v3-ace-editor" in out
    assert "scs-placeholder" not in out


def test_live_chart_shows_placeholder_without_leg(strats_dict):
    """Kein Leg (noch) gewählt (v3-live-selected-leg leer) → SCS statt
    stillem Default-Symbol."""
    app = _build_app(strats_dict)
    fn = app.callback_map["v3-main-content.children"]["callback"].__wrapped__
    out = str(fn("live", "chart", None, None, None))
    assert "scs-placeholder" in out
    assert "v3-live-chart" not in out


def test_live_chart_shows_real_chart_with_leg(strats_dict):
    app = _build_app(strats_dict)
    fn = app.callback_map["v3-main-content.children"]["callback"].__wrapped__
    out = str(fn("live", "chart", None, None, {"strategy": "Alpha", "ticker": "BTCUSDT"}))
    assert "v3-live-chart" in out
    assert "scs-placeholder" not in out


def test_live_analyse_and_trades_stay_ungated(strats_dict):
    """M6-Entscheidung bleibt bestehen: ANALYSE/TRADES in LIVE aggregieren
    immer alle Strategien, unabhängig von einer Leg-Auswahl."""
    app = _build_app(strats_dict)
    fn = app.callback_map["v3-main-content.children"]["callback"].__wrapped__
    analyse_out = str(fn("live", "analyse", None, None, None))
    trades_out  = str(fn("live", "trades", None, None, None))
    assert "scs-placeholder" not in analyse_out
    assert "scs-placeholder" not in trades_out


# ── 3. Doppelter COMPARE-Button + Rautensymbol ──────────────────────────────

def test_v3_sidebar_has_no_compare_entry(strats_dict):
    """COMPARE lebt in v3 im Tab-Strip — die Sidebar darf weder den
    doppelten Button noch das ◆-Symbol enthalten."""
    app = _build_app(strats_dict)
    sidebar_fn = app.callback_map["v3-sidebar-content.children"]["callback"].__wrapped__
    out = str(sidebar_fn("portfolio"))
    assert "COMPARE" not in out
    assert "◆" not in out
    assert "Alpha" in out
    assert "Beta" in out


def test_v3_sidebar_contains_wallet_entry(strats_dict):
    """WALLET ist jetzt der oberste Sidebar-Eintrag im PORTFOLIO-Modus,
    kein Top-Tab mehr."""
    app = _build_app(strats_dict)
    sidebar_fn = app.callback_map["v3-sidebar-content.children"]["callback"].__wrapped__
    out = str(sidebar_fn("portfolio"))
    assert "WALLET" in out
    assert "Alpha" in out
    assert "Beta" in out


def test_build_sidebar_keeps_compare_for_v2(strats_dict):
    """v2 erreicht COMPARE weiterhin über die Sidebar (Default unverändert)."""
    from src.view.chart_builder import ChartBuilder
    builder = ChartBuilder(list(strats_dict.values()))
    assert "COMPARE" in str(builder.build_sidebar())
    assert "COMPARE" not in str(builder.build_sidebar(show_compare_button=False))


def test_build_sidebar_wallet_button_default_off(strats_dict):
    """v2 ruft build_sidebar() ohne show_wallet_button — WALLET darf dort
    nie auftauchen (Default muss False bleiben)."""
    from src.view.chart_builder import ChartBuilder
    builder = ChartBuilder(list(strats_dict.values()))
    assert "WALLET" not in str(builder.build_sidebar(show_compare_button=False))


def test_build_sidebar_wallet_button_when_enabled(strats_dict):
    from src.view.chart_builder import ChartBuilder
    builder = ChartBuilder(list(strats_dict.values()))
    out = str(builder.build_sidebar(show_compare_button=False,
                                     show_wallet_button=True))
    assert "WALLET" in out
    assert "'name':'wallet'" in out.replace(" ", "")


# ── 4. Docs-Panel ────────────────────────────────────────────────────────────

def test_v3_docs_route_registered(strats_dict):
    app = _build_app(strats_dict)
    rules = [r.rule for r in app.server.url_map.iter_rules()]
    assert "/docs/<path:filename>" in rules


def test_v3_layout_contains_docs_panel(strats_dict):
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = strats_dict
    out = str(v._layout())
    for component_id in ("v3-docs-panel", "v3-docs-iframe",
                         "v3-docs-close", "v3-docs-active"):
        assert component_id in out, f"{component_id} fehlt im v3-Layout"
    assert "/docs/asset_api.html" in out


def test_v3_docs_toggle_callback_registered(strats_dict):
    app = _build_app(strats_dict)
    assert any("v3-docs-panel" in key for key in app.callback_map), \
        "Docs-Toggle-Callback fehlt in v3"
