"""
URL-Routing in v3: /{mode}/{tab}?strategy={name} via dcc.Location.

Deep-Links und Browser-Back funktionieren über den Init-Callback
(URL → Stores), der Sync-Callback (Stores → URL) hält die Adresszeile
aktuell. parse_url_state/build_url_state sind reine Funktionen.
"""
from __future__ import annotations

import pytest

from src.view.webviewer_v3 import build_url_state, parse_url_state

_NAMES = ("Alpha [BTC]", "Alpha [ETH]", "Beta")


# ── parse_url_state ──────────────────────────────────────────────────────────

def test_parse_mode_and_tab():
    assert parse_url_state(
        pathname="/portfolio/trades", search="", strategy_names=_NAMES,
    ) == ("portfolio", "trades", None)


def test_parse_strategy_from_query():
    mode, tab, selected = parse_url_state(
        pathname="/portfolio/analyse",
        search="?strategy=Alpha%20%5BBTC%5D",
        strategy_names=_NAMES,
    )
    assert (mode, tab, selected) == ("portfolio", "analyse", "Alpha [BTC]")


def test_parse_root_returns_defaults():
    # Kein Auto-Default-Tab mehr — landet auf dem SCS-Placeholder (tab=None).
    assert parse_url_state(
        pathname="/", search="", strategy_names=_NAMES,
    ) == ("portfolio", None, None)


def test_parse_unknown_mode_falls_back_to_defaults():
    assert parse_url_state(
        pathname="/kaputt/trades", search="", strategy_names=_NAMES,
    ) == ("portfolio", None, None)


def test_parse_unknown_tab_falls_back_to_mode_default():
    assert parse_url_state(
        pathname="/research/kaputt", search="", strategy_names=_NAMES,
    ) == ("research", None, None)


def test_parse_unknown_strategy_is_dropped():
    _, _, selected = parse_url_state(
        pathname="/portfolio/analyse",
        search="?strategy=Gibtsnicht",
        strategy_names=_NAMES,
    )
    assert selected is None


def test_parse_none_inputs_return_defaults():
    assert parse_url_state(
        pathname=None, search=None, strategy_names=_NAMES,
    ) == ("portfolio", None, None)


# ── build_url_state ──────────────────────────────────────────────────────────

def test_build_pathname_and_empty_search():
    assert build_url_state(
        mode="portfolio", tab="trades", selected_strategy=None,
    ) == ("/portfolio/trades", "")


def test_build_encodes_strategy():
    pathname, search = build_url_state(
        mode="portfolio", tab="analyse", selected_strategy="Alpha [BTC]",
    )
    assert pathname == "/portfolio/analyse"
    assert search == "?strategy=Alpha%20%5BBTC%5D"


def test_roundtrip():
    pathname, search = build_url_state(
        mode="portfolio", tab="analyse", selected_strategy="Alpha [ETH]",
    )
    assert parse_url_state(
        pathname=pathname, search=search, strategy_names=_NAMES,
    ) == ("portfolio", "analyse", "Alpha [ETH]")


# ── Verdrahtung in der App ───────────────────────────────────────────────────

def _build_app():
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = {}
    return v._build_app()


def test_layout_contains_location():
    from src.view.webviewer_v3 import VisualizerV3
    assert "v3-url" in str(VisualizerV3()._layout())


def test_url_sync_callback_registered():
    app = _build_app()
    assert any("v3-url.pathname" in key for key in app.callback_map), \
        "Sync-Callback (Stores → URL) fehlt"


def _apply_url_fn(strats=None):
    from src.view.webviewer_v3 import VisualizerV3
    v = VisualizerV3()
    v._strats = strats or {}
    app = v._build_app()
    key = next(k for k in app.callback_map
               if "v3-mode" in k and "v3-url" not in k.split("...")[0]
               and "v3-active-tab" in k and "v3-selected-strategy" in k
               and "v3-url-initialized" in k)
    return app.callback_map[key]["callback"].__wrapped__


def test_url_init_callback_applies_deep_link():
    """href → Stores, wenn diese Browser-Session bereits initialisiert ist
    (already_initialized=True — Sidebar-Klick über _sync_url, Browser-
    Zurück/Vor): Deep-Link setzt Modus/Tab/Strategie, unveränderte Werte
    bleiben no_update (verhindert Callback-Kaskaden)."""
    from dash import no_update

    fn = _apply_url_fn({"Beta": {"name": "Beta"}})

    # Deep-Link (bereits initialisiert): alles neu → alle drei Stores
    # werden gesetzt, v3-url-initialized bleibt True.
    out = fn("http://127.0.0.1:8050/portfolio/analyse?strategy=Beta",
             "portfolio", "wallet", None, True)
    assert out == ("portfolio", "analyse", "Beta", True) or \
           out == (no_update, "analyse", "Beta", True)

    # Unverändert: keine Updates an den drei Stores → keine Kaskade.
    out = fn("http://127.0.0.1:8050/portfolio/wallet",
             "portfolio", "wallet", None, True)
    assert out == (no_update, no_update, no_update, True)


def test_url_init_callback_ignores_stale_tab_on_page_load():
    """Erster Callback-Zyklus einer Browser-Session (already_initialized
    ist noch False, der Python-Default aus dem memory-Store) darf den Tab
    NICHT aus einer alten Adresszeile wiederherstellen. Sonst zeigt ein
    Browser-Refresh/Wiederöffnen immer wieder den zuletzt besuchten Tab
    statt des SCS-Placeholders. v3-url-initialized wird dabei auf True
    gesetzt, damit alle folgenden Href-Änderungen normal funktionieren."""
    fn = _apply_url_fn({"Beta": {"name": "Beta"}})

    # already_initialized=False, Adressleiste enthält trotzdem einen
    # "alten" Tab (wallet), der ignoriert werden muss.
    out = fn("http://127.0.0.1:8050/portfolio/wallet",
             "portfolio", "trades", None, False)
    assert out[1] is None
    assert out[3] is True
