"""
Tests for the WALLET tab (src/view/tabs/wallet.py) — ported from the
former standalone v4 dashboard (tests/view/test_v4_layout.py, deleted).

Covers:
  - wallet_layout(strats, manifest=...) section behavior: header/KPI-strip
    (incl. the real flat portfolio_* override + "Ø " labels + only-legs
    empty hint), equity overlay, allocation bar, strategy table, trades
    table, tlog=None tolerance.
  - v3 mounting: WALLET is the first portfolio tab and the new default,
    rendered via the same layout_cache pattern as analyse/trades/compare.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest
from dash import html


def _collect_ids(component, found: set[str]) -> None:
    """Recursively collect all string component IDs from a Dash component tree."""
    if hasattr(component, "id") and isinstance(component.id, str):
        found.add(component.id)
    children = getattr(component, "children", None)
    if children is None:
        return
    if isinstance(children, (list, tuple)):
        for child in children:
            _collect_ids(child, found)
    elif hasattr(children, "id") or hasattr(children, "children"):
        _collect_ids(children, found)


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


def _sample_tlog() -> pl.DataFrame:
    return pl.DataFrame({
        "entry_idx":   [0, 4, 8],
        "direction":   [1, -1, 1],
        "pnl":         [12.5, -8.0, 20.0],
        "exit_reason": [0, 1, 0],
    })


def _make_strat_view(*, name: str = "Strat A", role: str = "superstrat", with_tlog: bool = True):
    from src.view.data_prep import make_strat_dict
    return make_strat_dict(
        name=name,
        df=_sample_df(),
        pnl_col="pnl_x",
        tlog=_sample_tlog() if with_tlog else None,
        mc_result={},
        wfo=None,
        regime=None,
        role=role,
    )


@pytest.fixture()
def strats_dict() -> dict:
    entry = _make_strat_view(name="Strat A", role="superstrat")
    return {entry["name"]: entry}


# ── Section behavior (ported from test_v4_layout.py) ────────────────────────

def test_wallet_layout_smoke_from_synthetic_strat_views():
    """wallet_layout(strats, manifest=...) builds a Div with required IDs."""
    from src.view.tabs.wallet import wallet_layout

    strats = [_make_strat_view(name="Strat A", role="superstrat")]
    layout = wallet_layout(strats, manifest={
        "config": {"backtest": {"balance": 10_000}}, "portfolio_validation": {},
    })

    assert isinstance(layout, html.Div)

    ids: set[str] = set()
    _collect_ids(layout, ids)

    required = {
        "wallet-header",
        "wallet-kpi-strip",
        "wallet-equity-chart",
        "wallet-allocation-chart",
        "wallet-strategy-table",
        "wallet-trades-table",
    }
    missing = required - ids
    assert not missing, f"Missing component IDs: {sorted(missing)}"


def test_wallet_layout_handles_missing_tlog_gracefully():
    """A strategy view with tlog=None must not raise while building the trades table."""
    from src.view.tabs.wallet import wallet_layout

    strats = [_make_strat_view(name="No Trades", role="superstrat", with_tlog=False)]
    layout = wallet_layout(strats, manifest={"config": {}, "portfolio_validation": {}})
    assert isinstance(layout, html.Div)


def test_wallet_kpi_strip_honors_real_flat_portfolio_validation_override():
    """PortfolioValidator.run()'s real, FLAT keys (portfolio_sharpe,
    portfolio_max_dd) override the locally-averaged Sharpe/MaxDD. There is
    no portfolio-level win_rate/pf, so those stay local averages and are
    labeled with an "Ø " prefix so they aren't mistaken for portfolio
    stats. n_trades always stays the local sum."""
    from src.view.tabs.wallet import _kpi_strip

    strats = [
        _make_strat_view(name="Strat A", role="superstrat"),
        _make_strat_view(name="Strat B", role="superstrat"),
    ]
    non_leg = [s for s in strats if s.get("role") != "leg"]

    portfolio_validation = {
        "portfolio_sharpe": 1.23,
        "portfolio_max_dd": 9.87,
    }

    kpi_div = _kpi_strip(non_leg, portfolio_validation)

    values = {}
    for box in kpi_div.children:
        label, value = box.children[0].children, box.children[1].children
        values[label] = value

    assert values["SHARPE"] == "1.23"
    assert values["MAX DD %"] == "9.9"
    assert "Ø WIN RATE %" in values
    assert "Ø PROFIT FACTOR" in values


def test_wallet_kpi_strip_falls_back_to_local_averages_without_portfolio_validation():
    """No portfolio_sharpe/max_dd present ⇒ all four KPIs are local averages,
    labeled with 'Ø ' so they're never mistaken for portfolio-level stats."""
    from src.view.tabs.wallet import _kpi_strip

    strats = [
        _make_strat_view(name="Strat A", role="superstrat"),
        _make_strat_view(name="Strat B", role="superstrat"),
    ]
    non_leg = [s for s in strats if s.get("role") != "leg"]

    kpi_div = _kpi_strip(non_leg, {})

    labels = {box.children[0].children for box in kpi_div.children}
    assert "Ø SHARPE" in labels
    assert "Ø MAX DD %" in labels
    assert "Ø WIN RATE %" in labels
    assert "Ø PROFIT FACTOR" in labels


def test_wallet_kpi_strip_shows_hint_when_only_leg_strategies_exist():
    """A wallet with only role=='leg' entries must not render a zero-valued
    KPI strip — it must show an explicit 'no portfolio data' hint instead."""
    from src.view.tabs.wallet import _kpi_strip

    kpi_div = _kpi_strip([], {})

    assert kpi_div.id == "wallet-kpi-strip"
    # Must not be the flex KPI-box row — a single text hint instead.
    assert isinstance(kpi_div.children, str)
    assert "Keine Portfolio-Daten" in kpi_div.children


def test_wallet_layout_empty_strats_returns_empty_state():
    """No strategies at all -> friendly empty state, no crash."""
    from src.view.tabs.wallet import wallet_layout

    layout = wallet_layout([], manifest={})
    assert isinstance(layout, html.Div)


# ── v3 mounting (TDD — RED before src/view/webviewer_v3.py changes) ─────────

def _render_main_fn(strats_dict):
    """Extracts the raw `_render_main` closure from the registered Dash
    callback (via `.__wrapped__`, bypassing the context wrapper)."""
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()
    return app.callback_map["v3-main-content.children"]["callback"].__wrapped__


def test_wallet_is_first_portfolio_tab():
    from src.view.webviewer_v3 import _MODE_TABS, _DEFAULT_TAB

    assert _MODE_TABS["portfolio"][0] == ("WALLET", "wallet")
    # Kein Auto-Default mehr — PORTFOLIO landet wie alle Modi auf dem
    # SCS-Placeholder, bis der Nutzer explizit einen Tab klickt.
    assert _DEFAULT_TAB["portfolio"] is None


def test_wallet_tab_renders_via_render_main(strats_dict):
    fn = _render_main_fn(strats_dict)
    layout = fn("portfolio", "wallet")
    assert isinstance(layout, html.Div)


def test_wallet_tab_layout_is_cached(strats_dict):
    """Same behavior as analyse/trades/compare: second call returns the
    identical cached object, not a freshly-built one."""
    fn = _render_main_fn(strats_dict)
    first = fn("portfolio", "wallet")
    second = fn("portfolio", "wallet")
    assert first is second


def test_wallet_tab_builder_runs_only_once(strats_dict, monkeypatch):
    import src.view.tabs.wallet as wallet_mod

    calls = {"n": 0}
    real_layout = wallet_mod.wallet_layout

    def counting_layout(strats, *, manifest):
        calls["n"] += 1
        return real_layout(strats, manifest=manifest)

    monkeypatch.setattr(wallet_mod, "wallet_layout", counting_layout)
    fn = _render_main_fn(strats_dict)
    fn("portfolio", "wallet")
    fn("portfolio", "wallet")
    assert calls["n"] == 1


# ── Manifest sourcing (artifact + channel mode) ─────────────────────────────

def test_artifact_mode_fills_manifest_from_run_directory(tmp_path):
    """save_run() -> VisualizerV3(run_directory=...) loads manifest.json
    (config balance, portfolio_validation) and tags the run id."""
    from src.view.result_store import save_run
    from src.view.webviewer_v3 import VisualizerV3

    run_dir = save_run(
        strategy_views=[_make_strat_view(name="Strat A", role="superstrat")],
        portfolio_validation={"portfolio_sharpe": 1.5},
        orchestrator_state={},
        results_root=tmp_path / "results",
        config_snapshot={"backtest": {"balance": 10_000}},
    )

    v = VisualizerV3(run_directory=run_dir)
    v._build_app()

    assert v._manifest["config"]["backtest"]["balance"] == 10_000
    assert v._manifest["portfolio_validation"]["portfolio_sharpe"] == 1.5
    assert v._manifest["_run_id"] == run_dir.name


def test_artifact_mode_manifest_failure_keeps_strats(tmp_path, monkeypatch):
    """A manifest load failure must not drop the loaded strategies —
    the wallet degrades to empty config/validation instead. (A corrupt
    manifest.json already fails load_run itself; this covers the
    manifest-only failure after a successful load_run.)"""
    from src.view import webviewer_v3
    from src.view.result_store import save_run
    from src.view.webviewer_v3 import VisualizerV3

    run_dir = save_run(
        strategy_views=[_make_strat_view(name="Strat A", role="superstrat")],
        portfolio_validation={},
        orchestrator_state={},
        results_root=tmp_path / "results",
    )

    def _raise(*, run_directory):
        raise OSError("manifest gone")

    monkeypatch.setattr(webviewer_v3, "load_manifest", _raise)

    v = VisualizerV3(run_directory=run_dir)
    v._build_app()

    assert "Strat A" in v._strats
    assert v._manifest == {}
