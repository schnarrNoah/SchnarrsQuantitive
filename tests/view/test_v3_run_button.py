"""
tests/view/test_v3_run_button.py — RUN, zusammengelegt mit dem
SPEICHERN-Button in DEV → CONFIG (config_tab.py).

Der frühere eigenständige RUN-Button in der Modus-Leiste (id="v3-run-button")
ist verschwunden — niemand ändert die Config ohne danach den Backtest laufen
zu lassen, also löst "💾 SPEICHERN & RUN" (id="v3-cfg-save-btn") beides in
einem Klick aus (config_tab.py::save_config_and_run).

Covers:
  - Layout: dcc.Interval(id="v3-run-poll", disabled=True) und
    dcc.Store(id="v3-run-active", data=False) existieren top-level (v._layout());
    config_layout() enthält den Save+Run-Button und den Status-Platzhalter
    (id="v3-run-status").
  - Save+Run-Callback: speichert die Config wie zuvor UND ruft
    trigger_backtest() (gepatcht an der Quelle — der Callback importiert es
    direkt, kein HTTP-Self-Call); "already running" -> Status spiegelt das,
    ohne den Poller zu aktivieren; Erfolg -> Poller aktiviert,
    v3-run-active=True, Status zeigt die PID.
  - Poll-Callback (bleibt in webviewer_v3.py): während des Laufs Status-Text
    aktualisieren; bei Ende mit returncode == 0 Poller deaktivieren,
    v3-run-active zurücksetzen, Artefakte neu laden (_reload_latest_run) und
    v3-active-tab bumpen für einen Re-Render; returncode != 0 -> Fehler-
    Status, kein Reload.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest
from dash import dcc


def _sample_df() -> pl.DataFrame:
    ts, pnl = [], []
    balance = 10_000.0
    for d in range(5):
        for b in range(4):
            ts.append(datetime(2026, 1, 5) + timedelta(days=d, hours=b))
            balance += 10.0 * (1 if (d + b) % 3 else -1)
            pnl.append(balance)
    return pl.DataFrame({
        "t":     pl.Series(ts, dtype=pl.Datetime("us")),
        "pnl_x": pl.Series(pnl, dtype=pl.Float64),
    })


@pytest.fixture()
def strats_dict() -> dict:
    from src.view.data_prep import make_strat_dict
    entry = make_strat_dict(
        name="Strat A", df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None,
    )
    return {entry["name"]: entry}


def _find_ids(component, found=None):
    """Recursively collects every Dash component id in a layout tree."""
    if found is None:
        found = set()
    comp_id = getattr(component, "id", None)
    if comp_id is not None:
        found.add(comp_id)
    children = getattr(component, "children", None)
    if children is None:
        return found
    if isinstance(children, (list, tuple)):
        for child in children:
            _find_ids(child, found)
    else:
        _find_ids(children, found)
    return found


def _isolate_config(tmp_path, monkeypatch):
    import src.view.api.config_api as config_api
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "backtest:\n  balance: 10000\n  risk_percent: 0.01\n"
        "  entry_fee_rate: 0.0005\n  exit_fee_rate: 0.0005\n"
        "active_strategies: []\n"
    )
    monkeypatch.setattr(config_api, "CONFIG_PATH", config_path)
    return config_path


def test_layout_has_run_poll_and_active_store_top_level():
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3()
    layout = v._layout()
    ids = _find_ids(layout)

    assert "v3-run-poll" in ids
    assert "v3-run-active" in ids
    # RUN lebt nicht mehr in der Modus-Leiste.
    assert "v3-run-button" not in ids


def test_config_layout_has_save_run_button_and_status():
    from src.view.tabs.config_tab import config_layout

    layout = config_layout()
    ids = _find_ids(layout)
    assert "v3-cfg-save-btn" in ids
    assert "v3-run-status" in ids


def test_run_poll_interval_starts_disabled():
    from src.view.webviewer_v3 import VisualizerV3

    v = VisualizerV3()
    layout = v._layout()

    def _find(component):
        if isinstance(component, dcc.Interval) and component.id == "v3-run-poll":
            return component
        children = getattr(component, "children", None)
        if children is None:
            return None
        if isinstance(children, (list, tuple)):
            for child in children:
                result = _find(child)
                if result is not None:
                    return result
        else:
            return _find(children)
        return None

    interval = _find(layout)
    assert interval is not None
    assert interval.disabled is True


def _callback(app, first_output_id):
    """Dash keys multi-output callbacks by a '...'-joined composite string
    starting with the first Output (plus a '@<hash>' suffix on every output
    when allow_duplicate=True is used) — strip the hash suffixes and match
    by prefix instead of spelling out the exact composite key."""
    for key, entry in app.callback_map.items():
        first_segment = key.split("...")[0].lstrip(".").split("@")[0]
        if first_segment == first_output_id:
            return entry["callback"].__wrapped__
    raise KeyError(first_output_id)


def _save_and_run(app, **kwargs):
    fn = _callback(app, "v3-cfg-yaml.value")
    defaults = dict(n=1, start=None, end=None, balance=None, risk=None,
                     fee_in=None, fee_out=None, active_indices=None)
    defaults.update(kwargs)
    return fn(**defaults)


def test_save_and_run_triggers_backtest_and_enables_poll(tmp_path, monkeypatch, strats_dict):
    from src.view.webviewer_v3 import VisualizerV3
    import src.view.api.backtest_api as backtest_api

    _isolate_config(tmp_path, monkeypatch)
    monkeypatch.setattr(backtest_api, "trigger_backtest", lambda: {"pid": 999})

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()

    _yaml, cfg_status, run_status, poll_disabled, run_active = _save_and_run(app)
    assert cfg_status == "✓ Gespeichert"
    assert "999" in run_status
    assert poll_disabled is False
    assert run_active is True


def test_save_and_run_already_running_does_not_touch_poll_state(tmp_path, monkeypatch, strats_dict):
    """Cold-start case: an externally started backtest is already running and
    the poller was never enabled. The error branch must only update the
    status text — no_update leaves the poll interval/store in their correct
    (disabled/False) initial state."""
    from dash import no_update
    from src.view.webviewer_v3 import VisualizerV3
    import src.view.api.backtest_api as backtest_api

    _isolate_config(tmp_path, monkeypatch)
    monkeypatch.setattr(
        backtest_api, "trigger_backtest",
        lambda: {"error": "already running", "pid": 123},
    )

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()

    _yaml, cfg_status, run_status, poll_disabled, run_active = _save_and_run(app)
    assert cfg_status == "✓ Gespeichert"
    assert "123" in run_status or "laufen" in run_status.lower() or "running" in run_status.lower()
    assert poll_disabled is no_update
    assert run_active is no_update


def test_save_and_run_while_own_run_active_does_not_disable_poll(tmp_path, monkeypatch, strats_dict):
    """Regression: a second click while a backtest is in flight gets the
    "already running" payload — it must NOT stomp the active poll cycle
    (interval back to disabled, v3-run-active back to False), otherwise the
    original run's completion is never observed and the UI stays stuck on
    "Läuft bereits" forever."""
    from dash import no_update
    from src.view.webviewer_v3 import VisualizerV3
    import src.view.api.backtest_api as backtest_api

    _isolate_config(tmp_path, monkeypatch)
    monkeypatch.setattr(backtest_api, "trigger_backtest", lambda: {"pid": 999})

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()

    # First click: starts the run, enables the poller.
    _yaml, _cfg_status, _run_status, poll_disabled, run_active = _save_and_run(app)
    assert poll_disabled is False
    assert run_active is True

    # Second click while the first run is still in flight.
    monkeypatch.setattr(
        backtest_api, "trigger_backtest",
        lambda: {"error": "already running", "pid": 999},
    )
    _yaml, _cfg_status, run_status, poll_disabled, run_active = _save_and_run(app, n=2)

    assert "999" in run_status
    # Must not clobber the active poll cycle — no_update keeps the interval
    # enabled and v3-run-active True so _run_poll still sees the run finish.
    assert poll_disabled is no_update
    assert run_active is no_update


def test_save_error_does_not_trigger_backtest(tmp_path, monkeypatch, strats_dict):
    """A write_config failure must short-circuit before trigger_backtest —
    running a backtest against a config that failed to save would be worse
    than not running at all."""
    from src.view.webviewer_v3 import VisualizerV3
    import src.view.tabs.config_tab as config_tab
    import src.view.api.backtest_api as backtest_api

    _isolate_config(tmp_path, monkeypatch)
    monkeypatch.setattr(config_tab, "write_config", lambda cfg: "boom")
    calls = []
    monkeypatch.setattr(backtest_api, "trigger_backtest", lambda: calls.append(1) or {"pid": 1})

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()

    from dash import no_update
    _yaml, cfg_status, run_status, poll_disabled, run_active = _save_and_run(app)
    assert "Fehler" in cfg_status
    assert not calls
    assert run_status is no_update
    assert poll_disabled is no_update
    assert run_active is no_update


def test_poll_while_running_updates_status_without_reload(tmp_path, monkeypatch, strats_dict):
    from src.view.webviewer_v3 import VisualizerV3
    import src.view.api.backtest_api as backtest_api

    monkeypatch.setattr(
        backtest_api, "backtest_status",
        lambda: {"running": True, "log": "line1\nline2", "returncode": None},
    )

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()
    reload_calls = []
    monkeypatch.setattr(v, "_reload_latest_run", lambda: reload_calls.append(1) or None)

    fn = _callback(app, "v3-run-poll.disabled")
    result = fn(1, True, "wallet")
    # (poll_disabled, run_active, status_text, status_style, active_tab)
    poll_disabled, run_active, status_text, status_style, active_tab = result
    assert poll_disabled is False
    assert not reload_calls


def test_poll_finished_success_reloads_and_disables_poll(tmp_path, monkeypatch, strats_dict):
    from src.view.webviewer_v3 import VisualizerV3
    import src.view.api.backtest_api as backtest_api

    monkeypatch.setattr(
        backtest_api, "backtest_status",
        lambda: {"running": False, "log": "", "returncode": 0},
    )

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()

    reload_calls = []
    monkeypatch.setattr(v, "_reload_latest_run", lambda: (reload_calls.append(1), "20260101T000000000000Z")[-1])

    fn = _callback(app, "v3-run-poll.disabled")
    poll_disabled, run_active, status_text, status_style, active_tab = fn(1, True, "wallet")

    assert poll_disabled is True
    assert run_active is False
    assert len(reload_calls) == 1
    assert "Fertig" in status_text


def test_poll_finished_failure_shows_error_status(tmp_path, monkeypatch, strats_dict):
    from src.view.webviewer_v3 import VisualizerV3
    from src.view.theme import C_RED
    import src.view.api.backtest_api as backtest_api

    monkeypatch.setattr(
        backtest_api, "backtest_status",
        lambda: {"running": False, "log": "", "returncode": 1},
    )

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()

    reload_calls = []
    monkeypatch.setattr(v, "_reload_latest_run", lambda: reload_calls.append(1) or None)

    fn = _callback(app, "v3-run-poll.disabled")
    poll_disabled, run_active, status_text, status_style, active_tab = fn(1, True, "wallet")

    assert poll_disabled is True
    assert run_active is False
    assert not reload_calls
    assert "1" in status_text
    assert status_style["color"] == C_RED


def test_poll_ignores_ticks_when_run_not_active(tmp_path, monkeypatch, strats_dict):
    """Guard against a stray poll tick firing after v3-run-active was already reset."""
    from src.view.webviewer_v3 import VisualizerV3
    import src.view.api.backtest_api as backtest_api

    called = []
    monkeypatch.setattr(
        backtest_api, "backtest_status",
        lambda: called.append(1) or {"running": False, "log": "", "returncode": 0},
    )

    v = VisualizerV3()
    v._strats = strats_dict
    app = v._build_app()

    fn = _callback(app, "v3-run-poll.disabled")
    result = fn(1, False, "wallet")
    assert not called
    assert all(r == pytest.importorskip("dash").no_update for r in result)
