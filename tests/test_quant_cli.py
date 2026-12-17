"""
Smoke tests for src/Quant.py's CLI dispatch — specifically the "view"
branch that opens the standalone dashboard (VisualizerV3, artifact mode).

Covers:
  (a) invalid/missing license -> friendly message printed, VisualizerV3.show()
      never called.
  (b) valid license -> VisualizerV3(run_directory=None).show() called, and
      no pipeline/data-sync work is triggered.
  (c) argv dispatch: ["Quant.py", "view"] hits the view branch before the
      data-sync / backtest path.

These are regression tests: run_view() and the argv dispatch already exist
on this branch, so they are expected to pass immediately — that's fine,
they guard against future regressions.
"""
from __future__ import annotations

import sys

import pytest

import src.Quant as quant
from src.core.license import LicenseError


class _RecordingVisualizerV3:
    """Stand-in for VisualizerV3 that records construction/show() calls."""

    instances: list["_RecordingVisualizerV3"] = []

    def __init__(self, channel=None, *, run_directory=None):
        self.run_directory = run_directory
        self.shown = False
        _RecordingVisualizerV3.instances.append(self)

    def show(self):
        self.shown = True


@pytest.fixture(autouse=True)
def _reset_recorder():
    _RecordingVisualizerV3.instances.clear()
    yield
    _RecordingVisualizerV3.instances.clear()


def test_run_view_with_invalid_license_prints_message_and_skips_dashboard(monkeypatch, capsys):
    """Invalid/missing license -> friendly message printed, VisualizerV3.show() never called."""
    def _raise(*args, **kwargs):
        raise LicenseError("missing")

    monkeypatch.setattr(quant.cfg.LICENSE, "validate", _raise)
    monkeypatch.setattr(
        "src.view.webviewer_v3.VisualizerV3", _RecordingVisualizerV3,
    )

    quant.run_view()

    captured = capsys.readouterr()
    assert "Lizenzkey" in captured.out
    assert not _RecordingVisualizerV3.instances


def test_run_view_with_valid_license_shows_dashboard_without_pipeline_work(monkeypatch):
    """Valid license -> VisualizerV3(run_directory=None).show() called, no pipeline/data-sync work."""
    monkeypatch.setattr(quant.cfg.LICENSE, "validate", lambda: None)
    monkeypatch.setattr(
        "src.view.webviewer_v3.VisualizerV3", _RecordingVisualizerV3,
    )

    pipeline_called = []
    monkeypatch.setattr(quant, "run_pipeline", lambda: pipeline_called.append(True))

    import src.data.ingest as ingest_mod

    def _fail_sync(self, *args, **kwargs):
        raise AssertionError("data sync must not run on the view path")

    monkeypatch.setattr(ingest_mod.BinanceTickManager, "sync_all", _fail_sync)
    monkeypatch.setattr(ingest_mod.BinanceTickManager, "status", _fail_sync)

    quant.run_view()

    assert not pipeline_called
    assert len(_RecordingVisualizerV3.instances) == 1
    inst = _RecordingVisualizerV3.instances[0]
    assert inst.run_directory is None
    assert inst.shown is True


def test_main_argv_view_dispatches_to_run_view_before_data_sync(monkeypatch):
    """argv ["Quant.py", "view"] hits the view branch before the data-sync/backtest path."""
    monkeypatch.setattr(sys, "argv", ["Quant.py", "view"])
    monkeypatch.setattr(quant, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setattr(quant, "_print_banner", lambda: None)

    view_called = []
    monkeypatch.setattr(quant, "run_view", lambda: view_called.append(True))

    def _fail(*args, **kwargs):
        raise AssertionError("data-sync/backtest path must not run when argv[1] == 'view'")

    monkeypatch.setattr(quant, "run_pipeline", _fail)

    import src.data.ingest as ingest_mod
    monkeypatch.setattr(ingest_mod.BinanceTickManager, "__init__", _fail)

    quant.main()

    assert view_called == [True]


def test_main_argv_headless_dispatches_to_run_pipeline_headless_true(monkeypatch):
    """argv ["Quant.py", "--headless"] must call run_pipeline(headless=True)."""
    monkeypatch.setattr(sys, "argv", ["Quant.py", "--headless"])
    monkeypatch.setattr(quant, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setattr(quant, "_print_banner", lambda: None)

    calls = []
    monkeypatch.setattr(quant, "run_pipeline", lambda *, headless=False: calls.append(headless))

    import src.data.ingest as ingest_mod

    class _FakeMgr:
        def __init__(self, base_dir):
            pass

        csv_root = type("P", (), {"exists": lambda self: False})()

        def list_tickers(self):
            return []

        def sync_all(self, delete_after=True):
            pass

        def status(self):
            pass

    monkeypatch.setattr(ingest_mod, "BinanceTickManager", _FakeMgr)
    monkeypatch.setattr(quant.cfg, "EXTERNAL_DATA_CONFIG", None)

    quant.main()

    assert calls == [True]


def test_run_pipeline_is_keyword_only_for_headless(monkeypatch):
    """run_pipeline's headless flag must be keyword-only (API convention)."""
    with pytest.raises(TypeError):
        quant.run_pipeline(True)
