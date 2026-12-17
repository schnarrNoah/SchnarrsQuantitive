"""
tests/view/test_backtest_api.py — trigger_backtest() / backtest_status() hardening.

Covers:
  - trigger_backtest() launches sys.executable -m src.Quant --headless
    (not a bare "python" — the app process runs inside the venv, a PATH
    python could be a different environment).
  - backtest_status() reports returncode (None while running, exit code once
    finished) so the UI can distinguish success from failure.
"""
from __future__ import annotations

import sys

import pytest

import src.view.api.backtest_api as backtest_api


@pytest.fixture(autouse=True)
def _reset_proc_global():
    """trigger_backtest()/backtest_status() share module-level _proc/_log_offset
    state — reset it around each test so tests don't leak into each other."""
    backtest_api._proc = None
    backtest_api._log_offset = 0
    yield
    backtest_api._proc = None
    backtest_api._log_offset = 0


class _FakePopen:
    def __init__(self, args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.pid = 4242
        self._returncode = None

    def poll(self):
        return self._returncode


def test_trigger_backtest_uses_sys_executable_and_headless_flag(monkeypatch):
    """Popen must be called with sys.executable (not a bare 'python') and --headless."""
    captured = {}

    def _fake_popen(args, **kwargs):
        captured["args"] = args
        return _FakePopen(args, **kwargs)

    monkeypatch.setattr(backtest_api.subprocess, "Popen", _fake_popen)

    result = backtest_api.trigger_backtest()

    assert captured["args"] == [sys.executable, "-m", "src.Quant", "--headless"]
    assert result["pid"] == 4242


def test_backtest_status_returncode_none_while_running(monkeypatch):
    """While the subprocess is still running, returncode must be None."""
    proc = _FakePopen(["dummy"])
    backtest_api._proc = proc

    status = backtest_api.backtest_status()

    assert status["running"] is True
    assert status["returncode"] is None


def test_backtest_status_returncode_set_after_finish(monkeypatch):
    """Once the subprocess exits, returncode must expose the real exit code."""
    proc = _FakePopen(["dummy"])
    proc._returncode = 1
    backtest_api._proc = proc

    status = backtest_api.backtest_status()

    assert status["running"] is False
    assert status["returncode"] == 1


def test_backtest_status_returncode_none_before_any_run():
    """No subprocess has ever been started -> returncode stays None."""
    status = backtest_api.backtest_status()

    assert status["running"] is False
    assert status["returncode"] is None


# ── strategy.log ist laufübergreifend und wird nie geleert — backtest_status()
# darf beim Poll nach einem neuen Trigger keine Zeilen aus einem viel älteren
# Lauf zeigen, nur weil der aktuelle Lauf (noch) nichts Neues geloggt hat.

def test_backtest_status_ignores_stale_log_before_trigger(monkeypatch, tmp_path):
    log_path = tmp_path / "strategy.log"
    log_path.write_text("OLD LINE FROM LAST WEEK\n" * 5)
    monkeypatch.setattr(backtest_api, "LOG_PATH", log_path)
    monkeypatch.setattr(backtest_api.subprocess, "Popen", _FakePopen)

    backtest_api.trigger_backtest()
    status = backtest_api.backtest_status()

    assert status["log"] == ""


def test_backtest_status_shows_only_lines_written_after_trigger(monkeypatch, tmp_path):
    log_path = tmp_path / "strategy.log"
    log_path.write_text("OLD LINE\n")
    monkeypatch.setattr(backtest_api, "LOG_PATH", log_path)
    monkeypatch.setattr(backtest_api.subprocess, "Popen", _FakePopen)

    backtest_api.trigger_backtest()
    with log_path.open("a", encoding="utf-8") as f:
        f.write("NEW LINE FROM CURRENT RUN\n")

    status = backtest_api.backtest_status()

    assert status["log"] == "NEW LINE FROM CURRENT RUN"
