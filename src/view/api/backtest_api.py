from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from flask import Flask, jsonify

LOG_PATH = Path("logs/strategy.log")

_proc: subprocess.Popen | None = None
_proc_lock = threading.Lock()
# Zeilen-Offset in LOG_PATH beim Start des aktuellen Laufs — strategy.log
# ist eine rotierende, laufübergreifende Datei, die nie geleert wird.
# Ohne diesen Offset zeigt backtest_status() die letzten 30 Zeilen der
# GESAMTEN Datei, die von einem beliebigen früheren Lauf (Tage/Wochen alt)
# stammen können, sobald der aktuelle Lauf selbst nichts Neues loggt (z.B.
# weil er fehlerfrei durchläuft) — sieht dann wie ein hängender/kaputter
# Backtest mit altem Fehler aus, obwohl der aktuelle Lauf funktioniert.
_log_offset = 0


def _log_line_count() -> int:
    if not LOG_PATH.exists():
        return 0
    with LOG_PATH.open(encoding="utf-8", errors="replace") as f:
        return sum(1 for _ in f)


def trigger_backtest() -> dict:
    global _proc, _log_offset
    with _proc_lock:
        if _proc is not None and _proc.poll() is None:
            return {"error": "already running", "pid": _proc.pid}
        _log_offset = _log_line_count()
        # sys.executable (not a bare "python") — the app process runs inside
        # the venv, a PATH python could resolve to a different environment.
        # --headless skips the pipeline's own visualize() call so the UI-
        # triggered subprocess doesn't spin up a second Dash server.
        _proc = subprocess.Popen(
            [sys.executable, "-m", "src.Quant", "--headless"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return {"pid": _proc.pid}


def backtest_status() -> dict:
    running = _proc is not None and _proc.poll() is None
    returncode = _proc.poll() if _proc is not None else None
    log = ""
    if LOG_PATH.exists():
        lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
        fresh = lines[_log_offset:]
        log = "\n".join(fresh[-30:])
    return {"running": running, "log": log, "returncode": returncode}


def register_backtest_routes(server: Flask) -> None:
    @server.route("/api/backtest/run", methods=["POST"])
    def api_run():
        result = trigger_backtest()
        if "error" in result:
            return jsonify(result), 409
        return jsonify(result)

    @server.route("/api/backtest/status", methods=["GET"])
    def api_status():
        return jsonify(backtest_status())
