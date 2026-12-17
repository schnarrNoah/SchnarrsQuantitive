"""
Research API — Flask routes for Kanban board, signal registry,
and background-thread scanner with live log streaming.
"""
from __future__ import annotations

import threading
import traceback
from datetime import datetime, timezone
from typing import Any

from flask import Flask, jsonify, request

from src.config.config import PROJECT_ROOT
from src.research.signal_registry import (
    SignalRegistry,
    load_board,
    save_board,
)
from src.research.signal_templates import (
    SignalTemplate,
    TemplateError,
    delete_template,
    evaluate_expression,
    expand_template,
    load_templates,
    save_template,
)
from src.research.signal_scanner import SignalScanner
from src.research.quick_backtest import QuickBacktest

DATA_DIR = PROJECT_ROOT / "data"


# ── Module-level state ──────────────────────────────────────────────────────

_scan_state: dict[str, Any] = {
    "running": False,
    "done":    0,
    "total":   0,
    "log":     [],          # list[str]   — protocol lines
    "summary": "",           # final BH summary line
    "error":   None,
}

_scan_lock = threading.Lock()


def _reset_state() -> None:
    _scan_state["running"] = True
    _scan_state["done"]    = 0
    _scan_state["total"]   = 0
    _scan_state["log"]     = []
    _scan_state["summary"] = ""
    _scan_state["error"]   = None


def _append_log(line: str) -> None:
    with _scan_lock:
        _scan_state["log"].append(line)


def _run_scan(
    asset: str,
    start: str,
    end: str,
    interval: str,
    template_names: list[str],
    combine: int,
    alpha: float,
    roundtrip_cost: "float | None",
    hypothesis_id: str = "",
) -> None:
    run_id = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        _append_log(f"Lade {asset}  {start} → {end}  ({interval}) …")
        qb = QuickBacktest(str(DATA_DIR / asset), start=start, end=end,
                           interval=interval)
        df = qb.features()
        _append_log(f"{df.height:,} Bars geladen.")
        if df.height < 500:
            _append_log(f"⚠ Nur {df.height} Bars ({interval}) — Statistik "
                        "wenig belastbar, Zeitraum verlängern oder feineres "
                        "Interval wählen.")

        candidates = []
        by_name = {t.name: t for t in load_templates()}
        for name in template_names:
            if name in by_name:
                candidates.extend(expand_template(by_name[name]))
            else:
                _append_log(f"Template unbekannt, übersprungen: {name}")
        if not candidates:
            raise RuntimeError("Keine Kandidaten — Blöcke auswählen.")

        scanner = SignalScanner(
            df, candidates=candidates, combine=combine,
            alpha=alpha, roundtrip_cost=roundtrip_cost,
        )

        _append_log(f"{'Kandidat':<34} {'n':>5} {'Dir':>5} {'EVnet%':>8} "
                    f"{'p_raw':>7}  Status")
        _append_log("─" * 78)

        def _progress(done: int, total: int, result):
            with _scan_lock:
                _scan_state["done"], _scan_state["total"] = done, total
            n = result.study_result.n_signals if result.study_result else 0
            _append_log(
                f"{result.label[:34]:<34} {n:>5} {result.direction:>5} "
                f"{result.ev_net * 100:>+8.4f} {result.p_raw:>7.3f}  …"
            )

        results = scanner.scan(progress=_progress)

        # Log finalisieren: PASS/FAIL mit Grund
        with _scan_lock:
            header = _scan_state["log"][:4]   # Lade-Zeilen + Tabellenkopf
        lines = [
            f"{r.label[:34]:<34} "
            f"{(r.study_result.n_signals if r.study_result else 0):>5} "
            f"{r.direction:>5} {r.ev_net * 100:>+8.4f} {r.p_corrected:>7.3f}  "
            + ("✓ PASS" if r.passed else f"✗ {r.fail_reason}")
            for r in results
        ]
        n_pass = sum(1 for r in results if r.passed)
        summary = (f"BH-Korrektur: {len(results)} Kandidaten, α={alpha}, "
                   f"Kosten={scanner._cost:.4%} → {n_pass} PASS")
        with _scan_lock:
            _scan_state["log"] = header + lines + ["─" * 78, summary]
            _scan_state["summary"] = summary

        if n_pass:
            reg = SignalRegistry()
            scanner.to_registry(reg, instrument=asset, timeframe=interval,
                               hypothesis_id=hypothesis_id or "", run_id=run_id)
    except Exception as exc:
        with _scan_lock:
            _scan_state["error"] = f"{type(exc).__name__}: {exc}"
        _append_log(f"ERROR: {_scan_state['error']}")
        traceback.print_exc()
    finally:
        with _scan_lock:
            _scan_state["running"] = False


# ── Routes ──────────────────────────────────────────────────────────────────

def register_research_routes(server: Flask) -> None:

    @server.route("/api/research/board", methods=["GET"])
    def _board_get():
        return jsonify(load_board())

    @server.route("/api/research/board", methods=["PUT"])
    def _board_put():
        data = request.get_json(silent=True) or {}
        if "cards" not in data:
            return jsonify({"error": "invalid board"}), 400
        save_board(data)
        return jsonify({"ok": True})

    @server.route("/api/research/signals", methods=["GET"])
    def _signals_get():
        reg = SignalRegistry()
        return jsonify([c.to_dict() | {"id": c.card_id} for c in reg.list_cards()])

    @server.route("/api/research/scan", methods=["POST"])
    def _scan_post():
        body = request.get_json(silent=True) or {}
        for key in ("asset", "start", "end"):
            if not body.get(key):
                return jsonify({"error": f"'{key}' fehlt"}), 400
        with _scan_lock:
            if _scan_state["running"]:
                return jsonify({"error": "scan already running"}), 409
            _reset_state()

        hypothesis_id = body.get("hypothesis_id") or ""
        if hypothesis_id:
            board = load_board()
            for card in board.get("cards", []):
                if card.get("id") == hypothesis_id:
                    card["scan_config"] = {
                        "templates": list(body.get("templates") or []),
                        "combine": int(body.get("combine", 1)),
                    }
                    save_board(board)
                    break

        cost = body.get("roundtrip_cost")
        t = threading.Thread(
            target=_run_scan,
            args=(
                body["asset"], body["start"], body["end"],
                body.get("interval", "1m"),
                list(body.get("templates") or []),
                int(body.get("combine", 1)),
                min(max(float(body.get("alpha", 0.05)), 1e-4), 0.5),
                float(cost) if cost is not None else None,
                body.get("hypothesis_id") or "",
            ),
            daemon=True,
        )
        t.start()
        return jsonify({"ok": True}), 202

    @server.route("/api/research/templates", methods=["GET"])
    def _templates_get():
        return jsonify([
            {"name": t.name, "label": t.label, "group": t.group,
             "expr": t.expr, "params": t.params}
            for t in load_templates()
        ])

    @server.route("/api/research/templates", methods=["POST"])
    def _templates_post():
        body = request.get_json(silent=True) or {}
        try:
            template = SignalTemplate(
                name=body.get("name", ""), label=body.get("label", ""),
                group=body.get("group", ""), expr=body.get("expr", ""),
                params=dict(body.get("params") or {}),
            )
            for spec in expand_template(template):
                evaluate_expression(spec.expr_text)   # Probe-Eval vor dem Speichern
            save_template(template)
        except TemplateError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True})

    @server.route("/api/research/templates/<name>", methods=["DELETE"])
    def _templates_delete(name):
        try:
            deleted = delete_template(name)
        except TemplateError as exc:
            return jsonify({"error": str(exc)}), 400
        return (jsonify({"ok": True}) if deleted
                else (jsonify({"error": "not found"}), 404))

    @server.route("/api/research/assets", methods=["GET"])
    def _assets_get():
        if not DATA_DIR.exists():
            return jsonify([])
        return jsonify(sorted(
            d.name for d in DATA_DIR.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ))

    @server.route("/api/research/status", methods=["GET"])
    def _scan_status():
        with _scan_lock:
            return jsonify({
                "running": _scan_state["running"],
                "done":    _scan_state["done"],
                "total":   _scan_state["total"],
                "log":     list(_scan_state["log"]),
                "summary": _scan_state["summary"],
                "error":   _scan_state["error"],
            })
