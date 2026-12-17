from __future__ import annotations

import ast
from pathlib import Path
from typing import Optional, Tuple
from flask import Flask, request, jsonify

from src.config.config import PROJECT_ROOT

STRATEGY_DIR = PROJECT_ROOT / "src" / "strategy"


def list_strategy_files() -> list[str]:
    return sorted(
        f.name for f in STRATEGY_DIR.glob("*.py")
        if not f.name.startswith("_")
    )


def read_strategy_file(name: str) -> str:
    if Path(name).name != name or name.startswith("."):
        raise ValueError(f"Invalid filename: {name!r}")
    return (STRATEGY_DIR / name).read_text(encoding="utf-8")


def write_strategy_file(name: str, content: str) -> Optional[str]:
    if Path(name).name != name or name.startswith("."):
        return "Invalid filename"
    try:
        ast.parse(content)
    except SyntaxError as e:
        return str(e)
    (STRATEGY_DIR / name).write_text(content, encoding="utf-8")
    return None


def delete_strategy_file(name: str) -> Optional[str]:
    if Path(name).name != name or name.startswith("."):
        return "Invalid filename"
    path = STRATEGY_DIR / name
    if not path.exists():
        return "not found"
    path.unlink()
    return None


def new_strategy_file(name: str) -> Tuple[str, Optional[str]]:
    if not name.endswith(".py"):
        name += ".py"
    if Path(name).name != name or name.startswith("."):
        return name, "Invalid filename"
    dest = STRATEGY_DIR / name
    if dest.exists():
        return name, "already exists"
    template = STRATEGY_DIR / "_template.py"
    dest.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    return name, None


def register_strategy_routes(server: Flask) -> None:
    @server.route("/api/strategies", methods=["GET"])
    def api_list_strategies():
        return jsonify(list_strategy_files())

    @server.route("/api/strategy/<name>", methods=["GET"])
    def api_read_strategy(name: str):
        path = STRATEGY_DIR / name
        if not path.exists():
            return jsonify({"error": "not found"}), 404
        return jsonify({"name": name, "content": read_strategy_file(name)})

    @server.route("/api/strategy/<name>", methods=["PUT"])
    def api_write_strategy(name: str):
        content = (request.json or {}).get("content", "")
        err = write_strategy_file(name, content)
        if err:
            return jsonify({"error": err}), 400
        return jsonify({"ok": True})

    @server.route("/api/strategy/new", methods=["POST"])
    def api_new_strategy():
        name = (request.json or {}).get("name", "").strip()
        final_name, err = new_strategy_file(name)
        if err:
            return jsonify({"error": err}), 409
        return jsonify({"name": final_name})