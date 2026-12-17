from __future__ import annotations

from pathlib import Path
from typing import Optional
from flask import Flask, request, jsonify
import yaml

CONFIG_PATH = Path("config.yaml")


def read_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}


def write_config(data: dict) -> Optional[str]:
    try:
        content = yaml.safe_dump(data, default_flow_style=False, allow_unicode=True)
        CONFIG_PATH.write_text(content, encoding="utf-8")
        return None
    except Exception as e:
        return str(e)


def register_config_routes(server: Flask) -> None:
    @server.route("/api/config", methods=["GET"])
    def api_read_config():
        return jsonify(read_config())

    @server.route("/api/config", methods=["PUT"])
    def api_write_config():
        data = request.json or {}
        err = write_config(data)
        if err:
            return jsonify({"error": err}), 400
        return jsonify({"ok": True})