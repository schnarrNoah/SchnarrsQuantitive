import pytest
import yaml
from pathlib import Path
import src.view.api.config_api as capi


def test_read_config(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("dashboard: v3\nbacktest:\n  balance: 10000\n")
    monkeypatch.setattr(capi, "CONFIG_PATH", cfg)
    result = capi.read_config()
    assert result["dashboard"] == "v3"
    assert result["backtest"]["balance"] == 10000


def test_write_config(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("")
    monkeypatch.setattr(capi, "CONFIG_PATH", cfg)
    err = capi.write_config({"dashboard": "v3", "backtest": {"balance": 5000}})
    assert err is None
    loaded = yaml.safe_load(cfg.read_text())
    assert loaded["backtest"]["balance"] == 5000


def test_write_config_invalid(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("")
    monkeypatch.setattr(capi, "CONFIG_PATH", cfg)
    # Pass non-serializable object
    err = capi.write_config({"key": object()})
    assert err is not None
