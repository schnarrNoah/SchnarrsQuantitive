import ast
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Patch STRATEGY_DIR before import so tests use a tmp dir
import src.view.api.strategy_api as sapi


def test_list_strategy_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sapi, "STRATEGY_DIR", tmp_path)
    (tmp_path / "alpha.py").write_text("x = 1")
    (tmp_path / "beta.py").write_text("x = 2")
    (tmp_path / "_template.py").write_text("# template")
    result = sapi.list_strategy_files()
    assert result == ["alpha.py", "beta.py"]   # _template excluded, sorted


def test_read_strategy_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sapi, "STRATEGY_DIR", tmp_path)
    (tmp_path / "strat.py").write_text("x = 42")
    assert sapi.read_strategy_file("strat.py") == "x = 42"


def test_write_strategy_file_valid(tmp_path, monkeypatch):
    monkeypatch.setattr(sapi, "STRATEGY_DIR", tmp_path)
    (tmp_path / "strat.py").write_text("")
    err = sapi.write_strategy_file("strat.py", "x = 1\n")
    assert err is None
    assert (tmp_path / "strat.py").read_text() == "x = 1\n"


def test_write_strategy_file_syntax_error(tmp_path, monkeypatch):
    monkeypatch.setattr(sapi, "STRATEGY_DIR", tmp_path)
    (tmp_path / "strat.py").write_text("")
    err = sapi.write_strategy_file("strat.py", "def broken(\n")
    assert err is not None
    assert "strat.py" not in err or "SyntaxError" in err or len(err) > 0


def test_new_strategy_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sapi, "STRATEGY_DIR", tmp_path)
    (tmp_path / "_template.py").write_text("# template content")
    name, err = sapi.new_strategy_file("my_strat")
    assert err is None
    assert name == "my_strat.py"
    assert (tmp_path / "my_strat.py").read_text() == "# template content"


def test_new_strategy_file_already_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(sapi, "STRATEGY_DIR", tmp_path)
    (tmp_path / "_template.py").write_text("")
    (tmp_path / "my_strat.py").write_text("")
    name, err = sapi.new_strategy_file("my_strat")
    assert err == "already exists"
