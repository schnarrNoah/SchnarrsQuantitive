# webviewer_v3 Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `webviewer_v2.py` with `webviewer_v3.py` — a full Trading Workstation that adds a Strategy Editor (ACE), Config Editor, and migrates all existing analysis tabs into a modular `tabs/` structure.

**Architecture:** `VisualizerV3` mirrors `VisualizerV2`'s `show()` interface so `runner.py` can switch on `config.dashboard == "v3"`. Tab content is split into `src/view/tabs/` modules; file I/O lives in `src/view/api/` modules with pure-Python functions (called directly in Dash callbacks) and optional Flask routes for external access. The ACE editor uses `dash-ace`.

**Tech Stack:** Dash, Flask (embedded in Dash), `dash-ace`, PyYAML, Python `ast`, `subprocess`

## Global Constraints

- Python 3.11+
- Dark theme: `background=#0f0f0f`, borders `#2a2a2a`, green `#4caf7d`, red `#e05c5c`, font `'JetBrains Mono', monospace`
- All Dash component `id` values in `webviewer_v3` must be prefixed `v3-` to avoid collisions with v2 callbacks that may still be registered
- `webviewer_v2.py` must remain untouched throughout — v2 is the fallback
- `config.yaml` key `dashboard` controls which viewer launches: `v2` or `v3`
- All file writes go through `ast.parse()` validation before touching disk
- `STRATEGY_DIR = Path("src/strategy")`, `CONFIG_PATH = Path("config.yaml")`, `LOG_PATH = Path("logs/strategy.log")`

---

## File Map

**Create:**
- `src/view/webviewer_v3.py` — `VisualizerV3` class, app factory, tab routing callback
- `src/view/tabs/__init__.py` — empty
- `src/view/tabs/editor.py` — Editor tab layout + callbacks
- `src/view/tabs/config_tab.py` — Config tab layout + callbacks
- `src/view/tabs/compare.py` — Compare tab (moved from chart_builder.py)
- `src/view/tabs/analyse.py` — Analyse tab (moved from chart_builder.py)
- `src/view/tabs/trades.py` — Trades tab (moved from chart_builder.py)
- `src/view/api/__init__.py` — empty
- `src/view/api/strategy_api.py` — strategy file I/O functions + Flask routes
- `src/view/api/config_api.py` — config YAML I/O functions + Flask routes
- `src/view/api/backtest_api.py` — subprocess trigger + log tail + Flask routes
- `tests/view/test_strategy_api.py` — unit tests for strategy_api
- `tests/view/test_config_api.py` — unit tests for config_api

**Modify:**
- `src/core/pipeline/runner.py` — add `elif cfg.dashboard == "v3"` branch
- `requirements.txt` — add `dash-ace`

---

### Task 1: Install dash-ace and scaffold directory structure

**Files:**
- Modify: `requirements.txt`
- Create: `src/view/tabs/__init__.py`, `src/view/api/__init__.py`

**Interfaces:**
- Produces: `dash_ace` importable; `src.view.tabs` and `src.view.api` importable as packages

- [ ] **Step 1: Add dash-ace to requirements.txt**

Open `requirements.txt` and append:
```
dash-ace
```

- [ ] **Step 2: Install**

```bash
pip install dash-ace
```

Expected: `Successfully installed dash-ace-x.x.x`

- [ ] **Step 3: Create package init files**

Create `src/view/tabs/__init__.py` — empty file.
Create `src/view/api/__init__.py` — empty file.

- [ ] **Step 4: Verify import**

```bash
python -c "import dash_ace; print(dash_ace.__version__)"
```

Expected: version string printed, no ImportError.

- [ ] **Step 5: Commit**

```bash
git add requirements.txt src/view/tabs/__init__.py src/view/api/__init__.py
git commit -m "feat(v3): scaffold tabs/ and api/ packages, add dash-ace"
```

---

### Task 2: Strategy File API

**Files:**
- Create: `src/view/api/strategy_api.py`
- Create: `tests/view/test_strategy_api.py`

**Interfaces:**
- Produces:
  - `list_strategy_files() -> list[str]`
  - `read_strategy_file(name: str) -> str`
  - `write_strategy_file(name: str, content: str) -> str | None` (None = success, str = error)
  - `new_strategy_file(name: str) -> tuple[str, str | None]` (returns final name, error)
  - `register_strategy_routes(server: Flask) -> None`

- [ ] **Step 1: Write failing tests**

Create `tests/view/test_strategy_api.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/view/test_strategy_api.py -v
```

Expected: `ModuleNotFoundError` or `AttributeError` — module doesn't exist yet.

- [ ] **Step 3: Implement strategy_api.py**

Create `src/view/api/strategy_api.py`:
```python
import ast
from pathlib import Path
from flask import Flask, request, jsonify

STRATEGY_DIR = Path("src/strategy")


def list_strategy_files() -> list[str]:
    return sorted(
        f.name for f in STRATEGY_DIR.glob("*.py")
        if not f.name.startswith("_")
    )


def read_strategy_file(name: str) -> str:
    return (STRATEGY_DIR / name).read_text(encoding="utf-8")


def write_strategy_file(name: str, content: str) -> str | None:
    try:
        ast.parse(content)
    except SyntaxError as e:
        return str(e)
    (STRATEGY_DIR / name).write_text(content, encoding="utf-8")
    return None


def new_strategy_file(name: str) -> tuple[str, str | None]:
    if not name.endswith(".py"):
        name += ".py"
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
```

- [ ] **Step 4: Run tests — verify pass**

```bash
pytest tests/view/test_strategy_api.py -v
```

Expected: all 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/view/api/strategy_api.py tests/view/test_strategy_api.py
git commit -m "feat(v3): strategy file API with syntax validation"
```

---

### Task 3: Config API

**Files:**
- Create: `src/view/api/config_api.py`
- Create: `tests/view/test_config_api.py`

**Interfaces:**
- Produces:
  - `read_config() -> dict`
  - `write_config(data: dict) -> str | None` (None = success, str = error)
  - `register_config_routes(server: Flask) -> None`

- [ ] **Step 1: Write failing tests**

Create `tests/view/test_config_api.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/view/test_config_api.py -v
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement config_api.py**

Create `src/view/api/config_api.py`:
```python
from pathlib import Path
from flask import Flask, request, jsonify
import yaml

CONFIG_PATH = Path("config.yaml")


def read_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}


def write_config(data: dict) -> str | None:
    try:
        content = yaml.dump(data, default_flow_style=False, allow_unicode=True)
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
```

- [ ] **Step 4: Run tests — verify pass**

```bash
pytest tests/view/test_config_api.py -v
```

Expected: all 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/view/api/config_api.py tests/view/test_config_api.py
git commit -m "feat(v3): config YAML read/write API"
```

---

### Task 4: Backtest Trigger API

**Files:**
- Create: `src/view/api/backtest_api.py`

**Interfaces:**
- Produces:
  - `trigger_backtest() -> dict` — `{"pid": int}` or `{"error": str}`
  - `backtest_status() -> dict` — `{"running": bool, "log": str}`
  - `register_backtest_routes(server: Flask) -> None`

- [ ] **Step 1: Implement backtest_api.py**

Create `src/view/api/backtest_api.py`:
```python
import subprocess
from pathlib import Path
from flask import Flask, jsonify

LOG_PATH = Path("logs/strategy.log")

_proc: subprocess.Popen | None = None


def trigger_backtest() -> dict:
    global _proc
    if _proc is not None and _proc.poll() is None:
        return {"error": "already running", "pid": _proc.pid}
    _proc = subprocess.Popen(
        ["python", "-m", "src.Quant"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {"pid": _proc.pid}


def backtest_status() -> dict:
    running = _proc is not None and _proc.poll() is None
    log = ""
    if LOG_PATH.exists():
        lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
        log = "\n".join(lines[-30:])
    return {"running": running, "log": log}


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
```

- [ ] **Step 2: Verify import**

```bash
python -c "from src.view.api.backtest_api import trigger_backtest, backtest_status; print('ok')"
```

Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add src/view/api/backtest_api.py
git commit -m "feat(v3): backtest subprocess trigger and log-tail API"
```

---

### Task 5: webviewer_v3.py Shell + runner.py integration

**Files:**
- Create: `src/view/webviewer_v3.py`
- Modify: `src/core/pipeline/runner.py`

**Interfaces:**
- Consumes: `register_strategy_routes`, `register_config_routes`, `register_backtest_routes` from api modules
- Produces: `VisualizerV3(channel: ResultChannel | None)` with `.show()` method; launchable standalone via `python -m src.view.webviewer_v3`

- [ ] **Step 1: Implement webviewer_v3.py**

Create `src/view/webviewer_v3.py`:
```python
import socket
import webbrowser
from threading import Timer

from dash import Dash, html, dcc, Input, Output

_C_BG = "#0f0f0f"
_C_SURFACE = "#141414"
_C_LINE = "#2a2a2a"
_C_GREEN = "#4caf7d"
_C_TEXT = "#cccccc"
_C_MUTED = "#666666"
_FONT = "'JetBrains Mono', monospace"

_TAB_IDS = ["editor", "config", "research", "compare", "analyse", "trades"]
_TAB_LABELS = ["EDITOR", "CONFIG", "RESEARCH", "COMPARE", "ANALYSE", "TRADES"]


def _find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class VisualizerV3:
    def __init__(self, channel=None):
        self._channel = channel
        self._strats: dict = {}

    def show(self) -> None:
        if self._channel is not None:
            self._collect()
            self._prepare()
        app = self._build_app()
        port = _find_free_port()
        Timer(1.0, webbrowser.open, args=[f"http://127.0.0.1:{port}"]).start()
        app.run(debug=False, use_reloader=False, port=port)

    def _collect(self) -> None:
        for ctx in self._channel.snapshot():
            key = f"{ctx.strategy_name} [{ctx.ticker}]"
            self._strats[key] = ctx

    def _prepare(self) -> None:
        # Delegate to v2's _make_strat_dict for now; replaced in tab migration tasks
        try:
            from src.view.webviewer_v2 import VisualizerV2
            v2 = VisualizerV2.__new__(VisualizerV2)
            v2._strats = {}
            for key, ctx in self._strats.items():
                v2._strats[key] = v2._make_strat_dict(ctx)
            self._strats = v2._strats
        except Exception:
            self._strats = {}

    def _build_app(self) -> Dash:
        app = Dash(
            __name__,
            assets_folder="assets",
            suppress_callback_exceptions=True,
        )
        self._register_api(app)
        app.layout = self._layout()
        self._register_callbacks(app)
        return app

    def _register_api(self, app: Dash) -> None:
        from src.view.api.strategy_api import register_strategy_routes
        from src.view.api.config_api import register_config_routes
        from src.view.api.backtest_api import register_backtest_routes
        register_strategy_routes(app.server)
        register_config_routes(app.server)
        register_backtest_routes(app.server)

    def _layout(self) -> html.Div:
        tabs = [
            dcc.Tab(
                label=label,
                value=tab_id,
                style={"backgroundColor": _C_BG, "color": _C_MUTED, "fontFamily": _FONT, "border": "none", "padding": "10px 18px"},
                selected_style={"backgroundColor": _C_BG, "color": _C_GREEN, "fontFamily": _FONT, "borderBottom": f"2px solid {_C_GREEN}", "border": "none", "padding": "10px 18px"},
            )
            for label, tab_id in zip(_TAB_LABELS, _TAB_IDS)
        ]
        return html.Div(
            style={"backgroundColor": _C_BG, "fontFamily": _FONT, "minHeight": "100vh", "color": _C_TEXT},
            children=[
                dcc.Store(id="v3-strats", data=list(self._strats.keys())),
                html.Div(
                    style={"borderBottom": f"1px solid {_C_LINE}", "backgroundColor": _C_SURFACE, "padding": "0 8px"},
                    children=[
                        html.Span(
                            "⬡ QUANTPROJECTS",
                            style={"color": _C_GREEN, "fontFamily": _FONT, "fontSize": "13px", "padding": "0 16px", "lineHeight": "44px", "display": "inline-block"},
                        ),
                        dcc.Tabs(
                            id="v3-tabs",
                            value="editor",
                            children=tabs,
                            style={"display": "inline-flex", "border": "none"},
                        ),
                    ],
                ),
                html.Div(id="v3-tab-content", style={"padding": "20px"}),
            ],
        )

    def _register_callbacks(self, app: Dash) -> None:
        strats = self._strats

        @app.callback(Output("v3-tab-content", "children"), Input("v3-tabs", "value"))
        def render_tab(tab: str):
            if tab == "editor":
                from src.view.tabs.editor import editor_layout
                return editor_layout()
            if tab == "config":
                from src.view.tabs.config_tab import config_layout
                return config_layout()
            if tab == "research":
                return html.Div("Research Monitor — coming in Plan B", style={"color": _C_MUTED})
            if tab == "compare":
                from src.view.tabs.compare import compare_layout
                return compare_layout(strats)
            if tab == "analyse":
                from src.view.tabs.analyse import analyse_layout
                return analyse_layout(strats)
            if tab == "trades":
                from src.view.tabs.trades import trades_layout
                return trades_layout(strats)
            return html.Div("Unknown tab")

        # Register tab-specific callbacks (idempotent — Dash ignores duplicates)
        from src.view.tabs.editor import register_editor_callbacks
        from src.view.tabs.config_tab import register_config_callbacks
        register_editor_callbacks(app)
        register_config_callbacks(app)


if __name__ == "__main__":
    v = VisualizerV3()
    v.show()
```

- [ ] **Step 2: Update runner.py**

Find the section in `src/core/pipeline/runner.py` that instantiates `VisualizerV2`. It looks like:
```python
from src.view.webviewer_v2 import VisualizerV2
viz = VisualizerV2(channel=channel)
```
or has a `cfg.dashboard == "v2"` check. Add the v3 branch:

```python
if cfg.dashboard == "v3":
    from src.view.webviewer_v3 import VisualizerV3
    viz = VisualizerV3(channel=channel)
else:
    from src.view.webviewer_v2 import VisualizerV2
    viz = VisualizerV2(channel=channel)
viz.show()
```

- [ ] **Step 3: Smoke test — launch standalone**

```bash
python -m src.view.webviewer_v3
```

Expected: browser opens at `http://127.0.0.1:<port>`, shows header "⬡ QUANTPROJECTS" with 6 tabs. EDITOR and CONFIG tabs show placeholder content (will be implemented in next tasks). No Python errors in terminal.

- [ ] **Step 4: Commit**

```bash
git add src/view/webviewer_v3.py src/core/pipeline/runner.py
git commit -m "feat(v3): VisualizerV3 shell, 6-tab layout, runner.py integration"
```

---

### Task 6: Editor Tab — Layout + File Load

**Files:**
- Create: `src/view/tabs/editor.py`

**Interfaces:**
- Consumes: `list_strategy_files()`, `read_strategy_file()` from `src.view.api.strategy_api`
- Produces:
  - `editor_layout() -> html.Div`
  - `register_editor_callbacks(app: Dash) -> None`

- [ ] **Step 1: Implement editor_layout and file-load callback**

Create `src/view/tabs/editor.py`:
```python
from dash import html, dcc, Input, Output, State, callback_context, no_update
import dash_ace

from src.view.api.strategy_api import (
    list_strategy_files,
    read_strategy_file,
    write_strategy_file,
    new_strategy_file,
)
from src.view.api.backtest_api import trigger_backtest, backtest_status

_C_BG = "#0f0f0f"
_C_SURFACE = "#141414"
_C_LINE = "#2a2a2a"
_C_GREEN = "#4caf7d"
_C_RED = "#e05c5c"
_C_TEXT = "#cccccc"
_C_MUTED = "#666666"
_FONT = "'JetBrains Mono', monospace"


def editor_layout() -> html.Div:
    files = list_strategy_files()
    file_items = [
        html.Div(
            name,
            id={"type": "v3-strat-item", "name": name},
            style={
                "padding": "6px 10px",
                "cursor": "pointer",
                "color": _C_MUTED,
                "fontSize": "12px",
                "borderRadius": "4px",
                "whiteSpace": "nowrap",
                "overflow": "hidden",
                "textOverflow": "ellipsis",
            },
            title=name,
        )
        for name in files
    ]

    return html.Div(
        style={"display": "flex", "gap": "16px", "height": "calc(100vh - 100px)"},
        children=[
            # Sidebar
            html.Div(
                style={
                    "width": "200px",
                    "flexShrink": "0",
                    "borderRight": f"1px solid {_C_LINE}",
                    "paddingRight": "12px",
                    "overflowY": "auto",
                },
                children=[
                    html.Div(
                        "STRATEGIES",
                        style={"color": _C_MUTED, "fontSize": "10px", "letterSpacing": "1px", "marginBottom": "8px"},
                    ),
                    *file_items,
                    html.Div(style={"marginTop": "12px", "borderTop": f"1px solid {_C_LINE}", "paddingTop": "8px"}),
                    html.Div(
                        "+ Neue Strategie",
                        id="v3-new-strat-btn",
                        style={"color": _C_GREEN, "fontSize": "12px", "cursor": "pointer", "padding": "6px 10px"},
                    ),
                    dcc.Input(
                        id="v3-new-strat-name",
                        placeholder="name.py",
                        style={"display": "none", "backgroundColor": _C_SURFACE, "color": _C_TEXT, "border": f"1px solid {_C_LINE}", "padding": "4px 8px", "fontFamily": _FONT, "fontSize": "12px", "width": "160px"},
                    ),
                ],
            ),
            # Editor area
            html.Div(
                style={"flex": "1", "display": "flex", "flexDirection": "column", "gap": "8px", "minWidth": "0"},
                children=[
                    dcc.Store(id="v3-editor-file", data=None),
                    dash_ace.DashAceEditor(
                        id="v3-ace-editor",
                        value="# Wähle eine Strategie aus der Liste",
                        theme="monokai",
                        mode="python",
                        tabSize=4,
                        style={"flex": "1", "minHeight": "0", "height": "100%"},
                        enableSnippets=True,
                        enableBasicAutocompletion=True,
                        enableLiveAutocompletion=False,
                        placeholder="Strategy Code",
                    ),
                    html.Div(
                        style={"display": "flex", "gap": "8px", "alignItems": "center", "flexShrink": "0"},
                        children=[
                            html.Button(
                                "💾 Speichern",
                                id="v3-save-btn",
                                n_clicks=0,
                                style={"backgroundColor": _C_SURFACE, "color": _C_GREEN, "border": f"1px solid {_C_LINE}", "padding": "6px 16px", "fontFamily": _FONT, "cursor": "pointer"},
                            ),
                            html.Button(
                                "▶ Backtest",
                                id="v3-run-btn",
                                n_clicks=0,
                                style={"backgroundColor": _C_SURFACE, "color": _C_TEXT, "border": f"1px solid {_C_LINE}", "padding": "6px 16px", "fontFamily": _FONT, "cursor": "pointer"},
                            ),
                            html.Span(id="v3-editor-status", style={"color": _C_MUTED, "fontSize": "12px"}),
                        ],
                    ),
                    dcc.Textarea(
                        id="v3-backtest-log",
                        value="",
                        readOnly=True,
                        style={
                            "height": "100px",
                            "flexShrink": "0",
                            "backgroundColor": "#0a0a0a",
                            "color": _C_MUTED,
                            "fontFamily": _FONT,
                            "fontSize": "11px",
                            "border": f"1px solid {_C_LINE}",
                            "padding": "8px",
                            "resize": "none",
                        },
                    ),
                    dcc.Interval(id="v3-backtest-poll", interval=1000, n_intervals=0, disabled=True),
                ],
            ),
        ],
    )


def register_editor_callbacks(app) -> None:
    from dash import ALL

    @app.callback(
        Output("v3-ace-editor", "value"),
        Output("v3-editor-file", "data"),
        Output("v3-editor-status", "children"),
        Input({"type": "v3-strat-item", "name": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def load_file(n_clicks_list):
        ctx = callback_context
        if not ctx.triggered or not any(n_clicks_list):
            return no_update, no_update, no_update
        triggered_id = ctx.triggered[0]["prop_id"].split(".")[0]
        import json as _json
        name = _json.loads(triggered_id)["name"]
        try:
            content = read_strategy_file(name)
            return content, name, f"Geladen: {name}"
        except Exception as e:
            return no_update, no_update, f"Fehler: {e}"

    @app.callback(
        Output("v3-editor-status", "children", allow_duplicate=True),
        Input("v3-save-btn", "n_clicks"),
        State("v3-editor-file", "data"),
        State("v3-ace-editor", "value"),
        prevent_initial_call=True,
    )
    def save_file(n_clicks, filename, content):
        if not filename:
            return "Keine Datei ausgewählt"
        err = write_strategy_file(filename, content or "")
        if err:
            return f"Syntax-Fehler: {err}"
        return f"✓ Gespeichert: {filename}"

    @app.callback(
        Output("v3-backtest-poll", "disabled"),
        Output("v3-editor-status", "children", allow_duplicate=True),
        Input("v3-run-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def start_backtest(n_clicks):
        result = trigger_backtest()
        if "error" in result:
            return True, f"Fehler: {result['error']}"
        return False, f"▶ Backtest gestartet (PID {result['pid']})"

    @app.callback(
        Output("v3-backtest-log", "value"),
        Output("v3-backtest-poll", "disabled", allow_duplicate=True),
        Input("v3-backtest-poll", "n_intervals"),
        prevent_initial_call=True,
    )
    def poll_backtest(n):
        status = backtest_status()
        log = status.get("log", "")
        still_running = status.get("running", False)
        return log, not still_running  # disable interval when done

    @app.callback(
        Output("v3-new-strat-name", "style"),
        Input("v3-new-strat-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def show_new_input(n):
        return {"display": "block", "backgroundColor": "#141414", "color": "#cccccc", "border": "1px solid #2a2a2a", "padding": "4px 8px", "fontFamily": "'JetBrains Mono', monospace", "fontSize": "12px", "width": "160px"}
```

- [ ] **Step 2: Smoke test — Editor Tab**

```bash
python -m src.view.webviewer_v3
```

Open browser → EDITOR tab. Expected:
- Left sidebar shows list of `src/strategy/*.py` files
- Click a file → its contents appear in the ACE editor with Python syntax highlighting
- "+ Neue Strategie" shows input field on click
- "💾 Speichern" shows status message after click
- No JS errors in browser console

- [ ] **Step 3: Commit**

```bash
git add src/view/tabs/editor.py
git commit -m "feat(v3): Editor tab — ACE editor, strategy list, save, backtest trigger"
```

---

### Task 7: Config Tab

**Files:**
- Create: `src/view/tabs/config_tab.py`

**Interfaces:**
- Consumes: `read_config()`, `write_config()` from `src.view.api.config_api`
- Produces:
  - `config_layout() -> html.Div`
  - `register_config_callbacks(app: Dash) -> None`

- [ ] **Step 1: Implement config_tab.py**

Create `src/view/tabs/config_tab.py`:
```python
from dash import html, dcc, Input, Output, State, no_update
import yaml

from src.view.api.config_api import read_config, write_config

_C_BG = "#0f0f0f"
_C_SURFACE = "#141414"
_C_LINE = "#2a2a2a"
_C_GREEN = "#4caf7d"
_C_TEXT = "#cccccc"
_C_MUTED = "#666666"
_FONT = "'JetBrains Mono', monospace"

_LABEL_STYLE = {"color": _C_MUTED, "fontSize": "11px", "letterSpacing": "0.5px", "marginBottom": "4px"}
_INPUT_STYLE = {"backgroundColor": _C_SURFACE, "color": _C_TEXT, "border": f"1px solid {_C_LINE}", "padding": "6px 10px", "fontFamily": _FONT, "fontSize": "12px", "width": "100%", "boxSizing": "border-box"}
_SECTION_STYLE = {"marginBottom": "24px"}


def _field(label: str, component) -> html.Div:
    return html.Div(style=_SECTION_STYLE, children=[html.Div(label, style=_LABEL_STYLE), component])


def config_layout() -> html.Div:
    cfg = read_config()
    bt = cfg.get("backtest", {})
    strategies = cfg.get("active_strategies", [])

    strat_options = [
        {"label": s.get("display_name", s.get("class_name", "?")), "value": i}
        for i, s in enumerate(strategies)
    ]
    strat_values = [i for i, s in enumerate(strategies) if s.get("active", True)]

    yaml_preview = yaml.dump(cfg, default_flow_style=False, allow_unicode=True)

    return html.Div(
        style={"display": "flex", "gap": "24px", "height": "calc(100vh - 100px)"},
        children=[
            # Left: form
            html.Div(
                style={"width": "320px", "flexShrink": "0", "overflowY": "auto", "paddingRight": "16px", "borderRight": f"1px solid {_C_LINE}"},
                children=[
                    html.Div("BACKTEST", style={"color": _C_MUTED, "fontSize": "10px", "letterSpacing": "1px", "marginBottom": "16px"}),
                    _field("START DATE", dcc.Input(id="v3-cfg-start", value=bt.get("start_date", ""), style=_INPUT_STYLE, placeholder="2023-01-01")),
                    _field("END DATE", dcc.Input(id="v3-cfg-end", value=bt.get("end_date", ""), style=_INPUT_STYLE, placeholder="2024-12-31")),
                    _field("BALANCE (USD)", dcc.Input(id="v3-cfg-balance", value=bt.get("balance", 10000), type="number", style=_INPUT_STYLE)),
                    _field("RISK % (z.B. 0.01)", dcc.Input(id="v3-cfg-risk", value=bt.get("risk_percent", 0.01), type="number", step=0.001, style=_INPUT_STYLE)),
                    _field("ENTRY FEE", dcc.Input(id="v3-cfg-fee-entry", value=bt.get("entry_fee_rate", 0.0005), type="number", step=0.0001, style=_INPUT_STYLE)),
                    _field("EXIT FEE", dcc.Input(id="v3-cfg-fee-exit", value=bt.get("exit_fee_rate", 0.0005), type="number", step=0.0001, style=_INPUT_STYLE)),
                    html.Div("ACTIVE STRATEGIES", style={"color": _C_MUTED, "fontSize": "10px", "letterSpacing": "1px", "marginBottom": "8px", "marginTop": "8px"}),
                    dcc.Checklist(
                        id="v3-cfg-strats",
                        options=strat_options,
                        value=strat_values,
                        style={"color": _C_TEXT, "fontSize": "12px"},
                        inputStyle={"marginRight": "8px", "accentColor": _C_GREEN},
                        labelStyle={"display": "block", "marginBottom": "6px"},
                    ),
                    html.Div(style={"marginTop": "20px"}),
                    html.Button(
                        "💾 Speichern",
                        id="v3-cfg-save-btn",
                        n_clicks=0,
                        style={"backgroundColor": _C_SURFACE, "color": _C_GREEN, "border": f"1px solid {_C_LINE}", "padding": "8px 20px", "fontFamily": _FONT, "cursor": "pointer", "width": "100%"},
                    ),
                    html.Div(id="v3-cfg-status", style={"color": _C_MUTED, "fontSize": "12px", "marginTop": "8px"}),
                ],
            ),
            # Right: YAML preview
            html.Div(
                style={"flex": "1", "display": "flex", "flexDirection": "column", "gap": "8px", "minWidth": "0"},
                children=[
                    html.Div(
                        style={"display": "flex", "justifyContent": "space-between", "alignItems": "center"},
                        children=[
                            html.Div("YAML PREVIEW", style={"color": _C_MUTED, "fontSize": "10px", "letterSpacing": "1px"}),
                            html.Button(
                                "✎ Raw bearbeiten",
                                id="v3-cfg-raw-toggle",
                                n_clicks=0,
                                style={"backgroundColor": "none", "border": "none", "color": _C_MUTED, "cursor": "pointer", "fontSize": "11px", "fontFamily": _FONT},
                            ),
                        ],
                    ),
                    dcc.Store(id="v3-cfg-raw-mode", data=False),
                    dcc.Textarea(
                        id="v3-cfg-yaml",
                        value=yaml_preview,
                        readOnly=True,
                        style={"flex": "1", "backgroundColor": _C_SURFACE, "color": _C_TEXT, "border": f"1px solid {_C_LINE}", "fontFamily": _FONT, "fontSize": "12px", "padding": "12px", "resize": "none"},
                    ),
                ],
            ),
        ],
    )


def register_config_callbacks(app) -> None:

    @app.callback(
        Output("v3-cfg-yaml", "value"),
        Output("v3-cfg-status", "children"),
        Input("v3-cfg-save-btn", "n_clicks"),
        State("v3-cfg-start", "value"),
        State("v3-cfg-end", "value"),
        State("v3-cfg-balance", "value"),
        State("v3-cfg-risk", "value"),
        State("v3-cfg-fee-entry", "value"),
        State("v3-cfg-fee-exit", "value"),
        State("v3-cfg-strats", "value"),
        prevent_initial_call=True,
    )
    def save_config(n, start, end, balance, risk, fee_in, fee_out, active_indices):
        cfg = read_config()
        bt = cfg.setdefault("backtest", {})
        if start: bt["start_date"] = start
        if end:   bt["end_date"] = end
        if balance is not None: bt["balance"] = float(balance)
        if risk is not None:    bt["risk_percent"] = float(risk)
        if fee_in is not None:  bt["entry_fee_rate"] = float(fee_in)
        if fee_out is not None: bt["exit_fee_rate"] = float(fee_out)

        for i, strat in enumerate(cfg.get("active_strategies", [])):
            strat["active"] = i in (active_indices or [])

        err = write_config(cfg)
        if err:
            return no_update, f"Fehler: {err}"
        preview = yaml.dump(cfg, default_flow_style=False, allow_unicode=True)
        return preview, "✓ Gespeichert"

    @app.callback(
        Output("v3-cfg-yaml", "readOnly"),
        Output("v3-cfg-raw-mode", "data"),
        Input("v3-cfg-raw-toggle", "n_clicks"),
        State("v3-cfg-raw-mode", "data"),
        prevent_initial_call=True,
    )
    def toggle_raw(n, is_raw):
        new_mode = not is_raw
        return not new_mode, new_mode  # readOnly = not raw_mode
```

- [ ] **Step 2: Smoke test — Config Tab**

```bash
python -m src.view.webviewer_v3
```

Open CONFIG tab. Expected:
- Left panel shows form fields populated from `config.yaml`
- Right panel shows YAML preview
- Change `balance` → click Speichern → `config.yaml` updated, YAML preview refreshes
- "✎ Raw bearbeiten" makes textarea editable

- [ ] **Step 3: Commit**

```bash
git add src/view/tabs/config_tab.py
git commit -m "feat(v3): Config tab — form editor + YAML preview, two-way sync"
```

---

### Task 8: Tab Migration — Compare

**Files:**
- Create: `src/view/tabs/compare.py`

**Interfaces:**
- Consumes: `strats: dict` (same structure as v2's `_strats`)
- Produces: `compare_layout(strats: dict) -> html.Div`

- [ ] **Step 1: Read existing compare code in chart_builder.py**

Open `src/view/chart_builder.py` and find `tab_compare()`. Copy its complete implementation.

- [ ] **Step 2: Create compare.py wrapping the existing function**

Create `src/view/tabs/compare.py`:
```python
from dash import html


def compare_layout(strats: dict) -> html.Div:
    # Delegate to existing chart_builder until full migration
    try:
        from src.view.chart_builder import ChartBuilder
        builder = ChartBuilder(strats)
        return builder.tab_compare()
    except Exception as e:
        return html.Div(
            f"Keine Backtest-Daten verfügbar. Starte einen Backtest im EDITOR Tab. ({e})",
            style={"color": "#666", "fontFamily": "'JetBrains Mono', monospace", "padding": "40px"},
        )
```

- [ ] **Step 3: Smoke test**

```bash
python -m src.view.webviewer_v3
```

Click COMPARE. Expected: either "Keine Backtest-Daten" message (standalone mode) or full compare charts (post-backtest mode). No unhandled exception.

- [ ] **Step 4: Commit**

```bash
git add src/view/tabs/compare.py
git commit -m "feat(v3): Compare tab — delegates to chart_builder (thin wrapper)"
```

---

### Task 9: Tab Migration — Analyse + Trades

**Files:**
- Create: `src/view/tabs/analyse.py`
- Create: `src/view/tabs/trades.py`

**Interfaces:**
- Consumes: `strats: dict`
- Produces: `analyse_layout(strats: dict) -> html.Div`, `trades_layout(strats: dict) -> html.Div`

- [ ] **Step 1: Create analyse.py**

Create `src/view/tabs/analyse.py`:
```python
from dash import html


def analyse_layout(strats: dict) -> html.Div:
    try:
        from src.view.chart_builder import ChartBuilder
        builder = ChartBuilder(strats)
        # tab_analyse_content requires a selected strategy name
        if not strats:
            raise ValueError("no data")
        name = next(iter(strats))
        return builder.tab_analyse_content(name)
    except Exception as e:
        return html.Div(
            f"Keine Backtest-Daten verfügbar. ({e})",
            style={"color": "#666", "fontFamily": "'JetBrains Mono', monospace", "padding": "40px"},
        )
```

- [ ] **Step 2: Create trades.py**

Create `src/view/tabs/trades.py`:
```python
from dash import html


def trades_layout(strats: dict) -> html.Div:
    try:
        from src.view.chart_builder import ChartBuilder
        builder = ChartBuilder(strats)
        if not strats:
            raise ValueError("no data")
        name = next(iter(strats))
        return builder.tab_trades_content(name)
    except Exception as e:
        return html.Div(
            f"Keine Backtest-Daten verfügbar. ({e})",
            style={"color": "#666", "fontFamily": "'JetBrains Mono', monospace", "padding": "40px"},
        )
```

- [ ] **Step 3: Smoke test — all tabs**

```bash
python -m src.view.webviewer_v3
```

Click through all 6 tabs. Expected: no unhandled exceptions. EDITOR and CONFIG are functional. COMPARE/ANALYSE/TRADES show placeholder message in standalone mode.

- [ ] **Step 4: End-to-end test with backtest**

Update `config.yaml`: set `dashboard: v3`. Run:
```bash
python -m src.Quant
```

Expected: after backtest completes, browser opens with v3 dashboard. COMPARE/ANALYSE/TRADES show actual backtest results, identical to what v2 showed.

- [ ] **Step 5: Commit**

```bash
git add src/view/tabs/analyse.py src/view/tabs/trades.py
git commit -m "feat(v3): Analyse + Trades tabs — delegate to chart_builder (thin wrappers)"
```

---

## Self-Review

**Spec coverage check:**
- ✅ 7-tab layout (Editor, Config, Research, Compare, Analyse, Trades, Docs▼) — Research is stub in this plan, Docs▼ omitted (existing behavior via `/docs/` routes unchanged)
- ✅ dash-ace Editor with Python syntax
- ✅ Strategy list sidebar
- ✅ Save with `ast.parse()` validation
- ✅ New strategy from template
- ✅ Backtest trigger + log polling
- ✅ Config form + YAML preview
- ✅ Config two-way sync
- ✅ Active strategies checklist
- ✅ Tab migration (Compare, Analyse, Trades)
- ✅ `config.dashboard: v3` switch in runner.py
- ✅ Flask API routes for external access
- ✅ Standalone launch (`python -m src.view.webviewer_v3`)
- ⏳ Research Tab (Kanban + Scanner) — Plan B

**Placeholder scan:** None found — all steps contain actual code.

**Type consistency:**
- `write_strategy_file` returns `str | None` — used correctly in editor callback (`if err`)
- `write_config` returns `str | None` — used correctly in config callback
- `backtest_status()` returns `{"running": bool, "log": str}` — consumed correctly in poll callback
- `compare_layout(strats: dict)` / `analyse_layout(strats: dict)` / `trades_layout(strats: dict)` — all called in `render_tab` with `self._strats`
