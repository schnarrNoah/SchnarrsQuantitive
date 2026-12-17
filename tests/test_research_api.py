from flask import Flask
import polars as pl
from datetime import datetime, timedelta

from src.view.api.research_api import register_research_routes


def test_board_get_default(tmp_path, monkeypatch):
    import src.research.signal_registry as sr
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    app = Flask(__name__)
    register_research_routes(app)
    with app.test_client() as c:
        rsp = c.get("/api/research/board")
        assert rsp.status_code == 200
        data = rsp.get_json()
        assert "cards" in data


def test_signals_get_empty(tmp_path, monkeypatch):
    import src.research.signal_registry as sr
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    app = Flask(__name__)
    register_research_routes(app)
    with app.test_client() as c:
        rsp = c.get("/api/research/signals")
        assert rsp.status_code == 200
        assert rsp.get_json() == []


def _app(tmp_path, monkeypatch):
    import src.research.signal_registry as sr
    import src.research.signal_templates as st
    monkeypatch.setattr(sr, "SIGNALS_DIR", tmp_path)
    monkeypatch.setattr(st, "TEMPLATES_DIR", tmp_path / "templates")
    app = Flask(__name__)
    register_research_routes(app)
    return app


def test_scan_requires_data_selection(tmp_path, monkeypatch):
    app = _app(tmp_path, monkeypatch)
    with app.test_client() as c:
        rsp = c.post("/api/research/scan", json={"templates": ["x"]})
        assert rsp.status_code == 400
        assert "asset" in rsp.get_json()["error"]


def test_template_crud_roundtrip(tmp_path, monkeypatch):
    app = _app(tmp_path, monkeypatch)
    body = {"name": "my_test", "label": "T {r}", "group": "g",
            "expr": "asset.cvd_imbalance(ratio={r})", "params": {"r": [1.5]}}
    with app.test_client() as c:
        assert c.post("/api/research/templates", json=body).status_code == 200
        listed = c.get("/api/research/templates").get_json()
        assert [t["name"] for t in listed] == ["my_test"]
        assert c.delete("/api/research/templates/my_test").status_code == 200
        assert c.get("/api/research/templates").get_json() == []


def test_template_post_rejects_bad_expression(tmp_path, monkeypatch):
    app = _app(tmp_path, monkeypatch)
    body = {"name": "bad", "label": "B", "group": "g",
            "expr": "asset.nope()", "params": {}}
    with app.test_client() as c:
        rsp = c.post("/api/research/templates", json=body)
        assert rsp.status_code == 400
        assert "error" in rsp.get_json()


def test_assets_lists_data_directories(tmp_path, monkeypatch):
    import src.view.api.research_api as ra
    monkeypatch.setattr(ra, "DATA_DIR", tmp_path)
    (tmp_path / "BTCUSDT").mkdir()
    (tmp_path / "ETHUSDT").mkdir()
    app = Flask(__name__)
    register_research_routes(app)
    with app.test_client() as c:
        assert c.get("/api/research/assets").get_json() == ["BTCUSDT", "ETHUSDT"]


def test_set_scan_data_is_gone():
    import src.view.api.research_api as ra
    assert not hasattr(ra, "set_scan_data")


def test_run_scan_warns_on_thin_data(tmp_path, monkeypatch):
    """_run_scan hängt bei < 500 geladenen Bars eine Warnzeile ans Log an."""
    import src.view.api.research_api as ra

    class _StubQuickBacktest:
        """Ersetzt QuickBacktest — liefert einen winzigen DataFrame ohne I/O."""

        def __init__(self, *_args, **_kwargs):
            pass

        def features(self):
            return pl.DataFrame({"close": [1.0, 2.0, 3.0]})

    monkeypatch.setattr(ra, "QuickBacktest", _StubQuickBacktest)
    monkeypatch.setattr(ra, "load_templates", lambda: [])

    ra._run_scan(
        "BTCUSDT", "2024-01-01", "2024-01-02", "1m",
        [], 1, 0.05, None,
    )

    log = ra._scan_state["log"]
    assert any("Nur 3 Bars" in line for line in log)
    assert ra._scan_state["error"] is not None   # keine Kandidaten → RuntimeError


def test_scan_post_threads_hypothesis_id_to_run_scan(tmp_path, monkeypatch):
    """Die Sidebar-Auswahl (hypothesis_id im Request-Body) muss bis in den
    _run_scan-Thread durchgereicht werden — sonst bleibt die Registry-
    Herkunft (SignalCard.hypothesis_id) leer, egal welche Hypothese aktiv
    war."""
    app = _app(tmp_path, monkeypatch)
    import src.view.api.research_api as ra

    captured = {}

    def _fake_run_scan(*args):
        captured["args"] = args
        # Der echte _run_scan setzt "running" in seinem finally-Block zurück
        # — das muss der Stub nachbilden, sonst bleibt der Scan-Zustand für
        # spätere Tests fälschlich auf "läuft" stehen (409 statt 202).
        ra._scan_state["running"] = False

    monkeypatch.setattr(ra, "_run_scan", _fake_run_scan)

    class _SyncThread:
        def __init__(self, target, args, daemon=True):
            self._target, self._args = target, args

        def start(self):
            self._target(*self._args)

    monkeypatch.setattr(ra.threading, "Thread", _SyncThread)

    with app.test_client() as c:
        rsp = c.post("/api/research/scan", json={
            "asset": "BTCUSDT", "start": "2024-01-01", "end": "2024-01-02",
            "templates": [], "hypothesis_id": "card-a1b2c3d4",
        })
        assert rsp.status_code == 202
    assert captured["args"][-1] == "card-a1b2c3d4"


def test_scan_post_persists_scan_config_onto_board_card(tmp_path, monkeypatch):
    """POST /api/research/scan mit hypothesis_id muss die ausgewählten
    Blöcke+Combine synchron (vor Thread-Start) in scan_config der passenden
    Board-Karte schreiben — sonst zeigt der Scanner beim nächsten Auswählen
    dieser Hypothese wieder alle Blöcke statt der zuletzt genutzten."""
    app = _app(tmp_path, monkeypatch)
    import src.research.signal_registry as sr
    import src.view.api.research_api as ra

    sr.save_board({
        "cards": [{"id": "card-x", "label": "X", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    })

    def _fake_run_scan(*args):
        ra._scan_state["running"] = False

    monkeypatch.setattr(ra, "_run_scan", _fake_run_scan)

    class _SyncThread:
        def __init__(self, target, args, daemon=True):
            self._target, self._args = target, args

        def start(self):
            self._target(*self._args)

    monkeypatch.setattr(ra.threading, "Thread", _SyncThread)

    with app.test_client() as c:
        rsp = c.post("/api/research/scan", json={
            "asset": "BTCUSDT", "start": "2024-01-01", "end": "2024-01-02",
            "templates": ["bullish_candle", "wide_body"], "combine": 2,
            "hypothesis_id": "card-x",
        })
        assert rsp.status_code == 202

    board = sr.load_board()
    card = next(c for c in board["cards"] if c["id"] == "card-x")
    assert card["scan_config"] == {"templates": ["bullish_candle", "wide_body"],
                                    "combine": 2}


def test_scan_post_without_hypothesis_id_does_not_touch_board(tmp_path, monkeypatch):
    """Sidebar auf "ALLE" (kein hypothesis_id) -> kein Board-Schreibzugriff,
    keine Karte wird ungewollt verändert."""
    app = _app(tmp_path, monkeypatch)
    import src.research.signal_registry as sr
    import src.view.api.research_api as ra

    board_before = {
        "cards": [{"id": "card-x", "label": "X", "notes": "",
                   "scan_config": {"templates": [], "combine": 1},
                   "retired": False}],
    }
    sr.save_board(board_before)

    def _fake_run_scan(*args):
        ra._scan_state["running"] = False

    monkeypatch.setattr(ra, "_run_scan", _fake_run_scan)

    class _SyncThread:
        def __init__(self, target, args, daemon=True):
            self._target, self._args = target, args

        def start(self):
            self._target(*self._args)

    monkeypatch.setattr(ra.threading, "Thread", _SyncThread)

    with app.test_client() as c:
        rsp = c.post("/api/research/scan", json={
            "asset": "BTCUSDT", "start": "2024-01-01", "end": "2024-01-02",
            "templates": ["bullish_candle"], "combine": 2,
        })
        assert rsp.status_code == 202

    assert sr.load_board() == board_before


def test_scan_post_defaults_hypothesis_id_to_empty(tmp_path, monkeypatch):
    """Sidebar auf "ALLE" (kein hypothesis_id im Body) -> leerer String,
    nicht None/KeyError."""
    app = _app(tmp_path, monkeypatch)
    import src.view.api.research_api as ra

    captured = {}

    def _fake_run_scan(*args):
        captured["args"] = args
        # Der echte _run_scan setzt "running" in seinem finally-Block zurück
        # — das muss der Stub nachbilden, sonst bleibt der Scan-Zustand für
        # spätere Tests fälschlich auf "läuft" stehen (409 statt 202).
        ra._scan_state["running"] = False

    monkeypatch.setattr(ra, "_run_scan", _fake_run_scan)

    class _SyncThread:
        def __init__(self, target, args, daemon=True):
            self._target, self._args = target, args

        def start(self):
            self._target(*self._args)

    monkeypatch.setattr(ra.threading, "Thread", _SyncThread)

    with app.test_client() as c:
        rsp = c.post("/api/research/scan", json={
            "asset": "BTCUSDT", "start": "2024-01-01", "end": "2024-01-02",
            "templates": [],
        })
        assert rsp.status_code == 202
    assert captured["args"][-1] == ""
