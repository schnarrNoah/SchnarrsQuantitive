"""
M6: LiveTestRunner — baut aktive Strategien, erkennt abgeschlossene Kerzen,
lässt run_strategy() (Backtest-Pfad) auf dem Live-Buffer laufen, persistiert
nur Live-Trades (Entry ≥ Startzeit) und isoliert Strategie-Fehler.
Feed und Strategien sind komplett gemockt — kein Netz, keine echten Module.
"""
from __future__ import annotations

import json
import sys
import types
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import polars as pl
import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

_T0 = datetime(2026, 7, 12, 10, 0, 0)


def _l0_frame(n: int, start: datetime = _T0) -> pl.DataFrame:
    ts = [start + timedelta(minutes=i) for i in range(n)]
    return pl.DataFrame({
        "t": ts,
        "o": [100.0] * n, "h": [101.0] * n, "l": [99.0] * n, "c": [100.5] * n,
        "v": [10.0] * n, "buy_vol": [6.0] * n, "sell_vol": [4.0] * n,
        "delta": [2.0] * n,
        "t_int": [(t.hour * 3600 + t.minute * 60 + t.second) for t in ts],
    }).with_columns(
        pl.col("t").cast(pl.Datetime("ms")),
        pl.col("o", "h", "l", "c", "v", "buy_vol", "sell_vol", "delta").cast(pl.Float32),
        pl.col("t_int").cast(pl.Int32),
    )


class _FakeFeed:
    """Gibt pro update() den jeweils nächsten vorbereiteten Buffer zurück."""

    def __init__(self, buffers_by_symbol: dict):
        self._buffers = {s: list(seq) for s, seq in buffers_by_symbol.items()}
        self.seeded: dict = {}

    def seed(self, *, symbol, interval, candles):
        self.seeded[(symbol, interval)] = candles

    def update(self, *, symbol, interval):
        seq = self._buffers.get(symbol, [])
        candles = seq.pop(0) if len(seq) > 1 else (seq[0] if seq else None)
        if candles is None:
            return {"candles": None, "error": "no data"}
        return {"candles": candles, "error": None}


class _DummyStrategy:
    """Minimale Strategie-Attrappe: run_strategy liefert ein festes Trade-Log."""

    def __init__(self, name: str, trade_log: "pl.DataFrame | None" = None,
                 fail: bool = False):
        self.name = name
        self.pnl_col = f"pnl_{name.lower()}"
        self.trade_log = pl.DataFrame()
        self._fixed_tlog = trade_log
        self._fail = fail
        self.calls = 0

    def run_strategy(self, df: pl.DataFrame, settings: dict):
        self.calls += 1
        if self._fail:
            raise RuntimeError("strategy exploded")
        tlog = self._fixed_tlog if self._fixed_tlog is not None else pl.DataFrame()
        return SimpleNamespace(trade_log=tlog, equity_df=df, pnl_col=self.pnl_col)


def _entry(strategy, ticker="BTCUSDT"):
    return {
        "name": strategy.name,
        "strategy": strategy,
        "legs": [{"ticker": ticker, "context_tickers": []}],
    }


def _tlog(entry_idx: int, exit_idx: int, pnl: float = 12.5) -> pl.DataFrame:
    return pl.DataFrame({
        "entry_idx": [entry_idx], "exit_idx": [exit_idx],
        "direction": [1], "entry_price": [100.0], "exit_price": [101.0],
        "exit_reason": [1], "pnl": [pnl],
        "sl_price": [99.0], "tp_price": [101.0],
    })


def _runner(tmp_path, entries, feed, *, started_at=_T0):
    from src.live.runner import LiveTestRunner
    return LiveTestRunner(
        project_root=tmp_path,
        strategy_entries=entries,
        feed=feed,
        results_root=tmp_path / "results" / "live",
        started_at=started_at,
        sessions=[],
    )


# ── build_live_strategies ─────────────────────────────────────────────────────

def test_build_live_strategies_builds_active_with_legs(monkeypatch):
    captured = {}

    class _FakeStrategyClass:
        TRADE_ASSETS = ["ETHUSDT"]

        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.name = kwargs["name"]

        def _setup_asset_properties(self, tickers):
            captured["tickers"] = tickers

    module = types.ModuleType("tests_fake_strategy_module")
    module.FakeStrategy = _FakeStrategyClass
    monkeypatch.setitem(sys.modules, "tests_fake_strategy_module", module)

    from src.live.runner import build_live_strategies
    entries = build_live_strategies(
        active_strategies=[
            {"active": True, "module_name": "tests_fake_strategy_module",
             "class_name": "FakeStrategy", "display_name": "Fake",
             "assets": ["data/ETHUSDT", "data/BTCUSDT"], "session": None},
            {"active": False, "module_name": "x", "class_name": "Y",
             "display_name": "Inaktiv", "assets": ["data/BTCUSDT"]},
        ],
        backtest_config={
            "balance": 10_000.0, "risk_percent": 0.01,
            "entry_fee_rate": 0.0005, "exit_fee_rate": 0.0005,
            "slippage": 0.0001, "max_trade_candles": 390, "max_leverage": 10.0,
        },
    )
    assert len(entries) == 1
    assert entries[0]["name"] == "Fake"
    assert entries[0]["legs"] == [
        {"ticker": "ETHUSDT", "context_tickers": ["BTCUSDT"]}]
    assert captured["initial_balance"] == pytest.approx(10_000.0)
    assert captured["tickers"] == ["ETHUSDT", "BTCUSDT"]


def test_build_live_strategies_skips_broken_module():
    from src.live.runner import build_live_strategies
    entries = build_live_strategies(
        active_strategies=[
            {"active": True, "module_name": "does.not.exist",
             "class_name": "Nope", "display_name": "Kaputt",
             "assets": ["data/BTCUSDT"]},
        ],
        backtest_config={"balance": 1000.0, "risk_percent": 0.01,
                         "entry_fee_rate": 0, "exit_fee_rate": 0,
                         "slippage": 0, "max_trade_candles": 10,
                         "max_leverage": 1.0},
    )
    assert entries == []


# ── run_once: Kerzen-Erkennung ────────────────────────────────────────────────

def test_run_once_runs_strategy_only_on_new_closed_candle(tmp_path):
    strategy = _DummyStrategy("S1")
    # Gleicher Buffer zweimal → zweiter run_once sieht keine neue geschlossene Kerze.
    buffer = _l0_frame(5)
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [buffer, buffer]}))
    runner.run_once()
    runner.run_once()
    assert strategy.calls == 1


def test_run_once_passes_only_closed_candles(tmp_path):
    received = {}

    class _Spy(_DummyStrategy):
        def run_strategy(self, df, settings):
            received["height"] = df.height
            return super().run_strategy(df, settings)

    strategy = _Spy("S1")
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(5)]}))
    runner.run_once()
    assert received["height"] == 4   # letzte (offene) Kerze abgeschnitten


# ── run_once: Live-Trade-Persistenz ───────────────────────────────────────────

def test_run_once_persists_only_trades_after_start(tmp_path):
    # 10 Kerzen ab _T0; Runner-Start bei Kerze 5. Trade A entert bei idx 2
    # (Warmup — verwerfen), Trade B bei idx 6 (live — behalten).
    tlog = pl.concat([_tlog(2, 3, pnl=1.0), _tlog(6, 7, pnl=2.0)])
    strategy = _DummyStrategy("S1", trade_log=tlog)
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(10)]}),
                     started_at=_T0 + timedelta(minutes=5))
    runner.run_once()
    saved = pl.read_parquet(tmp_path / "results/live/s1/trades.parquet")
    assert saved.height == 1
    assert saved["pnl"][0] == pytest.approx(2.0)
    assert saved["strategy"][0] == "S1"
    assert saved["leg"][0] == "BTCUSDT"
    assert "entry_t" in saved.columns and "exit_t" in saved.columns


def test_run_once_dedupes_repeated_trades(tmp_path):
    tlog = _tlog(6, 7, pnl=2.0)
    strategy = _DummyStrategy("S1", trade_log=tlog)
    buffers = [_l0_frame(10), _l0_frame(11)]   # zweite Runde: neue Kerze
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": buffers}), started_at=_T0)
    runner.run_once()
    runner.run_once()
    saved = pl.read_parquet(tmp_path / "results/live/s1/trades.parquet")
    assert saved.height == 1


# ── run_once: Fehler-Isolation + status.json ──────────────────────────────────

def test_run_once_isolates_strategy_error_and_reports_status(tmp_path):
    broken = _DummyStrategy("Kaputt", fail=True)
    healthy = _DummyStrategy("Gesund", trade_log=_tlog(2, 3))
    runner = _runner(
        tmp_path, [_entry(broken), _entry(healthy)],
        _FakeFeed({"BTCUSDT": [_l0_frame(5)]}), started_at=_T0)
    runner.run_once()

    assert healthy.calls == 1
    status = json.loads((tmp_path / "results/live/status.json").read_text())
    assert status["strategies"]["Kaputt"]["error"]
    assert status["strategies"]["Gesund"]["error"] is None
    assert status["strategies"]["Gesund"]["n_live_trades"] == 1
    assert status["symbols"]["BTCUSDT"]
    assert status["started_at"]


def test_run_once_survives_feed_error(tmp_path):
    strategy = _DummyStrategy("S1")
    runner = _runner(tmp_path, [_entry(strategy)], _FakeFeed({}))
    runner.run_once()   # Feed liefert error — darf nicht werfen
    assert strategy.calls == 0


# ── Kontext-Joins ─────────────────────────────────────────────────────────────

def test_join_context_frames_prefixes_and_forward_fills():
    from src.live.runner import join_context_frames
    primary = _l0_frame(3)
    context = _l0_frame(2)   # kürzer → letzte Zeile muss forward-filled werden
    joined = join_context_frames(
        primary=primary, contexts={"ETHUSDT": context})
    assert "ethusdt_c" in joined.columns
    assert joined["ethusdt_c"].null_count() == 0
    assert joined.height == 3


# ── Kontext-Cache für LIVE-Chart-Overlay ──────────────────────────────────────

def test_get_context_returns_none_before_first_run(tmp_path):
    strategy = _DummyStrategy("S1")
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(5)]}))
    assert runner.get_context(strategy_name="S1", ticker="BTCUSDT") is None


def test_get_context_caches_equity_df_after_run_once(tmp_path):
    strategy = _DummyStrategy("S1")
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(5)]}))
    runner.run_once()
    ctx = runner.get_context(strategy_name="S1", ticker="BTCUSDT")
    assert ctx is not None
    assert ctx.height == 4   # nur die geschlossenen Kerzen (letzte ist offen)


def test_get_context_returns_none_for_unknown_leg(tmp_path):
    strategy = _DummyStrategy("S1")
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(5)]}))
    runner.run_once()
    assert runner.get_context(strategy_name="S1", ticker="ETHUSDT") is None
    assert runner.get_context(strategy_name="Unbekannt", ticker="BTCUSDT") is None


def test_get_context_bounded_to_tail_rows(tmp_path):
    from src.live.runner import _CONTEXT_TAIL_ROWS
    strategy = _DummyStrategy("S1")
    big = _l0_frame(_CONTEXT_TAIL_ROWS + 200)
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [big]}))
    runner.run_once()
    ctx = runner.get_context(strategy_name="S1", ticker="BTCUSDT")
    assert ctx.height == _CONTEXT_TAIL_ROWS


def test_get_default_runner_none_before_start(monkeypatch):
    import src.live.runner as runner_mod
    monkeypatch.setattr(runner_mod, "_default_runner", None)
    assert runner_mod.get_default_runner() is None


def test_get_default_runner_returns_started_instance(monkeypatch, tmp_path):
    import src.live.runner as runner_mod
    strategy = _DummyStrategy("S1")
    runner = _runner(tmp_path, [_entry(strategy)],
                     _FakeFeed({"BTCUSDT": [_l0_frame(5)]}))
    monkeypatch.setattr(runner_mod, "_default_runner", runner)
    assert runner_mod.get_default_runner() is runner
