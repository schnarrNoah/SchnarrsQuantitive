"""
M6: results.py — Lese-Layer über results/live/ (Trades + Runner-Status).
Der View liest ausschließlich über diese Funktionen.
"""
from __future__ import annotations

import json
from datetime import datetime

import polars as pl


def _write_trades(root, slug: str, pnls: list[float]) -> None:
    directory = root / slug
    directory.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "entry_t": [datetime(2026, 7, 12, 10, i) for i in range(len(pnls))],
        "exit_t":  [datetime(2026, 7, 12, 10, i, 30) for i in range(len(pnls))],
        "pnl": pnls,
        "direction": [1] * len(pnls),
        "strategy": [slug.upper()] * len(pnls),
        "leg": ["BTCUSDT"] * len(pnls),
    }).write_parquet(directory / "trades.parquet")


def test_load_live_trades_concats_all_strategies(tmp_path):
    from src.live.results import load_live_trades
    _write_trades(tmp_path, "alpha", [1.0, 2.0])
    _write_trades(tmp_path, "beta", [3.0])
    trades = load_live_trades(results_root=tmp_path)
    assert trades.height == 3
    assert set(trades["strategy"].to_list()) == {"ALPHA", "BETA"}


def test_load_live_trades_filters_by_strategy(tmp_path):
    from src.live.results import load_live_trades
    _write_trades(tmp_path, "alpha", [1.0])
    _write_trades(tmp_path, "beta", [2.0, 3.0])
    trades = load_live_trades(results_root=tmp_path, strategy_name="BETA")
    assert trades.height == 2


def test_load_live_trades_empty_root(tmp_path):
    from src.live.results import load_live_trades
    assert load_live_trades(results_root=tmp_path / "missing").is_empty()


def test_load_live_status_roundtrip_and_missing(tmp_path):
    from src.live.results import load_live_status
    assert load_live_status(results_root=tmp_path) is None
    (tmp_path / "status.json").write_text(json.dumps({"started_at": "x"}))
    assert load_live_status(results_root=tmp_path)["started_at"] == "x"


def test_load_live_status_corrupt_file(tmp_path):
    from src.live.results import load_live_status
    (tmp_path / "status.json").write_text("{kaputt")
    assert load_live_status(results_root=tmp_path) is None
