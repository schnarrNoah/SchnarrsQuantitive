"""
results.py — Lese-Layer über results/live/ (M6).

Der Runner schreibt trades.parquet + status.json; die LIVE-Tabs lesen
ausschließlich über diese Funktionen. Korrupte/fehlende Dateien degradieren
zu leeren Ergebnissen — nie eine Exception in den View.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from src.core.log import get_logger

_log = get_logger("live.results")

DEFAULT_LIVE_ROOT = Path("results") / "live"


def load_live_trades(
    *,
    results_root: Path = DEFAULT_LIVE_ROOT,
    strategy_name: "str | None" = None,
) -> pl.DataFrame:
    """Alle Live-Trades (alle Strategien concat), optional auf eine
    Strategie gefiltert. Leer bei fehlendem Verzeichnis oder Lesefehlern."""
    root = Path(results_root)
    if not root.exists():
        return pl.DataFrame()
    frames: list[pl.DataFrame] = []
    for path in sorted(root.glob("*/trades.parquet")):
        try:
            frames.append(pl.read_parquet(path))
        except Exception:
            _log.warning("Live-Trades %s nicht lesbar — übersprungen.",
                         path, exc_info=True)
    if not frames:
        return pl.DataFrame()
    trades = pl.concat(frames, how="diagonal")
    if strategy_name is not None and "strategy" in trades.columns:
        trades = trades.filter(pl.col("strategy") == strategy_name)
    return trades.sort("entry_t", descending=True) if "entry_t" in trades.columns \
           else trades


def load_live_status(*, results_root: Path = DEFAULT_LIVE_ROOT) -> "dict | None":
    """status.json des Runners — None bei fehlender/korrupter Datei."""
    path = Path(results_root) / "status.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        _log.warning("status.json nicht lesbar.", exc_info=True)
        return None
