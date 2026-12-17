"""
Candle-Persistenz im Result Store (M2).

save_run() persistiert zusätzlich candles.parquet (t/o/h/l/c + Level-Spalten
aus trade_drawings._level_columns) pro Strategie, sofern final_df OHLC hat.
ensure_chart_data() lädt sie lazy nach und rekonstruiert raw_t +
trade_contexts — damit funktioniert der Trade-Chart im Artifact-Modus.

Der bestehende Kontrakt bleibt erhalten: load_run() füllt final_df/raw_t/
trade_contexts weiterhin mit neutralen Platzhaltern (Wallet-Start bleibt
schnell); erst ensure_chart_data() lädt die Candles von der Platte.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.view.data_prep import make_strat_dict


def _ohlc_df(*, n: int = 40) -> pl.DataFrame:
    """OHLC-DataFrame mit PnL-, Level- und Feature-Spalte."""
    t0 = datetime(2026, 1, 5)
    base = [100.0 + i for i in range(n)]
    return pl.DataFrame({
        "t":               pl.Series([t0 + timedelta(minutes=i) for i in range(n)],
                                     dtype=pl.Datetime("us")),
        "o":               pl.Series(base, dtype=pl.Float32),
        "h":               pl.Series([p + 1.0 for p in base], dtype=pl.Float32),
        "l":               pl.Series([p - 1.0 for p in base], dtype=pl.Float32),
        "c":               pl.Series([p + 0.5 for p in base], dtype=pl.Float32),
        "last_swing_high": pl.Series([p + 2.0 for p in base], dtype=pl.Float32),
        "rsi_14":          pl.Series([50.0] * n, dtype=pl.Float32),
        "pnl_x":           pl.Series([10_000.0 + 10.0 * i for i in range(n)],
                                     dtype=pl.Float64),
    })


def _tlog() -> pl.DataFrame:
    return pl.DataFrame({
        "entry_idx":   [5, 20],
        "exit_idx":    [10, 30],
        "direction":   [1, -1],
        "entry_price": [105.0, 120.0],
        "sl_price":    [103.0, 123.0],
        "tp_price":    [110.0, 115.0],
        "exit_price":  [110.0, 115.0],
        "pnl":         [50.0, 50.0],
        "exit_reason": [1, 1],
    })


def _ohlc_strat_view(*, name: str = "Chart Strat"):
    return make_strat_dict(
        name=name, df=_ohlc_df(), pnl_col="pnl_x",
        tlog=_tlog(), mc_result={}, wfo=None, regime=None,
    )


def _equity_only_strat_view():
    """Portfolio-Aggregat ohne OHLC — darf keine candles.parquet erzeugen."""
    n = 20
    df = pl.DataFrame({
        "t":     pl.Series([datetime(2026, 1, 5) + timedelta(hours=i) for i in range(n)],
                           dtype=pl.Datetime("us")),
        "pnl_x": pl.Series([10_000.0 + 5.0 * i for i in range(n)], dtype=pl.Float64),
    })
    return make_strat_dict(
        name="Equity Only", df=df, pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None,
    )


@pytest.fixture
def results_root(tmp_path):
    return tmp_path / "results"


def _save_single(view, results_root):
    from src.view.result_store import save_run
    return save_run(
        strategy_views=[view],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )


# ── save_run: candles.parquet ─────────────────────────────────────────────────

def test_save_run_writes_candles_parquet_with_ohlc_and_level_columns(results_root):
    run_dir = _save_single(_ohlc_strat_view(), results_root)
    strat_dir = next((run_dir / "strategies").iterdir())

    candles_path = strat_dir / "candles.parquet"
    assert candles_path.exists()

    candles = pl.read_parquet(candles_path)
    assert candles.height == 40
    # Basis-Spalten + Level-Spalte müssen drin sein …
    assert {"t", "o", "h", "l", "c", "last_swing_high"} <= set(candles.columns)
    # … reine Feature-/PnL-Spalten nicht (Größe klein halten).
    assert "rsi_14" not in candles.columns
    assert "pnl_x" not in candles.columns


def test_save_run_skips_candles_for_equity_only_final_df(results_root):
    run_dir = _save_single(_equity_only_strat_view(), results_root)
    strat_dir = next((run_dir / "strategies").iterdir())
    assert not (strat_dir / "candles.parquet").exists()


# ── load_run: Platzhalter-Kontrakt bleibt, candles_path kommt dazu ────────────

def test_load_run_keeps_placeholders_but_exposes_candles_path(results_root):
    from src.view.result_store import load_run

    run_dir = _save_single(_ohlc_strat_view(), results_root)
    out = load_run(run_directory=run_dir)[0]

    # Wallet-Start bleibt schnell: nichts wird eager geladen.
    assert out["final_df"] is None
    assert out["trade_contexts"] == []
    # Aber der Pfad für lazy loading ist gesetzt.
    assert out["candles_path"] is not None
    assert str(out["candles_path"]).endswith("candles.parquet")


def test_load_run_sets_candles_path_none_when_not_persisted(results_root):
    from src.view.result_store import load_run

    run_dir = _save_single(_equity_only_strat_view(), results_root)
    out = load_run(run_directory=run_dir)[0]
    assert out["candles_path"] is None


# ── ensure_chart_data ─────────────────────────────────────────────────────────

def test_ensure_chart_data_loads_candles_raw_t_and_contexts(results_root):
    from src.view.result_store import ensure_chart_data, load_run

    run_dir = _save_single(_ohlc_strat_view(), results_root)
    view = load_run(run_directory=run_dir)[0]

    assert ensure_chart_data(view=view) is True

    assert view["final_df"] is not None
    assert view["final_df"].height == 40
    assert view["raw_t"].dtype == np.int64
    assert view["raw_t"].shape == (40,)
    # Ein Kontext pro Trade, mit dem persistierten Swing-Level.
    assert len(view["trade_contexts"]) == 2
    assert "last_swing_high" in view["trade_contexts"][0]


def test_ensure_chart_data_returns_false_without_candles(results_root):
    from src.view.result_store import ensure_chart_data, load_run

    run_dir = _save_single(_equity_only_strat_view(), results_root)
    view = load_run(run_directory=run_dir)[0]

    assert ensure_chart_data(view=view) is False
    assert view["final_df"] is None


def test_ensure_chart_data_keeps_existing_final_df_untouched():
    """Channel-Modus: final_df ist schon im Speicher — nichts neu laden."""
    from src.view.result_store import ensure_chart_data

    view = _ohlc_strat_view()
    df_before = view["final_df"]
    contexts_before = view["trade_contexts"]

    assert ensure_chart_data(view=view) is True
    assert view["final_df"] is df_before
    assert view["trade_contexts"] is contexts_before
