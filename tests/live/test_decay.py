"""
M7: Decay-Wächter — Erwartungsband aus CPCV-OOS-Pfaden (über Trade-Index)
und Ampel-Status aus rollierender Live-Trade-Sharpe vs. 5%-Perzentil der
CPCV-OOS-Sharpe-Verteilung.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest


def _cpcv_result(*, sharpes=(0.5, 1.0, 1.5), tlogs_pnl=None) -> dict:
    """Nachbau der echten CPCVOrchestrator.run()-Struktur (ein Key)."""
    if tlogs_pnl is None:
        tlogs_pnl = [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0], [30.0, 30.0, 30.0]]
    parts = [
        pl.DataFrame({
            "combo_id": pl.Series([i] * len(pnls), dtype=pl.Int32),
            "entry_idx": list(range(len(pnls))),
            "pnl": pnls,
        })
        for i, pnls in enumerate(tlogs_pnl)
    ]
    return {
        "n_groups": 6, "k_test": 2, "n_combinations": len(tlogs_pnl),
        "results": {"strat_x": {
            "oos_sharpes": np.array(sharpes, dtype=float),
            "pct5_sharpe": float(np.percentile(np.array(sharpes), 5)),
            "combined_oos_tlog": pl.concat(parts),
            "n_valid": len(sharpes), "n_errors": 0,
        }},
    }


def _live_trades(pnls: list[float]) -> pl.DataFrame:
    from datetime import datetime, timedelta
    base = datetime(2026, 7, 12, 10, 0)
    return pl.DataFrame({
        "entry_t": [base + timedelta(minutes=i) for i in range(len(pnls))],
        "exit_t":  [base + timedelta(minutes=i, seconds=30) for i in range(len(pnls))],
        "pnl": pnls,
    })


# ── expected_band ─────────────────────────────────────────────────────────────

def test_expected_band_percentiles_over_trade_index():
    from src.live.decay import expected_band
    band = expected_band(cpcv_result=_cpcv_result())
    # Kumulierte Pfade: [10,20,30], [20,40,60], [30,60,90]
    assert band["trade_index"] == [1, 2, 3]
    assert band["q50"] == pytest.approx([20.0, 40.0, 60.0])
    assert band["q05"][0] < band["q50"][0] < band["q95"][0]


def test_expected_band_caps_at_min_common_length():
    from src.live.decay import expected_band
    band = expected_band(cpcv_result=_cpcv_result(
        tlogs_pnl=[[10.0, 10.0], [20.0, 20.0, 20.0, 20.0]]))
    assert band["trade_index"] == [1, 2]


def test_expected_band_empty_without_cpcv():
    from src.live.decay import expected_band
    assert expected_band(cpcv_result=None) == {}
    assert expected_band(cpcv_result={"results": {}}) == {}


# ── decay_status ──────────────────────────────────────────────────────────────

def test_decay_status_ok_when_above_threshold():
    from src.live.decay import decay_status
    # Konstant positive Live-PnL mit Rauschen → Sharpe deutlich > pct5.
    status = decay_status(
        live_trades=_live_trades([10.0, 12.0, 9.0, 11.0, 10.0] * 4),
        cpcv_result=_cpcv_result(sharpes=(-0.5, 0.0, 0.5)),
        window=20,
    )
    assert status["status"] == "ok"
    assert status["live_sharpe"] > status["threshold"]


def test_decay_status_fail_when_below_pct5():
    from src.live.decay import decay_status
    status = decay_status(
        live_trades=_live_trades([-10.0, -12.0, -9.0, -11.0, -10.0] * 4),
        cpcv_result=_cpcv_result(sharpes=(1.0, 1.5, 2.0)),
        window=20,
    )
    assert status["status"] == "fail"


def test_decay_status_warn_with_too_few_trades():
    from src.live.decay import decay_status
    status = decay_status(
        live_trades=_live_trades([5.0, 6.0]),
        cpcv_result=_cpcv_result(),
        window=20,
    )
    assert status["status"] == "warn"
    assert status["n_trades"] == 2


def test_decay_status_unknown_without_cpcv_or_trades():
    from src.live.decay import decay_status
    assert decay_status(live_trades=_live_trades([1.0]),
                        cpcv_result=None, window=20)["status"] == "unknown"
    assert decay_status(live_trades=pl.DataFrame(),
                        cpcv_result=_cpcv_result(), window=20)["status"] == "unknown"


# ── rolling_window_stats ────────────────────────────────────────────────────

def _live_trades_at(pnls: list[float], *, days_ago: list[float], now: "datetime") -> pl.DataFrame:
    from datetime import timedelta
    return pl.DataFrame({
        "entry_t": [now - timedelta(days=d, minutes=5) for d in days_ago],
        "exit_t":  [now - timedelta(days=d) for d in days_ago],
        "pnl": pnls,
    })


def test_rolling_window_stats_filters_by_calendar_days():
    from datetime import datetime
    from src.live.decay import rolling_window_stats
    now = datetime(2026, 7, 20, 12, 0)
    trades = _live_trades_at([10.0, 20.0, -5.0, 100.0],
                             days_ago=[1, 5, 10, 20], now=now)
    stats = rolling_window_stats(live_trades=trades, window_days=14, now=now)
    assert stats["n_trades"] == 3          # der 20-Tage-alte Trade fällt raus
    assert stats["pnl"] == pytest.approx(25.0)
    assert stats["win_rate"] == pytest.approx(200.0 / 3.0)   # 2 von 3 Trades positiv
    assert stats["window_days"] == 14


def test_rolling_window_stats_empty_without_matching_trades():
    from datetime import datetime
    from src.live.decay import rolling_window_stats
    now = datetime(2026, 7, 20, 12, 0)
    trades = _live_trades_at([10.0], days_ago=[30], now=now)
    stats = rolling_window_stats(live_trades=trades, window_days=14, now=now)
    assert stats == {"n_trades": 0, "pnl": 0.0, "win_rate": 0.0, "sharpe": 0.0,
                     "window_days": 14}


def test_rolling_window_stats_empty_without_trades():
    from src.live.decay import rolling_window_stats
    stats = rolling_window_stats(live_trades=pl.DataFrame(), window_days=14)
    assert stats["n_trades"] == 0
    assert stats["pnl"] == 0.0


def test_rolling_window_stats_positive_sharpe_for_consistent_gains():
    from datetime import datetime
    from src.live.decay import rolling_window_stats
    now = datetime(2026, 7, 20, 12, 0)
    trades = _live_trades_at([10.0, 12.0, 9.0, 11.0], days_ago=[1, 2, 3, 4], now=now)
    stats = rolling_window_stats(live_trades=trades, window_days=14, now=now)
    assert stats["n_trades"] == 4
    assert stats["win_rate"] == pytest.approx(100.0)
    assert stats["sharpe"] > 0


def test_rolling_window_stats_handles_naive_exit_t_with_default_now():
    """Reale Live-Trades (feed.py) haben ein naives exit_t — der Default
    `now=datetime.now(timezone.utc)` darf nicht an einem tz-Mismatch
    scheitern."""
    from datetime import datetime, timezone
    from src.live.decay import rolling_window_stats
    naive_now = datetime.now(timezone.utc).replace(tzinfo=None)
    trades = _live_trades_at([5.0], days_ago=[0.01], now=naive_now)
    stats = rolling_window_stats(live_trades=trades, window_days=14)
    assert stats["n_trades"] == 1
