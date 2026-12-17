"""QuickBacktest.features() — exercises the real FeatureStore per-month
callback contract (get_l0/get_l1 call compute functions with (year, month)
and (df) respectively). A prior bug wrapped both in zero-arg lambdas,
which only surfaces once FeatureStore actually tries to invoke them for
an uncached month — no existing test caught it because nothing called
.features() end-to-end against a real asset directory."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.research.quick_backtest import QuickBacktest

_BTC_DIR = Path(__file__).resolve().parents[1] / "data" / "BTCUSDT"


@pytest.mark.skipif(not _BTC_DIR.exists(), reason="data/BTCUSDT not available")
def test_features_loads_without_lambda_signature_mismatch():
    qb = QuickBacktest(str(_BTC_DIR), start="2024-01-01", end="2024-01-05", interval="1m")
    df = qb.features()
    assert df.height > 0
    for col in ("t", "o", "h", "l", "c", "v"):
        assert col in df.columns


@pytest.mark.skipif(not _BTC_DIR.exists(), reason="data/BTCUSDT not available")
def test_features_caches_on_second_call():
    qb = QuickBacktest(str(_BTC_DIR), start="2024-01-01", end="2024-01-05", interval="1m")
    first = qb.features()
    second = qb.features()
    assert first is second  # in-memory cache, no recompute
