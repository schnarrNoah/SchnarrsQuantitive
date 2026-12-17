"""
Tests für src/utils/momentum.hurst() und Asset.hurst/trending/mean_reverting.
"""

import numpy as np
import polars as pl
import pytest

from src.indicators.momentum import hurst, clear_hurst_cache, _HURST_CACHE
from src.signals.asset import Asset


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _make_df(series: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"c": series})


def _trending_series(n: int = 300, seed: int = 42) -> np.ndarray:
    """
    Stark trending: AR(1)-Renditen mit starker positiver Autokorrelation (phi=0.8).
    Autokorrelierte Renditen → Hurst >> 0.5.
    """
    rng = np.random.default_rng(seed)
    returns = np.zeros(n)
    returns[0] = rng.normal(0.0, 0.003)
    for i in range(1, n):
        returns[i] = 0.8 * returns[i - 1] + rng.normal(0.0, 0.003)
    return 100.0 * np.exp(np.cumsum(returns))


def _mean_reverting_series(n: int = 300, seed: int = 42) -> np.ndarray:
    """Mean-Reverting: Ornstein-Uhlenbeck-Prozess."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    x[0] = 100.0
    theta, mu, sigma = 0.3, 100.0, 0.5
    for i in range(1, n):
        x[i] = x[i - 1] + theta * (mu - x[i - 1]) + sigma * rng.normal()
    return x


def _random_walk_series(n: int = 300, seed: int = 42) -> np.ndarray:
    """Reiner Random Walk (H ≈ 0.5)."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=0.0, scale=0.01, size=n)
    return 100.0 * np.exp(np.cumsum(returns))


# ─────────────────────────────────────────────────────────────
# momentum.hurst()
# ─────────────────────────────────────────────────────────────

class TestHurstExpr:
    def test_returns_float_series(self):
        df = _make_df(_trending_series())
        result = df.select(hurst(100)).to_series()
        assert result.dtype == pl.Float32

    def test_warmup_is_null(self):
        df = _make_df(_trending_series(300))
        result = df.select(hurst(100)).to_series()
        # Warmup-Werte sind null (nicht NaN) damit fill_null() korrekt greift
        assert result[:99].is_null().all()

    def test_first_valid_at_period_minus_one(self):
        df = _make_df(_trending_series(300))
        result = df.select(hurst(100)).to_series()
        assert not result[99] is None
        assert result[99] is not None

    def test_values_in_range(self):
        df = _make_df(_trending_series(300))
        valid = df.select(hurst(100)).to_series().drop_nulls().to_numpy()
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 1.0)

    def test_trending_series_high_hurst(self):
        df = _make_df(_trending_series(500))
        valid = df.select(hurst(100)).to_series().drop_nulls().to_numpy()
        median_h = np.median(valid)
        assert median_h > 0.5, f"Trending series should have H>0.5, got {median_h:.3f}"

    def test_mean_reverting_series_low_hurst(self):
        df = _make_df(_mean_reverting_series(500))
        valid = df.select(hurst(100)).to_series().drop_nulls().to_numpy()
        median_h = np.median(valid)
        assert median_h < 0.5, f"MR series should have H<0.5, got {median_h:.3f}"

    def test_trending_higher_than_mean_reverting(self):
        df_trend = _make_df(_trending_series(400))
        df_mr    = _make_df(_mean_reverting_series(400))
        h_trend = np.median(df_trend.select(hurst(100)).to_series().drop_nulls().to_numpy())
        h_mr    = np.median(df_mr.select(hurst(100)).to_series().drop_nulls().to_numpy())
        assert h_trend > h_mr

    def test_shorter_series_than_period_all_null(self):
        df = _make_df(np.linspace(100, 110, 50))
        result = df.select(hurst(100)).to_series()
        assert result.is_null().all()

    def test_constant_series_graceful(self):
        df = _make_df(np.full(200, 100.0))
        result = df.select(hurst(100)).to_series().drop_nulls().to_numpy()
        # Keine Division-by-Zero — Werte sind 0.0 (S=0 → safe_S greift)
        assert np.all(np.isfinite(result))

    def test_custom_col(self):
        df = pl.DataFrame({"close": _trending_series(200)})
        result = df.select(hurst(50, col="close")).to_series().to_numpy()
        assert not np.all(np.isnan(result))

    def test_period_sensitivity(self):
        # Kleineres Fenster → mehr valide Werte (weniger Warmup)
        arr = _trending_series(300)
        df  = _make_df(arr)
        valid_50  = df.select(hurst(50)).to_series().drop_nulls().len()
        valid_100 = df.select(hurst(100)).to_series().drop_nulls().len()
        assert valid_50 > valid_100


# ─────────────────────────────────────────────────────────────
# Asset.hurst / trending / mean_reverting
# ─────────────────────────────────────────────────────────────

class TestAssetHurst:
    def _df(self, series: np.ndarray) -> pl.DataFrame:
        return pl.DataFrame({"c": series})

    def test_asset_hurst_returns_expr(self):
        asset = Asset()
        expr  = asset.hurst(100)
        assert isinstance(expr, pl.Expr)

    def test_asset_hurst_values(self):
        asset = Asset()
        df    = self._df(_trending_series(300))
        result = df.select(asset.hurst(100)).to_series().to_numpy()
        valid  = result[~np.isnan(result)]
        assert len(valid) > 0
        assert np.all(valid >= 0.0) and np.all(valid <= 1.0)

    def test_trending_condition_type(self):
        from src.signals.builder import Condition
        asset = Asset()
        cond  = asset.trending(period=100)
        assert isinstance(cond, Condition)

    def test_mean_reverting_condition_type(self):
        from src.signals.builder import Condition
        asset = Asset()
        cond  = asset.mean_reverting(period=100)
        assert isinstance(cond, Condition)

    def test_trending_true_for_trending_series(self):
        asset = Asset()
        df    = self._df(_trending_series(500))
        result = df.select(asset.trending(period=100).expr).to_series()
        # Valide Werte (nicht null) auswählen
        valid_mask = df.select(hurst(100)).to_series().is_not_null()
        pct_true   = result.filter(valid_mask).mean()
        assert pct_true > 0.4, f"Expected >40% trending, got {pct_true:.1%}"

    def test_mean_reverting_true_for_mr_series(self):
        asset = Asset()
        df    = self._df(_mean_reverting_series(500))
        result = df.select(asset.mean_reverting(period=100).expr).to_series()
        valid_mask = df.select(hurst(100)).to_series().is_not_null()
        pct_true   = result.filter(valid_mask).mean()
        assert pct_true > 0.4, f"Expected >40% mean-reverting, got {pct_true:.1%}"

    def test_trending_and_mean_reverting_not_both_true(self):
        # Bei normalem Schwellwert (0.55 / 0.45) schließen sich beide aus
        asset = Asset()
        df    = self._df(_trending_series(300))
        t  = df.select(asset.trending(period=100).expr).to_series()
        mr = df.select(asset.mean_reverting(period=100).expr).to_series()
        both = (t & mr).to_numpy()
        assert not np.any(both), "trending und mean_reverting dürfen nicht gleichzeitig True sein"

    def test_context_asset_prefix(self):
        # Kontext-Asset liest btcusdt_c
        btc = Asset("btcusdt")
        df  = pl.DataFrame({"btcusdt_c": _trending_series(300)})
        result = df.select(btc.hurst(100)).to_series().to_numpy()
        valid  = result[~np.isnan(result)]
        assert len(valid) > 0

    def test_custom_threshold(self):
        asset = Asset()
        df    = self._df(_trending_series(400))
        # Mit niedrigem Threshold (0.3) sollten fast alle validen Werte True sein
        result     = df.select(asset.trending(period=100, threshold=0.3).expr).to_series()
        valid_mask = df.select(hurst(100)).to_series().is_not_null()
        pct_true   = result.filter(valid_mask).mean()
        assert pct_true > 0.9

    def test_warmup_values_false_not_nan(self):
        # Hurst-Warmup gibt null zurück → fill_null(False) → bool False in Condition
        asset = Asset()
        df    = self._df(_trending_series(300))
        result = df.select(asset.trending(period=100).expr).to_series()
        # Die ersten 99 Werte müssen False sein (null → False nach fill_null)
        warmup = result[:99].to_list()
        assert all(v is False for v in warmup), f"Warmup-Werte sollten False sein: {warmup[:5]}"


# ─────────────────────────────────────────────────────────────
# clear_hurst_cache()
# ─────────────────────────────────────────────────────────────

class TestClearHurstCache:

    def setup_method(self):
        clear_hurst_cache()

    def test_clear_empties_cache(self):
        # Cache füllen
        arr = np.cumsum(np.random.randn(300)) + 100
        df  = pl.DataFrame({"c": arr})
        df.select(hurst(100)).to_series()
        assert len(_HURST_CACHE) > 0

        clear_hurst_cache()
        assert len(_HURST_CACHE) == 0

    def test_clear_on_empty_cache_no_error(self):
        clear_hurst_cache()   # schon leer → kein Fehler
        clear_hurst_cache()   # zweimal → kein Fehler

    def test_cache_refilled_after_clear(self):
        arr = np.cumsum(np.random.randn(300)) + 100
        df  = pl.DataFrame({"c": arr})

        # Erster Aufruf füllt Cache
        df.select(hurst(100)).to_series()
        size_before = len(_HURST_CACHE)
        assert size_before > 0

        clear_hurst_cache()
        assert len(_HURST_CACHE) == 0

        # Nach Clear: Cache-Miss → wird neu befüllt
        df.select(hurst(100)).to_series()
        assert len(_HURST_CACHE) > 0

    def test_clear_removes_all_entries(self):
        rng = np.random.default_rng(42)
        # Verschiedene Datensätze → mehrere Cache-Einträge
        for _ in range(5):
            arr = np.cumsum(rng.standard_normal(300)) + 100
            pl.DataFrame({"c": arr}).select(hurst(100)).to_series()

        assert len(_HURST_CACHE) > 0
        clear_hurst_cache()
        assert len(_HURST_CACHE) == 0

    def test_result_identical_before_and_after_clear(self):
        """Ergebnis nach Cache-Clear muss identisch sein mit gecachtem Ergebnis."""
        arr = np.cumsum(np.random.default_rng(7).standard_normal(300)) + 100
        df  = pl.DataFrame({"c": arr})

        r1 = df.select(hurst(100)).to_series().to_numpy()
        clear_hurst_cache()
        r2 = df.select(hurst(100)).to_series().to_numpy()

        np.testing.assert_array_equal(
            np.nan_to_num(r1), np.nan_to_num(r2),
            err_msg="Ergebnis nach Cache-Clear weicht ab",
        )
