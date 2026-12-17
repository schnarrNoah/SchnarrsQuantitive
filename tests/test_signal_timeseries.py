"""
Integration tests for Signal API time-series wrappers.

Tests the four Polars pipeline wrappers:
  - acf_lag1               — rolling autocorrelation via pl.Expr (no FeatureDep)
  - has_mean_reversion_structure — composite: Hurst + ACF (no FeatureDep)
  - is_stationary          — rolling ADF via FeatureDep + map_batches
  - is_cointegrated_with   — Engle-Granger via FeatureDep + struct map_batches

Each test creates a small Polars DataFrame, calls the signal method via an Asset
instance, and verifies the output type and that the expression/condition is
evaluable against the DataFrame.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.signals.asset import Asset
from src.signals.builder import Condition


# ── Fixtures ─────────────────────────────────────────────────────────────────

def _make_ohlcv(n: int = 300, seed: int = 0) -> pl.DataFrame:
    """Small OHLCV DataFrame with standard column names (no prefix = primary asset)."""
    rng    = np.random.default_rng(seed)
    closes = np.cumsum(rng.normal(0.0, 1.0, n)) + 100.0
    opens  = closes + rng.normal(0.0, 0.1, n)
    highs  = np.maximum(closes, opens) + abs(rng.normal(0.0, 0.2, n))
    lows   = np.minimum(closes, opens) - abs(rng.normal(0.0, 0.2, n))
    vols   = rng.uniform(1000.0, 5000.0, n)
    return pl.DataFrame({
        "o": opens.astype(np.float32),
        "h": highs.astype(np.float32),
        "l": lows.astype(np.float32),
        "c": closes.astype(np.float32),
        "v": vols.astype(np.float32),
    })


def _make_ohlcv_two_assets(n: int = 300, seed: int = 1) -> pl.DataFrame:
    """DataFrame with two asset columns (primary + 'btc' prefix) for cointegration tests."""
    rng      = np.random.default_rng(seed)
    common   = np.cumsum(rng.normal(0.0, 1.0, n)) + 100.0
    closes1  = common + rng.normal(0.0, 0.5, n)     # primary: 'c'
    closes2  = common * 2 + rng.normal(0.0, 0.5, n) # context: 'btc_c'
    return pl.DataFrame({
        "o":     closes1.astype(np.float32),
        "h":     (closes1 + 0.5).astype(np.float32),
        "l":     (closes1 - 0.5).astype(np.float32),
        "c":     closes1.astype(np.float32),
        "v":     np.ones(n, dtype=np.float32) * 1000.0,
        "btc_c": closes2.astype(np.float32),
        "btc_h": (closes2 + 1.0).astype(np.float32),
        "btc_l": (closes2 - 1.0).astype(np.float32),
        "btc_o": closes2.astype(np.float32),
        "btc_v": np.ones(n, dtype=np.float32) * 2000.0,
    })


# ── acf_lag1 ─────────────────────────────────────────────────────────────────

class TestAcfLag1:
    def test_returns_pl_expr(self):
        asset = Asset()
        result = asset.acf_lag1(period=50)
        assert isinstance(result, pl.Expr)

    def test_evaluable_on_dataframe(self):
        df    = _make_ohlcv(200)
        asset = Asset()
        expr  = asset.acf_lag1(period=50)
        out   = df.select(expr.alias("acf")).to_series()
        assert len(out) == 200

    def test_values_in_minus_one_plus_one(self):
        df    = _make_ohlcv(200)
        asset = Asset()
        expr  = asset.acf_lag1(period=50)
        out   = df.select(expr.alias("acf")).to_series().drop_nulls()
        assert out.len() > 0
        assert float(out.min()) >= -1.0 - 1e-6
        assert float(out.max()) <= +1.0 + 1e-6

    def test_prefix_asset_uses_prefixed_column(self):
        """An Asset with prefix references the prefixed 'btc_c' column."""
        df    = _make_ohlcv_two_assets(150)
        asset = Asset("btc")
        expr  = asset.acf_lag1(period=50)
        out   = df.select(expr.alias("acf")).to_series()
        assert len(out) == 150


# ── has_mean_reversion_structure ─────────────────────────────────────────────

class TestHasMeanReversionStructure:
    def test_returns_condition(self):
        asset = Asset()
        result = asset.has_mean_reversion_structure(period=50)
        assert isinstance(result, Condition)

    def test_condition_has_no_feature_deps(self):
        """has_mean_reversion_structure uses only native Polars — no FeatureDep needed."""
        asset  = Asset()
        result = asset.has_mean_reversion_structure(period=50)
        assert result._feature_deps == []

    def test_evaluable_on_lazyframe(self):
        df    = _make_ohlcv(200)
        asset = Asset()
        cond  = asset.has_mean_reversion_structure(period=50)
        out   = df.lazy().select(cond._expr.alias("hmr")).collect().to_series()
        assert out.dtype == pl.Boolean
        assert len(out) == 200

    def test_output_dtype_is_boolean(self):
        df   = _make_ohlcv(200)
        asset = Asset()
        cond = asset.has_mean_reversion_structure(period=80, hurst_threshold=0.45)
        out  = df.lazy().select(cond._expr.alias("hmr")).collect().to_series()
        assert out.dtype == pl.Boolean


# ── is_stationary ─────────────────────────────────────────────────────────────

class TestIsStationary:
    def test_returns_condition(self):
        asset  = Asset()
        result = asset.is_stationary(period=100, step=30)
        assert isinstance(result, Condition)

    def test_has_exactly_one_feature_dep(self):
        asset  = Asset()
        result = asset.is_stationary(period=100, step=30)
        assert len(result._feature_deps) == 1

    def test_feature_dep_key_matches_column_name(self):
        asset  = Asset()
        result = asset.is_stationary(period=100, step=30)
        dep    = result._feature_deps[0]
        # key must be the column that the Condition expression references
        assert "adf_stat" in dep.key

    def test_feature_dep_applied_to_lazyframe(self):
        """Apply FeatureDep.fn to a LazyFrame and verify the output column exists."""
        df     = _make_ohlcv(300)
        asset  = Asset()
        result = asset.is_stationary(period=100, step=30)
        dep    = result._feature_deps[0]
        # Apply the dep function to get the enriched LazyFrame
        lf_out = dep.fn(df.lazy())
        collected = lf_out.collect()
        assert dep.key in collected.columns

    def test_output_column_is_boolean(self):
        df    = _make_ohlcv(300)
        asset = Asset()
        cond  = asset.is_stationary(period=100, step=30)
        dep   = cond._feature_deps[0]
        lf    = dep.fn(df.lazy())
        out   = lf.collect()[dep.key]
        assert out.dtype == pl.Boolean

    def test_condition_expr_evaluable_after_feature_dep(self):
        """Full round-trip: apply dep, then evaluate the Condition expression."""
        df    = _make_ohlcv(300)
        asset = Asset()
        cond  = asset.is_stationary(period=100, step=30)
        dep   = cond._feature_deps[0]
        lf    = dep.fn(df.lazy())
        out   = lf.select(cond._expr.alias("is_stat")).collect().to_series()
        assert out.dtype == pl.Boolean
        assert len(out) == 300

    def test_rechunk_does_not_raise(self):
        """Verify that rechunk() inside compute() does not cause errors."""
        df    = _make_ohlcv(300)
        asset = Asset()
        cond  = asset.is_stationary(period=80, step=20)
        dep   = cond._feature_deps[0]
        # Concatenate with itself to force multi-chunk series
        lf_concat = pl.concat([df.lazy(), df.lazy()])
        lf_out    = dep.fn(lf_concat)
        collected = lf_out.collect()
        assert dep.key in collected.columns
        assert collected[dep.key].dtype == pl.Boolean


# ── is_cointegrated_with ─────────────────────────────────────────────────────

class TestIsCoIntegratedWith:
    def test_returns_condition(self):
        eth   = Asset()
        btc   = Asset("btc")
        result = eth.is_cointegrated_with(btc)
        assert isinstance(result, Condition)

    def test_has_exactly_one_feature_dep(self):
        eth    = Asset()
        btc    = Asset("btc")
        result = eth.is_cointegrated_with(btc)
        assert len(result._feature_deps) == 1

    def test_feature_dep_applied_to_lazyframe(self):
        df    = _make_ohlcv_two_assets(300)
        eth   = Asset()
        btc   = Asset("btc")
        cond  = eth.is_cointegrated_with(btc)
        dep   = cond._feature_deps[0]
        lf_out = dep.fn(df.lazy())
        collected = lf_out.collect()
        assert dep.key in collected.columns

    def test_output_column_is_boolean(self):
        df    = _make_ohlcv_two_assets(300)
        eth   = Asset()
        btc   = Asset("btc")
        cond  = eth.is_cointegrated_with(btc)
        dep   = cond._feature_deps[0]
        out   = dep.fn(df.lazy()).collect()[dep.key]
        assert out.dtype == pl.Boolean

    def test_condition_expr_evaluable_after_feature_dep(self):
        """Full round-trip: apply dep, then evaluate the Condition expression."""
        df    = _make_ohlcv_two_assets(300)
        eth   = Asset()
        btc   = Asset("btc")
        cond  = eth.is_cointegrated_with(btc)
        dep   = cond._feature_deps[0]
        lf    = dep.fn(df.lazy())
        out   = lf.select(cond._expr.alias("is_coint")).collect().to_series()
        assert out.dtype == pl.Boolean
        assert len(out) == 300

    def test_cointegrated_series_detected(self):
        """Two co-moving series should be detected as cointegrated."""
        n      = 500
        rng    = np.random.default_rng(42)
        common = np.cumsum(rng.normal(0.0, 1.0, n)) + 100.0
        # Primary: tight spread around common
        c1     = (common + rng.normal(0.0, 0.05, n)).astype(np.float32)
        # Context: proportional to common with small noise
        c2     = (common * 1.5 + rng.normal(0.0, 0.05, n)).astype(np.float32)
        df = pl.DataFrame({
            "o": c1, "h": c1 + 0.1, "l": c1 - 0.1, "c": c1,
            "v": np.ones(n, dtype=np.float32),
            "btc_c": c2, "btc_h": c2 + 0.2, "btc_l": c2 - 0.2,
            "btc_o": c2, "btc_v": np.ones(n, dtype=np.float32),
        })
        eth  = Asset()
        btc  = Asset("btc")
        cond = eth.is_cointegrated_with(btc)
        dep  = cond._feature_deps[0]
        lf   = dep.fn(df.lazy())
        out  = lf.collect()[dep.key]
        # At least one True value expected for a strongly co-moving pair
        assert out.any()

    def test_rechunk_does_not_raise(self):
        """Verify that rechunk() inside compute() handles multi-chunk struct series."""
        df    = _make_ohlcv_two_assets(300)
        eth   = Asset()
        btc   = Asset("btc")
        cond  = eth.is_cointegrated_with(btc)
        dep   = cond._feature_deps[0]
        lf_concat = pl.concat([df.lazy(), df.lazy()])
        lf_out    = dep.fn(lf_concat)
        collected  = lf_out.collect()
        assert dep.key in collected.columns
        assert collected[dep.key].dtype == pl.Boolean
