"""
Tests for MultiAssetStrategy and MultiAssetResult (multi_asset.py).
Uses a minimal concrete subclass — no real OHLCV data or Pipeline needed.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from src.core.engine.multi_asset import MultiAssetResult, MultiAssetStrategy


# ── Minimal concrete subclass ─────────────────────────────────────────────────

class _TwoLegStrat(MultiAssetStrategy):
    TRADEABLE_ASSETS = ["AAA", "BBB"]

    def configure_risk(self):
        pass

    def sessions(self):
        return []

    def prepare_features(self, lf):
        return lf

    def logic(self, lf):
        return lf.with_columns([
            pl.lit(True).alias("long_sig"),
            pl.lit(False).alias("short_sig"),
            pl.col("c").alias("entry_long"),
            pl.col("c").alias("entry_short"),
            (pl.col("c") * 0.99).alias("sl_long"),
            (pl.col("c") * 1.01).alias("sl_short"),
            (pl.col("c") * 1.02).alias("tp_long"),
            (pl.col("c") * 0.98).alias("tp_short"),
        ])

    def entry_rules(self, lf):
        pass  # not used directly — logic() sets cols manually


def _make_strat(balance: float = 10_000.0) -> _TwoLegStrat:
    return _TwoLegStrat(
        name="TwoLeg",
        initial_balance=balance,
        risk_percent=1.0,
        max_trade_candles=99_999,
    )


def _make_ohlcv(n: int = 50, seed: int = 0) -> pl.DataFrame:
    """Minimal OHLCV DataFrame with standard column names."""
    rng = np.random.default_rng(seed)
    c   = 100.0 + np.cumsum(rng.normal(0, 1, n))
    return pl.DataFrame({
        "t": list(range(n)),
        "o": (c * 0.999).tolist(),
        "h": (c * 1.001).tolist(),
        "l": (c * 0.998).tolist(),
        "c": c.tolist(),
        "v": [1000.0] * n,
    })


def _make_two_leg_df(n: int = 50) -> pl.DataFrame:
    """Primary leg (standard cols) + BBB leg (prefixed cols) joined."""
    aaa = _make_ohlcv(n, seed=1)
    bbb = _make_ohlcv(n, seed=2)
    bbb_renamed = bbb.rename({c: f"bbb_{c}" for c in bbb.columns if c != "t"})
    return aaa.join(bbb_renamed, on="t")


# ── MultiAssetResult dataclass ────────────────────────────────────────────────

class TestMultiAssetResult:
    def test_default_fields(self):
        r = MultiAssetResult(leg_results={})
        assert r.portfolio_metrics == {}
        assert r.combined_trade_log.height == 0

    def test_leg_results_stored(self):
        from src.simulation.interfaces import BacktestResult
        br = BacktestResult(
            equity_df=pl.DataFrame({"pnl": [1.0, 2.0]}),
            trade_log=pl.DataFrame(),
            pnl_col="pnl",
        )
        r = MultiAssetResult(leg_results={"BTC": br})
        assert "BTC" in r.leg_results


# ── _build_leg_df ─────────────────────────────────────────────────────────────

class TestBuildLegDf:
    def test_empty_prefix_returns_same_df(self):
        df  = _make_two_leg_df()
        out = MultiAssetStrategy._build_leg_df(df, "")
        assert out is df

    def test_prefix_renames_cols(self):
        df  = _make_two_leg_df()
        out = MultiAssetStrategy._build_leg_df(df, "bbb")
        assert "o" in out.columns
        assert "h" in out.columns
        assert "bbb_o" not in out.columns

    def test_primary_cols_replaced(self):
        df = _make_two_leg_df()
        # Primary 'o' comes from seed=1; bbb 'o' (→renamed) from seed=2
        aaa_o_val = df["o"][0]
        bbb_o_val = df["bbb_o"][0]
        out = MultiAssetStrategy._build_leg_df(df, "bbb")
        # After renaming, 'o' should be bbb's value, not aaa's
        assert abs(out["o"][0] - bbb_o_val) < 1e-9
        assert abs(out["o"][0] - aaa_o_val) > 1e-6  # they differ

    def test_t_column_preserved(self):
        df  = _make_two_leg_df()
        out = MultiAssetStrategy._build_leg_df(df, "bbb")
        assert "t" in out.columns
        assert out["t"].to_list() == df["t"].to_list()

    def test_unknown_prefix_no_rename(self):
        df  = _make_ohlcv()
        out = MultiAssetStrategy._build_leg_df(df, "xyz")
        # no xyz_ columns → no rename, no drops
        assert set(out.columns) == set(df.columns)


# ── _combine_trade_logs ───────────────────────────────────────────────────────

class TestCombineTraceLogs:
    def _make_result(self, pnl: list[float]) -> "BacktestResult":
        from src.simulation.interfaces import BacktestResult
        tlog = pl.DataFrame({"entry_price": pnl, "pnl": pnl})
        return BacktestResult(
            equity_df=pl.DataFrame({"pnl_col": np.cumsum(pnl).tolist()}),
            trade_log=tlog,
            pnl_col="pnl_col",
        )

    def test_empty_legs_returns_empty(self):
        from src.simulation.interfaces import BacktestResult
        res = {"A": BacktestResult(
            equity_df=pl.DataFrame(),
            trade_log=pl.DataFrame(),
            pnl_col="x",
        )}
        out = MultiAssetStrategy._combine_trade_logs(res)
        assert out.height == 0

    def test_asset_column_added(self):
        combined = MultiAssetStrategy._combine_trade_logs({
            "AAA": self._make_result([10.0, 20.0]),
            "BBB": self._make_result([5.0]),
        })
        assert "asset" in combined.columns
        assert set(combined["asset"].to_list()) == {"AAA", "BBB"}

    def test_row_count(self):
        combined = MultiAssetStrategy._combine_trade_logs({
            "AAA": self._make_result([1.0, 2.0, 3.0]),
            "BBB": self._make_result([4.0, 5.0]),
        })
        assert combined.height == 5


# ── TRADEABLE_ASSETS class attr ───────────────────────────────────────────────

class TestTradeableAssets:
    def test_default_empty(self):
        class _S(MultiAssetStrategy):
            def configure_risk(self): pass
            def sessions(self): return []
            def prepare_features(self, lf): return lf
            def logic(self, lf): return lf
            def entry_rules(self, lf): pass
        assert _S.TRADEABLE_ASSETS == []

    def test_subclass_override(self):
        assert _TwoLegStrat.TRADEABLE_ASSETS == ["AAA", "BBB"]

    def test_instance_inherits_class_attr(self):
        s = _make_strat()
        assert s.TRADEABLE_ASSETS == ["AAA", "BBB"]


# ── Capital splitting ─────────────────────────────────────────────────────────

class TestCapitalSplit:
    def test_per_leg_balance_is_half(self):
        """After run_multi_asset, strategy's initial_balance must be restored."""
        strat = _make_strat(balance=20_000.0)
        df    = _make_two_leg_df(50)
        strat.run_multi_asset(df, {"start_date": None, "end_date": None})
        # Restored after run
        assert strat.initial_balance == pytest.approx(20_000.0)

    def test_pnl_col_restored(self):
        strat = _make_strat()
        orig  = strat.pnl_col
        df    = _make_two_leg_df(50)
        strat.run_multi_asset(df, {"start_date": None, "end_date": None})
        assert strat.pnl_col == orig
