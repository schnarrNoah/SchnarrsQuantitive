"""
Tests für die Hoss-Erweiterungen von AssetHTF (asset_structure.py):
    vwap_dev_upper/lower, above_vwap_dev/below_vwap_dev, obv_rsi_above/below.

Kausalitätsgarantie wie in test_mtf_and_fvg.py: der aktuell formende HTF-Bar
darf nicht sichtbar sein — nur der letzte ABGESCHLOSSENE.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from src.signals.asset import Asset
from src.signals.builder import Condition


def _make_1h_buckets(hourly: list[tuple[float, float]]) -> pl.LazyFrame:
    """hourly: Liste von (close, volume) — eine pro Stunde, konstant über 60 1m-Bars."""
    rows = []
    t0 = datetime(2024, 1, 1)
    for h, (c, v) in enumerate(hourly):
        for m in range(60):
            rows.append({
                "t": t0 + timedelta(hours=h, minutes=m),
                "o": c, "h": c, "l": c, "c": c, "v": v,
            })
    return pl.DataFrame(rows).lazy()


def _apply(lf: pl.LazyFrame, cond: Condition) -> pl.LazyFrame:
    """Wendet die FeatureDeps einer Condition an — mirrort Signal.build()-Schritt 0."""
    for dep in cond._feature_deps:
        lf = dep.fn(lf)
    return lf


def _hourly_slice(df: pl.DataFrame, col: str) -> list:
    return df.filter(pl.col("t").dt.minute() == 0).sort("t")[col].to_list()


class TestVwapDevBandCausality:
    def test_forming_bucket_is_invisible(self):
        # Nur 1 Stunde Daten -> beim ersten Bar darf keine HTF-Info existieren.
        lf = _make_1h_buckets([(100.0, 100.0)])
        asset = Asset()
        htf = asset.tf("1h")
        cond = htf.below_vwap_dev(mult=1.0, length=2, dev_type="stdev")
        lf = _apply(lf, cond)
        result = lf.with_columns(cond.expr.alias("green")).collect()
        assert not any(result["green"].to_list())

    def test_bands_reflect_only_completed_buckets(self):
        # h0=100/v100, h1=200/v100, h2=100/v100 (length=2)
        # Bei t=01:00 (h1 formt sich): nur h0 abgeschlossen -> mean/std noch null (Fenster=2)
        # Bei t=02:00 (h2 formt sich): h0+h1 abgeschlossen -> mean=150, std=50
        lf = _make_1h_buckets([(100.0, 100.0), (200.0, 100.0), (100.0, 100.0)])
        asset = Asset()
        htf = asset.tf("1h")
        cond = htf.below_vwap_dev(mult=1.0, length=2, dev_type="stdev")
        lf2 = _apply(lf, cond)
        close_col = "htf_1h_vwdev_close_2"
        mean_col  = "htf_1h_vwdev_mean_2"
        result = lf2.collect()
        hourly_close = _hourly_slice(result, close_col)
        hourly_mean  = _hourly_slice(result, mean_col)
        assert hourly_close[0] is None            # h0 formt sich, nichts abgeschlossen
        assert hourly_close[1] == 100.0            # h1 formt sich, sieht h0-Close
        assert hourly_mean[1] is None              # Fenster=2 braucht 2 abgeschlossene Buckets
        assert hourly_close[2] == 200.0            # h2 formt sich, sieht h1-Close
        assert abs(hourly_mean[2] - 150.0) < 0.01  # mean(h0,h1) gewichtet gleich -> 150

    def test_green_zone_true_when_price_far_below_band(self):
        # Starker Preisverfall in Bucket 4 (outlier) -> sichtbar erst in Bucket 5
        # (letzter abgeschlossener Bucket = Bucket 4, Fenster=3 umfasst Buckets 2-4).
        lf = _make_1h_buckets([
            (100.0, 100.0), (100.0, 100.0), (100.0, 100.0),
            (100.0, 100.0), (1.0, 100.0), (100.0, 100.0),
        ])
        asset = Asset()
        htf = asset.tf("1h")
        cond = htf.below_vwap_dev(mult=1.0, length=3, dev_type="stdev")
        lf2 = _apply(lf, cond)
        result = lf2.with_columns(cond.expr.alias("green")).collect()
        assert any(result["green"].to_list())

    def test_red_zone_true_when_price_far_above_band(self):
        lf = _make_1h_buckets([
            (100.0, 100.0), (100.0, 100.0), (100.0, 100.0),
            (100.0, 100.0), (500.0, 100.0), (100.0, 100.0),
        ])
        asset = Asset()
        htf = asset.tf("1h")
        cond = htf.above_vwap_dev(mult=1.0, length=3, dev_type="stdev")
        lf2 = _apply(lf, cond)
        result = lf2.with_columns(cond.expr.alias("red")).collect()
        assert any(result["red"].to_list())

    def test_mad_variant_is_selectable_and_self_contained(self):
        # dev_type="mad" muss ebenfalls ohne fehlende Spalten durchlaufen.
        lf = _make_1h_buckets([(100.0, 100.0), (110.0, 100.0), (90.0, 100.0), (100.0, 100.0)])
        asset = Asset()
        htf = asset.tf("1h")
        cond = htf.above_vwap_dev(mult=1.0, length=3, dev_type="mad")
        lf2 = _apply(lf, cond)
        result = lf2.collect()  # darf nicht mit ColumnNotFoundError crashen
        assert "htf_1h_vwdev_mad_3" in result.columns

    def test_self_contained_without_other_htf_close_call(self):
        """
        Regressions-Test: above_vwap_dev/below_vwap_dev dürfen NICHT von einer
        fremden _mtf_dep()/self._c()-Registrierung abhängen. Wird hier isoliert
        (keine .close/.is_bullish()-Aufrufe daneben) geprüft.
        """
        lf = _make_1h_buckets([(100.0, 100.0), (200.0, 100.0), (100.0, 100.0)])
        asset = Asset()
        htf = asset.tf("1h")
        cond = htf.below_vwap_dev(mult=1.0, length=2, dev_type="stdev")
        lf2 = _apply(lf, cond)
        # Darf nicht crashen und "htf_1h_close" (aus _mtf_dep) wird NICHT benötigt.
        result = lf2.with_columns(cond.expr.alias("green")).collect()
        assert "htf_1h_close" not in result.columns
        assert "green" in result.columns


class TestObvRsiCausality:
    def test_forming_bucket_is_invisible(self):
        lf = _make_1h_buckets([(100.0, 100.0)])
        asset = Asset()
        htf = asset.tf("1h")
        cond = htf.obv_rsi_above(50, period=3)
        lf2 = _apply(lf, cond)
        result = lf2.with_columns(cond.expr.alias("hot")).collect()
        # RSI defaultet via fill_null(50.0) -> above(50) ist False (nicht > 50)
        assert not any(result["hot"].to_list())

    def test_rising_prices_drive_obv_rsi_high(self):
        lf = _make_1h_buckets([(100.0, 100.0), (110.0, 100.0), (120.0, 100.0),
                                (130.0, 100.0), (140.0, 100.0), (150.0, 100.0)])
        asset = Asset()
        htf = asset.tf("1h")
        cond = htf.obv_rsi_above(60, period=3)
        lf2 = _apply(lf, cond)
        result = lf2.with_columns(cond.expr.alias("hot")).collect()
        hourly = _hourly_slice(result, "hot")
        assert hourly[-1] is True

    def test_falling_prices_drive_obv_rsi_low(self):
        lf = _make_1h_buckets([(150.0, 100.0), (140.0, 100.0), (130.0, 100.0),
                                (120.0, 100.0), (110.0, 100.0), (100.0, 100.0)])
        asset = Asset()
        htf = asset.tf("1h")
        cond = htf.obv_rsi_below(40, period=3)
        lf2 = _apply(lf, cond)
        result = lf2.with_columns(cond.expr.alias("cold")).collect()
        hourly = _hourly_slice(result, "cold")
        assert hourly[-1] is True


class TestVwapDevLevelExpr:
    def test_vwap_dev_upper_greater_than_lower(self):
        lf = _make_1h_buckets([(100.0, 100.0), (110.0, 100.0), (90.0, 100.0), (100.0, 100.0)])
        asset = Asset()
        htf = asset.tf("1h")
        upper = htf.vwap_dev_upper(mult=2.0, length=3, dev_type="stdev")
        lower = htf.vwap_dev_lower(mult=2.0, length=3, dev_type="stdev")
        lf2 = lf
        for dep in upper._deps + lower._deps:
            lf2 = dep.fn(lf2)
        result = lf2.with_columns([upper.expr.alias("u"), lower.expr.alias("l")]).collect()
        rows = result.filter(pl.col("u").is_not_null())
        assert (rows["u"] > rows["l"]).all()
