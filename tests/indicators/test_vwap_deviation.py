from __future__ import annotations

import polars as pl

from src.indicators.vwap_deviation import vwap_mad, vwap_mean, vwap_stdev


def test_vwap_mean_rolling_window_of_2():
    # window=2: bar0=null, bar1=(100*100+110*200)/300=106.667, bar2=(110*200+100*100)/300=106.667
    df = pl.DataFrame({"c": [100.0, 110.0, 100.0], "v": [100.0, 200.0, 100.0]})
    result = df.with_columns(vwap_mean(2).alias("m"))["m"].to_list()
    assert result[0] is None
    assert abs(result[1] - (32000 / 300)) < 0.01
    assert abs(result[2] - (32000 / 300)) < 0.01


def test_vwap_stdev_rolling_window_of_2():
    # bar2 window = bars[1,2]: mean=106.667, mean_sq=(110^2*200+100^2*100)/300=11400
    # std = sqrt(11400 - 106.667^2) ≈ 4.714
    df = pl.DataFrame({"c": [100.0, 110.0, 100.0], "v": [100.0, 200.0, 100.0]})
    result = df.with_columns(vwap_stdev(2).alias("s"))["s"].to_list()
    assert result[0] is None
    assert abs(result[2] - 4.714) < 0.01


def test_vwap_mad_rolling_window_of_2():
    # bar2 window = bars[1,2]: mean=106.667
    # mad = (|110-106.667|*200 + |100-106.667|*100) / 300 ≈ 4.444
    df = pl.DataFrame({"c": [100.0, 110.0, 100.0], "v": [100.0, 200.0, 100.0]})
    result = df.with_columns(vwap_mad(2).alias("m"))["m"].to_list()
    assert result[0] is None
    assert abs(result[2] - 4.444) < 0.01


def test_mad_less_sensitive_to_outlier_than_stdev():
    # A single large outlier bar should widen stdev more than mad.
    df = pl.DataFrame({
        "c": [100.0, 101.0, 99.0, 100.0, 150.0],
        "v": [100.0, 100.0, 100.0, 100.0, 100.0],
    })
    out = df.with_columns([
        vwap_stdev(5).alias("std"),
        vwap_mad(5).alias("mad"),
    ])
    assert out["mad"][-1] < out["std"][-1]


def test_stdev_non_negative():
    df = pl.DataFrame({
        "c": [100.0, 100.0, 100.0],
        "v": [100.0, 100.0, 100.0],
    })
    result = df.with_columns(vwap_stdev(3).alias("s"))["s"].to_list()
    assert result[-1] is not None
    assert result[-1] >= 0


def test_higher_volume_bar_pulls_mean():
    df = pl.DataFrame({"c": [100.0, 200.0], "v": [10.0, 1000.0]})
    result = df.with_columns(vwap_mean(2).alias("m"))["m"].to_list()
    assert result[1] > 190.0


def test_output_dtype_is_float32():
    df = pl.DataFrame({"c": [100.0, 110.0], "v": [100.0, 200.0]})
    out = df.with_columns([
        vwap_mean(2).alias("mean"),
        vwap_stdev(2).alias("std"),
        vwap_mad(2).alias("mad"),
    ])
    assert out["mean"].dtype == pl.Float32
    assert out["std"].dtype == pl.Float32
    assert out["mad"].dtype == pl.Float32
