"""Kerzen-Body/Wick- und CVD-Imbalance-Methoden (Scanner-v2-Migration)."""
from __future__ import annotations

import polars as pl

from src.signals.asset import Asset


def _df() -> pl.DataFrame:
    return pl.DataFrame({
        #        wide-bull   narrow      upper-wick
        "o":       [100.0,    100.0,      100.0],
        "h":       [111.0,    110.0,      110.0],
        "l":       [ 99.0,     98.0,       99.0],
        "c":       [110.0,    101.0,      100.5],
        "buy_vol": [200.0,    100.0,      100.0],
        "sell_vol":[100.0,    100.0,      300.0],
    })


def test_cvd_imbalance_ratio():
    cond = Asset().cvd_imbalance(ratio=1.5)
    out = _df().select(cond.expr.alias("x"))["x"].to_list()
    assert out == [True, False, False]


def test_has_wide_body():
    cond = Asset().has_wide_body(threshold=0.5)
    out = _df().select(cond.expr.alias("x"))["x"].to_list()
    assert out == [True, False, False]


def test_has_narrow_body():
    cond = Asset().has_narrow_body(threshold=0.3)
    out = _df().select(cond.expr.alias("x"))["x"].to_list()
    assert out == [False, True, True]


def test_has_upper_wick():
    cond = Asset().has_upper_wick()
    out = _df().select(cond.expr.alias("x"))["x"].to_list()
    # Kerze 3: oberer Docht 9.5 > unterer 1.0 → True; Kerze 1: 1.0 vs 1.0 → False
    assert out == [False, True, True]


def test_methods_return_condition():
    from src.signals.builder import Condition
    a = Asset()
    for cond in (a.cvd_imbalance(ratio=2.0), a.has_wide_body(),
                 a.has_narrow_body(), a.has_upper_wick()):
        assert isinstance(cond, Condition)
