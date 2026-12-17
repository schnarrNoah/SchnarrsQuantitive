"""
M7: CPCV-Persistenz — validation.pkl trägt einen vierten Key `cpcv`
(Kombinationsliste mit oos_sharpe + oos_tlog); Alt-Runs ohne den Key
laden mit cpcv=None, nie mit einer Exception.
"""
from __future__ import annotations

import pickle
from datetime import datetime, timedelta

import polars as pl

from src.view.data_prep import make_strat_dict


def _sample_df() -> pl.DataFrame:
    n = 40
    ts = [datetime(2026, 1, 5) + timedelta(hours=i) for i in range(n)]
    return pl.DataFrame({
        "t":     pl.Series(ts, dtype=pl.Datetime("us")),
        "pnl_x": pl.Series([10_000.0 + 12.0 * i for i in range(n)],
                           dtype=pl.Float64),
    })


def _cpcv_fixture() -> dict:
    oos_tlog = pl.DataFrame({"pnl": [5.0, -2.0], "direction": [1, -1]})
    return {"combos": [{"combo_idx": 0, "oos_sharpe": 1.2, "oos_tlog": oos_tlog}]}


def _view(*, cpcv=None) -> dict:
    return make_strat_dict(
        name="Strat A", df=_sample_df(), pnl_col="pnl_x",
        tlog=None, mc_result={}, wfo=None, regime=None, cpcv=cpcv,
    )


def _save(tmp_path, views):
    from src.view.result_store import save_run
    return save_run(strategy_views=views, portfolio_validation={},
                    orchestrator_state={}, results_root=tmp_path / "results")


def test_make_strat_dict_carries_cpcv():
    assert _view(cpcv=_cpcv_fixture())["cpcv"]["combos"][0]["oos_sharpe"] == 1.2
    assert _view()["cpcv"] is None


def test_cpcv_roundtrip_through_result_store(tmp_path):
    from src.view.result_store import load_run
    run_dir = _save(tmp_path, [_view(cpcv=_cpcv_fixture())])
    loaded = load_run(run_directory=run_dir)[0]
    assert loaded["cpcv"]["combos"][0]["oos_sharpe"] == 1.2
    assert loaded["cpcv"]["combos"][0]["oos_tlog"].height == 2


def test_old_run_without_cpcv_key_loads_none(tmp_path):
    from src.view.result_store import load_run
    run_dir = _save(tmp_path, [_view(cpcv=_cpcv_fixture())])
    # Alt-Run simulieren: validation.pkl ohne cpcv-Key überschreiben.
    pkl_path = next(run_dir.glob("strategies/*/validation.pkl"))
    with open(pkl_path, "wb") as fh:
        pickle.dump({"wfo": None, "mc": {}, "regime": None}, fh)
    loaded = load_run(run_directory=run_dir)[0]
    assert loaded["cpcv"] is None
