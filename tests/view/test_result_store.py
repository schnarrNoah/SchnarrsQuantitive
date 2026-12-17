"""
Round-trip tests für die Artefakt-Schicht (src/view/result_store.py).

save_run() persistiert eine Liste von StratView-Dicts + Portfolio-Validation
+ Orchestrator-State nach results/<run_id>/; load_run() lädt sie zurück.
final_df/raw_t/trade_contexts/fingerprint werden NICHT persistiert (siehe
Brief) — der Loader füllt sie mit neutralen Platzhaltern, alle Konsumenten
sind bereits None-geguarded.
"""
from __future__ import annotations

import json
import pickle
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest


def _sample_df(*, n_days: int = 5, bars_per_day: int = 4) -> pl.DataFrame:
    ts, pnl = [], []
    balance = 10_000.0
    for d in range(n_days):
        for b in range(bars_per_day):
            ts.append(datetime(2026, 1, 5) + timedelta(days=d, hours=b))
            balance += 10.0 * (1 if (d + b) % 3 else -1)
            pnl.append(balance)
    return pl.DataFrame({
        "t":     pl.Series(ts, dtype=pl.Datetime("us")),
        "pnl_x": pl.Series(pnl, dtype=pl.Float64),
    })


def _sample_tlog() -> pl.DataFrame:
    return pl.DataFrame({
        "entry_idx":   [0, 4, 8],
        "direction":   [1, -1, 1],
        "pnl":         [12.5, -8.0, 20.0],
        "exit_reason": [0, 1, 0],
    })


def _make_strat_view(*, name: str = "Strat A", role: str = "superstrat",
                      with_tlog: bool = True, hypothesis_id: str = ""):
    from src.view.data_prep import make_strat_dict
    return make_strat_dict(
        name=name,
        df=_sample_df(),
        pnl_col="pnl_x",
        tlog=_sample_tlog() if with_tlog else None,
        mc_result={"x": {"block_bootstrap": {"p_value": 0.03}, "permutation": {"p_value": 0.02}}},
        wfo={"splits": [1, 2, 3]},
        regime={"labels": ["trend", "range"]},
        role=role,
        hypothesis_id=hypothesis_id,
    )


@pytest.fixture
def results_root(tmp_path):
    return tmp_path / "results"


def test_save_run_creates_expected_schema(results_root):
    from src.view.result_store import save_run

    strat = _make_strat_view()
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={"metrics": np.array([1.0, 2.0, 3.0])},
        orchestrator_state={"seed": np.int64(42)},
        results_root=results_root,
    )

    assert run_dir.parent == results_root
    assert (run_dir / "manifest.json").exists()
    strat_dirs = list((run_dir / "strategies").iterdir())
    assert len(strat_dirs) == 1
    strat_dir = strat_dirs[0]
    assert (strat_dir / "meta.json").exists()
    assert (strat_dir / "equity.parquet").exists()
    assert (strat_dir / "trades.parquet").exists()
    assert (strat_dir / "validation.pkl").exists()


def test_save_run_skips_trades_parquet_when_tlog_none(results_root):
    from src.view.result_store import save_run

    strat = _make_strat_view(with_tlog=False)
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    strat_dir = next((run_dir / "strategies").iterdir())
    assert not (strat_dir / "trades.parquet").exists()


def test_manifest_json_is_numpy_sanitized(results_root):
    from src.view.result_store import save_run

    strat = _make_strat_view()
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={"arr": np.array([1, 2, 3]), "scalar": np.float64(1.5)},
        orchestrator_state={"count": np.int32(7)},
        results_root=results_root,
    )
    raw = (run_dir / "manifest.json").read_text()
    manifest = json.loads(raw)  # must not raise
    assert manifest["portfolio_validation"]["arr"] == [1, 2, 3]
    assert manifest["portfolio_validation"]["scalar"] == 1.5
    assert manifest["orchestrator_state"]["count"] == 7
    assert manifest["schema_version"] == 1
    assert "Strat A" in [s["name"] for s in manifest["strategies"]]


def test_round_trip_preserves_core_fields(results_root):
    from src.view.result_store import save_run, load_run

    strat = _make_strat_view()
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    loaded = load_run(run_directory=run_dir)
    assert len(loaded) == 1
    out = loaded[0]

    assert out["name"] == strat["name"]
    assert out["role"] == strat["role"]
    assert out["pnl_key"] == strat["pnl_key"]
    assert out["sharpe"] == pytest.approx(strat["sharpe"])
    assert out["win_rate"] == pytest.approx(strat["win_rate"])
    assert out["pf"] == pytest.approx(strat["pf"])
    assert out["max_dd"] == pytest.approx(strat["max_dd"])
    assert out["net_pnl"] == pytest.approx(strat["net_pnl"])
    assert out["n_trades"] == strat["n_trades"]
    assert out["kpis"].keys() == strat["kpis"].keys()
    assert out["tm"].keys() == strat["tm"].keys()

    np.testing.assert_allclose(out["eq_ds"], strat["eq_ds"])
    np.testing.assert_array_equal(out["t_ds"], strat["t_ds"])
    assert out["eq_df"].columns == ["t", "eq"]
    assert out["eq_df"].shape == strat["eq_df"].shape

    assert out["tlog"] is not None
    assert out["tlog"].shape == strat["tlog"].shape

    assert out["wfo"] == strat["wfo"]
    assert out["mc"] == strat["mc"]
    assert out["regime"] == strat["regime"]


def test_round_trip_preserves_hypothesis_id(results_root):
    """hypothesis_id (Identity-Bridge Hypothese↔Strategie) muss durch
    save_run/load_run erhalten bleiben — Kanban-Card-ID landet in meta.json
    und wieder im geladenen StratView."""
    from src.view.result_store import save_run, load_run

    strat = _make_strat_view(hypothesis_id="card-abc123")
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    strat_dir = next((run_dir / "strategies").iterdir())
    meta = json.loads((strat_dir / "meta.json").read_text())
    assert meta["hypothesis_id"] == "card-abc123"

    loaded = load_run(run_directory=run_dir)
    assert loaded[0]["hypothesis_id"] == "card-abc123"


def test_round_trip_defaults_hypothesis_id_to_empty_string(results_root):
    """Alt-Runs/Strategien ohne Hypothese: meta.json ohne den Key darf beim
    Laden nicht crashen, sondern muss zu "" degradieren."""
    from src.view.result_store import save_run, load_run

    strat = _make_strat_view()  # hypothesis_id="" (Default)
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    strat_dir = next((run_dir / "strategies").iterdir())
    meta_path = strat_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["hypothesis_id"] == ""

    # Alt-Run simulieren: Key komplett entfernen, wie vor Einführung des Felds.
    del meta["hypothesis_id"]
    meta_path.write_text(json.dumps(meta))

    loaded = load_run(run_directory=run_dir)
    assert loaded[0]["hypothesis_id"] == ""


def test_round_trip_fills_non_persisted_fields_with_neutral_placeholders(results_root):
    from src.view.result_store import save_run, load_run

    strat = _make_strat_view()
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    out = load_run(run_directory=run_dir)[0]

    assert out["final_df"] is None
    assert isinstance(out["raw_t"], np.ndarray)
    assert out["raw_t"].dtype == np.int64
    assert out["raw_t"].shape == (0,)
    assert out["trade_contexts"] == []
    assert out["fingerprint"] is None


def test_round_trip_tolerates_missing_tlog(results_root):
    from src.view.result_store import save_run, load_run

    strat = _make_strat_view(with_tlog=False)
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    out = load_run(run_directory=run_dir)[0]
    assert out["tlog"] is None
    assert out["n_trades"] == 0


def test_round_trip_degrades_gracefully_on_corrupt_validation_pickle(results_root):
    from src.view.result_store import save_run, load_run

    strat = _make_strat_view()
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    strat_dir = next((run_dir / "strategies").iterdir())
    (strat_dir / "validation.pkl").write_bytes(b"not a valid pickle stream")

    out = load_run(run_directory=run_dir)[0]
    assert out["wfo"] is None
    assert out["mc"] == {}
    assert out["regime"] is None


def test_latest_run_directory_picks_lexicographically_max(results_root):
    from src.view.result_store import save_run, latest_run_directory

    strat = _make_strat_view()
    run_1 = save_run(
        strategy_views=[strat], portfolio_validation={}, orchestrator_state={},
        results_root=results_root,
    )
    # Force a distinct, later run_id so ordering is unambiguous even if
    # save_run() executes within the same microsecond/UTC-second bucket.
    import time
    time.sleep(0.01)
    run_2 = save_run(
        strategy_views=[strat], portfolio_validation={}, orchestrator_state={},
        results_root=results_root,
    )

    assert run_1 != run_2
    latest = latest_run_directory(results_root=results_root)
    assert latest == max(run_1, run_2)
    assert latest == run_2


def test_latest_run_directory_ignores_non_run_id_directories(results_root):
    """results/live/ (Live-Runner-Output, siehe src/live/results.py) liegt im
    selben results_root wie Backtest-Runs, ist aber kein run_id-Verzeichnis.
    "live" sortiert lexikographisch nach jedem Timestamp (Kleinbuchstabe >
    Ziffer in ASCII) und darf echte Runs nicht verdecken."""
    from src.view.result_store import save_run, latest_run_directory

    strat = _make_strat_view()
    run_1 = save_run(
        strategy_views=[strat], portfolio_validation={}, orchestrator_state={},
        results_root=results_root,
    )
    (results_root / "live").mkdir(parents=True)
    (results_root / "live" / "status.json").write_text("{}")

    assert max(run_1, results_root / "live", key=lambda p: p.name) == results_root / "live"
    assert latest_run_directory(results_root=results_root) == run_1


def test_latest_run_directory_returns_none_when_empty(tmp_path):
    from src.view.result_store import latest_run_directory
    assert latest_run_directory(results_root=tmp_path / "no_such_dir") is None


def test_load_manifest_round_trip(results_root):
    from src.view.result_store import save_run, load_manifest

    strat = _make_strat_view()
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation={"x": np.array([1, 2])},
        orchestrator_state={"y": 1},
        results_root=results_root,
    )
    manifest = load_manifest(run_directory=run_dir)
    assert manifest["schema_version"] == 1
    assert manifest["portfolio_validation"]["x"] == [1, 2]
    assert manifest["orchestrator_state"]["y"] == 1
    assert "Strat A" in [s["name"] for s in manifest["strategies"]]


def test_multiple_strategies_get_distinct_slugs(results_root):
    from src.view.result_store import save_run

    strat_a = _make_strat_view(name="Strat A [BTC]", role="leg")
    strat_b = _make_strat_view(name="Strat A [Portfolio]", role="superstrat")
    run_dir = save_run(
        strategy_views=[strat_a, strat_b],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    strat_dirs = sorted(p.name for p in (run_dir / "strategies").iterdir())
    assert len(strat_dirs) == 2
    assert len(set(strat_dirs)) == 2


def test_load_run_preserves_strategy_order(results_root):
    from src.view.result_store import save_run, load_run

    strat_a = _make_strat_view(name="Alpha", role="leg")
    strat_b = _make_strat_view(name="Beta", role="superstrat")
    run_dir = save_run(
        strategy_views=[strat_a, strat_b],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    loaded = load_run(run_directory=run_dir)
    assert [s["name"] for s in loaded] == ["Alpha", "Beta"]


def test_manifest_records_config_snapshot(results_root):
    from src.view.result_store import save_run, load_manifest

    run_dir = save_run(
        strategy_views=[_make_strat_view()],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
        config_snapshot={"balance": 100_000, "risk": np.float64(0.02)},
    )
    manifest = load_manifest(run_directory=run_dir)
    assert manifest["config"] == {"balance": 100_000, "risk": 0.02}


def test_manifest_config_defaults_to_empty_dict(results_root):
    from src.view.result_store import save_run, load_manifest

    run_dir = save_run(
        strategy_views=[_make_strat_view()],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    manifest = load_manifest(run_directory=run_dir)
    assert manifest["config"] == {}


def _real_shaped_portfolio_validation() -> dict:
    """
    Mirrors the VERBATIM keys/value-types returned by
    PortfolioValidator.run() (src/validation/portfolio_validator.py:226-243):
    tuple dict-keys in correlation_matrix, a pl.DataFrame under
    daily_pnl_df, plain numpy scalars/arrays, and a nested mc_result dict
    (from MonteCarloValidator._finalise_sim) that is itself full of numpy
    arrays. None of this is JSON-serializable by default — save_run() must
    sanitize it, not crash.
    """
    daily_pnl_df = pl.DataFrame({
        "t":   pl.Series([datetime(2026, 1, 1), datetime(2026, 1, 2)], dtype=pl.Datetime("us")),
        "pnl": pl.Series([10.0, -5.0], dtype=pl.Float64),
    })
    mc_result = {
        "real_equity": np.array([100.0, 105.0, 95.0]),
        "p05":         np.array([90.0, 92.0, 88.0]),
        "p95":         np.array([110.0, 112.0, 108.0]),
        "ruin_probability":  0.02,
        "percentile_rank":   float("nan"),  # NaN is not valid JSON
    }
    return {
        "n_strategies":            2,
        "strategies_included":     ["Strat A", "Strat B"],
        "strategies_oos_sourced":  ["Strat A"],
        "strategies_full_sourced": ["Strat B"],
        "daily_pnl_df":            daily_pnl_df,
        "portfolio_sharpe":        np.float64(1.42),
        "portfolio_sortino":       np.float64(1.9),
        "portfolio_max_dd":        np.float64(12.3),
        "portfolio_calmar":        float("nan"),
        "portfolio_roi":           0.18,
        "mc_result":               mc_result,
        "correlation_matrix":      {("Strat A", "Strat B"): 0.35},
        "diversification_ratio":   np.float64(1.15),
        "individual_sharpes":      {"Strat A": 1.1, "Strat B": 1.3},
        "individual_vols":         {"Strat A": 0.2, "Strat B": 0.25},
        "weights":                 {"Strat A": 0.5, "Strat B": 0.5},
    }


def test_save_run_survives_real_portfolio_validator_shape(results_root):
    """
    C1 regression: PortfolioValidator.run()'s actual output (tuple-keyed
    correlation_matrix, a pl.DataFrame under daily_pnl_df, NaN scalars)
    must not crash save_run()/json.dumps — the manifest must be written
    and loadable, and no raw numpy/DataFrame/tuple-key leaks through.
    """
    from src.view.result_store import save_run, load_run, load_manifest

    strat = _make_strat_view()
    run_dir = save_run(
        strategy_views=[strat],
        portfolio_validation=_real_shaped_portfolio_validation(),
        orchestrator_state={"seed": np.int64(7)},
        results_root=results_root,
    )

    assert (run_dir / "manifest.json").exists()

    manifest = load_manifest(run_directory=run_dir)  # must not raise
    pv = manifest["portfolio_validation"]

    # daily_pnl_df (a pl.DataFrame) must be dropped, not serialized.
    assert "daily_pnl_df" not in pv

    # tuple dict-keys must become JSON-safe strings.
    assert all(isinstance(k, str) for k in pv["correlation_matrix"])
    assert pv["correlation_matrix"] == {"Strat A|Strat B": 0.35}

    # numpy scalars/arrays sanitized to plain python.
    assert pv["portfolio_sharpe"] == pytest.approx(1.42)
    assert isinstance(pv["mc_result"]["real_equity"], list)

    # NaN -> None (NaN is not valid JSON).
    assert pv["portfolio_calmar"] is None
    assert pv["mc_result"]["percentile_rank"] is None

    # load_run() must still work end to end (wallet path).
    loaded = load_run(run_directory=run_dir)
    assert len(loaded) == 1


def test_round_trip_preserves_duplicate_strategy_names(results_root):
    from src.view.result_store import save_run, load_run

    strat_a = _make_strat_view(name="Dup", role="leg")
    strat_b = _make_strat_view(name="Dup", role="superstrat", with_tlog=False)
    run_dir = save_run(
        strategy_views=[strat_a, strat_b],
        portfolio_validation={},
        orchestrator_state={},
        results_root=results_root,
    )
    loaded = load_run(run_directory=run_dir)
    assert [s["name"] for s in loaded] == ["Dup", "Dup"]
    assert [s["role"] for s in loaded] == ["leg", "superstrat"]
    assert loaded[0]["tlog"] is not None
    assert loaded[1]["tlog"] is None
