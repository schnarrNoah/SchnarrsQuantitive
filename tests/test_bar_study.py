"""
Tests für src/research/bar_study.py
"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.research.bar_study import BarStudy, quick_study, HorizonStats, StudyResult, ICDecayResult


# ── Fixtures ─────────────────────────────────────────────────────────────────

def make_df(n: int = 500, seed: int = 42) -> pl.DataFrame:
    """Synthetischer OHLCV DataFrame mit deterministischen Preisen."""
    rng = np.random.default_rng(seed)
    t0  = datetime(2024, 1, 1)

    returns = rng.normal(0.0001, 0.001, n)
    prices  = 100.0 * np.cumprod(1 + returns)
    spread  = prices * 0.0005

    buy_vol  = rng.uniform(10, 100, n)
    sell_vol = rng.uniform(10, 100, n)

    return pl.DataFrame({
        "t":        [t0 + timedelta(minutes=i) for i in range(n)],
        "o":        prices * (1 - spread / 2),
        "h":        prices * (1 + spread),
        "l":        prices * (1 - spread),
        "c":        prices,
        "v":        buy_vol + sell_vol,
        "buy_vol":  buy_vol,
        "sell_vol": sell_vol,
        "session":  ["London" if i % 4 < 2 else "NY" for i in range(n)],
    })


def make_df_with_known_edge(n: int = 600, seed: int = 7) -> pl.DataFrame:
    """
    DataFrame mit einem künstlichen Edge:
    Wenn buy_vol > sell_vol * 2, steigt der Preis im nächsten Bar mit p=0.70.
    """
    rng     = np.random.default_rng(seed)
    t0      = datetime(2024, 1, 1)
    prices  = [100.0]
    buy_vol, sell_vol = [], []

    for i in range(n - 1):
        bv = float(rng.uniform(10, 100))
        sv = float(rng.uniform(10, 100))
        buy_vol.append(bv)
        sell_vol.append(sv)

        if bv > sv * 2:
            move = rng.choice([0.002, -0.001], p=[0.70, 0.30])
        else:
            move = rng.normal(0, 0.001)
        prices.append(prices[-1] * (1 + move))

    buy_vol.append(float(rng.uniform(10, 100)))
    sell_vol.append(float(rng.uniform(10, 100)))

    return pl.DataFrame({
        "t":        [t0 + timedelta(minutes=i) for i in range(n)],
        "c":        prices,
        "buy_vol":  buy_vol,
        "sell_vol": sell_vol,
    })


# ── BarStudy Initialisierung ──────────────────────────────────────────────────

class TestBarStudyInit:
    def test_valid_init(self):
        df = make_df(100)
        bs = BarStudy(df)
        assert bs._price_col == "c"

    def test_custom_price_col(self):
        df = make_df(100)
        bs = BarStudy(df, price_col="h")
        assert bs._price_col == "h"

    def test_missing_price_col_raises(self):
        df = make_df(100)
        with pytest.raises(ValueError, match="Spalte"):
            BarStudy(df, price_col="nonexistent")


# ── study() — Binäres Signal ─────────────────────────────────────────────────

class TestStudy:
    def test_returns_study_result(self):
        df  = make_df(300)
        bs  = BarStudy(df)
        res = bs.study(pl.col("buy_vol") > pl.col("sell_vol"), label="Test")
        assert isinstance(res, StudyResult)
        assert res.label == "Test"

    def test_n_total_matches_df(self):
        df  = make_df(300)
        res = BarStudy(df).study(pl.col("buy_vol") > pl.col("sell_vol"))
        assert res.n_total == 300

    def test_n_signals_in_range(self):
        df  = make_df(300)
        res = BarStudy(df).study(pl.col("buy_vol") > pl.col("sell_vol"))
        assert 0 <= res.n_signals <= 300

    def test_horizons_returned(self):
        df  = make_df(300)
        res = BarStudy(df).study(
            pl.col("buy_vol") > pl.col("sell_vol"),
            horizons=[1, 5, 10],
        )
        assert [h.n_bars for h in res.horizons] == [1, 5, 10]

    def test_horizon_stats_types(self):
        df  = make_df(300)
        res = BarStudy(df).study(pl.col("buy_vol") > pl.col("sell_vol"))
        for h in res.horizons:
            assert isinstance(h, HorizonStats)
            assert 0.0 <= h.win_rate <= 1.0
            assert h.std_ret >= 0.0
            assert 0.0 <= h.p_value <= 1.0

    def test_null_condition_treated_as_false(self):
        df  = make_df(200)
        # Ausdruck der immer None ergibt → n_signals = 0
        res = BarStudy(df).study(pl.lit(None).cast(pl.Boolean))
        assert res.n_signals == 0

    def test_always_true_condition(self):
        df  = make_df(200)
        res = BarStudy(df).study(pl.lit(True), horizons=[1])
        assert res.n_signals == 200

    def test_segment_by(self):
        df  = make_df(300)
        res = BarStudy(df).study(
            pl.col("buy_vol") > pl.col("sell_vol"),
            segment_by="session",
        )
        assert len(res.segments) > 0
        assert "London" in res.segments or "NY" in res.segments

    def test_segment_missing_col_ignored(self):
        df  = make_df(100)
        res = BarStudy(df).study(
            pl.col("buy_vol") > pl.col("sell_vol"),
            segment_by="nonexistent_col",
        )
        assert res.segments == {}

    def test_known_edge_detected(self):
        """Edge mit p=0.70 Win-Rate bei n=1 muss signifikant sein."""
        df  = make_df_with_known_edge(600)
        bs  = BarStudy(df)
        res = bs.study(
            pl.col("buy_vol") > pl.col("sell_vol") * 2,
            label="Known Edge",
            horizons=[1],
        )
        h1 = res.horizons[0]
        assert h1.mean_ret > 0, "Edge sollte positiven EV haben"
        assert h1.p_value < 0.05, f"p-Wert sollte < 0.05 sein, ist aber {h1.p_value:.4f}"
        assert h1.win_rate > 0.55

    def test_signal_rate_property(self):
        df  = make_df(200)
        res = BarStudy(df).study(pl.col("buy_vol") > pl.col("sell_vol"))
        assert abs(res.signal_rate - res.n_signals / res.n_total) < 1e-9

    def test_is_significant(self):
        df  = make_df_with_known_edge(600)
        bs  = BarStudy(df)
        res = bs.study(
            pl.col("buy_vol") > pl.col("sell_vol") * 2,
            horizons=[1, 5],
        )
        assert res.is_significant(horizon=1)


# ── ic_decay() — Kontinuierliches Signal ─────────────────────────────────────

class TestICDecay:
    def test_returns_ic_decay_result(self):
        df  = make_df(300)
        bs  = BarStudy(df)
        res = bs.ic_decay(pl.col("buy_vol") / (pl.col("buy_vol") + pl.col("sell_vol")))
        assert isinstance(res, ICDecayResult)

    def test_horizons_match(self):
        df  = make_df(300)
        res = BarStudy(df).ic_decay(
            pl.col("buy_vol") - pl.col("sell_vol"),
            horizons=[1, 5, 10],
        )
        assert res.horizons == [1, 5, 10]
        assert len(res.ic_values) == 3

    def test_ic_in_valid_range(self):
        df  = make_df(500)
        res = BarStudy(df).ic_decay(pl.col("buy_vol") / pl.col("sell_vol"))
        for ic in res.ic_values:
            assert -1.0 <= ic <= 1.0, f"IC {ic} außerhalb [-1, 1]"

    def test_p_value_in_valid_range(self):
        df  = make_df(500)
        res = BarStudy(df).ic_decay(pl.col("buy_vol") - pl.col("sell_vol"))
        for p in res.p_values:
            assert 0.0 <= p <= 1.0

    def test_default_horizons(self):
        df  = make_df(300)
        res = BarStudy(df).ic_decay(pl.col("buy_vol"))
        assert res.horizons == list(range(1, 21))

    def test_peak_horizon_property(self):
        df  = make_df(300)
        res = BarStudy(df).ic_decay(pl.col("buy_vol"))
        assert res.peak_horizon in res.horizons

    def test_known_edge_ic(self):
        """Orderflow-Imbalance-Ratio sollte positiven IC bei n=1 haben."""
        df  = make_df_with_known_edge(600)
        sig = (pl.col("buy_vol") - pl.col("sell_vol")) \
              / (pl.col("buy_vol") + pl.col("sell_vol"))
        res = BarStudy(df).ic_decay(sig, horizons=[1, 2, 3])
        assert res.ic_values[0] > 0, "IC bei n=1 sollte positiv sein"


# ── quick_study() Wrapper ─────────────────────────────────────────────────────

class TestQuickStudy:
    def test_returns_study_result(self):
        df  = make_df(200)
        res = quick_study(df, pl.col("buy_vol") > pl.col("sell_vol"),
                          print_result=False)
        assert isinstance(res, StudyResult)

    def test_label_passed_through(self):
        df  = make_df(200)
        res = quick_study(df, pl.col("buy_vol") > 50, label="My Edge",
                          print_result=False)
        assert res.label == "My Edge"


# ── print_report() / print_ic_decay() ────────────────────────────────────────

class TestPrintMethods:
    def test_print_report_runs(self, capsys):
        df  = make_df(300)
        res = BarStudy(df).study(pl.col("buy_vol") > pl.col("sell_vol"),
                                 label="Print Test")
        BarStudy.print_report(res)
        out = capsys.readouterr().out
        assert "BAR STUDY" in out
        assert "Print Test" in out

    def test_print_ic_decay_runs(self, capsys):
        df  = make_df(300)
        res = BarStudy(df).ic_decay(pl.col("buy_vol"), label="IC Test")
        BarStudy.print_ic_decay(res)
        out = capsys.readouterr().out
        assert "IC-DECAY" in out
        assert "IC Test" in out


# ── Plan B Extensions ────────────────────────────────────────────────────────

from src.signals.builder import Condition


def test_study_accepts_condition():
    df = make_df_with_known_edge()
    bs = BarStudy(df)
    cond = Condition(pl.col("buy_vol") > pl.col("sell_vol") * 2.0)
    result = bs.study(condition=cond, label="cvd", horizons=[1, 3])
    assert result.n_signals > 0
    assert len(result.horizons) == 2


def test_study_accepts_plain_expr():
    df = make_df_with_known_edge()
    bs = BarStudy(df)
    expr = pl.col("buy_vol") > pl.col("sell_vol") * 2.0
    result = bs.study(condition=expr, label="cvd", horizons=[1, 3])
    assert result.n_signals > 0


def test_study_rejects_other_types():
    df = make_df_with_known_edge()
    bs = BarStudy(df)
    with pytest.raises(TypeError):
        bs.study(condition="buy_vol > sell_vol", label="bad")




# ── Netto-EV & peak_net (Scanner v2) ─────────────────────────────────────────

def _drift_df(n: int = 400, step: float = 1.0) -> pl.DataFrame:
    """Monoton steigender Preis → Forward-Return bei jedem Horizont positiv."""
    return pl.DataFrame({
        "c":    [100.0 + step * i for i in range(n)],
        "flag": [True] * n,
    })


def test_study_computes_net_ev_both_directions():
    from src.research.bar_study import BarStudy
    bs = BarStudy(_drift_df())
    result = bs.study(pl.col("flag"), horizons=[5], roundtrip_cost=0.001)
    h = result.horizons[0]
    assert abs(h.ev_net_long - (h.mean_ret - 0.001)) < 1e-12
    assert abs(h.ev_net_short - (-h.mean_ret - 0.001)) < 1e-12


def test_net_ev_defaults_to_gross_when_cost_zero():
    from src.research.bar_study import BarStudy
    bs = BarStudy(_drift_df())
    h = bs.study(pl.col("flag"), horizons=[5]).horizons[0]
    assert abs(h.ev_net_long - h.mean_ret) < 1e-12


def test_peak_net_picks_direction_and_horizon():
    from src.research.bar_study import BarStudy
    bs = BarStudy(_drift_df())
    result = bs.study(pl.col("flag"), horizons=[1, 5, 20], roundtrip_cost=0.0001)
    stats, direction = result.peak_net()
    assert direction == "long"
    assert stats.n_bars == 20  # steigender Preis → längster Horizont = größter EV


def test_peak_net_detects_short_edge():
    from src.research.bar_study import BarStudy
    df = pl.DataFrame({
        "c":    [100.0 - 0.5 * i for i in range(400)],
        "flag": [True] * 400,
    })
    result = BarStudy(df).study(pl.col("flag"), horizons=[5], roundtrip_cost=0.0001)
    stats, direction = result.peak_net()
    assert direction == "short"
    assert stats.ev_net_short > 0


def test_peak_net_none_when_too_few_occurrences():
    from src.research.bar_study import BarStudy
    df = pl.DataFrame({
        "c":    [100.0 + i for i in range(50)],
        "flag": [True, True] + [False] * 48,
    })
    result = BarStudy(df).study(pl.col("flag"), horizons=[5])
    assert result.peak_net() is None


def test_forward_returns_matches_manual_computation():
    from src.research.bar_study import BarStudy
    df = _drift_df(n=20, step=1.0)
    fwd = BarStudy(df).forward_returns(pl.col("flag"), horizon=3)
    assert len(fwd) == 17
    assert abs(fwd[0] - (103.0 - 100.0) / 100.0) < 1e-12
