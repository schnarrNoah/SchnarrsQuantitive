"""
Tests für die Strategy-Discovery-Module:
  - MarketFingerprint  (planted-ground-truth)
  - compute_trade_metrics payoff_ratio
  - _build_regime_array Verteilung
  - _trade_metrics Berechnungen
  - _regime_pnl Filterlogik
"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest


# ── Fixtures ───────────────────────────────────────────────────────────────────

def _make_ohlcv(
    n_days: int = 90,
    bars_per_day: int = 24,
    low_vol_std: float = 0.0005,
    high_vol_std: float = 0.02,
    split_at_day: int | None = None,
    seed: int = 42,
) -> pl.DataFrame:
    """
    Synthetisches OHLCV.

    Wenn split_at_day gesetzt: erste <split_at_day> Tage low_vol_std,
    Rest high_vol_std. Erzeugt klare Regime-Trennung für Planted-Tests.
    """
    rng = np.random.default_rng(seed)
    n = n_days * bars_per_day
    base = datetime(2023, 1, 1)
    timestamps = [base + timedelta(hours=i) for i in range(n)]

    if split_at_day is not None:
        split = split_at_day * bars_per_day
        returns = np.concatenate([
            rng.standard_normal(split) * low_vol_std,
            rng.standard_normal(n - split) * high_vol_std,
        ])
    else:
        returns = rng.standard_normal(n) * low_vol_std

    prices = 40_000.0 * np.exp(np.cumsum(returns))

    return pl.DataFrame({
        "t": pl.Series(timestamps).dt.replace_time_zone("UTC"),
        "c": prices.astype("float32"),
        "o": (prices * 0.999).astype("float32"),
        "h": (prices * 1.001).astype("float32"),
        "l": (prices * 0.998).astype("float32"),
        "v": np.ones(n, dtype="float32") * 1_000,
    })


# ── MarketFingerprint — Planted Ground Truth ───────────────────────────────────

def test_fingerprint_detects_planted_regime():
    """
    Trades im high_vol-Bereich: konstant positiv.
    Trades im low_vol-Bereich:  konstant negativ.
    Fingerprint muss high_vol als bestes Regime identifizieren.
    """
    from src.research.market_fingerprint import MarketFingerprint

    # 60 Tage: erste 25 low_vol (0.01%/bar), letzte 35 high_vol (3%/bar)
    ohlcv = _make_ohlcv(n_days=60, bars_per_day=24, split_at_day=25,
                         low_vol_std=0.0001, high_vol_std=0.03)
    n = len(ohlcv)
    split = 25 * 24

    rng = np.random.default_rng(99)

    # Einträge im low_vol-Bereich → Verlust
    low_idxs = rng.integers(200, split - 5, 40)
    # Einträge im high_vol-Bereich → Gewinn
    high_idxs = rng.integers(split + 200, n - 5, 40)

    entry_idxs = np.concatenate([low_idxs, high_idxs]).astype("int32")
    pnls = np.concatenate([
        -np.abs(rng.normal(100, 5, 40)),   # low_vol: nur Verluste
        np.abs(rng.normal(200, 10, 40)),   # high_vol: nur Gewinne
    ]).astype("float32")

    trade_log = pl.DataFrame({
        "entry_idx":  entry_idxs,
        "exit_idx":   (entry_idxs + 3).astype("int32"),
        "pnl":        pnls,
        "exit_reason": np.ones(80, dtype="int32"),
        "direction":   np.ones(80, dtype="int32"),
    })

    fp = MarketFingerprint(ohlcv)
    report = fp.analyze(trade_log)

    # best()/worst() sortieren über ALLE Dimensionen (Regime + Session + Hour usw.)
    # → direkt by_regime prüfen um Regime-Erkennung zu testen
    regimes_by_exp = sorted(report.by_regime, key=lambda x: x["expectancy"])
    assert len(regimes_by_exp) >= 2, "Mindestens 2 Regime erwartet"

    assert "high_vol" in regimes_by_exp[-1]["label"], (
        f"Erwartet high_vol als bestes Regime, bekam: {regimes_by_exp[-1]['label']!r}"
    )
    assert "low_vol" in regimes_by_exp[0]["label"], (
        f"Erwartet low_vol als schlechtestes Regime, bekam: {regimes_by_exp[0]['label']!r}"
    )


def test_fingerprint_session_present():
    """Alle Session-Dimensionen müssen im Report vorhanden sein."""
    from src.research.market_fingerprint import MarketFingerprint

    ohlcv = _make_ohlcv(n_days=90, bars_per_day=24)
    rng = np.random.default_rng(7)
    n = len(ohlcv)

    entry_idxs = rng.integers(100, n - 5, 100).astype("int32")
    pnls = rng.standard_normal(100).astype("float32") * 80

    trade_log = pl.DataFrame({
        "entry_idx":  entry_idxs,
        "exit_idx":   (entry_idxs + 3).astype("int32"),
        "pnl":        pnls,
        "exit_reason": np.ones(100, dtype="int32"),
        "direction":   np.ones(100, dtype="int32"),
    })

    fp = MarketFingerprint(ohlcv)
    report = fp.analyze(trade_log)

    # Mindestens 2 Regime und 2 Sessions müssen sichtbar sein
    assert len(report.by_regime) >= 2
    assert len(report.by_session) >= 2

    # Alle by_regime-Einträge müssen n, expectancy, win_rate haben
    for r in report.by_regime:
        assert "n" in r
        assert "expectancy" in r
        assert "win_rate" in r
        assert r["n"] >= 3


def test_fingerprint_empty_tradelog_raises():
    """Leeres Trade-Log muss ValueError werfen."""
    from src.research.market_fingerprint import MarketFingerprint

    ohlcv = _make_ohlcv()
    fp = MarketFingerprint(ohlcv)

    with pytest.raises(ValueError):
        fp.analyze(pl.DataFrame())


# ── compute_trade_metrics — payoff_ratio ──────────────────────────────────────

def test_compute_trade_metrics_payoff_ratio_present():
    """payoff_ratio muss im Return-Dict von compute_trade_metrics vorhanden sein."""
    # Import via optimizer: lädt src.analytics.metrics zuerst → vermeidet Circular-Import
    # (src.view.metrics → src.core → src.view.data_prep → src.view.metrics hätte _SPIKE noch nicht)
    from src.validation.optimizer import compute_trade_metrics

    tl = pl.DataFrame({
        "pnl":        pl.Series([200.0, -100.0, 150.0, -50.0], dtype=pl.Float32),
        "entry_idx":  pl.Series([0, 1, 2, 3], dtype=pl.Int32),
        "exit_reason": pl.Series([1, 1, 1, 1], dtype=pl.Int32),
    })
    m = compute_trade_metrics(tl)

    assert "payoff_ratio" in m, "payoff_ratio fehlt in compute_trade_metrics"

    # avg_win = (200+150)/2 = 175, avg_loss = (100+50)/2 = 75
    expected = 175.0 / 75.0
    assert abs(m["payoff_ratio"] - expected) < 0.01, (
        f"payoff_ratio: erwartet {expected:.3f}, bekam {m['payoff_ratio']:.3f}"
    )


def test_compute_trade_metrics_payoff_ratio_zero_losses():
    """payoff_ratio muss 0 zurückgeben wenn keine Verlust-Trades."""
    from src.view.metrics import compute_trade_metrics

    tl = pl.DataFrame({
        "pnl":        pl.Series([100.0, 200.0, 150.0], dtype=pl.Float32),
        "entry_idx":  pl.Series([0, 1, 2], dtype=pl.Int32),
        "exit_reason": pl.Series([1, 1, 1], dtype=pl.Int32),
    })
    m = compute_trade_metrics(tl)
    assert m["payoff_ratio"] == 0.0


# ── _build_regime_array ───────────────────────────────────────────────────────

def test_regime_array_length_matches_ohlcv():
    """Regime-Array muss exakt so lang sein wie das OHLCV."""
    from src.validation.regime_optimizer import _build_regime_array

    ohlcv = _make_ohlcv(n_days=60, bars_per_day=24)
    arr = _build_regime_array(ohlcv)

    assert len(arr) == len(ohlcv)


def test_regime_array_valid_labels():
    """Nur erlaubte Labels: low_vol / mid_vol / high_vol / unknown."""
    from src.validation.regime_optimizer import _build_regime_array

    ohlcv = _make_ohlcv(n_days=90, bars_per_day=24)
    arr = _build_regime_array(ohlcv)

    allowed = {"low_vol", "mid_vol", "high_vol", "unknown"}
    unique = set(arr.tolist())
    assert unique.issubset(allowed), f"Unerwartete Labels: {unique - allowed}"


def test_regime_array_roughly_balanced():
    """Nach warmup sollten ~90 % der Bars klassifiziert und ungefähr gleich verteilt sein."""
    from src.validation.regime_optimizer import _build_regime_array

    ohlcv = _make_ohlcv(n_days=120, bars_per_day=24)
    arr = _build_regime_array(ohlcv)

    n = len(arr)
    known_frac = np.mean(arr != "unknown")
    assert known_frac > 0.90, f"Zu viele 'unknown': {1 - known_frac:.1%}"

    # Jedes Regime mindestens 15% (33% ± starke Toleranz für synthetische Daten)
    for regime in ("low_vol", "mid_vol", "high_vol"):
        frac = np.mean(arr == regime)
        assert frac > 0.15, f"{regime} unterrepräsentiert: {frac:.1%}"


# ── _trade_metrics ────────────────────────────────────────────────────────────

def test_trade_metrics_positive_sharpe():
    """Lauter Gewinn-Trades → positiver Trade-Sharpe."""
    from src.validation.regime_optimizer import _trade_metrics

    pnl = np.array([100.0, 120.0, 90.0, 110.0, 95.0])
    m = _trade_metrics(pnl)

    assert m["sharpe"] > 0, "Sharpe sollte positiv sein bei reinen Gewinnen"
    assert 0.0 <= m["max_dd"] < 100.0


def test_trade_metrics_empty():
    """Leeres Array → alle Werte 0 / 100, kein Crash."""
    from src.validation.regime_optimizer import _trade_metrics

    m = _trade_metrics(np.array([]))
    assert "sharpe" in m
    assert "max_dd" in m


# ── _regime_pnl Filterlogik ───────────────────────────────────────────────────

def test_regime_pnl_filter_selects_correct_trades():
    """Nur Trades deren entry_idx ins Ziel-Regime fällt dürfen im PnL-Array sein."""
    regime_arr = np.array(
        ["low_vol", "high_vol", "mid_vol", "high_vol", "low_vol"], dtype=object
    )
    trade_log = pl.DataFrame({
        "entry_idx": pl.Series([0, 1, 2, 3, 4], dtype=pl.Int32),
        "pnl":       pl.Series([100.0, -50.0, 80.0, 200.0, -30.0], dtype=pl.Float32),
    })

    entry_idxs = trade_log["entry_idx"].to_numpy().astype(int)
    mask = regime_arr[entry_idxs] == "high_vol"
    pnl = trade_log["pnl"].to_numpy()[mask]

    assert len(pnl) == 2
    assert set(pnl.tolist()) == {-50.0, 200.0}


def test_regime_pnl_filter_min_trades_threshold():
    """Wenn Regime-Trades unter Schwelle → filter liefert leeres Array."""
    regime_arr = np.array(["low_vol", "mid_vol", "mid_vol"], dtype=object)
    trade_log = pl.DataFrame({
        "entry_idx": pl.Series([0, 1, 2], dtype=pl.Int32),
        "pnl":       pl.Series([100.0, -50.0, 80.0], dtype=pl.Float32),
    })

    # kein einziger Bar ist high_vol → mask.sum() == 0
    entry_idxs = trade_log["entry_idx"].to_numpy().astype(int)
    mask = regime_arr[entry_idxs] == "high_vol"
    assert mask.sum() == 0, "Kein high_vol-Trade erwartet"
