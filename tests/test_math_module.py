"""
Tests für src/core/math/ — constants, stats, returns.

Prüft:
  - Konstanten: exakte Werte und mathematische Identitäten
  - norm_ppf / norm_cdf: Standardtabellen-Werte + Inverse-Beziehung
  - equity_quick_stats: Sharpe, Sortino, MaxDD aus Equity-Kurven
  - trade_array_stats:  Sharpe, Sortino, MaxDD, Calmar aus Trade-PnL
  - math_utils Shim:    Backward-Compat-Exports funktionieren
"""

import math

import numpy as np
import pytest

from src.core.math.constants import SQRT252, INV_SQRT2, EULER_MASCHERONI
from src.core.math.stats import norm_ppf, norm_cdf
from src.core.math.returns import equity_quick_stats, trade_array_stats


# ── Konstanten ────────────────────────────────────────────────────────────────

def test_sqrt252_identity():
    """SQRT252² ≈ 252 (Annualisierungsfaktor)."""
    assert abs(SQRT252 ** 2 - 252.0) < 1e-8


def test_inv_sqrt2_identity():
    """INV_SQRT2 * sqrt(2) == 1.0."""
    assert abs(INV_SQRT2 * math.sqrt(2.0) - 1.0) < 1e-12


def test_constants_exact_values():
    assert SQRT252 == 15.874507866387544
    assert INV_SQRT2 == 0.7071067811865476
    assert abs(EULER_MASCHERONI - 0.5772) < 0.001


# ── norm_ppf ──────────────────────────────────────────────────────────────────

def test_norm_ppf_median():
    assert norm_ppf(0.5) == 0.0


def test_norm_ppf_95():
    """norm_ppf(0.95) ≈ 1.6449 — Standardtabelle."""
    assert abs(norm_ppf(0.95) - 1.6449) < 0.001


def test_norm_ppf_975():
    """norm_ppf(0.975) ≈ 1.96 — 95%-CI-Grenze."""
    assert abs(norm_ppf(0.975) - 1.96) < 0.005


def test_norm_ppf_boundaries():
    assert norm_ppf(0.0) == float("-inf")
    assert norm_ppf(1.0) == float("+inf")


def test_norm_ppf_symmetry():
    """norm_ppf(1-p) == -norm_ppf(p)."""
    for p in (0.1, 0.25, 0.4, 0.95):
        assert abs(norm_ppf(1 - p) + norm_ppf(p)) < 1e-8


# ── norm_cdf ──────────────────────────────────────────────────────────────────

def test_norm_cdf_zero():
    assert abs(norm_cdf(0.0) - 0.5) < 1e-12


@pytest.mark.parametrize("p", [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
def test_norm_cdf_is_inverse_of_ppf(p):
    """norm_cdf(norm_ppf(p)) ≈ p — Inverse-Beziehung."""
    assert abs(norm_cdf(norm_ppf(p)) - p) < 1e-7


# ── equity_quick_stats ────────────────────────────────────────────────────────

def test_equity_quick_stats_keys():
    arr = np.array([100.0, 101.0, 102.0, 103.0])
    r = equity_quick_stats(arr)
    assert set(r.keys()) == {"sharpe", "sortino", "max_dd"}


def test_equity_quick_stats_monotonic_increase():
    """Monoton steigende Kurve → MaxDD = 0, Sharpe > 0."""
    arr = np.linspace(100_000, 110_000, 50)
    r = equity_quick_stats(arr)
    assert r["max_dd"] == pytest.approx(0.0, abs=1e-9)
    assert r["sharpe"] > 0


def test_equity_quick_stats_flat():
    """Flache Kurve (kein Return) → Sharpe = 0, MaxDD = 0."""
    arr = np.full(20, 100_000.0)
    r = equity_quick_stats(arr)
    assert r["sharpe"] == 0.0
    assert r["max_dd"] == 0.0


def test_equity_quick_stats_known_drawdown():
    """Kurve fällt von 100 auf 80, erholt sich — MaxDD ≈ 20 %."""
    arr = np.array([100.0, 110.0, 100.0, 80.0, 90.0, 100.0])
    r = equity_quick_stats(arr)
    assert r["max_dd"] == pytest.approx(100.0 * (110.0 - 80.0) / 110.0, rel=0.01)


def test_equity_quick_stats_short_array():
    """Arrays mit < 2 Elementen → kein Crash, Nullen zurück."""
    for arr in (np.array([]), np.array([100.0])):
        r = equity_quick_stats(arr)
        assert r["sharpe"] == 0.0
        assert r["max_dd"] == 0.0


def test_equity_quick_stats_positive_for_uptrend():
    """Equity, die langfristig steigt → Sharpe und Sortino > 0."""
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0005, 0.002, 500)  # positiver Drift
    arr = 100_000 * np.cumprod(1 + returns)
    r = equity_quick_stats(arr)
    assert r["sharpe"] > 0
    assert r["sortino"] > 0


def test_equity_quick_stats_sortino_gte_sharpe_uptrend():
    """Bei reinem Aufwärtstrend: Sortino ≥ Sharpe (wenig Downside-Deviation)."""
    arr = np.array([100.0, 101.0, 102.5, 103.0, 104.5, 106.0])
    r = equity_quick_stats(arr)
    assert r["sortino"] >= r["sharpe"] - 1e-9


def test_equity_quick_stats_manual_sharpe():
    """
    Manuell berechenbares Beispiel:
      Equity: [100, 105, 103, 108]
      Non-zero returns (ignoring zeros):
        r1 = (105-100)/100 = 0.05
        r2 = (103-105)/105 ≈ -0.019048
        r3 = (108-103)/103 ≈  0.048544
      mean = (0.05 - 0.019048 + 0.048544) / 3 ≈ 0.026499
      std  = std([0.05, -0.019048, 0.048544], ddof=1)
      sharpe_ann = mean / std * SQRT252
    """
    arr = np.array([100.0, 105.0, 103.0, 108.0])
    r   = equity_quick_stats(arr)

    returns = np.diff(arr) / arr[:-1]
    active  = returns[returns != 0]
    mean_r  = float(np.mean(active))
    std_r   = float(np.std(active, ddof=1))
    expected_sharpe = mean_r / std_r * SQRT252

    assert abs(r["sharpe"] - expected_sharpe) < 1e-8


# ── trade_array_stats ─────────────────────────────────────────────────────────

def test_trade_array_stats_keys():
    pnl = np.array([100.0, -50.0, 200.0])
    r = trade_array_stats(pnl)
    assert set(r.keys()) == {"sharpe", "sortino", "max_dd", "calmar"}


def test_trade_array_stats_empty():
    r = trade_array_stats(np.array([]))
    assert r["sharpe"] == 0.0
    assert r["sortino"] == 0.0
    assert r["max_dd"] == 100.0
    assert r["calmar"] == 0.0


def test_trade_array_stats_all_wins():
    """Nur Gewinne → DrawDown auf kumulativer Kurve = 0, Calmar = inf."""
    pnl = np.array([100.0, 200.0, 150.0, 80.0])
    r = trade_array_stats(pnl)
    assert r["max_dd"] == pytest.approx(0.0, abs=1e-9)
    assert r["calmar"] == float("inf")
    assert r["sharpe"] > 0


def test_trade_array_stats_positive_sharpe_for_net_gain():
    """Net-positive Trade-PnL → Sharpe > 0."""
    rng = np.random.default_rng(7)
    pnl = rng.normal(50.0, 80.0, 100)  # positiver Erwartungswert
    r = trade_array_stats(pnl)
    assert r["sharpe"] > 0


def test_trade_array_stats_max_dd_nonnegative():
    """
    MaxDD ist immer >= 0.
    Werte > 100 sind möglich wenn kumulative PnL ins Negative dreht
    (Peak +200, dann –400 → DrawDown 300 %) — das ist korrekt.
    """
    rng = np.random.default_rng(99)
    pnl = rng.normal(0.0, 100.0, 200)
    r = trade_array_stats(pnl)
    assert r["max_dd"] >= 0.0


def test_trade_array_stats_manual():
    """
    PnL = [100, -200, 300]
    cum = [100, -100, 200]
    peak = [100, 100, 200]
    dd   = [0, 200/100=2.0, 0]  → max_dd = 2.0 → 200%
    avg  = (100 - 200 + 300) / 3 = 66.67
    std  = std([100, -200, 300], ddof=1)
    sharpe = avg/std * SQRT252
    """
    pnl = np.array([100.0, -200.0, 300.0])
    r = trade_array_stats(pnl)

    avg = float(np.mean(pnl))
    std = float(np.std(pnl, ddof=1))
    expected_sharpe = avg / std * SQRT252
    assert abs(r["sharpe"] - expected_sharpe) < 1e-8

    # DrawDown: cum=[100,-100,200], peak=[100,100,200], max dd=(100-(-100))/100=2 → 200%
    assert abs(r["max_dd"] - 200.0) < 1e-6


# ── Shim — math_utils Backward Compat ────────────────────────────────────────

def test_shim_exports_sqrt252():
    from src.core.math_utils import SQRT252 as S
    assert S == SQRT252


def test_shim_exports_norm_ppf():
    from src.core.math_utils import norm_ppf as f
    assert abs(f(0.95) - norm_ppf(0.95)) < 1e-12


def test_shim_exports_norm_cdf():
    from src.core.math_utils import norm_cdf as f
    assert abs(f(0.0) - 0.5) < 1e-12


def test_shim_exports_inv_sqrt2():
    from src.core.math_utils import INV_SQRT2 as v
    assert v == INV_SQRT2


def test_shim_exports_euler():
    from src.core.math_utils import EULER_MASCHERONI as v
    assert v == EULER_MASCHERONI


# ── regime_optimizer — _trade_metrics alias ──────────────────────────────────

def test_regime_optimizer_trade_metrics_alias():
    """_trade_metrics in regime_optimizer.py ist jetzt trade_array_stats — gleiche Ergebnisse."""
    from src.validation.regime_optimizer import _trade_metrics

    pnl = np.array([100.0, 120.0, 90.0, 110.0, 95.0])
    via_alias  = _trade_metrics(pnl)
    via_direct = trade_array_stats(pnl)

    assert via_alias["sharpe"] == via_direct["sharpe"]
    assert via_alias["max_dd"] == via_direct["max_dd"]
    assert via_alias["calmar"] == via_direct["calmar"]
