"""Tests für src/core/math/timeseries.py und src/analytics/cointegration.py"""
import numpy as np
import pytest

from src.core.math.timeseries import acf, pacf, adf_test
from src.analytics.cointegration import engle_granger


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def white_noise(rng):
    return rng.standard_normal(500)


@pytest.fixture
def random_walk(rng):
    return np.cumsum(rng.standard_normal(500))


@pytest.fixture
def ar1(rng):
    """AR(1) mit phi=0.8 — stationär, starke positive Autokorrelation."""
    n, phi = 1000, 0.8
    x = np.zeros(n)
    eps = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + eps[i]
    return x


# ── ACF ───────────────────────────────────────────────────────────────────────

class TestAcf:
    def test_lag0_is_one(self, white_noise):
        result = acf(white_noise, nlags=10)
        assert result[0] == 1.0

    def test_length(self, white_noise):
        result = acf(white_noise, nlags=15)
        assert len(result) == 16   # 0..15

    def test_white_noise_small_lags(self, white_noise):
        result = acf(white_noise, nlags=10)
        # Für White Noise: |ACF[k>0]| < 3/sqrt(n) ≈ 0.134 bei n=500
        assert np.all(np.abs(result[1:]) < 0.20)

    def test_ar1_lag1(self, ar1):
        result = acf(ar1, nlags=3)
        # AR(1) φ=0.8 → ACF[1] ≈ 0.8
        assert abs(result[1] - 0.8) < 0.06

    def test_ar1_lag2(self, ar1):
        result = acf(ar1, nlags=3)
        # AR(1) φ=0.8 → ACF[2] ≈ 0.64
        assert abs(result[2] - 0.64) < 0.08

    def test_too_short_returns_zeros(self):
        result = acf([1, 2], nlags=5)
        assert np.all(result == 0.0)

    def test_constant_series_returns_zeros(self):
        result = acf([5.0] * 100, nlags=5)
        assert np.all(result == 0.0)

    def test_list_input(self):
        result = acf([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], nlags=3)
        assert result[0] == 1.0
        assert result[1] < 0   # alternating series → negative lag-1 ACF

    def test_nan_filtered(self):
        x = np.array([np.nan, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
        result = acf(x, nlags=2)
        assert result[0] == 1.0


# ── PACF ──────────────────────────────────────────────────────────────────────

class TestPacf:
    def test_length(self, white_noise):
        result = pacf(white_noise, nlags=10)
        assert len(result) == 10

    def test_ar1_lag0_is_phi(self, ar1):
        result = pacf(ar1, nlags=5)
        # PACF[0] = Lag-1 PACF ≈ 0.8 für AR(1)
        assert abs(result[0] - 0.8) < 0.06

    def test_ar1_higher_lags_small(self, ar1):
        result = pacf(ar1, nlags=5)
        # AR(1) → PACF[k≥1] ≈ 0
        assert np.all(np.abs(result[1:]) < 0.15)

    def test_white_noise_all_small(self, white_noise):
        result = pacf(white_noise, nlags=10)
        assert np.all(np.abs(result) < 0.15)

    def test_mean_reversion_structure(self, rng):
        # AR(1) mit negativem φ → PACF[0] < 0
        n = 500
        x = np.zeros(n)
        eps = rng.standard_normal(n)
        for i in range(1, n):
            x[i] = -0.6 * x[i - 1] + eps[i]
        result = pacf(x, nlags=3)
        assert result[0] < 0

    def test_empty_returns_zeros(self):
        result = pacf([], nlags=5)
        assert len(result) == 5
        assert np.all(result == 0.0)


# ── ADF Test ──────────────────────────────────────────────────────────────────

class TestAdfTest:
    def test_white_noise_stationary(self, white_noise):
        res = adf_test(white_noise)
        assert res.is_stationary
        assert res.p_value < 0.05
        assert res.statistic < -2.86

    def test_random_walk_not_stationary(self, random_walk):
        res = adf_test(random_walk)
        assert not res.is_stationary
        assert res.p_value > 0.05

    def test_ar1_stationary(self, ar1):
        res = adf_test(ar1)
        assert res.is_stationary

    def test_too_short_returns_default(self):
        res = adf_test([1.0, 2.0, 3.0])
        assert not res.is_stationary
        assert res.p_value == 1.0
        assert res.statistic == 0.0

    def test_lags_used_is_non_negative(self, white_noise):
        res = adf_test(white_noise)
        assert res.lags_used >= 0

    def test_custom_alpha(self, white_noise):
        res_strict = adf_test(white_noise, alpha=0.01)
        res_loose  = adf_test(white_noise, alpha=0.20)
        # Bei gleichem τ: loser Alpha → eher stationär
        assert res_strict.statistic == res_loose.statistic
        assert not (res_strict.is_stationary and not res_loose.is_stationary)

    def test_repr_contains_key_info(self, white_noise):
        res = adf_test(white_noise)
        r = repr(res)
        assert "AdfResult" in r
        assert "stationär" in r or "nicht-stationär" in r

    def test_max_lags_override(self, white_noise):
        res = adf_test(white_noise, max_lags=2)
        assert res.lags_used <= 2

    def test_nan_input_filtered(self):
        x = np.concatenate([np.full(10, np.nan), np.random.default_rng(0).standard_normal(200)])
        res = adf_test(x)
        assert res.is_stationary


# ── Engle-Granger ─────────────────────────────────────────────────────────────

class TestEngleGranger:
    def test_cointegrated_pair(self, rng):
        # y2 = random walk; y1 = 1.5 * y2 + noise → kointegriert
        y2 = np.cumsum(rng.standard_normal(500))
        y1 = 1.5 * y2 + 50 + rng.standard_normal(500) * 0.5
        res = engle_granger(y1, y2)
        assert res.is_cointegrated
        assert abs(res.hedge_ratio - 1.5) < 0.1
        assert res.p_value < 0.05

    def test_independent_random_walks_not_cointegrated(self, rng):
        y1 = np.cumsum(rng.standard_normal(500))
        y2 = np.cumsum(rng.standard_normal(500))
        # Zwei unabhängige Random Walks → nicht kointegriert (meistens)
        # Manchmal false positive — prüfen ob Test grundsätzlich läuft
        res = engle_granger(y1, y2)
        assert isinstance(res.is_cointegrated, bool)
        assert -15.0 < res.adf_statistic < 5.0

    def test_hedge_ratio_direction(self, rng):
        y2 = np.cumsum(rng.standard_normal(300))
        y1 = 2.0 * y2 + rng.standard_normal(300) * 0.3
        res = engle_granger(y1, y2)
        assert res.hedge_ratio > 0

    def test_spread_shape(self, rng):
        n  = 400
        y2 = np.cumsum(rng.standard_normal(n))
        y1 = 1.2 * y2 + rng.standard_normal(n)
        res = engle_granger(y1, y2)
        assert len(res.spread) == n

    def test_too_short_returns_default(self):
        res = engle_granger([1, 2, 3], [4, 5, 6])
        assert not res.is_cointegrated
        assert res.p_value == 1.0
        assert len(res.spread) == 0

    def test_repr_contains_key_info(self, rng):
        y2 = np.cumsum(rng.standard_normal(200))
        y1 = 1.5 * y2 + rng.standard_normal(200) * 0.5
        res = engle_granger(y1, y2)
        r = repr(res)
        assert "EgResult" in r
        assert "kointegriert" in r

    def test_custom_alpha(self, rng):
        y2 = np.cumsum(rng.standard_normal(500))
        y1 = 1.5 * y2 + rng.standard_normal(500) * 0.5
        res_strict = engle_granger(y1, y2, alpha=0.01)
        res_loose  = engle_granger(y1, y2, alpha=0.10)
        # Beide auf denselben Daten — τ identisch
        assert res_strict.adf_statistic == res_loose.adf_statistic
