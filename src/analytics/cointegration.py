"""
cointegration.py — Engle-Granger Kointegrations-Test

    engle_granger(y1, y2, *, alpha, max_lags)   OLS + ADF auf Spread

EG-spezifische kritische Werte (MacKinnon 1994, n=2, Konstante):
    1% ≈ −3.90   |   5% ≈ −3.34   |   10% ≈ −3.04
Diese sind strenger als Standard-ADF (5% ≈ −2.86), weil der Spread
selbst ein geschätzter Residual ist — dadurch entsteht ein Downward-Bias
in τ, der mit schärferen Schwellen korrigiert wird.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.core.math.timeseries import _adf_fit, _adf_aic


# MacKinnon (1994) EG-Tabelle — n=2 Variablen, Konstante, asymptotisch
_EG_TABLE = np.array([
    (-4.65, 0.001), (-3.90, 0.01),  (-3.59, 0.025),
    (-3.34, 0.05),  (-3.04, 0.10),  (-2.65, 0.20),
    (-2.10, 0.50),  (-1.30, 0.80),  ( 0.00, 1.00),
])


def _eg_pvalue(tau: float) -> float:
    taus, ps = _EG_TABLE[:, 0], _EG_TABLE[:, 1]
    if tau <= taus[0]:
        return float(ps[0] * 0.5)
    if tau >= taus[-1]:
        return 1.0
    return float(np.interp(tau, taus, ps))


@dataclass(frozen=True)
class EgResult:
    """Ergebnis des Engle-Granger Kointegrations-Tests."""
    spread:           np.ndarray  # y1 - hedge_ratio * y2 - intercept
    hedge_ratio:      float       # β aus OLS (y1 ~ β·y2 + α)
    intercept:        float       # α aus OLS
    adf_statistic:    float       # τ-Statistik auf dem Spread
    p_value:          float       # EG-spezifischer p-Wert
    is_cointegrated:  bool        # True wenn p < alpha

    def __repr__(self) -> str:
        s = "kointegriert" if self.is_cointegrated else "nicht-kointegriert"
        return (
            f"EgResult(τ={self.adf_statistic:.3f},  p={self.p_value:.3f},  "
            f"{s},  β={self.hedge_ratio:.4f})"
        )


def engle_granger(
    y1: "np.ndarray | list",
    y2: "np.ndarray | list",
    *,
    alpha: float = 0.05,
    max_lags: int | None = None,
) -> EgResult:
    """
    Engle-Granger Test — prüft ob zwei Zeitreihen kointegriert sind.

    Schritt 1: OLS-Regression y1 = α + β·y2  →  Spread = Residual
    Schritt 2: ADF-Test auf dem Spread mit EG-spezifischen kritischen Werten.

    Kointegration bedeutet: Beide Reihen sind einzeln I(1) (nicht-stationär),
    aber ihre Linearkombination ist I(0) (stationär) — sie besitzen einen
    gemeinsamen Zielanker ('Equilibrium').

    Anwendung:
        BTC/ETH Spread  →  engl. "pairs trading"
        Futures vs Spot →  Basis-Trading

    Args:
        y1:        Preis-Zeitreihe (1D, mindestens 30 Werte)
        y2:        Zweite Zeitreihe, gleiche Länge wie y1
        alpha:     Signifikanzniveau (Default 0.05)
        max_lags:  Maximale Lag-Anzahl für ADF-Selektion auf Spread.
                   Default: Standard-ADF-Heuristik.

    Returns:
        EgResult(spread, hedge_ratio, intercept, adf_statistic, p_value, is_cointegrated)

    Beispiel:
        >>> from src.analytics.cointegration import engle_granger
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> y2 = np.cumsum(rng.standard_normal(500))
        >>> y1 = 1.5 * y2 + 50 + rng.standard_normal(500) * 0.5
        >>> res = engle_granger(y1, y2)
        >>> res.is_cointegrated, round(res.hedge_ratio, 1)
        (True, 1.5)
    """
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)

    mask = np.isfinite(y1) & np.isfinite(y2)
    y1, y2 = y1[mask], y2[mask]
    n = len(y1)

    _nan_result = EgResult(
        spread=np.array([]),
        hedge_ratio=float("nan"),
        intercept=float("nan"),
        adf_statistic=0.0,
        p_value=1.0,
        is_cointegrated=False,
    )
    if n < 30 or len(y2) != n:
        return _nan_result

    # Step 1: OLS  y1 = α + β·y2
    X = np.column_stack([y2, np.ones(n)])
    try:
        b, _, _, _ = np.linalg.lstsq(X, y1, rcond=None)
    except np.linalg.LinAlgError:
        return _nan_result

    hedge_ratio = float(b[0])
    intercept   = float(b[1])
    spread      = y1 - hedge_ratio * y2 - intercept

    # Step 2: ADF auf Spread mit EG-Lag-Selektion
    if max_lags is None:
        max_lags = int(np.ceil(12.0 * (n / 100.0) ** 0.25))
    max_lags = min(max_lags, n // 4)

    best_lag, best_aic = 0, np.inf
    for lag in range(0, max_lags + 1):
        a = _adf_aic(spread, lag)
        if a < best_aic:
            best_aic, best_lag = a, lag

    tau  = _adf_fit(spread, best_lag)[0]
    pval = _eg_pvalue(tau)

    return EgResult(
        spread=spread,
        hedge_ratio=hedge_ratio,
        intercept=intercept,
        adf_statistic=float(tau),
        p_value=float(pval),
        is_cointegrated=pval < alpha,
    )
