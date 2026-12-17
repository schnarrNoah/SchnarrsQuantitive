"""
timeseries.py — Zeitreihen-Statistik

    acf(series, nlags)          Autokorrelationsfunktion
    pacf(series, nlags)         Partielle Autokorrelationsfunktion (Yule-Walker)
    adf_test(series, ...)       Augmented Dickey-Fuller — Stationaritätstest

Keine externen Abhängigkeiten außer numpy.
Kritische ADF-Werte nach MacKinnon (1994).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ── ACF ───────────────────────────────────────────────────────────────────────

def acf(series: "np.ndarray | list", nlags: int = 20) -> np.ndarray:
    """
    Autokorrelationsfunktion für Lags 0 … nlags.

    Gibt Float64-Array der Länge (nlags + 1) zurück.
    Index 0 ist immer 1.0 (Korrelation mit sich selbst).

    Args:
        series: 1D Zeitreihe (Preise oder Returns).
        nlags:  Anzahl Lags (Default 20).
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return np.zeros(nlags + 1)

    x    = x - x.mean()
    c0   = np.dot(x, x) / n
    if c0 < 1e-14:
        return np.zeros(nlags + 1)

    result    = np.empty(nlags + 1)
    result[0] = 1.0
    for k in range(1, nlags + 1):
        if k >= n:
            result[k] = 0.0
        else:
            result[k] = np.dot(x[:n - k], x[k:]) / (n * c0)
    return result


# ── PACF ──────────────────────────────────────────────────────────────────────

def pacf(series: "np.ndarray | list", nlags: int = 20) -> np.ndarray:
    """
    Partielle Autokorrelationsfunktion via Yule-Walker / Levinson-Durbin.

    Gibt Float64-Array der Länge nlags zurück (Lags 1 … nlags).
    Index 0 entspricht Lag 1, Index 1 entspricht Lag 2 usw.

    Interpretation:
        PACF[0] > 0  → direkte Abhängigkeit zu Lag-1
        PACF[0] < 0  → direkte Mean-Reversion zu Lag-1
        PACF[k] ≈ 0  für k > p  → AR(p)-Prozess

    Args:
        series: 1D Zeitreihe.
        nlags:  Anzahl Lags (Default 20).
    """
    acf_vals = acf(series, nlags)
    rho      = acf_vals[1:]          # rho[i] = Autokorrelation bei Lag i+1
    n        = min(nlags, len(rho))
    result   = np.zeros(n)

    if n == 0:
        return result

    # Levinson-Durbin Rekursion
    result[0] = rho[0]
    phi        = np.array([rho[0]])  # AR-Koeffizienten des aktuellen Schritts

    for k in range(1, n):
        # Zähler: rho[k] − Σ phi[j] · rho[k−1−j]
        num   = rho[k] - np.dot(phi, rho[k - 1::-1])
        # Nenner: 1 − Σ phi[j] · rho[j]
        denom = 1.0 - np.dot(phi, rho[:k])
        if abs(denom) < 1e-14:
            break
        phi_kk    = num / denom
        phi_new   = phi - phi_kk * phi[::-1]
        phi       = np.append(phi_new, phi_kk)
        result[k] = phi_kk

    return result


# ── ADF-Test ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AdfResult:
    """Ergebnis des Augmented Dickey-Fuller Tests."""
    statistic:     float   # τ-Statistik (negativer = stärker stationär)
    p_value:       float   # Approximierter p-Wert (MacKinnon 1994)
    is_stationary: bool    # True wenn p < alpha
    lags_used:     int     # Optimale Lag-Anzahl (AIC-Selektion)

    def __repr__(self) -> str:
        s = "stationär" if self.is_stationary else "nicht-stationär"
        return (
            f"AdfResult(τ={self.statistic:.3f},  p={self.p_value:.3f},  "
            f"{s},  lags={self.lags_used})"
        )


# MacKinnon (1994) asymptotische kritische Werte — Fall: Konstante (τ_μ)
# Jede Zeile: (τ_kritisch, p_Wert)
_ADF_TABLE = np.array([
    (-4.38, 0.001), (-3.96, 0.005), (-3.43, 0.01),
    (-3.12, 0.025), (-2.86, 0.05),  (-2.57, 0.10),
    (-2.22, 0.20),  (-1.62, 0.50),  (-0.68, 0.80),
    ( 0.00, 1.00),
])


def _adf_pvalue(tau: float) -> float:
    """Interpoliert p-Wert aus MacKinnon-Tabelle (Fall: Konstante)."""
    taus, ps = _ADF_TABLE[:, 0], _ADF_TABLE[:, 1]
    if tau <= taus[0]:
        return float(ps[0] * 0.5)
    if tau >= taus[-1]:
        return 1.0
    return float(np.interp(tau, taus, ps))


def _adf_fit(y: np.ndarray, lag: int) -> tuple[float, np.ndarray]:
    """
    ADF-Regression: Δy_t = α + β·y_{t-1} + γ₁·Δy_{t-1} + … + γ_p·Δy_{t-p} + ε

    Gibt (τ-Statistik für β, Residuen) zurück.
    τ-Statistik = β̂ / SE(β̂)
    """
    dy = np.diff(y)
    n  = len(dy)

    if n <= lag + 2:
        return 0.0, np.zeros(1)

    # Regressionsmatrix aufbauen
    trim  = n - lag
    y_lag = y[lag:lag + trim]       # y_{t-1}
    dy_t  = dy[lag:]                # Δy_t  (abhängige Variable)

    cols = [y_lag]
    for i in range(1, lag + 1):
        cols.append(dy[lag - i: lag - i + trim])   # Δy_{t-i}
    cols.append(np.ones(trim))      # Konstante

    X = np.column_stack(cols)

    try:
        b, _, _, _ = np.linalg.lstsq(X, dy_t, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0, dy_t

    resid  = dy_t - X @ b
    df_res = max(trim - X.shape[1], 1)
    sigma2 = np.dot(resid, resid) / df_res

    try:
        cov    = sigma2 * np.linalg.inv(X.T @ X)
        se     = np.sqrt(max(cov[0, 0], 1e-14))
    except np.linalg.LinAlgError:
        return 0.0, resid

    return float(b[0] / se), resid


def _adf_aic(y: np.ndarray, lag: int) -> float:
    """AIC für gegebenes Lag — für automatische Lag-Selektion."""
    _, resid = _adf_fit(y, lag)
    nobs = len(resid)
    if nobs < 3:
        return np.inf
    sigma2 = np.dot(resid, resid) / nobs
    if sigma2 <= 0:
        return np.inf
    k = lag + 2   # β + Konstante + lag Differenzen
    return float(nobs * np.log(sigma2) + 2 * k)


def adf_test(
    series: "np.ndarray | list",
    *,
    max_lags: int | None = None,
    alpha: float = 0.05,
) -> AdfResult:
    """
    Augmented Dickey-Fuller Test — prüft ob eine Zeitreihe stationär ist.

    H₀: Einheitswurzel (nicht-stationär, driftet frei)
    p < alpha → H₀ verwerfen → Zeitreihe hat einen Heimatort (stationär)

    Optimale Lag-Anzahl wird automatisch via AIC gewählt.
    Kritische Werte nach MacKinnon (1994), Modell mit Konstante.

    Args:
        series:   Preis- oder Return-Zeitreihe (1D, mindestens 20 Werte).
        max_lags: Maximale Lag-Anzahl für AIC-Suche.
                  Default: ⌈12·(n/100)^0.25⌉ — Standard-Heuristik.
        alpha:    Signifikanzniveau (Default 0.05 = 5%).

    Returns:
        AdfResult(statistic, p_value, is_stationary, lags_used)

    Beispiel:
        >>> from src.core.math.timeseries import adf_test
        >>> import numpy as np
        >>> # Stationäre Zeitreihe (Mean-Reversion):
        >>> y = np.cumsum(np.random.randn(500)) * 0.0 + np.random.randn(500)
        >>> adf_test(y)
        AdfResult(τ=-15.2, p=0.001, stationär, lags=0)
        >>> # Random Walk (nicht-stationär):
        >>> rw = np.cumsum(np.random.randn(500))
        >>> adf_test(rw)
        AdfResult(τ=-1.3, p=0.63, nicht-stationär, lags=1)
    """
    y = np.asarray(series, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)

    if n < 20:
        return AdfResult(statistic=0.0, p_value=1.0, is_stationary=False, lags_used=0)

    if max_lags is None:
        max_lags = int(np.ceil(12.0 * (n / 100.0) ** 0.25))
    max_lags = min(max_lags, n // 4)

    best_lag, best_aic = 0, np.inf
    for lag in range(0, max_lags + 1):
        a = _adf_aic(y, lag)
        if a < best_aic:
            best_aic, best_lag = a, lag

    tau  = _adf_fit(y, best_lag)[0]
    pval = _adf_pvalue(tau)

    return AdfResult(
        statistic=float(tau),
        p_value=float(pval),
        is_stationary=pval < alpha,
        lags_used=best_lag,
    )
