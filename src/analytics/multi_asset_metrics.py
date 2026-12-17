"""
multi_asset_metrics.py — Portfolio-Metriken für Multi-Asset-Strategien.

Alle Metriken werden auf Leg-Equity-Kurven (kumuliertes PnL) berechnet.
Voraussetzung: mindestens 2 Legs mit Equity-Daten.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def compute_multi_asset_metrics(
    leg_equity_curves: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> dict:
    """
    Berechnet Portfolio-Metriken für N korrelierte Legs.

    Args:
        leg_equity_curves: ticker → kumuliertes PnL-Array (Equity-Kurve).
        weights:           ticker → Gewicht. None = equal-weight.

    Returns:
        tickers, weights, portfolio_sharpe, portfolio_max_dd,
        correlation_matrix, spearman_matrix, diversification_ratio,
        copula_rho, tail_dependence, contribution_to_dd, marginal_vol_contrib.
    """
    _EMPTY = {
        "tickers": [], "weights": {}, "portfolio_sharpe": None,
        "portfolio_max_dd": None, "correlation_matrix": None,
        "spearman_matrix": None, "diversification_ratio": None,
        "copula_rho": None, "tail_dependence": None,
        "contribution_to_dd": {}, "marginal_vol_contrib": {},
    }

    tickers = list(leg_equity_curves.keys())
    n       = len(tickers)
    if n < 2:
        return _EMPTY

    arrays = {t: np.asarray(v, dtype=np.float64) for t, v in leg_equity_curves.items()}
    if any(not np.all(np.isfinite(a)) for a in arrays.values()):
        return _EMPTY

    min_len = min(len(v) for v in arrays.values())
    if min_len < 2:
        return _EMPTY

    curves = np.column_stack([arrays[t][:min_len] for t in tickers])

    if weights is None:
        w = np.ones(n) / n
    else:
        raw = np.array([weights.get(t, 1.0 / n) for t in tickers], dtype=float)
        w   = raw / raw.sum() if raw.sum() > 0 else np.ones(n) / n

    returns = np.diff(curves, axis=0)  # shape (min_len-1, n)

    port_ret  = returns @ w
    port_std  = float(np.std(port_ret))
    port_sharpe = (
        float(np.mean(port_ret) / port_std * np.sqrt(252))
        if port_std > 1e-12 else 0.0
    )

    port_equity = np.concatenate([[0.0], np.cumsum(port_ret)])
    port_max_dd = _max_drawdown_pct(port_equity)

    leg_vols = np.std(returns, axis=0)

    corr_matrix = np.corrcoef(returns.T)

    sp_result = stats.spearmanr(returns)
    sp_stat   = np.atleast_2d(sp_result.statistic)
    if n == 2:
        sp_rho = float(sp_stat.flat[0]) if sp_stat.size == 1 else float(sp_stat[0, 1])
        spearman_matrix = np.array([[1.0, sp_rho], [sp_rho, 1.0]])
    else:
        spearman_matrix = sp_stat if sp_stat.shape == (n, n) else np.eye(n)

    port_vol = float(np.std(port_ret))
    weighted_vols = float(np.sum(w * leg_vols))
    diversification_ratio = weighted_vols / port_vol if port_vol > 1e-12 else 1.0

    copula_rho  = _gaussian_copula_rho(returns)
    tail_dep    = _tail_dependence(copula_rho)
    contrib_dd  = _contribution_to_dd(curves, w, tickers)
    marginal_vc = _marginal_vol_contribution(returns, w)

    return {
        "tickers":               tickers,
        "weights":               dict(zip(tickers, w.tolist())),
        "portfolio_sharpe":      port_sharpe,
        "portfolio_max_dd":      port_max_dd,
        "correlation_matrix":    corr_matrix.tolist(),
        "spearman_matrix":       spearman_matrix.tolist(),
        "diversification_ratio": diversification_ratio,
        "copula_rho":            copula_rho.tolist(),
        "tail_dependence":       tail_dep.tolist(),
        "contribution_to_dd":    contrib_dd,
        "marginal_vol_contrib":  dict(zip(tickers, marginal_vc.tolist())),
    }


def _max_drawdown_pct(equity: np.ndarray) -> float:
    if len(equity) < 2:
        return 0.0
    peak = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(np.abs(peak) > 1e-12, (peak - equity) / np.abs(peak), 0.0)
    return float(np.max(dd)) * 100.0


def _gaussian_copula_rho(returns: np.ndarray) -> np.ndarray:
    """
    Schätzt Gaussian-Copula-Korrelationsmatrix via Rang-Transformation:
    1. u_i = rank(x_i) / (n+1)  → uniform [0,1]
    2. z_i = Φ^{-1}(u_i)        → Standard-Normal
    3. Pearson(z) = Copula-ρ
    """
    n_obs, n_legs = returns.shape
    transformed   = np.empty_like(returns, dtype=float)
    for j in range(n_legs):
        ranks            = stats.rankdata(returns[:, j])
        u                = ranks / (n_obs + 1)
        u                = np.clip(u, 1e-10, 1.0 - 1e-10)
        transformed[:, j] = stats.norm.ppf(u)
    return np.corrcoef(transformed.T)


def _tail_dependence(copula_rho: np.ndarray) -> np.ndarray:
    """
    Approximation des unteren Tail-Dependenz-Koeffizienten für Gaussian Copula.
    λ_L ≈ 2·Φ(−√((1−ρ)/(1+ρ)))
    Technisch ist λ_L=0 für Gauß, aber die Annäherung dient als Referenzgröße.
    """
    n  = copula_rho.shape[0]
    td = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rho        = float(np.clip(copula_rho[i, j], -0.9999, 0.9999))
            td[i, j]   = float(np.clip(
                2.0 * stats.norm.cdf(-np.sqrt((1.0 - rho) / (1.0 + rho))),
                0.0, 1.0,
            ))
    return td


def _contribution_to_dd(
    curves: np.ndarray,
    weights: np.ndarray,
    tickers: list[str],
) -> dict[str, float]:
    """
    Gewichteter Beitrag jedes Legs zum Portfolio-Max-Drawdown-Zeitraum.
    """
    port = curves @ weights
    peak_idx = int(np.argmax(port))
    trough_of_trailing = np.argmin(port[peak_idx:])
    end_idx = int(trough_of_trailing) + peak_idx

    result = {}
    for i, ticker in enumerate(tickers):
        dd = float(curves[peak_idx, i] - curves[end_idx, i]) if peak_idx < end_idx else 0.0
        result[ticker] = float(weights[i] * dd)
    return result


def _marginal_vol_contribution(
    returns: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """
    Marginale Volatilitätsbeiträge ∂σ_p/∂w_i = (Σ·w)_i / σ_p.
    """
    cov     = np.cov(returns.T)
    sigma_w = cov @ weights
    port_vol = float(np.sqrt(np.dot(weights, sigma_w)))
    return sigma_w / port_vol if port_vol > 1e-12 else np.zeros(len(weights))
