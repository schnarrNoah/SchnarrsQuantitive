from __future__ import annotations

import math

import numpy as np
import polars as pl
from numba import njit

from src.core.math_utils import SQRT252, norm_ppf


@njit(cache=True)
def _metrics_core(daily_vals: np.ndarray, pnl_vals: np.ndarray) -> tuple:
    """
    Numba-JIT-Kern für Risiko-/Rendite-Kennzahlen.
    Inputs sind bereits bereinigte numpy-Arrays ohne NaN/Null.

    Returns: (mean_r, std_r, sharpe, sortino, max_dd, n_days,
              sharpe_se, sharpe_ci_lo, sharpe_ci_hi, t_stat, p_value)
    """
    ann = 15.874507866387544  # sqrt(252)

    # ── Tägliche Returns ──────────────────────────────────────────────────────
    n = len(daily_vals)
    daily_returns = np.empty(n - 1)
    for i in range(n - 1):
        prev = daily_vals[i]
        daily_returns[i] = (daily_vals[i + 1] - prev) / (prev if prev != 0.0 else 1.0)

    # Infinite/NaN herausfiltern
    valid_count = 0
    for r in daily_returns:
        if r == r and abs(r) < 1e15:
            valid_count += 1
    filtered = np.empty(valid_count)
    j = 0
    for r in daily_returns:
        if r == r and abs(r) < 1e15:
            filtered[j] = r
            j += 1

    if valid_count == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, n, 0.0, 0.0, 0.0, 0.0, 1.0

    # ── Sharpe ────────────────────────────────────────────────────────────────
    mean_r = 0.0
    for r in filtered:
        mean_r += r
    mean_r /= valid_count

    var = 0.0
    for r in filtered:
        var += (r - mean_r) ** 2
    std_r = (var / (valid_count - 1)) ** 0.5 if valid_count > 1 else 0.0
    sharpe = (mean_r / std_r * ann) if std_r > 0.0 else 0.0

    # ── Sortino ───────────────────────────────────────────────────────────────
    n_down = 0
    for r in filtered:
        if r < 0.0:
            n_down += 1
    down_var = 0.0
    if n_down > 1:
        for r in filtered:
            if r < 0.0:
                down_var += r * r
        std_down = (down_var / (n_down - 1)) ** 0.5
    else:
        std_down = 0.0
    sortino = (mean_r / std_down * ann) if std_down > 0.0 else 0.0

    # ── Max Drawdown ──────────────────────────────────────────────────────────
    peak = pnl_vals[0]
    max_dd = 0.0
    for v in pnl_vals:
        if v > peak:
            peak = v
        dd = (peak - v) / peak if peak != 0.0 else 0.0
        if dd > max_dd:
            max_dd = dd

    # ── Sharpe Konfidenzintervall (Lo 2002 / Jobson-Korkie) ───────────────────
    # SE(S_daily) = sqrt((1 + S_daily² / 2) / T)
    # CI_ann      = S_ann ± 1.96 × SE_daily × sqrt(252)
    sharpe_daily = sharpe / ann
    sharpe_se    = ((1.0 + 0.5 * sharpe_daily ** 2) / valid_count) ** 0.5 * ann
    sharpe_ci_lo = sharpe - 1.96 * sharpe_se
    sharpe_ci_hi = sharpe + 1.96 * sharpe_se

    # ── t-Test: H₀: E[r] = 0 ─────────────────────────────────────────────────
    # t = mean_r / SE(mean_r),  SE = std_r / sqrt(T)
    # p = erfc(|t| / sqrt(2))  — Normalapproximation, exakt für T → ∞
    t_stat  = (mean_r * (valid_count ** 0.5) / std_r) if std_r > 0.0 else 0.0
    p_value = math.erfc(abs(t_stat) * 0.7071067811865476) if t_stat != 0.0 else 1.0

    return (mean_r, std_r, sharpe, sortino, max_dd * 100.0, n,
            sharpe_se, sharpe_ci_lo, sharpe_ci_hi, t_stat, p_value)


def compute_metrics(df: pl.DataFrame, pnl_col: str) -> dict:
    """
    Berechnet Risiko- und Rendite-Kennzahlen aus der PnL-Kurve.
    Basis: tägliche Returns (vermeidet Sharpe-Inflation durch 1-Min Null-Returns).
    Gibt {} zurück wenn zu wenig Daten vorhanden.
    """
    df_valid = df.filter(pl.col(pnl_col).is_not_null())
    if df_valid.is_empty():
        return {}

    daily_vals = (
        df_valid
        .with_columns(pl.col("t").dt.date().alias("_date"))
        .group_by("_date")
        .agg(pl.col(pnl_col).last().alias("close"))
        .sort("_date")
        ["close"]
        .to_numpy()
    )
    if len(daily_vals) < 3:
        return {}

    pnl_vals = df_valid[pnl_col].to_numpy()

    (mean_r, std_r, sharpe, sortino, max_dd, n_days,
     sharpe_se, sharpe_ci_lo, sharpe_ci_hi, t_stat, p_value) = _metrics_core(
        daily_vals.astype(np.float64),
        pnl_vals.astype(np.float64),
    )

    start_bal  = float(pnl_vals[0])
    end_bal    = float(pnl_vals[-1])
    net_profit = end_bal - start_bal
    roi        = (net_profit / start_bal) * 100.0 if start_bal != 0.0 else 0.0
    ann_roi    = roi * (252.0 / n_days) if n_days > 0 else 0.0
    calmar     = (ann_roi / max_dd) if max_dd > 0.0 else 0.0
    vol_ann    = std_r * SQRT252 * 100.0

    return {
        "net_profit":          net_profit,
        "roi":                 roi,
        "sharpe":              sharpe,
        "sortino":             sortino,
        "max_dd":              max_dd,
        "calmar":              calmar,
        "vol_ann":             vol_ann,
        "sharpe_se":           sharpe_se,
        "sharpe_ci_lo":        sharpe_ci_lo,
        "sharpe_ci_hi":        sharpe_ci_hi,
        "t_stat":              t_stat,
        "p_value_mean_return": p_value,
        "n_days":              n_days,
        "start_bal":           start_bal,
        "end_bal":             end_bal,
    }


def compute_mtrl(
    sharpe_annual: float,
    skewness: float = 0.0,
    excess_kurtosis: float = 0.0,
    confidence: float = 0.95,
) -> dict:
    """
    Minimum Track Record Length (Bailey & López de Prado, 2014).

    Wie viele Handelstage OOS-Live-Daten sind nötig, um den Edge
    mit Konfidenz `confidence` zu bestätigen?

    Args:
        sharpe_annual:   Annualisierter Sharpe der IS-Periode.
        skewness:        Schiefe der täglichen Returns.
        excess_kurtosis: Excess-Kurtosis der täglichen Returns.
        confidence:      Konfidenz-Level (Default 0.95 = 95 %).

    Returns:
        {"mtrl_days": float, "mtrl_months": float}
        Gibt inf zurück wenn Sharpe ≤ 0 oder nicht endlich.
    """
    if not np.isfinite(sharpe_annual) or sharpe_annual <= 0.0:
        return {"mtrl_days": float("inf"), "mtrl_months": float("inf")}

    z    = norm_ppf(confidence)
    sr_d = sharpe_annual / SQRT252

    # Bailey & López de Prado (2014) — Eq. 1
    # MTRL = z² × (1 - γ₃·SR_d + (γ₄ + 1)/4·SR_d²) / SR_d²
    factor = 1.0 - skewness * sr_d + (excess_kurtosis + 1.0) / 4.0 * sr_d ** 2
    factor = max(factor, 0.0)  # numerische Sicherheit bei extremen Inputs
    days   = float(z ** 2 * factor / sr_d ** 2)
    days   = max(1.0, days)
    return {"mtrl_days": days, "mtrl_months": days / 21.0}


def compute_portfolio_metrics(
    equity_curves: dict[str, np.ndarray],
    *,
    state_history:  list[tuple[str, object]] | None = None,
    n_trading_days: int = 0,
) -> dict:
    """
    Portfolio-weite Risiko-Kennzahlen aus Strategie-Equity-Kurven.

    Args:
        equity_curves:  {strategy_name: cumsum_pnl_array}
                        Jedes Array ist der kumulierte PnL der Strategie.
        state_history:  Liste von (date_label, RiskState) Übergängen aus
                        RiskStateMachine.state_history. Optional.
        n_trading_days: Gesamtanzahl der Handelstage für Heat-Block-% Berechnung.

    Returns:
        dict mit:
            portfolio_dd (float):          Max. Portfolio-Drawdown in %
            correlation_matrix (dict):     {(a,b): rho} — alle Strategie-Paare
            avg_correlation (float):       Durchschnitt aller paarweisen ρ
            diversification_score (float): 1 - avg_correlation (0=keine Diversif., 1=perfekt)
            heat_block_days (int):         Tage in BLOCK_ENTRIES oder KILL_SWITCH
            heat_block_pct (float):        Anteil der Handelstage in Block/Kill-State
            state_summary (dict):          {state_name: count} — Anzahl Übergänge pro State
    """
    from itertools import combinations

    result: dict = {
        "portfolio_dd":        0.0,
        "correlation_matrix":  {},
        "avg_correlation":     float("nan"),
        "diversification_score": float("nan"),
        "heat_block_days":     0,
        "heat_block_pct":      0.0,
        "state_summary":       {},
    }

    # ── Portfolio-Drawdown ────────────────────────────────────────────────────
    if equity_curves:
        min_len = min(len(v) for v in equity_curves.values())
        if min_len > 0:
            portfolio = sum(v[:min_len] for v in equity_curves.values())
            hwm       = np.maximum.accumulate(portfolio)
            dd_curve  = np.where(hwm > 0, (hwm - portfolio) / hwm, 0.0)
            result["portfolio_dd"] = float(np.max(dd_curve)) * 100.0

    # ── Korrelationsmatrix ────────────────────────────────────────────────────
    names = list(equity_curves.keys())
    if len(names) >= 2:
        corr_dict: dict[tuple[str, str], float] = {}
        for a, b in combinations(names, 2):
            arr_a = equity_curves[a]
            arr_b = equity_curves[b]
            n     = min(len(arr_a), len(arr_b))
            if n < 10:
                continue
            std_a = float(np.std(arr_a[:n], ddof=1))
            std_b = float(np.std(arr_b[:n], ddof=1))
            if std_a < 1e-10 or std_b < 1e-10:
                continue
            rho = float(np.corrcoef(arr_a[:n], arr_b[:n])[0, 1])
            corr_dict[(a, b)] = round(rho, 4)

        result["correlation_matrix"] = corr_dict
        if corr_dict:
            avg_corr = float(np.mean(list(corr_dict.values())))
            result["avg_correlation"]      = round(avg_corr, 4)
            result["diversification_score"] = round(1.0 - avg_corr, 4)

    # ── State Machine History ─────────────────────────────────────────────────
    if state_history:
        from src.risk.state import RiskState
        block_states = {RiskState.BLOCK_ENTRIES.value, RiskState.KILL_SWITCH.value}
        state_counts: dict[str, int] = {}
        block_count  = 0

        for _, state in state_history:
            name = state.value if hasattr(state, "value") else str(state)
            state_counts[name] = state_counts.get(name, 0) + 1
            if name in block_states:
                block_count += 1

        result["heat_block_days"] = block_count
        result["state_summary"]   = state_counts
        if n_trading_days > 0:
            result["heat_block_pct"] = round(block_count / n_trading_days, 4)

    return result