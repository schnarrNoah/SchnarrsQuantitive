from __future__ import annotations

import math

import numpy as np
import polars as pl

from src.core.math_utils import SQRT252

# Fadenkreuz-Settings — in alle Chart-Layouts eingebunden
_SPIKE = dict(
    showspikes=True,
    spikemode="across",
    spikesnap="cursor",
    spikecolor="#2e3848",
    spikethickness=1,
    spikedash="solid",
)

# Ordered finest→coarsest: (label, minutes_per_bar)
_TF_ORDER = [
    ("1m",   1),
    ("5m",   5),
    ("10m",  10),
    ("15m",  15),
    ("30m",  30),
    ("1h",   60),
    ("4h",   240),
    ("1d",   1440),
]

def _pick_tf(n_bars: int) -> tuple[str, int]:
    """Pick the finest TF that still looks good for n_bars visible candles."""
    if n_bars <= 300:  return "1m",   1
    if n_bars <= 500:  return "5m",   5
    if n_bars <= 800:  return "10m",  10
    if n_bars <= 1200: return "15m",  15
    if n_bars <= 1600: return "30m",  30
    if n_bars <= 2000: return "1h",   60
    if n_bars <= 2500: return "4h",   240
    return "1d", 1440


def compute_metrics(df: pl.DataFrame, pnl_col: str) -> dict:
    """
    Berechnet alle Risiko- und Rendite-Kennzahlen aus der PnL-Kurve.
    Basis: tägliche Returns (vermeidet künstliche Sharpe-Inflation durch
    Null-Rückgabe-Perioden ohne offene Trades in 1-Minuten-Daten).
    """
    daily = (
        df.filter(pl.col(pnl_col).is_not_null())
        .with_columns(pl.col("t").dt.date().alias("_date"))
        .group_by("_date")
        .agg(pl.col(pnl_col).last().alias("close"))
        .sort("_date")
    )

    vals = daily["close"].to_numpy()
    if len(vals) < 3:
        return {}

    daily_returns = np.diff(vals) / vals[:-1]
    daily_returns = daily_returns[np.isfinite(daily_returns)]
    if len(daily_returns) == 0:
        return {}

    start_bal  = float(df.filter(pl.col(pnl_col).is_not_null())[pnl_col].item(0))
    end_bal    = vals[-1]
    n_days     = len(vals)
    net_profit = end_bal - start_bal
    roi        = (net_profit / start_bal) * 100 if start_bal != 0 else 0
    ann        = SQRT252

    mean_r = np.mean(daily_returns)
    std_r  = np.std(daily_returns, ddof=1)

    sharpe      = (mean_r / std_r * ann) if std_r > 0 else 0.0
    sharpe_d    = sharpe / ann                             # täglicher Sharpe
    sharpe_se   = np.sqrt((1 + 0.5 * sharpe_d**2) / n_days) * ann if n_days > 1 else 0.0
    sharpe_ci_lo = sharpe - 1.96 * sharpe_se
    sharpe_ci_hi = sharpe + 1.96 * sharpe_se
    downside = daily_returns[daily_returns < 0]
    std_down = np.std(downside, ddof=1) if len(downside) > 1 else 0.0
    sortino  = (mean_r / std_down * ann) if std_down > 0 else 0.0

    pnl_vals = df.filter(pl.col(pnl_col).is_not_null())[pnl_col].to_numpy()
    peak     = np.maximum.accumulate(pnl_vals)
    dd_curve = (peak - pnl_vals) / np.where(peak == 0, 1, peak)
    max_dd   = float(np.max(dd_curve)) * 100

    ann_roi  = roi * (252 / n_days) if n_days > 0 else 0
    calmar   = (ann_roi / max_dd) if max_dd > 0 else 0.0
    vol_ann  = std_r * ann * 100

    best_day  = float(np.max(daily_returns)) * 100
    worst_day = float(np.min(daily_returns)) * 100

    pos_days    = int(np.sum(daily_returns > 0))
    neg_days    = int(np.sum(daily_returns < 0))
    day_winrate = (pos_days / (pos_days + neg_days) * 100) if (pos_days + neg_days) > 0 else 0

    return {
        "net_profit": net_profit, "roi": roi,
        "sharpe": sharpe, "sortino": sortino,
        "max_dd": max_dd, "calmar": calmar, "vol_ann": vol_ann,
        "sharpe_se": sharpe_se, "sharpe_ci_lo": sharpe_ci_lo, "sharpe_ci_hi": sharpe_ci_hi,
        "best_day": best_day, "worst_day": worst_day,
        "day_winrate": day_winrate, "n_days": n_days,
        "start_bal": start_bal, "end_bal": end_bal,
        # t-Test: H₀: E[r] = 0
        "t_stat":              (mean_r * len(daily_returns) ** 0.5 / std_r) if std_r > 0 else 0.0,
        "p_value_mean_return": math.erfc(abs(mean_r * len(daily_returns) ** 0.5 / std_r) * 0.7071067811865476) if std_r > 0 else 1.0,
    }


def compute_trade_metrics(tl) -> dict:
    """Win Rate, PF, Expectancy, Breakeven WR und mehr aus dem Trade-Log."""
    if tl is None or (hasattr(tl, "is_empty") and tl.is_empty()):
        return {}
    wins   = tl.filter(pl.col("pnl") > 0)
    losses = tl.filter(pl.col("pnl") <= 0)
    n      = tl.height
    nw     = wins.height
    nl     = losses.height
    if n == 0:
        return {}
    wr      = nw / n
    avg_win = float(wins["pnl"].mean()   or 0) if nw > 0 else 0.0
    avg_los = abs(float(losses["pnl"].mean() or 0)) if nl > 0 else 0.0
    pf      = (wr * avg_win) / ((1 - wr) * avg_los) if (1 - wr) * avg_los > 0 else 0.0
    exp_val = wr * avg_win - (1 - wr) * avg_los
    be_wr   = avg_los / (avg_win + avg_los) if (avg_win + avg_los) > 0 else 0.5

    # Max konsekutive Verluste
    pnl_arr = tl.sort("entry_idx")["pnl"].to_numpy()
    max_streak = cur = 0
    for p in pnl_arr:
        if p <= 0:
            cur += 1
            max_streak = max(max_streak, cur)
        else:
            cur = 0

    # Exit-Reason-Counts
    exit_counts: dict[int, int] = {}
    for reason in tl["exit_reason"].unique().to_list():
        exit_counts[int(reason)] = int(tl.filter(pl.col("exit_reason") == reason).height)

    payoff_ratio = (avg_win / avg_los) if avg_los > 0 else 0.0

    return {
        "win_rate":        wr,
        "avg_win":         avg_win,
        "avg_loss":        avg_los,
        "payoff_ratio":    payoff_ratio,
        "profit_factor":   pf,
        "expectancy":      exp_val,
        "breakeven_wr":    be_wr,
        "max_loss_streak": max_streak,
        "exit_counts":     exit_counts,
    }