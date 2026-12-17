"""
kelly.py — Kelly Criterion Position Sizing

Kelly Criterion (diskrete Variante für Trading):

    f* = (p × b − q) / b

    p = Gewinn-Wahrscheinlichkeit (Win Rate)
    b = Gewinn/Verlust-Verhältnis  (Avg Win / Avg Loss)
    q = 1 − p  (Verlust-Wahrscheinlichkeit)

f* ist die optimale Fraktion des Kapitals die pro Trade riskiert werden soll.
Mathematisch maximiert f* das logarithmische Wachstum — d.h. die geometrische
Equity-Kurve im Erwartungswert.

Praktische Empfehlungen:
    fraction=0.5  — Half-Kelly    (empfohlen, balanciert Growth vs. Drawdown)
    fraction=0.25 — Quarter-Kelly (konservativ, für neue Strategien)
    fraction=1.0  — Full-Kelly    (maximal aggressiv, theoretisch optimal aber
                                   in der Praxis zu hohe Drawdowns)

Sicherheits-Bounds:
    min_f=0.005  — mindestens 0.5% risikieren (Signifikanz-Floor)
    max_f=0.25   — maximal 25% risikieren, selbst bei extremem Edge
    min_trades=30 — mind. 30 Trades für reliable Schätzung

WFO-Integration:
    Nach dem IS-Lauf eines Splits: KellySizer.compute(strat.trade_log)
    → gibt optimale risk_percent für den OOS-Lauf zurück.
    → None wenn nicht genug Trades → Fallback auf feste risk_percent.
"""
from __future__ import annotations


import numpy as np
import polars as pl


# ── Kern-Funktion ──────────────────────────────────────────────────────────────

def compute_kelly(
    trade_log: pl.DataFrame | None,
    *,
    fraction: float = 0.5,
    min_trades: int = 30,
    max_f: float = 0.25,
    min_f: float = 0.005,
) -> float | None:
    """
    Berechnet Kelly-optimale risk_percent aus dem Trade-Log.

    Verwendet Win Rate (p) und Win/Loss-Ratio (b) aus dem Trade-Log.
    Die Formel ist skalenunabhängig — absolute PnL-Dollar oder R-Multiples
    liefern dasselbe b-Verhältnis.

    Args:
        trade_log:  Polars DataFrame mit "pnl"-Spalte (aus BaseStrategy.trade_log)
        fraction:   Kelly-Fraktion (1.0=Full, 0.5=Half, 0.25=Quarter)
        min_trades: Mindest-Trades für reliable Schätzung
        max_f:      Maximale risk_percent (Safety-Cap)
        min_f:      Minimale risk_percent (Floor)

    Returns:
        float:  Kelly-optimale risk_percent in [min_f, max_f]
        None:   Nicht genug Trades oder negativer Edge (nicht traden)
    """
    if trade_log is None or trade_log.height < min_trades:
        return None

    pnl  = trade_log["pnl"].to_numpy()
    wins = pnl[pnl > 0]
    loss = pnl[pnl < 0]

    if len(wins) == 0 or len(loss) == 0:
        return None

    p = len(wins) / len(pnl)
    q = 1.0 - p
    b = float(np.mean(wins)) / float(np.mean(np.abs(loss)))

    if b < 1e-10:
        return None

    f_star = (p * b - q) / b   # Kelly-Formel

    if f_star <= 0:
        return None             # negativer Edge — kein Trade

    return float(np.clip(f_star * fraction, min_f, max_f))


# ── KellySizer ────────────────────────────────────────────────────────────────

class KellySizer:
    """
    Position-Sizer basierend auf Kelly Criterion.

    Konfigurierbar über fraction (default 0.5 = Half-Kelly).
    Gibt None zurück wenn nicht genug Trades — Fallback auf fixed risk_percent.

    Typische Verwendung im WFO:
        sizer     = KellySizer(fraction=0.5)
        kelly_f   = sizer.compute(is_trade_log)
        oos_risk  = kelly_f or strat.risk_percent    # Fallback

    Args:
        fraction:   Kelly-Fraktion 0 < f ≤ 1.0 (Default 0.5 = Half-Kelly)
        min_trades: Mind.-Anzahl Trades für reliable Schätzung (Default 30)
        max_f:      Maximale risk_percent Safety-Cap (Default 0.25 = 25%)
        min_f:      Minimale risk_percent Floor (Default 0.005 = 0.5%)
    """

    def __init__(
        self,
        *,
        fraction: float = 0.5,
        min_trades: int = 30,
        max_f: float = 0.25,
        min_f: float = 0.005,
    ):
        if not 0 < fraction <= 1.0:
            raise ValueError(f"fraction muss in (0, 1] liegen, got {fraction}")
        if min_f >= max_f:
            raise ValueError(f"min_f ({min_f}) muss kleiner als max_f ({max_f}) sein")
        if min_trades < 1:
            raise ValueError(f"min_trades muss >= 1 sein, got {min_trades}")

        self.fraction   = fraction
        self.min_trades = min_trades
        self.max_f      = max_f
        self.min_f      = min_f

    def compute(self, trade_log: pl.DataFrame | None) -> float | None:
        """
        Berechnet Kelly-optimale risk_percent.

        Returns None wenn nicht genug Trades oder negativer Edge.
        """
        return compute_kelly(
            trade_log,
            fraction=self.fraction,
            min_trades=self.min_trades,
            max_f=self.max_f,
            min_f=self.min_f,
        )

    def describe(self, trade_log: pl.DataFrame | None) -> dict:
        """
        Gibt vollständige Kelly-Statistiken zurück — nützlich für Notebooks
        und das Dashboard.

        Returns:
            dict mit: n_trades, win_rate, avg_win, avg_loss, win_loss_ratio,
                      f_star, recommended, fraction_label, active
        """
        if trade_log is None or trade_log.height == 0:
            return {"active": False, "n_trades": 0}

        pnl  = trade_log["pnl"].to_numpy()
        n    = len(pnl)
        wins = pnl[pnl > 0]
        loss = pnl[pnl < 0]

        if len(wins) == 0 or len(loss) == 0:
            return {"active": False, "n_trades": n, "win_rate": len(wins) / n}

        p       = len(wins) / n
        q       = 1.0 - p
        avg_win = float(np.mean(wins))
        avg_loss= float(np.mean(np.abs(loss)))
        b       = avg_win / avg_loss if avg_loss > 1e-10 else float("inf")

        if b < float("inf"):
            f_star = (p * b - q) / b
        else:
            f_star = p

        if f_star > 0:
            recommended = float(np.clip(f_star * self.fraction, self.min_f, self.max_f))
        else:
            recommended = None

        enough = n >= self.min_trades and recommended is not None

        return {
            "active":         enough,
            "n_trades":       n,
            "win_rate":       round(p, 4),
            "avg_win":        round(avg_win, 2),
            "avg_loss":       round(avg_loss, 2),
            "win_loss_ratio": round(b, 4),
            "f_star":         round(f_star, 4),
            "recommended":    round(recommended, 4) if recommended else None,
            "fraction_label": f"{self.fraction:.0%}-Kelly",
        }
