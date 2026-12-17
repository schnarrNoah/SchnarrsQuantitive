"""
scalping.py — RiskLayer: Pre-computed bar-level management signals

Sitzt zwischen generate_signals() und jit_simulator().
Liest Indikatoren direkt aus dem DataFrame (atr, rsi, buy_vol, sell_vol).
Produziert Trigger-Arrays die der JIT als einfache Lookups verwendet.

Alle Logik liegt hier in Python/NumPy — der JIT bleibt ein reiner Execution-Engine.
"""

from __future__ import annotations

import numpy as np


class ScalpingConfig:
    """
    Hält alle Scalping-Risk-Parameter die via RiskManager gesetzt werden.

    Unterteilt in:
      - RiskLayer-Parameter  (werden pre-computed, nicht direkt an JIT)
      - JIT-Skalare           (werden direkt von RiskManager.build_sim_params()
                               gelesen und in SimParams.tp2_r_long/short,
                               absorption_ratio/absorption_max_bars übernommen)
    """

    __slots__ = (
        # RiskLayer-Parameter
        "velocity_atr_fraction",
        "velocity_exit_bars",
        "tp_extend_rsi_long_max",
        "tp_extend_rsi_short_min",
        "tp_extend_absorption_ratio",
        # JIT-Skalare
        "tp2_r",
        "absorption_ratio",
        "absorption_max_bars",
    )

    def __init__(self) -> None:
        self.velocity_atr_fraction:      float = 0.0
        self.velocity_exit_bars:         int   = 0
        self.tp_extend_rsi_long_max:     float = 0.0
        self.tp_extend_rsi_short_min:    float = 0.0
        self.tp_extend_absorption_ratio: float = 0.0
        self.tp2_r:                      float = 0.0
        self.absorption_ratio:           float = 0.0
        self.absorption_max_bars:        int   = 0

    @property
    def active(self) -> bool:
        return (
            self.velocity_exit_bars > 0
            or self.tp2_r > 0.0
            or self.absorption_ratio > 0.0
        )


class RiskLayer:
    """
    Pre-kompiliert bar-level Management-Trigger aus Indikatordaten.

    Wird von RiskManager.build_sim_params(df, ...) aufgerufen.
    Liest aus df-Spalten: atr, rsi, buy_vol, sell_vol (falls vorhanden).
    Fehlt eine Spalte → entsprechende Trigger bleiben deaktiviert (alle False).

    Returns (via compute()):
        velocity_stall          bool[n]  — True = Momentum stagniert → Fast-Exit
        tp_extend_trigger_long  bool[n]  — True = TP auf TP2 erweitern (Long)
        tp_extend_trigger_short bool[n]  — True = TP auf TP2 erweitern (Short)
    """

    def __init__(self, config: ScalpingConfig) -> None:
        self.config = config

    def compute(self, df) -> dict:
        n   = len(df)
        cfg = self.config

        velocity_stall    = np.zeros(n, dtype=np.bool_)
        trigger_long      = np.zeros(n, dtype=np.bool_)
        trigger_short     = np.zeros(n, dtype=np.bool_)

        # ── Velocity Stall ────────────────────────────────────────────────────
        if cfg.velocity_exit_bars > 0 and cfg.velocity_atr_fraction > 0.0:
            if "atr" in df.columns:
                atr   = df["atr"].to_numpy().astype(np.float64)
                close = df["c"].to_numpy().astype(np.float64)
                velocity_stall = _compute_velocity_stall(
                    close, atr,
                    fraction=cfg.velocity_atr_fraction,
                    bars=cfg.velocity_exit_bars,
                )

        # ── TP-Extend Trigger ─────────────────────────────────────────────────
        if cfg.tp2_r > 0.0:
            rsi      = df["rsi"].to_numpy().astype(np.float64)      if "rsi"      in df.columns else None
            buy_vol  = df["buy_vol"].to_numpy().astype(np.float64)  if "buy_vol"  in df.columns else None
            sell_vol = df["sell_vol"].to_numpy().astype(np.float64) if "sell_vol" in df.columns else None

            trigger_long, trigger_short = _compute_tp_extend_triggers(
                n,
                rsi=rsi,
                buy_vol=buy_vol,
                sell_vol=sell_vol,
                rsi_long_max=cfg.tp_extend_rsi_long_max,
                rsi_short_min=cfg.tp_extend_rsi_short_min,
                absorption_ratio=cfg.tp_extend_absorption_ratio,
            )

        return {
            "velocity_stall":          velocity_stall,
            "tp_extend_trigger_long":  trigger_long,
            "tp_extend_trigger_short": trigger_short,
        }


# ── Hilfsfunktionen ───────────────────────────────────────────────────────────

def _compute_velocity_stall(
    close:    np.ndarray,
    atr:      np.ndarray,
    *,
    fraction: float,
    bars:     int,
) -> np.ndarray:
    """
    True an Bar i wenn alle letzten N Bars eine price velocity < fraction×ATR hatten.

    velocity[i] = |close[i] - close[i-1]| / atr[i]
    stall[i]    = all(velocity[i-N+1 : i+1] < fraction)
    """
    n = len(close)
    safe_atr = np.where(atr > 0, atr, 1.0)
    velocity  = np.zeros(n)
    velocity[1:] = np.abs(np.diff(close)) / safe_atr[1:]

    if bars >= n:
        return np.zeros(n, dtype=np.bool_)

    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(velocity, bars)      # shape (n - bars + 1, bars)
    stall   = np.zeros(n, dtype=np.bool_)
    # velocity[0]=0 ist immer undefined (kein prior bar) — erstes Fenster überspringen.
    # AND-Logik: alle Bars im Fenster müssen langsam sein → max() < fraction.
    stall[bars:] = windows[1:].max(axis=1) < fraction
    return stall


def _compute_tp_extend_triggers(
    n:                int,
    *,
    rsi:              np.ndarray | None,
    buy_vol:          np.ndarray | None,
    sell_vol:         np.ndarray | None,
    rsi_long_max:     float,
    rsi_short_min:    float,
    absorption_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Berechnet separate Trigger-Arrays für Long- und Short-Trades.

    Alle konfigurierten Bedingungen werden AND-verknüpft.
    Nicht konfigurierte Bedingungen (= 0.0) werden ignoriert.

    Long-Trigger:
        RSI < rsi_long_max  (Momentum noch vorhanden)
        buy_vol dominant     (Käufer absorbieren Verkäufer)

    Short-Trigger:
        RSI > rsi_short_min (Momentum noch vorhanden)
        sell_vol dominant    (Verkäufer absorbieren Käufer)
    """
    trigger_long  = np.ones(n, dtype=np.bool_)
    trigger_short = np.ones(n, dtype=np.bool_)

    if rsi is not None:
        if rsi_long_max > 0.0:
            trigger_long  &= rsi < rsi_long_max
        if rsi_short_min > 0.0:
            trigger_short &= rsi > rsi_short_min

    if buy_vol is not None and sell_vol is not None and absorption_ratio > 0.0:
        total     = (buy_vol + sell_vol).clip(1e-10)
        threshold = absorption_ratio / (1.0 + absorption_ratio)
        trigger_long  &= (buy_vol  / total) > threshold
        trigger_short &= (sell_vol / total) > threshold

    return trigger_long, trigger_short
