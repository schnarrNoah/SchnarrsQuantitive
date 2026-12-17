"""
BarStudy — Pre-Strategy Signal-Analyse.

Testet statistisch ob ein Signal einen positiven Erwartungswert hat,
BEVOR eine vollständige Strategie implementiert wird. Das verhindert
Overfitting an der Wurzel.

Zwei Analyse-Modi:

  study()     — Binäres Signal (bool-Bedingung): Forward-Return-Verteilung,
                t-Test, Win-Rate, IC und EV je Horizont. Optional segmentiert
                nach einer Spalte (z.B. "session", "volatility_regime").

  ic_decay()  — Kontinuierliches Signal (float-Expr): IC-Decay-Kurve über
                Horizonte. IC = corr(signal_t, return_{t→t+n}). Zeigt bei
                welchem n der Edge abklingt → natürlicher TP-Horizont.

Entscheidungsregel (Phase 2 der Methodologie):
  EV > 0  UND  t-Test p < 0.05  →  Edge existent, weiter zu MVP
  Sonst                          →  Hypothese verwerfen

Verwendung:
    from src.research.bar_study import BarStudy
    import polars as pl

    bs = BarStudy(df)

    # Binäre Bedingung
    result = bs.study(
        condition=pl.col("buy_vol") > pl.col("sell_vol") * 1.5,
        label="CVD-Imbalance > 1.5×",
        horizons=[1, 3, 5, 10, 20],
        segment_by="session",
    )
    BarStudy.print_report(result)

    # IC-Decay für kontinuierliches Signal
    ic = bs.ic_decay(
        signal=(pl.col("buy_vol") - pl.col("sell_vol"))
               / (pl.col("buy_vol") + pl.col("sell_vol")),
        label="Orderflow-Imbalance-Ratio",
    )
    BarStudy.print_ic_decay(ic)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from src.signals.builder import Condition

import numpy as np
import polars as pl

from src.core.math.stats import norm_cdf


# ── Datenstrukturen ──────────────────────────────────────────────────────────

@dataclass
class HorizonStats:
    """Statistiken für einen Forward-Horizont."""
    n_bars: int       # Horizont in Bars
    n: int            # Anzahl gültiger Occurrences
    mean_ret: float   # Mittlere Forward-Rendite (Dezimalzahl, z.B. 0.0012)
    std_ret: float    # Standardabweichung der Forward-Renditen
    t_stat: float     # t-Statistik (H₀: E[r] = 0)
    p_value: float    # Zweiseitiger p-Wert (Normalverteilungs-Approximation)
    win_rate: float   # Anteil positiver Forward-Returns
    ic: float         # Information Coefficient (Point-Biserial-Korrelation)
    ev_net_long: float = 0.0    # mean_ret − Roundtrip-Kosten
    ev_net_short: float = 0.0   # −mean_ret − Roundtrip-Kosten


@dataclass
class StudyResult:
    """Ergebnis einer binären Signal-Analyse."""
    label: str
    n_total: int                              # Gesamtzahl Bars im DataFrame
    n_signals: int                            # Bars wo Bedingung = True
    horizons: list[HorizonStats] = field(default_factory=list)
    segments: dict[str, list[HorizonStats]] = field(default_factory=dict)

    @property
    def signal_rate(self) -> float:
        return self.n_signals / self.n_total if self.n_total > 0 else 0.0

    def is_significant(self, horizon: int = 5, alpha: float = 0.05) -> bool:
        """True wenn EV > 0 und p < alpha für den angegebenen Horizont."""
        for h in self.horizons:
            if h.n_bars == horizon:
                return h.mean_ret > 0 and h.p_value < alpha
        return False

    def peak_net(self) -> "tuple[HorizonStats, str] | None":
        """(Stats, Richtung) am Horizont mit maximalem Netto-EV — None wenn überall n < 5."""
        best: tuple[HorizonStats, str, float] | None = None
        for h in self.horizons:
            if h.n < 5:
                continue
            for direction, ev in (("long", h.ev_net_long), ("short", h.ev_net_short)):
                if best is None or ev > best[2]:
                    best = (h, direction, ev)
        return (best[0], best[1]) if best else None


@dataclass
class ICDecayResult:
    """IC-Decay-Kurve für ein kontinuierliches Signal."""
    label: str
    n_total: int
    horizons: list[int]
    ic_values: list[float]
    t_stats: list[float]
    p_values: list[float]

    @property
    def peak_horizon(self) -> int:
        """Horizont mit maximalem |IC| — natürlicher TP-Horizont."""
        if not self.ic_values:
            return 0
        idx = int(np.argmax(np.abs(self.ic_values)))
        return self.horizons[idx]

    @property
    def peak_ic(self) -> float:
        if not self.ic_values:
            return 0.0
        idx = int(np.argmax(np.abs(self.ic_values)))
        return self.ic_values[idx]


# ── Condition-Unwrap ─────────────────────────────────────────────────────────

def _unwrap(condition):
    """Accept Condition (from src.signals.builder) or raw pl.Expr; return pl.Expr."""
    from src.signals.builder import Condition as _C
    if isinstance(condition, _C):
        return condition._expr
    if isinstance(condition, pl.Expr):
        return condition
    raise TypeError(
        f"Expected pl.Expr or Condition, got {type(condition).__name__}"
    )


# ── Kern-Klasse ──────────────────────────────────────────────────────────────

class BarStudy:
    """
    Pre-Strategy Signal-Analyse auf einem OHLCV DataFrame.

    Args:
        df:         OHLCV DataFrame (muss Spalte 'c' oder price_col enthalten).
        price_col:  Preisspalte für Forward-Return-Berechnung (default: 'c').
    """

    def __init__(self, df: pl.DataFrame, price_col: str = "c"):
        if price_col not in df.columns:
            raise ValueError(f"Spalte '{price_col}' nicht im DataFrame gefunden.")
        self._df        = df
        self._price_col = price_col
        self._prices    = df[price_col].cast(pl.Float64).to_numpy()

    # ── Binäres Signal ────────────────────────────────────────────────────────

    def study(
        self,
        condition,  # pl.Expr | Condition
        label: str = "Signal",
        horizons: Sequence[int] = (1, 3, 5, 10, 20),
        segment_by: str | None = None,
        roundtrip_cost: float = 0.0,
    ) -> StudyResult:
        """
        Analysiert ein binäres Signal auf statistischen Forward-Return-Edge.

        Args:
            condition:   Boolean-Polars-Ausdruck oder Condition-Objekt.
                         Wird gegen den internen DataFrame ausgewertet.
                         Nulls werden als False behandelt.
            label:       Beschreibungstext für die Ausgabe.
            horizons:    Horizonte in Bars. Empfehlung: [1, 3, 5, 10, 20].
            segment_by:  Spaltenname für Segment-Analyse, z.B. "session".
                         Die Spalte muss im DataFrame vorhanden sein.
            roundtrip_cost: Transaktionskosten als Dezimalzahl (z.B. 0.001 für 0.1%).

        Returns:
            StudyResult mit Statistiken je Horizont (und optional je Segment).
        """
        expr = _unwrap(condition)
        mask = self._eval_condition(expr)
        result = StudyResult(
            label=label,
            n_total=len(self._prices),
            n_signals=int(mask.sum()),
            horizons=self._compute_horizons(mask, list(horizons), roundtrip_cost),
        )

        if segment_by and segment_by in self._df.columns:
            seg_series = self._df[segment_by]
            unique_vals = seg_series.drop_nulls().unique().sort().to_list()
            for val in unique_vals:
                seg_mask = mask & (seg_series == val).fill_null(False).to_numpy()
                if int(seg_mask.sum()) >= 5:
                    result.segments[str(val)] = self._compute_horizons(
                        seg_mask, list(horizons), roundtrip_cost
                    )

        return result

    def forward_returns(self, condition, *, horizon: int) -> np.ndarray:
        """Brutto-Forward-Returns (Long-Sicht) aller Signal-Occurrences."""
        mask    = self._eval_condition(_unwrap(condition))
        indices = np.where(mask)[0]
        valid   = indices[indices + horizon < len(self._prices)]
        return (self._prices[valid + horizon] - self._prices[valid]) / self._prices[valid]

    # ── Kontinuierliches Signal ───────────────────────────────────────────────

    def ic_decay(
        self,
        signal: pl.Expr,
        label: str = "Signal",
        horizons: Sequence[int] | None = None,
    ) -> ICDecayResult:
        """
        Berechnet die IC-Decay-Kurve für ein kontinuierliches Signal.

        IC = corr(signal_t, forward_return_{t→t+n})

        IC > 0.03 ist in Intraday statistisch bedeutsam.
        Der Horizont mit maximalem |IC| ist der natürliche TP-Horizont.

        Args:
            signal:   Float-Polars-Ausdruck (z.B. Z-Score, Imbalance-Ratio).
                      Nulls/NaN werden automatisch herausgefiltert.
            label:    Beschreibungstext.
            horizons: Liste von Horizonten. Default: 1..20.

        Returns:
            ICDecayResult mit IC, t-Stat und p-Wert je Horizont.
        """
        horizons_list = list(horizons) if horizons is not None else list(range(1, 21))
        sig_arr = self._eval_float(signal)

        ic_vals, t_stats, p_vals = [], [], []
        n = len(self._prices)

        for h in horizons_list:
            if h >= n:
                ic_vals.append(0.0); t_stats.append(0.0); p_vals.append(1.0)
                continue

            s   = sig_arr[:n - h]
            fwd = (self._prices[h:] - self._prices[:n - h]) / self._prices[:n - h]

            valid = np.isfinite(s) & np.isfinite(fwd)
            sv, fv = s[valid], fwd[valid]
            nv = len(sv)

            if nv < 10:
                ic_vals.append(0.0); t_stats.append(0.0); p_vals.append(1.0)
                continue

            ic  = float(np.corrcoef(sv, fv)[0, 1])
            denom = max(1e-12, 1.0 - ic ** 2)
            t   = ic * math.sqrt(nv - 2) / math.sqrt(denom)
            p   = 2.0 * (1.0 - norm_cdf(abs(t)))

            ic_vals.append(ic)
            t_stats.append(t)
            p_vals.append(p)

        return ICDecayResult(
            label=label,
            n_total=n,
            horizons=horizons_list,
            ic_values=ic_vals,
            t_stats=t_stats,
            p_values=p_vals,
        )

    # ── Interne Helpers ───────────────────────────────────────────────────────

    def _eval_condition(self, condition: pl.Expr) -> np.ndarray:
        ser = self._df.select(condition.alias("_cond"))["_cond"]
        if len(ser) == 1:
            val = bool(ser[0]) if ser[0] is not None else False
            return np.full(len(self._df), val, dtype=bool)
        return ser.fill_null(False).to_numpy().astype(bool)

    def _eval_float(self, expr: pl.Expr) -> np.ndarray:
        ser = self._df.select(expr.cast(pl.Float64).alias("_sig"))["_sig"]
        return ser.to_numpy().astype(np.float64)

    def _compute_horizons(self, mask: np.ndarray, horizons: list[int], roundtrip_cost: float = 0.0) -> list[HorizonStats]:
        indices = np.where(mask)[0]
        n_total = len(self._prices)
        stats   = []

        for h in horizons:
            # Forward-Returns für Signal-Occurrences
            valid_idx = indices[indices + h < n_total]
            nv        = len(valid_idx)

            if nv < 5:
                stats.append(HorizonStats(
                    n_bars=h, n=nv,
                    mean_ret=0.0, std_ret=0.0,
                    t_stat=0.0, p_value=1.0,
                    win_rate=0.0, ic=0.0,
                    ev_net_long=-roundtrip_cost, ev_net_short=-roundtrip_cost,
                ))
                continue

            fwd      = (self._prices[valid_idx + h] - self._prices[valid_idx]) \
                       / self._prices[valid_idx]
            mean_r   = float(np.mean(fwd))
            std_r    = float(np.std(fwd, ddof=1)) if nv > 1 else 0.0
            t_stat   = (mean_r / (std_r / math.sqrt(nv))) if std_r > 0.0 else 0.0
            p_value  = 2.0 * (1.0 - norm_cdf(abs(t_stat)))
            win_rate = float(np.mean(fwd > 0.0))

            # Point-Biserial IC: alle Bars (Signal=1/0) vs. Forward-Return
            all_sig = mask[:n_total - h].astype(np.float64)
            all_fwd = (self._prices[h:] - self._prices[:n_total - h]) \
                      / self._prices[:n_total - h]
            ok      = np.isfinite(all_fwd)
            ic = float(np.corrcoef(all_sig[ok], all_fwd[ok])[0, 1]) if ok.sum() > 10 else 0.0

            stats.append(HorizonStats(
                n_bars=h, n=nv,
                mean_ret=mean_r, std_ret=std_r,
                t_stat=t_stat, p_value=p_value,
                win_rate=win_rate, ic=ic,
                ev_net_long=mean_r - roundtrip_cost, ev_net_short=-mean_r - roundtrip_cost,
            ))
        return stats

    # ── Ausgabe ───────────────────────────────────────────────────────────────

    @staticmethod
    def print_report(result: StudyResult) -> None:
        """Gibt StudyResult formatiert auf der Konsole aus."""
        print("\n" + "═" * 74)
        print(f"  BAR STUDY  ·  {result.label}")
        print(
            f"  Bars: {result.n_total:,}  ·  "
            f"Signals: {result.n_signals:,} ({result.signal_rate:.2%})"
        )
        print("═" * 74)
        _print_horizon_table("Gesamt", result.horizons)
        for seg_name, seg_stats in sorted(result.segments.items()):
            _print_horizon_table(f"Segment: {seg_name}", seg_stats)
        print("═" * 74 + "\n")

    @staticmethod
    def print_ic_decay(result: ICDecayResult) -> None:
        """Gibt die IC-Decay-Kurve formatiert aus."""
        print("\n" + "═" * 68)
        print(f"  IC-DECAY  ·  {result.label}")
        print(
            f"  Bars: {result.n_total:,}  ·  "
            f"Peak IC {result.peak_ic:+.4f} bei n={result.peak_horizon}"
        )
        print("═" * 68)
        print(f"  {'n':>4}  {'IC':>8}  {'t-Stat':>8}  {'p-Wert':>8}  Sig  Verlauf")
        print(f"  {'·'*4}  {'·'*8}  {'·'*8}  {'·'*8}  {'·'*3}  {'·'*20}")

        max_abs = max((abs(v) for v in result.ic_values), default=1e-9)
        for n, ic, t, p in zip(
            result.horizons, result.ic_values, result.t_stats, result.p_values
        ):
            sig  = "***" if p < 0.001 else ("** " if p < 0.01 else (" * " if p < 0.05 else "   "))
            bar  = "█" * max(0, int(abs(ic) / max(max_abs, 1e-9) * 20))
            sign = "+" if ic >= 0 else ""
            print(f"  {n:>4}  {sign}{ic:>7.4f}  {t:>+8.3f}  {p:>8.4f}  {sig}  {bar}")

        print("═" * 68 + "\n")


# ── Interne Ausgabe-Helpers ───────────────────────────────────────────────────

def _print_horizon_table(title: str, stats: list[HorizonStats]) -> None:
    print(f"\n  {title}")
    print(f"  {'─' * 70}")
    print(f"  {'n':>4}  {'Occur':>5}  {'EV%':>8}  {'Std%':>8}  {'t':>7}  {'p':>8}  {'WR':>6}  {'IC':>7}  Sig")
    print(f"  {'·'*4}  {'·'*5}  {'·'*8}  {'·'*8}  {'·'*7}  {'·'*8}  {'·'*6}  {'·'*7}  {'·'*3}")
    for s in stats:
        sig = "***" if s.p_value < 0.001 else ("** " if s.p_value < 0.01 else (" * " if s.p_value < 0.05 else "   "))
        print(
            f"  {s.n_bars:>4}  {s.n:>5}  "
            f"{s.mean_ret * 100:>+8.4f}  "
            f"{s.std_ret * 100:>8.4f}  "
            f"{s.t_stat:>+7.3f}  "
            f"{s.p_value:>8.4f}  "
            f"{s.win_rate:>5.1%}  "
            f"{s.ic:>+7.4f}  "
            f"{sig}"
        )


# ── Convenience-Wrapper ───────────────────────────────────────────────────────

def quick_study(
    df: pl.DataFrame,
    condition: pl.Expr | Condition,
    label: str = "Signal",
    horizons: Sequence[int] = (1, 3, 5, 10, 20),
    price_col: str = "c",
    segment_by: str | None = None,
    print_result: bool = True,
) -> StudyResult:
    """
    One-Shot Convenience-Wrapper für schnelle Hypothesentests.

    Beispiel:
        from src.research.bar_study import quick_study
        result = quick_study(df, pl.col("buy_vol") > pl.col("sell_vol") * 2,
                             label="Strong Bull Delta", horizons=[1, 5, 10])
    """
    bs = BarStudy(df, price_col=price_col)
    result = bs.study(condition, label=label, horizons=horizons, segment_by=segment_by)
    if print_result:
        BarStudy.print_report(result)
    return result
