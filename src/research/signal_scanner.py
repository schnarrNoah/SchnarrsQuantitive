"""
SignalScanner v2 — testet CandidateSpecs gegen einen DataFrame.

Pipeline pro Kandidat: L4-Ausdruck evaluieren → FeatureDeps auflösen (einmal,
über alle Kandidaten) → Netto-EV je Richtung/Horizont → Peak-Horizont wählen →
Block-Bootstrap-p am Peak → Zeitsplit-Stabilität → BH-FDR über den Sweep.

PASS = Netto-EV > 0 UND p_BH < α UND Split-stabil.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Iterable, Sequence

import numpy as np
import polars as pl

from src.config.config import ENTRY_FEE_RATE, EXIT_FEE_RATE, SLIPPAGE
from src.core.math.bootstrap import block_bootstrap_mean_test
from src.research.bar_study import BarStudy, StudyResult
from src.research.signal_templates import (
    CandidateSpec,
    TemplateError,
    evaluate_expression,
    resolve_feature_deps,
)

DEFAULT_ROUNDTRIP_COST = ENTRY_FEE_RATE + EXIT_FEE_RATE + 2 * SLIPPAGE

_MIN_HALF_ROWS = 50   # unterhalb: Split-Prüfung entfällt (gilt als stabil)


# ── BH-FDR (unverändert aus v1) ──────────────────────────────────────────────

def _bh_correct(p_values: list[float], alpha: float) -> list[float]:
    """Benjamini-Hochberg FDR-adjusted p-values, same order as input."""
    n = len(p_values)
    if n == 0:
        return []
    arr = np.asarray(p_values, dtype=float)
    order = np.argsort(arr)
    ranked = arr[order]
    adjusted = np.minimum.accumulate(
        (ranked * n / np.arange(1, n + 1))[::-1]
    )[::-1]
    out = np.empty(n)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out.tolist()


# ── Ergebnis ─────────────────────────────────────────────────────────────────

@dataclass
class ScanResult:
    label:        str
    group:        str
    expr_text:    str
    template:     str
    params:       dict
    direction:    str = "long"
    peak_horizon: int = 0
    ev_net:       float = 0.0
    split_halves: list = field(default_factory=list)
    split_stable: bool = False
    study_result: "StudyResult | None" = None
    p_raw:        float = 1.0
    p_corrected:  float = 1.0
    passed:       bool = False
    fail_reason:  str = ""


# ── Scanner ──────────────────────────────────────────────────────────────────

class SignalScanner:
    def __init__(
        self,
        df: pl.DataFrame,
        *,
        candidates: Sequence[CandidateSpec],
        combine: int = 1,
        alpha: float = 0.05,
        horizons: Iterable[int] = (1, 3, 5, 10, 20),
        roundtrip_cost: "float | None" = None,
        n_resamples: int = 2000,
        seed: "int | None" = None,
    ):
        if combine not in (1, 2):
            raise ValueError("combine must be 1 or 2")
        self._df          = df
        self._candidates  = list(candidates)
        self._combine     = combine
        self._alpha       = float(alpha)
        self._horizons    = list(horizons)
        self._cost        = (DEFAULT_ROUNDTRIP_COST if roundtrip_cost is None
                             else float(roundtrip_cost))
        self._n_resamples = int(n_resamples)
        self._seed        = seed
        self._results: list[ScanResult] = []

    # ── interne Schritte ─────────────────────────────────────────────────────

    def _evaluate_candidates(self):
        """Alle Ausdrücke evaluieren; Fehler werden zu FAIL-Results."""
        evaluated, failed = [], []
        for cand in self._candidates:
            try:
                evaluated.append((cand, evaluate_expression(cand.expr_text)))
            except TemplateError as exc:
                failed.append(ScanResult(
                    label=cand.label, group=cand.group,
                    expr_text=cand.expr_text, template=cand.template,
                    params=dict(cand.params),
                    fail_reason=f"eval-error: {exc}",
                ))
        return evaluated, failed

    def _pairs(self, evaluated):
        if self._combine == 1:
            return [(entry,) for entry in evaluated]
        pairs = []
        for a, b in product(evaluated, evaluated):
            if a[0].label >= b[0].label:      # Eindeutigkeit
                continue
            if a[0].group == b[0].group:      # nur Cross-Group
                continue
            pairs.append((a, b))
        return pairs

    def _study_candidate(self, result, cond, study_full, study_h1, study_h2):
        """Füllt result mit EV/Richtung/Split/Bootstrap-p. Gibt True zurück wenn testbar."""
        sr = study_full.study(cond, label=result.label,
                              horizons=self._horizons,
                              roundtrip_cost=self._cost)
        result.study_result = sr

        peak = sr.peak_net()
        if peak is None:
            result.fail_reason = "zu wenige Occurrences"
            return False
        stats, direction = peak
        ev = stats.ev_net_long if direction == "long" else stats.ev_net_short
        result.direction    = direction
        result.peak_horizon = stats.n_bars
        result.ev_net       = ev
        if ev <= 0:
            result.fail_reason = "EV netto ≤ 0"
            return False

        # Zeitsplit
        if study_h1 is not None and study_h2 is not None:
            halves = []
            for study_half in (study_h1, study_h2):
                sr_half = study_half.study(cond, horizons=[stats.n_bars],
                                           roundtrip_cost=self._cost)
                h = sr_half.horizons[0]
                halves.append(h.ev_net_long if direction == "long"
                              else h.ev_net_short)
            result.split_halves = halves
            result.split_stable = halves[0] > 0 and halves[1] > 0
        else:
            result.split_stable = True   # zu wenig Daten für Split-Aussage

        # Block-Bootstrap auf Netto-Returns (richtungsbereinigt)
        fwd = study_full.forward_returns(cond, horizon=stats.n_bars)
        if direction == "short":
            fwd = -fwd
        boot = block_bootstrap_mean_test(
            fwd - self._cost,
            block_length=stats.n_bars,
            n_resamples=self._n_resamples,
            seed=self._seed,
        )
        result.p_raw = boot.p_value
        return True

    # ── Scan ─────────────────────────────────────────────────────────────────

    def scan(
        self,
        progress: "Callable[[int, int, ScanResult], None] | None" = None,
    ) -> list[ScanResult]:
        evaluated, failed = self._evaluate_candidates()

        # Feature-Deps EINMAL über alle Kandidaten auflösen, ein collect()
        lf = resolve_feature_deps(
            self._df.lazy(), [cond for _, cond in evaluated]
        )
        df = lf.collect()

        study_full = BarStudy(df)
        half       = df.height // 2
        has_split  = half >= _MIN_HALF_ROWS
        study_h1   = BarStudy(df.head(half)) if has_split else None
        study_h2   = BarStudy(df.tail(df.height - half)) if has_split else None

        combos = self._pairs(evaluated)
        total  = len(combos)
        tested: list[ScanResult] = []
        significance_pool: list[ScanResult] = []

        for i, combo in enumerate(combos, start=1):
            single = len(combo) == 1
            cand0  = combo[0][0]
            result = ScanResult(
                label     = " + ".join(c.label for c, _ in combo),
                group     = cand0.group if single
                            else "+".join(sorted({c.group for c, _ in combo})),
                expr_text = cand0.expr_text if single
                            else " & ".join(f"({c.expr_text})" for c, _ in combo),
                template  = cand0.template if single else "",
                params    = dict(cand0.params) if single else {},
            )
            cond = combo[0][1]
            for _, other in combo[1:]:
                cond = cond & other

            had_test = self._study_candidate(result, cond, study_full, study_h1, study_h2)
            tested.append(result)
            if had_test:
                significance_pool.append(result)
            if progress is not None:
                progress(i, total, result)

        # BH über alle Kandidaten, die einen Bootstrap-Test bekommen haben
        adjusted = _bh_correct([r.p_raw for r in significance_pool],
                               alpha=self._alpha)
        for r, p_adj in zip(significance_pool, adjusted):
            r.p_corrected = float(p_adj)
            if r.fail_reason:
                continue
            if p_adj >= self._alpha:
                r.fail_reason = f"p_BH {p_adj:.3f} ≥ α"
            elif not r.split_stable:
                r.fail_reason = "Split instabil"
            else:
                r.passed = True

        self._results = tested + failed
        return self._results

    # ── Registry-Export ──────────────────────────────────────────────────────

    def to_registry(self, registry, *, instrument: str, timeframe: str,
                     hypothesis_id: str = "", run_id: str = "") -> int:
        from src.research.signal_registry import SignalCard
        n = 0
        for r in self._results:
            if not r.passed or r.study_result is None:
                continue
            sr = r.study_result
            registry.add(SignalCard(
                label       = r.label,
                instrument  = instrument,
                timeframe   = timeframe,
                raw_expr    = r.expr_text,
                expr        = r.expr_text,
                p_corrected = r.p_corrected,
                status      = "PASS",
                n_total     = sr.n_total,
                n_signals   = sr.n_signals,
                signal_rate = sr.signal_rate,
                horizons    = [
                    {
                        "n_bars":       int(h.n_bars),
                        "n":            int(h.n),
                        "mean_ret":     float(h.mean_ret),
                        "std_ret":      float(h.std_ret),
                        "t_stat":       float(h.t_stat),
                        "p_value":      float(h.p_value),
                        "win_rate":     float(h.win_rate),
                        "ic":           float(h.ic),
                        "ev_net_long":  float(h.ev_net_long),
                        "ev_net_short": float(h.ev_net_short),
                    }
                    for h in sr.horizons
                ],
                direction       = r.direction,
                ev_net          = r.ev_net,
                cost_assumption = self._cost,
                split_halves    = list(r.split_halves),
                template        = r.template,
                params          = dict(r.params),
                hypothesis_id   = hypothesis_id,
                run_id          = run_id,
            ))
            n += 1
        return n
