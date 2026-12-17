"""
Moving-Block-Bootstrap — Mitteltest für autokorrelierte Reihen.

Überlappende Forward-Returns verletzen die iid-Annahme des t-Tests;
der Block-Bootstrap resampelt zusammenhängende Blöcke und erhält so
die Autokorrelationsstruktur. p-Wert zweiseitig gegen H₀: E[x] = 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlockBootstrapResult:
    mean: float
    ci_low: float
    ci_high: float
    p_value: float
    n_resamples: int


def block_bootstrap_mean_test(
    values,
    *,
    block_length: int,
    n_resamples: int = 2000,
    seed: int | None = None,
) -> BlockBootstrapResult:
    """
    Testet ob der Mittelwert von `values` signifikant von 0 abweicht.

    Args:
        values:       Zeitlich geordnete Werte (Nulls/NaN werden entfernt).
        block_length: Blocklänge in Beobachtungen — für Forward-Returns
                      mit Horizont h ist h die natürliche Wahl.
        n_resamples:  Anzahl Bootstrap-Wiederholungen.
        seed:         Seed für Reproduzierbarkeit (Tests/Scanner).
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    observed = float(np.mean(arr)) if n else 0.0
    if n < 10:
        return BlockBootstrapResult(observed, observed, observed, 1.0, 0)

    length   = max(1, min(int(block_length), n))
    n_blocks = int(np.ceil(n / length))
    rng      = np.random.default_rng(seed)
    starts   = rng.integers(0, n - length + 1, size=(n_resamples, n_blocks))
    offsets  = np.arange(length)
    idx      = (starts[:, :, None] + offsets[None, None, :]) \
                   .reshape(n_resamples, -1)[:, :n]
    means    = arr[idx].mean(axis=1)

    # Zentrieren = Verteilung unter H₀ (Mittelwert 0)
    deltas  = means - observed
    p_value = (1.0 + np.sum(np.abs(deltas) >= abs(observed))) / (n_resamples + 1.0)
    ci_low, ci_high = np.percentile(means, [2.5, 97.5])
    return BlockBootstrapResult(
        mean=observed,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=float(min(p_value, 1.0)),
        n_resamples=n_resamples,
    )
