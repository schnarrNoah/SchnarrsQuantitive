"""
regime_hmm.py — Hidden Markov Model Regime Detection

Berechnet latente Markt-States (Bear=0, …, Bull=N-1) aus Log-Returns.
States sind nach mittlerer Log-Rendite sortiert: State 0 = bearischster,
State N-1 = bullischster Zustand.

Rolling-Refit-Ansatz: Das Modell wird alle `refit_every` Bars neu gefittet,
zwischen Refits wird das letzte Modell zur Dekodierung verwendet.
Kein Look-Ahead: Für Bar t wird ausschließlich das Fenster [t-period, t) benutzt.
"""

from __future__ import annotations

import warnings
import numpy as np
import polars as pl

from src.core.log import get_logger

_log = get_logger("pipeline.regime_hmm")


# ── Interne Berechnung ────────────────────────────────────────────────────────

def _fit_hmm_rolling(
    arr: np.ndarray,
    *,
    period: int,
    n_states: int,
    refit_every: int,
) -> np.ndarray:
    """
    Berechnet HMM-States via rollendem Refit. Gibt int32-Array zurück.
    Sentinel -1 = kein gültiger State (Warmup oder Fit-Fehler).
    """
    import logging
    from hmmlearn.hmm import GaussianHMM

    log_ret = np.diff(np.log(np.maximum(arr, 1e-10)))
    result  = np.full(len(arr), -1, dtype=np.int32)
    model   = None

    # hmmlearn uses logging (not warnings), so silence its logger during fit/predict
    _hmm_log = logging.getLogger("hmmlearn")
    _old_lvl = _hmm_log.level

    for t in range(period, len(arr)):
        needs_refit = (t == period) or ((t - period) % refit_every == 0)

        if needs_refit:
            window = log_ret[t - period : t].reshape(-1, 1)
            try:
                m = GaussianHMM(
                    n_components=n_states,
                    covariance_type="full",
                    n_iter=100,
                    random_state=42,
                    tol=1e-4,
                )
                _hmm_log.setLevel(logging.CRITICAL)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m.fit(window)
                _hmm_log.setLevel(_old_lvl)

                # States nach Mean-Return sortieren (0=bearisch, N-1=bullisch)
                order        = np.argsort(m.means_.flatten())
                m.means_     = m.means_[order]
                m.covars_    = m.covars_[order]
                m.transmat_  = m.transmat_[order][:, order]
                m.startprob_ = m.startprob_[order]
                model        = m

                _log.debug(
                    "HMM converged: state means=%s, transitions=%s",
                    m.means_.flatten().tolist(),
                    m.transmat_.tolist(),
                )

            except Exception as exc:
                _hmm_log.setLevel(_old_lvl)
                _log.warning(
                    "HMM fit failed at bar %d (n_states=%d, period=%d): %s",
                    t, n_states, period, exc,
                )
                model = None

        if model is None:
            continue

        try:
            window = log_ret[t - period : t].reshape(-1, 1)
            _hmm_log.setLevel(logging.CRITICAL)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result[t] = int(model.predict(window)[-1])
            _hmm_log.setLevel(_old_lvl)
        except Exception as exc:
            _hmm_log.setLevel(_old_lvl)
            _log.warning(
                "HMM predict failed at bar %d (n_states=%d, period=%d): %s",
                t, n_states, period, exc,
            )

    return result


# ── Öffentliche API ───────────────────────────────────────────────────────────

def hmm_regime(
    lf: pl.LazyFrame,
    *,
    n_states: int = 2,
    period: int = 60,
    refit_every: int | None = None,
    col: str = "c",
    out_col: str | None = None,
) -> pl.LazyFrame:
    """
    Fügt eine HMM-State-Spalte (Int32, nullable) zum LazyFrame hinzu.

    States sind nach mittlerer Log-Rendite sortiert:
        2 States:  0 = Bear,    1 = Bull
        3 States:  0 = Bear,    1 = Neutral,  2 = Bull

    Erste `period` Bars → null (Warmup).
    Column-Guard: wenn out_col bereits im Schema existiert, wird lf unverändert zurückgegeben.

    Args:
        lf:          Eingabe-LazyFrame. Muss Spalte `col` enthalten.
        n_states:    Anzahl versteckter Zustände (Default 2).
        period:      Lookback-Fenster für HMM-Fit (Default 60).
        refit_every: Bars zwischen Refits (Default: period // 4).
        col:         Quellspalte für Log-Returns (Default "c").
        out_col:     Ausgabespalte (Default: f"hmm_state_{n_states}_{period}").
    """
    if out_col is None:
        out_col = f"hmm_state_{n_states}_{period}"
    if refit_every is None:
        refit_every = max(1, period // 4)

    if out_col in lf.collect_schema().names():
        return lf

    _n, _p, _r = n_states, period, refit_every

    def _compute(s: pl.Series) -> pl.Series:
        arr    = s.to_numpy(allow_copy=True).astype(np.float64)
        states = _fit_hmm_rolling(arr, period=_p, n_states=_n, refit_every=_r)
        return pl.Series(
            [None if v == -1 else int(v) for v in states],
            dtype=pl.Int32,
        )

    return lf.with_columns(
        pl.col(col).map_batches(_compute, return_dtype=pl.Int32).alias(out_col)
    )
