from __future__ import annotations

import math

from src.core.math.constants import INV_SQRT2


def norm_ppf(p: float) -> float:
    """Inverse Normal-CDF — Acklam's Rational Approximation, max. Fehler 1.15e-9."""
    _a = (-3.969683028665376e+01,  2.209460984245205e+02,
          -2.759285104469687e+02,  1.383577518672690e+02,
          -3.066479806614716e+01,  2.506628277459239e+00)
    _b = (-5.447609879822406e+01,  1.615858368580409e+02,
          -1.556989798598866e+02,  6.680131188771972e+01,
          -1.328068155288572e+01)
    _c = (-7.784894002430293e-03, -3.223964580411365e-01,
          -2.400758277161838e+00, -2.549732539343734e+00,
           4.374664141464968e+00,  2.938163982698783e+00)
    _d = ( 7.784695709041462e-03,  3.224671290700398e-01,
           2.445134137142996e+00,  3.754408661907416e+00)
    _lo, _hi = 0.02425, 0.97575
    if p <= 0.0: return float("-inf")
    if p >= 1.0: return float("inf")
    if p < _lo:
        q = math.sqrt(-2.0 * math.log(p))
        return ((((((_c[0]*q+_c[1])*q+_c[2])*q+_c[3])*q+_c[4])*q+_c[5]) /
                (((((_d[0]*q+_d[1])*q+_d[2])*q+_d[3])*q+1.0)))
    if p <= _hi:
        q = p - 0.5; r = q * q
        return (((((((_a[0]*r+_a[1])*r+_a[2])*r+_a[3])*r+_a[4])*r+_a[5])*q) /
                ((((((_b[0]*r+_b[1])*r+_b[2])*r+_b[3])*r+_b[4])*r+1.0)))
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -((((((_c[0]*q+_c[1])*q+_c[2])*q+_c[3])*q+_c[4])*q+_c[5]) /
             (((((_d[0]*q+_d[1])*q+_d[2])*q+_d[3])*q+1.0)))


def norm_cdf(x: float) -> float:
    """Normal-CDF via math.erf — exakt."""
    return (1.0 + math.erf(x * INV_SQRT2)) * 0.5