from __future__ import annotations

import polars as pl
from src.indicators.session_extrema import SessionProcessor


def _hhmm_to_seconds(s: str) -> int:
    """'HH:MM' → Sekunden ab Mitternacht UTC."""
    h, m = s.split(":")
    return int(h) * 3600 + int(m) * 60


def exclude(lf: pl.LazyFrame, time_ranges: list[list[str]] | None) -> pl.LazyFrame:
    """
    Entfernt Kerzen die in einem der angegebenen UTC-Zeitfenster liegen.

    time_ranges: [["17:00", "18:00"], ["12:00", "12:30"]]  oder None
    """
    if not time_ranges:
        return lf
    for start_str, end_str in time_ranges:
        s = _hhmm_to_seconds(start_str)
        e = _hhmm_to_seconds(end_str)
        lf = lf.filter(~pl.col("t_int").is_between(s, e))
    return lf


def session(lf: pl.LazyFrame, session_name: str | list | None) -> pl.LazyFrame:
    """
    Filtert Kerzen auf eine oder mehrere Sessions.

    session_name:
      None          → kein Filter, alle Kerzen bleiben
      "lo"          → nur London-Session
      ["lo", "ny"]  → London ODER New York (OR-Verknüpfung)
    """
    if session_name is None:
        return lf

    names = [session_name] if isinstance(session_name, str) else session_name

    exprs = []
    for name in names:
        times = SessionProcessor.SESSIONS.get(name.lower())
        if not times:
            print(f"Warnung: Session '{name}' nicht im SessionProcessor gefunden!")
            continue
        start_int, end_int = times
        if start_int > end_int:  # über Mitternacht (z.B. Sydney)
            exprs.append((pl.col("t_int") >= start_int) | (pl.col("t_int") <= end_int))
        else:
            exprs.append(pl.col("t_int").is_between(start_int, end_int))

    if not exprs:
        return lf

    combined = exprs[0]
    for e in exprs[1:]:
        combined = combined | e

    return lf.filter(combined)