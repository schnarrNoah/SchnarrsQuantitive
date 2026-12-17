from __future__ import annotations

import polars as pl


class SessionProcessor:
    # In Sekunden ab Mitternacht (UTC) — Winterzeit-Referenz, keine DST-Korrektur.
    # Für DST-sensitive Sessions (lo, ny) → SESSION_TZ.
    SESSIONS = {
        "sy": (79200, 21600),   # 22:00 – 06:00 UTC  (Sydney/ASX, über Mitternacht)
        "as": (0,     21600),   # 00:00 – 06:00 UTC  (Tokyo/TSE — kein DST)
        "lo": (28800, 59400),   # 08:00 – 16:30 UTC  (Winterzeit-Fallback)
        "ny": (52200, 75600),   # 14:30 – 21:00 UTC  (Winterzeit-Fallback)
    }

    # Sessions mit Sommer-/Winterzeit: Vergleich gegen lokale Marktzeit statt UTC.
    # Format: name → (IANA-Zeitzone, lokale Öffnungszeit [s], lokale Schlusszeit [s])
    SESSION_TZ: dict[str, tuple[str, int, int]] = {
        "lo": ("Europe/London",    8 * 3600,           16 * 3600 + 30 * 60),  # 08:00–16:30 local
        "ny": ("America/New_York", 9 * 3600 + 30 * 60, 16 * 3600),            # 09:30–16:00 local
    }

    @staticmethod
    def _local_t_int(tz: str) -> pl.Expr:
        """Sekunden seit Mitternacht in lokaler Marktzeit (DST-korrekt)."""
        t = pl.col("t").dt.replace_time_zone("UTC").dt.convert_time_zone(tz)
        return t.dt.hour().cast(pl.Int32) * 3600 + t.dt.minute().cast(pl.Int32) * 60

    @staticmethod
    def extrema(df: pl.DataFrame | pl.LazyFrame, names: list) -> pl.LazyFrame:
        """
        Kausales Session-Extrema: für jede Kerze i gilt
            {name}_high[i] = max(h[j])  für alle j ≤ i  die in Session liegen
            {name}_low[i]  = min(l[j])  für alle j ≤ i  die in Session liegen

        Kein Look-Ahead: das Maximum wächst innerhalb einer Session-Instanz
        kumulativ mit jeder neuen Kerze. Nach Session-Ende wird der letzte Wert
        per forward_fill in folgende Kerzen übertragen.

        DST-Korrektur: lo und ny vergleichen gegen lokale Marktzeit (Europe/London,
        America/New_York) statt gegen feste UTC-Grenzen. as und sy bleiben UTC.

        Midnight-Sessions (sy): Session-Key gruppiert beide Seiten der Mitternacht
        unter dem Start-Datum der Session-Instanz → kein Datums-Split.

        Implementierung — 3 Passes statt 4×(Filter+Join+ForwardFill):
          Pass 1: Session-Keys (_skey_*) — null für Nicht-Session-Kerzen
          Pass 2: cum_max/cum_min über Session-Gruppen (null außerhalb Sessionen)
          Pass 3: forward_fill + Umbenennen zu Ausgabe-Spalten + Cleanup
        """
        lf = df.lazy() if isinstance(df, pl.DataFrame) else df
        lf = lf.with_columns(pl.col("t").dt.date().alias("_join_date"))

        active = [n for n in names if n in SessionProcessor.SESSIONS]
        if not active:
            return lf.drop("_join_date")

        # ── Pass 1: Session-Keys ─────────────────────────────────────────────
        # Null für Nicht-Session-Kerzen → bilden eigene Null-Gruppe in over()
        # → cum_max der Null-Gruppe = null → forward_fill trägt Session-Wert weiter
        skey_exprs = []
        for name in active:
            tz_info = SessionProcessor.SESSION_TZ.get(name)
            if tz_info:
                tz, open_local, close_local = tz_info
                t_int_local = SessionProcessor._local_t_int(tz)
                skey = (
                    pl.when((t_int_local >= open_local) & (t_int_local < close_local))
                      .then(pl.col("_join_date"))
                      .otherwise(None)
                )
            else:
                start, end = SessionProcessor.SESSIONS[name]
                if start > end:   # über Mitternacht (sy)
                    skey = (
                        pl.when(pl.col("t_int") >= start)
                          .then(pl.col("_join_date"))
                          .when(pl.col("t_int") <= end)
                          .then(pl.col("_join_date") - pl.duration(days=1))
                          .otherwise(None)
                    )
                else:
                    skey = (
                        pl.when(pl.col("t_int").is_between(start, end))
                          .then(pl.col("_join_date"))
                          .otherwise(None)
                    )
            skey_exprs.append(skey.alias(f"_skey_{name}"))

        lf = lf.with_columns(skey_exprs)

        # ── Pass 2: Running Max/Min innerhalb Session-Gruppen ────────────────
        # when(in_session).then(h).otherwise(null) stellt sicher dass
        # Nicht-Session-Kerzen (in der Null-Gruppe) null beitragen.
        running_exprs = []
        for name in active:
            tz_info = SessionProcessor.SESSION_TZ.get(name)
            if tz_info:
                tz, open_local, close_local = tz_info
                t_int_local = SessionProcessor._local_t_int(tz)
                in_sess = (t_int_local >= open_local) & (t_int_local < close_local)
            else:
                start, end = SessionProcessor.SESSIONS[name]
                in_sess = (
                    (pl.col("t_int") >= start) | (pl.col("t_int") <= end)
                    if start > end
                    else pl.col("t_int").is_between(start, end)
                )
            running_exprs.append(
                pl.when(in_sess).then(pl.col("h")).otherwise(None)
                  .cum_max().over(f"_skey_{name}").alias(f"_rh_{name}")
            )
            running_exprs.append(
                pl.when(in_sess).then(pl.col("l")).otherwise(None)
                  .cum_min().over(f"_skey_{name}").alias(f"_rl_{name}")
            )

        lf = lf.with_columns(running_exprs)

        # ── Pass 3: Forward-Fill + Ausgabe-Spalten + Cleanup ─────────────────
        ff_exprs = []
        drop_cols = ["_join_date"]
        for name in active:
            ff_exprs.append(pl.col(f"_rh_{name}").forward_fill().alias(f"{name}_high"))
            ff_exprs.append(pl.col(f"_rl_{name}").forward_fill().alias(f"{name}_low"))
            drop_cols += [f"_skey_{name}", f"_rh_{name}", f"_rl_{name}"]

        return lf.with_columns(ff_exprs).drop(drop_cols)
