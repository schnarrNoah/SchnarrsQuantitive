"""
Session — Universelle Session-Abstraktion für L4-Strategien

Sessions sind vordefiniert (Registry). L4-Code referenziert sie nur by name.
Keine Zeiten auf L4.

Verwendung in entry_rules():

    def entry_rules(self, lf):
        asia  = Session("as")
        lo    = Session("lo").first(self.window)   # nur Zeitfilter — kein Compute
        asset = Asset()
        strat = Signal(lf)

        strat.long(
            when = lo.is_active() & asia.range_is_wide(min_atr=self.min_range) & asset.breaks_above(asia.high),
            sl   = asia.low,
        )

Regeln:
    — Sessions die .high / .low verwenden müssen in sessions() deklariert werden.
    — Sessions die nur .is_active() verwenden brauchen keinen Compute.
    — _compute() wird ausschließlich vom Framework (BaseStrategy.run_strategy) aufgerufen.

Bekannte Sessions (Registry):
    "sy"  22:00 – 06:00 UTC            Sydney   (spans midnight, feste UTC-Zeit)
    "as"  00:00 – 06:00 UTC            Asia / Tokyo (kein DST)
    "lo"  08:00 – 16:30 Europe/London  DST-korrekt (Sommer 07:00–15:30 UTC)
    "ny"  09:30 – 16:00 America/NewYork DST-korrekt (Sommer 13:30–20:00 UTC)
"""

from __future__ import annotations

import polars as pl
from src.signals.builder import Condition, FeatureDep, LevelExpr
from src.indicators.session_extrema import SessionProcessor

# Einzige Quelle für Session-Zeiten — vermeidet Duplikation mit SessionProcessor.
REGISTRY: dict[str, tuple[int, int]] = SessionProcessor.SESSIONS
_SESSION_TZ = SessionProcessor.SESSION_TZ


class Session:
    """
    Accessor für vordefinierte Handelssessions.

    Instanziierung:
        Session("as")                   → volle Asia-Session
        Session("ny").first(15)         → erste 15 Minuten von NY (Opening Range)
        Session("ny").prev(1)           → gestrige NY-Session
        Session("ny").first(15).prev(1) → gestrige Opening Range

    Alle Methoden geben pl.Expr oder Condition zurück — nie Daten.
    _compute() wird nur vom Framework aufgerufen.
    """

    def __init__(self, name: str):
        if name not in REGISTRY:
            raise ValueError(
                f"Session '{name}' nicht in Registry. Bekannte: {list(REGISTRY)}"
            )
        open_sec, close_sec   = REGISTRY[name]
        self._name            = name
        self._open_sec        = open_sec
        self._close_sec       = close_sec
        self._limit_sec       : int | None = None   # gesetzt durch .first()
        self._prev_n          : int        = 0      # gesetzt durch .prev()
        self._spans_midnight  = open_sec > close_sec

        # DST: lokale Marktzeit statt UTC für lo und ny
        tz_info = _SESSION_TZ.get(name)
        if tz_info:
            self._tz, self._open_local, self._close_local = tz_info
        else:
            self._tz            = None
            self._open_local    = open_sec
            self._close_local   = close_sec

    # ── Modifier ──────────────────────────────────────────────────────────────

    def _copy(self) -> "Session":
        s                  = object.__new__(Session)
        s._name            = self._name
        s._open_sec        = self._open_sec
        s._close_sec       = self._close_sec
        s._limit_sec       = self._limit_sec
        s._prev_n          = self._prev_n
        s._spans_midnight  = self._spans_midnight
        s._tz              = self._tz
        s._open_local      = self._open_local
        s._close_local     = self._close_local
        return s

    def _t_int_expr(self) -> pl.Expr:
        """Sekunden seit Mitternacht — lokale Marktzeit für DST-Sessionen, sonst UTC."""
        if self._tz:
            t = pl.col("t").dt.replace_time_zone("UTC").dt.convert_time_zone(self._tz)
            return t.dt.hour().cast(pl.Int32) * 3600 + t.dt.minute().cast(pl.Int32) * 60
        return pl.col("t_int")

    def first(self, minutes: int) -> "Session":
        """Beschränkt die Session auf die ersten N Minuten (z.B. Opening Range)."""
        s              = self._copy()
        s._limit_sec   = self._open_local + minutes * 60
        return s

    def prev(self, n: int) -> "Session":
        """Greift auf die Session von vor N Tagen zurück."""
        s          = self._copy()
        s._prev_n  = n
        return s

    # ── Spaltenname ───────────────────────────────────────────────────────────

    @property
    def _col(self) -> str:
        """Interner Spalten-Prefix. Nie auf L4 verwenden."""
        parts = [self._name]
        if self._limit_sec is not None:
            mins = (self._limit_sec - self._open_local) // 60
            parts.append(f"f{mins}")
        if self._prev_n > 0:
            parts.append(f"p{self._prev_n}")
        return "_".join(parts)

    # ── Accessor: Level ───────────────────────────────────────────────────────

    def _compute_dep(self) -> FeatureDep:
        """FeatureDep der _compute() automatisch aufruft — kein sessions() nötig."""
        return FeatureDep(f"session_{self._col}", self._compute)

    def _opening_dir_dep(self) -> FeatureDep:
        return FeatureDep(f"session_{self._col}_open_bull", self._compute_opening_dir)

    def _volume_profile_dep(self) -> FeatureDep:
        def fn(lf):
            from src.indicators.volume_profile import volume_profile_daily
            return volume_profile_daily(lf)
        return FeatureDep("volume_profile_daily", fn)

    @property
    def high(self) -> LevelExpr:
        """Session-High als LevelExpr — auto-berechnet, kein sessions() nötig."""
        return LevelExpr(pl.col(f"{self._col}_high"), [self._compute_dep()])

    @property
    def low(self) -> LevelExpr:
        """Session-Low als LevelExpr — auto-berechnet, kein sessions() nötig."""
        return LevelExpr(pl.col(f"{self._col}_low"), [self._compute_dep()])

    @property
    def value_area_high(self) -> LevelExpr:
        """
        Value Area High des Vortages.

        volume_profile_daily() wird automatisch berechnet — kein prepare_features() nötig.
        """
        return LevelExpr(pl.col("prev_day_vah"), [self._volume_profile_dep()])

    @property
    def value_area_low(self) -> LevelExpr:
        """
        Value Area Low des Vortages.

        volume_profile_daily() wird automatisch berechnet — kein prepare_features() nötig.
        """
        return LevelExpr(pl.col("prev_day_val"), [self._volume_profile_dep()])

    @property
    def poc(self) -> LevelExpr:
        """
        Point of Control des Vortages (Preis mit dem meisten Volumen).

        volume_profile_daily() wird automatisch berechnet — kein prepare_features() nötig.
        """
        return LevelExpr(pl.col("prev_day_poc"), [self._volume_profile_dep()])

    # ── Accessor: Conditions ──────────────────────────────────────────────────

    def is_active(self) -> Condition:
        """
        Aktuelle Kerze liegt innerhalb des Session-Zeitfensters.
        Berücksichtigt .first() — ignoriert .prev() (immer aktueller Zeitfilter).
        DST-korrekt für lo und ny (lokale Marktzeit), UTC für as und sy.
        Kein Compute nötig.
        """
        t_int = self._t_int_expr()
        end   = self._limit_sec if self._limit_sec is not None else self._close_local
        if self._spans_midnight and self._limit_sec is None:
            return Condition((t_int >= self._open_local) | (t_int < end))
        return Condition((t_int >= self._open_local) & (t_int < end))

    def is_bullish(self) -> Condition:
        """
        Eröffnungskerze der Session war bullisch (Close > Open).

        Tages-angeankert — True für alle Bars des Tages nachdem der Wert berechnet
        wurde. Vor der ersten Kerze der Session: False.

        Beispiel: Session("ny").is_bullish() — NY-Eröffnung war bullisch.
        """
        col = f"{self._col}_open_bull"
        return Condition(
            pl.col(col).fill_null(False),
            _feature_deps=[self._opening_dir_dep()],
        )

    def is_bearish(self) -> Condition:
        """
        Eröffnungskerze der Session war bärisch (Close <= Open).

        Tages-angeankert — True für alle Bars des Tages nachdem der Wert berechnet
        wurde. Vor der ersten Kerze der Session: False.
        """
        col = f"{self._col}_open_bull"
        return Condition(
            pl.col(col).not_().fill_null(False),
            _feature_deps=[self._opening_dir_dep()],
        )

    def range_is_wide(self, *, min_atr: float, atr_period: int = 14) -> Condition:
        """
        Session-Range (High − Low) ≥ min_atr × ATR.
        Enthält Validity-Check (nicht null, High > Low) — kein separates is_valid() nötig.
        Kein sessions() nötig — auto-berechnet via FeatureDep.

        Args:
            min_atr    : Mindest-Breite als ATR-Multiplikator
            atr_period : ATR-Periode (Default 14, optimierbar via PARAMS)
        """
        from src.indicators.momentum import atr as _atr
        high_expr = pl.col(f"{self._col}_high")
        low_expr  = pl.col(f"{self._col}_low")
        valid = high_expr.is_not_null() & low_expr.is_not_null() & (high_expr > low_expr)
        wide  = (high_expr - low_expr) >= _atr(atr_period) * min_atr
        return Condition((valid & wide).fill_null(False), _feature_deps=[self._compute_dep()])

    # ── Framework-intern ──────────────────────────────────────────────────────

    def _compute(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        """
        Berechnet Session-High und -Low und joined sie auf den LazyFrame.

        Wird ausschließlich von BaseStrategy.run_strategy aufgerufen — nie direkt.

        prev=0 : Kausales Running-Max/Min innerhalb der Session (identisch zu
                 SessionProcessor.extrema). Wächst mit jeder Kerze; nach Session-
                 Ende per forward_fill eingefroren.

        prev>0 : Finaler Max/Min der abgeschlossenen Session, N Tage zurückgeshiftet.
                 Join auf Kalenderdatum → alle Bars eines Tages bekommen denselben Wert.

        Column-Guard: Neuberechnung wird übersprungen wenn Spalten bereits vorhanden.
        """
        high_col = f"{self._col}_high"
        low_col  = f"{self._col}_low"

        if high_col in lf.collect_schema().names():
            return lf

        _date   = "__sess_date"
        t_int   = self._t_int_expr()
        end_sec = self._limit_sec if self._limit_sec is not None else self._close_local

        # ── Session-Bedingung ──────────────────────────────────────────────────
        if self._spans_midnight and self._limit_sec is None:
            sess_filter = (t_int >= self._open_local) | (t_int < end_sec)
            skey_expr = (
                pl.when(t_int >= self._open_local)
                  .then(pl.col(_date))
                  .otherwise(pl.col(_date) - pl.duration(days=1))
                  .alias("_skey")
            )
        else:
            sess_filter = (t_int >= self._open_local) & (t_int < end_sec)
            skey_expr = pl.col(_date).alias("_skey")

        lf_dated = lf.with_columns(pl.col("t").dt.date().alias(_date))

        if self._prev_n == 0:
            # ── Kausales Running-Max/Min ───────────────────────────────────────
            lf_sess = (
                lf_dated
                .filter(sess_filter)
                .with_columns(skey_expr)
                .with_columns([
                    pl.col("h").cum_max().over("_skey").alias(high_col),
                    pl.col("l").cum_min().over("_skey").alias(low_col),
                ])
                .select(["t", high_col, low_col])
            )
            return (
                lf_dated
                .join(lf_sess, on="t", how="left")
                .with_columns([
                    pl.col(high_col).forward_fill(),
                    pl.col(low_col).forward_fill(),
                ])
                .drop(_date)
            )

        else:
            # ── Historischer Lookback: finaler Wert, N Sessions zurück ─────────
            if self._spans_midnight:
                raise NotImplementedError(
                    "prev() für Midnight-Sessions (sy) wird noch nicht unterstützt."
                )
            lf_sess = (
                lf_dated
                .filter(sess_filter)
                .group_by(_date)
                .agg([
                    pl.col("h").max().alias(high_col),
                    pl.col("l").min().alias(low_col),
                ])
                .sort(_date)
                .with_columns([
                    pl.col(high_col).shift(self._prev_n),
                    pl.col(low_col).shift(self._prev_n),
                ])
            )
            return (
                lf_dated
                .join(lf_sess, on=_date, how="left")
                .with_columns([
                    pl.col(high_col).forward_fill(),
                    pl.col(low_col).forward_fill(),
                ])
                .drop(_date)
            )

    def _compute_opening_dir(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        """
        Berechnet die Eröffnungsrichtung der Session (erste Kerze: Close > Open).

        Tages-angeankert: nach der ersten Session-Kerze konstant für den Rest des Tages.
        Column-Guard: Neuberechnung wird übersprungen wenn Spalte bereits vorhanden.
        """
        bull_col = f"{self._col}_open_bull"

        if bull_col in lf.collect_schema().names():
            return lf

        _date   = "__sess_od_date"
        t_int   = self._t_int_expr()
        end_sec = self._limit_sec if self._limit_sec is not None else self._close_local

        if self._spans_midnight and self._limit_sec is None:
            sess_filter = (t_int >= self._open_local) | (t_int < end_sec)
            skey_expr = (
                pl.when(t_int >= self._open_local)
                  .then(pl.col(_date))
                  .otherwise(pl.col(_date) - pl.duration(days=1))
                  .alias("_od_skey")
            )
        else:
            sess_filter = (t_int >= self._open_local) & (t_int < end_sec)
            skey_expr = pl.col(_date).alias("_od_skey")

        lf_dated = lf.with_columns(pl.col("t").dt.date().alias(_date))

        if self._prev_n == 0:
            lf_first = (
                lf_dated
                .filter(sess_filter)
                .with_columns(skey_expr)
                .sort("t")
                .group_by("_od_skey")
                .agg(
                    pl.col("t").first().alias("_od_t"),
                    (pl.col("c").first() > pl.col("o").first()).alias(bull_col),
                )
                .select(["_od_t", bull_col])
                .rename({"_od_t": "t"})
            )
            return (
                lf_dated
                .join(lf_first, on="t", how="left")
                .with_columns(pl.col(bull_col).forward_fill())
                .drop(_date)
            )

        else:
            if self._spans_midnight:
                raise NotImplementedError(
                    "prev() für Midnight-Sessions (sy) wird noch nicht unterstützt."
                )
            lf_first = (
                lf_dated
                .filter(sess_filter)
                .sort("t")
                .group_by(_date)
                .agg(
                    (pl.col("c").first() > pl.col("o").first()).alias(bull_col),
                )
                .sort(_date)
                .with_columns(pl.col(bull_col).shift(self._prev_n))
            )
            return (
                lf_dated
                .join(lf_first, on=_date, how="left")
                .with_columns(pl.col(bull_col).forward_fill())
                .drop(_date)
            )
