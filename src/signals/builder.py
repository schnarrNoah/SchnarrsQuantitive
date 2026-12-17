"""
Signal — Fluent Execution Builder

Verantwortung: Entry-Bedingungen registrieren, SL/TP setzen, Dedup, Build.
Keine Condition-Factories — alle Conditions kommen von Asset, Session oder Sequence.

── Beispiel: London Breakout ──────────────────────────────────────────────────

    def entry_rules(self, lf):
        lo    = Session("lo").first(self.window)
        asia  = Session("as")
        asset = Asset()
        strat = Signal(lf)

        strat.long(
            when   = lo.is_active() & asia.range_is_wide(min_atr=self.min_range) & asset.breaks_above(asia.high),
            sl     = asia.low,
            tp_rrr = self.rrr,
        )
        strat.one_signal_per_day()
        return strat

── Beispiel: Mean-Reversion Z-Score ───────────────────────────────────────────

    def entry_rules(self, lf):
        asset = Asset()
        strat = Signal(lf)

        strat.long(
            when           = asset.is_overextended_low(period=self.period, sigma=self.sigma) & session.is_active(),
            sl             = asset.zscore_lower(period=self.period, sigma=self.sigma + 1),
            tp             = asset.zscore_upper(period=self.period, sigma=0),
            confirm_delta  = True,
        )
        strat.short(
            when           = asset.is_overextended_high(period=self.period, sigma=self.sigma) & session.is_active(),
            sl             = asset.zscore_upper(period=self.period, sigma=self.sigma + 1),
            tp             = asset.zscore_lower(period=self.period, sigma=0),
            confirm_delta  = True,
        )
        return strat
"""

from __future__ import annotations

import polars as pl
from src.indicators.structure  import trigger_long, trigger_short
from src.indicators.momentum   import atr as _atr
from src.indicators.liquidity  import tp as _tp
from src.indicators.orderflow  import real_buy, real_sell


# ── RiskProfile ────────────────────────────────────────────────────────────────

class RiskProfile:
    """
    Trade-spezifisches Risikoprofil — als `risk=` Parameter in long()/short().

    Kapselt Break-Even, Trailing Stop und Partial TP direkt am Trade-Call.
    configure_risk() bleibt nur für Account-Level-Settings (daily_loss_limit etc.).

    Unterstützte Settings (per Richtung — long/short separat konfigurierbar):
        break_even_at  : SL auf Entry verschieben sobald Trade N×R im Profit ist
        trailing_stop  : SL wandert N×R hinter dem besten erreichten Preis
        partial_tp     : (r_level, size) — Teilschließung bei N×R, Rest läuft weiter

    Beispiel:
        strat.long(
            when   = setup,
            sl     = asia.low,
            tp_rrr = 2.0,
            risk   = RiskProfile(break_even_at=1.0, trailing_stop=0.5),
        )
    """

    __slots__ = ("break_even_at", "trailing_stop", "partial_tp")

    def __init__(
        self,
        *,
        break_even_at : float | None = None,
        trailing_stop : float | None = None,
        partial_tp    : tuple[float, float] | None = None,
    ):
        self.break_even_at = break_even_at
        self.trailing_stop = trailing_stop
        self.partial_tp    = partial_tp


# ── FeatureDep ─────────────────────────────────────────────────────────────────

class FeatureDep:
    """
    Beschreibt eine Spalten-Voraussetzung die Signal.build() automatisch berechnet.

    Wird von Asset-Methoden erzeugt und in Condition._feature_deps gesammelt.
    Signal.build() wendet alle registrierten Deps vor den HTF-Resolutions an.

    Felder:
        key : Eindeutiger Schlüssel zur Deduplizierung (z.B. "swing_5_5_5")
        fn  : Callable (lf: LazyFrame) -> LazyFrame — berechnet die Spalten
    """
    __slots__ = ("key", "fn")

    def __init__(self, key: str, fn):
        self.key = key
        self.fn  = fn


# ── LevelExpr ──────────────────────────────────────────────────────────────────

class LevelExpr:
    """
    pl.Expr mit eingebetteten FeatureDeps — wird von Session.high / Session.low
    zurückgegeben, damit kein manuelles sessions() mehr nötig ist.

    Verhält sich für alle gängigen Operationen wie pl.Expr (Arithmetik, shift,
    fill_null). Die Deps werden automatisch durch alle Operationen hindurch
    propagiert und in Signal.build() registriert.

    Direkte Verwendung in logic() — kein sessions() nötig:

        ny  = Session("ny")
        lo  = Session("lo")

        asset.breaks_above(ny.high)            → Condition  (dep auto-registriert)
        strat.stop_loss_at(short=lo.high)      → dep auto-registriert
        ny.high + atr(14)                      → LevelExpr  (dep bleibt erhalten)
        (ny.high + lo.low) / 2                 → LevelExpr
    """

    __slots__ = ("_expr", "_deps")

    def __init__(self, expr: "pl.Expr", deps: "list[FeatureDep] | None" = None):
        self._expr = expr
        self._deps = deps or []

    @property
    def expr(self) -> "pl.Expr":
        return self._expr

    # ── Delegation zu pl.Expr ─────────────────────────────────────────────────

    def shift(self, n: int) -> "LevelExpr":
        return LevelExpr(self._expr.shift(n), self._deps)

    def fill_null(self, value) -> "LevelExpr":
        return LevelExpr(self._expr.fill_null(value), self._deps)

    def alias(self, name: str) -> "pl.Expr":
        return self._expr.alias(name)

    def is_not_null(self) -> "pl.Expr":
        return self._expr.is_not_null()

    # ── Arithmetik (deps propagieren) ─────────────────────────────────────────

    @staticmethod
    def _raw(other: "LevelExpr | pl.Expr") -> "pl.Expr":
        return other._expr if isinstance(other, LevelExpr) else other

    @staticmethod
    def _merge_deps(a: "list[FeatureDep]", other) -> "list[FeatureDep]":
        return a + (other._deps if isinstance(other, LevelExpr) else [])

    def __add__(self, other)  -> "LevelExpr": return LevelExpr(self._expr + self._raw(other), self._merge_deps(self._deps, other))
    def __radd__(self, other) -> "LevelExpr": return LevelExpr(self._raw(other) + self._expr, self._merge_deps(self._deps, other))
    def __sub__(self, other)  -> "LevelExpr": return LevelExpr(self._expr - self._raw(other), self._merge_deps(self._deps, other))
    def __rsub__(self, other) -> "LevelExpr": return LevelExpr(self._raw(other) - self._expr, self._merge_deps(self._deps, other))
    def __mul__(self, other)  -> "LevelExpr": return LevelExpr(self._expr * self._raw(other), self._merge_deps(self._deps, other))
    def __rmul__(self, other) -> "LevelExpr": return LevelExpr(self._raw(other) * self._expr, self._merge_deps(self._deps, other))
    def __truediv__(self, other) -> "LevelExpr": return LevelExpr(self._expr / self._raw(other), self._merge_deps(self._deps, other))

    # ── Vergleiche → pl.Expr (für Conditions) ────────────────────────────────
    def __gt__(self, other)  -> "pl.Expr": return self._expr >  self._raw(other)
    def __lt__(self, other)  -> "pl.Expr": return self._expr <  self._raw(other)
    def __ge__(self, other)  -> "pl.Expr": return self._expr >= self._raw(other)
    def __le__(self, other)  -> "pl.Expr": return self._expr <= self._raw(other)
    def __eq__(self, other)  -> "pl.Expr": return self._expr == self._raw(other)  # type: ignore[override]


def _unwrap_level(val: "LevelExpr | pl.Expr") -> "tuple[pl.Expr, list[FeatureDep]]":
    """Extrahiert (pl.Expr, deps) aus LevelExpr oder reinem pl.Expr."""
    if isinstance(val, LevelExpr):
        return val._expr, val._deps
    return val, []


# ── Condition ──────────────────────────────────────────────────────────────────

class Condition:
    """
    Kapselt eine pl.Expr. Unterstützt & / | / ~ und .remember_for().

    Wird von Asset, Session und Sequence zurückgegeben und direkt
    in enter_long_when() / enter_short_when() verwendet.

    .remember_for(bars=N):
        Hält die Bedingung für N Kerzen auf True nachdem sie einmal True war.

        swept = asset.breaks_above(asset.swing_high).remember_for(bars=10)
        # → True solange der Sweep in den letzten 10 Kerzen stattfand
    """

    def __init__(self, expr: pl.Expr, _feature_deps: list[FeatureDep] | None = None):
        self._expr         = expr
        self._feature_deps = _feature_deps or []

    # ── Operatoren ────────────────────────────────────────────────────────────

    def __and__(self, other: "Condition | pl.Expr") -> "Condition":
        if isinstance(other, Condition):
            return Condition(
                self._expr & other._expr,
                _feature_deps=self._feature_deps + other._feature_deps,
            )
        if isinstance(other, pl.Expr):
            return Condition(self._expr & other, _feature_deps=self._feature_deps)
        # Unknown type (z.B. Sequence) — NotImplemented gibt Python die Chance
        # den reflected Operator zu versuchen (Sequence.__rand__).
        return NotImplemented

    def __rand__(self, other: "pl.Expr") -> "Condition":
        return Condition(other & self._expr, _feature_deps=self._feature_deps)

    def __or__(self, other: "Condition | pl.Expr") -> "Condition":
        if isinstance(other, Condition):
            return Condition(
                self._expr | other._expr,
                _feature_deps=self._feature_deps + other._feature_deps,
            )
        if isinstance(other, pl.Expr):
            return Condition(self._expr | other, _feature_deps=self._feature_deps)
        return NotImplemented

    def __ror__(self, other: "pl.Expr") -> "Condition":
        return Condition(other | self._expr, _feature_deps=self._feature_deps)

    def __invert__(self) -> "Condition":
        return Condition(~self._expr, _feature_deps=self._feature_deps)

    # ── Modifier ──────────────────────────────────────────────────────────────

    def remember_for(self, *, bars: int) -> "Condition":
        """Hält diese Bedingung für N Kerzen auf True."""
        return Condition(
            self._expr.cast(pl.Int8).rolling_max(int(bars)).cast(pl.Boolean).fill_null(False),
            _feature_deps=self._feature_deps,
        )

    @property
    def expr(self) -> pl.Expr:
        return self._expr


# ── Signal ─────────────────────────────────────────────────────────────────────

class Signal:
    """
    Fluent Builder für Strategy-Execution.

    Alle Conditions kommen von außen (Asset, Session, Sequence).
    Signal registriert nur: Entry-Bedingungen, SL, TP, Dedup.
    """

    def __init__(self, lf: pl.LazyFrame):
        self._lf            = lf
        self._long_cond     : Condition | None = None
        self._short_cond    : Condition | None = None
        self._entry_long    : pl.Expr = pl.col("c")
        self._entry_short   : pl.Expr = pl.col("c")
        self._sl_long       : pl.Expr | None = None
        self._sl_short      : pl.Expr | None = None
        self._tp_long       : pl.Expr | None = None
        self._tp_short      : pl.Expr | None = None
        self._dedup_mode              = None
        self._confirm_delta_long  : bool = False
        self._confirm_delta_short : bool = False
        self._limit_wait_bars_long  : int  = 0
        self._limit_wait_bars_short : int  = 0
        self._exit_when_cond      : "Condition | pl.Expr | None" = None
        self._long_risk  : "RiskProfile | None" = None
        self._short_risk : "RiskProfile | None" = None

    @staticmethod
    def _to_expr(cond: "Condition | pl.Expr") -> pl.Expr:
        return cond._expr if isinstance(cond, Condition) else cond

    # ── Orders ───────────────────────────────────────────────────────────────

    def long(self, when: "Condition | pl.Expr", *,
             at=None,
             expires_after: int = 5,
             sl=None,
             sl_atr: float | None = None,
             sl_atr_period: int = 14,
             tp=None,
             tp_rrr: float | None = None,
             confirm_delta: bool = False,
             risk: "RiskProfile | None" = None,
             ) -> "Signal":
        """
        Long-Order — alles in einem Aufruf.

        Entry:
            at=None          → Market, Fill am Open der nächsten Kerze.
            at=<level>       → Limit, Fill wenn Preis auf `at` fällt.
                               `expires_after` Kerzen Wartezeit. Kein Fill → cancelled.

        Stop Loss (eines von beiden):
            sl=<level>       → Fester SL-Level (pl.Expr oder LevelExpr).
            sl_atr=<mult>    → Dynamisch: Entry − ATR(sl_atr_period) × mult.

        Take Profit (eines von beiden):
            tp=<level>       → Fester TP-Level (pl.Expr oder LevelExpr).
            tp_rrr=<ratio>   → TP = Entry + (Entry − SL) × ratio.

        confirm_delta=True   → Nur einsteigen wenn Order-Flow bestätigt (real_buy()).
                               Graceful: kein Effekt wenn keine Tick-Daten vorhanden.

        Mehrfachaufrufe → OR-Verknüpfung der Bedingungen.

        Beispiele:
            strat.long(when=setup)
            strat.long(when=setup, at=asset.bear_fvg_top, expires_after=5,
                       sl=asset.low, tp_rrr=2.0)
            strat.long(when=setup, sl_atr=1.5, tp=session.high)
        """
        from src.signals.sequence import Sequence as _Seq
        if isinstance(when, _Seq):
            when = when.build()
        if not isinstance(when, Condition):
            when = Condition(when)
        self._long_cond = when if self._long_cond is None else (self._long_cond | when)
        if at is not None:
            self._entry_long           = at
            self._limit_wait_bars_long = expires_after
        if sl is not None:
            self._sl_long = sl
        elif sl_atr is not None:
            self._sl_long = pl.col("entry_long") - _atr(sl_atr_period) * sl_atr
        if tp is not None:
            self._tp_long = tp
        elif tp_rrr is not None:
            self._tp_long = _tp("long", rrr=tp_rrr)
        if confirm_delta:
            self._confirm_delta_long = True
        if risk is not None:
            self._long_risk = risk
        return self

    def short(self, when: "Condition | pl.Expr", *,
              at=None,
              expires_after: int = 5,
              sl=None,
              sl_atr: float | None = None,
              sl_atr_period: int = 14,
              tp=None,
              tp_rrr: float | None = None,
              confirm_delta: bool = False,
              risk: "RiskProfile | None" = None,
              ) -> "Signal":
        """
        Short-Order — alles in einem Aufruf.

        Entry:
            at=None          → Market, Fill am Open der nächsten Kerze.
            at=<level>       → Limit, Fill wenn Preis auf `at` steigt.
                               `expires_after` Kerzen Wartezeit. Kein Fill → cancelled.

        Stop Loss (eines von beiden):
            sl=<level>       → Fester SL-Level (pl.Expr oder LevelExpr).
            sl_atr=<mult>    → Dynamisch: Entry + ATR(sl_atr_period) × mult.

        Take Profit (eines von beiden):
            tp=<level>       → Fester TP-Level (pl.Expr oder LevelExpr).
            tp_rrr=<ratio>   → TP = Entry − (SL − Entry) × ratio.

        confirm_delta=True   → Nur einsteigen wenn Order-Flow bestätigt (real_sell()).
                               Graceful: kein Effekt wenn keine Tick-Daten vorhanden.

        Mehrfachaufrufe → OR-Verknüpfung der Bedingungen.

        Beispiele:
            strat.short(when=setup)
            strat.short(when=setup, at=asset.bull_fvg_bottom, expires_after=5,
                        sl=asset.high, tp_rrr=2.0)
            strat.short(when=setup, sl_atr=1.5, tp=session.low)
        """
        from src.signals.sequence import Sequence as _Seq
        if isinstance(when, _Seq):
            when = when.build()
        if not isinstance(when, Condition):
            when = Condition(when)
        self._short_cond = when if self._short_cond is None else (self._short_cond | when)
        if at is not None:
            self._entry_short           = at
            self._limit_wait_bars_short = expires_after
        if sl is not None:
            self._sl_short = sl
        elif sl_atr is not None:
            self._sl_short = pl.col("entry_short") + _atr(sl_atr_period) * sl_atr
        if tp is not None:
            self._tp_short = tp
        elif tp_rrr is not None:
            self._tp_short = _tp("short", rrr=tp_rrr)
        if confirm_delta:
            self._confirm_delta_short = True
        if risk is not None:
            self._short_risk = risk
        return self

    def apply_risk_profiles(self, risk_manager) -> None:
        """
        Wendet die gespeicherten RiskProfile auf den RiskManager an.

        Wird von BaseStrategy.logic() nach entry_rules() aufgerufen.
        Direkte Aufrufe sind nicht nötig.
        """
        if self._long_risk is not None:
            p = self._long_risk
            if p.break_even_at is not None:
                risk_manager.break_even_at(p.break_even_at, long=True, short=False)
            if p.trailing_stop is not None:
                risk_manager.trailing_stop(p.trailing_stop, long=True, short=False)
            if p.partial_tp is not None:
                risk_manager.take_profit_partial(*p.partial_tp, long=True, short=False)
        if self._short_risk is not None:
            p = self._short_risk
            if p.break_even_at is not None:
                risk_manager.break_even_at(p.break_even_at, long=False, short=True)
            if p.trailing_stop is not None:
                risk_manager.trailing_stop(p.trailing_stop, long=False, short=True)
            if p.partial_tp is not None:
                risk_manager.take_profit_partial(*p.partial_tp, long=False, short=True)

    # ── Dedup ─────────────────────────────────────────────────────────────────

    def trades_per_day(self, n: int = 1) -> "Signal":
        """Maximal n Long + n Short Signale pro Kalendertag."""
        self._dedup_mode = ("daily", n)
        return self

    def one_signal_per_day(self) -> "Signal":
        """Shortcut für trades_per_day(1)."""
        return self.trades_per_day(1)

    def one_signal_per_epoch(
        self,
        *,
        long_col: str,
        short_col: str | None = None,
    ) -> "Signal":
        """
        Maximal 1 Signal pro Gruppen-Epoch.
        long_col  : Gruppierungs-Spalte für Long  (z.B. '_bull_epoch')
        short_col : Gruppierungs-Spalte für Short (Default: gleiche wie long_col)
        """
        self._dedup_mode = ("over", long_col, short_col or long_col)
        return self

    # ── Limit Orders ──────────────────────────────────────────────────────────

    def buy_limit_order(self, price, *, expires_after: int = 5) -> "Signal":
        """Deprecated — verwende long(when=..., at=price, expires_after=n)."""
        if price is not None: self._entry_long = price
        self._limit_wait_bars_long = expires_after
        return self

    def sell_limit_order(self, price, *, expires_after: int = 5) -> "Signal":
        """Deprecated — verwende short(when=..., at=price, expires_after=n)."""
        if price is not None: self._entry_short = price
        self._limit_wait_bars_short = expires_after
        return self

    def use_limit_entry(self, *, max_wait_bars: int = 5) -> "Signal":
        """Deprecated — verwende long/short(when=..., at=..., expires_after=n)."""
        self._limit_wait_bars_long  = max_wait_bars
        self._limit_wait_bars_short = max_wait_bars
        return self

    # ── Delta Confirmation ────────────────────────────────────────────────────

    def confirm_with_delta(self, *, long: bool = True, short: bool = True) -> "Signal":
        """
        Bestätigung via Order-Flow-Delta.
        Graceful: kein Effekt wenn keine Tick-Daten vorhanden (buy_vol fehlt).

        Args:
            long  : Long-Signale mit real_buy() bestätigen (Default True)
            short : Short-Signale mit real_sell() bestätigen (Default True)

        Beispiel: nur Long bestätigen, Short läuft ohne Delta-Filter:
            strat.confirm_with_delta(short=False)
        """
        self._confirm_delta_long  = long
        self._confirm_delta_short = short
        return self

    # ── Flash Close ───────────────────────────────────────────────────────────

    def exit_when(self, condition: "Condition | pl.Expr | Sequence") -> "Signal":
        """
        Schließt eine laufende Position wenn die Bedingung auf der aktuellen
        Kerze True ist. Kein Effekt wenn kein Trade offen ist. exit_reason=10.

        Der Exit erfolgt zum Close der Kerze auf der die Bedingung feuert.
        Hat Vorrang vor SL/TP wenn beide auf derselben Kerze feuern würden.

        Akzeptiert Condition, pl.Expr und Sequence (ohne .build() nötig):

            strat.exit_when(asset.breaks_below(ny.low))   # Simples Level

            strat.exit_when(                               # Mehrstufiges Exit-Muster
                Sequence()
                .then(asset.is_bearish(),  within=3)
                .then(asset.swept_low(),   within=5)
            )
        """
        from src.signals.sequence import Sequence as _Seq
        if isinstance(condition, _Seq):
            condition = condition.build()
        self._exit_when_cond = condition
        return self

    # ── Build ─────────────────────────────────────────────────────────────────

    def build(self) -> pl.LazyFrame:
        """
        Materialisiert alle Bedingungen → fertiger LazyFrame mit
        long_sig / short_sig / entry_* / sl_* / tp_* Spalten.
        """
        lf = self._lf
        initial_schema = frozenset(lf.collect_schema().names())

        # ── Schritt 0: Feature-Deps aufsammeln und anwenden ───────────────────
        # Quellen: Conditions (Entry-Bedingungen) + LevelExprs (SL/TP/Entry)
        seen_deps: set[str] = set()

        def _apply_deps(deps):
            for dep in deps:
                if dep.key not in seen_deps:
                    seen_deps.add(dep.key)
                    nonlocal lf
                    lf = dep.fn(lf)

        for cond in (self._long_cond, self._short_cond, self._exit_when_cond):
            if cond is not None and isinstance(cond, Condition):
                _apply_deps(cond._feature_deps)

        for holder in (self._entry_long, self._entry_short,
                       self._sl_long,    self._sl_short,
                       self._tp_long,    self._tp_short):
            if isinstance(holder, LevelExpr):
                _apply_deps(holder._deps)

        # ── Conditions extrahieren ─────────────────────────────────────────────
        long_cond  = (self._long_cond._expr  if self._long_cond  is not None else pl.lit(False)).fill_null(False)
        short_cond = (self._short_cond._expr if self._short_cond is not None else pl.lit(False)).fill_null(False)

        # ── Delta-Confirmation (graceful) ──────────────────────────────────────
        if (self._confirm_delta_long or self._confirm_delta_short) and \
                "buy_vol" in initial_schema:
            if self._confirm_delta_long:
                long_cond  = long_cond  & real_buy()
            if self._confirm_delta_short:
                short_cond = short_cond & real_sell()

        # ── Entry / SL / TP materialisieren (LevelExpr → pl.Expr unwrappen) ──
        def _expr(val): return val._expr if isinstance(val, LevelExpr) else val

        lf = lf.with_columns([
            _expr(self._entry_long).alias("entry_long"),
            _expr(self._entry_short).alias("entry_short"),
        ])
        lf = lf.with_columns([
            (_expr(self._sl_long)  if self._sl_long  is not None else (pl.col("entry_long")  - _atr(14))).alias("sl_long"),
            (_expr(self._sl_short) if self._sl_short is not None else (pl.col("entry_short") + _atr(14))).alias("sl_short"),
        ])
        lf = lf.with_columns([
            (_expr(self._tp_long)  if self._tp_long  is not None else _tp("long",  rrr=2.0)).alias("tp_long"),
            (_expr(self._tp_short) if self._tp_short is not None else _tp("short", rrr=2.0)).alias("tp_short"),
        ])

        # ── Dedup ──────────────────────────────────────────────────────────────
        _dd_drop: list[str] = []

        if isinstance(self._dedup_mode, tuple) and self._dedup_mode[0] == "daily":
            _, n_per_day = self._dedup_mode
            lf = lf.with_columns(
                pl.col("t").dt.date().cast(pl.Int32).alias("_dd_epoch")
            )
            lf = lf.with_columns([
                long_cond.alias("_dd_long"),
                short_cond.alias("_dd_short"),
            ])
            lf = lf.with_columns([
                (pl.col("_dd_long")  & (pl.col("_dd_long") .cast(pl.Int32).cum_sum().over("_dd_epoch") <= n_per_day)).alias("_dd_long"),
                (pl.col("_dd_short") & (pl.col("_dd_short").cast(pl.Int32).cum_sum().over("_dd_epoch") <= n_per_day)).alias("_dd_short"),
            ])
            long_cond  = pl.col("_dd_long")
            short_cond = pl.col("_dd_short")
            _dd_drop   = ["_dd_epoch", "_dd_long", "_dd_short"]

        elif isinstance(self._dedup_mode, tuple):
            _, long_col, short_col = self._dedup_mode
            lf = lf.with_columns([
                long_cond.alias("_dd_long"),
                short_cond.alias("_dd_short"),
            ])
            lf = lf.with_columns([
                (pl.col("_dd_long")  & (pl.col("_dd_long") .cast(pl.Int32).cum_sum().over(long_col)  == 1)).alias("_dd_long"),
                (pl.col("_dd_short") & (pl.col("_dd_short").cast(pl.Int32).cum_sum().over(short_col) == 1)).alias("_dd_short"),
            ])
            long_cond  = pl.col("_dd_long")
            short_cond = pl.col("_dd_short")
            _dd_drop   = ["_dd_long", "_dd_short"]

        # ── Signals registrieren ───────────────────────────────────────────────
        lf = trigger_long (lf, long_cond)
        lf = trigger_short(lf, short_cond)

        # ── Limit-Order-Flag (0 = Market, N = Limit mit N-Bar-Warte) ─────────
        # Pro Richtung getrennt — Long und Short können unterschiedliche Expiry haben.
        lf = lf.with_columns(
            pl.when(pl.col("long_sig"))
              .then(pl.lit(self._limit_wait_bars_long).cast(pl.Int32))
              .when(pl.col("short_sig"))
              .then(pl.lit(self._limit_wait_bars_short).cast(pl.Int32))
              .otherwise(pl.lit(0).cast(pl.Int32))
              .alias("_limit_wait_bars")
        )

        # ── Flash-Close-Bedingung (force_exit_sig) ────────────────────────────
        if self._exit_when_cond is not None:
            lf = lf.with_columns(
                self._to_expr(self._exit_when_cond).fill_null(False).alias("force_exit_sig")
            )

        # ── Temporäre Spalten aufräumen ────────────────────────────────────────
        if _dd_drop:
            lf = lf.drop(_dd_drop)

        return lf
