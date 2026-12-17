from __future__ import annotations

import polars as pl
from src.signals.builder import Condition, FeatureDep, LevelExpr, _unwrap_level
from src.indicators.momentum import rsi as _rsi


class Candle:
    """
    Accessor für die 1m-Kerze eines Assets.

    Primäres Asset (prefix=""):    Spalten h, l, o, c
    Kontext-Asset  (prefix="btc"): Spalten btc_h, btc_l, btc_o, btc_c
    """

    def __init__(self, asset_prefix: str):
        self._p = f"{asset_prefix}_" if asset_prefix else ""

    @property
    def high(self) -> pl.Expr:
        """Höchstkurs der aktuellen 1m-Kerze."""
        return pl.col(f"{self._p}h")

    @property
    def low(self) -> pl.Expr:
        """Tiefstkurs der aktuellen 1m-Kerze."""
        return pl.col(f"{self._p}l")

    @property
    def open(self) -> pl.Expr:
        """Eröffnungskurs der aktuellen 1m-Kerze."""
        return pl.col(f"{self._p}o")

    @property
    def close(self) -> pl.Expr:
        """Schlusskurs der aktuellen 1m-Kerze."""
        return pl.col(f"{self._p}c")

    def is_bullish(self) -> Condition:
        """Aktuelle 1m-Kerze ist bullisch (Close > Open)."""
        return Condition((self.close > self.open).fill_null(False))

    def is_bearish(self) -> Condition:
        """Aktuelle 1m-Kerze ist bärisch (Close < Open)."""
        return Condition((self.close < self.open).fill_null(False))


class AssetStructureMixin:
    """Swings, HTF, SMC, Candlestick-Patterns, Stop-Loss-Hilfsmethoden."""

    # ── Private Dep Helpers ───────────────────────────────────────────────────

    def _swing_dep(self) -> FeatureDep:
        left, right, tf, pfx = self._swing_bars, self._swing_bars, self._swing_tf, self._prefix
        key = f"swing_{pfx}_{left}_{right}_{tf}"
        if pfx:
            def fn(lf):
                from src.indicators.swing import SwingDetector
                return SwingDetector.compute_context(lf, context_prefix=pfx, left=left, right=right, tf=tf)
        else:
            def fn(lf):
                from src.indicators.swing import SwingDetector
                return SwingDetector.compute(lf, left=left, right=right, tf=tf)
        return FeatureDep(key, fn)

    def _fvg_dep(self) -> FeatureDep:
        def fn(lf):
            from src.indicators.fvg import fvg_zones
            return fvg_zones(lf)
        return FeatureDep("fvg_zones", fn)

    # ── Struktur ──────────────────────────────────────────────────────────────

    def _swing_h(self) -> pl.Expr:
        """Interner raw-Expr für swing_high — für Condition-Vergleiche ohne LevelExpr."""
        return pl.col(self._col("last_swing_high"))

    def _swing_l(self) -> pl.Expr:
        """Interner raw-Expr für swing_low — für Condition-Vergleiche ohne LevelExpr."""
        return pl.col(self._col("last_swing_low"))

    @property
    def swing_high(self) -> "LevelExpr":
        """
        Level des letzten bestätigten Swing Highs als LevelExpr.

        SwingDetector wird automatisch registriert — kein prepare_features() nötig.

        Direkte Verwendung als SL/TP:
            strat.long(sl=asset.swing_low, tp=asset.swing_high)
        """
        return LevelExpr(self._swing_h(), [self._swing_dep()])

    @property
    def swing_low(self) -> "LevelExpr":
        """
        Level des letzten bestätigten Swing Lows als LevelExpr.

        SwingDetector wird automatisch registriert — kein prepare_features() nötig.

        Direkte Verwendung als SL/TP:
            strat.long(sl=asset.swing_low, tp=asset.swing_high)
        """
        return LevelExpr(self._swing_l(), [self._swing_dep()])

    def tf(self, timeframe: str) -> "AssetHTF":
        """
        HTF-Candle-Accessor. Gibt den letzten abgeschlossenen HTF-Candle zurück.

        Alle Methoden des Assets sind auf dem HTF-Objekt verfügbar:
            asset.tf("30").is_inside_bar()
            asset.tf("4h").is_bearish()
            asset.tf("30").shift(1).high   ← vorherige 30m-Candle

        Timeframe-Format:
            Sekunden: "15s", "30s"
            Minuten:  "1", "5", "15", "30"  (ganzzahl, kein suffix)
            Stunden:  "1h", "4h", "12h"
            Daily:    "1d" · Weekly: "1w" · Monthly: "1m"

        MTFProcessor-Dep wird automatisch registriert — kein prepare_features() nötig.

        Kontext-Asset:
            btc.tf("5").high          → btcusdt 5m High
        """
        return AssetHTF(self._prefix, timeframe)

    # ── SMC ───────────────────────────────────────────────────────────────────

    def swept_high(self, level: "LevelExpr | pl.Expr | None" = None) -> Condition:
        """
        Liquidity Sweep über ein Level: Wick bricht darüber, Close schließt darunter zurück.

        Ohne Argument: verwendet den letzten Swing High (SwingDetector auto-registriert).

        Verwendung:
            asset.swept_high()                         # → Swing High
            asset.swept_high(asset.tf("30").shift(1).high)  # → HTF High der Vorperiode
            asset.swept_high(session.high)             # → Session High
        """
        if level is None:
            sh = self._swing_h()
            return Condition(
                ((self.high > sh) & (self.close < sh)).fill_null(False),
                _feature_deps=[self._swing_dep()],
            )
        lvl_expr, deps = _unwrap_level(level)
        return Condition(
            ((self.high > lvl_expr) & (self.close < lvl_expr)).fill_null(False),
            _feature_deps=deps,
        )

    def swept_low(self, level: "LevelExpr | pl.Expr | None" = None) -> Condition:
        """
        Liquidity Sweep unter ein Level: Wick bricht darunter, Close schließt darüber zurück.

        Ohne Argument: verwendet den letzten Swing Low (SwingDetector auto-registriert).

        Verwendung:
            asset.swept_low()                         # → Swing Low
            asset.swept_low(asset.tf("30").shift(1).low)   # → HTF Low der Vorperiode
            asset.swept_low(session.low)              # → Session Low
        """
        if level is None:
            sl = self._swing_l()
            return Condition(
                ((self.low < sl) & (self.close > sl)).fill_null(False),
                _feature_deps=[self._swing_dep()],
            )
        lvl_expr, deps = _unwrap_level(level)
        return Condition(
            ((self.low < lvl_expr) & (self.close > lvl_expr)).fill_null(False),
            _feature_deps=deps,
        )

    def higher_high(self) -> Condition:
        """
        Neuer bestätigter Swing High liegt über dem vorherigen bestätigten Swing High.

        Feuert nur auf der Bestätigungsbar eines neuen Pivots.
        """
        sh = self._swing_h()
        return Condition(
            (sh > sh.shift(1)).fill_null(False),
            _feature_deps=[self._swing_dep()],
        )

    def lower_low(self) -> Condition:
        """
        Neuer bestätigter Swing Low liegt unter dem vorherigen bestätigten Swing Low.

        Feuert nur auf der Bestätigungsbar eines neuen Pivots.
        """
        sl = self._swing_l()
        return Condition(
            (sl < sl.shift(1)).fill_null(False),
            _feature_deps=[self._swing_dep()],
        )

    def break_of_structure_bull(self) -> Condition:
        """
        Bullischer Break of Structure: Close schließt über dem letzten bestätigten Swing High.
        """
        return Condition(
            (pl.col(self._col("c")) > self._swing_h()).fill_null(False),
            _feature_deps=[self._swing_dep()],
        )

    def break_of_structure_bear(self) -> Condition:
        """
        Bärischer Break of Structure: Close schließt unter dem letzten bestätigten Swing Low.
        """
        return Condition(
            (pl.col(self._col("c")) < self._swing_l()).fill_null(False),
            _feature_deps=[self._swing_dep()],
        )

    def _in_fvg(self, *, is_bull: bool, mode: str) -> Condition:
        kind   = "bull" if is_bull else "bear"
        top    = pl.col(self._col(f"active_{kind}_fvg_top"))
        bottom = pl.col(self._col(f"active_{kind}_fvg_bottom"))
        price  = (self.low if is_bull else self.high) if mode == "wick" else self.close
        return Condition(
            ((price >= bottom) & (price <= top)).fill_null(False),
            _feature_deps=[self._fvg_dep()],
        )

    def in_bull_fvg(self, *, mode: str = "wick") -> Condition:
        """
        Preis liegt in der aktiven bullischen FVG-Zone.

        mode="wick"  → Low berührt Zone (sensitiver)
        mode="close" → Close liegt innerhalb der Zone
        """
        return self._in_fvg(is_bull=True, mode=mode)

    def in_bear_fvg(self, *, mode: str = "wick") -> Condition:
        """
        Preis liegt in der aktiven bärischen FVG-Zone.

        mode="wick"  → High berührt Zone
        mode="close" → Close liegt innerhalb der Zone
        """
        return self._in_fvg(is_bull=False, mode=mode)

    @property
    def bull_fvg_top(self) -> LevelExpr:
        """Obere Kante der aktiven bullischen FVG-Zone."""
        return LevelExpr(pl.col(self._col("active_bull_fvg_top")), [self._fvg_dep()])

    @property
    def bull_fvg_bottom(self) -> LevelExpr:
        """Untere Kante der aktiven bullischen FVG-Zone."""
        return LevelExpr(pl.col(self._col("active_bull_fvg_bottom")), [self._fvg_dep()])

    @property
    def bear_fvg_top(self) -> LevelExpr:
        """Obere Kante der aktiven bärischen FVG-Zone."""
        return LevelExpr(pl.col(self._col("active_bear_fvg_top")), [self._fvg_dep()])

    @property
    def bear_fvg_bottom(self) -> LevelExpr:
        """Untere Kante der aktiven bärischen FVG-Zone."""
        return LevelExpr(pl.col(self._col("active_bear_fvg_bottom")), [self._fvg_dep()])

    @property
    def bull_fvg_midpoint(self) -> LevelExpr:
        """Mitte der aktiven bullischen FVG-Zone."""
        return (self.bull_fvg_top + self.bull_fvg_bottom) / 2

    @property
    def bear_fvg_midpoint(self) -> LevelExpr:
        """Mitte der aktiven bärischen FVG-Zone."""
        return (self.bear_fvg_top + self.bear_fvg_bottom) / 2

    # ── Candlestick-Pattern Helpers ───────────────────────────────────────────

    def _body(self, n: int = 0) -> pl.Expr:
        return (self._c(n) - self._o(n)).abs()

    def _range(self, n: int = 0) -> pl.Expr:
        return self._h(n) - self._l(n)

    def _body_ratio(self, n: int = 0) -> pl.Expr:
        return self._body(n) / self._range(n).replace(0, None)

    def _upper_wick(self, n: int = 0) -> pl.Expr:
        return self._h(n) - pl.max_horizontal(self._o(n), self._c(n))

    def _lower_wick(self, n: int = 0) -> pl.Expr:
        return pl.min_horizontal(self._o(n), self._c(n)) - self._l(n)

    # ── Candlestick-Patterns ──────────────────────────────────────────────────

    def is_doji(self, *, threshold: float = 0.1) -> Condition:
        """
        Doji — Body < threshold × Range (Unentschlossenheit).

        threshold=0.1 → Body max 10 % der H-L-Spanne.
        """
        return Condition(self._body_ratio().lt(threshold).fill_null(False))

    def is_inside_bar(self) -> Condition:
        """
        Inside Bar — Kompressionsphase (2 Kerzen).

        Aktuelle Range vollständig innerhalb der vorherigen:
          High < High(1)  UND  Low > Low(1)
        """
        return Condition(
            (self._h().lt(self._h(1)) & self._l().gt(self._l(1))).fill_null(False)
        )

    def is_outside_bar(self) -> Condition:
        """
        Outside Bar — Expansionsphase (2 Kerzen).

        Aktuelle Range überspannt die vorherige vollständig:
          High > High(1)  UND  Low < Low(1)
        """
        return Condition(
            (self._h().gt(self._h(1)) & self._l().lt(self._l(1))).fill_null(False)
        )

    def is_engulfing_bull(self) -> Condition:
        """
        Bullisches Engulfing (2 Kerzen, Body-basiert).

        Kerze 1: bärisch · Kerze 0: bullisch, Body überspannt Kerze-1-Body.
        """
        return Condition((
            self._c().gt(self._o())
            & self._c(1).lt(self._o(1))
            & self._c().ge(self._o(1))
            & self._o().le(self._c(1))
        ).fill_null(False))

    def is_engulfing_bear(self) -> Condition:
        """
        Bärisches Engulfing (2 Kerzen, Body-basiert).

        Kerze 1: bullisch · Kerze 0: bärisch, Body überspannt Kerze-1-Body.
        """
        return Condition((
            self._c().lt(self._o())
            & self._c(1).gt(self._o(1))
            & self._c().le(self._o(1))
            & self._o().ge(self._c(1))
        ).fill_null(False))

    def is_pin_bar_bull(self, *, wick_ratio: float = 2.0) -> Condition:
        """
        Bullischer Pin Bar / Hammer (1 Kerze).

        Unterer Wick ≥ wick_ratio × Body.
        """
        return Condition(
            self._lower_wick().ge(self._body() * wick_ratio).fill_null(False)
        )

    def is_pin_bar_bear(self, *, wick_ratio: float = 2.0) -> Condition:
        """
        Bärischer Pin Bar / Shooting Star (1 Kerze).

        Oberer Wick ≥ wick_ratio × Body.
        """
        return Condition(
            self._upper_wick().ge(self._body() * wick_ratio).fill_null(False)
        )

    def is_three_white_soldiers(self) -> Condition:
        """
        Three White Soldiers (3 Kerzen).

        Drei aufeinanderfolgende bullische Kerzen mit steigendem Close.
        """
        return Condition((
            self._c().gt(self._o())
            & self._c(1).gt(self._o(1))
            & self._c(2).gt(self._o(2))
            & self._c().gt(self._c(1))
            & self._c(1).gt(self._c(2))
            & self._o().ge(self._o(1)) & self._o().le(self._c(1))
            & self._o(1).ge(self._o(2)) & self._o(1).le(self._c(2))
        ).fill_null(False))

    def is_three_black_crows(self) -> Condition:
        """
        Three Black Crows (3 Kerzen).

        Drei aufeinanderfolgende bärische Kerzen mit fallendem Close.
        """
        return Condition((
            self._c().lt(self._o())
            & self._c(1).lt(self._o(1))
            & self._c(2).lt(self._o(2))
            & self._c().lt(self._c(1))
            & self._c(1).lt(self._c(2))
            & self._o().le(self._o(1)) & self._o().ge(self._c(1))
            & self._o(1).le(self._o(2)) & self._o(1).ge(self._c(2))
        ).fill_null(False))

    def is_morning_star(self, *, min_body_ratio: float = 0.5) -> Condition:
        """
        Morning Star — Bullische 3-Kerzen-Umkehr.

        Kerze 2: große bärische Kerze · Kerze 1: Doji/klein · Kerze 0: große bullische Kerze
        """
        midpoint_2 = (self._o(2) + self._c(2)) / 2
        return Condition((
            self._c(2).lt(self._o(2))
            & self._body_ratio(2).ge(min_body_ratio)
            & self._body_ratio(1).lt(min_body_ratio)
            & self._c(1).lt(self._c(2))
            & self._c().gt(self._o())
            & self._c().gt(midpoint_2)
        ).fill_null(False))

    def is_evening_star(self, *, min_body_ratio: float = 0.5) -> Condition:
        """
        Evening Star — Bärische 3-Kerzen-Umkehr.

        Kerze 2: große bullische Kerze · Kerze 1: Doji/klein · Kerze 0: große bärische Kerze
        """
        midpoint_2 = (self._o(2) + self._c(2)) / 2
        return Condition((
            self._c(2).gt(self._o(2))
            & self._body_ratio(2).ge(min_body_ratio)
            & self._body_ratio(1).lt(min_body_ratio)
            & self._c(1).gt(self._c(2))
            & self._c().lt(self._o())
            & self._c().lt(midpoint_2)
        ).fill_null(False))

    # ── Stop Loss ─────────────────────────────────────────────────────────────

    def swing_sl(self, *, side: str, atr_period: int, buffer: float) -> "LevelExpr":
        """
        Stop Loss am Swing-Level dieses Assets + ATR-Puffer.

        SwingDetector wird automatisch registriert — kein prepare_features() nötig.

        side="short" → SL über swing_high
        side="long"  → SL unter swing_low

        Args:
            side:       "long" oder "short"
            atr_period: ATR-Periode
            buffer:     ATR-Multiplikator für Abstand zum Swing-Level
        """
        from src.indicators.momentum import atr as _atr
        atr_expr = _atr(atr_period)
        if side == "short":
            return self.swing_high + atr_expr * buffer
        return self.swing_low - atr_expr * buffer


class AssetHTF(AssetStructureMixin):
    """
    Accessor für HTF-Spalten eines Assets (Ergebnis von MTFProcessor).

    Erzeugt via asset.tf(timeframe) — nie direkt instanziieren.

    Alle Methoden von AssetStructureMixin sind automatisch auf HTF-Daten verfügbar:
        asset.tf("30").is_inside_bar()        ← 30m Inside Bar
        asset.tf("4h").is_engulfing_bull()    ← 4h Engulfing
        asset.tf("30").higher_high()          ← 30m Higher High
        asset.tf("30").shift(1).high          ← High der vorherigen 30m-Candle

    MTFProcessor-Dep wird automatisch registriert — kein prepare_features() nötig.

    Neu hinzugefügte Methoden in AssetStructureMixin sind ohne weiteren Aufwand
    auf diesem Objekt verfügbar.
    """

    _HTF_OHLC: dict[str, str] = {"h": "high", "l": "low", "o": "open", "c": "close"}

    def __init__(self, asset_prefix: str, timeframe: str, *, _shift: int = 0):
        p                  = f"{asset_prefix}_" if asset_prefix else ""
        self._pfx          = f"{p}htf_{timeframe}"
        self._tf           = timeframe
        self._asset_prefix = asset_prefix
        self._close_src    = f"{p}c"
        self._shift        = _shift
        # AssetStructureMixin-Kompatibilität
        self._prefix       = asset_prefix
        self._p            = p
        self._swing_bars   = 5
        self._swing_tf     = "5"

    # ── Column mapping ────────────────────────────────────────────────────────

    def _col(self, name: str) -> str:
        """OHLCV-Buchstaben werden auf HTF-Spaltennamen gemappt; alles andere nutzt den Asset-Prefix."""
        mapped = self._HTF_OHLC.get(name)
        if mapped is not None:
            return f"{self._pfx}_{mapped}"
        return f"{self._p}{name}"

    # ── OHLCV helpers (nutzen HTF-Spalten + Shift) ────────────────────────────

    def _h(self, n: int = 0) -> pl.Expr:
        e = pl.col(f"{self._pfx}_high")
        total = n + self._shift
        return e.shift(total) if total else e

    def _l(self, n: int = 0) -> pl.Expr:
        e = pl.col(f"{self._pfx}_low")
        total = n + self._shift
        return e.shift(total) if total else e

    def _o(self, n: int = 0) -> pl.Expr:
        e = pl.col(f"{self._pfx}_open")
        total = n + self._shift
        return e.shift(total) if total else e

    def _c(self, n: int = 0) -> pl.Expr:
        e = pl.col(f"{self._pfx}_close")
        total = n + self._shift
        return e.shift(total) if total else e

    # ── Shift ────────────────────────────────────────────────────────────────

    def shift(self, n: int = 1) -> "AssetHTF":
        """
        Gibt eine verschobene Sicht auf diesen Timeframe zurück.

        asset.tf("30").shift(1).high              → High der vorherigen 30m-Candle
        asset.tf("30").is_above(asset.tf("30").shift(1).high)
        """
        return AssetHTF(self._asset_prefix, self._tf, _shift=self._shift + n)

    # ── Auto dep injection für geerbte Methoden ───────────────────────────────

    def __getattribute__(self, name: str):
        val = object.__getattribute__(self, name)
        if (
            not name.startswith("_")
            and callable(val)
            and name not in AssetHTF.__dict__
        ):
            _s = self
            def wrapper(*args, _f=val, _asset=_s, **kwargs):
                result = _f(*args, **kwargs)
                if isinstance(result, Condition):
                    dep = object.__getattribute__(_asset, "_mtf_dep")()
                    return Condition(result._expr, _feature_deps=[dep] + result._feature_deps)
                return result
            return wrapper
        return val

    # ── Deps ──────────────────────────────────────────────────────────────────

    def _mtf_dep(self) -> FeatureDep:
        tf, pfx = self._tf, self._asset_prefix
        key = f"mtf_{pfx or 'primary'}_{tf}"
        if pfx:
            def fn(lf):
                from src.indicators.mtf import MTFProcessor
                return MTFProcessor.resample_context(lf, context_prefix=pfx, timeframe=tf)
        else:
            def fn(lf):
                from src.indicators.mtf import MTFProcessor
                return MTFProcessor.resample(lf, timeframe=tf)
        return FeatureDep(key, fn)

    def _htf_indicator_dep(self, out_col: str, indicator_fn) -> FeatureDep:
        """Resampled close auf HTF, wendet indicator_fn an, joined zurück."""
        tf, src = self._tf, self._close_src
        key = f"htf_ind_{tf}_{out_col}"

        def compute(lf: pl.LazyFrame) -> pl.LazyFrame:
            if out_col in lf.collect_schema().names():
                return lf
            from src.indicators.mtf import _parse_timeframe
            polars_tf = _parse_timeframe(tf)
            tmp = "__htf_ind_src"
            htf = (
                lf.select(["t", src])
                  .with_columns(pl.col("t").set_sorted())
                  .group_by_dynamic("t", every=polars_tf, closed="left", label="left")
                  .agg(pl.col(src).last().alias(tmp))
                  .with_columns(indicator_fn(tmp).alias(out_col))
                  .with_columns(pl.col("t").dt.offset_by(polars_tf).alias("t"))
                  .with_columns(pl.col("t").set_sorted())
            )
            return (
                lf.with_columns(pl.col("t").set_sorted())
                  .join_asof(htf.select(["t", out_col]), on="t", strategy="backward")
            )
        return FeatureDep(key, compute)

    # ── HTF Break ─────────────────────────────────────────────────────────────

    def _htf_break_dep(self, *, ny_open_filter: bool = False) -> FeatureDep:
        tf = self._tf
        key = f"htf_break_primary_{tf}_ny{int(ny_open_filter)}"

        def fn(lf):
            from src.indicators.mtf import MTFProcessor
            from src.indicators.htf_break import htf_bearish_break
            lf = MTFProcessor.resample(lf, tf)
            return htf_bearish_break(lf, tf, ny_open_filter=ny_open_filter)

        return FeatureDep(key, fn)

    def _htf_bull_break_dep(self, *, ny_open_filter: bool = False) -> FeatureDep:
        tf = self._tf
        key = f"htf_bull_break_primary_{tf}_ny{int(ny_open_filter)}"

        def fn(lf):
            from src.indicators.mtf import MTFProcessor
            from src.indicators.htf_break import htf_bullish_break
            lf = MTFProcessor.resample(lf, tf)
            return htf_bullish_break(lf, tf, ny_open_filter=ny_open_filter)

        return FeatureDep(key, fn)

    def bearish_break_setup(self, *, ny_open_filter: bool = False) -> "Condition":
        """
        Bärischer Break des letzten bullischen HTF-Candle-Lows.

        Feuert auf dem ersten Basis-Bar nach Abschluss einer HTF-Candle die:
          (a) bärisch ist
          (b) kein neues HTF-Hoch macht (High < vorheriges HTF-High)
          (c) das Low der letzten bullischen HTF-Candle bricht

        ny_open_filter=True: Nur gültig wenn die Opening-Candle der NY-Session bullisch war.
        """
        col = f"setup_{self._tf}m"
        return Condition(
            pl.col(col).fill_null(False),
            _feature_deps=[self._htf_break_dep(ny_open_filter=ny_open_filter)],
        )

    @property
    def reference_low(self) -> pl.Expr:
        """Low der zuletzt abgeschlossenen bullischen HTF-Candle (Reference Low)."""
        return pl.col(f"ref_low_{self._tf}m")

    def bullish_break_setup(self, *, ny_open_filter: bool = False) -> "Condition":
        """
        Bullischer Break des letzten bärischen HTF-Candle-Highs.

        Feuert auf dem ersten Basis-Bar nach Abschluss einer HTF-Candle die:
          (a) bullisch ist
          (b) kein neues HTF-Tief macht (Low > vorheriges HTF-Low)
          (c) das High der letzten bärischen HTF-Candle bricht

        ny_open_filter=True: Nur gültig wenn die Opening-Candle der NY-Session bärisch war.
        """
        col = f"setup_{self._tf}m_bull"
        return Condition(
            pl.col(col).fill_null(False),
            _feature_deps=[self._htf_bull_break_dep(ny_open_filter=ny_open_filter)],
        )

    @property
    def reference_high(self) -> pl.Expr:
        """High der zuletzt abgeschlossenen bärischen HTF-Candle (Reference High)."""
        return pl.col(f"ref_high_{self._tf}m")

    # ── OHLC Properties ───────────────────────────────────────────────────────

    @property
    def high(self) -> LevelExpr:
        """High des letzten abgeschlossenen HTF-Candles."""
        return LevelExpr(self._h(), [self._mtf_dep()])

    @property
    def low(self) -> LevelExpr:
        """Low des letzten abgeschlossenen HTF-Candles."""
        return LevelExpr(self._l(), [self._mtf_dep()])

    @property
    def open(self) -> LevelExpr:
        """Open des letzten abgeschlossenen HTF-Candles."""
        return LevelExpr(self._o(), [self._mtf_dep()])

    @property
    def close(self) -> LevelExpr:
        """Close des letzten abgeschlossenen HTF-Candles."""
        return LevelExpr(self._c(), [self._mtf_dep()])

    # ── Candle-Richtung ───────────────────────────────────────────────────────

    def is_bullish(self) -> Condition:
        """Letzter abgeschlossener HTF-Candle ist bullisch (Close > Open)."""
        return Condition(
            pl.col(f"{self._pfx}_bull").fill_null(False),
            _feature_deps=[self._mtf_dep()],
        )

    def is_bearish(self) -> Condition:
        """Letzter abgeschlossener HTF-Candle ist bärisch (Close < Open)."""
        return Condition(
            ~pl.col(f"{self._pfx}_bull").fill_null(True),
            _feature_deps=[self._mtf_dep()],
        )

    def is_above(self, level) -> Condition:
        """HTF-Close liegt über dem angegebenen Level."""
        expr, deps = _unwrap_level(level)
        return Condition(
            (self._c() > expr).fill_null(False),
            _feature_deps=[self._mtf_dep()] + list(deps),
        )

    def is_below(self, level) -> Condition:
        """HTF-Close liegt unter dem angegebenen Level."""
        expr, deps = _unwrap_level(level)
        return Condition(
            (self._c() <= expr).fill_null(False),
            _feature_deps=[self._mtf_dep()] + list(deps),
        )

    # ── Momentum auf nativem HTF ───────────────────────────────────────────────

    def rsi_above(self, threshold: float, *, period: int = 14) -> Condition:
        """
        RSI > threshold — berechnet auf nativen HTF-Closes.

        Args:
            threshold: RSI-Schwellwert (0–100)
            period:    RSI-Periode in HTF-Kerzen (Default 14)
        """
        col = f"{self._pfx}_rsi_{period}"
        dep = self._htf_indicator_dep(col, lambda src: _rsi(period, col=src))
        return Condition(
            pl.col(col).fill_null(50.0) > threshold,
            _feature_deps=[dep],
        )

    def rsi_below(self, threshold: float, *, period: int = 14) -> Condition:
        """
        RSI < threshold — berechnet auf nativen HTF-Closes.

        Args:
            threshold: RSI-Schwellwert (0–100)
            period:    RSI-Periode in HTF-Kerzen (Default 14)
        """
        col = f"{self._pfx}_rsi_{period}"
        dep = self._htf_indicator_dep(col, lambda src: _rsi(period, col=src))
        return Condition(
            pl.col(col).fill_null(50.0) < threshold,
            _feature_deps=[dep],
        )

    def above_sma(self, period: int = 200) -> Condition:
        """
        HTF-Close liegt über dem Simple Moving Average.

        Berechnet auf nativen HTF-Closes — z.B. 200-Perioden-SMA auf 4h-Kerzen.

        Verwendung:
            asset.tf(TF.H4).above_sma(200)   → Trend-Bias aufwärts auf 4h
            asset.tf(TF.D1).above_sma(50)    → Daily-Trend-Filter

        Args:
            period: SMA-Periode in HTF-Kerzen (Default 200)
        """
        col = f"{self._pfx}_sma_{period}"
        dep = self._htf_indicator_dep(col, lambda src: pl.col(src).rolling_mean(period))
        return Condition(
            (pl.col(f"{self._pfx}_close") > pl.col(col)).fill_null(False),
            _feature_deps=[dep],
        )

    def below_sma(self, period: int = 200) -> Condition:
        """
        HTF-Close liegt unter dem Simple Moving Average.

        Args:
            period: SMA-Periode in HTF-Kerzen (Default 200)
        """
        col = f"{self._pfx}_sma_{period}"
        dep = self._htf_indicator_dep(col, lambda src: pl.col(src).rolling_mean(period))
        return Condition(
            (pl.col(f"{self._pfx}_close") < pl.col(col)).fill_null(False),
            _feature_deps=[dep],
        )

    # ── VWAP-Deviation-Bänder auf nativem HTF ──────────────────────────────────

    def _htf_vwap_dev_dep(self, length: int, dev_type: str) -> FeatureDep:
        """
        Resampled Close+Volumen auf HTF, berechnet rollierenden gewichteten
        Mittelwert + Abweichung (stdev oder mad) auf der HTF-Serie, joined zurück.
        """
        tf, close_src = self._tf, self._close_src
        volume_src = f"{self._p}v"
        n = int(length)
        close_col = f"{self._pfx}_vwdev_close_{n}"
        mean_col  = f"{self._pfx}_vwdev_mean_{n}"
        dev_col   = f"{self._pfx}_vwdev_{dev_type}_{n}"
        key = f"htf_vwdev_{tf}_{dev_type}_{n}"

        def compute(lf: pl.LazyFrame) -> pl.LazyFrame:
            if dev_col in lf.collect_schema().names():
                return lf
            from src.indicators.mtf import _parse_timeframe
            from src.indicators.vwap_deviation import vwap_mad, vwap_mean, vwap_stdev
            polars_tf = _parse_timeframe(tf)
            tmp_c, tmp_v = "__htf_vwdev_c", "__htf_vwdev_v"
            dev_fn = vwap_stdev if dev_type == "stdev" else vwap_mad
            htf = (
                lf.select(["t", close_src, volume_src])
                  .with_columns(pl.col("t").set_sorted())
                  .group_by_dynamic("t", every=polars_tf, closed="left", label="left")
                  .agg([
                      pl.col(close_src).last().alias(tmp_c),
                      pl.col(volume_src).sum().alias(tmp_v),
                  ])
                  .with_columns([
                      pl.col(tmp_c).alias(close_col),
                      vwap_mean(n, tmp_c, tmp_v).alias(mean_col),
                      dev_fn(n, tmp_c, tmp_v).alias(dev_col),
                  ])
                  .with_columns(pl.col("t").dt.offset_by(polars_tf).alias("t"))
                  .with_columns(pl.col("t").set_sorted())
            )
            return (
                lf.with_columns(pl.col("t").set_sorted())
                  .join_asof(htf.select(["t", close_col, mean_col, dev_col]), on="t", strategy="backward")
            )
        return FeatureDep(key, compute)

    def _htf_vwap_dev_band(self, *, is_upper: bool, mult: float, length: int, dev_type: str) -> "LevelExpr":
        n = int(length)
        mean_col = f"{self._pfx}_vwdev_mean_{n}"
        dev_col  = f"{self._pfx}_vwdev_{dev_type}_{n}"
        dep = self._htf_vwap_dev_dep(n, dev_type)
        sign = 1.0 if is_upper else -1.0
        expr = pl.col(mean_col) + pl.col(dev_col) * mult * sign
        return LevelExpr(expr, [dep])

    def vwap_dev_upper(self, *, mult: float = 2.0, length: int = 60, dev_type: str = "stdev") -> "LevelExpr":
        """
        Oberes VWAP-Deviation-Band auf nativem HTF: vwmean + mult × Abweichung.

        dev_type: "stdev" (Default, empfindlicher ggü. Ausreißern) oder "mad"
        (Average Deviation, robuster/enger).

        Args:
            mult:     Anzahl Abweichungen über dem Mittelwert (Default 2.0)
            length:   Rollierendes Fenster in HTF-Kerzen (Default 60)
            dev_type: "stdev" oder "mad"
        """
        return self._htf_vwap_dev_band(is_upper=True, mult=mult, length=length, dev_type=dev_type)

    def vwap_dev_lower(self, *, mult: float = 2.0, length: int = 60, dev_type: str = "stdev") -> "LevelExpr":
        """
        Unteres VWAP-Deviation-Band auf nativem HTF: vwmean − mult × Abweichung.

        Args:
            mult:     Anzahl Abweichungen unter dem Mittelwert (Default 2.0)
            length:   Rollierendes Fenster in HTF-Kerzen (Default 60)
            dev_type: "stdev" oder "mad"
        """
        return self._htf_vwap_dev_band(is_upper=False, mult=mult, length=length, dev_type=dev_type)

    def above_vwap_dev(self, *, mult: float = 2.0, length: int = 60, dev_type: str = "stdev") -> Condition:
        """
        HTF-Close liegt über dem oberen VWAP-Deviation-Band ("rote Zone").

        Vergleicht gegen die eigene, selbst mitgejointe HTF-Close-Spalte dieser
        Dep (nicht self._c()/_mtf_dep()) — self-contained, kein zusätzlicher
        .tf(...).is_bullish()/.close-Aufruf an anderer Stelle nötig.
        """
        n = int(length)
        close_col = f"{self._pfx}_vwdev_close_{n}"
        level = self.vwap_dev_upper(mult=mult, length=length, dev_type=dev_type)
        return Condition((pl.col(close_col) > level.expr).fill_null(False), _feature_deps=level._deps)

    def below_vwap_dev(self, *, mult: float = 2.0, length: int = 60, dev_type: str = "stdev") -> Condition:
        """
        HTF-Close liegt unter dem unteren VWAP-Deviation-Band ("grüne Zone").

        Self-contained wie above_vwap_dev() — siehe dort.
        """
        n = int(length)
        close_col = f"{self._pfx}_vwdev_close_{n}"
        level = self.vwap_dev_lower(mult=mult, length=length, dev_type=dev_type)
        return Condition((pl.col(close_col) < level.expr).fill_null(False), _feature_deps=level._deps)

    # ── OBV-RSI auf nativem HTF ─────────────────────────────────────────────────

    def _htf_obv_rsi_dep(self, period: int) -> FeatureDep:
        """Resampled Close+Volumen auf HTF, berechnet OBV, dann RSI auf OBV, joined zurück."""
        tf, close_src = self._tf, self._close_src
        volume_src = f"{self._p}v"
        p = int(period)
        out_col = f"{self._pfx}_obv_rsi_{p}"
        key = f"htf_obv_rsi_{tf}_{p}"

        def compute(lf: pl.LazyFrame) -> pl.LazyFrame:
            if out_col in lf.collect_schema().names():
                return lf
            from src.indicators.mtf import _parse_timeframe
            from src.indicators.obv import obv as _obv
            polars_tf = _parse_timeframe(tf)
            tmp_c, tmp_v, tmp_obv = "__htf_obv_c", "__htf_obv_v", "__htf_obv_val"
            htf = (
                lf.select(["t", close_src, volume_src])
                  .with_columns(pl.col("t").set_sorted())
                  .group_by_dynamic("t", every=polars_tf, closed="left", label="left")
                  .agg([
                      pl.col(close_src).last().alias(tmp_c),
                      pl.col(volume_src).sum().alias(tmp_v),
                  ])
                  .with_columns(_obv(tmp_c, tmp_v).alias(tmp_obv))
                  .with_columns(_rsi(p, col=tmp_obv).alias(out_col))
                  .with_columns(pl.col("t").dt.offset_by(polars_tf).alias("t"))
                  .with_columns(pl.col("t").set_sorted())
            )
            return (
                lf.with_columns(pl.col("t").set_sorted())
                  .join_asof(htf.select(["t", out_col]), on="t", strategy="backward")
            )
        return FeatureDep(key, compute)

    def obv_rsi_above(self, threshold: float, *, period: int = 5) -> Condition:
        """
        OBV-RSI (RSI auf On-Balance-Volume statt Preis) > threshold — auf nativem HTF.

        Args:
            threshold: RSI-Schwellwert (0–100)
            period:    RSI-Periode in HTF-Kerzen (Default 5)
        """
        p = int(period)
        col = f"{self._pfx}_obv_rsi_{p}"
        dep = self._htf_obv_rsi_dep(p)
        return Condition((pl.col(col).fill_null(50.0) > threshold), _feature_deps=[dep])

    def obv_rsi_below(self, threshold: float, *, period: int = 5) -> Condition:
        """
        OBV-RSI < threshold — auf nativem HTF.

        Args:
            threshold: RSI-Schwellwert (0–100)
            period:    RSI-Periode in HTF-Kerzen (Default 5)
        """
        p = int(period)
        col = f"{self._pfx}_obv_rsi_{p}"
        dep = self._htf_obv_rsi_dep(p)
        return Condition((pl.col(col).fill_null(50.0) < threshold), _feature_deps=[dep])
