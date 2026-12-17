"""
Asset — Universelle Sprache für Asset-Vergleiche auf L4

Kapselt den Ticker-Prefix und stellt semantische Methoden bereit.
L4-Strategien sprechen nie mehr über Spaltennamen oder Prefixe —
sie sprechen über Assets und deren Verhalten.

Verwendung in logic():

    from src.signals.asset import Asset

    eth = Asset()            # Primäres Asset  (keine Prefix, native Spalten)
    btc = Asset("btcusdt")   # Kontext-Asset   (Spalten btcusdt_c, btcusdt_h …)

    # Divergenz
    divergence_short = eth.breaks_above(eth.swing_high) & btc.is_below(btc.swing_high)

    # Multi-Timeframe
    both_bearish = eth.tf("5m").is_bearish() & btc.tf("5m").is_bearish()

    # Oder direkt:
    both_bearish = eth.aligned_bearish_with(btc, tf="5m")

Auto-FeatureDep — kein prepare_features() nötig:
    asset.swing_high / swing_low     → SwingDetector auto-registriert
    asset.tf(tf).is_bullish()        → MTFProcessor auto-registriert
    asset.in_bull_fvg() / in_bear_fvg() → fvg_zones auto-registriert
    asset.above_vwap() / below_vwap()   → vwap_daily auto-registriert
    asset.cvd_rising() / cvd_falling()  → cvd_daily auto-registriert
    session.value_area_high / low / poc → volume_profile_daily auto-registriert

Architektur-Regel:
    Asset ist ein reiner Accessor — er liest Spalten, schreibt nie.
    Kein pl.col(), kein Polars-Import auf L4.
"""

from __future__ import annotations

import polars as pl
from src.signals.builder import Condition, FeatureDep, LevelExpr, _unwrap_level

from src.signals.asset_refs import CandleReferenceAccessor, AssetRefsMixin
from src.signals.asset_structure import AssetHTF, AssetStructureMixin
from src.signals.asset_divergence import AssetDivergenceMixin
from src.signals.asset_indicators import AssetIndicatorsMixin


class Asset(AssetRefsMixin, AssetDivergenceMixin, AssetIndicatorsMixin, AssetStructureMixin):
    """
    Universeller Asset-Accessor für L4-Strategien.

    Kapselt den Ticker-Prefix vollständig. Alle Methoden geben
    pl.Expr oder Condition zurück — niemals Daten.

    Args:
        prefix: Ticker-Prefix für Kontext-Assets (z.B. "btcusdt").
                Leer-String für das primäre Asset.
    """

    def __init__(self, prefix: str = "", *, swing_bars: int = 5, swing_tf: str = "5",
                 regime_period: int = 14, hurst_period: int = 100,
                 bias_threshold: float = 50.0):
        self._prefix          = prefix
        self._p               = f"{prefix}_" if prefix else ""
        self._swing_bars      = swing_bars
        self._swing_tf        = swing_tf
        self._regime_period   = regime_period
        self._hurst_period    = hurst_period
        self._bias_threshold  = bias_threshold

    def _col(self, name: str) -> str:
        """Interner Helfer: gibt den vollständigen Spaltennamen zurück."""
        return f"{self._p}{name}"

    # ── Private OHLC-Shift-Helpers (genutzt von Patterns, Intervals, Events) ──

    def _h(self, n: int = 0) -> pl.Expr:
        e = pl.col(self._col("h"))
        return e.shift(n) if n else e

    def _l(self, n: int = 0) -> pl.Expr:
        e = pl.col(self._col("l"))
        return e.shift(n) if n else e

    def _o(self, n: int = 0) -> pl.Expr:
        e = pl.col(self._col("o"))
        return e.shift(n) if n else e

    def _c(self, n: int = 0) -> pl.Expr:
        e = pl.col(self._col("c"))
        return e.shift(n) if n else e

    # ── OHLCV ─────────────────────────────────────────────────────────────────

    @property
    def close(self) -> pl.Expr:
        """Schlusskurs dieser Kerze."""
        return pl.col(self._col("c"))

    @property
    def high(self) -> pl.Expr:
        """Höchstkurs dieser Kerze."""
        return pl.col(self._col("h"))

    @property
    def low(self) -> pl.Expr:
        """Tiefstkurs dieser Kerze."""
        return pl.col(self._col("l"))

    @property
    def open(self) -> pl.Expr:
        """Eröffnungskurs dieser Kerze."""
        return pl.col(self._col("o"))

    # ── Intervall-Referenzen ──────────────────────────────────────────────────

    def interval_high(self, from_bar: int, to_bar: int) -> pl.Expr:
        """
        Höchstes High im Intervall [from_bar .. to_bar] Bars zurück.

        from_bar: jüngste Bar des Fensters (≥ 1)
        to_bar:   älteste Bar des Fensters (> from_bar)

        Beispiele:
            asset.interval_high(1, 5)   → max(H) der letzten 5 Bars
            asset.interval_high(3, 7)   → max(H) von Bar 3 bis 7 zurück
        """
        length = to_bar - from_bar + 1
        return self._h(from_bar).rolling_max(length)

    def interval_low(self, from_bar: int, to_bar: int) -> pl.Expr:
        """
        Tiefstes Low im Intervall [from_bar .. to_bar] Bars zurück.

        Beispiele:
            asset.interval_low(1, 5)    → min(L) der letzten 5 Bars
            asset.interval_low(3, 7)    → min(L) von Bar 3 bis 7 zurück
        """
        length = to_bar - from_bar + 1
        return self._l(from_bar).rolling_min(length)

    def interval_close(self, from_bar: int, to_bar: int) -> pl.Expr:
        """Letzter Close im Intervall (= Close der jüngsten Bar = from_bar)."""
        return self._c(from_bar)

    # ── Conditions: State (dauerhaft solange wahr) ────────────────────────────

    def is_above(self, level) -> Condition:
        """Close liegt über dem angegebenen Level."""
        expr, deps = _unwrap_level(level)
        return Condition((self.close > expr).fill_null(False), _feature_deps=deps)

    def is_below(self, level) -> Condition:
        """Close liegt unter dem angegebenen Level."""
        expr, deps = _unwrap_level(level)
        return Condition((self.close <= expr).fill_null(False), _feature_deps=deps)

    def is_bullish(self) -> Condition:
        """Aktuelle Kerze ist grün (Close > Open)."""
        return Condition((self.close > self.open).fill_null(False))

    def is_bearish(self) -> Condition:
        """Aktuelle Kerze ist rot (Close < Open)."""
        return Condition((self.close < self.open).fill_null(False))

    def has_wide_body(self, *, threshold: float = 0.5) -> Condition:
        """True wenn der Kerzen-Body mehr als `threshold` × Range ausmacht."""
        body = (self._c() - self._o()).abs()
        return Condition(body > (self._h() - self._l()) * threshold)

    def has_narrow_body(self, *, threshold: float = 0.3) -> Condition:
        """True wenn der Kerzen-Body weniger als `threshold` × Range ausmacht."""
        body = (self._c() - self._o()).abs()
        return Condition(body < (self._h() - self._l()) * threshold)

    def has_upper_wick(self) -> Condition:
        """True wenn der obere Docht länger ist als der untere."""
        upper = self._h() - pl.max_horizontal(self._o(), self._c())
        lower = pl.min_horizontal(self._o(), self._c()) - self._l()
        return Condition(upper > lower)

    # ── Conditions: Events (nur beim ersten Kreuzen — kein dauerhafter State) ─

    def wick_above(self, level) -> Condition:
        """
        Kerzen-Wick steigt über `level` (High > level).

        Kein Close-Filter — feuert solange der Wick das Level berührt.
        Typischer Einsatz: Liquidity Sweep über HTF-High oder Session-High.
        """
        expr, deps = _unwrap_level(level)
        return Condition((self.high > expr).fill_null(False), _feature_deps=deps)

    def wick_below(self, level) -> Condition:
        """
        Kerzen-Wick fällt unter `level` (Low < level).

        Kein Close-Filter — feuert solange der Wick das Level berührt.
        """
        expr, deps = _unwrap_level(level)
        return Condition((self.low < expr).fill_null(False), _feature_deps=deps)

    def breaks_above(self, level) -> Condition:
        """
        Close kreuzt `level` erstmals von unten nach oben (Crossover-Event).

        Feuert nur auf der ERSTEN Kerze die über das Level schließt.
        Vorherige Kerze muss noch darunter gewesen sein.

        Unterschied zu is_above(): is_above() bleibt True solange Close > level.
        breaks_above() feuert einmalig — ideal für Swing-Durchbrüche.
        """
        expr, deps = _unwrap_level(level)
        return Condition(
            ((self.close > expr) & (self.close.shift(1) <= expr.shift(1))).fill_null(False),
            _feature_deps=deps,
        )

    def breaks_below(self, level) -> Condition:
        """
        Close kreuzt `level` erstmals von oben nach unten (Crossover-Event).

        Feuert nur auf der ERSTEN Kerze die unter das Level schließt.
        """
        expr, deps = _unwrap_level(level)
        return Condition(
            ((self.close < expr) & (self.close.shift(1) >= expr.shift(1))).fill_null(False),
            _feature_deps=deps,
        )
