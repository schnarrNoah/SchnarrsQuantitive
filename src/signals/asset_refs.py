from __future__ import annotations

import polars as pl
from src.signals.builder import Condition, FeatureDep


class CandleReferenceAccessor:
    """
    Accessor für eine N-Candle Referenz-Candle (höchstes H oder tiefstes L).

    Wird über Asset.highest_high_ref() / Asset.lowest_low_ref() erzeugt.

    Methoden:
        .price()              → pl.Expr  — Preislevel der Referenz-Candle
                                           (H für highest_high, L für lowest_low)
        .field(name)          → pl.Expr  — Beliebiges Feld: "h", "l", "o", "c", "t", "idx"
        .is_fresh(max_bars=N) → Condition — Referenz-Candle liegt max N Bars zurück
                                            + registriert FeatureDep automatisch

    Kausalitäts-Garantie:
        Die Referenz-Candle liegt immer ≥ 1 Bar in der Vergangenheit.
        Die aktuelle Candle ist nie Teil des Fensters.

    Typisches Muster:
        ref = asset.highest_high_ref(window=3)
        strat.long(
            when = asset.breaks_above(ref.price()) & ref.is_fresh(max_bars=2),
            sl   = ref.field("l"),
        )
    """

    def __init__(self, prefix: str, dep: FeatureDep, *, _price_field: str = "h"):
        self._prefix      = prefix
        self._dep         = dep
        self._price_field = _price_field  # "h" für highest_high, "l" für lowest_low

    def price(self) -> pl.Expr:
        """
        Preislevel der Referenz-Candle als pl.Expr.

        Für highest_high_ref: das H der Candle mit dem höchsten High.
        Für lowest_low_ref:   das L der Candle mit dem tiefsten Low.

        Verwendung in breaks_above() / breaks_below() / long(sl=...):
            asset.breaks_above(ref.price())
            strat.long(when=..., sl=ref.price())
        """
        return pl.col(f"{self._prefix}_{self._price_field}")

    def field(self, name: str) -> pl.Expr:
        """
        Beliebiges Feld der Referenz-Candle als pl.Expr.

        Args:
            name: "h" | "l" | "o" | "c" | "t" | "idx"

        Beispiele:
            ref.field("l")    → Low der Referenz-Candle  (für Stop-Loss)
            ref.field("t")    → Timestamp                (für Sequenzen)
            ref.field("idx")  → Bars-Abstand             (1 = letzte Bar)
        """
        return pl.col(f"{self._prefix}_{name}")

    def is_fresh(self, *, max_bars: int) -> Condition:
        """
        Condition: Referenz-Candle liegt maximal `max_bars` Bars zurück.

        Registriert den FeatureDep automatisch — diese Methode ist der
        empfohlene Weg um den Dep in die Entry-Bedingung einzubinden.

        Beispiel:
            ref.is_fresh(max_bars=2)  → True wenn die Referenz-Candle
                                        0–2 Bars zurückliegt
        """
        return Condition(
            pl.col(f"{self._prefix}_idx").le(max_bars).fill_null(False),
            _feature_deps=[self._dep],
        )


class AssetRefsMixin:
    """Candle-Referenz-Methoden (highest_high_ref / lowest_low_ref)."""

    def _candle_ref_dep(self, which: str, window: int, prefix: str) -> FeatureDep:
        key = f"candle_ref_{which}_{self._prefix or 'primary'}_{window}_{prefix}"
        p   = self._p  # capture for closure

        if which == "high":
            def fn(lf):
                from src.indicators.candle_reference import highest_high_ref
                if p:
                    lf = lf.rename({f"{p}h": "h", f"{p}l": "l", f"{p}o": "o", f"{p}c": "c"})
                    lf = highest_high_ref(lf, window, prefix=prefix)
                    lf = lf.rename({"h": f"{p}h", "l": f"{p}l", "o": f"{p}o", "c": f"{p}c"})
                else:
                    lf = highest_high_ref(lf, window, prefix=prefix)
                return lf
        else:
            def fn(lf):
                from src.indicators.candle_reference import lowest_low_ref
                if p:
                    lf = lf.rename({f"{p}h": "h", f"{p}l": "l", f"{p}o": "o", f"{p}c": "c"})
                    lf = lowest_low_ref(lf, window, prefix=prefix)
                    lf = lf.rename({"h": f"{p}h", "l": f"{p}l", "o": f"{p}o", "c": f"{p}c"})
                else:
                    lf = lowest_low_ref(lf, window, prefix=prefix)
                return lf

        return FeatureDep(key, fn)

    def highest_high_ref(
        self,
        window: int,
        *,
        prefix: str | None = None,
    ) -> "CandleReferenceAccessor":
        """
        Referenz zur Candle mit dem höchsten H in den letzten `window` Bars.

        Berechnet per Zeile das Fenster [i-window .. i-1] und speichert
        die Candle mit max(H) als Spalten:
            {prefix}_h/_l/_o/_c/_t/_idx

        Der FeatureDep wird über ref.is_fresh() in die Condition eingebunden.

        Args:
            window: Anzahl zurückzuschauender Bars (z.B. 3 für "letzte 3 Candles")
            prefix: Spalten-Prefix (Default: "ref_high" bzw. "{ticker}_ref_high")

        Beispiel:
            ref = asset.highest_high_ref(window=3)
            strat.long(
                when = asset.breaks_above(ref.price()) & ref.is_fresh(max_bars=2),
                sl   = ref.field("l"),
            )
        """
        pfx = prefix or f"{self._p}ref_high".rstrip("_")
        dep = self._candle_ref_dep("high", window, pfx)
        return CandleReferenceAccessor(pfx, dep, _price_field="h")

    def lowest_low_ref(
        self,
        window: int,
        *,
        prefix: str | None = None,
    ) -> "CandleReferenceAccessor":
        """
        Referenz zur Candle mit dem tiefsten L in den letzten `window` Bars.

        Symmetrisch zu highest_high_ref() — findet min(L) statt max(H).

        Beispiel:
            ref = asset.lowest_low_ref(window=5)
            strat.short(
                when = asset.breaks_below(ref.price()) & ref.is_fresh(max_bars=3),
                sl   = ref.field("h"),
            )
        """
        pfx = prefix or f"{self._p}ref_low".rstrip("_")
        dep = self._candle_ref_dep("low", window, pfx)
        return CandleReferenceAccessor(pfx, dep, _price_field="l")
