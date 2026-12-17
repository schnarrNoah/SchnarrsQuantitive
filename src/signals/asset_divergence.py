from __future__ import annotations

import polars as pl
from src.signals.builder import Condition, FeatureDep


class AssetDivergenceMixin:
    """Cross-Asset-Divergenz und Order-Flow-Methoden."""

    def _cvd_dep(self) -> FeatureDep:
        def fn(lf):
            from src.indicators.cvd import cvd_daily
            return cvd_daily(lf)
        return FeatureDep("cvd_daily", fn)

    # ── Cross-Asset ───────────────────────────────────────────────────────────

    def aligned_bullish_with(self, other: "AssetDivergenceMixin", *, tf: str) -> Condition:
        """
        Beide Assets haben auf `tf` eine bullische HTF-Kerze (beide grün).

        Voraussetzung: MTFProcessor.resample() / resample_context() in prepare_features().

        Beispiel:
            eth.aligned_bullish_with(btc, tf="5m")
        """
        return self.tf(tf).is_bullish() & other.tf(tf).is_bullish()

    def aligned_bearish_with(self, other: "AssetDivergenceMixin", *, tf: str) -> Condition:
        """
        Beide Assets haben auf `tf` eine bärische HTF-Kerze (beide rot).

        Beispiel:
            eth.aligned_bearish_with(btc, tf="5m")
        """
        return self.tf(tf).is_bearish() & other.tf(tf).is_bearish()

    def outperforms(self, other: "AssetDivergenceMixin", *, lookback: int = 20) -> Condition:
        """
        self hat in den letzten `lookback` Kerzen stärker performt als other.

        Vergleich der Rolling-Returns: pct_change(lookback) von self > other.
        Voraussetzung: Kontext-Asset (z.B. Asset("btcusdt")) muss in den Daten vorhanden sein.

        Beispiel:
            eth.outperforms(btc, lookback=self.rs_lookback)
        """
        my_ret    = pl.col(self._col("c")).pct_change(lookback)
        other_ret = pl.col(other._col("c")).pct_change(lookback)
        return Condition((my_ret > other_ret).fill_null(False))

    def underperforms(self, other: "AssetDivergenceMixin", *, lookback: int = 20) -> Condition:
        """
        self hat in den letzten `lookback` Kerzen schwächer performt als other.

        Beispiel:
            eth.underperforms(btc, lookback=self.rs_lookback)
        """
        my_ret    = pl.col(self._col("c")).pct_change(lookback)
        other_ret = pl.col(other._col("c")).pct_change(lookback)
        return Condition((my_ret < other_ret).fill_null(False))

    def relative_return(self, other: "AssetDivergenceMixin", *, lookback: int = 20) -> pl.Expr:
        """
        Numerischer relativer Return: self_ret - other_ret über `lookback` Kerzen.

        Positiv = self outperformt, Negativ = self underperformt.
        Verwendbar für Threshold-Vergleiche: asset.relative_return(btc) > 0.02

        Beispiel:
            eth.relative_return(btc, lookback=20) > pl.lit(0.0)
        """
        my_ret    = pl.col(self._col("c")).pct_change(lookback)
        other_ret = pl.col(other._col("c")).pct_change(lookback)
        return (my_ret - other_ret).fill_null(0.0)

    # ── Order Flow ────────────────────────────────────────────────────────────

    def _absorbed_orders(self, *, is_sell_side: bool, delta_ratio: float) -> Condition:
        # is_sell_side=True  → aggressive sellers absorbed → bullish signal
        # is_sell_side=False → aggressive buyers absorbed  → bearish signal
        dominant  = "sell_vol" if is_sell_side else "buy_vol"
        passive   = "buy_vol"  if is_sell_side else "sell_vol"
        close_cmp = (pl.col(self._col("c")) >= pl.col(self._col("o"))) if is_sell_side \
               else (pl.col(self._col("c")) <= pl.col(self._col("o")))
        return Condition(
            pl.when(pl.col(dominant).is_not_null())
              .then((pl.col(dominant) > pl.col(passive) * delta_ratio) & close_cmp)
              .otherwise(False)
              .fill_null(False)
        )

    def absorbed_sellers(self, *, delta_ratio: float = 1.5) -> "Condition":
        """
        Aggressive Seller werden absorbiert: Verkaufsvolumen dominiert,
        aber die Kerze schließt auf oder über ihrem Open (kein Follow-through).

        Definition:
            sell_vol > buy_vol × delta_ratio   (Seller aggressiv)
            AND  close >= open                 (Preis gibt nicht nach)

        Graceful: gibt False zurück wenn buy_vol / sell_vol nicht vorhanden
        (OHLCV-only Daten ohne Tick-Quelle).

        Args:
            delta_ratio: Wie stark sell_vol buy_vol überwiegen muss (Default 1.5×)
        """
        return self._absorbed_orders(is_sell_side=True, delta_ratio=delta_ratio)

    def absorbed_buyers(self, *, delta_ratio: float = 1.5) -> "Condition":
        """
        Aggressive Buyer werden absorbiert: Kaufvolumen dominiert,
        aber die Kerze schließt auf oder unter ihrem Open (kein Follow-through).

        Definition:
            buy_vol > sell_vol × delta_ratio   (Buyer aggressiv)
            AND  close <= open                 (Preis steigt nicht)

        Graceful: gibt False zurück wenn buy_vol / sell_vol nicht vorhanden.

        Args:
            delta_ratio: Wie stark buy_vol sell_vol überwiegen muss (Default 1.5×)
        """
        return self._absorbed_orders(is_sell_side=False, delta_ratio=delta_ratio)

    def cvd_rising(self, *, lookback: int = 3) -> "Condition":
        """
        CVD steigt: aktueller CVD-Wert liegt über dem Wert vor `lookback` Kerzen.

        Zeigt an dass der Netto-Kaufdruck in den letzten N Kerzen zugenommen hat —
        unabhängig davon ob CVD insgesamt positiv oder negativ ist.

        cvd_daily() wird automatisch berechnet — kein prepare_features() nötig.
        Graceful: False wenn buy_vol / sell_vol nicht vorhanden.

        Args:
            lookback: Vergleichsfenster in Kerzen (Default 3)
        """
        return Condition(
            pl.when(pl.col("cvd").is_not_null())
              .then(pl.col("cvd") > pl.col("cvd").shift(lookback))
              .otherwise(False)
              .fill_null(False),
            _feature_deps=[self._cvd_dep()],
        )

    def cvd_falling(self, *, lookback: int = 3) -> "Condition":
        """
        CVD fällt: aktueller CVD-Wert liegt unter dem Wert vor `lookback` Kerzen.

        Zeigt an dass der Netto-Verkaufsdruck in den letzten N Kerzen zugenommen hat.

        cvd_daily() wird automatisch berechnet — kein prepare_features() nötig.
        Graceful: False wenn buy_vol / sell_vol nicht vorhanden.

        Args:
            lookback: Vergleichsfenster in Kerzen (Default 3)
        """
        return Condition(
            pl.when(pl.col("cvd").is_not_null())
              .then(pl.col("cvd") < pl.col("cvd").shift(lookback))
              .otherwise(False)
              .fill_null(False),
            _feature_deps=[self._cvd_dep()],
        )

    def cvd_imbalance(self, *, ratio: float = 1.5) -> "Condition":
        """True wenn das Buy-Volumen das Sell-Volumen um Faktor `ratio` übersteigt."""
        return Condition(
            pl.col(self._col("buy_vol")) > pl.col(self._col("sell_vol")) * ratio
        )

    # ── Delta ─────────────────────────────────────────────────────────────────

    def delta(self) -> pl.Expr:
        """
        Taker-Delta pro Kerze: buy_vol − sell_vol.

        Positiv = Netto-Kaufdruck, Negativ = Netto-Verkaufsdruck.
        Graceful: gibt None zurück wenn buy_vol/sell_vol nicht vorhanden.
        """
        return pl.col(self._col("buy_vol")) - pl.col(self._col("sell_vol"))

    def delta_positive(self) -> "Condition":
        """
        Delta positiv: buy_vol > sell_vol (Netto-Kaufdruck).

        Graceful: False wenn buy_vol/sell_vol nicht vorhanden (OHLCV-only).
        """
        bv = self._col("buy_vol")
        return Condition(
            pl.when(pl.col(bv).is_not_null())
              .then(pl.col(bv) > pl.col(self._col("sell_vol")))
              .otherwise(False)
              .fill_null(False)
        )

    def delta_negative(self) -> "Condition":
        """
        Delta negativ: sell_vol > buy_vol (Netto-Verkaufsdruck).

        Graceful: False wenn buy_vol/sell_vol nicht vorhanden.
        """
        bv = self._col("buy_vol")
        return Condition(
            pl.when(pl.col(bv).is_not_null())
              .then(pl.col(self._col("sell_vol")) > pl.col(bv))
              .otherwise(False)
              .fill_null(False)
        )

    def delta_ema(self, *, n: int = 14) -> pl.Expr:
        """
        EMA des Deltas über N Kerzen — glättet Rauschen für Trendfilter.

        Args:
            n: EMA-Periode (Default 14)
        """
        bv = pl.col(self._col("buy_vol"))
        sv = pl.col(self._col("sell_vol"))
        return (bv - sv).ewm_mean(span=n, adjust=False)

    def delta_divergence_bull(self, *, lookback: int = 10) -> "Condition":
        """
        Bullische Delta-Divergenz: Preis macht tieferes Tief, Delta macht höheres Tief.

        Zeigt versteckten Kaufdruck — Seller können den Preis nicht weiter drücken.
        Graceful: False wenn buy_vol/sell_vol nicht vorhanden.

        Args:
            lookback: Vergleichsfenster in Kerzen (Default 10)
        """
        bv  = self._col("buy_vol")
        lc  = self._col("l")
        d   = pl.col(bv) - pl.col(self._col("sell_vol"))
        return Condition(
            pl.when(pl.col(bv).is_not_null())
              .then(
                  (pl.col(lc) < pl.col(lc).shift(lookback))
                  & (d > d.shift(lookback))
              )
              .otherwise(False)
              .fill_null(False)
        )

    def delta_divergence_bear(self, *, lookback: int = 10) -> "Condition":
        """
        Bärische Delta-Divergenz: Preis macht höheres Hoch, Delta macht tieferes Hoch.

        Zeigt versteckten Verkaufsdruck — Buyer können den Preis nicht weiter treiben.
        Graceful: False wenn buy_vol/sell_vol nicht vorhanden.

        Args:
            lookback: Vergleichsfenster in Kerzen (Default 10)
        """
        bv  = self._col("buy_vol")
        hc  = self._col("h")
        d   = pl.col(bv) - pl.col(self._col("sell_vol"))
        return Condition(
            pl.when(pl.col(bv).is_not_null())
              .then(
                  (pl.col(hc) > pl.col(hc).shift(lookback))
                  & (d < d.shift(lookback))
              )
              .otherwise(False)
              .fill_null(False)
        )

    def real_buy(self) -> "Condition":
        """
        Echter Kaufdruck: buy_vol > sell_vol UND bullische Kerze (close >= open).

        Delta und Preis bestätigen sich — kein Absorptions-Widerspruch.
        Graceful: False wenn buy_vol/sell_vol nicht vorhanden.
        """
        bv = self._col("buy_vol")
        return Condition(
            pl.when(pl.col(bv).is_not_null())
              .then(
                  (pl.col(bv) > pl.col(self._col("sell_vol")))
                  & (pl.col(self._col("c")) >= pl.col(self._col("o")))
              )
              .otherwise(False)
              .fill_null(False)
        )

    def real_sell(self) -> "Condition":
        """
        Echter Verkaufsdruck: sell_vol > buy_vol UND bärische Kerze (close <= open).

        Delta und Preis bestätigen sich — kein Absorptions-Widerspruch.
        Graceful: False wenn buy_vol/sell_vol nicht vorhanden.
        """
        bv = self._col("buy_vol")
        return Condition(
            pl.when(pl.col(bv).is_not_null())
              .then(
                  (pl.col(self._col("sell_vol")) > pl.col(bv))
                  & (pl.col(self._col("c")) <= pl.col(self._col("o")))
              )
              .otherwise(False)
              .fill_null(False)
        )

    # ── Kointegrations-Analyse ────────────────────────────────────────────────

    def is_cointegrated_with(
        self,
        other: "AssetDivergenceMixin",
        *,
        period: int | None = None,
        alpha: float = 0.05,
    ) -> "Condition":
        """
        Engle-Granger Kointegrations-Test: self und other sind langfristig verankert.

        Kointegration bedeutet: Beide Assets sind einzeln I(1) (driften frei),
        aber ihr Spread (Linearkombination) ist stationär — sie haben einen
        gemeinsamen Gleichgewichtszustand ('Equilibrium').

        Implementierung:
            OLS: self_close = α + β · other_close
            ADF auf Spread = self_close − β · other_close − α
            EG-kritische Werte (strenger als Standard-ADF, 5% ≈ −3.34)

        Ergebnis ist eine Konstante über den gesamten Datensatz — Kointegration
        ist eine strukturelle Eigenschaft, keine Bar-für-Bar-Metrik.
        Kombination mit Spread-Mean-Reversion ergibt das pairs-trading Signal.

        Graceful: False wenn Daten zu kurz oder OLS-Fit fehlschlägt.

        Args:
            other:  Zweites Asset (Kontext-Asset, z.B. Asset("btcusdt"))
            period: Datenpunkte für EG-Test. None = gesamter Datensatz.
            alpha:  Signifikanzniveau (Default 0.05)

        Beispiel:
            eth.is_cointegrated_with(btc) & eth.is_overextended_high()
        """
        col1    = self._col("c")
        col2    = other._col("c")
        p1      = self._p.rstrip("_") or "primary"
        p2      = other._p.rstrip("_") or "primary"
        out_col = f"coint_{p1}_{p2}"
        _alpha, _period = alpha, period

        def fn(lf: pl.LazyFrame) -> pl.LazyFrame:
            def compute(s: pl.Series) -> pl.Series:
                from src.analytics.cointegration import engle_granger
                s    = s.rechunk()  # ensure single chunk for correct struct unnesting
                df   = s.struct.unnest()
                y1   = df[col1].to_numpy().astype(float)
                y2   = df[col2].to_numpy().astype(float)
                if _period is not None:
                    y1 = y1[-_period:]
                    y2 = y2[-_period:]
                try:
                    flag = engle_granger(y1, y2, alpha=_alpha).is_cointegrated
                except Exception:
                    flag = False
                return pl.Series([flag] * len(s), dtype=pl.Boolean)

            return lf.with_columns(
                pl.struct([pl.col(col1), pl.col(col2)])
                .map_batches(compute, return_dtype=pl.Boolean)
                .alias(out_col)
            )

        return Condition(
            pl.col(out_col).fill_null(False),
            _feature_deps=[FeatureDep(key=out_col, fn=fn)],
        )
