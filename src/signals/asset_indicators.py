from __future__ import annotations

import polars as pl
from src.signals.builder import Condition, FeatureDep, LevelExpr
from src.indicators.momentum import rsi as _rsi


class AssetIndicatorsMixin:
    """RSI, Z-Score, VWAP, Hurst und Regime-Methoden."""

    # ── Private Dep Helpers ───────────────────────────────────────────────────

    def _vwap_dep(self) -> FeatureDep:
        def fn(lf):
            from src.indicators.vwap import vwap_daily
            return vwap_daily(lf)
        return FeatureDep("vwap_daily", fn)

    # ── Z-Score / Statistische Bänder ────────────────────────────────────────

    def zscore(self, period: int = 20) -> pl.Expr:
        """
        Dimensionsloser Z-Score des Close: (close − mean) / std.

        Typischer Wertebereich: −3 bis +3.
        Positiv = über dem gleitenden Durchschnitt, negativ = darunter.

        Verwendung in Conditions:
            asset.zscore(20) > 2.0    → stark über Durchschnitt
            asset.zscore(20) < -2.0   → stark unter Durchschnitt

        Voraussetzung: kein prepare_features nötig.

        Args:
            period: Lookback-Periode für Mean und Std (Default 20)
        """
        c = self.close
        p = int(period)
        return (c - c.rolling_mean(p)) / c.rolling_std(p)

    def _zscore_band(self, *, is_upper: bool, period: int, sigma: float) -> pl.Expr:
        c    = self.close
        p    = int(period)
        sign = 1.0 if is_upper else -1.0
        return c.rolling_mean(p) + c.rolling_std(p) * sigma * sign

    def zscore_upper(self, *, period: int = 20, sigma: float = 2.0) -> pl.Expr:
        """
        Oberes Z-Score-Band als Preis-Level: mean + sigma × std.

        Vergleichbar mit dem Candle-High oder als SL/TP-Referenz nutzbar.

        Beispiele:
            asset.breaks_above(asset.zscore_upper(period=20, sigma=2.0))
            strat.short(when=..., sl=asset.zscore_upper(period=20, sigma=3.0))

        Args:
            period: Lookback-Periode (Default 20)
            sigma:  Anzahl Standardabweichungen über dem Mean (Default 2.0)
        """
        return self._zscore_band(is_upper=True, period=period, sigma=sigma)

    def zscore_lower(self, *, period: int = 20, sigma: float = 2.0) -> pl.Expr:
        """
        Unteres Z-Score-Band als Preis-Level: mean − sigma × std.

        Beispiele:
            asset.breaks_below(asset.zscore_lower(period=20, sigma=2.0))
            strat.long(when=..., tp=asset.zscore_lower(period=20, sigma=0))

        Args:
            period: Lookback-Periode (Default 20)
            sigma:  Anzahl Standardabweichungen unter dem Mean (Default 2.0)
        """
        return self._zscore_band(is_upper=False, period=period, sigma=sigma)

    def is_overextended_high(self, *, period: int = 20, sigma: float = 2.0) -> "Condition":
        """
        Close liegt über dem oberen Z-Score-Band — potenzielle Short-Chance.

        Equivalent zu: asset.is_above(asset.zscore_upper(period, sigma))

        Args:
            period: Lookback-Periode (Default 20)
            sigma:  Schwellwert in Standardabweichungen (Default 2.0)
        """
        return Condition(
            (self.close > self.zscore_upper(period=period, sigma=sigma)).fill_null(False)
        )

    def is_overextended_low(self, *, period: int = 20, sigma: float = 2.0) -> "Condition":
        """
        Close liegt unter dem unteren Z-Score-Band — potenzielle Long-Chance.

        Equivalent zu: asset.is_below(asset.zscore_lower(period, sigma))

        Args:
            period: Lookback-Periode (Default 20)
            sigma:  Schwellwert in Standardabweichungen (Default 2.0)
        """
        return Condition(
            (self.close < self.zscore_lower(period=period, sigma=sigma)).fill_null(False)
        )

    def is_ranging(self, *, period: int | None = None, bias_limit: float = 0.5) -> "Condition":
        """
        Markt befindet sich in einer Range — kein persistenter Trend-Bias.

        In Trendphasen bleibt der Z-Score persistend einseitig (Mittelwert weit von 0).
        In Seitwärtsphasen wechselt er häufig das Vorzeichen — Mittelwert ≈ 0.

        Implementierung: |rolling_mean(zscore(period), period)| < bias_limit

        Warmup: 2 × period Kerzen benötigt.

        Args:
            period:     Lookback (Default: hurst_period // 2 aus Asset-Konstruktor)
            bias_limit: Max. erlaubter Bias in σ-Einheiten (Default 0.5)
        """
        p      = int(period) if period is not None else max(10, self._hurst_period // 2)
        z_bias = self.zscore(p).rolling_mean(p)
        return Condition((z_bias.abs() < bias_limit).fill_null(False))

    # ── SMA ───────────────────────────────────────────────────────────────────

    def above_sma(self, period: int = 200) -> "Condition":
        """
        Close liegt über dem Simple Moving Average — Trend-Bias aufwärts.

        Typische Verwendung als Richtungsfilter:
            asset.above_sma(200) & asset.breaks_above(asia.high)

        Args:
            period: SMA-Periode in Kerzen (Default 200)
        """
        c = self.close
        p = int(period)
        return Condition((c > c.rolling_mean(p)).fill_null(False))

    def below_sma(self, period: int = 200) -> "Condition":
        """
        Close liegt unter dem Simple Moving Average — Trend-Bias abwärts.

        Args:
            period: SMA-Periode in Kerzen (Default 200)
        """
        c = self.close
        p = int(period)
        return Condition((c < c.rolling_mean(p)).fill_null(False))

    # ── RSI ───────────────────────────────────────────────────────────────────

    def rsi_above(self, threshold: float, *, period: int = 14) -> "Condition":
        """
        RSI > threshold — Momentum aufwärts oder überkauft.

        Typische Verwendung:
            asset.rsi_above(70)          → Short-Filter (überkauft)
            asset.rsi_above(50)          → Bullishes Momentum als Bias

        Args:
            threshold: RSI-Schwellwert (0–100)
            period:    Lookback in Kerzen (Default 14)
        """
        return Condition((_rsi(period, self._col("c")) > threshold).fill_null(False))

    def rsi_below(self, threshold: float, *, period: int = 14) -> "Condition":
        """
        RSI < threshold — Momentum abwärts oder überverkauft.

        Typische Verwendung:
            asset.rsi_below(30)          → Long-Filter (überverkauft)
            asset.rsi_below(50)          → Bärisches Momentum als Bias

        Args:
            threshold: RSI-Schwellwert (0–100)
            period:    Lookback in Kerzen (Default 14)
        """
        return Condition((_rsi(period, self._col("c")) < threshold).fill_null(False))

    # ── VWAP ──────────────────────────────────────────────────────────────────

    @property
    def vwap(self) -> pl.Expr:
        """
        Volume Weighted Average Price dieser Kerze (Daily-Reset).

        Rohzugriff als pl.Expr — für Methoden wie above_vwap() und vwap_upper_band()
        die VWAP automatisch registrieren. Direkter Zugriff auf diese Property
        erfordert manuelles prepare_features() oder eine eigene FeatureDep-Registrierung.
        """
        return pl.col(self._col("vwap"))

    @property
    def vwap_std(self) -> pl.Expr:
        """
        Volumen-gewichtete Standardabweichung vom VWAP. Basis für VWAP-Bänder.

        Rohzugriff — wie vwap-Property: nur via above_vwap() / vwap_upper_band()
        für automatische Dep-Registrierung verwenden.
        """
        return pl.col(self._col("vwap_std"))

    def above_vwap(self) -> "Condition":
        """Close liegt über dem VWAP — Preis über fairem intraday Wert."""
        return Condition(
            (self.close > self.vwap).fill_null(False),
            _feature_deps=[self._vwap_dep()],
        )

    def below_vwap(self) -> "Condition":
        """Close liegt unter dem VWAP — Preis unter fairem intraday Wert."""
        return Condition(
            (self.close <= self.vwap).fill_null(False),
            _feature_deps=[self._vwap_dep()],
        )

    def distance_from_vwap(self) -> LevelExpr:
        """
        Abstand des Close vom VWAP in Prozent: (close − vwap) / vwap × 100.

        Positiv = über VWAP, Negativ = unter VWAP.
        Nützlich als Entry-Filter: nur traden wenn Abstand < N%.

        VWAP wird automatisch registriert — kein prepare_features() nötig.
        """
        expr = (self.close - self.vwap) / self.vwap * 100.0
        return LevelExpr(expr, [self._vwap_dep()])

    def _vwap_band(self, *, is_upper: bool, dev: float) -> LevelExpr:
        sign = 1.0 if is_upper else -1.0
        expr = self.vwap + self.vwap_std * dev * sign
        return LevelExpr(expr, [self._vwap_dep()])

    def vwap_upper_band(self, *, dev: float = 1.0) -> LevelExpr:
        """
        Oberes VWAP-Band: vwap + dev × vwap_std.

        dev=1 → 1σ-Band (ca. 68% der Kerzen darunter)
        dev=2 → 2σ-Band (Überausdehnung, Reversion-Chance)
        dev=3 → 3σ-Band (extreme Überausdehnung)

        Beispiele:
            asset.breaks_above(asset.vwap_upper_band(dev=2.0))
            strat.long(when=..., tp=asset.vwap_upper_band(dev=1.0))

        VWAP wird automatisch registriert — kein prepare_features() nötig.
        """
        return self._vwap_band(is_upper=True, dev=dev)

    def vwap_lower_band(self, *, dev: float = 1.0) -> LevelExpr:
        """
        Unteres VWAP-Band: vwap − dev × vwap_std.

        Beispiele:
            asset.breaks_below(asset.vwap_lower_band(dev=2.0))
            strat.stop_loss_at(long=asset.vwap_lower_band(dev=1.0))

        VWAP wird automatisch registriert — kein prepare_features() nötig.
        """
        return self._vwap_band(is_upper=False, dev=dev)

    # ── Hurst / Regime ────────────────────────────────────────────────────────

    def hurst(self, period: int = 100) -> pl.Expr:
        """
        Hurst Exponent auf einem rollenden Fenster — Regime-Indikator.

        Wertebereich 0.0–1.0:
            < 0.5  Mean-Reverting  (Preis dreht häufig um)
            = 0.5  Random Walk     (keine Struktur)
            > 0.5  Trending        (Bewegung setzt sich fort)

        Berechnung: Rescaled Range (R/S-Analyse).
        Erste (period−1) Werte sind NaN.

        Verwendung als numerischer Filter:
            asset.hurst(100) > 0.55    → trending
            asset.hurst(100) < 0.45    → mean-reverting

        Keine prepare_features nötig — inline berechnet.

        Args:
            period: Fenstergröße (Default 100, Minimum ~50)
        """
        from src.indicators.momentum import hurst as _hurst
        return _hurst(int(period), col=f"{self._p}c")

    def has_bullish_bias(self) -> "Condition":
        """
        Bullischer Intraday-Bias: Preis über VWAP UND RSI über bias_threshold.

        Kombiniert intraday-Positionierung (VWAP) mit Momentum-Richtung (RSI).
        Periode und Schwelle kommen aus Asset(regime_period=..., bias_threshold=...).

        Kein prepare_features nötig.
        """
        rsi_bull = (_rsi(self._regime_period, self._col("c")) > self._bias_threshold).fill_null(False)
        return Condition(
            (self.close > self.vwap).fill_null(False) & rsi_bull,
            _feature_deps=[self._vwap_dep()],
        )

    def has_bearish_bias(self) -> "Condition":
        """
        Bärischer Intraday-Bias: Preis unter VWAP UND RSI unter bias_threshold.

        Periode und Schwelle kommen aus Asset(regime_period=..., bias_threshold=...).
        Kein prepare_features nötig.
        """
        rsi_bear = (_rsi(self._regime_period, self._col("c")) < self._bias_threshold).fill_null(False)
        return Condition(
            (self.close <= self.vwap).fill_null(False) & rsi_bear,
            _feature_deps=[self._vwap_dep()],
        )

    def is_volatile(self, *, ratio: float = 1.5) -> "Condition":
        """
        Aktuelle Volatilität liegt über ratio × langfristigem Durchschnitt.

        Nützlich um Chaos-Phasen zu überspringen in denen Reversals nicht funktionieren.
        Periode kommt aus Asset(regime_period=...).

        Kein prepare_features nötig.

        Args:
            ratio: ATR muss ratio-fach über seinem rollenden Schnitt liegen (Default 1.5)
        """
        from src.indicators.momentum import atr as _atr
        atr_now = _atr(self._regime_period)
        atr_avg = atr_now.rolling_mean(self._regime_period * 3)
        return Condition((atr_now > atr_avg * ratio).fill_null(False))

    def is_trending(self, *, threshold: float = 0.55) -> "Condition":
        """
        Markt trendet — Hurst > threshold.

        Periode kommt aus Asset(hurst_period=...).
        Kein prepare_features nötig.

        Args:
            threshold: Hurst-Schwellwert für Trending (Default 0.55)
        """
        return Condition(
            (self.hurst(self._hurst_period) > threshold).fill_null(False)
        )

    def trending(self, *, period: int = 100, threshold: float = 0.55) -> "Condition":
        """
        Markt befindet sich in einem Trend-Regime (Hurst > threshold).

        H > 0.55 signalisiert persistentes Verhalten — vergangene Bewegungen
        setzen sich statistisch wahrscheinlicher fort als sie umkehren.

        Ideal als Filter für Trend-Following-Strategien:
            asset.trending() & asset.breaks_above(asset.swing_high)

        Keine prepare_features nötig.

        Args:
            period:    Hurst-Fenstergröße (Default 100)
            threshold: H-Schwellwert für "trending" (Default 0.55)
        """
        return Condition((self.hurst(period) > threshold).fill_null(False))

    def mean_reverting(self, *, period: int = 100, threshold: float = 0.45) -> "Condition":
        """
        Markt befindet sich in einem Mean-Reversion-Regime (Hurst < threshold).

        H < 0.45 signalisiert anti-persistentes Verhalten — Preisbewegungen
        neigen dazu umzukehren statt sich fortzusetzen.

        Ideal als Filter für Mean-Reversion-Strategien:
            asset.mean_reverting() & asset.is_overextended_high()

        Keine prepare_features nötig.

        Args:
            period:    Hurst-Fenstergröße (Default 100)
            threshold: H-Schwellwert für "mean-reverting" (Default 0.45)
        """
        return Condition((self.hurst(period) < threshold).fill_null(False))

    # ── HMM Regime ────────────────────────────────────────────────────────────

    def _hmm_dep(self, *, n_states: int, period: int) -> FeatureDep:
        src_col = self._col("c")
        out_col = f"{self._p}hmm_state_{n_states}_{period}"
        _n, _p  = n_states, period

        def fn(lf):
            from src.indicators.regime_hmm import hmm_regime
            return hmm_regime(lf, n_states=_n, period=_p, col=src_col, out_col=out_col)

        return FeatureDep(key=out_col, fn=fn)

    def hmm_bull(self, *, period: int = 60, n_states: int = 2) -> "Condition":
        """
        HMM befindet sich im Bull-Regime (höchster Mean-Return-State).

        States sind nach mittlerer Log-Rendite sortiert — State N-1 ist immer bullisch.
        Erste `period` Bars → False (Warmup).

        Die HMM-Spalte wird via FeatureDep einmalig berechnet und in Signal.build()
        dedupliziert: hmm_bull() + hmm_bear() mit gleichen Parametern → 1 Fit.

        Args:
            period:   Lookback-Fenster für HMM-Fit (Default 60)
            n_states: Anzahl versteckter Zustände — 2 (Bull/Bear) oder 3 (Default 2)
        """
        out_col = f"{self._p}hmm_state_{n_states}_{period}"
        return Condition(
            (pl.col(out_col) == n_states - 1).fill_null(False),
            _feature_deps=[self._hmm_dep(n_states=n_states, period=period)],
        )

    def hmm_bear(self, *, period: int = 60, n_states: int = 2) -> "Condition":
        """
        HMM befindet sich im Bear-Regime (niedrigster Mean-Return-State, immer 0).

        Args:
            period:   Lookback-Fenster für HMM-Fit (Default 60)
            n_states: Anzahl versteckter Zustände (Default 2)
        """
        out_col = f"{self._p}hmm_state_{n_states}_{period}"
        return Condition(
            (pl.col(out_col) == 0).fill_null(False),
            _feature_deps=[self._hmm_dep(n_states=n_states, period=period)],
        )

    def hmm_neutral(self, *, period: int = 60) -> "Condition":
        """
        HMM befindet sich im Neutral-Regime (mittlerer State 1). Setzt n_states=3 voraus.

        Bei n_states=2 gibt es keinen Neutral-State — diese Methode liefert dann immer False.

        Args:
            period: Lookback-Fenster für HMM-Fit (Default 60)
        """
        n_states = 3
        out_col  = f"{self._p}hmm_state_{n_states}_{period}"
        return Condition(
            (pl.col(out_col) == 1).fill_null(False),
            _feature_deps=[self._hmm_dep(n_states=n_states, period=period)],
        )

    # ── Externe Marktdaten (Funding Rate + Hashrate) ──────────────────────────
    # Spalten kommen aus L1 via join_asof — kein prepare_features nötig.
    # Verfügbar nur wenn external_data in config.yaml aktiviert und Sync gelaufen.
    #
    # Verteilung Funding Rate (BTCUSDT, 2019–2026):
    #   Median 0.0001 | 90. Pz. 0.000235 | 95. Pz. 0.000471 | 99. Pz. 0.00106
    #   Empfehlung: funding_rate_extreme_high/low(sigma=2.0) statt fester Schwellen.

    @property
    def funding_rate(self) -> pl.Expr:
        """Aktueller Funding Rate (8-stündlich forward-filled). Positiv = Longs zahlen."""
        return pl.col("funding_rate")

    def funding_rate_zscore(self, period: int = 100) -> pl.Expr:
        """
        Rolling Z-Score des Funding Rate — dimensionslos, regimeadaptiv.

        Positiv = Funding höher als üblich (crowded longs).
        Negativ = Funding tiefer als üblich (crowded shorts).

        Vergleichbar mit asset.zscore(period) für den Preis.
        Erste `period` Werte sind NaN.

        Args:
            period: Rolling-Fenster in 8h-Einträgen (Default 100 ≈ 33 Tage)
        """
        col = pl.col("funding_rate")
        p   = int(period)
        return (col - col.rolling_mean(p)) / col.rolling_std(p)

    def funding_rate_extreme_high(self, sigma: float = 2.0, *, period: int = 100) -> "Condition":
        """
        Funding Rate > sigma Standardabweichungen über dem rollenden Mittelwert.

        Regimeadaptiv — passt sich über Zeit an statt auf feste Schwellen zu setzen.
        Entspricht bei sigma=2.0 ungefähr dem 97. Perzentil der historischen Verteilung.

        Nützlich als:
            Short-Filter  (meide Longs wenn Markt extreme crowded-long Bias hat)
            Reversal-Gate (erhöhtes Liquidationsrisiko für bestehende Longs)

        Args:
            sigma:  Standardabweichungen über dem Mean (Default 2.0)
            period: Rolling-Fenster in 8h-Einträgen (Default 100 ≈ 33 Tage)
        """
        return Condition((self.funding_rate_zscore(period) > sigma).fill_null(False))

    def funding_rate_extreme_low(self, sigma: float = 2.0, *, period: int = 100) -> "Condition":
        """
        Funding Rate < sigma Standardabweichungen unter dem rollenden Mittelwert.

        Extreme negative Funding — Markt übermäßig short-positioniert.
        Entspricht bei sigma=2.0 ungefähr dem 3. Perzentil (seltenes Ereignis).

        Args:
            sigma:  Standardabweichungen unter dem Mean (Default 2.0)
            period: Rolling-Fenster in 8h-Einträgen (Default 100 ≈ 33 Tage)
        """
        return Condition((self.funding_rate_zscore(period) < -sigma).fill_null(False))

    def funding_rate_above(self, threshold: float) -> "Condition":
        """
        Funding Rate > fester Schwellwert.

        Für zeitunabhängige Schwellen (z.B. threshold=0 für Long-Bias-Filter).
        Für regimeadaptive Extreme: funding_rate_extreme_high(sigma=2.0) bevorzugen.

        Verteilung (BTCUSDT): 90.Pz=0.000235 | 95.Pz=0.000471 | 99.Pz=0.00106

        Args:
            threshold: Dezimalzahl (z.B. 0 → Long-Bias aktiv, 0.001 → extreme Longs)
        """
        return Condition((pl.col("funding_rate") > threshold).fill_null(False))

    def funding_rate_below(self, threshold: float) -> "Condition":
        """
        Funding Rate < fester Schwellwert.

        Für zeitunabhängige Schwellen (z.B. threshold=0 für Short-Bias-Filter).
        Für regimeadaptive Extreme: funding_rate_extreme_low(sigma=2.0) bevorzugen.

        Args:
            threshold: Dezimalzahl (z.B. 0 → Short-Bias aktiv, -0.001 → extreme Shorts)
        """
        return Condition((pl.col("funding_rate") < threshold).fill_null(False))

    def hashrate_rising(self, *, lookback: int = 10) -> "Condition":
        """
        Bitcoin Netzwerk-Hashrate steigt — bullischer Netzwerk-Indikator.

        Steigende Hashrate = Miner setzen mehr Kapital ein = Vertrauen ins Netzwerk.
        Tägliche Auflösung, forward-filled auf 1m-Bars. lookback in Tagen.

        Args:
            lookback: Vergleich mit N Tagen zurück (Default 10)
        """
        col = pl.col("hashrate")
        return Condition((col > col.shift(lookback)).fill_null(False))

    def difficulty_rising(self, *, lookback: int = 10) -> "Condition":
        """
        Bitcoin Mining-Difficulty steigt — steigende Miner-Aktivität.

        Difficulty steigt wenn Hashrate längerfristig über dem Ziel lag.
        Tägliche Auflösung, forward-filled auf 1m-Bars. lookback in Tagen.

        Args:
            lookback: Vergleich mit N Tagen zurück (Default 10)
        """
        col = pl.col("difficulty")
        return Condition((col > col.shift(lookback)).fill_null(False))

    # ── Zeitreihen-Statistik (ACF / ADF) ─────────────────────────────────────

    def acf_lag1(self, period: int = 100) -> pl.Expr:
        """
        Rollende Autokorrelation bei Lag-1 über `period` Kerzen.

        Wertebereich: −1 bis +1.
            > 0  → Preis folgt dem Trend (Momentum-Verhalten)
            < 0  → Preis kehrt um (Mean-Reversion-Verhalten)
            ≈ 0  → Kein lineares Gedächtnis (Random Walk)

        Nativ berechnet via Polars rolling_corr — kein prepare_features nötig.

        Args:
            period: Fenstergröße (Default 100)
        """
        c = pl.col(self._col("c"))
        return pl.rolling_corr(c, c.shift(1), window_size=int(period))

    def has_mean_reversion_structure(self, *, period: int = 100, hurst_threshold: float = 0.45) -> "Condition":
        """
        Doppelbestätigung für Mean-Reversion-Regime:
            1. Hurst < hurst_threshold  (anti-persistentes Verhalten)
            2. ACF Lag-1 < 0           (negative serielle Korrelation)

        Beide Bedingungen müssen gleichzeitig erfüllt sein.
        Stärker als Hurst oder ACF allein — reduziert False Positives.

        Typische Verwendung:
            asset.has_mean_reversion_structure() & asset.is_overextended_high()

        Kein prepare_features nötig.

        Args:
            period:          Fenstergröße für Hurst und ACF (Default 100)
            hurst_threshold: Max. Hurst-Wert für "mean-reverting" (Default 0.45)
        """
        hurst_cond = self.hurst(period) < hurst_threshold
        acf_cond   = self.acf_lag1(period) < 0.0
        return Condition((hurst_cond & acf_cond).fill_null(False))

    def is_stationary(self, *, period: int = 200, step: int = 60, alpha: float = 0.05) -> "Condition":
        """
        Rolling Augmented Dickey-Fuller Test — Zeitreihe ist statistisch stationär.

        H₀: Einheitswurzel (nicht-stationär) wird bei p < alpha verworfen.
        Berechnet alle `step` Kerzen auf einem Fenster von `period` Kerzen;
        Ergebnis wird bis zur nächsten Berechnung forward-filled.

        Interpretation:
            True  → Preisreihe hat einen Heimatort, kehrt zum Mittelwert zurück
            False → Preisreihe driftet frei (Trend oder Random Walk)

        Kointegrations-Analyse: Verwende is_cointegrated_with() für Spread-Stationarität.
        Typische Verwendung:
            asset.is_stationary(period=200) & asset.is_overextended_high()

        Warmup: erste `period` Bars sind immer False.

        Args:
            period: ADF-Fenstergröße in Bars (Default 200)
            step:   Berechnungsintervall (Default 60 — alle 60 Bars neu)
            alpha:  Signifikanzniveau (Default 0.05)
        """
        import numpy as _np

        src_col = self._col("c")
        out_col = f"{self._p}adf_stat_{period}_{step}"
        _period, _step, _alpha = period, step, alpha

        def fn(lf: pl.LazyFrame) -> pl.LazyFrame:
            def compute(series: pl.Series) -> pl.Series:
                from src.core.math.timeseries import adf_test
                series = series.rechunk()  # ensure single chunk for correct windowed ADF
                arr  = series.to_numpy()
                n    = len(arr)
                out  = _np.zeros(n, dtype=_np.bool_)
                last = False
                for i in range(_period, n):
                    if (i - _period) % _step == 0:
                        try:
                            last = adf_test(arr[i - _period:i], alpha=_alpha).is_stationary
                        except Exception:
                            pass
                    out[i] = last
                return pl.Series(out, dtype=pl.Boolean)

            return lf.with_columns(
                pl.col(src_col)
                .map_batches(compute, return_dtype=pl.Boolean)
                .alias(out_col)
            )

        return Condition(
            pl.col(out_col).fill_null(False),
            _feature_deps=[FeatureDep(key=out_col, fn=fn)],
        )
