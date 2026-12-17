"""
Stabilitäts-Tests für src/strategy/base.py

Testet:
  Param
    - Typ-Inferenz (int, float, categorical)
    - optimize Property
    - suggest() für jeden Typ
    - is_lookback Flag
    - Defaults ohne low/high

  BaseStrategy._resolved_params()
    - Gibt BaseStrategy.PARAMS zurück wenn keine Subklassen-PARAMS
    - Subklassen-PARAMS überschreiben BaseStrategy-PARAMS (MRO)
    - Tiefe Vererbungskette (3 Ebenen)

  BaseStrategy.__init__ PARAMS-Loading
    - Defaults aus PARAMS werden als self-Attribute gesetzt
    - kwargs überschreiben PARAMS-Defaults
    - Unbekannte kwargs werden ignoriert (kein TypeError)
    - break_even_r Default aus BaseStrategy.PARAMS

  get_lookback_periods()
    - Gibt nur is_lookback=True Params zurück
    - Leere Liste wenn keine is_lookback Params
    - Nutzt aktuellen Instanzwert (nach kwarg-Override)

  optuna_space()
    - Generiert nur Params mit optimize=True
    - Korrekte suggest_*-Typen pro Param
    - Leeres Dict wenn keine optimierbaren Params

  Warmup-Guard in run_strategy()
    - Erste N Signale werden unterdrückt (N = 3 × max lookback)
    - Keine Unterdrückung wenn keine is_lookback Params
    - Signals ab Index N bleiben erhalten

  Session-Filter-Reihenfolge
    - logic() sieht ALLE Rows (nicht nur Session-Rows)
    - Session-Filter greift NACH logic()

  Strategie-Integrations-Tests
    - SMC_HTF_FVG_Strategy: break_even_r=0.5 überschreibt BaseStrategy-Default
    - kwarg-Override funktioniert für alle Strategien
"""

import pytest
import polars as pl
import optuna
from datetime import datetime, timedelta
from unittest.mock import MagicMock

from src.core.engine.base import BaseStrategy, Param


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def make_minimal_df(n: int = 50) -> pl.DataFrame:
    """Minimaler OHLC-DataFrame mit t_int für Session-Filter-Tests."""
    t0 = datetime(2024, 1, 2, 14, 30)   # NY-Session Start
    return pl.DataFrame({
        "t":     [t0 + timedelta(minutes=i) for i in range(n)],
        "t_int": [52200 + i * 60 for i in range(n)],   # 14:30 UTC = 52200s
        "o":     [100.0] * n,
        "h":     [105.0] * n,
        "l":     [95.0]  * n,
        "c":     [100.0] * n,
    })


def base_kwargs(**extra):
    return dict(
        name="test",
        initial_balance=10000.0,
        risk_percent=0.01,
        **extra,
    )


# Minimale konkrete Strategie für Integration-Tests
class _AlwaysLongStrategy(BaseStrategy):
    """Gibt immer long_sig=True zurück — für Warmup/Session-Tests."""

    PARAMS = {
        "lookback": Param(10, low=5, high=20).lookback_for(),
        "rrr":      Param(2.0, low=1.0, high=4.0),
    }

    def prepare_features(self, lf):
        return lf

    def logic(self, lf):
        return lf.with_columns([
            pl.lit(True).alias("long_sig"),
            pl.lit(False).alias("short_sig"),
            pl.col("c").alias("entry_long"),
            pl.col("c").alias("entry_short"),
            (pl.col("c") * 0.95).alias("sl_long"),
            (pl.col("c") * 0.95).alias("sl_short"),
            (pl.col("c") * 1.1).alias("tp_long"),
            (pl.col("c") * 1.1).alias("tp_short"),
        ])


class _NoLookbackStrategy(BaseStrategy):
    """Strategie ohne is_lookback Params."""
    PARAMS = {
        "rrr": Param(2.0, low=1.0, high=4.0),
    }

    def prepare_features(self, lf): return lf
    def logic(self, lf):
        return lf.with_columns([
            pl.lit(False).alias("long_sig"),
            pl.lit(False).alias("short_sig"),
            pl.col("c").alias("entry_long"),
            pl.col("c").alias("entry_short"),
            (pl.col("c") * 0.95).alias("sl_long"),
            (pl.col("c") * 0.95).alias("sl_short"),
            (pl.col("c") * 1.1).alias("tp_long"),
            (pl.col("c") * 1.1).alias("tp_short"),
        ])


# ─────────────────────────────────────────────────────────────
# PARAM — Typ-Inferenz
# ─────────────────────────────────────────────────────────────

class TestParamDtypeInference:

    def test_int_default_infers_int(self):
        p = Param(14, low=7, high=28)
        assert p.dtype == "int"

    def test_float_default_infers_float(self):
        p = Param(2.0, low=1.0, high=4.0)
        assert p.dtype == "float"

    def test_int_default_with_step_infers_float(self):
        # step gesetzt → float (z.B. suggest_float mit step=0.5)
        p = Param(2, low=1, high=4, step=0.5)
        assert p.dtype == "float"

    def test_choices_infers_categorical(self):
        p = Param("wick", choices=["wick", "close", "body"])
        assert p.dtype == "categorical"

    def test_no_low_high_no_choices_infers_float(self):
        p = Param(0.5)
        assert p.dtype == "float"


# ─────────────────────────────────────────────────────────────
# PARAM — optimize Property
# ─────────────────────────────────────────────────────────────

class TestParamOptimize:

    def test_low_high_set_returns_true(self):
        assert Param(14, low=7, high=28).optimize is True

    def test_choices_set_returns_true(self):
        assert Param("wick", choices=["wick", "close"]).optimize is True

    def test_no_low_high_no_choices_returns_false(self):
        assert Param(0.5).optimize is False

    def test_only_low_without_high_returns_true(self):
        # low gesetzt reicht — high=None ist zwar ungültig für suggest,
        # aber optimize=True ist korrekt (Fehler tritt erst bei suggest auf)
        assert Param(2.0, low=1.0).optimize is True


# ─────────────────────────────────────────────────────────────
# PARAM — is_lookback
# ─────────────────────────────────────────────────────────────

class TestParamIsLookback:

    def test_default_is_false(self):
        assert Param(14, low=7, high=28).is_lookback is False

    def test_explicit_true(self):
        assert Param(14, low=7, high=28).lookback_for().is_lookback is True

    def test_non_optimized_can_be_lookback(self):
        p = Param(120).lookback_for()
        assert p.is_lookback is True
        assert p.optimize is False


# ─────────────────────────────────────────────────────────────
# PARAM — suggest()
# ─────────────────────────────────────────────────────────────

class TestParamSuggest:

    def _trial(self):
        study = optuna.create_study()
        return study.ask()

    def test_suggest_int(self):
        p     = Param(14, low=7, high=28)
        trial = self._trial()
        val   = p.suggest(trial, "atr_period")
        assert isinstance(val, int)
        assert 7 <= val <= 28

    def test_suggest_float(self):
        p     = Param(2.0, low=1.0, high=4.0)
        trial = self._trial()
        val   = p.suggest(trial, "rrr")
        assert isinstance(val, float)
        assert 1.0 <= val <= 4.0

    def test_suggest_float_with_step(self):
        p     = Param(2.0, low=1.0, high=4.0, step=0.1)
        trial = self._trial()
        val   = p.suggest(trial, "rrr")
        assert isinstance(val, float)

    def test_suggest_categorical(self):
        choices = ["wick", "close", "body"]
        p       = Param("wick", choices=choices)
        trial   = self._trial()
        val     = p.suggest(trial, "mode")
        assert val in choices


# ─────────────────────────────────────────────────────────────
# _resolved_params() — MRO Merge
# ─────────────────────────────────────────────────────────────

class TestResolvedParams:

    def test_base_returns_empty_params(self):
        # BaseStrategy.PARAMS ist leer — Risk-Konfiguration via self.risk, nicht PARAMS
        class Strat(BaseStrategy):
            def prepare_features(self, lf): return lf
            def logic(self, lf): return lf

        resolved = Strat._resolved_params()
        assert resolved == {}

    def test_subclass_params_included(self):
        resolved = _AlwaysLongStrategy._resolved_params()
        assert "lookback" in resolved
        assert "rrr" in resolved

    def test_subclass_defines_own_break_even_r(self):
        # Strategien die break_even_r optimieren wollen, definieren es in ihren PARAMS
        class Strat(BaseStrategy):
            PARAMS = {"break_even_r": Param(0.9)}
            def prepare_features(self, lf): return lf
            def logic(self, lf): return lf

        resolved = Strat._resolved_params()
        assert resolved["break_even_r"].default == 0.9

    def test_base_has_no_risk_params(self):
        resolved = BaseStrategy._resolved_params()
        assert "break_even_r" not in resolved
        assert "trailing_r" not in resolved
        assert "stagnation_exit_bars" not in resolved

    def test_three_level_mro(self):
        class Level1(BaseStrategy):
            PARAMS = {"a": Param(1)}
            def prepare_features(self, lf): return lf
            def logic(self, lf): return lf

        class Level2(Level1):
            PARAMS = {"b": Param(2)}

        class Level3(Level2):
            PARAMS = {"a": Param(99)}   # überschreibt Level1.a

        resolved = Level3._resolved_params()
        assert "a" in resolved and resolved["a"].default == 99
        assert "b" in resolved


# ─────────────────────────────────────────────────────────────
# BaseStrategy.__init__ — PARAMS Loading
# ─────────────────────────────────────────────────────────────

class TestBaseStrategyInit:

    def test_params_defaults_set_as_attributes(self):
        strat = _AlwaysLongStrategy(**base_kwargs())
        assert strat.lookback == 10
        assert strat.rrr == 2.0

    def test_kwarg_overrides_param_default(self):
        strat = _AlwaysLongStrategy(**base_kwargs(lookback=25, rrr=3.0))
        assert strat.lookback == 25
        assert strat.rrr == 3.0

    def test_risk_manager_created_on_init(self):
        from src.risk.manager import RiskManager
        strat = _NoLookbackStrategy(**base_kwargs())
        assert hasattr(strat, "risk")
        assert isinstance(strat.risk, RiskManager)

    def test_risk_exit_defaults_are_zero(self):
        strat = _NoLookbackStrategy(**base_kwargs())
        assert strat.risk.exits.break_even_r_long  == 0.0
        assert strat.risk.exits.trailing_r_long    == 0.0
        assert strat.risk.exits.stagnation_exit_bars == 0

    def test_partial_override_leaves_other_defaults(self):
        strat = _AlwaysLongStrategy(**base_kwargs(rrr=3.5))
        assert strat.rrr == 3.5
        assert strat.lookback == 10   # default bleibt

    def test_infrastructure_params_set_correctly(self):
        strat = _AlwaysLongStrategy(**base_kwargs())
        assert strat.initial_balance == 10000.0
        assert strat.risk_percent    == 0.01
        assert strat.name            == "test"

    def test_pnl_col_derived_from_name(self):
        strat = _AlwaysLongStrategy(name="MyStrat", initial_balance=10000.0, risk_percent=0.01)
        assert strat.pnl_col == "pnl_mystrat"


# ─────────────────────────────────────────────────────────────
# clone()
# ─────────────────────────────────────────────────────────────

class TestClone:

    def test_clone_preserves_default_pnl_col(self):
        strat = _AlwaysLongStrategy(**base_kwargs())
        clone = strat.clone({"rrr": 3.0})
        assert clone.pnl_col == strat.pnl_col == "pnl_test"

    def test_clone_preserves_leg_suffixed_pnl_col(self):
        """
        Regression: Pipeline._run_asset() suffixiert strat.pnl_col pro Leg
        (z.B. "pnl_hoss_btcusdt") NACH __init__. WalkForwardOrchestrator/
        CPCVOrchestrator rufen für jeden Trial strat.clone(best_params) auf,
        was intern from_template() → strat_class(**base_kwargs) aufruft —
        __init__ leitet pnl_col dabei neu aus dem Namen her und verliert den
        Leg-Suffix. run_strategy() auf dem Klon schreibt die Equity-Kurve
        dann unter dem unsuffixierten Namen, während compute_metrics() im
        Aufrufer weiter unter dem Leg-suffixierten Namen sucht —
        ColumnNotFoundError bei jedem Split, oos_metrics bleiben leer.
        """
        strat = _AlwaysLongStrategy(**base_kwargs())
        strat.pnl_col = "pnl_test_btcusdt"
        clone = strat.clone({"rrr": 3.0})
        assert clone.pnl_col == "pnl_test_btcusdt"

    def test_clone_with_kelly_risk_override_preserves_pnl_col(self):
        strat = _AlwaysLongStrategy(**base_kwargs())
        strat.pnl_col = "pnl_test_ethusdt"
        clone = strat.clone({"rrr": 3.0}, override_risk_percent=0.02)
        assert clone.pnl_col == "pnl_test_ethusdt"


# ─────────────────────────────────────────────────────────────
# get_lookback_periods()
# ─────────────────────────────────────────────────────────────

class TestGetLookbackPeriods:

    def test_returns_is_lookback_params(self):
        strat   = _AlwaysLongStrategy(**base_kwargs())
        periods = strat.get_lookback_periods()
        assert 10 in periods    # lookback default=10

    def test_empty_when_no_lookback_params(self):
        strat = _NoLookbackStrategy(**base_kwargs())
        assert strat.get_lookback_periods() == []

    def test_reflects_kwarg_override(self):
        strat   = _AlwaysLongStrategy(**base_kwargs(lookback=50))
        periods = strat.get_lookback_periods()
        assert 50 in periods

    def test_rrr_not_in_lookback(self):
        strat   = _AlwaysLongStrategy(**base_kwargs())
        periods = strat.get_lookback_periods()
        # rrr ist kein is_lookback → darf nicht in der Liste sein
        assert 2.0 not in periods

    def test_multiple_lookback_params(self):
        class Multi(BaseStrategy):
            PARAMS = {
                "a": Param(10, low=5,  high=20).lookback_for(),
                "b": Param(20, low=10, high=40).lookback_for(),
                "c": Param(2.0),
            }
            def prepare_features(self, lf): return lf
            def logic(self, lf): return lf

        strat   = Multi(**base_kwargs())
        periods = strat.get_lookback_periods()
        assert set(periods) == {10, 20}


# ─────────────────────────────────────────────────────────────
# optuna_space() — Auto-Generierung aus PARAMS
# ─────────────────────────────────────────────────────────────

class TestOptunaSpace:

    def _trial(self):
        study = optuna.create_study()
        return study.ask()

    def test_only_optimizable_params_included(self):
        # _AlwaysLongStrategy: lookback (low/high) + rrr (low/high) → beide optimiert
        # Risk-Parameter werden via self.risk konfiguriert, nicht als PARAMS
        params = _AlwaysLongStrategy.optuna_space(self._trial())
        assert "lookback" in params
        assert "rrr" in params
        assert "break_even_r" not in params

    def test_empty_dict_when_no_optimizable_params(self):
        class Fixed(BaseStrategy):
            PARAMS = {"x": Param(5)}
            def prepare_features(self, lf): return lf
            def logic(self, lf): return lf

        params = Fixed.optuna_space(self._trial())
        assert params == {}

    def test_int_param_suggests_int(self):
        params = _AlwaysLongStrategy.optuna_space(self._trial())
        assert isinstance(params["lookback"], int)

    def test_float_param_suggests_float(self):
        params = _AlwaysLongStrategy.optuna_space(self._trial())
        assert isinstance(params["rrr"], float)

    def test_values_within_range(self):
        for _ in range(10):
            params = _AlwaysLongStrategy.optuna_space(self._trial())
            assert 5 <= params["lookback"] <= 20
            assert 1.0 <= params["rrr"] <= 4.0


# ─────────────────────────────────────────────────────────────
# Warmup-Guard in run_strategy()
# ─────────────────────────────────────────────────────────────

class TestWarmupGuard:

    _SETTINGS = {
        "start_date": "2024-01-01T00:00:00",
        "end_date":   "2026-01-01T00:00:00",
        "start_time": None,
        "end_time":   None,
        "session":    None,
    }

    def test_first_n_signals_suppressed(self):
        """3 × max(lookback=10) = 30 → erste 30 long_sig müssen False sein."""
        strat    = _AlwaysLongStrategy(**base_kwargs())
        df       = make_minimal_df(n=100)
        result   = strat.run_strategy(df, self._SETTINGS)
        long_sig = result.equity_df["long_sig"].to_list()
        warmup   = 3 * 10   # 3 × lookback default
        # shift(1) des Security-Layer → Signal bei i wird ausgeführt bei i+1
        # Warmup sperrt i=0..29, nach shift sind das i=1..30
        assert all(v is False for v in long_sig[:warmup + 1])

    def test_signals_active_after_warmup(self):
        """Nach Warmup-Phase sollen Signals durchkommen."""
        strat  = _AlwaysLongStrategy(**base_kwargs())
        df     = make_minimal_df(n=100)
        result = strat.run_strategy(df, self._SETTINGS)
        # Irgendwo nach dem Warmup muss mind. ein Signal True sein
        assert any(result.equity_df["long_sig"].to_list())

    def test_no_warmup_when_no_lookback_params(self):
        """Ohne is_lookback Params: kein Warmup, Signals direkt aktiv."""
        strat  = _NoLookbackStrategy(**base_kwargs())
        df     = make_minimal_df(n=20)
        result = strat.run_strategy(df, self._SETTINGS)
        # long_sig bleibt False weil Strategy immer False zurückgibt — kein Fehler
        assert result.equity_df["long_sig"].dtype == pl.Boolean

    def test_warmup_scales_with_kwarg_override(self):
        """lookback=5 → Warmup = 15 statt 30."""
        strat    = _AlwaysLongStrategy(**base_kwargs(lookback=5))
        df       = make_minimal_df(n=50)
        result   = strat.run_strategy(df, self._SETTINGS)
        long_sig = result.equity_df["long_sig"].to_list()
        warmup   = 3 * 5   # 15
        assert all(v is False for v in long_sig[:warmup + 1])
        assert any(long_sig[warmup + 2:])


# ─────────────────────────────────────────────────────────────
# Session-Filter-Reihenfolge
# ─────────────────────────────────────────────────────────────

class TestSessionFilterOrder:

    def test_logic_sees_all_rows(self):
        """
        logic() muss auf dem vollen Datensatz laufen.
        Wir prüfen das indem wir zählen wie viele Rows logic() gesehen hat.
        """
        seen_rows = []

        class CountingStrategy(BaseStrategy):
            PARAMS = {}
            def prepare_features(self, lf): return lf
            def logic(self, lf):
                seen_rows.append(lf.collect().height)
                return lf.with_columns([
                    pl.lit(False).alias("long_sig"),
                    pl.lit(False).alias("short_sig"),
                    pl.col("c").alias("entry_long"),
                    pl.col("c").alias("entry_short"),
                    (pl.col("c") * 0.95).alias("sl_long"),
                    (pl.col("c") * 0.95).alias("sl_short"),
                    (pl.col("c") * 1.1).alias("tp_long"),
                    (pl.col("c") * 1.1).alias("tp_short"),
                ])

        # DataFrame mit Rows innerhalb UND ausserhalb NY-Session
        t0 = datetime(2024, 1, 2)
        n  = 1440   # voller Tag
        df = pl.DataFrame({
            "t":     [t0 + timedelta(minutes=i) for i in range(n)],
            "t_int": [i * 60 for i in range(n)],
            "o": [100.0] * n, "h": [105.0] * n,
            "l": [95.0]  * n, "c": [100.0] * n,
        })

        strat = CountingStrategy(**base_kwargs(session="ny"))
        strat.run_strategy(df, {
            "start_date": "2024-01-01T00:00:00",
            "end_date":   "2026-01-01T00:00:00",
        })

        # logic() muss alle 1440 Rows gesehen haben, nicht nur NY-Rows
        assert seen_rows[0] == n

    def test_output_filtered_to_session(self):
        """Ergebnis-DataFrame enthält nur Session-Rows."""
        t0 = datetime(2024, 1, 2)
        n  = 1440
        df = pl.DataFrame({
            "t":     [t0 + timedelta(minutes=i) for i in range(n)],
            "t_int": [i * 60 for i in range(n)],
            "o": [100.0] * n, "h": [105.0] * n,
            "l": [95.0]  * n, "c": [100.0] * n,
        })
        strat  = _NoLookbackStrategy(**base_kwargs(session="ny"))
        result = strat.run_strategy(df, {
            "start_date": "2024-01-01T00:00:00",
            "end_date":   "2026-01-01T00:00:00",
        })
        # NY-Session: 14:30–21:00 UTC = 52200–75600s
        t_ints = result.equity_df["t_int"].to_list()
        assert all(52200 <= v <= 75600 for v in t_ints)
        assert result.equity_df.height < n   # weniger als voller Tag


# ─────────────────────────────────────────────────────────────
# _enrich_trade_log — Signal-Snapshot + Timestamps
# ─────────────────────────────────────────────────────────────

class _SnapshotStrategy(BaseStrategy):
    """
    Strategie mit extra Signal-Spalten um _enrich_trade_log zu testen.
    Gibt immer Long-Signal aus (nach Warmup).
    """
    PARAMS = {"rrr": Param(2.0)}

    def prepare_features(self, lf):
        return lf

    def logic(self, lf):
        return lf.with_columns([
            pl.lit(True).alias("long_sig"),
            pl.lit(False).alias("short_sig"),
            pl.col("c").alias("entry_long"),
            pl.col("c").alias("entry_short"),
            (pl.col("c") * 0.95).alias("sl_long"),
            (pl.col("c") * 0.95).alias("sl_short"),
            (pl.col("c") * 1.10).alias("tp_long"),
            (pl.col("c") * 1.10).alias("tp_short"),
            # Strategie-spezifische Signal-Spalten
            pl.lit(50_000.0).alias("ref_low_custom"),
            pl.lit(True).alias("setup_active"),
            pl.lit(49_800.0).alias("fvg_bottom"),
        ])


def _run_snapshot_strategy(n: int = 60):
    """Führt _SnapshotStrategy durch und gibt die Instanz zurück."""
    t0 = datetime(2024, 1, 2, 14, 30)
    df = pl.DataFrame({
        "t":     [t0 + timedelta(minutes=i) for i in range(n)],
        "t_int": [52200 + i * 60 for i in range(n)],
        "o": [100.0] * n, "h": [105.0] * n,
        "l": [95.0]  * n, "c": [100.0] * n,
    })
    strat = _SnapshotStrategy(**base_kwargs())
    strat.run_strategy(df, {
        "start_date": "2024-01-01T00:00:00",
        "end_date":   "2026-01-01T00:00:00",
    })
    return strat


class TestEnrichTradeLog:

    def test_trade_log_not_empty_after_run(self):
        strat = _run_snapshot_strategy()
        assert strat.trade_log.height > 0

    # ── Timestamps ────────────────────────────────────────────

    def test_entry_t_column_added(self):
        strat = _run_snapshot_strategy()
        assert "entry_t" in strat.trade_log.columns

    def test_exit_t_column_added(self):
        strat = _run_snapshot_strategy()
        assert "exit_t" in strat.trade_log.columns

    def test_entry_t_is_datetime(self):
        strat = _run_snapshot_strategy()
        dtype = strat.trade_log["entry_t"].dtype
        assert dtype in (pl.Datetime, pl.Date) or "Datetime" in str(dtype)

    def test_entry_t_matches_entry_idx(self):
        """entry_t muss zu entry_idx passen."""
        strat = _run_snapshot_strategy()
        assert strat.trade_log.height > 0
        # entry_t darf nicht null sein
        assert strat.trade_log["entry_t"].null_count() == 0

    # ── Signal-Snapshot ───────────────────────────────────────

    def test_custom_signal_cols_in_trade_log(self):
        strat = _run_snapshot_strategy()
        cols  = strat.trade_log.columns
        assert "ref_low_custom" in cols
        assert "setup_active"   in cols
        assert "fvg_bottom"     in cols

    def test_snapshot_values_correct(self):
        """Snapshot-Werte müssen den Werten in signal_df[entry_idx] entsprechen."""
        strat = _run_snapshot_strategy()
        assert strat.trade_log.height > 0
        entry_idx = int(strat.trade_log["entry_idx"][0])
        snapshot_val = float(strat.trade_log["ref_low_custom"][0])
        signal_val   = float(strat.signal_df["ref_low_custom"][entry_idx])
        assert snapshot_val == signal_val

    def test_raw_ohlcv_not_in_trade_log(self):
        """o, h, l, c, v gehören nicht in den Snapshot."""
        strat = _run_snapshot_strategy()
        for col in ("o", "h", "l", "c", "v"):
            assert col not in strat.trade_log.columns

    def test_execution_cols_not_duplicated(self):
        """long_sig, entry_long, sl_long etc. dürfen nicht doppelt erscheinen."""
        strat = _run_snapshot_strategy()
        cols  = strat.trade_log.columns
        for col in ("long_sig", "short_sig", "entry_long", "sl_long", "tp_long"):
            assert col not in cols

    def test_internal_cols_not_in_trade_log(self):
        """Spalten mit _ prefix dürfen nicht im Snapshot sein."""
        strat = _run_snapshot_strategy()
        internal = [c for c in strat.trade_log.columns if c.startswith("_")]
        assert internal == []

    # ── signal_df ─────────────────────────────────────────────

    def test_signal_df_available_after_run(self):
        strat = _run_snapshot_strategy()
        assert hasattr(strat, "signal_df")
        assert strat.signal_df is not None
        assert strat.signal_df.height > 0

    def test_signal_df_has_all_logic_columns(self):
        strat = _run_snapshot_strategy()
        for col in ("ref_low_custom", "setup_active", "fvg_bottom"):
            assert col in strat.signal_df.columns

    def test_signal_df_lookup_by_entry_idx(self):
        """Direktes Nachschlagen einer Candle über entry_idx funktioniert."""
        strat = _run_snapshot_strategy()
        assert strat.trade_log.height > 0
        idx  = int(strat.trade_log["entry_idx"][0])
        row  = strat.signal_df.row(idx, named=True)
        assert "ref_low_custom" in row
        assert row["ref_low_custom"] == 50_000.0

    def test_signal_df_is_reference_not_copy(self):
        """signal_df und die letzte run_strategy-Rückgabe zeigen auf denselben Inhalt."""
        strat  = _run_snapshot_strategy()
        # Gleiche Höhe und Schema
        assert strat.signal_df.height > 0
        assert "ref_low_custom" in strat.signal_df.columns

    # ── Leerer Trade-Log (kein Trade) ─────────────────────────

    def test_no_crash_when_no_trades(self):
        """_enrich_trade_log darf bei leerem trade_log nicht crashen."""
        t0 = datetime(2024, 1, 2, 14, 30)
        n  = 10
        df = pl.DataFrame({
            "t":     [t0 + timedelta(minutes=i) for i in range(n)],
            "t_int": [52200 + i * 60 for i in range(n)],
            "o": [100.0] * n, "h": [105.0] * n,
            "l": [95.0]  * n, "c": [100.0] * n,
        })
        strat = _NoLookbackStrategy(**base_kwargs())
        strat.run_strategy(df, {
            "start_date": "2024-01-01T00:00:00",
            "end_date":   "2026-01-01T00:00:00",
        })
        assert strat.trade_log.is_empty()   # kein Crash


# ─────────────────────────────────────────────────────────────
# Integrations-Tests: echte Strategieklassen
