"""
base.py — BaseStrategy (slim)

Koordiniert _LifecycleMixin und _BacktestMixin.
Definiert das Param-System, den Konstruktor und die abstrakten Hooks
die Subklassen implementieren (configure_risk, sessions, prepare_features, logic).
"""
from __future__ import annotations


import polars as pl

from src.core.engine.params import Param, _CLONE_NAMED_ARGS  # noqa: F401 — re-export Param
from src.core.engine.lifecycle import _LifecycleMixin
from src.core.engine.backtest import _BacktestMixin
from src.simulation.interfaces import BacktestResult
from src.simulation.slippage import SlippageModel
from src.risk.manager import RiskManager
from src.core.log import get_logger


class BaseStrategy(_LifecycleMixin, _BacktestMixin):
    """
    Basisklasse für alle Strategien.

    Subklassen definieren PARAMS als Klassen-Attribut:
        PARAMS = {
            "rrr":          Param(2.0, low=1.0, high=4.0, step=0.1),
            "atr_period":   Param(14,  low=7,   high=28).lookback_for(),
            "break_even_r": Param(0.5),   # kein low/high → nicht optimiert
        }

    BaseStrategy übernimmt automatisch:
        - Parameter aus PARAMS in self setzen (Default oder kwarg-Override)
        - get_lookback_periods()  aus .lookback_for() / .remember_for() Params
        - optuna_space()          aus optimize=True Params
        - Warmup-Berechnung       aus 3 × max(get_lookback_periods())

    In config.yaml pro Strategie: nur active, module_name, class_name, display_name.
    Keine params-Sektion mehr nötig.

    Framework-Parameter (aus config.yaml):
        initial_balance, risk_percent, entry_fee_rate, exit_fee_rate,
        slippage, max_concurrent_trades, max_trade_candles
    """

    # Framework-Defaults — Subklassen fügen eigene PARAMS hinzu
    PARAMS: dict[str, Param] = {}

    # Welche Assets diese Strategie tradet (Tickers, z.B. "BTCUSDT").
    # Leer = runner nutzt das erste Asset aus der config-assets-Liste.
    TRADE_ASSETS: list[str] = []

    # ── Konstruktor ───────────────────────────────────────────────────────────

    def __init__(self, name, initial_balance, risk_percent,
                 max_concurrent_trades=1, max_trade_candles=390,
                 max_leverage=10.0,
                 entry_fee_rate=0.0005, exit_fee_rate=0.0005,
                 limit_entry_fee_rate=0.0002,
                 slippage=0.0001, slippage_model=None,
                 session=None, exclude_times=None,
                 portfolio_manager=None,
                 **kwargs):
        self.name                  = name
        self.initial_balance       = initial_balance
        self.risk_percent          = risk_percent
        self.max_concurrent_trades = max_concurrent_trades
        self.max_trade_candles     = max_trade_candles
        self.max_leverage          = max_leverage
        self.entry_fee_rate        = entry_fee_rate
        self.exit_fee_rate         = exit_fee_rate
        self.limit_entry_fee_rate  = limit_entry_fee_rate
        # SlippageModel hat Vorrang vor dem legacy slippage-Scalar
        self.slippage_model        = slippage_model or SlippageModel.flat(slippage)
        self.trade_window          = session        # None | "lo" | ["lo", "ny"]
        self.exclude_times         = exclude_times  # None | [["17:00", "18:00"], ...]
        self._portfolio_manager    = portfolio_manager
        # Callable[[], bool] — injiziert von PortfolioOrchestrator.register() oder Pipeline.
        # Gibt True zurück wenn die Strategie handeln darf (nicht korrelations-blockiert).
        # None = kein Korrelations-Blocking aktiv.
        self._corr_block_gate: "Callable[[], bool] | None" = None

        # Alle PARAMS (inkl. geerbte) aus kwargs laden oder Default verwenden.
        # Reihenfolge: MRO-Merge stellt sicher dass Subklassen-PARAMS
        # die BaseStrategy-PARAMS überschreiben.
        # Ausnahme: Named-Init-Args (z.B. risk_percent) sind bereits gesetzt —
        # hasattr-Guard verhindert dass der PARAMS-Default sie überschreibt,
        # aber sie werden aus kwargs konsumiert wenn vorhanden.
        for param_name, param in type(self)._resolved_params().items():
            if hasattr(self, param_name):
                kwargs.pop(param_name, None)   # konsumieren, aber nicht überschreiben
            else:
                setattr(self, param_name, kwargs.pop(param_name, param.default))

        self.risk = RiskManager(
            self.risk_percent,
            max_leverage=self.max_leverage,
            max_concurrent=self.max_concurrent_trades,
            max_trade_candles=self.max_trade_candles,
        )

        self.pnl_col   = f"pnl_{self.name.lower()}"
        self.trade_log = pl.DataFrame()
        self._log      = get_logger(f"strategy.{self.name}")

        self.configure_risk()

    # ── Asset-Properties ─────────────────────────────────────────────────────

    def _setup_asset_properties(self, tickers: list[str]) -> None:
        """Setzt self.{ticker} für alle geladenen Assets — aufgerufen vom Runner."""
        from src.signals.asset import Asset
        for ticker in tickers:
            setattr(self, ticker.lower(), Asset(ticker.lower()))

    # ── PARAMS-Hilfsmethoden ──────────────────────────────────────────────────

    @classmethod
    def _resolved_params(cls) -> dict[str, "Param"]:
        """
        Gibt die PARAMS aller Klassen in der MRO zusammengeführt zurück.
        Subklassen-PARAMS überschreiben Base-PARAMS (Last-Write-Wins nach MRO).
        Ergebnis wird pro Klasse gecacht — MRO ändert sich nicht zur Laufzeit.
        """
        if "_resolved_params_cache" not in cls.__dict__:
            params: dict[str, Param] = {}
            for klass in reversed(cls.__mro__):
                if "PARAMS" in klass.__dict__:
                    params.update(klass.__dict__["PARAMS"])
            cls._resolved_params_cache = params
        return cls._resolved_params_cache

    def get_lookback_periods(self) -> list[int]:
        """
        Gibt alle Lookback-Perioden zurück (is_lookback=True Params).
        Wird für Auto-Warmup genutzt: warmup = 3 × max(periods).
        """
        return [
            int(getattr(self, name))
            for name, param in type(self)._resolved_params().items()
            if param.is_lookback
        ]

    @classmethod
    def optuna_space(cls, trial) -> dict:
        """
        Auto-generiert aus allen PARAMS mit optimize=True.
        Subklassen müssen diese Methode nicht mehr überschreiben.
        """
        return {
            name: param.suggest(trial, name)
            for name, param in cls._resolved_params().items()
            if param.optimize
        }

    @classmethod
    def from_template(
        cls,
        template: "BaseStrategy",
        override_params: dict,
        *,
        override_risk_percent: float | None = None,
    ) -> "BaseStrategy":
        """
        Erzeugt eine neue Instanz mit derselben Basis-Konfiguration wie `template`.

        Basis-Config (name, balance, fees, slippage, concurrency) wird vom Template
        übernommen. `override_params` kann jeden dieser Werte überschreiben und trägt
        alle strategie-spezifischen PARAMS. `override_risk_percent` ersetzt risk_percent
        (z.B. für Kelly-Sizing im WFO).
        """
        strat_class = type(template)
        base_kwargs = dict(
            name=template.name,
            initial_balance=template.initial_balance,
            risk_percent=override_risk_percent if override_risk_percent is not None
                         else template.risk_percent,
            entry_fee_rate=template.entry_fee_rate,
            exit_fee_rate=template.exit_fee_rate,
            limit_entry_fee_rate=template.limit_entry_fee_rate,
            slippage_model=template.slippage_model,
            max_concurrent_trades=template.max_concurrent_trades,
            max_trade_candles=template.max_trade_candles,
            session=template.trade_window,
        )
        base_kwargs.update(override_params)
        clone = strat_class(**base_kwargs)
        # __init__ leitet pnl_col aus dem Namen her (f"pnl_{name.lower()}") und
        # kennt keine evtl. Leg-Suffixierung (siehe Pipeline._run_asset()) — die
        # muss vom Template übernommen werden, sonst schreibt run_strategy()
        # unter einem anderen Spaltennamen als der Aufrufer (WFO/CPCV) danach
        # sucht (ColumnNotFoundError bzw. leere oos_metrics für jeden Split).
        clone.pnl_col = template.pnl_col
        return clone

    # ── ValidationTarget-Protokoll ────────────────────────────────────────────
    # Diese drei Methoden erfüllen src.validation.interfaces.ValidationTarget.
    # Optimizer und WFO kennen nur das Protokoll — kein BaseStrategy-Import nötig.

    def run(self, data: pl.DataFrame, filter_settings: dict) -> "BacktestResult":
        """Protokoll-Adapter — delegiert an run_strategy."""
        return self.run_strategy(data, filter_settings)

    def clone(
        self,
        params: dict,
        *,
        override_risk_percent: float | None = None,
    ) -> "BaseStrategy":
        """
        Gibt eine neue Instanz mit denselben Basis-Settings zurück, aber
        mit `params` als Overrides. Named-Init-Args (risk_percent, session, …)
        werden aus `params` herausgepoppt und als explizite Konstruktor-Kwargs
        übergeben — das verhindert "multiple values for keyword argument"-Fehler.
        """
        params   = dict(params)
        resolved = type(self)._resolved_params()
        overrides: dict = {}
        _SENTINEL = object()

        for param_name, (attr_name, max_range) in _CLONE_NAMED_ARGS.items():
            default = getattr(self, attr_name, _SENTINEL)
            if default is _SENTINEL:
                continue
            value = params.pop(param_name, default)
            overrides[param_name] = value

            if max_range is not None and param_name in resolved:
                p = resolved[param_name]
                if p.optimize and p.low is not None and p.high is not None:
                    if float(p.high) - float(p.low) > max_range:
                        import warnings
                        warnings.warn(
                            f"{param_name} Suchbereich {p.low}–{p.high} zu breit "
                            f"(>{max_range}); begünstigt Overfitting der Positionsgröße.",
                            stacklevel=3,
                        )

        return type(self).from_template(
            self,
            {**overrides, **params},
            override_risk_percent=override_risk_percent,
        )

    def resolved_params(self) -> dict:
        """Protokoll-Adapter — delegiert an _resolved_params()."""
        return type(self)._resolved_params()

    # ── Abstract Hooks ────────────────────────────────────────────────────────

    def configure_risk(self) -> None:
        """
        Risk-Konfiguration für die Strategie.

        Wird automatisch am Ende von __init__ aufgerufen — alle PARAMS
        sind bereits aufgelöst, self.* ist vollständig verfügbar.

        Subklassen überschreiben diese Methode statt __init__ zu definieren:

            def configure_risk(self):
                (self.risk
                    .break_even_at(self.break_even_r)
                    .trailing_stop(self.trailing_r)
                    .exit_on_stagnation(self.stagnation_exit_bars))

        Alle risk-Methoden:

            # Dynamic Exits (SL/TP während Trade läuft)
            self.risk.break_even_at(r)               # SL → Entry nach N×R Profit
            self.risk.trailing_stop(r)               # SL folgt Best-Price mit N×R Abstand
            self.risk.take_profit_partial(r, size)   # Teilschließung bei N×R, Rest läuft

            # Force Exits (Position bedingungslos schließen)
            self.risk.max_hold(candles)              # Timeout nach N Kerzen
            self.risk.exit_on_stagnation(bars)       # N Kerzen Close gegen Trade → Exit
            self.risk.exit_on_adverse_delta(bars)    # N Kerzen Order-Flow gegen Trade → Exit

            # Sizing
            self.risk.fixed_fraction(0.01)           # Überschreibt risk_percent
            self.risk.risk_per_trade_cap(500)        # Max. Risiko pro Trade in $
            self.risk.kelly_fraction(0.5)            # Half-Kelly nach WFO IS-Lauf

            # Account Heat (Live-Trading)
            self.risk.daily_loss_limit(0.05)         # Stop nach 5% Tagesverlust
            self.risk.weekly_drawdown_limit(0.10)    # Stop nach 10% Wochenverlust

        Alle Methoden sind chainbar und unterstützen optimierbare PARAMS:

            PARAMS = {"break_even_r": Param(1.0, low=0.5, high=2.0, step=0.5)}

            def configure_risk(self):
                self.risk.break_even_at(self.break_even_r)  # Optuna variiert diesen Wert
        """
        pass

    def sessions(self) -> list:
        """
        Deprecated — kein Override mehr nötig.

        Session.high / Session.low registrieren ihren Compute-Dep automatisch
        über den FeatureDep-Mechanismus in Signal.build(). sessions() wird
        nur noch als Backwards-Compat-Shim behalten.

        Statt:
            def sessions(self):
                self.ny = Session("ny")
                return [self.ny]

        Einfach in entry_rules() lokal instanziieren:
            ny = Session("ny")   # auto-berechnet wenn ny.high / ny.low benutzt wird
        """
        return []

    def prepare_features(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        """Feature-Berechnung (Swings, FVG, MTF). Default: kein Eingriff."""
        return lf

    def logic(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        """Koordinator — nicht überschreiben. entry_rules() und exit_rules() implementieren."""
        strat = self.entry_rules(lf)
        if hasattr(strat, "apply_risk_profiles"):
            strat.apply_risk_profiles(self.risk)
        return self.exit_rules(strat)

    def entry_rules(self, lf: pl.LazyFrame):
        """
        Phase 1 — Vor dem Trade: Signale, Kontext, Dedup-Guards, Entry-Konfiguration.
        Gibt das Signal-Objekt (noch nicht gebaut) zurück.

        Zu implementieren:
            asset = Asset()
            strat = Signal(lf)
            strat.enter_long_when(...)
            strat.enter_short_when(...)
            # strat.entry_at(...)
            # strat.use_limit_entry(max_wait_bars=5)
            # strat.confirm_with_delta()
            # strat.one_signal_per_day()
            return strat
        """
        raise NotImplementedError("Subklasse muss entry_rules() definieren!")

    def exit_rules(self, strat):
        """
        Phase 3 — Exit-Plan: SL-Level, TP-Level, strat.build().

        Default: ruft strat.build() auf — greift wenn SL/TP bereits in
        entry_rules() via long(sl=..., tp_rrr=...) / short(...) gesetzt wurden.

        Überschreiben wenn SL/TP separat definiert werden sollen:
            strat.stop_loss_at(long=..., short=...)
            strat.take_profit_rrr(ratio=...)
            return strat.build()
        """
        return strat.build()
