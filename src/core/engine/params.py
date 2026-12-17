"""
params.py — Param-Beschreibung und Optuna-Integration.

Param beschreibt einen konfigurierbaren Strategie-Parameter.
_CLONE_NAMED_ARGS mappt Framework-Kwargs auf Instanz-Attribute für clone().
"""
from __future__ import annotations



class Param:
    """
    Beschreibt einen konfigurierbaren Strategie-Parameter.

    default    : Standardwert (wird genutzt wenn nicht per kwarg überschrieben)
    low / high : Suchbereich für Optuna — None bedeutet "nicht optimieren"
    step       : Schrittgröße für float-Parameter (optional)
    choices    : Werteliste für kategorische Parameter

    Typ-Inferenz:
        choices gesetzt            → "categorical"
        default ist int + kein step → "int"
        sonst                      → "float"

    Warmup-Markierung (fluent):
        .lookback_for()  → historisches Vergleichsfenster  (z.B. atr_period, cvd_lookback)
        .remember_for()  → Persistence-Fenster nach Event  (z.B. remember_bars)
        Beide setzen is_lookback=True → Wert fließt in Warmup-Berechnung ein (3 × max)

    Beispiele:
        Param(2.0, low=1.0, high=4.0, step=0.1)          # float, wird optimiert
        Param(14,  low=7,   high=28).lookback_for()        # int, wird optimiert + Warmup
        Param(5,   low=2,   high=10).remember_for()        # Event-Persistence + Warmup
        Param(0.5)                                         # float, wird NICHT optimiert
    """

    def __init__(self, default, *, low=None, high=None, step=None, choices=None):
        self.default     = default
        self.low         = low
        self.high        = high
        self.step        = step
        self.choices     = choices
        self.is_lookback = False

        if choices is not None:
            self.dtype = "categorical"
        elif isinstance(default, int) and step is None and low is not None:
            self.dtype = "int"
        else:
            self.dtype = "float"

    def lookback_for(self) -> "Param":
        """Markiert diesen Parameter als historisches Vergleichsfenster."""
        self.is_lookback = True
        return self

    def remember_for(self) -> "Param":
        """Markiert diesen Parameter als Persistence-Fenster nach einem Event."""
        self.is_lookback = True
        return self

    @property
    def optimize(self) -> bool:
        """True wenn Optuna diesen Parameter optimieren soll."""
        return self.low is not None or self.choices is not None

    def suggest(self, trial, name: str):
        """Gibt trial.suggest_*-Aufruf zurück."""
        if self.dtype == "int":
            return trial.suggest_int(name, int(self.low), int(self.high))
        elif self.dtype == "categorical":
            return trial.suggest_categorical(name, self.choices)
        else:
            return trial.suggest_float(name, float(self.low), float(self.high),
                                       step=self.step)


# Named-Init-Args die der Optimizer in trial-params übergeben kann.
# Format: param_name → (attr_name_auf_strat, max_suchbereich_oder_None)
# Wird in BaseStrategy.clone() verwendet — nicht im Optimizer.
_CLONE_NAMED_ARGS: dict[str, tuple[str, float | None]] = {
    "risk_percent":          ("risk_percent",          0.03),
    "max_concurrent_trades": ("max_concurrent_trades", 2.0),
    "max_trade_candles":     ("max_trade_candles",     None),
    "max_leverage":          ("max_leverage",           None),
    "session":               ("trade_window",           None),
}
