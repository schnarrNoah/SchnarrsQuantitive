"""
exits.py — Exit-Regeln für den JIT-Simulator

  Dynamic Exits   — Verändern SL/TP während ein Trade läuft:
                      break_even_at()         SL → Entry nach N×R Profit
                      trailing_stop()         SL wandert N×R hinter Best-Price
                      take_profit_partial()   Teilschließung bei N×R Profit

  Force Exits     — Schließen eine Position bedingungslos:
                      max_hold()              Timeout nach N Kerzen
                      exit_on_stagnation()    Exit wenn N Kerzen lang Close gegen Entry
                      exit_on_adverse_delta() Exit wenn N Kerzen lang Order-Flow ungünstig

  Scalping Exits  — Schnelle dynamische Exits für kurze Haltedauern:
                      velocity_exit()         Exit wenn Momentum unter ATR-Schwelle fällt
                      dynamic_tp()            Zweites TP-Ziel (TP2) in R; aktiviert via Trigger
                      absorption_wait()       Bei TP: Warte auf Absorption bevor geschlossen

Account-Heat-Grenzen (daily_loss_limit, weekly_drawdown_limit) liegen in
HeatManager (heat.py) — sie sind Python-seitig und kein JIT-Parameter.
Für Live-Trading: prüfe diese Werte vor dem Order-Absenden. Für
Backtest-Analyse: nutze AccountHeatAnalyzer.

Alle Methoden geben self zurück (Chaining). Der JIT-Simulator bekommt
skalare Werte via RiskManager.build_sim_params(). Trigger-Arrays
(velocity_stall, tp_extend_trigger) werden via RiskLayer.compute()
pre-kompiliert und separat übergeben.
"""

from __future__ import annotations

from src.risk.scalping import ScalpingConfig


class ExitRules:
    """
    Konfiguriert alle Exit-Regeln für eine Strategie.

    Wird vom RiskManager verwaltet und via build_sim_params() an den
    JIT-Simulator übergeben.

    Alle r-Werte sind in R-Einheiten (Vielfache des initialen Risikos).
    0.0 bedeutet deaktiviert.

    Beispiel:
        rules = ExitRules()
        rules.break_even_at(1.0).trailing_stop(1.0).exit_on_stagnation(30)
    """

    def __init__(self, *, max_trade_candles: int = 390):
        # ── Dynamic Exits ─────────────────────────────────────────────
        self.break_even_r_long:    float = 0.0
        self.break_even_r_short:   float = 0.0
        self.trailing_r_long:      float = 0.0
        self.trailing_r_short:     float = 0.0
        self.tp1_r_long:           float = 0.0
        self.tp1_r_short:          float = 0.0
        self.tp1_size:             float = 0.5
        # ── Force Exits ───────────────────────────────────────────────
        self.max_trade_candles:    int        = max_trade_candles
        self.stagnation_exit_bars: int        = 0
        self.delta_exit_bars:      int        = 0
        self._session_end_key:     str | None = None
        # ── Scalping (RiskLayer + JIT) ────────────────────────────────
        self._scalping = ScalpingConfig()

    # ── Dynamic Exit API ──────────────────────────────────────────────────────

    def break_even_at(self, r: float, *, long: bool = True, short: bool = True) -> "ExitRules":
        """
        SL auf Entry verschieben sobald der Trade N×R im Profit ist.

        Args:
            r:     R-Multiple ab dem Break-Even aktiviert wird (z.B. 1.0 = nach 1R Profit)
            long:  Break-Even für Long-Trades aktivieren
            short: Break-Even für Short-Trades aktivieren
        """
        if r < 0:
            raise ValueError(f"break_even_at: r muss >= 0 sein, got {r}")
        if long:
            self.break_even_r_long  = float(r)
        if short:
            self.break_even_r_short = float(r)
        return self

    def trailing_stop(self, r: float, *, long: bool = True, short: bool = True) -> "ExitRules":
        """
        SL wandert N×R hinter dem besten erreichten Preis.

        Aktiviert sich sobald der Trade den Trailing-Level zum ersten Mal
        überschreitet. Danach folgt der SL dem Best-Price.

        Args:
            r:     Trail-Abstand in R (z.B. 1.0 = SL liegt 1R unter Best-Price)
            long:  Trailing für Long-Trades aktivieren
            short: Trailing für Short-Trades aktivieren
        """
        if r < 0:
            raise ValueError(f"trailing_stop: r muss >= 0 sein, got {r}")
        if long:
            self.trailing_r_long  = float(r)
        if short:
            self.trailing_r_short = float(r)
        return self

    def take_profit_partial(
        self, r: float, size: float = 0.5, *, long: bool = True, short: bool = True
    ) -> "ExitRules":
        """
        Teilposition bei N×R Profit schließen. Rest läuft mit SL auf Entry weiter.

        Args:
            r:     R-Multiple für den ersten Teilausstieg (z.B. 1.0 = bei 1R)
            size:  Anteil der Position der geschlossen wird (0.5 = 50%)
            long:  Partial-TP für Long-Trades aktivieren
            short: Partial-TP für Short-Trades aktivieren
        """
        if r < 0:
            raise ValueError(f"take_profit_partial: r muss >= 0 sein, got {r}")
        if not 0 < size < 1:
            raise ValueError(f"take_profit_partial: size muss in (0, 1) liegen, got {size}")
        if long:
            self.tp1_r_long  = float(r)
        if short:
            self.tp1_r_short = float(r)
        self.tp1_size = float(size)
        return self

    # ── Force Exit API ────────────────────────────────────────────────────────

    def max_hold(self, candles: int) -> "ExitRules":
        """
        Force-Close nach N Kerzen (Timeout). exit_reason=0.

        Args:
            candles: Maximale Haltedauer in Kerzen (z.B. 390 = 1 Handelstag bei 1m)
        """
        if candles < 1:
            raise ValueError(f"max_hold: candles muss >= 1 sein, got {candles}")
        self.max_trade_candles = int(candles)
        return self

    def exit_on_stagnation(self, bars: int) -> "ExitRules":
        """
        Exit wenn N Kerzen in Folge der Close gegen die Entry-Seite läuft.
        exit_reason=5.

        Sinnvoll für Breakout-Strategien: wenn der Preis nach dem Entry
        N Kerzen lang unter dem Entry-Preis bleibt → kein Follow-Through → Exit.

        Args:
            bars: Anzahl konsekutiver adverser Kerzen bis zum Exit (0 = deaktiviert)
        """
        if bars < 0:
            raise ValueError(f"exit_on_stagnation: bars muss >= 0 sein, got {bars}")
        self.stagnation_exit_bars = int(bars)
        return self

    def exit_on_adverse_delta(self, bars: int) -> "ExitRules":
        """
        Exit wenn N Kerzen in Folge der Order-Flow (Delta) gegen den Trade läuft.
        exit_reason=6.

        Benötigt buy_vol/sell_vol-Spalten (Tick-Daten). Ohne Tick-Daten
        bleibt delta=0 und dieser Exit wird nie ausgelöst.

        Args:
            bars: Anzahl konsekutiver Kerzen mit adversem Delta bis zum Exit (0 = deaktiviert)
        """
        if bars < 0:
            raise ValueError(f"exit_on_adverse_delta: bars muss >= 0 sein, got {bars}")
        self.delta_exit_bars = int(bars)
        return self

    def close_at_session_end(self, session: str) -> "ExitRules":
        """
        Force-Close aller offenen Positionen auf der letzten Kerze einer Session.
        exit_reason=9.

        Schützt vor Overnight-Gaps und -Risiken. Der Exit erfolgt zum Close
        der letzten Session-Kerze (nicht am Open der Folgekerze).

        Benötigt eine 't'-Spalte im DataFrame (wird von build_sim_params verwendet).

        Bekannte Sessions: 'as' (00:00–06:00), 'lo' (08:00–16:30), 'ny' (14:30–21:00)

        Args:
            session: Session-Key ('as', 'lo', 'ny', 'sy')
        """
        from src.indicators.session_extrema import SessionProcessor
        if session not in SessionProcessor.SESSIONS:
            raise ValueError(
                f"close_at_session_end: unbekannte Session '{session}'. "
                f"Bekannt: {list(SessionProcessor.SESSIONS.keys())}"
            )
        self._session_end_key = session
        return self

    # ── Scalping Exit API ─────────────────────────────────────────────────────

    def velocity_exit(self, *, atr_fraction: float, bars: int) -> "ExitRules":
        """
        Fast-Exit wenn Momentum für N Kerzen unter atr_fraction × ATR fällt.
        exit_reason=7.

        Benötigt eine 'atr'-Spalte im DataFrame (aus prepare_features()).
        Ohne ATR-Spalte bleibt dieser Exit deaktiviert.

        Args:
            atr_fraction: Minimale price velocity relativ zur ATR (z.B. 0.3 = 30% ATR/Bar)
            bars:         Konsekutive stall-Bars bis zum Exit
        """
        if atr_fraction <= 0:
            raise ValueError(f"velocity_exit: atr_fraction muss > 0 sein, got {atr_fraction}")
        if bars < 1:
            raise ValueError(f"velocity_exit: bars muss >= 1 sein, got {bars}")
        self._scalping.velocity_atr_fraction = float(atr_fraction)
        self._scalping.velocity_exit_bars    = int(bars)
        return self

    def dynamic_tp(
        self,
        *,
        tp2_r:                      float,
        rsi_long_max:               float = 0.0,
        rsi_short_min:              float = 0.0,
        tp_extend_absorption_ratio: float = 0.0,
    ) -> "ExitRules":
        """
        Zweites TP-Ziel (TP2) in R. Wird aktiviert wenn tp_extend_trigger feuert.
        exit_reason=8 wenn TP2 getroffen.

        Trigger-Bedingungen (AND-verknüpft, 0.0 = ignorieren):
            rsi_long_max:               Long-Trigger wenn RSI < Schwelle
            rsi_short_min:              Short-Trigger wenn RSI > Schwelle
            tp_extend_absorption_ratio: Trigger wenn buy/sell Vol-Ratio > Schwelle

        Ohne konfigurierte Bedingungen: TP2 wird sofort am Entry aktiviert.

        Benötigt 'atr'-Spalte für TP2-Berechnung (TP2 = entry ± initial_risk × tp2_r).

        Args:
            tp2_r:                      Erweitertes TP-Ziel in R (muss > tp1_r sein)
            rsi_long_max:               RSI-Schwelle für Long-Trigger (0 = ignorieren)
            rsi_short_min:              RSI-Schwelle für Short-Trigger (0 = ignorieren)
            tp_extend_absorption_ratio: Vol-Ratio für Absorptions-Trigger (0 = ignorieren)
        """
        if tp2_r <= 0:
            raise ValueError(f"dynamic_tp: tp2_r muss > 0 sein, got {tp2_r}")
        self._scalping.tp2_r                      = float(tp2_r)
        self._scalping.tp_extend_rsi_long_max     = float(rsi_long_max)
        self._scalping.tp_extend_rsi_short_min    = float(rsi_short_min)
        self._scalping.tp_extend_absorption_ratio = float(tp_extend_absorption_ratio)
        return self

    def absorption_wait(self, *, ratio: float, max_bars: int) -> "ExitRules":
        """
        Bei TP (oder TP2): warte auf Gegenseite-Absorption bevor geschlossen wird.

        Wenn buy_vol / sell_vol > ratio (Long) bzw. sell_vol / buy_vol > ratio (Short)
        läuft der Trade bis zu max_bars Kerzen weiter statt sofort zu schließen.
        Danach wird bei aktuellem Preis geschlossen.

        Benötigt buy_vol/sell_vol-Spalten. Ohne diese: immer sofort schließen.

        Args:
            ratio:    Vol-Ratio Schwelle (z.B. 2.5 = buy_vol 2.5× sell_vol)
            max_bars: Maximale Wartezeit in Kerzen
        """
        if ratio <= 0:
            raise ValueError(f"absorption_wait: ratio muss > 0 sein, got {ratio}")
        if max_bars < 1:
            raise ValueError(f"absorption_wait: max_bars muss >= 1 sein, got {max_bars}")
        self._scalping.absorption_ratio    = float(ratio)
        self._scalping.absorption_max_bars = int(max_bars)
        return self

    def __repr__(self) -> str:
        active = []
        if self.break_even_r_long or self.break_even_r_short:
            active.append(f"break_even(L={self.break_even_r_long}, S={self.break_even_r_short})")
        if self.trailing_r_long or self.trailing_r_short:
            active.append(f"trailing(L={self.trailing_r_long}, S={self.trailing_r_short})")
        if self.tp1_r_long or self.tp1_r_short:
            active.append(f"tp1(L={self.tp1_r_long}, S={self.tp1_r_short}, size={self.tp1_size})")
        if self.stagnation_exit_bars:
            active.append(f"stagnation({self.stagnation_exit_bars}bars)")
        if self.delta_exit_bars:
            active.append(f"adverse_delta({self.delta_exit_bars}bars)")
        if self._session_end_key:
            active.append(f"session_end({self._session_end_key})")
        sc = self._scalping
        if sc.velocity_exit_bars:
            active.append(f"velocity_exit(frac={sc.velocity_atr_fraction}, bars={sc.velocity_exit_bars})")
        if sc.tp2_r:
            active.append(f"dynamic_tp(tp2_r={sc.tp2_r})")
        if sc.absorption_ratio:
            active.append(f"absorption_wait(ratio={sc.absorption_ratio}, max={sc.absorption_max_bars}bars)")
        active.append(f"max_hold({self.max_trade_candles})")
        return f"ExitRules({', '.join(active)})"
