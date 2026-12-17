from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from src.core.log import get_logger
from src.core.errors import ValidationError

_log = get_logger("pipeline.simulator")

# ── Trade-Log Spalten-Indizes ─────────────────────────────────────────────────
# Numba (@njit) löst Integer-Konstanten zur Compile-Zeit auf — kein Overhead.
# TRADE_LOG_COLS (Python-Dict) für den Post-JIT-Layer in backtest.py.
_TL_ENTRY_IDX  = 0
_TL_EXIT_IDX   = 1
_TL_DIRECTION  = 2
_TL_ENTRY_P    = 3
_TL_EXIT_P     = 4
_TL_REASON     = 5
_TL_NET_PNL    = 6
_TL_MAE_R      = 7
_TL_MFE_R      = 8
_TL_SL_PRICE   = 9
_TL_TP_PRICE   = 10
_TL_COST       = 11

TRADE_LOG_COLS: dict[str, int] = {
    "entry_idx":     _TL_ENTRY_IDX,
    "exit_idx":      _TL_EXIT_IDX,
    "direction":     _TL_DIRECTION,
    "entry_price":   _TL_ENTRY_P,
    "exit_price":    _TL_EXIT_P,
    "exit_reason":   _TL_REASON,
    "pnl":           _TL_NET_PNL,
    "mae_r":         _TL_MAE_R,
    "mfe_r":         _TL_MFE_R,
    "sl_price":      _TL_SL_PRICE,
    "tp_price":      _TL_TP_PRICE,
    "cost_notional": _TL_COST,
}


# ── SimInput — typisierte Eingabe-Struktur ────────────────────────────────────

@dataclass
class OHLCVArrays:
    o:        np.ndarray
    h:        np.ndarray
    l:        np.ndarray
    c:        np.ndarray
    v:        np.ndarray
    buy_vol:  np.ndarray
    sell_vol: np.ndarray


@dataclass
class SignalArrays:
    long_entries:    np.ndarray
    short_entries:   np.ndarray
    entry_long:      np.ndarray
    entry_short:     np.ndarray
    sl_long:         np.ndarray
    sl_short:        np.ndarray
    tp_long:         np.ndarray
    tp_short:        np.ndarray
    limit_wait_bars: np.ndarray  # int32, shape=(n,) — 0=Market, N=Limit mit N-Bar-Warte


@dataclass
class SimInput:
    """
    Typisierter Container für alle JIT-Eingaben.

    Verhindert stille Fehler durch falsch geordnete Positional-Arrays.
    run_simulation() entpackt intern — jit_simulator bleibt unverändert.
    """
    ohlcv:   OHLCVArrays
    signals: SignalArrays
    balance: float
    risk_pc: float


def _no_trigger() -> np.ndarray:
    return np.zeros(1, dtype=np.bool_)


@dataclass
class SimParams:
    """
    Typisierter Container für alle Risk-/Execution-Parameter des JIT-Simulators.

    Ersetzt das lose **risk_params-Dict: RiskManager.build_sim_params() ist
    die einzige Konstruktionsstelle. jit_simulator() bleibt unverändert —
    run_simulation() entpackt dieses Objekt in die bestehenden Keyword-Argumente.
    """
    # ── Sizing ────────────────────────────────────────────────────────────
    max_concurrent:      int   = 1
    max_trade_candles:   int   = 390
    max_leverage:        float = 10.0
    risk_per_trade_cap:  float = 0.0
    # ── Dynamic/Force Exits ───────────────────────────────────────────────
    stagnation_exit_bars: int   = 0
    delta_exit_bars:      int   = 0
    break_even_r_long:    float = 0.0
    break_even_r_short:   float = 0.0
    trailing_r_long:      float = 0.0
    trailing_r_short:     float = 0.0
    tp1_r_long:           float = 0.0
    tp1_r_short:          float = 0.0
    tp1_size:             float = 0.5
    # ── Scalping ──────────────────────────────────────────────────────────
    tp2_r_long:           float = 0.0
    tp2_r_short:          float = 0.0
    absorption_ratio:     float = 0.0
    absorption_max_bars:  int   = 0
    # ── Per-Bar Trigger-Arrays ────────────────────────────────────────────
    velocity_stall:          np.ndarray = field(default_factory=_no_trigger)
    tp_extend_trigger_long:  np.ndarray = field(default_factory=_no_trigger)
    tp_extend_trigger_short: np.ndarray = field(default_factory=_no_trigger)
    session_end_arr:         np.ndarray = field(default_factory=_no_trigger)
    force_exit_arr:          np.ndarray = field(default_factory=_no_trigger)


# ── Input-Validierung (Python, läuft einmal vor dem JIT-Aufruf) ──────────────

def _validate_sim_inputs(
    sim: SimInput,
    *,
    entry_fee_rate: float,
    exit_fee_rate: float,
    slippage: float,
    spread_rate: float,
    impact_factor: float,
    max_leverage: float,
    max_concurrent: int,
    max_trade_candles: int,
) -> None:
    """
    Schnelle Vorab-Validierung aller JIT-Inputs.

    Aufwand: ~15 skalare O(1)-Checks + ein vektorisierter np.isfinite-Scan
    über das Close-Array → <0.1 ms bei 3M Kerzen.

    Raises ValidationError mit klarer Entwickler-Meldung.
    """
    c = sim.ohlcv.c
    n = len(c)

    arrays = {
        "o":               sim.ohlcv.o,
        "h":               sim.ohlcv.h,
        "l":               sim.ohlcv.l,
        "v":               sim.ohlcv.v,
        "buy_vol":         sim.ohlcv.buy_vol,
        "sell_vol":        sim.ohlcv.sell_vol,
        "long_entries":    sim.signals.long_entries,
        "short_entries":   sim.signals.short_entries,
        "entry_long":      sim.signals.entry_long,
        "entry_short":     sim.signals.entry_short,
        "sl_long":         sim.signals.sl_long,
        "sl_short":        sim.signals.sl_short,
        "tp_long":         sim.signals.tp_long,
        "tp_short":        sim.signals.tp_short,
        "limit_wait_bars": sim.signals.limit_wait_bars,
    }
    balance = sim.balance
    risk_pc = sim.risk_pc

    # ── Leer ──────────────────────────────────────────────────────────────────
    if n == 0:
        raise ValidationError(
            "[JIT] Eingabe-Arrays sind leer — kein Backtest möglich.\n"
            "  Ursache: Zeitraum in config.yaml enthält keine Daten für dieses Asset."
        )

    # ── Array-Längen konsistent ───────────────────────────────────────────────
    for name, arr in arrays.items():
        if len(arr) != n:
            raise ValidationError(
                f"[JIT] Array '{name}' hat falsche Länge: {len(arr)} statt {n}.\n"
                f"  Ursache: Inkonsistente Signal-/Preis-Arrays aus run_strategy()."
            )

    # ── Skalare Parameter ─────────────────────────────────────────────────────
    if balance <= 0:
        raise ValidationError(
            f"[JIT] balance muss > 0 sein (aktuell: {balance}).\n"
            f"  Ursache: config.yaml → backtest.balance prüfen."
        )
    if not (0 < risk_pc <= 1):
        raise ValidationError(
            f"[JIT] risk_pc muss in (0, 1] sein (aktuell: {risk_pc}).\n"
            f"  Ursache: config.yaml → backtest.risk_percent prüfen."
        )
    if entry_fee_rate < 0 or exit_fee_rate < 0:
        raise ValidationError(
            f"[JIT] Fee-Rates müssen >= 0 sein "
            f"(entry={entry_fee_rate}, exit={exit_fee_rate})."
        )
    if slippage < 0 or spread_rate < 0 or impact_factor < 0:
        raise ValidationError(
            f"[JIT] Slippage-Parameter müssen >= 0 sein "
            f"(slippage={slippage}, spread_rate={spread_rate}, impact_factor={impact_factor})."
        )
    if max_leverage <= 0:
        raise ValidationError(
            f"[JIT] max_leverage muss > 0 sein (aktuell: {max_leverage})."
        )
    if max_concurrent < 1:
        raise ValidationError(
            f"[JIT] max_concurrent muss >= 1 sein (aktuell: {max_concurrent})."
        )
    if max_trade_candles < 1:
        raise ValidationError(
            f"[JIT] max_trade_candles muss >= 1 sein (aktuell: {max_trade_candles})."
        )

    # ── NaN / Inf im Close-Array (stellvertretend für alle OHLC) ─────────────
    # np.any(~np.isfinite(c)) — ein SIMD-Pass, ~0.1 ms bei 3M Kerzen.
    if not np.isfinite(c).all():
        n_bad = int(np.sum(~np.isfinite(c)))
        raise ValidationError(
            f"[JIT] Close-Array enthält {n_bad} NaN/Inf-Wert(e).\n"
            f"  Ursache: Datenlücken oder fehlerhafte Parquet-Dateien. "
            f"Cache löschen und Daten neu einlesen."
        )


def run_simulation(
    sim: SimInput,
    *,
    params: SimParams,
    slippage: float = 0.0001,
    spread_rate: float = 0.0,
    impact_factor: float = 0.0,
    sqrt_mode: int = 0,
    entry_fee_rate: float = 0.0005,
    exit_fee_rate: float = 0.0005,
    limit_entry_fee_rate: float = 0.0002,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Python-Wrapper um jit_simulator.

    Nimmt SimInput/SimParams statt 14+ Positional-Args bzw. einem losen
    **risk_params-Dict — ein falsches Array an falscher Stelle oder ein
    Tippfehler im Parameternamen erzeugt jetzt einen Fehler beim Konstruieren
    des Containers, nicht erst beim JIT-Aufruf. Der JIT selbst bleibt
    komplett unverändert.
    """
    try:
        _validate_sim_inputs(
            sim,
            entry_fee_rate    = entry_fee_rate,
            exit_fee_rate     = exit_fee_rate,
            slippage          = slippage,
            spread_rate       = spread_rate,
            impact_factor     = impact_factor,
            max_leverage      = params.max_leverage,
            max_concurrent    = params.max_concurrent,
            max_trade_candles = params.max_trade_candles,
        )
    except ValidationError as e:
        _log.error("%s", e)
        raise

    s = sim.signals
    p = sim.ohlcv
    try:
        return jit_simulator(
            p.o, p.h, p.l, p.c, p.v,
            p.buy_vol, p.sell_vol,
            s.long_entries, s.short_entries,
            s.entry_long,   s.entry_short,
            s.sl_long,      s.sl_short,
            s.tp_long,      s.tp_short,
            s.limit_wait_bars,
            sim.balance, sim.risk_pc,
            max_concurrent          = params.max_concurrent,
            max_trade_candles       = params.max_trade_candles,
            max_leverage            = params.max_leverage,
            slippage                = slippage,
            spread_rate             = spread_rate,
            impact_factor           = impact_factor,
            sqrt_mode               = sqrt_mode,
            entry_fee_rate          = entry_fee_rate,
            exit_fee_rate           = exit_fee_rate,
            stagnation_exit_bars    = params.stagnation_exit_bars,
            delta_exit_bars         = params.delta_exit_bars,
            break_even_r_long       = params.break_even_r_long,
            break_even_r_short      = params.break_even_r_short,
            trailing_r_long         = params.trailing_r_long,
            trailing_r_short        = params.trailing_r_short,
            tp1_r_long              = params.tp1_r_long,
            tp1_r_short             = params.tp1_r_short,
            tp1_size                = params.tp1_size,
            risk_per_trade_cap      = params.risk_per_trade_cap,
            limit_entry_fee_rate    = limit_entry_fee_rate,
            velocity_stall          = params.velocity_stall,
            tp2_r_long              = params.tp2_r_long,
            tp2_r_short             = params.tp2_r_short,
            tp_extend_trigger_long  = params.tp_extend_trigger_long,
            tp_extend_trigger_short = params.tp_extend_trigger_short,
            absorption_ratio        = params.absorption_ratio,
            absorption_max_bars     = params.absorption_max_bars,
            session_end_arr         = params.session_end_arr,
            force_exit_arr          = params.force_exit_arr,
        )
    except Exception as e:
        _log.error(
            "[JIT] Simulator abgestürzt bei n=%d Kerzen: %s", len(p.c), e, exc_info=True
        )
        raise ValidationError(f"[JIT] Simulator-Fehler: {e}") from e


@njit(fastmath=True, cache=True)
def _slip(amount: float, vol: float,
          flat_rate: float, spread_rate: float,
          impact_factor: float, sqrt_mode: int) -> float:
    """
    Berechnet die Slippage-Fraction für einen Trade.

    flat_rate > 0, spread_rate == 0, impact_factor == 0  → flat model
    spread_rate > 0 oder impact_factor > 0               → Impact-Modell

    Linear:  slip = spread_rate + (amount / vol) * impact_factor
    Sqrt:    slip = spread_rate + sqrt(amount / vol) * impact_factor
    """
    if spread_rate == 0.0 and impact_factor == 0.0:
        return flat_rate
    safe_vol = vol if vol > 0.0 else 1.0
    ratio    = amount / safe_vol
    impact   = (ratio ** 0.5) * impact_factor if sqrt_mode == 1 else ratio * impact_factor
    return spread_rate + impact


@njit(fastmath=True, cache=True)
def _calc_exit_price(price: float, direction: float, slip: float) -> float:
    # Long (direction=1): price*(1-slip)  — paid above market when buying
    # Short (direction=-1): price*(1+slip) — received below market when selling
    return price * (1.0 - direction * slip)


@njit(fastmath=True, cache=True)
def _calc_pnl(direction: float, entry_p: float, exit_p: float, amount: float) -> float:
    return direction * (exit_p - entry_p) * amount


@njit(fastmath=True, cache=True)
def _calc_mae_mfe(direction: float, entry_p: float, worst: float, best: float,
                  initial_risk: float):
    if initial_risk > 0.0:
        mae = direction * (entry_p - worst) / initial_risk
        mfe = direction * (best - entry_p) / initial_risk
    else:
        mae = 0.0
        mfe = 0.0
    if mae < 0.0:
        mae = 0.0
    if mfe < 0.0:
        mfe = 0.0
    return mae, mfe


@njit(fastmath=True, cache=True)
def _write_trade_log(trade_log, idx: int,
                     entry_idx: float, exit_idx: int, direction: float,
                     entry_p: float, exit_p: float, reason: float,
                     net_pnl: float, mae_r: float, mfe_r: float,
                     sl_price: float, tp_price: float, cost: float) -> None:
    trade_log[idx, _TL_ENTRY_IDX] = entry_idx
    trade_log[idx, _TL_EXIT_IDX]  = exit_idx
    trade_log[idx, _TL_DIRECTION]  = direction
    trade_log[idx, _TL_ENTRY_P]    = entry_p
    trade_log[idx, _TL_EXIT_P]     = exit_p
    trade_log[idx, _TL_REASON]     = reason
    trade_log[idx, _TL_NET_PNL]    = net_pnl
    trade_log[idx, _TL_MAE_R]      = mae_r
    trade_log[idx, _TL_MFE_R]      = mfe_r
    trade_log[idx, _TL_SL_PRICE]   = sl_price
    trade_log[idx, _TL_TP_PRICE]   = tp_price
    trade_log[idx, _TL_COST]       = cost


@njit(fastmath=True, cache=True)
def jit_simulator(o, h, l, c, v,
                  buy_vol, sell_vol,
                  long_entries, short_entries,
                  entry_long, entry_short,
                  sl_long, sl_short,
                  tp_long, tp_short,
                  limit_wait_bars_arr,
                  balance, risk_pc,
                  max_concurrent=1,
                  max_trade_candles=390,
                  max_leverage=10.0,
                  slippage=0.0001,
                  spread_rate=0.0,
                  impact_factor=0.0,
                  sqrt_mode=0,
                  entry_fee_rate=0.0005,
                  exit_fee_rate=0.0005,
                  stagnation_exit_bars=0,
                  delta_exit_bars=0,
                  break_even_r_long=0.0,
                  break_even_r_short=0.0,
                  trailing_r_long=0.0,
                  trailing_r_short=0.0,
                  tp1_r_long=0.0,
                  tp1_r_short=0.0,
                  tp1_size=0.5,
                  risk_per_trade_cap=0.0,
                  limit_entry_fee_rate=0.0002,
                  velocity_stall=np.zeros(1, dtype=np.bool_),
                  tp2_r_long=0.0,
                  tp2_r_short=0.0,
                  tp_extend_trigger_long=np.zeros(1, dtype=np.bool_),
                  tp_extend_trigger_short=np.zeros(1, dtype=np.bool_),
                  absorption_ratio=0.0,
                  absorption_max_bars=0,
                  session_end_arr=np.zeros(1, dtype=np.bool_),
                  force_exit_arr=np.zeros(1, dtype=np.bool_)):
    """
    JIT-Simulator — Invarianten:

    Entry       : o[i] ± slip(final_amount, v[i])
    SL/TP       : Abstände aus Signalkerze auf o[i] umnormiert → RRR bleibt exakt.
    Fees        : entry_fee_rate auf Entry, exit_fee_rate auf Exit.
    Slippage    : flat (slippage > 0) oder dynamisch (spread_rate / impact_factor).
                  Dynamisch: slip = spread_rate + (size/vol)^exp * impact_factor
                  Größere Trades in dünnen Kerzen → höhere Slippage.
    Break-Even  : break_even_r_long/short > 0 → SL auf Entry wenn N×R im Profit.
    Trailing    : trailing_r_long/short > 0 → SL wandert N×R hinter dem besten Preis.
    Partial-TP  : tp1_r_long/short > 0 → tp1_size-Anteil der Position bei N×R schließen.
    MAE/MFE     : In R-Einheiten. MAE = max. Gegenbewegung / initial_risk.
    Timeout     : Force-Close nach max_trade_candles Kerzen (exit_reason=0).
    Concurrent  : max_concurrent offene Trades gleichzeitig.
    Bankruptcy  : curr_balance wird nach jedem Exit auf ≥0 geclampt.
    Cap         : risk_per_trade_cap > 0 → absoluter Geld-Cap auf das Dollar-Risiko
                  pro Trade (z.B. 500.0). Verhindert dass ein einzelner Trade
                  mehr als N USD riskiert, unabhängig vom % risk_pc.

    Limit Orders: limit_wait_bars > 0 aktiviert Limit-Execution.
                  Signal → Limit-Order in pending_orders (max_wait = limit_wait_bars).
                  Jede Kerze: l[i] ≤ limit_p (Long) / h[i] ≥ limit_p (Short) → Fill.
                  Kein Fill nach limit_wait_bars Kerzen → Order cancelled.
                  Fill-Preis = exakter Limit-Preis, keine Slippage, Maker-Fee.
                  limit_entry_fee_rate: Maker-Fee für Limit-Entries (default 0.02%).

    Scalping:
    velocity_stall[i]          : Pre-computed bool — Exit wenn True (exit_reason=7).
    tp2_r_long/short           : Erweitertes TP-Ziel in R. 0 = deaktiviert.
    tp_extend_trigger_long/short[i]: Pre-computed bool — TP → TP2 switchen wenn True.
    absorption_ratio           : Vol-Ratio Schwelle bei TP. 0 = deaktiviert.
    absorption_max_bars        : Max. Bars auf Absorption warten.

    exit_reason:
        1  = TP (voller TP oder TP2 nach Partial)
       -1  = SL (normaler Verlust, kein Trailing aktiv)
        0  = Timeout
        2  = Break-Even (SL auf Entry, dann getroffen)
        3  = Trailing Stop (SL ist nachgezogen worden, dann getroffen)
        4  = Partial TP1 (tp1_size-Anteil geschlossen, Restposition läuft weiter)
        5  = Stagnation Exit (price closed below entry for N consecutive bars)
        6  = Delta Adverse Exit (order flow against trade for N consecutive bars)
        7  = Velocity Stall Exit (momentum below ATR threshold for N consecutive bars)
        8  = TP2 Hit (extended take profit nach tp_extend_trigger)
        9  = Session End Exit (close_at_session_end — letzter Bar der Session)
       10  = Force Exit (exit_when-Bedingung ist True)

    active_trades Spalten (20):
        0  status            1=Long, -1=Short, 0=leer
        1  entry_p           Ausführungspreis
        2  sl_p              Aktueller SL (verändert sich bei BE/Trailing)
        3  tp_p              Aktueller TP (TP1 oder TP2 nach Extension)
        4  amount            Aktuelle Positionsgröße (nach TP1 reduziert)
        5  entry_idx         Kerzen-Index des Entries
        6  be_triggered      1.0 wenn Break-Even ausgelöst
        7  initial_risk      Unveränderlicher SL-Abstand (für MAE/MFE in R)
        8  worst             Min(Low) für Long / Max(High) für Short
        9  best              Max(High) für Long / Min(Low) für Short
       10  initial_sl        Initial SL-Preis (für trade_log)
       11  initial_tp        Initial TP-Preis (für trade_log)
       12  trailing_active   1.0 wenn Trailing-Stop bereits den SL bewegt hat
       13  tp1_triggered     1.0 wenn Partial-TP1 bereits ausgeführt
       14  entry_slip        Slippage-Fraction beim Entry (für cost_notional)
       15  stagnation_ctr    Consecutive bars where close is adverse to entry level
       16  delta_adverse_ctr Consecutive bars with adverse order flow delta
       17  tp2_p             Erweitertes TP-Ziel (entry ± initial_risk × tp2_r)
       18  tp_extended       1.0 wenn TP bereits auf TP2 erweitert wurde
       19  absorption_ctr    Bars gewartet bei TP-Level auf Absorption

    trade_log Spalten (12):
        0  entry_idx
        1  exit_idx
        2  direction      1=Long, -1=Short
        3  entry_price
        4  exit_price
        5  exit_reason
        6  net_pnl        Nach Entry- und Exit-Fee
        7  mae_r          Max. Adverse Excursion in R
        8  mfe_r          Max. Favorable Excursion in R
        9  sl_price       Initial SL-Preis (zum Zeitpunkt des Entries)
       10  tp_price       Initial TP-Preis (zum Zeitpunkt des Entries)
       11  cost_notional  Fees + Slippage-Kosten (für Cost-Stress-Tests)
    """
    n            = len(c)
    pnl_curve    = np.zeros(n)
    curr_balance = balance

    active_trades  = np.zeros((max_concurrent, 20))
    trade_log      = np.zeros((n * 2, 12))
    trade_count    = 0
    # pending_orders Spalten (7): direction | limit_price | sl_dist | tp_dist |
    #                              bars_waited | max_wait | signal_idx
    pending_orders = np.zeros((max_concurrent, 7))

    for i in range(n):

        # ── A. EXIT ───────────────────────────────────────────────────────────
        for t in range(max_concurrent):
            status = active_trades[t, 0]
            if status == 0:
                continue

            entry_p          = active_trades[t, 1]
            sl_p             = active_trades[t, 2]
            tp_p             = active_trades[t, 3]
            amount           = active_trades[t, 4]
            entry_idx        = active_trades[t, 5]
            be_triggered     = active_trades[t, 6]
            initial_risk     = active_trades[t, 7]
            trailing_active  = active_trades[t, 12]
            tp1_triggered    = active_trades[t, 13]
            e_slip           = active_trades[t, 14]

            # ── MAE/MFE laufend updaten ────────────────────────────────────
            if status == 1:
                if l[i] < active_trades[t, 8]:
                    active_trades[t, 8] = l[i]
                if h[i] > active_trades[t, 9]:
                    active_trades[t, 9] = h[i]
            else:
                if h[i] > active_trades[t, 8]:
                    active_trades[t, 8] = h[i]
                if l[i] < active_trades[t, 9]:
                    active_trades[t, 9] = l[i]

            worst = active_trades[t, 8]
            best  = active_trades[t, 9]

            # ── Break-Even ────────────────────────────────────────────────
            if be_triggered == 0.0 and initial_risk > 0.0:
                if status == 1 and break_even_r_long > 0.0:
                    if h[i] >= entry_p + initial_risk * break_even_r_long:
                        active_trades[t, 2] = entry_p
                        active_trades[t, 6] = 1.0
                        sl_p         = entry_p
                        be_triggered = 1.0
                elif status == -1 and break_even_r_short > 0.0:
                    if l[i] <= entry_p - initial_risk * break_even_r_short:
                        active_trades[t, 2] = entry_p
                        active_trades[t, 6] = 1.0
                        sl_p         = entry_p
                        be_triggered = 1.0

            # ── Trailing Stop ─────────────────────────────────────────────
            if initial_risk > 0.0:
                if status == 1 and trailing_r_long > 0.0:
                    new_trail = best - initial_risk * trailing_r_long
                    if new_trail > sl_p:
                        active_trades[t, 2]  = new_trail
                        active_trades[t, 6]  = 1.0
                        active_trades[t, 12] = 1.0
                        sl_p            = new_trail
                        trailing_active = 1.0
                elif status == -1 and trailing_r_short > 0.0:
                    new_trail = best + initial_risk * trailing_r_short
                    if new_trail < sl_p:
                        active_trades[t, 2]  = new_trail
                        active_trades[t, 6]  = 1.0
                        active_trades[t, 12] = 1.0
                        sl_p            = new_trail
                        trailing_active = 1.0

            # ── TP Extension (TP → TP2) ──────────────────────────────────
            tp_extended = active_trades[t, 18]
            if tp_extended == 0.0 and active_trades[t, 17] > 0.0:
                extend = (status == 1.0 and tp_extend_trigger_long[i]) or \
                         (status == -1.0 and tp_extend_trigger_short[i])
                if extend:
                    active_trades[t, 3]  = active_trades[t, 17]
                    active_trades[t, 18] = 1.0
                    tp_p                 = active_trades[t, 17]
                    tp_extended          = 1.0

            # ── Velocity Stall Exit ───────────────────────────────────────
            if velocity_stall[i]:
                x_slip    = _slip(amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                exit_p    = _calc_exit_price(c[i], status, x_slip)
                trade_pnl = _calc_pnl(status, entry_p, exit_p, amount)
                net_pnl   = trade_pnl - exit_p * amount * exit_fee_rate
                curr_balance += trade_pnl
                curr_balance -= exit_p * amount * exit_fee_rate
                if curr_balance < 0.0:
                    curr_balance = 0.0
                mae_r, mfe_r = _calc_mae_mfe(status, entry_p, worst, best, initial_risk)
                cost = (entry_p * amount * (entry_fee_rate + e_slip)
                        + exit_p  * amount * (exit_fee_rate  + x_slip))
                _write_trade_log(trade_log, trade_count,
                                 entry_idx, i, status, entry_p, exit_p, 7.0,
                                 net_pnl, mae_r, mfe_r,
                                 active_trades[t, 10], active_trades[t, 11], cost)
                trade_count += 1
                active_trades[t, :] = 0
                continue

            # ── Session-End Exit ──────────────────────────────────────────────
            if session_end_arr[i]:
                x_slip    = _slip(amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                exit_p    = _calc_exit_price(c[i], status, x_slip)
                trade_pnl = _calc_pnl(status, entry_p, exit_p, amount)
                net_pnl   = trade_pnl - exit_p * amount * exit_fee_rate
                curr_balance += trade_pnl
                curr_balance -= exit_p * amount * exit_fee_rate
                if curr_balance < 0.0:
                    curr_balance = 0.0
                mae_r, mfe_r = _calc_mae_mfe(status, entry_p, worst, best, initial_risk)
                cost = (entry_p * amount * (entry_fee_rate + e_slip)
                        + exit_p  * amount * (exit_fee_rate  + x_slip))
                _write_trade_log(trade_log, trade_count,
                                 entry_idx, i, status, entry_p, exit_p, 9.0,
                                 net_pnl, mae_r, mfe_r,
                                 active_trades[t, 10], active_trades[t, 11], cost)
                trade_count += 1
                active_trades[t, :] = 0
                continue

            # ── Force Exit (exit_when-Bedingung) ──────────────────────────────
            if force_exit_arr[i]:
                x_slip    = _slip(amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                exit_p    = _calc_exit_price(c[i], status, x_slip)
                trade_pnl = _calc_pnl(status, entry_p, exit_p, amount)
                net_pnl   = trade_pnl - exit_p * amount * exit_fee_rate
                curr_balance += trade_pnl
                curr_balance -= exit_p * amount * exit_fee_rate
                if curr_balance < 0.0:
                    curr_balance = 0.0
                mae_r, mfe_r = _calc_mae_mfe(status, entry_p, worst, best, initial_risk)
                cost = (entry_p * amount * (entry_fee_rate + e_slip)
                        + exit_p  * amount * (exit_fee_rate  + x_slip))
                _write_trade_log(trade_log, trade_count,
                                 entry_idx, i, status, entry_p, exit_p, 10.0,
                                 net_pnl, mae_r, mfe_r,
                                 active_trades[t, 10], active_trades[t, 11], cost)
                trade_count += 1
                active_trades[t, :] = 0
                continue

            # ── Partial TP1 ───────────────────────────────────────────────
            tp1_r = tp1_r_long if status == 1.0 else tp1_r_short
            if tp1_triggered == 0.0 and initial_risk > 0.0 and tp1_r > 0.0:
                tp1_price = entry_p + status * initial_risk * tp1_r
                wick      = h[i] if status == 1.0 else l[i]
                if status * wick >= status * tp1_price:
                    close_amount = amount * tp1_size
                    x_slip       = _slip(close_amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                    exit_p1      = _calc_exit_price(tp1_price, status, x_slip)
                    trade_pnl1   = _calc_pnl(status, entry_p, exit_p1, close_amount)
                    net_pnl1     = trade_pnl1 - exit_p1 * close_amount * exit_fee_rate
                    curr_balance += trade_pnl1
                    curr_balance -= exit_p1 * close_amount * exit_fee_rate
                    if curr_balance < 0.0:
                        curr_balance = 0.0
                    mae_r1, mfe_r1 = _calc_mae_mfe(status, entry_p, worst, best, initial_risk)
                    cost1 = (entry_p * close_amount * (entry_fee_rate + e_slip)
                             + exit_p1 * close_amount * (exit_fee_rate + x_slip))
                    _write_trade_log(trade_log, trade_count,
                                     entry_idx, i, status, entry_p, exit_p1, 4.0,
                                     net_pnl1, mae_r1, mfe_r1,
                                     active_trades[t, 10], active_trades[t, 11], cost1)
                    trade_count += 1
                    active_trades[t, 4]  *= (1.0 - tp1_size)
                    active_trades[t, 2]   = entry_p
                    active_trades[t, 6]   = 1.0
                    active_trades[t, 13]  = 1.0
                    amount        = active_trades[t, 4]
                    sl_p          = entry_p
                    tp1_triggered = 1.0
                    continue

            # ── Timeout ───────────────────────────────────────────────────
            if i - int(entry_idx) >= max_trade_candles:
                x_slip    = _slip(amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                exit_p    = _calc_exit_price(c[i], status, x_slip)
                trade_pnl = _calc_pnl(status, entry_p, exit_p, amount)
                net_pnl   = trade_pnl - exit_p * amount * exit_fee_rate
                curr_balance += trade_pnl
                curr_balance -= exit_p * amount * exit_fee_rate
                if curr_balance < 0.0:
                    curr_balance = 0.0
                mae_r = (abs(worst - entry_p) / initial_risk) if initial_risk > 0.0 else 0.0
                mfe_r = (abs(best  - entry_p) / initial_risk) if initial_risk > 0.0 else 0.0
                cost  = (entry_p * amount * (entry_fee_rate + e_slip)
                         + exit_p * amount * (exit_fee_rate + x_slip))
                _write_trade_log(trade_log, trade_count,
                                 entry_idx, i, status, entry_p, exit_p, 0.0,
                                 net_pnl, mae_r, mfe_r,
                                 active_trades[t, 10], active_trades[t, 11], cost)
                trade_count += 1
                active_trades[t, :] = 0
                continue

            # ── SL / TP ───────────────────────────────────────────────────
            if status == 1.0:
                tp_hit = h[i] >= tp_p
                sl_hit = l[i] <= sl_p
            else:
                tp_hit = l[i] <= tp_p
                sl_hit = h[i] >= sl_p

            if tp_hit:
                # ── Absorption Wait ───────────────────────────────────────
                wait = False
                if absorption_max_bars > 0 and absorption_ratio > 0.0:
                    total_v = buy_vol[i] + sell_vol[i]
                    if total_v > 0.0:
                        threshold = absorption_ratio / (1.0 + absorption_ratio)
                        if status == 1.0:
                            strong = (buy_vol[i] / total_v) > threshold
                        else:
                            strong = (sell_vol[i] / total_v) > threshold
                        if strong and active_trades[t, 19] < float(absorption_max_bars):
                            active_trades[t, 19] += 1.0
                            wait = True

                if not wait:
                    x_slip    = _slip(amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                    exit_p    = _calc_exit_price(tp_p, status, x_slip)
                    trade_pnl = _calc_pnl(status, entry_p, exit_p, amount)
                    net_pnl   = trade_pnl - exit_p * amount * exit_fee_rate
                    curr_balance += trade_pnl
                    curr_balance -= exit_p * amount * exit_fee_rate
                    if curr_balance < 0.0:
                        curr_balance = 0.0
                    mae_r, mfe_r = _calc_mae_mfe(status, entry_p, worst, best, initial_risk)
                    cost = (entry_p * amount * (entry_fee_rate + e_slip)
                            + exit_p * amount * (exit_fee_rate + x_slip))
                    tp_reason = 8.0 if active_trades[t, 18] == 1.0 else 1.0
                    _write_trade_log(trade_log, trade_count,
                                     entry_idx, i, status, entry_p, exit_p, tp_reason,
                                     net_pnl, mae_r, mfe_r,
                                     active_trades[t, 10], active_trades[t, 11], cost)
                    trade_count += 1
                    active_trades[t, :] = 0
            elif sl_hit:
                x_slip    = _slip(amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                exit_p    = _calc_exit_price(sl_p, status, x_slip)
                trade_pnl = _calc_pnl(status, entry_p, exit_p, amount)
                net_pnl   = trade_pnl - exit_p * amount * exit_fee_rate
                curr_balance += trade_pnl
                curr_balance -= exit_p * amount * exit_fee_rate
                if curr_balance < 0.0:
                    curr_balance = 0.0
                mae_r, mfe_r = _calc_mae_mfe(status, entry_p, worst, best, initial_risk)
                reason = 3.0 if trailing_active else (2.0 if be_triggered else -1.0)
                cost   = (entry_p * amount * (entry_fee_rate + e_slip)
                          + exit_p * amount * (exit_fee_rate + x_slip))
                _write_trade_log(trade_log, trade_count,
                                 entry_idx, i, status, entry_p, exit_p, reason,
                                 net_pnl, mae_r, mfe_r,
                                 active_trades[t, 10], active_trades[t, 11], cost)
                trade_count += 1
                active_trades[t, :] = 0

        # ── Stagnation Exit ───────────────────────────────────────────────────
        if active_trades[t, 0] != 0 and stagnation_exit_bars > 0:
            if (status == 1 and c[i] < entry_p) or (status == -1 and c[i] > entry_p):
                active_trades[t, 15] += 1.0
            else:
                active_trades[t, 15]  = 0.0
            if active_trades[t, 15] >= float(stagnation_exit_bars):
                x_slip    = _slip(amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                exit_p    = _calc_exit_price(c[i], status, x_slip)
                trade_pnl = _calc_pnl(status, entry_p, exit_p, amount)
                mae_r, mfe_r = _calc_mae_mfe(status, entry_p, worst, best, initial_risk)
                net_pnl      = trade_pnl - exit_p * amount * exit_fee_rate
                curr_balance += trade_pnl
                curr_balance -= exit_p * amount * exit_fee_rate
                if curr_balance < 0.0:
                    curr_balance = 0.0
                cost = (entry_p * amount * (entry_fee_rate + e_slip)
                        + exit_p  * amount * (exit_fee_rate  + x_slip))
                _write_trade_log(trade_log, trade_count,
                                 entry_idx, i, status, entry_p, exit_p, 5.0,
                                 net_pnl, mae_r, mfe_r,
                                 active_trades[t, 10], active_trades[t, 11], cost)
                trade_count += 1
                active_trades[t, :] = 0

        # ── Delta Adverse Exit ────────────────────────────────────────────────
        if active_trades[t, 0] != 0 and delta_exit_bars > 0:
            bv = buy_vol[i]
            sv = sell_vol[i]
            if bv + sv > 0.0:
                if (status == 1 and sv > bv) or (status == -1 and bv > sv):
                    active_trades[t, 16] += 1.0
                else:
                    active_trades[t, 16]  = 0.0
                if active_trades[t, 16] >= float(delta_exit_bars):
                    x_slip    = _slip(amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                    exit_p    = _calc_exit_price(c[i], status, x_slip)
                    trade_pnl = _calc_pnl(status, entry_p, exit_p, amount)
                    mae_r, mfe_r = _calc_mae_mfe(status, entry_p, worst, best, initial_risk)
                    net_pnl      = trade_pnl - exit_p * amount * exit_fee_rate
                    curr_balance += trade_pnl
                    curr_balance -= exit_p * amount * exit_fee_rate
                    if curr_balance < 0.0:
                        curr_balance = 0.0
                    cost = (entry_p * amount * (entry_fee_rate + e_slip)
                            + exit_p  * amount * (exit_fee_rate  + x_slip))
                    _write_trade_log(trade_log, trade_count,
                                     entry_idx, i, status, entry_p, exit_p, 6.0,
                                     net_pnl, mae_r, mfe_r,
                                     active_trades[t, 10], active_trades[t, 11], cost)
                    trade_count += 1
                    active_trades[t, :] = 0

        # ── A3. LIMIT FILLS ───────────────────────────────────────────────────
        for p in range(max_concurrent):
            if pending_orders[p, 0] == 0.0:
                continue
            direction = pending_orders[p, 0]
            lim_p     = pending_orders[p, 1]
            sl_dist   = pending_orders[p, 2]
            tp_dist   = pending_orders[p, 3]

            filled = (direction == 1.0 and o[i] >= lim_p and l[i] <= lim_p) or \
                     (direction == -1.0 and o[i] <= lim_p and h[i] >= lim_p)

            if filled:
                for t in range(max_concurrent):
                    if active_trades[t, 0] == 0.0:
                        risk_per_unit = sl_dist
                        if lim_p > 0.0 and risk_per_unit > lim_p * 0.0001 and curr_balance > 0.0:
                            dollar_risk  = curr_balance * risk_pc
                            if risk_per_trade_cap > 0.0 and dollar_risk > risk_per_trade_cap:
                                dollar_risk = risk_per_trade_cap
                            final_amount = min(dollar_risk / risk_per_unit,
                                               (curr_balance * max_leverage) / lim_p)
                            if direction == 1.0:
                                actual_sl = lim_p - sl_dist
                                actual_tp = lim_p + tp_dist
                            else:
                                actual_sl = lim_p + sl_dist
                                actual_tp = lim_p - tp_dist
                            curr_balance -= lim_p * final_amount * limit_entry_fee_rate
                            active_trades[t, 0]  = direction
                            active_trades[t, 1]  = lim_p
                            active_trades[t, 2]  = actual_sl
                            active_trades[t, 3]  = actual_tp
                            active_trades[t, 4]  = final_amount
                            active_trades[t, 5]  = float(i)
                            active_trades[t, 6]  = 0.0
                            active_trades[t, 7]  = sl_dist
                            active_trades[t, 8]  = lim_p
                            active_trades[t, 9]  = lim_p
                            active_trades[t, 10] = actual_sl
                            active_trades[t, 11] = actual_tp
                            active_trades[t, 12] = 0.0
                            active_trades[t, 13] = 0.0
                            active_trades[t, 14] = 0.0   # kein Slippage bei Limit
                            active_trades[t, 15] = 0.0
                            active_trades[t, 16] = 0.0
                            _tp2r = tp2_r_long if direction == 1.0 else tp2_r_short
                            active_trades[t, 17] = (lim_p + direction * sl_dist * _tp2r) if _tp2r > 0.0 else 0.0
                            active_trades[t, 18] = 0.0
                            active_trades[t, 19] = 0.0
                        pending_orders[p, :] = 0.0
                        break
                else:
                    pending_orders[p, :] = 0.0   # kein freier Slot → cancel
            else:
                pending_orders[p, 4] += 1.0
                if pending_orders[p, 4] >= pending_orders[p, 5]:
                    pending_orders[p, :] = 0.0   # abgelaufen → cancel

        # ── B. ENTRY ──────────────────────────────────────────────────────────
        if long_entries[i] and curr_balance > 0:
            _lw = limit_wait_bars_arr[i]
            if _lw > 0:
                for p in range(max_concurrent):
                    if pending_orders[p, 0] == 0.0:
                        lim_p   = entry_long[i]
                        sl_dist = lim_p - sl_long[i]
                        tp_dist = tp_long[i] - lim_p
                        if sl_dist > lim_p * 0.0001:
                            pending_orders[p, 0] = 1.0
                            pending_orders[p, 1] = lim_p
                            pending_orders[p, 2] = sl_dist
                            pending_orders[p, 3] = tp_dist
                            pending_orders[p, 4] = 0.0
                            pending_orders[p, 5] = float(_lw)
                            pending_orders[p, 6] = float(i)
                        break
            else:
                for t in range(max_concurrent):
                    if active_trades[t, 0] == 0:
                        ref_p         = entry_long[i]
                        sl_dist       = ref_p - sl_long[i]
                        tp_dist       = tp_long[i] - ref_p
                        risk_per_unit = sl_dist
                        if ref_p > 0.0 and risk_per_unit > ref_p * 0.0001:
                            prelim_slip   = _slip(1.0, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                            prelim_e_p    = o[i] * (1.0 + prelim_slip)
                            dollar_risk   = curr_balance * risk_pc
                            if risk_per_trade_cap > 0.0 and dollar_risk > risk_per_trade_cap:
                                dollar_risk = risk_per_trade_cap
                            pos_size      = dollar_risk / risk_per_unit
                            prelim_amount = min(pos_size, (curr_balance * max_leverage) / prelim_e_p)
                            entry_slip    = _slip(prelim_amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                            e_p           = o[i] * (1.0 + entry_slip)
                            final_amount  = min(pos_size, (curr_balance * max_leverage) / e_p)
                            actual_sl     = e_p - sl_dist
                            actual_tp     = e_p + tp_dist
                            curr_balance -= e_p * final_amount * entry_fee_rate
                            active_trades[t, 0]  = 1.0
                            active_trades[t, 1]  = e_p
                            active_trades[t, 2]  = actual_sl
                            active_trades[t, 3]  = actual_tp
                            active_trades[t, 4]  = final_amount
                            active_trades[t, 5]  = float(i)
                            active_trades[t, 6]  = 0.0
                            active_trades[t, 7]  = sl_dist
                            active_trades[t, 8]  = e_p
                            active_trades[t, 9]  = e_p
                            active_trades[t, 10] = actual_sl
                            active_trades[t, 11] = actual_tp
                            active_trades[t, 12] = 0.0
                            active_trades[t, 13] = 0.0
                            active_trades[t, 14] = entry_slip
                            active_trades[t, 15] = 0.0
                            active_trades[t, 16] = 0.0
                            active_trades[t, 17] = (e_p + sl_dist * tp2_r_long) if tp2_r_long > 0.0 else 0.0
                            active_trades[t, 18] = 0.0
                            active_trades[t, 19] = 0.0
                        break

        if short_entries[i] and curr_balance > 0:
            _lw = limit_wait_bars_arr[i]
            if _lw > 0:
                for p in range(max_concurrent):
                    if pending_orders[p, 0] == 0.0:
                        lim_p   = entry_short[i]
                        sl_dist = sl_short[i] - lim_p
                        tp_dist = lim_p - tp_short[i]
                        if sl_dist > lim_p * 0.0001:
                            pending_orders[p, 0] = -1.0
                            pending_orders[p, 1] = lim_p
                            pending_orders[p, 2] = sl_dist
                            pending_orders[p, 3] = tp_dist
                            pending_orders[p, 4] = 0.0
                            pending_orders[p, 5] = float(_lw)
                            pending_orders[p, 6] = float(i)
                        break
            else:
                for t in range(max_concurrent):
                    if active_trades[t, 0] == 0:
                        ref_p         = entry_short[i]
                        sl_dist       = sl_short[i] - ref_p
                        tp_dist       = ref_p - tp_short[i]
                        risk_per_unit = sl_dist
                        if ref_p > 0.0 and risk_per_unit > ref_p * 0.0001:
                            prelim_slip   = _slip(1.0, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                            prelim_e_p    = o[i] * (1.0 - prelim_slip)
                            dollar_risk   = curr_balance * risk_pc
                            if risk_per_trade_cap > 0.0 and dollar_risk > risk_per_trade_cap:
                                dollar_risk = risk_per_trade_cap
                            pos_size      = dollar_risk / risk_per_unit
                            prelim_amount = min(pos_size, (curr_balance * max_leverage) / prelim_e_p)
                            entry_slip    = _slip(prelim_amount, v[i], slippage, spread_rate, impact_factor, sqrt_mode)
                            e_p           = o[i] * (1.0 - entry_slip)
                            final_amount  = min(pos_size, (curr_balance * max_leverage) / e_p)
                            actual_sl     = e_p + sl_dist
                            actual_tp     = e_p - tp_dist
                            curr_balance -= e_p * final_amount * entry_fee_rate
                            active_trades[t, 0]  = -1.0
                            active_trades[t, 1]  = e_p
                            active_trades[t, 2]  = actual_sl
                            active_trades[t, 3]  = actual_tp
                            active_trades[t, 4]  = final_amount
                            active_trades[t, 5]  = float(i)
                            active_trades[t, 6]  = 0.0
                            active_trades[t, 7]  = sl_dist
                            active_trades[t, 8]  = e_p
                            active_trades[t, 9]  = e_p
                            active_trades[t, 10] = actual_sl
                            active_trades[t, 11] = actual_tp
                            active_trades[t, 12] = 0.0
                            active_trades[t, 13] = 0.0
                            active_trades[t, 14] = entry_slip
                            active_trades[t, 15] = 0.0
                            active_trades[t, 16] = 0.0
                            active_trades[t, 17] = (e_p - sl_dist * tp2_r_short) if tp2_r_short > 0.0 else 0.0
                            active_trades[t, 18] = 0.0
                            active_trades[t, 19] = 0.0
                        break

        pnl_curve[i] = curr_balance

    return pnl_curve, trade_log[:trade_count]


@njit(parallel=True, fastmath=True, cache=True)
def jit_batch_simulate(
    o, h, l, c, v,
    buy_vol, sell_vol,
    long_entries, short_entries,
    entry_long, entry_short,
    sl_long, sl_short,
    tp_long, tp_short,
    balance, risk_pc,
    max_concurrent,
    max_trade_candles,
    max_leverage,
    slippage, spread_rate, impact_factor, sqrt_mode,
    entry_fee_rate, exit_fee_rate,
    stagnation_exit_bars,
    delta_exit_bars,
    limit_wait_bars,
    limit_entry_fee_rate,
    exec_params,    # float64[N, 4] — [break_even_r, trailing_r, tp1_r, tp1_size]
):
    """
    Parallele Batch-Simulation über N Execution-Param-Sets via prange.

    Signal-Arrays (long_entries, sl_long, tp_long, …) und Marktdaten werden
    einmal übergeben und von allen N Simulationen geteilt (read-only).
    Nur exec_params variiert pro Set.

    exec_params Spalten:
        0  break_even_r   (long + short)
        1  trailing_r     (long + short)
        2  tp1_r          (long + short)
        3  tp1_size

    Returns:
        float64[N, 4] — pro Set: [final_balance, sharpe_annual, max_dd_pct, n_trades]

    Sharpe-Annualisierung:
        sqrt(252 * 390) ≈ 313.7  für 1-min Kerzen (390 Kerzen/Tag, 252 Tage)
    """
    n_sets  = exec_params.shape[0]
    results = np.zeros((n_sets, 4))
    _sqrt_annualize = 313.68989907865786   # sqrt(252 * 390)

    # Management-Arrays deaktiviert — Batch-Sim optimiert nur Execution-Params
    n = len(c)
    _no_stall      = np.zeros(n, dtype=np.bool_)
    _no_trigger    = np.zeros(n, dtype=np.bool_)
    _no_limit_wait = np.zeros(n, dtype=np.int32)

    for k in prange(n_sets):
        be_r      = exec_params[k, 0]
        trail_r   = exec_params[k, 1]
        tp1_r_val = exec_params[k, 2]
        tp1_sz    = exec_params[k, 3]

        pnl_curve, trade_log = jit_simulator(
            o, h, l, c, v,
            buy_vol, sell_vol,
            long_entries, short_entries,
            entry_long, entry_short,
            sl_long, sl_short,
            tp_long, tp_short,
            _no_limit_wait,
            balance, risk_pc,
            max_concurrent,
            max_trade_candles,
            max_leverage,
            slippage, spread_rate, impact_factor, sqrt_mode,
            entry_fee_rate, exit_fee_rate,
            stagnation_exit_bars=stagnation_exit_bars,
            delta_exit_bars=delta_exit_bars,
            limit_entry_fee_rate=limit_entry_fee_rate,
            break_even_r_long=be_r,
            break_even_r_short=be_r,
            trailing_r_long=trail_r,
            trailing_r_short=trail_r,
            tp1_r_long=tp1_r_val,
            tp1_r_short=tp1_r_val,
            tp1_size=tp1_sz,
            velocity_stall=_no_stall,
            tp_extend_trigger_long=_no_trigger,
            tp_extend_trigger_short=_no_trigger,
            session_end_arr=_no_stall,
            force_exit_arr=_no_stall,
        )

        n_trades = trade_log.shape[0]
        results[k, 3] = float(n_trades)
        results[k, 0] = pnl_curve[-1] if len(pnl_curve) > 0 else balance

        if n_trades < 10 or len(pnl_curve) < 2:
            results[k, 1] = -999.0
            results[k, 2] = 100.0
            continue

        # Sharpe aus Candle-Equity-Kurve
        arr     = pnl_curve
        prev    = arr[:-1]
        diff    = arr[1:] - prev
        n_ret   = len(diff)
        returns = np.empty(n_ret)
        for i in range(n_ret):
            returns[i] = diff[i] / prev[i] if prev[i] != 0.0 else 0.0

        # Nur aktive (nicht-null) Returns für Sharpe
        active_sum  = 0.0
        active_sq   = 0.0
        active_cnt  = 0
        for i in range(n_ret):
            r = returns[i]
            if r != 0.0 and r == r:   # != 0 and not NaN
                active_sum += r
                active_sq  += r * r
                active_cnt += 1

        if active_cnt > 1:
            mu  = active_sum / active_cnt
            var = active_sq / active_cnt - mu * mu
            sig = var ** 0.5 if var > 0.0 else 0.0
            results[k, 1] = (mu / sig * _sqrt_annualize) if sig > 0.0 else 0.0
        else:
            results[k, 1] = 0.0

        # MaxDD aus Equity-Kurve
        peak   = arr[0]
        max_dd = 0.0
        for i in range(len(arr)):
            if arr[i] > peak:
                peak = arr[i]
            dd = (peak - arr[i]) / peak if peak > 0.0 else 0.0
            if dd > max_dd:
                max_dd = dd
        results[k, 2] = max_dd * 100.0

    return results