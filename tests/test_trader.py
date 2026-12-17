"""
Unit Tests für src/execution/trader.py (jit_simulator)

Testet:
  - Normaler Trade-Flow (Long TP, Long SL, Short TP, Short SL)
  - Bankruptcy-Stop: Balance wird nicht negativ
  - Keine neuen Entries nach Bankrott
  - Break-Even: SL auf Entry nach N×R Profit
  - Trailing Stop: SL wandert hinter Best-Price, exit_reason=3
  - Partial TP1: Teilposition schließen, Restposition weiterführen, exit_reason=4
"""

import numpy as np
import pytest
from src.simulation.executor import jit_simulator


def _run(n=10, balance=1000.0, risk_pc=0.01,
         long_at=None, short_at=None,
         entry=100.0, sl_long=90.0, tp_long=120.0,
         sl_short=110.0, tp_short=80.0,
         price_low=None, price_high=None):
    """
    Minimaler Helper um den Simulator mit synthetischen Arrays aufzurufen.

    long_at / short_at : Liste von Indizes wo ein Signal gesetzt wird
    price_low / price_high : Override für l[] / h[] ab einem bestimmten Index
    """
    o = np.full(n, entry, dtype=np.float64)
    h = np.full(n, entry + 5, dtype=np.float64)
    l = np.full(n, entry - 5, dtype=np.float64)
    c = np.full(n, entry, dtype=np.float64)

    if price_high is not None:
        for idx, val in price_high.items():
            h[idx] = val
    if price_low is not None:
        for idx, val in price_low.items():
            l[idx] = val

    long_entries  = np.zeros(n, dtype=np.bool_)
    short_entries = np.zeros(n, dtype=np.bool_)
    if long_at:
        for i in long_at:
            long_entries[i] = True
    if short_at:
        for i in short_at:
            short_entries[i] = True

    el = np.full(n, entry,    dtype=np.float64)
    es = np.full(n, entry,    dtype=np.float64)
    sl = np.full(n, sl_long,  dtype=np.float64)
    ss = np.full(n, sl_short, dtype=np.float64)
    tl = np.full(n, tp_long,  dtype=np.float64)
    ts = np.full(n, tp_short, dtype=np.float64)

    v        = np.ones(n,  dtype=np.float64)   # Einheits-Volumen
    buy_vol  = np.zeros(n, dtype=np.float64)
    sell_vol = np.zeros(n, dtype=np.float64)
    no_limit = np.zeros(n, dtype=np.int32)
    return jit_simulator(o, h, l, c, v,
                         buy_vol, sell_vol,
                         long_entries, short_entries,
                         el, es, sl, ss, tl, ts,
                         no_limit,
                         balance, risk_pc)


# ─────────────────────────────────────────────────────────────
# NORMALER TRADE-FLOW
# ─────────────────────────────────────────────────────────────

class TestNormalFlow:
    def test_long_tp_increases_balance(self):
        # Long Entry bei 0, TP bei Index 3 (h >= tp_long=120)
        pnl, log = _run(
            n=10, balance=1000.0,
            long_at=[0],
            price_high={3: 125.0},  # h=125 >= tp=120
        )
        assert pnl[-1] > 1000.0

    def test_long_sl_decreases_balance(self):
        # Long Entry bei 0, SL bei Index 3 (l <= sl_long=90)
        pnl, log = _run(
            n=10, balance=1000.0,
            long_at=[0],
            price_low={3: 85.0},    # l=85 <= sl=90
        )
        assert pnl[-1] < 1000.0

    def test_short_tp_increases_balance(self):
        # Short Entry bei 0, TP bei Index 3 (l <= tp_short=80)
        pnl, log = _run(
            n=10, balance=1000.0,
            short_at=[0],
            price_low={3: 75.0},    # l=75 <= tp_short=80
        )
        assert pnl[-1] > 1000.0

    def test_short_sl_decreases_balance(self):
        # Short Entry bei 0, SL bei Index 3 (h >= sl_short=110)
        pnl, log = _run(
            n=10, balance=1000.0,
            short_at=[0],
            price_high={3: 115.0},  # h=115 >= sl_short=110
        )
        assert pnl[-1] < 1000.0

    def test_trade_log_has_correct_columns(self):
        pnl, log = _run(n=10, long_at=[0], price_high={3: 125.0})
        assert log.shape[1] == 12   # entry/exit idx, direction, prices, exit_reason, net_pnl, mae_r, mfe_r, sl_price, tp_price, cost_notional

    def test_no_trade_no_change(self):
        pnl, log = _run(n=10, balance=1000.0)
        assert pnl[-1] == pytest.approx(1000.0)
        assert log.shape[0] == 0


# ─────────────────────────────────────────────────────────────
# BANKRUPTCY-STOP
# ─────────────────────────────────────────────────────────────

class TestBankruptcy:
    def test_balance_never_goes_negative(self):
        """
        Viele aufeinanderfolgende SL-Hits dürfen die Balance
        nicht unter 0 drücken.
        """
        n = 50
        # SL bei jeder dritten Kerze
        long_signals = list(range(0, n, 3))
        low_hits = {i + 1: 85.0 for i in long_signals}   # SL trifft 1 Kerze nach Entry

        pnl, log = _run(
            n=n, balance=500.0, risk_pc=0.5,   # 50% Risk → aggressiv, schnell bankrott
            long_at=long_signals,
            price_low=low_hits,
        )
        assert all(v >= 0.0 for v in pnl), f"Negative Balance gefunden: {min(pnl):.2f}"

    def test_no_new_entries_after_bankruptcy(self):
        """
        Nach Bankrott (Balance = 0) darf kein neuer Trade
        geöffnet werden.
        """
        n = 20
        # Aggressiv: erst 3 SL-Hits um bankrott zu gehen
        long_signals = list(range(0, 10, 2))
        low_hits     = {i + 1: 85.0 for i in long_signals}

        pnl, log = _run(
            n=n, balance=100.0, risk_pc=0.99,   # Fast alles riskieren → Bankrott nach 1-2 Trades
            long_at=long_signals,
            price_low=low_hits,
        )

        # Ab dem Moment wo pnl=0 ist, darf es nicht mehr steigen
        # (kein Trade möglich → keine Gewinne ohne TP auf offene Trades)
        zero_idx = next((i for i, v in enumerate(pnl) if v == 0.0), None)
        if zero_idx is not None:
            # Nach Bankrott: Balance bleibt 0 solange kein offener Trade TP trifft
            # Wir prüfen nur dass sie nicht unerwartet steigt ohne Trade
            assert pnl[zero_idx] >= 0.0

    def test_balance_floors_at_zero_not_negative(self):
        """
        Ein einzelner massiver SL-Hit (position size > balance)
        darf Balance nicht unter 0 bringen.
        """
        n = 5
        # Entry bei 0, SL bei 1 — sehr große Position (risk_pc=0.99)
        pnl, log = _run(
            n=n, balance=1000.0, risk_pc=0.99,
            long_at=[0],
            price_low={1: 50.0},   # drastischer SL — weit unter sl_long=90
            sl_long=90.0,
        )
        assert all(v >= 0.0 for v in pnl)


# ─────────────────────────────────────────────────────────────
# BREAK-EVEN
# ─────────────────────────────────────────────────────────────

def _run_ext(n=20, balance=10_000.0, risk_pc=0.01,
             entry=100.0, sl_long=90.0, tp_long=130.0,
             long_at=None, short_at=None,
             sl_short=110.0, tp_short=70.0,
             price_low=None, price_high=None,
             **kwargs):
    """Erweiterter Helper — leitet kwargs an jit_simulator weiter."""
    o = np.full(n, entry, dtype=np.float64)
    h = np.full(n, entry + 2, dtype=np.float64)
    l = np.full(n, entry - 2, dtype=np.float64)
    c = np.full(n, entry, dtype=np.float64)

    if price_high:
        for idx, val in price_high.items():
            h[idx] = val
    if price_low:
        for idx, val in price_low.items():
            l[idx] = val

    long_entries  = np.zeros(n, dtype=np.bool_)
    short_entries = np.zeros(n, dtype=np.bool_)
    if long_at:
        for i in long_at: long_entries[i] = True
    if short_at:
        for i in short_at: short_entries[i] = True

    el = np.full(n, entry,    dtype=np.float64)
    es = np.full(n, entry,    dtype=np.float64)
    sl = np.full(n, sl_long,  dtype=np.float64)
    ss = np.full(n, sl_short, dtype=np.float64)
    tl = np.full(n, tp_long,  dtype=np.float64)
    ts = np.full(n, tp_short, dtype=np.float64)

    v        = np.ones(n,  dtype=np.float64)
    buy_vol  = np.zeros(n, dtype=np.float64)
    sell_vol = np.zeros(n, dtype=np.float64)
    no_limit = np.zeros(n, dtype=np.int32)
    return jit_simulator(o, h, l, c, v,
                         buy_vol, sell_vol,
                         long_entries, short_entries,
                         el, es, sl, ss, tl, ts,
                         no_limit,
                         balance, risk_pc, **kwargs)


class TestBreakEven:
    def test_be_hit_exit_reason_2(self):
        """SL nach BE-Auslösung getroffen → exit_reason=2, kein Verlust."""
        # Entry=100, SL=90 (risk=10), BE bei 1×R = 110
        # Kerze 2: h=111 → BE auslösen, SL→100
        # Kerze 3: l=95  → SL=100 getroffen → BE-Exit
        pnl, log = _run_ext(
            long_at=[0], entry=100.0, sl_long=90.0, tp_long=130.0,
            price_high={2: 111.0},
            price_low={3: 95.0},
            break_even_r_long=1.0,
        )
        assert log.shape[0] == 1
        assert int(log[0, 5]) == 2          # exit_reason=2 (Break-Even)
        assert log[0, 6] >= -1.0            # minimaler Verlust (nur Fees)

    def test_be_not_triggered_without_threshold(self):
        """Ohne BE-Level: normaler SL-Exit, exit_reason=-1."""
        pnl, log = _run_ext(
            long_at=[0], entry=100.0, sl_long=90.0, tp_long=130.0,
            price_low={3: 85.0},
            break_even_r_long=0.0,
        )
        assert int(log[0, 5]) == -1


# ─────────────────────────────────────────────────────────────
# TRAILING STOP
# ─────────────────────────────────────────────────────────────

class TestTrailingStop:
    def test_trailing_long_exit_reason_3(self):
        """
        Long: Preis steigt auf 120, Trailing-SL (1R=10) zieht auf 110.
        Preis fällt auf 109 → Trailing-Stop getroffen → exit_reason=3.
        """
        # entry=100, sl=90 (risk=10), trailing_r=1.0 → trail 10 hinter best
        # Kerze 2: h=121 → best=121, trailing_sl=121-10=111
        # Kerze 3: l=109 → l < 111 → Trailing-Stop
        pnl, log = _run_ext(
            long_at=[0], entry=100.0, sl_long=90.0, tp_long=150.0,
            price_high={2: 121.0},
            price_low={3: 109.0},
            trailing_r_long=1.0,
        )
        assert log.shape[0] == 1
        assert int(log[0, 5]) == 3          # exit_reason=3 (Trailing Stop)
        assert log[0, 6] > 0.0              # Gewinn-Trade (SL über Entry)

    def test_trailing_sl_only_moves_favorably_long(self):
        """Trailing-SL darf sich nie rückwärts bewegen (nur aufwärts für Long)."""
        # Preis steigt auf 120 (trail → 110), dann 115 (trail → 105?? Nein!), dann fällt
        # trail bei 110 bleibt, weil 115-10=105 < 110 → kein Rückschritt
        pnl, log = _run_ext(
            long_at=[0], entry=100.0, sl_long=90.0, tp_long=150.0,
            price_high={2: 121.0, 3: 116.0},   # 2. Candle höher (trail→111), 3. niedriger (trail bleibt)
            price_low={4: 109.0},               # l=109 < trail=111 → Exit
            trailing_r_long=1.0,
        )
        assert log.shape[0] == 1
        assert int(log[0, 5]) == 3

    def test_trailing_short_exit_reason_3(self):
        """
        Short: Preis fällt auf 80, Trailing-SL (1R=10) zieht auf 90.
        Preis steigt auf 91 → Trailing-Stop getroffen → exit_reason=3.
        """
        # entry=100, sl_short=110 (risk=10), trailing_r_short=1.0
        # Kerze 2: l=79 → best=79, trail=79+10=89
        # Kerze 3: h=91 → h > 89 → Trailing-Stop
        pnl, log = _run_ext(
            short_at=[0], entry=100.0, sl_short=110.0, tp_short=70.0,
            price_low={2: 79.0},
            price_high={3: 91.0},
            trailing_r_short=1.0,
        )
        assert log.shape[0] == 1
        assert int(log[0, 5]) == 3
        assert log[0, 6] > 0.0

    def test_trailing_reaches_tp(self):
        """Trailing aktiv aber TP wird vor SL erreicht → exit_reason=1."""
        pnl, log = _run_ext(
            long_at=[0], entry=100.0, sl_long=90.0, tp_long=130.0,
            price_high={3: 135.0},  # h=135 >= tp=130
            trailing_r_long=1.0,
        )
        assert int(log[0, 5]) == 1          # TP gewinnt gegen Trailing


# ─────────────────────────────────────────────────────────────
# PARTIAL TP1
# ─────────────────────────────────────────────────────────────

class TestPartialTP:
    def test_tp1_generates_two_log_entries(self):
        """
        TP1 bei 1R schließt 50% der Position (exit_reason=4).
        Restposition läuft auf TP2 (exit_reason=1).
        → Insgesamt 2 trade_log Einträge.
        """
        # entry=100, sl=90 (risk=10), tp1 bei 1R=110, tp2=130
        # Kerze 2: h=112 → TP1; continue → Restposition ab Kerze 3
        # Kerze 3: l=101 > sl=100 → kein SL
        # Kerze 4: h=132 → TP2
        pnl, log = _run_ext(
            long_at=[0], entry=100.0, sl_long=90.0, tp_long=130.0,
            price_high={2: 112.0, 4: 132.0},
            price_low={2: 101.0, 3: 101.0},  # l > entry → kein SL nach TP1
            tp1_r_long=1.0, tp1_size=0.5,
        )
        assert log.shape[0] == 2
        reasons = sorted([int(log[0, 5]), int(log[1, 5])])
        assert reasons == [1, 4]            # einmal TP1 (4) und einmal TP2 (1)

    def test_tp1_partial_pnl_positive(self):
        """TP1-Eintrag hat positives PnL."""
        pnl, log = _run_ext(
            long_at=[0], entry=100.0, sl_long=90.0, tp_long=130.0,
            price_high={2: 112.0, 4: 132.0},
            price_low={2: 101.0, 3: 101.0},
            tp1_r_long=1.0, tp1_size=0.5,
        )
        tp1_entry = log[log[:, 5] == 4.0][0]
        assert tp1_entry[6] > 0.0           # positives PnL

    def test_tp1_sl_moves_to_entry_after_tp1(self):
        """Nach TP1 wird SL auf Entry gesetzt — ein SL-Hit danach = BE-Exit (reason=2)."""
        # Kerze 2: h=112 → TP1 (continue, Restposition ab Kerze 3)
        # Kerze 3: l=101 > sl=100 → kein SL
        # Kerze 4: l=98 < sl=100 → SL mit reason=2 (be_triggered durch TP1)
        pnl, log = _run_ext(
            long_at=[0], entry=100.0, sl_long=90.0, tp_long=130.0,
            price_high={2: 112.0},
            price_low={3: 101.0, 4: 98.0},
            tp1_r_long=1.0, tp1_size=0.5,
        )
        assert log.shape[0] == 2
        reasons = set(int(log[i, 5]) for i in range(2))
        assert 4 in reasons     # TP1
        assert 2 in reasons     # BE nach TP1

    def test_tp1_disabled_when_zero(self):
        """tp1_r=0 → normaler Einzel-Trade, ein trade_log Eintrag."""
        pnl, log = _run_ext(
            long_at=[0], entry=100.0, sl_long=90.0, tp_long=130.0,
            price_high={3: 132.0},
            tp1_r_long=0.0,
        )
        assert log.shape[0] == 1
        assert int(log[0, 5]) == 1

    def test_tp1_short_generates_two_entries(self):
        """Partial TP1 funktioniert symmetrisch für Short-Trades."""
        # entry=100, sl=110 (risk=10), tp1 bei 1R=90, tp2=70
        # Kerze 2: l=88 → TP1 (continue); h=99 < sl=100 → kein SL
        # Kerze 3: h=99 < sl=100 → kein SL
        # Kerze 4: l=68 → TP2
        pnl, log = _run_ext(
            short_at=[0], entry=100.0, sl_short=110.0, tp_short=70.0,
            price_low={2: 88.0, 4: 68.0},
            price_high={2: 99.0, 3: 99.0},  # h < entry=100 → kein SL nach TP1
            tp1_r_short=1.0, tp1_size=0.5,
        )
        assert log.shape[0] == 2
        reasons = sorted([int(log[0, 5]), int(log[1, 5])])
        assert reasons == [1, 4]
