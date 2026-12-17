"""
Unit Tests für src/utils/sequence.py

Testet:
  sequential_signal()
    - Trigger in Vergangenheit + Confirmation jetzt → True
    - Confirmation ohne Trigger → False
    - Trigger NACH Confirmation (falsche Reihenfolge) → False
    - Trigger zu alt (outside window) → False
    - Trigger und Confirmation auf derselben Kerze → False (shift(1) schützt)
    - Null-Handling in Trigger und Confirmation

  Sequence().then().build()
    - 1-Step: liefert direkt die Condition
    - 2-Step: Reihenfolge OK → True
    - 2-Step: Reihenfolge falsch → False
    - 3-Step: alle drei in Reihenfolge → True
    - 3-Step: Schritt 2 fehlt → False
    - 3-Step: within-Fenster läuft zwischen Schritt 1 und 2 ab → False
    - Leere Sequence → ValueError
    - Kontext per & kombiniert: Kontext False → Signal False
"""

import pytest
import polars as pl
from datetime import datetime, timedelta

from tests.conftest import make_ohlc
from src.signals.sequence import sequential_signal, Sequence


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def make_bool_df(*rows: bool) -> pl.DataFrame:
    """
    Minimaler DataFrame mit einer bool-Spalte 'sig' und OHLC-Dummy-Spalten.
    Jede Row ist ein Zeitschritt (1-Min-Kerzen).
    """
    t0 = datetime(2024, 1, 1)
    n = len(rows)
    return pl.DataFrame({
        "t": [t0 + timedelta(minutes=i) for i in range(n)],
        "sig": list(rows),
        "o": [100.0] * n,
        "h": [105.0] * n,
        "l": [95.0]  * n,
        "c": [100.0] * n,
    })


def make_two_bool_df(a_rows: list[bool], b_rows: list[bool]) -> pl.DataFrame:
    """DataFrame mit zwei bool-Spalten 'a' und 'b'."""
    assert len(a_rows) == len(b_rows)
    t0 = datetime(2024, 1, 1)
    n = len(a_rows)
    return pl.DataFrame({
        "t": [t0 + timedelta(minutes=i) for i in range(n)],
        "a": a_rows,
        "b": b_rows,
    })


def eval_seq(df: pl.DataFrame, expr) -> list[bool]:
    e = expr._expr if hasattr(expr, "_expr") else expr
    return df.with_columns(e.alias("_r"))["_r"].to_list()


# ─────────────────────────────────────────────────────────────
# sequential_signal()
# ─────────────────────────────────────────────────────────────

class TestSequentialSignal:

    def test_trigger_before_confirmation(self):
        """Trigger bei i=0, Confirmation bei i=1 → True."""
        df = make_two_bool_df(
            [True,  False, False],   # a = trigger
            [False, True,  False],   # b = confirmation
        )
        result = eval_seq(df, sequential_signal(pl.col("a"), pl.col("b"), window=5))
        assert result[1] is True

    def test_confirmation_only_no_trigger(self):
        """Confirmation ohne vorherigen Trigger → False."""
        df = make_two_bool_df(
            [False, False, False],
            [False, True,  False],
        )
        result = eval_seq(df, sequential_signal(pl.col("a"), pl.col("b"), window=5))
        assert result[1] is False

    def test_wrong_order_trigger_after_confirmation(self):
        """Confirmation kommt VOR Trigger → kein Signal."""
        df = make_two_bool_df(
            [False, False, True],   # trigger bei i=2
            [False, True,  False],  # confirmation bei i=1 (zu früh)
        )
        result = eval_seq(df, sequential_signal(pl.col("a"), pl.col("b"), window=5))
        assert result[1] is False

    def test_same_candle_trigger_and_confirmation(self):
        """Trigger und Confirmation auf derselben Kerze → False (shift(1) Schutz)."""
        df = make_two_bool_df(
            [False, True,  False],
            [False, True,  False],
        )
        result = eval_seq(df, sequential_signal(pl.col("a"), pl.col("b"), window=5))
        assert result[1] is False

    def test_trigger_outside_window(self):
        """Trigger vor mehr als `window` Kerzen → False."""
        # Trigger bei i=0, Confirmation bei i=6, window=5
        a = [True]  + [False] * 6   # trigger nur bei i=0
        b = [False] * 6 + [True]    # confirmation bei i=6
        df = make_two_bool_df(a, b)
        result = eval_seq(df, sequential_signal(pl.col("a"), pl.col("b"), window=5))
        assert result[6] is False

    def test_trigger_within_window_boundary(self):
        """Trigger exakt am letzten erlaubten Fenster → True."""
        # Trigger bei i=0, Confirmation bei i=5, window=5
        # shift(1) macht den Trigger bei i=1 sichtbar → rolling_sum(5) deckt i=1..5
        a = [True]  + [False] * 5
        b = [False] * 5 + [True]
        df = make_two_bool_df(a, b)
        result = eval_seq(df, sequential_signal(pl.col("a"), pl.col("b"), window=5))
        assert result[5] is True

    def test_trigger_null_treated_as_false(self):
        """Null im Trigger wird als False behandelt."""
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t": [t0, t0 + timedelta(minutes=1)],
            "a": [None, None],
            "b": [False, True],
        }).with_columns(pl.col("a").cast(pl.Boolean))
        result = eval_seq(df, sequential_signal(pl.col("a"), pl.col("b"), window=5))
        assert result[1] is False

    def test_confirmation_null_treated_as_false(self):
        """Null in Confirmation wird als False behandelt."""
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t": [t0, t0 + timedelta(minutes=1)],
            "a": [True, False],
            "b": [None, None],
        }).with_columns(pl.col("b").cast(pl.Boolean))
        result = eval_seq(df, sequential_signal(pl.col("a"), pl.col("b"), window=5))
        assert result[1] is False

    def test_multiple_triggers_in_window(self):
        """Mehrere Trigger im Fenster — Confirmation trotzdem nur einmal nötig."""
        a = [True, True, True, False, False]
        b = [False, False, False, False, True]
        df = make_two_bool_df(a, b)
        result = eval_seq(df, sequential_signal(pl.col("a"), pl.col("b"), window=5))
        assert result[4] is True


# ─────────────────────────────────────────────────────────────
# Sequence Builder
# ─────────────────────────────────────────────────────────────

class TestSequenceBuilder:

    def test_empty_sequence_raises(self):
        """Leere Sequence → ValueError."""
        with pytest.raises(ValueError, match="leer"):
            Sequence().build()

    def test_single_step_returns_condition_directly(self):
        """1 Schritt: build() liefert einfach die Condition, kein sequential_signal."""
        df = make_two_bool_df(
            [False, True, False],
            [False, False, False],
        )
        result = eval_seq(df, Sequence().then(pl.col("a")).build())
        assert result == [False, True, False]

    def test_single_step_null_becomes_false(self):
        """1 Schritt mit Nulls → fill_null(False) greift."""
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t": [t0, t0 + timedelta(minutes=1)],
            "a": [None, True],
        }).with_columns(pl.col("a").cast(pl.Boolean))
        result = eval_seq(df, Sequence().then(pl.col("a")).build())
        assert result[0] is False
        assert result[1] is True

    def test_two_step_correct_order(self):
        """2 Schritte in richtiger Reihenfolge → True."""
        a = [True,  False, False, False]
        b = [False, False, True,  False]
        df = make_two_bool_df(a, b)
        sig = Sequence().then(pl.col("a"), within=5).then(pl.col("b"), within=5).build()
        result = eval_seq(df, sig)
        assert result[2] is True

    def test_two_step_wrong_order(self):
        """2 Schritte in falscher Reihenfolge → False."""
        a = [False, False, True,  False]   # a kommt nach b
        b = [False, True,  False, False]
        df = make_two_bool_df(a, b)
        sig = Sequence().then(pl.col("a"), within=5).then(pl.col("b"), within=5).build()
        result = eval_seq(df, sig)
        assert result[1] is False   # b bei i=1, a noch nicht aufgetreten

    def test_two_step_window_expired(self):
        """Schritt 1 zu weit in der Vergangenheit (outside within) → False."""
        # within=2, Schritt 1 bei i=0, Schritt 2 bei i=4 → gap=4 > within=2
        a = [True]  + [False] * 4
        b = [False] * 4 + [True]
        df = make_two_bool_df(a, b)
        sig = Sequence().then(pl.col("a"), within=2).then(pl.col("b"), within=2).build()
        result = eval_seq(df, sig)
        assert result[4] is False

    def test_three_step_correct_order(self):
        """3 Schritte in richtiger Reihenfolge → True am letzten Schritt."""
        t0 = datetime(2024, 1, 1)
        n = 10
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(n)],
            "a": [True if i == 1 else False for i in range(n)],
            "b": [True if i == 3 else False for i in range(n)],
            "c": [True if i == 5 else False for i in range(n)],
        })
        sig = (
            Sequence()
            .then(pl.col("a"), within=5)
            .then(pl.col("b"), within=5)
            .then(pl.col("c"), within=5)
            .build()
        )
        result = eval_seq(df, sig)
        assert result[5] is True
        # Nur bei i=5 True, nicht vorher
        assert all(v is False for v in result[:5])

    def test_three_step_middle_missing(self):
        """3 Schritte: Schritt 2 fehlt → kein Signal."""
        t0 = datetime(2024, 1, 1)
        n = 10
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(n)],
            "a": [True if i == 1 else False for i in range(n)],
            "b": [False] * n,   # Schritt 2 tritt nie auf
            "c": [True if i == 5 else False for i in range(n)],
        })
        sig = (
            Sequence()
            .then(pl.col("a"), within=5)
            .then(pl.col("b"), within=5)
            .then(pl.col("c"), within=5)
            .build()
        )
        result = eval_seq(df, sig)
        assert result[5] is False

    def test_three_step_window_between_steps(self):
        """Schritt 2 liegt außerhalb des within-Fensters von Schritt 1 → False."""
        t0 = datetime(2024, 1, 1)
        n = 15
        # a bei i=1, b bei i=8 (gap=7 > within=3), c bei i=10
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(n)],
            "a": [True if i == 1 else False for i in range(n)],
            "b": [True if i == 8 else False for i in range(n)],
            "c": [True if i == 10 else False for i in range(n)],
        })
        sig = (
            Sequence()
            .then(pl.col("a"), within=3)
            .then(pl.col("b"), within=3)
            .then(pl.col("c"), within=3)
            .build()
        )
        result = eval_seq(df, sig)
        assert result[10] is False

    def test_context_combined_with_and(self):
        """Kontext per & kombiniert: Kontext False → gesamtes Signal False."""
        from src.signals.builder import Condition
        a = [True,  False, False, False]
        b = [False, False, True,  False]
        df = make_two_bool_df(a, b)
        df = df.with_columns(pl.lit(False).alias("ctx"))
        ctx = Condition(pl.col("ctx"))
        sig = ctx & Sequence().then(pl.col("a"), within=5).then(pl.col("b"), within=5).build()
        result = eval_seq(df, sig)
        assert all(v is False for v in result)

    def test_context_true_passes_through(self):
        """Kontext per & kombiniert: Kontext True → Signal bleibt erhalten."""
        from src.signals.builder import Condition
        a = [True,  False, False, False]
        b = [False, False, True,  False]
        df = make_two_bool_df(a, b)
        df = df.with_columns(pl.lit(True).alias("ctx"))
        ctx = Condition(pl.col("ctx"))
        sig = ctx & Sequence().then(pl.col("a"), within=5).then(pl.col("b"), within=5).build()
        result = eval_seq(df, sig)
        assert result[2] is True

    def test_signal_does_not_fire_before_both_steps(self):
        """Signal feuert nicht an der Trigger-Kerze selbst."""
        a = [True, False, False]
        b = [False, False, False]
        df = make_two_bool_df(a, b)
        sig = Sequence().then(pl.col("a"), within=5).then(pl.col("b"), within=5).build()
        result = eval_seq(df, sig)
        assert result[0] is False   # Trigger-Kerze selbst → kein Signal

    def test_within_default_used_when_not_specified(self):
        """within hat Default-Wert 20 — Trigger weit entfernt ist trotzdem gültig."""
        n = 22
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(n)],
            "a": [True if i == 0 else False for i in range(n)],
            "b": [True if i == 15 else False for i in range(n)],
        })
        # within=20 (default) — gap=15, sollte greifen
        sig = Sequence().then(pl.col("a")).then(pl.col("b")).build()
        result = eval_seq(df, sig)
        assert result[15] is True

    def test_multiple_signals_possible(self):
        """Mehrere gültige Trigger → mehrere Signals möglich."""
        n = 20
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t": [t0 + timedelta(minutes=i) for i in range(n)],
            # Trigger bei i=0 und i=10
            "a": [True if i in (0, 10) else False for i in range(n)],
            # Confirmation bei i=3 und i=13
            "b": [True if i in (3, 13) else False for i in range(n)],
        })
        sig = Sequence().then(pl.col("a"), within=5).then(pl.col("b"), within=5).build()
        result = eval_seq(df, sig)
        assert result[3]  is True
        assert result[13] is True


class TestSequenceGate:
    """Sequence.gate() — Session-Gating."""

    def test_gate_blocks_trigger_outside_session(self):
        """Trigger außerhalb Gate → Sequence feuert nicht."""
        n = 10
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t":       [t0 + timedelta(minutes=i) for i in range(n)],
            "a":       [True if i == 2 else False for i in range(n)],   # Trigger
            "b":       [True if i == 5 else False for i in range(n)],   # Confirmation
            "in_sess": [False] * n,  # Session komplett inaktiv
        })
        sig = (
            Sequence()
            .then(pl.col("a"), within=10)
            .then(pl.col("b"), within=10)
            .gate(pl.col("in_sess"))
            .build()
        )
        result = eval_seq(df, sig)
        # Trigger bei i=2 war außerhalb Session → Sequence darf nicht feuern
        assert result[5] is False

    def test_gate_allows_trigger_inside_session(self):
        """Trigger + Confirmation beide in Session → Sequence feuert."""
        n = 10
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t":       [t0 + timedelta(minutes=i) for i in range(n)],
            "a":       [True if i == 2 else False for i in range(n)],
            "b":       [True if i == 5 else False for i in range(n)],
            "in_sess": [True] * n,  # Session durchgehend aktiv
        })
        sig = (
            Sequence()
            .then(pl.col("a"), within=10)
            .then(pl.col("b"), within=10)
            .gate(pl.col("in_sess"))
            .build()
        )
        result = eval_seq(df, sig)
        assert result[5] is True

    def test_gate_blocks_cross_session_sequence(self):
        """Trigger in Session A, Confirmation in Session B → nicht gültig."""
        n = 15
        t0 = datetime(2024, 1, 1)
        # Session aktiv bei i=0..6, inaktiv bei i=7..14
        in_sess = [i < 7 for i in range(n)]
        df = pl.DataFrame({
            "t":       [t0 + timedelta(minutes=i) for i in range(n)],
            "a":       [True if i == 3 else False for i in range(n)],   # Trigger in Session
            "b":       [True if i == 10 else False for i in range(n)],  # Confirmation außerhalb
            "in_sess": in_sess,
        })
        sig = (
            Sequence()
            .then(pl.col("a"), within=15)
            .then(pl.col("b"), within=15)
            .gate(pl.col("in_sess"))
            .build()
        )
        result = eval_seq(df, sig)
        assert result[10] is False

    def test_gate_does_not_block_data_references(self):
        """gate() blockiert keine Daten-Referenzen außerhalb der Sequence."""
        n = 10
        t0 = datetime(2024, 1, 1)
        df = pl.DataFrame({
            "t":       [t0 + timedelta(minutes=i) for i in range(n)],
            "a":       [True if i == 2 else False for i in range(n)],
            "b":       [True if i == 5 else False for i in range(n)],
            "in_sess": [True] * n,
            "ref_lvl": [105.0] * n,  # Level-Referenz wie Session("lo").high
        })
        sig = (
            Sequence()
            .then(pl.col("a"), within=10)
            .then(pl.col("b"), within=10)
            .gate(pl.col("in_sess"))
            .build()
        )
        # ref_lvl wird außerhalb der Sequence verwendet — kein Fehler
        from src.signals.builder import Condition
        combined = sig & Condition(pl.col("ref_lvl") > 100.0)
        result = eval_seq(df, combined)
        assert result[5] is True
