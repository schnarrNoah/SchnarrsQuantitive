"""
Sequence — Sequentielle Signal-Modellierung für Strategy-Developer

Ermöglicht es, mehrstufige Abläufe im Strategie-Code auszudrücken bei
denen jeder Schritt nach dem vorherigen aufgetreten sein muss.

── Elemente ───────────────────────────────────────────────────────────────────

    .then(condition, within=N)          Schritt muss innerhalb N Bars eintreten
    .then(condition, within=N, at_least=K)  frühestens K, spätestens N Bars danach
    .or_(condition)                     Alternative für den letzten Schritt (OR)
    .within_total(N)                    Gesamtsequenz darf max N Bars dauern

── Beispiel — BTC/ETH Divergenz ──────────────────────────────────────────────

    short_setup = (
        Sequence()
        .then(breaker.breaks_above(breaker.swing_high) & failing.is_below(failing.swing_high),
              within=20)
        .then(eth.in_bear_fvg(mode="wick"), within=10)
        .within_total(25)
        .build()
    )

── Beispiel — mit Alternativen und Mindest-Abstand ───────────────────────────

    Sequence()
    .then(asset.swept_high(), within=30)
    .or_(asset.swept_low())              # swept_high ODER swept_low als Trigger
    .then(asset.in_bear_fvg(), within=10, at_least=2)  # frühestens 2 Bars danach
    .build()

Regeln:
    — Kontext (HTF-Richtung, Session) wird AUSSEN per & kombiniert, nicht in Sequence.
    — Ereignisse (Sweep, FVG, BOS, Kerzenformation) gehören in .then()-Schritte.
    — within=N: Maximum. at_least=K: Minimum. within_total=M: Gesamtlimit.
"""

from __future__ import annotations

import polars as pl
from src.signals.builder import Condition, FeatureDep


def sequential_signal(
    trigger: pl.Expr,
    confirmation: pl.Expr,
    window: int = 20,
    at_least: int = 1,
) -> pl.Expr:
    """
    True wenn trigger zwischen `at_least` und `window` VERGANGENEN Kerzen
    aufgetreten ist UND confirmation jetzt wahr ist.

    Look-Ahead-Freiheit (Beweis):
        Sei i der aktuelle Bar-Index.
        trigger.shift(at_least) an Stelle i liest trigger[i − at_least].
        rolling_sum(window − at_least + 1) summiert dann trigger[i − at_least]
        bis trigger[i − window] — ausschließlich vergangene Bars.
        Da at_least ≥ 1 gilt j < i für alle gelesenen Positionen j.
        confirmation wird an Stelle i ausgewertet (aktuelle Kerze).
        Kein zukünftiger Bar wird jemals gelesen.

    Args:
        trigger:      Ereignis das zuerst auftreten muss
        confirmation: Ereignis das danach auftreten muss
        window:       Maximale Kerzen zwischen trigger und confirmation
        at_least:     Minimale Kerzen zwischen trigger und confirmation (Default 1)

    Beispiel:
        sequential_signal(sweep, fvg, window=20, at_least=2)
        # → fvg muss 2–20 Bars nach sweep eintreten
    """
    triggered_before = (
        trigger.fill_null(False)
        .cast(pl.Int32)
        .shift(at_least)
        .fill_null(0)
        .rolling_sum(window_size=max(window - at_least + 1, 1), min_samples=1) > 0
    )
    return triggered_before & confirmation.fill_null(False)


class Sequence:
    """
    Fluent Builder für sequentielle Signalabläufe.

    Jeder .then()-Schritt muss nach dem vorherigen innerhalb des `within`-Fensters
    auftreten. Reihenfolge wird strikt erzwungen.

    Verwendung:
        signal = (
            Sequence()
            .then(ereignis_1, within=50)
            .then(ereignis_2, within=20)
            .or_(ereignis_2b)           # Alternative zu ereignis_2
            .within_total(60)           # Gesamtsequenz max 60 Bars
            .build()
        )
    """

    def __init__(self):
        # Jeder Schritt: (expr, within, at_least)
        self._steps        : list[tuple[pl.Expr, int, int]] = []
        self._total_window : int | None = None
        self._feature_deps : list[FeatureDep]    = []

    # ── Schritte ──────────────────────────────────────────────────────────────

    def then(
        self,
        condition: "pl.Expr | Condition",
        *,
        within: int = 20,
        at_least: int = 1,
    ) -> "Sequence":
        """
        Nächster Schritt der nach dem vorherigen eintreten muss.

        Args:
            condition : pl.Expr oder Condition
            within    : Spätestens N Bars nach dem vorherigen Schritt
            at_least  : Frühestens K Bars nach dem vorherigen Schritt (Default 1)
        """
        if isinstance(condition, Condition):
            self._feature_deps.extend(condition._feature_deps)
            expr = condition._expr
        else:
            expr = condition
        self._steps.append((expr, within, at_least))
        return self

    def or_(
        self,
        condition: "pl.Expr | Condition",
        *,
        within: int | None = None,
    ) -> "Sequence":
        """
        Alternative Bedingung für den letzten .then()-Schritt (OR-Verknüpfung).

        Der Schritt gilt als erfüllt wenn der letzte .then()-Ausdruck
        ODER dieser Ausdruck wahr ist.

        Args:
            condition : Alternative pl.Expr oder Condition
            within    : Eigenes Zeitfenster (Default: übernimmt das des letzten .then())

        Hinweis: `or` ist ein Python-Keyword — daher or_() mit Unterstrich.
        """
        if not self._steps:
            raise ValueError("or_() kann nur nach then() aufgerufen werden.")
        if isinstance(condition, Condition):
            self._feature_deps.extend(condition._feature_deps)
            expr = condition._expr
        else:
            expr = condition
        last_expr, last_within, last_at_least = self._steps[-1]
        w = within if within is not None else last_within
        self._steps[-1] = (last_expr | expr, w, last_at_least)
        return self

    def within_total(self, n: int) -> "Sequence":
        """
        Gesamtsequenz muss in N Bars abgeschlossen sein.

        Zusätzlich zu den einzelnen `within`-Fenstern stellt within_total sicher
        dass Schritt 1 nicht älter als N Bars ist wenn die Sequenz feuert.

        Beispiel:
            .then(sweep, within=30)
            .then(fvg,   within=20)
            .within_total(35)   # auch wenn beide within-Fenster passen:
                                # sweep darf max 35 Bars zurückliegen
        """
        self._total_window = n
        return self

    def gate(self, condition: "pl.Expr | Condition") -> "Sequence":
        """
        Wendet eine Condition auf alle bisherigen Schritte an (per &).
        Typischer Einsatz: Session-Gating — Schritte zählen nur innerhalb Session.

        Beispiel:
            Sequence()
            .then(asset.swept_high(),  within=30)
            .then(asset.in_bull_fvg(), within=20)
            .gate(Session("lo").is_active())
        """
        if isinstance(condition, Condition):
            gate_expr = condition._expr
            self._feature_deps.extend(condition._feature_deps)
        else:
            gate_expr = condition
        self._steps = [
            (expr & gate_expr, w, al)
            for expr, w, al in self._steps
        ]
        return self

    # ── Operatoren (auto-build) ───────────────────────────────────────────────

    def __and__(self, other: "pl.Expr | Condition | Sequence") -> "Condition":
        """
        Verkettet diese Sequence per & mit einer Condition/Expr.

        Ruft .build() automatisch auf — kein separates .build() nötig:

            strat.long(
                when=ny.is_active() & Sequence()
                    .then(asset.swept_low(), within=30)
                    .then(asset.absorbed_sellers(), within=10),
                ...
            )
        """
        built = self.build()
        return built & other

    def __rand__(self, other: "pl.Expr | Condition | Sequence") -> "Condition":
        """Spiegelung von __and__ (z.B. condition & sequence)."""
        built = self.build()
        if isinstance(other, Condition):
            return other & built
        return Condition(other & built._expr, _feature_deps=built._feature_deps)

    def __or__(self, other: "pl.Expr | Condition | Sequence") -> "Condition":
        """Verkettet diese Sequence per | mit einer anderen Bedingung."""
        built = self.build()
        return built | other

    def __ror__(self, other: "pl.Expr | Condition | Sequence") -> "Condition":
        """Spiegelung von __or__."""
        built = self.build()
        if isinstance(other, Condition):
            return other | built
        return Condition(other | built._expr, _feature_deps=built._feature_deps)

    # ── Build ─────────────────────────────────────────────────────────────────

    def build(self) -> Condition:
        """
        Kompiliert alle Schritte zu einer Condition.

        Interner Ablauf:
          Schritt 0: Basis-Trigger
          Schritt 1: sequential_signal(schritt_0, schritt_1, within, at_least)
          Schritt 2: sequential_signal(schritt_1_compound, schritt_2, within, at_least)
          ...
          Optional: & (schritt_0 innerhalb within_total Bars)
        """
        if not self._steps:
            raise ValueError("Sequence ist leer — mindestens ein .then() erforderlich.")

        if len(self._steps) == 1:
            result = self._steps[0][0].fill_null(False)
        else:
            current = self._steps[0][0]
            for expr, window, min_gap in self._steps[1:]:
                current = sequential_signal(current, expr, window, at_least=min_gap)
            result = current

        # within_total: Schritt 0 darf max N Bars zurückliegen
        if self._total_window is not None:
            first_recent = (
                self._steps[0][0].fill_null(False)
                .cast(pl.Int32)
                .shift(1)
                .fill_null(0)
                .rolling_sum(window_size=self._total_window, min_samples=1) > 0
            )
            result = result & first_recent

        return Condition(result, _feature_deps=self._feature_deps)
