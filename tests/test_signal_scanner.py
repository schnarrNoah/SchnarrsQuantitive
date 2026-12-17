"""SignalScanner v2 — Kandidaten-Pipeline, Kosten, Split, Bootstrap, BH."""
from __future__ import annotations

import numpy as np
import polars as pl

from src.research.signal_templates import CandidateSpec


def _df(n: int = 600, *, drift: float = 0.5, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    prices = 100.0 + drift * np.arange(n) + rng.normal(0, 0.05, n)
    return pl.DataFrame({
        "o": prices, "h": prices + 1.0, "l": prices - 1.0, "c": prices,
        "buy_vol":  np.full(n, 200.0),
        "sell_vol": np.full(n, 100.0),
    })


def _cand(expr="asset.cvd_imbalance(ratio=1.5)", label="CVD", group="orderflow"):
    return CandidateSpec(label=label, group=group, expr_text=expr,
                         template="cvd_imbalance", params={"ratio": 1.5})


def test_scan_passes_strong_edge_with_low_cost():
    from src.research.signal_scanner import SignalScanner
    scanner = SignalScanner(_df(), candidates=[_cand()],
                            roundtrip_cost=0.0001, seed=42)
    results = scanner.scan()
    assert len(results) == 1
    r = results[0]
    assert r.passed is True
    assert r.direction == "long"
    assert r.ev_net > 0
    assert r.split_stable is True
    assert r.fail_reason == ""


def test_scan_fails_when_costs_eat_the_edge():
    from src.research.signal_scanner import SignalScanner
    scanner = SignalScanner(_df(drift=0.0001), candidates=[_cand()],
                            roundtrip_cost=0.05, seed=42)
    r = scanner.scan()[0]
    assert r.passed is False
    assert "EV netto" in r.fail_reason


def test_scan_detects_short_edge():
    from src.research.signal_scanner import SignalScanner
    # drift=-0.5 würde bei n=600/Startpreis=100 die Nullachse kreuzen (Preis
    # wird negativ) und dadurch Forward-Return-Prozentsätze nahe der
    # Nulldurchgänge künstlich verzerren (Divergenz bei Division durch ~0).
    # -0.1 hält den Preis durchgehend positiv (Minimum ≈ 40) bei gleichem
    # Testzweck (klarer, konsistenter Short-Trend über beide Zeitsplits).
    scanner = SignalScanner(_df(drift=-0.1), candidates=[_cand()],
                            roundtrip_cost=0.0001, seed=42)
    r = scanner.scan()[0]
    assert r.direction == "short"
    assert r.passed is True


def test_scan_fails_split_unstable_signal():
    # 1. Hälfte steigt, 2. Hälfte fällt → Long-EV nur in Hälfte 1
    up   = 100.0 + 0.5 * np.arange(300)
    down = up[-1] - 0.5 * np.arange(300)
    prices = np.concatenate([up, down])
    df = pl.DataFrame({
        "o": prices, "h": prices + 1.0, "l": prices - 1.0, "c": prices,
        "buy_vol": np.full(600, 200.0), "sell_vol": np.full(600, 100.0),
    })
    from src.research.signal_scanner import SignalScanner
    r = SignalScanner(df, candidates=[_cand()],
                      roundtrip_cost=0.0001, seed=42).scan()[0]
    assert r.passed is False
    assert r.split_stable is False


def test_eval_error_is_reported_not_raised():
    from src.research.signal_scanner import SignalScanner
    bad = CandidateSpec(label="Kaputt", group="x",
                        expr_text="asset.does_not_exist()", template="", params={})
    results = SignalScanner(_df(), candidates=[bad, _cand()], seed=42).scan()
    broken = next(r for r in results if r.label == "Kaputt")
    assert broken.passed is False
    assert broken.fail_reason.startswith("eval-error")
    assert any(r.label == "CVD" for r in results)   # Scan läuft weiter


def test_combine_two_crosses_groups_only():
    from src.research.signal_scanner import SignalScanner
    cands = [
        _cand(label="A1", group="g1"), _cand(label="A2", group="g1"),
        _cand(label="B1", group="g2", expr="asset.is_bullish()"),
    ]
    results = SignalScanner(_df(), candidates=cands, combine=2, seed=42).scan()
    labels = {r.label for r in results}
    assert labels == {"A1 + B1", "A2 + B1"}   # keine Paare innerhalb g1


def test_to_registry_writes_v2_cards(tmp_path):
    from src.research.signal_registry import SignalRegistry
    from src.research.signal_scanner import SignalScanner
    scanner = SignalScanner(_df(), candidates=[_cand()],
                            roundtrip_cost=0.0001, seed=42)
    scanner.scan()
    reg = SignalRegistry(tmp_path)
    n = scanner.to_registry(reg, instrument="BTCUSDT", timeframe="1m")
    assert n == 1
    card = reg.list_cards()[0]
    assert card.direction == "long"
    assert card.expr == "asset.cvd_imbalance(ratio=1.5)"
    assert card.template == "cvd_imbalance"
    assert card.ev_net > 0
    assert len(card.split_halves) == 2
    # Ohne Sidebar-Auswahl ("ALLE") bleibt die Herkunft leer, nicht None.
    assert card.hypothesis_id == ""
    assert card.run_id == ""


def test_to_registry_threads_hypothesis_id_and_run_id(tmp_path):
    """Ein Scan im Kontext einer ausgewählten Hypothese markiert die daraus
    entstehenden Registry-Karten mit deren card-id + einem Run-Zeitstempel —
    die Brücke, über die die Registry später nach Hypothese filtert."""
    from src.research.signal_registry import SignalRegistry
    from src.research.signal_scanner import SignalScanner
    scanner = SignalScanner(_df(), candidates=[_cand()],
                            roundtrip_cost=0.0001, seed=42)
    scanner.scan()
    reg = SignalRegistry(tmp_path)
    n = scanner.to_registry(reg, instrument="BTCUSDT", timeframe="1m",
                            hypothesis_id="card-a1b2c3d4",
                            run_id="2026-07-22T14:00:00+00:00")
    assert n == 1
    card = reg.list_cards()[0]
    assert card.hypothesis_id == "card-a1b2c3d4"
    assert card.run_id == "2026-07-22T14:00:00+00:00"


def test_migration_templates_expand_and_evaluate():
    from src.research.signal_templates import (
        evaluate_expression, expand_template, load_templates,
    )
    templates = load_templates()   # echtes signals/templates/
    names = {t.name for t in templates}
    assert {"cvd_imbalance", "bullish_candle",
            "bearish_candle", "upper_wick", "wide_body",
            "narrow_body"} <= names
    for t in templates:
        for spec in expand_template(t):
            evaluate_expression(spec.expr_text)   # darf nicht werfen
