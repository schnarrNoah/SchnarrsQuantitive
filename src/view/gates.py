"""
gates.py — Lebenszyklus- und Promotion-Logik.

Zwei getrennte Modelle:
  1. LIFECYCLE_STAGES/compute_lifecycle_stage() — die Hypothese/Strategie-
     Kette von der Idee bis deployed/retired (siehe docs/strategy_lifecycle.md).
     Ersetzt die frühere, phasenbasierte RESEARCH/DEV-Gate-Zählung
     vollständig (siehe Git-Historie für die entfernten Vorgänger).
  2. compute_gate_status(mode="portfolio")/recommend_promotion() —
     Backtest-/Live-Metriken-Schwellwerte für die Wallet-Tabelle
     (candidate→validated→paper→deployed, siehe STRATEGY_STATUSES).

Zielwerte kommen aus config.yaml (Sektion `gates:`, optional) und werden
über DEFAULT_GATE_TARGETS gemerged; Ist-Werte aus der portfolio_validation
des letzten Runs (portfolio) bzw. den Backtest-/Live-Metriken der
Einzelstrategie (strategy/deployment_transition).
"""
from __future__ import annotations

DEFAULT_GATE_TARGETS = {
    "portfolio": {"min_sharpe": 1.0,
                  "max_drawdown_percent": 25.0,
                  "min_strategies": 2},
    # Strategie-Ebene: Checks für die Promotion-Empfehlung (M4),
    # kein Chip in der Gate-Leiste.
    "strategy":  {"min_sharpe": 1.0,
                  "max_drawdown_percent": 25.0,
                  "min_trades": 30},
    # paper<->deployed Auto-Flip anhand rollierender Live-Paper-Performance
    # (Kalendertage, siehe src/live/decay.py::rolling_window_stats). Promotion
    # nur wenn ALLE Kriterien erfüllt sind (konservativ Richtung Echtgeld),
    # Demotion sobald IRGENDEIN Kriterium reißt. "deployed" bleibt ein reines
    # Status-Label — keine echte Order-Ausführung.
    "deployment_transition": {"window_days": 14,
                              "min_trades": 5,
                              "min_pnl": 0.0,
                              "min_win_rate": 50.0,
                              "min_sharpe": 0.0,
                              "auto_apply": True},
}

# Lebenszyklus einer Strategie. retired ist eine manuelle Entscheidung;
# candidate → validated → paper (Backtest-Metriken) und paper <-> deployed
# (rollierende Live-Performance: PnL, Win-Rate, Sharpe) werden von
# recommend_promotion() automatisch vorgeschlagen bzw. (bei auto_apply)
# direkt angewendet. "deployed" = Kandidat für echtes Kapital, aber ohne
# Börsenanbindung bislang nur ein Status-Label.
STRATEGY_STATUSES = ("candidate", "validated", "paper", "deployed", "retired")

_AUTO_PROMOTION = {"candidate": "validated", "validated": "paper"}

# Lifecycle-Kette einer Hypothese/Strategie (Research-Kanban + Wallet
# vereinheitlicht, siehe compute_lifecycle_stage()). Nur "idea" (Karte
# angelegt) und "retired" (manuelles Terminal-Override) werden in
# board.json/meta.json gespeichert — alles dazwischen wird live aus
# scan_config/SignalRegistry/active_strategies/meta.json abgeleitet.
# STRATEGY_STATUSES bleibt die alleinige Quelle für den gecodeten Teil
# (candidate…retired) — kein Doppel-Enum.
LIFECYCLE_STAGES = ("idea", "scanning", "validated_signal", "coded") + STRATEGY_STATUSES


def compute_lifecycle_stage(
    *,
    card: dict,
    pass_cards: list,
    coded_hypothesis_ids: "set[str]",
    strategy_status_by_hypothesis: "dict[str, str]",
) -> str:
    """Leitet die Lifecycle-Stufe einer Hypothese-Karte ab (siehe
    LIFECYCLE_STAGES). Reine Funktion — der Aufrufer lädt Registry/Config/
    Run-Status einmal pro Render und übergibt die Ergebnisse, damit hier kein
    I/O pro Karte anfällt:

    card:                           Board-Karte (id, label, scan_config, retired).
    pass_cards:                     PASS-SignalCards dieser Hypothese (siehe
                                     research.py::_pass_cards_by_hypothesis()).
    coded_hypothesis_ids:           hypothesis_id-Werte aus config.yaml
                                     active_strategies (Karte hat einen
                                     Strategie-Dateientwurf, aber evtl. noch
                                     keinen Backtest-Run).
    strategy_status_by_hypothesis:  hypothesis_id -> STRATEGY_STATUSES-Wert
                                     aus dem letzten Run (StratView["status"],
                                     nur für hypothesis_id-tragende Views).

    Prüfreihenfolge (am weitesten fortgeschritten zuerst): retired (manuell)
    > Status aus einem echten Run > coded (Config-Eintrag ohne Run) >
    validated_signal (>=1 PASS-Scan) > scanning (Blöcke gewählt) > idea.
    """
    if card.get("retired"):
        return "retired"
    hyp_id = card.get("id")
    status = strategy_status_by_hypothesis.get(hyp_id)
    if status:
        return status
    if hyp_id in coded_hypothesis_ids:
        return "coded"
    if pass_cards:
        return "validated_signal"
    if (card.get("scan_config") or {}).get("templates"):
        return "scanning"
    return "idea"


def resolve_gate_targets(*, config: dict) -> dict:
    """Merged config["gates"] über DEFAULT_GATE_TARGETS (pro Mode flach)."""
    overrides = config.get("gates") or {}
    targets: dict = {}
    for mode, defaults in DEFAULT_GATE_TARGETS.items():
        mode_overrides = overrides.get(mode) or {}
        targets[mode] = {**defaults, **mode_overrides}
    return targets


def _gate(*, key: str, label: str, current, target, higher_is_better: bool,
          fmt: str = "{:.0f}") -> dict:
    if current is None:
        state = "unknown"
    elif higher_is_better:
        state = "pass" if current >= target else "fail"
    else:
        state = "pass" if current <= target else "fail"
    return {
        "key":     key,
        "label":   label,
        "current": current,
        "target":  target,
        "state":   state,
        "fmt":     fmt,
        "higher_is_better": higher_is_better,
    }


def compute_gate_status(
    *,
    mode: str,
    targets: dict,
    portfolio_validation: dict,
) -> list[dict]:
    """Pure Gate-Berechnung — alle Ist-Quellen werden injiziert.

    Nur noch mode="portfolio" liefert Gates; jeder andere Mode gibt []
    zurück. Die früheren research/dev-Zweige (Phasen-Zählung im
    Signal-Board bzw. active_strategies-Zählung) sind mit dem
    vereinheitlichten Lifecycle-Modell entfallen — siehe
    compute_lifecycle_stage()/LIFECYCLE_STAGES für den heutigen Ersatz.
    """
    if mode == "portfolio":
        t = targets["portfolio"]
        pv = portfolio_validation or {}

        def _flt(key):
            v = pv.get(key)
            return None if v is None else float(v)

        return [
            _gate(key="sharpe", label="PORTFOLIO SHARPE",
                  current=_flt("portfolio_sharpe"), target=t["min_sharpe"],
                  higher_is_better=True, fmt="{:.2f}"),
            _gate(key="max_drawdown", label="MAX DRAWDOWN %",
                  current=_flt("portfolio_max_dd"),
                  target=t["max_drawdown_percent"],
                  higher_is_better=False, fmt="{:.1f}"),
            _gate(key="strategies", label="STRATEGIEN",
                  current=pv.get("n_strategies"), target=t["min_strategies"],
                  higher_is_better=True),
        ]

    return []


# Decay-Status (src/live/decay.py) → Chip-State der Gate-Leiste.
_DECAY_TO_GATE_STATE = {"ok": "pass", "fail": "fail",
                        "warn": "warn", "unknown": "unknown"}


def compute_live_gates(*, decay_by_strategy: dict) -> list[dict]:
    """LIVE-Gates (M7): ein Chip pro Strategie — läuft der Live-Test noch
    innerhalb der CPCV-Bandbreite? current = rollierende Live-Trade-Sharpe,
    target = 5%-Perzentil der CPCV-OOS-Sharpes."""
    gates = []
    for name, decay in sorted((decay_by_strategy or {}).items()):
        gates.append({
            "key":     f"decay_{name}",
            "label":   name,
            "current": decay.get("live_sharpe"),
            "target":  decay.get("threshold"),
            "state":   _DECAY_TO_GATE_STATE.get(decay.get("status"), "unknown"),
            "fmt":     "{:.2f}",
            "higher_is_better": True,
        })
    return gates


def recommend_promotion(*, view: dict, targets: dict, rolling: "dict | None" = None) -> dict:
    """Promotion-/Demotion-Empfehlung für eine Strategie (pure Logik).

    Returns {"current": status, "recommended": nächster Status oder None,
    "reasons": verfehlte Checks}.

    candidate → validated → paper: Backtest-Metriken (sharpe/max_dd/n_trades
    aus `view`). paper → deployed / deployed → paper: rollierende Live-Paper-
    Performance der letzten X Tage (PnL, Win-Rate, Sharpe — `rolling`, siehe
    src/live/decay.py::rolling_window_stats, von collect_live_rolling()
    injiziert). Promotion nur wenn ALLE Kriterien passen, Demotion sobald
    IRGENDEIN Kriterium reißt. retired bleibt eine rein manuelle Entscheidung.
    """
    current = view.get("status") or "candidate"

    if current in _AUTO_PROMOTION:
        next_status = _AUTO_PROMOTION[current]
        t = targets["strategy"]
        sharpe   = float(view.get("sharpe") or 0.0)
        max_dd   = float(view.get("max_dd") or 0.0)
        n_trades = int(view.get("n_trades") or 0)

        reasons: list[str] = []
        if sharpe < t["min_sharpe"]:
            reasons.append(f"Sharpe {sharpe:.2f} < {t['min_sharpe']:.2f}")
        if max_dd > t["max_drawdown_percent"]:
            reasons.append(f"MaxDD {max_dd:.1f}% > {t['max_drawdown_percent']:.1f}%")
        if n_trades < t["min_trades"]:
            reasons.append(f"Trades {n_trades} < {t['min_trades']}")

        return {
            "current":     current,
            "recommended": next_status if not reasons else None,
            "reasons":     reasons,
        }

    if current in ("paper", "deployed"):
        dt = targets["deployment_transition"]
        r = rolling or {"n_trades": 0, "pnl": 0.0, "win_rate": 0.0, "sharpe": 0.0}
        n_trades = int(r.get("n_trades") or 0)
        pnl      = float(r.get("pnl") or 0.0)
        win_rate = float(r.get("win_rate") or 0.0)
        sharpe   = float(r.get("sharpe") or 0.0)
        window_days = dt["window_days"]

        if n_trades < dt["min_trades"]:
            reasons = [f"Live-Trades {n_trades} < {dt['min_trades']} ({window_days}d) — kein Auto-Signal"]
            return {"current": current, "recommended": None, "reasons": reasons}

        if current == "paper":
            reasons = []
            if pnl <= dt["min_pnl"]:
                reasons.append(f"Live-PnL {pnl:.0f} ≤ {dt['min_pnl']:.0f} ({window_days}d)")
            if win_rate < dt["min_win_rate"]:
                reasons.append(f"Live-Winrate {win_rate:.0f}% < {dt['min_win_rate']:.0f}% ({window_days}d)")
            if sharpe <= dt["min_sharpe"]:
                reasons.append(f"Live-Sharpe {sharpe:.2f} ≤ {dt['min_sharpe']:.2f} ({window_days}d)")
            return {"current": current,
                    "recommended": "deployed" if not reasons else None,
                    "reasons": reasons}

        # current == "deployed": Demotion sobald ein Kriterium im Fenster reißt.
        reasons = []
        if pnl <= dt["min_pnl"]:
            reasons.append(f"Live-PnL {pnl:.0f} ≤ {dt['min_pnl']:.0f} ({window_days}d)")
        if win_rate < dt["min_win_rate"]:
            reasons.append(f"Live-Winrate {win_rate:.0f}% < {dt['min_win_rate']:.0f}% ({window_days}d)")
        if sharpe <= dt["min_sharpe"]:
            reasons.append(f"Live-Sharpe {sharpe:.2f} ≤ {dt['min_sharpe']:.2f} ({window_days}d)")
        return {"current": current,
                "recommended": "paper" if reasons else None,
                "reasons": reasons}

    return {"current": current, "recommended": None, "reasons": []}


def collect_live_decay(*, strats: dict) -> dict:
    """Decay-Status je Portfolio-Strategie des letzten Runs — Live-Trades
    aus results/live/, CPCV aus dem StratView. I/O-Wrapper um die puren
    decay-Funktionen; Fehler degradieren zu unknown."""
    from src.live.decay import decay_status
    from src.live.results import load_live_trades

    decay_by_strategy: dict = {}
    for name, view in (strats or {}).items():
        if view.get("role") == "leg":
            continue
        try:
            decay_by_strategy[name] = decay_status(
                live_trades=load_live_trades(strategy_name=name),
                cpcv_result=view.get("cpcv"),
            )
        except Exception:
            decay_by_strategy[name] = {"status": "unknown", "live_sharpe": None,
                                       "threshold": None, "n_trades": 0,
                                       "window": 20}
    return decay_by_strategy


def collect_live_rolling(*, strats: dict, window_days: int) -> dict:
    """Rollierende Live-Paper-Performance je paper/deployed-Strategie (letzte
    `window_days` Tage) — I/O-Wrapper um rolling_window_stats(). Basis für
    recommend_promotion()s paper<->deployed Auto-Flip. Fehler degradieren
    defensiv zu leeren Stats (kein Auto-Flip auf kaputten Daten)."""
    from src.live.decay import rolling_window_stats
    from src.live.results import load_live_trades

    empty = {"n_trades": 0, "pnl": 0.0, "win_rate": 0.0, "sharpe": 0.0,
             "window_days": window_days}
    rolling_by_strategy: dict = {}
    for name, view in (strats or {}).items():
        if view.get("role") == "leg" or view.get("status") not in ("paper", "deployed"):
            continue
        try:
            rolling_by_strategy[name] = rolling_window_stats(
                live_trades=load_live_trades(strategy_name=name),
                window_days=window_days,
            )
        except Exception:
            rolling_by_strategy[name] = dict(empty)
    return rolling_by_strategy
