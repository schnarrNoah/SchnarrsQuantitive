"""
SignalRegistry — persistence layer for validated signal cards (one YAML per card)
plus board.json, which holds the hypothesis cards for the Lifecycle tab
(src/view/tabs/lifecycle.py, see docs/strategy_lifecycle.md).

Not to be confused with src/view/registry.py (register_backend() — dashboard
version loader) — similar name, unrelated purpose.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.config.config import PROJECT_ROOT


SIGNALS_DIR = PROJECT_ROOT / "signals"
BOARD_FILE  = "board.json"

# card_id ist immer Slug + SHA1-Prefix (siehe SignalCard.card_id)
_CARD_ID_RE = re.compile(r"^[a-z0-9-]+$")


# ── SignalCard ──────────────────────────────────────────────────────────────

@dataclass
class SignalCard:
    label:       str
    instrument:  str
    timeframe:   str
    raw_expr:    str
    expr:        str
    p_corrected: float
    status:      str
    n_total:     int
    n_signals:   int
    signal_rate: float
    horizons:    list[dict] = field(default_factory=list)
    direction:       str   = "long"
    ev_net:          float = 0.0
    cost_assumption: float = 0.0
    split_halves:    list  = field(default_factory=list)
    template:        str   = ""
    params:          dict  = field(default_factory=dict)
    # Herkunft: welche Hypothese (Board-Karten-ID) und welcher Scan-Lauf
    # (Zeitstempel) diesen Eintrag erzeugt hat. "" = freier Scan ohne
    # ausgewählte Hypothese (Sidebar auf "ALLE").
    hypothesis_id:   str    = ""
    run_id:          str    = ""

    @property
    def card_id(self) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-",
                      f"{self.label}-{self.instrument}-{self.timeframe}".lower()).strip("-")
        h = hashlib.sha1(
            f"{self.label}|{self.instrument}|{self.timeframe}|{self.raw_expr}".encode()
        ).hexdigest()[:6]
        return f"{slug}-{h}"


    def to_dict(self) -> dict:
        return {
            "label":       self.label,
            "instrument":  self.instrument,
            "timeframe":   self.timeframe,
            "raw_expr":    self.raw_expr,
            "expr":        self.expr,
            "p_corrected": float(self.p_corrected),
            "status":      self.status,
            "n_total":     int(self.n_total),
            "n_signals":   int(self.n_signals),
            "signal_rate": float(self.signal_rate),
            "horizons":    list(self.horizons),
            "direction":       self.direction,
            "ev_net":          float(self.ev_net),
            "cost_assumption": float(self.cost_assumption),
            "split_halves":    list(self.split_halves),
            "template":        self.template,
            "params":          dict(self.params),
            "hypothesis_id":   self.hypothesis_id,
            "run_id":          self.run_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SignalCard":
        return cls(
            label       = d["label"],
            instrument  = d["instrument"],
            timeframe   = d["timeframe"],
            raw_expr    = d["raw_expr"],
            expr        = d.get("expr") or d.get("l4_hint", ""),
            p_corrected = float(d.get("p_corrected", 1.0)),
            status      = d.get("status", "PASS"),
            n_total     = int(d.get("n_total", 0)),
            n_signals   = int(d.get("n_signals", 0)),
            signal_rate = float(d.get("signal_rate", 0.0)),
            horizons    = list(d.get("horizons", [])),
            direction   = d.get("direction", "long"),
            ev_net      = float(d.get("ev_net", 0.0)),
            cost_assumption = float(d.get("cost_assumption", 0.0)),
            split_halves = list(d.get("split_halves") or []),
            template    = d.get("template", ""),
            params      = dict(d.get("params") or {}),
            hypothesis_id = d.get("hypothesis_id", ""),
            run_id        = d.get("run_id", ""),
        )


# ── SignalRegistry ──────────────────────────────────────────────────────────

class SignalRegistry:
    def __init__(self, directory: "Path | None" = None):
        self._dir = Path(directory) if directory else SIGNALS_DIR

    def _ensure(self) -> Path:
        self._dir.mkdir(parents=True, exist_ok=True)
        return self._dir

    def _path(self, card_id: str) -> Path:
        # Whitelist + resolve(): is_relative_to() allein prüft nur lexikalisch
        # und lässt "../x" durch.
        if not _CARD_ID_RE.fullmatch(card_id or ""):
            raise ValueError(f"Invalid card_id: {card_id!r}")
        base = self._ensure().resolve()
        path = (base / f"{card_id}.yaml").resolve()
        if path.parent != base:
            raise ValueError(f"Invalid card_id: {card_id!r}")
        return path

    def add(self, card: SignalCard) -> None:
        path = self._path(card.card_id)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(card.to_dict(), f, sort_keys=False)

    def list_cards(self, *, status: str | None = None) -> "list[SignalCard]":
        if not self._dir.exists():
            return []
        out: list[SignalCard] = []
        for f in sorted(self._dir.glob("*.yaml")):
            try:
                data = yaml.safe_load(f.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    card = SignalCard.from_dict(data)
                    if status is None or card.status == status:
                        out.append(card)
            except Exception:
                continue
        return out

    def get(self, card_id: str) -> "SignalCard | None":
        path = self._path(card_id)
        if not path.exists():
            return None
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return SignalCard.from_dict(data) if isinstance(data, dict) else None

    def delete(self, card_id: str) -> bool:
        path = self._path(card_id)
        if not path.exists():
            return False
        path.unlink()
        return True


# ── Board (Kanban state) ────────────────────────────────────────────────────

def _board_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    return SIGNALS_DIR / BOARD_FILE


def load_board(*, path: Path | None = None) -> dict:
    """Lädt board.json — Kanban-State der Research-Hypothesen.

    Schema seit dem vereinheitlichten Lifecycle-Modell (gates.LIFECYCLE_STAGES):
    nur noch {"cards": [{id, label, notes, scan_config, retired}, ...]} — die
    Lifecycle-Stufe selbst wird nicht mehr gespeichert (außer dem manuellen
    "retired"-Flag), sondern live berechnet (siehe
    gates.compute_lifecycle_stage). Migration alter Boards: ein vorhandenes
    "phases"-Array wird stillschweigend verworfen, jede Karte wird auf die
    aktuellen Felder normalisiert (überzählige Alt-Felder wie "phase"/
    "last_scan_passed" fallen weg, "retired" defaultet zu False) — der
    nächste save_board()-Aufruf schreibt die bereinigte Form zurück.
    """
    board_path = _board_path(path)
    if not board_path.exists():
        return {"cards": []}
    try:
        data = json.loads(board_path.read_text(encoding="utf-8"))
    except Exception:
        return {"cards": []}
    cards = [
        {
            "id":           card.get("id"),
            "label":        card.get("label", ""),
            "notes":        card.get("notes", ""),
            "scan_config":  card.get("scan_config") or {},
            "retired":      bool(card.get("retired", False)),
        }
        for card in data.get("cards", [])
    ]
    return {"cards": cards}


def save_board(board: dict, *, path: Path | None = None) -> None:
    board_path = _board_path(path)
    board_path.parent.mkdir(parents=True, exist_ok=True)
    board_path.write_text(
        json.dumps(board, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
