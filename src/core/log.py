"""
log.py — Zentrales Logging-Setup.

Drei rotierende Log-Dateien (logs/):
  pipeline.log  — INFO+  (normaler Betrieb, alle Module)
  errors.log    — WARNING+  (nur Probleme, immer)
  strategy.log  — DEBUG+  (nur strategy.*-Logger)

Rotation: 2 MB pro Datei, 5 Backups → max 30 MB gesamt.
Konsole:  WARNING+ mit kurzem Prefix → stderr (bypassed TLS-Proxy).

Verwendung:
    from src.core.log import get_logger
    log = get_logger("pipeline.runner")
    log.info("Asset %s geladen", ticker)
    log.warning("[STRATEGY LOADER] '%s' übersprungen: %s", name, e)
    log.error("[PIPELINE] Unerwarteter Fehler in '%s': %s", name, e, exc_info=True)
"""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

_LOG_DIR      = Path(__file__).resolve().parent.parent.parent / "logs"
_FMT          = "%(asctime)s  %(levelname)-8s  %(name)-28s  %(message)s"
_DATEFMT      = "%Y-%m-%d %H:%M:%S"
_MAX_BYTES    = 2 * 1024 * 1024  # 2 MB
_BACKUP_COUNT = 5


class _StrategyFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.startswith("strategy.")


def setup_logging(*, debug: bool = False) -> None:
    """
    Einmalig beim Programmstart aufrufen.
    Erstellt logs/-Verzeichnis falls nötig.
    Mehrfachaufruf ist idempotent.
    """
    _LOG_DIR.mkdir(exist_ok=True)
    root = logging.getLogger()
    if root.handlers:
        return
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    fmt = logging.Formatter(_FMT, datefmt=_DATEFMT)

    # pipeline.log — INFO+, alle Module
    _add_rotating(_LOG_DIR / "pipeline.log", logging.INFO, fmt)

    # errors.log — WARNING+, alle Module
    _add_rotating(_LOG_DIR / "errors.log", logging.WARNING, fmt)

    # strategy.log — DEBUG+, nur strategy.*-Logger
    strat_h = logging.handlers.RotatingFileHandler(
        _LOG_DIR / "strategy.log",
        maxBytes=_MAX_BYTES,
        backupCount=_BACKUP_COUNT,
        encoding="utf-8",
    )
    strat_h.setLevel(logging.DEBUG)
    strat_h.setFormatter(fmt)
    strat_h.addFilter(_StrategyFilter())
    logging.getLogger().addHandler(strat_h)

    # Konsole — WARNING+ auf stderr (umgeht TLS-stdout-Proxy im Runner)
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter(
        "\n[%(levelname)s] %(name)s — %(message)s"
    ))
    logging.getLogger().addHandler(console)

    # Externe Bibliotheken ruhigstellen
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    logging.getLogger("optuna").setLevel(logging.WARNING)
    logging.getLogger("numba").setLevel(logging.WARNING)


def _add_rotating(path: Path, level: int, fmt: logging.Formatter) -> None:
    h = logging.handlers.RotatingFileHandler(
        path, maxBytes=_MAX_BYTES, backupCount=_BACKUP_COUNT, encoding="utf-8"
    )
    h.setLevel(level)
    h.setFormatter(fmt)
    logging.getLogger().addHandler(h)


def get_logger(name: str) -> logging.Logger:
    """Gibt einen benannten Logger zurück. 'strategy.' als Prefix für Strategie-Logger."""
    return logging.getLogger(name)
