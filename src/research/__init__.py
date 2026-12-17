"""Research package — pre-strategy hypothesis validation."""
from __future__ import annotations

from src.research.bar_study import (
    BarStudy,
    HorizonStats,
    StudyResult,
    ICDecayResult,
    quick_study,
)
from src.research.signal_scanner import (
    DEFAULT_ROUNDTRIP_COST,
    ScanResult,
    SignalScanner,
)
from src.research.signal_registry import (
    SignalCard,
    SignalRegistry,
    load_board,
    save_board,
)

__all__ = [
    "BarStudy", "HorizonStats", "StudyResult", "ICDecayResult", "quick_study",
    "DEFAULT_ROUNDTRIP_COST", "ScanResult", "SignalScanner",
    "SignalCard", "SignalRegistry", "load_board", "save_board",
]
