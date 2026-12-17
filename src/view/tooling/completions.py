"""
completions.py — introspektiert die L3-DSL-Klassen (Asset/Session/Sequence/
Signal/RiskProfile/Condition) zu Completion-Daten für den Strategie-Editor.

Projektweit aktives `from __future__ import annotations` (PEP 563) macht
Rückgabetyp-Annotationen bereits zu Strings — kein typing.get_type_hints()
nötig, nur Anführungszeichen normalisieren (siehe _clean_annotation).
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

from src.core.log import get_logger
from src.view.tooling.editor_snippets import EDITOR_SNIPPETS

logger = get_logger("view.completions")


def _clean_annotation(annotation) -> str:
    if annotation is inspect.Signature.empty:
        return "unknown"
    text = str(annotation).strip().strip('"').strip("'")
    return text or "unknown"


def _doc_summary(fn) -> str:
    doc = inspect.getdoc(fn)
    if not doc:
        return ""
    return doc.strip().splitlines()[0]


def _format_param(p: inspect.Parameter) -> str:
    text = p.name
    if p.annotation is not inspect.Parameter.empty:
        text += ": " + _clean_annotation(p.annotation)
    if p.default is not inspect.Parameter.empty:
        text += " = " + repr(p.default)
    return text


def _method_entry(owner_class: str, name: str, fn) -> dict:
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.name not in ("self", "cls")]
    signature = "(" + ", ".join(_format_param(p) for p in params) + ")"
    return {
        "name": name,
        "owner_class": owner_class,
        "kind": "method",
        "signature": signature,
        "return_type": _clean_annotation(sig.return_annotation),
        "doc": _doc_summary(fn),
    }


def _property_entry(owner_class: str, name: str, prop: property) -> dict:
    return_type = "unknown"
    doc = ""
    if prop.fget is not None:
        return_type = _clean_annotation(inspect.signature(prop.fget).return_annotation)
        doc = _doc_summary(prop.fget)
    return {
        "name": name,
        "owner_class": owner_class,
        "kind": "property",
        "signature": "",
        "return_type": return_type,
        "doc": doc,
    }


def collect_methods(classes: "list[type]") -> "list[dict]":
    """Introspektiert öffentliche Methoden/Properties der gegebenen Klassen
    (inkl. geerbter, z.B. Asset-Mixins) via inspect.getmembers — durchläuft
    die volle MRO. Namen mit führendem Unterstrich (privat, Dunder-
    Operatoren wie __and__) werden übersprungen: die DSL nutzt dafür
    Python-Operatoren (&, |, ~), keine Dot-Methoden."""
    entries: "list[dict]" = []
    for cls in classes:
        for name, member in inspect.getmembers(cls):
            if name.startswith("_"):
                continue
            if isinstance(member, property):
                entries.append(_property_entry(cls.__name__, name, member))
            elif inspect.isfunction(member):
                entries.append(_method_entry(cls.__name__, name, member))
    return entries


def _load_default_classes() -> "list[type]":
    from src.signals.asset import Asset
    from src.signals.session import Session
    from src.signals.sequence import Sequence
    from src.signals.builder import Signal, RiskProfile, Condition
    return [Asset, Session, Sequence, Signal, RiskProfile, Condition]


def generate_completions(
    output_path: Path,
    *,
    classes: "list[type] | None" = None,
    snippets: "list[dict] | None" = None,
) -> None:
    """Schreibt introspektierte Methoden + Snippets als JSON nach
    output_path. Schlägt die Introspektion fehl (z.B. kaputter Import in
    signals/), bleibt eine bereits vorhandene Datei unverändert — der
    Webviewer startet trotzdem, nur mit veralteten Completions."""
    try:
        resolved_classes = classes if classes is not None else _load_default_classes()
        resolved_snippets = snippets if snippets is not None else EDITOR_SNIPPETS
        methods = collect_methods(resolved_classes)
    except Exception:
        logger.exception(
            "Completion-Generierung fehlgeschlagen — behalte vorhandene %s",
            output_path,
        )
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"methods": methods, "snippets": resolved_snippets}, indent=2),
        encoding="utf-8",
    )
