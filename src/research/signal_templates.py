"""
Signal-Templates — deklarative Signal-Blöcke für den Scanner.

Ein Template ist eine YAML-Datei in signals/templates/ mit einem
L4-Ausdruck (asset/Session-Sprache) und optionalem Parameter-Grid.
{param}-Platzhalter in expr und label werden bei der Expansion ersetzt
(expr per repr(), label per str()).
"""
from __future__ import annotations

import ast
import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import polars as pl
import yaml

from src.research.signal_registry import SIGNALS_DIR
from src.signals.asset import Asset
from src.signals.builder import Condition
from src.signals.session import Session


TEMPLATES_DIR = SIGNALS_DIR / "templates"

_NAME_RE = re.compile(r"^[a-z0-9_]+$")


class TemplateError(ValueError):
    """Ungültiges Template oder nicht auswertbarer Ausdruck."""


@dataclass(frozen=True)
class SignalTemplate:
    name: str                       # Dateiname-Stem, [a-z0-9_]
    label: str
    group: str
    expr: str                       # L4-Ausdruck mit {param}-Platzhaltern
    params: dict = field(default_factory=dict)   # {param: [wert, ...]}

    def __post_init__(self):
        if not _NAME_RE.fullmatch(self.name or ""):
            raise TemplateError(f"Ungültiger Template-Name: {self.name!r}")


@dataclass(frozen=True)
class CandidateSpec:
    label: str
    group: str
    expr_text: str                  # konkreter, formatierter Ausdruck
    template: str                   # Herkunfts-Template ("" für Ad-hoc)
    params: dict = field(default_factory=dict)


# ── Persistenz ────────────────────────────────────────────────────────────────

def _resolve_directory(directory: "Path | None") -> Path:
    return Path(directory) if directory is not None else TEMPLATES_DIR


def save_template(template: SignalTemplate, *, directory: "Path | None" = None) -> Path:
    base = _resolve_directory(directory)
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{template.name}.yaml"
    data = {
        "label":  template.label,
        "group":  template.group,
        "expr":   template.expr,
        "params": dict(template.params),
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                    encoding="utf-8")
    return path


def load_templates(*, directory: "Path | None" = None) -> list[SignalTemplate]:
    base = _resolve_directory(directory)
    if not base.exists():
        return []
    out: list[SignalTemplate] = []
    for f in sorted(base.glob("*.yaml")):
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                out.append(SignalTemplate(
                    name=f.stem,
                    label=data.get("label", f.stem),
                    group=data.get("group", ""),
                    expr=data["expr"],
                    params=dict(data.get("params") or {}),
                ))
        except (TemplateError, KeyError, yaml.YAMLError):
            continue
    return out


def delete_template(name: str, *, directory: "Path | None" = None) -> bool:
    if not _NAME_RE.fullmatch(name or ""):
        raise TemplateError(f"Ungültiger Template-Name: {name!r}")
    path = _resolve_directory(directory) / f"{name}.yaml"
    if not path.exists():
        return False
    path.unlink()
    return True


# ── Expansion ─────────────────────────────────────────────────────────────────

def expand_template(template: SignalTemplate) -> list[CandidateSpec]:
    """Kartesisches Parameter-Grid → ein CandidateSpec pro Kombination."""
    if not template.params:
        return [CandidateSpec(
            label=template.label, group=template.group,
            expr_text=template.expr, template=template.name, params={},
        )]
    keys = list(template.params.keys())
    out: list[CandidateSpec] = []
    for values in itertools.product(*(template.params[k] for k in keys)):
        combo = dict(zip(keys, values))
        try:
            label     = template.label.format(**combo)
            expr_text = template.expr.format(**{k: repr(v) for k, v in combo.items()})
        except (KeyError, IndexError, ValueError) as exc:
            raise TemplateError(
                f"Platzhalter in Template {template.name!r} passt nicht zu "
                f"den Params {sorted(combo)}: {exc}"
            ) from exc
        out.append(CandidateSpec(
            label=label,
            group=template.group,
            expr_text=expr_text,
            template=template.name,
            params=combo,
        ))
    return out


# ── Evaluation (restricted) ───────────────────────────────────────────────────

def _reject_unsafe_nodes(tree: ast.AST, expr_text: str) -> None:
    """
    Blockt den Standard-Python-Sandbox-Escape: Attribut-/Namenszugriffe, die
    mit '_' beginnen (__class__, __subclasses__, __base__, __globals__, ...).

    `eval(..., {"__builtins__": {}}, ...)` allein reicht NICHT — man kann
    trotzdem über den lebenden Objekt-Graphen laufen (z.B.
    `().__class__.__base__.__subclasses__()`) und beliebige geladene Klassen
    erreichen, ganz ohne Builtins. Der Leading-Underscore-Bann schließt genau
    diesen Weg, weil jede bekannte Escape-Kette über Dunder-Attribute läuft.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise TemplateError(
                f"Ausdruck nicht erlaubt — Attributzugriff auf '{node.attr}' "
                f"in {expr_text!r}."
            )
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise TemplateError(
                f"Ausdruck nicht erlaubt — Name '{node.id}' in {expr_text!r}."
            )


def evaluate_expression(expr_text: str) -> Condition:
    """
    Wertet einen L4-Ausdruck im eingeschränkten Namespace aus.

    Erlaubt: asset (Asset()), Session. Keine Builtins, kein Polars —
    L4-Regel 1 gilt auch für Templates. Jeder Attribut-/Namenszugriff mit
    führendem Unterstrich wird vor der Auswertung abgelehnt (siehe
    _reject_unsafe_nodes) — das schließt den Sandbox-Escape über
    __class__/__subclasses__/__globals__ etc., den ein leeres
    __builtins__-Dict allein nicht verhindert.

    Nackte pl.Expr-Vergleiche (z.B. asset.close > asset.open) werden
    automatisch in eine Condition gewrappt.
    """
    namespace = {"asset": Asset(), "Session": Session}
    try:
        tree = ast.parse(expr_text, "<signal-template>", "eval")
        _reject_unsafe_nodes(tree, expr_text)
        result = eval(compile(tree, "<signal-template>", "eval"),
                      {"__builtins__": {}}, namespace)
    except TemplateError:
        raise
    except Exception as exc:
        raise TemplateError(f"Ausdruck nicht auswertbar: {exc}") from exc
    if isinstance(result, Condition):
        return result
    if isinstance(result, pl.Expr):
        return Condition(result)
    raise TemplateError(
        f"Ausdruck ergibt {type(result).__name__} — erwartet eine Bedingung "
        f"(Condition), z.B. asset.is_bullish()."
    )


# ── FeatureDep-Auflösung ──────────────────────────────────────────────────────

def resolve_feature_deps(
    lf: pl.LazyFrame, conditions: Iterable[Condition]
) -> pl.LazyFrame:
    """Wendet alle FeatureDeps der Conditions dedupliziert auf den LazyFrame an."""
    seen: set[str] = set()
    for cond in conditions:
        for dep in cond._feature_deps:
            if dep.key not in seen:
                seen.add(dep.key)
                lf = dep.fn(lf)
    return lf


# ── UI-Helfer ─────────────────────────────────────────────────────────────────

def _coerce(raw: str):
    raw = raw.strip()
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_params_text(text: str) -> dict[str, list]:
    """Parst 'ratio=1.5,2.0; period=10,20' → {"ratio": [1.5, 2.0], ...}."""
    out: dict[str, list] = {}
    for part in (text or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise TemplateError(f"Parameter ohne '=': {part!r}")
        key, values = part.split("=", 1)
        out[key.strip()] = [_coerce(v) for v in values.split(",") if v.strip()]
    return out
