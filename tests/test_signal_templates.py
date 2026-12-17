"""Signal-Templates — Persistenz, Grid-Expansion, restricted eval, Dep-Auflösung."""
from __future__ import annotations

import polars as pl
import pytest


def _template(**overrides):
    from src.research.signal_templates import SignalTemplate
    base = dict(
        name="cvd_test", label="CVD {ratio}x", group="orderflow",
        expr="asset.cvd_imbalance(ratio={ratio})", params={"ratio": [1.5, 2.0]},
    )
    base.update(overrides)
    return SignalTemplate(**base)


# ── Expansion ────────────────────────────────────────────────────────────────

def test_expand_builds_cartesian_grid():
    from src.research.signal_templates import expand_template
    specs = expand_template(_template(params={"ratio": [1.5, 2.0], "x": [1]}))
    assert len(specs) == 2
    assert specs[0].expr_text == "asset.cvd_imbalance(ratio=1.5)"
    assert specs[0].params == {"ratio": 1.5, "x": 1}


def test_expand_substitutes_label_and_repr_strings():
    from src.research.signal_templates import expand_template
    t = _template(label="Session {code}", expr="Session({code}).is_active()",
                  params={"code": ["lo", "ny"]})
    specs = expand_template(t)
    assert specs[0].label == "Session lo"
    assert specs[0].expr_text == "Session('lo').is_active()"


def test_expand_without_params_returns_single_spec():
    from src.research.signal_templates import expand_template
    specs = expand_template(_template(label="Bullish", expr="asset.is_bullish()",
                                      params={}))
    assert len(specs) == 1
    assert specs[0].expr_text == "asset.is_bullish()"
    assert specs[0].template == "cvd_test"


# ── Evaluation ───────────────────────────────────────────────────────────────

def test_evaluate_valid_expression_returns_condition():
    from src.research.signal_templates import evaluate_expression
    from src.signals.builder import Condition
    cond = evaluate_expression('asset.is_bullish() & Session("lo").is_active()')
    assert isinstance(cond, Condition)


def test_evaluate_rejects_syntax_error():
    from src.research.signal_templates import TemplateError, evaluate_expression
    with pytest.raises(TemplateError):
        evaluate_expression("asset.is_bullish((")


def test_evaluate_rejects_unknown_names_and_builtins():
    from src.research.signal_templates import TemplateError, evaluate_expression
    with pytest.raises(TemplateError):
        evaluate_expression("__import__('os').getcwd()")
    with pytest.raises(TemplateError):
        evaluate_expression("pl.col('c') > 0")


def test_evaluate_rejects_non_condition_result():
    from src.research.signal_templates import TemplateError, evaluate_expression
    with pytest.raises(TemplateError):
        evaluate_expression("asset")   # Asset-Objekt ist keine Bedingung


def test_evaluate_wraps_raw_expression():
    from src.research.signal_templates import evaluate_expression
    from src.signals.builder import Condition
    cond = evaluate_expression("asset.close > asset.open")
    assert isinstance(cond, Condition)


def test_evaluate_rejects_dunder_sandbox_escape():
    """A bare __builtins__={} does NOT stop attribute-chaining through the
    live object graph (e.g. via a tuple literal's __class__) to reach
    arbitrary loaded classes — this is the standard eval() sandbox-escape
    gadget chain and must be rejected before evaluation, not just when the
    escape happens to also reference an undefined name."""
    from src.research.signal_templates import TemplateError, evaluate_expression
    with pytest.raises(TemplateError):
        evaluate_expression("().__class__.__base__.__subclasses__()")
    with pytest.raises(TemplateError):
        evaluate_expression("asset.__class__.__init__.__globals__")


def test_evaluate_still_allows_normal_attribute_chains():
    """The dunder guard must not break ordinary L4 usage — method chains
    and non-underscore attribute access on asset/Session stay legal."""
    from src.research.signal_templates import evaluate_expression
    from src.signals.builder import Condition
    cond = evaluate_expression('asset.tf("30").is_bullish()')
    assert isinstance(cond, Condition)


# ── expand_template error handling ──────────────────────────────────────────

def test_expand_raises_template_error_on_placeholder_mismatch():
    """A template whose expr references a placeholder missing from params
    (a plausible authoring typo) must raise TemplateError, not a bare
    KeyError that callers don't catch."""
    from src.research.signal_templates import TemplateError, expand_template
    t = _template(
        label="CVD {ratio}x", expr="asset.cvd_imbalance(ratio={ratio}, other={other})",
        params={"ratio": [1.5]},
    )
    with pytest.raises(TemplateError):
        expand_template(t)


# ── FeatureDep-Auflösung ─────────────────────────────────────────────────────

def test_resolve_feature_deps_applies_and_dedupes():
    from src.research.signal_templates import resolve_feature_deps
    from src.signals.builder import Condition, FeatureDep

    calls = []
    def add_col(lf):
        calls.append(1)
        return lf.with_columns(pl.lit(1).alias("dep_col"))

    dep = FeatureDep("dep_key", add_col)
    c1 = Condition(pl.col("c") > 0, _feature_deps=[dep])
    c2 = Condition(pl.col("c") < 0, _feature_deps=[dep])

    lf = resolve_feature_deps(pl.DataFrame({"c": [1.0]}).lazy(), [c1, c2])
    assert "dep_col" in lf.collect().columns
    assert len(calls) == 1  # dedupliziert über dep.key


# ── Persistenz ───────────────────────────────────────────────────────────────

def test_save_load_delete_roundtrip(tmp_path):
    from src.research.signal_templates import (
        delete_template, load_templates, save_template,
    )
    t = _template()
    save_template(t, directory=tmp_path)
    loaded = load_templates(directory=tmp_path)
    assert loaded == [t]
    assert delete_template("cvd_test", directory=tmp_path) is True
    assert load_templates(directory=tmp_path) == []


def test_save_rejects_invalid_name(tmp_path):
    from src.research.signal_templates import TemplateError, save_template
    with pytest.raises(TemplateError):
        save_template(_template(name="../evil"), directory=tmp_path)


# ── parse_params_text ────────────────────────────────────────────────────────

def test_parse_params_text_types_and_groups():
    from src.research.signal_templates import parse_params_text
    out = parse_params_text("ratio=1.5,2.0; period=10,20; code=lo,ny")
    assert out == {"ratio": [1.5, 2.0], "period": [10, 20], "code": ["lo", "ny"]}


def test_parse_params_text_empty():
    from src.research.signal_templates import parse_params_text
    assert parse_params_text("") == {}
