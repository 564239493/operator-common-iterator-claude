# -*- coding: UTF-8 -*-
"""Evaluate constraints on a concrete case payload.

Reuses the Python-side evaluator from
``agent.generators.param_constraint_solve.case_expr_evaluator`` (``Param`` /
``build_namespace`` / shared compile + eval helpers).  The only additions are:

* parameters absent from the case are bound to ``None`` so presence predicates
  (``x is None`` / ``x is not None``) stay evaluable;
* transposed tensors expose their logical (permuted) shape to constraints.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from agent.generators.atk_common_utils.case_config import InputCaseConfig
from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor
from agent.generators.param_constraint_solve.case_expr_evaluator import (
    Param,
    compile_constraint,
    eval_compiled,
)

from .models import Rule


def compile_rules(
    rules: List[Rule], param_names
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    compiled: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    for rule in rules:
        try:
            compiled[rule.rule_id] = compile_constraint(rule.expr, param_names)
        except Exception as exc:
            errors[rule.rule_id] = "%s: %s" % (type(exc).__name__, exc)
    return compiled, errors


def _iter_input_entries(case_inputs) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for item in case_inputs or []:
        if isinstance(item, list):
            for sub in item:
                if isinstance(sub, dict) and sub.get("name"):
                    entries.append(sub)
        elif isinstance(item, dict) and item.get("name"):
            entries.append(item)
    return entries


def _logical_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Return the entry with its logical (permuted) shape when transposed.

    Case JSON stores the physical shape S; when ``is_transpose`` is true the
    constraint expressions refer to the logical view ``L = permute(S, perm)``.
    """
    if not entry.get("is_transpose"):
        return entry
    perm = entry.get("transpose_id")
    shape = entry.get("shape")
    if not isinstance(perm, list) or not shape:
        return entry
    if sorted(perm) != list(range(len(perm))):
        return entry

    def apply(sub_shape):
        if (
            isinstance(sub_shape, list)
            and len(sub_shape) == len(perm)
            and all(isinstance(v, int) and not isinstance(v, bool) for v in sub_shape)
        ):
            return [sub_shape[p] for p in perm]
        return sub_shape

    if isinstance(shape, list) and shape and isinstance(shape[0], list):
        logical_shape = [
            apply(list(sub)) if isinstance(sub, list) else sub for sub in shape
        ]
    else:
        logical_shape = apply(list(shape))
    if logical_shape == shape:
        return entry
    copied = dict(entry)
    copied["shape"] = logical_shape
    return copied


def build_namespace(case_inputs, param_names) -> Dict[str, Any]:
    entries: Dict[str, Dict[str, Any]] = {}
    for entry in _iter_input_entries(case_inputs):
        entries.setdefault(entry["name"], entry)
    namespace: Dict[str, Any] = {}
    for name in param_names:
        entry = entries.get(name)
        if entry is None:
            namespace[name] = None
            continue
        try:
            namespace[name] = Param(InputCaseConfig(**_logical_entry(entry)))
        except Exception:
            namespace[name] = None
    aliases = ExpressionPreprocessor.keyword_param_alias_map(param_names)
    for real_name, alias in aliases.items():
        namespace[alias] = namespace.get(real_name)
    return namespace


def evaluate_case(
    compiled: Dict[str, Any], case_inputs, param_names
) -> Dict[str, Tuple[Optional[bool], Optional[str]]]:
    namespace = build_namespace(case_inputs, param_names)
    result: Dict[str, Tuple[Optional[bool], Optional[str]]] = {}
    for rule_id, code in compiled.items():
        result[rule_id] = eval_compiled(code, namespace)
    return result
