# -*- coding: UTF-8 -*-
"""Mutation operators that turn a valid base case into an invalid one.

The mutator is rule-agnostic: it looks at the rule's literals and the affected
parameter's card to propose candidate edits for the attributes that appear in
the expression (dtype / format / rank / axis value / length / scalar value /
presence).  The caller evaluates every candidate with the real Python
semantics and keeps the ones that actually violate the target rule.
"""
from __future__ import annotations

import ast
import copy
import re
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor

from .models import Mutation, Rule
from .rules import _is_number


_TENSOR_DTYPE_POOL = [
    "fp32", "fp16", "bf16", "int32", "int8", "int64", "fp64", "int16",
    "uint8", "uint16", "uint32", "uint64", "bool", "string", "hifloat8",
    "float8_e4m3fn", "float8_e5m2", "float8_e8m0", "float4_e2m1", "int4",
    "double", "complex64", "complex128",
]
_SCALAR_DTYPE_POOL = [
    "int64", "int32", "int8", "fp32", "fp16", "bf16", "bool", "string",
    "fp64", "uint8", "uint16", "uint32", "uint64", "int16", "double",
]
_FORMAT_POOL = [
    "ND", "NCHW", "NHWC", "NCDHW", "NDHWC", "NCL", "NC1HWC0",
    "FRACTAL_NZ", "C1HWNCoC0", "NCHW_NZ",
]


def extract_literals(expr: str) -> Tuple[Set[Any], Set[str]]:
    """Numeric and string literals appearing in a rule expression."""
    try:
        normalized = ExpressionPreprocessor.normalize_json_null(expr)
        tree = ast.parse(normalized, mode="eval")
    except Exception:
        return set(), set()
    numbers: Set[Any] = set()
    strings: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                numbers.add(value)
            elif isinstance(value, str):
                strings.add(value)
    return numbers, strings


def _referenced_names(expr: str) -> Set[str]:
    try:
        normalized = ExpressionPreprocessor.normalize_json_null(expr)
        tree = ast.parse(normalized, mode="eval")
        names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        }
    except Exception:
        names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr or ""))
    builtin_names = {
        "len", "min", "max", "abs", "sum", "any", "all", "range", "int",
        "float", "bool", "True", "False", "None", "ceil", "floor", "Ceil",
        "Floor", "ceil_div", "ceildiv", "ceilDiv", "CeilDiv", "ceil_align",
        "CeilAlign", "AlignUp", "RoundUp", "floor_div", "floordiv",
        "floorDiv", "FloorDiv",
    }
    return names - builtin_names


def _numeric_candidates(
    numbers: Set[Any], current: Any = None, limit: int = 8
) -> List[Any]:
    values: List[Any] = []

    def add(value: Any):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool):
            return
        if value not in values:
            values.append(value)

    if _is_number(current):
        add(current + 1)
        add(current - 1)
        if current != 0:
            add(0)
    for number in sorted(
        (n for n in numbers if _is_number(n)), key=lambda n: (float(n),)
    ):
        add(number + 1)
        add(number)
        add(number - 1)
    for fallback in (0, 1, -1, 2):
        add(fallback)
    return [v for v in values if v != current][:limit]


def _shape_lists(shape: Any) -> List[List[Any]]:
    if not isinstance(shape, list) or not shape:
        return []
    if isinstance(shape[0], list):
        return [s for s in shape if isinstance(s, list)]
    return [shape]


def _entry_type(entry: Dict[str, Any]) -> str:
    return str(entry.get("type") or "")


def _is_tensor_entry(entry: Dict[str, Any]) -> bool:
    return _entry_type(entry) in ("tensor", "tensors") or entry.get("shape") is not None


def _find_entry(payload: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    for item in payload.get("inputs") or []:
        if isinstance(item, list):
            for sub in item:
                if isinstance(sub, dict) and sub.get("name") == name:
                    return sub
        elif isinstance(item, dict) and item.get("name") == name:
            return item
    return None


def _entry_index(payload: Dict[str, Any], name: str) -> Optional[int]:
    inputs = payload.get("inputs") or []
    for index, item in enumerate(inputs):
        if isinstance(item, list):
            for sub in item:
                if isinstance(sub, dict) and sub.get("name") == name:
                    return index
        elif isinstance(item, dict) and item.get("name") == name:
            return index
    return None


def _remove_entry(payload: Dict[str, Any], name: str) -> bool:
    inputs = payload.get("inputs") or []
    for index, item in enumerate(inputs):
        if isinstance(item, list):
            for sub_index, sub in enumerate(item):
                if isinstance(sub, dict) and sub.get("name") == name:
                    item.pop(sub_index)
                    if not item:
                        inputs.pop(index)
                    return True
        elif isinstance(item, dict) and item.get("name") == name:
            inputs.pop(index)
            return True
    return False


def _insert_entry(payload: Dict[str, Any], entry: Dict[str, Any], order_map: Dict[str, int]) -> None:
    inputs = payload.setdefault("inputs", [])
    new_order = order_map.get(entry["name"], 10 ** 6)
    insert_at = len(inputs)
    for index, item in enumerate(inputs):
        if not isinstance(item, dict):
            continue
        item_order = order_map.get(item.get("name"), 10 ** 6)
        if item_order > new_order:
            insert_at = index
            break
    inputs.insert(insert_at, entry)


def _synthesize_entry(card: Dict[str, Any]) -> Dict[str, Any]:
    """Build a minimal case entry for a parameter that is absent from the case."""
    atk_type = card.get("atk_type", "attr")
    case_type = {
        "tensor": "tensor",
        "tensors": "tensors",
        "attrs": "attrs",
    }.get(atk_type, "attr")
    dtype_short = (
        card["dtype_short"][0]
        if card.get("dtype_short")
        else ("fp32" if case_type in ("tensor", "tensors") else "int64")
    )
    entry: Dict[str, Any] = {
        "name": card["name"],
        "type": case_type,
        "required": card.get("is_optional") is not True,
        "dtype": dtype_short,
        "shape": None,
        "range_values": 0,
        "length": None,
        "format": None,
        "backward": False,
        "align_32B": None,
        "outlier_values": None,
        "is_transpose": False,
        "transpose_id": None,
        "storage_shape": None,
    }
    if case_type in ("tensor", "tensors"):
        dimensions = card.get("dimensions")
        rank = None
        if isinstance(dimensions, int) and not isinstance(dimensions, bool):
            rank = dimensions
        elif isinstance(dimensions, list) and dimensions:
            ints = [
                int(v) for v in dimensions
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            if ints:
                rank = min(ints)
        rank = max(1, min(8, int(rank or 1)))
        entry["shape"] = [1] * rank
        fmt = card.get("format")
        if isinstance(fmt, list) and fmt:
            entry["format"] = str(fmt[0])
        elif isinstance(fmt, str):
            entry["format"] = fmt
        else:
            entry["format"] = "ND"
        if case_type == "tensors":
            entry["length"] = 1
    elif case_type == "attrs":
        length = None
        array_length = card.get("array_length")
        if isinstance(array_length, int) and not isinstance(array_length, bool):
            length = int(array_length)
        elif isinstance(array_length, list) and array_length:
            first = array_length[0]
            if isinstance(first, (list, tuple)) and len(first) == 2:
                low, high = first
                length = int(low if _is_number(low) else (high if _is_number(high) else 1))
            elif _is_number(first):
                length = int(first)
        length = max(1, min(16, int(length or 1)))
        entry["length"] = length
        if dtype_short == "bool":
            entry["range_values"] = [False] * length
        elif str(dtype_short).startswith("int") or str(dtype_short).startswith("uint"):
            entry["range_values"] = [0] * length
        else:
            entry["range_values"] = [0.0] * length
    else:
        if dtype_short == "bool":
            entry["range_values"] = False
        elif dtype_short == "string":
            entry["range_values"] = ""
        elif str(dtype_short).startswith("int") or str(dtype_short).startswith("uint"):
            entry["range_values"] = 0
        else:
            entry["range_values"] = 0.0
    return entry


def _mutation_kinds(rule_expr: str) -> List[str]:
    kinds: List[str] = []

    def add(kind: str):
        if kind not in kinds:
            kinds.append(kind)

    if " is None" in rule_expr or " is not None" in rule_expr:
        add("presence")
    if ".dtype" in rule_expr or "dtype" in rule_expr:
        add("dtype")
    if ".format" in rule_expr or "format" in rule_expr:
        add("format")
    if ".shape" in rule_expr or "shape" in rule_expr:
        add("rank")
        add("axis")
    if "len(" in rule_expr:
        add("length")
        add("rank")
        add("axis")
    if ".range_value" in rule_expr:
        add("value")
    for kind in ("dtype", "format", "rank", "axis", "length", "value", "presence"):
        add(kind)
    return kinds


def _involved_params(
    rule: Rule, cards: Dict[str, Dict[str, Any]], param_names
) -> List[str]:
    involved: List[str] = []
    if rule.param and rule.param in cards:
        involved.append(rule.param)
    for name in rule.relation_params or []:
        if name in cards and name not in involved:
            involved.append(name)
    if not involved:
        for name in sorted(_referenced_names(rule.expr)):
            if name in cards and name not in involved:
                involved.append(name)
    if not involved:
        involved = [n for n in param_names if n in cards]
    return involved


def _dtype_candidates(card: Dict[str, Any], current: Any) -> List[str]:
    supported = set(card.get("dtype_short") or [])
    pool = (
        _TENSOR_DTYPE_POOL
        if card.get("atk_type") in ("tensor", "tensors")
        else _SCALAR_DTYPE_POOL
    )
    ordered: List[str] = []
    for dtype in pool:
        if dtype != current and dtype not in supported and dtype not in ordered:
            ordered.append(dtype)
    for dtype in pool:
        if dtype != current and dtype not in ordered:
            ordered.append(dtype)
    return ordered[:8]


def _format_candidates(card: Dict[str, Any], current: Any) -> List[str]:
    supported = set()
    fmt = card.get("format")
    if isinstance(fmt, list):
        supported = {str(v) for v in fmt}
    elif isinstance(fmt, str):
        supported = {fmt}
    ordered: List[str] = []
    for item in _FORMAT_POOL:
        if item != current and item not in supported and item not in ordered:
            ordered.append(item)
    for item in _FORMAT_POOL:
        if item != current and item not in ordered:
            ordered.append(item)
    return ordered[:8]


def _value_candidates(
    current: Any, numbers: Set[Any], strings: Set[str]
) -> List[Any]:
    values: List[Any] = []

    def add(value: Any):
        if value != current and value not in values:
            values.append(value)

    if isinstance(current, bool):
        add(not current)
    elif _is_number(current):
        for value in _numeric_candidates(numbers, current, limit=6):
            add(value)
        add(current * 2 if current not in (0,) else 1)
        add(current - 1)
    elif isinstance(current, str):
        for text in sorted(strings):
            add(text)
        for text in ("", "INVALID", current + "_invalid"):
            add(text)
    elif current is None:
        for text in sorted(strings):
            add(text)
    return values[:10]


def _iter_value_mutations(
    base_payload: Dict[str, Any], name: str, entry: Dict[str, Any],
    numbers: Set[Any], strings: Set[str],
) -> Iterator[Tuple[Dict[str, Any], Mutation]]:
    if _is_tensor_entry(entry):
        return
    current = entry.get("range_values")
    if isinstance(current, list):
        length = len(current)
        if length == 0:
            return
        indices = list(range(length)) if length <= 4 else [0, length - 1]
        seen_indices = []
        for index in indices:
            if index in seen_indices:
                continue
            seen_indices.append(index)
            element = current[index]
            for value in _value_candidates(element, numbers, strings):
                new = copy.deepcopy(base_payload)
                target = _find_entry(new, name)
                if target is None:
                    continue
                new_values = list(target.get("range_values") or [])
                new_values[index] = value
                target["range_values"] = new_values
                yield new, Mutation(
                    name, "range_values[%d]" % index, element, value,
                    "mutate array element",
                )
    else:
        for value in _value_candidates(current, numbers, strings):
            new = copy.deepcopy(base_payload)
            target = _find_entry(new, name)
            if target is None:
                continue
            target["range_values"] = value
            yield new, Mutation(name, "range_values", current, value, "mutate scalar value")


def _iter_param_mutations(
    rule: Rule,
    base_payload: Dict[str, Any],
    name: str,
    entry: Dict[str, Any],
    card: Dict[str, Any],
    numbers: Set[Any],
    strings: Set[str],
) -> Iterator[Tuple[Dict[str, Any], Mutation]]:
    shape = entry.get("shape")
    for kind in _mutation_kinds(rule.expr):
        if kind == "presence":
            new = copy.deepcopy(base_payload)
            if _remove_entry(new, name):
                yield new, Mutation(name, "presence", "present", "absent", "remove parameter")
        elif kind == "dtype":
            current = entry.get("dtype")
            if current is None:
                continue
            for dtype in _dtype_candidates(card, current):
                new = copy.deepcopy(base_payload)
                target = _find_entry(new, name)
                if target is None:
                    continue
                target["dtype"] = dtype
                yield new, Mutation(name, "dtype", current, dtype, "change dtype")
        elif kind == "format":
            current = entry.get("format")
            if current is None:
                continue
            for fmt in _format_candidates(card, current):
                new = copy.deepcopy(base_payload)
                target = _find_entry(new, name)
                if target is None:
                    continue
                target["format"] = fmt
                yield new, Mutation(name, "format", current, fmt, "change format")
        elif kind == "rank":
            shape_lists = _shape_lists(shape)
            if not shape_lists:
                continue
            # add one axis
            new = copy.deepcopy(base_payload)
            target = _find_entry(new, name)
            old_shape = target.get("shape")
            if isinstance(old_shape, list) and old_shape and isinstance(old_shape[0], list):
                target["shape"] = [list(s) + [1] for s in old_shape if isinstance(s, list)]
            else:
                target["shape"] = list(old_shape) + [1]
            yield new, Mutation(name, "shape", old_shape, target["shape"], "add one axis")
            # remove last axis when rank > 1
            if all(len(s) > 1 for s in shape_lists):
                new = copy.deepcopy(base_payload)
                target = _find_entry(new, name)
                old_shape = target.get("shape")
                if isinstance(old_shape, list) and old_shape and isinstance(old_shape[0], list):
                    target["shape"] = [list(s)[:-1] for s in old_shape if isinstance(s, list)]
                else:
                    target["shape"] = list(old_shape)[:-1]
                yield new, Mutation(name, "shape", old_shape, target["shape"], "remove last axis")
        elif kind == "axis":
            shape_lists = _shape_lists(shape)
            if not shape_lists:
                continue
            max_axes = max(len(s) for s in shape_lists)
            for axis in range(max_axes):
                if any(len(s) <= axis for s in shape_lists):
                    continue
                current_values = [s[axis] for s in shape_lists]
                current = current_values[0] if current_values else None
                if not _is_number(current):
                    continue
                for value in _numeric_candidates(numbers, current, limit=5):
                    if isinstance(value, float) and not value.is_integer():
                        continue
                    value = int(value)
                    if value < 0:
                        continue
                    new = copy.deepcopy(base_payload)
                    target = _find_entry(new, name)
                    old_shape = target.get("shape")
                    if isinstance(old_shape, list) and old_shape and isinstance(old_shape[0], list):
                        updated = []
                        for sub in old_shape:
                            if not isinstance(sub, list):
                                continue
                            sub = list(sub)
                            if len(sub) > axis:
                                sub[axis] = value
                            updated.append(sub)
                        target["shape"] = updated
                    else:
                        updated = list(old_shape)
                        updated[axis] = value
                        target["shape"] = updated
                    yield new, Mutation(
                        name, "shape[%d]" % axis, current, value, "change axis size"
                    )
        elif kind == "length":
            current = entry.get("length")
            if current is None or not _is_number(current):
                continue
            for value in _numeric_candidates(numbers, current, limit=5):
                if isinstance(value, float) and not value.is_integer():
                    continue
                value = int(value)
                minimum = 1 if _entry_type(entry) in ("tensors", "attrs") else 0
                if value < minimum:
                    continue
                new = copy.deepcopy(base_payload)
                target = _find_entry(new, name)
                if target is None:
                    continue
                old = target.get("length")
                target["length"] = value
                # keep array values consistent with the new length
                if _entry_type(target) == "attrs" and isinstance(
                    target.get("range_values"), list
                ):
                    values = list(target["range_values"])
                    fill = values[-1] if values else 0
                    if value < len(values):
                        values = values[:value]
                    else:
                        values.extend([fill] * (value - len(values)))
                    target["range_values"] = values
                yield new, Mutation(name, "length", old, value, "change list length")
        elif kind == "value":
            yield from _iter_value_mutations(
                base_payload, name, entry, numbers, strings
            )


def generate_mutations(
    rule: Rule,
    base_payload: Dict[str, Any],
    cards: Dict[str, Dict[str, Any]],
    param_names: List[str],
    order_map: Dict[str, int],
) -> Iterator[Tuple[Dict[str, Any], Mutation]]:
    """Yield ``(mutated_payload, Mutation)`` candidates for one rule."""
    numbers, strings = extract_literals(rule.expr)
    involved = _involved_params(rule, cards, param_names)

    for name in involved:
        card = cards[name]
        if _find_entry(base_payload, name) is None:
            entry = _synthesize_entry(card)
            new = copy.deepcopy(base_payload)
            _insert_entry(new, entry, order_map)
            yield new, Mutation(name, "presence", "absent", "present", "add parameter")

    for name in involved:
        card = cards[name]
        entry = _find_entry(base_payload, name)
        if entry is None:
            continue
        yield from _iter_param_mutations(
            rule, base_payload, name, entry, card, numbers, strings
        )
