# -*- coding: UTF-8 -*-
"""INVALID 复查：结构、可构造性、字节上限和规则求值。"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig
from agent.generators.param_constraint_solve.case_expr_evaluator import (
    Param,
    compile_constraint,
    eval_compiled,
)

from ..common import (
    ELEMENT_LIMIT,
    LIST_ELEMENT_LIMIT,
    dtype_bytes,
    flatten_inputs,
    normalize_dtype,
)
from .rules import Rule, RuleSet, same_fact_exclusions


@dataclass
class RuleEval:
    rule_id: str
    holds: Optional[bool]
    violated: Optional[bool]
    error: Optional[str] = None


@dataclass
class Review:
    passed: bool
    target_violated: Optional[bool] = None
    guard_held: Optional[bool] = None
    collateral: List[str] = field(default_factory=list)
    unevaluable: List[str] = field(default_factory=list)
    structure_error: Optional[str] = None
    constructible: List[str] = field(default_factory=list)
    metadata_only: bool = False
    tensor_bytes: Optional[int] = None
    error: Optional[str] = None
    guards_detail: List[Dict[str, Any]] = field(default_factory=list)


def logical_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """转置张量的逻辑 shape（约束求值/目标判断都用逻辑视图）。"""
    if not entry.get("is_transpose"):
        return entry
    perm = entry.get("transpose_id")
    shape = entry.get("shape")
    if not isinstance(perm, list) or not shape:
        return entry
    if sorted(perm) != list(range(len(perm))):
        return entry

    def apply(sub_shape):
        if isinstance(sub_shape, list) and len(sub_shape) == len(perm) \
                and all(isinstance(v, int) and not isinstance(v, bool) for v in sub_shape):
            return [sub_shape[p] for p in perm]
        return sub_shape

    if isinstance(shape, list) and shape and isinstance(shape[0], list):
        logical = [apply(list(sub)) if isinstance(sub, list) else sub for sub in shape]
    else:
        logical = apply(list(shape))
    if logical == shape:
        return entry
    copied = dict(entry)
    copied["shape"] = logical
    return copied


def iter_entries(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for item in flatten_inputs((payload or {}).get("inputs")):
        if isinstance(item, dict) and item.get("name"):
            entries.append(item)
    return entries


def _entry_map(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for entry in iter_entries(payload):
        out.setdefault(str(entry["name"]), entry)
    return out


class Evaluator:
    """规则求值器：缺席参数绑 None，X.is_present 编译前按缺席集合改写。"""

    def __init__(self, ruleset: RuleSet):
        self.ruleset = ruleset
        self.param_names = list(ruleset.param_names)
        self._compile_cache: Dict[Tuple[str, frozenset], Any] = {}
        self._presence_names: List[Tuple[str, str]] = []
        for real in self.param_names:
            self._presence_names.append((real, real))
            alias = ruleset.real_to_alias.get(real)
            if alias and alias != real:
                self._presence_names.append((alias, real))
        self._presence_names.sort(key=lambda item: len(item[0]), reverse=True)

    # ---- 编译与求值基础 ----
    def _substitute_is_present(self, text: str, absent: frozenset) -> str:
        result = text
        for token, real in self._presence_names:
            literal = "False" if real in absent else "True"
            result = re.sub(
                r"(?<![A-Za-z0-9_])" + re.escape(token) + r"\.is_present\b",
                literal,
                result,
            )
        return result

    def _compile_text(self, text: str, absent: frozenset):
        key = (text, absent)
        if key in self._compile_cache:
            return self._compile_cache[key]
        substituted = self._substitute_is_present(text, absent)
        try:
            compiled = compile_constraint(substituted, self.param_names)
            value = (compiled, None)
        except Exception as exc:  # noqa: BLE001 - 编译失败按无法求值
            value = (None, f"{type(exc).__name__}: {exc}")
        self._compile_cache[key] = value
        return value

    def _eval_text(self, text: str, namespace: Dict[str, Any],
                   absent: frozenset) -> Tuple[Optional[bool], Optional[str]]:
        code, error = self._compile_text(text, absent)
        if error is not None:
            return None, error
        return eval_compiled(code, namespace)

    def namespace(self, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], frozenset]:
        entries = _entry_map(payload)
        namespace: Dict[str, Any] = {}
        absent: list[str] = []
        for name in self.param_names:
            entry = entries.get(name)
            if entry is None:
                namespace[name] = None
                absent.append(name)
                continue
            try:
                namespace[name] = Param(InputCaseConfig(**logical_entry(entry)))
            except Exception:  # noqa: BLE001 - 按不可求值处理
                namespace[name] = None
        for alias, real in self.ruleset.alias_to_real.items():
            namespace[alias] = namespace.get(real)
        return namespace, frozenset(absent)

    def evaluate_texts(self, payload: Dict[str, Any], texts: Iterable[str]) -> List[Dict[str, Any]]:
        namespace, absent = self.namespace(payload)
        results: List[Dict[str, Any]] = []
        for text in texts:
            ok, err = self._eval_text(text, namespace, absent)
            results.append({"expr": text, "ok": ok, "error": err})
        return results

    def evaluate_rule(self, rule: Rule, namespace: Dict[str, Any],
                      absent: frozenset) -> RuleEval:
        if rule.kind == "card":
            ok, err = self._eval_text(rule.expr, namespace, absent)
            return RuleEval(
                rule_id=rule.rule_id,
                holds=ok,
                violated=None if ok is None else (not ok),
                error=err,
            )
        atom = rule.atom
        if atom is None:
            ok, err = self._eval_text(rule.expr, namespace, absent)
            return RuleEval(rule.rule_id, ok, None if ok is None else (not ok), err)
        for guard in atom.guards:
            ok, err = self._eval_text(guard, namespace, absent)
            if ok is None:
                return RuleEval(rule.rule_id, None, None, err)
            if ok is False:
                # 守卫不成立 -> 约束本来成立；不是目标违反
                return RuleEval(rule.rule_id, True, False, None)
        ok, err = self._eval_text(atom.conclusion, namespace, absent)
        if ok is None:
            return RuleEval(rule.rule_id, None, None, err)
        return RuleEval(rule.rule_id, ok, not ok, err)

    def evaluate_rules(self, payload: Dict[str, Any]) -> Dict[str, RuleEval]:
        namespace, absent = self.namespace(payload)
        return {
            rule.rule_id: self.evaluate_rule(rule, namespace, absent)
            for rule in self.ruleset.rules
        }


# ---------------------------------------------------------------------------
# 可构造性
# ---------------------------------------------------------------------------
_FLOAT_LIMITS = {
    "fp16": 65504.0,
    "bf16": 3.3895313892515355e38,
    "fp32": 3.4028234663852886e38,
    "float": 3.4028234663852886e38,
    "fp64": 1.7976931348623157e308,
    "double": 1.7976931348623157e308,
    "hifloat8": 32768.0,
    "float8_e5m2": 57344.0,
    "float8_e4m3fn": 448.0,
    "float8_e8m0": 3.4028234663852886e38,
    "float6_e3m2": 28.0,
    "float6_e2m3": 7.75,
    "float4_e2m1": 6.0,
    "float4_e1m2": 3.0,
}
_INT_LIMITS = {
    "int4": (-8, 7),
    "int8": (-128, 127),
    "uint4": (0, 15),
    "uint8": (0, 255),
    "int16": (-32768, 32767),
    "uint16": (0, 65535),
    "int32": (-2147483648, 2147483647),
    "uint32": (0, 4294967295),
    "int64": (-9223372036854775808, 9223372036854775807),
    "uint64": (0, 18446744073709551615),
}


def dtype_limits(dtype: Any, atk_type: str = "tensor") -> Optional[Tuple[float, float]]:
    """dtype 的可表示范围；bool/string/未知类型返回 None。"""
    if not isinstance(dtype, str) or not dtype:
        return None
    name = str(normalize_dtype(dtype, atk_type))
    if name in _INT_LIMITS:
        return _INT_LIMITS[name]
    if name in _FLOAT_LIMITS:
        return (-_FLOAT_LIMITS[name], _FLOAT_LIMITS[name])
    aliases = {
        "int": _INT_LIMITS["int32"],
        "uint": (0, 4294967295),
        "half": (-65504.0, 65504.0),
        "float16": (-65504.0, 65504.0),
        "float32": (-3.4028234663852886e38, 3.4028234663852886e38),
        "float64": (-1.7976931348623157e308, 1.7976931348623157e308),
    }
    return aliases.get(name)


def value_representable(value: Any, dtype: Any, atk_type: str = "attr") -> bool:
    if value is None or isinstance(value, (dict,)):
        return True
    if isinstance(value, (list, tuple)):
        return all(value_representable(item, dtype, atk_type) for item in value)
    name = str(normalize_dtype(dtype, atk_type)) if isinstance(dtype, str) else ""
    if name == "string":
        return isinstance(value, str)
    if name == "bool":
        return isinstance(value, bool) or (
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and value in (0, 1)
        )
    limits = dtype_limits(dtype, atk_type)
    if limits is None:
        return True
    low, high = limits
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float):
        if not math.isfinite(value):
            return False
        if low >= 0 and high == 4294967295:
            pass
    if isinstance(value, float) and value != int(value):
        is_int_dtype = name in _INT_LIMITS or name in ("int", "uint")
        if is_int_dtype:
            return False
    return low <= value <= high


def _check_shape(shape: Any, what: str, max_rank: int, problems: List[str]) -> bool:
    if not isinstance(shape, list):
        problems.append(f"{what}: shape 不是数组")
        return False
    if len(shape) > max_rank:
        problems.append(f"{what}: rank {len(shape)} > max_rank {max_rank}")
    for index, dim in enumerate(shape):
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
            problems.append(f"{what}: shape[{index}]={dim!r} 不是非负整数")
    return True


def _product(shape: Sequence[int]) -> int:
    result = 1
    for dim in shape:
        result *= int(dim)
    return result


def constructibility_problems(payload: Dict[str, Any], max_rank: int) -> List[str]:
    problems: List[str] = []
    for entry in iter_entries(payload):
        name = entry.get("name")
        entry_type = entry.get("type")
        length = entry.get("length")
        if length is not None and (not isinstance(length, int) or isinstance(length, bool)
                                   or length < 0):
            problems.append(f"{name}: length={length!r} 不是非负整数")
        if entry_type in ("tensor", "tensors"):
            shape = entry.get("shape")
            if not _check_shape(shape, str(name), max_rank, problems):
                continue
            base_product = _product(shape)
            element_shapes = entry.get("element_shapes")
            element_products: List[int] = []
            if isinstance(element_shapes, list) and element_shapes:
                for index, sub in enumerate(element_shapes):
                    if sub is None:
                        element_products.append(base_product)
                        continue
                    if _check_shape(sub, f"{name}.element_shapes[{index}]", max_rank, problems):
                        element_products.append(_product(sub))
            else:
                element_products = [base_product]
            if entry_type == "tensor":
                for product in element_products:
                    if product > ELEMENT_LIMIT:
                        problems.append(
                            f"{name}: 张量元素数 {product} > {ELEMENT_LIMIT}")
            else:
                for product in element_products:
                    if product > ELEMENT_LIMIT:
                        problems.append(
                            f"{name}: 列表元素张量元素数 {product} > {ELEMENT_LIMIT}")
                count = length if isinstance(length, int) and not isinstance(length, bool) \
                    else 1
                if isinstance(element_shapes, list) and element_shapes:
                    total = sum(element_products)
                else:
                    total = base_product * max(1, count)
                if total > LIST_ELEMENT_LIMIT:
                    problems.append(
                        f"{name}: list 元素总数 {total} > {LIST_ELEMENT_LIMIT}")
        else:
            dtype = entry.get("dtype")
            atk_type = str(entry_type or "attr")
            values = entry.get("range_values")
            if values is not None and not value_representable(values, dtype, atk_type):
                problems.append(
                    f"{name}: 标量取值 {values!r} 超出 dtype {dtype!r} 可表示范围")
    return problems


def tensor_bytes(payload: Dict[str, Any]) -> Optional[int]:
    total = 0
    for entry in iter_entries(payload):
        if entry.get("type") not in ("tensor", "tensors"):
            continue
        shape = entry.get("shape")
        if not isinstance(shape, list):
            return None
        if any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape):
            return None
        size = dtype_bytes(entry.get("dtype"))
        base_product = _product(shape)
        element_shapes = entry.get("element_shapes")
        if entry.get("type") == "tensors":
            if isinstance(element_shapes, list) and element_shapes:
                element_total = 0
                for sub in element_shapes:
                    if sub is None:
                        element_total += base_product
                    elif isinstance(sub, list) and all(
                            isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0
                            for dim in sub):
                        element_total += _product(sub)
                    else:
                        return None
            else:
                length = entry.get("length")
                count = length if isinstance(length, int) and not isinstance(length, bool) \
                    and length >= 0 else 1
                element_total = base_product * max(1, count)
            total += element_total * size
        else:
            total += base_product * size
    return total


# ---------------------------------------------------------------------------
# 候选复查
# ---------------------------------------------------------------------------
def parse_case(payload: Dict[str, Any]) -> Tuple[Optional[CaseConfig], Optional[str]]:
    try:
        return CaseConfig(**payload), None
    except Exception as exc:  # noqa: BLE001 - 结构关失败
        return None, f"{type(exc).__name__}: {exc}"


def exclude_rule_ids(target, ruleset: RuleSet) -> set:
    excluded: set = set(str(item) for item in (target.source_rule_ids or []))
    source_rule_id = target.source_rule_ids[0] if target.source_rule_ids else None
    if source_rule_id:
        try:
            source_rule = ruleset.rule(source_rule_id)
        except KeyError:
            return excluded
        excluded |= same_fact_exclusions(source_rule, ruleset.rules, ruleset)
    return excluded


def review_candidate(target, payload: Dict[str, Any], evaluator: Evaluator,
                     ruleset: RuleSet, spec) -> Review:
    case, structure_error = parse_case(payload)
    if structure_error is not None:
        return Review(passed=False, structure_error=structure_error)
    constructible = constructibility_problems(payload, spec.max_rank)
    if constructible:
        return Review(passed=False, constructible=constructible)
    byte_count = tensor_bytes(payload)
    metadata_only = byte_count is not None and byte_count > spec.byte_limit_bytes()
    evaluations = evaluator.evaluate_rules(payload)
    excluded = exclude_rule_ids(target, ruleset)
    source_rule_id = target.source_rule_ids[0] if target.source_rule_ids else None
    source_eval = evaluations.get(source_rule_id) if source_rule_id else None
    target_violated = source_eval.violated if source_eval is not None else None
    guard_results = evaluator.evaluate_texts(payload, target.guards or [])
    guard_held = all(item["ok"] is True for item in guard_results)
    collateral: List[str] = []
    unevaluable: List[str] = []
    for rule in ruleset.rules:
        if rule.rule_id in excluded or rule.rule_id == source_rule_id:
            continue
        value = evaluations.get(rule.rule_id)
        if value is None:
            unevaluable.append(rule.rule_id)
        elif value.holds is False:
            collateral.append(rule.rule_id)
        elif value.holds is None:
            unevaluable.append(rule.rule_id)
    passed = bool(target_violated is True and guard_held and not collateral)
    return Review(
        passed=passed,
        target_violated=target_violated,
        guard_held=guard_held,
        collateral=collateral,
        unevaluable=unevaluable,
        metadata_only=metadata_only,
        tensor_bytes=byte_count,
        error=source_eval.error if source_eval is not None else None,
        guards_detail=guard_results,
    )


def base_recheck(payload: Dict[str, Any], evaluator: Evaluator,
                 spec) -> Tuple[bool, List[str]]:
    """基准复查：结构、可构造性、每条规则不为假。返回 (可用, 问题列表)。"""
    problems: List[str] = []
    _case, structure_error = parse_case(payload)
    if structure_error is not None:
        return False, [f"structure: {structure_error}"]
    problems.extend(constructibility_problems(payload, spec.max_rank))
    if problems:
        return False, problems
    evaluations = evaluator.evaluate_rules(payload)
    for rule_id, value in evaluations.items():
        if value.holds is False:
            problems.append(f"rule false: {rule_id}")
    return not problems, problems
