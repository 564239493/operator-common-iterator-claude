# -*- coding: UTF-8 -*-
"""INVALID 规则配置的加载与结构校验；配置有缺项或前后不一致时直接报错。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..common import normalize_dtype

DEFAULT_SPEC_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "atk_invalid_v2.json"
)

# 九类规则的 (id, code)；配置必须恰好是这九条。
EXPECTED_RULES: Tuple[Tuple[str, str], ...] = (
    ("null_ptr", "E0"),
    ("required_absence", "E0b"),
    ("unsupported_dtype", "E1"),
    ("unsupported_shape_value", "E2"),
    ("unsupported_ndim", "E3"),
    ("unsupported_format", "E4"),
    ("tensor_dtype_violation", "E5"),
    ("tensor_shape_violation", "E6"),
    ("unsupported_enum_value", "E7"),
)


class InvalidSpecError(RuntimeError):
    """INVALID 规则配置结构错误。"""


@dataclass(frozen=True)
class InvalidRule:
    id: str
    code: str


@dataclass(frozen=True)
class InvalidSpec:
    version: str
    rules: Tuple[InvalidRule, ...]
    dtype_universe: Tuple[str, ...]
    format_universe: Tuple[str, ...]
    small_enum_dtypes: Tuple[str, ...]
    enum_fallback_values: Tuple[Any, ...]
    enum_large_max_candidates: int
    enum_string_suffix: str
    search_window: int
    max_rank: int
    byte_limit_gib: float
    base_pool_max: int
    default_data_range: Dict[str, Any]
    sha256: str
    path: Optional[str] = None

    def byte_limit_bytes(self) -> int:
        return int(float(self.byte_limit_gib) * 1024 ** 3)


def _mapping(value: Any, what: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidSpecError(f"{what} must be a mapping")
    return value


def _non_empty_str(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidSpecError(f"{what} must be a non-empty string")
    return value


def _int(value: Any, what: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidSpecError(f"{what} must be an int")
    if minimum is not None and value < minimum:
        raise InvalidSpecError(f"{what} must be >= {minimum}")
    return value


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidSpecError(f"{what} must be a number")
    return float(value)


def _str_list(value: Any, what: str, *, allow_empty: bool = False) -> Tuple[str, ...]:
    if not isinstance(value, list):
        raise InvalidSpecError(f"{what} must be a list")
    items = tuple(_non_empty_str(item, what) for item in value)
    if not allow_empty and not items:
        raise InvalidSpecError(f"{what} must not be empty")
    if len(set(items)) != len(items):
        raise InvalidSpecError(f"{what} must not contain duplicates")
    return items


def _solver_dtype_universe() -> Tuple[str, ...]:
    """TYPE_CONFIG 键按项目规范 dtype 名归一、去重后的有序元组。"""
    from agent.generators.param_constraint_solve.param_var_definition import TYPE_CONFIG

    ordered: list[str] = []
    for raw in TYPE_CONFIG:
        canonical = str(normalize_dtype(raw, "tensor"))
        if canonical and canonical not in ordered:
            ordered.append(canonical)
    return tuple(ordered)


def _normal_rule11_formats() -> Tuple[str, ...]:
    """正常用例规则 11 的 format 取值集合；读不到就返回空，不做这项比对。"""
    path = Path(__file__).resolve().parents[2] / "configs" / "atk_coverage_v2.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return ()
    for rule in raw.get("rules") or []:
        if isinstance(rule, dict) and rule.get("id") == "tensor_format.v1":
            weights = rule.get("weights")
            if isinstance(weights, dict) and weights:
                return tuple(str(key) for key in weights)
    return ()


def load_spec(path: Optional[str] = None) -> InvalidSpec:
    """加载并校验 INVALID 规则配置；任何结构/覆盖错误都抛 InvalidSpecError。"""
    spec_path = Path(path) if path else DEFAULT_SPEC_PATH
    try:
        raw_bytes = spec_path.read_bytes()
    except OSError as exc:
        raise InvalidSpecError(f"cannot read invalid spec: {spec_path}: {exc}") from exc
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise InvalidSpecError(f"invalid spec is not valid JSON: {spec_path}: {exc}") from exc

    root = _mapping(raw, "spec")
    version = _non_empty_str(root.get("version"), "version")

    rules_raw = root.get("rules")
    if not isinstance(rules_raw, list) or not rules_raw:
        raise InvalidSpecError("rules must be a non-empty list")
    rules: list[InvalidRule] = []
    seen_ids: set = set()
    seen_codes: set = set()
    for index, item in enumerate(rules_raw):
        entry = _mapping(item, f"rules[{index}]")
        rule_id = _non_empty_str(entry.get("id"), f"rules[{index}].id")
        code = _non_empty_str(entry.get("code"), f"rules[{index}].code")
        if rule_id in seen_ids or code in seen_codes:
            raise InvalidSpecError(f"duplicate invalid rule id/code: {rule_id}/{code}")
        seen_ids.add(rule_id)
        seen_codes.add(code)
        rules.append(InvalidRule(id=rule_id, code=code))
    expected = set(EXPECTED_RULES)
    actual = {(rule.id, rule.code) for rule in rules}
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise InvalidSpecError(
            f"rules must cover the nine spec rules exactly; missing={missing}, extra={extra}")
    order_codes = tuple(rule.code for rule in rules)
    if order_codes != tuple(code for _rule_id, code in EXPECTED_RULES):
        raise InvalidSpecError("rules must follow E0,E0b,E1..E7 order")

    dtype_universe = _str_list(root.get("dtype_universe"), "dtype_universe")
    solver_universe = _solver_dtype_universe()
    if set(dtype_universe) != set(solver_universe):
        missing = sorted(set(solver_universe) - set(dtype_universe))
        extra = sorted(set(dtype_universe) - set(solver_universe))
        raise InvalidSpecError(
            "dtype_universe must equal TYPE_CONFIG normalized/deduplicated; "
            f"missing={missing}, extra={extra}")
    if len(dtype_universe) != len(set(dtype_universe)):
        raise InvalidSpecError("dtype_universe must be deduplicated")

    format_universe = _str_list(root.get("format_universe"), "format_universe")
    normal_formats = _normal_rule11_formats()
    if normal_formats and set(format_universe) != set(normal_formats):
        missing = sorted(set(normal_formats) - set(format_universe))
        extra = sorted(set(format_universe) - set(normal_formats))
        raise InvalidSpecError(
            "format_universe must equal rule 11 formats; "
            f"missing={missing}, extra={extra}")

    enum_raw = _mapping(root.get("enum"), "enum")
    small = _str_list(enum_raw.get("small_dtypes"), "enum.small_dtypes")
    unknown_small = sorted(set(small) - set(dtype_universe))
    if unknown_small:
        raise InvalidSpecError(
            f"enum.small_dtypes contains dtypes outside dtype_universe: {unknown_small}")
    fallback_raw = enum_raw.get("fallback_values")
    if not isinstance(fallback_raw, list) or not fallback_raw:
        raise InvalidSpecError("enum.fallback_values must be a non-empty list")
    fallback: list[Any] = []
    for value in fallback_raw:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise InvalidSpecError(
                f"enum.fallback_values entries must be numbers or strings: {value!r}")
        fallback.append(value)
    large_max = _int(enum_raw.get("large_max_candidates"),
                     "enum.large_max_candidates", minimum=1)
    suffix = _non_empty_str(enum_raw.get("string_suffix"), "enum.string_suffix")

    search_window = _int(root.get("search_window", 64), "search_window", minimum=0)
    max_rank = _int(root.get("max_rank", 16), "max_rank", minimum=1)
    byte_limit_gib = _number(root.get("byte_limit_gib"), "byte_limit_gib")
    if byte_limit_gib <= 0:
        raise InvalidSpecError("byte_limit_gib must be > 0")
    base_pool_max = _int(root.get("base_pool_max", 200), "base_pool_max", minimum=1)

    ranges_raw = _mapping(root.get("default_data_range"), "default_data_range")
    ranges: Dict[str, Any] = {}
    for dtype, value in ranges_raw.items():
        name = _non_empty_str(dtype, "default_data_range key")
        if value is None:
            raise InvalidSpecError(f"default_data_range.{name} must not be null")
        if isinstance(value, (list, tuple)):
            if not value:
                raise InvalidSpecError(f"default_data_range.{name} must not be empty")
            for item in value:
                if isinstance(item, (int, float, str)):
                    continue
                raise InvalidSpecError(
                    f"default_data_range.{name} entries must be numbers or strings")
        elif not isinstance(value, (int, float, str)):
            raise InvalidSpecError(
                f"default_data_range.{name} must be a number, string or list")
        ranges[name] = value
    missing_ranges = sorted(set(dtype_universe) - set(ranges))
    extra_ranges = sorted(set(ranges) - set(dtype_universe))
    if missing_ranges or extra_ranges:
        raise InvalidSpecError(
            "default_data_range must cover dtype_universe exactly; "
            f"missing={missing_ranges}, extra={extra_ranges}")

    return InvalidSpec(
        version=version,
        rules=tuple(rules),
        dtype_universe=dtype_universe,
        format_universe=format_universe,
        small_enum_dtypes=small,
        enum_fallback_values=tuple(fallback),
        enum_large_max_candidates=large_max,
        enum_string_suffix=suffix,
        search_window=search_window,
        max_rank=max_rank,
        byte_limit_gib=byte_limit_gib,
        base_pool_max=base_pool_max,
        default_data_range=ranges,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        path=str(spec_path),
    )
