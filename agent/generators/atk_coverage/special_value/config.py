# -*- coding: UTF-8 -*-
"""特殊值规则配置：加载与结构校验；结构错误抛 SpecialSpecError。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .main_tensor import SELECTOR_MAX_DTYPE_COUNT

DEFAULT_SPEC_PATH = (Path(__file__).resolve().parents[2] / "configs" / "atk_special_value_v2.json")

ALLOWED_KINDS: Tuple[str, ...] = (
    "boundary_top", "boundary_bottom", "empty", "rank0", "content", "list_length",
)
ALLOWED_STANDARDS: Tuple[str, ...] = ("commercial", "ecosystem")
ALLOWED_SELECTORS: Tuple[str, ...] = (SELECTOR_MAX_DTYPE_COUNT,)
ALLOWED_POLICIES: Tuple[str, ...] = ("cross", "all", "max_ec")
# 规则种类 → 目标单元
_KIND_UNIT: Dict[str, str] = {
    "boundary_top": "dtype_x_ndim",
    "boundary_bottom": "dtype_x_ndim",
    "empty": "dtype_x_ndim",
    "rank0": "dtype",
    "content": "dtype_x_mode",
    "list_length": "dtype",
}
# 目标单元 → 允许的数量口径
_UNIT_POLICIES: Dict[str, Tuple[str, ...]] = {
    "dtype": ("all",),
    "dtype_x_ndim": ("cross", "max_ec"),
    "dtype_x_mode": ("cross", "max_ec"),
}


class SpecialSpecError(RuntimeError):
    """特殊值规则配置结构错误。"""


@dataclass(frozen=True)
class SpecialRule:
    id: str
    kind: str
    unit: str
    commercial: str
    ecosystem: str

    def policy(self, standard: str) -> str:
        return self.commercial if standard == "commercial" else self.ecosystem


@dataclass(frozen=True)
class SpecialSpec:
    version: str
    default_standard: str
    standards: Tuple[str, ...]
    main_tensor_selector: str
    byte_limit_gib: float
    top_axis_value: int
    special_axis_index: int
    other_axis_value: int
    list_length_default_max: int
    content_modes: Tuple[str, ...]
    content_expressions: Dict[str, Any]
    value_modes: Dict[str, Any]
    inf_nan_modes: Tuple[str, ...]
    semantics_pending: Dict[str, Tuple[str, ...]]
    dtype_families: Dict[str, Tuple[str, ...]]
    dtype_family_pending: Tuple[str, ...]
    applicability_matrix: Dict[str, Tuple[str, ...]]
    rules: Tuple[SpecialRule, ...]
    sha256: str
    path: Optional[str] = None

    def byte_limit_bytes(self) -> int:
        return int(float(self.byte_limit_gib) * 1024 ** 3)


# ---- 结构校验小工具 ----

def _mapping(value: Any, what: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise SpecialSpecError(f"{what} must be a mapping")
    return value


def _non_empty_str(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SpecialSpecError(f"{what} must be a non-empty string")
    return value


def _int(value: Any, what: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecialSpecError(f"{what} must be an int")
    if minimum is not None and value < minimum:
        raise SpecialSpecError(f"{what} must be >= {minimum}")
    return value


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecialSpecError(f"{what} must be a number")
    return float(value)


def _str_list(value: Any, what: str, *, allow_empty: bool = False) -> Tuple[str, ...]:
    if not isinstance(value, list):
        raise SpecialSpecError(f"{what} must be a list")
    items = tuple(_non_empty_str(item, what) for item in value)
    if not allow_empty and not items:
        raise SpecialSpecError(f"{what} must not be empty")
    if len(set(items)) != len(items):
        raise SpecialSpecError(f"{what} must not contain duplicates")
    return items


def _check_rule(raw: Any, seen_ids: set, seen_kinds: set) -> SpecialRule:
    rule = _mapping(raw, "rule")
    rule_id = _non_empty_str(rule.get("id"), "rule.id")
    if rule_id in seen_ids:
        raise SpecialSpecError(f"duplicate rule id: {rule_id}")
    seen_ids.add(rule_id)

    kind = _non_empty_str(rule.get("kind"), f"rule {rule_id}: kind")
    if kind not in ALLOWED_KINDS:
        raise SpecialSpecError(f"rule {rule_id}: unknown kind {kind}")
    if kind in seen_kinds:
        raise SpecialSpecError(f"duplicate rule kind: {kind}")
    seen_kinds.add(kind)

    unit = _non_empty_str(rule.get("unit"), f"rule {rule_id}: unit")
    if unit != _KIND_UNIT[kind]:
        raise SpecialSpecError(
            f"rule {rule_id}: kind {kind} requires unit {_KIND_UNIT[kind]}, got {unit}")

    policies = {}
    for standard in ALLOWED_STANDARDS:
        policy = _non_empty_str(rule.get(standard), f"rule {rule_id}: {standard}")
        if policy not in ALLOWED_POLICIES:
            raise SpecialSpecError(f"rule {rule_id}: unknown policy {policy}")
        if policy not in _UNIT_POLICIES[unit]:
            raise SpecialSpecError(
                f"rule {rule_id}: unit {unit} does not allow policy {policy}")
        policies[standard] = policy

    return SpecialRule(id=rule_id, kind=kind, unit=unit,
                       commercial=policies["commercial"], ecosystem=policies["ecosystem"])


def load_spec(path: Optional[str] = None) -> SpecialSpec:
    """加载并校验特殊值规则配置；任何结构错误都抛 :class:`SpecialSpecError`。"""
    spec_path = Path(path) if path else DEFAULT_SPEC_PATH
    try:
        raw_bytes = spec_path.read_bytes()
    except OSError as exc:
        raise SpecialSpecError(f"cannot read special value spec: {spec_path}: {exc}") from exc
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - 解析失败一律 fail-closed
        raise SpecialSpecError(f"special value spec is not valid JSON: {spec_path}: {exc}") from exc

    root = _mapping(raw, "spec")
    version = _non_empty_str(root.get("version"), "version")

    standards = _str_list(root.get("standards"), "standards")
    if set(standards) != set(ALLOWED_STANDARDS):
        raise SpecialSpecError(f"standards must be exactly {list(ALLOWED_STANDARDS)}")
    default_standard = _non_empty_str(root.get("default_standard"), "default_standard")
    if default_standard not in standards:
        raise SpecialSpecError(f"default_standard {default_standard} not in standards")

    selector = _non_empty_str(root.get("main_tensor_selector"), "main_tensor_selector")
    if selector not in ALLOWED_SELECTORS:
        raise SpecialSpecError(f"unknown main_tensor_selector: {selector}")

    byte_limit_gib = _number(root.get("byte_limit_gib"), "byte_limit_gib")
    if byte_limit_gib <= 0:
        raise SpecialSpecError("byte_limit_gib must be > 0")

    boundary = _mapping(root.get("boundary"), "boundary")
    top_axis_value = _int(boundary.get("top_axis_value"), "boundary.top_axis_value", minimum=1)
    special_axis_index = _int(boundary.get("special_axis_index"), "boundary.special_axis_index",
                              minimum=0)
    other_axis_value = _int(boundary.get("other_axis_value"), "boundary.other_axis_value",
                            minimum=1)
    # 下边界全 1、top 其余轴 1，配成其他值语义失真
    if other_axis_value != 1:
        raise SpecialSpecError(
            "boundary.other_axis_value must be 1")

    list_cfg = _mapping(root.get("tensorlist_length"), "tensorlist_length")
    list_length_default_max = _int(list_cfg.get("default_max"),
                                   "tensorlist_length.default_max", minimum=1)

    content_modes = _str_list(root.get("content_modes"), "content_modes")
    expressions = _mapping(root.get("content_expressions"), "content_expressions")
    if set(expressions) != set(content_modes):
        raise SpecialSpecError(
            "content_expressions must cover exactly the declared content_modes")

    # 内容模式分成两类：需要真实数值可表示性的（value_modes）与 Inf/NaN 类（inf_nan_modes）
    value_modes_raw = _mapping(root.get("value_modes"), "value_modes")
    value_modes: Dict[str, Any] = {}
    for mode, value in value_modes_raw.items():
        name = _non_empty_str(mode, "value_modes key")
        if name not in content_modes:
            raise SpecialSpecError(f"value_modes has unknown mode: {name}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SpecialSpecError(f"value_modes.{name} must be a number")
        value_modes[name] = value
    inf_nan_modes = _str_list(root.get("inf_nan_modes"), "inf_nan_modes")
    unknown_inf = set(inf_nan_modes) - set(content_modes)
    if unknown_inf:
        raise SpecialSpecError(f"inf_nan_modes has unknown modes: {sorted(unknown_inf)}")
    overlap = set(value_modes) & set(inf_nan_modes)
    if overlap:
        raise SpecialSpecError(f"modes in both value_modes and inf_nan_modes: {sorted(overlap)}")
    if set(value_modes) | set(inf_nan_modes) != set(content_modes):
        raise SpecialSpecError(
            "value_modes + inf_nan_modes must partition content_modes exactly")

    families_raw = _mapping(root.get("dtype_families"), "dtype_families")
    if not families_raw:
        raise SpecialSpecError("dtype_families must not be empty")
    dtype_families: Dict[str, Tuple[str, ...]] = {}
    seen_dtypes: set = set()
    for family, values in families_raw.items():
        family_name = _non_empty_str(family, "dtype_families key")
        items = _str_list(values, f"dtype_families.{family_name}")
        dup = seen_dtypes & set(items)
        if dup:
            raise SpecialSpecError(f"dtype {sorted(dup)} belongs to more than one family")
        seen_dtypes.update(items)
        dtype_families[family_name] = items

    dtype_family_pending = _str_list(root.get("dtype_family_pending"), "dtype_family_pending",
                                     allow_empty=True)
    pending_overlap = seen_dtypes & set(dtype_family_pending)
    if pending_overlap:
        raise SpecialSpecError(
            f"dtype {sorted(pending_overlap)} is both in dtype_families and dtype_family_pending")

    semantics_raw = _mapping(root.get("semantics_pending", {}), "semantics_pending")
    semantics_pending: Dict[str, Tuple[str, ...]] = {}
    for family, modes in semantics_raw.items():
        family_name = _non_empty_str(family, "semantics_pending key")
        if family_name not in dtype_families:
            raise SpecialSpecError(f"semantics_pending has unknown family: {family_name}")
        items = _str_list(modes, f"semantics_pending.{family_name}")
        bad = set(items) - set(inf_nan_modes)
        if bad:
            raise SpecialSpecError(
                f"semantics_pending.{family_name} must only list inf_nan_modes, got {sorted(bad)}")
        semantics_pending[family_name] = items

    matrix_raw = _mapping(root.get("applicability_matrix"), "applicability_matrix")
    if set(matrix_raw) != set(dtype_families):
        raise SpecialSpecError(
            "applicability_matrix must cover exactly the declared dtype_families")
    applicability_matrix: Dict[str, Tuple[str, ...]] = {}
    for family, modes in matrix_raw.items():
        items = _str_list(modes, f"applicability_matrix.{family}")
        unknown = set(items) - set(content_modes)
        if unknown:
            raise SpecialSpecError(
                f"applicability_matrix.{family} has unknown modes: {sorted(unknown)}")
        applicability_matrix[family] = items

    rules_raw = root.get("rules")
    if not isinstance(rules_raw, list) or not rules_raw:
        raise SpecialSpecError("rules must be a non-empty list")
    seen_ids: set = set()
    seen_kinds: set = set()
    rules = tuple(_check_rule(item, seen_ids, seen_kinds) for item in rules_raw)
    missing_kinds = set(ALLOWED_KINDS) - seen_kinds
    if missing_kinds:
        raise SpecialSpecError(f"rules missing kinds: {sorted(missing_kinds)}")

    return SpecialSpec(
        version=version,
        default_standard=default_standard,
        standards=standards,
        main_tensor_selector=selector,
        byte_limit_gib=byte_limit_gib,
        top_axis_value=top_axis_value,
        special_axis_index=special_axis_index,
        other_axis_value=other_axis_value,
        list_length_default_max=list_length_default_max,
        content_modes=content_modes,
        content_expressions=dict(expressions),
        value_modes=value_modes,
        inf_nan_modes=inf_nan_modes,
        semantics_pending=semantics_pending,
        dtype_families=dtype_families,
        dtype_family_pending=dtype_family_pending,
        applicability_matrix=applicability_matrix,
        rules=rules,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        path=str(spec_path),
    )
