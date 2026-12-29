# -*- coding: UTF-8 -*-
"""内容模式 × dtype 的可用性：规范矩阵 + 真实可表示性。

先按规范矩阵判断 dtype 家族允许的模式，再按 DTYPE_SPECS 数值范围与语义待定项排除不可用组合；
未确认的组合返回带原因的排除条目。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .config import SpecialSpec

PENDING_FAMILY = "pending"

REASON_MATRIX_EXCLUDED = "MATRIX_EXCLUDED"
REASON_MATRIX_PENDING = "MATRIX_PENDING"
REASON_UNKNOWN_DTYPE_FAMILY = "UNKNOWN_DTYPE_FAMILY"
REASON_SPEC_CONFLICT = "SPEC_CONFLICT"
REASON_SEMANTICS_PENDING = "SEMANTICS_PENDING"


@dataclass(frozen=True)
class ModeExclusion:
    """一个被排除的内容模式 + 身份 + 证据。"""

    mode: str
    reason: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode, "reason": self.reason, "detail": self.detail}


@dataclass(frozen=True)
class ContentApplicability:
    dtype: str
    family: Optional[str]
    pending: bool
    available: Tuple[str, ...]
    excluded: Tuple[ModeExclusion, ...]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dtype": self.dtype,
            "family": self.family,
            "pending": self.pending,
            "available": list(self.available),
            "excluded": [item.to_dict() for item in self.excluded],
            "reason": self.reason,
        }


def _dtype_bounds(dtype: str) -> Optional[Tuple[float, float]]:
    """dtype 的数值范围；无声明范围返回 None。"""
    from agent.generators.data_definition.constants import DataMatchMap

    entry = DataMatchMap.DTYPE_SPECS.get(str(dtype).lower())
    if not entry:
        return None
    low, high, _is_int = entry
    if low is None or high is None:
        return None
    return float(low), float(high)


def _matrix_modes(spec: SpecialSpec, dtype: str) -> Tuple[Optional[str], Tuple[str, ...], str]:
    """返回 (家族, 矩阵允许的模式, 基础原因)。"""
    for family, values in spec.dtype_families.items():
        if dtype in values:
            return family, spec.applicability_matrix.get(family, ()), ""
    if dtype in spec.dtype_family_pending:
        return PENDING_FAMILY, (), REASON_MATRIX_PENDING
    return None, (), REASON_UNKNOWN_DTYPE_FAMILY


def _representable(spec: SpecialSpec, dtype: str, family: Optional[str],
                   mode: str) -> Tuple[bool, str, str]:
    """矩阵允许后判真实可表示性，返回 (是否可用, 原因, 证据)。"""
    if mode in spec.value_modes:
        value = spec.value_modes[mode]
        bounds = _dtype_bounds(dtype)
        if bounds is None:
            return True, "", ""
        low, high = bounds
        if low <= float(value) <= high:
            return True, "", ""
        return (False, REASON_SPEC_CONFLICT,
                f"矩阵允许，但 {dtype} 的取值范围 [{low:g}, {high:g}] 表示不了 {value}")
    pending = spec.semantics_pending.get(family or "", ())
    if mode in pending:
        return (False, REASON_SEMANTICS_PENDING,
                f"家族 {family} 的 {mode} 语义规范未定义")
    return True, "", ""


def content_applicability(spec: SpecialSpec, dtype: Any) -> ContentApplicability:
    """dtype 可用的内容模式，顺序按 content_modes。"""
    key = str(dtype)
    family, matrix_modes, base_reason = _matrix_modes(spec, key)
    available = []
    excluded = []
    for mode in spec.content_modes:
        if mode not in matrix_modes:
            excluded.append(ModeExclusion(mode, base_reason or REASON_MATRIX_EXCLUDED,
                                          f"family={family}"))
            continue
        ok, reason, detail = _representable(spec, key, family, mode)
        if ok:
            available.append(mode)
        else:
            excluded.append(ModeExclusion(mode, reason, detail))
    return ContentApplicability(
        dtype=key,
        family=family,
        pending=base_reason == REASON_MATRIX_PENDING,
        available=tuple(available),
        excluded=tuple(excluded),
        reason=base_reason,
    )


def dtype_family(spec: SpecialSpec, dtype: Any) -> Optional[str]:
    """dtype 所属家族；矩阵未覆盖返回 pending，未知返回 None。"""
    family, _modes, _reason = _matrix_modes(spec, str(dtype))
    return family
