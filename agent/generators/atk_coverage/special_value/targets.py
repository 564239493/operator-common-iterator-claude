# -*- coding: UTF-8 -*-
"""特殊值目标推导：按规范六条规则生成目标集，不做求解。

主体只有主 Tensor；商用 / 生态只差目标数量口径（cross / max_ec）。本模块只产出规则要求与
首选尝试，轴位置、其余轴取值、列表长度由生成阶段在算子约束下求解；不可用组合进入排除条目。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..common import constraint_exprs

from .applicability import ContentApplicability, content_applicability, dtype_family
from .config import SpecialSpec, SpecialSpecError
from .main_tensor import (
    MainTensorChoice,
    MainTensorSelection,
    select_main_tensor,
)

STATUS_PLANNED = "PLANNED"
STATUS_EXCLUDED = "EXCLUDED"
STATUS_NOT_GENERATED = "NOT_GENERATED"

KIND_BOUNDARY_TOP = "boundary_top"
KIND_BOUNDARY_BOTTOM = "boundary_bottom"
KIND_EMPTY = "empty"
KIND_RANK0 = "rank0"
KIND_CONTENT = "content"
KIND_LIST_LENGTH = "list_length"

REASON_RANK0_NOT_DECLARED = "RANK0_NOT_DECLARED"
REASON_NDIM_DOMAIN_EMPTY = "NDIM_DOMAIN_EMPTY"
REASON_DTYPE_DOMAIN_EMPTY = "DTYPE_DOMAIN_EMPTY"
REASON_MAIN_TENSOR_NOT_LIST = "MAIN_TENSOR_NOT_LIST"
REASON_EC_COVERAGE_FIRST = "EC_COVERAGE_FIRST"
REASON_LENGTH_PENDING_SOLVE = "LENGTH_PENDING_SOLVE"


@dataclass
class SpecialTarget:
    """一条原子目标：规则 × 主 Tensor × dtype ×（ndim / 内容模式）。

    规则完全决定取值的（bottom 全 1、rank0 空 shape）直接写 shape；其余写
    rule_requirement / preferred / needs_solve，由生成阶段求解。
    """

    target_id: str
    rule_id: str
    kind: str
    main_tensor: str
    dtype: str
    dtype_family: Optional[str] = None
    ndim: Optional[int] = None
    mode: Optional[str] = None
    shape: Optional[List[int]] = None
    length: Optional[int] = None
    content: Any = None
    status: str = STATUS_PLANNED
    reason: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_id": self.target_id,
            "rule_id": self.rule_id,
            "kind": self.kind,
            "main_tensor": self.main_tensor,
            "dtype": self.dtype,
            "dtype_family": self.dtype_family,
            "ndim": self.ndim,
            "mode": self.mode,
            "shape": list(self.shape) if self.shape is not None else None,
            "length": self.length,
            "content": self.content,
            "status": self.status,
            "reason": self.reason,
            "extra": dict(self.extra),
        }


@dataclass
class TargetSet:
    """一次推导的完整结果：目标集 + 排除条目 + 未生成 + 过程记录。"""

    standard: str
    spec_version: str
    spec_sha256: str
    main_tensor: Optional[MainTensorChoice]
    dtype_domain: Tuple[str, ...] = ()
    ndim_domain: Tuple[int, ...] = ()
    rank0_declared: bool = False
    targets: List[SpecialTarget] = field(default_factory=list)
    excluded: List[SpecialTarget] = field(default_factory=list)
    not_generated: List[SpecialTarget] = field(default_factory=list)
    notes: List[Dict[str, Any]] = field(default_factory=list)

    def counts(self) -> Dict[str, Any]:
        by_rule: Dict[str, int] = {}
        for item in self.targets:
            by_rule[item.rule_id] = by_rule.get(item.rule_id, 0) + 1
        return {
            "planned": len(self.targets),
            "excluded": len(self.excluded),
            "not_generated": len(self.not_generated),
            "by_rule": by_rule,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "standard": self.standard,
            "spec_version": self.spec_version,
            "spec_sha256": self.spec_sha256,
            "main_tensor": self.main_tensor.to_dict() if self.main_tensor else None,
            "domains": {
                "dtype": list(self.dtype_domain),
                "ndim": list(self.ndim_domain),
                "rank0_declared": self.rank0_declared,
            },
            "targets": [item.to_dict() for item in self.targets],
            "excluded": [item.to_dict() for item in self.excluded],
            "not_generated": [item.to_dict() for item in self.not_generated],
            "notes": [dict(note) for note in self.notes],
            "counts": self.counts(),
        }


# ---- 推导 ----

def derive_targets(spec: SpecialSpec, subjects: Any, *, standard: Optional[str] = None,
                   effective_rule: Any = None,
                   main: Optional[MainTensorChoice] = None) -> TargetSet:
    """推导目标集。只用声明域，不做可行性探测裁剪；不可构造的目标登记豁免或 GAP。"""
    std = standard or spec.default_standard
    if std not in spec.standards:
        raise SpecialSpecError(f"unknown standard: {std!r}")

    selection: Optional[MainTensorSelection] = None
    choice = main
    if choice is None:
        selection = select_main_tensor(subjects, selector=spec.main_tensor_selector)
        choice = selection.choice

    result = TargetSet(standard=std, spec_version=spec.version, spec_sha256=spec.sha256,
                       main_tensor=choice)
    if choice is None:
        assert selection is not None
        result.notes.append({
            "kind": "main_tensor",
            "reason": selection.reason,
            "candidates": list(selection.candidates),
        })
        return result

    dtypes = _unique_str(choice.dtype_values)
    ndims = tuple(sorted({
        int(dim) for dim in choice.dimension_values
        if isinstance(dim, int) and not isinstance(dim, bool) and dim >= 1
    }))
    rank0_declared = any(
        isinstance(dim, int) and not isinstance(dim, bool) and dim == 0
        for dim in choice.dimension_values
    )
    result.dtype_domain = dtypes
    result.ndim_domain = ndims
    result.rank0_declared = rank0_declared

    list_scope = bool(choice.is_list_tensor)
    min_ndim = ndims[0] if ndims else None

    for rule in spec.rules:
        policy = rule.policy(std)
        kind = rule.kind
        if kind in (KIND_BOUNDARY_TOP, KIND_BOUNDARY_BOTTOM, KIND_EMPTY):
            _plan_boundary(result, spec, rule, policy, choice, dtypes, ndims, list_scope)
        elif kind == KIND_RANK0:
            _plan_rank0(result, spec, rule, choice, dtypes, rank0_declared, list_scope)
        elif kind == KIND_CONTENT:
            _plan_content(result, spec, rule, policy, choice, dtypes, ndims, rank0_declared,
                          list_scope)
        elif kind == KIND_LIST_LENGTH:
            _plan_list_length(result, spec, rule, choice, dtypes, min_ndim, effective_rule)
        else:  # pragma: no cover - 配置校验已挡住
            raise SpecialSpecError(f"unsupported rule kind: {kind}")
    return result


# ---- 各规则 ----

def _plan_boundary(result: TargetSet, spec: SpecialSpec, rule: Any, policy: str,
                   choice: MainTensorChoice, dtypes: Tuple[str, ...],
                   ndims: Tuple[int, ...], list_scope: bool) -> None:
    if not dtypes:
        result.notes.append({"kind": "rule", "rule_id": rule.id,
                             "reason": REASON_DTYPE_DOMAIN_EMPTY})
        return
    if not ndims:
        result.notes.append({"kind": "rule", "rule_id": rule.id,
                             "reason": REASON_NDIM_DOMAIN_EMPTY})
        return
    requirement = _boundary_requirement(spec, rule.kind)
    for dtype, ndim in _dtype_ndim_cells(dtypes, ndims, policy):
        preferred = _boundary_preferred(spec, rule.kind, ndim)
        shape = list(preferred["shape"]) if rule.kind == KIND_BOUNDARY_BOTTOM else None
        result.targets.append(SpecialTarget(
            target_id=_target_id(rule.id, choice.name, dtype, ndim=ndim),
            rule_id=rule.id,
            kind=rule.kind,
            main_tensor=choice.name,
            dtype=dtype,
            dtype_family=dtype_family(spec, dtype),
            ndim=ndim,
            shape=shape,
            extra={
                "element_scope": list_scope,
                "rule_requirement": dict(requirement),
                "preferred": preferred,
                "needs_solve": rule.kind != KIND_BOUNDARY_BOTTOM,
            },
        ))


def _plan_rank0(result: TargetSet, spec: SpecialSpec, rule: Any, choice: MainTensorChoice,
                dtypes: Tuple[str, ...], rank0_declared: bool, list_scope: bool) -> None:
    if not dtypes:
        result.notes.append({"kind": "rule", "rule_id": rule.id,
                             "reason": REASON_DTYPE_DOMAIN_EMPTY})
        return
    for dtype in dtypes:
        target = SpecialTarget(
            target_id=_target_id(rule.id, choice.name, dtype, ndim=0),
            rule_id=rule.id,
            kind=rule.kind,
            main_tensor=choice.name,
            dtype=dtype,
            dtype_family=dtype_family(spec, dtype),
            ndim=0,
            shape=[],
            extra={
                "element_scope": list_scope,
                "rule_requirement": {"kind": "rank0", "shape": []},
                "preferred": {"ndim": 0, "shape": []},
                "needs_solve": False,
            },
        )
        if rank0_declared:
            result.targets.append(target)
        else:
            # DSL 未声明 0 维合法时不生成该目标
            target.status = STATUS_NOT_GENERATED
            target.reason = REASON_RANK0_NOT_DECLARED
            result.not_generated.append(target)


def _plan_content(result: TargetSet, spec: SpecialSpec, rule: Any, policy: str,
                  choice: MainTensorChoice, dtypes: Tuple[str, ...],
                  ndims: Tuple[int, ...], rank0_declared: bool, list_scope: bool) -> None:
    if not dtypes:
        result.notes.append({"kind": "rule", "rule_id": rule.id,
                             "reason": REASON_DTYPE_DOMAIN_EMPTY})
        return

    apps: Dict[str, ContentApplicability] = {
        dtype: content_applicability(spec, dtype) for dtype in dtypes
    }
    # 排除条目：矩阵拒绝 / 缺矩阵 / 不可表示 / 语义未定
    for dtype in dtypes:
        app = apps[dtype]
        for item in app.excluded:
            result.excluded.append(SpecialTarget(
                target_id=_target_id(rule.id, choice.name, dtype, mode=item.mode),
                rule_id=rule.id,
                kind=rule.kind,
                main_tensor=choice.name,
                dtype=dtype,
                dtype_family=app.family,
                mode=item.mode,
                status=STATUS_EXCLUDED,
                reason=item.reason,
                extra={"matrix_family": app.family, "matrix_pending": app.pending,
                       "detail": item.detail},
            ))

    # 内容目标取最小正 rank；只有 0 维合法时取 0 维
    content_ndim: Optional[int] = ndims[0] if ndims else (0 if rank0_declared else None)
    if content_ndim is None:
        for dtype in dtypes:
            result.not_generated.append(SpecialTarget(
                target_id=_target_id(rule.id, choice.name, dtype),
                rule_id=rule.id,
                kind=rule.kind,
                main_tensor=choice.name,
                dtype=dtype,
                dtype_family=apps[dtype].family,
                status=STATUS_NOT_GENERATED,
                reason=REASON_NDIM_DOMAIN_EMPTY,
                extra={"element_scope": list_scope},
            ))
        return

    if policy == "cross":
        cells = [(dtype, mode) for dtype in dtypes for mode in apps[dtype].available]
        union = ()
    else:
        cells, union = _ec_content_cells(spec, dtypes, apps)
        # 公式值按规范 max(|D|, 7)；异构矩阵下按覆盖优先生成实际条数
        formula = max(len(dtypes), len(spec.content_modes))
        if len(cells) != formula:
            result.notes.append({
                "kind": "ec_count_mismatch",
                "rule_id": rule.id,
                "formula": formula,
                "achieved": len(cells),
                "available_mode_union": len(union),
                "reason": REASON_EC_COVERAGE_FIRST,
            })

    for dtype in dtypes:
        if not apps[dtype].available:
            result.notes.append({
                "kind": "dtype_without_modes",
                "rule_id": rule.id,
                "dtype": dtype,
                "reason": apps[dtype].reason or "NO_AVAILABLE_MODE",
            })

    preferred: Dict[str, Any] = {"ndim": content_ndim,
                                "shape": [spec.other_axis_value] * content_ndim}
    for dtype, mode in cells:
        app = apps[dtype]
        result.targets.append(SpecialTarget(
            target_id=_target_id(rule.id, choice.name, dtype, mode=mode),
            rule_id=rule.id,
            kind=rule.kind,
            main_tensor=choice.name,
            dtype=dtype,
            dtype_family=app.family,
            mode=mode,
            content=spec.content_expressions.get(mode),
            extra={
                "element_scope": list_scope,
                "rule_requirement": {"kind": "content", "mode": mode,
                                     "fill": "whole_tensor"},
                "preferred": dict(preferred),
                "needs_solve": True,
                "matrix_family": app.family,
                "matrix_pending": app.pending,
            },
        ))


def _plan_list_length(result: TargetSet, spec: SpecialSpec, rule: Any,
                      choice: MainTensorChoice, dtypes: Tuple[str, ...],
                      min_ndim: Optional[int], effective_rule: Any) -> None:
    if not choice.is_list_tensor:
        result.notes.append({"kind": "rule", "rule_id": rule.id,
                             "reason": REASON_MAIN_TENSOR_NOT_LIST})
        return
    if not dtypes:
        result.notes.append({"kind": "rule", "rule_id": rule.id,
                             "reason": REASON_DTYPE_DOMAIN_EMPTY})
        return
    if min_ndim is None:
        for dtype in dtypes:
            result.not_generated.append(SpecialTarget(
                target_id=_target_id(rule.id, choice.name, dtype),
                rule_id=rule.id,
                kind=rule.kind,
                main_tensor=choice.name,
                dtype=dtype,
                dtype_family=dtype_family(spec, dtype),
                status=STATUS_NOT_GENERATED,
                reason=REASON_NDIM_DOMAIN_EMPTY,
                extra={"element_scope": True},
            ))
        return

    candidate, source = _resolve_list_length_candidate(spec, effective_rule, choice.name)
    result.notes.append({
        "kind": "length_candidate",
        "rule_id": rule.id,
        "candidate": candidate,
        "source": source,
        "reason": REASON_LENGTH_PENDING_SOLVE,
    })
    preferred = {"ndim": min_ndim, "shape": [spec.other_axis_value] * min_ndim}
    for dtype in dtypes:
        result.targets.append(SpecialTarget(
            target_id=_target_id(rule.id, choice.name, dtype),
            rule_id=rule.id,
            kind=rule.kind,
            main_tensor=choice.name,
            dtype=dtype,
            dtype_family=dtype_family(spec, dtype),
            extra={
                "element_scope": True,
                "rule_requirement": {"kind": "list_length", "length": "max_feasible"},
                "preferred": dict(preferred),
                "length_upper_candidate": candidate,
                "length_candidate_source": source,
                "needs_solve": True,
            },
        ))


# ---- 辅助 ----

def _unique_str(values: Sequence[Any]) -> Tuple[str, ...]:
    out: List[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value)
        if text not in out:
            out.append(text)
    return tuple(out)


def _target_id(rule_id: str, main_tensor: str, dtype: str, *, ndim: Optional[int] = None,
               mode: Optional[str] = None) -> str:
    parts = [rule_id, main_tensor, dtype]
    if ndim is not None:
        parts.append(f"ndim={ndim}")
    if mode is not None:
        parts.append(f"mode={mode}")
    return "|".join(parts)


def _boundary_requirement(spec: SpecialSpec, kind: str) -> Dict[str, Any]:
    """规则本身要求什么（硬约束）；轴位置与其余轴取值不在这里。"""
    if kind == KIND_BOUNDARY_TOP:
        # top：某个轴撑到最大长度，其余轴为 1
        return {"kind": "top", "axis": "any", "axis_value": spec.top_axis_value,
                "other_axes": spec.other_axis_value}
    if kind == KIND_EMPTY:
        # empty：某个轴为 0，其余轴交给求解
        return {"kind": "empty", "axis": "any", "axis_value": 0, "other_axes": None}
    return {"kind": "bottom", "all_axes": spec.other_axis_value}


def _boundary_preferred(spec: SpecialSpec, kind: str, ndim: int) -> Dict[str, Any]:
    """首选尝试：0 轴承载、其余轴 1；不可行时由生成阶段换轴 / 换值。"""
    if ndim < 1:
        raise SpecialSpecError(f"boundary target needs ndim >= 1, got {ndim}")
    if kind == KIND_BOUNDARY_BOTTOM:
        return {"shape": [spec.other_axis_value] * ndim}
    if spec.special_axis_index >= ndim:
        raise SpecialSpecError(
            f"boundary.special_axis_index {spec.special_axis_index} >= ndim {ndim}")
    shape = [spec.other_axis_value] * ndim
    shape[spec.special_axis_index] = (spec.top_axis_value if kind == KIND_BOUNDARY_TOP else 0)
    return {"axis_index": spec.special_axis_index, "shape": shape}


def _dtype_ndim_cells(dtypes: Tuple[str, ...], ndims: Tuple[int, ...],
                      policy: str) -> List[Tuple[str, int]]:
    if policy == "cross":
        return [(dtype, ndim) for dtype in dtypes for ndim in ndims]
    if policy == "max_ec":
        # max(|D|, |R|) 条轮转配对，保证每个 dtype、每个 ndim 至少出现一次
        count = max(len(dtypes), len(ndims))
        return [(dtypes[i % len(dtypes)], ndims[i % len(ndims)]) for i in range(count)]
    raise SpecialSpecError(f"unsupported policy for dtype_x_ndim: {policy}")


def _mode_union(spec: SpecialSpec, dtypes: Tuple[str, ...],
                apps: Dict[str, ContentApplicability]) -> Tuple[str, ...]:
    return tuple(mode for mode in spec.content_modes
                 if any(mode in apps[dtype].available for dtype in dtypes))


def _ec_content_cells(spec: SpecialSpec, dtypes: Tuple[str, ...],
                      apps: Dict[str, ContentApplicability]
                      ) -> Tuple[List[Tuple[str, str]], Tuple[str, ...]]:
    """生态口径内容目标：覆盖优先，每个 dtype 与可用模式至少一条；返回 (cells, union)。"""
    union = _mode_union(spec, dtypes, apps)
    cells: List[Tuple[str, str]] = []
    dtype_counts = {dtype: 0 for dtype in dtypes}
    used_dtypes: set = set()

    for mode in union:
        supporters = [dtype for dtype in dtypes if mode in apps[dtype].available]
        if not supporters:
            continue
        pick = min(supporters, key=lambda dtype: (
            dtype in used_dtypes, dtype_counts[dtype], dtypes.index(dtype)))
        cells.append((pick, mode))
        dtype_counts[pick] += 1
        used_dtypes.add(pick)

    for dtype in dtypes:
        if dtype in used_dtypes:
            continue
        modes = apps[dtype].available
        if not modes:
            continue
        mode = min(modes, key=spec.content_modes.index)
        cells.append((dtype, mode))
        used_dtypes.add(dtype)
    return cells, union


def _resolve_list_length_candidate(spec: SpecialSpec, effective_rule: Any,
                                   param_name: str) -> Tuple[int, str]:
    """列表长度候选上界（非最终长度）：array_length > 约束文本 len(p) <= N > 配置默认。"""
    if effective_rule is None:
        return spec.list_length_default_max, "default"
    from agent.generators.param_constraint_solve.length_bounds import (
        parse_array_length_upper,
        resolve_length_upper,
    )

    inputs = getattr(effective_rule, "inputs", None) or {}
    attrs = inputs.get(param_name)
    raw = getattr(attrs, "array_length", None) if attrs is not None else None
    exprs = constraint_exprs(effective_rule)
    try:
        bound = resolve_length_upper(param_name, raw, exprs)
    except Exception:  # noqa: BLE001 - 推不出就按"文档未给"处理
        return spec.list_length_default_max, "default_after_error"
    if bound is None:
        return spec.list_length_default_max, "default"
    source = "array_length" if parse_array_length_upper(raw) is not None else "expr"
    return int(bound), source
