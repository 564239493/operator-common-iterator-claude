# -*- coding: UTF-8 -*-
"""INVALID 目标推导：规则 × 被破坏对象。"""
from __future__ import annotations

import ast
import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..common import build_subject_index
from .candidates import (
    boundaries,
    constraint_violable,
    dtype_complement,
    enum_candidates,
    expand_all,
    filter_representable,
    format_complement,
    ndim_candidates,
    parse_axis_constraints,
)
from .config import InvalidSpec
from .rules import RuleSet, attribute_refs, build_rules, referenced_name_ids

SLOT_PLANNED = "PLANNED"
SLOT_EXCLUDED = "EXCLUDED"
TARGET_PLANNED = "PLANNED"


@dataclass
class Slot:
    slot_id: str
    candidate: Any
    status: str = SLOT_PLANNED
    reason: str = ""
    axis: Optional[int] = None
    boundary: Any = None
    synth: Optional[str] = None
    case_id: Optional[int] = None
    metadata_only: bool = False
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    unevaluable: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "candidate": self.candidate,
            "status": self.status,
            "reason": self.reason,
            "axis": self.axis,
            "boundary": self.boundary,
            "synth": self.synth,
            "case_id": self.case_id,
            "metadata_only": self.metadata_only,
            "attempts": list(self.attempts),
            "unevaluable": list(self.unevaluable),
        }


@dataclass
class InvalidTarget:
    target_id: str
    rule_id: str
    code: str
    param: Optional[str] = None
    axis: Optional[int] = None
    constraint: str = ""
    atom_rule_id: Optional[str] = None
    source_rule_ids: List[str] = field(default_factory=list)
    guards: List[str] = field(default_factory=list)
    guard_candidates: List[str] = field(default_factory=list)
    slots: List[Slot] = field(default_factory=list)
    status: str = TARGET_PLANNED
    reason: str = ""
    base_case_id: Optional[int] = None
    base_reused: bool = False
    operands: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_id": self.target_id,
            "rule_id": self.rule_id,
            "code": self.code,
            "param": self.param,
            "axis": self.axis,
            "constraint": self.constraint,
            "atom_rule_id": self.atom_rule_id,
            "source_rule_ids": list(self.source_rule_ids),
            "guards": list(self.guards),
            "guard_candidates": list(self.guard_candidates),
            "slots": [slot.to_dict() for slot in self.slots],
            "status": self.status,
            "reason": self.reason,
            "base_case_id": self.base_case_id,
            "base_reused": self.base_reused,
            "operands": list(self.operands),
            "extra": dict(self.extra),
        }


@dataclass
class TargetSet:
    spec_version: str
    spec_sha256: str
    platform: Optional[str]
    standard: str
    operator_name: str
    targets: List[InvalidTarget] = field(default_factory=list)
    not_applicable: List[Dict[str, Any]] = field(default_factory=list)
    excluded: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[Dict[str, Any]] = field(default_factory=list)


def _na_entry(rule_id: str, code: str, param: Optional[str], reason: str,
              **extra: Any) -> Dict[str, Any]:
    entry = {
        "rule_id": rule_id,
        "code": code,
        "param": param,
        "reason": reason,
    }
    entry.update(extra)
    return entry


def _when_guards(ruleset: RuleSet, param: str) -> List[str]:
    """所有引用了该枚举参数取值的守卫（E7 的 when）。"""
    texts: List[str] = []
    for rule in ruleset.rules:
        if rule.kind != "atom" or rule.atom is None:
            continue
        for text, node in zip(rule.atom.guards, rule.atom.guard_nodes):
            names = referenced_name_ids(node)
            mapped = {ruleset.real_param_name(name) for name in names}
            if param in mapped and text not in texts:
                texts.append(text)
    return texts


def _relation_for_atom(rule, ruleset: RuleSet) -> Tuple[Optional[str], List[str]]:
    """判断原子结论是不是跨 Tensor dtype/shape 关系；返回 (E5/E6/None, 操作数)。"""
    atom = getattr(rule, "atom", None)
    if atom is None or atom.conclusion_node is None:
        return None, []
    tensor_order = [
        name for name, info in ruleset.subjects.params.items()
        if info.atk_type in ("tensor", "tensors")
    ]
    tensor_set = set(tensor_order)
    dtype_names = {
        ruleset.real_param_name(name)
        for name in attribute_refs(atom.conclusion_node, "dtype")
    } & tensor_set
    shape_names = {
        ruleset.real_param_name(name)
        for name in attribute_refs(atom.conclusion_node, "shape")
    } & tensor_set
    if len(dtype_names) >= 2:
        return "E5", [name for name in tensor_order if name in dtype_names]
    if len(shape_names) >= 2:
        return "E6", [name for name in tensor_order if name in shape_names]
    return None, []


def _is_not_none_of(node: Any, param: str, ruleset: RuleSet) -> bool:
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 \
            or len(node.comparators) != 1:
        return False
    if not isinstance(node.ops[0], ast.IsNot):
        return False
    left, right = node.left, node.comparators[0]
    return (
        isinstance(left, ast.Name)
        and ruleset.real_param_name(left.id) == param
        and isinstance(right, ast.Constant)
        and right.value is None
    )


def derive_targets(effective, spec: InvalidSpec, *, standard: str = "commercial",
                   platform: Optional[str] = None,
                   ruleset: Optional[RuleSet] = None) -> TargetSet:
    """从 effective（声明域）推导目标集；不分配基准、不生成候选用例。"""
    ruleset = ruleset or build_rules(effective)
    result = TargetSet(
        spec_version=spec.version,
        spec_sha256=spec.sha256,
        platform=platform,
        standard=standard,
        operator_name=str(getattr(effective, "operator_name", "") or ""),
    )
    result.notes.extend(ruleset.notes)
    subjects = ruleset.subjects
    tensors = [
        info for info in subjects.params.values()
        if info.atk_type in ("tensor", "tensors")
    ]
    relations = []
    for rule in ruleset.rules:
        if rule.kind != "atom":
            continue
        relation_code, operands = _relation_for_atom(rule, ruleset)
        if relation_code is not None:
            relations.append((relation_code, operands, rule))

    for rule_spec in spec.rules:
        rule_id, code = rule_spec.id, rule_spec.code
        if code == "E0":
            for info in tensors:
                if not info.is_optional:
                    continue
                source_rule = None
                for rule in ruleset.rules:
                    if rule.kind != "atom" or rule.atom is None:
                        continue
                    if _is_not_none_of(rule.atom.conclusion_node, info.name, ruleset):
                        source_rule = rule
                        break
                if source_rule is None or source_rule.atom is None:
                    continue
                result.targets.append(InvalidTarget(
                    target_id=f"E0:{info.name}",
                    rule_id=rule_id,
                    code=code,
                    param=info.name,
                    constraint=source_rule.atom.conclusion,
                    atom_rule_id=source_rule.rule_id,
                    source_rule_ids=[source_rule.rule_id],
                    guards=list(source_rule.atom.guards),
                    slots=[Slot(slot_id=f"E0:{info.name}:omit", candidate="omit")],
                    extra={
                        "is_output": info.origin == "output",
                        "presence_rule": source_rule.atom.conclusion,
                    },
                ))
        elif code == "E0b":
            for info in tensors:
                if info.is_optional:
                    continue
                presence = ruleset.card_rule(info.name, "presence")
                if presence is None:
                    continue
                if presence.must_be_null:
                    result.excluded.append(_na_entry(
                        rule_id, code, info.name, "NULLPTR_ONLY",
                        constraint=presence.expr,
                    ))
                    continue
                if presence.expr != f"{info.name} is not None":
                    continue
                result.targets.append(InvalidTarget(
                    target_id=f"E0b:{info.name}",
                    rule_id=rule_id,
                    code=code,
                    param=info.name,
                    constraint=presence.expr,
                    source_rule_ids=[presence.rule_id],
                    slots=[Slot(slot_id=f"E0b:{info.name}:omit", candidate="omit")],
                    extra={
                        "is_output": info.origin == "output",
                        "presence_rule": presence.expr,
                    },
                ))
        elif code == "E1":
            for info in tensors:
                if not info.dtype_values:
                    continue
                complement = dtype_complement(info.dtype_values, spec)
                if not complement:
                    result.not_applicable.append(_na_entry(
                        rule_id, code, info.name, "DTYPE_COMPLEMENT_EMPTY",
                        declared=list(info.dtype_values)))
                    continue
                source = ruleset.card_rule(info.name, "dtype")
                if source is None:
                    result.notes.append({
                        "kind": "target_source_missing",
                        "rule_id": rule_id,
                        "param": info.name,
                        "source": "card:dtype",
                    })
                    continue
                slots = [
                    Slot(slot_id=f"E1:{info.name}:{dtype}", candidate=dtype)
                    for dtype in complement
                ]
                result.targets.append(InvalidTarget(
                    target_id=f"E1:{info.name}",
                    rule_id=rule_id,
                    code=code,
                    param=info.name,
                    constraint=source.expr,
                    source_rule_ids=[source.rule_id],
                    slots=slots,
                    extra={
                        "declared": list(info.dtype_values),
                        "candidates": list(complement),
                    },
                ))
        elif code == "E3":
            for info in tensors:
                source = ruleset.card_rule(info.name, "dimensions")
                if source is None:
                    result.notes.append({
                        "kind": "target_source_missing",
                        "rule_id": rule_id,
                        "param": info.name,
                        "source": "card:dimensions",
                    })
                    continue
                candidates, dims = ndim_candidates(info)
                slots: List[Slot] = []
                for rank, excluded_reason in candidates:
                    slot = Slot(
                        slot_id=f"E3:{info.name}:ndim{rank}",
                        candidate=rank,
                    )
                    if excluded_reason:
                        slot.status = SLOT_EXCLUDED
                        slot.reason = excluded_reason
                        result.excluded.append(_na_entry(
                            rule_id, code, info.name, excluded_reason,
                            candidate=rank, axis=None,
                            constraint=source.expr,
                        ))
                    slots.append(slot)
                result.targets.append(InvalidTarget(
                    target_id=f"E3:{info.name}",
                    rule_id=rule_id,
                    code=code,
                    param=info.name,
                    constraint=source.expr,
                    source_rule_ids=[source.rule_id],
                    slots=slots,
                    extra={
                        "declared_dimensions": list(info.dimension_values),
                        "domain": list(dims),
                    },
                ))
        elif code == "E4":
            for info in tensors:
                # E4 只对直接 Tensor；list(Tensor) 的正常用例条目 format 为空，
                # 不生成 format 卡规则和 E4 目标。
                if info.atk_type != "tensor":
                    continue
                if not info.format_values:
                    continue
                complement = format_complement(info.format_values, spec)
                if not complement:
                    result.not_applicable.append(_na_entry(
                        rule_id, code, info.name, "FORMAT_COMPLEMENT_EMPTY",
                        declared=list(info.format_values)))
                    continue
                source = ruleset.card_rule(info.name, "format")
                if source is None:
                    result.notes.append({
                        "kind": "target_source_missing",
                        "rule_id": rule_id,
                        "param": info.name,
                        "source": "card:format",
                    })
                    continue
                slots = [
                    Slot(slot_id=f"E4:{info.name}:{fmt}", candidate=fmt)
                    for fmt in complement
                ]
                result.targets.append(InvalidTarget(
                    target_id=f"E4:{info.name}",
                    rule_id=rule_id,
                    code=code,
                    param=info.name,
                    constraint=source.expr,
                    source_rule_ids=[source.rule_id],
                    slots=slots,
                    extra={
                        "declared": list(info.format_values),
                        "candidates": list(complement),
                    },
                ))
        elif code == "E7":
            for info in subjects.enum_params:
                if not info.allowed_values or info.allowed_type != "enum":
                    continue
                raw_candidates, complement_empty = enum_candidates(info, spec)
                if complement_empty:
                    result.not_applicable.append(_na_entry(
                        rule_id, code, info.name, "ENUM_COMPLEMENT_EMPTY",
                        declared=list(info.allowed_values)))
                    continue
                source = ruleset.card_rule(info.name, "allowed_range_value")
                if source is None:
                    result.notes.append({
                        "kind": "target_source_missing",
                        "rule_id": rule_id,
                        "param": info.name,
                        "source": "card:allowed_range_value",
                    })
                    continue
                filtered = filter_representable(raw_candidates, info)
                slots: List[Slot] = []
                for index, (candidate, representable) in enumerate(filtered):
                    synth = "string_suffix" if candidate.get("synth") else None
                    value = None if synth else candidate.get("value")
                    slot = Slot(
                        slot_id=f"E7:{info.name}:{index}",
                        candidate=value,
                        synth=synth,
                    )
                    if not representable:
                        slot.status = SLOT_EXCLUDED
                        slot.reason = "DTYPE_NOT_REPRESENTABLE"
                    slots.append(slot)
                result.targets.append(InvalidTarget(
                    target_id=f"E7:{info.name}",
                    rule_id=rule_id,
                    code=code,
                    param=info.name,
                    constraint=source.expr,
                    source_rule_ids=[source.rule_id],
                    guard_candidates=_when_guards(ruleset, info.name),
                    slots=slots,
                    extra={
                        "declared": list(info.allowed_values),
                        "dtype": info.dtype_values[0] if info.dtype_values else None,
                        "raw_candidates": [
                            (None if item.get("synth") else item.get("value"))
                            for item in raw_candidates
                        ],
                    },
                ))
        elif code in ("E5", "E6"):
            for relation_code, operands, rule in relations:
                if relation_code != code or rule.atom is None:
                    continue
                atom = rule.atom
                result.targets.append(InvalidTarget(
                    target_id=f"{code}:{rule.rule_id}",
                    rule_id=rule_id,
                    code=code,
                    param=operands[0] if operands else None,
                    constraint=atom.conclusion,
                    atom_rule_id=rule.rule_id,
                    source_rule_ids=[rule.rule_id],
                    guards=list(atom.guards),
                    slots=[Slot(slot_id=f"{code}:{rule.rule_id}:0", candidate=None)],
                    operands=list(operands),
                    extra={
                        "relation": atom.conclusion,
                        "operands": list(operands),
                    },
                ))
        elif code == "E2":
            for rule in ruleset.rules:
                if rule.kind != "atom" or rule.atom is None:
                    continue
                atom = rule.atom
                parsed = parse_axis_constraints(
                    atom.conclusion_node, ruleset.real_param_name)
                for parsed_constraint in parsed:
                    info = subjects.by_name(parsed_constraint.param)
                    if info is None or info.atk_type not in ("tensor", "tensors"):
                        continue
                    if parsed_constraint.kind == "all":
                        dims = [
                            int(value) for value in info.dimension_values
                            if isinstance(value, int) and not isinstance(value, bool)
                        ]
                        axis_count = max(dims) if dims else 8
                        concrete_constraints = expand_all(parsed_constraint, axis_count)
                    else:
                        concrete_constraints = [parsed_constraint]
                    for constraint in concrete_constraints:
                        axis = constraint.axis
                        if axis is None:
                            continue
                        if not constraint_violable(constraint):
                            result.excluded.append(_na_entry(
                                rule_id, code, constraint.param,
                                "TARGET_NOT_VIOLABLE",
                                axis=axis,
                                constraint=atom.conclusion,
                                atom_rule_id=rule.rule_id,
                                axis_constraint=constraint.to_dict(),
                            ))
                            continue
                        slots: List[Slot] = []
                        for index, boundary in enumerate(boundaries(constraint)):
                            slot = Slot(
                                slot_id=(
                                    f"E2:{rule.rule_id}:{constraint.param}:"
                                    f"axis{axis}:{index}:{boundary.value}"),
                                candidate=boundary.value,
                                boundary=boundary.value,
                                axis=axis,
                            )
                            if boundary.value < 0:
                                slot.status = SLOT_EXCLUDED
                                slot.reason = "NEGATIVE_AXIS_VALUE"
                            slots.append(slot)
                        result.targets.append(InvalidTarget(
                            target_id=(
                                f"E2:{rule.rule_id}:{constraint.param}:axis{axis}"),
                            rule_id=rule_id,
                            code=code,
                            param=constraint.param,
                            axis=axis,
                            constraint=atom.conclusion,
                            atom_rule_id=rule.rule_id,
                            source_rule_ids=[rule.rule_id],
                            guards=list(atom.guards),
                            slots=slots,
                            extra={
                                "axis_constraint": constraint.to_dict(),
                                "constraint": atom.conclusion,
                            },
                        ))
    return result
