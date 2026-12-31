# -*- coding: UTF-8 -*-
"""INVALID 生成编排：目标 → 基准 → 单点改动 → 复查 → 目标记录/用例。"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .base_pool import BasePool, load_base_pool
from .candidates import (
    Boundary,
    boundaries,
    constraint_from_dict,
    e5_candidates,
    e6_candidates,
    in_allowed,
    search_values,
)
from .config import InvalidSpec, load_spec
from .mutate import (
    MutationResult,
    change_axis,
    change_dtype,
    change_enum_value,
    change_format,
    change_rank,
    find_entry,
    is_transposed,
    remove_param,
)
from .rules import RuleSet, build_rules
from .targets import (
    SLOT_EXCLUDED,
    InvalidTarget,
    Slot,
    TargetSet,
    derive_targets,
)
from .verify import Evaluator, Review, review_candidate

TARGET_HIT = "HIT"
TARGET_METADATA_ONLY = "METADATA_ONLY"
TARGET_GAP = "GAP"
TARGET_ENGINE_ERROR = "ENGINE_ERROR"
SLOT_HIT = "HIT"
SLOT_METADATA_ONLY = "METADATA_ONLY"
SLOT_GAP = "GAP"

REASON_NO_ELIGIBLE_BASE = "NO_ELIGIBLE_BASE"
REASON_BASE_POOL_SHORT = "BASE_POOL_SHORT"
REASON_NO_VIOLATING_CANDIDATE = "NO_VIOLATING_CANDIDATE"
REASON_NO_CONSTRUCTIBLE_CANDIDATE = "NO_CONSTRUCTIBLE_CANDIDATE"
REASON_COLLATERAL_ONLY = "COLLATERAL_ONLY"
REASON_WHEN_NOT_HELD = "WHEN_NOT_HELD"
REASON_GUARD_UNEVALUABLE = "GUARD_UNEVALUABLE"
REASON_EXCEPTION = "EXCEPTION"

COVERED_TARGET_STATUSES = (TARGET_HIT, TARGET_METADATA_ONLY)
COVERED_SLOT_STATUSES = (SLOT_HIT, SLOT_METADATA_ONLY)


@dataclass
class InvalidGenerationResult:
    standard: str
    spec_version: str
    spec_sha256: str
    platform: Optional[str]
    operator_name: str
    targets: TargetSet
    cases: List[Dict[str, Any]] = field(default_factory=list)
    base_pool: Optional[BasePool] = None
    notes: List[Dict[str, Any]] = field(default_factory=list)
    ruleset: Optional[RuleSet] = None
    spec_path: Optional[str] = None

    def counts(self) -> Dict[str, Any]:
        target_status: Dict[str, int] = {}
        slot_status: Dict[str, int] = {}
        for target in self.targets.targets:
            target_status[target.status] = target_status.get(target.status, 0) + 1
            for slot in target.slots:
                slot_status[slot.status] = slot_status.get(slot.status, 0) + 1
        return {
            "targets": len(self.targets.targets),
            "targets_by_status": target_status,
            "slots": sum(len(target.slots) for target in self.targets.targets),
            "slots_by_status": slot_status,
            "cases": len(self.cases),
            "not_applicable": len(self.targets.not_applicable),
            "excluded": len(self.targets.excluded),
        }

    def plan_dict(self) -> Dict[str, Any]:
        base_pool = {
            "source": self.base_pool.source if self.base_pool else "",
            "cases": len(self.base_pool.payloads) if self.base_pool else 0,
            "generated": self.base_pool.generated if self.base_pool else False,
            "n_requested": self.base_pool.n_requested if self.base_pool else 0,
            "shortfall": self.base_pool.shortfall if self.base_pool else 0,
            "truncated": self.base_pool.truncated if self.base_pool else 0,
            "rejected": list(self.base_pool.rejected) if self.base_pool else [],
            "notes": list(self.base_pool.notes) if self.base_pool else [],
        }
        return {
            "kind": "atk_invalid_plan",
            "standard": self.standard,
            "platform": self.platform,
            "operator_name": self.operator_name,
            "spec_version": self.spec_version,
            "spec_sha256": self.spec_sha256,
            "spec_path": self.spec_path,
            "base_pool": base_pool,
            "targets": [target.to_dict() for target in self.targets.targets],
            "not_applicable": list(self.targets.not_applicable),
            "excluded": list(self.targets.excluded),
            "notes": list(self.notes) + list(self.targets.notes),
            "counts": self.counts(),
        }


class _InvalidGenerator:
    def __init__(self, effective, spec: InvalidSpec, ruleset: RuleSet,
                 target_set: TargetSet, evaluator: Evaluator):
        self.effective = effective
        self.spec = spec
        self.ruleset = ruleset
        self.targets = target_set
        self.evaluator = evaluator
        self.cases: List[Dict[str, Any]] = []
        self.case_counter = 0
        self.notes: List[Dict[str, Any]] = []

    # ---- 基准前提 ----
    def _premise_ok(self, target: InvalidTarget, payload: Dict[str, Any]) -> bool:
        if target.code == "E3":
            entry = find_entry(payload, target.param or "")
            if entry is None or is_transposed(payload, target.param or ""):
                return False
            return True
        if target.code in ("E5", "E6"):
            for name in target.operands:
                if find_entry(payload, name) is None:
                    return False
            for guard in target.guards:
                result = self.evaluator.evaluate_texts(payload, [guard])[0]
                if result.get("ok") is not True:
                    return False
            return True
        if target.param is not None:
            if target.code in ("E1", "E4", "E7"):
                return find_entry(payload, target.param) is not None
            # 其余目标：参数在基准里、守卫成立；E2 另要求轴在范围内
            entry = find_entry(payload, target.param)
            if entry is None:
                return False
            if target.code == "E2":
                axis_index = self._axis_index(target, payload)
                if axis_index is None:
                    return False
            for guard in target.guards:
                result = self.evaluator.evaluate_texts(payload, [guard])[0]
                if result.get("ok") is not True:
                    return False
            return True
        return True

    def _axis_index(self, target: InvalidTarget, payload: Dict[str, Any]) -> Optional[int]:
        if target.axis is None or target.param is None:
            return None
        entry = find_entry(payload, target.param)
        if entry is None:
            return None
        shape = entry.get("shape")
        if not isinstance(shape, list):
            return None
        if shape and isinstance(shape[0], list):
            rank = len(shape[0])
        else:
            rank = len(shape)
        axis = int(target.axis)
        axis_index = axis if axis >= 0 else rank + axis
        if 0 <= axis_index < rank:
            return axis_index
        return None

    def allocate_bases(self, pool: BasePool) -> None:
        targets = self.targets.targets
        if not targets:
            return
        pool_count = len(pool.payloads)
        # 先给每个目标一条没被占用且满足前提的基准；用完了就复用，base_reused 记下这种情况。
        wrap_allowed = True
        used: set = set()
        cursor = 0
        reuse_cursor = 0
        for target in targets:
            if pool_count == 0:
                if pool.generation_error:
                    target.status = TARGET_ENGINE_ERROR
                    target.reason = REASON_EXCEPTION
                else:
                    target.status = TARGET_GAP
                    target.reason = (REASON_BASE_POOL_SHORT
                                     if pool.generated and pool.shortfall > 0
                                     else REASON_NO_ELIGIBLE_BASE)
                continue
            chosen: Optional[int] = None
            for offset in range(pool_count):
                index = (cursor + offset) % pool_count
                if index in used:
                    continue
                if self._premise_ok(target, pool.payloads[index]):
                    chosen = index
                    break
            reused = False
            if chosen is None and wrap_allowed:
                for offset in range(pool_count):
                    index = (reuse_cursor + offset) % pool_count
                    if self._premise_ok(target, pool.payloads[index]):
                        chosen = index
                        reused = True
                        break
            if chosen is None:
                target.status = TARGET_GAP
                target.reason = (
                    REASON_BASE_POOL_SHORT
                    if pool.generated and pool.shortfall > 0 and len(used) >= pool_count
                    else REASON_NO_ELIGIBLE_BASE
                )
                continue
            payload = pool.payloads[chosen]
            target.base_case_id = payload.get("id", chosen)
            target.base_reused = reused
            target.extra["base_index"] = chosen
            if reused:
                reuse_cursor = (chosen + 1) % pool_count
            else:
                used.add(chosen)
                cursor = (chosen + 1) % pool_count
            if target.code == "E7" and target.guard_candidates:
                active: List[str] = []
                for guard in target.guard_candidates:
                    result = self.evaluator.evaluate_texts(payload, [guard])[0]
                    if result.get("ok") is True:
                        active.append(guard)
                target.guards = active
            if target.code == "E2":
                axis_index = self._axis_index(target, payload)
                if axis_index is not None:
                    target.extra["axis_index"] = axis_index
                else:
                    target.status = TARGET_GAP
                    target.reason = REASON_NO_ELIGIBLE_BASE
                    target.base_case_id = payload.get("id", chosen)
                    target.extra["base_index"] = chosen
            if reused:
                self.notes.append({
                    "kind": "base_reused",
                    "target_id": target.target_id,
                    "base_case_id": target.base_case_id,
                })

    # ---- 用例/尝试记录 ----
    def _attempt(self, candidate: Any, review: Review, *, axis: Optional[int] = None,
                 status: Optional[str] = None) -> Dict[str, Any]:
        if status is None:
            if review.structure_error or review.constructible:
                status = "EXCLUDED"
            elif review.guard_unevaluable:
                status = "GUARD_UNEVALUABLE"
            elif review.target_violated is not True:
                status = "NO_VIOLATING_CANDIDATE"
            elif not review.guard_held:
                status = "GUARD_NOT_HELD"
            elif review.collateral:
                status = "COLLATERAL_ONLY"
            elif review.passed:
                status = "SELECTED"
            else:
                status = "NO_VIOLATING_CANDIDATE"
        return {
            "candidate": candidate,
            "axis": axis,
            "status": status,
            "target_violated": review.target_violated,
            "guard_held": review.guard_held,
            "guard_unevaluable": list(review.guard_unevaluable),
            "collateral": list(review.collateral),
            "unevaluable": list(review.unevaluable),
            "structure_error": review.structure_error,
            "constructible": list(review.constructible),
            "metadata_only": review.metadata_only,
        }

    def _next_case(self, target: InvalidTarget, slot: Slot,
                   result: MutationResult, review: Review,
                   actual_candidate: Any) -> Dict[str, Any]:
        case_id = self.case_counter
        self.case_counter += 1
        payload = copy.deepcopy(result.payload)
        payload["id"] = case_id
        change = result.change()
        payload["invalid"] = {
            "target_id": target.target_id,
            "rule_id": target.rule_id,
            "code": target.code,
            "param": target.param,
            "field": result.field,
            "candidate": actual_candidate,
            "axis": target.axis if target.axis is not None else slot.axis,
            "base_case_id": target.base_case_id,
            "change": change,
            "metadata_only": review.metadata_only,
            "tensor_bytes": review.tensor_bytes,
            "byte_limit": self.spec.byte_limit_bytes(),
            "unevaluable": list(review.unevaluable),
            "guards": list(target.guards),
        }
        self.cases.append(payload)
        slot.case_id = case_id
        slot.metadata_only = review.metadata_only
        slot.unevaluable = list(review.unevaluable)
        slot.status = SLOT_METADATA_ONLY if review.metadata_only else SLOT_HIT
        slot.reason = ""
        return payload

    def _failure_reason(self, review: Review, target: InvalidTarget) -> str:
        if review.guard_unevaluable:
            return REASON_GUARD_UNEVALUABLE
        if target.code == "E7" and review.target_violated is True \
                and not review.guard_held:
            return REASON_WHEN_NOT_HELD
        if review.target_violated is not True:
            return REASON_NO_VIOLATING_CANDIDATE
        if not review.guard_held:
            return REASON_NO_VIOLATING_CANDIDATE
        if review.collateral:
            return REASON_COLLATERAL_ONLY
        return REASON_NO_VIOLATING_CANDIDATE

    # ---- 目标执行 ----
    def _run_target(self, target: InvalidTarget, base: Dict[str, Any]) -> None:
        code = target.code
        if code in ("E1", "E4", "E7"):
            self._run_enum_dtype_format(target, base)
        elif code == "E3":
            self._run_ndim(target, base)
        elif code == "E0" or code == "E0b":
            self._run_presence(target, base)
        elif code == "E2":
            self._run_axis(target, base)
        elif code in ("E5", "E6"):
            self._run_relation(target, base)
        self._finalize_target(target)

    def _run_enum_dtype_format(self, target: InvalidTarget, base: Dict[str, Any]) -> None:
        for slot in target.slots:
            if slot.status == SLOT_EXCLUDED:
                continue
            candidate = slot.candidate
            if slot.synth == "string_suffix":
                entry = find_entry(base, target.param or "")
                current = entry.get("range_values") if entry is not None else None
                if isinstance(current, str):
                    candidate = current + self.spec.enum_string_suffix
                elif current is None:
                    candidate = "invalid"
                else:
                    candidate = str(current) + self.spec.enum_string_suffix
                info = self.ruleset.subjects.by_name(target.param or "")
                allowed = list(getattr(info, "allowed_values", ()) or ())
                # 合成值落在允许集合里就继续加后缀，直到落在集合外
                while in_allowed(candidate, allowed):
                    candidate = candidate + self.spec.enum_string_suffix
                slot.candidate = candidate
            try:
                if target.code == "E1":
                    mutated = change_dtype(
                        base, target.param or "", str(candidate),
                        self.spec.default_data_range[str(candidate)])
                elif target.code == "E4":
                    mutated = change_format(
                        base, target.param or "", str(candidate), self.effective)
                else:
                    mutated = change_enum_value(base, target.param or "", candidate)
            except Exception as exc:  # noqa: BLE001
                slot.attempts.append({
                    "candidate": candidate, "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                slot.status = SLOT_GAP
                slot.reason = REASON_EXCEPTION
                continue
            review = review_candidate(target, mutated.payload, self.evaluator,
                                      self.ruleset, self.spec)
            attempt = self._attempt(candidate, review)
            slot.attempts.append(attempt)
            if review.structure_error or review.constructible:
                slot.status = SLOT_EXCLUDED
                slot.reason = REASON_NO_CONSTRUCTIBLE_CANDIDATE
                continue
            if review.passed:
                attempt["status"] = "SELECTED"
                self._next_case(target, slot, mutated, review, candidate)
            else:
                slot.status = SLOT_GAP
                slot.reason = self._failure_reason(review, target)

    def _run_ndim(self, target: InvalidTarget, base: Dict[str, Any]) -> None:
        for slot in target.slots:
            if slot.status == SLOT_EXCLUDED:
                continue
            candidate = int(slot.candidate)
            try:
                mutated = change_rank(base, target.param or "", candidate, self.effective)
            except Exception as exc:  # noqa: BLE001
                slot.attempts.append({
                    "candidate": candidate, "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                slot.status = SLOT_GAP
                slot.reason = REASON_EXCEPTION
                continue
            review = review_candidate(target, mutated.payload, self.evaluator,
                                      self.ruleset, self.spec)
            attempt = self._attempt(candidate, review)
            slot.attempts.append(attempt)
            if review.structure_error or review.constructible:
                slot.status = SLOT_EXCLUDED
                slot.reason = REASON_NO_CONSTRUCTIBLE_CANDIDATE
                continue
            if review.passed:
                attempt["status"] = "SELECTED"
                self._next_case(target, slot, mutated, review, candidate)
            else:
                slot.status = SLOT_GAP
                slot.reason = self._failure_reason(review, target)

    def _run_presence(self, target: InvalidTarget, base: Dict[str, Any]) -> None:
        if not target.slots:
            target.slots.append(Slot(
                slot_id=f"{target.code}:{target.param}:omit", candidate="omit"))
        slot = target.slots[0]
        try:
            mutated = remove_param(
                base, target.param or "", is_output=bool(target.extra.get("is_output")))
        except Exception as exc:  # noqa: BLE001
            slot.attempts.append({
                "candidate": "omit", "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
            })
            slot.status = SLOT_GAP
            slot.reason = REASON_EXCEPTION
            return
        review = review_candidate(
            target, mutated.payload, self.evaluator, self.ruleset, self.spec)
        attempt = self._attempt("omit", review)
        slot.attempts.append(attempt)
        if review.structure_error or review.constructible:
            slot.status = SLOT_EXCLUDED
            slot.reason = REASON_NO_CONSTRUCTIBLE_CANDIDATE
            return
        if review.passed:
            attempt["status"] = "SELECTED"
            self._next_case(target, slot, mutated, review, "omit")
        else:
            slot.status = SLOT_GAP
            slot.reason = self._failure_reason(review, target)

    def _run_axis(self, target: InvalidTarget, base: Dict[str, Any]) -> None:
        axis_index = target.extra.get("axis_index")
        if axis_index is None:
            target.status = TARGET_GAP
            target.reason = REASON_NO_ELIGIBLE_BASE
            return
        try:
            constraint = constraint_from_dict(target.extra.get("axis_constraint") or {})
        except Exception as exc:  # noqa: BLE001
            target.status = TARGET_ENGINE_ERROR
            target.reason = REASON_EXCEPTION
            self.notes.append({
                "kind": "axis_constraint_error",
                "target_id": target.target_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
            return
        boundary_sides = {item.value: item.side for item in boundaries(constraint)}
        for slot in target.slots:
            if slot.status == SLOT_EXCLUDED:
                continue
            boundary_value = slot.boundary if slot.boundary is not None else slot.candidate
            try:
                mutated = change_axis(
                    base, target.param or "", int(axis_index),
                    int(boundary_value), self.effective)
            except Exception as exc:  # noqa: BLE001
                slot.attempts.append({
                    "candidate": boundary_value, "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                slot.status = SLOT_GAP
                slot.reason = REASON_EXCEPTION
                continue
            review = review_candidate(
                target, mutated.payload, self.evaluator, self.ruleset, self.spec)
            attempt = self._attempt(boundary_value, review, axis=axis_index)
            slot.attempts.append(attempt)
            if review.structure_error or review.constructible:
                slot.status = SLOT_EXCLUDED
                slot.reason = REASON_NO_CONSTRUCTIBLE_CANDIDATE
                continue
            if review.passed:
                attempt["status"] = "SELECTED"
                self._next_case(target, slot, mutated, review, boundary_value)
                continue

            side = boundary_sides.get(int(boundary_value))
            if side is None:
                slot.status = SLOT_GAP
                slot.reason = REASON_NO_VIOLATING_CANDIDATE
                continue
            chosen: Optional[Tuple[int, MutationResult, Review]] = None
            for value in search_values(
                    constraint, Boundary(int(boundary_value), int(side)),
                    self.spec.search_window):
                try:
                    candidate_mutation = change_axis(
                        base, target.param or "", int(axis_index),
                        int(value), self.effective)
                except Exception as exc:  # noqa: BLE001
                    slot.attempts.append({
                        "candidate": value, "status": "ERROR",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                candidate_review = review_candidate(
                    target, candidate_mutation.payload, self.evaluator,
                    self.ruleset, self.spec)
                slot.attempts.append(
                    self._attempt(value, candidate_review, axis=axis_index))
                if candidate_review.structure_error or candidate_review.constructible:
                    continue
                if candidate_review.passed:
                    slot.attempts[-1]["status"] = "SELECTED"
                    chosen = (value, candidate_mutation, candidate_review)
                    break
            if chosen is not None:
                value, candidate_mutation, candidate_review = chosen
                slot.candidate = value
                self._next_case(target, slot, candidate_mutation,
                                candidate_review, value)
                continue
            slot.status = SLOT_GAP
            statuses = [item.get("status") for item in slot.attempts]
            if "COLLATERAL_ONLY" in statuses:
                slot.reason = REASON_COLLATERAL_ONLY
            elif statuses and all(item == "ERROR" for item in statuses):
                slot.reason = REASON_EXCEPTION
            elif "GUARD_UNEVALUABLE" in statuses:
                slot.reason = REASON_GUARD_UNEVALUABLE
            else:
                slot.reason = REASON_NO_VIOLATING_CANDIDATE

    def _run_relation(self, target: InvalidTarget, base: Dict[str, Any]) -> None:
        if not target.slots:
            target.slots.append(Slot(
                slot_id=f"{target.code}:{target.rule_id}:0", candidate=None))
        slot = target.slots[0]
        if target.code == "E5":
            candidates = e5_candidates(base, target.operands, self.ruleset, self.spec)
        else:
            candidates = e6_candidates(
                base, target.operands, self.ruleset, self.spec,
                exclude_rule_id=(target.source_rule_ids[0]
                                 if target.source_rule_ids else None))
        if not candidates:
            slot.status = SLOT_GAP
            slot.reason = REASON_NO_CONSTRUCTIBLE_CANDIDATE
            return
        attempts: List[Dict[str, Any]] = []
        best: Optional[Tuple[int, int, Dict[str, Any], MutationResult, Review]] = None
        for order, candidate in enumerate(candidates):
            param = str(candidate.get("param") or "")
            field = str(candidate.get("field") or "")
            value = candidate.get("value")
            try:
                if field == "dtype":
                    mutated = change_dtype(
                        base, param, str(value),
                        self.spec.default_data_range[str(value)])
                elif field == "rank":
                    mutated = change_rank(base, param, int(value), self.effective)
                elif field.startswith("shape["):
                    mutated = change_axis(
                        base, param, int(candidate.get("axis_index")),
                        int(value), self.effective)
                else:
                    raise ValueError(f"unknown mutation field: {field}")
            except Exception as exc:  # noqa: BLE001
                attempts.append({
                    "candidate": candidate, "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue
            review = review_candidate(
                target, mutated.payload, self.evaluator, self.ruleset, self.spec)
            attempt = self._attempt(
                candidate, review,
                axis=candidate.get("axis_index") if isinstance(
                    candidate.get("axis_index"), int) else None)
            attempts.append(attempt)
            if review.structure_error or review.constructible:
                continue
            if review.passed:
                score = len(review.unevaluable)
                if best is None or (score, order) < (best[0], best[1]):
                    best = (score, order, candidate, mutated, review)
                if score == 0:
                    break
        slot.attempts = attempts
        if best is not None:
            _score, order, candidate, mutated, review = best
            selected = None
            for attempt in attempts:
                if attempt.get("candidate") == candidate \
                        and attempt.get("status") not in ("EXCLUDED", "ERROR"):
                    selected = attempt
                    break
            if selected is not None:
                selected["status"] = "SELECTED"
            slot.candidate = candidate
            self._next_case(target, slot, mutated, review, candidate)
            return
        slot.status = SLOT_GAP
        if attempts and all(item.get("status") == "EXCLUDED" for item in attempts):
            slot.reason = REASON_NO_CONSTRUCTIBLE_CANDIDATE
        elif attempts and all(item.get("status") == "ERROR" for item in attempts):
            slot.reason = REASON_EXCEPTION
        elif any(item.get("status") == "COLLATERAL_ONLY" for item in attempts):
            slot.reason = REASON_COLLATERAL_ONLY
        elif any(item.get("status") == "GUARD_UNEVALUABLE" for item in attempts):
            slot.reason = REASON_GUARD_UNEVALUABLE
        else:
            slot.reason = REASON_NO_VIOLATING_CANDIDATE

    def _finalize_target(self, target: InvalidTarget) -> None:
        if target.status == TARGET_ENGINE_ERROR:
            return
        active = [slot for slot in target.slots if slot.status != SLOT_EXCLUDED]
        if not active:
            target.status = TARGET_GAP
            target.reason = REASON_NO_CONSTRUCTIBLE_CANDIDATE
            return
        successful = [slot for slot in active if slot.status in COVERED_SLOT_STATUSES]
        if len(successful) == len(active):
            target.status = (
                TARGET_METADATA_ONLY if any(slot.metadata_only for slot in active)
                else TARGET_HIT
            )
            target.reason = ""
            return
        failed = [slot for slot in active if slot.status not in COVERED_SLOT_STATUSES]
        reasons = [slot.reason for slot in failed]
        if reasons and all(reason == REASON_WHEN_NOT_HELD for reason in reasons):
            target.reason = REASON_WHEN_NOT_HELD
        elif reasons and all(reason == REASON_NO_CONSTRUCTIBLE_CANDIDATE
                              for reason in reasons):
            target.reason = REASON_NO_CONSTRUCTIBLE_CANDIDATE
        elif any(reason == REASON_COLLATERAL_ONLY for reason in reasons):
            target.reason = REASON_COLLATERAL_ONLY
        elif any(reason == REASON_EXCEPTION for reason in reasons):
            target.status = TARGET_ENGINE_ERROR
            target.reason = REASON_EXCEPTION
            return
        elif any(reason == REASON_GUARD_UNEVALUABLE for reason in reasons):
            target.reason = REASON_GUARD_UNEVALUABLE
        else:
            target.reason = REASON_NO_VIOLATING_CANDIDATE
        target.status = TARGET_GAP

    def run(self, pool: BasePool, on_target=None) -> None:
        """逐目标生成；``on_target(done, total)`` 可选，每完成一个目标报一次进度。"""
        self.allocate_bases(pool)
        total = len(self.targets.targets)
        done = 0
        for target in self.targets.targets:
            if on_target is not None:
                on_target(done, total)
            done += 1
            if target.status == TARGET_GAP:
                continue
            base_index = target.extra.get("base_index")
            if base_index is None:
                if target.status == "PLANNED":
                    target.status = TARGET_GAP
                    target.reason = REASON_NO_ELIGIBLE_BASE
                continue
            base = pool.payloads[int(base_index)]
            try:
                self._run_target(target, base)
            except Exception as exc:  # noqa: BLE001 - 一个目标出错不影响其它目标
                target.status = TARGET_ENGINE_ERROR
                target.reason = REASON_EXCEPTION
                self.notes.append({
                    "kind": "target_exception",
                    "target_id": target.target_id,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        if on_target is not None:
            on_target(done, total)
        # 还停在 PLANNED 的目标统一补状态
        for target in self.targets.targets:
            if target.status == "PLANNED":
                target.status = TARGET_GAP
                target.reason = REASON_NO_ELIGIBLE_BASE


def generate_invalid_cases(effective, *, spec: Optional[InvalidSpec] = None,
                           standard: str = "commercial",
                           platform: Optional[str] = None,
                           ruleset: Optional[RuleSet] = None,
                           targets: Optional[TargetSet] = None,
                           base_cases: Any = None,
                           base_cases_source: str = "",
                           seed: int = 42,
                           base_pool_max: Optional[int] = None,
                           on_target=None) -> InvalidGenerationResult:
    """``on_target(done, total)`` 可选：开始时报一次 ``(0, 目标数)``，之后每完成一个目标报一次。"""
    spec = spec or load_spec()
    ruleset = ruleset or build_rules(effective)
    target_set = targets or derive_targets(
        effective, spec, standard=standard, platform=platform, ruleset=ruleset)
    if platform is not None:
        target_set.platform = platform
    evaluator = Evaluator(ruleset)
    pool = load_base_pool(
        effective, spec, ruleset, evaluator,
        base_cases=base_cases,
        source=base_cases_source,
        target_count=len(target_set.targets),
        seed=seed,
        base_pool_max=base_pool_max,
    )
    generator = _InvalidGenerator(effective, spec, ruleset, target_set, evaluator)
    generator.run(pool, on_target=on_target)
    return InvalidGenerationResult(
        standard=target_set.standard,
        spec_version=spec.version,
        spec_sha256=spec.sha256,
        platform=target_set.platform,
        operator_name=target_set.operator_name,
        targets=target_set,
        cases=generator.cases,
        base_pool=pool,
        notes=generator.notes,
        ruleset=ruleset,
        spec_path=spec.path,
    )
