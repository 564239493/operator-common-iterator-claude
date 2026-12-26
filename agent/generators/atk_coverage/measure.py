# -*- coding: UTF-8 -*-
"""ATK 用例覆盖规则度量（校验器共用）。

输入：cases.json、constraints.json、规范文件；可选 requested N。
输出：逐规则结果（PASS / GAP / NOT_APPLICABLE / UNREACHABLE / UNVERIFIABLE /
NOT_IMPLEMENTED）与证据。
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agent.generators.data_definition.constants import DataMatchMap, ParamModelConfig

from .common import (
    ELEMENT_LIMIT,
    _as_list,
    byte_limit_bytes,
    case_tensor_bytes,
    clip_range_values,
    declared_bounds,
    enum_value_key,
    is_float_dtype,
    is_numeric_dtype,
    judgment_band,
    load_spec,
    normalize_dtype,
    output_tensor_names,
    quota_targets,
    small_domain_values,
    weight_for,
)

TENSOR_TYPES = {"tensor", "tensors"}
LIST_TENSOR_TYPES = {"tensors"}


def _val(field: Any) -> Any:
    if isinstance(field, dict) and "value" in field:
        return field["value"]
    return field


def _variants(attrs: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(attrs, dict):
        return []
    if "type" in attrs:
        return [attrs]
    return [value for value in attrs.values() if isinstance(value, dict)]


def _atk_type(orig_type: Any) -> str:
    if not isinstance(orig_type, str):
        return "attr"
    return DataMatchMap.ACL_TYPE_TRANSFER_ATK_MAP.get(orig_type, "attr")


class ParamDecl:
    def __init__(self, name: str, origin: str, attrs_list: Sequence[Dict[str, Any]]):
        self.name = name
        self.origin = origin
        orig_type = None
        self.optional = False
        self.dtype_raw: Tuple[str, ...] = ()
        self.dims: Tuple[int, ...] = ()
        self.formats: Tuple[str, ...] = ()
        self.allowed: Tuple[Any, ...] = ()
        self.allowed_type: Optional[str] = None
        self.array_length: Tuple[Any, ...] = ()
        self.lengths: Tuple[int, ...] = ()
        self.model_range: Optional[Tuple[Any, ...]] = None
        dtypes, dims, formats, allowed = [], [], [], []
        for attrs in attrs_list:
            if orig_type is None:
                orig_type = _val(attrs.get("type"))
            optional = _val(attrs.get("is_optional"))
            if optional is True:
                self.optional = True
            dtypes.extend(_as_list(_val(attrs.get("dtype"))))
            dims.extend(int(v) for v in _as_list(_val(attrs.get("dimensions"))) if isinstance(v, int))
            formats.extend(str(v) for v in _as_list(_val(attrs.get("format"))) if isinstance(v, str))
            allowed_value = _val(attrs.get("allowed_range_value"))
            allowed_type = None
            if isinstance(attrs.get("allowed_range_value"), dict):
                allowed_type = attrs["allowed_range_value"].get("type")
            if allowed_value:
                allowed = _as_list(allowed_value)
                self.allowed_type = allowed_type or self.allowed_type
            self.array_length = tuple(self.array_length) + tuple(
                _as_list(_val(attrs.get("array_length"))))
        self.orig_type = orig_type if isinstance(orig_type, str) else ""
        self.atk_type = _atk_type(orig_type)
        self.dtype_raw = tuple(dict.fromkeys(
            normalize_dtype(v, self.atk_type) for v in dtypes if isinstance(v, str)))
        self.dims = tuple(dict.fromkeys(dims))
        self.formats = tuple(dict.fromkeys(f.upper() for f in formats))
        self.allowed = tuple(allowed)
        if self.allowed_type is None and self.allowed:
            self.allowed_type = "enum" if all(not isinstance(v, list) for v in self.allowed) else "range"

    @property
    def is_tensor(self) -> bool:
        return self.atk_type == "tensor"

    @property
    def is_list_tensor(self) -> bool:
        return self.atk_type == "tensors"

    @property
    def is_scalar(self) -> bool:
        return self.atk_type in ParamModelConfig.SCALAR_ATK_TYPE


class Declarations:
    def __init__(self, constraints: Dict[str, Any], model: Optional[Dict[str, Any]] = None):
        self.params: Dict[str, ParamDecl] = {}
        model_params = (model or {}).get("parameters") or {}
        for origin, section in (("input", constraints.get("inputs") or {}),
                                ("output", constraints.get("outputs") or {})):
            if not isinstance(section, dict):
                continue
            for name, attrs in section.items():
                variants = _variants(attrs)
                if not variants:
                    continue
                decl = ParamDecl(name, origin, variants)
                # 若提供生成模型（实际可行域），以模型域收敛支持集（与生成侧同口径）
                mdomain = model_params.get(name) or {}
                if isinstance(mdomain.get("dtype"), list) and mdomain["dtype"]:
                    decl.dtype_raw = tuple(dict.fromkeys(
                        normalize_dtype(v, decl.atk_type) for v in mdomain["dtype"] if isinstance(v, str)))
                if isinstance(mdomain.get("dimension"), list) and mdomain["dimension"]:
                    decl.dims = tuple(int(v) for v in mdomain["dimension"] if isinstance(v, int))
                if isinstance(mdomain.get("format"), list) and mdomain["format"]:
                    decl.formats = tuple(dict.fromkeys(
                        str(v).upper() for v in mdomain["format"] if isinstance(v, str)))
                if isinstance(mdomain.get("length"), list) and mdomain["length"]:
                    decl.lengths = tuple(int(v) for v in mdomain["length"] if isinstance(v, int))
                if isinstance(mdomain.get("range_value"), list):
                    decl.model_range = tuple(mdomain["range_value"])
                self.params[name] = decl
        self.tensors = [p for p in self.params.values() if p.is_tensor]
        self.list_tensors = [p for p in self.params.values() if p.is_list_tensor]
        self.optional = [p for p in self.params.values()
                         if p.origin == "input" and p.optional]
        self.enums = [p for p in self.params.values()
                      if p.allowed_type == "enum" and p.allowed and p.is_scalar]
        self.scalars = [p for p in self.params.values()
                        if p.is_scalar and p.allowed_type != "enum" and not _is_string_dtype(p.dtype_raw)
                        and is_numeric_dtype(p.dtype_raw)]
        self.float_tensors = [p for p in self.params.values()
                              if p.atk_type in TENSOR_TYPES and is_float_dtype(p.dtype_raw)]


def _is_string_dtype(dtypes: Iterable[str]) -> bool:
    return any(str(d) == "string" for d in dtypes)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def extract_cases(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        return data["cases"]
    raise ValueError("cases.json must be a list or {'cases': [...]}")


def _inputs(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    result = []
    for group in case.get("inputs") or []:
        if isinstance(group, list):
            result.extend(x for x in group if isinstance(x, dict))
        elif isinstance(group, dict):
            result.append(group)
    return result


def _by_name(case: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {str(item.get("name")): item for item in _inputs(case)}


def _param_entries(cases: Sequence[Dict[str, Any]], name: str) -> List[Dict[str, Any]]:
    out = []
    for case in cases:
        entry = _by_name(case).get(name)
        if entry is not None:
            out.append(entry)
    return out


_PLANNED_FILTER_WARNINGS: List[str] = []


def _planned_values(planned: Dict[str, Any], rule_id: str, subject: str, values: Sequence[Any]) -> List[Any]:
    """若生成侧给出了该（规则, 主体）的规划目标，按规划的支持集过滤（不可达取值已从分母排除）。"""
    entry = (planned.get(rule_id) or {}).get(subject) if isinstance(planned, dict) else None
    if not isinstance(entry, dict) or entry.get("status") not in ("planned", "follows"):
        return list(values)
    targets = entry.get("targets")
    if not isinstance(targets, dict) or not targets:
        return list(values)
    # dtype 的规划键是模型原值（FLOAT32…），这里 values 已 normalize 成小写（fp32…）：
    # 不能直接 str 比较，要先按 normalize_dtype 归一（否则支持集过滤静默失效）。
    dtype_aliases = set()
    if "dtype" in rule_id:
        for key in targets:
            try:
                dtype_aliases.add(str(normalize_dtype(str(key), "tensor")))
            except Exception:  # noqa: BLE001
                pass
    filtered = []
    for value in values:
        if str(value) in targets:
            filtered.append(value)
            continue
        if dtype_aliases:
            try:
                if str(normalize_dtype(str(value), "tensor")) in dtype_aliases:
                    filtered.append(value)
            except Exception:  # noqa: BLE001
                pass
    if not filtered:
        _PLANNED_FILTER_WARNINGS.append(
            f"{rule_id}/{subject}: no planned target matched among {len(values)} values (fallback to all)")
        return list(values)
    return filtered


def _unreachable_reasons(planned: Dict[str, Any], rule_id: str) -> List[str]:
    reasons = []
    for subject, entry in (planned.get(rule_id) or {}).items():
        if isinstance(entry, dict) and entry.get("status") == "unreachable":
            reasons.append(f"{subject}: {entry.get('reason') or 'unreachable'}")
    return reasons


def _plan_status(planned: Dict[str, Any], rule_id: str, subject: str) -> str:
    entry = (planned.get(rule_id) or {}).get(subject)
    return entry.get("status", "") if isinstance(entry, dict) else ""


def _joint_locked(planned: Dict[str, Any], rule_id: str, subject: str) -> Optional[List[str]]:
    """规划器在联合规划后排不进判定带（驱动列配额固定）时留在目标上的标记明细；没有标记返回 None。"""
    entry = (planned.get(rule_id) or {}).get(subject) if isinstance(planned, dict) else None
    extra = entry.get("extra") if isinstance(entry, dict) else None
    if not isinstance(extra, dict) or not extra.get("joint_locked"):
        return None
    detail = extra.get("joint_locked_detail")
    return [str(item) for item in detail] if isinstance(detail, list) else []


def _mark_joint_locked(info: Dict[str, Any], detail: List[str]) -> None:
    """把规划器的标记写进该主体的明细：覆盖度照常判定，标记只说明计划没排进带。"""
    info["joint_locked"] = True
    if detail:
        info["joint_locked_detail"] = detail


def _result(rule, status: str, details: Dict[str, Any], gap: Optional[List[str]] = None,
            exempt: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "rule_id": rule.id,
        "index": rule.index,
        "status": status,
        "details": details,
        "gap_detail": gap or [],
        "exempt_detail": exempt or [],
    }


def _record_param(info: Dict[str, Any], name: str, param_gaps: List[str], derived_outputs: set,
                  gaps: List[str], exempt: List[str], planned: Dict[str, Any], rule_id: str) -> None:
    """把一个主体的未达标项分流：可豁免的记进 exempt_detail，其余进 GAP。

    派生参数（输出张量）和等式绑定的跟随者，覆盖度照常记录、不阻塞。
    """
    lines = [f"{name}: {g}" for g in param_gaps]
    is_derived = name in derived_outputs
    follows = (((planned.get(rule_id) or {}).get(name) or {}).get("extra") or {}).get("follows")
    info["derived"] = is_derived
    if follows:
        info["follows"] = follows
    if is_derived or follows:
        exempt.extend(lines)
        if lines:
            info["exempt_detail"] = lines
    else:
        gaps.extend(lines)


def _param_counts(pairs: Sequence[Tuple[str, int]], bands: Dict[Any, tuple]) -> List[str]:
    gaps = []
    observed = dict(pairs)
    for value, (low, high) in bands.items():
        count = observed.get(value, 0)
        if not (low <= count <= high):
            gaps.append(f"{value}: 实际 {count}，允许范围 [{low}, {high}]")
    return gaps


# ---------------------------------------------------------------------------
# 各规则一个函数；measure() 按规范序号逐条调用，单条出错不影响其余
# ---------------------------------------------------------------------------
class _Ctx:
    """一次度量的共享上下文（各规则函数只读）。"""

    def __init__(self, spec, cases, decls, planned, derived_outputs, n, tau, effective_n,
                 generation=None):
        self.spec = spec
        self.cases = cases
        self.decls = decls
        self.planned = planned
        self.derived_outputs = derived_outputs
        self.n = n
        self.tau = tau
        self.effective_n = effective_n
        # 生成侧报告（atk_coverage_generation.json）：规则 20 的结构性不可达要看它的 rule20.skipped
        self.generation = generation if isinstance(generation, dict) else {}


def _rule_normal_total(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("normal_total.v1")
    n, effective_n = c.n, c.effective_n
    if effective_n == n:
        return _result(rule, "PASS", {"requested_n": n, "effective_n": effective_n})
    if effective_n < n:
        return _result(rule, "GAP", {"requested_n": n, "effective_n": effective_n},
                       [f"有效用例 {effective_n} < N={n}"])
    return _result(rule, "GAP", {"requested_n": n, "effective_n": effective_n},
                   [f"有效用例 {effective_n} > N={n}"])


def _tensor_subjects(c: _Ctx):
    """按用例里出现的顺序列出张量主体名。"""
    return dict.fromkeys([e.get("name") for case in c.cases for e in _inputs(case)])


def _tensor_entries(c: _Ctx, name):
    return [e for e in (_by_name(case).get(name) for case in c.cases)
            if e is not None and e.get("type") in TENSOR_TYPES]


def _rule_shape_axis_diversity(c: _Ctx) -> Dict[str, Any]:
    """规则 2：输出张量豁免（单列占比，不参与 GAP 判定）。"""
    rule = c.spec.rule("shape_axis_diversity.v1")
    details, gaps, eligible = {}, [], 0
    for name in _tensor_subjects(c):
        if not name:
            continue
        entries = _tensor_entries(c, name)
        if not entries:
            continue
        is_derived = name in c.derived_outputs
        fingerprints = [tuple(e.get("shape") or []) for e in entries]
        unique = len(set(fingerprints))
        ratio = unique / len(fingerprints) if fingerprints else 0.0
        details[name] = {"unique": unique, "total": len(fingerprints), "ratio": round(ratio, 4),
                         "derived": is_derived}
        if is_derived:
            continue
        eligible += 1
        if ratio < rule.threshold:
            gaps.append(f"{name}: 唯一率 {ratio:.2f} < {rule.threshold}")
    if eligible == 0:
        return _result(rule, "NOT_APPLICABLE",
                       {"reason": "no input tensor subjects (output tensors exempt)",
                        "subjects": details})
    return _result(rule, "GAP" if gaps else "PASS", details, gaps)


def _preferred_shape_capacity(rank: int, preferred: Sequence[int], limit: int) -> int:
    """rank 维、元素数不超过 limit 的“全优选形状”种数；rank ≥ 4 取下界（前面补 1）。"""
    values = [int(v) for v in preferred if 0 < int(v) <= limit]
    if rank <= 0 or not values:
        return 0
    if rank == 1:
        return len(values)
    if rank == 2:
        return sum(1 for a in values for b in values if a * b <= limit)
    if rank == 3:
        return sum(1 for a in values for b in values if a * b <= limit
                   for c in values if a * b * c <= limit)
    # rank ≥ 4：低维形状前面补 1（1 是优选值，乘积不变）得到互不相同的形状
    return (_preferred_shape_capacity(3, values, limit)
            + _preferred_shape_capacity(2, values, limit)
            + _preferred_shape_capacity(1, values, limit)
            + (1 if 1 in values else 0))


def _preferred_capacity_conflict(entries, preferred: Sequence[int], unique_threshold: float,
                                 ratio_threshold: float, limit: int) -> Optional[Dict[str, Any]]:
    """规则 2（shape 互异率）与规则 3（优选轴值占比）能否同时满足；不能则返回冲突明细。

    按维度数分组。每组先用掉全部“全优选形状”（每条贡献 d 个优选槽）；剩下的用例要么重复
    （规则 2 允许 N − ⌈阈值×N⌉ 条重复，重复全优选形状最划算，每条比互异的非全优选形状多
    1 个优选槽），要么是互异的非全优选形状（每条最多 d − 1 个优选槽）。由此得到优选槽位数
    的上限；上限低于规则 3 需要的数，就是容量冲突——规则本身做不到，与生成器无关。

    limit 用单张量元素数上限（2^31）：列表张量和 32 GiB 的上限更紧，这里故意取松，
    只会少判不可达，不会把真 GAP 误标成不可达。
    """
    n = len(entries)
    if n <= 0:
        return None
    by_rank = Counter(len(e.get("shape") or []) for e in entries
                      if isinstance(e.get("shape"), list))
    required_unique = math.ceil(unique_threshold * n)
    duplicates = max(0, n - required_unique)
    total_slots = base_hits = spare = 0
    per_rank: Dict[str, Dict[str, int]] = {}
    for rank, count in sorted(by_rank.items()):
        if rank <= 0:
            continue
        capacity = _preferred_shape_capacity(rank, preferred, limit)
        used = min(count, capacity)
        rest = count - used
        total_slots += count * rank
        base_hits += used * rank + rest * (rank - 1)
        if used > 0:
            spare += rest
        per_rank[str(rank)] = {"cases": count, "all_preferred_shapes": capacity,
                               "used": used, "rest": rest}
    if total_slots <= 0:
        return None
    max_hits = base_hits + min(duplicates, spare)
    required_hits = math.ceil(ratio_threshold * total_slots)
    if max_hits >= required_hits:
        return None
    return {
        "kind": "preferred_vs_unique_capacity",
        "required_unique_shapes": required_unique,
        "required_preferred_hits": required_hits,
        "available_preferred_values": len({int(v) for v in preferred}),
        "max_preferred_hits_given_unique": max_hits,
        "total_slots": total_slots,
        "per_rank": per_rank,
    }


def _rule_shape_axis_ratio(c: _Ctx) -> Dict[str, Any]:
    """规则 3：输出张量豁免；容量冲突（规则 2 与规则 3 争同一个轴值）的主体记为不可达。"""
    rule = c.spec.rule("shape_axis_ratio.v1")
    preferred = set(c.spec.preferred_axis_values)
    details, gaps, unreachable, eligible = {}, [], [], 0
    for name in _tensor_subjects(c):
        if not name:
            continue
        entries = _tensor_entries(c, name)
        if not entries:
            continue
        slots = 0
        hits = 0
        for entry in entries:
            for dim in entry.get("shape") or []:
                if isinstance(dim, int):
                    slots += 1
                    if dim in preferred:
                        hits += 1
        if slots == 0:
            continue
        is_derived = name in c.derived_outputs
        ratio = hits / slots
        details[name] = {"slots": slots, "preferred": hits, "ratio": round(ratio, 4),
                         "derived": is_derived}
        if not is_derived and ratio < rule.threshold:
            conflict = _preferred_capacity_conflict(
                entries, sorted(preferred),
                float(c.spec.rule("shape_axis_diversity.v1").threshold),
                float(rule.threshold), ELEMENT_LIMIT)
            if conflict:
                details[name]["capacity_conflict"] = conflict
        if is_derived:
            continue
        eligible += 1
        if ratio < rule.threshold:
            if details[name].get("capacity_conflict"):
                # 该主体的未达标只由容量冲突造成：改记为不可达，不算 GAP
                unreachable.append(name)
            else:
                gaps.append(f"{name}: 优选轴值占比 {ratio:.2f} < {rule.threshold}")
    if eligible == 0:
        return _result(rule, "NOT_APPLICABLE",
                       {"reason": "no input tensor slots (output tensors exempt)",
                        "subjects": details})
    if unreachable:
        details["__unreachable__"] = unreachable
    # 只有全部未达标行都是容量冲突时才是 UNREACHABLE；还有别的未达标行就仍是 GAP
    status = "GAP" if gaps else ("UNREACHABLE" if unreachable else "PASS")
    return _result(rule, status, details, gaps)


def _quota_rule(c: _Ctx, rule, decls, declared, count, label: str, *, str_keys: bool = True,
                observed_str: bool = False, with_slots: bool = False,
                empty: str = "fallback", empty_reason: str = "") -> Dict[str, Any]:
    """配额类规则（4、5、11、16、18）的公共部分。

    declared(decl) 给声明值；count(entries) 给 (计数, 分母)；支持集按计划过滤；
    派生参数和等式绑定的跟随者的未达标项记为可豁免。
    """
    details, gaps, exempt, subjects = {}, [], [], 0
    key = str if str_keys else (lambda k: k)
    for decl in decls:
        entries = _param_entries(c.cases, decl.name)
        if not entries:
            continue
        supported = _planned_values(c.planned, rule.id, decl.name, declared(decl))
        if not supported:
            continue
        subjects += 1
        counts, total = count(entries)
        weights = {v: weight_for(rule.weights, v) for v in supported}
        q, bands = quota_targets(total, weights, c.tau)
        param_gaps = _param_counts(list(counts.items()), bands)
        unknown = [k for k in counts if k not in supported]
        if unknown:
            param_gaps.append(f"出现未声明 {label}: {unknown}")
        info: Dict[str, Any] = {}
        if with_slots:
            info["slots"] = total
        info["targets"] = {key(k): round(v, 2) for k, v in q.items()}
        info["bands"] = {key(k): list(v) for k, v in bands.items()}
        info["observed"] = ({str(k): v for k, v in counts.items()} if observed_str else dict(counts))
        locked_detail = _joint_locked(c.planned, rule.id, decl.name)
        if locked_detail is not None:
            _mark_joint_locked(info, locked_detail)
        details[decl.name] = info
        _record_param(info, decl.name, param_gaps, c.derived_outputs, gaps, exempt, c.planned, rule.id)
    if subjects == 0:
        if empty == "not_applicable":
            return _result(rule, "NOT_APPLICABLE", {"reason": empty_reason})
        reasons = _unreachable_reasons(c.planned, rule.id)
        return _result(rule, "UNREACHABLE" if reasons else "UNVERIFIABLE",
                       {"reason": empty_reason, "unreachable": reasons})
    return _result(rule, "GAP" if gaps else "PASS", details, gaps, exempt)


def _rule_tensor_dtype(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("tensor_dtype.v1")
    if not c.decls.tensors:
        return _result(rule, "NOT_APPLICABLE", {"reason": "no tensor params"})
    return _quota_rule(
        c, rule, c.decls.tensors,
        declared=lambda d: [x for x in d.dtype_raw if x],
        # 分母取该参数实际出现的条目数（可选参数会有一半用例缺席）
        count=lambda entries: (Counter(str(e.get("dtype")) for e in entries), len(entries)),
        label="dtype", empty_reason="no dtype declarations")


def _rule_tensor_ndim(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("tensor_ndim.v1")
    if not c.decls.tensors:
        return _result(rule, "NOT_APPLICABLE", {"reason": "no tensor params"})

    def _count(entries):
        counts = Counter(len(e.get("shape") or []) for e in entries
                         if isinstance(e.get("shape"), list))
        kept = Counter({k: v for k, v in counts.items() if k >= 1})
        # shape=[]（rank-0）不计入：分母是 rank ≥ 1 的条目数
        return kept, sum(kept.values())

    return _quota_rule(
        c, rule, c.decls.tensors,
        declared=lambda d: [x for x in d.dims if isinstance(x, int) and 1 <= x <= 8],
        count=_count, label="维度数", observed_str=True,
        empty_reason="no dimension declarations")


def _rule_tensor_format(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("tensor_format.v1")
    return _quota_rule(
        c, rule, c.decls.tensors,
        declared=lambda d: [f.upper() for f in d.formats if f],
        count=lambda entries: (Counter(str(e.get("format") or "").upper() for e in entries),
                               len(entries)),
        label="format", str_keys=False, empty="not_applicable", empty_reason="no format domain")


def _rule_optional_presence(c: _Ctx) -> Dict[str, Any]:
    """规则 9：出现和缺席均分（q = N/2），两边都要落在判定带内。"""
    rule = c.spec.rule("optional_presence.v4")
    details, gaps, subjects = {}, [], 0
    q = c.n / 2.0
    band = judgment_band(q, c.tau)
    for decl in c.decls.optional:
        if _plan_status(c.planned, rule.id, decl.name) == "unreachable":
            continue
        entries = _param_entries(c.cases, decl.name)
        present = len(entries)
        if present == 0 and c.n == 0:
            continue
        subjects += 1
        absent = c.n - present
        details[decl.name] = {"present": present, "absent": absent,
                              "bands": {"present": list(band), "absent": list(band)}}
        if not (band[0] <= present <= band[1]):
            gaps.append(f"{decl.name}: 出现 {present} 条，不在允许范围 [{band[0]}, {band[1]}]")
        if not (band[0] <= absent <= band[1]):
            gaps.append(f"{decl.name}: 缺席 {absent} 条，不在允许范围 [{band[0]}, {band[1]}]")
    reasons = _unreachable_reasons(c.planned, rule.id)
    if subjects == 0:
        return _result(rule, "UNREACHABLE" if reasons else "NOT_APPLICABLE",
                       {"reason": "no optional input params", "unreachable": reasons})
    return _result(rule, "GAP" if gaps else "PASS", details, gaps)


def _rule_scalar_uniqueness(c: _Ctx) -> Dict[str, Any]:
    """规则 10：口径与规划器一致——优先用生成侧计划的逐值配额目标，没有计划就用共用的
    有限小域判定；点数 ≤ 2 或探测后没有可用值，标不可达。"""
    rule = c.spec.rule("non_enum_scalar_uniqueness.v2")
    details, gaps, subjects, unreachable = {}, [], 0, []
    threshold = float(rule.threshold)
    for decl in c.decls.scalars:
        entries = _param_entries(c.cases, decl.name)
        if not entries:
            continue
        values = []
        non_numeric = 0
        for e in entries:
            rv = e.get("range_values")
            if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                values.append(float(rv))
            else:
                non_numeric += 1
        if not values:
            # 数值标量必须是具体数值；列表 / 模型名 / None 不能静默跳过（否则整类参数
            # 会从规则 10 里消失，退出 UNVERIFIABLE 假绿）。
            subjects += 1
            details[decl.name] = {"mode": "invalid", "reason": "range_values 不是数值",
                                  "total": len(entries)}
            gaps.append(f"{decl.name}: range_values 不是数值（{non_numeric}/{len(entries)}）")
            continue
        subjects += 1
        if non_numeric:
            gaps.append(f"{decl.name}: {non_numeric}/{len(entries)} 条 range_values 不是数值")
        plan_entry = (c.planned.get(rule.id) or {}).get(decl.name) or {}
        points: Optional[List[float]] = None
        if plan_entry.get("status") == "planned" and plan_entry.get("targets"):
            try:
                points = [float(k) for k in plan_entry["targets"]]
            except (TypeError, ValueError):
                points = None
        if points is None:
            small, reason = small_domain_values(
                decl.allowed_type, decl.allowed, decl.dtype_raw, decl.model_range, c.n, threshold)
            if reason == "too_few":
                # 点数 ≤ 2：不发配额也不判唯一率 → 不可达
                details[decl.name] = {"mode": "unreachable", "reason": "取值点数 ≤ 2",
                                      "observed": dict(Counter(values))}
                unreachable.append(decl.name)
                continue
            if small and (plan_entry.get("extra") or {}).get("mode") == "uniqueness":
                # 生成侧探测后一个可用值都没有：不可达，可接受
                details[decl.name] = {"mode": "unreachable", "reason": "有限小域里的取值都不可达",
                                      "observed": dict(Counter(values))}
                unreachable.append(decl.name)
                continue
            points = [float(v) for v in small] if small else None
        if points:
            counts = Counter(values)
            weights = {p: 1.0 for p in points}
            # 分母 = 该参数实际出现的条数（可选参数会有一半用例缺席），与规划侧一致
            q, bands = quota_targets(len(entries), weights, c.tau)
            param_gaps = _param_counts([(float(k), v) for k, v in counts.items()], bands)
            for p in points:
                if counts.get(float(p), 0) < 1:
                    param_gaps.append(f"{p}: 未出现")
            details[decl.name] = {"mode": "small_domain", "points": len(points),
                                  "observed": dict(counts)}
            gaps.extend(f"{decl.name}: {g}" for g in param_gaps)
            continue
        unique = len(set(values))
        ratio = unique / len(values)
        details[decl.name] = {"mode": "uniqueness", "unique": unique, "total": len(values),
                              "ratio": round(ratio, 4)}
        if ratio < threshold:
            gaps.append(f"{decl.name}: 唯一率 {ratio:.2f} < {rule.threshold}")
    if subjects == 0:
        if not c.decls.scalars:
            # 算子根本没有非枚举数值标量参数（Abs/Einsum/Resize/Foreach 等）：
            # 规则 10 不涉及，归 NOT_APPLICABLE，不再记 UNVERIFIABLE。
            return _result(rule, "NOT_APPLICABLE",
                           {"reason": "no numeric scalar parameters"})
        # 声明了 numeric scalar，但没有任何用例携带它（如全缺席的 optional）：
        # 仍然无法验证，保留 UNVERIFIABLE。
        return _result(rule, "UNVERIFIABLE", {"reason": "no numeric scalar values"})
    if unreachable:
        details["__unreachable__"] = unreachable
    for decl in c.decls.scalars:
        locked_detail = _joint_locked(c.planned, rule.id, decl.name)
        if locked_detail is not None and isinstance(details.get(decl.name), dict):
            _mark_joint_locked(details[decl.name], locked_detail)
    status = "GAP" if gaps else (
        "UNREACHABLE" if len(unreachable) == subjects else "PASS")
    return _result(rule, status, details, gaps)


def _rule_range_distribution(c: _Ctx) -> Dict[str, Any]:
    """规则 12：分母 = 有浮点 dtype 的用例数（与规划侧 eligible 同口径）；全 0 张量不计入任何档。"""
    rule = c.spec.rule("range_distribution.v1")
    float_decls = {d.name: d for d in c.decls.float_tensors}
    counts = Counter()
    eligible = full_zero = classified = unclassified = 0
    for case in c.cases:
        entries = _by_name(case)
        float_entries = [(name, e) for name, e in entries.items()
                         if name in float_decls and e.get("type") in TENSOR_TYPES
                         and is_float_dtype(e.get("dtype"))]
        if not float_entries:
            continue
        eligible += 1
        if any(_is_full_zero(e.get("range_values")) for _, e in float_entries):
            # 一条全 0 张量不计入任何分布档
            full_zero += 1
            continue
        bucket = _classify_bucket(float_entries, float_decls, rule)
        if bucket is None:
            unclassified += 1
            continue
        classified += 1
        counts[bucket] += 1
    denominator = eligible - full_zero
    buckets = _planned_values(c.planned, rule.id, "__float_group__", list(rule.distributions))
    weights = {name: weight_for(rule.weights, name) for name in buckets}
    q, bands = quota_targets(denominator, weights, c.tau)
    details = {
        "denominator": "float_dtype_cases",
        "eligible": eligible,
        "full_zero": full_zero,
        "denominator_cases": denominator,
        "classified": classified,
        "unclassified": unclassified,
        "targets": {k: round(v, 2) for k, v in q.items()},
        "bands": {k: list(v) for k, v in bands.items()},
        "observed": dict(counts),
    }
    if denominator == 0:
        return _result(rule, "NOT_APPLICABLE",
                       dict(details, reason="no float tensor distribution"))
    # 分类不了的 eligible 用例不进任何档：对应档的实际数偏低，照常按判定带判 GAP
    gaps = _param_counts(list(counts.items()), bands)
    return _result(rule, "GAP" if gaps else "PASS", details, gaps)


def _rule_enum_value_share(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("enum_value_share.v1")
    details, gaps, subjects = {}, [], 0
    for decl in c.decls.enums:
        entries = _param_entries(c.cases, decl.name)
        if not entries:
            continue
        declared = [v for v in decl.allowed if not isinstance(v, (list, dict))]
        if decl.model_range:
            allowed_set = set(v for v in decl.model_range if not isinstance(v, (list, dict)))
            declared = [v for v in declared if v in allowed_set] or list(allowed_set)
        declared = _planned_values(c.planned, rule.id, decl.name, declared)
        if not declared:
            continue
        subjects += 1
        counts = Counter(enum_value_key(e.get("range_values")) for e in entries)
        # 声明取值归一后可能合并（FLOAT 与 FLOAT32 写法不同、取值相同）：合并后的份额相加
        groups: Dict[Any, List[Any]] = {}
        for value in declared:
            groups.setdefault(enum_value_key(value), []).append(value)
        weights = {key: float(len(spellings)) for key, spellings in groups.items()}
        # 分母 = 该参数实际出现的条数（可选参数出现/缺席均分后不再是 N；非可选参数两者相等）
        q, bands = quota_targets(len(entries), weights, c.tau)
        param_gaps = []
        for key, spellings in groups.items():
            count = counts.get(key, 0)
            low, high = bands[key]
            label = "/".join(str(v) for v in spellings)
            if count < 1:
                param_gaps.append(f"{label}: 未出现")
            elif not (low <= count <= high):
                param_gaps.append(f"{label}: 实际 {count}，允许范围 [{low}, {high}]")
        details[decl.name] = {
            "targets": {str(k): round(v, 2) for k, v in q.items()},
            "bands": {str(k): list(v) for k, v in bands.items()},
            "observed": {str(k): v for k, v in counts.items()},
        }
        merged = {str(k): [str(v) for v in spellings]
                  for k, spellings in groups.items() if len(spellings) > 1}
        if merged:
            details[decl.name]["merged_spellings"] = merged
        gaps.extend(f"{decl.name}: {g}" for g in param_gaps)
    if subjects == 0:
        return _result(rule, "NOT_APPLICABLE", {"reason": "no enum params"})
    for decl in c.decls.enums:
        locked_detail = _joint_locked(c.planned, rule.id, decl.name)
        if locked_detail is not None and isinstance(details.get(decl.name), dict):
            _mark_joint_locked(details[decl.name], locked_detail)
    return _result(rule, "GAP" if gaps else "PASS", details, gaps)


def _rule_tensorlist_length(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("tensorlist_length.v1")
    details, gaps, subjects = {}, [], 0
    for decl in c.decls.list_tensors:
        entries = _param_entries(c.cases, decl.name)
        if not entries:
            continue
        if _plan_status(c.planned, rule.id, decl.name) == "unreachable":
            continue
        buckets = list(rule.buckets)
        supported_idx = (_length_buckets_from_values(decl.lengths, buckets)
                         if decl.lengths else _supported_length_buckets(decl.array_length, buckets))
        planned_idx = _planned_values(c.planned, rule.id, decl.name, [str(i) for i in supported_idx])
        supported_idx = [i for i in supported_idx if str(i) in planned_idx]
        if not supported_idx:
            continue
        subjects += 1
        counts = Counter()
        for e in entries:
            length = e.get("length")
            if not isinstance(length, int):
                continue
            idx = _bucket_index(length, buckets)
            if idx is not None:
                counts[idx] += 1
        weights = {idx: 1.0 for idx in sorted(supported_idx)}
        # 分母 = 该参数实际出现的条数（可选参数会有一半用例缺席），与规划侧一致
        q, bands = quota_targets(len(entries), weights, c.tau)
        param_gaps = _param_counts(list(counts.items()), bands)
        details[decl.name] = {
            "targets": {str(k): round(v, 2) for k, v in q.items()},
            "bands": {str(k): list(v) for k, v in bands.items()},
            "observed": {str(k): v for k, v in counts.items()},
            "supported": sorted(supported_idx),
        }
        gaps.extend(f"{decl.name}: {g}" for g in param_gaps)
    reasons = _unreachable_reasons(c.planned, rule.id)
    if subjects == 0:
        return _result(rule, "UNREACHABLE" if reasons else "NOT_APPLICABLE",
                       {"reason": "no list tensor length declarations", "unreachable": reasons})
    return _result(rule, "GAP" if gaps else "PASS", details, gaps)


def _rule_tensorlist_length_ratio(c: _Ctx) -> Dict[str, Any]:
    """规则 15：每个 list(Tensor) 参数各自算长度档覆盖率。

    分母 = 该参数支持的等价类数（有模型长度域按模型域落在哪些桶，否则按声明的
    array_length），要求覆盖 ≥ 阈值。
    """
    rule = c.spec.rule("tensorlist_length_ratio.v1")
    buckets = list(c.spec.rule("tensorlist_length.v1").buckets)
    details, gaps, subjects = {}, [], 0
    for decl in c.decls.list_tensors:
        if _plan_status(c.planned, "tensorlist_length.v1", decl.name) == "unreachable":
            continue
        if decl.lengths:
            supported = set(_length_buckets_from_values(decl.lengths, buckets))
        else:
            supported = set(_supported_length_buckets(decl.array_length, buckets))
        if not supported:
            continue
        hit = set()
        for entry in _param_entries(c.cases, decl.name):
            if entry.get("type") not in LIST_TENSOR_TYPES:
                continue
            idx = _bucket_index(entry.get("length"), buckets)
            if idx is not None:
                hit.add(idx)
        subjects += 1
        required = math.ceil(rule.threshold * len(supported))
        hit_in_supported = hit & supported
        details[decl.name] = {
            "supported": sorted(supported), "hit": sorted(hit_in_supported),
            "required": required,
            "supported_source": "model" if decl.lengths else "declared",
        }
        if len(hit_in_supported) < required:
            gaps.append(f"{decl.name}: 长度档覆盖 {len(hit_in_supported)}/{len(supported)}，"
                        f"要求 ≥ {required}")
    if subjects == 0:
        return _result(rule, "UNREACHABLE" if c.decls.list_tensors else "NOT_APPLICABLE",
                       {"reason": "no supported length buckets"})
    return _result(rule, "GAP" if gaps else "PASS", details, gaps)


def _slot_length(entry: Dict[str, Any]) -> int:
    length = entry.get("length")
    return length if isinstance(length, int) and length > 0 else 1


def _rule_tensorlist_dtype(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("tensorlist_dtype.v1")

    def _count(entries):
        counts, slots = Counter(), 0
        for e in entries:
            length = _slot_length(e)
            counts[str(e.get("dtype"))] += length
            slots += length
        return counts, slots

    return _quota_rule(
        c, rule, c.decls.list_tensors,
        declared=lambda d: [x for x in d.dtype_raw if x],
        count=_count, label="dtype", with_slots=True,
        empty="not_applicable", empty_reason="no list tensor dtype")


def _coverage_ratio_rule(c: _Ctx, rule, supported: set, reachable: set, hit: set,
                         label: str, empty_reason: str) -> Dict[str, Any]:
    """覆盖类规则（17、19）的公共部分：分母用计划可达集（没有计划时退回声明支持集）。"""
    if not supported:
        return _result(rule, "NOT_APPLICABLE", {"reason": empty_reason})
    use_reachable = bool(reachable)
    base = set(reachable) if use_reachable else set(supported)
    required = math.ceil(rule.threshold * len(base))
    hit_in = hit & base
    gaps = []
    if len(hit_in) < required:
        gaps.append(
            f"{label}覆盖 {len(hit_in)}/{len(base)}，要求 ≥ {required}"
            f"（声明 {len(supported)} 个，计划可达 {len(reachable)} 个）")
    details = {"supported": sorted(supported), "planned_reachable": sorted(reachable),
               "hit": sorted(hit_in), "required": required,
               "supported_source": "planned_reachable" if use_reachable else "declared"}
    return _result(rule, "GAP" if gaps else "PASS", details, gaps)


def _has_plan_entry(c: _Ctx, rule_id: str, names: Iterable[str]) -> bool:
    """这些主体里有没有任何一个带了生成侧计划目标（没有计划时覆盖类规则退回声明支持集）。"""
    return any(_plan_status(c.planned, rule_id, name) in ("planned", "follows") for name in names)


def _rule_tensorlist_dtype_ratio(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("tensorlist_dtype_ratio.v1")
    supported, reachable, hit = set(), set(), set()
    for decl in c.decls.list_tensors:
        supported |= set(decl.dtype_raw)
        reachable |= set(_planned_values(
            c.planned, "tensorlist_dtype.v1", decl.name, [d for d in decl.dtype_raw if d]))
    if not _has_plan_entry(c, "tensorlist_dtype.v1", [d.name for d in c.decls.list_tensors]):
        reachable = set()
    for case in c.cases:
        for e in _inputs(case):
            if e.get("type") in LIST_TENSOR_TYPES:
                hit.add(str(e.get("dtype")))
    return _coverage_ratio_rule(c, rule, supported, reachable, hit,
                                "元素 dtype ", "no list tensor dtype domains")


def _rule_tensorlist_ndim(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("tensorlist_ndim.v1")

    def _count(entries):
        counts, slots = Counter(), 0
        for e in entries:
            shape = e.get("shape")
            if not isinstance(shape, list) or len(shape) == 0:
                continue
            length = _slot_length(e)
            counts[len(shape)] += length
            slots += length
        return counts, slots

    return _quota_rule(
        c, rule, c.decls.list_tensors,
        declared=lambda d: [x for x in d.dims if isinstance(x, int) and 1 <= x <= 8],
        count=_count, label="维度数", observed_str=True, with_slots=True,
        empty="not_applicable", empty_reason="no list tensor dimensions")


def _rule_tensorlist_ndim_ratio(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("tensorlist_ndim_ratio.v1")
    supported, reachable, hit = set(), set(), set()
    for decl in c.decls.list_tensors:
        declared = {d for d in decl.dims if isinstance(d, int) and 1 <= d <= 8}
        supported |= declared
        reachable |= set(_planned_values(
            c.planned, "tensorlist_ndim.v1", decl.name, sorted(declared)))
    if not _has_plan_entry(c, "tensorlist_ndim.v1", [d.name for d in c.decls.list_tensors]):
        reachable = set()
    for case in c.cases:
        for e in _inputs(case):
            if e.get("type") in LIST_TENSOR_TYPES and isinstance(e.get("shape"), list) and e.get("shape"):
                hit.add(len(e.get("shape")))
    return _coverage_ratio_rule(c, rule, supported, reachable, hit,
                                "元素维度数", "no list tensor dimension domains")


# 生成报告 generation["rule20"]["skipped"] 里表示"元素形状在结构上改不了"的参数级原因
RULE20_STRUCTURAL_SKIPS = frozenset({
    "constraint_indexes_list_element",
    "transpose_declared",
    "storage_or_axis_values_present",
})


def _rule20_structural_skips(c: _Ctx) -> Dict[str, str]:
    """生成侧因结构性原因跳过逐元素 shape 的参数 {参数名: 原因}。"""
    rule20 = (getattr(c, "generation", None) or {}).get("rule20")
    skipped = rule20.get("skipped") if isinstance(rule20, dict) else None
    if not isinstance(skipped, dict):
        return {}
    return {name: reason for name, reason in skipped.items()
            if isinstance(reason, str) and reason in RULE20_STRUCTURAL_SKIPS}


def _rule_tensorlist_shape_unique(c: _Ctx) -> Dict[str, Any]:
    """规则 20：每个 list(Tensor) 参数的元素形状流指纹唯一率。

    生成侧因结构性原因（约束按下标写元素、转置、storage_shape/axis_values）改不了元素形状的
    参数，未达标记为不可达；全部未达标都是结构性时规则状态为 UNREACHABLE，否则仍是 GAP。
    """
    rule = c.spec.rule("tensorlist_shape_unique.v2")
    details, gaps, unreachable, subjects = {}, [], [], 0
    structural = _rule20_structural_skips(c)
    for decl in c.decls.list_tensors:
        entries = _param_entries(c.cases, decl.name)
        if not entries:
            continue
        fingerprints: List[Tuple[int, ...]] = []
        for entry in entries:
            shapes = entry.get("element_shapes")
            if isinstance(shapes, list) and shapes:
                for shape in shapes:
                    if isinstance(shape, list):
                        fingerprints.append(tuple(shape))
            else:
                # 无逐元素字段：沿用当前模型（各元素共用公共 shape）逐元素重复计数
                shape = entry.get("shape")
                if isinstance(shape, list):
                    length = entry.get("length")
                    count = length if isinstance(length, int) and length > 0 else 1
                    fingerprints.extend([tuple(shape)] * count)
        if not fingerprints:
            continue
        subjects += 1
        unique = len(set(fingerprints))
        ratio = unique / len(fingerprints)
        details[decl.name] = {"unique": unique, "total": len(fingerprints),
                              "ratio": round(ratio, 4),
                              "has_element_shapes": any(
                                  isinstance(e.get("element_shapes"), list) for e in entries)}
        if ratio < float(rule.threshold or 0.8):
            reason = structural.get(decl.name)
            if reason:
                details[decl.name]["unreachable_reason"] = reason
                unreachable.append(decl.name)
            else:
                gaps.append(f"{decl.name}: 元素形状指纹唯一率 {ratio:.2f} < {rule.threshold}")
    reasons = _unreachable_reasons(c.planned, rule.id)
    if subjects == 0:
        # 无列表张量参数：不适用；有列表参数但不可达时按不可达（尚无独立规划目标）
        return _result(rule, "UNREACHABLE" if reasons else "NOT_APPLICABLE",
                       {"reason": "no list tensor element shapes", "unreachable": reasons})
    if unreachable:
        details["__unreachable__"] = unreachable
    status = "GAP" if gaps else ("UNREACHABLE" if unreachable else "PASS")
    return _result(rule, status, details, gaps)


def _rule_byte_limit(c: _Ctx) -> Dict[str, Any]:
    rule = c.spec.rule("tensorlist_byte_limit.v1")
    limit = byte_limit_bytes(c.spec)
    exceeded, unverifiable_cases = [], 0
    for case in c.cases:
        total = case_tensor_bytes(_inputs(case))
        if total is None:
            unverifiable_cases += 1
            continue
        if total > limit:
            exceeded.append({"case_id": case.get("id"), "bytes": total})
    if not c.cases:
        return _result(rule, "NOT_APPLICABLE", {"reason": "no cases"})
    if unverifiable_cases == len(c.cases):
        return _result(rule, "UNVERIFIABLE", {"reason": "dynamic or missing shapes",
                                              "cases": unverifiable_cases})
    return _result(rule, "GAP" if exceeded else "PASS", {
        "limit_gib": rule.limit_gib, "exceeded": exceeded,
        "unverifiable_cases": unverifiable_cases}, [
        f"{len(exceeded)} 条用例超过 {rule.limit_gib} GiB"] if exceeded else [])


# 规范序号 → 规则函数；没列的（6、7、8）按未实现报
_RULE_FUNCS = {
    1: _rule_normal_total,
    2: _rule_shape_axis_diversity,
    3: _rule_shape_axis_ratio,
    4: _rule_tensor_dtype,
    5: _rule_tensor_ndim,
    9: _rule_optional_presence,
    10: _rule_scalar_uniqueness,
    11: _rule_tensor_format,
    12: _rule_range_distribution,
    13: _rule_enum_value_share,
    14: _rule_tensorlist_length,
    15: _rule_tensorlist_length_ratio,
    16: _rule_tensorlist_dtype,
    17: _rule_tensorlist_dtype_ratio,
    18: _rule_tensorlist_ndim,
    19: _rule_tensorlist_ndim_ratio,
    20: _rule_tensorlist_shape_unique,
    21: _rule_byte_limit,
}


def measure(spec, cases: Sequence[Dict[str, Any]], constraints: Dict[str, Any],
            n_requested: Optional[int] = None, execution: Optional[Dict[str, Any]] = None,
            model: Optional[Dict[str, Any]] = None,
            generation: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """按规范序号逐条度量；单条规则出错只影响它自己（记 UNVERIFIABLE 和 rule_errors）。"""
    decls = Declarations(constraints or {}, model)
    planned = ((generation or {}).get("plan") or {}).get("targets") or {}
    _PLANNED_FILTER_WARNINGS.clear()
    # 规则 2、3、4、5、11、16、18 的豁免只认输出张量（算子算出来的）；
    # 生成报告 plan.derived_params 里的输入张量照常评
    derived_outputs = output_tensor_names(decls.params.values())
    n_cases = len(cases)
    n = int(n_requested) if isinstance(n_requested, int) and n_requested > 0 else n_cases
    tau = spec.tolerance
    effective_n = n_cases
    if isinstance(execution, dict):
        try:
            total = int(execution.get("total") or 0)
            failed = int(execution.get("failed") or 0)
            if total > 0:
                effective_n = max(0, total - failed)
        except (TypeError, ValueError):
            pass
    ctx = _Ctx(spec, cases, decls, planned, derived_outputs, n, tau, effective_n,
               generation)

    rules_out: List[Dict[str, Any]] = []
    rule_errors: List[Dict[str, str]] = []
    for index in range(1, 22):
        rule = spec.rule_by_index(index)
        func = _RULE_FUNCS.get(index)
        if func is None:
            rules_out.append(_result(rule, "NOT_IMPLEMENTED", {"reason": rule.reason}))
            continue
        try:
            rules_out.append(func(ctx))
        except Exception as exc:  # noqa: BLE001 - 一条规则出错不影响其余
            rule_errors.append({"rule_id": rule.id, "error": f"{type(exc).__name__}: {exc}"})
            rules_out.append(_result(rule, "UNVERIFIABLE",
                                     {"reason": f"规则计算出错: {type(exc).__name__}: {exc}"}))

    summary: Dict[str, int] = {}
    for item in rules_out:
        summary[item["status"]] = summary.get(item["status"], 0) + 1
    out = {
        "spec_version": spec.version,
        "spec_sha256": spec.sha256,
        "total_cases": n_cases,
        "n_requested": n,
        "effective_n": effective_n,
        "rules": rules_out,
        "summary": {
            "total_rules": len(rules_out),
            "pass": summary.get("PASS", 0),
            "gap": summary.get("GAP", 0),
            "not_applicable": summary.get("NOT_APPLICABLE", 0),
            "unreachable": summary.get("UNREACHABLE", 0),
            "unverifiable": summary.get("UNVERIFIABLE", 0),
            "not_implemented": summary.get("NOT_IMPLEMENTED", 0),
            "exempt": sum(len(item.get("exempt_detail") or []) for item in rules_out),
        },
    }
    if rule_errors:
        out["rule_errors"] = rule_errors
    if _PLANNED_FILTER_WARNINGS:
        out["plan_filter_warnings"] = list(_PLANNED_FILTER_WARNINGS)
    # 健康指标：不同行占比（21 条规则量不到拷贝行）
    try:
        _distinct = len({json.dumps(case.get("inputs"), sort_keys=True, default=str)
                         for case in cases})
        out["distinct_rows"] = _distinct
        out["distinct_ratio"] = round(_distinct / len(cases), 4) if cases else None
    except Exception:  # noqa: BLE001
        pass
    return out


class MeasureInputError(RuntimeError):
    """度量输入读不了（规范、用例、约束、执行结果）；校验脚本据此映射到退出码 2。"""

    def __init__(self, label: str, message: str):
        super().__init__(f"{label}: {message}")
        self.label = label
        self.message = message


def _requested_n(cases_path: Path, explicit: Optional[int]) -> Optional[int]:
    """请求的 N：显式给了就用；否则读 cases 同目录 generation_summary.json 的 requested_per_platform。"""
    if isinstance(explicit, int) and explicit > 0:
        return explicit
    summary_path = Path(cases_path).parent / "generation_summary.json"
    if summary_path.is_file():
        try:
            value = load_json(summary_path).get("requested_per_platform")
            if isinstance(value, int) and value > 0:
                return value
        except Exception:  # noqa: BLE001
            pass
    return None


def measure_report(cases_path, constraints_path=None, spec_path=None, n=None,
                   execution_path=None) -> Dict[str, Any]:
    """从文件路径到度量报告：读规范、用例、约束、执行结果，再调 measure。

    生成模型（atk_coverage_model.json）和生成报告（atk_coverage_generation.json）按 cases
    同目录存在与否读取，读不出来按缺失处理。规范或输入读不了时抛 MeasureInputError。
    """
    cases_path = Path(cases_path)
    try:
        spec = load_spec(spec_path)
    except Exception as exc:  # noqa: BLE001 - 规范读不了或结构不对
        raise MeasureInputError("SPEC_ERROR", str(exc)) from exc
    try:
        cases = extract_cases(load_json(cases_path))
    except Exception as exc:  # noqa: BLE001
        raise MeasureInputError("INPUT_ERROR", f"cannot load cases: {exc}") from exc
    constraints = {}
    if constraints_path:
        try:
            constraints = load_json(constraints_path)
        except Exception as exc:  # noqa: BLE001
            raise MeasureInputError("INPUT_ERROR", f"cannot load constraints: {exc}") from exc
    execution = None
    if execution_path:
        try:
            execution = load_json(execution_path)
        except Exception as exc:  # noqa: BLE001
            raise MeasureInputError("INPUT_ERROR", f"cannot load execution: {exc}") from exc

    model = None
    model_path = cases_path.parent / "atk_coverage_model.json"
    if model_path.is_file():
        try:
            model = load_json(model_path)
        except Exception:  # noqa: BLE001 - 模型文件损坏按缺失处理
            model = None
    generation = None
    generation_path = cases_path.parent / "atk_coverage_generation.json"
    if generation_path.is_file():
        try:
            generation = load_json(generation_path)
        except Exception:  # noqa: BLE001
            generation = None

    return measure(spec, cases, constraints, n_requested=_requested_n(cases_path, n),
                   execution=execution, model=model, generation=generation)


_RANGE_TOL = 1e-9


def _is_full_zero(range_values: Any) -> bool:
    """全 0 张量：range_values 是 0 或 [0, 0]。"""
    if isinstance(range_values, bool):
        return False
    if isinstance(range_values, (int, float)):
        return abs(float(range_values)) <= _RANGE_TOL
    if isinstance(range_values, (list, tuple)) and len(range_values) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in range_values):
        return all(abs(float(v)) <= _RANGE_TOL for v in range_values)
    return False


def _pair_matches(actual: Any, expected: Any) -> bool:
    if not (isinstance(actual, (list, tuple)) and len(actual) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in actual)):
        return False
    if not (isinstance(expected, (list, tuple)) and len(expected) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in expected)):
        return False
    a = sorted((float(actual[0]), float(actual[1])))
    e = sorted((float(expected[0]), float(expected[1])))
    return abs(a[0] - e[0]) <= _RANGE_TOL and abs(a[1] - e[1]) <= _RANGE_TOL


def _bucket_matches(entry: Dict[str, Any], definition: Dict[str, Any], bounds) -> bool:
    """条目是否符合该档：期望值（裁剪后）与实际值按 1e-9 比较；[-5, 5] 档按 outlier_values 区分。"""
    expected = clip_range_values(definition.get("range_values"), bounds)
    if expected is None:
        return False
    actual = entry.get("range_values")
    if isinstance(expected, dict):
        if not (isinstance(actual, dict) and actual.get("name") == expected.get("name")):
            return False
        exp_mean, act_mean = expected.get("mean"), actual.get("mean")
        if isinstance(exp_mean, (list, tuple)) and len(exp_mean) == 2 \
                and isinstance(act_mean, (list, tuple)) and len(act_mean) == 2:
            return _pair_matches(act_mean, exp_mean)
        return True
    if not _pair_matches(actual, expected):
        return False
    return bool(entry.get("outlier_values")) == bool(definition.get("outlier_values"))


def _classify_bucket(float_entries: Sequence[Tuple[str, Dict[str, Any]]],
                     float_decls: Dict[str, ParamDecl], rule) -> Optional[str]:
    """一条用例的分布档：按该参数声明区间裁剪后的期望值比对，取第一个能归档的浮点条目。

    float_entries 只含 dtype 实际为浮点的条目；一个都归档不了返回 None（记 unclassified）。
    """
    for name, entry in float_entries:
        decl = float_decls.get(name)
        bounds = declared_bounds(decl.allowed_type, decl.allowed) if decl is not None else None
        for bucket, definition in (rule.distributions or {}).items():
            if isinstance(definition, dict) and _bucket_matches(entry, definition, bounds):
                return bucket
    return None


def _bucket_index(length: Any, buckets) -> Optional[int]:
    if not isinstance(length, int):
        return None
    for idx, (lo, hi) in enumerate(buckets):
        if lo <= length <= hi:
            return idx
    return None


def _supported_length_buckets(array_length, buckets) -> List[int]:
    values: List[int] = []
    for item in array_length or ():
        if isinstance(item, int):
            values.append(item)
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            lo, hi = item[0], item[1]
            if isinstance(lo, int) and isinstance(hi, int):
                values.extend([lo, hi, (lo + hi) // 2])
    if not values:
        return list(range(len(buckets)))
    result = set()
    for value in values:
        idx = _bucket_index(value, buckets)
        if idx is not None:
            result.add(idx)
    return sorted(result)


def _length_buckets_from_values(values, buckets) -> List[int]:
    result = set()
    for value in values or ():
        idx = _bucket_index(value, buckets)
        if idx is not None:
            result.add(idx)
    return sorted(result)
