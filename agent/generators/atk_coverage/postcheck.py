"""求解后处理：规则 3 就近换优选值、规则 20 元素 shape、改后复核、落盘。"""

from __future__ import annotations

import math
import random
import re
import json
import os

from typing import Any, Dict, List, Optional, Sequence
from pathlib import Path

from .common import (
    constraint_exprs,
    flatten_inputs,
    BYTE_LIMIT,
    ELEMENT_LIMIT,
    LIST_ELEMENT_LIMIT,
    byte_limit_bytes,
    case_tensor_bytes,
    dtype_bytes,
    derive_seed,
    normalize_dtype,
    CoverageInputCaseConfig,
)

# ---- 规则 3、20 改形状 ----
def collect_constraint_exprs(rule, model) -> List[str]:
    exprs: List[str] = constraint_exprs(rule)
    for expr in (model or {}).get("constraints") or []:
        if isinstance(expr, str) and expr.strip():
            exprs.append(expr)
    return list(dict.fromkeys(exprs))


def _index_mentions(name: str, exprs: Sequence[str]) -> bool:
    import re

    pattern = re.compile(r"\b" + re.escape(name) + r"\s*\[")
    return any(pattern.search(expr) for expr in exprs)


def _build_codes_lenient(exprs: Sequence[str], param_names: Sequence[str]):
    """逐条编译：编译不了的约束单独剔除（记进 dropped），其余照常复核。

    规则 3 / 规则 20 的候选复核用这个版本：一条表达式编译失败不让整个算子放弃。
    返回 ``(eval_compiled, codes, kept_exprs, dropped)``。
    """
    from agent.generators.param_constraint_solve.case_expr_evaluator import (
        compile_constraint,
        eval_compiled,
    )

    codes: List[Any] = []
    kept: List[str] = []
    dropped: List[Dict[str, str]] = []
    for expr in exprs:
        try:
            codes.append(compile_constraint(expr, param_names))
            kept.append(expr)
        except Exception as exc:  # noqa: BLE001 - 编译失败 → 剔除这一条，其它照常
            dropped.append({"expr": expr[:240],
                            "error": f"{type(exc).__name__}: {exc}"[:240]})
    return eval_compiled, codes, kept, dropped



def _record_dropped(stats: Dict[str, Any], dropped: Sequence[Dict[str, str]]) -> None:
    if not dropped:
        return
    stats["compile_failed"] = int(stats.get("compile_failed", 0)) + len(dropped)
    samples = stats.setdefault("compile_failed_samples", [])
    seen = {item.get("expr") for item in samples}
    for item in dropped:
        if len(samples) >= 5:
            break
        if item.get("expr") in seen:
            continue
        seen.add(item.get("expr"))
        samples.append(item)


def _snapshot_case(case: Any, snapshots: Optional[Dict[Any, Any]]) -> Any:
    """规则 3 / 20 改写前留一份深拷贝，事后复核不过时整条撤回。"""
    case_id = getattr(case, "id", None)
    if snapshots is None or case_id is None:
        return case_id
    if case_id not in snapshots:
        snapshots[case_id] = case.model_copy(deep=True)
    return case_id


def _shape_exprs(plan) -> List[str]:
    return [expr for expr in collect_constraint_exprs(getattr(plan, "rule", None),
                                                      getattr(plan, "model", None))
            if ".shape" in expr]


def _reverify_case(case: Any, exprs: Sequence[str]) -> Optional[str]:
    """改写后的用例逐条复核 `.shape` 约束；返回不通过的表达式（全部通过返回 None）。

    fail-closed：False 和“判不了”都算不通过——求解后没有第二轮全量复核。
    """
    entries = flatten_inputs(getattr(case, "inputs", None))
    mapping = {getattr(e, "name", None): e for e in entries if getattr(e, "name", None)}
    eval_compiled, codes, kept, _dropped = _build_codes_lenient(exprs, list(mapping.keys()))
    ns = _namespace(mapping)
    for expr, code in zip(kept, codes):
        ok, _err = eval_compiled(code, ns)
        if ok is not True:
            return expr
    return None


def _namespace(mapping: Dict[str, Any]):
    from agent.generators.param_constraint_solve.case_expr_evaluator import build_namespace

    return build_namespace(mapping)


def _rule20_budgeted_trial(rng: random.Random, ndim: int,
                           preferred: Sequence[int], max_product: int) -> List[int]:
    """高维元素形状候选：边抽优选值边扣“剩余元素预算”。

    Foreach 的公共 shape 是 7–8 维、乘积已接近元素上限；逐轴独立抽优选值几乎必然
    乘积超限（宽随机更甚）。按剩余预算缩每一轴的上限后，候选天然满足
    element/list/byte 上限，再由全部 shape 约束复核兜底。
    """
    budget = max(1, int(max_product))
    trial: List[int] = []
    for _axis in range(ndim):
        options = [p for p in preferred if p <= budget]
        value = rng.choice(options) if options else 1
        trial.append(int(value))
        budget = max(1, budget // int(value))
    return trial


def apply_element_shapes(cases: Sequence[Any], plan, max_attempts: int = 64,
                         snapshots: Optional[Dict[Any, Any]] = None) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "enabled": False, "params": [], "skipped": {}, "cases_changed": 0,
        "elements_changed": 0, "elements_total": 0,
    }
    if not cases or plan is None:
        return stats
    spec = getattr(plan, "spec", None)
    try:
        rule = spec.rule("tensorlist_shape_unique.v2")
    except Exception:  # noqa: BLE001
        return stats
    if not getattr(rule, "implemented", False):
        return stats
    stats["enabled"] = True
    list_names = {p.name for p in getattr(plan.subjects, "list_tensors", ())}
    if not list_names:
        return stats
    # 只复核与“形状”有关的约束：其它约束（dtype/枚举/range）与元素形状无关，且求值器的
    # dtype 表示与文档大小写写法不一致，会误伤“判不了就不改”的基线。
    # 没有 `.shape` 约束也照常做：此时没有可复核的约束，候选只受元素数 / 列表 / 32 GiB
    # 上限和去重约束。
    exprs = _shape_exprs(plan)
    preferred = [int(v) for v in spec.preferred_axis_values]
    used: Dict[str, set] = {}
    # 先登记“全部”用例的公共 shape（包括还没处理到的后续用例）：
    # 候选只要撞了任何一个用例的原 shape，最终元素指纹唯一率就白改。
    for case in cases:
        for entry in flatten_inputs(getattr(case, "inputs", None)):
            name = getattr(entry, "name", None)
            shape = getattr(entry, "shape", None)
            if name in list_names and isinstance(shape, list):
                used.setdefault(name, set()).add(tuple(shape))
    equal_groups = _shape_equal_groups(exprs)
    max_axis = max(preferred) if preferred else 262145
    wide_attempts = min(8, max_attempts)

    for case in cases:
        entries = flatten_inputs(getattr(case, "inputs", None))
        mapping = {getattr(e, "name", None): e for e in entries if getattr(e, "name", None)}
        names = [n for n in mapping if n in list_names]
        if not names:
            continue
        eval_compiled, codes, _kept, dropped = _build_codes_lenient(exprs, list(mapping.keys()))
        _record_dropped(stats, dropped)
        orig = dict(mapping)
        replacements: Dict[int, Any] = {}
        processed = set()
        for name in names:
            if name in processed:
                continue
            entry = mapping.get(name)
            length = getattr(entry, "length", None)
            if not isinstance(length, int) or length <= 1:
                continue
            if not isinstance(getattr(entry, "shape", None), list) or not entry.shape:
                continue
            if _index_mentions(name, exprs):
                stats["skipped"][name] = "constraint_indexes_list_element"
                continue
            if getattr(entry, "is_transpose", False) or getattr(entry, "transpose_id", None):
                stats["skipped"][name] = "transpose_declared"
                continue
            if getattr(entry, "storage_shape", None) or getattr(entry, "axis_values", None):
                stats["skipped"][name] = "storage_or_axis_values_present"
                continue
            if getattr(entry, "element_shapes", None):
                continue
            orig_shape = [int(v) for v in entry.shape]
            if any(v <= 0 for v in orig_shape):
                continue
            # 同 shape 相等组的 list tensor 要一起换元素形状（如 Foreach x1Ref/x2）。
            # 只有“同 length、同当前 shape、都还没处理”的成员才并组；否则保守退化为单参数。
            group = [name]
            for member in sorted(equal_groups.get(name, ())):
                if member == name or member in processed or member not in mapping:
                    continue
                me = mapping[member]
                if member not in list_names:
                    continue
                if getattr(me, "element_shapes", None):
                    continue
                if getattr(me, "length", None) != length:
                    continue
                if [int(v) for v in (getattr(me, "shape", None) or [])] != orig_shape:
                    continue
                if _index_mentions(member, exprs):
                    continue
                if getattr(me, "is_transpose", False) or getattr(me, "transpose_id", None):
                    continue
                if getattr(me, "storage_shape", None) or getattr(me, "axis_values", None):
                    continue
                group.append(member)

            for member in group:
                if member not in stats["params"]:
                    stats["params"].append(member)
            stats["elements_total"] += length * len(group)

            ns = _namespace(mapping)
            baseline_ok = True
            for code in codes:
                ok, _err = eval_compiled(code, ns)
                if ok is not True:
                    baseline_ok = False
                    break
            if not baseline_ok:
                for member in group:
                    used.setdefault(member, set()).add(tuple(orig_shape))
                stats.setdefault("baseline_failed", 0)
                stats["baseline_failed"] += 1
                processed.update(group)
                continue

            rng = random.Random(derive_seed(getattr(plan, "seed", 42), "rule20",
                                            getattr(case, "id", None), name))
            byte_cap = BYTE_LIMIT
            for member in group:
                budget_bytes = dtype_bytes(getattr(mapping[member], "dtype", None))
                if isinstance(budget_bytes, int) and budget_bytes > 0:
                    byte_cap = min(byte_cap, BYTE_LIMIT // budget_bytes)
            product_limit = min(ELEMENT_LIMIT,
                                LIST_ELEMENT_LIMIT // max(1, length),
                                byte_cap)
            shapes: List[List[int]] = [list(orig_shape)]
            for _index in range(1, length):
                candidate: Optional[List[int]] = None
                for attempt in range(max_attempts):
                    if attempt < max_attempts - wide_attempts:
                        trial = _rule20_budgeted_trial(
                            rng, len(orig_shape), preferred, product_limit)
                    else:
                        # 39 个优选值在单轴/大 N 下会被用尽（原形状里全占了）：放宽到
                        # 1..NEW_PATH 上限内的合法整数，让规则 20 的“唯一率”可达。
                        trial = [rng.randint(1, max_axis) for _ in range(len(orig_shape))]
                    product = math.prod(trial)
                    if product > ELEMENT_LIMIT:
                        continue
                    if product * length > LIST_ELEMENT_LIMIT:
                        continue
                    fingerprint = tuple(trial)
                    if any(fingerprint in used.get(m, set()) for m in group):
                        continue
                    trial_mapping = dict(mapping)
                    trial_entries: Dict[str, Any] = {}
                    for m in group:
                        trial_entries[m] = mapping[m].model_copy(update={"shape": list(trial)})
                        trial_mapping[m] = trial_entries[m]
                    trial_ns = _namespace(trial_mapping)
                    good = True
                    for code in codes:
                        ok, _err = eval_compiled(code, trial_ns)
                        if ok is not True:
                            good = False
                            break
                    if not good:
                        continue
                    candidate = trial
                    break
                if candidate is not None:
                    shapes.append(candidate)
                    for m in group:
                        used.setdefault(m, set()).add(tuple(candidate))
                    stats["elements_changed"] += 1
                else:
                    shapes.append(list(orig_shape))
            if any(shapes[i] != orig_shape for i in range(1, length)):
                for m in group:
                    # element_shapes 只加在覆盖规则自己的 InputCaseConfig 子类上（共享模型不能泄漏该字段）
                    new_entry = CoverageInputCaseConfig(**mapping[m].model_dump())
                    new_entry.element_shapes = [list(s) for s in shapes]
                    replacements[id(orig[m])] = new_entry
                    mapping[m] = new_entry
                stats["cases_changed"] += 1
            processed.update(group)
        if replacements:
            case_id = _snapshot_case(case, snapshots)
            case.inputs = _replace_inputs(case.inputs, replacements)
            if case_id is not None:
                stats.setdefault("changed_case_ids", []).append(case_id)
    return stats

def _replace_inputs(value: Any, replacements: Dict[int, Any]) -> Any:
    """把 case.inputs（可能是嵌套 list）里被替换的输入换成 CoverageInputCaseConfig。"""
    if isinstance(value, list):
        return [_replace_inputs(item, replacements) for item in value]
    return replacements.get(id(value), value)


"""规则 3 的求解后修补：非优选轴值就近换成优选值。

逐条用例、逐个张量、逐个轴槽位：非优选值按距离从近到远试几个优选值。候选要同时满足：
元素数上限、整条用例不超过 32 GiB、不和别的用例的 shape 重复、
形状必须相等的同伴一起改、全部 `.shape` 约束仍为 True。过不了就保留原值。
派生张量（输出）本身不修，只在与主参数形状相等时跟着改。
"""


def _shape_equal_groups(exprs: Sequence[str]) -> Dict[str, frozenset]:
    """从约束里找 `A.shape == B.shape`，返回每个参数所在的"形状必须相等"组。"""
    pattern = re.compile(r"\b(\w+)\.shape\s*==\s*(\w+)\.shape\b")
    parent: Dict[str, str] = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for expr in exprs:
        for match in pattern.finditer(expr):
            a, b = match.group(1), match.group(2)
            if a == b:
                continue
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    groups: Dict[str, set] = {}
    for node in list(parent):
        groups.setdefault(find(node), set()).add(node)
    out: Dict[str, frozenset] = {}
    for members in groups.values():
        frozen = frozenset(members)
        for name in members:
            out[name] = frozen
    return out


_INDEXED_SHAPE_EQ = re.compile(
    r"\b(\w+)\.shape\[([^\[\]]+)\]\s*==\s*(\w+)\.shape\[\2\]")


def _shape_axis_links(exprs: Sequence[str]):
    """同一索引的 shape 相等：``A.shape[i] == B.shape[i]``。

    返回 ``[(a, b, spec)]``：``spec=None`` 表示符号索引（每个轴都要求相等），
    ``spec=int``（如 -1 表示末轴）只约束该轴。调用方只用它来“同候选值一起改”，
    候选仍要过全部 `.shape` 约束复核，所以条件式里的这类等式过近似也只会少改、不会错改。
    """
    links = []
    seen = set()
    for expr in exprs:
        for match in _INDEXED_SHAPE_EQ.finditer(expr):
            a, idx, b = match.group(1), match.group(2).strip(), match.group(3)
            if a == b:
                continue
            spec = int(idx) if re.fullmatch(r"-?\d+", idx) else None
            key = (a, b, spec)
            if key not in seen:
                seen.add(key)
                links.append(key)
    return links


def _shape_axis_component(name: str, axis: int, mapping: Dict[str, Any],
                          whole_groups: Dict[str, frozenset], axis_links):
    """换 ``name`` 的 ``axis`` 轴时，必须同候选值一起改的 ``(参数, 轴)`` 集合。

    - 整 shape 相等（``A.shape == B.shape``）→ 同轴联动；
    - 同索引相等（``A.shape[i] == B.shape[i]`` / ``[-1]``）→ 按各自解析后的轴联动；
    - 只有“当前该轴值相同”的成员才会进入候选（否则该轴所有候选都会被约束拒绝）。
    """
    nodes = set()
    stack = [(name, axis)]
    while stack:
        cur, ax = stack.pop()
        if (cur, ax) in nodes:
            continue
        nodes.add((cur, ax))
        entry = mapping.get(cur)
        shape = getattr(entry, "shape", None) if entry is not None else None
        if not isinstance(shape, list) or ax < 0 or ax >= len(shape):
            continue
        for member in whole_groups.get(cur, ()):
            if member in mapping:
                stack.append((member, ax))
        for a, b, spec in axis_links:
            if a == cur:
                other = b
            elif b == cur:
                other = a
            else:
                continue
            if other not in mapping:
                continue
            if spec is None:
                stack.append((other, ax))
                continue
            this_axis = spec if spec >= 0 else len(shape) + spec
            if ax != this_axis:
                continue
            other_shape = getattr(mapping[other], "shape", None)
            if not isinstance(other_shape, list):
                continue
            stack.append((other, spec if spec >= 0 else len(other_shape) + spec))
    return nodes


def apply_preferred_axis_values(cases: Sequence[Any], plan, max_candidates: int = 3,
                                snapshots: Optional[Dict[Any, Any]] = None) -> Dict[str, Any]:
    stats: Dict[str, Any] = {
        "enabled": False, "params": [], "skipped": {}, "cases_changed": 0,
        "axes_non_preferred": 0, "axes_changed": 0, "rejected": 0, "baseline_failed": 0,
        "unjudgeable": 0, "unjudgeable_samples": [],
    }
    if not cases or plan is None:
        return stats
    spec = getattr(plan, "spec", None)
    try:
        rule = spec.rule("shape_axis_ratio.v1")
    except Exception:  # noqa: BLE001
        return stats
    if not getattr(rule, "implemented", False):
        return stats
    stats["enabled"] = True
    # 没有 `.shape` 约束时也照常换值（候选只受元素数 / 32 GiB / 不撞别的用例约束）；
    # 编译不了的约束由 _build_codes_lenient 单条剔除。
    exprs = _shape_exprs(plan)
    # 单维上限 262145，39 个优选值全部可用
    preferred = sorted(int(v) for v in spec.preferred_axis_values)
    preferred_set = set(preferred)
    if not preferred:
        return stats
    equal_groups = _shape_equal_groups(exprs)
    axis_links = _shape_axis_links(exprs)
    outputs = set(getattr(plan, "output_params", None) or ())
    byte_limit = byte_limit_bytes(spec)
    # 当前所有用例的 shape 指纹：候选不能和别的用例撞
    current: Dict[str, set] = {}
    for case in cases:
        for entry in flatten_inputs(getattr(case, "inputs", None)):
            name = getattr(entry, "name", None)
            shape = getattr(entry, "shape", None)
            if name and isinstance(shape, list):
                current.setdefault(name, set()).add(tuple(shape))

    for case in cases:
        entries = flatten_inputs(getattr(case, "inputs", None))
        mapping = {getattr(e, "name", None): e for e in entries if getattr(e, "name", None)}
        names = [n for n in mapping
                 if getattr(mapping[n], "type", None) in ("tensor", "tensors") and n not in outputs]
        if not names:
            continue
        eval_compiled, codes, kept_exprs, dropped = _build_codes_lenient(exprs, list(mapping.keys()))
        _record_dropped(stats, dropped)
        ns = _namespace(mapping)
        baseline_ok = True
        unjudgeable = []
        for expr, code in zip(kept_exprs, codes):
            ok, err = eval_compiled(code, ns)
            if ok is True:
                continue
            baseline_ok = False
            if ok is None:
                unjudgeable.append((expr, err))
        if not baseline_ok:
            stats["baseline_failed"] += 1
            if unjudgeable:
                # 求解后没有第二轮约束复核：判不了的约束按 fail-closed 处理（该用例不换），
                # 同时把表达式和错误写进报告。
                stats["unjudgeable"] += 1
                seen = {item.get("expr") for item in stats["unjudgeable_samples"]}
                for expr, err in unjudgeable:
                    if len(stats["unjudgeable_samples"]) >= 5:
                        break
                    if expr in seen:
                        continue
                    seen.add(expr)
                    stats["unjudgeable_samples"].append(
                        {"expr": expr[:240], "error": str(err)[:240]})
            continue
        replacements: Dict[int, Any] = {}
        # 写回 case.inputs 时按最初的输入对象认；中间产生的副本不在 case.inputs 里
        orig = dict(mapping)
        for name in names:
            entry = mapping[name]
            shape = getattr(entry, "shape", None)
            if not isinstance(shape, list) or not shape \
                    or any(not isinstance(v, int) or v <= 0 for v in shape):
                continue
            if getattr(entry, "is_transpose", False) or getattr(entry, "transpose_id", None):
                continue
            if getattr(entry, "storage_shape", None) or getattr(entry, "axis_values", None):
                continue
            if name not in stats["params"]:
                stats["params"].append(name)
            for axis in range(len(shape)):
                value = shape[axis]
                if value in preferred_set:
                    continue
                stats["axes_non_preferred"] += 1
                candidates = sorted(preferred, key=lambda p: (abs(p - value), p))[:max_candidates]
                group_nodes = _shape_axis_component(
                    name, axis, mapping, equal_groups, axis_links)
                accepted = False
                for cand in candidates:
                    trial_mapping = dict(mapping)
                    trial_entries: Dict[str, Any] = {}
                    ok = True
                    for member, member_axis in group_nodes:
                        me = mapping[member]
                        mshape = getattr(me, "shape", None)
                        if (not isinstance(mshape, list) or member_axis < 0
                                or member_axis >= len(mshape)
                                or mshape[member_axis] != value):
                            ok = False
                            break
                        new_shape = list(mshape)
                        new_shape[member_axis] = cand
                        product = math.prod(new_shape)
                        length = getattr(me, "length", None)
                        is_list = getattr(me, "type", None) == "tensors"
                        if product > ELEMENT_LIMIT:
                            ok = False
                            break
                        if is_list and isinstance(length, int) and length > 1 \
                                and product * length > LIST_ELEMENT_LIMIT:
                            ok = False
                            break
                        if tuple(new_shape) in current.get(member, ()):
                            ok = False
                            break
                        trial_entries[member] = me.model_copy(update={"shape": new_shape})
                        trial_mapping[member] = trial_entries[member]
                    if not ok:
                        continue
                    # 整条用例不超过 32 GiB（按候选后的 shape 算）
                    total = case_tensor_bytes(trial_mapping.values(),
                                              element_shapes=False, positive_dims=False)
                    if total is None or total > byte_limit:
                        continue
                    trial_ns = _namespace(trial_mapping)
                    if not all(eval_compiled(code, trial_ns)[0] is True for code in codes):
                        continue
                    for member, new_entry in trial_entries.items():
                        replacements[id(orig[member])] = new_entry
                        current.setdefault(member, set()).add(tuple(new_entry.shape))
                    mapping = trial_mapping
                    shape = list(mapping[name].shape)
                    stats["axes_changed"] += 1
                    accepted = True
                    break
                if not accepted:
                    stats["rejected"] += 1
        if replacements:
            case_id = _snapshot_case(case, snapshots)
            case.inputs = _replace_inputs(case.inputs, replacements)
            stats["cases_changed"] += 1
            if case_id is not None:
                stats.setdefault("changed_case_ids", []).append(case_id)
    return stats

# ---- 复核与落盘 ----
def _warn(message: str, exc: BaseException) -> None:
    """写一条 warning；日志未初始化/写失败都不影响主流程。"""
    try:
        from agent.generators.common_utils.logger_util import LazyLogger

        LazyLogger().warning(message, exc)
    except Exception:  # noqa: BLE001
        pass


def _case_fingerprint(case) -> str:
    """一行（用例 inputs）的内容指纹：看“不同行占比”用（校验器 21 条规则量不到拷贝）。"""
    import hashlib

    parts = []
    for entry in flatten_inputs(getattr(case, "inputs", None)):
        try:
            parts.append(entry.model_dump())
        except Exception:  # noqa: BLE001
            parts.append(str(entry))
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _check_anchors(plan, case, row_idx: int) -> List[Dict[str, Any]]:
    drift: List[Dict[str, Any]] = []
    anchors = plan.assignments[row_idx] if 0 <= row_idx < len(plan.assignments) else {}
    entries = {}
    for entry in flatten_inputs(getattr(case, "inputs", None)):
        name = getattr(entry, "name", None)
        if name is not None:
            entries[name] = entry
    for param, attrs in anchors.items():
        entry = entries.get(param)
        if entry is None and attrs.get("is_present") is False:
            # 可选参数声明为缺席：其 dtype/维度等锚定不参与核对
            continue
        for attr, expected in attrs.items():
            actual = None
            if attr == "dtype":
                actual = getattr(entry, "dtype", None) if entry is not None else None
                if actual is not None:
                    expected = normalize_dtype(expected, "tensor")
            elif attr == "dimension":
                shape = getattr(entry, "shape", None) if entry is not None else None
                actual = len(shape) if isinstance(shape, list) else None
            elif attr == "format":
                actual = getattr(entry, "format", None) if entry is not None else None
            elif attr == "length":
                actual = getattr(entry, "length", None) if entry is not None else None
            elif attr == "range_value":
                actual = getattr(entry, "range_values", None) if entry is not None else None
            elif attr == "is_present":
                actual = entry is not None
            else:
                continue
            if actual != expected:
                drift.append({
                    "case_id": getattr(case, "id", None),
                    "row": row_idx,
                    "param": param,
                    "attr": attr,
                    "expected": expected,
                    "actual": actual,
                })
    return drift


def _check_intent(plan, spec, case, row_idx: int) -> List[Dict[str, Any]]:
    lost: List[Dict[str, Any]] = []
    intent = plan.intent_for_row(row_idx) or {}
    bucket = intent.get("distribution")
    if not bucket or spec is None:
        return lost
    try:
        rule = spec.rule("range_distribution.v1")
        definition = (rule.distributions or {}).get(bucket) or {}
    except Exception:  # noqa: BLE001
        return lost
    expected_range = definition.get("range_values")
    expected_outlier = definition.get("outlier_values")
    float_params = set(intent.get("float_params") or ())
    entries = {getattr(e, "name", None): e for e in flatten_inputs(getattr(case, "inputs", None))}
    matched = False
    for name in float_params:
        entry = entries.get(name)
        if entry is None:
            continue
        if getattr(entry, "range_values", None) == expected_range \
                and getattr(entry, "outlier_values", None) == expected_outlier:
            matched = True
            break
        if expected_outlier and getattr(entry, "outlier_values", None) == expected_outlier:
            matched = True
            break
    if float_params and entries and not matched:
        lost.append({
            "case_id": getattr(case, "id", None),
            "row": row_idx,
            "rule": "range_distribution.v1",
            "expected": bucket,
        })
    return lost


def run_postcheck(
    *,
    plan,
    spec,
    model,
    cases,
    operator_name: str,
    jsonl_save_path: Optional[str],
    json_file_name: Optional[str],
    output_dir: Optional[str],
    timing: Optional[Dict[str, Any]] = None,
    unenforced=(),
    extra_report: Optional[Dict[str, Any]] = None,
    post_edit=None,
):
    n_requested = plan.n if plan is not None else len(cases)
    rejected: List[Dict[str, Any]] = []
    drift: List[Dict[str, Any]] = []
    intent_lost: List[Dict[str, Any]] = []
    kept: List[Any] = []
    byte_limit = byte_limit_bytes(spec) if plan is not None else BYTE_LIMIT

    for case in cases or []:
        total = case_tensor_bytes(flatten_inputs(getattr(case, "inputs", None)))
        if total is not None and total > byte_limit:
            rejected.append({
                "case_id": getattr(case, "id", None),
                "reason": "INPUT_RESOURCE_LIMIT_EXCEEDED",
                "bytes": total,
            })
            continue
        kept.append(case)
        if plan is not None:
            row_idx = plan.case_row(getattr(case, "id", -1))
            if row_idx is not None and row_idx < plan.n:
                drift.extend(_check_anchors(plan, case, row_idx))
                intent_lost.extend(_check_intent(plan, spec, case, row_idx))

    row_usage: Dict[int, int] = {}
    if plan is not None:
        for case in kept:
            row_idx = plan.case_row(getattr(case, "id", -1))
            if row_idx is not None:
                row_usage[row_idx] = row_usage.get(row_idx, 0) + 1
    row_reuse = sum(v - 1 for v in row_usage.values() if v > 1)

    # 规则 3：非优选轴值就近换成优选值（求解后单独一步；约束复核不过就保留原值）
    snapshots: Dict[Any, Any] = {}
    rule3 = None
    if plan is not None and kept:
        try:
            rule3 = apply_preferred_axis_values(kept, plan, snapshots=snapshots)
        except Exception as exc:  # noqa: BLE001 - 后处理失败不改写，不影响其它规则
            rule3 = {"error": str(exc)}
            _warn("rule3 preferred axis fix failed: %s", exc)

    # 规则 20：list(Tensor) 逐元素 shape（求解后单独一步；约束复核不过就退回原 shape）
    rule20 = None
    if plan is not None and kept:
        try:
            rule20 = apply_element_shapes(kept, plan, snapshots=snapshots)
        except Exception as exc:  # noqa: BLE001 - 后处理失败不改写，不影响其它规则
            rule20 = {"error": str(exc)}
            _warn("rule20 element_shapes failed: %s", exc)

    # 规则 3 / 20 改过形状的用例：重算派生输出（post_edit 钩子）→ 复核 `.shape` 约束
    # → 核对 32 GiB；任一不过就整条撤回改写。只改主参数、不重算派生会产出 out.shape
    # 与 self.shape 矛盾的用例。
    post_edit_stats: Dict[str, Any] = {
        "edited": 0, "reverted": 0, "refresh_failed": 0, "reverify_failed": 0,
        "byte_reverted": 0, "samples": [],
    }
    if snapshots and kept:
        exprs = _shape_exprs(plan)
        for index, case in enumerate(list(kept)):
            case_id = getattr(case, "id", None)
            if case_id not in snapshots:
                continue
            post_edit_stats["edited"] += 1
            reason = None
            if post_edit is not None:
                try:
                    if not post_edit(case, snapshots[case_id]):
                        reason = "refresh_failed"
                except Exception as exc:  # noqa: BLE001 - 重算派生失败按撤回处理
                    reason = f"refresh_error: {type(exc).__name__}: {exc}"
                if reason is not None:
                    post_edit_stats["refresh_failed"] += 1
            if reason is None:
                failed_expr = _reverify_case(case, exprs)
                if failed_expr is not None:
                    reason = f"reverify_failed: {failed_expr[:160]}"
                    post_edit_stats["reverify_failed"] += 1
            if reason is None:
                total = case_tensor_bytes(flatten_inputs(getattr(case, "inputs", None)))
                if total is not None and total > byte_limit:
                    reason = f"byte_limit_exceeded: {total}"
                    post_edit_stats["byte_reverted"] += 1
            if reason is not None:
                kept[index] = snapshots[case_id]
                post_edit_stats["reverted"] += 1
                if len(post_edit_stats["samples"]) < 5:
                    post_edit_stats["samples"].append({"case_id": case_id, "reason": reason})

    # 最终字节核对（改写与重算派生之后）：仍超限的用例剔除并记入报告。
    # 正常情况下不会有——求解阶段超限的用例已在槽位循环里换成下一个槽位。
    kept_after: List[Any] = []
    for case in kept:
        total = case_tensor_bytes(flatten_inputs(getattr(case, "inputs", None)))
        if total is not None and total > byte_limit:
            rejected.append({
                "case_id": getattr(case, "id", None),
                "reason": "INPUT_RESOURCE_LIMIT_EXCEEDED_POST_EDIT",
                "bytes": total,
            })
            continue
        kept_after.append(case)
    kept = kept_after

    # 原子重写断点文件（按最终清单）
    if jsonl_save_path:
        try:
            directory = Path(jsonl_save_path)
            directory.mkdir(parents=True, exist_ok=True)
            filename = f"{json_file_name or operator_name}.jsonl"
            target = directory / filename
            tmp = directory / (filename + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                for case in kept:
                    # 用例里可能是子类 CoverageInputCaseConfig（带 element_shapes）：
                    # 默认按 inputs 的声明基类序列化会丢子类字段，必须 serialize_as_any。
                    fh.write(case.model_dump_json(serialize_as_any=True) + "\n")
            os.replace(tmp, target)
        except Exception as exc:  # noqa: BLE001 - 重写失败保留原 jsonl
            _warn("rewrite jsonl failed (keep original): %s", exc)

    report: Dict[str, Any] = {
        "engine": "atk_quota",
        "spec_version": getattr(spec, "version", None),
        "spec_sha256": getattr(spec, "sha256", None),
        "operator": operator_name,
        "n_requested": n_requested,
        "n_generated": len(kept),
        "row_reuse": row_reuse,
        "rejected": rejected,
        "anchor_drift": drift,
        "intent_lost": intent_lost,
        "rule3": rule3,
        "rule20": rule20,
        "post_edit": post_edit_stats,
        "timing": dict(timing or {}),
        "combination_unenforced": [[str(expr), str(reason)] for expr, reason in (unenforced or ())],
        "plan": plan.report_dict() if plan is not None else {},
    }
    try:
        distinct_rows = len({_case_fingerprint(case) for case in kept})
    except Exception:  # noqa: BLE001
        distinct_rows = None
    report["distinct_rows"] = distinct_rows
    report["distinct_ratio"] = (round(distinct_rows / len(kept), 4)
                                if distinct_rows is not None and kept else None)
    if extra_report:
        report.update(extra_report)
    # Z3 约束转换失败（fail-closed 丢弃）的原因：从日志搬到生成报告
    try:
        conv = getattr(plan, "constraint_conversion_failures", None) if plan is not None else None
        if conv:
            report["constraint_conversion_failures"] = [
                {"error": key[0], "name": key[1], "expr": key[2], "cases": count}
                for key, count in sorted(conv.items(), key=lambda item: (-item[1], item[0]))
            ]
            report["constraint_conversion_failure_cases"] = int(sum(conv.values()))
    except Exception:  # noqa: BLE001
        pass
    out_path = None
    directory = Path(output_dir) if output_dir else (
        Path(jsonl_save_path).parent if jsonl_save_path else None)
    if directory is not None:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            if model:
                model_path = directory / "atk_coverage_model.json"
                model_tmp = directory / "atk_coverage_model.json.tmp"
                with open(model_tmp, "w", encoding="utf-8") as fh:
                    json.dump(model, fh, indent=2, ensure_ascii=False, default=str)
                os.replace(model_tmp, model_path)
            out_path = directory / "atk_coverage_generation.json"
            tmp = directory / "atk_coverage_generation.json.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False, default=str)
            os.replace(tmp, out_path)
            report["report_path"] = str(out_path)
        except Exception as exc:  # noqa: BLE001
            _warn("write generation report failed: %s", exc)
        try:
            _write_case_rule_index(directory, plan, kept)
        except Exception as exc:  # noqa: BLE001 - 索引失败不影响生成
            _warn("write case rule index failed: %s", exc)
    return kept, report


def _write_case_rule_index(directory: Path, plan, cases) -> None:
    """用例级索引：每条用例承担哪些规则（计划阶段给它分配取值时归属的规则）。"""
    if plan is None:
        return
    slot_rules = getattr(plan, "slot_rules", None)
    case_rules: Dict[str, List[str]] = {}
    rule_cases: Dict[str, List[Any]] = {}
    for case in cases or []:
        case_id = getattr(case, "id", None)
        if case_id is None:
            continue
        rules: List[str] = []
        row = plan.case_row(case_id)
        if row is not None and isinstance(slot_rules, list) and 0 <= row < len(slot_rules):
            rules = sorted(str(rule_id) for rule_id in slot_rules[row])
        case_rules[str(case_id)] = rules
        for rule_id in rules:
            rule_cases.setdefault(rule_id, []).append(case_id)
    payload = {
        "source": "cases.json",
        "scope": (
            "只登记计划阶段按槽位分配取值时归属的规则：规则 4 / 5 / 9 / 10（有界域）/ 11 / 12 / "
            "13 / 14 / 16 / 18，含跨列联合规划改写的受控列。规则 1 / 2 / 3 / 6 / 7 / 8、"
            "规则 10 的连续域、15 / 17 / 19 / 20 / 21 按整批用例或求解后校验判定，不登记到用例；"
            "某条规则下没有用例不代表用例不承担该规则，判定以规则校验报告为准"
            "（生成后是 atk_coverage_report.json，门禁后是 atk_coverage_gate_report.json）。"
        ),
        "n_cases": len(case_rules),
        "cases": case_rules,
        "rules": rule_cases,
    }
    path = directory / "atk_coverage_case_rules.json"
    tmp = directory / "atk_coverage_case_rules.json.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)
