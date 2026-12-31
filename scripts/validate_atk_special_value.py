#!/usr/bin/env python3
"""特殊值（SPECIAL_VALUE）独立校验器。

从 constraints 与规则配置独立重算期望目标，与目标记录逐条比对；重验每个已构造目标的 dtype /
shape / 内容 / 长度 / 无负维 / 全部关系约束；另校验目标记录自洽、执行侧三态（--execution）
并输出逐规则 PASS / GAP / NOT_APPLICABLE / UNREACHABLE 统计与 Markdown 报告。

用法：
    python scripts/validate_atk_special_value.py \
        --constraints <constraints.json> --plan <plan.json> --cases <cases.json> \
        [--platform ...] [--standard ...] [--execution <result.json>] \
        [--output <report.json>] [--md-output <report.md>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.common_utils.logger_util import (  # noqa: E402
    get_logger,
    init_logger,
)

try:  # 生成器内部通过 get_logger() 取全局实例，未初始化会直接抛 RuntimeError
    get_logger()
except RuntimeError:
    init_logger(log_name="atk_special_value_validate",
                log_dir=str(ROOT / "logs" / "generator"))

from agent.generators.atk_common_utils.case_config import InputCaseConfig  # noqa: E402
from agent.generators.atk_coverage.common import (  # noqa: E402
    build_subject_index,
    case_tensor_bytes,
    flatten_inputs,
)
from agent.generators.atk_coverage.special_value import derive_targets, load_spec  # noqa: E402
from agent.generators.atk_coverage.special_value.config import SpecialSpecError  # noqa: E402
from agent.generators.atk_coverage.special_value.execution import (  # noqa: E402
    CONSTRUCTED_STATUSES,
    STATUS_NOT_EXECUTABLE,
    recount,
    summarize,
)
from agent.generators.atk_coverage.special_value.report import (  # noqa: E402
    build_rule_results,
    render_markdown,
)
from agent.generators.atk_coverage.special_value.targets import (  # noqa: E402
    KIND_BOUNDARY_BOTTOM,
    KIND_BOUNDARY_TOP,
    KIND_CONTENT,
    KIND_EMPTY,
    KIND_LIST_LENGTH,
    KIND_RANK0,
)
from agent.generators.common_utils.data_handle_utils import DataHandleUtil  # noqa: E402
from agent.generators.operator_handle_main import _build_constraint_data  # noqa: E402
from agent.generators.param_constraint_solve.case_expr_evaluator import (  # noqa: E402
    build_namespace,
    eval_constraint,
)

COVERED = {"HIT", "METADATA_ONLY", "EXEMPT"}
# NOT_CONSTRUCTIBLE / NOT_EXECUTABLE 不算覆盖
NOT_GREEN = {"GAP", "ENGINE_ERROR", "NOT_IMPLEMENTED", "NOT_CONSTRUCTIBLE", STATUS_NOT_EXECUTABLE}
KNOWN = COVERED | NOT_GREEN


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _entries(case: Dict[str, Any]) -> Dict[str, InputCaseConfig]:
    """用例 JSON → {参数名: InputCaseConfig}；转置张量按 transpose_id 换回逻辑 shape。"""
    out: Dict[str, InputCaseConfig] = {}
    for item in flatten_inputs(case.get("inputs")):
        if isinstance(item, dict) and item.get("name"):
            entry = InputCaseConfig(**{
                key: value for key, value in item.items()
                if key in InputCaseConfig.model_fields
            })
            perm = getattr(entry, "transpose_id", None)
            shape = getattr(entry, "shape", None)
            if getattr(entry, "is_transpose", False) and isinstance(perm, list) \
                    and isinstance(shape, list) \
                    and sorted(perm) == list(range(len(shape))):
                entry = entry.model_copy(update={
                    "shape": [shape[index] for index in perm],
                    "is_transpose": False,
                    "transpose_id": None,
                })
            out[item["name"]] = entry
    return out


def _expected_shape_check(kind: str, requirement: Dict[str, Any],
                          shape: List[int], ndim: Optional[int] = None) -> List[str]:
    problems: List[str] = []
    if ndim is not None and len(shape) != int(ndim):
        problems.append(f"rank {len(shape)} != 目标 ndim {ndim}")
    if kind == KIND_BOUNDARY_BOTTOM:
        if any(v != 1 for v in shape):
            problems.append(f"bottom 需要所有轴 == 1，实际 {shape}")
    elif kind == KIND_RANK0:
        if shape:
            problems.append(f"rank0 需要 shape == []，实际 {shape}")
    elif kind == KIND_EMPTY:
        zeros = [i for i, v in enumerate(shape) if v == 0]
        if len(zeros) != 1:
            problems.append(f"empty 需要恰好一个 0 轴，实际 {shape}")
        if any(v < 1 for i, v in enumerate(shape) if i not in zeros):
            problems.append(f"empty 其余轴必须 >= 1，实际 {shape}")
    elif kind == KIND_BOUNDARY_TOP:
        expected = int(requirement.get("axis_value") or 0)
        hits = [i for i, v in enumerate(shape) if v == expected]
        if len(hits) != 1:
            problems.append(f"top 需要恰好一个轴 == {expected}，实际 {shape}")
        if any(v != 1 for i, v in enumerate(shape) if i not in hits):
            problems.append(f"top 其余轴必须 == 1，实际 {shape}")
    return problems


def _compare_side_list(name: str, expected_items: List[Any], ledger_items: Any,
                       errors: List[str]) -> None:
    """``excluded_by_matrix`` / ``not_generated``：与独立重算逐条比对（id + reason）。"""
    if not isinstance(ledger_items, list):
        errors.append(f"目标记录 {name} 必须是数组")
        return
    expected = {item.target_id: item for item in expected_items}
    ledger: Dict[str, Dict[str, Any]] = {}
    for item in ledger_items:
        if not isinstance(item, dict) or not item.get("target_id"):
            errors.append(f"目标记录 {name} 存在缺少 target_id 的条目")
            continue
        target_id = item["target_id"]
        if target_id in ledger:
            errors.append(f"目标记录 {name} target_id 重复: {target_id}")
            continue
        ledger[target_id] = item
    for target_id in sorted(set(expected) - set(ledger)):
        errors.append(f"目标记录 {name} 缺少期望条目: {target_id}")
    for target_id in sorted(set(ledger) - set(expected)):
        errors.append(f"目标记录 {name} 多出条目: {target_id}")
    for target_id in sorted(set(expected) & set(ledger)):
        want, got = expected[target_id], ledger[target_id]
        if got.get("reason") != want.reason:
            errors.append(
                f"目标记录 {name} {target_id}: reason {got.get('reason')!r} != 期望 {want.reason!r}")
        if got.get("status") != want.status:
            errors.append(
                f"目标记录 {name} {target_id}: status {got.get('status')!r} != 期望 {want.status!r}")


def _length_upper_blocked(effective: Any, main_tensor: str,
                          chosen: Optional[int] = None) -> Optional[str]:
    """规则 6 的候选上界是否被 sum 窗口静态展开上限（工程限额）挡住。

    独立复算（不信目标记录 note）：声明上界超过 ``MAX_STATIC_UNROLL`` 的 sum 窗口参数会被
    截断成 ``len(p) <= 窗口`` 硬约束。已证实的最大可行长度 ``chosen`` 小于窗口时，
    说明是算子约束而不是工程限额在限制长度，不算被挡住。
    """
    from agent.generators.atk_coverage.common import constraint_exprs
    from agent.generators.param_constraint_solve.length_bounds import (
        resolve_unroll_window,
        sum_window_len_refs,
    )

    attrs = (getattr(effective, "inputs", None) or {}).get(main_tensor)
    raw = getattr(attrs, "array_length", None) if attrs is not None else None
    exprs = constraint_exprs(effective)
    try:
        window, declared = resolve_unroll_window(
            main_tensor, raw, exprs,
            allow_clamp=main_tensor in sum_window_len_refs(exprs))
    except Exception:  # noqa: BLE001 - 复算失败不当成"被挡住"
        return None
    if declared is not None and window is not None and int(declared) > int(window):
        if chosen is not None and int(chosen) < int(window):
            return None
        return f"len({main_tensor}) <= {int(window)}（声明上界 {int(declared)}）"
    return None


def _report(*, errors: List[str], warnings: List[str], standard: Optional[str] = None,
            platform: Optional[str] = None, expected_targets: int = 0,
            ledger_targets: int = 0, counts: Optional[Dict[str, int]] = None,
            not_green: Optional[List[str]] = None, coverage: Optional[Dict[str, Any]] = None,
            execution: Optional[Dict[str, Any]] = None,
            generation_ok: bool = False, execution_ok: Optional[bool] = None,
            applicable: bool = True,
            not_applicable_reason: Optional[str] = None,
            rules: Optional[List[Dict[str, Any]]] = None,
            rule_summary: Optional[Dict[str, Any]] = None,
            spec_version: Optional[str] = None,
            spec_sha256: Optional[str] = None) -> Dict[str, Any]:
    ok = bool(generation_ok) and (execution_ok is not False)
    return {
        "ok": ok,
        "generation_ok": bool(generation_ok),
        "execution_ok": execution_ok,
        "applicable": applicable,
        "not_applicable_reason": not_applicable_reason,
        "standard": standard,
        "platform": platform,
        "spec_version": spec_version or "",
        "spec_sha256": spec_sha256 or "",
        "expected_targets": expected_targets,
        "ledger_targets": ledger_targets,
        "counts": counts or {},
        "not_green": not_green or [],
        "coverage": coverage or {},
        "execution": execution,
        "rules": rules or [],
        "summary": rule_summary or {},
        "errors": errors,
        "warnings": warnings,
    }


def validate(constraints_path: Path, plan_path: Path, cases_path: Path, *,
             spec_path: Optional[str] = None, platform: Optional[str] = None,
             standard: Optional[str] = None,
             execution_path: Optional[Path] = None) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    spec = load_spec(spec_path)
    rule = _build_constraint_data(_load_json(constraints_path))
    if rule is None:
        return _report(errors=["constraints 无法解析"], warnings=warnings)

    plan = _load_json(plan_path)
    cases = _load_json(cases_path)
    if not isinstance(plan, dict) or not isinstance(cases, list):
        return _report(errors=["plan 必须是对象、cases 必须是数组"], warnings=warnings)

    # standard：非法值不能抛未捕获异常，按错误处理
    std = standard or plan.get("standard") or spec.default_standard
    if std not in spec.standards:
        return _report(errors=[f"未知 standard: {std!r}（合法值 {list(spec.standards)}）"],
                       warnings=warnings, standard=std)

    # platform：目标记录里必须有实际生成平台；显式传入与目标记录不一致时记错
    plan_platform = plan.get("platform")
    if platform and plan_platform and platform != plan_platform:
        errors.append(f"平台 {platform!r} 与目标记录里的 {plan_platform!r} 不一致")
    target_platform = platform or plan_platform or (rule.product_support or [None])[0]
    effective = DataHandleUtil.select_effective_parameters(rule, target_platform=target_platform)
    if effective is None:
        return _report(errors=[f"平台 {target_platform!r} 无有效参数"], warnings=warnings,
                       standard=std, platform=target_platform)

    # 规则配置身份：目标记录与校验器必须用同一份规则
    if plan.get("spec_version") != spec.version:
        errors.append(f"spec_version {plan.get('spec_version')!r} != 规则配置 {spec.version!r}")
    if plan.get("spec_sha256") != spec.sha256:
        errors.append("spec_sha256 与规则配置不一致（目标记录不是用当前规则配置生成的）")

    subjects = build_subject_index(effective)
    try:
        expected = derive_targets(spec, subjects, standard=std, effective_rule=effective)
    except SpecialSpecError as exc:
        return _report(errors=[f"目标推导失败: {exc}"], warnings=warnings,
                       standard=std, platform=target_platform)
    expected_by_id = {t.target_id: t for t in expected.targets}
    applicable = expected.main_tensor is not None
    not_applicable_reason: Optional[str] = None
    if not applicable:
        # 没有主 Tensor：六条规则不适用，目标集为空
        not_applicable_reason = next(
            (note.get("reason") for note in expected.notes
             if note.get("kind") == "main_tensor"), "NO_MAIN_TENSOR")
        warnings.append(
            f"无主 Tensor（{not_applicable_reason}）：特殊值规则不适用，目标集为空")

    ledger: Dict[str, Dict[str, Any]] = {}
    ledger_items = plan.get("targets")
    if not isinstance(ledger_items, list):
        return _report(errors=["目标记录 targets 必须是数组"], warnings=warnings,
                       standard=std, platform=target_platform)
    for item in ledger_items:
        if not isinstance(item, dict) or not item.get("target_id"):
            errors.append("目标记录 targets 存在缺少 target_id 的条目")
            continue
        target_id = item["target_id"]
        if target_id in ledger:
            errors.append(f"目标记录 target_id 重复: {target_id}")
            continue
        ledger[target_id] = item

    # 1) 目标集一致性（含矩阵排除与未生成条目）
    missing = sorted(set(expected_by_id) - set(ledger))
    extra = sorted(set(ledger) - set(expected_by_id))
    for target_id in missing:
        errors.append(f"目标记录缺少期望目标: {target_id}")
    for target_id in extra:
        errors.append(f"目标记录多出目标: {target_id}")
    _compare_side_list("excluded_by_matrix", expected.excluded,
                       plan.get("excluded_by_matrix"), errors)
    _compare_side_list("not_generated", expected.not_generated,
                       plan.get("not_generated"), errors)

    # 2) counts 与目标记录条目一致
    recomputed = recount(ledger_items)
    counts = plan.get("counts")
    if not isinstance(counts, dict):
        errors.append("目标记录 counts 必须是对象")
    else:
        for status, value in sorted(recomputed.items()):
            if int(counts.get(status, 0) or 0) != int(value):
                errors.append(f"counts.{status} = {counts.get(status)!r} != 目标记录实际 {value}")
        for status, value in sorted(counts.items()):
            if status not in recomputed and value not in (0, None, ""):
                errors.append(f"counts.{status} 不是目标记录里的状态（伪造计数 {value!r}）")

    # 3) 状态与证据
    for target_id, item in ledger.items():
        status = item.get("status")
        if status not in KNOWN:
            errors.append(f"{target_id}: 未知状态 {status!r}")
            continue
        if status in ("EXEMPT", "NOT_CONSTRUCTIBLE", STATUS_NOT_EXECUTABLE) \
                and not item.get("evidence"):
            errors.append(f"{target_id}: {status} 缺少证据")
        if status in NOT_GREEN:
            warnings.append(f"{target_id}: 状态 {status}（未覆盖）")

    # 4) 用例索引：每个已构造目标恰好一条用例，没有孤儿用例
    cases_by_target: Dict[str, Dict[str, Any]] = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            errors.append(f"用例 #{index} 不是对象")
            continue
        block = case.get("special_value")
        if not isinstance(block, dict) or not block.get("target_id"):
            errors.append(f"用例 #{index} 缺少 special_value.target_id")
            continue
        target_id = block["target_id"]
        if target_id not in ledger:
            errors.append(f"用例 #{index} 的 target_id {target_id} 不在目标记录里（孤儿用例）")
            continue
        if target_id in cases_by_target:
            errors.append(f"{target_id}: 同一目标有多条用例")
            continue
        cases_by_target[target_id] = case

    constraint_exprs = [getattr(c, "expr", None)
                        for c in (getattr(effective, "constraints_in_parameters", None) or [])]
    constraint_exprs = [e for e in constraint_exprs if isinstance(e, str) and e.strip()]
    byte_limit = spec.byte_limit_bytes()

    # 5) 逐条重验已构造目标
    length_blocked: set = set()
    for target_id, item in ledger.items():
        status = item.get("status")
        if status not in CONSTRUCTED_STATUSES:
            continue
        target = expected_by_id.get(target_id)
        case = cases_by_target.get(target_id)
        if case is None:
            errors.append(f"{target_id}: {status} 但没有对应用例")
            continue
        if target is None:
            continue  # 已在"目标记录多出目标"里报过
        block = case.get("special_value")
        if isinstance(block, dict):
            for key, want in (("rule_id", target.rule_id),
                              ("main_tensor", target.main_tensor),
                              ("dtype", str(target.dtype))):
                got = block.get(key)
                if got is not None and str(got) != str(want):
                    errors.append(
                        f"{target_id}: special_value.{key}={got!r} != 目标 {want!r}")
            if target.ndim is not None and block.get("ndim") is not None \
                    and int(block["ndim"]) != int(target.ndim):
                errors.append(
                    f"{target_id}: special_value.ndim={block['ndim']!r} != 目标 {target.ndim}")
            if target.mode is not None and block.get("mode") != target.mode:
                errors.append(
                    f"{target_id}: special_value.mode={block.get('mode')!r} != 目标 {target.mode!r}")
            if item.get("axis") is not None and block.get("axis") is not None \
                    and item.get("axis") != block.get("axis"):
                errors.append(
                    f"{target_id}: special_value.axis={block.get('axis')!r} != 目标记录 axis {item.get('axis')!r}")
        if item.get("case_id") is not None and str(case.get("id")) != str(item.get("case_id")):
            errors.append(
                f"{target_id}: 目标记录 case_id {item.get('case_id')!r} != 用例 id {case.get('id')!r}")

        entries = _entries(case)
        main_name = target.main_tensor
        main_entry = entries.get(main_name)
        if main_entry is None:
            errors.append(f"{target_id}: 用例缺少主 Tensor {main_name}")
            continue

        if str(main_entry.dtype) != str(target.dtype):
            errors.append(f"{target_id}: dtype {main_entry.dtype} != {target.dtype}")
        shape = [int(v) for v in (main_entry.shape or [])]
        for problem in _expected_shape_check(
                target.kind, target.extra.get("rule_requirement") or {}, shape,
                ndim=target.ndim):
            errors.append(f"{target_id}: {problem}")
        for name, entry in entries.items():
            for index, value in enumerate(entry.shape or []):
                if isinstance(value, int) and value < 0:
                    errors.append(f"{target_id}: 负维 {name}.shape[{index}] = {value}")

        if target.kind == KIND_CONTENT and target.content is not None:
            if main_entry.range_values != target.content:
                errors.append(
                    f"{target_id}: 内容未回写 {main_entry.range_values!r} != {target.content!r}")
        if target.kind == KIND_LIST_LENGTH:
            recorded = item.get("length") or (item.get("evidence") or {}).get("length")
            if recorded is not None and int(getattr(main_entry, "length", 0) or 0) != int(recorded):
                errors.append(f"{target_id}: 长度 {main_entry.length} != 目标记录 {recorded}")
            blocked = _length_upper_blocked(effective, target.main_tensor, chosen=recorded)
            if blocked:
                length_blocked.add(target_id)
                warnings.append(
                    f"{target_id}: 最大可行长度被工程限额挡住（{blocked}），未证实")

        namespace = build_namespace(entries)
        for expr in constraint_exprs:
            ok, err = eval_constraint(expr, namespace)
            if ok is False:
                errors.append(f"{target_id}: 约束被违反 {expr} ({err})")
            elif ok is None:
                # 无法求值 ≠ 通过：这条约束没有得到确认，报告不能因此变绿
                errors.append(f"{target_id}: 约束无法求值（未确认满足）{expr} ({err})")

        total = case_tensor_bytes(flatten_inputs([
            {k: v for k, v in entry.model_dump().items()} for entry in entries.values()]))
        generated_status = item.get("generated_status") or status
        if generated_status == "METADATA_ONLY":
            if total is None or total <= byte_limit:
                errors.append(f"{target_id}: 标 METADATA_ONLY 但字节数 {total} 未超限")
        else:
            if total is not None and total > byte_limit:
                errors.append(f"{target_id}: 字节数 {total} 超限但未标 METADATA_ONLY")

    status_counts: Dict[str, int] = {}
    for item in ledger.values():
        status_counts[item.get("status")] = status_counts.get(item.get("status"), 0) + 1
    not_green = sorted(status for status in status_counts if status in NOT_GREEN)
    if length_blocked:
        not_green = sorted(set(not_green) | {"LENGTH_UPPER_BLOCKED"})
    constructed = sum(status_counts.get(status, 0) for status in CONSTRUCTED_STATUSES)
    coverage: Dict[str, Any] = {
        "planned": len(ledger),
        "constructed": constructed,
        "executed": None,
        "passed": None,
        "precision_failed": None,
        "failed": None,
        "uninterpretable": None,
        "not_executed": None,
    }

    # 6) 执行侧三态（可选）：独立重算，不信目标记录的 execution 块
    generation_error_count = len(errors)
    execution_report: Optional[Dict[str, Any]] = None
    execution_ok: Optional[bool] = None
    if execution_path is not None:
        execution = _load_json(execution_path)
        blocks, summary, problems = summarize(
            plan, cases, execution, inf_nan_modes=spec.inf_nan_modes)
        errors.extend(problems)
        exec_not_green: set = set()
        writeback_ok = True
        for target_id, block in sorted(blocks.items()):
            item = ledger.get(target_id) or {}
            recorded = item.get("execution")
            if not isinstance(recorded, dict):
                errors.append(f"{target_id}: 目标记录缺少 execution 块（执行结果未回写）")
                writeback_ok = False
            elif recorded.get("run_result") != block["run_result"] \
                    or recorded.get("passed") != block["passed"]:
                errors.append(
                    f"{target_id}: 目标记录 execution（run_result={recorded.get('run_result')!r}, "
                    f"passed={recorded.get('passed')!r}）!= 独立重算 "
                    f"（run_result={block['run_result']!r}, passed={block['passed']!r}）")
                writeback_ok = False
            passed = block["passed"]
            generated_status = item.get("generated_status") or item.get("status")
            if passed is False:
                if item.get("status") != STATUS_NOT_EXECUTABLE:
                    errors.append(
                        f"{target_id}: 真机运行失败却仍记 {item.get('status')!r}（应降级 NOT_EXECUTABLE）")
                exec_not_green.add("EXECUTION_FAILED")
            elif passed is True and item.get("status") == STATUS_NOT_EXECUTABLE:
                errors.append(
                    f"{target_id}: 记 NOT_EXECUTABLE 但本次 run_result={block['run_result']!r}")
            # passed is None（未随批 / 判读不了 / 记录对不上）：保持原状态，
            # 与 execution.apply_execution 的恢复口径一致，交给下面的未执行 / 无法判读统计。
            if block["executed"] and passed is None:
                exec_not_green.add("EXECUTION_UNINTERPRETABLE")
            elif not block["executed"] and generated_status == "HIT":
                # METADATA_ONLY 默认不随批执行，未执行是设计行为；HIT 未执行才算缺口
                exec_not_green.add("EXECUTION_NOT_RUN")
        if summary.get("engine_error"):
            exec_not_green.add("EXECUTION_ENGINE_ERROR")
            errors.append(f"执行引擎错误: {summary['engine_error']}")
        coverage.update({
            "executed": summary["executed"],
            "passed": summary["passed"],
            "precision_failed": summary["precision_failed"],
            "failed": summary["failed"],
            "uninterpretable": summary["uninterpretable"],
            "not_executed": summary["not_executed"],
        })
        execution_report = {
            "summary": summary,
            "not_green": sorted(exec_not_green),
            "writeback_ok": writeback_ok,
            "precision_judged": False,  # 精度只记录：运行 SUCCESS 即通过
            "target_results": {tid: {"run_result": block["run_result"], "passed": block["passed"]}
                               for tid, block in sorted(blocks.items())},
        }
        execution_ok = (
            not exec_not_green and writeback_ok
            and not errors[generation_error_count:]
        )

    # 7) 逐规则统计：PASS / GAP / NOT_APPLICABLE / UNREACHABLE 等
    problem_targets: Dict[str, List[str]] = {}
    for error in errors:
        head, sep, rest = str(error).partition(": ")
        if sep and head in ledger:
            problem_targets.setdefault(head, []).append(rest)
    try:
        rule_results, rule_summary = build_rule_results(
            spec, expected=expected, ledger_items=ledger_items,
            length_blocked=length_blocked, problem_targets=problem_targets)
    except Exception as exc:  # noqa: BLE001 - 统计失败不能拖垮校验
        warnings.append(f"逐规则统计失败: {type(exc).__name__}: {exc}")
        rule_results = []
        rule_summary = {
            "total_rules": len(getattr(spec, "rules", ()) or ()),
            "pass": 0, "gap": 0, "not_applicable": 0, "unreachable": 0,
            "unverifiable": 0, "not_implemented": 0, "exempt": 0,
        }

    generation_ok = not errors[:generation_error_count] and not not_green
    return _report(
        errors=errors, warnings=warnings, standard=std, platform=target_platform,
        expected_targets=len(expected_by_id), ledger_targets=len(ledger),
        counts=status_counts, not_green=not_green, coverage=coverage,
        execution=execution_report, generation_ok=generation_ok,
        execution_ok=execution_ok, applicable=applicable,
        not_applicable_reason=not_applicable_reason,
        rules=rule_results, rule_summary=rule_summary,
        spec_version=spec.version, spec_sha256=spec.sha256,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="校验特殊值用例与目标记录")
    parser.add_argument("--constraints", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--spec", default=None)
    parser.add_argument("--platform", default=None)
    parser.add_argument("--standard", default=None)
    parser.add_argument("--execution", default=None,
                        help="execution_result_special.json；给定时校验执行侧三态与目标记录回写")
    parser.add_argument("--output", default=None,
                        help="JSON 报告输出路径；缺省写 cases 同目录 atk_special_value_report.json")
    parser.add_argument("--md-output", default=None,
                        help="Markdown 报告输出路径；缺省与 JSON 报告同路径、扩展名 .md")
    args = parser.parse_args()

    plan_path = Path(args.plan)
    cases_path = Path(args.cases)
    report = validate(Path(args.constraints), plan_path, cases_path,
                      spec_path=args.spec, platform=args.platform, standard=args.standard,
                      execution_path=Path(args.execution) if args.execution else None)
    output_path = (Path(args.output) if args.output
                   else plan_path.parent / "atk_special_value_report.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = (Path(args.md_output) if args.md_output
               else output_path.with_suffix(".md"))
    md_path.write_text(
        render_markdown(report, plan_path=plan_path, cases_path=cases_path,
                        constraints_path=Path(args.constraints)),
        encoding="utf-8")

    print(f"ATK special value report -> {output_path}")
    print(f"  markdown -> {md_path}")
    for rule in report.get("rules", []) or []:
        details = rule.get("details") or {}
        print(f"  [{rule.get('status', ''):<14}] {rule.get('rule_id', '')}  "
              f"targets={details.get('targets', 0)}")
        gap_lines = rule.get("gap_detail") or []
        for line in gap_lines[:3]:
            print(f"      - {line}")
        if len(gap_lines) > 3:
            print(f"      - …共 {len(gap_lines)} 条，详见报告")
    summary = report.get("summary") or {}
    print("summary: " + ", ".join(f"{key}={value}" for key, value in summary.items()))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
