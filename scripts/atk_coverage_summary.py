#!/usr/bin/env python3
"""ATK 覆盖规则汇总报告（三类校验 + 执行结果 → 汇总与总结论）。

只在 ``run_state.atk_coverage == true`` 的流程里使用；只读、只写报告：
``<iter>/atk_coverage/atk_coverage_summary.json`` 与 ``atk_coverage_summary.md``。某份报告或
执行结果缺失时对应节记"缺报告"/"缺执行结果"，不抛阻断性错误。读取按新位置优先、迭代根回落，
历史 run 留在迭代根也照常可读。

用法：
    python scripts/atk_coverage_summary.py --iter-dir <iter> [--prev-iter-dir <prev>]

总结论只写报告，不改 ``scripts/flow_control.py`` 的状态迁移：
  通过    —— 三类都通过；
  未通过  —— 任一类未通过；
  未完成  —— 没有未通过项，但有未完成项（应有执行记录但没有 / 批次没跑完 / 硬故障 / 缺报告）。

单类结论另有"通过（空）"：特殊值 / 异常用例应执行数为 0（没有可执行用例或全部被屏蔽）
时不要求执行结果；正常用例应执行数为 0 仍记"未完成"。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.atk_coverage_paths import (  # noqa: E402
    EXECUTION_SUBDIR,
    GENERATION_SUBDIR,
    batches_dir,
    coverage_path,
    resolve,
)

CLASSES = ("normal", "special", "invalid")
CLASS_LABEL = {
    "normal": "正常用例（normal）",
    "special": "特殊值（special）",
    "invalid": "异常值（invalid）",
}
CLASS_CASES = {
    "normal": "cases.json",
    "special": "cases_special.json",
    "invalid": "cases_invalid.json",
}
CLASS_EXECUTION = {
    "normal": "execution_result.json",
    "special": "execution_result_special.json",
    "invalid": "execution_result_invalid.json",
}
CLASS_GENERATE_RESULT = {
    "normal": "generate_result.json",
    "special": "execution_result_special_generate.json",
    "invalid": "execution_result_invalid_generate.json",
}

CONCLUSION_PASS = "通过"
CONCLUSION_PASS_EMPTY = "通过（空）"
CONCLUSION_FAIL = "未通过"
CONCLUSION_INCOMPLETE = "未完成"


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_optional(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return _load_json(path)
    except (OSError, ValueError):
        return None


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _case_list(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        return [c for c in payload["cases"] if isinstance(c, dict)]
    if isinstance(payload, list):
        return [c for c in payload if isinstance(c, dict)]
    return []


def _case_block(case: Dict[str, Any], key: str) -> Dict[str, Any]:
    block = case.get(key)
    return block if isinstance(block, dict) else {}


def _is_metadata_only(case: Dict[str, Any]) -> bool:
    for key in ("special_value", "invalid"):
        if _case_block(case, key).get("metadata_only") is True:
            return True
    return False


# ── 报告与执行结果读取 ──────────────────────────────────────────────────────


def _report_path(iter_dir: Path, class_name: str) -> Optional[Path]:
    if class_name == "normal":
        gate = resolve(iter_dir, "atk_coverage_gate_report.json")
        if gate.is_file():
            return gate
        gen = resolve(iter_dir, "atk_coverage_report.json", GENERATION_SUBDIR)
        return gen if gen.is_file() else None
    if class_name == "special":
        path = resolve(iter_dir, "atk_special_value_report.json")
        return path if path.is_file() else None
    path = resolve(iter_dir, "atk_invalid_report.json")
    return path if path.is_file() else None


def _execution_path(iter_dir: Path, class_name: str, name: str) -> Path:
    """执行结果文件的位置：正常类在迭代根，特殊值 / 异常值在 atk_coverage/execution/。"""
    if class_name == "normal":
        return iter_dir / name
    return resolve(iter_dir, name, EXECUTION_SUBDIR)


def _rules_view(report: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    rules: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []
    exemptions: List[Dict[str, Any]] = []
    for rule in report.get("rules") or []:
        if not isinstance(rule, dict):
            continue
        rule_id = rule.get("rule_id")
        gap_detail = [str(item) for item in (rule.get("gap_detail") or [])]
        exempt_detail = [str(item) for item in (rule.get("exempt_detail") or [])]
        rules.append({
            "rule_id": rule_id,
            "status": rule.get("status"),
            "gap_detail": gap_detail,
            "exempt_detail": exempt_detail,
        })
        for detail in gap_detail:
            gaps.append({"rule_id": rule_id, "detail": detail})
        for detail in exempt_detail:
            exemptions.append({"rule_id": rule_id, "detail": detail})
    return rules, gaps, exemptions


def _batch_plan_for(iter_dir: Path, class_name: str) -> Optional[Dict[str, Any]]:
    candidates = [
        batches_dir(iter_dir) / class_name / "batch_plan.json",
        iter_dir / "execution_batches" / class_name / "batch_plan.json",
        iter_dir / "execution_batches" / "batch_plan.json",
    ]
    for path in candidates:
        plan = _load_optional(path)
        if isinstance(plan, dict) and isinstance(plan.get("batches"), list):
            if path.parent.name == class_name or plan.get("class", class_name) == class_name:
                plan = dict(plan)
                plan["_path"] = str(path)
                return plan
    return None


def _batch_view(plan: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if plan is None:
        return None
    batches = [b for b in (plan.get("batches") or []) if isinstance(b, dict)]
    counts: Dict[str, int] = {}
    for batch in batches:
        status = str(batch.get("status") or "unknown")
        counts[status] = counts.get(status, 0) + 1
    unfinished = [
        str(b.get("batch_id")) for b in batches
        if b.get("status") not in ("done", "skipped")
    ]
    skipped_reasons: Dict[str, int] = {}
    for batch in batches:
        if batch.get("status") == "skipped":
            reason = str(batch.get("reason") or "")
            skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
    excluded = plan.get("excluded") if isinstance(plan.get("excluded"), dict) else {}
    excluded_ids: List[Any] = []
    for value in excluded.values():
        if isinstance(value, list):
            excluded_ids.extend(value)
        elif isinstance(value, dict):
            for items in value.values():
                if isinstance(items, list):
                    excluded_ids.extend(items)
    return {
        "path": plan.get("_path"),
        "params": plan.get("params") or {},
        "estimated_bytes_total": plan.get("estimated_bytes_total"),
        # 只逐条列未完成批次；已完成与被屏蔽的批次给计数，完整清单在计划文件里
        "batches": [
            {
                "batch_id": b.get("batch_id"),
                "dir": b.get("dir"),
                "kind": b.get("kind"),
                "cases": len(b.get("case_indexes") or []),
                "status": b.get("status"),
                "reason": b.get("reason", ""),
                "timeout_seconds": b.get("timeout_seconds"),
                "duration_seconds": b.get("duration_seconds"),
            }
            for b in batches
            if b.get("status") not in ("done", "skipped")
        ],
        "status_counts": counts,
        "all_done": not unfinished,
        "unfinished": unfinished,
        "skipped_reason_counts": skipped_reasons,
        "excluded_counts": {
            "metadata_only": len(excluded.get("metadata_only") or [])
            if isinstance(excluded.get("metadata_only"), list) else 0,
            "special_rules": sum(
                len(v) for v in (excluded.get("special_rules") or {}).values()
                if isinstance(v, list)),
            "invalid_rules": sum(
                len(v) for v in (excluded.get("invalid_rules") or {}).values()
                if isinstance(v, list)),
        },
        "excluded_ids": excluded_ids,
    }


def _expected_executed(
    iter_dir: Path,
    class_name: str,
    cases: Optional[List[Dict[str, Any]]],
    plan_view: Optional[Dict[str, Any]],
    plan: Optional[Dict[str, Any]],
) -> Tuple[Optional[int], str]:
    """应执行数 = 用例数 − metadata_only − 显式屏蔽（跳过批次也算显式屏蔽）。"""
    if plan is not None:
        batches = [b for b in (plan.get("batches") or []) if isinstance(b, dict)]
        total = sum(
            len(b.get("case_indexes") or [])
            for b in batches if b.get("status") != "skipped"
        )
        return total, "批次计划"
    if cases is None:
        return None, "缺用例文件"
    total = len(cases)
    # 剔除数优先取生成结果里的统计（metadata_only 已含在内），否则数用例文件
    excluded = sum(1 for case in cases if _is_metadata_only(case))
    gen = _load_optional(_execution_path(iter_dir, class_name, CLASS_GENERATE_RESULT[class_name]))
    if isinstance(gen, dict):
        block = gen.get("metadata_only_filter")
        if isinstance(block, dict):
            excluded = _as_int(block.get("excluded"))
        for key in ("special_rule_filter", "invalid_rule_filter"):
            block = gen.get(key)
            if isinstance(block, dict):
                excluded += _as_int(block.get("excluded"))
    return max(0, total - excluded), "用例文件"


def _normal_execution(execution: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(execution, dict):
        return {"present": False, "executed": 0, "passed": 0, "failed": 0, "total": 0,
                "records": 0, "status": None, "engine_error": ""}
    records = execution.get("records")
    total = _as_int(execution.get("total"))
    failed = _as_int(execution.get("failed"))
    return {
        "present": True,
        "status": execution.get("status"),
        "passed": _as_int(execution.get("passed")),
        "failed": failed,
        "total": total,
        "records": len(records) if isinstance(records, list) else total,
        "engine_error": str(execution.get("engine_error") or ""),
        "effective_n_rule1": max(0, total - failed) if total > 0 else 0,
    }


def _special_unexecuted_targets(iter_dir: Path) -> List[Dict[str, Any]]:
    """目标记录里已构造（有 execution 块）但本轮没有执行记录的目标，如实列出。"""
    plan = _load_optional(resolve(iter_dir, "special_value_plan.json"))
    out: List[Dict[str, Any]] = []
    if not isinstance(plan, dict):
        return out
    for target in plan.get("targets") or []:
        if not isinstance(target, dict):
            continue
        block = target.get("execution")
        if isinstance(block, dict) and block.get("executed") is False:
            out.append({
                "target_id": target.get("target_id"),
                "rule_id": target.get("rule_id"),
                "status": target.get("status"),
                "generated_status": target.get("generated_status") or target.get("status"),
                "case_id": block.get("case_id", target.get("case_id")),
            })
    return out


def _special_execution(
    iter_dir: Path,
    report: Optional[Dict[str, Any]],
    execution: Optional[Dict[str, Any]],
    cases: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    block = report.get("execution") if isinstance(report, dict) else None
    summary = block.get("summary") if isinstance(block, dict) else None
    stats: Dict[str, Any] = {
        "present": isinstance(execution, dict),
        "execution_returned": isinstance(execution, dict),
        "status": execution.get("status") if isinstance(execution, dict) else None,
        "engine_error": str((execution or {}).get("engine_error") or "") if isinstance(execution, dict) else "",
        "report_execution_block": isinstance(summary, dict),
        "execution_ok": (report or {}).get("execution_ok") if isinstance(report, dict) else None,
        "not_green": list(block.get("not_green") or []) if isinstance(block, dict) else [],
        "executed": 0,
        "passed": 0,
        "failed": 0,
        "uninterpretable": 0,
        "not_executed": 0,
        "executed_records": 0,
        "not_executable_targets": 0,
        "unexecuted_targets": _special_unexecuted_targets(iter_dir),
    }
    if isinstance(execution, dict):
        records = execution.get("records")
        stats["executed_records"] = (
            len(records) if isinstance(records, list) else _as_int(execution.get("total"))
        )
    if isinstance(summary, dict):
        for key in ("executed", "passed", "failed", "uninterpretable", "not_executed"):
            stats[key] = _as_int(summary.get(key))
        stats["executed_records"] = max(stats["executed_records"], _as_int(summary.get("records")))
    counts = (report or {}).get("counts") if isinstance(report, dict) else None
    if isinstance(counts, dict):
        stats["not_executable_targets"] = _as_int(counts.get("NOT_EXECUTABLE"))
    if stats["not_executable_targets"] == 0 and isinstance(execution, dict) and stats["failed"]:
        stats["not_executable_targets"] = stats["failed"]
    return stats


def _first_line(value: Any, limit: int = 500) -> Any:
    """多行文本只留第一个非空行（超长截断）；非字符串原样返回。"""
    if not isinstance(value, str):
        return value
    for line in value.splitlines():
        text = line.strip()
        if text:
            return text if len(text) <= limit else text[:limit] + "…"
    return value


def _invalid_execution(
    iter_dir: Path,
    execution: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """读回写后的目标记录 invalid_plan.executed.json 与执行结果，返回 (统计, 待人工核对清单)。"""
    executed_plan_path = resolve(iter_dir, "invalid_plan.executed.json")
    executed_plan = _load_optional(executed_plan_path)
    summary = executed_plan.get("execution_summary") if isinstance(executed_plan, dict) else None
    stats: Dict[str, Any] = {
        "present": isinstance(executed_plan, dict) and isinstance(summary, dict),
        "execution_returned": isinstance(execution, dict),
        "executed_plan": str(executed_plan_path) if isinstance(executed_plan, dict) else None,
        "status": execution.get("status") if isinstance(execution, dict) else None,
        "engine_error": str((execution or {}).get("engine_error") or "") if isinstance(execution, dict) else "",
        "executed": 0,
        "passed": 0,
        "failed": 0,
        "uninterpretable": 0,
        "not_executed": 0,
        "executed_records": 0,
        "attribution_pending": 0,
    }
    if isinstance(execution, dict):
        records = execution.get("records")
        stats["executed_records"] = (
            len(records) if isinstance(records, list) else _as_int(execution.get("total"))
        )
    if summary:
        for key in ("executed", "passed", "failed", "uninterpretable",
                    "not_executed", "attribution_pending", "records"):
            if key == "records":
                stats["executed_records"] = max(stats["executed_records"], _as_int(summary.get(key)))
            else:
                stats[key] = _as_int(summary.get(key))

    passed_cases: List[Dict[str, Any]] = []
    uninterpretable_cases: List[Dict[str, Any]] = []
    failed_reasons: List[Dict[str, Any]] = []
    if isinstance(executed_plan, dict):
        for target in executed_plan.get("targets") or []:
            if not isinstance(target, dict):
                continue
            target_id = target.get("target_id")
            rule_id = target.get("rule_id")
            for slot in target.get("slots") or []:
                if not isinstance(slot, dict):
                    continue
                block = slot.get("execution")
                if not isinstance(block, dict):
                    continue
                entry = {
                    "case_id": block.get("case_id", slot.get("case_id")),
                    "target_id": target_id,
                    "rule_id": rule_id,
                    "slot_id": slot.get("slot_id"),
                }
                status = block.get("output_status")
                if status == "PASSED":
                    passed_cases.append(dict(
                        entry, output_status=status, run_result=block.get("run_result"),
                        anomaly=True, review="记为异常，人工核查"))
                elif status == "UNINTERPRETABLE":
                    uninterpretable_cases.append(dict(
                        entry, output_status=status, run_result=block.get("run_result"),
                        anomaly=True, review="记为异常，人工核查"))
                elif status == "FAILED":
                    failed_reasons.append(dict(
                        entry,
                        output_status=status,
                        run_result=block.get("run_result"),
                        failure_reason=_first_line(block.get("failure_reason")),
                        failure_detail=block.get("failure_detail"),
                        attribution=block.get("attribution"),
                    ))
    human_review = {
        "passed": passed_cases,
        "uninterpretable": uninterpretable_cases,
        "passed_or_uninterpretable": passed_cases + uninterpretable_cases,
        "failed_reasons": failed_reasons,
        "note": "failure_reason 只留首行，完整原文在 invalid_plan.executed.json",
    }
    return stats, human_review


# ── 各类判定 ────────────────────────────────────────────────────────────────


def _judge_normal(
    report_missing: bool,
    gap: int,
    execution_stats: Dict[str, Any],
    expected: Optional[int],
    plan_view: Optional[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    if report_missing:
        return CONCLUSION_INCOMPLETE, ["缺报告"]
    if gap > 0:
        reasons.append(f"规则 GAP {gap} 条")
    if execution_stats.get("failed", 0) > 0:
        reasons.append(f"执行失败 {execution_stats['failed']} 条")
    if reasons:
        return CONCLUSION_FAIL, reasons
    if expected == 0:
        return CONCLUSION_INCOMPLETE, ["应执行数为 0（没有可执行的正常用例或全部被屏蔽）"]
    incomplete: List[str] = []
    if plan_view is not None and not plan_view.get("all_done"):
        incomplete.append(f"批次未跑完: {', '.join(plan_view.get('unfinished') or [])}")
    if not execution_stats.get("present"):
        incomplete.append("缺执行结果 execution_result.json")
    else:
        if execution_stats.get("engine_error"):
            incomplete.append(f"执行引擎错误: {execution_stats['engine_error']}")
        if execution_stats.get("status") not in ("success", "failed"):
            incomplete.append(f"执行状态 {execution_stats.get('status')!r} 非成功/失败")
        if expected is not None and execution_stats.get("records", 0) < expected:
            incomplete.append(
                f"已执行记录数 {execution_stats.get('records', 0)} < 应执行数 {expected}")
    if incomplete:
        return CONCLUSION_INCOMPLETE, incomplete
    return CONCLUSION_PASS, []


def _judge_special(
    report_missing: bool,
    gap: int,
    execution_stats: Dict[str, Any],
    expected: Optional[int],
    plan_view: Optional[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    if report_missing:
        return CONCLUSION_INCOMPLETE, ["缺报告"]
    not_green = [str(item) for item in (execution_stats.get("not_green") or [])]
    unexecuted = execution_stats.get("unexecuted_targets") or []
    not_run_reasons: List[str] = []
    if "EXECUTION_NOT_RUN" in not_green:
        not_run_reasons.append(
            f"存在未执行目标（EXECUTION_NOT_RUN，{len(unexecuted)} 个）")
    if "EXECUTION_UNINTERPRETABLE" in not_green:
        not_run_reasons.append("存在无法判读的目标（EXECUTION_UNINTERPRETABLE）")
    if "EXECUTION_ENGINE_ERROR" in not_green:
        not_run_reasons.append("执行引擎错误（EXECUTION_ENGINE_ERROR）")
    if gap > 0:
        return CONCLUSION_FAIL, [f"规则 GAP {gap} 条"] + not_run_reasons
    if expected == 0:
        return CONCLUSION_PASS_EMPTY, ["应执行数为 0（没有可执行的特殊值用例或全部被屏蔽）"]
    if not_run_reasons:
        return CONCLUSION_INCOMPLETE, not_run_reasons
    incomplete: List[str] = []
    if plan_view is not None and not plan_view.get("all_done"):
        incomplete.append(f"批次未跑完: {', '.join(plan_view.get('unfinished') or [])}")
    if not execution_stats.get("present"):
        incomplete.append("缺执行结果 execution_result_special.json")
    elif not execution_stats.get("report_execution_block"):
        incomplete.append("特殊值报告未带执行复核（请带 --execution 重跑 validate_atk_special_value.py）")
    else:
        if execution_stats.get("engine_error"):
            incomplete.append(f"执行引擎错误: {execution_stats['engine_error']}")
        if expected is not None and execution_stats.get("executed", 0) < expected:
            incomplete.append(
                f"已执行数 {execution_stats.get('executed', 0)} < 应执行数 {expected}")
    if incomplete:
        return CONCLUSION_INCOMPLETE, incomplete
    return CONCLUSION_PASS, []


def _judge_invalid(
    report_missing: bool,
    report_errors: List[Any],
    gap: int,
    execution_stats: Dict[str, Any],
    human_review: Dict[str, Any],
    expected: Optional[int],
    plan_view: Optional[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    if report_missing:
        return CONCLUSION_INCOMPLETE, ["缺报告"]
    reasons: List[str] = []
    if gap > 0:
        reasons.append(f"生成侧 GAP {gap} 条")
    if report_errors:
        reasons.append(f"生成侧校验错误 {len(report_errors)} 条")
    if execution_stats.get("passed", 0) > 0:
        reasons.append(f"执行通过 {execution_stats['passed']} 条（应为执行失败）")
    if execution_stats.get("uninterpretable", 0) > 0:
        reasons.append(f"无法判读 {execution_stats['uninterpretable']} 条")
    if reasons:
        return CONCLUSION_FAIL, reasons
    if expected == 0:
        return CONCLUSION_PASS_EMPTY, ["应执行数为 0（没有可执行的异常用例或全部被屏蔽）"]
    incomplete: List[str] = []
    if plan_view is not None and not plan_view.get("all_done"):
        incomplete.append(f"批次未跑完: {', '.join(plan_view.get('unfinished') or [])}")
    if not execution_stats.get("execution_returned"):
        incomplete.append("缺执行结果 execution_result_invalid.json")
    if not execution_stats.get("present"):
        incomplete.append("缺回写后的目标记录 invalid_plan.executed.json")
    else:
        if execution_stats.get("engine_error"):
            incomplete.append(f"执行引擎错误: {execution_stats['engine_error']}")
        if expected is not None and execution_stats.get("executed", 0) < expected:
            incomplete.append(
                f"已执行数 {execution_stats.get('executed', 0)} < 应执行数 {expected}")
    if incomplete:
        return CONCLUSION_INCOMPLETE, incomplete
    return CONCLUSION_PASS, []


# ── 与上一轮对比 ────────────────────────────────────────────────────────────


def _rule_index(report: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not isinstance(report, dict):
        return out
    for rule in report.get("rules") or []:
        if isinstance(rule, dict) and rule.get("rule_id") is not None:
            out[str(rule["rule_id"])] = rule
    return out


def _compare(iter_dir: Path, prev_iter_dir: Path) -> Dict[str, Any]:
    if not prev_iter_dir.is_dir():
        return {"available": False, "reason": f"上一轮目录不存在: {prev_iter_dir}"}
    regressions: List[Dict[str, Any]] = []
    new_unreachable: List[Dict[str, Any]] = []
    gap_detail_increased: List[Dict[str, Any]] = []
    gap_counts: Dict[str, Dict[str, int]] = {}
    for class_name in CLASSES:
        cur_path = _report_path(iter_dir, class_name)
        prev_path = _report_path(prev_iter_dir, class_name)
        cur_report = _load_optional(cur_path) if cur_path else None
        prev_report = _load_optional(prev_path) if prev_path else None
        if not isinstance(cur_report, dict) or not isinstance(prev_report, dict):
            continue
        cur_rules = _rule_index(cur_report)
        prev_rules = _rule_index(prev_report)
        gap_counts[class_name] = {
            "prev": _as_int((prev_report.get("summary") or {}).get("gap")),
            "cur": _as_int((cur_report.get("summary") or {}).get("gap")),
        }
        for rule_id in sorted(set(cur_rules) | set(prev_rules)):
            prev_rule = prev_rules.get(rule_id)
            cur_rule = cur_rules.get(rule_id)
            prev_status = prev_rule.get("status") if isinstance(prev_rule, dict) else None
            cur_status = cur_rule.get("status") if isinstance(cur_rule, dict) else None
            if prev_status == "PASS" and cur_status in ("GAP", "UNREACHABLE", "UNVERIFIABLE"):
                regressions.append({
                    "class": class_name, "rule_id": rule_id,
                    "prev_status": prev_status, "cur_status": cur_status,
                })
            if cur_status == "UNREACHABLE" and prev_status != "UNREACHABLE":
                new_unreachable.append({
                    "class": class_name, "rule_id": rule_id,
                    "prev_status": prev_status, "cur_status": cur_status,
                })
            prev_gap = len((prev_rule or {}).get("gap_detail") or []) if isinstance(prev_rule, dict) else 0
            cur_gap = len((cur_rule or {}).get("gap_detail") or []) if isinstance(cur_rule, dict) else 0
            if cur_gap > prev_gap:
                gap_detail_increased.append({
                    "class": class_name, "rule_id": rule_id,
                    "prev_count": prev_gap, "cur_count": cur_gap,
                })
    return {
        "available": True,
        "prev_iter_dir": str(prev_iter_dir),
        "regressions": regressions,
        "new_unreachable": new_unreachable,
        "gap_detail_increased": gap_detail_increased,
        "gap_counts": gap_counts,
    }


# ── 汇总主体 ────────────────────────────────────────────────────────────────


def _read_run_state(iter_dir: Path) -> Optional[Dict[str, Any]]:
    state = _load_optional(iter_dir.parent / "run_state.json")
    return state if isinstance(state, dict) else None


def build_summary(iter_dir: Path, prev_iter_dir: Optional[Path] = None) -> Dict[str, Any]:
    iter_dir = Path(iter_dir)
    run_state = _read_run_state(iter_dir)
    cases_payloads: Dict[str, Optional[List[Dict[str, Any]]]] = {}
    for class_name in CLASSES:
        payload = _load_optional(resolve(iter_dir, CLASS_CASES[class_name]))
        cases_payloads[class_name] = _case_list(payload) if payload is not None else None

    if run_state and isinstance(run_state.get("atk_case_types"), list) and run_state["atk_case_types"]:
        applicable = [t for t in CLASSES if t in set(run_state["atk_case_types"])]
    else:
        applicable = [t for t in CLASSES if cases_payloads[t] is not None]

    classes: Dict[str, Dict[str, Any]] = {}
    for class_name in CLASSES:
        is_applicable = class_name in applicable
        report_file = _report_path(iter_dir, class_name)
        report = _load_optional(report_file) if report_file else None
        report = report if isinstance(report, dict) else None
        report_missing = report is None
        summary_counts = (report or {}).get("summary") or {}
        rules, gaps, exemptions = _rules_view(report or {})
        execution = _load_optional(_execution_path(iter_dir, class_name, CLASS_EXECUTION[class_name]))
        execution = execution if isinstance(execution, dict) else None
        plan = _batch_plan_for(iter_dir, class_name)
        plan_view = _batch_view(plan)
        cases = cases_payloads[class_name]
        expected, expected_source = _expected_executed(
            iter_dir, class_name, cases, plan_view, plan)

        if class_name == "normal":
            execution_stats = _normal_execution(execution)
            human_review = None
            conclusion, reasons = _judge_normal(
                report_missing, _as_int(summary_counts.get("gap")), execution_stats,
                expected, plan_view)
        elif class_name == "special":
            execution_stats = _special_execution(iter_dir, report, execution, cases)
            human_review = None
            conclusion, reasons = _judge_special(
                report_missing, _as_int(summary_counts.get("gap")), execution_stats,
                expected, plan_view)
        else:
            execution_stats, human_review = _invalid_execution(iter_dir, execution)
            report_errors = (report or {}).get("errors") or []
            conclusion, reasons = _judge_invalid(
                report_missing, report_errors if isinstance(report_errors, list) else [report_errors],
                _as_int(summary_counts.get("gap")), execution_stats, human_review,
                expected, plan_view)

        entry: Dict[str, Any] = {
            "applicable": is_applicable,
            "conclusion": conclusion if is_applicable else None,
            "reasons": reasons if is_applicable else [],
            "report": {
                "path": str(report_file) if report_file else None,
                "missing": report_missing,
            },
            "status_counts": summary_counts,
            "rules": rules,
            "gaps": gaps,
            "exemptions": exemptions,
            "execution": execution_stats,
            "completeness": {
                "expected": expected,
                "expected_source": expected_source,
                "executed": execution_stats.get(
                    "executed" if class_name in ("special", "invalid") else "records", 0),
                "plan_all_done": plan_view.get("all_done") if plan_view else None,
            },
            "batches": plan_view,
        }
        if human_review is not None:
            entry["human_review"] = human_review
        classes[class_name] = entry

    active = [classes[c] for c in applicable]
    failed_classes = [c for c in applicable if classes[c]["conclusion"] == CONCLUSION_FAIL]
    incomplete_classes = [c for c in applicable if classes[c]["conclusion"] == CONCLUSION_INCOMPLETE]
    if failed_classes:
        overall = CONCLUSION_FAIL
        overall_reasons = [
            f"{c}: {'; '.join(classes[c]['reasons'])}" for c in failed_classes
        ]
        if incomplete_classes:
            overall_reasons.extend(
                f"{c}: {'; '.join(classes[c]['reasons'])}" for c in incomplete_classes)
    elif incomplete_classes:
        overall = CONCLUSION_INCOMPLETE
        overall_reasons = [
            f"{c}: {'; '.join(classes[c]['reasons'])}" for c in incomplete_classes
        ]
    elif not active:
        overall = CONCLUSION_INCOMPLETE
        overall_reasons = ["没有可判定的用例类别（缺报告/缺用例文件）"]
    else:
        overall = CONCLUSION_PASS
        overall_reasons = []

    comparison = _compare(iter_dir, prev_iter_dir) if prev_iter_dir is not None else {
        "available": False, "reason": "未提供 --prev-iter-dir",
    }
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "iter_dir": str(iter_dir.resolve()),
        "prev_iter_dir": str(prev_iter_dir.resolve()) if prev_iter_dir else None,
        "run_state": {
            "atk_standard": (run_state or {}).get("atk_standard"),
            "atk_case_types": (run_state or {}).get("atk_case_types"),
            "case_count": (run_state or {}).get("case_count"),
        } if run_state else None,
        "overall": {
            "conclusion": overall,
            "reasons": overall_reasons,
            "classes": {c: classes[c]["conclusion"] for c in CLASSES if classes[c]["applicable"]},
        },
        "classes": classes,
        "comparison": comparison,
    }


# ── Markdown ────────────────────────────────────────────────────────────────


def _escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _short_detail(value: Any, limit: int = 240) -> str:
    """失败明细摘要：压成一行并截断，供 Markdown 表格展示；完整内容在 JSON 里。"""
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[:limit] + "…"


def _counts_line(counts: Dict[str, Any]) -> str:
    if not counts:
        return "—"
    order = ("total_rules", "pass", "gap", "not_applicable", "unreachable",
             "unverifiable", "not_implemented", "exempt")
    keys = [k for k in order if k in counts] + sorted(k for k in counts if k not in order)
    return ", ".join(f"{k}={counts[k]}" for k in keys)


def render_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# ATK 用例覆盖规则汇总")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 当前轮目录 | `{summary.get('iter_dir', '')}` |")
    prev = summary.get("prev_iter_dir")
    lines.append(f"| 上一轮目录 | `{prev}` |" if prev else "| 上一轮目录 | （未提供） |")
    run_state = summary.get("run_state") or {}
    if run_state:
        lines.append(
            f"| 标准 / 用例类型 / N | {run_state.get('atk_standard')} / "
            f"{run_state.get('atk_case_types')} / {run_state.get('case_count')} |")
    lines.append(f"| 生成时间 | {summary.get('generated_at', '')} |")
    lines.append("")

    overall = summary.get("overall") or {}
    lines.append("## 总结论")
    lines.append("")
    lines.append(f"**{overall.get('conclusion', '')}**")
    lines.append("")
    for reason in overall.get("reasons") or []:
        lines.append(f"- {reason}")
    if overall.get("reasons"):
        lines.append("")
    lines.append("| 类别 | 结论 | 规则状态计数 | 执行 |")
    lines.append("|---|---|---|---|")
    for class_name in CLASSES:
        entry = (summary.get("classes") or {}).get(class_name) or {}
        if not entry.get("applicable"):
            lines.append(f"| {CLASS_LABEL[class_name]} | （未启用） | — | — |")
            continue
        ex = entry.get("execution") or {}
        if class_name == "normal":
            exec_text = (
                f"status={ex.get('status')} passed={ex.get('passed', 0)} "
                f"failed={ex.get('failed', 0)} total={ex.get('total', 0)}"
                if ex.get("present") else "缺执行结果")
        elif class_name == "special":
            exec_text = (
                f"executed={ex.get('executed', 0)} passed={ex.get('passed', 0)} "
                f"failed={ex.get('failed', 0)} uninterpretable={ex.get('uninterpretable', 0)} "
                f"not_executed={ex.get('not_executed', 0)} NOT_EXECUTABLE={ex.get('not_executable_targets', 0)}"
                if ex.get("present") else "缺执行结果")
        else:
            exec_text = (
                f"executed={ex.get('executed', 0)} failed={ex.get('failed', 0)} "
                f"passed={ex.get('passed', 0)} uninterpretable={ex.get('uninterpretable', 0)}"
                if ex.get("present") else "缺执行结果/回写")
        reason_text = ("；" + "; ".join(entry.get("reasons") or [])) if entry.get("reasons") else ""
        lines.append(
            f"| {CLASS_LABEL[class_name]} | {entry.get('conclusion')}{_escape(reason_text)} | "
            f"{_escape(_counts_line(entry.get('status_counts') or {}))} | {_escape(exec_text)} |")
    lines.append("")
    lines.append("> 总结论只写本报告，不改 `flow_control.py` 的状态迁移；覆盖规则 GAP 在 GATE 仍只记 warnings。")
    lines.append("")

    for class_name in CLASSES:
        entry = (summary.get("classes") or {}).get(class_name) or {}
        lines.append(f"## {CLASS_LABEL[class_name]}")
        lines.append("")
        if not entry.get("applicable"):
            lines.append("（未启用：`run_state.atk_case_types` 不包含该类，且没有对应用例文件）")
            lines.append("")
            continue
        lines.append(f"- 结论：**{entry.get('conclusion')}**")
        for reason in entry.get("reasons") or []:
            lines.append(f"- 原因：{reason}")
        report = entry.get("report") or {}
        lines.append(f"- 报告：`{report.get('path')}`" if report.get("path") else "- 报告：缺报告")
        lines.append(f"- 状态计数（原样取报告 summary）：{_counts_line(entry.get('status_counts') or {})}")
        completeness = entry.get("completeness") or {}
        lines.append(
            f"- 应执行数 {completeness.get('expected')}（{completeness.get('expected_source')}），"
            f"已执行 {completeness.get('executed')}，"
            f"批次全部完成={completeness.get('plan_all_done')}")
        lines.append("")

        lines.append("### GAP 明细")
        lines.append("")
        gaps = entry.get("gaps") or []
        if not gaps:
            lines.append("（无 GAP）")
        else:
            for gap in gaps:
                lines.append(f"- `{gap.get('rule_id')}`：{gap.get('detail')}")
        lines.append("")

        lines.append("### 豁免明细")
        lines.append("")
        exemptions = entry.get("exemptions") or []
        if not exemptions:
            lines.append("（无豁免）")
        else:
            for item in exemptions:
                lines.append(f"- `{item.get('rule_id')}`：{item.get('detail')}")
        lines.append("")

        lines.append("### 执行统计")
        lines.append("")
        ex = entry.get("execution") or {}
        for key, value in ex.items():
            if key == "unexecuted_targets":
                lines.append(f"- 未执行目标数: {len(value or [])}")
                continue
            lines.append(f"- {key}: {value}")
        lines.append("")

        unexecuted = ex.get("unexecuted_targets") or []
        if unexecuted:
            lines.append("### 未执行目标（如实记录）")
            lines.append("")
            lines.append("| target_id | 规则 | 目标状态 | case_id |")
            lines.append("|---|---|---|---|")
            for item in unexecuted:
                lines.append(
                    f"| {_escape(item.get('target_id'))} | {_escape(item.get('rule_id'))} | "
                    f"{_escape(item.get('status'))} | {_escape(item.get('case_id'))} |")
            lines.append("")

        if class_name == "invalid":
            human = entry.get("human_review") or {}
            lines.append("### 待人工核对清单")
            lines.append("")
            lines.append("#### 执行通过 / 无法判读的用例（记为异常，待人工核查）")
            lines.append("")
            items = human.get("passed_or_uninterpretable") or []
            if not items:
                lines.append("（无）")
            else:
                lines.append("| case_id | target_id | 规则 | 状态 | run_result | 处理 |")
                lines.append("|---|---|---|---|---|---|")
                for item in items:
                    lines.append(
                        f"| {_escape(item.get('case_id'))} | {_escape(item.get('target_id'))} | "
                        f"{_escape(item.get('rule_id'))} | {_escape(item.get('output_status'))} | "
                        f"{_escape(item.get('run_result'))} | "
                        f"{_escape(item.get('review') or '记为异常，人工核查')} |")
            lines.append("")
            lines.append("#### 执行失败的原因清单（失败原因由人工核对）")
            lines.append("")
            failed_reasons = human.get("failed_reasons") or []
            if not failed_reasons:
                lines.append("（无）")
            else:
                lines.append("| case_id | target_id | 规则 | run_result | failure_reason（首行） | failure_detail（摘要） |")
                lines.append("|---|---|---|---|---|---|")
                for item in failed_reasons:
                    lines.append(
                        f"| {_escape(item.get('case_id'))} | {_escape(item.get('target_id'))} | "
                        f"{_escape(item.get('rule_id'))} | {_escape(item.get('run_result'))} | "
                        f"{_escape(item.get('failure_reason'))} | "
                        f"{_escape(_short_detail(item.get('failure_detail')))} |")
            lines.append("")

        batches = entry.get("batches")
        if batches:
            lines.append("### 批次")
            lines.append("")
            lines.append(
                f"- 计划：`{batches.get('path')}`；状态计数："
                f"{_escape(batches.get('status_counts') or {})}；全部完成={batches.get('all_done')}")
            lines.append("- 下表只列未完成批次；已完成与被屏蔽的批次不逐条列出，完整清单见计划文件。")
            lines.append("")
            rows = batches.get("batches") or []
            if not rows:
                lines.append("（没有未完成批次）")
            else:
                lines.append("| 批次 | 类型 | 条数 | 状态 | 耗时(s) | 说明 |")
                lines.append("|---|---|---:|---|---:|---|")
                for batch in rows:
                    lines.append(
                        f"| {batch.get('batch_id')} | {batch.get('kind')} | {batch.get('cases')} | "
                        f"{batch.get('status')} | {batch.get('duration_seconds')} | "
                        f"{_escape(batch.get('reason') or '')} |")
            lines.append("")

    comparison = summary.get("comparison") or {}
    lines.append("## 与上一轮相比")
    lines.append("")
    if not comparison.get("available"):
        lines.append(f"（未对比：{comparison.get('reason') or '不可用'}）")
        lines.append("")
    else:
        lines.append("只报告，不阻断。")
        lines.append("")
        lines.append("### 原来 PASS 变成 GAP / UNREACHABLE / UNVERIFIABLE")
        lines.append("")
        regressions = comparison.get("regressions") or []
        if not regressions:
            lines.append("（无）")
        else:
            for item in regressions:
                lines.append(
                    f"- {item.get('class')} `{item.get('rule_id')}`："
                    f"{item.get('prev_status')} → {item.get('cur_status')}")
        lines.append("")
        lines.append("### 新出现的不可达")
        lines.append("")
        new_unreachable = comparison.get("new_unreachable") or []
        if not new_unreachable:
            lines.append("（无）")
        else:
            for item in new_unreachable:
                lines.append(
                    f"- {item.get('class')} `{item.get('rule_id')}`："
                    f"{item.get('prev_status')} → {item.get('cur_status')}")
        lines.append("")
        lines.append("### GAP 明细条数增加")
        lines.append("")
        increased = comparison.get("gap_detail_increased") or []
        if not increased:
            lines.append("（无）")
        else:
            for item in increased:
                lines.append(
                    f"- {item.get('class')} `{item.get('rule_id')}`："
                    f"{item.get('prev_count')} → {item.get('cur_count')} 条")
        lines.append("")
        gap_counts = comparison.get("gap_counts") or {}
        if gap_counts:
            lines.append("| 类别 | 上一轮 GAP 规则数 | 本轮 GAP 规则数 |")
            lines.append("|---|---:|---:|")
            for class_name, counts in gap_counts.items():
                lines.append(f"| {class_name} | {counts.get('prev')} | {counts.get('cur')} |")
            lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("口径：状态计数原样取自三类各自报告（正常类有门禁报告时取 "
                 "`atk_coverage_gate_report.json`，否则取生成期的 `atk_coverage_report.json`；"
                 "`atk_special_value_report.json`、"
                 "`atk_invalid_report.json`）；执行数取 `execution_result.json`、"
                 "`execution_result_special.json`（报告执行块）与 `invalid_plan.executed.json`。"
                 "汇总、报告与目标记录位于 `<iter>/atk_coverage/`，执行结果与日志位于其 `execution/` 下。")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _setup_stdout()
    parser = argparse.ArgumentParser(description="ATK 覆盖规则汇总（三类校验 + 执行 → 总结论）")
    parser.add_argument("--iter-dir", required=True, help="当前轮 iter 目录")
    parser.add_argument("--prev-iter-dir", default=None, help="上一轮 iter 目录（给了才做对比）")
    parser.add_argument("--output", default=None, help="JSON 输出路径；缺省 <iter>/atk_coverage/atk_coverage_summary.json")
    parser.add_argument("--md-output", default=None, help="Markdown 输出路径；缺省同名 .md")
    args = parser.parse_args(argv)

    iter_dir = Path(args.iter_dir)
    if not iter_dir.is_dir():
        print(json.dumps({"ok": False, "error": f"iter 目录不存在: {iter_dir}"}, ensure_ascii=False))
        return 2
    prev_dir = Path(args.prev_iter_dir) if args.prev_iter_dir else None
    summary = build_summary(iter_dir, prev_dir)
    output_path = Path(args.output) if args.output else coverage_path(iter_dir, "atk_coverage_summary.json")
    md_path = Path(args.md_output) if args.md_output else output_path.with_suffix(".md")
    _atomic_write(output_path, json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    _atomic_write(md_path, render_markdown(summary))

    overall = summary["overall"]
    print(f"ATK coverage summary -> {output_path}")
    print(f"  markdown -> {md_path}")
    print(f"  总结论: {overall['conclusion']}")
    for class_name in CLASSES:
        entry = summary["classes"][class_name]
        if not entry["applicable"]:
            continue
        print(f"  {class_name}: {entry['conclusion']}")
        for gap in entry["gaps"][:10]:
            print(f"    - [{gap['rule_id']}] {gap['detail']}")
        if len(entry["gaps"]) > 10:
            print(f"    - …共 {len(entry['gaps'])} 条 GAP 明细，详见报告")
        for reason in entry["reasons"]:
            print(f"    * {reason}")
    comp = summary["comparison"]
    if comp.get("available"):
        print(f"  对比上一轮: 退化 {len(comp['regressions'])} 条，"
              f"新不可达 {len(comp['new_unreachable'])} 条，"
              f"GAP 明细增加 {len(comp['gap_detail_increased'])} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
