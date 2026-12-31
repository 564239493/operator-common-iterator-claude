# -*- coding: UTF-8 -*-
"""INVALID 执行结果回写：保留生成侧状态，另记执行通过/失败/未执行与原报错。"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..special_value.execution import (
    failure_detail_from_log,
    index_records,
    normalize_execution,
)

COVERED_SLOT_STATUSES = ("HIT", "METADATA_ONLY")


def _truncate(value: Any, limit: int = 4000) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _invalid_block(case: Any) -> Dict[str, Any]:
    block = case.get("invalid") if isinstance(case, dict) else None
    return block if isinstance(block, dict) else {}


def apply_execution(plan: Dict[str, Any], cases: Sequence[Dict[str, Any]],
                    execution: Dict[str, Any], *, source: str = ""
                    ) -> Tuple[Dict[str, Any], List[str]]:
    """把执行结果写入目标记录副本；不修改生成侧 status / reason。"""
    updated = copy.deepcopy(plan)
    problems: List[str] = []
    records, record_problems = normalize_execution(execution if isinstance(execution, dict) else {})
    problems.extend(record_problems)
    by_id, index_problems = index_records(records)
    problems.extend(index_problems)

    case_by_id: Dict[str, Dict[str, Any]] = {}
    for index, case in enumerate(cases or []):
        if not isinstance(case, dict):
            problems.append(f"用例 #{index} 不是对象")
            continue
        raw_id = case.get("id")
        if raw_id is None or not str(raw_id).strip():
            problems.append(f"用例 #{index} 缺少 id，无法与执行记录关联")
            continue
        key = str(raw_id).strip()
        if key in case_by_id:
            problems.append(f"用例 id 重复: {key}")
            continue
        case_by_id[key] = case

    used_ids: set = set()
    slots_total = 0
    slots_with_case = 0
    executed = 0
    passed = 0
    failed = 0
    uninterpretable = 0
    not_executed = 0
    attribution_pending = 0

    for target in (updated.get("targets") or []):
        if not isinstance(target, dict):
            continue
        target_id = str(target.get("target_id") or "")
        slots = target.get("slots") if isinstance(target.get("slots"), list) else []
        target_executed = 0
        target_passed = 0
        target_failed = 0
        target_not_executed = 0
        target_uninterpretable = 0
        for slot in slots:
            if not isinstance(slot, dict):
                continue
            slots_total += 1
            case_id = slot.get("case_id")
            if case_id is None or slot.get("status") not in COVERED_SLOT_STATUSES:
                continue
            key = str(case_id).strip()
            slots_with_case += 1
            used_ids.add(key)
            case = case_by_id.get(key)
            if case is None:
                problems.append(
                    f"{target_id}: 槽位 {slot.get('slot_id')} 引用 case_id={case_id!r} "
                    "但用例文件里找不到")
                continue
            block = _invalid_block(case)
            if block.get("target_id") != target_id:
                problems.append(
                    f"{target_id}: 用例 {key} 的 invalid.target_id="
                    f"{block.get('target_id')!r} 与目标记录不一致")
            record = by_id.get(key)
            run_ok: Optional[bool] = None
            if record is not None:
                run_ok = record.run_ok
            detail = (failure_detail_from_log(
                (execution or {}).get("log_content"), key)
                if record is not None and run_ok is False and isinstance(execution, dict)
                else None)
            if record is None:
                output_status = "NOT_EXECUTED"
                not_executed += 1
                target_not_executed += 1
                passed_flag = None
            elif run_ok is True:
                output_status = "PASSED"
                passed_flag = True
                executed += 1
                passed += 1
                target_executed += 1
                target_passed += 1
            elif run_ok is False:
                output_status = "FAILED"
                passed_flag = False
                executed += 1
                failed += 1
                attribution_pending += 1
                target_executed += 1
                target_failed += 1
            else:
                output_status = "UNINTERPRETABLE"
                passed_flag = None
                executed += 1
                uninterpretable += 1
                target_executed += 1
                target_uninterpretable += 1
            slot["execution"] = {
                "case_id": case_id,
                "generation_status": slot.get("status"),
                "output_status": output_status,
                "executed": record is not None,
                "passed": passed_flag,
                "run_result": None if record is None else record.run_result,
                "failure_reason": _truncate(
                    None if record is None else record.failure_reason),
                "failure_detail": detail,
                "attribution": ("PENDING" if output_status == "FAILED" else None),
            }
        target["execution"] = {
            "executed": target_executed,
            "passed": target_passed,
            "failed": target_failed,
            "uninterpretable": target_uninterpretable,
            "not_executed": target_not_executed,
            "attribution": ("PENDING" if target_failed else None),
        }

    for key in sorted(set(by_id) - used_ids):
        problems.append(f"执行记录里的用例 id {key} 不在本次 INVALID 用例中（报告可能不属于本批）")
    report_data = execution.get("task_report_data") if isinstance(execution, dict) else None
    parse_error = report_data.get("parse_error") if isinstance(report_data, dict) else None
    if parse_error:
        problems.append(f"执行报告解析失败: {parse_error}")

    updated["execution_summary"] = {
        "source": source,
        "records": len(records),
        "status": execution.get("status") if isinstance(execution, dict) else None,
        "engine_error": (
            execution.get("engine_error") or "" if isinstance(execution, dict) else ""),
        "slots": slots_total,
        "constructed": slots_with_case,
        "executed": executed,
        "passed": passed,
        "failed": failed,
        "uninterpretable": uninterpretable,
        "not_executed": not_executed,
        "orphan_records": len(set(by_id) - used_ids),
        "attribution_pending": attribution_pending,
        "attribution_note": (
            "只记录执行通过 / 执行失败 / 未执行与报错原文；"
            "失败原因是否对应目标规则（拦截 / 非目标原因）待归因，不做自动判定"),
    }
    return updated, problems
