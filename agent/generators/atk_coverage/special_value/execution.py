# -*- coding: UTF-8 -*-
"""执行结果回写：execution_result_special.json → 每个目标的执行状态。

只做纯数据变换（不读文件、不连远端），由 apply_special_value_execution.py 与校验器共用。
按用例 id 关联执行记录，并用主 Tensor 的 dtype / shape / 列表长度复核；执行状态沿用原执行
逻辑（run_result / passed / executed），精度只记录不参与通过判定；运行失败的目标降级为
NOT_EXECUTABLE，原状态保留在 generated_status，重跑成功可恢复。
"""
from __future__ import annotations

import ast
import copy
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# 降级后的目标状态（生成侧状态集合之外，执行侧新增）
STATUS_NOT_EXECUTABLE = "NOT_EXECUTABLE"
REASON_EXECUTION_FAILED = "EXECUTION_FAILED"

# 有用例（已构造）的目标状态：生成侧的 HIT / METADATA_ONLY + 执行侧降级的 NOT_EXECUTABLE
CONSTRUCTED_STATUSES: Tuple[str, ...] = ("HIT", "METADATA_ONLY", STATUS_NOT_EXECUTABLE)

_PRECISION_PASS_ALIASES = ("精度通过", "精度是否通过", "accuracy_pass", "precision_pass")
_PRECISION_DETAIL_ALIASES = ("精度详情", "精度结果", "精度信息", "accuracy_detail", "precision_detail")

_MAX_REASON_CHARS = 2000
_TRUNCATED = "…[truncated]"


def _norm(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").strip().lower())


_PRECISION_PASS_NORM = tuple(_norm(alias) for alias in _PRECISION_PASS_ALIASES)
_PRECISION_DETAIL_NORM = tuple(_norm(alias) for alias in _PRECISION_DETAIL_ALIASES)


def truthy_pass(value: Any) -> Optional[bool]:
    """run_result → True / False / None（无法判读）；未知写法返回 None 而非 False。"""
    if value is None:
        return None
    text = _norm(value)
    if not text:
        return None
    if text in {"pass", "passed", "success", "ok", "成功", "通过", "1", "true", "yes", "y"}:
        return True
    if text in {"fail", "failed", "error", "fail_case", "失败", "未通过", "0", "false", "no", "n"}:
        return False
    if "失败" in text or "fail" in text or "error" in text:
        return False
    if "成功" in text or "通过" in text or "pass" in text:
        return True
    return None


def _as_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _as_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = _norm(value)
    if not text:
        return None
    if text in {"true", "1", "yes", "y", "通过", "pass", "passed", "success", "成功"}:
        return True
    if text in {"false", "0", "no", "n", "失败", "未通过", "fail", "failed", "error"}:
        return False
    return None


def _truncate(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    text = str(text)
    if len(text) <= _MAX_REASON_CHARS:
        return text
    return text[:_MAX_REASON_CHARS] + _TRUNCATED


_LOG_DETAIL_RE = re.compile(
    r"(error|failed|exception|expected|EZ\d{4}|RuntimeError|ValueError|"
    r"AssertionError|\bassert\b|失败|不支持)",
    re.IGNORECASE)
_LOG_MAX_LINES = 80
_LOG_MAX_DETAIL_LINES = 4
_LOG_MAX_DETAIL_CHARS = 800


def failure_detail_from_log(log_content: Optional[str], case_id: Optional[str]) -> Optional[str]:
    """从 atk.log 的 “case <id> run opp failed” 之后摘出错误行；找不到返回 None。"""
    if not log_content or case_id is None:
        return None
    marker = re.compile(rf"\bcase\s+{re.escape(str(case_id))}\s+run opp failed\b")
    lines = str(log_content).splitlines()
    start = next((index for index, line in enumerate(lines) if marker.search(line)), None)
    if start is None:
        return None
    picked: List[str] = []
    first = lines[start]
    tail = first.split("run opp failed", 1)[-1].lstrip(": ").strip()
    if tail:
        picked.append(tail)
    for line in lines[start + 1:start + 1 + _LOG_MAX_LINES]:
        text = line.strip()
        if not text:
            continue
        if marker.search(text) or text.startswith("Traceback (most recent call last)"):
            continue
        if text.startswith('File "') or text.startswith("File '"):
            continue
        if text.startswith("|") or text.startswith("+---"):
            continue  # 报告统计表格行（含 pyaclnn 列名），不是报错原文
        if re.match(r"^\[\d{4}-\d{2}-\d{2} .*\[(INFO|DEBUG)\]", text):
            continue
        if not _LOG_DETAIL_RE.search(text):
            continue
        if text not in picked:
            picked.append(text)
        if len(picked) >= _LOG_MAX_DETAIL_LINES:
            break
    if not picked:
        return None
    detail = " | ".join(picked)
    return detail[:_LOG_MAX_DETAIL_CHARS]


@dataclass
class ExecutionRecord:
    """一条执行报告记录（已归一化）。"""

    case_id: Optional[str]
    run_result: Optional[str] = None
    run_ok: Optional[bool] = None
    failure_reason: Optional[str] = None
    precision_pass: Optional[bool] = None
    max_diff: Optional[float] = None
    case_json: Optional[Dict[str, Any]] = None


def _precision_from_extra(extra: Dict[str, Any]) -> Tuple[Optional[bool], Optional[float]]:
    """从报告的 extra 列取 (精度通过, max_diff)；按别名匹配，多设备列全部为真才通过。"""
    passes: List[bool] = []
    details: List[str] = []
    for key, value in (extra or {}).items():
        header = _norm(key)
        if not header:
            continue
        if any(alias in header for alias in _PRECISION_PASS_NORM):
            flag = _as_bool(value)
            if flag is not None:
                passes.append(flag)
        elif any(alias in header for alias in _PRECISION_DETAIL_NORM):
            if value not in (None, ""):
                details.append(str(value))
    precision_pass: Optional[bool] = None
    if passes:
        precision_pass = all(passes)
    max_diff: Optional[float] = None
    for detail in details:
        try:
            parsed = ast.literal_eval(detail)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        for item in _iter_detail_entries(parsed):
            value = _as_float(item.get("max_diff"))
            if value is not None and (max_diff is None or value > max_diff):
                max_diff = value
    return precision_pass, max_diff


def _iter_detail_entries(parsed: Any) -> Iterable[Dict[str, Any]]:
    """``{'cpu_0': [{'max_diff': ..}, ...]}`` / ``[{'max_diff': ..}]`` → 逐条 dict。"""
    if isinstance(parsed, dict):
        if "max_diff" in parsed:
            yield parsed
            return
        for value in parsed.values():
            yield from _iter_detail_entries(value)
    elif isinstance(parsed, (list, tuple)):
        for value in parsed:
            yield from _iter_detail_entries(value)


def _record_case_id(record: Dict[str, Any]) -> Optional[str]:
    case_json = record.get("case_json")
    if isinstance(case_json, dict):
        raw = case_json.get("id")
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    raw = record.get("id")
    if raw is not None and str(raw).strip():
        return str(raw).strip()
    return None


def normalize_execution(execution: Dict[str, Any]) -> Tuple[List[ExecutionRecord], List[str]]:
    """执行结果 JSON → ``(记录列表, 问题列表)``。

    优先读 ``task_report_data.report_records``（带 ``extra`` 其它列，精度结论在里面），
    退而读顶层 ``records``（只有 id / run_result / failure_reason / case_json）。
    """
    problems: List[str] = []
    if not isinstance(execution, dict):
        return [], ["执行结果必须是对象"]

    report_data = execution.get("task_report_data")
    raw_records: Any = None
    if isinstance(report_data, dict) and isinstance(report_data.get("report_records"), list) \
            and report_data.get("report_records"):
        raw_records = report_data["report_records"]
    elif isinstance(execution.get("records"), list):
        raw_records = execution["records"]
    if raw_records is None:
        return [], []

    records: List[ExecutionRecord] = []
    for index, raw in enumerate(raw_records):
        if not isinstance(raw, dict):
            problems.append(f"执行记录 #{index} 不是对象")
            continue
        case_id = _record_case_id(raw)
        if case_id is None:
            problems.append(f"执行记录 #{index} 缺少用例 id（case_json.id 与 id 都为空）")
        extra = raw.get("extra") if isinstance(raw.get("extra"), dict) else {}
        precision_pass, max_diff = _precision_from_extra(extra)
        run_result = raw.get("run_result")
        records.append(ExecutionRecord(
            case_id=case_id,
            run_result=None if run_result is None else str(run_result),
            run_ok=truthy_pass(run_result),
            failure_reason=(None if raw.get("failure_reason") is None
                            else str(raw.get("failure_reason"))),
            precision_pass=precision_pass,
            max_diff=max_diff,
            case_json=raw.get("case_json") if isinstance(raw.get("case_json"), dict) else None,
        ))
    return records, problems


def index_records(records: Sequence[ExecutionRecord]) -> Tuple[Dict[str, ExecutionRecord], List[str]]:
    """按用例 id 建索引；重复 id 记问题（报告里同一 id 出现两次无法判读）。"""
    problems: List[str] = []
    index: Dict[str, ExecutionRecord] = {}
    for record in records:
        if record.case_id is None:
            continue
        if record.case_id in index:
            problems.append(f"执行记录用例 id 重复: {record.case_id}")
            continue
        index[record.case_id] = record
    return index, problems


def _entries_named(inputs: Any, name: str) -> List[Dict[str, Any]]:
    """展开后的用例 inputs 里名字为 ``name`` 的条目（列表参数会展开成多条）。"""
    found: List[Dict[str, Any]] = []
    if isinstance(inputs, dict):
        inputs = [inputs]
    if not isinstance(inputs, (list, tuple)):
        return found
    for item in inputs:
        if isinstance(item, dict):
            if item.get("name") == name:
                found.append(item)
        elif isinstance(item, (list, tuple)):
            found.extend(_entries_named(item, name))
    return found


def record_case_problems(case: Dict[str, Any], record: ExecutionRecord,
                         block: Dict[str, Any]) -> List[str]:
    """比对执行记录里的 case_json 与目标记录里的用例（主 Tensor dtype / shape / 列表长度）。"""
    problems: List[str] = []
    case_json = record.case_json
    if not isinstance(case_json, dict) or "inputs" not in case_json:
        return problems
    main_name = block.get("main_tensor")
    if not main_name:
        return problems
    expected = _entries_named(case.get("inputs"), main_name)
    actual = _entries_named(case_json.get("inputs"), main_name)
    if not expected or not actual:
        return problems
    exp = expected[0]
    length = exp.get("length")
    if isinstance(length, int) and not isinstance(length, bool):
        if len(actual) != length:
            problems.append(
                f"执行记录主 Tensor {main_name} 展开 {len(actual)} 个元素 != 用例长度 {length}")
    else:
        if len(actual) != 1:
            problems.append(
                f"执行记录主 Tensor {main_name} 出现 {len(actual)} 次，非列表参数应恰好 1 次")
        exp_shape = exp.get("shape")
        act_shape = actual[0].get("shape")
        if isinstance(exp_shape, list) and isinstance(act_shape, list) \
                and [int(v) for v in exp_shape] != [int(v) for v in act_shape]:
            problems.append(
                f"执行记录主 Tensor {main_name} shape {act_shape} != 用例 {exp_shape}")
    exp_dtype = exp.get("dtype")
    for entry in actual:
        if exp_dtype is not None and entry.get("dtype") is not None \
                and str(entry.get("dtype")).lower() != str(exp_dtype).lower():
            problems.append(
                f"执行记录主 Tensor {main_name} dtype {entry.get('dtype')} != 用例 {exp_dtype}")
            break
    return problems


def precision_applicable(kind: Optional[str], mode: Optional[str],
                         inf_nan_modes: Iterable[str]) -> bool:
    """Inf/NaN 内容目标的精度结论不可信；只用于记录，不参与通过判定。"""
    return not (kind == "content" and mode is not None and mode in (
        inf_nan_modes if isinstance(inf_nan_modes, (set, frozenset))
        else frozenset(inf_nan_modes or ())))


def _case_block(case: Dict[str, Any]) -> Dict[str, Any]:
    block = case.get("special_value")
    return block if isinstance(block, dict) else {}


def summarize(plan: Dict[str, Any], cases: Sequence[Dict[str, Any]],
              execution: Dict[str, Any], *,
              inf_nan_modes: Iterable[str] = ()) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any], List[str]]:
    """独立计算每个已构造目标的执行状态，返回 (blocks, summary, problems)；不读目标记录 execution 块。"""
    problems: List[str] = []
    inf_nan_mode_set = (inf_nan_modes if isinstance(inf_nan_modes, (set, frozenset))
                        else frozenset(inf_nan_modes or ()))
    records, record_problems = normalize_execution(execution)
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

    blocks: Dict[str, Dict[str, Any]] = {}
    used_ids: set = set()
    for item in (plan.get("targets") or []):
        if not isinstance(item, dict):
            continue
        target_id = item.get("target_id")
        status = item.get("status")
        if status not in CONSTRUCTED_STATUSES:
            continue
        case_id = item.get("case_id")
        case = case_by_id.get(str(case_id).strip()) if case_id is not None else None
        if case is None:
            problems.append(f"{target_id}: 目标状态 {status} 但找不到 case_id={case_id!r} 的用例")
            continue
        key = str(case_id).strip()
        used_ids.add(key)
        block = _case_block(case)
        if block.get("target_id") != target_id:
            problems.append(
                f"{target_id}: 用例 special_value.target_id={block.get('target_id')!r} 与目标记录不一致")
        record = by_id.get(key)
        mismatch = record_case_problems(case, record, block) if record is not None else []
        problems.extend(f"{target_id}: {text}" for text in mismatch)
        applies = precision_applicable(item.get("kind"), item.get("mode"), inf_nan_mode_set)
        # passed：原执行逻辑的通过判定；记录与用例对不上、或 run_result 判读不了 → None（不算失败）
        passed = None if (record is None or mismatch or record.run_ok is None) else record.run_ok
        detail = (failure_detail_from_log((execution or {}).get("log_content"), key)
                  if passed is False and isinstance(execution, dict) else None)
        blocks[target_id] = {
            "executed": record is not None,
            "passed": passed,
            "case_id": case_id,
            "run_result": record.run_result if record is not None else None,
            "failure_reason": _truncate(record.failure_reason) if record is not None else None,
            "failure_detail": detail,
            "precision_applicable": applies,
            "precision_pass": record.precision_pass if record is not None else None,
            "max_diff": record.max_diff if record is not None else None,
            "mismatch": list(mismatch),
        }

    orphans = sorted(set(by_id) - used_ids)
    for case_id in orphans:
        problems.append(f"执行记录里的用例 id {case_id} 不在本次特殊值用例中（报告可能不属于本批）")

    report_data = execution.get("task_report_data") if isinstance(execution, dict) else None
    parse_error = report_data.get("parse_error") if isinstance(report_data, dict) else None
    if parse_error:
        problems.append(f"执行报告解析失败: {parse_error}")

    summary: Dict[str, Any] = {
        "records": len(records),
        "status": (execution or {}).get("status") if isinstance(execution, dict) else None,
        "engine_error": (execution or {}).get("engine_error") or "" if isinstance(execution, dict) else "",
        "constructed": len(blocks),
        "executed": 0,
        "passed": 0,
        "precision_failed": 0,
        "failed": 0,
        "uninterpretable": 0,
        "not_executed": 0,
        "orphan_records": len(orphans),
    }
    for block in blocks.values():
        if not block["executed"]:
            summary["not_executed"] += 1
            continue
        summary["executed"] += 1
        if block["passed"] is True:
            summary["passed"] += 1
        elif block["passed"] is False:
            summary["failed"] += 1
        else:
            summary["uninterpretable"] += 1
        # 精度只记录：可信（有限值目标）且精度不通过的条数，不影响 passed
        if block["precision_applicable"] and block["precision_pass"] is False:
            summary["precision_failed"] += 1
    return blocks, summary, problems


def recount(targets: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """按目标记录条目重算状态计数（``planned`` = 条目数）。"""
    counts: Dict[str, int] = {}
    planned = 0
    for item in targets:
        if not isinstance(item, dict):
            continue
        planned += 1
        status = item.get("status")
        counts[status] = counts.get(status, 0) + 1
    counts["planned"] = planned
    return counts


def apply_execution(plan: Dict[str, Any], cases: Sequence[Dict[str, Any]],
                    execution: Dict[str, Any], *,
                    inf_nan_modes: Iterable[str] = (),
                    source: str = "") -> Tuple[Dict[str, Any], List[str]]:
    """把执行结果回写进目标记录副本（不修改入参），返回 (新目标记录, 问题列表)。

    已构造目标追加 execution 块；运行失败降级 NOT_EXECUTABLE（保留 generated_status）；
    重跑成功恢复原状态；顶层写入 execution_summary 并重算 counts。
    """
    updated = copy.deepcopy(plan)
    blocks, summary, problems = summarize(updated, cases, execution, inf_nan_modes=inf_nan_modes)
    targets = updated.get("targets")
    if not isinstance(targets, list):
        return updated, problems + ["目标记录缺少 targets 数组"]

    seen: set = set()
    downgraded = 0
    restored = 0
    for item in targets:
        if not isinstance(item, dict):
            continue
        target_id = item.get("target_id")
        if target_id in seen:
            problems.append(f"目标记录 target_id 重复: {target_id}")
        seen.add(target_id)
        block = blocks.get(target_id)
        if block is None:
            continue
        status = item.get("status")
        generated = item.get("generated_status") or status
        item["generated_status"] = generated
        item["execution"] = block
        evidence = item.get("evidence")
        evidence = dict(evidence) if isinstance(evidence, dict) else {}
        if block["passed"] is False:
            evidence["execution"] = {
                "kind": "execution_failed",
                "case_id": block["case_id"],
                "run_result": block["run_result"],
                "failure_reason": block["failure_reason"],
                "failure_detail": block.get("failure_detail"),
                "source": source,
                "remote_output_dir": (execution or {}).get("remote_output_dir"),
            }
            item["status"] = STATUS_NOT_EXECUTABLE
            item["reason"] = REASON_EXECUTION_FAILED
            downgraded += 1
        elif block["passed"] is True:
            evidence.pop("execution", None)
            if status == STATUS_NOT_EXECUTABLE:
                item["status"] = generated
                item["reason"] = ""
                restored += 1
        # else：本次没有明确的执行结论（未随批 / 判读不了 / 记录与用例对不上）——
        # 保持原状态，只有"运行成功"才把 NOT_EXECUTABLE 恢复成生成侧状态。
        item["evidence"] = evidence

    summary = dict(summary)
    summary["source"] = source
    summary["downgraded"] = downgraded
    summary["restored"] = restored
    updated["execution_summary"] = summary
    updated["counts"] = recount(targets)
    return updated, problems


__all__ = [
    "CONSTRUCTED_STATUSES",
    "ExecutionRecord",
    "REASON_EXECUTION_FAILED",
    "STATUS_NOT_EXECUTABLE",
    "apply_execution",
    "failure_detail_from_log",
    "index_records",
    "normalize_execution",
    "precision_applicable",
    "recount",
    "record_case_problems",
    "summarize",
    "truthy_pass",
]
