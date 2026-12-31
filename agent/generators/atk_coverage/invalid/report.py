# -*- coding: UTF-8 -*-
"""INVALID 逐规则统计与 Markdown 报告。"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence

RULE_STATUSES = ("PASS", "GAP", "NOT_APPLICABLE")

RULE_STATUS_TEXT = {
    "PASS": "达标：该类全部目标已覆盖（HIT / METADATA_ONLY）",
    "GAP": "有缺口：存在未覆盖目标",
    "NOT_APPLICABLE": "不适用：该算子没有这条规则要检查的对象",
}

COVERED_TARGET_STATUSES = frozenset({"HIT", "METADATA_ONLY"})


def build_rule_results(spec: Any, *, expected: Any,
                       ledger_items: Sequence[Mapping[str, Any]],
                       problem_targets: Optional[Mapping[str, Sequence[str]]] = None
                       ) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    ledger_by_id: Dict[str, Mapping[str, Any]] = {}
    for item in ledger_items or ():
        if isinstance(item, Mapping) and item.get("target_id"):
            ledger_by_id.setdefault(str(item["target_id"]), item)
    problems = dict(problem_targets or {})
    expected_targets = list(getattr(expected, "targets", None) or ())
    not_applicable = list(getattr(expected, "not_applicable", None) or ())
    excluded = list(getattr(expected, "excluded", None) or ())

    rules_out: List[Dict[str, Any]] = []
    for index, rule in enumerate(getattr(spec, "rules", ()) or (), start=1):
        rule_id = rule.id
        targets = [target for target in expected_targets
                   if getattr(target, "rule_id", None) == rule_id]
        na_entries = [item for item in not_applicable
                      if isinstance(item, Mapping) and item.get("rule_id") == rule_id]
        ex_entries = [item for item in excluded
                      if isinstance(item, Mapping) and item.get("rule_id") == rule_id]
        details: Dict[str, Any] = {
            "targets": len(targets),
            "not_applicable": len(na_entries),
            "excluded": len(ex_entries),
        }
        gap_detail: List[str] = []
        if not targets:
            details["reason"] = (
                na_entries[0].get("reason") if na_entries else "NO_TARGETS")
            status = "NOT_APPLICABLE"
        else:
            by_status: Dict[str, int] = {}
            slot_status: Dict[str, int] = {}
            cases = 0
            for target in targets:
                target_id = str(target.target_id)
                item = ledger_by_id.get(target_id) or {}
                state = str(item.get("status") or "MISSING")
                by_status[state] = by_status.get(state, 0) + 1
                for slot in item.get("slots") or []:
                    if not isinstance(slot, Mapping):
                        continue
                    slot_state = str(slot.get("status") or "MISSING")
                    slot_status[slot_state] = slot_status.get(slot_state, 0) + 1
                    if slot.get("case_id") is not None:
                        cases += 1
                if state not in COVERED_TARGET_STATUSES:
                    reason = item.get("reason") or ""
                    gap_detail.append(
                        f"{target_id}: {state}" + (f"（{reason}）" if reason else ""))
                if target_id in problems:
                    first = problems[target_id][0] if problems[target_id] else "校验失败"
                    gap_detail.append(f"{target_id}: 校验失败：{first}")
            details["by_status"] = by_status
            details["slot_status"] = slot_status
            details["cases"] = cases
            if gap_detail:
                status = "GAP"
            else:
                status = "PASS"
        rules_out.append({
            "rule_id": rule_id,
            "code": rule.code,
            "index": index,
            "status": status,
            "details": details,
            "gap_detail": gap_detail,
        })
    summary: Dict[str, int] = {"total_rules": len(rules_out)}
    for key, status in (
        ("pass", "PASS"), ("gap", "GAP"),
        ("not_applicable", "NOT_APPLICABLE"),
    ):
        summary[key] = sum(1 for item in rules_out if item["status"] == status)
    return rules_out, summary


def _escape_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _by_status_text(details: Mapping[str, Any]) -> str:
    items = details.get("by_status") or {}
    if not items:
        return "—"
    order = ("HIT", "METADATA_ONLY", "GAP", "ENGINE_ERROR", "MISSING")
    keys = [key for key in order if key in items] + sorted(
        key for key in items if key not in order)
    return " / ".join(f"{key} {items[key]}" for key in keys)


def _rule_reason(rule: Mapping[str, Any]) -> str:
    status = rule.get("status")
    details = rule.get("details") or {}
    if status == "GAP":
        gaps = rule.get("gap_detail") or []
        return _escape_cell(gaps[0]) if gaps else "有缺口"
    if status == "PASS":
        cases = int(details.get("cases") or 0)
        return f"通过（{cases} 条用例）" if cases else "达标"
    if status == "NOT_APPLICABLE":
        return _escape_cell(details.get("reason") or "—")
    return "—"


def render_markdown(report: Mapping[str, Any], *, plan_path: Any = None,
                    cases_path: Any = None, constraints_path: Any = None) -> str:
    rules = list(report.get("rules") or [])
    summary = report.get("summary") or {}
    coverage = report.get("coverage") or {}
    lines: List[str] = [
        "# 异常值（INVALID）用例校验报告",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| 用例文件 | `{cases_path}` |" if cases_path else "| 用例文件 | — |",
        f"| 目标记录文件 | `{plan_path}` |" if plan_path else "| 目标记录文件 | — |",
        f"| 约束文件 | `{constraints_path}` |" if constraints_path else "| 约束文件 | — |",
        f"| 校验时间 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |",
        f"| 标准 / 平台 | {report.get('standard', '')} / {report.get('platform', '')} |",
        f"| 规范版本 | {report.get('spec_version', '')} |",
        f"| 目标数（期望 / 目标记录） | {report.get('expected_targets', '')} / "
        f"{report.get('ledger_targets', '')} |",
        f"| 用例数 | {coverage.get('cases', report.get('cases', ''))} |",
        "",
        "## 结论",
        "",
    ]
    errors = report.get("errors") or []
    if errors:
        lines.append(
            f"**校验有错误**：`errors` {len(errors)} 条（详见文末「校验错误」）；"
            f"规则状态：PASS {summary.get('pass', 0)}，GAP {summary.get('gap', 0)}。")
    elif summary.get("gap", 0):
        lines.append(
            f"**未达标**：共 {summary.get('total_rules', len(rules))} 条规则，"
            f"PASS {summary.get('pass', 0)}，GAP {summary.get('gap', 0)}，"
            f"不适用 {summary.get('not_applicable', 0)}。")
    else:
        lines.append(
            f"**通过**：共 {summary.get('total_rules', len(rules))} 条规则，无 GAP"
            f"（PASS {summary.get('pass', 0)}，"
            f"不适用 {summary.get('not_applicable', 0)}）。")
    lines.append("")
    lines.append("| 状态 | 条数 | 含义 |")
    lines.append("|---|---:|---|")
    for status in RULE_STATUSES:
        key = status.lower()
        lines.append(f"| {status} | {summary.get(key, 0)} | {RULE_STATUS_TEXT.get(status, '')} |")
    lines.append("")
    lines.append(f"## 规则一览（{len(rules)} 条）")
    lines.append("")
    lines.append("| # | 规则 | 状态 | 目标数 | 目标状态分布 | 说明 |")
    lines.append("|---:|---|---|---:|---|---|")
    for rule in rules:
        details = rule.get("details") or {}
        lines.append(
            f"| {rule.get('index', '')} | `{rule.get('rule_id', '')}` "
            f"({rule.get('code', '')}) | {rule.get('status', '')} | "
            f"{details.get('targets', 0)} | {_escape_cell(_by_status_text(details))} | "
            f"{_rule_reason(rule)} |")
    lines.append("")
    gaps = [rule for rule in rules if rule.get("status") == "GAP"]
    lines.append("## 不满足（GAP）明细")
    lines.append("")
    if not gaps:
        lines.append("（无 GAP）")
        lines.append("")
    for rule in gaps:
        lines.append(f"### {rule.get('rule_id', '')}")
        lines.append("")
        details = rule.get("details") or {}
        lines.append(f"- 目标状态分布：{_by_status_text(details)}")
        for detail in rule.get("gap_detail") or []:
            lines.append(f"- {detail}")
        if not (rule.get("gap_detail") or []):
            lines.append("- （无明细）")
        lines.append("")
    other = [rule for rule in rules if rule.get("status") == "NOT_APPLICABLE"]
    if other:
        lines.append("## 不适用")
        lines.append("")
        for rule in other:
            lines.append(f"- `{rule.get('rule_id', '')}` — {rule.get('status', '')}："
                         f"{_rule_reason(rule)}")
        lines.append("")
    if coverage:
        lines.append("## 目标覆盖汇总")
        lines.append("")
        for key, label in (
            ("targets", "目标集"), ("cases", "已构造用例"),
            ("not_applicable", "不适用条目"), ("excluded", "排除条目"),
        ):
            if coverage.get(key) is not None:
                lines.append(f"- {label}：{coverage.get(key)}")
        lines.append("")
    warnings = report.get("warnings") or []
    if warnings:
        lines.append("## 提示")
        lines.append("")
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")
    if errors:
        lines.append("## 校验错误")
        lines.append("")
        for error in errors:
            lines.append(f"- {error}")
        lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("口径：INVALID 规则来自 `agent/generators/configs/atk_invalid_v2.json`。")
    lines.append("")
    return "\n".join(lines)
