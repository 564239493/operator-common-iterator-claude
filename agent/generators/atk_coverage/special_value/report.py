# -*- coding: UTF-8 -*-
"""特殊值逐规则统计与 Markdown 报告。

每条规则给出 PASS / GAP / UNREACHABLE / NOT_APPLICABLE 等状态、目标状态分布、缺口与
可豁免明细；顶层 summary 按状态计数。没有目标 → NOT_APPLICABLE；存在未覆盖目标 → GAP；
全部目标 EXEMPT → UNREACHABLE；其余（HIT / METADATA_ONLY / 部分 EXEMPT）→ PASS。
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

RULE_STATUSES: tuple[str, ...] = (
    "PASS", "GAP", "UNREACHABLE", "NOT_APPLICABLE", "UNVERIFIABLE", "NOT_IMPLEMENTED",
)

RULE_STATUS_TEXT: Dict[str, str] = {
    "PASS": "达标：规则适用，全部目标已覆盖（命中 / METADATA_ONLY / 可豁免）",
    "GAP": "有缺口：规则适用，但有目标未覆盖",
    "UNREACHABLE": "不可达：规则适用，但全部目标受算子约束限制不可构造（已具名豁免，不计入缺口）",
    "NOT_APPLICABLE": "不适用：该算子没有这条规则要检查的对象",
    "UNVERIFIABLE": "无法验证：缺少判断所需的数据或规则计算出错",
    "NOT_IMPLEMENTED": "本期未实现",
}

NOT_APPLICABLE_TEXT: Dict[str, str] = {
    "NO_TENSOR_INPUT": "没有 Tensor 输入（没有主 Tensor）",
    "NO_DTYPE_DECLARED": "主 Tensor 没有声明 dtype",
    "MAIN_TENSOR_NOT_LIST": "主 Tensor 不是 list(Tensor)",
    "RANK0_NOT_DECLARED": "DSL 未声明 0 维合法（规则 4 不生成目标）",
    "NDIM_DOMAIN_EMPTY": "主 Tensor 的正维度域为空",
    "DTYPE_DOMAIN_EMPTY": "主 Tensor 的 dtype 域为空",
    "ALL_EXCLUDED_BY_MATRIX": "全部组合被可用性矩阵 / 可表示性排除（不进目标集）",
    "NO_TARGETS": "没有生成目标",
}

COVERED_TARGET_STATUSES = frozenset({"HIT", "METADATA_ONLY", "EXEMPT"})


def _not_applicable_reason(main_reason: Optional[str], rule_excluded: Sequence[Any],
                           rule_notgen: Sequence[Any], rule_notes: Sequence[Mapping[str, Any]]) -> str:
    if main_reason:
        return str(main_reason)
    for item in rule_notgen:
        reason = getattr(item, "reason", None)
        if reason:
            return str(reason)
    if rule_excluded:
        return "ALL_EXCLUDED_BY_MATRIX"
    for note in rule_notes:
        if note.get("kind") == "rule" and note.get("reason"):
            return str(note["reason"])
    return "NO_TARGETS"


def build_rule_results(
    spec: Any,
    *,
    expected: Any,
    ledger_items: Sequence[Mapping[str, Any]],
    length_blocked: Iterable[str] = (),
    problem_targets: Optional[Mapping[str, Sequence[str]]] = None,
) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    """按 ``spec.rules`` 顺序计算逐规则结果与状态汇总。

    ``expected`` 是独立重算的 :class:`TargetSet`（或同属性对象）；
    ``ledger_items`` 是目标记录 ``targets`` 数组；``problem_targets`` 是校验器复核
    失败的目标（target_id → 错误列表），命中即该规则记 GAP。
    """
    blocked = set(length_blocked or ())
    problems = dict(problem_targets or {})
    ledger_by_id: Dict[str, Mapping[str, Any]] = {}
    for item in ledger_items or ():
        if isinstance(item, Mapping) and item.get("target_id"):
            ledger_by_id.setdefault(str(item["target_id"]), item)

    expected_targets = list(getattr(expected, "targets", None) or ())
    excluded_items = list(getattr(expected, "excluded", None) or ())
    notgen_items = list(getattr(expected, "not_generated", None) or ())
    notes = list(getattr(expected, "notes", None) or ())
    main_none = getattr(expected, "main_tensor", None) is None
    main_reason = None
    if main_none:
        main_reason = next(
            (note.get("reason") for note in notes
             if isinstance(note, Mapping) and note.get("kind") == "main_tensor"),
            "NO_TENSOR_INPUT",
        )

    rules_out: List[Dict[str, Any]] = []
    for index, rule in enumerate(getattr(spec, "rules", ()) or (), start=1):
        rule_id = rule.id
        targets = [t for t in expected_targets if getattr(t, "rule_id", None) == rule_id]
        rule_excluded = [e for e in excluded_items if getattr(e, "rule_id", None) == rule_id]
        rule_notgen = [n for n in notgen_items if getattr(n, "rule_id", None) == rule_id]
        rule_notes = [n for n in notes
                      if isinstance(n, Mapping) and n.get("rule_id") == rule_id]
        details: Dict[str, Any] = {
            "targets": len(targets),
            "excluded_by_matrix": len(rule_excluded),
            "not_generated": len(rule_notgen),
        }
        gap_detail: List[str] = []
        exempt_detail: List[str] = []

        if not targets:
            details["reason"] = _not_applicable_reason(
                str(main_reason) if main_reason else None,
                rule_excluded, rule_notgen, rule_notes)
            status = "NOT_APPLICABLE"
        else:
            by_status: Dict[str, int] = {}
            status_by_id: Dict[str, str] = {}
            for target in targets:
                target_id = str(target.target_id)
                item = ledger_by_id.get(target_id)
                state = str((item or {}).get("status") or "MISSING")
                status_by_id[target_id] = state
                by_status[state] = by_status.get(state, 0) + 1
            details["by_status"] = by_status
            details["metadata_only"] = by_status.get("METADATA_ONLY", 0)
            details["exempt"] = by_status.get("EXEMPT", 0)

            non_covered: List[str] = []
            for target in targets:
                target_id = str(target.target_id)
                state = status_by_id[target_id]
                item = ledger_by_id.get(target_id) or {}
                reason = item.get("reason") or ""
                if state == "EXEMPT":
                    exempt_detail.append(f"{target_id}: {reason or 'EXEMPT'}")
                if state not in COVERED_TARGET_STATUSES:
                    non_covered.append(target_id)
                    gap_detail.append(
                        f"{target_id}: {state}" + (f"（{reason}）" if reason else ""))
                elif target_id in blocked:
                    non_covered.append(target_id)
                    gap_detail.append(f"{target_id}: 最大可行长度被工程限额挡住（未证实）")
                if target_id in problems:
                    non_covered.append(target_id)
                    first = problems[target_id][0] if problems[target_id] else "校验失败"
                    gap_detail.append(f"{target_id}: 校验失败：{first}")

            states = set(status_by_id.values())
            if non_covered:
                status = "NOT_IMPLEMENTED" if (
                    states == {"NOT_IMPLEMENTED"}
                    and not (set(status_by_id) & blocked)
                    and not problems
                ) else "GAP"
            elif states == {"EXEMPT"}:
                status = "UNREACHABLE"
            else:
                status = "PASS"

        rules_out.append({
            "rule_id": rule_id,
            "index": index,
            "status": status,
            "details": details,
            "gap_detail": gap_detail,
            "exempt_detail": exempt_detail,
        })

    summary: Dict[str, int] = {"total_rules": len(rules_out)}
    for key, status in (
        ("pass", "PASS"),
        ("gap", "GAP"),
        ("not_applicable", "NOT_APPLICABLE"),
        ("unreachable", "UNREACHABLE"),
        ("unverifiable", "UNVERIFIABLE"),
        ("not_implemented", "NOT_IMPLEMENTED"),
    ):
        summary[key] = sum(1 for item in rules_out if item["status"] == status)
    summary["exempt"] = sum(len(item.get("exempt_detail") or []) for item in rules_out)
    return rules_out, summary


# ---- Markdown ----
def _escape_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _by_status_text(details: Mapping[str, Any]) -> str:
    items = details.get("by_status") or {}
    if not items:
        return "—"
    order = ("HIT", "METADATA_ONLY", "EXEMPT", "NOT_EXECUTABLE", "NOT_CONSTRUCTIBLE",
             "GAP", "ENGINE_ERROR", "NOT_IMPLEMENTED", "MISSING")
    keys = [key for key in order if key in items] + sorted(
        key for key in items if key not in order)
    return " / ".join(f"{key} {items[key]}" for key in keys)


def _rule_reason(rule: Mapping[str, Any]) -> str:
    status = rule.get("status")
    details = rule.get("details") or {}
    gap = rule.get("gap_detail") or []
    exempt = rule.get("exempt_detail") or []
    if status == "GAP":
        return _escape_cell(gap[0]) if gap else "有缺口"
    if status == "PASS":
        notes: List[str] = []
        if exempt:
            notes.append(f"有可豁免 {len(exempt)} 条")
        metadata_only = int(details.get("metadata_only") or 0)
        if metadata_only:
            notes.append(f"METADATA_ONLY {metadata_only} 条")
        return "通过（" + "，".join(notes) + "）" if notes else "达标"
    if status == "UNREACHABLE":
        return f"不可达（全部 {len(exempt)} 条目标受约束限制，已具名豁免）"
    if status == "NOT_APPLICABLE":
        reason = str(details.get("reason") or "")
        return _escape_cell(NOT_APPLICABLE_TEXT.get(reason, reason or "—"))
    if status == "NOT_IMPLEMENTED":
        return "本期未实现"
    if status == "UNVERIFIABLE":
        return _escape_cell(details.get("reason") or "—")
    return "—"


def render_markdown(
    report: Mapping[str, Any],
    *,
    plan_path: Any = None,
    cases_path: Any = None,
    constraints_path: Any = None,
) -> str:
    """把校验报告渲染成 Markdown（与 NORMAL 的 atk_coverage_report.md 同风格）。"""
    rules = list(report.get("rules") or [])
    summary = report.get("summary") or {}
    coverage = report.get("coverage") or {}
    lines: List[str] = []
    lines.append("# 特殊值（SPECIAL_VALUE）用例校验报告")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 用例文件 | `{cases_path}` |" if cases_path else "| 用例文件 | — |")
    lines.append(f"| 目标记录文件 | `{plan_path}` |" if plan_path else "| 目标记录文件 | — |")
    lines.append(f"| 约束文件 | `{constraints_path}` |" if constraints_path
                 else "| 约束文件 | — |")
    lines.append(f"| 校验时间 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |")
    lines.append(f"| 标准 / 平台 | {report.get('standard', '')} / {report.get('platform', '')} |")
    lines.append(f"| 规范版本 | {report.get('spec_version', '')} |")
    lines.append(
        f"| 目标数（期望 / 目标记录） | {report.get('expected_targets', '')} / "
        f"{report.get('ledger_targets', '')} |")
    if not report.get("applicable", True):
        lines.append(
            f"| 适用性 | 不适用（{report.get('not_applicable_reason') or '无主 Tensor'}） |")
    lines.append(f"| 用例（已构造 / 计划） | {coverage.get('constructed', '')} / "
                 f"{coverage.get('planned', '')} |")
    execution = report.get("execution")
    if isinstance(execution, Mapping):
        lines.append(f"| 执行（已执行 / 通过 / 失败） | {coverage.get('executed', '')} / "
                     f"{coverage.get('passed', '')} / {coverage.get('failed', '')} |")
    lines.append("")

    lines.append("## 结论")
    lines.append("")
    errors = report.get("errors") or []
    if errors:
        lines.append(f"**校验有错误**：`errors` {len(errors)} 条（详见文末「校验错误」）；"
                     f"规则状态：PASS {summary.get('pass', 0)}，GAP {summary.get('gap', 0)}，"
                     f"不适用 {summary.get('not_applicable', 0)}，"
                     f"不可达 {summary.get('unreachable', 0)}。")
    elif summary.get("gap", 0):
        lines.append(f"**未达标**：共 {summary.get('total_rules', len(rules))} 条规则，"
                     f"PASS {summary.get('pass', 0)}，GAP {summary.get('gap', 0)}。"
                     "详见下方「不满足（GAP）明细」。")
    else:
        lines.append(f"**通过**：共 {summary.get('total_rules', len(rules))} 条规则，无 GAP"
                     f"（PASS {summary.get('pass', 0)}，"
                     f"不适用 {summary.get('not_applicable', 0)}，"
                     f"不可达 {summary.get('unreachable', 0)}）。")
    lines.append("")
    lines.append("| 状态 | 条数 | 含义 |")
    lines.append("|---|---:|---|")
    for status in RULE_STATUSES:
        key = {
            "PASS": "pass", "GAP": "gap", "NOT_APPLICABLE": "not_applicable",
            "UNREACHABLE": "unreachable", "UNVERIFIABLE": "unverifiable",
            "NOT_IMPLEMENTED": "not_implemented",
        }[status]
        lines.append(
            f"| {status} | {summary.get(key, 0)} | {RULE_STATUS_TEXT.get(status, '')} |")
    lines.append("")
    lines.append("**状态说明**：")
    lines.append("")
    lines.append("- **PASS**：规则适用，全部目标已覆盖（`HIT` / `METADATA_ONLY` / `EXEMPT`）。")
    lines.append("- **GAP**：规则适用，但有目标未覆盖（`GAP` / `ENGINE_ERROR` / "
                 "`NOT_CONSTRUCTIBLE` / `NOT_EXECUTABLE` / 工程限额未证实 / 校验失败）。")
    lines.append("- **UNREACHABLE（不可达）**：规则适用，但全部目标受算子约束限制不可构造，"
                 "已具名豁免（豁免目标不计入未完成）。")
    lines.append("- **NOT_APPLICABLE（不适用）**：该算子没有这条规则要检查的对象"
                 "（例如没有 Tensor 输入、主 Tensor 不是 list(Tensor)、未声明 0 维）。")
    lines.append("- **UNVERIFIABLE / NOT_IMPLEMENTED**：无法判断 / 本期未实现。")
    lines.append("")

    lines.append(f"## 规则一览（{len(rules)} 条）")
    lines.append("")
    lines.append("| # | 规则 | 状态 | 目标数 | 目标状态分布 | 说明 |")
    lines.append("|---:|---|---|---:|---|---|")
    for rule in rules:
        details = rule.get("details") or {}
        lines.append(
            f"| {rule.get('index', '')} | `{rule.get('rule_id', '')}` | "
            f"{rule.get('status', '')} | {details.get('targets', 0)} | "
            f"{_escape_cell(_by_status_text(details))} | {_rule_reason(rule)} |")
    lines.append("")

    gaps = [r for r in rules if r.get("status") == "GAP"]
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

    exempt_rules = [r for r in rules if r.get("exempt_detail")]
    if exempt_rules:
        lines.append("## 可豁免明细")
        lines.append("")
        for rule in exempt_rules:
            lines.append(f"### {rule.get('rule_id', '')}")
            lines.append("")
            for detail in rule.get("exempt_detail") or []:
                lines.append(f"- {detail}")
            lines.append("")

    other = [r for r in rules if r.get("status") in
             ("UNREACHABLE", "NOT_APPLICABLE", "UNVERIFIABLE", "NOT_IMPLEMENTED")]
    if other:
        lines.append("## 其它状态")
        lines.append("")
        for rule in other:
            lines.append(f"- `{rule.get('rule_id', '')}` — {rule.get('status', '')}"
                         f"：{_rule_reason(rule)}")
        lines.append("")

    if coverage:
        lines.append("## 目标覆盖汇总")
        lines.append("")
        for key, label in (
            ("planned", "目标集"), ("constructed", "已构造用例"),
            ("executed", "已执行"), ("passed", "通过（运行 SUCCESS）"),
            ("failed", "运行失败（NOT_EXECUTABLE）"),
            ("precision_failed", "精度不通过（只记录、不判定）"),
            ("uninterpretable", "执行结果判读不了"),
            ("not_executed", "未执行（含被屏蔽 / METADATA_ONLY）"),
        ):
            if coverage.get(key) is not None:
                lines.append(f"- {label}：{coverage.get(key)}")
        lines.append("")
        if isinstance(execution, Mapping):
            lines.append("## 执行侧三态")
            lines.append("")
            lines.append(f"- `writeback_ok`：{execution.get('writeback_ok')}")
            lines.append(f"- 执行未覆盖项："
                         f"{', '.join(execution.get('not_green') or []) or '（无）'}")
            lines.append("")

    warnings = report.get("warnings") or []
    if warnings:
        lines.append("## 未覆盖提示")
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
    lines.append("口径：特殊值规则来自 `agent/generators/configs/atk_special_value_v2.json`。")
    lines.append("")
    return "\n".join(lines)
