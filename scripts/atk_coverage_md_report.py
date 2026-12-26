# -*- coding: UTF-8 -*-
"""ATK 用例覆盖规则校验 → Markdown 报告 + 控制台概要。

用法：
    python scripts/atk_coverage_md_report.py --cases <cases.json> [--constraints ...] [--n N]

默认输出到 cases.json 同目录的 ``atk_coverage_report.md``；校验口径完全复用
``agent.generators.atk_coverage.measure.measure``（与 scripts/validate_atk_coverage.py 相同），
不改变任何规则的计算方式。
"""
from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.atk_coverage.measure import MeasureInputError, measure_report  # noqa: E402

STATUS_TEXT = {
    "PASS": "达标",
    "GAP": "有缺口：规则适用、也做得到，但本批用例没达到",
    "UNREACHABLE": "不可达：该规则适用，但受约束限制没有可行取值",
    "UNVERIFIABLE": "无法验证：缺少判断所需的数据",
    "NOT_APPLICABLE": "不适用：该算子没有这条规则要检查的对象",
    "NOT_IMPLEMENTED": "本期未实现",
}


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def _escape_cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _rule_reason(rule: Dict[str, Any]) -> str:
    """规则一览里的一行说明。"""
    details = rule.get("details") or {}
    gap = rule.get("gap_detail") or []
    if gap:
        return _escape_cell(gap[0])
    exempt = rule.get("exempt_detail") or []
    if rule.get("status") == "PASS" and exempt:
        return f"通过（有可豁免 {len(exempt)} 条）"
    if rule.get("status") == "PASS":
        return "达标"
    reason = details.get("reason") if isinstance(details, dict) else None
    if reason:
        return _escape_cell(reason)
    return "—"


def render_markdown(report: Dict[str, Any], cases_path: Path,
                    constraints_path: Optional[Path]) -> str:
    summary = report.get("summary", {}) or {}
    rules = report.get("rules", []) or []
    gap_total = int(summary.get("gap", 0) or 0)
    lines: List[str] = []
    lines.append("# ATK 用例覆盖规则校验报告")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 用例文件 | `{cases_path}` |")
    lines.append(f"| 约束文件 | `{constraints_path}` |" if constraints_path
                 else "| 约束文件 | （未提供） |")
    lines.append(f"| 校验时间 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |")
    lines.append(f"| 规范版本 | {report.get('spec_version', '')} |")
    lines.append(f"| 用例数 total_cases | {report.get('total_cases', '')} |")
    lines.append(f"| 请求 N / 有效 N | {report.get('n_requested', '')} / {report.get('effective_n', '')} |")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    if gap_total:
        lines.append(f"**未达标**：共 {summary.get('total_rules', len(rules))} 条规则，"
                     f"PASS {summary.get('pass', 0)}，GAP {gap_total}。"
                     "详见下方「不满足（GAP）明细」。")
    else:
        lines.append(f"**通过**：共 {summary.get('total_rules', len(rules))} 条规则，无 GAP"
                     f"（PASS {summary.get('pass', 0)}）。")
    lines.append("")
    lines.append("| 状态 | 条数 | 含义 |")
    lines.append("|---|---:|---|")
    for status in ("PASS", "GAP", "UNREACHABLE", "UNVERIFIABLE",
                   "NOT_APPLICABLE", "NOT_IMPLEMENTED"):
        key = status.lower()
        lines.append(f"| {status} | {summary.get(key, 0)} | {STATUS_TEXT.get(status, '')} |")
    lines.append("")
    lines.append("**状态说明**：")
    lines.append("")
    lines.append("- **PASS**：这条规则要检查的取值/主体都满足要求。")
    lines.append("- **GAP**：规则适用、本身也做得到，但本批用例实际没达到（具体差在哪见下方「不满足（GAP）明细」）。")
    lines.append("- **UNREACHABLE（不可达）**：规则适用，但受约束限制、没有任何可行取值（例如支持的 length 域为空）；不是用例的错，也无需改。")
    lines.append("- **UNVERIFIABLE（无法验证）**：缺少判断所需的数据（例如没有声明 dtype/维度、没有可判定的 shape/数值标量）；算不出结论。")
    lines.append("- **NOT_APPLICABLE（不适用）**：该算子没有这条规则要检查的对象（例如没有可选参数、没有 list(Tensor)、没有浮点标量）；不需要查。")
    lines.append("- **NOT_IMPLEMENTED**：本期规范明确不做的规则（6、7、8）。")
    lines.append("")
    lines.append("> **“允许范围 [a, b]”是什么**：配额类规则给每个取值算出一个目标条数 q（按权重分摊）；"
                 "允许实际条数落在 `[floor(0.8×q), ceil(1.2×q)]`（±20% 容差）内。"
                 "明细里的 `实际 N，允许范围 [a,b]` 表示该取值实际出现 N 次，超出这个允许范围。")
    lines.append("")
    lines.append("## 规则一览（21 条）")
    lines.append("")
    lines.append("| # | 规则 | 状态 | 说明 |")
    lines.append("|---:|---|---|---|")
    for i, rule in enumerate(rules, start=1):
        lines.append(f"| {i} | `{rule.get('rule_id', '')}` | {rule.get('status', '')} | "
                     f"{_rule_reason(rule)} |")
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
             ("UNREACHABLE", "UNVERIFIABLE", "NOT_APPLICABLE", "NOT_IMPLEMENTED")]
    if other:
        lines.append("## 其它状态")
        lines.append("")
        for rule in other:
            lines.append(f"- `{rule.get('rule_id', '')}` — {rule.get('status', '')}"
                         + (f"：{_rule_reason(rule)}" if _rule_reason(rule) != "—" else ""))
        lines.append("")

    lines.append("## 健康指标")
    lines.append("")
    if report.get("distinct_rows") is not None:
        lines.append(f"- 不同行数：{report.get('distinct_rows')} / {report.get('total_cases')}"
                     f"（distinct_ratio={report.get('distinct_ratio')}）")
    for warning in report.get("plan_filter_warnings") or []:
        lines.append(f"- 计划支持集过滤告警：{warning}")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("口径：21 条规则与判定阈值来自 `agent/generators/configs/atk_coverage_v2.json`，"
                 "实现见 `agent/generators/atk_coverage/measure.py`；"
                 "本报告不修改规则计算方式。")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    _setup_stdout()
    parser = argparse.ArgumentParser(description="ATK 用例覆盖规则校验 → Markdown 报告")
    parser.add_argument("--cases", required=True, help="cases.json 路径")
    parser.add_argument("--constraints", default=None,
                        help="constraints.json 路径；缺省取 cases 同目录 constraints.json（存在时）")
    parser.add_argument("--spec", default=None, help="规范文件路径（缺省用内置 atk_coverage_v2.json）")
    parser.add_argument("--n", type=int, default=None,
                        help="请求的 N；缺省读 generation_summary.json 的 requested_per_platform")
    parser.add_argument("--execution", default=None, help="execution_result.json（有执行结果时带）")
    parser.add_argument("--output", default=None,
                        help="Markdown 输出路径；缺省 cases 同目录 atk_coverage_report.md")
    parser.add_argument("--strict", action="store_true", help="有 GAP 时退出码 1（默认 0）")
    args = parser.parse_args(argv)

    cases_path = Path(args.cases).resolve()
    constraints_path: Optional[Path] = None
    if args.constraints:
        constraints_path = Path(args.constraints)
    else:
        candidate = cases_path.parent / "constraints.json"
        if candidate.is_file():
            constraints_path = candidate

    try:
        report = measure_report(cases_path, constraints_path=constraints_path,
                                spec_path=args.spec, n=args.n, execution_path=args.execution)
    except MeasureInputError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 3

    out_path = Path(args.output) if args.output else cases_path.parent / "atk_coverage_report.md"
    try:
        out_path.write_text(render_markdown(report, cases_path, constraints_path),
                            encoding="utf-8")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 3

    summary = report.get("summary", {}) or {}
    print(f"ATK coverage check: {cases_path}")
    print("  summary: " + ", ".join(f"{k}={v}" for k, v in summary.items()))
    gaps = [r for r in report.get("rules", []) if r.get("status") == "GAP"]
    if gaps:
        print(f"  GAP rules: {len(gaps)}")
        for rule in gaps:
            detail = (rule.get("gap_detail") or [""])[0]
            print(f"    - {rule.get('rule_id')}: {detail}")
    else:
        print("  GAP rules: 0")
    print(f"  Markdown report -> {out_path}")
    if args.strict and int(summary.get("gap", 0) or 0) > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
