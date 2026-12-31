#!/usr/bin/env python3
"""异常值（INVALID）独立校验器。

从 constraints 与规则配置独立重算期望目标集，与目标记录逐条比对；逐条重验每个用例的
目标为假 / 守卫为真 / 其余规则不为假，并核对 id、目标状态与用例一致。

已知边界：目标状态由目标记录的槽位状态推出，不重跑候选搜索；本应可构造却被记成 GAP
的槽位不会被本校验器发现。
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.common_utils.logger_util import (  # noqa: E402
    get_logger,
    init_logger,
)

def _init_logging() -> None:
    try:  # 求值/生成模块内部通过 get_logger() 取全局实例
        get_logger()
        return
    except RuntimeError:
        pass
    for log_dir in (ROOT / "logs" / "generator",
                    Path(tempfile.gettempdir()) / "atk_invalid_logs"):
        try:
            init_logger(log_name="atk_invalid_validate", log_dir=str(log_dir))
            return
        except Exception:
            continue


_init_logging()

from agent.generators.atk_coverage.invalid.config import load_spec  # noqa: E402
from agent.generators.atk_coverage.invalid.generate import (  # noqa: E402
    COVERED_SLOT_STATUSES,
    SLOT_EXCLUDED,
    TARGET_GAP,
    TARGET_HIT,
    TARGET_METADATA_ONLY,
)
from agent.generators.atk_coverage.invalid.report import (  # noqa: E402
    build_rule_results,
    render_markdown,
)
from agent.generators.atk_coverage.invalid.rules import build_rules  # noqa: E402
from agent.generators.atk_coverage.invalid.targets import derive_targets  # noqa: E402
from agent.generators.atk_coverage.invalid.verify import (  # noqa: E402
    Evaluator,
    review_candidate,
)
from agent.generators.common_utils.data_handle_utils import DataHandleUtil  # noqa: E402
from agent.generators.operator_handle_main import _build_constraint_data  # noqa: E402


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _target_field(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def _compare_entries(name: str, expected: List[Dict[str, Any]],
                     ledger: Any, errors: List[str]) -> None:
    if not isinstance(ledger, list):
        errors.append(f"目标记录 {name} 必须是数组")
        return

    def key(item: Any) -> str:
        return json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)

    expected_keys = {key(item) for item in expected}
    ledger_keys = {key(item) for item in ledger if isinstance(item, dict)}
    for item in sorted(expected_keys - ledger_keys):
        errors.append(f"目标记录 {name} 缺少期望条目: {item}")
    for item in sorted(ledger_keys - expected_keys):
        errors.append(f"目标记录 {name} 多出条目: {item}")


def _compare_targets(expected_targets: List[Any], ledger_targets: List[Any],
                     errors: List[str]) -> None:
    expected_by_id = {str(item.target_id): item for item in expected_targets}
    ledger_by_id: Dict[str, Dict[str, Any]] = {}
    for item in ledger_targets:
        if not isinstance(item, dict) or not item.get("target_id"):
            errors.append("目标记录 targets 存在缺少 target_id 的条目")
            continue
        target_id = str(item["target_id"])
        if target_id in ledger_by_id:
            errors.append(f"目标记录 target_id 重复: {target_id}")
            continue
        ledger_by_id[target_id] = item
    for target_id in sorted(set(expected_by_id) - set(ledger_by_id)):
        errors.append(f"目标记录 targets 缺少期望目标: {target_id}")
    for target_id in sorted(set(ledger_by_id) - set(expected_by_id)):
        errors.append(f"目标记录 targets 多出目标: {target_id}")
    for target_id in sorted(set(expected_by_id) & set(ledger_by_id)):
        want = expected_by_id[target_id]
        got = ledger_by_id[target_id]
        for field_name in ("rule_id", "code", "param", "axis", "constraint",
                           "atom_rule_id", "source_rule_ids", "operands"):
            want_value = _target_field(want, field_name)
            if want_value != got.get(field_name):
                errors.append(
                    f"目标记录里目标 {target_id} 的 {field_name} 不一致: "
                    f"{got.get(field_name)!r} != 期望 {want_value!r}")
        if want.code != "E7" and list(want.guards) != list(got.get("guards") or []):
            errors.append(
                f"目标记录里目标 {target_id} 的 guards 不一致: "
                f"{got.get('guards')!r} != 期望 {list(want.guards)!r}")
        if want.code == "E7" and list(want.guard_candidates) != list(
                got.get("guard_candidates") or []):
            errors.append(
                f"目标记录里目标 {target_id} 的 guard_candidates 不一致")
        want_slots = {slot.slot_id: slot for slot in want.slots}
        got_slots = {
            str(slot.get("slot_id")): slot
            for slot in (got.get("slots") or []) if isinstance(slot, dict)
        }
        if set(want_slots) != set(got_slots):
            errors.append(
                f"目标记录里目标 {target_id} 的 slots 集合不一致: "
                f"多 {sorted(set(got_slots) - set(want_slots))}, "
                f"缺 {sorted(set(want_slots) - set(got_slots))}")
        for slot_id in sorted(set(want_slots) & set(got_slots)):
            want_slot = want_slots[slot_id]
            got_slot = got_slots[slot_id]
            if (want_slot.synth is None and want.code not in ("E2", "E5", "E6")
                    and want_slot.candidate != got_slot.get("candidate")):
                errors.append(
                    f"目标记录里槽位 {slot_id} 的 candidate 不一致: "
                    f"{got_slot.get('candidate')!r} != {want_slot.candidate!r}")
            if want_slot.boundary != got_slot.get("boundary"):
                errors.append(
                    f"目标记录里槽位 {slot_id} 的 boundary 不一致: "
                    f"{got_slot.get('boundary')!r} != {want_slot.boundary!r}")
            if want_slot.axis != got_slot.get("axis"):
                errors.append(
                    f"目标记录里槽位 {slot_id} 的 axis 不一致: "
                    f"{got_slot.get('axis')!r} != {want_slot.axis!r}")
            if want_slot.synth != got_slot.get("synth"):
                errors.append(f"目标记录里槽位 {slot_id} 的 synth 不一致")
        for key, value in (want.extra or {}).items():
            if key in ("base_index", "axis_index"):
                continue
            if got.get("extra", {}).get(key) != value:
                errors.append(
                    f"目标记录里目标 {target_id} 的 extra.{key} 不一致")


def _expected_target_status(target: Dict[str, Any]) -> Optional[str]:
    slots = [slot for slot in (target.get("slots") or []) if isinstance(slot, dict)]
    active = [slot for slot in slots if slot.get("status") != SLOT_EXCLUDED]
    if not active:
        return TARGET_GAP
    if all(slot.get("status") in COVERED_SLOT_STATUSES for slot in active):
        return (TARGET_METADATA_ONLY if any(slot.get("metadata_only") for slot in active)
                else TARGET_HIT)
    return TARGET_GAP


def validate_data(constraints: Any, plan: Any, cases: Any, *,
                  spec_path: Optional[str] = None,
                  platform: Optional[str] = None,
                  standard: Optional[str] = None) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    rule = _build_constraint_data(constraints)
    if rule is None:
        raise ValueError("constraints 无法解析")
    if not isinstance(plan, dict):
        raise ValueError("目标记录必须是对象")
    if not isinstance(cases, list):
        raise ValueError("用例文件必须是数组")
    target_platform = platform or plan.get("platform") or (rule.product_support or [None])[0]
    effective = DataHandleUtil.select_effective_parameters(rule, target_platform=target_platform)
    if effective is None:
        raise ValueError(f"平台 {target_platform!r} 无有效参数")
    spec = load_spec(spec_path)
    ruleset = build_rules(effective)
    target_standard = standard or plan.get("standard") or "commercial"
    expected = derive_targets(effective, spec, standard=target_standard,
                              platform=target_platform, ruleset=ruleset)
    evaluator = Evaluator(ruleset)

    ledger_targets = plan.get("targets")
    if not isinstance(ledger_targets, list):
        errors.append("目标记录 targets 必须是数组")
        ledger_targets = []
    _compare_targets(expected.targets, ledger_targets, errors)
    _compare_entries("not_applicable", expected.not_applicable,
                     plan.get("not_applicable"), errors)
    _compare_entries("excluded", expected.excluded, plan.get("excluded"), errors)

    cases_by_id: Dict[str, Dict[str, Any]] = {}
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            errors.append(f"用例 #{index} 不是对象")
            continue
        raw_id = case.get("id")
        if raw_id is None or not str(raw_id).strip():
            errors.append(f"用例 #{index} 缺少 id")
            continue
        key = str(raw_id).strip()
        if key in cases_by_id:
            errors.append(f"用例 id 重复: {key}")
            continue
        cases_by_id[key] = case

    problem_targets: Dict[str, List[str]] = {}

    def problem(target_id: str, text: str) -> None:
        problem_targets.setdefault(target_id, []).append(text)
        errors.append(f"{target_id}: {text}")

    referenced_case_ids: Dict[str, str] = {}
    for target in ledger_targets:
        if not isinstance(target, dict):
            continue
        target_id = str(target.get("target_id") or "")
        if not target_id:
            continue
        slots = target.get("slots")
        if not isinstance(slots, list):
            problem(target_id, "slots 不是数组")
            continue
        expected_status = _expected_target_status(target)
        target_status = target.get("status")
        if expected_status is not None and target_status != expected_status:
            # 引擎错误与 GAP 一样属于未覆盖；其它不一致都报错
            if not (expected_status == TARGET_GAP
                    and target_status in (TARGET_GAP, "ENGINE_ERROR")):
                problem(target_id, f"目标状态 {target_status!r} 与槽位状态推得 "
                                   f"{expected_status!r} 不一致")
        for slot in slots:
            if not isinstance(slot, dict):
                problem(target_id, "slot 不是对象")
                continue
            slot_id = str(slot.get("slot_id") or "")
            status = slot.get("status")
            case_id = slot.get("case_id")
            if case_id is not None:
                key = str(case_id)
                if key in referenced_case_ids:
                    problem(target_id, f"用例 id {key} 同时被 {referenced_case_ids[key]} 与 "
                                       f"{slot_id} 引用")
                referenced_case_ids[key] = slot_id
                case = cases_by_id.get(key)
                if case is None:
                    problem(target_id, f"槽位 {slot_id} 引用的用例 {key} 不存在")
                    continue
                if status not in COVERED_SLOT_STATUSES:
                    problem(target_id, f"槽位 {slot_id} 状态 {status!r} 但带了用例 {key}")
                block = case.get("invalid") if isinstance(case.get("invalid"), dict) else {}
                if block.get("target_id") != target_id:
                    problem(target_id, f"用例 {key} 的 invalid.target_id="
                                       f"{block.get('target_id')!r} 与目标记录不一致")
                if block.get("rule_id") != target.get("rule_id"):
                    problem(target_id, f"用例 {key} 的 invalid.rule_id 与目标记录不一致")
                if block.get("candidate") != slot.get("candidate"):
                    problem(target_id, f"用例 {key} 的 candidate 与槽位不一致")
                if block.get("base_case_id") != target.get("base_case_id"):
                    problem(target_id, f"用例 {key} 的 base_case_id 与目标记录不一致")
                if bool(block.get("metadata_only")) != bool(slot.get("metadata_only")):
                    problem(target_id, f"用例 {key} 的 metadata_only 与槽位不一致")
                review = review_candidate(
                    SimpleNamespace(
                        target_id=target_id,
                        rule_id=target.get("rule_id"),
                        code=target.get("code"),
                        param=target.get("param"),
                        axis=target.get("axis"),
                        source_rule_ids=list(target.get("source_rule_ids") or []),
                        guards=list(target.get("guards") or []),
                    ),
                    case, evaluator, ruleset, spec)
                if review.structure_error:
                    problem(target_id, f"用例 {key} 结构失败: {review.structure_error}")
                if review.constructible:
                    problem(target_id, f"用例 {key} 不可构造: {review.constructible[:3]}")
                if review.target_violated is not True:
                    problem(target_id, f"用例 {key} 目标未被违反")
                if review.guard_unevaluable:
                    problem(target_id, f"用例 {key} 守卫无法求值: "
                                       f"{review.guard_unevaluable[:3]}")
                elif review.guard_held is not True:
                    problem(target_id, f"用例 {key} 守卫不成立")
                if review.collateral:
                    problem(target_id, f"用例 {key} 有连带违反: {review.collateral[:5]}")
                if bool(review.metadata_only) != bool(slot.get("metadata_only")):
                    problem(target_id, f"用例 {key} 字节/元数据判定与槽位不一致")
            else:
                if status in COVERED_SLOT_STATUSES:
                    problem(target_id, f"槽位 {slot_id} 状态 {status!r} 但没有用例")

    for key in sorted(set(cases_by_id) - set(referenced_case_ids)):
        errors.append(f"用例 {key} 未被目标记录任何槽位引用")

    ledger_counts = plan.get("counts") or {}
    expected_not_applicable = len(expected.not_applicable)
    expected_excluded = len(expected.excluded)
    if ledger_counts.get("not_applicable") != expected_not_applicable:
        errors.append("目标记录 counts.not_applicable 与重算不一致")
    if ledger_counts.get("excluded") != expected_excluded:
        errors.append("目标记录 counts.excluded 与重算不一致")

    rules, summary = build_rule_results(
        spec, expected=expected, ledger_items=ledger_targets,
        problem_targets=problem_targets)
    target_status_counts: Dict[str, int] = {}
    for target in ledger_targets:
        if isinstance(target, dict):
            state = str(target.get("status"))
            target_status_counts[state] = target_status_counts.get(state, 0) + 1
    coverage = {
        "targets": len(ledger_targets),
        "cases": len(cases),
        "not_applicable": expected_not_applicable,
        "excluded": expected_excluded,
        "target_status": target_status_counts,
    }
    report: Dict[str, Any] = {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "standard": target_standard,
        "platform": target_platform,
        "operator_name": getattr(effective, "operator_name", ""),
        "spec_version": spec.version,
        "spec_sha256": spec.sha256,
        "expected_targets": len(expected.targets),
        "ledger_targets": len(ledger_targets),
        "cases": len(cases),
        "counts": ledger_counts,
        "coverage": coverage,
        "rules": rules,
        "summary": summary,
    }
    return report


def validate(constraints_path: Path, plan_path: Path, cases_path: Path, *,
             spec_path: Optional[str] = None,
             platform: Optional[str] = None,
             standard: Optional[str] = None) -> Dict[str, Any]:
    return validate_data(
        _load_json(constraints_path), _load_json(plan_path), _load_json(cases_path),
        spec_path=spec_path, platform=platform, standard=standard)


def main() -> int:
    parser = argparse.ArgumentParser(description="校验异常值用例与目标记录")
    parser.add_argument("--constraints", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--spec", default=None)
    parser.add_argument("--platform", default=None)
    parser.add_argument("--standard", default=None)
    parser.add_argument("--output", default=None,
                        help="JSON 报告输出路径；缺省写 cases 同目录 atk_invalid_report.json")
    parser.add_argument("--md-output", default=None)
    args = parser.parse_args()

    constraints_path = Path(args.constraints)
    plan_path = Path(args.plan)
    cases_path = Path(args.cases)
    report = validate(constraints_path, plan_path, cases_path,
                      spec_path=args.spec, platform=args.platform,
                      standard=args.standard)
    output_path = (Path(args.output) if args.output
                   else cases_path.parent / "atk_invalid_report.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = (Path(args.md_output) if args.md_output
               else output_path.with_suffix(".md"))
    md_path.write_text(
        render_markdown(report, plan_path=plan_path, cases_path=cases_path,
                        constraints_path=constraints_path),
        encoding="utf-8")
    print(f"ATK invalid report -> {output_path}")
    print(f"  markdown -> {md_path}")
    for rule in report.get("rules", []) or []:
        details = rule.get("details") or {}
        print(f"  [{rule.get('status', ''):<14}] {rule.get('rule_id', '')}  "
              f"targets={details.get('targets', 0)}")
        for line in (rule.get("gap_detail") or [])[:3]:
            print(f"      - {line}")
    summary = report.get("summary") or {}
    print("summary: " + ", ".join(f"{key}={value}" for key, value in summary.items()))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
