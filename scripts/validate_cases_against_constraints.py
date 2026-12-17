#!/usr/bin/env python3
"""Evaluate concrete generated cases against ``constraints_in_parameters``.

生成后、执行前（以及 GATE）把每条用例逐条回代 constraints 表达式，输出违规用例
与无法求值的表达式。它补上“约束看起来合法但用例未满足约束”的缺口——mock 执行
全 PASS 不能证明用例符合约束。

表达式求值复用 ``agent.hs.constraint_evaluator``（受控 AST 白名单，无内置
``eval`` 暴露）；参数缺失按 absent 处理，兼容 ``p is None`` / ``p is not None``。
无法求值的表达式（超出白名单/写法不支持）单列在 ``unevaluable`` 中，不混入
违规。

用法::

    python scripts/validate_cases_against_constraints.py \
        --constraints runs/<run>/iter_001/constraints.json \
        --cases runs/<run>/iter_001/cases.json \
        --output runs/<run>/iter_001/case_constraint_check.json

退出码：0 无违规；1 存在违规用例；2 输入/格式错误。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.hs.constraint_evaluator import (  # noqa: E402
    ConstraintValue,
    case_environment,
    evaluate_expression,
)

SCHEMA_VERSION = "1.0"


def _force_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def _platform_relations(constraints: dict[str, Any], platform: str | None):
    raw = constraints.get("constraints_in_parameters") or {}
    if isinstance(raw, list):
        return list(raw)
    if not isinstance(raw, dict):
        return []
    if platform and isinstance(raw.get(platform), list):
        return list(raw[platform])
    first = next((items for items in raw.values() if isinstance(items, list)), [])
    return list(first)


def _select_platform(constraints: dict[str, Any], requested: str | None) -> str | None:
    if requested:
        return requested
    support = constraints.get("product_support")
    if isinstance(support, list) and support:
        return str(support[0])
    return None


def check_cases(constraints: dict[str, Any], cases: list[dict[str, Any]],
                platform: str | None) -> dict[str, Any]:
    relations = _platform_relations(constraints, platform)
    absent_sentinel = ConstraintValue(is_present=False)
    declared = []
    for section in ("inputs", "outputs"):
        block = constraints.get(section)
        if isinstance(block, dict):
            declared.extend(str(name) for name in block)

    violations: list[dict[str, Any]] = []
    unevaluable: dict[str, dict[str, Any]] = {}
    checked = 0

    for case in cases:
        if not isinstance(case, dict):
            continue
        checked += 1
        case_id = case.get("id", case.get("testcase_name"))
        environment = case_environment(case)
        for name in declared:
            environment.setdefault(name, absent_sentinel)
        for index, relation in enumerate(relations):
            if not isinstance(relation, dict):
                continue
            expression = str(relation.get("expr", "")).strip()
            if not expression or expression.startswith("# TODO:"):
                continue
            try:
                satisfied = evaluate_expression(expression, environment)
            except Exception as exc:  # noqa: BLE001 - report, never fail open
                key = expression
                if key not in unevaluable:
                    unevaluable[key] = {
                        "constraint_id": relation.get("id", ""),
                        "index": index,
                        "expr": expression,
                        "error": f"{type(exc).__name__}: {exc}",
                        "sample_case_id": case_id,
                    }
                continue
            if not satisfied:
                violations.append({
                    "case_id": case_id,
                    "constraint_id": relation.get("id", ""),
                    "index": index,
                    "relation_params": relation.get("relation_params", []),
                    "expr": expression,
                })

    return {
        "schema_version": SCHEMA_VERSION,
        "platform": platform,
        "total_cases": checked,
        "constraint_count": len(relations),
        "violation_case_count": len({str(v["case_id"]) for v in violations}),
        "violation_count": len(violations),
        "violations": violations,
        "unevaluable": list(unevaluable.values()),
        "ok": not violations,
    }


def main() -> int:
    _force_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constraints", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--platform", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    try:
        constraints = json.loads(args.constraints.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"读取 constraints 失败: {exc}", file=sys.stderr)
        return 2
    try:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"读取 cases 失败: {exc}", file=sys.stderr)
        return 2
    if not isinstance(cases, list):
        print("cases 文件必须是 JSON 数组", file=sys.stderr)
        return 2

    platform = _select_platform(constraints, args.platform)
    report = check_cases(constraints, cases, platform)
    if args.output is not None:
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            "cases={} constraints={} violation_cases={} violations={} unevaluable={}".format(
                report["total_cases"],
                report["constraint_count"],
                report["violation_case_count"],
                report["violation_count"],
                len(report["unevaluable"]),
            )
        )
        for item in report["violations"][:20]:
            print(
                f"  [violation] case={item['case_id']} {item['constraint_id']}: "
                f"{item['expr']}"
            )
        for item in report["unevaluable"][:20]:
            print(
                f"  [unevaluable] {item['constraint_id']}: {item['expr']} "
                f"({item['error']})"
            )

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
