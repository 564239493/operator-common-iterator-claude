#!/usr/bin/env python3
"""把 INVALID 执行结果回写进目标记录（invalid_plan.json）。

目标记录保留生成侧状态，另记执行通过 / 失败 / 未执行与原报错；失败原因标为待归因。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.atk_coverage.invalid.execution import apply_execution  # noqa: E402


def _load_json(path: Path, what: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{what} 无法读取: {path} ({exc})")


def main() -> int:
    parser = argparse.ArgumentParser(description="INVALID 执行结果回写目标记录")
    parser.add_argument("--plan", required=True, help="invalid_plan.json")
    parser.add_argument("--cases", required=True, help="cases_invalid.json")
    parser.add_argument("--execution", required=True, help="execution_result_invalid.json")
    parser.add_argument("--output", default=None,
                        help="回写后的目标记录路径；缺省原地覆盖 --plan")
    args = parser.parse_args()

    plan = _load_json(Path(args.plan), "目标记录")
    cases = _load_json(Path(args.cases), "用例")
    execution = _load_json(Path(args.execution), "执行结果")
    if not isinstance(plan, dict) or not isinstance(plan.get("targets"), list):
        raise SystemExit("目标记录必须是含 targets 数组的对象")
    if not isinstance(cases, list):
        raise SystemExit("用例必须是数组")
    if not isinstance(execution, dict):
        raise SystemExit("执行结果必须是对象")

    updated, problems = apply_execution(
        plan, cases, execution, source=str(Path(args.execution)))
    output = Path(args.output) if args.output else Path(args.plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "execution_summary": updated.get("execution_summary"),
        "problems": problems,
    }, ensure_ascii=False, indent=2))
    return 2 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
