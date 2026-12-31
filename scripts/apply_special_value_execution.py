#!/usr/bin/env python3
"""把特殊值执行结果回写进目标记录（special_value_plan.json）。

通过 = ATK 运行结果 SUCCESS，精度只记录；运行失败的目标从 HIT / METADATA_ONLY 降级为
NOT_EXECUTABLE（带失败原因证据）。缺省原地回写 --plan，--output 给定时写新文件。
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

from agent.generators.atk_coverage.special_value import load_spec  # noqa: E402
from agent.generators.atk_coverage.special_value.execution import apply_execution  # noqa: E402


def _load_json(path: Path, what: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{what} 无法读取: {path} ({exc})")


def main() -> int:
    parser = argparse.ArgumentParser(description="特殊值执行结果回写目标记录")
    parser.add_argument("--plan", required=True, help="special_value_plan.json")
    parser.add_argument("--cases", required=True, help="cases_special.json")
    parser.add_argument("--execution", required=True, help="execution_result_special.json")
    parser.add_argument("--output", default=None, help="回写后的目标记录路径；缺省原地覆盖 --plan")
    parser.add_argument("--spec", default=None, help="特殊值规则配置；缺省用内置配置（决定 Inf/NaN 模式）")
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

    spec = load_spec(args.spec)
    updated, problems = apply_execution(
        plan, cases, execution,
        inf_nan_modes=spec.inf_nan_modes,
        source=str(Path(args.execution)),
    )

    output = Path(args.output) if args.output else Path(args.plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")

    payload: Dict[str, Any] = {
        "output": str(output),
        "execution_summary": updated.get("execution_summary"),
        "problems": problems,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 2 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
