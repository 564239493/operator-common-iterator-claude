#!/usr/bin/env python3
"""生成特殊值（SPECIAL_VALUE）用例：cases_special.json + special_value_plan.json。

用法：
    python scripts/generate_special_cases.py \
        --constraints <constraints.json> --output-dir <iter_dir> \
        [--platform <platform>] [--standard commercial|ecosystem]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.common_utils.logger_util import (  # noqa: E402
    get_logger,
    init_logger,
)
from scripts.atk_coverage_paths import coverage_path  # noqa: E402

try:  # 生成器内部通过 get_logger() 取全局实例，未初始化会直接抛 RuntimeError
    get_logger()
except RuntimeError:
    init_logger(log_name="atk_special_value", log_dir=str(ROOT / "logs" / "generator"))

from agent.generators.atk_coverage.common import build_subject_index  # noqa: E402
from agent.generators.atk_coverage.special_value import derive_targets, load_spec  # noqa: E402
from agent.generators.atk_coverage.special_value.generate import generate_special_cases  # noqa: E402
from agent.generators.common_utils.data_handle_utils import DataHandleUtil  # noqa: E402
from agent.generators.operator_handle_main import _build_constraint_data  # noqa: E402


def generate(constraints_path, *, platform: Optional[str] = None,
             standard: Optional[str] = None,
             spec_path: Optional[str] = None,
             on_target=None) -> Tuple[Any, str]:
    """推导目标并生成特殊值用例。返回 ``(GenerationResult, 实际平台)``。

    ``on_target(done, total)`` 原样传给生成器，用来在生成期间报告逐目标进度。
    """
    payload = json.loads(Path(constraints_path).read_text(encoding="utf-8"))
    rule = _build_constraint_data(payload)
    if rule is None:
        raise ValueError("constraints 无法解析")
    target_platform = platform or (rule.product_support or [None])[0]
    effective = DataHandleUtil.select_effective_parameters(rule, target_platform=target_platform)
    if effective is None:
        raise ValueError(f"平台 {target_platform!r} 无有效参数")

    spec = load_spec(spec_path)
    subjects = build_subject_index(effective)
    targets = derive_targets(spec, subjects, standard=standard, effective_rule=effective)
    return (generate_special_cases(effective, targets, spec=spec, platform=target_platform,
                                   on_target=on_target),
            target_platform)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成特殊值（SPECIAL_VALUE）用例")
    parser.add_argument("--constraints", required=True, help="constraints.json 路径")
    parser.add_argument("--output-dir", required=True, help="迭代目录（用例写 <iter>/cases_special.json，目标记录写 <iter>/atk_coverage/special_value_plan.json）")
    parser.add_argument("--platform", default=None, help="执行平台；缺省取 product_support 第一项")
    parser.add_argument("--standard", choices=("commercial", "ecosystem"), default=None)
    parser.add_argument("--spec", default=None, help="特殊值规则配置；缺省用内置 atk_special_value_v2.json")
    args = parser.parse_args()

    try:
        result, platform = generate(args.constraints, platform=args.platform,
                                    standard=args.standard, spec_path=args.spec)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"生成特殊值用例失败: {exc}", file=sys.stderr)
        return 2
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = coverage_path(out, "special_value_plan.json")
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    (out / "cases_special.json").write_text(
        json.dumps(result.cases(), ensure_ascii=False, indent=2), encoding="utf-8")
    plan_path.write_text(
        json.dumps(result.plan_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "platform": platform,
        "standard": result.standard,
        "counts": result.counts(),
        "cases": len(result.cases()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
