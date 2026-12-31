#!/usr/bin/env python3
"""生成异常值（INVALID）用例：cases_invalid.json + invalid_plan.json。"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.common_utils.logger_util import (  # noqa: E402
    get_logger,
    init_logger,
)
from scripts.atk_coverage_paths import coverage_path  # noqa: E402

def _init_logging() -> None:
    try:
        get_logger()
        return
    except RuntimeError:
        pass
    for log_dir in (ROOT / "logs" / "generator",
                    Path(tempfile.gettempdir()) / "atk_invalid_logs"):
        try:
            init_logger(log_name="atk_invalid", log_dir=str(log_dir))
            return
        except Exception:
            continue


_init_logging()

from agent.generators.atk_coverage.invalid import (  # noqa: E402
    derive_targets,
    generate_invalid_cases,
    load_spec,
)
from agent.generators.atk_coverage.invalid.rules import build_rules  # noqa: E402
from agent.generators.common_utils.data_handle_utils import DataHandleUtil  # noqa: E402
from agent.generators.operator_handle_main import _build_constraint_data  # noqa: E402


def generate(constraints_path, *, platform: Optional[str] = None,
             standard: Optional[str] = None,
             spec_path: Optional[str] = None,
             base_cases: Optional[str] = None,
             seed: int = 42,
             on_target=None) -> Tuple[Any, str]:
    """``on_target(done, total)`` 原样传给生成器，用来在生成期间报告逐目标进度。"""
    payload = json.loads(Path(constraints_path).read_text(encoding="utf-8"))
    rule = _build_constraint_data(payload)
    if rule is None:
        raise ValueError("constraints 无法解析")
    target_platform = platform or (rule.product_support or [None])[0]
    effective = DataHandleUtil.select_effective_parameters(
        rule, target_platform=target_platform)
    if effective is None:
        raise ValueError(f"平台 {target_platform!r} 无有效参数")
    spec = load_spec(spec_path)
    ruleset = build_rules(effective)
    target_set = derive_targets(
        effective, spec, standard=standard or "commercial",
        platform=target_platform, ruleset=ruleset)
    result = generate_invalid_cases(
        effective, spec=spec, standard=standard or "commercial",
        platform=target_platform, ruleset=ruleset, targets=target_set,
        base_cases=base_cases, base_cases_source=("provided" if base_cases else ""),
        seed=seed, on_target=on_target)
    return result, target_platform


def main() -> int:
    parser = argparse.ArgumentParser(description="生成异常值（INVALID）用例")
    parser.add_argument("--constraints", required=True)
    parser.add_argument("--output-dir", required=True,
                        help="迭代目录（用例写 <iter>/cases_invalid.json，目标记录与报告写 <iter>/atk_coverage/）")
    parser.add_argument("--platform", default=None)
    parser.add_argument("--standard", choices=("commercial", "ecosystem"), default=None)
    parser.add_argument("--spec", default=None)
    parser.add_argument("--base-cases", default=None,
                        help="可选：已有正常用例 cases.json；缺省现生成基准")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result, platform = generate(
        args.constraints, platform=args.platform, standard=args.standard,
        spec_path=args.spec, base_cases=args.base_cases, seed=args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / "constraints.json"
    if not snapshot.exists() and Path(args.constraints).is_file():
        shutil.copyfile(args.constraints, snapshot)
    cases_path = out / "cases_invalid.json"
    plan_path = coverage_path(out, "invalid_plan.json")
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    cases_path.write_text(
        json.dumps(result.cases, ensure_ascii=False, indent=2), encoding="utf-8")
    plan_path.write_text(
        json.dumps(result.plan_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    from scripts.validate_atk_invalid import validate
    from agent.generators.atk_coverage.invalid.report import render_markdown

    report = validate(Path(args.constraints), plan_path, cases_path,
                      platform=platform, standard=result.standard,
                      spec_path=args.spec)
    report_path = coverage_path(out, "atk_invalid_report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    coverage_path(out, "atk_invalid_report.md").write_text(
        render_markdown(report, plan_path=plan_path, cases_path=cases_path,
                        constraints_path=Path(args.constraints)),
        encoding="utf-8")
    print(json.dumps({
        "platform": platform,
        "standard": result.standard,
        "counts": result.counts(),
        "cases": len(result.cases),
        "report_ok": report.get("ok"),
    }, ensure_ascii=False))
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
