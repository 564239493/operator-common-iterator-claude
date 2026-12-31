# -*- coding: UTF-8 -*-
"""ATK 用例覆盖规则校验器（独立进程）。

依据：agent/generators/configs/atk_coverage_v2.json 与 agent/generators/atk_coverage/measure.py。
退出码：0 = 无 GAP（或 --strict 未开启）；1 = --strict 且有 GAP；2 = 输入/规范错误；3 = 内部错误。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

try:
    from agent.generators.atk_coverage.measure import MeasureInputError, measure_report
except Exception:  # pragma: no cover - 允许以脚本目录方式运行
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agent.generators.atk_coverage.measure import MeasureInputError, measure_report


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def _atomic_write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def main(argv=None) -> int:
    _setup_stdout()
    parser = argparse.ArgumentParser(description="ATK 用例覆盖规则校验器")
    parser.add_argument("--cases", required=True, help="cases.json 路径")
    parser.add_argument("--constraints", default=None, help="constraints.json 路径")
    parser.add_argument("--spec", default=None, help="规范文件路径（缺省 agent/generators/configs/atk_coverage_v2.json）")
    parser.add_argument("--output", default=None, help="报告输出路径；缺省 cases 同目录 atk_coverage_report.json")
    parser.add_argument("--strict", action="store_true", help="有 GAP 时退出码 1")
    parser.add_argument("--n", type=int, default=None, help="请求的 N；缺省读 generation_summary.json")
    parser.add_argument("--execution", default=None, help="execution_result.json（GATE 模式）")
    args = parser.parse_args(argv)

    cases_path = Path(args.cases)
    try:
        report = measure_report(cases_path, constraints_path=args.constraints,
                                spec_path=args.spec, n=args.n,
                                execution_path=args.execution)
    except MeasureInputError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 - 内部错误与输入错误区分
        traceback.print_exc()
        return 3

    report["cases_path"] = str(cases_path)
    report["constraints_path"] = args.constraints
    output_path = Path(args.output) if args.output else cases_path.parent / "atk_coverage_report.json"
    try:
        _atomic_write(output_path, report)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 3

    # 门禁报告带执行结果，生成期那份（不带执行结果）已被取代
    if args.execution and output_path.name == "atk_coverage_gate_report.json":
        for superseded in (output_path.parent / "generation" / "atk_coverage_report.json",
                           output_path.parent / "atk_coverage_report.json"):
            if not superseded.is_file():
                continue
            try:
                superseded.unlink()
                print(f"已删除被取代的生成期报告 -> {superseded}")
            except OSError as exc:
                print(f"生成期报告删除失败（不影响门禁结果）: {exc}")

    # 控制台摘要
    print(f"ATK coverage report -> {output_path}")
    summary = report.get("summary", {})
    for rule in report["rules"]:
        print(f"  [{rule['status']:<16}] {rule['rule_id']}")
        for line in rule.get("gap_detail") or []:
            print(f"      - {line}")
        for line in rule.get("exempt_detail") or []:
            print(f"      - (可豁免) {line}")
    print("summary: " + ", ".join(f"{k}={v}" for k, v in summary.items()))

    if args.strict and summary.get("gap", 0) > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
