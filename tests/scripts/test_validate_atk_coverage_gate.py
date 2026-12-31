# -*- coding: UTF-8 -*-
"""门禁报告写出后删除被取代的生成期报告。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.validate_atk_coverage as validator  # noqa: E402


def _cases(count=4):
    return [{"id": i, "inputs": [
        {"name": "self", "type": "tensor", "dtype": "fp32", "shape": [2, 3]},
        {"name": "out", "type": "tensor", "dtype": "fp32", "shape": [2, 3]},
    ]} for i in range(count)]


def _execution(count=4):
    return {
        "status": "success", "passed": count, "failed": 0, "total": count,
        "records": [{"id": i, "run_result": "pass"} for i in range(count)],
    }


def test_gate_report_removes_superseded_generation_report(tmp_path):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(_cases()), encoding="utf-8")
    execution_path = tmp_path / "execution_result.json"
    execution_path.write_text(json.dumps(_execution()), encoding="utf-8")
    generation = tmp_path / "atk_coverage_report.json"
    generation.write_text("{}", encoding="utf-8")
    gate = tmp_path / "atk_coverage_gate_report.json"

    code = validator.main([
        "--cases", str(cases_path), "--execution", str(execution_path),
        "--output", str(gate), "--n", "4",
    ])
    assert code in (0, 1)
    assert gate.is_file()
    assert not generation.exists()
    report = json.loads(gate.read_text(encoding="utf-8"))
    assert report["effective_n"] == 4


def test_generation_report_is_kept_without_execution(tmp_path):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(_cases()), encoding="utf-8")
    generation = tmp_path / "atk_coverage_report.json"
    generation.write_text("{}", encoding="utf-8")
    gate = tmp_path / "atk_coverage_gate_report.json"

    code = validator.main([
        "--cases", str(cases_path), "--output", str(gate), "--n", "4",
    ])
    assert code in (0, 1)
    assert gate.is_file()
    assert generation.exists()  # 不带执行结果：同名的生成期报告不算被取代


def test_gate_report_removes_generation_report_from_generation_subdir(tmp_path):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(_cases()), encoding="utf-8")
    execution_path = tmp_path / "execution_result.json"
    execution_path.write_text(json.dumps(_execution()), encoding="utf-8")
    generation = tmp_path / "atk_coverage" / "generation" / "atk_coverage_report.json"
    generation.parent.mkdir(parents=True)
    generation.write_text("{}", encoding="utf-8")
    gate = tmp_path / "atk_coverage" / "atk_coverage_gate_report.json"

    code = validator.main([
        "--cases", str(cases_path), "--execution", str(execution_path),
        "--output", str(gate), "--n", "4",
    ])
    assert code in (0, 1)
    assert gate.is_file()
    assert not generation.exists()
