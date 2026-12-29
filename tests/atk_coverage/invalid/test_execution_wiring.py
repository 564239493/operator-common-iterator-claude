# -*- coding: UTF-8 -*-
"""INVALID 执行回写、runner/execute 接线与入口门控。"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from iv_helpers import (
    simple_bases,
    simple_effective,
)


def _simple_result():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    return generate_invalid_cases(
        simple_effective(), spec=spec, platform="P",
        base_cases=simple_bases(10), base_cases_source="manual", seed=42)


def test_invalid_execution_writeback_keeps_generation_status():
    from agent.generators.atk_coverage.invalid.execution import apply_execution

    result = _simple_result()
    plan = result.plan_dict()
    cases = result.cases
    before_status = {
        target["target_id"]: target["status"] for target in plan["targets"]}
    execution = {
        "status": "done",
        "records": [
            {"id": 0, "run_result": "SUCCESS", "case_json": {"id": 0}},
            {"id": 1, "run_result": "FAILED", "failure_reason": "ATK error boom",
             "case_json": {"id": 1}},
            {"id": 999, "run_result": "SUCCESS"},
        ],
    }
    updated, problems = apply_execution(plan, cases, execution, source="exec.json")
    assert any("999" in problem for problem in problems)
    for target in updated["targets"]:
        assert target["status"] == before_status[target["target_id"]]
        assert target["reason"] == next(
            item["reason"] for item in plan["targets"]
            if item["target_id"] == target["target_id"])
    slots = [slot for target in updated["targets"] for slot in target["slots"]
             if "execution" in slot]
    assert len(slots) == len(cases)
    by_case = {slot["case_id"]: slot["execution"] for slot in slots}
    assert by_case[0]["output_status"] == "PASSED" and by_case[0]["passed"] is True
    assert by_case[1]["output_status"] == "FAILED"
    assert by_case[1]["failure_reason"] == "ATK error boom"
    assert by_case[1]["attribution"] == "PENDING"
    summary = updated["execution_summary"]
    assert summary["executed"] == 2 and summary["passed"] == 1
    assert summary["failed"] == 1 and summary["attribution_pending"] == 1
    assert summary["orphan_records"] == 1
    assert summary["not_executed"] == len(cases) - 2
    # 原始台账未被修改
    assert "execution_summary" not in plan


def test_runner_knows_invalid_block_for_metadata_and_rule_filters():
    pytest.importorskip("jinja2")
    from executer import runner

    assert "cases_invalid" in runner.RESERVED_CASES_STEMS
    assert "exclude_invalid_rules" in {
        field.name for field in dataclasses.fields(runner.RunRequest)}
    cases = [
        {"id": 0, "invalid": {"rule_id": "unsupported_dtype", "metadata_only": True}},
        {"id": 1, "invalid": {"rule_id": "unsupported_format", "metadata_only": False}},
        {"id": 2, "special_value": {"rule_id": "boundary_top.v2",
                                    "metadata_only": True}},
        {"id": 3},
    ]
    assert runner._is_metadata_only_case(cases[0]) is True
    assert runner._is_metadata_only_case(cases[1]) is False
    assert runner._is_metadata_only_case(cases[2]) is True
    assert runner._is_metadata_only_case(cases[3]) is False


def test_runner_invalid_rule_filter_splits_matching_cases():
    pytest.importorskip("jinja2")
    from executer import runner

    cases = [
        {"id": 0, "invalid": {"rule_id": "unsupported_dtype"}},
        {"id": 1, "invalid": {"rule_id": "unsupported_format"}},
        {"id": 2, "special_value": {"rule_id": "unsupported_dtype"}},
    ]
    kept, dropped = runner._split_invalid_rule_cases(
        cases, {"unsupported_dtype"})
    assert [case["id"] for case in dropped] == [0]
    assert [case["id"] for case in kept] == [1, 2]
    kept, dropped = runner._split_invalid_rule_cases(
        cases, {"unsupported_format", "unsupported_dtype"})
    assert [case["id"] for case in dropped] == [0, 1]
    assert [case["id"] for case in kept] == [2]
    kept, dropped = runner._split_invalid_rule_cases([{"id": 0}], {"unsupported_dtype"})
    assert kept == [{"id": 0}] and dropped == []


def test_execute_parser_and_reserved_stems():
    from scripts import execute_cases

    assert "cases_invalid" in execute_cases._RESERVED_CASES_STEMS
    assert execute_cases._parse_exclude_invalid_rules(None) == ()
    assert execute_cases._parse_exclude_invalid_rules(
        "unsupported_dtype,unsupported_format,unsupported_dtype") == (
            "unsupported_dtype", "unsupported_format")
    with pytest.raises(ValueError):
        execute_cases._parse_exclude_invalid_rules("not_a_rule")


def test_invalid_scripts_are_importable():
    import scripts.apply_invalid_execution as apply_script
    import scripts.generate_invalid_cases as generate_script
    import scripts.validate_atk_invalid as validate_script

    assert callable(generate_script.generate)
    assert callable(apply_script.main)
    assert callable(validate_script.validate)


def test_atk_case_types_resolution_includes_invalid():
    from scripts import generate_cases

    types, source = generate_cases._resolve_atk_case_types(
        "invalid", "commercial", coverage_active=True, framework="atk")
    assert types == ("invalid",) and source == "explicit"
    types, source = generate_cases._resolve_atk_case_types(
        None, "commercial", coverage_active=True, framework="atk")
    assert set(types) == {"normal", "special", "invalid"} and source == "default"
    types, _ = generate_cases._resolve_atk_case_types(
        None, "ecosystem", coverage_active=True, framework="atk")
    assert "invalid" not in types
    with pytest.raises(SystemExit):
        generate_cases._resolve_atk_case_types(
            "normal,unknown", "commercial", coverage_active=True, framework="atk")


def test_run_invalid_generation_wiring_passes_base_cases(monkeypatch):
    from types import SimpleNamespace

    from scripts import generate_cases, generate_invalid_cases, validate_atk_invalid

    captured = {}

    class FakeResult:
        standard = "commercial"
        spec_version = "1.0"
        spec_sha256 = "x" * 64
        cases = [{"id": 0, "invalid": {"target_id": "E1:x"}}]

        def counts(self):
            return {"targets": 1, "cases": 1}

        def plan_dict(self):
            return {"targets": []}

    def fake_generate(constraints_path, *, platform=None, standard=None,
                      spec_path=None, base_cases=None, seed=42):
        captured["base_cases"] = base_cases
        captured["seed"] = seed
        return FakeResult(), "P"

    def fake_validate(constraints_path, plan_path, cases_path, *,
                      platform=None, standard=None, spec_path=None):
        captured["validate"] = (plan_path, cases_path)
        return {
            "ok": True, "errors": [], "summary": {"gap": 1, "pass": 8},
            "rules": [{"rule_id": "unsupported_dtype", "status": "GAP",
                       "gap_detail": ["E1:x: GAP"]}],
        }

    monkeypatch.setattr(generate_invalid_cases, "generate", fake_generate)
    monkeypatch.setattr(validate_atk_invalid, "validate", fake_validate)
    monkeypatch.setattr(generate_cases, "_atomic_write_json",
                        lambda path, data: captured.setdefault("writes", []).append(path))
    monkeypatch.setattr("pathlib.Path.write_text",
                        lambda self, data, encoding=None: len(data))

    summary = generate_cases._run_invalid_generation(
        Path("constraints.json"), Path("out"), "P", "commercial",
        base_cases=Path("cases.json"), seed=7)
    assert captured["base_cases"] == "cases.json"
    assert captured["seed"] == 7
    assert summary["status"] == "ok" and summary["cases"] == 1
    assert summary["cases_file"].endswith("cases_invalid.json")
    assert summary["plan_file"].endswith("invalid_plan.json")
    assert summary["report_file"].endswith("atk_invalid_report.json")
    assert summary["report_md"].endswith("atk_invalid_report.md")
    assert summary["gap_rules"] == ["unsupported_dtype"]
