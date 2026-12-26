# -*- coding: UTF-8 -*-
"""冒烟：build_rule_model → SlotPlan → 逐槽位 CaseConfig → correct_case，以及编排入口。"""
from __future__ import annotations

import json

from agent.generators.atk_coverage.common import load_spec
from helpers import constraints, effective_rule

CONSTRAINTS = constraints("aclnnAbs-20261031-102357-991022")


def test_direct_generation_rows():
    from agent.generators.atk_coverage.generate import run_direct_generation

    effective = effective_rule(CONSTRAINTS)
    cases, plan, model, report = run_direct_generation(
        effective, spec=load_spec(), n=8, seed=42)
    assert len(cases) == 8, f"cases={len(cases)}"
    assert [getattr(case, "id", None) for case in cases] == list(range(8))
    # 槽位计划：N=8、全部产出、无 slot error
    assert plan.n == 8
    assert report["n_generated"] == 8
    assert report["route_b"]["slot_errors"] == 0, report["route_b"]
    assert report["timing"]["route"] == "B_direct"
    assert report["engine"] == "atk_quota"
    # 每条 CaseConfig 都有两个输入参数（self/out，输出占位也在 inputs 中）
    assert all(len(case.inputs) == 2 for case in cases)
    # model 是规则自建域
    assert set(model["parameters"]) == {"self", "out"}
    assert model["parameters"]["self"]["dtype"]
    # 报告结构
    rep = plan.report_dict()
    assert "targets" in rep and "unreachable" in rep and "notes" in rep
    assert rep["n"] == 8


def test_case_generate_subclass_can_be_instantiated():
    # 只验证子类可实例化（不进入真实生成）；需要 slot_plan
    from agent.generators.atk_coverage.generate import (
        run_direct_generation,
        CoverageCaseGenerate,
        CoverageOperatorCaseGenerator,
    )

    effective = effective_rule(CONSTRAINTS)
    _cases, plan, _model, _report = run_direct_generation(
        effective, spec=load_spec(), n=2, seed=7)
    runner = CoverageOperatorCaseGenerator(plan)
    assert callable(runner.CASE_GENERATE_CLS)
    instance = runner.CASE_GENERATE_CLS(
        operator_name=effective.operator_name, params_role={})
    assert isinstance(instance, CoverageCaseGenerate)


def test_coverage_single_operator_handle_returns_cases_and_name(tmp_path):
    """编排入口：约束字典 → (用例列表, 算子名)；模型和生成报告落在 output_dir。"""
    from agent.generators.atk_coverage.generate import coverage_single_operator_handle
    from agent.generators.operator_handle_main import _build_constraint_data

    doc = json.loads(CONSTRAINTS.read_text(encoding="utf-8"))
    platform = _build_constraint_data(doc).product_support[0]
    cases, name = coverage_single_operator_handle(
        doc, platform=platform, case_num=3, seed=42, output_dir=str(tmp_path))
    assert name == "aclnnAbs"
    assert [case.id for case in cases] == [0, 1, 2]
    assert (tmp_path / "atk_coverage_model.json").is_file()
    report = json.loads((tmp_path / "atk_coverage_generation.json").read_text(encoding="utf-8"))
    assert report["n_requested"] == 3 and report["n_generated"] == 3
    assert report["route_b"]["slot_errors"] == 0


def test_coverage_single_operator_handle_without_valid_constraints():
    """约束建不出规则对象：返回空用例和空算子名，不抛异常。"""
    from agent.generators.atk_coverage.generate import coverage_single_operator_handle

    assert coverage_single_operator_handle({}) == ([], "")
