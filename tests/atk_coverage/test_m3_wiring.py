# -*- coding: UTF-8 -*-
"""接缝守卫：不带 --atk-coverage 时不走覆盖规则、run_state 字段、生成后的校验与参数检查。"""
from __future__ import annotations

import inspect
import json
import subprocess
import sys

from helpers import ROOT, constraints

CONSTRAINTS = constraints("aclnnAbs-20261031-102357-991022")


def test_seam_defaults_and_removed_old_hooks():
    from agent.generators.operator_param_models.batch_case_generate import OperatorCaseGenerator
    from agent.generators.operator_param_models.case_generate import CaseGenerate

    assert OperatorCaseGenerator.CASE_GENERATE_CLS is CaseGenerate

    from agent.generators import facade, operator_handle_main

    facade_sig = inspect.signature(facade.TestCaseGenerator.__init__)
    assert "handle_fn" in facade_sig.parameters
    assert "handle_kwargs" in facade_sig.parameters
    assert "atk_coverage_enabled" not in facade_sig.parameters

    handle_sig = inspect.signature(operator_handle_main.single_operator_handle)
    assert "atk_coverage_enabled" not in handle_sig.parameters

    from agent.generators.operator_param_models.param_shape_models import ParamShapeModel

    shape_sig = inspect.signature(ParamShapeModel.__init__)
    assert "atk_coverage_sampler" not in shape_sig.parameters
    assert "axis_constraints" not in shape_sig.parameters

    from agent.generators.operator_param_models.batch_case_generate import OperatorCaseGenerator as OCG

    handle = inspect.signature(OCG.handle_single_operator)
    assert "atk_coverage_sampler" not in handle.parameters
    assert "atk_coverage_fixed_values" not in handle.parameters

    from agent.generators.operator_param_combine.generate_combination_input import (
        combination_input_generate as cig,
    )

    init_sig = inspect.signature(cig.CombinationInputGenerate.__init__)
    assert "atk_coverage_sampler" not in init_sig.parameters


def test_run_state_knows_atk_coverage_fields():
    from scripts import run_state

    assert "atk_coverage" in run_state.KNOWN_TOP_LEVEL_KEYS
    assert "atk_coverage_mode" in run_state.KNOWN_TOP_LEVEL_KEYS


def test_old_sampler_module_is_gone():
    import importlib.util

    assert importlib.util.find_spec("agent.generators.operator_param_models.atk_coverage_sampler") is None


def test_atk_coverage_flag_is_atk_only():
    """组合免疫：--atk-coverage 对 TTK/constraints 等非 ATK 框架一律忽略。"""
    from scripts import generate_cases

    class Args:
        atk_coverage = True
        test_framework = "atk"

    args = Args()
    assert generate_cases._atk_coverage_active(args) is True
    for framework in ("ttk", "constraints", ""):
        args.test_framework = framework
        assert generate_cases._atk_coverage_active(args) is False
    args.test_framework = "atk"
    args.atk_coverage = False
    assert generate_cases._atk_coverage_active(args) is False


def test_non_integer_float_range_value_is_kept():
    """取值模型给出非整数浮点（SubNormal 的 1.23e-40）时保留 float；整数值 float（1.0）转成 int。"""
    from agent.generators.operator_param_models.case_generate import CaseGenerate

    cg = CaseGenerate(operator_name="op", params_role={"x": "role_data_generic"})
    sub = cg.generate_param_range("x", "SubNormal", "fp32", param_type="tensor")
    assert isinstance(sub, float) and sub == 1.23e-40
    one = cg.generate_param_range("x", "One", "fp32", param_type="tensor")
    assert isinstance(one, int) and one == 1


def test_run_atk_coverage_validation_records_report(tmp_path):
    """生成后自动跑校验器：返回摘要和 GAP 列表，报告落在 cases.json 同目录；不抛异常。"""
    from scripts.generate_cases import _run_atk_coverage_validation

    cases = [{"id": i, "inputs": [
        {"name": "self", "type": "tensor", "dtype": "fp32", "shape": [2, 3]},
        {"name": "out", "type": "tensor", "dtype": "fp32", "shape": [2, 3]},
    ]} for i in range(4)]
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(cases), encoding="utf-8")

    result = _run_atk_coverage_validation(cases_path, CONSTRAINTS, n=4)

    report_path = tmp_path / "atk_coverage_report.json"
    assert result["report_path"] == str(report_path) and report_path.is_file()
    assert result["validator_exit"] in (0, 1)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(report["rules"]) == 21
    assert result["summary"] == report["summary"]
    # 4 条用例的 shape 完全相同：规则 2 记 GAP，只记录不阻断
    assert "shape_axis_diversity.v1" in result["gap_rules"]
    assert result["gap_details"]


def test_run_atk_coverage_validation_without_report_returns_error(tmp_path):
    """校验器没产出报告（比如用例文件不存在）：返回 error 字段，不抛异常。"""
    from scripts.generate_cases import _run_atk_coverage_validation

    result = _run_atk_coverage_validation(tmp_path / "missing.json", None)
    assert "error" in result


def test_atk_coverage_requires_explicit_count(tmp_path):
    """--atk-coverage 不给 --count：直接退出，不生成任何用例。"""
    output = tmp_path / "cases.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_cases.py"),
         "--atk-coverage", "--test-framework", "atk",
         "--constraints", str(CONSTRAINTS), "--output", str(output)],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=300)
    assert proc.returncode != 0
    assert "--count" in (proc.stderr + proc.stdout)
    assert not output.exists()
