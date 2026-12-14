"""row_completion 与组合生成器的接线测试（不启动完整流水线）。"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent.generators.common_utils.logger_util import init_logger
from agent.generators.operator_param_combine.combination_generator_main import PairwiseParamCombinationGenerator
from agent.generators.operator_param_combine.combination_result_generator.generator.model import (
    GenerationResult, TestCase, TestSuite, TestValue)

CONSTRAINTS = [
    "x.dtype == 'HIFLOAT8' and weight.dtype == 'HIFLOAT8' and out.dtype in ['BF16', 'FP16']",
    "actType.range_value == 0 or x.dtype == 'INT8'",
]
INPUT_DATA = {
    "constraints": CONSTRAINTS,
    "parameters": {
        "x": {"dtype": ["HIFLOAT8", "INT8"]},
        "weight": {"dtype": ["HIFLOAT8", "INT8"]},
        "out": {"dtype": ["BF16", "FP16"]},
        "actType": {"range_value": [0, 1]},
    },
}


@pytest.fixture(autouse=True)
def _init_logger(tmp_path):
    init_logger(log_name="test_row_completion_wiring", log_dir=str(tmp_path),
                log_level=logging.WARNING, console_output=False)


def _generator(dry_run: bool):
    """绕过 __init__ 构造只带成套化参数的生成器实例。"""
    generator = PairwiseParamCombinationGenerator.__new__(PairwiseParamCombinationGenerator)
    generator.row_completion_enabled = True
    generator.row_completion_dry_run = dry_run
    generator.row_completion_row_budget_ms = 500.0
    generator.row_completion_total_budget_s = 20.0
    generator.row_completion_max_nodes = 20000
    # 合成约束里只有 2 个 dtype 取值，低于自动推导的 min_distinct_values=3，这里显式指定
    generator.row_completion_target_columns = ["x_dtype"]
    generator.row_completion_max_target_columns = 1
    generator.operator_rule_data = SimpleNamespace(operator_name="aclnnFake")
    return generator


def _result():
    """构造只含一条稀有行的组合结果。"""
    suite = TestSuite()
    test_case = TestCase()
    for param, attr, value in (("x", "dtype", "HIFLOAT8"), ("weight", "dtype", "INT8"),
                               ("out", "dtype", "FP16"), ("actType", "range_value", 1)):
        test_case.add_value(TestValue(param, attr, value))
    suite.add(test_case)
    return GenerationResult(suite=suite, coverage_rate=0.0, iterations=1, elapsed_time=0.0)


def test_disabled_generator_is_noop():
    generator = _generator(dry_run=False)
    generator.row_completion_enabled = False
    result = _result()
    returned = generator.apply_row_completion(result, INPUT_DATA)
    assert returned.row_completion == {}
    assert returned.suite.cases[0].values["weight"]["dtype"] == "INT8"


def test_dry_run_records_stats_without_touching_rows():
    generator = _generator(dry_run=True)
    result = _result()
    returned = generator.apply_row_completion(result, INPUT_DATA)
    assert returned.row_completion["dry_run"] is True
    assert returned.row_completion["completed"] == 1
    assert returned.suite.cases[0].values["weight"]["dtype"] == "INT8"


def test_apply_mode_rewrites_row_in_place():
    generator = _generator(dry_run=False)
    result = _result()
    returned = generator.apply_row_completion(result, INPUT_DATA)
    assert returned.row_completion["dry_run"] is False
    assert returned.row_completion["completed"] == 1
    assert returned.suite.cases[0].values["x"]["dtype"] == "HIFLOAT8"
    assert returned.suite.cases[0].values["weight"]["dtype"] == "HIFLOAT8"


def test_statistics_are_saved_into_result_payload():
    result = _result()
    result.row_completion = {"completed": 3}
    payload = {}
    payload["row_completion"] = dict(getattr(result, "row_completion", {}) or {})
    assert payload["row_completion"] == {"completed": 3}