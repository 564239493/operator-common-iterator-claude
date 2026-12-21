# -*- coding: utf-8 -*-
"""
未声明 array_length 的列表参数：不再无条件默认 1；按约束推导候选长度（见证检查），
未收窄的必选参数退回默认 1，推不出就留空。
"""
from types import SimpleNamespace
from typing import Any, Dict, List
import logging

import pytest

from agent.generators.common_model_definition import ValueWithSrcText
from agent.generators.common_utils.logger_util import init_logger
from agent.generators.operator_param_combine.generate_combination_input.combination_input_generate import (
    CombinationInputGenerate,
)


@pytest.fixture(autouse=True)
def _init_logger_fixture(tmp_path):
    """LazyLogger 未 init 时首次打日志会抛 RuntimeError；日志落到 pytest 临时目录。"""
    init_logger(log_name="test_combination_input_generate", log_dir=str(tmp_path),
                log_level=logging.WARNING, console_output=False)


def _generator(constraints: List[str], array_length=None) -> CombinationInputGenerate:
    """最小 operator_rule_data：只带一个列表参数 scales 与若干约束。"""
    rule = SimpleNamespace(
        operator_name="unit_test_op",
        inputs={"scales": SimpleNamespace(array_length=ValueWithSrcText(value=array_length or []))},
        outputs={},
        constraints_in_parameters=[SimpleNamespace(expr=expr, expr_type="shape_value_dependency")
                                   for expr in constraints],
    )
    return CombinationInputGenerate(rule)


def _columns(*names: str) -> Dict[str, Dict[str, List[Any]]]:
    """每个参数给齐 dtype / range_value / is_present 三列；列表参数 length 留空。"""
    return {name: {"dtype": ["FLOAT32"], "range_value": ["Typical"], "is_present": [True], "length": []}
            for name in names}


class TestGetLengthProperty:
    """改动 1：未声明长度不再返回默认 1。"""

    def test_undeclared_length_is_left_open(self) -> None:
        assert _generator([]).get_length_property("scales") is None

    def test_declared_length_is_kept(self) -> None:
        # 区间 [2, 6]：取两端与中点
        assert sorted(_generator([], array_length=[[2, 6]]).get_length_property("scales")) == [2, 4, 6]
        # 枚举 [3, 5]
        assert sorted(_generator([], array_length=[3, 5]).get_length_property("scales")) == [3, 5]


class TestDeriveLengthCandidates:
    """改动 2：候选 1..8，每个取值都要有见证；推不出或组合数超限就不建列，
    必选参数没被真正收窄时退回默认长度 1。"""

    @staticmethod
    def _derive(constraints: List[str], parameters=None, types=None) -> Dict[str, Dict[str, List[Any]]]:
        generator = _generator(constraints)
        parameters = parameters if parameters is not None else _columns("scales")
        param_type_dict = types if types is not None else {"scales": "scalars"}
        generator._derive_length_candidates(parameters, param_type_dict)
        return parameters

    def test_length_equal_to_rank(self) -> None:
        # len(scales) == len(self.shape)：self 秩固定为 4，只有 4 有见证
        parameters = _columns("scales")
        parameters["self"] = {"dtype": ["FLOAT32"], "range_value": ["Typical"], "is_present": [True],
                              "dimension": [4]}
        assert self._derive(["len(scales) == len(self.shape)"], parameters,
                            {"scales": "scalars", "self": "tensor"})["scales"]["length"] == [4]

    def test_lower_bound(self) -> None:
        assert self._derive(["len(scales) >= 2"])["scales"]["length"] == [2, 3, 4, 5, 6, 7, 8]

    def test_conditional_expression(self) -> None:
        # 按其他列取值分支：两种分支各给一个见证
        parameters = _columns("scales")
        parameters["numLayers"] = {"dtype": ["INT64"], "range_value": [1, 2], "is_present": [True]}
        result = self._derive(["len(scales) == 4 if numLayers.range_value == 1 else len(scales) == 8"],
                              parameters, {"scales": "scalars", "numLayers": "attr"})
        assert result["scales"]["length"] == [4, 8]

    def test_no_feasible_length_leaves_column_open(self) -> None:
        assert self._derive(["len(scales) == 16"])["scales"]["length"] == []

    def test_linked_open_lengths_keep_full_range(self) -> None:
        # 两个都未声明且互相联动：不能退回默认长度（对方可能被收窄成别的取值）
        parameters = _columns("a", "b")
        result = self._derive(["len(a) == len(b)"], parameters, {"a": "scalars", "b": "scalars"})
        assert result["a"]["length"] == list(range(1, 9))
        assert result["b"]["length"] == list(range(1, 9))

    def test_length_linked_to_declared_param_is_narrowed(self) -> None:
        # 联动对象是已声明长度的参数（不是候选）：见证只在对方长度上成立，正确收窄为 [4]
        parameters = _columns("scales")
        parameters["other"] = {"dtype": ["INT64"], "range_value": ["Typical"], "is_present": [True],
                              "length": [4]}
        result = self._derive(["len(scales) == len(other)"], parameters,
                             {"scales": "scalars", "other": "scalars"})
        assert result["scales"]["length"] == [4]

    def test_unnarrowed_required_length_falls_back_to_default(self) -> None:
        # len(scales) >= 1 对 1..8 全部成立：必选参数退回默认长度 1（保留 length 列给闸门 1 过滤）
        assert self._derive(["len(scales) >= 1"])["scales"]["length"] == [1]

    def test_optional_param_keeps_full_range(self) -> None:
        # 可选参数：1..8 全部可行只说明「缺席时恒真」，长度列仍要保留，否则闸门 1 无法过滤
        parameters = _columns("scales")
        parameters["scales"]["is_present"] = [True, False]
        assert self._derive(["scales is None or len(scales) == 3"], parameters)["scales"]["length"] == \
            list(range(1, 9))

    def test_combination_cap_skips_derivation(self, monkeypatch) -> None:
        # 相关列取值组合数 300 × 8 > 2000：不推导
        parameters = _columns("scales")
        parameters["x"] = {"dtype": ["INT64"], "range_value": list(range(300)), "is_present": [True]}
        result = self._derive(["len(scales) == x.range_value"], parameters, {"scales": "scalars", "x": "attr"})
        assert result["scales"]["length"] == []

    def test_unevaluable_constraint_is_not_used(self) -> None:
        # 引用了组合输入里不存在的参数 / 列：判不了，不拿它当依据
        assert self._derive(["len(scales) == len(missing.shape)"])["scales"]["length"] == []

    def test_todo_and_unparsable_constraints_are_ignored(self) -> None:
        assert self._derive(["# TODO: len(scales) == 2"])["scales"]["length"] == []
        assert self._derive(["len(scales) =="])["scales"]["length"] == []

    def test_declared_length_is_not_touched(self) -> None:
        parameters = _columns("scales")
        parameters["scales"]["length"] = [2]
        assert self._derive(["len(scales) == 4"], parameters)["scales"]["length"] == [2]

    def test_switch_off(self, monkeypatch) -> None:
        monkeypatch.setenv("LENGTH_DERIVE", "0")
        assert self._derive(["len(scales) >= 2"])["scales"]["length"] == []

    def test_candidate_max_from_env(self, monkeypatch) -> None:
        monkeypatch.setenv("LENGTH_CANDIDATE_MAX", "3")
        assert self._derive(["len(scales) >= 2"])["scales"]["length"] == [2, 3]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
