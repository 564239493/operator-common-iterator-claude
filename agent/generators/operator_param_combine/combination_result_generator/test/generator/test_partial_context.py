import logging
import random

import pytest

from agent.generators.common_utils.logger_util import init_logger
from agent.generators.operator_param_combine.combination_result_generator.engine import build_constraint
from agent.generators.operator_param_combine.combination_result_generator.generator.candidate_generator import (
    _PartialRowView,
    _DEFAULT_ROW_KEYS,
)
from agent.generators.operator_param_combine.combination_result_generator.generator.model import (
    TestCase,
    TestValue,
)
from agent.generators.operator_param_combine.combination_result_generator.constraint.exceptions import UNFILLED


@pytest.fixture(autouse=True)
def _init_logger_fixture(tmp_path):
    """LazyLogger 全局惰性初始化：未 init 时首次打日志抛 RuntimeError（与既有测试同款）。"""
    init_logger(
        log_name="test_partial_context",
        log_dir=str(tmp_path),
        log_level=logging.WARNING,
        console_output=False,
    )


def _old_context(values, param_name, attr_name, value):
    """改造前的实现：整行复制 + 4 个 UNFILLED 缺省。"""
    context = {}
    for param, attrs in values.items():
        row = dict(attrs)
        for key in ("dimension", "shape_property", "format", "length"):
            row.setdefault(key, UNFILLED)
        context[param] = row
    if param_name not in context:
        context[param_name] = {}
    context[param_name][attr_name] = value
    return context


def _new_context(values, param_name, attr_name, value):
    """改造后的实现：视图 + 覆盖层（照抄 CandidateGenerator._check_value_partial）。"""
    context = {}
    for param, attrs in values.items():
        if attrs is None:
            context[param] = None
            continue
        if param == param_name:
            context[param] = _PartialRowView(attrs, attr_name, value)
        else:
            context[param] = _PartialRowView(attrs)
    if param_name not in context:
        context[param_name] = _PartialRowView({}, attr_name, value)
    return context


CONSTRAINTS = [
    "x.dtype == 'INT8' or weight.dtype == 'FLOAT16'",
    "x.length == weight.length or x.dimension == 2",
    "not(biasOptional.is_present) or biasOptional.dtype == 'FLOAT32'",
    "(out.dimension == 2 and out.length == 1) if x.dimension == 2 else True",
]


class TestPartialRowView:

    def test_view_equivalent_to_dict_copy(self):
        """200 组随机输入：两份上下文在整套约束上的求值结果必须完全一致。"""
        constraint = build_constraint(tuple(CONSTRAINTS), ["x", "weight", "out", "biasOptional"])
        rng = random.Random(2026)
        domains = {
            "x": {"dtype": ["INT8", "FLOAT16"], "length": [1, 128], "dimension": [2, 3]},
            "weight": {"dtype": ["INT8", "FLOAT16"], "length": [1, 128], "dimension": [2, 3]},
            "out": {"dimension": [2, 3], "length": [1, 128]},
            "biasOptional": {"is_present": [True, False], "dtype": ["FLOAT32", "INT8"]},
        }
        checked = 0
        for _ in range(200):
            values = {}
            for param, attrs, in domains.items():
                picked = {attr: rng.choice(vals) for attr, vals in attrs.items() if rng.random() < 0.7}
                if picked:
                    values[param] = picked
            target = rng.choice(list(domains))
            attr = rng.choice(list(domains[target]))
            value = rng.choice(domains[target][attr])
            assert constraint.evaluate(_old_context(values, target, attr, value)) == \
                   constraint.evaluate(_new_context(values, target, attr, value))
            checked += 1
        assert checked == 200

    def test_absent_attribute_defaults_to_unfilled(self):
        view = _PartialRowView({"dtype": "INT8"})
        for key in _DEFAULT_ROW_KEYS:
            assert key in view
            assert view[key] is UNFILLED
        assert "dtype" in view and view["dtype"] == "INT8"
        assert "not_exist" not in view
        with pytest.raises(KeyError):
            view["not_exist"]

    def test_overlay_wins_over_existing_value(self):
        view = _PartialRowView({"dtype": "INT8"}, "dtype", "FLOAT16")
        assert view["dtype"] == "FLOAT16"

    def test_is_present_on_none_row_is_decidable(self):
        """历史回归：缺席参数（None 行）的 is_present 必须判定为 False，不得当作未绑定。"""
        constraint = build_constraint(("biasOptional.is_present == False",), ["biasOptional"])
        values = {"biasOptional": None}
        assert constraint.evaluate(_new_context(values, "x", "dtype", "INT8")) is True
        # 换成 == True 则必须为 False（证明确实判定过，而不是跳过）
        constraint2 = build_constraint(("biasOptional.is_present == True",), ["biasOptional"])
        assert constraint2.evaluate(_new_context(values, "x", "dtype", "INT8")) is False
