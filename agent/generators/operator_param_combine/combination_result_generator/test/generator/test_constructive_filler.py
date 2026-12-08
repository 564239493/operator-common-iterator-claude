import logging

import pytest

from agent.generators.common_utils.logger_util import init_logger
from agent.generators.operator_param_combine.combination_result_generator.engine import build_constraint
from agent.generators.operator_param_combine.combination_result_generator.generator.constructive_filler import (
    ConstructiveFiller,
)
from agent.generators.operator_param_combine.combination_result_generator.generator.generator_options import (
    GeneratorOptions,
)
from agent.generators.operator_param_combine.combination_result_generator.generator.joint_cluster import (
    ClusterIndex,
)


@pytest.fixture(autouse=True)
def _init_logger_fixture(tmp_path):
    """LazyLogger 全局惰性初始化：未 init 时首次打日志抛 RuntimeError（与既有测试同款）。"""
    init_logger(
        log_name="test_constructive_filler",
        log_dir=str(tmp_path),
        log_level=logging.WARNING,
        console_output=False,
    )


def _checker(constraints):
    """与生产同语义：部分赋值的约束检查（不可判定即放行）。"""
    checker = build_constraint(tuple(constraints))

    def check(testcase, param_name, attr_name, value):
        context = {param: dict(attrs) for param, attrs in testcase.values.items()}
        context.setdefault(param_name, {})[attr_name] = value
        return checker.evaluate(context)

    return check


def _zero_gain(*args, **kwargs) -> int:
    return 0


def _make_filler(*, constraints, tuples, parameters, retry_limit=20, sample_k=8, max_backtracks=0):
    index = ClusterIndex(columns=("x_dtype",), tuples=tuple(tuples), stats={})
    return ConstructiveFiller(
        parameters=parameters,
        cluster_index=index,
        checker=_checker(constraints),
        gain_of_value=_zero_gain,
        gain_of_testcase=_zero_gain,
        rng=__import__("random").Random(2026),
        retry_limit=retry_limit,
        sample_k=sample_k,
        max_backtracks=max_backtracks,
    )


class TestConstructiveFiller:

    def test_fill_produces_valid_testcase(self):
        parameters = {
            "x": {"dtype": ["d0", "d1"]},
            "y": {"rank": [1, 2]},
            "z": {"len": [1, 2, 3]},
        }
        constraints = ["y.rank == 1 or z.len == 2"]
        filler = _make_filler(
            constraints=constraints,
            tuples=[{"x_dtype": "d0"}, {"x_dtype": "d1"}],
            parameters=parameters,
        )
        whole = build_constraint(tuple(constraints))
        produced = 0
        for _ in range(10):
            testcase = filler.fill(uncovered_mask=(1 << 64) - 1)
            assert testcase is not None
            assert whole.evaluate(testcase.values) is True
            assert testcase.values["y"]["rank"] in (1, 2)
            assert testcase.values["z"]["len"] in (1, 2, 3)
            produced += 1
        assert produced == 10
        assert filler.stats()["successes"] == 10

    def test_fill_returns_none_when_no_solution(self):
        parameters = {"x": {"dtype": ["d0"]}, "y": {"rank": [1, 2]}}
        constraints = ["y.rank == 3"]
        filler = _make_filler(
            constraints=constraints,
            tuples=[{"x_dtype": "d0"}],
            parameters=parameters,
            retry_limit=3,
        )
        assert filler.fill(uncovered_mask=(1 << 64) - 1) is None
        assert filler.stats()["attempts"] == 3
        assert filler.stats()["successes"] == 0

    def test_seed_tuple_is_kept(self):
        parameters = {"x": {"dtype": ["d0", "d1"]}}
        constraints = []
        filler = _make_filler(
            constraints=constraints,
            tuples=[{"x_dtype": "d1"}],
            parameters=parameters,
        )
        testcase = filler.fill(uncovered_mask=(1 << 64) - 1)
        assert testcase is not None
        assert testcase.values["x"]["dtype"] == "d1"

    def test_constructive_disabled_by_default(self):
        assert GeneratorOptions().strategy == "backtrack"
        assert GeneratorOptions().max_backtracks == 0
        assert GeneratorOptions().cluster_sample_k > 0
        assert GeneratorOptions().constructive_retry_limit > 0
