import logging
import random

import pytest

from agent.generators.common_utils.logger_util import init_logger
from agent.generators.operator_param_combine.combination_result_generator.generator.joint_cluster import (
    MIN_BRANCHES,
    build_cluster_index,
    enumerate_cluster_tuples,
    select_cluster,
)


@pytest.fixture(autouse=True)
def _init_logger_fixture(tmp_path):
    """LazyLogger 全局惰性初始化：未 init 时首次打日志抛 RuntimeError（与既有测试同款）。"""
    init_logger(
        log_name="test_joint_cluster",
        log_dir=str(tmp_path),
        log_level=logging.WARNING,
        console_output=False,
    )


def _flag_parameters(flag_count: int = 14):
    parameters = {"x": {"dtype": ["d0", "d1", "d2"]}, "w": {"dtype": ["e0", "e1", "e2"]}}
    for index in range(flag_count):
        parameters["opt%d" % index] = {"is_present": [False, True]}
    return parameters


def _big_disjunction(branches: int = 24, flag_count: int = 14):
    parts = []
    for index in range(branches):
        conjuncts = [
            "x.dtype == '%s'" % ("d%d" % (index % 3)),
            "w.dtype == '%s'" % ("e%d" % ((index // 3) % 3)),
        ]
        for flag in range(flag_count):
            # 每支固定前两个 flag 的取值，其余要求缺席，保证各支互不相同
            value = bool((index >> (flag % 2)) & 1) if flag < 2 else False
            conjuncts.append("opt%d.is_present == %s" % (flag, value))
        parts.append("(" + " and ".join(conjuncts) + ")")
    return " or ".join(parts)


class TestSelectCluster:

    def test_select_cluster_from_big_disjunction(self):
        parameters = _flag_parameters()
        constraints = [_big_disjunction()]
        cluster = select_cluster(constraints, parameters)
        assert len(cluster) == MIN_BRANCHES - 4      # 3 + 3 + 14 = 20 列中的 16 列演示口径
        assert "x_dtype" in cluster and "w_dtype" in cluster
        assert "opt0_is_present" in cluster

    def test_small_disjunction_yields_no_cluster(self):
        parameters = _flag_parameters(flag_count=0)
        constraints = ["(x.dtype == 'd0' and w.dtype == 'e0') or (x.dtype == 'd1' and w.dtype == 'e1')"]
        assert select_cluster(constraints, parameters) == []


class TestEnumerateClusterTuples:

    def test_enumerate_cluster_tuples_small(self):
        parameters = {"a": {"v": ["a1", "a2"]}, "b": {"v": ["b1", "b2"]}, "c": {"v": ["c1", "c2"]}}
        constraints = ["(a.v == 'a1' and b.v == 'b1' and c.v == 'c1') or (a.v == 'a2' and b.v == 'b2')"]
        cluster = ["a_v", "b_v", "c_v"]
        tuples, stats = enumerate_cluster_tuples(parameters, constraints, cluster)
        assert stats["truncated"] is False
        got = sorted(tuple(item[column] for column in ("a_v", "b_v", "c_v")) for item in tuples)
        assert got == [("a1", "b1", "c1"), ("a2", "b2", "c1"), ("a2", "b2", "c2")]

    def test_enumerate_respects_node_budget(self):
        parameters = _flag_parameters()
        constraints = [_big_disjunction()]
        cluster = select_cluster(constraints, parameters)
        tuples, stats = enumerate_cluster_tuples(parameters, constraints, cluster, max_nodes=10)
        assert stats["truncated"] is True

    def test_build_cluster_index_sorted_and_deterministic(self):
        parameters = _flag_parameters()
        constraints = [_big_disjunction()]
        first = build_cluster_index(parameters, constraints)
        second = build_cluster_index(parameters, constraints)
        assert first is not None and second is not None
        assert first.tuples == second.tuples
        keys = [tuple(str(item[column]) for column in first.columns) for item in first.tuples]
        assert keys == sorted(keys)

    def test_build_cluster_index_returns_none_without_big_disjunction(self):
        parameters = {"a": {"v": ["a1", "a2"]}}
        assert build_cluster_index(parameters, ["a.v == 'a1'"]) is None

    def test_sample_returns_all_when_small(self):
        from agent.generators.operator_param_combine.combination_result_generator.generator.joint_cluster import (
            ClusterIndex,
        )

        index = ClusterIndex(
            columns=("x_dtype",),
            tuples=({"x_dtype": "d0"}, {"x_dtype": "d1"}),
            stats={},
        )
        assert len(index.sample(random.Random(0), 100)) == 2
        assert len(index.sample(random.Random(0), 1)) == 1
