# -*- coding: UTF-8 -*-
"""求解后修补与口径统一：规则 3 就近换优选值、规则 10 共用有限小域判定、跟随者可豁免。"""
from __future__ import annotations

from types import SimpleNamespace

from agent.generators.atk_coverage.common import small_domain_values, load_spec
from agent.generators.atk_coverage.measure import measure
from agent.generators.atk_coverage.postcheck import apply_preferred_axis_values
from helpers import rule20_plan, rule_result


def test_small_domain_values_shared_predicate():
    """规划器和校验器共用的有限小域判定（§1.1）。"""
    values, reason = small_domain_values(None, (), ("int64",), [1, 2, 4, 8, 32, 128, 1024], 200, 0.8)
    assert values == (1, 2, 4, 8, 32, 128, 1024) and reason == "model_domain"
    values, reason = small_domain_values("enum", (1, 2, 3), ("int64",), None, 200, 0.8)
    assert values == (1, 2, 3) and reason == "enum"
    values, reason = small_domain_values("range", ([0, 10],), ("int64",), None, 200, 0.8)
    assert values == tuple(range(0, 11)) and reason == "range"
    values, reason = small_domain_values("range", ([0, 10],), ("float",), None, 200, 0.8)
    assert values is None and reason == "continuous"
    values, reason = small_domain_values(None, (), ("int64",), [1, 2], 200, 0.8)
    assert values is None and reason == "too_few"
    values, reason = small_domain_values(None, (), ("int64",), list(range(200)), 200, 0.8)
    assert values is None and reason == "too_many"
    values, reason = small_domain_values(None, (), ("float",), None, 200, 0.8)
    assert values is None and reason == "continuous"


def _scalar_constraints():
    return {
        "inputs": {"dim": {"type": "int64_t", "dtype": ["INT64"],
                           "allowed_range_value": {"value": [], "type": None}}},
        "outputs": {},
    }


def _scalar_cases(values):
    return [{"id": i, "inputs": [
        {"name": "dim", "type": "attr", "dtype": "int64", "range_values": v},
    ]} for i, v in enumerate(values)]


def test_measure_rule10_small_domain_and_unreachable():
    """规则 10：模型域是小整数集时按逐值配额判；点数 ≤ 2 时标不可达，不报 GAP。"""
    spec = load_spec()
    model = {"parameters": {"dim": {"range_value": [1, 2, 4]}}}
    report = measure(spec, _scalar_cases([1, 1, 1, 2, 2, 2, 4, 4, 4]), _scalar_constraints(),
                     n_requested=9, model=model)
    rule10 = rule_result(report, "non_enum_scalar_uniqueness.v2")
    assert rule10["status"] == "PASS", rule10["gap_detail"]
    assert rule10["details"]["dim"]["mode"] == "small_domain"

    model = {"parameters": {"dim": {"range_value": [1, 2]}}}
    report = measure(spec, _scalar_cases([1, 1, 1, 1, 2, 2, 2, 2, 2]), _scalar_constraints(),
                     n_requested=9, model=model)
    rule10 = rule_result(report, "non_enum_scalar_uniqueness.v2")
    assert rule10["status"] == "UNREACHABLE"
    assert rule10["gap_detail"] == []


def test_follower_gaps_are_exempt():
    """等式绑定的跟随者出带：记录为可豁免，规则仍算 PASS。"""
    spec = load_spec()
    constraints = {
        "inputs": {
            "x1": {"type": "aclTensor", "dtype": ["FLOAT32", "FLOAT16"], "dimensions": [1]},
            "alpha": {"type": "aclTensor", "dtype": ["FLOAT32", "FLOAT16"], "dimensions": [1]},
        },
        "outputs": {},
    }
    cases = []
    for index in range(9):
        x1_dtype = "fp32" if index < 5 else "fp16"
        cases.append({"id": index, "inputs": [
            {"name": "x1", "type": "tensor", "dtype": x1_dtype, "shape": [2]},
            {"name": "alpha", "type": "tensor", "dtype": "fp32", "shape": [2]},
        ]})
    generation = {"plan": {"targets": {"tensor_dtype.v1": {
        "alpha": {"status": "planned", "targets": {"FLOAT32": 4, "FLOAT16": 5},
                  "extra": {"follows": "x1"}},
    }}}}
    report = measure(spec, cases, constraints, n_requested=9, generation=generation)
    rule4 = rule_result(report, "tensor_dtype.v1")
    assert rule4["status"] == "PASS", rule4["gap_detail"]
    assert rule4["details"]["alpha"]["follows"] == "x1"
    assert any(line.startswith("alpha:") for line in rule4["exempt_detail"])
    assert report["summary"]["exempt"] >= 1


def _shape_case(shape, name="x"):
    from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig

    return CaseConfig(id=0, inputs=[InputCaseConfig(
        name=name, type="tensor", dtype="fp32", range_values=[0, 1], shape=list(shape))])


def _plan(exprs, outputs=()):
    return SimpleNamespace(spec=load_spec(), rule=SimpleNamespace(constraints_in_parameters=[]),
                           model={"constraints": list(exprs)}, output_params=set(outputs))


def test_preferred_axis_fix_nearest():
    """3 → 2（并列取小），100 → 127；约束不满足时换下一个候选。"""
    cases = [_shape_case([3, 100])]
    stats = apply_preferred_axis_values(cases, _plan(["x.shape[0] <= 4"]))
    assert cases[0].inputs[0].shape == [2, 127]
    assert stats["axes_changed"] == 2 and stats["rejected"] == 0

    cases = [_shape_case([3, 100])]
    stats = apply_preferred_axis_values(cases, _plan(["x.shape[0] >= 3"]))
    assert cases[0].inputs[0].shape == [4, 127]
    assert stats["axes_changed"] == 2

    # 候选都不满足约束：保留原值
    cases = [_shape_case([3, 100])]
    stats = apply_preferred_axis_values(cases, _plan(["x.shape[0] == 3", "x.shape[1] == 100"]))
    assert cases[0].inputs[0].shape == [3, 100]
    assert stats["axes_changed"] == 0 and stats["rejected"] == 2


def test_preferred_axis_fix_moves_shape_equal_partner():
    """形状必须相等的同伴（这里是输出张量）跟着主参数一起改。"""
    from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig

    case = CaseConfig(id=0, inputs=[
        InputCaseConfig(name="x", type="tensor", dtype="fp32", range_values=[0, 1], shape=[3, 100]),
        InputCaseConfig(name="y", type="tensor", dtype="fp32", range_values=[0, 1], shape=[3, 100]),
    ])
    stats = apply_preferred_axis_values([case], _plan(["y.shape == x.shape"], outputs=("y",)))
    assert case.inputs[0].shape == [2, 127]
    assert case.inputs[1].shape == [2, 127]
    assert stats["axes_changed"] == 2


def test_preferred_axis_fix_skips_only_output_tensors():
    """只跳过输出张量；生成报告 derived_params 里的输入张量照常换值。"""
    cases = [_shape_case([3, 100], name="y")]
    stats = apply_preferred_axis_values(cases, _plan([], outputs=("y",)))
    assert cases[0].inputs[0].shape == [3, 100]
    assert stats["params"] == []

    cases = [_shape_case([3, 100], name="y")]
    plan = _plan([])
    plan.derived_params = {"y"}
    stats = apply_preferred_axis_values(cases, plan)
    assert cases[0].inputs[0].shape == [2, 127]
    assert stats["params"] == ["y"]


def test_dim_cap_closed_vs_new_path():
    """单维上限：不加 --atk-coverage 时 65535；覆盖规则路径 262145（39 个优选轴值里最大的）。"""
    from types import SimpleNamespace

    from agent.generators.atk_coverage.common import ATK_COVERAGE_SHAPE_DIM_CAP
    from agent.generators.data_definition.constants import GlobalConfig
    from agent.generators.param_constraint_solve.param_constraint_utils import ParamConstraintUtils

    assert max(load_spec().preferred_axis_values) == ATK_COVERAGE_SHAPE_DIM_CAP == 262145
    builder = SimpleNamespace(var_map={"x": SimpleNamespace(type="tensor")})
    previous = GlobalConfig.ATK_COVERAGE_SHAPE_DIM_CAP
    try:
        GlobalConfig.ATK_COVERAGE_SHAPE_DIM_CAP = None
        exprs = []
        ParamConstraintUtils.build_shape_dim_cap_constraint(None, exprs, builder, set())
        assert exprs == ["all(d <= 65535 for d in x.shape)"]
        GlobalConfig.ATK_COVERAGE_SHAPE_DIM_CAP = ATK_COVERAGE_SHAPE_DIM_CAP
        exprs = []
        ParamConstraintUtils.build_shape_dim_cap_constraint(None, exprs, builder, set())
        assert exprs == ["all(d <= 262145 for d in x.shape)"]
    finally:
        GlobalConfig.ATK_COVERAGE_SHAPE_DIM_CAP = previous


def test_shape_builder_wide_mode_respects_new_cap():
    """按规则建 shape 的 wide 模式（随机合法值）也不超过 262145。"""
    import random

    from agent.generators.atk_coverage.generate import build_shape_by_rule

    rng = random.Random(1)
    for _ in range(200):
        shape = build_shape_by_rule(
            param_name="x", dim_count=1, dtype="fp32", row_length=None, is_list=False,
            axis_constraints={}, preferred_values=(), rng=rng, wide=True)
        assert 1 <= shape[0] <= 262145


def test_one_failing_rule_does_not_break_the_others():
    """单条规则抛异常：只它自己记 UNVERIFIABLE，其余照常，rule_errors 里有一条。"""
    from agent.generators.atk_coverage import measure as measure_module

    constraints = {
        "inputs": {"x": {"type": "aclTensor", "dtype": ["FLOAT32"], "dimensions": [1, 2]}},
        "outputs": {},
    }
    cases = [{"id": i, "inputs": [
        {"name": "x", "type": "tensor", "dtype": "fp32", "shape": [2] * (1 + i % 2)},
    ]} for i in range(8)]

    def _boom(_ctx):
        raise RuntimeError("boom")

    original = measure_module._RULE_FUNCS[5]
    measure_module._RULE_FUNCS[5] = _boom
    try:
        report = measure_module.measure(load_spec(), cases, constraints, n_requested=8)
    finally:
        measure_module._RULE_FUNCS[5] = original
    assert len(report["rules"]) == 21
    by_id = {r["rule_id"]: r for r in report["rules"]}
    assert by_id["tensor_ndim.v1"]["status"] == "UNVERIFIABLE"
    assert "boom" in by_id["tensor_ndim.v1"]["details"]["reason"]
    assert by_id["tensor_dtype.v1"]["status"] == "PASS"
    assert [e["rule_id"] for e in report["rule_errors"]] == ["tensor_ndim.v1"]


def test_evaluator_knows_is_present_and_scalar_tensor_range():
    """规则 3 基线：Param.is_present + 单值 tensor range_values 可求值。"""
    from agent.generators.atk_common_utils.case_config import InputCaseConfig
    from agent.generators.param_constraint_solve.case_expr_evaluator import (
        build_namespace, eval_constraint,
    )

    ns = build_namespace({"x": InputCaseConfig(
        name="x", type="tensor", dtype="int64", shape=[2], range_values=5)})
    ok, err = eval_constraint(
        "x.is_present == False or all(v < 10 for v in x.range_value)", ns)
    assert ok is True, err


def test_preferred_axis_fix_moves_index_equal_partner():
    """带索引的形状相等（all(y.shape[i] == x.shape[i] ...)）也要同候选一起改。"""
    from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig

    case = CaseConfig(id=0, inputs=[
        InputCaseConfig(name="x", type="tensor", dtype="fp32", range_values=[0, 1], shape=[3, 100]),
        InputCaseConfig(name="y", type="tensor", dtype="fp32", range_values=[0, 1], shape=[3, 100]),
    ])
    exprs = ["all(y.shape[i] == x.shape[i] for i in range(len(x.shape)))",
             "all(d > 0 for d in x.shape)"]
    stats = apply_preferred_axis_values([case], _plan(exprs, outputs=("y",)))
    assert case.inputs[0].shape == case.inputs[1].shape
    assert case.inputs[0].shape != [3, 100]
    assert stats["baseline_failed"] == 0 and stats["unjudgeable"] == 0

    # 两个都是输入张量：都换，仍保持相等
    case = CaseConfig(id=0, inputs=[
        InputCaseConfig(name="x", type="tensor", dtype="fp32", range_values=[0, 1], shape=[3, 100]),
        InputCaseConfig(name="y", type="tensor", dtype="fp32", range_values=[0, 1], shape=[3, 100]),
    ])
    stats = apply_preferred_axis_values([case], _plan(exprs))
    assert case.inputs[0].shape == case.inputs[1].shape
    assert case.inputs[0].shape != [3, 100]
    assert stats["baseline_failed"] == 0 and stats["unjudgeable"] == 0


def test_preferred_axis_fix_unjudgeable_is_fail_closed():
    """仍判不了的约束：该用例不换，并记 unjudgeable + 样本（而不是整算子静默跳过）。"""
    cases = [_shape_case([3, 100])]
    stats = apply_preferred_axis_values(
        cases, _plan(["x.shape[0] == x.no_such_attr", "x.shape[0] <= 4"]))
    assert cases[0].inputs[0].shape == [3, 100]
    assert stats["baseline_failed"] == 1 and stats["unjudgeable"] == 1
    assert stats["unjudgeable_samples"]


def test_rule20_syncs_equal_shape_partner():
    """规则 20：x1Ref/x2 形状相等时元素形状要同步改。"""
    from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig
    from agent.generators.atk_coverage.postcheck import apply_element_shapes

    cases = []
    for i in range(2):
        cases.append(CaseConfig(id=i, inputs=[
            InputCaseConfig(name="x1Ref", type="tensors", dtype="fp16", shape=[3, 100],
                            length=2, range_values=[0, 1]),
            InputCaseConfig(name="x2", type="tensors", dtype="fp16", shape=[3, 100],
                            length=2, range_values=[0, 1]),
        ]))
    stats = apply_element_shapes(cases, rule20_plan(["x1Ref.shape == x2.shape"], ("x1Ref", "x2")))
    assert stats["cases_changed"] == 2
    for case in cases:
        a, b = case.inputs
        assert a.element_shapes == b.element_shapes
        assert a.element_shapes[0] == [3, 100]
        assert a.element_shapes[1] != [3, 100]


def test_rule20_prefills_used_and_expands_beyond_preferred():
    """39 个优选值全是原 shape 时：预填 used + 放宽候选仍应能改出唯一元素形状。"""
    from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig
    from agent.generators.atk_coverage.postcheck import apply_element_shapes

    spec = load_spec()
    preferred = [int(v) for v in spec.preferred_axis_values]
    cases = [CaseConfig(id=i, inputs=[InputCaseConfig(
        name="xs", type="tensors", dtype="fp16", shape=[p], length=2, range_values=[0, 1])])
        for i, p in enumerate(preferred)]
    stats = apply_element_shapes(
        cases, rule20_plan(["all(d > 0 for d in xs.shape)"], ("xs",)))
    assert stats["elements_changed"] > 0
    fingerprints = []
    for case in cases:
        entry = case.inputs[0]
        shapes = entry.element_shapes or [entry.shape, entry.shape]
        fingerprints.extend(tuple(s) for s in shapes)
    assert len(set(fingerprints)) == len(fingerprints), "元素形状不能和任何用例的原 shape 撞"


def test_rule20_budgeted_trial_stays_under_product_limit():
    """Foreach 高维 shape：候选要按元素预算收敛，否则随机组合几乎必然超限。"""
    import math
    import random

    from agent.generators.atk_coverage.postcheck import _rule20_budgeted_trial

    preferred = [int(v) for v in load_spec().preferred_axis_values]
    rng = random.Random(7)
    limit = 500_000_000  # 2.5e9 列表总元素上限 / length=5
    for _ in range(60):
        trial = _rule20_budgeted_trial(rng, 8, preferred, limit)
        assert len(trial) == 8
        assert math.prod(trial) <= limit
        assert all(v in preferred for v in trial)


def test_rule20_high_dim_foreach_like_changes_element_shapes():
    """Foreach 这类 7–8 维高乘积累表：预算候选让 rule20 不再被元素上限卡死。"""
    import math

    from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig
    from agent.generators.atk_coverage.postcheck import apply_element_shapes

    shape = [64, 448, 31, 63, 4, 2, 1, 1]
    cases = []
    for i in range(2):
        cases.append(CaseConfig(id=i, inputs=[
            InputCaseConfig(name="x1Ref", type="tensors", dtype="fp16", shape=list(shape),
                            length=5, range_values=[0, 1]),
            InputCaseConfig(name="x2", type="tensors", dtype="fp16", shape=list(shape),
                            length=5, range_values=[0, 1]),
        ]))
    stats = apply_element_shapes(
        cases, rule20_plan(["x1Ref.shape == x2.shape"], ("x1Ref", "x2")), max_attempts=24)
    assert stats["cases_changed"] == 2
    assert stats["elements_changed"] > 0
    for case in cases:
        a, b = case.inputs
        assert a.element_shapes == b.element_shapes
        assert all(len(s) == 8 for s in a.element_shapes)
        assert all(math.prod(s) <= 500_000_000 for s in a.element_shapes)
