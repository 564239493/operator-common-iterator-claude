# -*- coding: UTF-8 -*-
"""度量与校验器：合成用例夹具。"""
from __future__ import annotations

from agent.generators.atk_coverage.measure import measure
from agent.generators.atk_coverage.common import load_spec
from helpers import rule_result, tensor_attr


def _constraints():
    return {
        "inputs": {
            "x": tensor_attr(dtype={"value": ["FLOAT16", "FLOAT32"]}),
            "mode": {
                "type": {"value": "char"},
                "dtype": {"value": ["char"]},
                "dimensions": {"value": []},
                "format": {"value": ["N/A"]},
                "is_optional": {"value": False},
                "allowed_range_value": {"value": ["nearest", "bilinear"], "type": "enum"},
                "array_length": {"value": []},
            },
            "opt": tensor_attr(is_optional={"value": True}, dtype={"value": ["FLOAT16"]}),
        },
        "outputs": {},
    }


def _case(idx, x_dtype="fp16", x_shape=(4, 8), mode="nearest", opt_present=True, range_values=(-5, 5)):
    inputs = [
        {"name": "x", "type": "tensor", "dtype": x_dtype, "shape": list(x_shape),
         "format": "ND", "range_values": list(range_values), "outlier_values": None,
         "length": None},
        {"name": "mode", "type": "attr", "dtype": "string", "range_values": mode},
    ]
    if opt_present:
        inputs.append({"name": "opt", "type": "tensor", "dtype": "fp16", "shape": [2, 2],
                       "format": "ND", "range_values": [0, 1]})
    return {"id": idx, "inputs": inputs}


def test_measure_statuses_and_rule4_band():
    spec = load_spec()
    cases = [_case(i, x_dtype=("fp16" if i < 4 else "fp32")) for i in range(8)]
    report = measure(spec, cases, _constraints(), n_requested=8)
    assert rule_result(report, "normal_total.v1")["status"] == "PASS"
    assert rule_result(report, "tensor_dtype.v1")["status"] == "PASS"
    assert rule_result(report, "union_type.v1")["status"] == "NOT_IMPLEMENTED"
    assert rule_result(report, "tensorlist_shape_unique.v2")["status"] == "NOT_APPLICABLE"
    assert rule_result(report, "tensor_ndim.v1")["status"] == "PASS"
    assert rule_result(report, "tensor_format.v1")["status"] == "PASS"
    # 全部 8 条 nearest → 枚举不均分
    assert rule_result(report, "enum_value_share.v1")["status"] == "GAP"


def test_rule10_not_applicable_when_no_numeric_scalar():
    """没有非枚举数值标量参数时，规则 10 归入不涉及（NOT_APPLICABLE），不是 UNVERIFIABLE。"""
    spec = load_spec()
    report = measure(spec, [_case(i) for i in range(8)], _constraints(), n_requested=8)
    rule10 = rule_result(report, "non_enum_scalar_uniqueness.v2")
    assert rule10["status"] == "NOT_APPLICABLE"
    assert "no numeric scalar" in rule10["details"]["reason"]


def test_rule10_still_unverifiable_when_declared_scalar_absent_from_cases():
    """声明了 numeric scalar 但用例里没有它：仍是无法验证（不是不涉及）。"""
    spec = load_spec()
    constraints = {
        "inputs": {"dim": {"type": "int64_t", "dtype": ["INT64"],
                           "allowed_range_value": {"value": [], "type": None}}},
        "outputs": {},
    }
    report = measure(spec, [_case(i) for i in range(2)], constraints, n_requested=2)
    rule10 = rule_result(report, "non_enum_scalar_uniqueness.v2")
    assert rule10["status"] == "UNVERIFIABLE"
    assert rule10["details"]["reason"] == "no numeric scalar values"


def _small_preferred_spec(values=(1, 2, 4)):
    """优选轴值很少的规范：N ≤ 40 就能造出规则 2/3 的容量冲突（39 个优选值要 N ≳ 66）。"""
    import dataclasses

    return dataclasses.replace(load_spec(),
                               preferred_axis_values=tuple(int(v) for v in values))


def _single_axis_cases(shapes, name="x"):
    return [{"id": i, "inputs": [{"name": name, "type": "tensor", "dtype": "fp16",
                                   "shape": list(shape)}]} for i, shape in enumerate(shapes)]


def test_rule3_capacity_conflict_makes_subject_unreachable():
    """1D 单轴同时要求 shape 互异与优选轴占比时的联合容量冲突：未达标主体记不可达。"""
    from agent.generators.atk_coverage.measure import (
        Declarations, _Ctx, _rule_shape_axis_ratio,
    )

    spec = _small_preferred_spec()
    # 直接调 rule3（轻量夹具）：不跑其余 20 条规则，避免夹具拖慢全量套件的 Z3 状态。
    cases = _single_axis_cases([[100 + i] for i in range(20)])
    decls = Declarations(_constraints(), None)
    ctx = _Ctx(spec, cases, decls, {}, set(), set(), 20, spec.tolerance, 20)
    rule = _rule_shape_axis_ratio(ctx)
    # 全部未达标行都是容量冲突 → UNREACHABLE，不再是 GAP
    assert rule["status"] == "UNREACHABLE"
    assert rule["gap_detail"] == []
    assert rule["details"]["__unreachable__"] == ["x"]
    conflict = rule["details"]["x"]["capacity_conflict"]
    assert conflict["available_preferred_values"] == 3
    assert conflict["max_preferred_hits_given_unique"] < conflict["required_preferred_hits"]


def test_rule3_capacity_conflict_multi_axis():
    """2 维容量冲突：优选值 1/2/4 的全优选形状只有 9 种，
    N=40 时规则 2 的互异要求把优选槽上限压到 57/80 < 0.8 → 不可达。"""
    from agent.generators.atk_coverage.measure import (
        Declarations, _Ctx, _rule_shape_axis_ratio,
    )

    spec = _small_preferred_spec()
    cases = [{"id": i, "inputs": [{"name": "x", "type": "tensor", "dtype": "fp16",
                                   "shape": [100 + i, 100 + i]}]} for i in range(40)]
    decls = Declarations(_constraints(), None)
    ctx = _Ctx(spec, cases, decls, {}, set(), set(), 40, spec.tolerance, 40)
    rule = _rule_shape_axis_ratio(ctx)
    assert rule["status"] == "UNREACHABLE"
    conflict = rule["details"]["x"]["capacity_conflict"]
    assert conflict["per_rank"]["2"]["all_preferred_shapes"] == 9
    assert conflict["max_preferred_hits_given_unique"] == 57
    assert conflict["required_preferred_hits"] == 64


def test_rule3_multi_axis_stays_gap_when_capacity_is_enough():
    """2 维但容量够（9 种全优选形状、N=10）：未达标仍是 GAP，不标不可达。"""
    from agent.generators.atk_coverage.measure import (
        Declarations, _Ctx, _rule_shape_axis_ratio,
    )

    spec = _small_preferred_spec()
    cases = [{"id": i, "inputs": [{"name": "x", "type": "tensor", "dtype": "fp16",
                                   "shape": [100 + i, 100 + i]}]} for i in range(10)]
    decls = Declarations(_constraints(), None)
    ctx = _Ctx(spec, cases, decls, {}, set(), set(), 10, spec.tolerance, 10)
    rule = _rule_shape_axis_ratio(ctx)
    assert rule["status"] == "GAP"
    assert "capacity_conflict" not in rule["details"]["x"]


def test_rule3_stays_gap_when_another_subject_misses():
    """还有非容量冲突的未达标主体时，规则仍是 GAP（不可达只记在 details 里）。"""
    from agent.generators.atk_coverage.measure import (
        Declarations, _Ctx, _rule_shape_axis_ratio,
    )

    spec = _small_preferred_spec()
    cases = _single_axis_cases([[100 + i] for i in range(20)])
    # y 是二维、没有优选轴值：未达标但不是容量冲突
    cases += [{"id": 20 + i, "inputs": [{"name": "y", "type": "tensor", "dtype": "fp16",
                                        "shape": [100 + i, 100 + i]}]} for i in range(20)]
    decls = Declarations(_constraints(), None)
    ctx = _Ctx(spec, cases, decls, {}, set(), set(), 40, spec.tolerance, 40)
    rule = _rule_shape_axis_ratio(ctx)
    assert rule["status"] == "GAP"
    assert rule["details"]["__unreachable__"] == ["x"]
    assert any(line.startswith("y:") for line in rule["gap_detail"])
    assert "capacity_conflict" not in rule["details"]["y"]


def test_measure_rule4_gap_when_skewed():
    spec = load_spec()
    cases = [_case(i, x_dtype=("fp16" if i < 7 else "fp32")) for i in range(8)]
    report = measure(spec, cases, _constraints(), n_requested=8)
    rule = rule_result(report, "tensor_dtype.v1")
    assert rule["status"] == "GAP"
    assert any("fp16" in line for line in rule["gap_detail"])


def test_measure_optional_and_byte_limit():
    spec = load_spec()
    cases = [_case(i, opt_present=(i < 4)) for i in range(8)]
    report = measure(spec, cases, _constraints(), n_requested=8)
    assert rule_result(report, "optional_presence.v4")["status"] == "PASS"
    assert rule_result(report, "tensorlist_byte_limit.v1")["status"] == "PASS"
    # 超限：x shape 过大（fp16: 2^31 元素 → 4 GiB，再放大到 >32 GiB）
    big = [_case(0, x_shape=(1 << 20, 1 << 20))]  # 1e12 元素 × 2B > 32GiB
    report_big = measure(spec, big, _constraints(), n_requested=1)
    assert rule_result(report_big, "tensorlist_byte_limit.v1")["status"] == "GAP"


def test_measure_normal_total_gap_when_short():
    spec = load_spec()
    cases = [_case(i) for i in range(7)]
    report = measure(spec, cases, _constraints(), n_requested=8)
    assert rule_result(report, "normal_total.v1")["status"] == "GAP"


def test_measure_list_tensor_rules():
    spec = load_spec()
    constraints = {
        "inputs": {
            "xs": {
                "type": {"value": "aclTensorList"},
                "dtype": {"value": ["FLOAT16", "FLOAT32"]},
                "dimensions": {"value": [2]},
                "format": {"value": ["ND"]},
                "is_optional": {"value": False},
                "allowed_range_value": {"value": []},
                "array_length": {"value": [1, 16]},
            }
        },
        "outputs": {},
    }
    cases = []
    for i in range(4):
        cases.append({"id": i, "inputs": [
            {"name": "xs", "type": "tensors", "dtype": ("fp16" if i < 2 else "fp32"),
             "shape": [4, 8], "format": "ND", "length": 8, "range_values": [0, 1]}]})
    report = measure(spec, cases, constraints, n_requested=4)
    assert rule_result(report, "tensorlist_dtype.v1")["status"] == "PASS"
    assert rule_result(report, "tensorlist_dtype_ratio.v1")["status"] == "PASS"
    assert rule_result(report, "tensorlist_length.v1")["status"] in ("PASS", "GAP")
    assert rule_result(report, "tensorlist_length_ratio.v1")["status"] != "NOT_APPLICABLE"


def test_rule15_is_evaluated_per_list_tensor_param():
    """规则 15：每个 list(Tensor) 参数各自算长度档覆盖，不合并。"""
    spec = load_spec()

    def _decl(array_length):
        return {
            "type": {"value": "aclTensorList"},
            "dtype": {"value": ["FLOAT16"]},
            "dimensions": {"value": [2]},
            "format": {"value": ["ND"]},
            "is_optional": {"value": False},
            "allowed_range_value": {"value": []},
            "array_length": {"value": array_length},
        }

    constraints = {"inputs": {"xs": _decl([[1, 32]]), "ys": _decl([[1, 32]])}, "outputs": {}}
    cases = []
    for i in range(8):
        cases.append({"id": i, "inputs": [
            {"name": "xs", "type": "tensors", "dtype": "fp16", "shape": [4, 8], "format": "ND",
             "length": 8 if i < 4 else 20, "range_values": [0, 1]},
            {"name": "ys", "type": "tensors", "dtype": "fp16", "shape": [4, 8], "format": "ND",
             "length": 8, "range_values": [0, 1]},
        ]})
    report = measure(spec, cases, constraints, n_requested=8)
    rule15 = rule_result(report, "tensorlist_length_ratio.v1")
    # 两个参数都支持 1–16、17–32 两类；xs 两类都出现，ys 只出现一类
    assert rule15["details"]["xs"] == {"supported": [0, 1], "hit": [0, 1], "required": 2,
                                       "supported_source": "declared"}
    assert rule15["details"]["ys"]["hit"] == [0] and rule15["details"]["ys"]["required"] == 2
    assert rule15["status"] == "GAP"
    assert rule15["gap_detail"] == ["ys: 长度档覆盖 1/2，要求 ≥ 2"]


def test_measure_rule20_element_shapes():
    spec = load_spec()
    constraints = {
        "inputs": {"xs": {
            "type": {"value": "aclTensorList"},
            "dtype": {"value": ["FLOAT16"]},
            "dimensions": {"value": [2]},
            "format": {"value": ["ND"]},
            "is_optional": {"value": False},
            "allowed_range_value": {"value": []},
            "array_length": {"value": [2, 8]},
        }},
        "outputs": {},
    }
    cases = []
    for i in range(2):
        shapes = [[4, 8], [8, 4], [16, 2], [2, 16]] if i == 0 else \
                 [[3, 5], [5, 3], [9, 2], [2, 9]]
        cases.append({"id": i, "inputs": [
            {"name": "xs", "type": "tensors", "dtype": "fp16", "shape": [4, 8],
             "format": "ND", "length": 4, "range_values": [0, 1],
             "element_shapes": shapes}]})
    report = measure(spec, cases, constraints, n_requested=2)
    rule = rule_result(report, "tensorlist_shape_unique.v2")
    assert rule["status"] == "PASS"
    assert rule["details"]["xs"]["unique"] == 8
    # 无 element_shapes → 各元素共用公共 shape，唯一率 1/4 < 0.8 → GAP
    for case in cases:
        case["inputs"][0].pop("element_shapes")
    report2 = measure(spec, cases, constraints, n_requested=2)
    assert rule_result(report2, "tensorlist_shape_unique.v2")["status"] == "GAP"


def test_measure_range_distribution_classification():
    spec = load_spec()
    constraints = _constraints()
    cases = []
    buckets = [((-0.001, 0.001), None), ((-5, 5), [0.001, 1000]), ((-5, 5), None)]
    for i in range(9):
        rv, ov = buckets[i % 3]
        c = _case(i, range_values=rv)
        c["inputs"][0]["outlier_values"] = ov
        cases.append(c)
    report = measure(spec, cases, constraints, n_requested=9)
    rule = rule_result(report, "range_distribution.v1")
    assert rule["status"] in ("PASS", "GAP")
    assert rule["details"]["observed"].get("uniform_small") == 3
    assert rule["details"]["observed"].get("outlier") == 3
    assert rule["details"]["observed"].get("uniform_medium") == 3
