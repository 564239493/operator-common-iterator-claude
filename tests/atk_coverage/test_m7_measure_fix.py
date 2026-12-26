# -*- coding: UTF-8 -*-
"""度量口径：

- 规则 21：字节数按 element_shapes 逐元素求和（生成侧与校验侧共用同一个实现）
- 规则 17/19：分母用计划可达集，没有计划时退回声明支持集
- 规则 12：分母 = 有浮点 dtype 的用例数；全 0 张量剔除；分类要按声明区间裁剪后的期望值比较
- 规则 3：容量冲突主体的未达标记不可达；规则 20：结构性跳过的参数记不可达
- 规则 5：shape=[] 不计入；规则 9：出现和缺席均分；规则 4/5/11：分母取实际出现的条目数
- 联合规划标记：规划器排不进判定带的目标照常判 GAP，明细里带 joint_locked

夹具都很小（N ≤ 10），避免拖慢整包测试里对进程内状态敏感的 Z3 用例。
"""
from __future__ import annotations

from agent.generators.atk_coverage.common import case_tensor_bytes, load_spec
from agent.generators.atk_coverage.measure import measure
from helpers import list_attr, rule_result, tensor_attr


def _constraints(**inputs):
    return {"inputs": inputs, "outputs": {}}


def _list_entry(name="xs", dtype="fp16", shape=(4, 8), length=2, **kw):
    entry = {"name": name, "type": "tensors", "dtype": dtype, "shape": list(shape),
             "format": "ND", "length": length, "range_values": [0, 1]}
    entry.update(kw)
    return entry


# ---------------------------------------------------------------------------
# 规则 21
# ---------------------------------------------------------------------------
def test_rule21_bytes_sum_element_shapes():
    spec = load_spec()
    constraints = _constraints(xs=list_attr())
    entry = _list_entry(element_shapes=[[4, 8], [1 << 20, 1 << 15]])
    case = {"id": 0, "inputs": [entry]}
    total = case_tensor_bytes(case["inputs"])
    assert total == (4 * 8 + (1 << 20) * (1 << 15)) * 2  # fp16 = 2 字节
    # 逐元素求和后超过 32 GiB（公共 shape × length 远没超）
    rule = rule_result(measure(spec, [case], constraints, n_requested=1), "tensorlist_byte_limit.v1")
    assert rule["status"] == "GAP"

    plain = {k: v for k, v in entry.items() if k != "element_shapes"}
    rule = rule_result(measure(spec, [{"id": 0, "inputs": [plain]}], constraints, n_requested=1),
                 "tensorlist_byte_limit.v1")
    assert rule["status"] == "PASS"

    # 逐元素字段里有非列表项：算不出来，按不可核对处理
    broken = dict(entry, element_shapes=[[4, 8], None])
    assert case_tensor_bytes([broken]) is None


# ---------------------------------------------------------------------------
# 规则 17 / 19
# ---------------------------------------------------------------------------
def test_rule17_denominator_is_planned_reachable():
    spec = load_spec()
    constraints = _constraints(xs=list_attr(dtype={"value": ["FLOAT16", "FLOAT32", "INT64"]}))
    cases = [{"id": i, "inputs": [_list_entry()]} for i in range(2)]
    generation = {"plan": {"targets": {"tensorlist_dtype.v1": {
        "xs": {"status": "planned", "targets": {"FLOAT16": 2}}}}}}
    rule = rule_result(measure(spec, cases, constraints, n_requested=2, generation=generation),
                 "tensorlist_dtype_ratio.v1")
    assert rule["status"] == "PASS"
    details = rule["details"]
    assert details["supported"] == ["fp16", "fp32", "int64"]
    assert details["planned_reachable"] == ["fp16"]
    assert details["hit"] == ["fp16"]
    assert details["required"] == 1
    assert details["supported_source"] == "planned_reachable"

    # 没有计划：退回声明支持集
    rule = rule_result(measure(spec, cases, constraints, n_requested=2), "tensorlist_dtype_ratio.v1")
    assert rule["status"] == "GAP"
    assert rule["details"]["supported_source"] == "declared"
    assert rule["details"]["planned_reachable"] == []
    assert rule["details"]["required"] == 3


def test_rule19_denominator_is_planned_reachable():
    spec = load_spec()
    constraints = _constraints(xs=list_attr(dimensions={"value": [1, 2, 3]}))
    shapes = [(4,), (4, 8)]
    cases = [{"id": i, "inputs": [_list_entry(shape=shapes[i])]} for i in range(2)]
    generation = {"plan": {"targets": {"tensorlist_ndim.v1": {
        "xs": {"status": "planned", "targets": {"1": 1, "2": 1}}}}}}
    rule = rule_result(measure(spec, cases, constraints, n_requested=2, generation=generation),
                 "tensorlist_ndim_ratio.v1")
    assert rule["status"] == "PASS"
    assert rule["details"]["supported"] == [1, 2, 3]
    assert rule["details"]["planned_reachable"] == [1, 2]
    assert rule["details"]["hit"] == [1, 2]
    assert rule["details"]["required"] == 2
    assert rule["details"]["supported_source"] == "planned_reachable"

    rule = rule_result(measure(spec, cases, constraints, n_requested=2), "tensorlist_ndim_ratio.v1")
    assert rule["status"] == "GAP"
    assert rule["details"]["supported_source"] == "declared"
    assert rule["details"]["required"] == 3


# ---------------------------------------------------------------------------
# 规则 12
# ---------------------------------------------------------------------------
def _float_case(idx, dtype="fp16", range_values=(-5, 5), outlier_values=None):
    return {"id": idx, "inputs": [
        {"name": "x", "type": "tensor", "dtype": dtype, "shape": [4, 8], "format": "ND",
         "range_values": range_values, "outlier_values": outlier_values}]}


def test_rule12_denominator_and_declared_clipping():
    spec = load_spec()
    constraints = _constraints(x=tensor_attr(
        allowed_range_value={"value": [[-1, 1]], "type": "range"}))
    cases = [
        _float_case(0, range_values=[-0.001, 0.001]),
        _float_case(1, range_values=[-1, 1], outlier_values=[0.001, 1000]),
        _float_case(2, range_values=[-1, 1]),
        _float_case(3, range_values={"name": "nd", "mean": [-1, 1], "std": [1, 25]}),
        _float_case(4, range_values=[0.3, 0.7]),               # 分类不了
        _float_case(5, range_values=[0, 0]),                   # 全 0：不计入任何档
        _float_case(6, range_values=0),                        # 全 0（单值）
        _float_case(7, range_values=[-5, 5]),                  # 没按声明区间裁剪 → 分类不了
        _float_case(8, dtype="int64", range_values=[-1, 1]),   # 非浮点 dtype：不进分母
        _float_case(9, range_values=[-0.001, 0.001]),
    ]
    rule = rule_result(measure(spec, cases, constraints, n_requested=10), "range_distribution.v1")
    details = rule["details"]
    assert details["denominator"] == "float_dtype_cases"
    assert details["eligible"] == 9
    assert details["full_zero"] == 2
    assert details["denominator_cases"] == 7
    assert details["classified"] == 5
    assert details["unclassified"] == 2
    assert details["observed"] == {"uniform_small": 2, "outlier": 1,
                                   "uniform_medium": 1, "normal": 1}
    # 分母 7（不是分类出的 5）：uniform_small 的带是 [0, 1]，实际 2 → GAP
    assert details["bands"]["uniform_small"] == [0, 1]
    assert rule["status"] == "GAP"


def test_rule12_not_applicable_without_float_cases():
    spec = load_spec()
    constraints = _constraints(x=tensor_attr())
    cases = [_float_case(i, dtype="int64", range_values=[-1, 1]) for i in range(4)]
    rule = rule_result(measure(spec, cases, constraints, n_requested=4), "range_distribution.v1")
    assert rule["status"] == "NOT_APPLICABLE"
    assert rule["details"]["eligible"] == 0


# ---------------------------------------------------------------------------
# 规则 20
# ---------------------------------------------------------------------------
def _rule20_cases():
    return [{"id": i, "inputs": [_list_entry("xs"), _list_entry("ys")]} for i in range(3)]


def test_rule20_structural_skips_are_unreachable():
    spec = load_spec()
    constraints = _constraints(xs=list_attr(), ys=list_attr())
    cases = _rule20_cases()
    assert rule_result(measure(spec, cases, constraints, n_requested=3),
                 "tensorlist_shape_unique.v2")["status"] == "GAP"

    gen = {"rule20": {"skipped": {"xs": "transpose_declared"}}}
    rule = rule_result(measure(spec, cases, constraints, n_requested=3, generation=gen),
                 "tensorlist_shape_unique.v2")
    assert rule["status"] == "GAP"  # ys 不是结构性 → 仍是 GAP
    assert rule["details"]["__unreachable__"] == ["xs"]
    assert rule["details"]["xs"]["unreachable_reason"] == "transpose_declared"

    gen = {"rule20": {"skipped": {"xs": "transpose_declared",
                                  "ys": "constraint_indexes_list_element"}}}
    rule = rule_result(measure(spec, cases, constraints, n_requested=3, generation=gen),
                 "tensorlist_shape_unique.v2")
    assert rule["status"] == "UNREACHABLE"
    assert rule["gap_detail"] == []

    # 非结构性原因不豁免
    gen = {"rule20": {"skipped": {"xs": "something_else"}}}
    rule = rule_result(measure(spec, cases, constraints, n_requested=3, generation=gen),
                 "tensorlist_shape_unique.v2")
    assert rule["status"] == "GAP"
    assert "__unreachable__" not in rule["details"]


# ---------------------------------------------------------------------------
# 规则 5 / 9 / 4 / 11
# ---------------------------------------------------------------------------
def test_rule5_excludes_rank0_from_denominator():
    spec = load_spec()
    constraints = _constraints(x=tensor_attr(dimensions={"value": [1, 2]}))
    shapes = [[], [], [], [], [2], [2], [2, 2], [2, 2]]
    cases = [{"id": i, "inputs": [
        {"name": "x", "type": "tensor", "dtype": "fp16", "shape": shape, "format": "ND",
         "range_values": [0, 1]}]} for i, shape in enumerate(shapes)]
    rule = rule_result(measure(spec, cases, constraints, n_requested=8), "tensor_ndim.v1")
    info = rule["details"]["x"]
    assert info["observed"] == {"1": 2, "2": 2}
    # 分母是 rank ≥ 1 的 4 条（不是 N=8）：权重 1 维 5、2 维 20 → 4×5/25、4×20/25
    assert info["targets"] == {"1": 0.8, "2": 3.2}


def _optional_cases(present_count, n=8):
    cases = []
    for i in range(n):
        inputs = []
        if i < present_count:
            inputs.append({"name": "opt", "type": "tensor", "dtype": "fp16", "shape": [2, 2],
                           "format": "ND", "range_values": [0, 1]})
        cases.append({"id": i, "inputs": inputs})
    return cases


def test_rule9_present_and_absent_both_in_band():
    spec = load_spec()
    constraints = _constraints(opt=tensor_attr(is_optional={"value": True}))
    rule = rule_result(measure(spec, _optional_cases(4), constraints, n_requested=8),
                 "optional_presence.v4")
    assert rule["status"] == "PASS"
    assert rule["details"]["opt"] == {"present": 4, "absent": 4,
                                      "bands": {"present": [3, 5], "absent": [3, 5]}}

    rule = rule_result(measure(spec, _optional_cases(8), constraints, n_requested=8),
                 "optional_presence.v4")
    assert rule["status"] == "GAP"
    assert any("缺席" in line for line in rule["gap_detail"])

    rule = rule_result(measure(spec, _optional_cases(6), constraints, n_requested=8),
                 "optional_presence.v4")
    assert rule["status"] == "GAP"
    assert any("出现" in line for line in rule["gap_detail"])


def test_rules_4_5_11_denominator_is_present_entries():
    spec = load_spec()
    constraints = _constraints(opt=tensor_attr(
        is_optional={"value": True},
        dtype={"value": ["FLOAT16", "FLOAT32"]},
        dimensions={"value": [1, 2]},
        format={"value": ["ND", "NCHW"]}))
    cases = []
    for i in range(8):
        inputs = []
        if i < 4:
            inputs.append({"name": "opt", "type": "tensor", "dtype": "fp16", "shape": [2],
                           "format": "ND", "range_values": [0, 1]})
        cases.append({"id": i, "inputs": inputs})
    report = measure(spec, cases, constraints, n_requested=8)
    # 参数只出现在 4 条里：分母是 4，不是 N=8
    assert rule_result(report, "tensor_dtype.v1")["details"]["opt"]["targets"] == {"fp16": 2.0,
                                                                            "fp32": 2.0}
    assert rule_result(report, "tensor_format.v1")["details"]["opt"]["targets"] == {"ND": 2.67,
                                                                             "NCHW": 1.33}
    assert rule_result(report, "tensor_ndim.v1")["details"]["opt"]["targets"] == {"1": 0.8, "2": 3.2}


def test_rule10_band_uses_present_count_for_optional_scalar():
    """规则 10：可选标量的判定带按实际出现条数算（规划侧同口径），不是请求的 N。"""
    spec = load_spec()
    constraints = _constraints(alpha={
        "type": {"value": "aclScalar"}, "dtype": {"value": ["INT64"]},
        "is_optional": {"value": True}, "allowed_range_value": {"value": []}})
    cases = []
    for i in range(40):
        inputs = []
        if i % 2 == 0:
            inputs.append({"name": "alpha", "type": "attr", "dtype": "int64",
                           "range_values": (1, 2, 4, 8)[(i // 2) % 4]})
        cases.append({"id": i, "inputs": inputs})
    # 计划按出现条数 20 排：每个值 5 条
    generation = {"plan": {"targets": {"non_enum_scalar_uniqueness.v2": {
        "alpha": {"status": "planned", "targets": {"1": 5, "2": 5, "4": 5, "8": 5}}}}}}
    rule = rule_result(measure(spec, cases, constraints, n_requested=40, generation=generation),
                 "non_enum_scalar_uniqueness.v2")
    assert rule["status"] == "PASS", rule["gap_detail"]
    assert rule["details"]["alpha"]["mode"] == "small_domain"
    assert rule["details"]["alpha"]["observed"] == {1.0: 5, 2.0: 5, 4.0: 5, 8.0: 5}


def test_rule14_band_uses_present_count_for_optional_list():
    """规则 14：可选 list(Tensor) 的长度档判定带按实际出现条数算，不是请求的 N。"""
    spec = load_spec()
    edges = [1, 16, 17, 32, 33, 48, 49, 64, 65, 80, 81, 96, 97, 112, 113, 128]
    constraints = _constraints(xs=list_attr(is_optional={"value": True},
                                             array_length={"value": edges}))
    lengths = ([8] * 3 + [24] * 3 + [40] * 3 + [56] * 3
               + [72] * 2 + [88] * 2 + [104] * 2 + [120] * 2)
    cases = []
    for i in range(40):
        inputs = [_list_entry(length=lengths[i // 2])] if i % 2 == 0 else []
        cases.append({"id": i, "inputs": inputs})
    rule = rule_result(measure(spec, cases, constraints, n_requested=40), "tensorlist_length.v1")
    assert rule["status"] == "PASS", rule["gap_detail"]
    assert rule["details"]["xs"]["supported"] == list(range(8))


# ---------------------------------------------------------------------------
# 规则 13 / 规则 4、5
# ---------------------------------------------------------------------------
def _enum_attr(values, type_name="aclDataType"):
    return {
        "type": {"value": type_name},
        "dtype": {"value": ["string"]},
        "is_optional": {"value": False},
        "allowed_range_value": {"value": list(values), "type": "enum"},
    }


def _enum_cases(values, name="dataType"):
    return [{"id": i, "inputs": [{"name": name, "type": "attr", "dtype": "string",
                                  "range_values": value}]}
            for i, value in enumerate(values)]


def test_rule13_compares_dtype_enum_values_by_meaning():
    """规则 13：声明写 FLOAT16、用例写 fp16 时是同一个取值，都出现、都均分就通过。"""
    spec = load_spec()
    constraints = _constraints(dataType=_enum_attr(["FLOAT16", "BFLOAT16", "INT8"]))
    cases = _enum_cases(["fp16"] * 4 + ["bf16"] * 4 + ["int8"] * 4)
    rule = rule_result(measure(spec, cases, constraints, n_requested=12), "enum_value_share.v1")
    assert rule["status"] == "PASS", rule["gap_detail"]
    assert rule["details"]["dataType"]["observed"] == {"fp16": 4, "bf16": 4, "int8": 4}
    assert "merged_spellings" not in rule["details"]["dataType"]

    # 用例里一个都没出现：仍按未出现记（另两个取值凑满 12 条，超出判定带）
    cases = _enum_cases(["fp16"] * 6 + ["int8"] * 6)
    rule = rule_result(measure(spec, cases, constraints, n_requested=12), "enum_value_share.v1")
    assert rule["status"] == "GAP"
    assert rule["gap_detail"] == [
        "dataType: FLOAT16: 实际 6，允许范围 [3, 5]",
        "dataType: BFLOAT16: 未出现",
        "dataType: INT8: 实际 6，允许范围 [3, 5]",
    ]


def test_rule13_merges_declarations_that_name_the_same_value():
    """规则 13：声明里 FLOAT 与 FLOAT32 是同一个取值，份额相加后判定。"""
    spec = load_spec()
    constraints = _constraints(dataType=_enum_attr(["FLOAT", "FLOAT32", "INT8"]))
    cases = _enum_cases(["fp32"] * 8 + ["int8"] * 4)
    rule = rule_result(measure(spec, cases, constraints, n_requested=12), "enum_value_share.v1")
    assert rule["status"] == "PASS", rule["gap_detail"]
    info = rule["details"]["dataType"]
    assert info["merged_spellings"] == {"fp32": ["FLOAT", "FLOAT32"]}
    assert info["targets"] == {"fp32": 8.0, "int8": 4.0}


def test_rule13_keeps_plain_strings_case_sensitive():
    """规则 13：不是 dtype 名字的字符串按原样比较，a 不算 A。"""
    spec = load_spec()
    constraints = _constraints(mode=_enum_attr(["A", "B"], type_name="aclInt32"))
    cases = _enum_cases(["a"] * 3 + ["B"] * 3, name="mode")
    rule = rule_result(measure(spec, cases, constraints, n_requested=6), "enum_value_share.v1")
    assert rule["status"] == "GAP"
    assert rule["gap_detail"] == ["mode: A: 未出现"]


def test_rules_4_5_not_applicable_without_tensor_params():
    """规则 4、5：算子没有 Tensor 参数时不评、不算缺口。"""
    spec = load_spec()
    constraints = _constraints(dataType=_enum_attr(["FLOAT16", "INT8"]))
    cases = _enum_cases(["fp16", "int8"])
    report = measure(spec, cases, constraints, n_requested=2)
    for rule_id in ("tensor_dtype.v1", "tensor_ndim.v1"):
        assert rule_result(report, rule_id)["status"] == "NOT_APPLICABLE"
        assert rule_result(report, rule_id)["details"]["reason"] == "no tensor params"

    # 有 Tensor 参数但没声明 dtype / 维度数：仍然无法核对
    constraints = _constraints(x=tensor_attr(dtype={"value": []}, dimensions={"value": []}))
    cases = [{"id": i, "inputs": [
        {"name": "x", "type": "tensor", "dtype": "fp16", "shape": [2], "format": "ND",
         "range_values": [0, 1]}]} for i in range(2)]
    report = measure(spec, cases, constraints, n_requested=2)
    assert rule_result(report, "tensor_dtype.v1")["status"] == "UNVERIFIABLE"
    assert rule_result(report, "tensor_ndim.v1")["status"] == "UNVERIFIABLE"


# ---------------------------------------------------------------------------
# 规则 2、3
# ---------------------------------------------------------------------------
def _tensor_case(idx, shape):
    return {"id": idx, "inputs": [
        {"name": name, "type": "tensor", "dtype": "fp16", "shape": list(shape), "format": "ND",
         "range_values": [0, 1]} for name in ("x", "y", "out")]}


def test_rules_2_3_judge_inputs_listed_as_derived():
    """规则 2、3：生成报告 plan.derived_params 里的输入张量照常评，只有输出张量豁免。"""
    spec = load_spec()
    constraints = {"inputs": {"x": tensor_attr(), "y": tensor_attr()},
                   "outputs": {"out": tensor_attr()}}
    generation = {"plan": {"derived_params": ["x", "y", "out"]}}

    # 规则 2：4 条用例形状全相同，唯一率 0.25
    cases = [_tensor_case(i, [2, 2]) for i in range(4)]
    rule = rule_result(measure(spec, cases, constraints, n_requested=4, generation=generation),
                 "shape_axis_diversity.v1")
    assert rule["status"] == "GAP"
    assert rule["gap_detail"] == ["x: 唯一率 0.25 < 0.8", "y: 唯一率 0.25 < 0.8"]
    assert rule["details"]["out"]["derived"] is True
    assert rule["details"]["x"]["derived"] is False

    # 规则 3：轴值 3 和 100 都不是优选值
    cases = [_tensor_case(i, [3, 100]) for i in range(4)]
    rule = rule_result(measure(spec, cases, constraints, n_requested=4, generation=generation),
                 "shape_axis_ratio.v1")
    assert rule["status"] == "GAP"
    assert rule["gap_detail"] == ["x: 优选轴值占比 0.00 < 0.8", "y: 优选轴值占比 0.00 < 0.8"]
    assert rule["details"]["out"]["derived"] is True


def test_rules_2_3_not_applicable_with_only_output_tensors():
    """规则 2、3：用例里只有输出张量时没有可评的主体，记不适用。"""
    spec = load_spec()
    constraints = {"inputs": {}, "outputs": {"out": tensor_attr()}}
    cases = [{"id": i, "inputs": [
        {"name": "out", "type": "tensor", "dtype": "fp16", "shape": [2, 2], "format": "ND",
         "range_values": [0, 1]}]} for i in range(4)]
    report = measure(spec, cases, constraints, n_requested=4)
    for rule_id, reason in (("shape_axis_diversity.v1", "no input tensor subjects (output tensors exempt)"),
                            ("shape_axis_ratio.v1", "no input tensor slots (output tensors exempt)")):
        assert rule_result(report, rule_id)["status"] == "NOT_APPLICABLE"
        assert rule_result(report, rule_id)["details"]["reason"] == reason


# ---------------------------------------------------------------------------
# 联合规划标记
# ---------------------------------------------------------------------------
def _locked_plan(rule_id, subject, values, bands, detail):
    entry = {
        "status": "planned",
        "targets": {str(k): v for k, v in values.items()},
        "bands": {str(k): list(v) for k, v in bands.items()},
        "extra": {"joint_locked": True, "joint_locked_detail": list(detail)},
    }
    return {"plan": {"targets": {rule_id: {subject: entry}}}}


def test_joint_locked_tensor_ndim_is_gap_with_marker():
    """规则 5：目标上有 joint_locked 标记时不当不可达，按实际值判 GAP，明细里带标记。"""
    spec = load_spec()
    constraints = _constraints(x=tensor_attr(dimensions={"value": [3, 4]}))
    cases = [{"id": i, "inputs": [{"name": "x", "type": "tensor", "dtype": "fp16",
                                   "shape": [2] * (3 if i < 3 else 4), "format": "ND",
                                   "range_values": [0, 1]}]} for i in range(10)]
    generation = _locked_plan("tensor_ndim.v1", "x", {3: 5, 4: 5}, {3: (4, 6), 4: (4, 6)},
                              ["3: 实际 3，允许范围 [4, 6]"])
    rule = rule_result(measure(spec, cases, constraints, n_requested=10, generation=generation),
                       "tensor_ndim.v1")
    assert rule["status"] == "GAP"
    assert len(rule["gap_detail"]) == 2
    assert "__unreachable__" not in rule["details"]
    assert rule["details"]["x"]["joint_locked"] is True
    assert rule["details"]["x"]["joint_locked_detail"] == ["3: 实际 3，允许范围 [4, 6]"]


def test_joint_locked_enum_is_gap_with_marker():
    """规则 13：同上；带标记但实际值都在带内时照常通过。"""
    spec = load_spec()
    constraints = _constraints(mode=_enum_attr(["rint", "floor", "round"]))
    generation = _locked_plan("enum_value_share.v1", "mode",
                              {"rint": 4, "floor": 3, "round": 3},
                              {"rint": (2, 4), "floor": (2, 4), "round": (2, 4)}, [])
    cases = _enum_cases(["rint"] * 6 + ["floor"] * 2 + ["round"] * 2, name="mode")
    rule = rule_result(measure(spec, cases, constraints, n_requested=10, generation=generation),
                       "enum_value_share.v1")
    assert rule["status"] == "GAP"
    assert len(rule["gap_detail"]) == 1
    assert "__unreachable__" not in rule["details"]
    assert rule["details"]["mode"]["joint_locked"] is True
    assert "joint_locked_detail" not in rule["details"]["mode"]

    cases = _enum_cases(["rint"] * 4 + ["floor"] * 3 + ["round"] * 3, name="mode")
    rule = rule_result(measure(spec, cases, constraints, n_requested=10, generation=generation),
                       "enum_value_share.v1")
    assert rule["status"] == "PASS", rule["gap_detail"]
    assert rule["details"]["mode"]["joint_locked"] is True
