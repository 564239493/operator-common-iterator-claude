# -*- coding: UTF-8 -*-
"""求解后处理复核与撤回、规则 20 无前置条件、规则 9 均分、规则 16/18 判定带回查、
无区间整数标量、缺席参数不钉枚举。"""
from __future__ import annotations

import copy
import json
import math
from types import SimpleNamespace

from agent.generators.atk_coverage.postcheck import run_postcheck, apply_element_shapes
from agent.generators.atk_coverage.common import load_spec
from helpers import constraints, effective_rule, rule20_plan

ABS = constraints("aclnnAbs-20261031-102357-991022")


def _list_case(case_id, shape, length=3, name="xs"):
    from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig

    return CaseConfig(id=case_id, inputs=[InputCaseConfig(
        name=name, type="tensors", dtype="fp16", shape=list(shape), length=length,
        range_values=[0, 1])])


def test_rule20_runs_without_shape_constraints():
    """没有 `.shape` 约束也要做规则 20：候选只受上限和去重约束。"""
    cases = [_list_case(i, [3]) for i in range(4)]
    stats = apply_element_shapes(cases, rule20_plan([], ("xs",)))
    assert stats.get("skipped", {}) == {}
    assert stats["cases_changed"] == 4
    for case in cases:
        entry = case.inputs[0]
        assert entry.element_shapes and entry.element_shapes[0] == [3]
        assert len({tuple(s) for s in entry.element_shapes}) == 3


def test_rule20_drops_only_the_uncompilable_constraint():
    """一条表达式编译失败只剔除这一条，其它约束照常复核（不再整算子放弃）。"""
    cases = [_list_case(0, [3])]
    stats = apply_element_shapes(
        cases, rule20_plan(["all(d > 0 for d in xs.shape)", "xs.shape[0] =="], ("xs",)))
    assert stats["compile_failed"] == 1
    assert "constraint_compile_failed" not in stats.get("skipped", {})
    assert stats["cases_changed"] == 1


def _postcheck_plan(exprs):
    return SimpleNamespace(
        n=1, rows=[None], case_row=lambda case_id: case_id, assignments=[{}],
        intent_for_row=lambda row: {}, rule=SimpleNamespace(constraints_in_parameters=[]),
        model={"constraints": list(exprs)}, seed=42,
        subjects=SimpleNamespace(list_tensors=()),
        spec=load_spec(), report_dict=lambda: {})


def _pair_case():
    from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig

    return CaseConfig(id=0, inputs=[
        InputCaseConfig(name="x", type="tensor", dtype="fp32", range_values=[0, 1], shape=[3]),
        InputCaseConfig(name="y", type="tensor", dtype="fp32", range_values=[0, 1], shape=[30]),
    ])


def _run(exprs, hook):
    case = _pair_case()
    kept, report = run_postcheck(
        plan=_postcheck_plan(exprs), spec=load_spec(), model={"constraints": list(exprs)},
        cases=[case], operator_name="op", jsonl_save_path=None, json_file_name=None,
        output_dir=None, post_edit=hook)
    return kept, report


def test_post_edit_keeps_case_when_derivation_stays_consistent():
    """规则 3 改 self（3→2、100→127）→ 钩子按新 shape 重算 out → `.shape` 约束仍成立：保留改写。"""
    from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig

    case = CaseConfig(id=0, inputs=[
        InputCaseConfig(name="x", type="tensor", dtype="fp32", range_values=[0, 1], shape=[3, 100]),
        InputCaseConfig(name="y", type="tensor", dtype="fp32", range_values=[0, 1], shape=[1, 30, 100]),
    ])

    def hook(c, before):
        c.inputs[1].shape = [1] + list(c.inputs[0].shape)
        return True

    exprs = ["x.shape[0] <= 4", "len(y.shape) == len(x.shape) + 1"]
    kept, report = run_postcheck(
        plan=_postcheck_plan(exprs), spec=load_spec(), model={"constraints": list(exprs)},
        cases=[case], operator_name="op", jsonl_save_path=None, json_file_name=None,
        output_dir=None, post_edit=hook)
    assert report["rule3"]["cases_changed"] == 1
    assert report["post_edit"]["edited"] == 1 and report["post_edit"]["reverted"] == 0
    assert kept[0].inputs[0].shape == [2, 127] and kept[0].inputs[1].shape == [1, 2, 127]


def test_post_edit_reverts_case_when_reverify_fails():
    """重算派生后 `.shape` 约束不成立（判不了也算不成立）：整条撤回改写。"""
    def hook(case, before):
        case.inputs[1].shape = [case.inputs[0].shape[0] * 10]
        return True

    kept, report = _run(["x.shape[0] <= 4", "y.shape[0] == 30"], hook)
    assert report["rule3"]["cases_changed"] == 1
    assert report["post_edit"]["edited"] == 1 and report["post_edit"]["reverted"] == 1
    assert report["post_edit"]["reverify_failed"] == 1
    assert kept[0].inputs[0].shape == [3] and kept[0].inputs[1].shape == [30]


def test_post_edit_reverts_when_refresh_fails():
    """重算派生本身失败：撤回改写。"""
    kept, report = _run(["x.shape[0] <= 4"], lambda case, before: False)
    assert report["post_edit"]["refresh_failed"] == 1 and report["post_edit"]["reverted"] == 1
    assert kept[0].inputs[0].shape == [3]


def test_repair_slot_share_moves_over_band_slots():
    """规则 16/18 贪心后回查：超上限的取值挪给低于下限的取值。"""
    from agent.generators.atk_coverage.plan import SlotPlan

    plan = SlotPlan.__new__(SlotPlan)
    plan.n = 6
    # 两个取值、槽位长度 1/4/4/4/4/4：贪心把大行都给了 a
    plan.assignments = [
        {"p": {"dtype": "a"}}, {"p": {"dtype": "a"}}, {"p": {"dtype": "a"}},
        {"p": {"dtype": "a"}}, {"p": {"dtype": "a"}}, {"p": {"dtype": "b"}},
    ]
    lengths = [1, 4, 4, 4, 4, 4]
    bands = {"a": (8, 12), "b": (8, 12)}
    moved = plan._repair_slot_share(SimpleNamespace(name="p"), "dtype", ["a", "b"], lengths, bands, range(6))
    assert moved > 0
    counts = {"a": 0, "b": 0}
    for slot in range(6):
        counts[plan.assignments[slot]["p"]["dtype"]] += lengths[slot]
    assert all(bands[v][0] <= counts[v] <= bands[v][1] for v in counts), counts


def test_int_scalar_without_bounds_uses_dtype_full_range():
    """没有声明区间的整数标量按 dtype 全范围取。"""
    from agent.generators.atk_coverage.generate import CoverageCaseGenerate

    info = SimpleNamespace(is_numeric_scalar=True, allowed_type=None, allowed_values=(),
                           dtype_values=("int32",))
    plan = SimpleNamespace(subjects=SimpleNamespace(by_name=lambda name: info))
    cg = CoverageCaseGenerate(operator_name="op", params_role={}, slot_plan=plan, spec=load_spec())
    values = {cg._sample_unique_scalar("x", "int32") for _ in range(20)}
    assert len(values) > 1
    assert all(isinstance(v, int) and -(2 ** 31) <= v <= 2 ** 31 - 1 for v in values)


def test_enum_pins_skip_absent_optional_param():
    """缺席的可选参数不钉枚举值。"""
    from agent.generators.atk_coverage.generate import _with_plan_pins

    rule = SimpleNamespace(
        constraints_in_parameters=[],
        model_copy=lambda update: SimpleNamespace(constraints_in_parameters=update["constraints_in_parameters"]))
    info = SimpleNamespace(is_tensor=False, is_list_tensor=False, is_scalar=True)
    subjects = SimpleNamespace(by_name=lambda name: info)
    pinned = _with_plan_pins(rule, {"mode": {"range_value": "rint", "is_present": False}}, subjects)
    assert pinned is rule
    pinned = _with_plan_pins(rule, {"mode": {"range_value": "rint", "is_present": True}}, subjects)
    assert pinned is not rule and len(pinned.constraints_in_parameters) == 1


def test_forced_rank_pins():
    """只认“必然成立”的维度数钉死：合取取交集、条件表达式两支都钉死取并集。"""
    from agent.generators.atk_coverage.generate import _forced_rank_pins

    assert _forced_rank_pins("alpha.shape == [1]") == {"alpha": {1}}
    assert _forced_rank_pins("len(x.shape) == 4") == {"x": {4}}
    assert _forced_rank_pins("4 == len(x.shape)") == {"x": {4}}
    assert _forced_rank_pins("x.dimension == 3") == {"x": {3}}
    assert _forced_rank_pins("len(x.shape) == 4 and all(d > 0 for d in x.shape)") == {"x": {4}}
    assert _forced_rank_pins("(len(x.shape) == 4) if (c > 0) else (len(x.shape) == 1)") == {"x": {1, 4}}
    # 只在一个分支里出现：另一支可能取别的值，不算钉死
    assert _forced_rank_pins("(len(x.shape) == 4) if (c > 0) else True") == {}
    assert _forced_rank_pins("len(x.shape) == 4 or len(x.shape) == 3") == {}
    assert _forced_rank_pins("all(len(t.shape) == 4 for t in tensors)") == {}
    assert _forced_rank_pins("x.shape == [a, 2]") == {}
    # 同一支里自相矛盾
    assert _forced_rank_pins("len(x.shape) == 4 and len(x.shape) == 5") is None
    assert _forced_rank_pins("这不是 Python 表达式 ===") == {}


def test_pinned_dimension_narrows_model_domain():
    """Foreach：alpha.shape == [1] → 维度数域收窄成 [1]；x1Ref/x2 没有钉死，保持 1..8。"""
    from agent.generators.atk_coverage.generate import build_rule_model, ensure_support_constraints
    from agent.generators.atk_coverage.common import build_subject_index
    from agent.generators.atk_coverage.plan import SlotPlan

    effective = effective_rule(constraints("aclnnForeachAddListInplace-20261104-171314-039906"))
    ensure_support_constraints(effective)
    pins: list = []
    spec = load_spec()
    model = build_rule_model(effective, spec=spec, pins=pins)
    plan = SlotPlan(spec, effective, model, build_subject_index(effective, model), n=40, seed=42)
    assert model["parameters"]["alpha"]["dimension"] == [1]
    assert model["parameters"]["x1Ref"]["dimension"] == list(range(0, 9))
    applied = {item["param"]: item for item in pins if item.get("applied")}
    assert set(applied) == {"alpha"} and applied["alpha"]["domain"] == [1]
    # 规则 15 逐参数记计划：x1Ref / x2 各自支持 8 个长度类，要求各 ≥ 7 类
    for name in ("x1Ref", "x2"):
        target = plan.targets["tensorlist_length_ratio.v1"][name]
        assert target.status == "planned"
        assert target.extra["supported_buckets"] == list(range(8))
        assert target.extra["required"] == 7
        assert sum(target.values.values()) == plan.n


def test_joint_extract_implications():
    """跨列联合规划：只认结构清楚的蕴含关系（合取、条件表达式两支、not(C) or Q）。"""
    from agent.generators.atk_coverage import plan

    facts, imps = plan.extract(
        ["not(dstType.range_value in [40, 41]) or (scaleAlg.range_value == 0)"])
    assert imps == [(("scalar_in", "dstType", (40, 41)), ("pin_scalar", "scaleAlg", (0,)))]

    facts, imps = plan.extract(
        ['(yOut.dtype == "FLOAT8_E5M2") if (dstType.range_value == 35) else True'])
    assert imps == [(("scalar_eq", "dstType", 35), ("pin_dtype", "yOut", ("FLOAT8_E5M2",)))]

    facts, imps = plan.extract(
        ['not(inputLayout.range_value == "BNSD") or (len(query.shape) == 4)'])
    assert imps == [(("scalar_eq", "inputLayout", "BNSD"), ("pin_rank", "query", (4,)))]

    # 条件本身是维度关系：两个分支各给一种关系，取并集
    facts, imps = plan.extract([
        "(scale.shape[:-1] == x.shape[:-2] and scale.shape[-1] == x.shape[-1]) "
        "if (len(scale.shape) == len(x.shape) - 1) else "
        "(scale.shape[:-2] == x.shape[:-2] and scale.shape[-2] == 1 "
        "and scale.shape[-1] == x.shape[-1])"])
    assert facts == [("rank_rel", "scale", "x", (-1, 0))] and imps == []

    # 末轴相等不是维度关系；只在一个分支里出现的不算钉死
    assert plan.extract(["scale.shape[-1] == x.shape[-1]"]) == ([], [])
    assert plan.extract(["(len(x.shape) == 4) if (c > 0) else True"]) == ([], [])

    facts, _ = plan.extract([
        "blocksize.range_value % 32 == 0 and blocksize.range_value != 0 "
        "and blocksize.range_value <= 1024"])
    assert ("scalar_filter", "blocksize", "Mod", 32) in facts
    assert ("scalar_filter", "blocksize", "LtE", 1024) in facts


def test_joint_replan_on_dmx_plan():
    """DynamicMxQuant N=200：dstType 驱动 scaleAlg / roundModeOptional / yOut.dtype。"""
    from collections import Counter

    from agent.generators.atk_coverage.generate import build_rule_model, ensure_support_constraints
    from agent.generators.atk_coverage.common import build_subject_index
    from agent.generators.atk_coverage.plan import SlotPlan

    effective = effective_rule(constraints("aclnnDynamicMxQuant-20261210-031735-481975"))
    ensure_support_constraints(effective)
    spec = load_spec()
    model = build_rule_model(effective, spec=spec)
    plan = SlotPlan(spec, effective, model, build_subject_index(effective, model), n=200, seed=42)

    # scaleAlg=1 只能配 dstType∈{35,36}：两边配额都保住
    assert Counter(plan.assignments[s]["scaleAlg"]["range_value"] for s in range(200)) == {0: 100, 1: 100}
    # roundModeOptional：dstType∈{35,36} 强制 rint（100 条），驱动列配额固定时排不进带：
    # 不标不可达，目标上留标记，校验器照常判 GAP
    locked = plan.targets["enum_value_share.v1"]["roundModeOptional"]
    assert locked.status == "planned" and locked.extra.get("joint_locked") is True
    assert locked.extra.get("joint_locked_detail")
    assert not [e for e in plan.unreachable if e["subject"] == "roundModeOptional"]
    dtype_by_dst = {35: "FLOAT8_E5M2", 36: "FLOAT8_E4M3FN", 40: "FLOAT4_E2M1", 41: "FLOAT4_E1M2"}
    for s in range(200):
        asg = plan.assignments[s]
        assert asg["yOut"]["dtype"] == dtype_by_dst[asg["dstType"]["range_value"]]
        assert asg["blocksize"]["range_value"] in (32, 128, 1024)
        assert -asg["x"]["dimension"] <= asg["axis"]["range_value"] <= asg["x"]["dimension"] - 1
    # axis 域在 x 为 1 维时为空 → x 不排 1 维
    assert 1 not in model["parameters"]["x"]["dimension"]


def test_plan_pins_cover_dimension_and_scalar_values():
    """计划钉：每个张量的维度数、枚举/有限小域标量的取值；缺席的可选参数和连续域标量不钉。"""
    from agent.generators.atk_coverage.generate import _with_plan_pins

    rule = SimpleNamespace(
        constraints_in_parameters=[],
        model_copy=lambda update: SimpleNamespace(
            constraints_in_parameters=update["constraints_in_parameters"]))

    def _info(is_tensor=False, is_list_tensor=False, is_scalar=False, is_string=False):
        return SimpleNamespace(is_tensor=is_tensor, is_list_tensor=is_list_tensor,
                               is_scalar=is_scalar, is_string=is_string)

    infos = {
        "x": _info(is_tensor=True),
        "tensors": _info(is_list_tensor=True),
        "mode": _info(is_scalar=True, is_string=True),
        "axis": _info(is_scalar=True),
        "lr": _info(is_scalar=True),
        "opt": _info(is_scalar=True),
    }
    subjects = SimpleNamespace(by_name=lambda name: infos.get(name))
    assignments = {
        "x": {"dimension": 4}, "tensors": {"dimension": 2}, "mode": {"range_value": "rint"},
        "axis": {"range_value": 1}, "lr": {}, "opt": {"range_value": 5, "is_present": False},
    }
    pinned = _with_plan_pins(rule, assignments, subjects)
    assert [c.expr for c in pinned.constraints_in_parameters] == [
        "len(x.shape) == 4", "len(tensors.shape) == 2",
        "mode.range_value == 'rint'", "axis.range_value == 1",
    ]


def test_rule9_equal_split_and_quotas_on_present_slots(tmp_path):
    """规则 9：可选输入出现/缺席均分；它的 dtype/ndim 配额只按出现的槽位排。"""
    from agent.generators.atk_coverage.generate import build_rule_model, ensure_support_constraints
    from agent.generators.atk_coverage.common import build_subject_index
    from agent.generators.atk_coverage.plan import SlotPlan

    doc = json.loads(ABS.read_text(encoding="utf-8"))
    platform = next(iter(doc["inputs"]["self"]))
    optional = copy.deepcopy(doc["inputs"]["self"][platform])
    optional["is_optional"] = {"value": True, "src_text": "可选", "type": None}
    doc["inputs"]["selfOpt"] = {platform: optional}
    path = tmp_path / "constraints.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    effective = effective_rule(path)
    ensure_support_constraints(effective)
    spec = load_spec()
    model = build_rule_model(effective, spec=spec)
    subjects = build_subject_index(effective, model)
    n = 40
    plan = SlotPlan(spec, effective, model, subjects, n=n, seed=42)

    present = plan._present_slots["selfOpt"]
    assert len(present) == math.ceil(n / 2)
    flags = [plan.assignments[s]["selfOpt"]["is_present"] for s in range(n)]
    assert sum(flags) == len(present)
    target9 = plan.targets["optional_presence.v4"]["selfOpt"]
    assert target9.values[True] == len(present) and target9.values[False] == n - len(present)
    assert target9.bands[True] == target9.bands[False]
    # dtype 配额只排出现的槽位：目标之和 = 出现条数
    target4 = plan.targets["tensor_dtype.v1"]["selfOpt"]
    assert sum(target4.values.values()) == len(present)
    for slot in range(n):
        asg = plan.assignments[slot]["selfOpt"]
        assert ("dtype" in asg) == bool(asg["is_present"])


def test_joint_none_or_fact():
    """`X is None or X.range_value in [...]`：X 只能是 None 或这几个值。"""
    from agent.generators.atk_coverage import plan

    expr = ('(roundModeOptional is None or roundModeOptional.range_value in ["rint", "floor", "round"])'
            ' if (dstType.range_value in [40, 41])'
            ' else (roundModeOptional is None or roundModeOptional.range_value == "rint")')
    _, imps = plan.extract([expr])
    assert imps == [
        (("scalar_in", "dstType", (40, 41)),
         ("pin_scalar_or_none", "roundModeOptional", ("rint", "floor", "round"))),
        (("not", ("scalar_in", "dstType", (40, 41))),
         ("pin_scalar_or_none", "roundModeOptional", ("rint",))),
    ]
    allowed = plan.allowed_sets(
        2, [{"dstType": {"range_value": 40}}, {"dstType": {"range_value": 35}}],
        [], imps, lambda v: str(v).upper())
    assert allowed[("roundModeOptional", "range_value")] == {
        0: {"rint", "floor", "round", None}, 1: {"rint", None}}
    # 只在 dstType 排了值的槽位上生效
    assert plan.allowed_sets(1, [{"dstType": {}}], [], imps,
                                   lambda v: str(v).upper()) == {}


def test_joint_condition_unknown_when_driver_not_planned():
    """驱动参数不在计划里（列表、连续域标量）时条件判不了，整条不用。"""
    from agent.generators.atk_coverage import plan

    cond = ("scalar_eq", "mropeSection", (16, 24, 24))
    assert plan.eval_condition(cond, {}) is None
    assert plan.eval_condition(cond, {"mropeSection": {}}) is None
    assert plan.eval_condition(cond, {"mropeSection": {"range_value": None}}) is None
    assert plan.eval_condition(("not", cond), {"mropeSection": {}}) is None
    assert plan.eval_condition(cond, {"mropeSection": {"range_value": [16, 24, 24]}}) is True
    assert plan.eval_condition(("dtype_eq", "x", "FLOAT32"), {"x": {}}) is None
    assert plan.eval_condition(("dtype_eq", "x", "FLOAT32"), {"x": {"dtype": "float32"}}) is True


def test_repair_sequence_for_slots_fixes_both_sides():
    """联合规划回查：偏低和偏高的取值都在允许集内挪回判定带。"""
    from agent.generators.atk_coverage.plan import SlotPlan

    plan = SlotPlan.__new__(SlotPlan)
    # 10 个槽位：1 排了 5 个（上限 3），2 排了 3 个，4 排了 2 个（下限 3）
    sequence = [1, 1, 1, 1, 1, 2, 2, 2, 4, 4]
    bands = {1: (1, 3), 2: (2, 4), 4: (2, 3)}
    # 槽位 0、1 只允许 {1, 2}；其余槽位三个值都行
    slot_allowed = {0: {1, 2}, 1: {1, 2}}
    repaired = plan._repair_sequence_for_slots(sequence, slot_allowed, [1, 2, 4], bands)
    from collections import Counter

    counts = Counter(repaired)
    assert all(bands[v][0] <= counts[v] <= bands[v][1] for v in bands), counts
    assert repaired[0] in slot_allowed[0] and repaired[1] in slot_allowed[1]
    # 允许集锁死时挪不动：原样返回
    locked = plan._repair_sequence_for_slots(sequence, {i: {v} for i, v in enumerate(sequence)},
                                             [1, 2, 4], bands)
    assert locked == sequence


def test_plan_pins_skip_rank_implied_tensor_with_unplanned_driver():
    """维度数由未排值的驱动参数决定时，这个张量不钉维度数。"""
    from agent.generators.atk_coverage.generate import _with_plan_pins

    expr = ("(len(positions.shape) == 2) if (mropeSection.range_value == [16, 24, 24])"
            " else (len(positions.shape) == 1)")
    rule = SimpleNamespace(
        constraints_in_parameters=[SimpleNamespace(expr=expr)],
        model_copy=lambda update: SimpleNamespace(
            constraints_in_parameters=update["constraints_in_parameters"]))

    def _info(is_tensor=False, is_scalar=False):
        return SimpleNamespace(is_tensor=is_tensor, is_list_tensor=False, is_scalar=is_scalar,
                               is_string=False)

    infos = {"positions": _info(is_tensor=True), "queryIn": _info(is_tensor=True),
             "mode": _info(is_scalar=True)}
    subjects = SimpleNamespace(by_name=lambda name: infos.get(name))

    # mropeSection 是列表，不在计划里 → positions 不钉（原有的那条约束原样保留）
    pinned = _with_plan_pins(rule, {"positions": {"dimension": 2}, "queryIn": {"dimension": 4}},
                             subjects)
    assert [c.expr for c in pinned.constraints_in_parameters] == [expr, "len(queryIn.shape) == 4"]
    # 驱动值在计划里 → 照常钉
    pinned = _with_plan_pins(
        rule, {"positions": {"dimension": 2}, "mropeSection": {"range_value": [16, 24, 24]}},
        subjects)
    assert [c.expr for c in pinned.constraints_in_parameters] == [expr, "len(positions.shape) == 2"]


def test_outlier_values_only_on_float_tensors_in_slot():
    """规则 12 的 outlier 档只写给这个槽位里 dtype 是浮点的张量；整数张量不带。"""
    from agent.generators.atk_coverage.generate import _make_inputs, CoverageCaseGenerate
    from agent.generators.atk_coverage.common import is_float_dtype

    spec = load_spec()

    def _info(dtype_values):
        return SimpleNamespace(is_tensor=True, is_list_tensor=False, atk_type="tensor",
                               dtype_values=dtype_values, is_optional=False,
                               dimension_values=(2,), allowed_values=(),
                               is_numeric_scalar=False, allowed_type=None)

    infos = {"x": _info(("FLOAT32", "INT32")), "y": _info(("INT32",))}
    plan = SimpleNamespace(
        spec=spec, seed=42, axis_constraints={}, used_shapes={},
        model={"parameters": {"x": {"range_value": ["Typical"]},
                              "y": {"range_value": ["Typical"]}}},
        assignments=[{"x": {"dtype": "FLOAT32", "dimension": 2},
                      "y": {"dtype": "INT32", "dimension": 2}}],
        subjects=SimpleNamespace(by_name=lambda name: infos.get(name)),
        intent_for_row=lambda slot: {"distribution": "outlier", "float_params": ["x", "y"]},
    )
    cg = CoverageCaseGenerate(operator_name="op",
                              params_role={"x": "role_data_generic", "y": "role_data_generic"},
                              slot_plan=plan, spec=spec)
    inputs = _make_inputs(0, plan, cg, ["x", "y"])
    by_name = {entry.name: entry for entry in inputs}
    assert is_float_dtype(by_name["x"].dtype) is True
    assert is_float_dtype(by_name["y"].dtype) is False
    assert by_name["x"].outlier_values == [0.001, 1000.0]
    assert by_name["y"].outlier_values is None


def test_joint_replan_evaluates_a_follower_by_its_owner():
    """IncreFlashAttentionV3 N=10：key 的维度数跟 value 走，但受 inputLayout 约束的是 key。

    跟随者按主参数（value）的目标和单位评：元素槽位 200 / 344，带 [217, 327]，排不进带
    只在 value 的目标上留标记；key 保持 follows，不再按用例数自建带。
    """
    from agent.generators.atk_coverage.common import build_subject_index
    from agent.generators.atk_coverage.generate import build_rule_model, ensure_support_constraints
    from agent.generators.atk_coverage.plan import SlotPlan

    effective = effective_rule(constraints("aclnnIncreFlashAttentionV3-20261117-042517-230761"))
    ensure_support_constraints(effective)
    spec = load_spec()
    model = build_rule_model(effective, spec=spec)
    plan = SlotPlan(spec, effective, model, build_subject_index(effective, model), n=10, seed=42)

    assert plan.follows[("key", "dimension")][0] == "value"
    targets = plan.targets["tensorlist_ndim.v1"]
    assert targets["key"].status == "follows"
    # 跟随者的目标也按元素槽位：与校验报告里的 272 / [217, 327] 一致
    assert targets["key"].values == {3: 272, 4: 272}
    assert targets["key"].bands == {3: (217, 327), 4: (217, 327)}
    value = targets["value"]
    assert value.status == "planned" and value.extra.get("joint_locked") is True
    assert value.extra["joint_locked_detail"] == ["3: 实际 200，允许范围 [217, 327]",
                                                  "4: 实际 344，允许范围 [217, 327]"]
    assert not [e for e in plan.unreachable if e.get("joint_locked")]
    # 计划值满足蕴含：BSH → 3 维，BNSD / BSND → 4 维
    for slot in range(10):
        dim = 3 if plan.assignments[slot]["inputLayout"]["range_value"] == "BSH" else 4
        assert plan.assignments[slot]["key"]["dimension"] == dim
        assert plan.assignments[slot]["value"]["dimension"] == dim


def test_repair_sequence_moves_the_smallest_unit_first():
    """带单位的回查：先挪单位小的槽位，最不容易把接收方顶出上限。"""
    from agent.generators.atk_coverage.plan import SlotPlan

    plan = SlotPlan.__new__(SlotPlan)  # 这个方法只用入参，不需要建完整计划
    allowed = {0: {3, 4}, 1: {3, 4}, 2: {3, 4}, 3: {3, 4}}
    assert plan._repair_sequence_for_slots([3, 3, 3, 4], allowed, [3, 4],
                                           {3: (2, 2), 4: (2, 2)}, sizes=[8, 8, 1, 1]) == [3, 3, 4, 4]
    # 不带单位：按槽位顺序挪第一个
    assert plan._repair_sequence_for_slots([3, 3, 3, 4], allowed, [3, 4],
                                           {3: (2, 2), 4: (2, 2)}) == [4, 3, 3, 4]


def _synthetic_effective(inputs, exprs):
    """在 Abs 的约束文件上换掉参数和约束，建 effective rule（联合规划的边界用例用）。"""
    from agent.generators.common_utils.data_handle_utils import DataHandleUtil
    from agent.generators.operator_handle_main import _build_constraint_data

    raw = json.loads(constraints("aclnnAbs-20261031-102357-991022").read_text(encoding="utf-8"))
    platform = raw["product_support"][0]
    raw["inputs"] = {name: {platform: decl} for name, decl in inputs.items()}
    raw["outputs"] = {}
    raw["constraints_in_parameters"] = {platform: [
        {"id": f"C-{i + 1:03d}", "expr_type": "custom", "expr": expr,
         "relation_params": [], "src_text": expr, "src_txt_line": [1]}
        for i, expr in enumerate(exprs)]}
    rule = _build_constraint_data(raw)
    assert rule is not None
    result = DataHandleUtil.select_effective_parameters(rule, target_platform=platform)
    assert result is not None
    return result


def _tensor_decl(dtype, dimensions):
    return {"description": "", "type": {"value": "aclTensor", "src_text": ""},
            "format": {"value": ["ND"], "src_text": ""},
            "is_optional": {"value": False, "src_text": ""},
            "is_support_discontinuous": {"value": False, "src_text": ""},
            "is_operator_param": {"value": True, "src_text": ""},
            "array_length": {"value": [], "src_text": "", "type": None},
            "dtype": {"value": list(dtype), "src_text": ""},
            "dimensions": {"value": list(dimensions), "src_text": ""},
            "allowed_range_value": {"value": [], "src_text": "", "type": None}}


def _enum_scalar(values):
    decl = _tensor_decl(["INT64"], [])
    decl["type"] = {"value": "int64_t", "src_text": ""}
    decl["format"] = {"value": "N/A", "src_text": ""}
    decl["allowed_range_value"] = {"value": list(values), "src_text": "", "type": "enum"}
    return decl


def _synthetic_plan(inputs, exprs, n):
    from agent.generators.atk_coverage.common import build_subject_index
    from agent.generators.atk_coverage.generate import build_rule_model, ensure_support_constraints
    from agent.generators.atk_coverage.plan import SlotPlan

    effective = _synthetic_effective(inputs, exprs)
    ensure_support_constraints(effective)
    spec = load_spec()
    model = build_rule_model(effective, spec=spec)
    return SlotPlan(spec, effective, model, build_subject_index(effective, model), n=n, seed=42)


def test_joint_replan_keeps_the_owner_target_of_a_conditional_follower():
    """条件等式的跟随者（b.dtype 跟 a.dtype）成为受控列：按自己的目标评，不动主参数的目标。"""
    plan = _synthetic_plan(
        {"a": _tensor_decl(["FLOAT16", "BFLOAT16"], [2]),
         "b": _tensor_decl(["FLOAT16", "BFLOAT16"], [2]),
         "flag": _enum_scalar([0])},
        ['(a.dtype == b.dtype) if (a.dtype == "FLOAT16") else True',
         'not(flag.range_value == 0) or (b.dtype == "FLOAT16")'],
        n=12)

    assert plan.follows[("b", "dtype")] == ("a", 0, True)
    targets = plan.targets["tensor_dtype.v1"]
    owner = targets["a"]
    assert owner.status == "planned"
    assert set(owner.values) == {"FLOAT16", "BFLOAT16"}
    assert "joint_replanned" not in owner.extra and "joint_locked" not in owner.extra
    follower = targets["b"]
    assert follower.status == "follows"
    assert follower.values == {"FLOAT16": 12}
    assert follower.extra.get("joint_replanned") is True
    assert not [e for e in plan.unreachable if e.get("joint_locked")]
    assert all(plan.assignments[s]["b"]["dtype"] == "FLOAT16" for s in range(12))


def test_joint_replan_marks_an_offset_follower_on_its_own_target():
    """带偏移的跟随者（y 的维度数 = x 的维度数 + 1）排不进带：标记留在自己的 follows 目标上。

    x 自己受 flag 约束（flag=0 时 2 维），第一轮把 x 的 2 维排到 6 条；第二轮 y 跟着变成
    3 维 6 条，超出 y 自己目标的带 [3, 5]。
    """
    plan = _synthetic_plan(
        {"x": _tensor_decl(["FLOAT16"], [2, 3, 4]),
         "y": _tensor_decl(["FLOAT16"], [3, 4, 5]),
         "flag": _enum_scalar([0, 1])},
        ["y.dimension == x.dimension + 1",
         "not(flag.range_value == 0) or (len(x.shape) == 2)"],
        n=12)

    assert plan.follows[("y", "dimension")][:2] == ("x", 1)
    targets = plan.targets["tensor_ndim.v1"]
    assert targets["x"].status == "planned"
    assert targets["x"].extra.get("joint_locked") is True
    follower = targets["y"]
    assert follower.status == "follows"
    assert follower.extra.get("follows") == "x"
    assert follower.extra.get("joint_locked") is True
    assert follower.extra["joint_locked_detail"] == ["3: 实际 6，允许范围 [3, 5]"]
    assert not [e for e in plan.unreachable if e.get("joint_locked")]
    for slot in range(12):
        assert plan.assignments[slot]["y"]["dimension"] == plan.assignments[slot]["x"]["dimension"] + 1
