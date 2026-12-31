# -*- coding: UTF-8 -*-
"""build_rule_model 与组合生成器 model 的逐项对照、length/range 域、求解前不变量、枚举 pin。
"""
from __future__ import annotations

import copy
import json

import pytest

from helpers import constraints, effective_rule

OPS = {
    "aclnnAbs": constraints("aclnnAbs-20261031-102357-991022"),
    "aclnnResize": constraints("aclnnResize-20261218-011609-806043"),
    "aclnnEinsum": constraints("aclnnEinsum-20261104-041035-791110"),
    "aclnnCat": constraints("aclnnCat-20261031-175901-138105"),
    "aclnnForeachAddListInplace": constraints("aclnnForeachAddListInplace-20261104-171314-039906"),
    "aclnnDynamicMxQuant": constraints("aclnnDynamicMxQuant-20261210-031735-481975"),
}
CHUNKCAT = constraints("aclnnChunkCat-20261028-121336-268041")
EXPAND = constraints("aclnnExpand-20261218-022956-821375")
ADAMW = constraints("aclnnApplyAdamWQuant-20261029-100310-567981")


def _direct_model(path):
    from agent.generators.atk_coverage.generate import build_rule_model, ensure_support_constraints
    from agent.generators.atk_coverage.common import load_spec

    effective = effective_rule(path)
    ensure_support_constraints(effective)
    model = build_rule_model(effective, spec=load_spec())
    return effective, model


@pytest.mark.parametrize("op", sorted(OPS))
def test_build_rule_model_matches_legacy_model(op):
    """dtype/dimension/format/length/range_value/is_present 域与约束全文逐项等于
    CombinationInputGenerate 的 model（Abs 等 6 个代表算子）。"""
    from agent.generators.operator_param_combine.generate_combination_input.combination_input_generate import (
        CombinationInputGenerate,
    )

    old_effective = effective_rule(OPS[op])
    old_model = CombinationInputGenerate(operator_rule_data=old_effective).generate_combination_input_data()
    _new_effective, new_model = _direct_model(OPS[op])

    assert set(new_model["parameters"]) == set(old_model["parameters"])
    pinned_params = set()
    for name in old_model["parameters"]:
        new_params = dict(new_model["parameters"][name])
        old_params = dict(old_model["parameters"][name])
        if new_params.get("dimension") != old_params.get("dimension"):
            # 被约束钉死的维度数（`x.shape == [1]`、`len(x.shape) == 4`）在建模时提前收窄，
            # 规划器只排可行的维度数 —— 这一列允许是严格子集。
            assert set(new_params.get("dimension") or []) < set(old_params.get("dimension") or []), (
                f"{op}.{name} 意外的 dimension 域差异: old={old_params.get('dimension')} "
                f"new={new_params.get('dimension')}")
            new_params.pop("dimension", None)
            old_params.pop("dimension", None)
            pinned_params.add(name)
        if new_params.get("length") != old_params.get("length"):
            # 未声明长度的列表按规则 14 的 8 个长度桶取桶中点，不夹到项目上限 1..8 ——
            # 这一列允许不同，其余列仍须逐项相等。
            assert old_params.get("length") in ([], list(range(1, 9))), (
                f"{op}.{name} 意外的 length 域差异: old={old_params.get('length')} "
                f"new={new_params.get('length')}")
            new_params.pop("length", None)
            old_params.pop("length", None)
        assert new_params == old_params, (
            f"{op}.{name} domain diff:\n new={new_model['parameters'][name]}\n old={old_model['parameters'][name]}")
    # 钉死收窄放在组合阶段约束生成之后，约束集合应完全一致
    assert new_model["constraints"] == old_model["constraints"]


def _rule14_bucket_midpoints():
    from agent.generators.atk_coverage.common import load_spec

    buckets = load_spec().rule("tensorlist_length.v1").buckets or ()
    return sorted({(int(lo) + int(hi)) // 2 for lo, hi in buckets if int(lo) <= int(hi)})


def test_length_domain_fallback_covers_empty_domains():
    """list tensor / attrs 的 length 域从约束或规则默认补齐，且约束在补域之后再生成。"""
    _eff, cat = _direct_model(OPS["aclnnCat"])
    assert cat["parameters"]["tensors"]["length"] == [2]
    assert "tensors.length == 2" in cat["constraints"]

    # 未声明长度：按规则 14 的 8 个长度桶取桶中点，不夹到 1..8
    midpoints = _rule14_bucket_midpoints()
    assert midpoints[0] > 1 and midpoints[-1] > 8
    _eff, foreach = _direct_model(OPS["aclnnForeachAddListInplace"])
    assert foreach["parameters"]["x1Ref"]["length"] == midpoints
    assert foreach["parameters"]["x2"]["length"] == midpoints
    assert "x1Ref.length == x2.length" in foreach["constraints"]

    # 无 len 约束的 ChunkCat：同样落到规则默认的桶中点
    _eff, chunkcat = _direct_model(CHUNKCAT)
    assert chunkcat["parameters"]["tensors"]["length"] == midpoints

    # attrs 也参与 length 推导：aclnnExpand.size 由 len(size)==3 得到 [3]
    _eff, expand = _direct_model(EXPAND)
    assert expand["parameters"]["size"]["length"] == [3]
    assert "size.length == 3" in expand["constraints"]

    # 声明的 array_length（[[4,4]]）→ [4]，且生成 scales.length == self.dimension
    _eff, resize = _direct_model(OPS["aclnnResize"])
    assert resize["parameters"]["scales"]["length"] == [4]
    assert "scales.length == self.dimension" in resize["constraints"]


def test_scalar_and_range_defaults_are_rebuilt():
    """非 float tensor 的 range profile、bool、string、标量默认域。"""
    from agent.generators.data_definition.constants import ParamModelConfig

    _eff, dmx = _direct_model(OPS["aclnnDynamicMxQuant"])
    # 非 tensor 整型标量：默认域是 SHAPE_DIM_VALUES（不是空域）
    assert dmx["parameters"]["axis"]["range_value"] == ParamModelConfig.SHAPE_DIM_VALUES
    assert dmx["parameters"]["blocksize"]["range_value"] == ParamModelConfig.SHAPE_DIM_VALUES
    # 依赖轴/块大小的约束因此能保留在组合阶段
    assert any("blocksize.range_value % 32 == 0" in expr for expr in dmx["constraints"])

    _eff, cat = _direct_model(OPS["aclnnCat"])
    assert cat["parameters"]["dim"]["range_value"] == ParamModelConfig.SHAPE_DIM_VALUES

    _eff, resize = _direct_model(OPS["aclnnResize"])
    # range 型 allowed_range_value=[1e-6,1000] → 正浮点 profile
    assert resize["parameters"]["scales"]["range_value"] == ["Typical", "PosNormal", "One", "SubNormal"]

    _eff, abs_model = _direct_model(OPS["aclnnAbs"])
    # bool tensor 的类型域并入 True/False
    assert True in abs_model["parameters"]["self"]["range_value"]
    assert False in abs_model["parameters"]["self"]["range_value"]


def _abs_direct_case():
    from agent.generators.atk_coverage.generate import run_direct_generation
    from agent.generators.atk_coverage.common import load_spec

    effective = effective_rule(OPS["aclnnAbs"])
    cases, _plan, model, report = run_direct_generation(effective, spec=load_spec(), n=2, seed=42)
    assert report["route_b"]["slot_errors"] == 0
    return effective, cases[0], model


def test_validate_solve_inputs_accepts_direct_case():
    from agent.generators.atk_coverage.generate import _combinations_from_case, validate_solve_inputs

    effective, case, model = _abs_direct_case()
    combos = _combinations_from_case(case, effective)
    validate_solve_inputs(case, effective, combos, model)  # 不抛异常即通过


def test_validate_solve_inputs_rejects_broken_invariants():
    from agent.generators.atk_coverage.generate import _combinations_from_case, validate_solve_inputs

    effective, case, model = _abs_direct_case()
    combos = _combinations_from_case(case, effective)
    input_names = [entry.name for entry in case.inputs]
    assert "self" in input_names and "out" in input_names

    # 1) 输出占位缺失
    bad = copy.deepcopy(case)
    bad.inputs = [entry for entry in bad.inputs if entry.name != "out"]
    with pytest.raises(ValueError, match="output placeholder 'out' missing"):
        validate_solve_inputs(bad, effective, _combinations_from_case(bad, effective), model)

    # 2) 必选输入缺席
    bad = copy.deepcopy(case)
    bad.inputs = [entry for entry in bad.inputs if entry.name != "self"]
    with pytest.raises(ValueError, match="required input 'self' missing"):
        validate_solve_inputs(bad, effective, _combinations_from_case(bad, effective), model)

    # 3) 组合条目 is_present 与 case.inputs 不一致
    bad_combos = dict(combos)
    bad_combos["self"] = combos["self"].model_copy(update={"is_present": False})
    with pytest.raises(ValueError, match="present case param 'self' missing or not present"):
        validate_solve_inputs(case, effective, bad_combos, model)

    bad_combos = dict(combos)
    bad_combos["ghost"] = combos["self"].model_copy(
        update={"param_name": "ghost", "is_present": True})
    with pytest.raises(ValueError, match="marks 'ghost' present but it is not in case.inputs"):
        validate_solve_inputs(case, effective, bad_combos, model)

    # 4) domain 缺 dtype 列表
    bad_model = copy.deepcopy(model)
    bad_model["parameters"].pop("self")
    with pytest.raises(ValueError, match="domain dtype list missing for case param 'self'"):
        validate_solve_inputs(case, effective, combos, bad_model)

    # 5) dtype 为空 / tensor 缺 shape list
    bad = copy.deepcopy(case)
    next(entry for entry in bad.inputs if entry.name == "self").dtype = ""
    with pytest.raises(ValueError, match="has empty dtype"):
        validate_solve_inputs(bad, effective, combos, model)

    bad = copy.deepcopy(case)
    next(entry for entry in bad.inputs if entry.name == "self").shape = None
    with pytest.raises(ValueError, match="has no shape list"):
        validate_solve_inputs(bad, effective, combos, model)


def test_string_enum_pins_are_wired():
    """字符串枚举：SlotPlan 排多个值；_with_plan_pins 按槽位加硬钉（Resize.mode）。"""
    from agent.generators.atk_coverage.generate import _with_plan_pins
    from agent.generators.atk_coverage.common import build_subject_index, load_spec
    from agent.generators.atk_coverage.plan import SlotPlan

    effective, model = _direct_model(OPS["aclnnResize"])
    subjects = build_subject_index(effective, model)
    plan = SlotPlan(load_spec(), effective, model, subjects, n=20, seed=42)
    planned = {plan.assignments[slot]["mode"]["range_value"] for slot in range(plan.n)}
    assert planned == {"nearest", "bilinear"}
    for value in planned:
        pinned = _with_plan_pins(effective, {"mode": {"range_value": value}}, subjects)
        exprs = [item.expr for item in pinned.constraints_in_parameters]
        assert f"mode.range_value == {value!r}" in exprs


def test_drift_and_intent_ledgers_are_active():
    """postcheck 的锚定漂移必须真实生效（行号落在计划范围内才核对）。"""
    from agent.generators.atk_coverage.generate import run_direct_generation
    from agent.generators.atk_coverage.common import load_spec

    effective = effective_rule(OPS["aclnnForeachAddListInplace"])
    cases, plan, _model, report = run_direct_generation(
        effective, spec=load_spec(), n=5, seed=42)
    assert len(cases) == 5
    assert report["route_b"]["slot_errors"] == 0
    # alpha.shape == [1] 在建模时就收窄成 1 维，规划与求解一致 → 没有漂移
    assert report["anchor_drift"] == []
    # 锚定记录本身要真实生效：把计划里 alpha 的维度锚定改成 2，再跑一次后处理，必须记出漂移
    from agent.generators.atk_coverage.postcheck import run_postcheck

    plan.assignments[0]["alpha"]["dimension"] = 2
    _kept, report2 = run_postcheck(
        plan=plan, spec=load_spec(), model=_model, cases=cases,
        operator_name="aclnnForeachAddListInplace", jsonl_save_path=None,
        json_file_name=None, output_dir=None)
    assert [(d["param"], d["attr"], d["expected"], d["actual"])
            for d in report2["anchor_drift"]] == [("alpha", "dimension", 2, 1)]


def test_correct_case_failure_is_backfilled_by_next_slot(monkeypatch):
    """补位：某槽位 correct_case 失败（如 Z3 超时）时，用下一个槽位补上，仍凑满 N。"""
    from agent.generators.atk_coverage import generate
    from agent.generators.atk_coverage.generate import CoverageOperatorCaseGenerator
    from agent.generators.atk_coverage.common import load_spec

    original = CoverageOperatorCaseGenerator.correct_case
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            # 每个槽位先带计划钉求解、失败再回退一次；两次都失败才算槽位失败
            return False, kwargs.get("case")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CoverageOperatorCaseGenerator, "correct_case", flaky)
    effective = effective_rule(OPS["aclnnAbs"])
    cases, plan, _model, report = generate.run_direct_generation(
        effective, spec=load_spec(), n=3, seed=42)
    assert len(cases) == 3, "失败槽位必须由下一个槽位补位，不能少用例"
    assert [c.id for c in cases] == [0, 1, 2]
    assert report["route_b"]["slot_errors"] == 1
    assert report["route_b"]["failed_slots"] == 1
    assert report["route_b"]["pin_fallbacks"] == 1
    # 失败后按“下一个槽位”轮转：case0←slot1, case1←slot2, case2←slot0
    assert [plan.case_row(i) for i in range(3)] == [1, 2, 0]
    assert report["route_b"]["substitutions"] == 3
    assert report["route_b"]["attempts"] == 4
    assert report["route_b"]["cases_missing"] == 0


def test_plan_pin_failure_falls_back_to_unpinned_solve(monkeypatch):
    """计划钉（维度数、标量取值）与文档约束冲突时，同一槽位回退到不带钉的求解，不丢用例。"""
    from agent.generators.atk_coverage import generate
    from agent.generators.atk_coverage.generate import CoverageOperatorCaseGenerator
    from agent.generators.atk_coverage.common import load_spec

    original = CoverageOperatorCaseGenerator.correct_case
    calls = {"n": 0, "rules": []}

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        rule = kwargs.get("operator_rule_instance")
        calls["rules"].append(len(getattr(rule, "constraints_in_parameters", []) or []))
        if calls["n"] == 1:
            return False, kwargs.get("case")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CoverageOperatorCaseGenerator, "correct_case", flaky)
    effective = effective_rule(OPS["aclnnAbs"])
    cases, plan, _model, report = generate.run_direct_generation(
        effective, spec=load_spec(), n=3, seed=42)
    assert len(cases) == 3
    assert report["route_b"]["slot_errors"] == 0
    assert report["route_b"]["failed_slots"] == 0
    assert report["route_b"]["pin_fallbacks"] == 1
    assert report["route_b"]["substitutions"] == 0
    assert [plan.case_row(i) for i in range(3)] == [0, 1, 2]
    # 第一次带钉（约束条数更多），第二次回退到原始约束
    assert calls["rules"][1] < calls["rules"][0]


def test_repeat_attrs_initial_values_are_not_null():
    """aclnnRepeat.repeats（aclIntArray，无 allowed_range_value）初值必须非 None，Z3 才会回写。"""
    from agent.generators.atk_coverage.generate import run_direct_generation
    from agent.generators.atk_coverage.common import load_spec

    repeat = constraints("aclnnRepeat-20261118-105448-579702")
    effective = effective_rule(repeat)
    cases, _plan, model, report = run_direct_generation(
        effective, spec=load_spec(), n=3, seed=42)
    assert report["route_b"]["slot_errors"] == 0
    assert model["parameters"]["repeats"]["length"] == [1, 4, 8]
    assert model["parameters"]["repeats"]["range_value"] == [1, 2, 4, 8, 32, 128, 1024]
    for case in cases:
        entry = next(entry for entry in case.inputs if entry.name == "repeats")
        assert entry.range_values is not None, "repeats 取值没回写（初值 None 导致）"
        assert entry.length in {1, 4, 8}


def test_pick_domain_initial_is_seeded_and_isolated():
    """无锚定 attrs 初值：按 (seed, column, slot, name) 可复现，且不动 plan.rng 状态。"""
    import random as _random
    from types import SimpleNamespace

    from agent.generators.atk_coverage.generate import _pick_domain_initial

    rng = _random.Random(1)
    state = rng.getstate()
    plan = SimpleNamespace(
        seed=42,
        rng=rng,
        model={"parameters": {"repeats": {"length": [1, 4, 8], "range_value": [1, 2, 4]}}},
    )
    length = _pick_domain_initial(plan, 3, "repeats", "length")
    assert length in (1, 4, 8)
    assert length == _pick_domain_initial(plan, 3, "repeats", "length")
    assert _pick_domain_initial(plan, 0, "missing", "length") is None
    assert rng.getstate() == state, "初值抽样必须用独立 RNG，不能扰动 plan.rng"


def _direct_plan(path: Path, n: int = 10):
    """组装 direct 的 SlotPlan / runner（不跑 Z3），供输入级回归用例复用。"""
    from agent.generators.atk_coverage.generate import (
        probe_feasible,
        build_rule_model,
        ensure_support_constraints,
        CoverageOperatorCaseGenerator,
    )
    from agent.generators.atk_coverage.common import (
        build_subject_index,
        extract_static_axis_constraints,
        load_spec,
    )
    from agent.generators.atk_coverage.plan import SlotPlan
    from agent.generators.operator_param_combine.combination_generator_main import (
        PairwiseParamCombinationGenerator,
    )
    from agent.generators.operator_param_combine.combination_result_generator.engine import build_constraint

    effective = effective_rule(path)
    ensure_support_constraints(effective)
    spec = load_spec()
    model = build_rule_model(effective, spec=spec)
    subjects = build_subject_index(effective, model)
    axis = extract_static_axis_constraints(effective.constraints_in_parameters or [])
    config = PairwiseParamCombinationGenerator.load_config(model)
    constraint = build_constraint(tuple(model.get("constraints") or []), list(config.parameters.keys()))
    feasible = probe_feasible(model, config, constraint, subjects, seed=42)
    feasible = {k: v for k, v in (feasible or {}).items() if v} or None
    plan = SlotPlan(spec, effective, model, subjects, n=n, seed=42,
                    axis_constraints=axis, feasible=feasible or {})
    return plan, CoverageOperatorCaseGenerator(plan, seed=42), model


def test_continuous_numeric_scalars_get_materialized_values():
    """连续域数值标量不能再以 [0,1] 列表/profile 名进 Z3（否则 lr 全 0.0、eps 全 1.0）。"""
    from agent.generators.atk_coverage.generate import _make_inputs

    plan, runner, model = _direct_plan(ADAMW, n=10)
    cg = runner.CASE_GENERATE_CLS(operator_name="aclnnApplyAdamWQuant",
                                  params_role=runner.get_params_roles("aclnnApplyAdamWQuant"))
    names = ("lr", "beta1", "beta2", "weightDecay", "eps", "gnormScale")
    seen = {name: set() for name in names}
    for slot in (0, 1, 2, 3):
        entries = {e.name: e for e in _make_inputs(slot, plan, cg, list(model["parameters"]))}
        for name in names:
            rv = entries[name].range_values
            assert isinstance(rv, (int, float)) and not isinstance(rv, bool), (
                f"slot {slot} {name} range_values 仍是 {rv!r}")
            seen[name].add(float(rv))
    assert all(len(v) > 1 for v in seen.values()), seen


def test_tensor_range_values_are_present_for_non_float_tensors():
    """非浮点张量必须从模型 range_value 域选到具体范围，不能是 None/布尔。"""
    from agent.generators.atk_coverage.generate import _make_inputs

    plan, runner, model = _direct_plan(OPS["aclnnAbs"], n=10)
    cg = runner.CASE_GENERATE_CLS(operator_name="aclnnAbs",
                                  params_role=runner.get_params_roles("aclnnAbs"))
    param_order = list(model["parameters"])
    non_float = 0
    for slot in range(10):
        for entry in _make_inputs(slot, plan, cg, param_order):
            if entry.type not in ("tensor", "tensors"):
                continue
            assert entry.range_values is not None, f"slot {slot} {entry.name} {entry.dtype} range_values=None"
            assert not isinstance(entry.range_values, bool), (
                f"slot {slot} {entry.name} {entry.dtype} range_values={entry.range_values!r}")
            if str(entry.dtype).lower().startswith(("int", "uint")):
                non_float += 1
    assert non_float > 0, "Abs n=10 应覆盖到整数张量槽位"


def test_element_shapes_survives_serialize_as_any():
    """CaseConfig 默认按声明基类序列化会丢子类 element_shapes，serialize_as_any 才保留。"""
    from agent.generators.atk_common_utils.case_config import CaseConfig
    from agent.generators.atk_coverage.common import CoverageInputCaseConfig

    entry = CoverageInputCaseConfig(name="tensors", type="tensors", dtype="fp16",
                                    shape=[2, 3], range_values=[-1, 1], length=2)
    entry.element_shapes = [[2, 3], [5, 7]]
    case = CaseConfig(name="op", inputs=[[entry]])
    assert "element_shapes" not in case.model_dump_json()
    dumped = json.loads(case.model_dump_json(serialize_as_any=True))
    assert dumped["inputs"][0][0]["element_shapes"] == [[2, 3], [5, 7]]


def test_list_length_lower_bound_and_min_filter():
    """Repeat：len(repeats) >= len(self.shape) 要给长度初值加下界。"""
    from types import SimpleNamespace

    from agent.generators.atk_coverage.generate import (
        _list_length_lower_bound, _pick_domain_initial,
    )

    plan = SimpleNamespace(
        seed=42,
        rule=SimpleNamespace(constraints_in_parameters=[
            SimpleNamespace(expr="len(repeats) >= len(self.shape)")]),
        assignments=[{"self": {"dimension": 5}}, {"self": {"dimension": 2}}],
        model={"parameters": {"repeats": {"length": [1, 4, 8]}}},
    )
    assert _list_length_lower_bound(plan, 0, "repeats") == 5
    assert _list_length_lower_bound(plan, 1, "repeats") == 2
    assert _pick_domain_initial(plan, 0, "repeats", "length", min_value=5) == 8
    assert _pick_domain_initial(plan, 1, "repeats", "length", min_value=2) in (4, 8)


def test_slot_allowed_by_shape_interval():
    """Cat：dim 逐槽位允许值由 [-D, D-1] 过滤；缩窄槽位先拿合法值。"""
    from types import SimpleNamespace

    from agent.generators.atk_coverage.plan import SlotPlan

    fake = SimpleNamespace(
        n=2,
        rule=SimpleNamespace(constraints_in_parameters=[
            SimpleNamespace(expr="-len(tensors.shape) <= dim.range_value <= len(tensors.shape) - 1")]),
        assignments=[{"tensors": {"dimension": 2}}, {"tensors": {"dimension": 5}}],
    )
    fake._interval_dependents = lambda param: SlotPlan._interval_dependents(fake, param)
    allowed = SlotPlan._slot_allowed_by_shape_interval(fake, SimpleNamespace(name="dim"), [1, 2, 4])
    assert allowed == {0: {1}, 1: {1, 2, 4}}
    seq = SlotPlan._reorder_sequence_for_slots(fake, [1, 1, 2, 2, 4, 4], allowed, [1, 2, 4])
    # 槽位 0（tensors 2 维）只能拿 1；其余槽位按剩余配额补齐，每个取值的目标数不变
    assert seq[0] == 1
    assert sorted(seq) == [1, 1, 2, 2, 4, 4]
    # 某个槽位没有允许值时不卡住其它槽位：按剩余配额给
    seq2 = SlotPlan._reorder_sequence_for_slots(
        fake, [1, 1, 2, 2, 4, 4], {0: set(), 1: {4}}, [1, 2, 4])
    assert seq2[1] == 4 and sorted(seq2) == [1, 1, 2, 2, 4, 4]


def test_measure_numeric_scalar_excludes_mixed_bool_dtype():
    """校验侧与生成侧同口径：dtype 集含 bool/string 时不算纯数值标量。"""
    from agent.generators.atk_coverage.common import is_numeric_dtype

    assert is_numeric_dtype(["fp32"]) is True
    assert is_numeric_dtype(["double", "bool"]) is False
    assert is_numeric_dtype(["int64", "string"]) is False


def test_finite_int_scalar_sampler_without_replacement():
    """有限整数标量域按槽位无放回发牌（而不是 randint 有放回）。"""
    import random
    from types import SimpleNamespace

    from agent.generators.atk_coverage.generate import CoverageCaseGenerate

    cg = object.__new__(CoverageCaseGenerate)
    cg._coverage_rng = random.Random(1)
    cg._unique_int_decks = {}
    info = SimpleNamespace(allowed_type="range", allowed_values=([0, 4],))
    cg._slot_plan = SimpleNamespace(subjects=SimpleNamespace(by_name=lambda name: info))
    first = [cg._sample_unique_scalar("k", "int64") for _ in range(5)]
    assert set(first) == {0, 1, 2, 3, 4}
    second = [cg._sample_unique_scalar("k", "int64") for _ in range(5)]
    assert set(second) == {0, 1, 2, 3, 4}


def test_unsigned_dtype_range_profile_excludes_neg_min():
    """uint8 等无符号张量：Neg/Min 裁回都是 0 → 排除，保留 Zero/Pos/One/Max。"""
    from types import SimpleNamespace

    from agent.generators.atk_coverage.generate import _pick_tensor_range_profile

    planes = {"x": {"range_value": ["Pos", "Neg", "Zero", "One", "Max", "Min"]}}
    plan = SimpleNamespace(seed=42, model={"parameters": planes})
    unsigned = {str(_pick_tensor_range_profile(plan, s, "x", "tensor", "uint8"))
                for s in range(120)}
    assert unsigned == {"Pos", "Zero", "One", "Max"}
    signed = {str(_pick_tensor_range_profile(plan, s, "x", "tensor", "int8"))
              for s in range(120)}
    assert {"Neg", "Min"} <= signed
