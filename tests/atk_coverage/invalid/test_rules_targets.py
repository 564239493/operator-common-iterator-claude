# -*- coding: UTF-8 -*-
"""INVALID 规则清单与目标推导：配置、表达式拆分、参数卡规则、九类目标。"""
from __future__ import annotations

import pytest

from iv_helpers import (
    axis_effective,
    base_payload,
    constraint,
    make_effective,
    presence_effective,
    relation_effective,
    scalar_attr,
    simple_effective,
    tensor_attr,
    tensor_entry,
)


def test_config_loads_and_covers_universe():
    from agent.generators.atk_coverage.invalid.config import (
        InvalidSpecError,
        load_spec,
    )

    spec = load_spec()
    assert spec.version == "1.0"
    assert len(spec.rules) == 9
    assert [rule.code for rule in spec.rules] == [
        "E0", "E0b", "E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    assert set(spec.default_data_range) == set(spec.dtype_universe)
    assert len(spec.format_universe) == 14
    assert spec.max_rank == 16 and spec.base_pool_max == 200

    from pathlib import Path

    fixtures = Path(__file__).with_name("fixtures")
    with pytest.raises(InvalidSpecError):
        load_spec(str(fixtures / "bad_missing_range.json"))
    with pytest.raises(InvalidSpecError):
        load_spec(str(fixtures / "bad_rule_id.json"))


def test_atom_split_guards_and_predicates():
    from agent.generators.atk_coverage.invalid.rules import build_rules, parse_atoms
    from agent.generators.atk_coverage.invalid.verify import Evaluator

    effective = make_effective(
        inputs={"x": tensor_attr(optional=True), "y": tensor_attr()},
        outputs={"out": tensor_attr()},
        constraints=[
            constraint("C1", "(x is None) or (x.shape[0] > 0)", ["x"]),
            constraint("C2", "not (x.dtype == 'fp32') or (x.shape[0] > 0)", ["x"]),
            constraint("C3", "y.dtype == 'fp16' if x.dtype == 'fp16' else True", ["x", "y"]),
            constraint("C4", "y.dtype == 'fp16' if x.dtype == 'fp16' else (y.dtype == 'fp32')",
                       ["x", "y"]),
            constraint("C5", "not x.is_present or (x.shape[0] > 0)", ["x"]),
        ],
    )
    atoms = parse_atoms("(x is None) or (x.shape[0] > 0)", ["x"])
    assert atoms[0].guards == ("x is not None",)
    assert atoms[0].conclusion == "x.shape[0] > 0"
    atoms = parse_atoms("not (x.dtype == 'fp32') or (x.shape[0] > 0)", ["x"])
    assert atoms[0].guards == ("x.dtype == 'fp32'",)
    atoms = parse_atoms("A if G else True", ["x"])
    assert atoms[0].guards == ("G",) and atoms[0].conclusion == "A"
    atoms = parse_atoms("A if G else D", ["x"])
    assert atoms[0].guards == () and "A if G else D" == atoms[0].conclusion
    atoms = parse_atoms("not A or not B", ["x"])
    assert atoms[0].guards == ("A", "B") and atoms[0].conclusion == "False"

    ruleset = build_rules(effective)
    evaluator = Evaluator(ruleset)
    rule_by_id = {rule.atom.constraint_id: rule for rule in ruleset.rules
                  if rule.kind == "atom"}
    c1 = rule_by_id["C1"]
    # x 缺席：守卫不成立，规则成立、不是目标违反
    absent = base_payload(inputs=[tensor_entry("x", optional=True), tensor_entry("out")])
    absent["inputs"] = [entry for entry in absent["inputs"] if entry["name"] != "x"]
    ev = evaluator.evaluate_rules(absent)
    assert ev[c1.rule_id].holds is True and ev[c1.rule_id].violated is False
    # x 形状为 0：守卫成立、结论为假 -> 目标被违反
    zero = base_payload(inputs=[tensor_entry("x", shape=(0, 3)), tensor_entry("out")])
    ev = evaluator.evaluate_rules(zero)
    assert ev[c1.rule_id].holds is False and ev[c1.rule_id].violated is True
    # is_present 改写
    c5 = rule_by_id["C5"]
    ev = evaluator.evaluate_rules(absent)
    assert ev[c5.rule_id].holds is True
    present_zero = base_payload(inputs=[tensor_entry("x", shape=(0, 3)), tensor_entry("out")])
    ev = evaluator.evaluate_rules(present_zero)
    assert ev[c5.rule_id].violated is True
    # 带 else 分支的三元整体一个原子
    c4 = rule_by_id["C4"]
    x_fp16_y_fp32 = base_payload(inputs=[
        tensor_entry("x", dtype="fp16"), tensor_entry("y", dtype="fp32"),
        tensor_entry("out")])
    ev = evaluator.evaluate_rules(x_fp16_y_fp32)
    assert ev[c4.rule_id].holds is False
    x_fp32_y_fp16 = base_payload(inputs=[
        tensor_entry("x", dtype="fp32"), tensor_entry("y", dtype="fp16"),
        tensor_entry("out")])
    ev = evaluator.evaluate_rules(x_fp32_y_fp16)
    assert ev[c4.rule_id].holds is False
    x_fp16_y_fp16 = base_payload(inputs=[
        tensor_entry("x", dtype="fp16"), tensor_entry("y", dtype="fp16"),
        tensor_entry("out")])
    ev = evaluator.evaluate_rules(x_fp16_y_fp16)
    assert ev[c4.rule_id].holds is True


def test_card_rules_presence_and_default_ndim():
    from agent.generators.atk_coverage.invalid.rules import build_rules

    # dimensions 声明为空值（[] -> N/A）视为未声明
    effective = make_effective(
        inputs={"nodim": tensor_attr(dimensions=()),
                "opt": tensor_attr(optional=True),
                "nullonly": tensor_attr(description="仅支持 nullptr")},
        outputs={"out": tensor_attr()},
    )
    ruleset = build_rules(effective)
    assert ruleset.card_rule("nodim", "dimensions").expr == (
        "len(nodim.shape) in [1, 2, 3, 4, 5, 6, 7, 8]")
    assert ruleset.card_rule("nodim", "presence").expr == "nodim is not None"
    assert ruleset.card_rule("opt", "presence") is None
    assert ruleset.card_rule("nullonly", "presence").expr == "nullonly is None"
    assert ruleset.card_rule("nullonly", "presence").must_be_null is True


def test_targets_e1_e3_e4_e7_complements():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.targets import derive_targets

    spec = load_spec()
    effective = simple_effective()
    targets = derive_targets(effective, spec, platform="P")
    by_code = {}
    for target in targets.targets:
        by_code.setdefault(target.code, []).append(target)
    # E1: x/out 各一个，候选为全集 - 声明集合
    assert len(by_code["E1"]) == 2
    x_e1 = next(t for t in by_code["E1"] if t.param == "x")
    assert len(x_e1.slots) == len(spec.dtype_universe) - 1
    assert "fp16" not in [slot.candidate for slot in x_e1.slots]
    # E3: 声明 dims=[2] -> 1 和 3
    x_e3 = next(t for t in by_code["E3"] if t.param == "x")
    assert [(slot.candidate, slot.status) for slot in x_e3.slots] == [
        (1, "PLANNED"), (3, "PLANNED")]
    # E4: ND 的补集 13 个
    x_e4 = next(t for t in by_code["E4"] if t.param == "x")
    assert len(x_e4.slots) == 13 and "ND" not in [slot.candidate for slot in x_e4.slots]
    # E7: mode 枚举 [0,1] -> -1, 2
    e7 = by_code["E7"][0]
    assert [slot.candidate for slot in e7.slots] == [-1, 2]
    # 未声明 dimensions：0 维排除，9 维为唯一有效候选
    default_effective = make_effective(inputs={"x": tensor_attr(dimensions=())}, outputs={})
    default_targets = derive_targets(default_effective, spec, platform="P")
    e3 = next(t for t in default_targets.targets if t.code == "E3")
    assert [(slot.candidate, slot.status) for slot in e3.slots] == [
        (0, "EXCLUDED"), (9, "PLANNED")]
    assert any(item.get("reason") == "ZERO_DIM_UNSUPPORTED"
               for item in default_targets.excluded)


def test_small_enum_dtypes_come_from_spec():
    from dataclasses import replace

    from agent.generators.atk_coverage.invalid.candidates import enum_candidates
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.rules import build_rules

    spec = load_spec()
    effective = make_effective(
        inputs={"flag": scalar_attr(dtype=("INT8",), allowed=[0, 1], allowed_type="enum")},
        outputs={},
    )
    info = build_rules(effective).subjects.by_name("flag")

    full, empty = enum_candidates(info, spec)
    assert not empty
    assert {item["value"] for item in full} == set(range(-128, 128)) - {0, 1}

    narrowed, empty = enum_candidates(info, replace(spec, small_enum_dtypes=()))
    assert not empty
    assert [item["value"] for item in narrowed] == [-1, 2]


def test_relation_targets_select_e5_e6_and_operand_order():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.targets import derive_targets

    spec = load_spec()
    targets = derive_targets(relation_effective(), spec, platform="P")
    e5 = [target for target in targets.targets if target.code == "E5"]
    e6 = [target for target in targets.targets if target.code == "E6"]
    assert len(e5) == 1 and len(e6) == 1
    assert e5[0].operands == ["x", "y"]
    assert e6[0].operands == ["x", "y"]
    assert e5[0].slots[0].slot_id == "E5:expr:C1:0"
    assert e6[0].slots[0].slot_id == "E6:expr:C2:0"
    # 守卫里的 dtype/shape 关系不做目标
    effective = make_effective(
        inputs={"x": tensor_attr(), "y": tensor_attr()},
        outputs={},
        constraints=[
            constraint(
                "C3",
                "y.dtype == 'fp16' if x.dtype == 'fp16' else True",
                ["x", "y"]),
        ],
    )
    guarded = derive_targets(effective, spec, platform="P")
    assert not [t for t in guarded.targets if t.code in ("E5", "E6")]


def test_relation_operands_order_inputs_before_outputs():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.targets import derive_targets

    effective = make_effective(
        inputs={"x": tensor_attr()},
        outputs={"out": tensor_attr()},
        constraints=[constraint("C1", "out.dtype == x.dtype", ["out", "x"])],
    )
    targets = derive_targets(effective, load_spec(), platform="P")
    e5 = next(target for target in targets.targets if target.code == "E5")
    assert e5.operands == ["x", "out"]


def test_e2_targets_boundaries_negative_axis_and_all_expansion():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.targets import derive_targets

    spec = load_spec()
    targets = derive_targets(axis_effective(["x.shape[0] >= 2"]), spec, platform="P")
    e2 = [target for target in targets.targets if target.code == "E2"]
    assert len(e2) == 1
    assert e2[0].axis == 0
    assert [(slot.boundary, slot.candidate, slot.status) for slot in e2[0].slots] == [
        (1, 1, "PLANNED")]

    targets = derive_targets(axis_effective(["x.shape[-1] % 2 == 0"]), spec, platform="P")
    e2 = [target for target in targets.targets if target.code == "E2"]
    assert len(e2) == 1 and e2[0].axis == -1
    assert [slot.boundary for slot in e2[0].slots] == [1, 3]

    targets = derive_targets(
        axis_effective(["all(d > 0 for d in x.shape)"]), spec, platform="P")
    e2 = [target for target in targets.targets if target.code == "E2"]
    # 声明 dims=[2] -> 轴 0、1
    assert sorted(target.axis for target in e2) == [0, 1]
    for target in e2:
        assert [slot.boundary for slot in target.slots] == [0]

    targets = derive_targets(axis_effective(["x.shape[0] >= 0"]), spec, platform="P")
    assert not [target for target in targets.targets if target.code == "E2"]
    assert any(item.get("reason") == "TARGET_NOT_VIOLABLE"
               for item in targets.excluded)

    targets = derive_targets(axis_effective(["0 <= x.shape[0] <= 5"]), spec, platform="P")
    e2 = [target for target in targets.targets if target.code == "E2"]
    assert [(slot.boundary, slot.status) for slot in e2[0].slots] == [
        (-1, "EXCLUDED"), (6, "PLANNED")]
    assert any(item.get("reason") == "TARGET_NOT_VIOLABLE"
               for item in targets.excluded) is False


def test_e0_requires_exact_p_is_not_none_and_skips_disjunction():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.targets import derive_targets

    spec = load_spec()
    targets = derive_targets(presence_effective(), spec, platform="P")
    e0 = {target.param: target for target in targets.targets if target.code == "E0"}
    e0b = {target.param: target for target in targets.targets if target.code == "E0b"}
    assert set(e0) == {"b", "y"}
    assert set(e0b) == {"x", "out"}
    assert e0["b"].source_rule_ids == ["expr:C1"]
    assert e0["y"].extra["is_output"] is True
    assert e0b["x"].source_rule_ids == ["card:x:presence"]

    # p is not None or C 这类析取不生成 E0
    effective = presence_effective(extra_constraint=constraint(
        "C3", "b is not None or x.shape[0] > 0", ["b", "x"]))
    targets = derive_targets(effective, spec, platform="P")
    e0_params = {target.param for target in targets.targets if target.code == "E0"}
    assert "b" in e0_params  # 仍来自 C1 的精确原子
    # 去掉 C1 后，只有析取式，不应生成 E0
    effective = make_effective(
        inputs={"x": tensor_attr(), "b": tensor_attr(optional=True)},
        outputs={},
        constraints=[constraint("C1", "b is not None or x.shape[0] > 0", ["b", "x"])],
    )
    targets = derive_targets(effective, spec, platform="P")
    assert not [target for target in targets.targets if target.code == "E0"]


def test_e0b_skips_nullptr_only_required_tensor():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.targets import derive_targets

    spec = load_spec()
    targets = derive_targets(presence_effective(nullonly=True), spec, platform="P")
    e0b = {target.param for target in targets.targets if target.code == "E0b"}
    assert "nullonly" not in e0b
    assert any(item.get("param") == "nullonly"
               and item.get("reason") == "NULLPTR_ONLY"
               for item in targets.excluded)


def test_list_tensor_format_has_no_card_rule_and_no_e4_target():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases
    from agent.generators.atk_coverage.invalid.rules import build_rules
    from agent.generators.atk_coverage.invalid.targets import derive_targets

    effective = make_effective(
        inputs={
            "xs": tensor_attr(type_name="aclTensorList", dimensions=(2,)),
            "x": tensor_attr(),
        },
        outputs={"out": tensor_attr()},
    )
    ruleset = build_rules(effective)
    assert ruleset.card_rule("xs", "format") is None
    assert ruleset.card_rule("xs", "dtype") is not None
    assert ruleset.card_rule("x", "format") is not None

    targets = derive_targets(effective, load_spec(), platform="P", ruleset=ruleset)
    e4_params = {target.param for target in targets.targets if target.code == "E4"}
    assert "xs" not in e4_params
    assert {"x", "out"} <= e4_params

    bases = [
        base_payload(case_id=index, inputs=[
            tensor_entry("xs", entry_type="tensors", shape=(2, 3),
                         length=1, fmt=None),
            tensor_entry("x"),
            tensor_entry("out"),
        ], outputs="out")
        for index in range(8)
    ]
    result = generate_invalid_cases(
        effective, spec=load_spec(), platform="P",
        base_cases=bases, base_cases_source="manual", seed=42)
    assert result.base_pool.rejected == []
    assert result.cases
    # E1 仍保留 list(Tensor)
    assert any(target.code == "E1" and target.param == "xs"
               for target in result.targets.targets)


def test_e2_unsatisfiable_constraints_are_consistent():
    from agent.generators.atk_coverage.invalid.candidates import (
        constraint_violable,
        parse_axis_constraints,
    )
    from agent.generators.atk_coverage.invalid.rules import parse_atoms

    for expr in (
        "x.shape[0] < 0",
        "x.shape[0] <= -1",
        "x.shape[0] == -1",
        "x.shape[0] in [-2, -1]",
    ):
        atoms = parse_atoms(expr, ["x"])
        item = parse_axis_constraints(atoms[0].conclusion_node)[0]
        assert constraint_violable(item) is False, expr
    # 有合法基且存在违约值的约束仍应保留目标
    atoms = parse_atoms("x.shape[0] < 2", ["x"])
    item = parse_axis_constraints(atoms[0].conclusion_node)[0]
    assert constraint_violable(item) is True


def _fact_probe(ruleset, expr):
    from agent.generators.atk_coverage.invalid.rules import Rule, rule_facts

    return rule_facts(
        Rule(rule_id="probe", kind="card", expr=expr, source=""), ruleset)


def test_multi_value_membership_is_one_fact_in_any_order():
    from agent.generators.atk_coverage.invalid.rules import (
        Rule,
        build_rules,
        same_fact_exclusions,
    )

    effective = make_effective(
        inputs={"x": tensor_attr(dtype=("FLOAT16", "FLOAT32", "BFLOAT16"))},
        outputs={},
    )
    ruleset = build_rules(effective)

    forward = _fact_probe(ruleset, "x.dtype in ['FLOAT16', 'FLOAT32', 'BFLOAT16']")
    reverse = _fact_probe(ruleset, "x.dtype in ['BFLOAT16', 'FLOAT32', 'FLOAT16']")
    assert forward is not None
    assert len(forward) == 1
    assert forward == reverse
    assert forward == _fact_probe(ruleset, "x.dtype in ['FLOAT32', 'BFLOAT16', 'FLOAT16']")
    assert forward == _fact_probe(ruleset, ruleset.card_rule("x", "dtype").expr)

    excluded = same_fact_exclusions(
        ruleset.card_rule("x", "dtype"),
        [Rule(rule_id="expr:reversed", kind="card",
              expr="x.dtype in ['BFLOAT16', 'FLOAT32', 'FLOAT16']", source="")],
        ruleset)
    assert excluded == {"expr:reversed"}


def test_single_and_negated_membership_normalize_to_equality():
    from agent.generators.atk_coverage.invalid.rules import build_rules

    effective = make_effective(
        inputs={"x": tensor_attr(dtype=("FLOAT16", "FLOAT32"))},
        outputs={},
    )
    ruleset = build_rules(effective)

    assert _fact_probe(ruleset, "x.dtype in ['FLOAT16']") == _fact_probe(
        ruleset, "x.dtype == 'FLOAT16'")
    assert _fact_probe(ruleset, "x.dtype not in ['FLOAT16']") == _fact_probe(
        ruleset, "x.dtype != 'FLOAT16'")

    negated = _fact_probe(ruleset, "x.dtype not in ['FLOAT16', 'FLOAT32']")
    assert negated is not None
    assert len(negated) == 1
    assert negated == _fact_probe(ruleset, "x.dtype not in ['FLOAT32', 'FLOAT16']")
    assert negated != _fact_probe(ruleset, "x.dtype in ['FLOAT16', 'FLOAT32']")


def test_dimension_attribute_and_len_shape_are_the_same_fact():
    from agent.generators.atk_coverage.invalid.rules import build_rules

    effective = make_effective(
        inputs={"x": tensor_attr(dimensions=(2, 4))},
        outputs={},
    )
    ruleset = build_rules(effective)

    assert _fact_probe(ruleset, "x.dimension in [2, 4]") == _fact_probe(
        ruleset, "len(x.shape) in [2, 4]")
    assert _fact_probe(ruleset, "x.dimension == 4") == _fact_probe(
        ruleset, "len(x.shape) == 4")
    assert _fact_probe(ruleset, "x.dimension in [4, 2]") == _fact_probe(
        ruleset, ruleset.card_rule("x", "dimensions").expr)
