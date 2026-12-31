# -*- coding: UTF-8 -*-
"""INVALID 复查、生成编排与独立校验：可构造性、同事实排除、逐类生成、基准池、校验器。"""
from __future__ import annotations

import pytest

from iv_helpers import (
    axis_bases,
    axis_effective,
    base_payload,
    build_scenario,
    constraint,
    make_effective,
    presence_bases,
    presence_effective,
    relation_bases,
    relation_effective,
    scalar_attr,
    scalar_entry,
    simple_bases,
    simple_effective,
    tensor_attr,
    tensor_entry,
)


def test_constructibility_and_byte_limit():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.verify import (
        constructibility_problems,
        tensor_bytes,
    )

    spec = load_spec()
    good = base_payload(inputs=[tensor_entry("x", shape=(0, 3))])
    assert constructibility_problems(good, spec.max_rank) == []
    bad_rank = base_payload(inputs=[tensor_entry("x", shape=(1,) * 17)])
    assert constructibility_problems(bad_rank, spec.max_rank)
    bad_dim = base_payload(inputs=[tensor_entry("x", shape=(-1, 3))])
    assert constructibility_problems(bad_dim, spec.max_rank)
    huge = base_payload(inputs=[tensor_entry("x", shape=(65536, 65536))])
    assert constructibility_problems(huge, spec.max_rank)
    bad_scalar = base_payload(inputs=[scalar_entry("m", dtype="int8", value=200)])
    assert constructibility_problems(bad_scalar, spec.max_rank)
    good_scalar = base_payload(inputs=[scalar_entry("m", dtype="int8", value=100)])
    assert constructibility_problems(good_scalar, spec.max_rank) == []
    assert tensor_bytes(base_payload(inputs=[tensor_entry("x", shape=(2, 3))])) == 12


def test_malformed_shape_is_reported_not_raised():
    from types import SimpleNamespace

    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.rules import build_rules
    from agent.generators.atk_coverage.invalid.verify import (
        Evaluator,
        constructibility_problems,
        review_candidate,
    )

    spec = load_spec()
    effective = make_effective(inputs={"x": tensor_attr()}, outputs={})
    ruleset = build_rules(effective)
    evaluator = Evaluator(ruleset)
    target = SimpleNamespace(source_rule_ids=[], guards=[])
    for bad_shape in (("abc", 3), (None, 3), (2.5, 3), (True, 3)):
        payload = base_payload(inputs=[tensor_entry("x", shape=bad_shape)])
        problems = constructibility_problems(payload, spec.max_rank)
        assert problems, bad_shape
        review = review_candidate(target, payload, evaluator, ruleset, spec)
        assert review.passed is False
        assert review.constructible


def test_dtype_limits_follow_project_table():
    from agent.generators.atk_coverage.invalid.verify import (
        dtype_limits,
        value_representable,
    )

    assert dtype_limits("float6_e2m3", "attr") == (-7.5, 7.5)
    assert dtype_limits("float4_e1m2", "attr") == (-3.5, 3.5)
    assert dtype_limits("float8_e8m0", "attr") == (-1.70e38, 1.70e38)
    assert value_representable(7.5, "float6_e2m3", "attr") is True
    assert value_representable(7.75, "float6_e2m3", "attr") is False
    assert value_representable(3.25, "float4_e1m2", "attr") is True
    assert value_representable(3.75, "float4_e1m2", "attr") is False
    assert dtype_limits("int8", "attr") == (-128, 127)
    assert dtype_limits("bool", "attr") is None
    assert dtype_limits("string", "attr") is None
    assert value_representable(1.5, "int32", "attr") is False
    assert value_representable(100, "int8", "attr") is True


def test_unevaluable_guard_is_not_treated_as_guard_not_held():
    from types import SimpleNamespace

    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import (
        REASON_GUARD_UNEVALUABLE,
        REASON_WHEN_NOT_HELD,
        _InvalidGenerator,
    )
    from agent.generators.atk_coverage.invalid.rules import build_rules
    from agent.generators.atk_coverage.invalid.targets import TargetSet
    from agent.generators.atk_coverage.invalid.verify import Evaluator, review_candidate

    spec = load_spec()
    effective = make_effective(
        inputs={"x": tensor_attr(), "b": tensor_attr(optional=True)},
        outputs={},
        constraints=[constraint(
            "C1", "x.shape[0] > 0 if b.dtype == 'fp16' else True", ["x", "b"])],
    )
    ruleset = build_rules(effective)
    evaluator = Evaluator(ruleset)
    source = ruleset.rule("expr:C1")
    assert source.atom.guards == ("b.dtype == 'fp16'",)
    target = SimpleNamespace(source_rule_ids=[source.rule_id], guards=list(source.atom.guards))

    # b 缺席：守卫里的 b.dtype 取不到，守卫无法求值
    payload = base_payload(inputs=[tensor_entry("x", shape=(2, 3))], outputs="")
    review = review_candidate(target, payload, evaluator, ruleset, spec)
    assert review.guard_held is False
    assert review.guard_unevaluable == ["b.dtype == 'fp16'"]
    assert review.passed is False

    generator = _InvalidGenerator(
        effective, spec, ruleset,
        TargetSet(spec.version, spec.sha256, "P", "commercial", "synthetic"),
        evaluator)
    attempt = generator._attempt(None, review)
    assert attempt["status"] == "GUARD_UNEVALUABLE"
    assert attempt["guard_unevaluable"] == ["b.dtype == 'fp16'"]
    for code in ("E7", "E2"):
        reason = generator._failure_reason(review, SimpleNamespace(code=code))
        assert reason == REASON_GUARD_UNEVALUABLE
        assert reason != REASON_WHEN_NOT_HELD

    # b 在场且守卫为假：守卫可求值，不算无法求值
    held_false = base_payload(inputs=[
        tensor_entry("x", shape=(2, 3)),
        tensor_entry("b", dtype="fp32"),
    ], outputs="")
    review = review_candidate(target, held_false, evaluator, ruleset, spec)
    assert review.guard_held is False
    assert review.guard_unevaluable == []
    assert generator._attempt(None, review)["status"] != "GUARD_UNEVALUABLE"
    for code in ("E7", "E2"):
        assert generator._failure_reason(
            review, SimpleNamespace(code=code)) != REASON_GUARD_UNEVALUABLE


def test_string_enum_candidate_stays_outside_allowed_values():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    effective = make_effective(
        inputs={
            "x": tensor_attr(),
            "name": scalar_attr(dtype=("STRING",), allowed=["a", "a_invalid"],
                                allowed_type="enum"),
            "other": scalar_attr(dtype=("STRING",), allowed=["a", "b"],
                                 allowed_type="enum"),
        },
        outputs={},
    )
    bases = [
        base_payload(case_id=index, inputs=[
            tensor_entry("x"),
            scalar_entry("name", dtype="string", value="a"),
            scalar_entry("other", dtype="string", value="a"),
        ], outputs="")
        for index in range(8)
    ]
    result = generate_invalid_cases(
        effective, spec=spec, platform="P", base_cases=bases,
        base_cases_source="manual", seed=42)
    e7 = {target.param: target for target in result.targets.targets
          if target.code == "E7"}
    assert e7["name"].status == "HIT", e7["name"].reason
    assert e7["other"].status == "HIT", e7["other"].reason
    by_target = {case["invalid"]["target_id"]: case for case in result.cases}
    assert by_target[e7["name"].target_id]["invalid"]["candidate"] == "a_invalid_invalid"
    assert by_target[e7["other"].target_id]["invalid"]["candidate"] == "a_invalid"


def test_base_cases_source_accepts_jsonl_and_wrapped_object(tmp_path):
    import json

    from agent.generators.atk_coverage.invalid.base_pool import payloads_from_source

    cases = [
        base_payload(case_id=index, inputs=[tensor_entry("x")], outputs="")
        for index in range(3)
    ]
    array_path = tmp_path / "cases.json"
    array_path.write_text(json.dumps(cases), encoding="utf-8")
    wrapped_path = tmp_path / "wrapped.json"
    wrapped_path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    jsonl_path = tmp_path / "cases.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(case) for case in cases) + "\n", encoding="utf-8")
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    (single_dir / "cases.jsonl").write_text(json.dumps(cases[0]), encoding="utf-8")
    two_dir = tmp_path / "two"
    two_dir.mkdir()
    (two_dir / "a.jsonl").write_text(json.dumps(cases[0]), encoding="utf-8")
    (two_dir / "b.jsonl").write_text(json.dumps(cases[1]), encoding="utf-8")

    for path in (array_path, wrapped_path, jsonl_path):
        assert [item["id"] for item in payloads_from_source(path)] == [0, 1, 2]
    assert [item["id"] for item in payloads_from_source(single_dir)] == [0]
    with pytest.raises(ValueError):
        payloads_from_source(two_dir)
    # 内存里传入的对象仍按原口径处理
    assert [item["id"] for item in payloads_from_source(cases)] == [0, 1, 2]
    assert [item["id"] for item in payloads_from_source(cases[0])] == [0]


def test_same_fact_duplicate_rule_is_not_collateral():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    effective = make_effective(
        inputs={
            "x": tensor_attr(dtype=("FLOAT16", "FLOAT32")),
            "mode": scalar_attr(allowed=[0, 1], allowed_type="enum"),
        },
        outputs={},
        constraints=[constraint(
            "C1", "x.dtype in ['FLOAT16', 'FLOAT32']", ["x"])],
    )
    bases = [
        base_payload(case_id=index, inputs=[
            tensor_entry("x", dtype="fp16"),
            scalar_entry("mode", value=0),
        ], outputs="")
        for index in range(8)
    ]
    result = generate_invalid_cases(
        effective, spec=spec, platform="P", base_cases=bases,
        base_cases_source="manual", seed=42)
    e1 = next(target for target in result.targets.targets
              if target.code == "E1" and target.param == "x")
    assert e1.status == "HIT", e1.reason
    # 归一化后的同事实表达式不应出现在任何用例的连带证据里
    assert all("expr:C1" not in case["invalid"]["unevaluable"]
               for case in result.cases
               if case["invalid"]["target_id"] == e1.target_id)


def test_reversed_dtype_list_in_constraint_is_not_collateral():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    effective = make_effective(
        inputs={"x": tensor_attr(dtype=("FLOAT16", "FLOAT32"))},
        outputs={},
        constraints=[constraint("C1", "x.dtype in ['FLOAT32', 'FLOAT16']", ["x"])],
    )
    bases = [
        base_payload(case_id=index, inputs=[
            tensor_entry("x", dtype="fp16"),
        ], outputs="")
        for index in range(8)
    ]
    result = generate_invalid_cases(
        effective, spec=spec, platform="P", base_cases=bases,
        base_cases_source="manual", seed=42)
    e1 = next(target for target in result.targets.targets
              if target.code == "E1" and target.param == "x")
    assert e1.status == "HIT", e1.reason
    assert all("expr:C1" not in case["invalid"]["unevaluable"]
               for case in result.cases
               if case["invalid"]["target_id"] == e1.target_id)


def test_presence_duplicate_expression_is_excluded_as_same_fact():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    effective = make_effective(
        inputs={"x": tensor_attr()},
        outputs={},
        constraints=[constraint("C1", "x is not None", ["x"])],
    )
    bases = [base_payload(case_id=index, inputs=[tensor_entry("x")], outputs="")
             for index in range(5)]
    result = generate_invalid_cases(
        effective, spec=spec, platform="P", base_cases=bases,
        base_cases_source="manual", seed=42)
    e0b = next(target for target in result.targets.targets if target.code == "E0b")
    assert e0b.status == "HIT", e0b.reason
    case = next(case for case in result.cases
                if case["invalid"]["target_id"] == e0b.target_id)
    assert "x" not in {entry["name"] for entry in case["inputs"]}
    assert "expr:C1" not in case["invalid"]["unevaluable"]


def test_single_element_in_normalizes_to_equality_for_same_fact():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    effective = make_effective(
        inputs={"x": tensor_attr(dimensions=(4,))},
        outputs={},
        constraints=[constraint("C1", "len(x.shape) == 4", ["x"])],
    )
    bases = [
        base_payload(case_id=index, inputs=[
            tensor_entry("x", shape=(2, 2, 2, 2)),
        ], outputs="")
        for index in range(8)
    ]
    result = generate_invalid_cases(
        effective, spec=load_spec(), platform="P",
        base_cases=bases, base_cases_source="manual", seed=42)
    e3 = next(target for target in result.targets.targets if target.code == "E3")
    assert e3.status == "HIT", e3.reason


def test_generation_hits_e1_e3_e4_e7():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases
    from agent.generators.atk_coverage.invalid.rules import build_rules
    from agent.generators.atk_coverage.invalid.targets import derive_targets

    spec = load_spec()
    effective = simple_effective()
    ruleset = build_rules(effective)
    targets = derive_targets(effective, spec, platform="P", ruleset=ruleset)
    result = generate_invalid_cases(
        effective, spec=spec, platform="P", ruleset=ruleset, targets=targets,
        base_cases=simple_bases(10), base_cases_source="manual", seed=42)
    assert result.cases
    assert all(case["invalid"]["target_id"] for case in result.cases)
    # E1/E3/E4/E7 都应有 HIT（本合成算子没有其它表达式约束，不应有连带）
    statuses = {target.code: target.status for target in result.targets.targets}
    assert statuses == {
        "E0b": "HIT", "E1": "HIT", "E3": "HIT", "E4": "HIT", "E7": "HIT"}
    # 每个非排除 slot 都有一条用例
    for target in result.targets.targets:
        for slot in target.slots:
            if slot.status in ("HIT", "METADATA_ONLY"):
                assert slot.case_id is not None
            if slot.status == "EXCLUDED":
                assert slot.case_id is None
    # 用例 id 唯一连续
    assert [case["id"] for case in result.cases] == list(range(len(result.cases)))
    plan = result.plan_dict()
    assert plan["counts"]["cases"] == len(result.cases)
    assert plan["targets"] and plan["base_pool"]["cases"] == 10


def test_generation_e5_e6_hit():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases
    from agent.generators.atk_coverage.invalid.targets import derive_targets

    spec = load_spec()
    effective = relation_effective()
    targets = derive_targets(effective, spec, platform="P")
    result = generate_invalid_cases(
        effective, spec=spec, platform="P", targets=targets,
        base_cases=relation_bases(12), base_cases_source="manual", seed=42)
    e5 = next(target for target in result.targets.targets if target.code == "E5")
    e6 = next(target for target in result.targets.targets if target.code == "E6")
    assert e5.status == "HIT", e5.reason
    assert e6.status == "HIT", e6.reason
    e5_cases = [case for case in result.cases
                if case["invalid"]["target_id"] == e5.target_id]
    e6_cases = [case for case in result.cases
                if case["invalid"]["target_id"] == e6.target_id]
    assert len(e5_cases) == 1 and len(e6_cases) == 1
    assert e5_cases[0]["invalid"]["candidate"]["param"] in ("x", "y")
    assert e6_cases[0]["invalid"]["candidate"]["field"].startswith(("shape[", "rank"))


def test_e5_with_single_declared_dtype_reports_collateral_gap():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    effective = make_effective(
        inputs={"x": tensor_attr(), "y": tensor_attr()},
        outputs={},
        constraints=[constraint("C1", "x.dtype == y.dtype", ["x", "y"])],
    )
    base = [base_payload(case_id=index, inputs=[
        tensor_entry("x"), tensor_entry("y")], outputs="") for index in range(12)]
    result = generate_invalid_cases(
        effective, spec=spec, platform="P", base_cases=base,
        base_cases_source="manual", seed=42)
    e5 = next(target for target in result.targets.targets if target.code == "E5")
    # x/y 只声明 fp16：改到任何集合外 dtype 都会连带违反 card dtype 规则
    assert e5.status == "GAP"
    assert e5.reason == "COLLATERAL_ONLY"


def test_e2_generation_hit_and_negative_axis_mapping():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    effective = axis_effective(["x.shape[0] >= 2", "x.shape[1] % 2 == 0"])
    result = generate_invalid_cases(
        effective, spec=spec, platform="P",
        base_cases=axis_bases(10), base_cases_source="manual", seed=42)
    e2 = [target for target in result.targets.targets if target.code == "E2"]
    assert len(e2) == 2
    assert all(target.status == "HIT" for target in e2), [
        (target.target_id, target.status, target.reason) for target in e2]
    candidates = sorted(
        case["invalid"]["candidate"] for case in result.cases
        if case["invalid"]["code"] == "E2")
    assert candidates == [1, 1, 3]

    # 负轴 -1 在 rank=2 的基准上换算成逻辑轴 1
    effective = axis_effective(["x.shape[-1] % 2 == 0"])
    result = generate_invalid_cases(
        effective, spec=spec, platform="P",
        base_cases=axis_bases(6), base_cases_source="manual", seed=42)
    e2 = [target for target in result.targets.targets if target.code == "E2"][0]
    assert e2.status == "HIT"
    assert e2.extra["axis_index"] == 1
    for case in result.cases:
        if case["invalid"]["code"] != "E2":
            continue
        entry = next(item for item in case["inputs"] if item["name"] == "x")
        assert entry["shape"][1] == case["invalid"]["candidate"]


def test_e2_bounded_search_after_collateral_boundary():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    effective = axis_effective(["x.shape[0] >= 2", "x.shape[0] != 1"])
    result = generate_invalid_cases(
        effective, spec=spec, platform="P",
        base_cases=axis_bases(8), base_cases_source="manual", seed=42)
    e2 = [target for target in result.targets.targets if target.code == "E2"][0]
    assert e2.status == "HIT", e2.reason
    slot = e2.slots[0]
    assert slot.boundary == 1
    assert slot.candidate == 0
    assert slot.attempts[0]["status"] == "COLLATERAL_ONLY"
    assert any(item["status"] == "SELECTED" for item in slot.attempts)
    case = next(case for case in result.cases
                if case["invalid"]["target_id"] == e2.target_id)
    assert case["invalid"]["candidate"] == 0
    entry = next(item for item in case["inputs"] if item["name"] == "x")
    assert entry["shape"][0] == 0


def test_presence_generation_removes_input_and_output_placeholders():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    effective = presence_effective()
    result = generate_invalid_cases(
        effective, spec=spec, platform="P",
        base_cases=presence_bases(20), base_cases_source="manual", seed=42)
    presence = [target for target in result.targets.targets
                if target.code in ("E0", "E0b")]
    assert len(presence) == 4
    assert all(target.status == "HIT" for target in presence), [
        (target.target_id, target.status, target.reason) for target in presence]
    for target in presence:
        case = next(case for case in result.cases
                    if case["invalid"]["target_id"] == target.target_id)
        names = {entry["name"] for entry in case["inputs"]}
        assert target.param not in names
        if target.param == "y":
            assert case["outputs"] == "out"
        if target.param == "out":
            assert case["outputs"] == "y"
        assert case["invalid"]["change"]["after"] is None
    # E0b 的账本应保留无法求值的域规则（不影响通过）
    case_x = next(case for case in result.cases
                  if case["invalid"]["target_id"] == "E0b:x")
    assert case_x["invalid"]["unevaluable"]


def test_base_generation_exception_marks_targets_engine_error(monkeypatch):
    from agent.generators.atk_coverage.invalid import base_pool
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    def boom(*args, **kwargs):
        raise RuntimeError("base generation boom")

    monkeypatch.setattr(base_pool, "_generate_payloads", boom)
    effective = make_effective(inputs={"x": tensor_attr()}, outputs={})
    result = generate_invalid_cases(
        effective, spec=load_spec(), platform="P",
        base_cases=None, seed=42)
    assert result.targets.targets
    assert all(target.status == "ENGINE_ERROR" for target in result.targets.targets)
    assert all(target.reason == "EXCEPTION" for target in result.targets.targets)
    assert "base generation boom" in result.base_pool.generation_error


def test_base_pool_exhausted_wraps_reused_bases():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    effective = make_effective(
        inputs={"x": tensor_attr(dimensions=(2,))},
        outputs={},
    )
    bases = [
        base_payload(case_id=0, inputs=[
            tensor_entry("x", shape=(2, 3)),
        ], outputs=""),
    ]
    result = generate_invalid_cases(
        effective, spec=load_spec(), platform="P",
        base_cases=bases, base_cases_source="manual", seed=42)
    targets = result.targets.targets
    assert len(targets) >= 2
    assert all(target.base_case_id == 0 for target in targets)
    assert any(target.base_reused for target in targets)
    assert all(target.reason != "NO_ELIGIBLE_BASE" for target in targets)
    assert any(note.get("kind") == "base_reused" for note in result.notes)


@pytest.mark.parametrize("scenario", ["simple", "relation", "axis", "presence"])
def test_validator_accepts_generated_artifacts(scenario):
    from scripts.validate_atk_invalid import validate_data
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    effective, doc, bases = build_scenario(scenario)
    result = generate_invalid_cases(
        effective, spec=load_spec(), platform="P",
        base_cases=bases, base_cases_source="manual", seed=42)
    report = validate_data(
        doc, result.plan_dict(), result.cases, platform="P", standard="commercial")
    assert report["ok"], report["errors"][:5]
    assert report["cases"] == len(result.cases)


def test_on_target_reports_progress():
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.generate import generate_invalid_cases

    spec = load_spec()
    effective = make_effective(
        inputs={
            "x": tensor_attr(),
            "name": scalar_attr(dtype=("STRING",), allowed=["a", "a_invalid"],
                                allowed_type="enum"),
        },
        outputs={},
    )
    bases = [
        base_payload(case_id=index, inputs=[
            tensor_entry("x"),
            scalar_entry("name", dtype="string", value="a"),
        ], outputs="")
        for index in range(4)
    ]
    calls = []
    result = generate_invalid_cases(
        effective, spec=spec, platform="P", base_cases=bases,
        base_cases_source="manual", seed=42,
        on_target=lambda done, total: calls.append((done, total)))

    total = len(result.targets.targets)
    assert total > 0
    assert calls == [(done, total) for done in range(total + 1)]
