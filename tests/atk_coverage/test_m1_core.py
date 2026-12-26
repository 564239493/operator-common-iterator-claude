# -*- coding: UTF-8 -*-
"""规则配置加载、配额算法、主体解析、槽位计划（真实约束文件冒烟）。"""
from __future__ import annotations

import pytest

from agent.generators.atk_coverage.common import (
    extract_static_axis_constraints,
    apportion_largest_remainder,
    fair_sequence,
    judgment_band,
    SpecError,
    load_spec,
    build_subject_index,
)
from agent.generators.atk_coverage.plan import SlotPlan
from helpers import constraints, effective_rule

RESIZE_CONSTRAINTS = constraints("aclnnResize-20261218-011609-806043")


def test_spec_loads_with_21_rules():
    spec = load_spec()
    assert len(spec.rules) == 21
    assert {r.index for r in spec.rules} == set(range(1, 22))
    assert len(spec.preferred_axis_values) == 39
    assert spec.tolerance == 0.2
    assert spec.rule("union_type.v1").implemented is False
    assert spec.rule("tensorlist_shape_unique.v2").implemented is True
    assert len(spec.sha256) == 64


def test_spec_rejects_bad_file(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: '2.0'\nparameters: {tolerance: 0.2}\nrules: []\n", encoding="utf-8")
    with pytest.raises(SpecError):
        load_spec(str(bad))


def test_judgment_band_examples():
    # 规范示例：规则 14 每类 25 → [20,30]；规则 13 67/66 → [53,81]/[52,80]
    assert judgment_band(25, 0.2) == (20, 30)
    assert judgment_band(67, 0.2) == (53, 81)
    assert judgment_band(66, 0.2) == (52, 80)
    # N=10 规则 12 四档 q=1,2,3,4 → 下限和 6
    bands = [judgment_band(q, 0.2) for q in (1, 2, 3, 4)]
    assert bands == [(0, 2), (1, 3), (2, 4), (3, 5)]
    assert sum(low for low, _ in bands) == 6


def test_apportion_largest_remainder():
    targets = apportion_largest_remainder(200, {1: 5, 2: 20, 3: 20, 4: 20, 5: 20, 6: 1, 7: 1, 8: 1})
    assert sum(targets.values()) == 200
    assert targets[2] in (45, 46)
    assert targets[8] in (2, 3)
    targets10 = apportion_largest_remainder(10, {"a": 8, "b": 16, "c": 24, "d": 32})
    assert sum(targets10.values()) == 10


def test_fair_sequence_interleaves():
    seq = fair_sequence(10, {"a": 5, "b": 5})
    assert len(seq) == 10
    assert seq.count("a") == 5 and seq.count("b") == 5


def test_subjects_and_slot_plan_on_real_constraints():
    effective = effective_rule(RESIZE_CONSTRAINTS)

    from agent.generators.atk_coverage.generate import build_rule_model, ensure_support_constraints

    ensure_support_constraints(effective)
    model = build_rule_model(effective, spec=load_spec())
    assert "parameters" in model and model["parameters"]
    subjects = build_subject_index(effective, model)
    assert subjects.tensors, "aclnnResize 应有直接张量参数"
    assert subjects.enum_params, "aclnnResize 应有枚举参数 mode"

    spec = load_spec()
    plan = SlotPlan(spec, effective, model, subjects, n=200, seed=42)
    assert len(plan.assignments) == 200
    assert plan.targets, "应产生配额目标"

    # 规则 14：list 参数长度锚定（若有 list(tensors) 参数）
    for param in subjects.list_tensors:
        lengths = [plan.assignments[s].get(param.name, {}).get("length") for s in range(200)]
        if any(v is not None for v in lengths):
            assert all(v is not None for v in lengths)

    # 规则 13：枚举参数每值至少 1 条且等权
    for param in subjects.enum_params:
        values = [plan.assignments[s].get(param.name, {}).get("range_value") for s in range(200)]
        if any(v is not None for v in values):
            counts = {}
            for v in values:
                counts[v] = counts.get(v, 0) + 1
            assert all(c >= 1 for c in counts.values())
            assert max(counts.values()) - min(counts.values()) <= 2

    # 规则 12：每槽位一个分布档
    buckets = [plan.intents[s].get("distribution") for s in range(200)]
    if any(buckets):
        assert all(b is not None for b in buckets)


def test_static_axis_constraint_extraction():
    from types import SimpleNamespace

    exprs = [
        "x.shape[0] % 16 == 0",
        "y.shape[1] == 3",
        "z.shape[-1] in [1, 2, 4]",
        "(w.shape[0] >= 8)",
        "x.shape[0] == y.shape[0]",
    ]
    constraints = [SimpleNamespace(expr=e) for e in exprs]
    got = extract_static_axis_constraints(constraints)
    assert got["x"][0] == {"div": 16}
    assert got["y"][1] == {"eq": 3}
    assert got["z"][-1] == {"in": [1, 2, 4]}
    assert got["w"][0] == {"ge": 8}
    assert "x" in got and 0 in got["x"]
    assert len(got.get("x", {})) == 1
