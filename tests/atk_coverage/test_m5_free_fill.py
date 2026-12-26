# -*- coding: UTF-8 -*-
"""锚定值互相矛盾时不换值、不放宽：规则初值原样交给 correct_case/Z3 修正。"""
from __future__ import annotations

from helpers import constraints, effective_rule

CAT = constraints("aclnnCat-20261031-175901-138105")


def test_conflicting_anchors_are_handed_to_z3():
    """Cat：dim 的取值依赖 tensors 的维度数。

    规划器按槽位把 dim 过滤到 [-D, D-1] 内（跨列联合规划），不产生互相矛盾的锚定；
    真出现矛盾时也不换值、不放宽，槽位 assignment 原样交给 correct_case 的 Z3。
    """
    from agent.generators.atk_coverage.generate import build_rule_model, ensure_support_constraints
    from agent.generators.atk_coverage.common import build_subject_index, load_spec
    from agent.generators.atk_coverage.plan import SlotPlan

    effective = effective_rule(CAT)
    ensure_support_constraints(effective)
    model = build_rule_model(effective, spec=load_spec())
    subjects = build_subject_index(effective, model)
    plan = SlotPlan(load_spec(), effective, model, subjects, n=200, seed=42)

    conflicts = 0
    for slot in range(plan.n):
        asg = plan.assignments[slot]
        dim_value = asg["dim"]["range_value"]
        ndim = asg["tensors"]["dimension"]
        if not (-ndim <= dim_value <= ndim - 1):
            conflicts += 1
    assert conflicts == 0, "Cat 计划里 dim 应当都在 [-D, D-1] 内（按槽位过滤）"

    # 规则值原样保留：没有换值/放宽/修复的产物或方法
    assert not hasattr(plan, "relax")
    assert not hasattr(plan, "apply_repair")
    kinds = {note.get("kind") for note in plan.notes}
    assert "relax" not in kinds and "value_repair" not in kinds

    # 每个槽位的锚定值都来自模型域（没有被改写成别的值）
    for slot in (0, 1, 2, 10, 99, 199):
        asg = plan.assignments[slot]
        assert asg["dim"]["range_value"] in model["parameters"]["dim"]["range_value"]
        assert asg["tensors"]["dimension"] in model["parameters"]["tensors"]["dimension"]
