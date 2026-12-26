# -*- coding: UTF-8 -*-
"""等式绑定：派生跟非派生、条件等式看条件里的参数、偏移等式、纯对称按声明顺序；派生参数覆盖度可豁免。"""
from __future__ import annotations

from agent.generators.atk_coverage.common import build_subject_index, load_spec
from agent.generators.atk_coverage.measure import measure
from agent.generators.atk_coverage.plan import SlotPlan
from helpers import constraints, effective_rule

CAT = constraints("aclnnCat-20261031-211049-873914")
EINSUM = constraints("aclnnEinsum-20261104-041035-791110")
FOREACH = constraints("aclnnForeachAddListInplace-20261104-171314-039906")
DYNAMIC = constraints("aclnnDynamicMxQuant-20261210-031735-481975")
ABS = constraints("aclnnAbs-20261031-102357-991022")


def _plan(path, n: int = 200):
    from agent.generators.atk_coverage.generate import build_rule_model, ensure_support_constraints

    effective = effective_rule(path)
    ensure_support_constraints(effective)
    model = build_rule_model(effective, spec=load_spec())
    subjects = build_subject_index(effective, model)
    return SlotPlan(load_spec(), effective, model, subjects, n=n, seed=42), model


def test_cat_out_follows_tensors():
    """Cat：out（输出）跟 tensors（输入列表），每个槽位维度数相等；out 不再有独立配额。"""
    plan, _ = _plan(CAT)
    assert "out" in plan.output_params
    assert plan.follows[("out", "dimension")] == ("tensors", 0, False)
    for slot in range(plan.n):
        assert plan.assignments[slot]["out"]["dimension"] == plan.assignments[slot]["tensors"]["dimension"]
    assert plan.targets["tensor_ndim.v1"]["out"].status == "follows"
    assert plan.targets["tensorlist_ndim.v1"]["tensors"].status == "planned"


def test_einsum_output_follows_tensors():
    plan, _ = _plan(EINSUM)
    assert plan.follows[("output", "dtype")] == ("tensors", 0, False)
    for slot in range(plan.n):
        assert plan.assignments[slot]["output"]["dtype"] == plan.assignments[slot]["tensors"]["dtype"]


def test_foreach_conditional_and_symmetric():
    """Foreach：alpha 是条件等式的跟随者；x2 与 x1Ref 是纯对称等式，按声明顺序 x1Ref 为主。"""
    plan, _ = _plan(FOREACH)
    assert plan.follows[("alpha", "dtype")] == ("x1Ref", 0, True)
    assert plan.follows[("x2", "dtype")] == ("x1Ref", 0, False)
    assert plan.follows[("x2", "dimension")] == ("x1Ref", 0, False)
    assert plan.follows[("x2", "length")] == ("x1Ref", 0, False)
    assert plan.output_params == set()


def test_offset_is_not_equality():
    """DynamicMxQuant：mxscaleOut.dimension == x.dimension + 1 是偏移等式，不是相等。"""
    plan, model = _plan(DYNAMIC)
    assert "mxscaleOut" not in plan.coupling["dimension"].get("x", frozenset())
    assert plan.follows[("mxscaleOut", "dimension")] == ("x", 1, False)
    domain = ((model.get("parameters") or {}).get("mxscaleOut") or {}).get("dimension") or []
    for slot in range(plan.n):
        x_dim = plan.assignments[slot]["x"]["dimension"]
        got = plan.assignments[slot]["mxscaleOut"]["dimension"]
        assert got == x_dim + 1 or (x_dim + 1) not in domain


def test_abs_self_leads_out():
    plan, _ = _plan(ABS)
    assert plan.follows[("out", "dimension")] == ("self", 0, False)
    assert plan.follows[("out", "dtype")][0] == "self"
    for slot in range(plan.n):
        assert plan.assignments[slot]["out"]["dimension"] == plan.assignments[slot]["self"]["dimension"]


def test_measure_records_derived_gaps_as_exempt():
    """派生参数（输出张量）出带：照常记录，不算 GAP，摘要里记可豁免条数。"""
    constraints = {
        "inputs": {"x": {"type": "aclTensor", "dtype": ["FLOAT32"], "dimensions": [1, 2, 3]}},
        "outputs": {"out": {"type": "aclTensor", "dtype": ["FLOAT32"], "dimensions": [1, 2, 3]}},
    }
    # 规则 5 的权重是 1 维 5、2–5 维各 20；N=9、维度域 [1,2,3] 时 q = 1/4/4，带 [0,2]/[3,5]/[3,5]
    x_dim_sequence = [1, 2, 2, 2, 2, 3, 3, 3, 3]
    cases = []
    for index, x_dims in enumerate(x_dim_sequence):
        out_dims = 1 if index < 8 else 3
        cases.append({"id": index, "inputs": [
            {"name": "x", "type": "tensor", "dtype": "fp32", "shape": [2] * x_dims},
            {"name": "out", "type": "tensor", "dtype": "fp32", "shape": [2] * out_dims},
        ]})
    report = measure(load_spec(), cases, constraints, n_requested=9)
    rule5 = next(r for r in report["rules"] if r["rule_id"] == "tensor_ndim.v1")
    assert rule5["status"] == "PASS", rule5["gap_detail"]
    assert rule5["details"]["x"]["derived"] is False
    assert rule5["details"]["out"]["derived"] is True
    assert any(line.startswith("out:") for line in rule5["exempt_detail"])
    assert report["summary"]["exempt"] >= 1
