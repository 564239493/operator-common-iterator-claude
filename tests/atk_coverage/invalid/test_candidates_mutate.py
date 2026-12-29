# -*- coding: UTF-8 -*-
"""INVALID 候选生成与单点改动：E2 轴约束解析/边界/搜索、E5/E6 候选、dtype/format/shape/rank 改动。"""
from __future__ import annotations

from iv_helpers import (
    base_payload,
    constraint,
    make_effective,
    relation_bases,
    relation_effective,
    tensor_attr,
    tensor_entry,
)


def test_e2_parser_table_and_boundaries():
    from agent.generators.atk_coverage.invalid.candidates import (
        boundaries,
        constraint_violable,
        parse_axis_constraints,
        search_values,
    )
    from agent.generators.atk_coverage.invalid.rules import parse_atoms

    cases = {
        "x.shape[1] == 4": ("eq", [3, 5], 4),
        "x.shape[1] >= 4": ("ge", [3], 4),
        "x.shape[1] > 4": ("gt", [4], 4),
        "x.shape[1] <= 4": ("le", [5], 4),
        "x.shape[1] < 4": ("lt", [4], 4),
        "0 <= x.shape[1] <= 5": ("chain", [-1, 6], 5),
        "x.shape[1] in [2, 4, 6]": ("in", [1, 7], 6),
        "x.shape[1] % 4 == 0": ("mod", [3, 5], 4),
        "all(d > 0 for d in x.shape)": ("all", [0], 0),
    }
    for expr, (kind, expected_values, bound) in cases.items():
        atoms = parse_atoms(expr, ["x"])
        parsed = parse_axis_constraints(atoms[0].conclusion_node)
        assert len(parsed) == 1, expr
        item = parsed[0]
        assert item.kind == kind, expr
        assert constraint_violable(item) is True
        if kind != "all":
            assert [boundary.value for boundary in boundaries(item)] == expected_values
            assert item.bound == bound or kind in ("chain", "in", "mod")
    # 负轴原样保存
    atoms = parse_atoms("x.shape[-1] % 4 == 0", ["x"])
    item = parse_axis_constraints(atoms[0].conclusion_node)[0]
    assert item.axis == -1 and item.divisor == 4
    # 恒真约束：非负形状下没有违约值
    for expr in ("x.shape[0] >= 0", "x.shape[0] < 0",
                 "x.shape[0] % 1 == 0"):
        atoms = parse_atoms(expr, ["x"])
        item = parse_axis_constraints(atoms[0].conclusion_node)[0]
        assert constraint_violable(item) is False, expr
    # 搜索方向远离声明值域；% N 试 kN±1
    atoms = parse_atoms("x.shape[1] >= 4", ["x"])
    item = parse_axis_constraints(atoms[0].conclusion_node)[0]
    boundary = boundaries(item)[0]
    assert boundary == type(boundary)(3, -1)
    assert list(search_values(item, boundary, 4)) == [2, 1, 0]
    atoms = parse_atoms("x.shape[1] % 4 == 0", ["x"])
    item = parse_axis_constraints(atoms[0].conclusion_node)[0]
    low = boundaries(item)[0]
    assert list(search_values(item, low, 4))[:4] == [7, 9, 11, 13]


def test_e5_e6_candidates_follow_design_order():
    from agent.generators.atk_coverage.invalid.candidates import (
        e5_candidates,
        e6_candidates,
    )
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.rules import build_rules

    spec = load_spec()
    effective = relation_effective()
    ruleset = build_rules(effective)
    payload = relation_bases(1)[0]
    e5 = e5_candidates(payload, ["x", "y"], ruleset, spec)
    # x 先取声明集合里的 fp32，再取全集 - 声明集合
    assert e5[0] == {"param": "x", "field": "dtype", "value": "fp32"}
    assert any(item["param"] == "y" and item["value"] == "fp32" for item in e5)
    assert all(item["param"] in ("x", "y") for item in e5)
    e6 = e6_candidates(payload, ["x", "y"], ruleset, spec,
                       exclude_rule_id="expr:C2")
    # 先秩：声明 [2] -> 越界 1、3；再轴值
    x_rank = [item["value"] for item in e6
              if item["param"] == "x" and item["field"] == "rank"]
    assert x_rank == [1, 3]
    assert e6[2]["param"] == "x" and e6[2]["field"].startswith("shape[")


def test_e6_rank_candidates_never_include_zero_dim():
    from agent.generators.atk_coverage.invalid.candidates import e6_candidates
    from agent.generators.atk_coverage.invalid.config import load_spec
    from agent.generators.atk_coverage.invalid.rules import build_rules

    effective = make_effective(
        inputs={
            "x": tensor_attr(dimensions=(1, 3)),
            "y": tensor_attr(dimensions=(1, 3)),
        },
        outputs={},
        constraints=[constraint("C1", "x.shape[0] == y.shape[0]", ["x", "y"])],
    )
    ruleset = build_rules(effective)
    payload = base_payload(inputs=[
        tensor_entry("x", shape=(1, 2)),
        tensor_entry("y", shape=(1, 2)),
    ], outputs="")
    candidates = e6_candidates(payload, ["x", "y"], ruleset, load_spec())
    rank_values = {
        item["value"] for item in candidates if item["field"] == "rank"
    }
    assert rank_values and all(value >= 1 for value in rank_values)


def test_mutate_dtype_shape_rank_and_storage():
    from agent.generators.atk_coverage.invalid.mutate import (
        change_axis,
        change_dtype,
        change_format,
        change_rank,
    )

    effective = make_effective(
        inputs={"x": tensor_attr(storage_layout=["s1", "s0"])},
        outputs={"out": tensor_attr()},
    )
    payload = base_payload(inputs=[
        tensor_entry("x", shape=(2, 3), dtype="fp16"),
        tensor_entry("out", shape=(4, 5), dtype="fp16"),
    ])
    mutated = change_dtype(payload, "x", "fp32", [0.0, 1.0])
    entry = mutated.after
    assert entry["dtype"] == "fp32" and entry["range_values"] == [0.0, 1.0]
    assert payload["inputs"][0]["dtype"] == "fp16"

    mutated = change_format(payload, "x", "NZ", effective)
    # storage_layout ["s1","s0"] -> [3,2]
    assert mutated.after["storage_shape"] == [3, 2]
    assert mutated.after["shape"] == [2, 3]
    out_only = change_format(
        base_payload(inputs=[tensor_entry("out", shape=(4, 5))]),
        "out", "NZ", effective)
    assert out_only.after["storage_shape"] is None

    mutated = change_axis(payload, "x", 1, 7, effective)
    assert mutated.after["shape"] == [2, 7]
    assert mutated.after["storage_shape"] == [7, 2]

    mutated = change_rank(payload, "x", 4, effective)
    assert mutated.after["shape"] == [2, 3, 1, 1]
    mutated = change_rank(payload, "x", 1, effective)
    assert mutated.after["shape"] == [2]


def test_transposed_shape_uses_logical_view():
    from agent.generators.atk_coverage.invalid.mutate import change_axis

    effective = make_effective(inputs={"x": tensor_attr()}, outputs={})
    # 物理 shape [2,3,4]，perm [2,0,1] -> 逻辑 [4,2,3]
    payload = base_payload(inputs=[
        tensor_entry("x", shape=(2, 3, 4), is_transpose=True,
                     transpose_id=[2, 0, 1]),
    ])
    mutated = change_axis(payload, "x", 1, 9, effective)
    # 逻辑轴 1 改成 9 得到逻辑 [4,9,3]，换回物理是 [9,3,4]
    assert mutated.after["shape"] == [9, 3, 4]
    assert mutated.after["is_transpose"] is True
    assert mutated.after["transpose_id"] == [2, 0, 1]


def test_list_tensor_dtype_rebuilds_per_element_range():
    from agent.generators.atk_coverage.invalid.mutate import change_dtype

    payload = base_payload(inputs=[
        tensor_entry("xs", entry_type="tensors", shape=(2, 3), length=2,
                     element_shapes=[[2, 3], [4, 5]],
                     range_values=[[0, 1], [0, 1]]),
    ], outputs="")
    mutated = change_dtype(payload, "xs", "fp32", [0.0, 1.0])
    entry = mutated.after
    assert entry["dtype"] == "fp32"
    assert entry["range_values"] == [[0.0, 1.0], [0.0, 1.0]]
    assert entry["element_shapes"] == [[2, 3], [4, 5]]
    assert entry["length"] == 2
