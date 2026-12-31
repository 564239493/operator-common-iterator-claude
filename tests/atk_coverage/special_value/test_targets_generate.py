# -*- coding: UTF-8 -*-
"""特殊值目标推导与生成单测。

覆盖主 Tensor 选择、六条规则的目标数量与可用性、钉子注入与基线求解、六类规则产出与复核、
METADATA_ONLY、最小优先钉子、转置逻辑视图、工程限额记录及求解器闸门隔离。
"""
from __future__ import annotations

import json
import math

import pytest
import z3
from sv_helpers import (
    constraints,
    effective_rule,
    param_info,
    run_generate,
    subject_index,
    subjects_of,
)

from agent.generators.atk_coverage.special_value import (
    STATUS_EXCLUDED,
    STATUS_NOT_GENERATED,
    STATUS_PLANNED,
    SpecialSpecError,
    derive_targets,
    load_spec,
    select_main_tensor,
)
from agent.generators.atk_coverage.special_value.applicability import (
    REASON_MATRIX_EXCLUDED,
    REASON_MATRIX_PENDING,
    REASON_SEMANTICS_PENDING,
    REASON_SPEC_CONFLICT,
    REASON_UNKNOWN_DTYPE_FAMILY,
)
from agent.generators.atk_coverage.special_value.config import DEFAULT_SPEC_PATH
from agent.generators.atk_coverage.special_value.generate import (
    NON_MAIN_ELEMENT_CAP,
    REASON_ATK_CANNOT_EXPRESS,
    REASON_BASELINE_UNSOLVABLE,
    REASON_DTYPE_NOT_SUPPORTED,
    STATUS_ENGINE_ERROR,
    STATUS_EXEMPT,
    STATUS_GAP,
    STATUS_HIT,
    STATUS_METADATA_ONLY,
    STATUS_NOT_CONSTRUCTIBLE,
    STATUS_NOT_IMPLEMENTED,
    CapturingCaseGenerator,
    build_param_domain,
    dtype_supported_by_solver,
    generate_special_cases,
    related_params,
    rule_with_pins,
    special_value_solver_scope,
    target_pins,
)
from agent.generators.atk_coverage.special_value.targets import (
    KIND_BOUNDARY_BOTTOM,
    KIND_BOUNDARY_TOP,
    KIND_CONTENT,
    KIND_EMPTY,
    KIND_LIST_LENGTH,
    KIND_RANK0,
    REASON_MAIN_TENSOR_NOT_LIST,
    REASON_NDIM_DOMAIN_EMPTY,
    REASON_RANK0_NOT_DECLARED,
)
from agent.generators.data_definition.constants import GlobalConfig
from agent.generators.param_constraint_solve.param_var_definition import (
    TensorListVar,
    TensorVar,
)

FOUR_DTYPES = ("fp16", "fp32", "bf16", "int32")
ALL_RANKS = (0, 1, 2, 3, 4, 5, 6, 7, 8)
HETEROGENEOUS = ("bool", "uint8", "uint16", "uint32", "fp16")
ABS = "aclnnAbs-20261031-102357-991022"
FOREACH = "aclnnForeachAddListInplace-20261104-171314-039906"
CHUNKCAT = "aclnnChunkCat-20261028-121336-268041"
MAIN = "tensors"
TOP_AXIS = 4294967297
BYTE_LIMIT = 32 * 1024 ** 3
ALLOWED_STATUSES = {
    STATUS_HIT, STATUS_EXEMPT, STATUS_GAP, STATUS_NOT_IMPLEMENTED,
    "METADATA_ONLY", "ENGINE_ERROR", "NOT_CONSTRUCTIBLE",
}


# ---- 目标推导 ----

def _main(dtype=FOUR_DTYPES, dimensions=ALL_RANKS, atk_type="tensor", name="x"):
    return param_info(name, atk_type=atk_type, dtype=dtype, dimensions=dimensions)


def _by_rule(result):
    return {rule_id: [t for t in result.targets if t.rule_id == rule_id]
            for rule_id in {t.rule_id for t in result.targets}}


def _excluded_map(result):
    return {(t.dtype, t.mode): t for t in result.excluded}


def test_default_spec_shape():
    spec = load_spec()
    assert spec.default_standard == "commercial"
    assert set(spec.standards) == {"commercial", "ecosystem"}
    assert spec.main_tensor_selector == "MAX_DTYPE_COUNT_THEN_DECLARATION_ORDER"
    assert spec.top_axis_value == 4294967297
    assert spec.special_axis_index == 0
    assert spec.other_axis_value == 1
    assert spec.list_length_default_max == 1024
    assert spec.byte_limit_bytes() == 32 * 1024 ** 3
    assert len(spec.content_modes) == 7
    assert len(spec.rules) == 6
    assert {rule.kind for rule in spec.rules} == {
        "boundary_top", "boundary_bottom", "empty", "rank0", "content", "list_length"}
    # 矩阵：bool 2 / int 3 / float 7 / complex 7
    assert len(spec.applicability_matrix["bool"]) == 2
    assert len(spec.applicability_matrix["int"]) == 3
    assert len(spec.applicability_matrix["float"]) == 7
    assert len(spec.applicability_matrix["complex"]) == 7
    # 内容模式分成"需要数值可表示性"和"Inf/NaN"两类，正好划分 7 个模式
    assert set(spec.value_modes) | set(spec.inf_nan_modes) == set(spec.content_modes)
    assert not (set(spec.value_modes) & set(spec.inf_nan_modes))
    assert spec.value_modes == {"full_zero": 0, "full_one": 1, "full_neg_one": -1}
    # complex 的 Inf/NaN 语义规范未定义
    assert set(spec.semantics_pending["complex"]) == set(spec.inf_nan_modes)
    # 内容表达：全填用裸字符串 / 数值，混合场景用区间
    # Inf/NaN 统一写成单元素列表（裸字符串与单元素列表真机都验证过被接受）
    assert spec.content_expressions["full_pos_inf"] == ["inf"]
    assert spec.content_expressions["full_neg_inf"] == ["-inf"]
    assert spec.content_expressions["full_nan"] == ["nan"]
    assert spec.content_expressions["full_zero"] == 0
    assert spec.content_expressions["full_one"] == 1
    assert spec.content_expressions["full_neg_one"] == -1
    assert spec.content_expressions["random_inf_range"] == ["-inf", "inf"]
    assert len(spec.sha256) == 64


def _mutated_spec(tmp_path, mutate):
    raw = json.loads(DEFAULT_SPEC_PATH.read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("mutate", [
    lambda raw: raw["rules"][0].__setitem__("kind", "bogus"),
    lambda raw: raw["rules"][0].__setitem__("commercial", "all"),      # dtype_x_ndim 不允许 all
    lambda raw: raw["applicability_matrix"]["bool"].append("full_bogus"),
    lambda raw: raw["rules"].pop(3),                                    # 少一条规则种类
    lambda raw: raw["boundary"].__setitem__("other_axis_value", 2),
    lambda raw: raw["content_expressions"].pop("full_nan"),
    lambda raw: raw.__setitem__("standards", ["commercial"]),
    lambda raw: raw["rules"][1].__setitem__("id", raw["rules"][0]["id"]),
    lambda raw: raw["dtype_families"]["float"].append("fp16"),          # dtype 归属两个族
    lambda raw: raw["inf_nan_modes"].append("full_zero"),               # 两类模式重叠
    lambda raw: raw["inf_nan_modes"].remove("full_nan"),                # 没划分全 7 个模式
    lambda raw: raw["semantics_pending"].__setitem__("bogus", ["full_nan"]),
    lambda raw: raw["semantics_pending"].__setitem__("float", ["full_zero"]),  # 只能列 Inf/NaN 模式
])
def test_spec_fail_closed(tmp_path, mutate):
    with pytest.raises(SpecialSpecError):
        load_spec(_mutated_spec(tmp_path, mutate))


def test_unknown_standard_rejected():
    spec = load_spec()
    subjects = subject_index(_main())
    with pytest.raises(SpecialSpecError):
        derive_targets(spec, subjects, standard="enterprise")


def test_main_tensor_prefers_max_dtype_count_then_declaration_order():
    subjects = subject_index(
        param_info("a", dtype=("fp16", "fp32")),
        param_info("b", dtype=("fp16", "fp32", "bf16")),
        param_info("c", dtype=("fp16", "fp32", "bf16")),
        param_info("d", atk_type="tensors", dtype=("fp16", "fp32", "bf16", "int32")),
    )
    selection = select_main_tensor(subjects)
    assert selection.choice.name == "d"
    assert selection.choice.is_list_tensor is True
    assert selection.choice.dtype_count == 4
    assert [c["name"] for c in selection.candidates] == ["a", "b", "c", "d"]


def test_main_tensor_tie_breaks_on_declaration_order():
    subjects = subject_index(
        param_info("first", dtype=("fp16", "fp32", "bf16")),
        param_info("second", dtype=("fp16", "fp32", "bf16")),
    )
    selection = select_main_tensor(subjects)
    assert selection.choice.name == "first"
    assert selection.choice.decl_index == 0


def test_main_tensor_skips_outputs_and_scalars():
    subjects = subject_index(
        param_info("s", atk_type="scalar", dtype=("int32", "int64", "fp32", "fp64", "bool")),
        param_info("x", dtype=("fp16", "fp32")),
        param_info("out", origin="output", dtype=("fp16", "fp32", "bf16", "int32", "int8")),
    )
    selection = select_main_tensor(subjects)
    assert selection.choice.name == "x"
    assert [c["name"] for c in selection.candidates] == ["x"]


def test_main_tensor_none_without_tensor_input():
    subjects = subject_index(param_info("alpha", atk_type="scalar", dtype=("fp32",)))
    selection = select_main_tensor(subjects)
    assert selection.choice is None
    assert selection.reason == "NO_TENSOR_INPUT"


def test_main_tensor_none_when_no_dtype_declared():
    subjects = subject_index(param_info("x", dtype=()))
    selection = select_main_tensor(subjects)
    assert selection.choice is None
    assert selection.reason == "NO_DTYPE_DECLARED"


def test_derive_without_tensor_input_records_note():
    spec = load_spec()
    subjects = subject_index(param_info("alpha", atk_type="scalar", dtype=("fp32",)))
    result = derive_targets(spec, subjects)
    assert result.main_tensor is None
    assert result.targets == []
    assert result.notes and result.notes[0]["kind"] == "main_tensor"


def test_commercial_counts():
    spec = load_spec()
    result = derive_targets(spec, subject_index(_main()), standard="commercial")
    counts = result.counts()["by_rule"]
    assert counts["boundary_top.v2"] == 32
    assert counts["boundary_bottom.v2"] == 32
    assert counts["empty.v2"] == 32
    assert counts["tensor_rank0.v2"] == 4
    # fp16/fp32/bf16 各 7 个模式 + int32 3 个模式
    assert counts["inf_nan_zero.v2"] == 24
    assert len(result.targets) == 124
    assert "tensorlist_length.v2" not in counts
    assert any(note.get("reason") == REASON_MAIN_TENSOR_NOT_LIST for note in result.notes)
    assert all(t.status == STATUS_PLANNED for t in result.targets)


def test_boundary_targets_pin_only_rule_requirement():
    spec = load_spec()
    result = derive_targets(spec, subject_index(_main()), standard="commercial")
    by_rule = _by_rule(result)

    top3 = next(t for t in by_rule["boundary_top.v2"] if t.ndim == 3)
    # 规则要求：某个轴 == 4294967297，其余轴 == 1；轴位置与其余轴取值交给求解
    assert top3.shape is None
    assert top3.extra["needs_solve"] is True
    assert top3.extra["rule_requirement"] == {
        "kind": "top", "axis": "any", "axis_value": 4294967297, "other_axes": 1}
    assert top3.extra["preferred"] == {"axis_index": 0, "shape": [4294967297, 1, 1]}

    empty2 = next(t for t in by_rule["empty.v2"] if t.ndim == 2)
    # 规范只说"某个轴长度为 0"，其余轴没规定 → 首选全 1，但可换
    assert empty2.shape is None
    assert empty2.extra["rule_requirement"] == {
        "kind": "empty", "axis": "any", "axis_value": 0, "other_axes": None}
    assert empty2.extra["preferred"] == {"axis_index": 0, "shape": [0, 1]}

    bottom2 = next(t for t in by_rule["boundary_bottom.v2"] if t.ndim == 2)
    # 规则本身完全决定取值：所有正 rank 轴 == 1
    assert bottom2.shape == [1, 1]
    assert bottom2.extra["needs_solve"] is False

    rank0 = by_rule["tensor_rank0.v2"]
    assert all(t.shape == [] and t.ndim == 0 for t in rank0)


def test_content_targets_leave_shape_to_solver():
    spec = load_spec()
    result = derive_targets(spec, subject_index(_main()), standard="commercial")
    content = [t for t in result.targets if t.rule_id == "inf_nan_zero.v2"]
    assert content
    for target in content:
        assert target.shape is None
        assert target.ndim is None
        assert target.extra["needs_solve"] is True
        assert target.extra["rule_requirement"]["fill"] == "whole_tensor"
        assert target.extra["preferred"] == {"ndim": 1, "shape": [1]}


def test_ecosystem_counts_and_ec_coverage():
    spec = load_spec()
    result = derive_targets(spec, subject_index(_main()), standard="ecosystem")
    counts = result.counts()["by_rule"]
    assert counts["boundary_top.v2"] == 8
    assert counts["boundary_bottom.v2"] == 8
    assert counts["empty.v2"] == 8
    assert counts["tensor_rank0.v2"] == 4
    assert counts["inf_nan_zero.v2"] == 7
    assert len(result.targets) == 35
    # 同构矩阵下覆盖优先恰好等于 max(|D|, 模式并集)
    assert not [n for n in result.notes if n.get("kind") == "ec_count_mismatch"]

    by_rule = _by_rule(result)
    for rule_id in ("boundary_top.v2", "boundary_bottom.v2", "empty.v2"):
        cells = by_rule[rule_id]
        assert {t.dtype for t in cells} == set(FOUR_DTYPES)          # 每个 dtype 都有
        assert {t.ndim for t in cells} == set(range(1, 9))           # 每个 ndim 都有
        assert len({(t.dtype, t.ndim) for t in cells}) == len(cells)  # 不重复
    content = by_rule["inf_nan_zero.v2"]
    assert {t.dtype for t in content} == set(FOUR_DTYPES)
    assert {t.mode for t in content} == set(spec.content_modes)
    assert len({(t.dtype, t.mode) for t in content}) == len(content)


def test_heterogeneous_matrix_needs_more_than_max_formula():
    """可用性矩阵异构时，生态条数大于 max(|D|, 模式并集)：覆盖优先。"""
    spec = load_spec()
    subjects = subject_index(_main(dtype=HETEROGENEOUS, dimensions=(1, 2)))
    result = derive_targets(spec, subjects, standard="ecosystem")

    content = [t for t in result.targets if t.rule_id == "inf_nan_zero.v2"]
    # 4 个 Inf/NaN 模式 + full_neg_one 只有 fp16 能承载（uint 表示不了 -1）→ 5 条落 fp16；
    # bool/uint8/uint16/uint32 各需 1 条 → 共 9 条
    assert len(content) == 9
    assert {t.dtype for t in content} == set(HETEROGENEOUS)
    available_union = set()
    for dtype in HETEROGENEOUS:
        available_union |= {t.mode for t in content if t.dtype == dtype}
    assert available_union == set(spec.content_modes)

    mismatch = [n for n in result.notes if n.get("kind") == "ec_count_mismatch"]
    assert len(mismatch) == 1
    assert mismatch[0]["formula"] == 7
    assert mismatch[0]["achieved"] == 9

    # 商用口径按可用模式逐 dtype 全排列
    commercial = derive_targets(spec, subjects, standard="commercial")
    assert len([t for t in commercial.targets if t.rule_id == "inf_nan_zero.v2"]) == 15


def test_rank0_not_generated_when_not_declared():
    spec = load_spec()
    subjects = subject_index(_main(dimensions=(1, 2, 3)))
    result = derive_targets(spec, subjects)
    assert not [t for t in result.targets if t.rule_id == "tensor_rank0.v2"]
    not_generated = [t for t in result.not_generated if t.rule_id == "tensor_rank0.v2"]
    assert len(not_generated) == len(FOUR_DTYPES)
    assert all(t.status == STATUS_NOT_GENERATED for t in not_generated)
    assert all(t.reason == REASON_RANK0_NOT_DECLARED for t in not_generated)
    assert result.counts()["not_generated"] == len(FOUR_DTYPES)


def test_rank0_only_operator_still_has_content_targets():
    """只有 0 维合法时，内容目标退到 0 维，而不是整条规则消失。"""
    spec = load_spec()
    subjects = subject_index(_main(dimensions=(0,)))
    result = derive_targets(spec, subjects)
    assert result.ndim_domain == ()
    assert result.rank0_declared is True
    assert len([t for t in result.targets if t.rule_id == "tensor_rank0.v2"]) == len(FOUR_DTYPES)
    for rule_id in ("boundary_top.v2", "boundary_bottom.v2", "empty.v2"):
        assert not [t for t in result.targets if t.rule_id == rule_id]
    assert any(note.get("reason") == REASON_NDIM_DOMAIN_EMPTY for note in result.notes)
    content = [t for t in result.targets if t.rule_id == "inf_nan_zero.v2"]
    assert content
    assert all(t.extra["preferred"] == {"ndim": 0, "shape": []} for t in content)
    assert not [t for t in result.not_generated if t.rule_id == "inf_nan_zero.v2"]


def test_no_legal_rank_at_all_marks_content_not_generated():
    spec = load_spec()
    subjects = subject_index(_main(dimensions=()))
    result = derive_targets(spec, subjects)
    assert not [t for t in result.targets if t.rule_id == "inf_nan_zero.v2"]
    not_generated = [t for t in result.not_generated if t.rule_id == "inf_nan_zero.v2"]
    assert len(not_generated) == len(FOUR_DTYPES)
    assert all(t.reason == REASON_NDIM_DOMAIN_EMPTY for t in not_generated)


def test_matrix_exclusions_and_representability():
    spec = load_spec()
    subjects = subject_index(_main(dtype=("bool", "int32", "uint8", "float8_e5m2",
                                           "complex64", "string"), dimensions=(1, 2)))
    result = derive_targets(spec, subjects)

    def modes_of(dtype):
        return {t.mode for t in result.targets
                if t.rule_id == "inf_nan_zero.v2" and t.dtype == dtype}

    assert modes_of("bool") == {"full_zero", "full_one"}
    assert modes_of("int32") == {"full_zero", "full_one", "full_neg_one"}
    # uint8 表示不了 -1：矩阵标 ✅，真实可表示性不允许 → 排除并记规范冲突
    assert modes_of("uint8") == {"full_zero", "full_one"}
    # 矩阵未覆盖的 dtype：不再"保守给 3 个模式"，全部排除
    assert modes_of("float8_e5m2") == set()
    # complex 的 Inf/NaN 语义未定义 → 只留数值模式
    assert modes_of("complex64") == {"full_zero", "full_one", "full_neg_one"}
    assert modes_of("string") == set()

    excluded = _excluded_map(result)
    assert excluded[("bool", "full_neg_one")].reason == REASON_MATRIX_EXCLUDED
    assert excluded[("int32", "full_pos_inf")].reason == REASON_MATRIX_EXCLUDED
    conflict = excluded[("uint8", "full_neg_one")]
    assert conflict.reason == REASON_SPEC_CONFLICT
    assert "uint8" in conflict.extra["detail"]
    pending = excluded[("float8_e5m2", "full_zero")]
    assert pending.reason == REASON_MATRIX_PENDING
    assert pending.extra["matrix_pending"] is True
    semantics = excluded[("complex64", "full_nan")]
    assert semantics.reason == REASON_SEMANTICS_PENDING
    assert excluded[("string", "full_zero")].reason == REASON_UNKNOWN_DTYPE_FAMILY
    # 排除条目都不进目标集
    assert all(t.status == STATUS_EXCLUDED for t in result.excluded)
    assert not [t for t in result.targets if t.status != STATUS_PLANNED]


def test_content_expression_bound_to_mode():
    spec = load_spec()
    result = derive_targets(spec, subject_index(_main(dtype=("fp16",), dimensions=(1,))))
    content = [t for t in result.targets if t.rule_id == "inf_nan_zero.v2"]
    assert len(content) == 7
    by_mode = {t.mode: t.content for t in content}
    assert by_mode["full_pos_inf"] == ["inf"]
    assert by_mode["full_neg_inf"] == ["-inf"]
    assert by_mode["full_nan"] == ["nan"]
    assert by_mode["full_zero"] == 0
    assert by_mode["full_one"] == 1
    assert by_mode["full_neg_one"] == -1
    assert by_mode["random_inf_range"] == ["-inf", "inf"]


def test_list_main_tensor_element_scope_and_length_candidate():
    spec = load_spec()
    subjects = subject_index(_main(atk_type="tensors", name="xs", dimensions=(1, 2, 3)))
    result = derive_targets(spec, subjects)
    assert result.main_tensor.is_list_tensor is True

    for target in result.targets:
        if target.rule_id == "tensorlist_length.v2":
            continue
        assert target.extra["element_scope"] is True
        # 规则 1–5 作用于元素：列表长度不硬钉（由基线 / 求解器决定），不写 preferred.length
        assert "length" not in target.extra["preferred"]

    lengths = [t for t in result.targets if t.rule_id == "tensorlist_length.v2"]
    assert len(lengths) == len(FOUR_DTYPES)
    for target in lengths:
        # 最终长度由生成阶段在完整约束模型下求最大可行值；这里只给候选上界
        assert target.length is None
        assert target.extra["needs_solve"] is True
        assert target.extra["rule_requirement"] == {"kind": "list_length",
                                                    "length": "max_feasible"}
        assert target.extra["length_upper_candidate"] == 1024
        assert target.extra["length_candidate_source"] == "default"
        assert target.extra["preferred"] == {"ndim": 1, "shape": [1]}
    assert any(note.get("kind") == "length_candidate" for note in result.notes)


def test_list_length_candidate_from_real_fixture():
    spec = load_spec()
    path = constraints("aclnnForeachAddListInplace-20261104-171314-039906")
    subjects = subjects_of(path)
    selection = select_main_tensor(subjects)
    assert selection.choice is not None
    if not selection.choice.is_list_tensor:
        pytest.skip("该夹具的主 Tensor 不是 list(Tensor)")
    result = derive_targets(spec, subjects, effective_rule=effective_rule(path))
    lengths = [t for t in result.targets if t.rule_id == "tensorlist_length.v2"]
    assert lengths
    for target in lengths:
        assert target.length is None
        assert target.extra["length_upper_candidate"] >= 1
        assert target.extra["length_candidate_source"] in {
            "array_length", "expr", "default", "default_after_error"}


def test_target_ids_unique_and_ledger_serializable():
    spec = load_spec()
    for standard in ("commercial", "ecosystem"):
        result = derive_targets(spec, subject_index(_main()), standard=standard)
        ids = [t.target_id for t in result.targets]
        assert len(ids) == len(set(ids))
        payload = result.to_dict()
        json.dumps(payload)  # 必须能直接落盘
        assert payload["standard"] == standard
        assert payload["main_tensor"]["name"] == "x"
        assert payload["domains"]["ndim"] == list(range(1, 9))
        assert payload["domains"]["rank0_declared"] is True
        assert payload["counts"]["planned"] == len(result.targets)
        assert "excluded" in payload and "excluded_by_matrix" not in payload


def test_real_fixture_abs_selection_matches_rule():
    spec = load_spec()
    path = constraints("aclnnAbs-20261031-102357-991022")
    subjects = subjects_of(path)
    selection = select_main_tensor(subjects)
    assert selection.choice is not None

    expected = min(
        (info for info in subjects.params.values()
         if info.origin == "input" and (info.is_tensor or info.is_list_tensor)
         and info.dtype_values),
        key=lambda info: (-len(info.dtype_values), list(subjects.params).index(info.name)),
    )
    assert selection.choice.name == expected.name

    result = derive_targets(spec, subjects, effective_rule=effective_rule(path))
    assert result.dtype_domain
    for target in result.targets:
        if target.kind == "boundary_top":
            requirement = target.extra["rule_requirement"]
            assert requirement["axis_value"] == 4294967297
            assert requirement["other_axes"] == 1
            preferred = target.extra["preferred"]
            assert preferred["shape"][preferred["axis_index"]] == 4294967297
            assert set(preferred["shape"]) <= {1, 4294967297}
    ids = [t.target_id for t in result.targets]
    assert len(ids) == len(set(ids))



# ---- 生成 ----

def _run(run_dir):
    """按约束目录现跑一遍生成（给需要 monkeypatch 求解器的测试用）。"""
    _path, effective, targets, result = run_generate(run_dir)
    return effective, targets, result


def test_param_domain_keeps_declared_acl_dtype_names():
    effective = effective_rule(constraints(ABS))
    domain, dropped = build_param_domain(effective)
    params = domain["parameters"]
    assert "self" in params and "out" in params
    # 声明里是 ACL 名（FLOAT32…），求解器要靠 data_dtype_map 映射，不能提前转成项目名
    assert "FLOAT32" in params["self"]["dtype"]
    assert "fp32" not in params["self"]["dtype"]
    # 求解器不支持 / 映射不了的 dtype 被丢掉并留痕（COMPLEX32 映射不到，COMPLEX64 不在 TYPE_CONFIG）
    assert "COMPLEX32" in dropped["self"]
    assert "COMPLEX64" in dropped["self"]
    assert dtype_supported_by_solver("fp32") is True
    assert dtype_supported_by_solver("complex64") is False


def test_pins_are_appended_to_a_copy_only():
    effective = effective_rule(constraints(ABS))
    before = len(effective.constraints_in_parameters or [])
    targets = derive_targets(load_spec(), subjects_of(constraints(ABS)),
                             effective_rule=effective)
    bottom = next(t for t in targets.targets if t.kind == KIND_BOUNDARY_BOTTOM)
    pins = target_pins(bottom, bottom.main_tensor)
    pinned = rule_with_pins(effective, pins)

    assert pinned is not effective
    assert len(effective.constraints_in_parameters or []) == before
    assert len(pinned.constraints_in_parameters) == before + len(pins)
    exprs = [p.expr for p in pins]
    assert f'len({bottom.main_tensor}.shape) == {bottom.ndim}' in exprs
    assert any(".shape[0] == 1" in e for e in exprs)
    assert any(".dtype ==" in e for e in exprs)


def test_rank0_pins_have_no_axis_constraints():
    effective = effective_rule(constraints(ABS))
    targets = derive_targets(load_spec(), subjects_of(constraints(ABS)),
                             effective_rule=effective)
    rank0 = next(t for t in targets.targets if t.kind == KIND_RANK0)
    pins = target_pins(rank0, rank0.main_tensor)
    exprs = [p.expr for p in pins]
    assert exprs[0] == f"len({rank0.main_tensor}.shape) == 0"
    assert not any(".shape[" in e for e in exprs)


def test_abs_bottom_and_rank0_hit(abs_result):
    effective, targets, result = abs_result

    assert result.main_tensor and result.main_tensor["name"] == "self"
    assert all(o.status in ALLOWED_STATUSES for o in result.outcomes)

    by_kind = {}
    for outcome in result.outcomes:
        by_kind.setdefault(outcome.kind, []).append(outcome)

    for outcome in by_kind[KIND_BOUNDARY_BOTTOM]:
        if not dtype_supported_by_solver(outcome.evidence["dtype"]):
            # 生成器能力缺口：complex64/128 无法声明变量 → ENGINE_ERROR，不是豁免
            assert outcome.status == STATUS_ENGINE_ERROR, outcome.evidence
            assert outcome.reason == REASON_DTYPE_NOT_SUPPORTED
            assert outcome.case is None
            continue
        assert outcome.status == STATUS_HIT, outcome.evidence
        case = outcome.case
        main = next(e for e in case["inputs"] if e["name"] == "self")
        assert main["shape"] == [1] * outcome.evidence["ndim"]
        assert main["dtype"] == outcome.evidence["dtype"]
        assert case["special_value"]["rule_id"] == outcome.rule_id
        assert case["special_value"]["metadata_only"] is False

    for outcome in by_kind[KIND_RANK0]:
        if not dtype_supported_by_solver(outcome.evidence["dtype"]):
            assert outcome.status == STATUS_ENGINE_ERROR, outcome.evidence
            assert outcome.reason == REASON_DTYPE_NOT_SUPPORTED
            assert outcome.case is None
            continue
        assert outcome.status == STATUS_HIT, outcome.evidence
        main = next(e for e in outcome.case["inputs"] if e["name"] == "self")
        assert main["shape"] == []

    # 六类规则全部实现：不能再出现未实现状态
    assert all(o.status != STATUS_NOT_IMPLEMENTED for o in result.outcomes)


def test_abs_ledger_is_serializable_and_counts_match(abs_result):
    _, targets, result = abs_result
    payload = result.plan_dict()
    json.dumps(payload)  # 必须能直接落盘
    counts = payload["counts"]
    assert counts["planned"] == len(result.outcomes)
    # METADATA_ONLY 的用例同样落盘（只是标记超限），所以用例数 = HIT + METADATA_ONLY
    assert counts[STATUS_HIT] + counts["METADATA_ONLY"] == len(result.cases())
    assert "excluded_by_matrix" in payload and "not_generated" in payload


def test_foreach_list_main_tensor_element_scope(foreach_result):
    effective, targets, result = foreach_result
    if result.main_tensor is None or not result.main_tensor.get("is_list_tensor"):
        pytest.skip("该夹具的主 Tensor 不是 list(Tensor)")

    for outcome in result.outcomes:
        if outcome.kind not in (KIND_BOUNDARY_BOTTOM, KIND_RANK0):
            continue
        assert outcome.status in ALLOWED_STATUSES
        if outcome.status != STATUS_HIT:
            continue
        main = next(e for e in outcome.case["inputs"]
                    if e["name"] == result.main_tensor["name"])
        # 规则 1–5 作用于元素：列表长度不硬钉，由基线 / 求解器按算子约束决定
        assert int(main["length"] or 0) >= 1
        assert main["shape"] == ([1] * outcome.evidence["ndim"]
                                 if outcome.kind == KIND_BOUNDARY_BOTTOM else [])


def test_baseline_failure_marks_everything_gap(monkeypatch):
    def _always_fail(self, case, operator_rule_instance, param_domain_data,
                     param_combinations=None, dump_case=False, dim_axes_scene=None):
        return False, case

    monkeypatch.setattr(CapturingCaseGenerator, "correct_case", _always_fail)
    _, targets, result = _run(ABS)

    assert result.outcomes
    assert all(o.status == STATUS_GAP for o in result.outcomes)
    assert all(o.reason == REASON_BASELINE_UNSOLVABLE for o in result.outcomes)
    assert all(o.case is None for o in result.outcomes)
    assert any(note.get("kind") == "baseline" for note in result.notes)


def _by_kind(result):
    grouped = {}
    for outcome in result.outcomes:
        grouped.setdefault(outcome.kind, []).append(outcome)
    return grouped


def test_empty_and_top_are_implemented(abs_result):
    _, _, result = abs_result
    kinds = _by_kind(result)
    assert KIND_EMPTY in kinds and KIND_BOUNDARY_TOP in kinds
    # 本切片已实现：不能再出现 NOT_IMPLEMENTED
    for kind in (KIND_EMPTY, KIND_BOUNDARY_TOP):
        assert all(o.status != STATUS_NOT_IMPLEMENTED for o in kinds[kind])


def test_empty_targets_have_exactly_one_zero_axis(abs_result):
    _, _, result = abs_result
    for outcome in _by_kind(result)[KIND_EMPTY]:
        if not dtype_supported_by_solver(outcome.evidence["dtype"]):
            assert outcome.status == STATUS_ENGINE_ERROR
            assert outcome.reason == REASON_DTYPE_NOT_SUPPORTED
            continue
        assert outcome.status in (STATUS_HIT, STATUS_METADATA_ONLY), outcome.evidence
        main = next(e for e in outcome.case["inputs"] if e["name"] == "self")
        shape = [int(v) for v in main["shape"]]
        assert len(shape) == outcome.evidence["ndim"]
        zeros = [i for i, v in enumerate(shape) if v == 0]
        assert len(zeros) == 1, shape
        assert all(v >= 1 for i, v in enumerate(shape) if i not in zeros), shape
        assert outcome.axis == zeros[0]
        assert outcome.case["special_value"]["axis"] == zeros[0]


def test_top_targets_byte_accounting(abs_result):
    _, _, result = abs_result
    for outcome in _by_kind(result)[KIND_BOUNDARY_TOP]:
        if not dtype_supported_by_solver(outcome.evidence["dtype"]):
            assert outcome.status == STATUS_ENGINE_ERROR
            continue
        assert outcome.status in (STATUS_HIT, STATUS_METADATA_ONLY), outcome.evidence
        case = outcome.case
        main = next(e for e in case["inputs"] if e["name"] == "self")
        shape = [int(v) for v in main["shape"]]
        hits = [i for i, v in enumerate(shape) if v == TOP_AXIS]
        assert len(hits) == 1, shape
        assert all(v == 1 for i, v in enumerate(shape) if i not in hits), shape
        assert outcome.axis == hits[0]
        # 字节口径：单用例全部张量合计（Abs 的 out 与 self shape 绑定，会一起变大）
        assert case["special_value"]["tensor_bytes"] is not None
        if case["special_value"]["tensor_bytes"] > BYTE_LIMIT:
            assert outcome.status == STATUS_METADATA_ONLY
            assert case["special_value"]["metadata_only"] is True
            assert case["special_value"]["reason"] == "INPUT_RESOURCE_LIMIT_EXCEEDED"
        else:
            assert outcome.status == STATUS_HIT
            assert case["special_value"]["metadata_only"] is False


def test_top_dtype_size_decides_metadata_only(abs_result):
    """8 字节 dtype 的 top（self+out 合计 68.7 GB）必然 METADATA_ONLY；int8（8.6 GB）可执行。"""
    _, _, result = abs_result
    by_dtype = {}
    for outcome in _by_kind(result)[KIND_BOUNDARY_TOP]:
        by_dtype.setdefault(outcome.evidence["dtype"], []).append(outcome)

    for dtype in ("int64", "fp64"):
        if dtype in by_dtype:
            assert all(o.status == STATUS_METADATA_ONLY for o in by_dtype[dtype])
    for dtype in ("int8", "uint8", "bool"):
        if dtype in by_dtype:
            assert all(o.status == STATUS_HIT for o in by_dtype[dtype])


def test_isolation_flags_restored_after_generation(abs_result):
    _, _, result = abs_result
    assert GlobalConfig.SPECIAL_VALUE_ALLOW_ZERO_DIM == frozenset()
    assert GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT is False
    assert result.counts()["planned"] == len(result.outcomes)


def test_ledger_serializable(abs_result, foreach_result):
    for _effective, _targets, result in (abs_result, foreach_result):
        json.dumps(result.plan_dict())


def _of_kind(result, kind):
    return [o for o in result.outcomes if o.kind == kind]


def test_content_modes_are_implemented(abs_result):
    _spec, _targets, result = abs_result
    content = _of_kind(result, KIND_CONTENT)
    assert content
    assert all(o.status != STATUS_NOT_IMPLEMENTED for o in content)


def test_content_is_written_back_and_intact(abs_result):
    _effective, _targets, result = abs_result
    for outcome in _of_kind(result, KIND_CONTENT):
        mode = outcome.evidence["mode"]
        if mode == "random_inf_range":
            continue
        if not dtype_supported_by_solver(outcome.evidence["dtype"]):
            assert outcome.status == STATUS_ENGINE_ERROR
            continue
        assert outcome.status in (STATUS_HIT, STATUS_METADATA_ONLY), outcome.evidence
        main = next(e for e in outcome.case["inputs"] if e["name"] == "self")
        expected = load_spec().content_expressions[mode]
        assert main["range_values"] == expected, (mode, main["range_values"], expected)
        assert outcome.case["special_value"]["mode"] == mode


def test_random_inf_range_is_not_constructible(abs_result):
    _spec, _targets, result = abs_result
    mixed = [o for o in _of_kind(result, KIND_CONTENT)
             if o.evidence["mode"] == "random_inf_range"]
    assert mixed
    for outcome in mixed:
        assert outcome.status == STATUS_NOT_CONSTRUCTIBLE
        assert outcome.reason == REASON_ATK_CANNOT_EXPRESS
        assert outcome.case is None
        assert outcome.evidence.get("probe")


def test_content_shapes_are_not_pinned(abs_result):
    """内容模式只钉 dtype，不钉 shape/rank：求解器可以在约束下调整 shape。"""
    _spec, _targets, result = abs_result
    for outcome in _of_kind(result, KIND_CONTENT):
        if outcome.case is None:
            continue
        main = next(e for e in outcome.case["inputs"] if e["name"] == "self")
        assert isinstance(main["shape"], list)
        assert all(isinstance(v, int) and v >= 1 for v in main["shape"])


def test_list_length_targets(foreach_result):
    _effective, target_set, result = foreach_result
    main_info = result.main_tensor
    if main_info is None or not main_info.get("is_list_tensor"):
        pytest.skip("该夹具的主 Tensor 不是 list(Tensor)")

    lengths = _of_kind(result, KIND_LIST_LENGTH)
    assert lengths
    assert all(o.status != STATUS_NOT_IMPLEMENTED for o in lengths)

    for outcome in lengths:
        if not dtype_supported_by_solver(outcome.evidence["dtype"]):
            assert outcome.status == STATUS_ENGINE_ERROR
            continue
        assert outcome.status in (STATUS_HIT, STATUS_METADATA_ONLY), outcome.evidence
        entry = next(e for e in outcome.case["inputs"]
                     if e["name"] == main_info["name"])
        expected_length = outcome.evidence["length"]
        assert expected_length is not None and expected_length >= 1
        assert int(entry["length"]) == int(expected_length)
        # 元素 shape 取目标 extra.preferred 的首选最小值（不能自己回退成 entry.shape）
        target = next(t for t in target_set.targets if t.target_id == outcome.target_id)
        preferred = (target.extra.get("preferred") or {}).get("shape")
        assert preferred is not None
        assert [int(v) for v in entry["shape"]] == [int(v) for v in preferred]
        assert outcome.case["special_value"]["length"] == expected_length


def test_element_scope_list_targets_record_actual_length(foreach_result):
    """list(Tensor) 主 Tensor 的元素作用域目标：目标记录里记实际列表长度（不是 None）。"""
    _spec, _targets, result = foreach_result
    main_info = result.main_tensor
    if main_info is None or not main_info.get("is_list_tensor"):
        pytest.skip("该夹具的主 Tensor 不是 list(Tensor)")
    checked = 0
    for outcome in result.outcomes:
        if outcome.case is None or outcome.kind == KIND_LIST_LENGTH:
            continue
        entry = next(e for e in outcome.case["inputs"] if e["name"] == main_info["name"])
        assert outcome.case["special_value"]["length"] == entry.get("length")
        assert outcome.evidence["length"] == entry.get("length")
        checked += 1
    assert checked


def test_list_length_never_exceeds_candidate(foreach_result):
    _spec, targets, result = foreach_result
    if result.main_tensor is None or not result.main_tensor.get("is_list_tensor"):
        pytest.skip("该夹具的主 Tensor 不是 list(Tensor)")
    for target in targets.targets:
        if target.kind != KIND_LIST_LENGTH:
            continue
        candidate = int(target.extra.get("length_upper_candidate") or 1)
        for outcome in result.outcomes:
            if outcome.target_id != target.target_id or outcome.case is None:
                continue
            assert int(outcome.evidence["length"]) <= candidate


def _run_length(tmp_path, exprs, *, array_length=None):
    payload = json.loads(constraints(CHUNKCAT).read_text(encoding="utf-8"))
    platform = payload["product_support"][0]
    if array_length is not None:
        payload["inputs"]["tensors"][platform]["array_length"]["value"] = array_length
    entries = payload["constraints_in_parameters"][platform]
    for index, expr in enumerate(exprs, start=1):
        entries.append({
            "id": f"T-{index:03d}", "expr_type": "value_dependency", "expr": expr,
            "relation_params": ["tensors"], "src_text": "synthetic",
            "src_txt_line": [1], "origin": "doc",
        })
    path = tmp_path / "constraints.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    effective = effective_rule(path)
    subjects = subjects_of(path)
    spec = load_spec()
    targets = derive_targets(spec, subjects, effective_rule=effective)
    return generate_special_cases(effective, targets, spec=spec)


def _length_outcomes(result):
    return [o for o in result.outcomes if o.kind == KIND_LIST_LENGTH]


def _note(outcome, kind):
    return next((n for n in outcome.notes if n.get("kind") == kind), None)


def test_max_feasible_length_in_non_interval_set(tmp_path):
    # 声明上界 64（优先于约束文本的 5）→ 上界不可行，必须靠二分落到 5
    result = _run_length(tmp_path, ["len(tensors) in [3, 5]"], array_length=[[1, 64]])
    outcomes = _length_outcomes(result)
    assert outcomes
    for outcome in outcomes:
        assert outcome.status == STATUS_HIT, (outcome.target_id, outcome.reason)
        assert outcome.evidence["length"] == 5
        search = _note(outcome, "length_search")
        assert search["complete"] is True
        assert search["chosen"] == 5
        assert search["candidate"] == 64
        assert search["probes"], "上界不可行时必须留下'存在长度 ≥ v'的探测记录"
        entry = next(e for e in outcome.case["inputs"] if e["name"] == "tensors")
        assert entry["length"] == 5


def test_exact_length_constraint_is_found(tmp_path):
    result = _run_length(tmp_path, ["len(tensors) == 3"])
    outcomes = _length_outcomes(result)
    assert outcomes
    for outcome in outcomes:
        assert outcome.status == STATUS_HIT, (outcome.target_id, outcome.reason)
        assert outcome.evidence["length"] == 3
        assert _note(outcome, "length_search")["chosen"] == 3


@pytest.fixture(scope="module")
def engineering_clamp_run(tmp_path_factory):
    work = tmp_path_factory.mktemp("length_clamp")
    result = _run_length(
        work,
        ["sum(tensors.shape[0] for i in range(len(tensors))) > 0"],
        array_length=[[1, 1024]],
    )
    return work, result


def test_engineering_clamp_is_recorded_not_treated_as_max(engineering_clamp_run):
    _work, result = engineering_clamp_run
    outcomes = _length_outcomes(result)
    assert outcomes
    for outcome in outcomes:
        assert outcome.status != STATUS_ENGINE_ERROR, (outcome.target_id, outcome.reason)
        blocked = _note(outcome, "length_upper_blocked")
        assert blocked is not None, "被工程限额挡住时必须记 length_upper_blocked"
        assert blocked["blocked_by"] == "engineering_limit"
        assert blocked["candidate"] == 1024
        assert blocked["limit"] == 128
        assert blocked["expr"] == "len(tensors) <= 128"
        # 工程限额下能构造的最大长度不超过限额；它不是"已证实的最大可行长度"
        assert 1 <= outcome.evidence["length"] <= 128


def test_validator_treats_engineering_clamp_as_not_green(engineering_clamp_run):
    """校验器独立复算工程限额（不信目标记录 note）：被挡住就不能算全绿。"""
    from scripts.validate_atk_special_value import validate

    work, result = engineering_clamp_run
    plan_path = work / "special_value_plan.json"
    cases_path = work / "cases_special.json"
    plan_path.write_text(json.dumps(result.plan_dict(), ensure_ascii=False), encoding="utf-8")
    cases_path.write_text(json.dumps(result.cases(), ensure_ascii=False), encoding="utf-8")

    report = validate(work / "constraints.json", plan_path, cases_path,
                      platform="Atlas A2系列产品")

    assert report["errors"] == [], report["errors"]
    assert "LENGTH_UPPER_BLOCKED" in report["not_green"]
    assert report["ok"] is False


def _run_minimal(tmp_path):
    payload = json.loads(constraints(CHUNKCAT).read_text(encoding="utf-8"))
    aux = json.loads(json.dumps(payload["outputs"]["out"]))
    platform = payload["product_support"][0]
    aux[platform]["description"] = "与任何张量都没有 shape 关系的自由输出（模拟 dstTensor）"
    payload["outputs"]["aux"] = aux
    path = tmp_path / "constraints.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    effective = effective_rule(path)
    subjects = subjects_of(path)
    spec = load_spec()
    targets = derive_targets(spec, subjects, effective_rule=effective)
    return generate_special_cases(effective, targets, spec=spec)


def _entry(case, name):
    return next(e for e in case["inputs"] if e["name"] == name)


@pytest.fixture(scope="module")
def minimal_pins_result(tmp_path_factory):
    return _run_minimal(tmp_path_factory.mktemp("minimal_pins"))


def test_free_non_main_tensors_stay_small(minimal_pins_result):
    result = minimal_pins_result
    cases = [o for o in result.outcomes if o.case is not None]
    assert cases
    for outcome in cases:
        for entry in outcome.case["inputs"]:
            if entry["name"] == MAIN or entry.get("type") not in ("tensor", "tensors"):
                continue
            shape = entry.get("shape") or []
            assert math.prod(shape) <= NON_MAIN_ELEMENT_CAP, (
                outcome.target_id, entry["name"], shape)


def test_main_tensor_takes_preferred_minimal_shape(minimal_pins_result):
    result = minimal_pins_result
    for outcome in result.outcomes:
        if outcome.case is None:
            continue
        main = _entry(outcome.case, MAIN)
        if outcome.kind == KIND_BOUNDARY_BOTTOM:
            assert all(value == 1 for value in main["shape"]), outcome.target_id
        if outcome.kind == KIND_CONTENT:
            assert all(value == 1 for value in main["shape"]), outcome.target_id


def test_minimal_level_is_recorded_and_statuses_unchanged(minimal_pins_result):
    result = minimal_pins_result
    levels = set()
    for outcome in result.outcomes:
        if outcome.case is None:
            continue
        assert outcome.status in (STATUS_HIT, STATUS_METADATA_ONLY), outcome.target_id
        for note in outcome.notes:
            if note.get("kind") == "minimal_pins":
                levels.add(note["level"])
    # 至少有一条用例在 level 2（全部非主 Tensor 钉基线）就解出来
    assert 2 in levels


def _main_entry(case, name="self"):
    return next(e for e in case["inputs"] if e["name"] == name)


def test_content_targets_are_constructed(bmm_result):
    _path, result = bmm_result
    content = [o for o in result.outcomes if o.kind == KIND_CONTENT
               and o.evidence.get("mode") != "random_inf_range"]
    assert content
    for outcome in content:
        assert outcome.status == STATUS_HIT, (outcome.target_id, outcome.reason,
                                              outcome.evidence.get("attempts"))


def test_transposed_main_tensor_is_kept_with_logical_target(bmm_result):
    """解出转置态时，用例落物理 shape + 转置标记；逻辑 shape 仍满足目标。"""
    _path, result = bmm_result
    transposed = []
    for outcome in result.outcomes:
        if outcome.case is None:
            continue
        entry = _main_entry(outcome.case)
        if not entry.get("is_transpose"):
            continue
        transposed.append(outcome)
        perm = entry["transpose_id"]
        logical = [entry["shape"][index] for index in perm]
        if outcome.kind == "empty":
            assert logical.count(0) == 1
        else:
            assert all(value >= 1 for value in logical)
    assert transposed, "该夹具的 self_transposed 会被解成 True，应至少有一条转置用例"


def test_exempt_targets_are_genuinely_unsat(bmm_result):
    """boundary_top / boundary_bottom 记 EXEMPT 的依据：K 必须是 16 的整数倍。"""
    _path, result = bmm_result
    exempt = [o for o in result.outcomes if o.status == STATUS_EXEMPT]
    assert exempt
    for outcome in exempt:
        assert outcome.reason == "SOLVER_UNSAT"
        assert outcome.evidence["kind"] == "z3_unsat"
        assert all(item["status"] == STATUS_EXEMPT for item in outcome.evidence["attempts"])


def test_validator_accepts_transposed_cases(bmm_result, tmp_path):
    from scripts.validate_atk_special_value import validate

    path, result = bmm_result
    plan_path = tmp_path / "special_value_plan.json"
    cases_path = tmp_path / "cases_special.json"
    plan_path.write_text(json.dumps(result.plan_dict(), ensure_ascii=False), encoding="utf-8")
    cases_path.write_text(json.dumps(result.cases(), ensure_ascii=False), encoding="utf-8")

    report = validate(path, plan_path, cases_path)

    assert report["errors"] == [], report["errors"]
    assert report["applicable"] is True
    assert report["coverage"]["constructed"] == len(result.cases())


def test_entries_convert_transposed_tensors_to_logical_view():
    from scripts.validate_atk_special_value import _entries

    case = {"inputs": [
        {"name": "self", "type": "tensor", "dtype": "fp16", "shape": [1, 16, 1],
         "range_values": 0, "is_transpose": True, "transpose_id": [0, 2, 1]},
        {"name": "out", "type": "tensor", "dtype": "fp16", "shape": [1, 1, 16],
         "range_values": 0},
    ]}
    entries = _entries(case)

    assert entries["self"].shape == [1, 1, 16]
    assert entries["self"].is_transpose is False
    assert entries["out"].shape == [1, 1, 16]


def _tensor(name="x"):
    solver = z3.Solver()
    var = TensorVar(name, solver, dtype="fp32", allowed_dtypes=["fp32"],
                    allowed_formats=["ND"], range_value=0)
    return solver, var


def _list_tensor(name="xs", length=1):
    solver = z3.Solver()
    var = TensorListVar(name, solver, dtype="fp32", allowed_dtypes=["fp32"],
                        allowed_formats=["ND"], range_value=0, length=length)
    return solver, var


def _pin_zero_dim(solver, shape_seq):
    solver.add(z3.Length(shape_seq) == 1)
    solver.add(shape_seq[0] == 0)


def test_default_still_forbids_zero_dim():
    solver, var = _tensor("x")
    _pin_zero_dim(solver, var.shape)
    assert solver.check() == z3.unsat


def test_exempt_param_allows_zero_dim():
    with special_value_solver_scope(allow_zero_dim=frozenset({"x"})):
        solver, var = _tensor("x")
        _pin_zero_dim(solver, var.shape)
        assert solver.check() == z3.sat


def test_exemption_is_per_param():
    with special_value_solver_scope(allow_zero_dim=frozenset({"y"})):
        solver, var = _tensor("x")
        _pin_zero_dim(solver, var.shape)
        assert solver.check() == z3.unsat


def test_exempt_still_forbids_negative_dims():
    with special_value_solver_scope(allow_zero_dim=frozenset({"x"})):
        solver, var = _tensor("x")
        solver.add(z3.Length(var.shape) == 1)
        solver.add(var.shape[0] == -3)
        assert solver.check() == z3.unsat


def test_list_tensor_follows_same_rule():
    solver, var = _list_tensor("xs")
    _pin_zero_dim(solver, var.elem_shape)
    assert solver.check() == z3.unsat

    with special_value_solver_scope(allow_zero_dim=frozenset({"xs"})):
        solver2, var2 = _list_tensor("xs")
        _pin_zero_dim(solver2, var2.elem_shape)
        assert solver2.check() == z3.sat


def test_scope_restores_flags_on_exception():
    before_zero = GlobalConfig.SPECIAL_VALUE_ALLOW_ZERO_DIM
    before_exempt = GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT
    before_record = GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES

    with pytest.raises(RuntimeError):
        with special_value_solver_scope(allow_zero_dim=frozenset({"x"}),
                                        exempt_element_limit=True):
            assert GlobalConfig.SPECIAL_VALUE_ALLOW_ZERO_DIM == frozenset({"x"})
            assert GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT is True
            raise RuntimeError("boom")

    assert GlobalConfig.SPECIAL_VALUE_ALLOW_ZERO_DIM == before_zero
    assert GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT == before_exempt
    assert GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES == before_record


def test_scope_defaults_do_not_change_global_state():
    before_zero = GlobalConfig.SPECIAL_VALUE_ALLOW_ZERO_DIM
    before_exempt = GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT
    with special_value_solver_scope():
        pass
    assert GlobalConfig.SPECIAL_VALUE_ALLOW_ZERO_DIM == before_zero
    assert GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT == before_exempt


def test_related_params_follows_non_tensor_intermediate():
    """张量关系经 aclIntArray 等非张量参数中转时也要连起来（aclnnExpand 同形）。"""
    from types import SimpleNamespace

    exprs = [
        "len(size) >= len(self.shape)",
        "all(self.shape[i] == size.range_value[i + len(size) - len(self.shape)] "
        "or self.shape[i] == 1 for i in range(len(self.shape)))",
        "out.shape == size.range_value",
        "self.dtype == out.dtype",
    ]
    effective = SimpleNamespace(
        constraints_in_parameters=[SimpleNamespace(expr=e) for e in exprs])
    partners = related_params(effective, "self", ["self", "size", "out"])
    assert {"size", "out"} <= partners

    # 纯取值关系（没有 shape / len 引用）不应把张量连成伙伴
    only_value = SimpleNamespace(
        constraints_in_parameters=[SimpleNamespace(expr="out.range_value == self.range_value")])
    assert related_params(only_value, "self", ["self", "out"]) == set()


def test_on_target_reports_progress(tmp_path):
    payload = json.loads(constraints(CHUNKCAT).read_text(encoding="utf-8"))
    path = tmp_path / "constraints.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    effective = effective_rule(path)
    subjects = subjects_of(path)
    spec = load_spec()
    targets = derive_targets(spec, subjects, effective_rule=effective)
    planned = sum(1 for target in targets.targets if target.status == STATUS_PLANNED)
    calls = []

    result = generate_special_cases(
        effective, targets, spec=spec,
        on_target=lambda done, total: calls.append((done, total)))

    assert planned > 0
    assert len(result.outcomes) == planned
    assert calls == [(done, planned) for done in range(planned + 1)]
