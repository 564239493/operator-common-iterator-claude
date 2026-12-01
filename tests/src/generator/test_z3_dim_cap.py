# -*- coding: utf-8 -*-
"""shape 每一维不超过 65535、tensorList 总量不超过 25 亿、词表大小池的值不受 65535 限制。

运行：.venv/Scripts/python.exe -m pytest tests/src/generator/test_z3_dim_cap.py
"""
from types import SimpleNamespace

import pytest
import z3

from agent.generators.common_model_definition import ValueWithSrcText
from agent.generators.common_utils.logger_util import init_logger
from agent.generators.data_definition.constants import ParamModelConfig
from agent.generators.operator_param_models.case_generate import CaseGenerate
from agent.generators.operator_param_models.param_shape_models import ParamShapeModel
from agent.generators.param_constraint_solve.param_constraint_utils import ParamConstraintUtils
from agent.generators.param_constraint_solve.z3_expression_solver_utils import Z3ConstraintBuilder

CAP = ParamModelConfig.TENSOR_SHAPE_MAX_VALUE


@pytest.fixture(scope="module", autouse=True)
def _logger(tmp_path_factory):
    # 生成器模块的 LazyLogger 需要显式初始化（与真实运行一致）。
    init_logger(log_name="test_z3_dim_cap", log_dir=str(tmp_path_factory.mktemp("logs")))


def _dim_cap_utils(dims):
    """只带这两个方法用到的字段的 ParamConstraintUtils：dims = {参数名: 文档维度数}。"""
    utils = object.__new__(ParamConstraintUtils)
    utils.operator_name = "aclnnDimCap"
    utils.case_generate_instance = CaseGenerate(operator_name="aclnnDimCap", params_role={})
    utils._expr_param_names = list(dims)
    utils.inter_param_constraints = []
    utils.case_input_map = {name: SimpleNamespace(type="tensor") for name in dims}
    utils.operator_rule_data = SimpleNamespace(
        inputs={name: SimpleNamespace(dimensions=ValueWithSrcText(value=dim)) for name, dim in dims.items()},
        outputs={},
    )
    return utils


def _apply_dim_cap(utils, builder, json_exprs):
    """按 solve_z3_constraints 的顺序执行：先加文档约束，再加每一维 <= 65535 的条件，最后处理冲突。

    返回冲突处理后保留下来的条件。
    """
    builder.add_constraints({f"json:{e}": e for e in json_exprs})
    static = []
    utils.build_shape_dim_cap_constraint(
        static, builder,
        utils._shape_dim_cap_exempt_params(builder, [SimpleNamespace(expr=e) for e in json_exprs]))
    kept = []
    utils.choice_no_conflicts_expr_core(builder=builder, param_union_expr=kept, param_static_expr_list=static)
    return kept


# ---------------------------------------------------------------------------
# Z3 求解：每一维 <= 65535
# ---------------------------------------------------------------------------


def _all(name):
    return f"all(d <= {CAP} for d in {name}.shape)"


def test_all_dims_capped_at_65535():
    utils = _dim_cap_utils({"y": 2})
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("y", "tensor", dtype="fp16")

    kept = _apply_dim_cap(utils, builder, ["len(y.shape) == 2"])

    assert kept == [_all("y")]
    result = builder.solve()
    assert all(d <= CAP for d in result["y"]["shape"])
    builder.solver.push()
    builder.solver.add(builder.var_map["y"].shape[0] >= CAP + 1)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_doc_forced_value_wins_only_for_that_tensor():
    """文档要求 x.shape[0] 等于 100000：x 的 65535 条件被丢掉、仍能求出解；无关的张量 z 照常限制。"""
    utils = _dim_cap_utils({"x": 2, "z": 2})
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", "tensor", dtype="fp16")
    builder.declare_var("z", "tensor", dtype="fp16")

    kept = _apply_dim_cap(utils, builder, ["len(x.shape) == 2", "len(z.shape) == 2", "x.shape[0] == 100000"])

    assert kept == [_all("z")]
    result = builder.solve()
    assert result["x"]["shape"][0] == 100000
    assert all(d <= CAP for d in result["z"]["shape"])


def test_cap_survives_when_pool_preference_is_dropped():
    """候选池给的初值和文档约束冲突被丢掉时，不冲突的 65535 限制要保留。

    否则 Z3 重新取值时又可能取到很大。
    """
    utils = _dim_cap_utils({"x": 1})
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", "tensor", dtype="fp16")
    builder.add_constraints({"json:c1": "len(x.shape) == 1", "json:c2": "x.shape[0] >= 60000"})
    kept = []
    utils.choice_no_conflicts_expr_core(
        builder=builder, param_union_expr=kept,
        param_static_expr_list=["x.shape == [16]", _all("x")])

    assert kept == [_all("x")]
    assert 60000 <= builder.solve()["x"]["shape"][0] <= CAP


def test_one_condition_per_tensor_and_it_holds_for_any_rank():
    utils = _dim_cap_utils({"a": [2, 3], "b": "N/A"})
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", "tensor", dtype="fp16")
    builder.declare_var("b", "tensor", dtype="fp16")

    static = []
    utils.build_shape_dim_cap_constraint(static, builder, exempt_params=set())

    # 文档给不给维度数都一样：每个 tensor 一条，且不管是几维都要限制住
    assert static == [_all("a"), _all("b")]
    utils.choice_no_conflicts_expr_core(builder=builder, param_union_expr=[], param_static_expr_list=static)
    for rank in (2, 4):
        builder.solver.push()
        builder.solver.add(z3.Length(builder.var_map["b"].shape) == rank,
                           builder.var_map["b"].shape[rank - 1] >= CAP + 1)
        assert builder.solver.check() == z3.unsat, f"rank={rank}"
        builder.solver.pop()


def test_exempt_survives_without_case_generate_instance():
    """没有 case_generate_instance 时，也照样能找出不加限制的参数。"""
    utils = _dim_cap_utils({"vocabLogits": 2, "target": 1})
    del utils.case_generate_instance
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("vocabLogits", "tensor", dtype="fp16")
    builder.declare_var("target", "tensor", dtype="fp16")

    assert utils._shape_dim_cap_exempt_params(builder, []) == {"vocabLogits"}


# ---------------------------------------------------------------------------
# Z3 求解：词表类参数不加 65535 限制
# ---------------------------------------------------------------------------


def test_exempt_pool_param_and_shape_equal_partner_skip_cap():
    utils = _dim_cap_utils({"vocabLogits": 2, "expLogits": 2, "target": 1})
    builder = Z3ConstraintBuilder(timeout_ms=0)
    for name in ("vocabLogits", "expLogits", "target"):
        builder.declare_var(name, "tensor", dtype="fp16")

    exempt = utils._shape_dim_cap_exempt_params(builder, [
        SimpleNamespace(expr="expLogits.shape == vocabLogits.shape"),
        SimpleNamespace(expr="vocabLogits.shape[:-1] == target.shape"),  # 只比较部分维，不算整个 shape 相等
    ])
    static = []
    utils.build_shape_dim_cap_constraint(static, builder, exempt)

    assert exempt == {"vocabLogits", "expLogits"}
    assert static == [_all("target")]


def test_tensor_list_whole_shape_equality_also_propagates():
    """tensorList 的整个 shape 相等也写成 X.shape == Y.shape，同样不加限制。

    注意候选池按 shape_definitions.json 里 role_rules 的顺序匹配、取第一个命中的规则：
    名字里含 weight 的参数会先命中 power_of_2，而不是 vocab_size（候选池取值那边也是如此）。
    """
    utils = _dim_cap_utils({"vocabTables": 2, "tables": 2})
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("vocabTables", "tensor_list", dtype="fp16", length=4)
    builder.declare_var("tables", "tensor_list", dtype="fp16", length=4)

    exempt = utils._shape_dim_cap_exempt_params(
        builder, [SimpleNamespace(expr="tables.shape == vocabTables.shape")])

    assert exempt == {"vocabTables", "tables"}


def test_exempt_axis_follows_doc_range_not_cap():
    """文档给词表维的范围是 [16, 204800]：和它 shape 相等的参数也不能把它限制回 65535。"""
    utils = _dim_cap_utils({"vocabLogits": 2, "expLogits": 2})
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("vocabLogits", "tensor", dtype="bf16")
    builder.declare_var("expLogits", "tensor", dtype="bf16")

    _apply_dim_cap(utils, builder, ["len(vocabLogits.shape) == 2",
                                    "16 <= vocabLogits.shape[1] <= 204800",
                                    "expLogits.shape == vocabLogits.shape"])
    builder.solver.push()
    builder.solver.add(builder.var_map["vocabLogits"].shape[1] == 204800)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()


def test_shape_equality_between_normal_params_is_still_capped():
    """两个普通参数的 X.shape == Y.shape 不算豁免：两边都照常限制 <= 65535。"""
    utils = _dim_cap_utils({"x": 2, "y": 2})
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", "tensor", dtype="fp16")
    builder.declare_var("y", "tensor", dtype="fp16")

    # 维度数要给定，否则 Z3 会把 shape 解成空序列来绕开对 shape[0] 的限制（与真实管线一致：文档给了维度数都会硬钉）
    kept = _apply_dim_cap(utils, builder, ["len(x.shape) == 2", "x.shape == y.shape"])

    assert kept == [_all("x"), _all("y")]
    builder.solver.push()
    builder.solver.add(builder.var_map["y"].shape[0] >= CAP + 1)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


# ---------------------------------------------------------------------------
# 候选池取值：词表池的值不截断
# ---------------------------------------------------------------------------


def test_pool_path_keeps_exempt_pool_values():
    model = ParamShapeModel("aclnnDimCap")
    assert model.get_strategy_pool("Typical", "vocabParallelLogits")[2] == "vocab_size"

    values = [model.typical_strategy(1, "vocabParallelLogits")[0] for _ in range(4)]

    assert values == model.shape_pools["vocab_size"] == [32000, 50257, 100000, 150000]


def test_pool_path_still_clips_non_exempt_pools(monkeypatch):
    monkeypatch.setattr(ParamModelConfig, "SHAPE_DIM_CAP_EXEMPT_POOLS", [])
    model = ParamShapeModel("aclnnDimCap")

    values = [model.typical_strategy(1, "vocabParallelLogits")[0] for _ in range(4)]

    assert values == [32000, 50257, CAP, CAP]


def test_pool_path_clamps_tensor_list_length_to_total_limit():
    """候选池阶段就把张数压到 单张乘积 × 张数 < 25亿，初值不再和 Z3 里的总量限制冲突。"""
    gen = CaseGenerate(operator_name="aclnnDimCap", params_role={})
    gen.generate_param_shape = lambda *a, **k: [4096, 128, 128]  # 单张 67,108,864 个元素
    gen.generate_param_range = lambda *a, **k: [0.0]
    attr = dict(param_type="tensors", dtype="FLOAT16", length=1024, range_value_profile="Zero",
                shape_property=SimpleNamespace(dim_count=3, dim_value_profile="Typical"), format="ND")

    assert gen.generate_case({"x": SimpleNamespace(**attr)}).inputs[0].length == 37  # 38 张就超 25亿
    assert gen.generate_case({"x": SimpleNamespace(**{**attr, "length": 4})}).inputs[0].length == 4


# ---------------------------------------------------------------------------
# tensorList 总量
# ---------------------------------------------------------------------------


def test_tensor_list_total_limit_in_z3():
    """单张 800 万元素 × 312 张 = 24.96 亿，能求出解；313 张 = 25.04 亿，超限无解。"""
    for length, expected in ((312, z3.sat), (313, z3.unsat)):
        builder = Z3ConstraintBuilder(timeout_ms=0)
        builder.declare_var("x", "tensor_list", dtype="fp16", length=length)
        elem_shape = builder.var_map["x"].elem_shape
        builder.solver.add(z3.Length(elem_shape) == 2, elem_shape[0] == 2000, elem_shape[1] == 4000)

        assert builder.solver.check() == expected, f"len={length}"
