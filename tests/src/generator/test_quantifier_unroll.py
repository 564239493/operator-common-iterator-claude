"""all()/any() 定长展开（生成期）测试。

覆盖两部分：
1. `resolve_static_lengths`：从约束文本与组合期硬钉长度解析唯一长度；
2. `ASTtoZ3Converter`：长度静态确定时把量词展开成逐元素 And/Or，语义等价。
"""

import ast
from types import SimpleNamespace

import pytest
import z3

from agent.generators.atk_common_utils.case_config import InputCaseConfig
from agent.generators.common_utils.logger_util import init_logger
from agent.generators.data_definition.constants import ParamModelConfig
from agent.generators.param_constraint_solve.case_expr_evaluator import _DataRange, build_namespace, eval_constraint
from agent.generators.param_constraint_solve.expression_preprocess_utils import (
    ASTtoZ3Converter,
)
from agent.generators.param_constraint_solve.param_constraint_utils import (
    ParamConstraintUtils,
    _rank_upper_from_exprs,
    _shape_ref_names,
    resolve_static_lengths,
)
from agent.generators.param_constraint_solve.z3_expression_solver_utils import (
    MAX_STATIC_UNROLL,
    Z3ConstraintBuilder,
)

DEFAULT_TENSOR_SHAPE_DIM_MAX = ParamModelConfig.DEFAULT_TENSOR_SHAPE_DIM_MAX


@pytest.fixture(scope="module", autouse=True)
def _logger(tmp_path_factory):
    # 生成器模块的 LazyLogger 需要显式初始化（与真实运行一致）。
    init_logger(log_name="test_quantifier_unroll", log_dir=str(tmp_path_factory.mktemp("logs")))
    yield


def _convert(builder, expr):
    return ASTtoZ3Converter(builder).visit(ast.parse(expr, mode="eval").body)


def test_probe_unroll_limit_matches_generator():
    # probe_param_pins 是纯标准库脚本，不 import 生成器；两处上限须人工保持一致。
    from scripts import probe_param_pins as pp

    assert pp.UNROLL_LIMIT == MAX_STATIC_UNROLL


# ---------------------------------------------------------------------------
# resolve_static_lengths
# ---------------------------------------------------------------------------


def test_exact_equality_gives_length():
    assert resolve_static_lengths(["len(a) == 2"]) == {"a": 2}
    assert resolve_static_lengths(["2 == len(a)"]) == {"a": 2}


def test_equality_chain_propagates_length():
    exprs = ["len(a) == len(b) and len(b) == 3"]
    assert resolve_static_lengths(exprs) == {"a": 3, "b": 3}


def test_chained_comparison_is_supported():
    assert resolve_static_lengths(["len(a) == len(b) == 2"]) == {"a": 2, "b": 2}


def test_length_attribute_form_is_supported():
    assert resolve_static_lengths(["a.length == 4"]) == {"a": 4}


def test_disjunctive_constraint_is_ignored():
    # or/not/if-else 只保证某分支成立，不能据此断言长度。
    assert resolve_static_lengths(["len(a) == 2 or len(a) == 3"]) == {}
    assert resolve_static_lengths(["not (len(a) == 2)"]) == {}
    assert resolve_static_lengths(["len(a) == (2 if flag else 3)"]) == {}


def test_interval_and_set_bounds_are_not_static():
    assert resolve_static_lengths(["2 <= len(a) <= 4"]) == {}
    assert resolve_static_lengths(["len(a) in [2, 3]"]) == {}
    assert resolve_static_lengths(["len(a) >= 2"]) == {}


def test_presence_guard_does_not_block_conjunction():
    assert resolve_static_lengths(["(x is not None) and len(a) == 4"]) == {"a": 4}


def test_hard_lengths_are_used_and_conflicts_drop():
    assert resolve_static_lengths([], {"a": 5}) == {"a": 5}
    # 组合期硬钉 5 与约束 len(a) == 2 冲突：不展开，交给 Z3 判 UNSAT。
    assert resolve_static_lengths(["len(a) == 2 and len(a) == len(b)"], {"a": 5}) == {}


def test_hard_length_propagates_to_equality_group():
    assert resolve_static_lengths(["len(a) == len(b)"], {"a": 3}) == {"a": 3, "b": 3}


def test_over_limit_length_is_not_unrolled():
    assert resolve_static_lengths([f"len(a) == {MAX_STATIC_UNROLL + 1}"]) == {}


def test_invalid_expression_is_ignored():
    assert resolve_static_lengths(["len(a) ==", "# TODO: len(a) == 2"]) == {}


# ---------------------------------------------------------------------------
# 转换器展开 + 语义等价
# ---------------------------------------------------------------------------


def _list_builder(static_lengths=None):
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="list", dtype="int32", length=None)
    if static_lengths:
        builder.set_static_lengths(static_lengths)
    return builder


def test_all_is_unrolled_to_and():
    builder = _list_builder({"a": 3})
    expr = _convert(builder, "all(v >= 0 for v in a.range_value)")
    assert not z3.is_quantifier(expr)
    assert z3.is_and(expr)
    assert len(expr.children()) == 3
    assert builder.unrolled_quantifiers == [{"param": "a", "kind": "all", "length": 3}]


def test_any_is_unrolled_to_or():
    builder = _list_builder({"a": 3})
    expr = _convert(builder, "any(v == 7 for v in a.range_value)")
    assert z3.is_or(expr)
    assert len(expr.children()) == 3


def test_without_static_length_keeps_quantifier():
    builder = _list_builder()
    expr = _convert(builder, "all(v >= 0 for v in a.range_value)")
    assert z3.is_quantifier(expr)
    assert builder.unrolled_quantifiers == []


def test_length_over_limit_keeps_quantifier():
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="list", dtype="int32", length=None)
    # set_static_lengths 会过滤超上限项，转换器仍走量词。
    builder.set_static_lengths({"a": MAX_STATIC_UNROLL + 1})
    expr = _convert(builder, "all(v >= 0 for v in a.range_value)")
    assert z3.is_quantifier(expr)


def test_unrolled_all_matches_quantifier_semantics():
    builder = _list_builder({"a": 3})
    var = builder.var_map["a"].z3_var
    builder.solver.add(z3.Length(var) == 3)
    builder.solver.add(_convert(builder, "all(v >= 0 for v in a.range_value)"))
    # 违反第 2 个元素 → UNSAT；全部非负 → SAT
    builder.solver.push()
    builder.solver.add(var[2] < 0)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()
    assert builder.solver.check() == z3.sat


def test_unrolled_any_matches_quantifier_semantics():
    builder = _list_builder({"a": 2})
    var = builder.var_map["a"].z3_var
    builder.solver.add(z3.Length(var) == 2)
    builder.solver.add(_convert(builder, "any(v == 7 for v in a.range_value)"))
    builder.solver.push()
    builder.solver.add(var[0] != 7, var[1] != 7)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()
    assert builder.solver.check() == z3.sat


def test_constant_range_is_unrolled():
    # 常数界 range() 无需维度个数信息即可确定范围，直接展开。
    builder = _list_builder()
    expr = _convert(builder, "all(v >= 0 for v in range(3))")
    assert not z3.is_quantifier(expr)
    assert z3.is_and(expr)
    assert len(expr.children()) == 3


def test_shape_range_without_rank_bound_keeps_quantifier():
    # 没有文档维度个数范围（dimensions）时推不出上界，保持量词。
    builder = _tensor_builder()
    expr = _convert(builder, "all(self.shape[i] == 1 for i in range(len(self.shape) - 2))")
    assert z3.is_quantifier(expr)
    assert builder.unrolled_quantifiers == []


def test_rank_bounds_feed_int_bounds():
    builder = _tensor_builder({"self.shape": 4})
    converter = ASTtoZ3Converter(builder)
    stop = converter.visit(ast.parse("len(self.shape) - 2", mode="eval").body)
    # 维度个数的下界保守取 0（不依赖文档是否允许 0 维），上界取文档最大值 4。
    assert converter._int_bounds(stop) == (0 - 2, 4 - 2)


def test_shape_range_with_rank_bound_is_unrolled():
    builder = _tensor_builder({"self.shape": 4, "A.shape": 4})
    expr = _convert(builder, "all(self.shape[i] == 1 for i in range(len(self.shape) - 2))")
    assert not z3.is_quantifier(expr)
    assert z3.is_and(expr)
    # stop 的上界 = 4 - 2 = 2，start = 0 → 展开 2 条。
    assert len(expr.children()) == 2
    assert builder.unrolled_quantifiers == [{"param": "range", "kind": "all", "length": 2}]


def test_rank_bound_with_max_and_negative_index_is_unrolled():
    builder = _tensor_builder({"self.shape": 8, "A.shape": 8})
    expr = _convert(
        builder,
        "all(self.shape[-2-j] == 1 or A.shape[-2-j] == 1 "
        "for j in range(1, max(len(self.shape), len(A.shape)) - 1))",
    )
    assert not z3.is_quantifier(expr)
    # stop 的上界 = max(8, 8) - 1 = 7，start = 1 → 展开 1..6 共 6 条。
    assert len(expr.children()) == 6


def test_tensor_list_shape_range_is_unrolled():
    # tensor_list 的 ``.shape`` 落在 ``<name>.elem.shape`` 常量上；维度个数上限表
    # 必须用同一个键，否则 ScatterList C-002 这类量词不会展开（实测 40 分钟 0 用例）。
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("varRef", type_hint="tensor_list", dtype="fp32", length=None)
    builder.declare_var("updates", type_hint="tensor", dtype="fp32")
    builder.set_static_rank_max({"varRef.elem.shape": 8, "updates.shape": 8})
    expr = _convert(
        builder,
        "all(varRef.shape[-i] == updates.shape[-i] or varRef.shape[-i] == 1 "
        "or updates.shape[-i] == 1 "
        "for i in range(1, min(len(varRef.shape), len(updates.shape)) + 1))",
    )
    assert not z3.is_quantifier(expr)
    # stop 的上界 = min(8, 8) + 1 = 9，start = 1 → 展开 1..8 共 8 条。
    assert len(expr.children()) == 8


def test_range_with_step_is_unrolled():
    # 步长为 2 时只约束偶数下标：展开 0..3 共 4 条，奇数下标的条件恒为假。
    builder = _tensor_builder({"self.shape": 4})
    expr = _convert(builder, "all(self.shape[i] == 1 for i in range(0, len(self.shape), 2))")
    assert not z3.is_quantifier(expr)
    assert len(_conjuncts(expr)) == 4
    shape = builder.var_map["self"].shape
    builder.solver.add(z3.Length(shape) == 4, expr)
    for index in (0, 2):  # range(0, 4, 2) 取 0、2
        builder.solver.push()
        builder.solver.add(shape[index] != 1)
        assert builder.solver.check() == z3.unsat
        builder.solver.pop()
    for index in (1, 3):  # 奇数下标不在 range 里
        builder.solver.push()
        builder.solver.add(shape[index] != 1)
        assert builder.solver.check() == z3.sat
        builder.solver.pop()


def test_range_with_zero_step_is_rejected():
    # 与 Python 一致：range(a, b, 0) 报错，不能当成空范围放行。
    builder = _tensor_builder({"self.shape": 4})
    with pytest.raises(ValueError):
        _convert(builder, "all(self.shape[i] == 1 for i in range(0, len(self.shape), 0))")


def test_negative_start_range_is_unrolled():
    # aclnnSmoothL1Loss C-001 的形态：range 窗口从负下标开始（从尾部对齐比较）。
    # 一元负号可推界 + 负窗口允许展开后，这条不再回退成 ForAll。
    builder = _tensor_builder({"self.shape": 8, "A.shape": 8})
    expr = _convert(
        builder,
        "all((self.shape[i] == A.shape[i] or self.shape[i] == 1 or A.shape[i] == 1) "
        "for i in range(-min(len(self.shape), len(A.shape)), 0))",
    )
    assert not z3.is_quantifier(expr)
    # 下界取 -min(8, 8) = -8，上界 0 → 展开 -8..-1 共 8 条。
    assert len(_conjuncts(expr)) == 8
    assert builder.unrolled_quantifiers == [{"param": "range", "kind": "all", "length": 8}]


def test_negative_window_unroll_matches_python_indexing():
    """展开负下标窗口后，下标经 ``If(idx < 0, Len+idx, idx)`` 归一，与执行期一致。"""
    rank = 3
    builder = _tensor_builder({"self.shape": rank})
    expr = _convert(builder, "all(self.shape[i] == 1 for i in range(-2, 0))")
    assert not z3.is_quantifier(expr)
    assert len(_conjuncts(expr)) == 2
    shape = builder.var_map["self"].shape
    builder.solver.add(z3.Length(shape) == rank)
    builder.solver.add(expr)
    # range(-2, 0) 对应倒数第 2、倒数第 1 维，即下标 1、2
    for index in (1, 2):
        builder.solver.push()
        builder.solver.add(shape[index] != 1)
        assert builder.solver.check() == z3.unsat
        builder.solver.pop()
    # 第 0 维不在窗口内，可自由取值
    builder.solver.push()
    builder.solver.add(shape[0] != 1)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()


def test_int_bounds_understands_unary_minus():
    builder = _tensor_builder({"self.shape": 8, "A.shape": 8})
    converter = ASTtoZ3Converter(builder)
    start = converter.visit(
        ast.parse("-min(len(self.shape), len(A.shape))", mode="eval").body
    )
    assert converter._int_bounds(start) == (-8, 0)


def test_int_bounds_reads_scalar_declared_range():
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("axis", type_hint="scalar", dtype="int", range_value=[-7, 6])
    converter = ASTtoZ3Converter(builder)
    plain = converter.visit(ast.parse("axis.range_value", mode="eval").body)
    assert converter._int_bounds(plain) == (-7, 6)
    shifted = converter.visit(ast.parse("axis.range_value + 1", mode="eval").body)
    assert converter._int_bounds(shifted) == (-6, 7)


def test_scalar_without_declared_integer_range_keeps_quantifier():
    # 无 range_value（或区间非整数）的标量推不出界，仍回退量词。
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("n", type_hint="scalar", dtype="int32")
    builder.declare_var("f", type_hint="scalar", dtype="float", range_value=[0.0, 1.0])
    builder.declare_var("a", type_hint="list", dtype="int32", length=None)
    converter = ASTtoZ3Converter(builder)
    for name in ("n", "f"):
        bound_expr = converter.visit(ast.parse(name, mode="eval").body)
        assert converter._int_bounds(bound_expr) is None


def test_scalar_range_bound_is_unrolled_and_asserted():
    # aclnnDynamicMxQuantV2 C-016 的形态：range 上界是符号轴。
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="list", dtype="int32", length=None)
    builder.declare_var("n", type_hint="scalar", dtype="int", range_value=[0, 3])
    expr = _convert(builder, "all(a[i] >= 0 for i in range(0, n.range_value))")
    assert not z3.is_quantifier(expr)
    assert builder.unrolled_quantifiers == [{"param": "range", "kind": "all", "length": 3}]
    # 展开依赖声明区间，必须同时把区间断言进求解器，模型才取不到区间外的值。
    builder.solver.push()
    builder.solver.add(builder.var_map["n"].z3_var == 9)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_param_domain_assertion_shows_up_in_unsat_core():
    """展开注入的区间断言必须可追踪：UNSAT 时 core 里能看到 unroll_domain 标签。

    换成 `solver.add` 这条断言就没有追踪字面量，core 只会列出 `axis == 9`——
    单独看自洽，排障时看不出真正原因是展开窗口把 axis 钉死了。
    """
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", type_hint="tensor", dtype="fp32")
    builder.declare_var("y", type_hint="tensor", dtype="fp32")
    builder.declare_var("axis", type_hint="scalar", dtype="int")
    builder.set_static_param_ranges({"axis": (-7, 6)})
    builder.add_constraint(
        "C-1", "all(y.shape[i] == x.shape[i] for i in range(0, axis.range_value))")
    assert builder.asserted_param_domains == {("axis", -7, 6)}
    builder.add_constraint("C-2", "axis.range_value == 9")
    assert builder.solver.check() == z3.unsat
    core = {str(item) for item in builder.solver.unsat_core()}
    assert "unroll_domain:axis[-7,6]" in core


def test_param_domain_assertion_is_deduplicated():
    """同一 (参数, 区间) 在多处展开时只断言一次。"""
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("axis", type_hint="scalar", dtype="int")
    axis = builder.var_map["axis"].z3_var
    before = len(builder.solver.assertions())
    for _ in range(2):
        builder.assert_param_domain("axis", (-7, 6), z3.And(axis >= -7, axis <= 6))
    assert len(builder.solver.assertions()) == before + 1


def test_static_scalar_ranges_from_constraints():
    """标量参数没有文档声明的取值范围，只能从 `lo <= p.range_value <= hi` 推。"""
    utils = object.__new__(ParamConstraintUtils)
    utils.case_input_map = {
        "x": SimpleNamespace(type="tensor"),
        "axis": SimpleNamespace(type="scalar"),
    }
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", type_hint="tensor", dtype="fp32")
    builder.declare_var("axis", type_hint="scalar", dtype="int")
    builder.set_static_rank_max({"x.shape": 7})
    constraints = [
        SimpleNamespace(expr="-len(x.shape) <= axis.range_value <= len(x.shape) - 1")
    ]
    assert utils._static_scalar_ranges_for_unroll(constraints, builder) == {"axis": (-7, 6)}


def test_static_scalar_ranges_skip_unbounded_or_disjunctive():
    utils = object.__new__(ParamConstraintUtils)
    utils.case_input_map = {
        "x": SimpleNamespace(type="tensor"),
        "axis": SimpleNamespace(type="scalar"),
    }
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", type_hint="tensor", dtype="fp32")
    builder.declare_var("axis", type_hint="scalar", dtype="int")
    builder.set_static_rank_max({"x.shape": 7})
    # 只有单边界 / 出现在析取里 / 边界推不出 → 都不给区间
    for expr in (
        "axis.range_value <= len(x.shape) - 1",
        "-len(x.shape) <= axis.range_value",
        "(-len(x.shape) <= axis.range_value) or (axis.range_value == 3)",
        "-len(x.shape) <= axis.range_value <= n",
    ):
        assert utils._static_scalar_ranges_for_unroll(
            [SimpleNamespace(expr=expr)], builder) == {}


def test_static_scalar_ranges_from_enumeration():
    """`p in [v...]` 形态取最小/最大当区间端点。

    DynamicMxQuantV2 的 `blocksize.range_value in [32, 64, 128]` 这类枚举式条款
    不带比较运算符，走的是 ``ast.In`` 分支。
    """
    utils = object.__new__(ParamConstraintUtils)
    utils.case_input_map = {"blocksize": SimpleNamespace(type="scalar")}
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("blocksize", type_hint="scalar", dtype="int")
    constraints = [SimpleNamespace(expr="blocksize.range_value in [32, 64, 128]")]
    assert utils._static_scalar_ranges_for_unroll(constraints, builder) == {"blocksize": (32, 128)}


def test_static_scalar_ranges_use_conservative_endpoint_for_strict_compare():
    """严格不等号取保守端：`0 <= p < len(x.shape)` 的上界仍是 7，不得缩到 6。

    展开窗口必须是真实可达下标的**超集**（多出的下标被 guard 短路成真），
    因此严格上界只能取被比较表达式的区间上端，不能自行减一。
    """
    utils = object.__new__(ParamConstraintUtils)
    utils.case_input_map = {
        "x": SimpleNamespace(type="tensor"),
        "axis": SimpleNamespace(type="scalar"),
    }
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", type_hint="tensor", dtype="fp32")
    builder.declare_var("axis", type_hint="scalar", dtype="int")
    builder.set_static_rank_max({"x.shape": 7})
    for expr in (
        "0 <= axis.range_value < len(x.shape)",
        "len(x.shape) > axis.range_value >= 0",
    ):
        assert utils._static_scalar_ranges_for_unroll(
            [SimpleNamespace(expr=expr)], builder) == {"axis": (0, 7)}


def test_static_scalar_ranges_ignore_todo_skipped_constraints():
    """`# TODO:` 条款在主路径被丢弃，预扫描也不得从中取界。

    取界会连带把区间断言进求解器；若从一条已丢弃的条款里取界，等于凭空
    恢复了一条本该跳过的约束，改变语义。
    """
    utils = object.__new__(ParamConstraintUtils)
    utils.case_input_map = {
        "x": SimpleNamespace(type="tensor"),
        "axis": SimpleNamespace(type="scalar"),
    }
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", type_hint="tensor", dtype="fp32")
    builder.declare_var("axis", type_hint="scalar", dtype="int")
    builder.set_static_rank_max({"x.shape": 7})
    constraints = [
        SimpleNamespace(expr="# TODO: -5 <= axis.range_value <= 5"),
        SimpleNamespace(expr="-len(x.shape) <= axis.range_value <= len(x.shape) - 1"),
    ]
    # 只认第二条；TODO 那条若被读进来，区间会收窄成 (-5, 5)。
    assert utils._static_scalar_ranges_for_unroll(constraints, builder) == {"axis": (-7, 6)}


def test_symbolic_axis_quantifier_unrolls_both_halves():
    # DynamicMxQuantV2 的 C-016：两半都是符号界，展开后不再回退 ForAll。
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", type_hint="tensor", dtype="fp32")
    builder.declare_var("m", type_hint="tensor", dtype="fp32")
    builder.declare_var("axis", type_hint="scalar", dtype="int")
    builder.set_static_rank_max({"x.shape": 7, "m.shape": 8})
    # 生产路径：区间来自硬约束 `-len(x.shape) <= axis <= len(x.shape) - 1`
    builder.set_static_param_ranges({"axis": (-7, 6)})
    expr = _convert(
        builder,
        "(all(m.shape[i] == x.shape[i] for i in range(0, axis.range_value)) "
        "and all(m.shape[i] == x.shape[i] "
        "for i in range(axis.range_value + 1, len(x.shape))))",
    )
    assert not z3.is_quantifier(expr)
    # 前半：0..axis-1 的轴界 [-7, 6] → 0..5 共 6 条；后半：axis+1..len-1 的保守界
    # [-6, 7) → 13 条。
    assert [item["length"] for item in builder.unrolled_quantifiers] == [6, 13]


def test_pict_seed_scalar_unrolls_through_constraint_range():
    """真实管线形态：标量带的是 PICT 组合种子整数，区间只能从硬约束反推。

    生产日志是 ``[Declare] axis -> scalar (dtype: int64, range_value: 2)``——种子 2
    不是取值范围，``_param_int_range`` 的 ``_range_spec`` 分支对它无效，只能靠
    ``static_param_ranges``。这条走完整条链路：约束文本 → 预扫描 → builder 区间表
    → 展开 → 定义域断言，末尾用同一形态做反证（只有种子、没有区间表时不展开）。

    注意：``solve_z3_constraints`` 里预扫描与 ``set_static_rank_max`` 的**调用顺序**
    不在本测试覆盖范围内（顺序错了预扫描推不出界），由 DMXQ 端到端 run 兜底。
    """
    utils = object.__new__(ParamConstraintUtils)
    utils.case_input_map = {
        "x": SimpleNamespace(type="tensor"),
        "m": SimpleNamespace(type="tensor"),
        "axis": SimpleNamespace(type="scalar"),
    }
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", type_hint="tensor", dtype="fp32")
    builder.declare_var("m", type_hint="tensor", dtype="fp32")
    # 关键：range_value 是 PICT 种子整数，不是 [lo, hi] 声明区间。
    builder.declare_var("axis", type_hint="scalar", dtype="int64", range_value=2)
    builder.set_static_rank_max({"x.shape": 7, "m.shape": 8})

    constraints = [
        SimpleNamespace(expr="-len(x.shape) <= axis.range_value <= len(x.shape) - 1")
    ]
    param_ranges = utils._static_scalar_ranges_for_unroll(constraints, builder)
    assert param_ranges == {"axis": (-7, 6)}
    builder.set_static_param_ranges(param_ranges)

    expr = _convert(
        builder,
        "(all(m.shape[i] == x.shape[i] for i in range(0, axis.range_value)) "
        "and all(m.shape[i] == x.shape[i] "
        "for i in range(axis.range_value + 1, len(x.shape))))",
    )
    assert not z3.is_quantifier(expr)
    assert [item["length"] for item in builder.unrolled_quantifiers] == [6, 13]
    # 展开依赖区间，区间必须已断言进求解器（否则模型可越界，展开漏下标）。
    assert builder.asserted_param_domains == {("axis", -7, 6)}

    # 反证：同一形态只给 PICT 种子、不给区间表时不得展开。
    # 2026-10-23 的故障正是这样——种子整数被当成"已知来源"，实际推不出界。
    bare = Z3ConstraintBuilder(timeout_ms=0)
    bare.declare_var("x", type_hint="tensor", dtype="fp32")
    bare.declare_var("m", type_hint="tensor", dtype="fp32")
    bare.declare_var("axis", type_hint="scalar", dtype="int64", range_value=2)
    bare.set_static_rank_max({"x.shape": 7, "m.shape": 8})
    bare_expr = _convert(
        bare, "all(m.shape[i] == x.shape[i] for i in range(0, axis.range_value))")
    assert z3.is_quantifier(bare_expr)


def test_unrolled_range_matches_quantifier_semantics():
    rank = 3
    builder = _tensor_builder({"self.shape": rank})
    expr = _convert(builder, "all(self.shape[i] == 1 for i in range(len(self.shape) - 1))")
    shape = builder.var_map["self"].shape
    builder.solver.add(z3.Length(shape) == rank)
    builder.solver.add(expr)
    # range(len-1) 只覆盖前 rank-1 个下标：第 0 个为 0 必须 UNSAT。
    builder.solver.push()
    builder.solver.add(shape[0] != 1)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()
    # 最后一个下标不在量词范围内，可自由取值。
    builder.solver.push()
    builder.solver.add(shape[2] != 1)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()


def _tensor_builder(rank_max=None):
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("self", type_hint="tensor", dtype="fp32")
    builder.declare_var("A", type_hint="tensor", dtype="fp32")
    if rank_max:
        builder.set_static_rank_max(rank_max)
    return builder


def test_iter_param_name_for_plain_name():
    builder = _list_builder({"a": 2})
    expr = _convert(builder, "all(v >= 0 for v in a)")
    assert z3.is_and(expr)


# ---------------------------------------------------------------------------
# C. 参数化性质测试：展开语义等价 / 上限边界 / 回退条件
# ---------------------------------------------------------------------------


def _conjuncts(expr):
    """拆 And 子句；单元素时 z3.And(x) 会退化成 x 本身，不能直接取 children()。"""
    return list(expr.children()) if z3.is_and(expr) else [expr]


def _disjuncts(expr):
    return list(expr.children()) if z3.is_or(expr) else [expr]


def _length_builder(length):
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="list", dtype="int32", length=None)
    builder.set_static_lengths({"a": length})
    var = builder.var_map["a"].z3_var
    builder.solver.add(z3.Length(var) == length)
    return builder, var


@pytest.mark.parametrize("length", [1, 2, 3, 5, 8])
def test_unrolled_all_matches_quantifier_at_every_position(length):
    """逐位置违反都 UNSAT、全满足 SAT —— 等价于 ForAll，不只首尾两个点。"""
    builder, var = _length_builder(length)
    expr = _convert(builder, "all(v >= 0 for v in a.range_value)")
    assert len(_conjuncts(expr)) == length
    builder.solver.add(expr)
    assert builder.solver.check() == z3.sat
    for index in range(length):
        builder.solver.push()
        builder.solver.add(var[index] < 0)
        assert builder.solver.check() == z3.unsat
        builder.solver.pop()


@pytest.mark.parametrize("length", [1, 2, 3, 5, 8])
def test_unrolled_any_matches_quantifier_at_every_position(length):
    """每个位置单独成立都 SAT、全部不成立 UNSAT —— 等价于 Exists。"""
    builder, var = _length_builder(length)
    expr = _convert(builder, "any(v == 7 for v in a.range_value)")
    assert len(_disjuncts(expr)) == length
    builder.solver.add(expr)
    builder.solver.push()
    for index in range(length):
        builder.solver.add(var[index] != 7)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()
    for index in range(length):
        builder.solver.push()
        builder.solver.add(var[index] == 7)
        assert builder.solver.check() == z3.sat
        builder.solver.pop()


@pytest.mark.parametrize(
    "length, unrolled",
    [(1, True), (2, True), (127, True), (128, True), (129, False), (0, False), (-1, False)],
)
def test_unroll_boundary_is_inclusive_at_limit(length, unrolled):
    """上界 MAX_STATIC_UNROLL 本身可展开，超出/非正长度回退量词。"""
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="list", dtype="int32", length=None)
    builder.set_static_lengths({"a": length})
    expr = _convert(builder, "all(v >= 0 for v in a.range_value)")
    if unrolled:
        assert len(_conjuncts(expr)) == length
        assert builder.unrolled_quantifiers == [
            {"param": "a", "kind": "all", "length": length}
        ]
    else:
        assert z3.is_quantifier(expr)
        assert builder.unrolled_quantifiers == []


@pytest.mark.parametrize("length", [1, 2, 3, 5, 8])
def test_unrolled_all_keeps_non_monotonic_predicate(length):
    """取值正负交替（谓词对值非单调）时，逐元素 And 仍逐位置生效。"""
    builder, var = _length_builder(length)
    builder.solver.add(_convert(builder, "all(v * v > 0 for v in a.range_value)"))
    # 正负交替的非零取值逐位满足 v*v > 0 → SAT
    builder.solver.push()
    for index in range(length):
        sign = -1 if index % 2 else 1
        builder.solver.add(var[index] == sign * (index + 1))
    assert builder.solver.check() == z3.sat
    builder.solver.pop()
    # 任一位置取 0 → 该位谓词为假 → UNSAT
    for index in range(length):
        builder.solver.push()
        builder.solver.add(var[index] == 0)
        assert builder.solver.check() == z3.unsat
        builder.solver.pop()


def test_nested_quantifiers_unroll_at_both_levels():
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="list", dtype="int32", length=None)
    builder.declare_var("b", type_hint="list", dtype="int32", length=None)
    builder.set_static_lengths({"a": 2, "b": 2})
    var_a = builder.var_map["a"].z3_var
    var_b = builder.var_map["b"].z3_var
    builder.solver.add(z3.Length(var_a) == 2, z3.Length(var_b) == 2)
    expr = _convert(
        builder,
        "all(all(w >= 0 for w in b.range_value) for v in a.range_value)",
    )
    assert not z3.is_quantifier(expr)
    builder.solver.add(expr)
    assert builder.solver.check() == z3.sat
    builder.solver.push()
    builder.solver.add(var_b[0] < 0)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_presence_guard_does_not_block_converter_unroll():
    builder, _ = _length_builder(2)
    expr = _convert(builder, "(a is not None) and all(v >= 0 for v in a.range_value)")
    assert not z3.is_quantifier(expr)
    assert builder.unrolled_quantifiers == [{"param": "a", "kind": "all", "length": 2}]


@pytest.mark.parametrize("rank", [2, 3, 5])
def test_unrolled_shape_range_matches_quantifier_at_every_position(rank):
    """range(len(shape)-1) 覆盖 0..rank-2；最后一位不在范围内，可自由取值。"""
    builder = _tensor_builder({"self.shape": rank})
    expr = _convert(
        builder, "all(self.shape[i] == 1 for i in range(len(self.shape) - 1))"
    )
    assert not z3.is_quantifier(expr)
    shape = builder.var_map["self"].shape
    builder.solver.add(z3.Length(shape) == rank)
    builder.solver.add(expr)
    for index in range(rank - 1):
        builder.solver.push()
        builder.solver.add(shape[index] != 1)
        assert builder.solver.check() == z3.unsat
        builder.solver.pop()
    builder.solver.push()
    builder.solver.add(shape[rank - 1] != 1)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()


def test_range_with_negative_step_is_unrolled():
    """aclnnBinaryCrossEntropyWithLogitsTargetBackward 的广播规则：从最后一维往前逐维比较。

    旧实现在步长为负时仍按“start <= k < stop”写下标范围，范围恒为空，整条规则等于没写。
    """
    builder = _tensor_builder({"self.shape": 4, "A.shape": 4})
    expr = _convert(
        builder,
        "len(self.shape) >= len(A.shape) and "
        "all(A.shape[k] == self.shape[k] or A.shape[k] == 1 for k in range(-1, -len(A.shape) - 1, -1))",
    )
    assert not z3.is_quantifier(expr)
    # 起点 -1，下标要大于终点（终点的最小值是 -4 - 1）：展开 -4..-1 共 4 条
    assert len(_conjuncts(expr.children()[1])) == 4
    assert builder.unrolled_quantifiers == [{"param": "range", "kind": "all", "length": 4}]
    shape, other = builder.var_map["self"].shape, builder.var_map["A"].shape
    builder.solver.add(z3.Length(shape) == 4, z3.Length(other) == 3, expr)
    builder.solver.push()
    builder.solver.add(other[2] == shape[3], other[1] == 1, other[0] == shape[1])  # 逐维相等或为 1
    assert builder.solver.check() == z3.sat
    builder.solver.pop()
    # 中间一维既不相等也不为 1
    for index in (0, 1, 2):
        builder.solver.push()
        builder.solver.add(other[index] != shape[index + 1], other[index] != 1)
        assert builder.solver.check() == z3.unsat
        builder.solver.pop()
    builder.solver.push()
    builder.solver.add(other[2] != shape[3], other[2] != 1)  # 最后一维
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_range_with_negative_step_keeps_quantifier_without_rank_bound():
    # 推不出维度个数时保留量词，下标范围的方向仍然要写对：-1、-2、-3 在范围内，0 和 -4 不在。
    # 这里不交给 Z3 判 sat/unsat：同一个进程里建过几十个求解器之后，这种带负下标的量词会算得极慢。
    builder = _tensor_builder()
    expr = _convert(
        builder,
        "all(A.shape[k] == self.shape[k] or A.shape[k] == 1 for k in range(-1, -len(A.shape) - 1, -1))",
    )
    assert z3.is_quantifier(expr)
    assert builder.unrolled_quantifiers == []
    bounds = expr.body().arg(0)
    rank = z3.Length(builder.var_map["A"].shape)
    for index, expected in ((-1, True), (-2, True), (-3, True), (0, False), (-4, False)):
        with_rank = z3.substitute(bounds, (rank, z3.IntVal(3)))
        picked = z3.simplify(z3.substitute_vars(with_rank, z3.IntVal(index)))  # 量词体里的循环变量是 Var(0)
        assert z3.is_true(picked) == expected, index


def test_range_bounds_follow_the_sign_of_a_variable_step():
    # 步长是变量时，范围的方向跟着步长的正负走
    index, start, stop, step = (z3.Int(name) for name in ("index", "start", "stop", "step"))
    bounds = ASTtoZ3Converter._range_bounds(index, start, stop, step)
    # (start, stop, step, 下标, 是否在 range 里)
    for first, last, stride, value, expected in (
            (0, 4, 2, 0, True), (0, 4, 2, 1, False), (0, 4, 2, 2, True),      # range(0, 4, 2) 取 0、2
            (3, 0, -1, 3, True), (3, 0, -1, 2, True), (3, 0, -1, 0, False),   # range(3, 0, -1) 取 3、2、1
            (3, 0, -2, 3, True), (3, 0, -2, 2, False), (3, 0, -2, 1, True),   # range(3, 0, -2) 取 3、1
            (0, 4, 0, 0, False)):                                             # 步长为 0 时 range() 为空
        picked = z3.simplify(z3.substitute(bounds, (index, z3.IntVal(value)), (start, z3.IntVal(first)),
                                           (stop, z3.IntVal(last)), (step, z3.IntVal(stride))))
        assert z3.is_true(picked) == expected, (first, last, stride, value)


def test_range_with_free_scalar_stop_keeps_quantifier():
    # stop 是自由标量时推不出上界，不能按固定宽度展开。
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("n", type_hint="scalar", dtype="int32")
    builder.declare_var("a", type_hint="list", dtype="int32", length=None)
    expr = _convert(builder, "all(a[i] >= 0 for i in range(n))")
    assert z3.is_quantifier(expr)
    assert builder.unrolled_quantifiers == []


def test_static_lengths_exclude_tensor_list_and_free_length_params():
    # tensor_list 的 ``len`` 走 elem 维度语义，不参与 Seq 定长展开；
    # free-length 参数的组合长度只是 PICT 软偏好，不能当硬事实。
    utils = object.__new__(ParamConstraintUtils)
    utils.case_input_map = {
        "a": SimpleNamespace(type="scalars", length=3),
        "free": SimpleNamespace(type="scalars", length=2),
        "tl": SimpleNamespace(type="tensors", length=2),
        "t": SimpleNamespace(type="tensor", length=4),
    }
    utils.param_combinations = None
    assert utils._static_lengths_for_unroll([], {"free"}) == {"a": 3}


def test_static_lengths_merge_constraint_facts_with_hard_lengths():
    utils = object.__new__(ParamConstraintUtils)
    utils.case_input_map = {
        "a": SimpleNamespace(type="scalars", length=3),
        "p": SimpleNamespace(type="scalars", length=None),
        "q": SimpleNamespace(type="scalars", length=None),
    }
    utils.param_combinations = None
    constraints = [SimpleNamespace(expr="len(p) == len(q) and len(q) == 4")]
    assert utils._static_lengths_for_unroll(constraints, set()) == {
        "a": 3,
        "p": 4,
        "q": 4,
    }


@pytest.mark.parametrize("length", [1, 2, 3, 8, MAX_STATIC_UNROLL])
def test_exact_length_within_limit_resolves(length):
    assert resolve_static_lengths([f"len(a) == {length}"]) == {"a": length}
    assert resolve_static_lengths([], {"a": length}) == {"a": length}


@pytest.mark.parametrize("length", [0, MAX_STATIC_UNROLL + 1, 1000])
def test_length_outside_unroll_range_does_not_resolve(length):
    assert resolve_static_lengths([f"len(a) == {length}"]) == {}
    assert resolve_static_lengths([], {"a": length}) == {}


# ---------------------------------------------------------------------------
# D. 生成器过滤条件 comprehension.ifs
#
# 此前转换器只转循环体、整段丢弃过滤器，约束被**静默加严**：
# DynamicMxQuantV2 的 C-017 丢了 `i != axis` 守卫，在 axis 维也强加相等，
# 与 C-004 联立后把 x[axis] 逼成唯一解 1。核对器跑 Python 语义看不出问题。
# ---------------------------------------------------------------------------


def test_list_filter_guard_is_folded_into_forall():
    """`all(P(v) for v in R if C(v))` 只约束满足 C 的元素。"""
    builder, var = _length_builder(3)
    expr = _convert(builder, "all(v < 100 for v in a.range_value if v != 1000)")
    assert len(_conjuncts(expr)) == 3
    builder.solver.add(expr)
    # 过滤器为假（v == 1000）的元素不受 P 约束 —— 丢掉过滤器时这里会是 UNSAT。
    builder.solver.push()
    builder.solver.add(var[0] == 1000)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()
    # 过滤器为真时 P 仍然生效（与旧行为一致，防止折过头）。
    builder.solver.push()
    builder.solver.add(var[0] == 200)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_filter_guard_is_folded_into_fallback_quantifier():
    """长度未知（退回 ForAll）时守卫同样生效。"""
    builder = _list_builder()  # 无静态长度
    var = builder.var_map["a"].z3_var
    expr = _convert(builder, "all(v < 100 for v in a.range_value if v != 1000)")
    assert z3.is_quantifier(expr)
    builder.solver.add(z3.Length(var) == 2, expr)
    builder.solver.push()
    builder.solver.add(var[0] == 1000)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()
    builder.solver.push()
    builder.solver.add(var[0] == 200)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_any_filter_guard_is_intersected():
    """`any(P(v) for v in R if C(v))` 的见证必须同时满足 C 与 P。"""
    builder, _ = _length_builder(2)
    builder.solver.add(_convert(builder, "any(v > 100 for v in a.range_value if v < 50)"))
    # 过滤条件与谓词互斥 → 不存在见证（丢掉过滤器时会 SAT）。
    assert builder.solver.check() == z3.unsat


def test_range_filter_guard_excludes_single_index():
    """`range` 路径：`if i != 1` 只跳过第 1 维，其余维仍逐维相等。"""
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("self", type_hint="tensor", dtype="fp32")
    builder.declare_var("m", type_hint="tensor", dtype="fp32")
    builder.set_static_rank_max({"self.shape": 3, "m.shape": 3})
    expr = _convert(
        builder,
        "all(m.shape[i] == self.shape[i] for i in range(len(self.shape)) if i != 1)",
    )
    assert not z3.is_quantifier(expr)
    shape_m = builder.var_map["m"].shape
    shape_self = builder.var_map["self"].shape
    builder.solver.add(z3.Length(shape_self) == 3, z3.Length(shape_m) == 3)
    builder.solver.add(expr)
    for index in (0, 2):
        builder.solver.push()
        builder.solver.add(shape_m[index] != shape_self[index])
        assert builder.solver.check() == z3.unsat
        builder.solver.pop()
    # 被跳过的第 1 维自由
    builder.solver.push()
    builder.solver.add(shape_m[1] != shape_self[1])
    assert builder.solver.check() == z3.sat
    builder.solver.pop()


def test_skipped_axis_can_take_large_value():
    """DynamicMxQuantV2 回归：被跳过的 axis 维可回到 139 这类真实取值。

    旧行为（过滤器丢失）下，C-017 在 axis 维也强加 `m.shape[i] == x.shape[i]`，
    与「axis 维被压缩」的 C-004 联立后 `x.shape[axis]` 唯一解为 1。
    """
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", type_hint="tensor", dtype="fp32")
    builder.declare_var("m", type_hint="tensor", dtype="fp32")
    builder.declare_var("axis", type_hint="scalar", dtype="int")
    builder.set_static_rank_max({"x.shape": 4, "m.shape": 4})
    # 生产路径：区间来自硬约束 `-len(x.shape) <= axis <= len(x.shape) - 1`
    builder.set_static_param_ranges({"axis": (0, 3)})
    expr = _convert(
        builder,
        "all(m.shape[i] == x.shape[i] for i in range(len(x.shape)) "
        "if i != axis.range_value)",
    )
    assert not z3.is_quantifier(expr)
    shape_x = builder.var_map["x"].shape
    shape_m = builder.var_map["m"].shape
    builder.solver.add(z3.Length(shape_x) == 4, z3.Length(shape_m) == 4)
    builder.solver.add(expr)
    builder.solver.add(builder.var_map["axis"].z3_var == 2)
    # C-004 形态：axis 维被压缩成远小于原长度的值
    builder.solver.add(shape_m[2] == 1)
    builder.solver.push()
    builder.solver.add(shape_x[2] == 139)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()
    # 非 axis 维仍必须相等
    builder.solver.push()
    builder.solver.add(shape_x[0] != shape_m[0])
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_multiple_filters_are_conjuncted():
    """多个 `if` 子句按 Python 语义取交集。"""
    builder, var = _length_builder(2)
    expr = _convert(
        builder, "all(v < 100 for v in a.range_value if v < 100 if v > 0)")
    assert len(_conjuncts(expr)) == 2
    builder.solver.add(expr)
    # v = -5 时第二个过滤器为假 → 不受约束
    builder.solver.push()
    builder.solver.add(var[0] == -5)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()
    # v = 50 时两个过滤器都为真 → 必须满足 v < 100
    builder.solver.push()
    builder.solver.add(var[0] == 50)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()


# ---------------------------------------------------------------------------
# E. 维度数上界兜底（文档 dimensions 为空时，range() 量词没有展开上界）
#
# 优先级：文档 dimensions → 约束里的 len(p.shape) 上界 → 默认 8。后两者的界须硬断言
# 进求解器，否则冲突消解丢弃后展开会漏掉界外下标。
# ---------------------------------------------------------------------------


def _rank_builder(*names):
    builder = Z3ConstraintBuilder(timeout_ms=0)
    for name in names:
        builder.declare_var(name, type_hint="tensor", dtype="fp32")
    return builder


def _rank_utils(doc_dims=None, types=None):
    """构造只带维度数解析所需字段的 ParamConstraintUtils。"""
    from agent.generators.common_model_definition import ValueWithSrcText

    doc_dims = doc_dims or {}
    types = types or {}
    names = {"self", "gradOut", "out"}
    names |= set(doc_dims) | set(types)
    dims = {
        name: ValueWithSrcText(value=doc_dims[name]) if name in doc_dims else "N/A"
        for name in names
    }
    utils = object.__new__(ParamConstraintUtils)
    utils.case_input_map = {
        name: SimpleNamespace(type=types.get(name, "tensor")) for name in names
    }
    utils.operator_rule_data = SimpleNamespace(
        inputs={name: SimpleNamespace(dimensions=dims[name]) for name in names},
        outputs={},
    )
    utils._rank_hard_exprs = []
    return utils


def test_shape_ref_names_cover_quantifier_and_symbolic_axis():
    assert _shape_ref_names(
        ["all(0 <= self.shape[i] for i in range(len(self.shape)))"]) == {"self"}
    assert _shape_ref_names(["x.shape[dim] == 1"]) == {"x"}
    assert _shape_ref_names(["len(A[i].shape) == 2"]) == {"A"}
    # 常量下标不需要维度数上界，不能触发兜底
    assert _shape_ref_names(["x.shape[0] == 1", "x.shape[-1] == 3"]) == set()


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("len(x.shape) <= 4", 4),
        ("len(x.shape) < 5", 4),
        ("len(x.shape) == 3", 3),
        ("3 >= len(x.shape)", 3),
        ("len(x.shape) in [2, 3, 4]", 4),
        ("x.shape[0] <= 8", None),
    ],
)
def test_rank_upper_from_exprs(expr, expected):
    assert _rank_upper_from_exprs([expr], "x") == expected


def test_rank_upper_takes_tightest_across_conjuncts():
    exprs = ["1 <= len(x.shape) <= 6", "len(x.shape) <= 5"]
    assert _rank_upper_from_exprs(exprs, "x") == 5


def test_rank_upper_ignores_disjunctive_branch():
    # or 分支里的界只保证某分支成立，不能据此断言上界
    assert _rank_upper_from_exprs(["len(x.shape) <= 3 or len(x.shape) == 9"], "x") is None


def test_rank_max_prefers_doc_over_constraints():
    utils = _rank_utils(doc_dims={"self": [3, 4]})
    builder = _rank_builder("self")
    constraints = [SimpleNamespace(expr="len(self.shape) <= 6")]
    assert utils._static_rank_max_for_unroll(constraints, builder) == {"self.shape": 4}
    # 文档值已由 build_param_shape_len_constraint 硬断言，无需重复
    assert utils._rank_hard_exprs == []


def test_rank_max_uses_constraint_bound_and_records_hard_expr():
    utils = _rank_utils()
    builder = _rank_builder("self", "out")
    constraints = [
        SimpleNamespace(expr="len(self.shape) <= 6 and len(out.shape) == 3"),
    ]
    assert utils._static_rank_max_for_unroll(constraints, builder) == {
        "self.shape": 6,
        "out.shape": 3,
    }
    assert sorted(utils._rank_hard_exprs) == [
        "len(out.shape) <= 3",
        "len(self.shape) <= 6",
    ]


def test_rank_max_falls_back_to_default_and_records_hard_expr():
    # 文档与约束都没给上界 → 回退 DEFAULT_TENSOR_SHAPE_DIM_MAX（与 PICT 口径一致）
    utils = _rank_utils()
    builder = _rank_builder("self")
    constraints = [
        SimpleNamespace(expr="all(0 <= self.shape[i] for i in range(len(self.shape)))"),
    ]
    assert utils._static_rank_max_for_unroll(constraints, builder) == {
        "self.shape": DEFAULT_TENSOR_SHAPE_DIM_MAX,
    }
    assert utils._rank_hard_exprs == [
        f"len(self.shape) <= {DEFAULT_TENSOR_SHAPE_DIM_MAX}"
    ]


def test_rank_max_skips_tensor_list_and_undeclared_params():
    # tensor_list 走 elem.shape、断言路径未验证，只认文档；未声明参数不兜底
    utils = _rank_utils(types={"gradOut": "tensors"})
    builder = _rank_builder("self")
    constraints = [SimpleNamespace(
        expr="len(gradOut.shape) <= 4 and len(out.shape) <= 4")]
    assert utils._static_rank_max_for_unroll(constraints, builder) == {}
    assert utils._rank_hard_exprs == []


def test_fallback_rank_bound_makes_shape_range_unroll():
    """文档 dimensions 为空时，靠兜底上界让 range(len(self.shape)) 展开而非退回量词。"""
    utils = _rank_utils()
    builder = _rank_builder("self")
    expr_text = "all(self.shape[i] == 1 for i in range(len(self.shape) - 2))"
    # 没有兜底界 → 保持量词（现状）
    assert z3.is_quantifier(_convert(builder, expr_text))

    constraints = [SimpleNamespace(expr="len(self.shape) >= 2")]
    rank_max = utils._static_rank_max_for_unroll(constraints, builder)
    builder.set_static_rank_max(rank_max)
    for hard_expr in utils._rank_hard_exprs:
        builder.solver.add(_convert(builder, hard_expr))

    expr = _convert(builder, expr_text)
    assert not z3.is_quantifier(expr)
    # 展开窗口 [0, 8-2) 共 6 条
    assert len(_conjuncts(expr)) == 6
    # 兜底界是硬断言：解不出维度数 9
    builder.solver.push()
    builder.solver.add(_convert(builder, "len(self.shape) == 9"))
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()



# ---------------------------------------------------------------------------
# E. prod() 因子数取 rank 上界（get_rank_max 优先，兜底 8）
# ---------------------------------------------------------------------------


def _ite_count(expr):
    """数表达式里的 If 节点数——prod 展开中每个因子一个守卫 If。"""
    if not z3.is_app(expr):
        return 0
    count = 1 if expr.decl().kind() == z3.Z3_OP_ITE else 0
    return count + sum(_ite_count(child) for child in expr.children())


def _prod_builder(rank_max=None):
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("x", type_hint="tensor", dtype="fp32")
    if rank_max:
        builder.set_static_rank_max({"x.shape": rank_max})
    return builder


def test_prod_factor_count_follows_rank_max():
    """声明上界 3 → 恰 3 个因子（旧实现固定 10）。"""
    expr = _convert(_prod_builder(3), "prod(x.shape)")
    assert _ite_count(expr) == 3


def test_prod_factor_count_falls_back_to_default_eight():
    """读取不到上界 → 兜底 8（旧实现固定 10）。"""
    expr = _convert(_prod_builder(), "prod(x.shape)")
    assert _ite_count(expr) == DEFAULT_TENSOR_SHAPE_DIM_MAX


def test_prod_covers_ranks_above_ten_when_documented():
    """文档形态 0～25 维（rank_max=25）：25 维全 2 的 shape，prod 必须等于 2**25。

    固定 10 因子的旧实现只乘前 10 维（2**10），此断言为 UNSAT。
    """
    builder = _prod_builder(25)
    shape = builder.var_map["x"].shape
    builder.solver.add(z3.Length(shape) == 25)
    for i in range(25):
        builder.solver.add(shape[i] == 2)
    builder.solver.add(_convert(builder, "prod(x.shape) == 33554432"))
    assert builder.solver.check() == z3.sat
    builder.solver.push()
    builder.solver.add(_convert(builder, "prod(x.shape) == 1024"))  # 2**10，旧实现错值
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_prod_absent_dims_contribute_one():
    """Length 小于展开因子数时，缺席维度贡献因子 1，不虚增乘积。"""
    builder = _prod_builder(4)
    shape = builder.var_map["x"].shape
    builder.solver.add(z3.Length(shape) == 2)
    builder.solver.add(shape[0] == 3)
    builder.solver.add(shape[1] == 5)
    builder.solver.add(_convert(builder, "prod(x.shape) == 15"))
    assert builder.solver.check() == z3.sat
    builder.solver.push()
    builder.solver.add(_convert(builder, "prod(x.shape) == 60"))
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


# ---------------------------------------------------------------------------
# F. 量词展开：逐下标重新转换，兜底泄漏时内联除法
#
# CeilDiv 转换时会向求解器额外登记中间变量 `__div_N` 的取值断言，这些断言不会被
# `z3.substitute` 改写。若只转换一次再逐个下标代入，所有展开子句会共用同一个
# 自由变量，约束被悄悄削弱。本组覆盖：定长展开逐下标重转；推不出窗口时改用
# 内联除法保留量词；切片一类无法内联的泄漏仍报错。
# ---------------------------------------------------------------------------


def _div_aux_names(expr):
    text = str(expr)
    return {token.strip("(),") for token in text.split() if token.startswith("__div_")}


def test_ceildiv_in_range_body_uses_distinct_aux_per_index():
    """逐 batch 差分用 CeilDiv 时，每个下标必须各有一个中间变量。"""
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="list", dtype="int64", length=None)
    builder.declare_var("b", type_hint="list", dtype="int64", length=None)
    builder.declare_var("d", type_hint="scalar", dtype="int64")
    builder.set_static_lengths({"a": 5, "b": 5})
    var_a = builder.var_map["a"].z3_var
    var_b = builder.var_map["b"].z3_var
    expr = _convert(
        builder,
        "all(a[i] - a[i-1] == CeilDiv(b[i] - b[i-1], d) "
        "for i in range(1, len(a)))",
    )
    assert not z3.is_quantifier(expr)
    assert len(_div_aux_names(expr)) == len(_conjuncts(expr)) == 4

    builder.solver.add(z3.Length(var_a) == 5, z3.Length(var_b) == 5, expr)
    builder.solver.add(builder.var_map["d"].z3_var == 2)
    for index, value in enumerate((0, 5, 10, 15, 20)):
        builder.solver.add(var_b[index] == value)
    # CeilDiv(5, 2) = 3：逐 batch 差分必须都是 3
    builder.solver.push()
    for index, value in enumerate((0, 3, 6, 9, 12)):
        builder.solver.add(var_a[index] == value)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()
    # 共用同一个自由整数时这组「逐 batch 等差」的值会被误判 sat
    builder.solver.push()
    for index, value in enumerate((0, 5, 10, 15, 20)):
        builder.solver.add(var_a[index] == value)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_ceildiv_in_list_quantifier_uses_distinct_aux_per_element():
    builder, var = _length_builder(3)
    builder.declare_var("d", type_hint="scalar", dtype="int64")
    expr = _convert(
        builder, "all(CeilDiv(v, d) >= 0 for v in a.range_value)")
    assert not z3.is_quantifier(expr)
    assert len(_div_aux_names(expr)) == len(_conjuncts(expr)) == 3
    builder.solver.add(expr, builder.var_map["d"].z3_var == 2)
    builder.solver.push()
    builder.solver.add(var[1] == 5)   # CeilDiv(5,2)=3
    assert builder.solver.check() == z3.sat
    builder.solver.pop()


def test_unbounded_range_with_ceildiv_body_keeps_quantifier():
    """推不出窗口且体内有 CeilDiv：改用内联除法保留量词，语义不能放宽。"""
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="list", dtype="int64", length=None)
    builder.declare_var("b", type_hint="list", dtype="int64", length=None)
    builder.declare_var("d", type_hint="scalar", dtype="int64")
    expr = _convert(
        builder,
        "all(a[i] - a[i-1] == CeilDiv(b[i], d.range_value) "
        "for i in range(1, len(a)))",
    )
    assert z3.is_quantifier(expr)
    var_a = builder.var_map["a"].z3_var
    var_b = builder.var_map["b"].z3_var
    builder.solver.add(z3.Length(var_a) == 3, z3.Length(var_b) == 3, expr)
    builder.solver.add(builder.var_map["d"].z3_var == 2)
    for index, value in enumerate((0, 5, 10)):
        builder.solver.add(var_b[index] == value)
    # CeilDiv(5,2)=3、CeilDiv(10,2)=5：逐 batch 差分必须是 3、5
    builder.solver.push()
    for index, value in enumerate((0, 3, 8)):
        builder.solver.add(var_a[index] == value)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()
    # 旧实现共用同一个自由整数时会把这组等差值误判 sat
    builder.solver.push()
    for index, value in enumerate((0, 5, 10)):
        builder.solver.add(var_a[index] == value)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_unbounded_list_quantifier_with_ceildiv_body_keeps_quantifier():
    builder = _list_builder()  # 无静态长度 → 保留量词
    builder.declare_var("d", type_hint="scalar", dtype="int64")
    expr = _convert(builder, "all(CeilDiv(v, d.range_value) == 3 for v in a.range_value)")
    assert z3.is_quantifier(expr)
    var = builder.var_map["a"].z3_var
    builder.solver.add(z3.Length(var) == 2, expr, builder.var_map["d"].z3_var == 2)
    builder.solver.push()
    builder.solver.add(var[0] == 5, var[1] == 6)   # CeilDiv(5,2)=CeilDiv(6,2)=3
    assert builder.solver.check() == z3.sat
    builder.solver.pop()
    builder.solver.push()
    builder.solver.add(var[0] == 5, var[1] == 7)   # CeilDiv(7,2)=4
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_unbounded_quantifier_with_slice_body_fails_closed():
    """切片长度断言无法内联，量词兜底仍必须报错而不是悄悄放宽约束。"""
    builder = _list_builder()
    builder.declare_var("b", type_hint="list", dtype="int32", length=None)
    with pytest.raises(NotImplementedError):
        _convert(
            builder,
            "all(a.range_value[i] == b.range_value[0:i][0] for i in range(1, len(a)))",
        )


# ---------------------------------------------------------------------------
# E. pop() 撤回断言后，构造器里“已经断言过”的记录一起作废
# ---------------------------------------------------------------------------


def test_list_quantifiers_with_division_do_not_reuse_a_rolled_back_helper():
    """aclnnStemOamPrepPagedKv 的形态：同一个列表上的 all() 和 any() 都对元素做 CeilDiv。

    第一条 all() 试转时建的除法辅助变量，随探测用的 pop() 一起被撤回；
    第二条 any() 再用它的话，any() 里就只剩下“某个没有定义的变量等于 size”。
    """
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("lens", type_hint="list", dtype="int64", length=None)
    builder.declare_var("block", type_hint="scalar", dtype="int64")
    builder.declare_var("size", type_hint="scalar", dtype="int64")
    builder.solver.add(_convert(builder, "all(CeilDiv(v, block.range_value) <= size.range_value for v in lens)"))
    builder.solver.add(_convert(builder, "any(CeilDiv(v, block.range_value) == size.range_value for v in lens)"))
    values = builder.var_map["lens"].z3_var
    builder.solver.add(z3.Length(values) == 2, builder.var_map["block"].z3_var == 128)
    builder.solver.add(values[0] == 2, values[1] == 1)  # CeilDiv(2, 128) = CeilDiv(1, 128) = 1
    builder.solver.push()
    builder.solver.add(builder.var_map["size"].z3_var == 65)
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()
    builder.solver.push()
    builder.solver.add(builder.var_map["size"].z3_var == 1)
    assert builder.solver.check() == z3.sat
    builder.solver.pop()


def test_division_helper_made_in_pushed_scope_is_not_reused_after_pop():
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="scalar", dtype="int64")
    builder.declare_var("b", type_hint="scalar", dtype="int64")
    builder.solver.push()
    _convert(builder, "a.range_value == b.range_value // 2")
    builder.solver.pop()
    builder.solver.add(_convert(builder, "a.range_value == b.range_value // 2"))
    builder.solver.add(builder.var_map["b"].z3_var == 5)
    builder.solver.push()
    builder.solver.add(builder.var_map["a"].z3_var == 100)  # 5 // 2 = 2
    assert builder.solver.check() == z3.unsat
    builder.solver.pop()


def test_param_domain_asserted_in_pushed_scope_is_asserted_again_after_pop():
    # 展开依赖的标量区间被 pop() 撤回后，再次展开要重新断言，否则模型能取到展开窗口之外的值。
    builder = Z3ConstraintBuilder(timeout_ms=0)
    builder.declare_var("a", type_hint="list", dtype="int32", length=None)
    builder.declare_var("axis", type_hint="scalar", dtype="int")
    builder.set_static_param_ranges({"axis": (-7, 6)})
    builder.solver.push()
    builder.add_constraint("C-1", "all(a.range_value[i] >= 0 for i in range(0, axis.range_value))")
    builder.solver.pop()
    builder.add_constraint("C-2", "all(a.range_value[i] >= 0 for i in range(0, axis.range_value))")
    builder.add_constraint("C-3", "axis.range_value == 9")
    assert builder.solver.check() == z3.unsat


# ---------------------------------------------------------------------------
# F. 求解后的复核：含 range() 的 all()/any() 约束能求值
# ---------------------------------------------------------------------------


def _namespace(*inputs):
    return build_namespace({item.name: item for item in inputs})


def _tensor(name, shape, data_range=(-1, 1)):
    value = data_range if isinstance(data_range, tuple) else data_range
    return InputCaseConfig(name=name, type="tensor", dtype="fp32", shape=shape, range_values=value)


def test_post_check_evaluates_all_over_range():
    # 修复前：沙箱没有 range，循环体里也找不到参数，这类约束一律求值失败、不被复核。
    namespace = _namespace(_tensor("x", [2, 3, 4]), _tensor("y", [2, 3, 4]))
    expr = "all(y.shape[i] == x.shape[i] for i in range(len(x.shape)))"
    assert eval_constraint(expr, namespace) == (True, None)
    namespace["y"].shape = [2, 3, 5]
    assert eval_constraint(expr, namespace) == (False, None)


def test_post_check_evaluates_broadcast_rule_with_negative_step():
    namespace = _namespace(_tensor("self", [1, 1, 2, 1, 2, 4]), _tensor("gradOutput", [1, 1, 4]))
    expr = ("len(self.shape) >= len(gradOutput.shape) and "
            "all(gradOutput.shape[k] == self.shape[k] or gradOutput.shape[k] == 1 "
            "for k in range(-1, -len(gradOutput.shape) - 1, -1))")
    assert eval_constraint(expr, namespace) == (True, None)
    namespace["gradOutput"].shape = [65532, 2, 2]
    assert eval_constraint(expr, namespace) == (False, None)


def test_post_check_evaluates_prod():
    namespace = _namespace(_tensor("x", [2, 3, 4]))
    assert eval_constraint("prod(x.shape) == 24", namespace) == (True, None)
    assert eval_constraint("prod(x.shape) <= 20", namespace) == (False, None)


def test_post_check_sees_every_element_of_a_list_stored_as_one_value():
    # 列表参数各元素同值时，求解结果只存“一个值 + 长度”。修复前 out.shape == size.range_value 拿列表和整数比，
    # 把正确的解（out.shape == [2, 2]，size 两个元素都是 2）判成违反。
    size = InputCaseConfig(name="size", type="attrs", dtype="int64", range_values=2, length=2)
    namespace = _namespace(size, _tensor("out", [2, 2]))
    assert eval_constraint("out.shape == size.range_value", namespace) == (True, None)
    assert eval_constraint("out.shape == [2, 2]", namespace) == (True, None)
    assert eval_constraint("size.range_value[0] == 2 and size.range_value[1] == 2", namespace) == (True, None)
    assert eval_constraint("all(v == 2 for v in size.range_value)", namespace) == (True, None)
    namespace["out"].shape = [2, 3]
    assert eval_constraint("out.shape == size.range_value", namespace) == (False, None)
    # 张量的 range_values 是数据范围，不展开
    assert _namespace(_tensor("x", [2, 4], data_range=-8))["x"].range_value == -8


def test_post_check_evaluates_len_of_list_parameter():
    repeats = InputCaseConfig(name="repeats", type="attrs", dtype="int64", range_values=[1, 2, 3], length=3)
    namespace = _namespace(repeats)
    assert eval_constraint("len(repeats) == 3", namespace) == (True, None)
    assert eval_constraint("len(repeats) == 2", namespace) == (False, None)
    assert eval_constraint("all(v > 0 for v in repeats.range_value)", namespace) == (True, None)
    # 张量的 range_values 是数据范围，不是元素个数
    assert eval_constraint("len(x) == 2", _namespace(_tensor("x", [2, 4])))[0] is None


def _param(name, kind, dtype, **fields):
    return InputCaseConfig(name=name, type=kind, dtype=dtype, **fields)


def test_post_check_compares_dtype_names_by_meaning():
    # 约束里写 'INT8'、'FLOAT32'，用例里存的是 'int8'、'fp32'。按字面比较时 kCache.dtype != 'INT8' 得出相反的
    # 结果，带 if ... else 的约束因此走错分支，正确的解被当成违反（aclnnQkvRmsNormRopeCache 就是这样）。
    namespace = _namespace(_param("kCache", "tensor", "int8", shape=[2, 2, 32, 32], range_values=[-8, -1]))
    for expr in ("kCache.dtype == 'INT8'", "kCache.dtype == 'int8'", "kCache.dtype != 'FLOAT16'",
                 "kCache.dtype in ['INT8', 'INT32']", "kCache.dtype not in ['FLOAT16']", "'INT8' == kCache.dtype"):
        assert eval_constraint(expr, namespace) == (True, None), expr
    assert eval_constraint("kCache.dtype == 'FLOAT16'", namespace) == (False, None)
    assert eval_constraint("kCache.dtype in ['FLOAT16', 'FLOAT32']", namespace) == (False, None)
    assert eval_constraint("kCache.shape[3] == 16 if kCache.dtype != 'INT8' else kCache.shape[3] == 32",
                           namespace) == (True, None)
    # 张量和标量的映射表不同：DOUBLE 在张量是 fp64，在标量仍是 double
    tensor = _namespace(_param("x", "tensor", "fp64", shape=[2], range_values=[-1, 1]))
    scalar = _namespace(_param("s", "scalar", "double", range_values=0.5))
    assert eval_constraint("x.dtype == 'DOUBLE'", tensor) == (True, None)
    assert eval_constraint("s.dtype == 'DOUBLE'", scalar) == (True, None)


def test_post_check_compares_a_string_parameter_written_as_a_bare_name():
    namespace = _namespace(_param("layout", "scalar", "string", range_values="BNSD"))
    assert eval_constraint("layout == 'BNSD'", namespace) == (True, None)
    assert eval_constraint("layout != 'NCHW'", namespace) == (True, None)
    assert eval_constraint("layout in ['ND', 'BNSD']", namespace) == (True, None)
    assert eval_constraint("layout == 'NCHW'", namespace) == (False, None)


def test_post_check_cannot_read_the_element_of_a_tensor():
    # 用例里张量只有数据范围 [最小值, 最大值]，没有元素值。按下标取元素算不可求值，
    # 不能拿最小值去比（修复前 x.range_value[0] 取到的是最小值 -8）。
    namespace = _namespace(_tensor("x", [2, 3], data_range=(-8, -1)), _tensor("y", [2, 3], data_range=(0, 5)))
    for name in ("x", "y"):
        value, err = eval_constraint(f"{name}.range_value[0] == 0", namespace)
        assert value is None and "not in the case" in err, name
    # 遍历两个端点来检查取值范围，仍然可以
    assert eval_constraint("all(v >= 0 for v in y.range_value)", namespace) == (True, None)
    assert eval_constraint("all(v >= 0 for v in x.range_value)", namespace) == (False, None)
    # 列表参数的元素值在用例里，照常可以取
    sizes = InputCaseConfig(name="sizes", type="attrs", dtype="int64", range_values=[1, 2], length=2)
    assert eval_constraint("sizes.range_value[0] == 1", _namespace(sizes)) == (True, None)


def test_post_check_can_hash_a_tensor_data_range():
    # 张量的数据范围放进集合或当字典键：按值哈希，与 == 的结果一致。修复前抛
    # "unhashable type: '_DataRange'"，整条约束判不了。
    namespace = _namespace(_tensor("x", [2, 3], data_range=(-1, 1)), _tensor("y", [2, 3], data_range=(0, 5)))
    assert eval_constraint("x.range_value in {(-1, 1), (0, 5)}", namespace) == (True, None)
    assert eval_constraint("x.range_value in {(0, 5)}", namespace) == (False, None)
    assert eval_constraint("y.range_value not in {(-1, 1)}", namespace) == (True, None)
    assert eval_constraint("{x.range_value: 7}[(-1, 1)] == 7", namespace) == (True, None)
    # 单端点的范围等于那个数，和同一个数同哈希
    single = _namespace(_param("x", "tensor", "fp32", shape=[2], range_values=[-8]))
    assert eval_constraint("x.range_value in {-8, 0}", single) == (True, None)
    assert eval_constraint("x.range_value in {0}", single) == (False, None)
    assert hash(single["x"].range_value) == hash(-8)
    # 端点里是嵌套列表：没有可哈希的相等对象，按身份哈希，不抛异常
    nested = _DataRange([[0, 1], [2, 3]])
    assert nested == [[0, 1], [2, 3]]
    assert isinstance(hash(nested), int)

