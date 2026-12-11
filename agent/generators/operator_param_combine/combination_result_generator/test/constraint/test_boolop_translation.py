"""布尔合取翻译的正确性测试（守卫提升缺陷的回归用例）。

缺陷背景：ASTtoZ3Converter.visit_BoolOp 曾把 `A(纯 presence 检查) and B(其余)` 译成
`Implies(A, B)`，与 `A and B` 不等价（A 为假时恒真），使 C-022 一类大白名单在 Z3 里恒真。
本文件守住三点：结构上是 And、语义上与源码一致、fail-closed。
"""

from __future__ import annotations

import logging

import pytest
import z3

from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor
from agent.generators.common_utils.logger_util import init_logger
from agent.generators.param_constraint_solve.expression_preprocess_utils import ASTtoZ3Converter
from agent.generators.param_constraint_solve.z3_expression_solver_utils import Z3ConstraintBuilder

PARAM_NAMES = ["x", "scaleOptional"]


@pytest.fixture(autouse=True)
def _init_logger(tmp_path):
    init_logger(log_name="test_boolop_translation", log_dir=str(tmp_path),
                log_level=logging.WARNING, console_output=False)


def _builder():
    """构造只含 x 与 scaleOptional 的求解器。

    :return: Z3ConstraintBuilder
    """
    builder = Z3ConstraintBuilder(timeout_ms=5000)
    builder.declare_var("x", type_hint="tensor", dtype="int8",
                        allowed_dtypes=["int8", "fp32"], allowed_formats=["ND"])
    builder.declare_var("scaleOptional", type_hint="tensor", dtype="fp32",
                        allowed_dtypes=["fp32"], allowed_formats=["ND"])
    return builder


def _convert(expression: str):
    """把表达式转换为 Z3 表达式。

    :param expression: 约束文本
    :return: z3 表达式
    """
    builder = _builder()
    tree = ExpressionPreprocessor.parse_expression(expression, PARAM_NAMES)
    return ASTtoZ3Converter(builder).visit(tree.body)


def _satisfiable(constraint: str, pins) -> bool:
    """在给定取值下判断约束是否可满足。

    :param constraint: 待判定的约束
    :param pins: 追加的赋值表达式列表
    :return: True 表示可满足
    """
    builder = _builder()
    for pin in pins:
        tree = ExpressionPreprocessor.parse_expression(pin, PARAM_NAMES)
        builder.solver.add(ASTtoZ3Converter(builder).visit(tree.body))
    tree = ExpressionPreprocessor.parse_expression(constraint, PARAM_NAMES)
    builder.solver.add(ASTtoZ3Converter(builder).visit(tree.body))
    return str(builder.solver.check()) == "sat"


def test_conjunction_with_presence_stays_and():
    """结构断言：含 presence 检查的 And 必须译成 z3.And，不能是 Implies。"""
    converted = _convert("x.dtype == 'int8' and scaleOptional is None")
    assert z3.is_and(converted) is True
    assert z3.is_implies(converted) is False


def test_present_param_violates_absence_requirement():
    """语义断言：参数存在时，"必须缺席"的要求不能被空真绕过。"""
    constraint = "x.dtype == 'int8' and scaleOptional is None"
    assert _satisfiable(constraint, ["x.dtype == 'int8'", "scaleOptional is not None"]) is False


def test_absent_param_and_matching_dtype_is_satisfiable():
    """语义断言：参数缺席且 dtype 匹配时可满足。"""
    constraint = "x.dtype == 'int8' and scaleOptional is None"
    assert _satisfiable(constraint, ["x.dtype == 'int8'", "scaleOptional is None"]) is True


def test_dtype_conflict_rejected_when_param_absent():
    """语义断言：参数缺席时 dtype 冲突仍必须被拒绝（不再短路成真）。"""
    constraint = "x.dtype == 'int8' and scaleOptional is None"
    assert _satisfiable(constraint, ["x.dtype == 'fp32'", "scaleOptional is None"]) is False
