import logging

import pytest

from agent.generators.common_utils.logger_util import init_logger
from agent.generators.operator_param_combine.combination_result_generator.constraint.cache import ConstraintCache
from agent.generators.operator_param_combine.combination_result_generator.constraint.compiler import ConstraintCompiler
from agent.generators.operator_param_combine.combination_result_generator.constraint.exceptions import ConstraintSyntaxError, UnsupportedASTNodeError


@pytest.fixture(autouse=True)
def _init_logger(tmp_path):
    """编译器内部会写 debug 日志，测试环境需先初始化日志实例。

    :param tmp_path: pytest 临时目录，日志落盘位置
    """
    init_logger(log_name="test_compiler", log_dir=str(tmp_path),
                log_level=logging.WARNING, console_output=False)


def _param_names(result) -> frozenset:
    """从列级依赖派生参数名集合。

    CompiledConstraint 当前只暴露 dependencies（列级，如 x.dtype / batch_size），
    而用例要断言的是参数级集合，故在此派生，示例数据：
        dependencies = frozenset({'x.dtype', 'weight.dtype'}) -> frozenset({'x', 'weight'})
    :param result: CompiledConstraint 实例
    :return: 参数名冻结集合
    """
    return frozenset(str(dependency).split(".", 1)[0] for dependency in result.dependencies)


class TestCompiledConstraint:
    def test_compile_constraint(self):
        compiler = ConstraintCompiler()

        result = compiler.compile(
            "x.dtype == weight.dtype"
        )

        assert (
                result.expression
                ==
                "x.dtype == weight.dtype"
        )

        assert (
                "x.dtype"
                in result.dependencies
        )

        assert (
                "weight.dtype"
                in result.dependencies
        )

    def test_compile_cache(self):
        cache = ConstraintCache()

        compiler = ConstraintCompiler(
            cache=cache
        )

        first = compiler.compile(
            "x.dtype=='fp16'"
        )

        second = compiler.compile(
            "x.dtype=='fp16'"
        )

        assert (
                first.tree
                is
                second.tree
        )

    def test_compile_invalid_expression(self):
        compiler = ConstraintCompiler()

        with pytest.raises(
                ConstraintSyntaxError
        ):
            compiler.compile(
                "import os"
            )

    def test_compile_unsupported_ast(self):
        compiler = ConstraintCompiler()

        with pytest.raises(
                UnsupportedASTNodeError
        ):
            compiler.compile(
                "lambda x:x"
            )

    def test_param_names_attribute_deps(self):
        compiler = ConstraintCompiler()

        result = compiler.compile(
            "x.dtype == weight.dtype"
        )

        assert _param_names(result) == frozenset({"x", "weight"})

    def test_param_names_with_bare_name(self):
        compiler = ConstraintCompiler()

        result = compiler.compile(
            "batch_size > 0"
        )

        assert _param_names(result) == frozenset({"batch_size"})

    def test_param_names_mixed_bare_and_attribute(self):
        compiler = ConstraintCompiler()

        result = compiler.compile(
            "x.dtype == 'fp16' and batch_size > 0"
        )

        assert _param_names(result) == frozenset({"x", "batch_size"})

    def test_param_names_with_function_call(self):
        compiler = ConstraintCompiler()

        result = compiler.compile(
            "len(x.shape) == 2"
        )

        assert _param_names(result) == frozenset({"x"})
        assert "len" not in _param_names(result)

def test_build_constraint_skips_subscript_without_raising():
    """下标约束（组合期无 shape 信息）应被跳过而不是让整批编译失败。

    组合期列里没有 shape 之类属性，groupListOptional.shape[0] 属已知降级：
    该约束不进组合期判定集，由 Z3 侧保证。
    """
    from agent.generators.operator_param_combine.combination_result_generator.engine import build_constraint

    constraint = build_constraint(
        ("groupListOptional.shape[0] == x.length",), ["x", "groupListOptional"])
    assert constraint is not None
    assert constraint.evaluate({"x": {"length": 2}, "groupListOptional": {"length": 1}}) is True


def test_build_constraint_keeps_other_constraints_when_one_is_untranslatable():
    """一条约束不可编译时，其余约束仍须生效。"""
    from agent.generators.operator_param_combine.combination_result_generator.engine import build_constraint

    constraint = build_constraint(
        ("groupListOptional.shape[0] == x.length", "x.length > 1"), ["x", "groupListOptional"])
    assert constraint.evaluate({"x": {"length": 0}, "groupListOptional": {"length": 1}}) is False
    assert constraint.evaluate({"x": {"length": 2}, "groupListOptional": {"length": 1}}) is True