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