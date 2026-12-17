import pytest

from agent.generators.operator_param_combine.combination_result_generator.constraint import ConstraintEvaluator
from agent.generators.operator_param_combine.combination_result_generator.constraint.exceptions import VariableBindingError
from agent.generators.operator_param_combine.combination_result_generator.constraint.evaluator import _UNDECIDABLE


def _partial(tree, context):
    """取未折叠的三值结果（_UNDECIDABLE 表示不可判定）。

    公开的 evaluate() 会把不可判定折叠为放行 True，故三值传播必须看 visit 的原始结果。
    :param tree: 解析后的 AST
    :param context: 变量取值上下文
    :return: True / False / _UNDECIDABLE
    """
    evaluator = ConstraintEvaluator()
    evaluator.context = context
    return evaluator.visit(tree.body)
from agent.generators.operator_param_combine.combination_result_generator.constraint.ast_parser import ConstraintParser


class TestEvaluator:
    def test_attribute_compare(self):
        parser = ConstraintParser()
        evaluator = ConstraintEvaluator()
        tree = parser.parse(
            "x.dtype == weight.dtype"
        )

        context = {

            "x": {
                "dtype": "fp16"
            },

            "weight": {
                "dtype": "fp16"
            }

        }

        assert evaluator.evaluate(
            tree,
            context
        )

    def test_bool_expression(self):
        parser = ConstraintParser()
        evaluator = ConstraintEvaluator()
        tree = parser.parse(
            "x.dtype=='fp16' and x.dimension==2"
        )

        context = {

            "x": {
                "dtype": "fp16",
                "dimension": 2
            }

        }

        assert evaluator.evaluate(
            tree,
            context
        )

    def test_function_call(self):
        parser = ConstraintParser()
        evaluator = ConstraintEvaluator()          # 默认 FunctionRegistry 已含 len
        tree = parser.parse("len(x.shape_property)==2")
        assert evaluator.evaluate(tree, {"x": {"shape_property": ["A", "B"]}})

    def test_abs_function_call(self):
        parser = ConstraintParser()
        evaluator = ConstraintEvaluator()
        tree = parser.parse("abs(x.range_value) > 0")
        assert evaluator.evaluate(tree, {"x": {"range_value": -5}})

    def test_min_function_call(self):
        parser = ConstraintParser()
        evaluator = ConstraintEvaluator()
        tree = parser.parse("min(x.shape, y.shape) > 0")
        assert evaluator.evaluate(tree, {"x": {"shape": 3}, "y": {"shape": 5}})

    def test_bare_compare_with_missing_variable_raises(self):
        """现状契约：非 BoolOp 场景下缺失变量直接抛 VariableBindingError。"""
        parser = ConstraintParser()
        tree = parser.parse("x.dtype == weight.dtype")
        with pytest.raises(VariableBindingError):
            _partial(tree, {"x": {"dtype": "fp16"}})

    def test_violated_constraint_returns_false(self):
        parser = ConstraintParser()
        tree = parser.parse("x.dtype == weight.dtype")
        assert _partial(tree, {"x": {"dtype": "fp16"}, "weight": {"dtype": "fp32"}}) is False

    def test_satisfied_constraint_returns_true(self):
        parser = ConstraintParser()
        tree = parser.parse("x.dtype == weight.dtype")
        assert _partial(tree, {"x": {"dtype": "fp16"}, "weight": {"dtype": "fp16"}}) is True

    def test_unknown_in_and_propagates(self):
        """BoolOp 内缺失变量降级为不可判定（Kleene AND 真值表）。"""
        parser = ConstraintParser()
        tree = parser.parse("x.dtype == 'fp16' and y.dtype == 'fp32'")
        assert _partial(tree, {"x": {"dtype": "fp16"}}) is _UNDECIDABLE

    def test_false_in_and_short_circuits(self):
        """BoolOp 内出现明确为假的分支时，AND 直接判假。"""
        parser = ConstraintParser()
        tree = parser.parse("x.dtype == 'fp16' and y.dtype == 'fp32'")
        assert _partial(tree, {"x": {"dtype": "fp32"}}) is False

    def test_unknown_in_or_propagates(self):
        """BoolOp 内两分支都不可判定时，OR 传播不可判定。"""
        parser = ConstraintParser()
        tree = parser.parse("x.dtype == 'fp16' or y.dtype == 'fp32'")
        assert _partial(tree, {"x": {"dtype": "fp32"}}) is _UNDECIDABLE

    def test_true_in_or_short_circuits(self):
        """OR 内出现明确为真的分支时直接判真。"""
        parser = ConstraintParser()
        tree = parser.parse("x.dtype == 'fp16' or y.dtype == 'fp32'")
        assert _partial(tree, {"x": {"dtype": "fp16"}}) is True

    def test_unknown_propagates_through_and_with_unary(self):
        """not(...) 的不可判定经由外层 BoolOp 降级，而不是直接抛异常。"""
        parser = ConstraintParser()
        tree = parser.parse("not(x.is_present == True) and y.dtype == 'fp16'")
        assert _partial(tree, {}) is _UNDECIDABLE

    def test_unknown_propagates_through_and_with_ifexp(self):
        """ifexp 的不可判定经由外层 BoolOp 降级。"""
        parser = ConstraintParser()
        tree = parser.parse("(x.dtype if x.is_present else 'fp16') == 'fp16' and y.dtype == 'fp16'")
        assert _partial(tree, {}) is _UNDECIDABLE

    def test_public_evaluate_releases_unknown(self):
        """公开接口把不可判定折叠为放行（True），与模块文档一致。"""
        parser = ConstraintParser()
        evaluator = ConstraintEvaluator()
        tree = parser.parse("x.dtype == 'fp16' and y.dtype == 'fp32'")
        assert evaluator.evaluate(tree, {"x": {"dtype": "fp16"}}) is True

    def test_public_evaluate_true_and_false(self):
        """公开接口对已判定子式返回 True / False。"""
        parser = ConstraintParser()
        evaluator = ConstraintEvaluator()
        tree = parser.parse("x.dtype == weight.dtype")
        assert evaluator.evaluate(
            tree, {"x": {"dtype": "fp16"}, "weight": {"dtype": "fp16"}}) is True
        assert evaluator.evaluate(
            tree, {"x": {"dtype": "fp16"}, "weight": {"dtype": "fp32"}}) is False

    def test_truthiness_compat(self):
        parser = ConstraintParser()
        evaluator = ConstraintEvaluator()
        tree = parser.parse("x.dtype == 'fp16'")
        assert evaluator.evaluate(tree, {"x": {"dtype": "fp16"}})
        assert not evaluator.evaluate(tree, {"x": {"dtype": "fp32"}})
