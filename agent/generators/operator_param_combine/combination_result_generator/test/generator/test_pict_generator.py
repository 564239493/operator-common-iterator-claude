import ast
import glob
import json
import os
import logging
import re
import subprocess
from typing import List

import pytest

from agent.generators.operator_param_combine.combination_result_generator.coverage.coverage import CoverageTracker
from agent.generators.operator_param_combine.combination_result_generator.coverage.pair_builder import PairBuilder
from agent.generators.operator_param_combine.combination_result_generator.coverage.parameter import Factor
from agent.generators.operator_param_combine.combination_result_generator.coverage.universe import PairUniverse
from agent.generators.operator_param_combine.combination_result_generator.coverage.value import FactorValue

from agent.generators.operator_param_combine.combination_result_generator.generator import pict_generator as pg_module
from agent.generators.operator_param_combine.combination_result_generator.generator.pict_generator import PICTGenerator, \
    _guarded_cross_eq_lines, _native_cross_comparison, _pict_column_kind, \
    _parse_tsv, _run_pict, _translate_constraint, _translate_or, \
    collect_unenforced_origins, TestSuite, TestCase, \
    convert_domain_json_to_pict_model, resolve_pict_command_with_fallback
from agent.generators.operator_param_combine.combination_result_generator.generator.candidate_generator import CandidateGenerator
from agent.generators.operator_param_combine.combination_result_generator.generator.generator_options import GeneratorOptions
from agent.generators.operator_param_combine.combination_result_generator.generator.model import GenerationResult

from agent.generators.operator_param_combine.combination_result_generator.engine import (
    build_constraint,
    build_universe_and_tracker,
    load_config,
)
from agent.generators.common_utils.logger_util import init_logger

from agent.generators.operator_param_combine.combination_result_generator.model.generator_config import GeneratorConfig
from agent.generators.operator_param_combine.combination_result_generator.model.parameter_model import ParameterModel

_OUTPUT_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "output")
)
_TEST_DATA_OUT_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "test_data_out")
)


def create_config():
    x = ParameterModel(name="x", dtype=("fp16", "fp32"), dimension=(2, 4))
    weight = ParameterModel(name="weight", dtype=("int8", "int16"))
    return GeneratorConfig(parameters={"x": x, "weight": weight})


def build_components(config: GeneratorConfig):
    factor_values = []
    for param in config.parameters.values():
        for attr_name, domain in param.attributes().items():
            if domain:
                for val in domain:
                    factor_values.append(
                        FactorValue(Factor(param.name, attr_name), val)
                    )
    builder = PairBuilder()
    all_pairs = builder.build(factor_values)
    universe = PairUniverse(all_pairs)
    tracker = CoverageTracker(universe)
    return universe, tracker, builder


class TestPICTGenerator:

    def test_init(self):
        config = create_config()
        universe, tracker, builder = build_components(config)
        candidate_gen = CandidateGenerator(config, random_seed=42)
        options = GeneratorOptions(max_iterations=100)

        gen = PICTGenerator(
            universe=universe,
            coverage_tracker=tracker,
            constraint=None,
            config=options,
            candidate_generator=candidate_gen,
            pair_builder=builder,
        )
        assert gen is not None

    def test_algorithm_name(self):
        config = create_config()
        universe, tracker, builder = build_components(config)
        candidate_gen = CandidateGenerator(config, random_seed=42)
        options = GeneratorOptions(max_iterations=100)

        gen = PICTGenerator(
            universe=universe,
            coverage_tracker=tracker,
            constraint=None,
            config=options,
            candidate_generator=candidate_gen,
            pair_builder=builder,
        )
        assert gen.algorithm_name == "PICT-compatible"

    def test_generate_returns_result(self):
        config = create_config()
        universe, tracker, builder = build_components(config)
        candidate_gen = CandidateGenerator(config, random_seed=42)
        options = GeneratorOptions(max_iterations=100)

        gen = PICTGenerator(
            universe=universe,
            coverage_tracker=tracker,
            constraint=None,
            config=options,
            candidate_generator=candidate_gen,
            pair_builder=builder,
        )
        result = gen.generate()
        assert result is not None
        assert isinstance(result, GenerationResult)

    def test_generate_with_custom_pool_size(self):
        config = create_config()
        universe, tracker, builder = build_components(config)
        candidate_gen = CandidateGenerator(config, random_seed=42)
        options = GeneratorOptions(max_iterations=100)

        gen = PICTGenerator(
            universe=universe,
            coverage_tracker=tracker,
            constraint=None,
            config=options,
            candidate_generator=candidate_gen,
            pair_builder=builder,
            candidate_pool_size=20,
        )
        result = gen.generate()
        assert result is not None

    def test_generate_coverage_increases(self):
        config = create_config()
        universe, tracker, builder = build_components(config)
        initial_rate = tracker.coverage_rate()
        candidate_gen = CandidateGenerator(config, random_seed=42)
        options = GeneratorOptions(max_iterations=100, target_coverage=1.0)

        gen = PICTGenerator(
            universe=universe,
            coverage_tracker=tracker,
            constraint=None,
            config=options,
            candidate_generator=candidate_gen,
            pair_builder=builder,
        )
        result = gen.generate()
        assert result.coverage_rate >= initial_rate


def _discover_domain_data_files():
    pattern = os.path.join(_OUTPUT_DIR, "*_domain_data.json")
    files = sorted(glob.glob(pattern))
    result = []
    for path in files:
        filename = os.path.basename(path)
        operator_name = filename[: -len("_domain_data.json")]
        result.append((filename, operator_name, path))
    return result


_DOMAIN_DATA_FILES = _discover_domain_data_files()


def _operator_name_from_filename(filename):
    return filename[: -len("_domain_data.json")]


def _save_combination_data(result: GenerationResult, operator_name: str) -> str:
    cases = [case.values for case in result.suite]
    output = {
        "total_cases": result.suite.size(),
        "coverage_rate": result.coverage_rate,
        "iterations": result.iterations,
        "elapsed_time": result.elapsed_time,
        "cases": cases,
    }
    os.makedirs(_TEST_DATA_OUT_DIR, exist_ok=True)
    output_path = os.path.join(_TEST_DATA_OUT_DIR, "{}_combination_data.json".format(operator_name))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    return output_path

@pytest.fixture(autouse=True)
def _init_logger_fixture(tmp_path):
    """LazyLogger 全局惰性初始化：未 init 时首次打日志抛 RuntimeError。

    参照 tests/src/generator/batch_case_generator_correct_case_aclnnffnv3_test.py
    的惯例先 init_logger，日志落到 pytest 临时目录，避免污染仓库。
    """
    init_logger(
        log_name="test_pict_generator",
        log_dir=str(tmp_path),
        log_level=logging.WARNING,
        console_output=False,
    )


class TestPICTGeneratorDomainData:
    """以 output 目录下每个 {operator_name}_domain_data.json 为输入，
    验证 PICTGenerator 能正常生成 combination_data，并落盘到 test_data_out。
    """

    @pytest.mark.parametrize(
        "filename,operator_name,path",
        _DOMAIN_DATA_FILES,
        ids=[op for _, op, _ in _DOMAIN_DATA_FILES],
    )
    def test_domain_data_generate_combination_data(self, filename, operator_name, path):
        with open(path, encoding="utf-8") as f:
            domain_data = json.load(f)

        parameters = domain_data.get("parameters")
        if not isinstance(parameters, dict) or not parameters:
            pytest.skip("empty domain data, nothing to combine")

        config = load_config(path)
        constraint = build_constraint(config.constraints)
        universe, tracker, builder = build_universe_and_tracker(config, constraint)

        options = GeneratorOptions()
        candidate_gen = CandidateGenerator(
            config=config,
            constraint=constraint,
            random_seed=options.random_seed,
            universe=universe,
            coverage_tracker=tracker,
        )

        gen = PICTGenerator(
            universe=universe,
            coverage_tracker=tracker,
            constraint=constraint,
            config=options,
            candidate_generator=candidate_gen,
            pair_builder=builder,
            domain_data=domain_data,
            operator_name=operator_name,
        )

        result = gen.generate()

        assert isinstance(result, GenerationResult)
        assert result.suite is not None
        assert result.suite.size() > 0

        output_path = _save_combination_data(result, operator_name)
        assert os.path.isfile(output_path)


class TestSavePictModel:
    """验证 PICTGenerator.save_pict_model 落盘行为。

    说明：_build_pict_model() 是纯函数，不设置 self._pict_model（该赋值在
    _build_with_real_pict 中完成）；测试用 _attach_model 辅助方法镜像生产
    赋值逻辑后再验证落盘。
    """

    @staticmethod
    def _make_generator(model_output_dir):
        config = create_config()
        universe, tracker, builder = build_components(config)
        candidate_gen = CandidateGenerator(config, random_seed=42)
        options = GeneratorOptions(max_iterations=100)

        gen = PICTGenerator(
            universe=universe,
            coverage_tracker=tracker,
            constraint=None,
            config=options,
            candidate_generator=candidate_gen,
            pair_builder=builder,
            operator_name="TestOp",
            model_output_dir=model_output_dir,
        )
        return gen

    @staticmethod
    def _attach_model(gen):
        """镜像 _build_with_real_pict 中对模型的两行生产赋值。"""
        model = gen._build_pict_model()
        assert model is not None
        gen._pict_model = model
        gen._pict_col_map = model.col_map
        return model

    def test_save_pict_model_without_dir_returns_none(self):
        gen = self._make_generator(model_output_dir=None)
        self._attach_model(gen)
        assert gen.save_pict_model() is None

    def test_save_pict_model_without_model_returns_none(self, tmp_path):
        gen = self._make_generator(model_output_dir=str(tmp_path))
        assert gen._pict_model is None
        assert gen.save_pict_model() is None

    def test_save_pict_model_writes_file(self, tmp_path):
        gen = self._make_generator(model_output_dir=str(tmp_path))
        model = self._attach_model(gen)

        model_path = gen.save_pict_model()

        assert model_path is not None
        assert os.path.isfile(model_path)
        assert os.path.basename(model_path) == "TestOp_pict_model.txt"
        with open(model_path, encoding="utf-8") as f:
            assert f.read() == model.model_text


class TestTranslateOrGuardedCrossEq:
    """覆盖 _translate_or 的互斥 OR 守卫式跨参等式展开。"""

    def _node(self, expr: str) -> ast.AST:
        """把表达式解析为顶层 AST 节点。

        :param expr: 约束表达式原文
        :return: 顶层 AST 节点（本例均为 BoolOp）
        """
        return ast.parse(expr, mode="eval").body

    def test_mutually_exclusive_or_emits_guarded_lines(self) -> None:
        """互斥 OR 且析取项含跨参等式时，生成带钉值守卫的 IF-THEN 行。

        示例：(groupType.range_value == -1 and x.length == weight.length)
              or (groupType.range_value == 0)
              -> IF ([groupType_range_value] = -1) AND [x_length] = 128 THEN [weight_length] = 128;
        """
        node = self._node(
            "(groupType.range_value == -1 and x.length == weight.length) or (groupType.range_value == 0)"
        )
        columns = {"groupType_range_value", "x_length", "weight_length"}
        parameters = {"groupType_range_value": [-1, 0], "x_length": [128], "weight_length": [128]}
        warnings: List[str] = []
        lines = _guarded_cross_eq_lines(node, columns, warnings, parameters)
        assert lines == [
            "IF ([groupType_range_value] = -1) AND [x_length] = 128 THEN [weight_length] = 128;"
        ]

    def test_non_exclusive_or_emits_nothing(self) -> None:
        """析取项之间不互斥（没有同列不同常量）时，不生成任何守卫行（保守）。"""
        node = self._node("(a.range_value == 1 and x.length == weight.length) or (b.range_value == 2)")
        columns = {"a_range_value", "b_range_value", "x_length", "weight_length"}
        parameters = {"a_range_value": [1], "b_range_value": [2], "x_length": [128], "weight_length": [128]}
        warnings: List[str] = []
        assert _guarded_cross_eq_lines(node, columns, warnings, parameters) == []

    def test_in_clause_pins_expand_into_guard(self) -> None:
        """M-14：``in [...]`` 钉值展开进守卫——按列分组、笛卡尔积、每组合一条守卫行。

        示例：groupType.range_value == -1 and splitItem.range_value in [0, 1]
              and x.length == weight.length
              -> si=0 与 si=1 各一条（守卫更窄、保留原式的 splitItem 条件）。
        """
        node = self._node(
            "(groupType.range_value == -1 and splitItem.range_value in [0, 1]"
            " and x.length == weight.length)"
            " or (groupType.range_value == 0)"
        )
        columns = {"groupType_range_value", "splitItem_range_value", "x_length", "weight_length"}
        parameters = {"groupType_range_value": [-1, 0], "splitItem_range_value": [0, 1],
                      "x_length": [128], "weight_length": [128]}
        warnings: List[str] = []
        lines = _guarded_cross_eq_lines(node, columns, warnings, parameters)
        assert lines == [
            "IF ([groupType_range_value] = -1) AND ([splitItem_range_value] = 0)"
            " AND [x_length] = 128 THEN [weight_length] = 128;",
            "IF ([groupType_range_value] = -1) AND ([splitItem_range_value] = 1)"
            " AND [x_length] = 128 THEN [weight_length] = 128;",
        ]

    def test_in_clause_without_in_unchanged(self) -> None:
        """M-14 回归核验：不含 ``in`` 的输入上，输出与 M-12 现行为逐字一致（零回归面）。

        示例：(groupType.range_value == -1 and x.length == weight.length)
              or (groupType.range_value == 0)
              -> IF ([groupType_range_value] = -1) AND [x_length] = 128 THEN [weight_length] = 128;
        """
        node = self._node(
            "(groupType.range_value == -1 and x.length == weight.length)"
            " or (groupType.range_value == 0)"
        )
        columns = {"groupType_range_value", "x_length", "weight_length"}
        parameters = {"groupType_range_value": [-1, 0], "x_length": [128], "weight_length": [128]}
        warnings: List[str] = []
        lines = _guarded_cross_eq_lines(node, columns, warnings, parameters)
        assert lines == [
            "IF ([groupType_range_value] = -1) AND [x_length] = 128 THEN [weight_length] = 128;"
        ]

    def test_in_clause_guard_combo_over_limit_falls_back(self) -> None:
        """M-14 边界：守卫组合数（笛卡尔积）超上限 24 时回退现行行为并记录 warning。

        示例：两个 5 值 ``in``（5×5=25 > 24）
              -> 0 行守卫 + warnings 含 "guard combination count 25 exceeds limit"。
        """
        node = self._node(
            "(groupType.range_value == -1 and splitItem.range_value in [0, 1, 2, 3, 4]"
            " and groupListType.range_value in [0, 1, 2, 3, 4] and x.length == weight.length)"
            " or (groupType.range_value == 0)"
        )
        columns = {"groupType_range_value", "splitItem_range_value",
                   "groupListType_range_value", "x_length", "weight_length"}
        parameters = {"groupType_range_value": [-1, 0], "splitItem_range_value": [0, 1, 2, 3, 4],
                      "groupListType_range_value": [0, 1, 2, 3, 4],
                      "x_length": [128], "weight_length": [128]}
        warnings: List[str] = []
        lines = _guarded_cross_eq_lines(node, columns, warnings, parameters)
        assert lines == []
        assert any("exceeds limit" in w for w in warnings)

    def test_translate_or_appends_guarded_lines(self) -> None:
        """_translate_or 在既有翻译结果之上追加守卫行，且既有 OR 行保持不变。"""
        node = self._node(
            "(groupType.range_value == -1 and x.length == weight.length) or (groupType.range_value == 0)"
        )
        columns = {"groupType_range_value", "x_length", "weight_length"}
        parameters = {"groupType_range_value": [-1, 0], "x_length": [128], "weight_length": [128]}
        warnings: List[str] = []
        result = _translate_or(node, columns, warnings, parameters)
        assert result is not None
        assert result[-1] == (
            "IF ([groupType_range_value] = -1) AND [x_length] = 128 THEN [weight_length] = 128;"
        )
        assert any(line.startswith("(") and " OR " in line for line in result)


class TestNativeCrossComparison:
    """两个参数之间的比较，直接写成 PICT 自带的两列比较 ``[a] op [b]``。"""

    # 模型里的列（参数名_属性名）及其取值
    COLUMNS = {
        "gamma_dimension", "x1_dimension", "x_dtype", "y_dtype", "z_dtype",
        "s_range_value", "x_length", "y_length", "a_is_present", "b_is_present",
    }
    DOMAINS = {
        "gamma_dimension": [1, 2, 3, 4], "x1_dimension": [1, 2, 3, 4],
        "x_dtype": ["FLOAT16", "FLOAT32", "INT8"], "y_dtype": ["FLOAT16", "FLOAT32", "INT8"],
        "z_dtype": ["FLOAT16", "INT8"],
        "s_range_value": [0, 1, 2], "x_length": [1, 2, 128], "y_length": [1, 128, 512],
        "a_is_present": [True, False], "b_is_present": [True, False],
    }

    def _translate(self, expr: str, domains=None):
        """翻译一条约束，返回 (PICT 文本, warnings)。"""
        return _translate_constraint(expr, self.COLUMNS, self.DOMAINS if domains is None else domains, [])

    def test_top_level_ordering_between_columns_is_one_line(self) -> None:
        """顶层的大小比较：一行（以前被丢弃）。"""
        text, warnings = self._translate("gamma.dimension <= x1.dimension")
        assert text == "([gamma_dimension] <= [x1_dimension]);"
        assert warnings == []

    @pytest.mark.parametrize(
        "expr, expected",
        [
            ("gamma.dimension == x1.dimension", "([gamma_dimension] = [x1_dimension]);"),
            ("gamma.dimension != x1.dimension", "([gamma_dimension] <> [x1_dimension]);"),
            ("x.dtype == y.dtype", "([x_dtype] = [y_dtype]);"),
            ("gamma.dimension < x1.dimension", "([gamma_dimension] < [x1_dimension]);"),
            ("gamma.dimension > x1.dimension", "([gamma_dimension] > [x1_dimension]);"),
            ("gamma.dimension >= x1.dimension", "([gamma_dimension] >= [x1_dimension]);"),
        ],
    )
    def test_top_level_six_operators(self, expr: str, expected: str) -> None:
        """六种比较符。"""
        text, warnings = self._translate(expr)
        assert text == expected
        assert warnings == []

    def test_equality_with_different_domains_is_still_one_line(self) -> None:
        """两列取值不同时也是一行。"""
        text, warnings = self._translate("x.dtype == z.dtype")
        assert text == "([x_dtype] = [z_dtype]);"
        assert warnings == []

    def test_ordering_as_ternary_condition(self) -> None:
        """比较在三元表达式的条件里。"""
        text, warnings = self._translate("(x.length == y.length) if (gamma.dimension <= x1.dimension) else True")
        assert text == "IF ([gamma_dimension] <= [x1_dimension]) THEN ([x_length] = [y_length]);"
        assert warnings == []

    def test_equality_in_ternary_conclusion_is_not_expanded(self) -> None:
        """等号在三元表达式的结果位置，带条件。"""
        text, warnings = self._translate('(x.dtype == y.dtype) if (x.dtype in ["FLOAT16", "FLOAT32"]) else True')
        assert text == 'IF ([x_dtype] in {"FLOAT16", "FLOAT32"}) THEN ([x_dtype] = [y_dtype]);'
        assert warnings == []

    def test_and_terms_keep_one_line_each(self) -> None:
        """and 连接的两条比较各一行。"""
        text, warnings = self._translate("x.dtype == y.dtype and gamma.dimension >= x1.dimension")
        assert text == "([x_dtype] = [y_dtype]);\n([gamma_dimension] >= [x1_dimension]);"
        assert warnings == []

    def test_chained_comparison_between_constant_and_column(self) -> None:
        """链式比较拆成两行。"""
        text, warnings = self._translate("0 <= s.range_value < gamma.dimension")
        assert text == "([s_range_value] >= 0);\n([s_range_value] < [gamma_dimension]);"
        assert warnings == []

    def test_or_disjunct_keeps_column_ordering(self) -> None:
        """or 的一支是两列比较。"""
        text, warnings = self._translate("s.range_value == 2 or (gamma.dimension < x1.dimension)")
        assert text == "(([s_range_value] = 2) OR ([gamma_dimension] < [x1_dimension]));"
        assert warnings == []

    @pytest.mark.parametrize(
        "expr, expected",
        [
            # ``A or (x == y)`` 等价于 ``A 不成立 -> x == y``
            ("s.range_value == 2 or x.length == y.length",
             "IF (NOT ([s_range_value] = 2)) THEN [x_length] = [y_length];"),
            ("not(s.range_value == 2) or (x.length == y.length)",
             "IF ([s_range_value] = 2) THEN [x_length] = [y_length];"),
        ],
    )
    def test_equality_in_or_is_written_as_one_guarded_line(self, expr: str, expected: str) -> None:
        """or 带条件的等号：一行 IF-THEN（以前按公共值展开成多行）。"""
        text, warnings = self._translate(expr)
        assert text == expected
        assert warnings == []

    def test_any_of_column_equalities(self) -> None:
        """any([...]) 里的两列相等。"""
        text, warnings = self._translate("any([x.dtype == y.dtype, gamma.dimension == x1.dimension])")
        assert text == "(([x_dtype] = [y_dtype]) OR ([gamma_dimension] = [x1_dimension]));"
        assert warnings == []

    def test_same_column_is_not_compared_to_itself(self) -> None:
        """同一列和自己比：PICT 不允许，退回按公共值展开。"""
        text, warnings = self._translate("x.dtype == x.dtype")
        assert text is not None
        assert "[x_dtype] = [x_dtype]" not in text
        assert all(line.startswith('IF [x_dtype] = "') for line in text.splitlines())

    def test_columns_of_different_types_are_not_compared_directly(self) -> None:
        """数值列和文本列比较：PICT 报类型不同，保持原来的处理。"""
        text, warnings = self._translate("s.range_value == x.dtype")
        assert text is None
        assert any("has no common value" in w for w in warnings)

        text, warnings = self._translate("s.range_value > x.dtype")
        assert text is None
        assert any("not expressible" in w for w in warnings)

    def test_column_types_unknown_falls_back_to_expansion(self) -> None:
        """判断不了列类型：退回按公共值展开。"""
        text, warnings = self._translate("x.dtype == y.dtype", domains={})
        assert text is None
        assert any("has no common value" in w for w in warnings)

    def test_missing_column_falls_back_to_previous_handling(self) -> None:
        """列不在模型里：保持原来的处理。"""
        text, warnings = _translate_constraint("x.dtype == missing.dtype", {"x_dtype"}, {"x_dtype": ["FLOAT16"]}, [])
        assert text is None
        assert any("has no common value" in w for w in warnings)

    def test_column_type_follows_what_is_written_in_the_model(self) -> None:
        """PICT 只看取值写出来像不像数字。"""
        assert _pict_column_kind([1, 2, 2.5]) == "num"
        assert _pict_column_kind(["1", "2"]) == "num"
        assert _pict_column_kind(["FLOAT16", "INT8"]) == "text"
        assert _pict_column_kind([True, False]) == "text"
        assert _pict_column_kind([0, 1, "static"]) == "text"
        assert _pict_column_kind([None, [-2, -1]]) == ""
        assert _pict_column_kind([]) == ""

    def test_native_helper_returns_none_when_not_applicable(self) -> None:
        """不能写成两列比较的几种情况都返回 None。"""
        assert _native_cross_comparison(
            "x_dtype", ast.Eq(), "y_dtype", self.COLUMNS, self.DOMAINS) == "[x_dtype] = [y_dtype]"
        assert _native_cross_comparison(
            "x_dtype", ast.Eq(), "x_dtype", self.COLUMNS, self.DOMAINS) is None
        assert _native_cross_comparison(
            "x_dtype", ast.Eq(), "nope_dtype", self.COLUMNS, self.DOMAINS) is None
        assert _native_cross_comparison(
            "x_dtype", ast.Eq(), "y_dtype", self.COLUMNS, None) is None
        assert _native_cross_comparison(
            "s_range_value", ast.Lt(), "x_dtype", self.COLUMNS, self.DOMAINS) is None
        assert _native_cross_comparison(
            "s_range_value", ast.In(), "x_dtype", self.COLUMNS, self.DOMAINS) is None

    def test_convert_domain_json_writes_column_comparisons_directly(self) -> None:
        """走正式入口：三条比较都进模型。"""
        domain_data = {
            "parameters": {
                "gamma": {"dimension": [1, 2, 3, 4]},
                "x1": {"dimension": [1, 2, 3, 4]},
                "x": {"dtype": ["FLOAT16", "FLOAT32", "INT8"], "length": [1, 2, 128]},
                "y": {"dtype": ["FLOAT16", "FLOAT32", "INT8"], "length": [1, 128, 512]},
                "s": {"range_value": [0, 1, 2]},
            },
            "constraints": [
                "gamma.dimension <= x1.dimension",
                "x.dtype == y.dtype",
                "(x.length == y.length) if (s.range_value == 2) else True",
            ],
        }
        model = convert_domain_json_to_pict_model("TestNativeCross", domain_data)
        assert model.dropped_constraints == []
        assert model.pict_constraints == [
            "([gamma_dimension] <= [x1_dimension]);",
            "([x_dtype] = [y_dtype]);",
            "IF ([s_range_value] = 2) THEN ([x_length] = [y_length]);",
        ]

    def test_real_pict_accepts_column_comparisons_and_rows_satisfy_them(self, tmp_path) -> None:
        """用项目自带的 PICT 实跑，每一行都满足这三条比较。"""
        command = resolve_pict_command_with_fallback()
        if command is None:
            pytest.skip("PICT 可执行文件不可用")
        model_path = tmp_path / "column_comparison_model.txt"
        if " " in str(model_path):
            pytest.skip("PICT 打不开带空格的路径")

        domain_data = {
            "parameters": {
                "gamma": {"dimension": [1, 2, 3, 4]},
                "x1": {"dimension": [1, 2, 3, 4]},
                "x": {"dtype": ["FLOAT16", "FLOAT32", "INT8"], "length": [1, 2, 128]},
                "y": {"dtype": ["FLOAT16", "FLOAT32", "INT8"], "length": [1, 128, 512]},
                "s": {"range_value": [0, 1, 2]},
            },
            "constraints": [
                "gamma.dimension <= x1.dimension",
                "x.dtype == y.dtype",
                "(x.length == y.length) if (s.range_value == 2) else True",
            ],
        }
        model = convert_domain_json_to_pict_model("TestNativeCross", domain_data)
        model_path.write_text(model.model_text, encoding="utf-8")

        result, _ = _run_pict(command, str(model_path), 2, None, 60)

        assert result is not None and result.returncode == 0, result.stderr if result else None
        cases, _ = _parse_tsv(result.stdout)
        assert cases
        for row in cases:
            assert row["gamma_dimension"] <= row["x1_dimension"]
            assert row["x_dtype"] == row["y_dtype"]
            if row["s_range_value"] == 2:
                assert row["x_length"] == row["y_length"]

    def test_generate_with_real_pict_keeps_rows_that_satisfy_the_comparison(self, tmp_path) -> None:
        """走完整的 generate()，留下的每一行都满足这条比较。"""
        command = resolve_pict_command_with_fallback()
        if command is None:
            pytest.skip("PICT 可执行文件不可用")
        domain_data = {
            "parameters": {
                "gamma": {"dimension": [1, 2, 3, 4], "range_value": ["Typical"], "is_present": [True]},
                "x1": {"dimension": [1, 2, 3, 4], "range_value": ["Typical"], "is_present": [True]},
            },
            "constraints": ["gamma.dimension <= x1.dimension"],
        }
        domain_path = tmp_path / "domain_data.json"
        domain_path.write_text(json.dumps(domain_data), encoding="utf-8")
        config = load_config(str(domain_path))
        constraint = build_constraint(config.constraints, list(config.parameters.keys()))
        universe, tracker, builder = build_universe_and_tracker(config, constraint)
        options = GeneratorOptions()
        candidate_gen = CandidateGenerator(
            config=config, constraint=constraint, random_seed=options.random_seed,
            universe=universe, coverage_tracker=tracker,
        )
        gen = PICTGenerator(
            universe=universe, coverage_tracker=tracker, constraint=constraint, config=options,
            candidate_generator=candidate_gen, pair_builder=builder, operator_name="TestNativeCross",
            domain_data=domain_data, model_output_dir=str(tmp_path), pict_exe=command.executable,
        )

        result = gen.generate()

        assert gen.pict_used
        rows = [(case.values["gamma"]["dimension"], case.values["x1"]["dimension"]) for case in result.suite.cases]
        assert rows and all(gamma <= x1 for gamma, x1 in rows)
        saved = (tmp_path / "TestNativeCross_pict_model.txt").read_text(encoding="utf-8")
        assert "([gamma_dimension] <= [x1_dimension]);" in saved


class TestMaxMinComparison:
    """和 max()/min() 的比较，改写成两列比较、常数比较和 IF-THEN（以前被丢弃）。"""

    COLUMNS = {"out_dimension", "a_dimension", "b_dimension", "c_dimension", "d_dimension",
               "opt_dimension", "opt_is_present", "s_range_value"}
    DOMAINS = {
        "out_dimension": [0, 1, 2, 3, 4], "a_dimension": [1, 2, 3, 4], "b_dimension": [1, 2, 3, 4],
        "c_dimension": [1, 2, 3, 4], "d_dimension": [1, 2, 3, 4],
        "opt_dimension": [1, 2, 3, 4], "opt_is_present": [True, False], "s_range_value": [0, 1, 2],
    }
    # 实跑 PICT 用的两组约束（同一组里的约束要能同时成立）
    REAL_CONSTRAINTS = [
        [
            "out.dimension == max(a.dimension, b.dimension)",
            "out.dimension >= max(b.dimension, 2)",
            "out.dimension < max(a.dimension, b.dimension + 1)",
            "max(c.dimension, d.dimension) > out.dimension",
            "out.dimension != min(c.dimension, d.dimension)",
            "(c.dimension == max(c.dimension, d.dimension)) if (s.range_value == 0) else True",
            "s.range_value == 1 or (d.dimension == max(a.dimension, 3))",
            "not (b.dimension == max(c.dimension, d.dimension)) or s.range_value == 2",
        ],
        [
            "out.dimension != max(a.dimension, b.dimension)",
            "(a.dimension >= max(a.dimension, c.dimension)) or (s.range_value == 2)",
            "(s.range_value == 0 and d.dimension == max(d.dimension, a.dimension)) or (s.range_value != 0)",
            "(a.dimension != max(a.dimension, c.dimension + 1)) if (s.range_value != 2) else True",
        ],
    ]

    def _translate(self, expr: str):
        """翻译一条约束，返回 (PICT 文本, warnings)。"""
        return _translate_constraint(expr, self.COLUMNS, self.DOMAINS, [])

    @staticmethod
    def _holds(expr: str, row: dict) -> bool:
        """用 PICT 输出行里的取值求原表达式的值。"""
        code = re.sub(r"(\w+)\.(\w+)", r'row["\1_\2"]', expr)
        values = {k: {"true": True, "false": False}.get(v, v) if isinstance(v, str) else v
                  for k, v in row.items()}
        return eval(code, {"__builtins__": {}, "max": max, "min": min}, {"row": values})

    @pytest.mark.parametrize(
        "expr, expected",
        [
            ("out.dimension == max(a.dimension, b.dimension)",
             "IF ([a_dimension] >= [b_dimension]) THEN ([out_dimension] = [a_dimension]);\n"
             "IF (NOT ([a_dimension] >= [b_dimension])) THEN ([out_dimension] = [b_dimension]);"),
            ("out.dimension != max(a.dimension, b.dimension)",
             "IF ([a_dimension] >= [b_dimension]) THEN ([out_dimension] <> [a_dimension]);\n"
             "IF (NOT ([a_dimension] >= [b_dimension])) THEN ([out_dimension] <> [b_dimension]);"),
            ("out.dimension > max(a.dimension, b.dimension)",
             "([out_dimension] > [a_dimension]);\n([out_dimension] > [b_dimension]);"),
            ("out.dimension >= max(a.dimension, b.dimension)",
             "([out_dimension] >= [a_dimension]);\n([out_dimension] >= [b_dimension]);"),
            ("out.dimension < max(a.dimension, b.dimension)",
             "(([out_dimension] < [a_dimension]) OR ([out_dimension] < [b_dimension]));"),
            ("out.dimension <= max(a.dimension, b.dimension)",
             "(([out_dimension] <= [a_dimension]) OR ([out_dimension] <= [b_dimension]));"),
            ("out.dimension == min(a.dimension, b.dimension)",
             "IF ([a_dimension] <= [b_dimension]) THEN ([out_dimension] = [a_dimension]);\n"
             "IF (NOT ([a_dimension] <= [b_dimension])) THEN ([out_dimension] = [b_dimension]);"),
            ("out.dimension > min(a.dimension, b.dimension)",
             "(([out_dimension] > [a_dimension]) OR ([out_dimension] > [b_dimension]));"),
            ("max(a.dimension, b.dimension) <= out.dimension",
             "([out_dimension] >= [a_dimension]);\n([out_dimension] >= [b_dimension]);"),
            ("out.dimension == max(1, 3)", "([out_dimension] = 3);"),
            ("out.dimension == max(a.dimension)", "([out_dimension] = [a_dimension]);"),
        ],
    )
    def test_six_operators_and_both_sides(self, expr: str, expected: str) -> None:
        """六种比较符、max/min 在任意一边、参数全是常数或只有一个。"""
        text, warnings = self._translate(expr)
        assert text == expected
        assert warnings == []

    def test_constant_argument(self) -> None:
        """参数里有常数。"""
        text, warnings = self._translate("out.dimension == max(a.dimension, 1)")
        assert text == ("IF ([a_dimension] >= 1) THEN ([out_dimension] = [a_dimension]);\n"
                        "IF (NOT ([a_dimension] >= 1)) THEN ([out_dimension] = 1);")
        assert warnings == []

    def test_argument_with_arithmetic_is_evaluated_per_value(self) -> None:
        """带算术的参数：按它引用的列的候选值逐个算成常数。"""
        text, warnings = self._translate("out.dimension == max(a.dimension, b.dimension + 1)")
        lines = text.splitlines()
        assert len(lines) == 8
        assert "IF ([b_dimension] = 1) AND ([a_dimension] >= 2) THEN ([out_dimension] = [a_dimension]);" in lines
        assert "IF ([b_dimension] = 4) AND (NOT ([a_dimension] >= 5)) THEN ([out_dimension] = 5);" in lines
        assert warnings == []

    def test_conditional_argument(self) -> None:
        """参数是三元表达式：引用的两列都按候选值取值。"""
        text, warnings = self._translate(
            "out.dimension == max(a.dimension, (1 if opt.is_present == False else opt.dimension))")
        lines = text.splitlines()
        assert len(lines) == 16
        assert ('IF (([opt_dimension] = 1) AND ([opt_is_present] = "true")) AND ([a_dimension] >= 1) '
                'THEN ([out_dimension] = [a_dimension]);') in lines
        assert ('IF (([opt_dimension] = 1) AND ([opt_is_present] = "false")) AND (NOT ([a_dimension] >= 1)) '
                'THEN ([out_dimension] = 1);') in lines
        assert warnings == []

    def test_three_arguments_and_left_is_one_of_them(self) -> None:
        """三个参数；左边也是参数之一。"""
        text, warnings = self._translate("a.dimension == max(a.dimension, b.dimension, c.dimension)")
        assert text == (
            "IF (NOT (([a_dimension] >= [b_dimension]) AND ([a_dimension] >= [c_dimension]))) "
            "AND ([b_dimension] >= [c_dimension]) THEN ([a_dimension] = [b_dimension]);\n"
            "IF (NOT (([a_dimension] >= [b_dimension]) AND ([a_dimension] >= [c_dimension]))) "
            "AND (NOT ([b_dimension] >= [c_dimension])) THEN ([a_dimension] = [c_dimension]);")
        text, _ = self._translate("a.dimension < max(a.dimension, b.dimension, c.dimension)")
        assert text == "(([a_dimension] < [b_dimension]) OR ([a_dimension] < [c_dimension]));"
        assert warnings == []

    def test_constant_on_the_left(self) -> None:
        """左边是常数：有的取值组合下恒假，写成「这个组合的条件不能成立」。"""
        text, warnings = self._translate("2 > max(a.dimension, b.dimension + 1)")
        assert text == ("([b_dimension] <> 1);\n([b_dimension] <> 2);\n"
                        "([b_dimension] <> 3);\n([b_dimension] <> 4);")
        assert warnings == []

    def test_inside_ternary_and_or_not(self) -> None:
        """比较在三元、and、or、not 里面：外层的条件并进每项的 IF 条件。"""
        text, _ = self._translate(
            "(out.dimension == max(a.dimension, b.dimension)) if (s.range_value == 0) else True")
        assert text == (
            "IF ([s_range_value] = 0) AND ([a_dimension] >= [b_dimension]) THEN ([out_dimension] = [a_dimension]);\n"
            "IF ([s_range_value] = 0) AND (NOT ([a_dimension] >= [b_dimension])) THEN ([out_dimension] = [b_dimension]);")
        text, _ = self._translate("out.dimension >= max(a.dimension, b.dimension) and out.dimension != c.dimension")
        assert text == ("([out_dimension] >= [a_dimension]);\n([out_dimension] >= [b_dimension]);\n"
                        "([out_dimension] <> [c_dimension]);")
        text, _ = self._translate("s.range_value == 0 or (out.dimension == max(a.dimension, b.dimension))")
        assert text == (
            "IF ([s_range_value] <> 0) AND ([a_dimension] >= [b_dimension]) THEN ([out_dimension] = [a_dimension]);\n"
            "IF ([s_range_value] <> 0) AND (NOT ([a_dimension] >= [b_dimension])) "
            "THEN ([out_dimension] = [b_dimension]);")
        text, _ = self._translate(
            "(s.range_value == 0 and out.dimension == max(a.dimension, b.dimension)) or out.dimension == 4")
        assert text == (
            "IF ([out_dimension] <> 4) THEN ([s_range_value] = 0);\n"
            "IF (([out_dimension] <> 4) AND ([s_range_value] = 0)) AND ([a_dimension] >= [b_dimension]) "
            "THEN ([out_dimension] = [a_dimension]);\n"
            "IF (([out_dimension] <> 4) AND ([s_range_value] = 0)) AND (NOT ([a_dimension] >= [b_dimension])) "
            "THEN ([out_dimension] = [b_dimension]);")
        text, _ = self._translate("not (s.range_value == 0 or out.dimension == max(a.dimension, b.dimension))")
        assert text == ("([s_range_value] <> 0);\n"
                        "IF ([a_dimension] >= [b_dimension]) THEN ([out_dimension] <> [a_dimension]);\n"
                        "IF (NOT ([a_dimension] >= [b_dimension])) THEN ([out_dimension] <> [b_dimension]);")

    def test_untranslatable_sibling_term_is_dropped(self) -> None:
        """and 里另有翻译不了的项（张量 shape 的比较）：只丢那一项，改写出来的行照常保留。"""
        text, _ = self._translate(
            "out.dimension == max(a.dimension, b.dimension) and (a.shape[0] == b.shape[0] or a.dimension == 4)")
        assert text == ("IF ([a_dimension] >= [b_dimension]) THEN ([out_dimension] = [a_dimension]);\n"
                        "IF (NOT ([a_dimension] >= [b_dimension])) THEN ([out_dimension] = [b_dimension]);")

    def test_other_branch_of_ternary(self) -> None:
        """三元里不含 max()/min() 的那一支，在条件不成立时也要成立。"""
        text, _ = self._translate(
            "(out.dimension == max(a.dimension, b.dimension)) if (s.range_value == 0) else (out.dimension == c.dimension)")
        assert text == ("IF ([s_range_value] = 0) AND ([a_dimension] >= [b_dimension]) THEN ([out_dimension] = [a_dimension]);\n"
                        "IF ([s_range_value] = 0) AND (NOT ([a_dimension] >= [b_dimension])) "
                        "THEN ([out_dimension] = [b_dimension]);\n"
                        "IF ([s_range_value] <> 0) THEN ([out_dimension] = [c_dimension]);")

    def test_chained_comparison(self) -> None:
        """链式比较：先拆成两两比较，再各自改写。"""
        text, warnings = self._translate("min(a.dimension, b.dimension) <= out.dimension <= max(a.dimension, b.dimension)")
        assert text == ("(([out_dimension] >= [a_dimension]) OR ([out_dimension] >= [b_dimension]));\n"
                        "(([out_dimension] <= [a_dimension]) OR ([out_dimension] <= [b_dimension]));")
        assert warnings == []

    def test_over_limit_keeps_previous_handling(self) -> None:
        """超出 PICT 承受能力：保持原来的处理，并说明原因。"""
        for expr in ("out.dimension == max(a.dimension, b.dimension, c.dimension, d.dimension)",
                     "out.dimension == max(a.dimension, b.dimension, c.dimension + 1, d.dimension + 1)"):
            text, warnings = self._translate(expr)
            assert text is None
            assert any("not rewritten" in w for w in warnings)

    def test_always_true_or_false(self) -> None:
        """两边都是常数：恒真不进模型，恒假和原来一样被剔除。"""
        assert self._translate("4 >= max(1, 3)") == ("", [])
        text, _ = self._translate("5 == max(1, 3)")
        assert text is None

    @pytest.mark.parametrize("constraints", REAL_CONSTRAINTS)
    def test_real_pict_rows_satisfy_the_original_expressions(self, tmp_path, constraints) -> None:
        """用项目自带的 PICT 实跑，每一行都满足原来带 max()/min() 的表达式。"""
        command = resolve_pict_command_with_fallback()
        if command is None:
            pytest.skip("PICT 可执行文件不可用")
        model_path = tmp_path / "max_min_model.txt"
        if " " in str(model_path):
            pytest.skip("PICT 打不开带空格的路径")
        dims = [1, 2, 3, 4]
        domain_data = {
            "parameters": {
                "out": {"dimension": [0] + dims}, "a": {"dimension": list(dims)}, "b": {"dimension": list(dims)},
                "c": {"dimension": list(dims)}, "d": {"dimension": list(dims)},
                "opt": {"dimension": list(dims), "is_present": [True, False]},
                "s": {"range_value": [0, 1, 2]},
            },
            "constraints": constraints,
        }
        model = convert_domain_json_to_pict_model("TestMaxMin", domain_data)
        assert model.dropped_constraints == []
        model_path.write_text(model.model_text, encoding="utf-8")

        result, _ = _run_pict(command, str(model_path), 2, None, 60)

        assert result is not None and result.returncode == 0, result.stderr if result else None
        cases, _ = _parse_tsv(result.stdout)
        assert len(cases) >= 5
        for row in cases:
            for expr in constraints:
                assert self._holds(expr, row), (expr, row)

    def test_generate_with_real_pict_keeps_rows_that_satisfy_max(self, tmp_path) -> None:
        """走完整的 generate()，留下的每一行都满足这条带 max() 的约束。"""
        command = resolve_pict_command_with_fallback()
        if command is None:
            pytest.skip("PICT 可执行文件不可用")
        common = {"range_value": ["Typical"], "is_present": [True]}
        domain_data = {
            "parameters": {
                "out": dict(common, dimension=[0, 1, 2, 3, 4]),
                "a": dict(common, dimension=[1, 2, 3, 4]),
                "b": dict(common, dimension=[1, 2, 3, 4]),
            },
            "constraints": ["out.dimension == max(a.dimension, b.dimension)"],
        }
        domain_path = tmp_path / "domain_data.json"
        domain_path.write_text(json.dumps(domain_data), encoding="utf-8")
        config = load_config(str(domain_path))
        constraint = build_constraint(config.constraints, list(config.parameters.keys()))
        universe, tracker, builder = build_universe_and_tracker(config, constraint)
        options = GeneratorOptions()
        candidate_gen = CandidateGenerator(
            config=config, constraint=constraint, random_seed=options.random_seed,
            universe=universe, coverage_tracker=tracker,
        )
        gen = PICTGenerator(
            universe=universe, coverage_tracker=tracker, constraint=constraint, config=options,
            candidate_generator=candidate_gen, pair_builder=builder, operator_name="TestMaxMin",
            domain_data=domain_data, model_output_dir=str(tmp_path), pict_exe=command.executable,
        )

        result = gen.generate()

        assert gen.pict_used
        rows = [(case.values["out"]["dimension"], case.values["a"]["dimension"], case.values["b"]["dimension"])
                for case in result.suite.cases]
        assert len(rows) >= 10 and all(out == max(a, b) for out, a, b in rows)


class TestArithmeticComparison:
    """和算术式（加减乘除、取模、负号）的比较：算术式里的列按候选值逐个取值算成常数（以前被丢弃）。"""

    COLUMNS = {"out_dimension", "x_dimension", "a_dimension", "b_dimension", "t_dimension", "dim_range_value",
               "keepDim_range_value", "numHeads_range_value", "numKeyValueHeads_range_value", "s_range_value",
               "p_range_value", "q_range_value", "u_range_value"}
    DOMAINS = {
        "out_dimension": [0, 1, 2, 3, 4], "x_dimension": [1, 2, 3, 4], "a_dimension": [1, 2, 3, 4],
        "b_dimension": [1, 2, 3, 4], "t_dimension": [1, 2, 3, 4], "dim_range_value": [-2, -1, 0, 1, 2],
        "keepDim_range_value": [True, False], "numHeads_range_value": [1, 2, 4, 8],
        "numKeyValueHeads_range_value": [0, 1, 2, 4], "s_range_value": [0, 1, 2],
        "p_range_value": [1, 2, 3, 4, 5, 6, 7, 8], "q_range_value": [1, 2, 3, 4, 5, 6, 7, 8],
        "u_range_value": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    }
    REAL_CONSTRAINTS = [
        "out.dimension == t.dimension + 1",
        "-x.dimension <= dim.range_value <= x.dimension - 1",
        "(numHeads.range_value % numKeyValueHeads.range_value == 0) if (numKeyValueHeads.range_value != 0) else True",
        "(out.dimension != a.dimension + 1) if (s.range_value == 0) else (out.dimension != a.dimension + 2)",
        "s.range_value != 1 or out.dimension == b.dimension * 2",
    ]

    def _translate(self, expr: str):
        """翻译一条约束，返回 (PICT 文本, warnings)。"""
        return _translate_constraint(expr, self.COLUMNS, self.DOMAINS, [])

    @staticmethod
    def _holds(expr: str, row: dict) -> bool:
        """用 PICT 输出行里的取值求原表达式的值。"""
        code = re.sub(r"(\w+)\.(\w+)", r'row["\1_\2"]', expr)
        values = {k: {"true": True, "false": False}.get(v, v) if isinstance(v, str) else v for k, v in row.items()}
        return eval(code, {"__builtins__": {}}, {"row": values})

    def test_arithmetic_on_either_side(self) -> None:
        """加减乘除、负号：算术式里的列每取一个值写一行。"""
        text, warnings = self._translate("out.dimension == t.dimension + 1")
        assert text == ("IF ([t_dimension] = 1) THEN ([out_dimension] = 2);\n"
                        "IF ([t_dimension] = 2) THEN ([out_dimension] = 3);\n"
                        "IF ([t_dimension] = 3) THEN ([out_dimension] = 4);\n"
                        "IF ([t_dimension] = 4) THEN ([out_dimension] = 5);")
        assert warnings == []
        text, _ = self._translate("out.dimension - 1 == t.dimension")
        assert text == ("IF ([out_dimension] = 0) THEN ([t_dimension] = -1);\n"
                        "IF ([out_dimension] = 1) THEN ([t_dimension] = 0);\n"
                        "IF ([out_dimension] = 2) THEN ([t_dimension] = 1);\n"
                        "IF ([out_dimension] = 3) THEN ([t_dimension] = 2);\n"
                        "IF ([out_dimension] = 4) THEN ([t_dimension] = 3);")
        text, _ = self._translate("-x.dimension <= dim.range_value <= x.dimension - 1")
        assert text == ("IF ([x_dimension] = 1) THEN ([dim_range_value] >= -1);\n"
                        "IF ([x_dimension] = 2) THEN ([dim_range_value] >= -2);\n"
                        "IF ([x_dimension] = 3) THEN ([dim_range_value] >= -3);\n"
                        "IF ([x_dimension] = 4) THEN ([dim_range_value] >= -4);\n"
                        "IF ([x_dimension] = 1) THEN ([dim_range_value] <= 0);\n"
                        "IF ([x_dimension] = 2) THEN ([dim_range_value] <= 1);\n"
                        "IF ([x_dimension] = 3) THEN ([dim_range_value] <= 2);\n"
                        "IF ([x_dimension] = 4) THEN ([dim_range_value] <= 3);")

    def test_modulo(self) -> None:
        """取模：不整除的取值组合写成「不能同时成立」。"""
        text, warnings = self._translate("numHeads.range_value % numKeyValueHeads.range_value == 0")
        assert text == ("(([numHeads_range_value] <> 1) OR ([numKeyValueHeads_range_value] <> 2));\n"
                        "(([numHeads_range_value] <> 1) OR ([numKeyValueHeads_range_value] <> 4));\n"
                        "(([numHeads_range_value] <> 2) OR ([numKeyValueHeads_range_value] <> 4));")
        assert warnings == []

    def test_inside_ternary_and_or_not(self) -> None:
        """比较在三元、or、not 里面：外层的条件并进每行的 IF 条件；三元里不含算术的那一支也写进去。"""
        text, _ = self._translate(
            "(out.dimension == x.dimension) if (keepDim.range_value == True) else (out.dimension == x.dimension - 1)")
        assert text == ('IF ([keepDim_range_value] = "true") THEN ([out_dimension] = [x_dimension]);\n'
                        'IF (([keepDim_range_value] <> "true") AND ([x_dimension] = 1)) THEN ([out_dimension] = 0);\n'
                        'IF (([keepDim_range_value] <> "true") AND ([x_dimension] = 2)) THEN ([out_dimension] = 1);\n'
                        'IF (([keepDim_range_value] <> "true") AND ([x_dimension] = 3)) THEN ([out_dimension] = 2);\n'
                        'IF (([keepDim_range_value] <> "true") AND ([x_dimension] = 4)) THEN ([out_dimension] = 3);')
        text, _ = self._translate("out.dimension == a.dimension + 1 or s.range_value == 0")
        assert text == ("IF (([s_range_value] <> 0) AND ([a_dimension] = 1)) THEN ([out_dimension] = 2);\n"
                        "IF (([s_range_value] <> 0) AND ([a_dimension] = 2)) THEN ([out_dimension] = 3);\n"
                        "IF (([s_range_value] <> 0) AND ([a_dimension] = 3)) THEN ([out_dimension] = 4);\n"
                        "IF (([s_range_value] <> 0) AND ([a_dimension] = 4)) THEN ([out_dimension] = 5);")
        text, _ = self._translate("not (out.dimension == a.dimension + 1)")
        assert text == ("IF ([a_dimension] = 1) THEN ([out_dimension] <> 2);\n"
                        "IF ([a_dimension] = 2) THEN ([out_dimension] <> 3);\n"
                        "IF ([a_dimension] = 3) THEN ([out_dimension] <> 4);\n"
                        "IF ([a_dimension] = 4) THEN ([out_dimension] <> 5);")

    def test_with_max_comparison_in_one_constraint(self) -> None:
        """同一条约束里既有 max() 的比较又有算术的比较：两部分的行都保留。"""
        text, warnings = self._translate(
            "out.dimension == max(a.dimension, b.dimension) and (a.dimension - b.dimension == 1 or a.dimension == 4)")
        assert text.startswith("IF ([a_dimension] >= [b_dimension]) THEN ([out_dimension] = [a_dimension]);\n"
                               "IF (NOT ([a_dimension] >= [b_dimension])) THEN ([out_dimension] = [b_dimension]);\n")
        assert len(text.splitlines()) == 15
        assert warnings == []

    def test_values_that_cannot_be_evaluated(self) -> None:
        """除数为 0 的取值组合算不出来：这个组合不写行。"""
        text, warnings = self._translate(
            "(numHeads.range_value % numKeyValueHeads.range_value == 0) if (numKeyValueHeads.range_value != 0) else True")
        assert len(text.splitlines()) == 3, text
        assert warnings == []

    def test_always_true_and_over_limit(self) -> None:
        """恒成立不写行；取值组合超过 512 种时保持原来的处理，并说明原因。"""
        assert self._translate("a.dimension + b.dimension + 4 >= 3") == ("", [])
        text, warnings = self._translate("out.dimension == p.range_value + q.range_value + u.range_value")
        assert text is None
        assert any("arithmetic" in w and "not rewritten" in w for w in warnings)

    def test_negative_constant_alone_is_not_arithmetic(self) -> None:
        """只是负数常数：和原来一样直接翻译。"""
        assert self._translate("dim.range_value >= -1") == ("([dim_range_value] >= -1);", [])

    def test_model_remembers_the_lines_without_arithmetic(self) -> None:
        """模型记下不改写算术时的约束行；PICT 第一次超时会换成它们重试。"""
        domain_data = {"parameters": {"out": {"dimension": [0, 1, 2, 3, 4]}, "t": {"dimension": [1, 2, 3, 4]}},
                       "constraints": ["1 <= out.dimension", "out.dimension == t.dimension + 1"]}
        model = convert_domain_json_to_pict_model("TestArithmetic", domain_data)
        assert model.lines_without_arithmetic == ["([out_dimension] >= 1);"]
        assert len(model.pict_constraints) == 5

    def test_first_timeout_drops_the_arithmetic_lines(self, tmp_path, monkeypatch) -> None:
        """PICT 第一次超时：先去掉按算术改写的行再重试，这些约束仍由出表后的逐行检查生效。"""
        command = resolve_pict_command_with_fallback()
        if command is None:
            pytest.skip("PICT 可执行文件不可用")
        common = {"range_value": ["Typical"], "is_present": [True]}
        domain_data = {
            "parameters": {"out": dict(common, dimension=[0, 1, 2, 3, 4]), "t": dict(common, dimension=[1, 2, 3, 4])},
            "constraints": ["1 <= out.dimension", "out.dimension == t.dimension + 1"],
        }
        domain_path = tmp_path / "domain_data.json"
        domain_path.write_text(json.dumps(domain_data), encoding="utf-8")
        config = load_config(str(domain_path))
        constraint = build_constraint(config.constraints, list(config.parameters.keys()))
        universe, tracker, builder = build_universe_and_tracker(config, constraint)
        options = GeneratorOptions()
        candidate_gen = CandidateGenerator(
            config=config, constraint=constraint, random_seed=options.random_seed,
            universe=universe, coverage_tracker=tracker,
        )
        gen = PICTGenerator(
            universe=universe, coverage_tracker=tracker, constraint=constraint, config=options,
            candidate_generator=candidate_gen, pair_builder=builder, operator_name="TestArithmeticTimeout",
            domain_data=domain_data, model_output_dir=str(tmp_path), pict_exe=command.executable,
        )
        models = []

        def fake_run_pict(cmd, model_path, strength, seed, timeout):
            """第一次调用模拟超时；之后返回 5 行，其中前两行不满足 out.dimension == t.dimension + 1。"""
            models.append(open(model_path, encoding="utf-8").read())
            if len(models) == 1:
                raise subprocess.TimeoutExpired(cmd, timeout)
            columns = gen._pict_model.columns
            first = {c: gen._pict_model.parameters[c][0] for c in columns}
            lines = ["\t".join(columns)]
            for out, t in [(0, 1), (1, 1), (2, 1), (3, 2), (4, 3)]:
                lines.append("\t".join({("out_dimension"): str(out), "t_dimension": str(t)}.get(c, first[c]) for c in columns))
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(lines) + "\n", stderr=""), 0.0

        monkeypatch.setattr(pg_module, "_run_pict", fake_run_pict)

        result = gen.generate()

        assert gen.pict_used
        assert "THEN" in models[0] and "THEN" not in models[1]
        assert "([out_dimension] >= 1);" in models[1]
        rows = {(case.values["out"]["dimension"], case.values["t"]["dimension"]) for case in result.suite.cases}
        assert rows == {(2, 1), (3, 2), (4, 3)}
        assert gen.pict_report.removed_constraints == []

    def test_real_pict_rows_satisfy_the_original_expressions(self, tmp_path) -> None:
        """用项目自带的 PICT 实跑，每一行都满足原来带算术的表达式。"""
        command = resolve_pict_command_with_fallback()
        if command is None:
            pytest.skip("PICT 可执行文件不可用")
        model_path = tmp_path / "arith_model.txt"
        if " " in str(model_path):
            pytest.skip("PICT 打不开带空格的路径")
        domain_data = {"parameters": {
            "out": {"dimension": [0, 1, 2, 3, 4]}, "x": {"dimension": [1, 2, 3, 4]}, "a": {"dimension": [1, 2, 3, 4]},
            "b": {"dimension": [1, 2, 3, 4]}, "t": {"dimension": [1, 2, 3, 4]},
            "dim": {"range_value": [-2, -1, 0, 1, 2]}, "keepDim": {"range_value": [True, False]},
            "numHeads": {"range_value": [1, 2, 4, 8]}, "numKeyValueHeads": {"range_value": [0, 1, 2, 4]},
            "s": {"range_value": [0, 1, 2]}}, "constraints": self.REAL_CONSTRAINTS}
        model = convert_domain_json_to_pict_model("TestArithmetic", domain_data)
        assert model.dropped_constraints == []
        model_path.write_text(model.model_text, encoding="utf-8")

        result, _ = _run_pict(command, str(model_path), 2, None, 60)

        assert result is not None and result.returncode == 0, result.stderr if result else None
        cases, _ = _parse_tsv(result.stdout)
        assert len(cases) >= 5
        for row in cases:
            for expr in self.REAL_CONSTRAINTS:
                assert self._holds(expr, row), (expr, row)


class TestCollectUnenforcedOrigins:
    """D1：组合期「无法保证」的约束集合（后过滤判定集 = 全量 - 该集合）。"""

    @staticmethod
    def _model(constraint_map, dropped=()):
        from types import SimpleNamespace

        return SimpleNamespace(constraint_map=constraint_map, dropped_constraints=list(dropped))

    def test_no_relax_no_drop_returns_empty(self):
        assert collect_unenforced_origins(self._model({"A": ["l1"]}), set()) == {}

    def test_relaxed_origin_excluded_as_whole(self):
        # 3 行里只删 1 行：残留行语义已弱于原文，整条排除
        model = self._model({"A": ["l1", "l2", "l3"], "B": ["l9"]})
        assert collect_unenforced_origins(model, {"l2"}) == {"A": "relaxed"}

    def test_fully_relaxed_origin_excluded(self):
        model = self._model({"A": ["l1", "l2"]})
        assert collect_unenforced_origins(model, {"l1", "l2"}) == {"A": "relaxed"}

    def test_translation_dropped_excluded(self):
        model = self._model({"A": ["l1"]}, dropped=["B"])
        assert collect_unenforced_origins(model, set()) == {"B": "translation_dropped"}

    def test_vacuous_constraint_not_reported(self):
        # 翻译结果为 0 行 = 恒真，永远成立，没有语义可丢
        assert collect_unenforced_origins(self._model({"A": []}), set()) == {}

    def test_model_none_returns_empty(self):
        assert collect_unenforced_origins(None, {"l1"}) == {}


class TestPostFilterJudgmentSet:
    """D2：后过滤只判「模型承诺过的约束」，未承诺的交 Z3。"""

    @staticmethod
    def _one_case_suite():
        suite = TestSuite()
        suite.add(TestCase())
        return suite

    def _make_generator(self, monkeypatch, model, report, suite):
        from types import SimpleNamespace

        from agent.generators.operator_param_combine.combination_result_generator.generator import pict_generator as pg

        gen = object.__new__(pg.PICTGenerator)
        gen._operator_name = "op"
        gen._pict_exe = None
        gen._wsl_distro = None
        gen._pict_timeout = 1
        gen._pict_max_rounds = 1
        gen._result_output_path = None
        gen._pict_model = None
        gen._pict_col_map = {}
        gen._pict_report = None
        gen._pict_used = False
        gen._unenforced_origins = {}
        gen._engine_decision = {}
        gen._config = SimpleNamespace(strength=2, random_seed=1)
        gen._coverage_tracker = SimpleNamespace(coverage_rate=lambda: 0.5)
        gen._build_pict_model = lambda: model
        gen.save_pict_model = lambda: None
        gen._pict_rows_to_suite = lambda cases: suite
        monkeypatch.setattr(pg, "check_pict_environment", lambda **kw: SimpleNamespace(
            available=True, failure_category="", platform="test", diagnostics=[], suggestions=[]))
        monkeypatch.setattr(pg, "execute_pict", lambda *a, **kw: report)
        return gen

    @staticmethod
    def _model(constraint_map, dropped=()):
        from types import SimpleNamespace

        return SimpleNamespace(constraint_map=constraint_map,
                               dropped_constraints=list(dropped),
                               col_map={"a_b": ("a", "b"), "c_d": ("c", "d")})

    @staticmethod
    def _report(removed=()):
        from types import SimpleNamespace

        # 真实的 PICT 输出是按 \t 分隔的表格；_parse_tsv 会丢弃不含 \t 的行
        return SimpleNamespace(success=True, removed_constraints=list(removed),
                               success_stdout="a_b\tc_d\nv1\tv2\n",
                               failure_category="", rounds=[])

    def test_relaxed_and_dropped_both_excluded(self, monkeypatch):
        model = self._model({"A": ["l1"], "B": ["l2"]}, dropped=["C"])
        gen = self._make_generator(monkeypatch, model, self._report(["l2"]), self._one_case_suite())
        result = gen._build_with_real_pict(0.0)
        assert gen._removed_constraint_origins == {"B", "C"}
        assert gen._unenforced_origins == {"B": "relaxed", "C": "translation_dropped"}
        assert result is not None
        assert result.combination_unenforced == (("B", "relaxed"), ("C", "translation_dropped"))
        assert result.engine_decision["reason"] == "pict_converged"

    def test_committed_constraints_still_judged(self, monkeypatch):
        # 没有任何松弛/丢弃时跳过集合必须为空 -> 后过滤仍然判全量（HEAD 行为）
        model = self._model({"A": ["l1"]})
        gen = self._make_generator(monkeypatch, model, self._report(), self._one_case_suite())
        gen._build_with_real_pict(0.0)
        assert gen._removed_constraint_origins == set()
        assert gen._unenforced_origins == {}

    def test_skip_set_reset_between_runs(self, monkeypatch):
        # 上一次运行留下的跳过集合不得残留（否则会静默豁免本次本应判定的约束）
        model = self._model({"A": ["l1"]})
        gen = self._make_generator(monkeypatch, model, self._report(), self._one_case_suite())
        gen._removed_constraint_origins = {"STALE"}
        gen._build_with_real_pict(0.0)
        assert gen._removed_constraint_origins == set()

    def test_zero_kept_records_reason(self, monkeypatch):
        model = self._model({"A": ["l1"]})
        empty_suite = TestSuite()
        gen = self._make_generator(monkeypatch, model, self._report(), empty_suite)
        assert gen._build_with_real_pict(0.0) is None
        assert gen._engine_decision["reason"] == "committed_constraints_violated"

    def test_engine_honors_skip_expressions(self):
        # 跳过语义的底层保证：skip 集合内的约束无论真假都不再拦行
        constraint = build_constraint(("a.dtype == 'X'", "b.dtype == 'Y'"))
        context = {"a": {"dtype": "Z"}, "b": {"dtype": "Y"}}
        assert constraint.evaluate(context) is False
        assert constraint.evaluate(context, skip_expressions={"a.dtype == 'X'"}) is True


class TestArtifactAccounting:
    """D3：未保证约束与引擎选择依据落盘。"""

    def test_generation_result_defaults(self):
        result = GenerationResult(suite=TestSuite(), coverage_rate=0.0, iterations=0, elapsed_time=0.0)
        assert result.combination_unenforced == ()
        assert result.engine_decision == {}

    def test_save_result_writes_new_keys(self, tmp_path):
        from agent.generators.operator_param_combine.combination_generator_main import \
            PairwiseParamCombinationGenerator

        result = GenerationResult(suite=TestSuite(), coverage_rate=0.5, iterations=0, elapsed_time=1.0)
        result.combination_unenforced = (("B", "translation_dropped"),)
        result.engine_decision = {"engine": "real_pict", "reason": "pict_converged",
                                  "signals": {"unenforced": 1}}
        path = tmp_path / "combination_data.json"
        PairwiseParamCombinationGenerator.save_result(result, str(path))
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["combination_unenforced"] == [
            {"expr": "B", "reason": "translation_dropped", "enforced_by": "z3"}]
        assert payload["engine_decision"]["reason"] == "pict_converged"


class TestSparseDisjunctionJudgement:
    """稀疏大析取判据：A（103 支/6 列/密度 1.4e-2）可解，B（26 支/16 列/2.1e-6）不可解。"""

    @staticmethod
    def _dense_expr(branches: int = 103) -> str:
        parts = []
        for index in range(branches):
            parts.append(
                "(x.dtype == 'D%d' and weight.dtype == 'E%d' and biasOptional.dtype == 'F%d'"
                " and scaleOptional.dtype == 'G%d' and out.dtype == 'H%d' and perTokenScaleOptional.dtype == 'I%d')"
                % ((index % 3,) * 6))
        return " or ".join(parts)

    @staticmethod
    def _sparse_expr(branches: int = 26, flags: int = 14) -> str:
        parts = []
        for index in range(branches):
            conjuncts = ["x.dtype == 'D%d'" % (index % 3), "weight.dtype == 'E%d'" % (index % 3)]
            for flag in range(flags):
                conjuncts.append("opt%d.is_present == False" % flag)
            parts.append("(" + " and ".join(conjuncts) + ")")
        return " or ".join(parts)

    @staticmethod
    def _sparse_domains(flags: int = 14):
        # x/weight 各 5 个取值 + 14 个两值 flag -> 积 25*2^14 = 409,600，密度 26/409600 ≈ 6.3e-5 < 1e-4",
        domains = {"x_dtype": 5, "weight_dtype": 5}
        for flag in range(flags):
            domains["opt%d_is_present" % flag] = 2
        return domains

    def test_dense_disjunction_is_solvable(self):
        from agent.generators.operator_param_combine.combination_result_generator.generator.pict_generator import (
            pict_unsolvable_reason,
            sparse_disjunction_metrics,
        )

        expr = self._dense_expr()
        domains = dict(zip(
            ["x_dtype", "weight_dtype", "biasOptional_dtype",
             "scaleOptional_dtype", "out_dtype", "perTokenScaleOptional_dtype"],
            [3, 3, 3, 3, 3, 3]))
        metrics = sparse_disjunction_metrics(expr, domains)
        assert metrics is not None and metrics["branches"] == 103
        assert metrics["density"] >= 1e-4
        assert pict_unsolvable_reason(expr, domains) is None

    def test_sparse_disjunction_is_unsolvable(self):
        from agent.generators.operator_param_combine.combination_result_generator.generator.pict_generator import (
            pict_unsolvable_reason,
            sparse_disjunction_metrics,
        )

        expr = self._sparse_expr()
        domains = self._sparse_domains()
        metrics = sparse_disjunction_metrics(expr, domains)
        assert metrics is not None
        assert metrics["columns"] == 16
        assert metrics["density"] < 1e-4
        reason = pict_unsolvable_reason(expr, domains)
        assert reason is not None and reason.startswith("sparse_disjunction(density=")

    def test_fallback_rule_without_domains(self):
        from agent.generators.operator_param_combine.combination_result_generator.generator.pict_generator import (
            pict_unsolvable_reason,
        )

        reason = pict_unsolvable_reason(self._sparse_expr(), None)
        assert reason is not None and "fallback" in reason
        # 稠密那份没有值域时按备用判据（6 列 / 4.7 比较每支）也不应命中
        assert pict_unsolvable_reason(self._dense_expr(), None) is None

    def test_small_disjunction_ignored(self):
        from agent.generators.operator_param_combine.combination_result_generator.generator.pict_generator import (
            pict_unsolvable_reason,
            sparse_disjunction_metrics,
        )

        expr = self._sparse_expr(branches=10)
        assert sparse_disjunction_metrics(expr, self._sparse_domains()) is None
        assert pict_unsolvable_reason(expr, self._sparse_domains()) is None

    def test_unsolvable_constraint_excluded_from_model_and_reported(self):
        from agent.generators.operator_param_combine.combination_result_generator.generator.pict_generator import (
            collect_unenforced_origins,
            convert_domain_json_to_pict_model,
        )

        flags = 14
        parameters = {"x": {"dtype": ["D0", "D1", "D2"]},
                      "weight": {"dtype": ["E0", "E1", "E2"]}}
        for flag in range(flags):
            parameters["opt%d" % flag] = {"is_present": [False, True]}
        sparse = self._sparse_expr(flags=flags)
        simple = "x.dtype == 'D0' or weight.dtype == 'E0'"
        model = convert_domain_json_to_pict_model(
            "op", {"parameters": parameters, "constraints": [sparse, simple]})
        assert any(sparse == item for item in model.unsolvable_constraints)
        assert sparse not in model.constraint_map
        assert simple in model.constraint_map
        unenforced = collect_unenforced_origins(model, set())
        assert unenforced.get(sparse) == "pict_unsolvable"


class TestDroppedConstraintWarning:
    """能正常翻译的约束不应带任何告警（有告警就说明翻译有损失）。"""

    COLUMNS = {"x_dimension", "x_length", "x_range_value", "y_range_value", "group_range_value", "out_dimension"}
    DOMAINS = {
        "x_dimension": [1, 2, 3], "x_length": [1, 2], "x_range_value": [1, 2], "y_range_value": [1, 2],
        "group_range_value": ["None"], "out_dimension": [1, 2, 3],
    }

    def _translate(self, expr: str):
        return _translate_constraint(expr, self.COLUMNS, self.DOMAINS, [])

    def test_translated_constraint_has_no_warning(self) -> None:
        text, warnings = self._translate("x.dimension == out.dimension and x.length == 1")
        assert text == "([x_dimension] = [out_dimension]);\n([x_length] = 1);"
        assert warnings == []