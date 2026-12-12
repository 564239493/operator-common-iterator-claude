import ast
import glob
import json
import os
import logging
from typing import List

import pytest

from agent.generators.operator_param_combine.combination_result_generator.coverage.coverage import CoverageTracker
from agent.generators.operator_param_combine.combination_result_generator.coverage.pair_builder import PairBuilder
from agent.generators.operator_param_combine.combination_result_generator.coverage.parameter import Factor
from agent.generators.operator_param_combine.combination_result_generator.coverage.universe import PairUniverse
from agent.generators.operator_param_combine.combination_result_generator.coverage.value import FactorValue

from agent.generators.operator_param_combine.combination_result_generator.generator.pict_generator import PICTGenerator, \
    _guarded_cross_eq_lines, _translate_or, collect_unenforced_origins, TestSuite, TestCase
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
