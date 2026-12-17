from __future__ import annotations
import copy
import json
import os
import time
from itertools import islice, cycle
from typing import List, Dict, Any

from typing import TYPE_CHECKING

from agent.generators.operator_param_combine.combination_result_generator.generator import PICTGenerator
from agent.generators.operator_param_combine.combination_result_generator.generator.row_completion import (
    complete_rows as complete_combination_rows, completion_diagnosis)

if TYPE_CHECKING:
    from agent.generators import OperatorRule

from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import DataMatchMap, ParamModelConfig
from agent.generators.data_definition.param_models_def import OperatorParameterCombination, ParameterPropertyData, \
    ParameterShapeProperty
from agent.generators.common_utils.timing import track_block, \
    record_time, reset, print_summary
from agent.generators.operator_param_combine.combination_result_generator.engine import build_constraint, \
    build_universe_and_tracker
from agent.generators.operator_param_combine.combination_result_generator.generator import GeneratorOptions, \
    CandidateGenerator, CoverageDrivenGenerator, GenerationResult
from agent.generators.operator_param_combine.combination_result_generator.model.generator_config import GeneratorConfig
from agent.generators.operator_param_combine.combination_result_generator.model.parameter_model import \
    ParameterAttribute, ParameterModel
from agent.generators.operator_param_combine.generate_combination_input.combination_input_generate import \
    CombinationInputGenerate

logger = LazyLogger()


class PairwiseParamCombinationGenerator:
    def __init__(self, operator_rule_data: OperatorRule, case_num: int = 1, combination_data_save_path=None,
                 combination_strategy: str = "constructive",
                 constructive_retry_limit: int = 12,
                 cluster_sample_k: int = 48,
                 pict_enabled: bool = True,
                 row_completion_enabled: bool = False,
                 row_completion_dry_run: bool = True,
                 row_completion_row_budget_ms: float = 500.0,
                 row_completion_total_budget_s: float = 20.0,
                 row_completion_max_nodes: int = 20000,
                 row_completion_target_columns=None,
                 row_completion_max_target_columns: int = 1,
                 dim_axes_profile=None, dim_axes_scene=None, atk_coverage_sampler=None):
        """
        :param combination_strategy: 候选生成策略：constructive（默认，从合法簇元组出发填充）
            或 backtrack（旧行为，逐属性回溯）；无大析取时自动退回 backtrack。
        :param constructive_retry_limit: 构造式生成整行重试上限
        :param cluster_sample_k: 构造式生成每行抽样簇元组个数
        :param pict_enabled: 是否尝试真实 PICT（False 时直接走 in_process）
        :param row_completion_enabled: 是否对「带稀有取值的组合行」做就地成套化（默认关闭）
        :param row_completion_dry_run: True 时只统计不改行（默认 True，可先观测再落地）
        :param row_completion_row_budget_ms: 单行搜索时间预算（毫秒）
        :param row_completion_total_budget_s: 整体时间预算（秒）
        :param row_completion_max_nodes: 单行搜索节点上限
        :param row_completion_target_columns: 显式指定要锁定的目标列；None 时按分支覆盖度自动推导
        :param row_completion_max_target_columns: 自动推导时取前几列
        """
        self.operator_rule_data = operator_rule_data
        self.case_num = case_num
        self.combination_strategy = combination_strategy
        self.constructive_retry_limit = constructive_retry_limit
        self.cluster_sample_k = cluster_sample_k
        self.pict_enabled = pict_enabled
        self.row_completion_enabled = row_completion_enabled
        self.row_completion_dry_run = row_completion_dry_run
        self.row_completion_row_budget_ms = row_completion_row_budget_ms
        self.row_completion_total_budget_s = row_completion_total_budget_s
        self.row_completion_max_nodes = row_completion_max_nodes
        self.row_completion_target_columns = row_completion_target_columns
        self.row_completion_max_target_columns = row_completion_max_target_columns
        self.generated_combinations: List[OperatorParameterCombination] | None = None
        self.combination_data_save_path = combination_data_save_path
        self.dim_axes_profile = dim_axes_profile
        self.dim_axes_scene = dim_axes_scene
        self.atk_coverage_sampler = atk_coverage_sampler
        # ATK 覆盖规则 12 的固定取值，由 CombinationInputGenerate 写入，
        # 后续透传给 CaseGenerate 注入 InputCaseConfig。
        self.atk_coverage_fixed_values: dict = {}

    @staticmethod
    def load_config(combination_input_data: Dict) -> GeneratorConfig:
        parameters = {}
        parameter_attributes = [e.value for e in ParameterAttribute]
        for param_name, attrs in combination_input_data["parameters"].items():
            kwargs = {"name": param_name}
            for key, values in attrs.items():
                if key in parameter_attributes:
                    kwargs[key] = tuple(values)
            parameters[param_name] = ParameterModel(**kwargs)

        constraints = tuple(combination_input_data.get("constraints", []))
        return GeneratorConfig(parameters=parameters, constraints=constraints)

    def get_param_combination_input(self) -> tuple[Dict[str, Any], List[OperatorParameterCombination]] | tuple[
        None, None]:
        if self.operator_rule_data is None:
            logger.error(f"Get param combination failed, input operator constraint data is None")
            return None, None

        logger.info(
            f"Start pairwise parameter combination generation, "
            f"operator name: '{self.operator_rule_data.operator_name}'"
        )
        if self.combination_data_save_path is None:
            # 如果没有提供组合数据保存路径，则保存在当前脚本所在的目录下
            self.combination_data_save_path = os.path.dirname(os.path.abspath(__file__))
        if not os.path.exists(self.combination_data_save_path):
            os.makedirs(self.combination_data_save_path)
        reset()
        t0 = time.perf_counter()
        try:
            with track_block("Parameter info generator"):
                combination_input_generator = CombinationInputGenerate(
                    operator_rule_data=self.operator_rule_data,
                    dim_axes_profile=self.dim_axes_profile,
                    dim_axes_scene=self.dim_axes_scene,
                    atk_coverage_sampler=self.atk_coverage_sampler)
                combination_input_data = combination_input_generator.generate_combination_input_data()
                # 回收 ATK 覆盖规则固定取值，供 CaseGenerate 注入
                self.atk_coverage_fixed_values = combination_input_generator.atk_coverage_fixed_values
                param_domain_data_save_path = os.path.join(self.combination_data_save_path,
                                                           f"{self.operator_rule_data.operator_name}_domain_data.json")
                with open(param_domain_data_save_path, "w", encoding="utf-8") as f:
                    json.dump(combination_input_data, f, indent=2, ensure_ascii=False, default=str)

            logger.debug(
                f"End generate combination input data, operator name : '{self.operator_rule_data.operator_name}'")
            with track_block("Constraint build"):
                generator_config = PairwiseParamCombinationGenerator.load_config(
                    combination_input_data=combination_input_data)
                # 候选生成策略由调用入口以参数传入（默认 constructive）。
                # 仅在「存在支数 >= 20 的大析取」时生效，否则自动退回旧回溯路径。
                generator_options = GeneratorOptions(
                    cluster_cache_dir=self.combination_data_save_path,
                    strategy=self.combination_strategy,
                    constructive_retry_limit=self.constructive_retry_limit,
                    cluster_sample_k=self.cluster_sample_k,
                )
                logger.info("combination strategy = %s, pict_enabled = %s",
                            generator_options.strategy, self.pict_enabled)
                constraint_utils = build_constraint(
                    generator_config.constraints,
                    list(generator_config.parameters.keys()))
            logger.debug(f"Constraint build success, operator : '{self.operator_rule_data.operator_name}'")
            with track_block("Universe generator"):
                universe, tracker, builder = build_universe_and_tracker(generator_config, constraint_utils)

            with track_block("Generate testcase suites"):
                candidate_gen = CandidateGenerator(
                    config=generator_config,
                    constraint=constraint_utils,
                    random_seed=generator_options.random_seed,
                    universe=universe,
                    coverage_tracker=tracker,
                )
                # M1：PICT 超时预算。显式属性（外部注入）> 环境变量 PICT_TIMEOUT > 默认 60s。
                # 依据（2026-11-17 实测）：gmmV5 级模型呈双峰分布——可解时 1s 内出结果，
                # 不可解时 600s 也跑不完；旧默认 600s 每轮空等，9 轮松弛耗时 90 分钟。
                # 降为 60s + 首轮超时批量移除（execute_pict 内），整体 ~1 分钟收敛。
                pict_timeout = getattr(self, "pict_timeout", None)
                if pict_timeout is None:
                    pict_timeout = int(os.environ.get("PICT_TIMEOUT", "60"))
                gen = PICTGenerator(
                    universe=universe,
                    coverage_tracker=tracker,
                    constraint=constraint_utils,
                    config=generator_options,
                    candidate_generator=candidate_gen,
                    pair_builder=builder,
                    operator_name=self.operator_rule_data.operator_name,
                    domain_data=combination_input_data,
                    model_output_dir=self.combination_data_save_path,
                    pict_timeout=pict_timeout,
                    use_real_pict=self.pict_enabled,
                )
                combination_data_result = gen.generate()

            combination_data_result = self.apply_row_completion(combination_data_result, combination_input_data)

            if self.combination_data_save_path is not None:
                combination_data_save_path = os.path.join(self.combination_data_save_path,
                                                          f"{self.operator_rule_data.operator_name}_combination_data.json")
                PairwiseParamCombinationGenerator.save_result(combination_data_result, combination_data_save_path)
                timing_path = os.path.join(self.combination_data_save_path,
                                           f"{self.operator_rule_data.operator_name}_timing.txt")
                record_time("TOTAL", time.perf_counter() - t0)
                with open(timing_path, "w") as f:
                    print_summary(file=f)
            combination_result = self.transformer_to_combination_property(combination_data_result)
        except Exception as e:
            logger.error(
                f"Generator parameter combination failed, combination result is None or empty, "
                f"operator name : '{self.operator_rule_data.operator_name}', err msg : '{str(e)}'")
            return None, None
        return combination_input_data, combination_result

    @staticmethod
    def extract_cases(result: GenerationResult) -> list[dict]:
        cases = []
        for case in result.suite:
            cases.append(case.values)
        return cases

    @staticmethod
    def save_result(result: GenerationResult, output_path: str) -> None:
        cases = PairwiseParamCombinationGenerator.extract_cases(result)
        output = {
            "total_cases": result.suite.size(),
            "coverage_rate": result.coverage_rate,
            "iterations": result.iterations,
            "elapsed_time": result.elapsed_time,
            # M5：引擎标识落盘，回退（in_process_fallback）一眼可见
            "engine": getattr(result, "engine", "in_process_fallback"),
            "pict_failure_category": getattr(result, "pict_failure_category", ""),
            # 组合期未保证的约束（交 Z3）+ 引擎选择依据，避免「静默豁免」与「黑箱回退」
            "combination_unenforced": [
                {"expr": expr, "reason": reason, "enforced_by": "z3"}
                for expr, reason in (getattr(result, "combination_unenforced", ()) or ())
            ],
            "engine_decision": dict(getattr(result, "engine_decision", {}) or {}),
        "row_completion": dict(getattr(result, "row_completion", {}) or {}),
            "cases": cases,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False, default=str)
        logger.debug(
            f"Saved '{len(cases)}' case(s) to '{output_path}', pair case num : '{result.suite.size()}', coverage rate : '{result.coverage_rate}'")

    def apply_row_completion(self, combination_data: GenerationResult,
                             combination_input_data: Dict[str, Any]) -> GenerationResult:
        """对带稀有取值的组合行做就地成套化（默认关闭；dry-run 只统计）。

        背景与方法见 docs/Z3布尔合取守卫提升缺陷-修复方案.md §10.11 / §10.14。
        :param combination_data: 组合结果
        :param combination_input_data: 组合输入（含 constraints 与 parameters 域）
        :return: 可能被就地修改的组合结果（同时把统计写进 engine_decision 之外的字段）
        """
        if not self.row_completion_enabled:
            return combination_data
        try:
            rows = [test_case.values for test_case in combination_data.suite]
            expressions = [item for item in (combination_input_data.get("constraints") or [])
                           if isinstance(item, str)]
            param_names = list((combination_input_data.get("parameters") or {}).keys())
            domains = combination_input_data.get("parameters") or {}
            report = complete_combination_rows(
                rows, expressions, param_names, domains,
                row_budget_ms=self.row_completion_row_budget_ms,
                total_budget_s=self.row_completion_total_budget_s,
                max_nodes=self.row_completion_max_nodes,
                dry_run=self.row_completion_dry_run,
                target_columns=self.row_completion_target_columns,
                max_target_columns=self.row_completion_max_target_columns)
            if not self.row_completion_dry_run:
                # complete_rows 返回的是新行字典，需写回对应的 TestCase 对象
                for index, test_case in enumerate(combination_data.suite):
                    test_case.values = rows[index]
            combination_data.row_completion = report.stats()
            stats = combination_data.row_completion
            logger.info(
                "[row-completion] operator '%s': rows %s, targets %s, targeted %s, "
                "completed %s (changed cols avg %s / max %s), not_fixed %s, budget %s, "
                "dry_run=%s, %s ms",
                self.operator_rule_data.operator_name, report.rows_total, report.target_columns,
                report.rows_targeted, report.completed, stats.get("changed_columns_avg"),
                stats.get("changed_columns_max"), report.not_fixed, report.budget,
                report.dry_run, report.elapsed_ms)
            diagnosis = completion_diagnosis(report, self.operator_rule_data.operator_name)
            if diagnosis:
                logger.warning(diagnosis)
        except Exception as error:
            # 成套化是增益能力：任何异常都不得阻塞组合生成（fail-open）
            logger.error(
                "[row-completion] failed, operator '%s', err : '%s'",
                self.operator_rule_data.operator_name, str(error))
        return combination_data

    def transformer_to_combination_property(self, combination_data: GenerationResult):
        """
        将组合结果转换为combination_property
        """
        logger.debug(
            f"Start transforming combination property, operator name : '{self.operator_rule_data.operator_name}'")
        param_combination_list = []
        test_suit = combination_data.suite
        all_param_info = copy.deepcopy(self.operator_rule_data.inputs)
        all_param_info.update(self.operator_rule_data.outputs)

        for test_case in test_suit:
            operator_parameter_combination = OperatorParameterCombination(
                operator_name=self.operator_rule_data.operator_name)
            for param_name in test_case.parameters():
                case_attribute = test_case.values.get(param_name, {})
                input_attribute = all_param_info.get(param_name)
                param_type_ori, _ = DataHandleUtil.get_relevant_attribute_value(param_name,
                                                                                input_attribute.type, "type")
                param_type = DataMatchMap.ACL_TYPE_TRANSFER_ATK_MAP.get(param_type_ori,
                                                                        ParamModelConfig.DEFAULT_ATK_TYPE)
                is_operator_param, _ = DataHandleUtil.get_relevant_attribute_value(param_name,
                                                                                   input_attribute.is_operator_param,
                                                                                   "is_operator_param")
                shape_axes = None
                shape_axes_attr = getattr(input_attribute, "shape_axes", None)
                if shape_axes_attr is not None:
                    shape_axes_value, _ = DataHandleUtil.get_relevant_attribute_value(
                        param_name, shape_axes_attr, "shape_axes")
                    if isinstance(shape_axes_value, list) and shape_axes_value:
                        shape_axes = shape_axes_value
                # array_length_expr 是静态 array_length 表达不出来时的补充通道：
                # array_length 已有值时优先静态长度，不再采用条件候选。
                length_expr = None
                array_length_value, _ = DataHandleUtil.get_relevant_attribute_value(
                    param_name, input_attribute.array_length, "array_length")
                length_expr_attr = getattr(input_attribute, "array_length_expr", None)
                if not array_length_value and length_expr_attr is not None:
                    length_expr_value, _ = DataHandleUtil.get_relevant_attribute_value(
                        param_name, length_expr_attr, "array_length_expr")
                    if isinstance(length_expr_value, list) and length_expr_value:
                        length_expr = length_expr_value
                # 语义修复：range_value 为真 None（token 反解产物）表示该行该参数取
                # “空”枚举值（如 alltoAllAxesOptional 支持配置空），按缺席处理。
                # 守卫条件说明：只要 range_value 为真 None 且 PICT 该行判定参数缺席
                # （is_present 为 False），即折叠为缺席——None 在下游唯一合法语义
                # 就是参数缺席；is_present=True 时保留原值交由下游约束过滤兜底。
                # 注意区分真 None 与字符串 "None"：group 等参数的 range_value 是
                # 字符串 "None"（DataProfile 名），必须保持原样不得误伤。
                range_value_profile = case_attribute.get(ParameterAttribute.RANGE_VALUE)
                is_present_value = case_attribute.get(ParameterAttribute.IS_PRESENT)
                if range_value_profile is None:
                    is_present_value = False
                parameter_property_data = ParameterPropertyData(param_name=param_name, param_type=param_type,
                                                                dtype=case_attribute.get(ParameterAttribute.DTYPE),
                                                                format=case_attribute.get(ParameterAttribute.FORMAT),
                                                                range_value_profile=case_attribute.get(
                                                                    ParameterAttribute.RANGE_VALUE),
                                                                length=case_attribute.get(ParameterAttribute.LENGTH),
                                                                length_expr=length_expr,
                                                                is_present=is_present_value,
                                                                is_operator_param=is_operator_param,
                                                                shape_axes=shape_axes)
                if param_type in ParamModelConfig.TENSOR_ATK_TYPE:
                    shape_property = ParameterShapeProperty(dim_count=case_attribute.get(ParameterAttribute.DIMENSION),
                                                            dim_value_profile=case_attribute.get(
                                                                ParameterAttribute.SHAPE_PROPERTY))
                    parameter_property_data.shape_property = shape_property
                operator_parameter_combination.parameter_property.append(parameter_property_data)
            param_combination_list.append(operator_parameter_combination)
        if test_suit.size() < self.case_num:
            param_combination_list = list(islice(cycle(param_combination_list), self.case_num))
        else:
            param_combination_list = param_combination_list[:self.case_num]
        logger.info(
            f"End generate parameter combinations, operator name : '{self.operator_rule_data.operator_name}', pair case num : '{test_suit.size()}', input case num : '{self.case_num}'")
        return param_combination_list