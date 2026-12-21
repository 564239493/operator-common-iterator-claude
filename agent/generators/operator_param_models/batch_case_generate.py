# -*- coding: UTF-8 -*-
"""
功能：读取参数组合tsv文件，批量生成算子用例
"""
from __future__ import annotations
import json
import os.path
import time
from typing import Dict, List, Any
from pathlib import Path

from agent.generators.atk_common_utils.case_config import CaseConfig
from agent.generators.common_utils import dtype_trace
from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import GlobalConfig, ParamModelConfig
from agent.generators.data_definition.param_models_def import OperatorParameterCombination, RunPlatform, \
    ParameterPropertyData
from agent.generators.operator_param_combine.combination_generator_main import PairwiseParamCombinationGenerator
# [PAIRWISE] 替换旧随机生成器为 Pairwise 策略生成器
# from operator_param_combine.param_combination_generate import ParamCombinationGenerator
from agent.generators.operator_param_models.case_generate import CaseGenerate, eval_storage_layout, eval_value_expr
from agent.generators.operator_param_models.dim_axes import DimAxesError
from agent.generators.param_constraint_solve.param_constraint_utils import ParamConstraintUtils
from agent.generators.common_model_definition import OperatorRule, InterParamConstraint

logger = LazyLogger()


class OperatorCaseGenerator:

    def get_params_roles(self, operator_name):
        """
        获取每个算子的参数角色，为json文件， 默认存放于代码同级目录下的configs文件夹下
        :param operator_name: 算子名称
        :return: params_role: Dict
        """
        param_roles_file_path = os.path.join(GlobalConfig.PARAM_ROLE_RESULT_SAVE_PATH, operator_name + ".json")
        if not os.path.exists(param_roles_file_path):
            logger.error(f"Operator: {operator_name}, params semantic role file not find")
            return {}
        with open(param_roles_file_path, "r", encoding="utf-8") as f:
            params_role = json.load(f)
            return params_role

    @staticmethod
    def get_output_param(operator_constraint_data: OperatorRule):
        """
        获取算子的output参数，多个参数用,相连接，如"output,xOut,yOut"
        :param operator_constraint_data: 参数约束数据
        :return: 所有的输出参数，如"output,xOut,yOut"
        """
        output_params = list(operator_constraint_data.outputs.keys())
        return ",".join(output_params)

    @staticmethod
    def _inverse_perm(perm: List[int]) -> List[int]:
        """perm 的逆置换：inv[perm[i]] = i"""
        inv = [0] * len(perm)
        for i, axis in enumerate(perm):
            inv[axis] = i
        return inv

    @staticmethod
    def _as_bool(value) -> bool | None:
        """把 Z3 解出的标量/枚举值规整为 bool；无法识别返回 None"""
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "false"):
                return lowered == "true"
            return None
        if isinstance(value, (bool, int)):
            return bool(value)
        return None

    def _resolve_transposed_flag(self, case: CaseConfig, operator_rule_instance: OperatorRule,
                                 tensor_name: str) -> bool | None:
        """读取该用例解出的 <tensor>_transposed bool；无解出值时按约束卡固定态回退。

        返回 None 表示形态无法确定（调用方按逻辑视图跳过并已告警）。
        """
        bool_item = case.get_input_data_config(name=f"{tensor_name}_transposed")
        if bool_item is not None:
            range_value = bool_item.range_values
            if isinstance(range_value, list):
                range_value = range_value[0] if range_value else None
            resolved = self._as_bool(range_value)
            if resolved is None:
                logger.error(
                    f"Tensor '{tensor_name}': transposed flag '{range_value}' is not a bool, "
                    f"keep logical shape")
            return resolved
        # 无隐式 bool 输入时按约束卡 allowed_range_value 固定态回退（仅 [true]/[false] 单值）
        bool_attr = operator_rule_instance.inputs.get(f"{tensor_name}_transposed")
        if bool_attr is None:
            logger.error(
                f"Tensor '{tensor_name}' declares transpose_id but no '{tensor_name}_transposed' "
                f"input/card exists, keep logical shape")
            return None
        allowed_value, _ = DataHandleUtil.get_relevant_attribute_value(
            f"{tensor_name}_transposed", bool_attr.allowed_range_value, "allowed_range_value")
        if isinstance(allowed_value, list) and len(allowed_value) == 1:
            fixed = self._as_bool(allowed_value[0])
            if fixed is None:
                logger.error(
                    f"Tensor '{tensor_name}': '{tensor_name}_transposed' fixed form "
                    f"'{allowed_value[0]}' is not a bool, keep logical shape")
            return fixed
        logger.error(
            f"Tensor '{tensor_name}': '{tensor_name}_transposed' has no fixed form "
            f"(allowed_range_value={allowed_value}), keep logical shape")
        return None

    @classmethod
    def _match_perm_by_rank(cls, tensor_name: str, perm_candidates: List, shape: List) -> List[int] | None:
        """按解出 shape 的 rank 在 transpose_id 候选集中匹配唯一合法 perm"""
        if shape and isinstance(shape[0], list):
            rank = len(shape[0])
        else:
            rank = len(shape)
        matched = [p for p in perm_candidates
                   if isinstance(p, list) and len(p) == rank and sorted(p) == list(range(rank))]
        if len(matched) != 1:
            logger.error(
                f"Tensor '{tensor_name}': rank {rank} matches {len(matched)} valid perm candidates "
                f"in transpose_id={perm_candidates}, keep logical shape")
            return None
        return matched[0]

    @classmethod
    def _transpose_shape_to_physical(cls, tensor_name: str, shape: List, perm: List[int]) -> List:
        """L = permute(S, perm) 的逆变换 S[j] = L[inv[j]]；嵌套 shape 逐子 shape 同 perm 处理"""
        if shape and isinstance(shape[0], list):
            return [cls._transpose_shape_to_physical(tensor_name, sub, perm) for sub in shape]
        if len(shape) != len(perm):
            logger.error(
                f"Tensor '{tensor_name}': shape rank {len(shape)} != perm length {len(perm)}, "
                f"keep logical shape")
            return shape
        inv = cls._inverse_perm(perm)
        return [shape[inv[j]] for j in range(len(shape))]

    def _restore_item_transpose(self, item, case: CaseConfig, operator_rule_instance: OperatorRule) -> None:
        """对单个 input 条目执行逻辑视图 L → 物理 shape S 的最终还原（幂等）。

        仅当约束卡声明了 transpose_id 且该用例解出转置态时才还原：
        shape 改为物理 S，is_transpose=True，transpose_id 原样保留正向 perm；
        其余条目保持 L 且两字段维持默认值（False/None）。
        """
        if getattr(item, "is_transpose", False):
            return
        if item.name is None or item.type not in ParamModelConfig.TENSOR_ATK_TYPE or not item.shape:
            return
        attr = operator_rule_instance.inputs.get(item.name)
        if attr is None:
            return
        perm_candidates, _ = DataHandleUtil.get_relevant_attribute_value(
            item.name, attr.transpose_id, "transpose_id")
        if not perm_candidates or not isinstance(perm_candidates, list):
            return
        transposed = self._resolve_transposed_flag(case, operator_rule_instance, item.name)
        if not transposed:
            return
        perm = self._match_perm_by_rank(item.name, perm_candidates, item.shape)
        if perm is None:
            return
        item.shape = self._transpose_shape_to_physical(item.name, item.shape, perm)
        item.is_transpose = True
        item.transpose_id = list(perm)

    def restore_transpose_physical_shape(self, case: CaseConfig,
                                         operator_rule_instance: OperatorRule) -> None:
        """最终序列化前的转置还原（Z3 全程按逻辑视图 L 求解，此处一次性还原物理 shape）。

        按每个用例解出的 <tensor>_transposed bool：转置用例的 tensor shape 还原为
        转置前物理 shape S（L = permute(S, transpose_id)），is_transpose=True 且
        transpose_id 保持正向 perm 原样落盘（执行侧 permute(*transpose_id) 还原逻辑视图）；
        非转置用例 shape 即 L，字段维持默认值 False/None。
        """
        for item in case.inputs:
            if isinstance(item, (list, tuple)):
                for sub_item in item:
                    self._restore_item_transpose(sub_item, case, operator_rule_instance)
            else:
                self._restore_item_transpose(item, case, operator_rule_instance)

    def _resolve_storage_transposed(self, case: CaseConfig, operator_rule_instance: OperatorRule,
                                    tensor_name: str) -> bool | None:
        """storage_layout 分支选择用的转置态：仅当存在 <name>_transposed 机制时解析。

        无该机制（如转置由算子显式 bool 参数表达、场景已收窄到单分支）时返回
        None：平面轴表达式不求值 t，分支 dict 形态将显式失败并保持 storage==view。
        """
        has_flag = (case.get_input_data_config(name=f"{tensor_name}_transposed") is not None
                    or f"{tensor_name}_transposed" in operator_rule_instance.inputs)
        if not has_flag:
            return None
        return self._resolve_transposed_flag(case, operator_rule_instance, tensor_name)

    def _apply_item_storage_shape(self, item, case: CaseConfig,
                                  operator_rule_instance: OperatorRule) -> None:
        """对单个 input 条目按参数卡 storage_layout 求值并写入 storage_shape（幂等）。"""
        if item is None or getattr(item, "name", None) is None:
            return
        if getattr(item, "storage_shape", None):
            return
        if item.type not in ParamModelConfig.TENSOR_ATK_TYPE or not item.shape:
            return
        attr = operator_rule_instance.inputs.get(item.name)
        if attr is None:
            return
        layout, _ = DataHandleUtil.get_relevant_attribute_value(
            item.name, attr.storage_layout, "storage_layout")
        if not layout or not isinstance(layout, list):
            return
        transposed = self._resolve_storage_transposed(case, operator_rule_instance, item.name)
        storage = eval_storage_layout(layout, item.shape, item.name, transposed=transposed)
        if storage is None:
            logger.error(
                f"Tensor '{item.name}': storage_layout {layout} eval failed on logical "
                f"shape {item.shape} (transposed={transposed}), keep storage==view")
            return
        item.storage_shape = storage

    def apply_storage_shapes(self, case: CaseConfig,
                             operator_rule_instance: OperatorRule) -> None:
        """Z3 解出最终逻辑 shape 后，按参数卡 storage_layout 求值物理 storageShape。

        必须在 restore_transpose_physical_shape 之前调用：轴表达式 s0..sN 引用
        逻辑视图 L 的轴。求值失败不写字段，storage==view 旧行为不变；无
        storage_layout 声明的张量零影响。
        """
        for item in case.inputs:
            if isinstance(item, (list, tuple)):
                for sub_item in item:
                    self._apply_item_storage_shape(sub_item, case, operator_rule_instance)
            else:
                self._apply_item_storage_shape(item, case, operator_rule_instance)

    def apply_derived_scalar_values(self, case: CaseConfig,
                                    operator_rule_instance: OperatorRule) -> None:
        """按参数卡通用字段 value_expr 计算标量取值（幂等，无声明则零影响）。

        与 apply_storage_shapes 同为「Z3 解出 shape/标量后」的通用后处理：环境里
        提供各张量的命名轴（axis_values）与 shape、以及已解标量值，按 value_expr
        白名单求值写入该标量 range_values（如 scaleValue = 1/sqrt(query.D)）。
        求值失败仅记日志、保留原值，不影响其它参数。
        """
        env = {}
        entries = []
        for item in case.inputs:
            subs = item if isinstance(item, (list, tuple)) else [item]
            for sub in subs:
                if sub is None or getattr(sub, "name", None) is None:
                    continue
                if sub.type in ParamModelConfig.TENSOR_ATK_TYPE:
                    env[sub.name] = {
                        "axis": dict(getattr(sub, "axis_values", None) or {}),
                        "shape": list(sub.shape) if sub.shape else [],
                    }
                else:
                    rv = sub.range_values
                    if isinstance(rv, list):
                        rv = rv[0] if rv else None
                    env[sub.name] = rv
                entries.append(sub)
        for sub in entries:
            if sub.type in ParamModelConfig.TENSOR_ATK_TYPE:
                continue
            attr = operator_rule_instance.inputs.get(sub.name)
            if attr is None:
                continue
            raw = getattr(attr, "value_expr", None)
            expr = raw.value if hasattr(raw, "value") else raw
            if not isinstance(expr, str) or not expr.strip() or expr.strip().upper() == "N/A":
                continue
            try:
                value = eval_value_expr(expr, env)
            except Exception as exc:
                logger.error(f"Param '{sub.name}': value_expr {expr!r} eval failed: {exc}")
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                sub.range_values = value

    def handle_single_operator(self, operator_constraint_data: OperatorRule,
                               param_combination_list: List[OperatorParameterCombination],
                               param_domain_data: Dict[str, Any],
                               target_platform=RunPlatform.ATLAS_A3_TRAIN_AND_INFER_SERIES.value,
                               case_num: int = 1, jsonl_save_path: str = None, json_file_name=None,
                               dim_axes_profile=None, dim_axes_scene=None, dim_axes_seed: int = 42,
                               atk_coverage_fixed_values: dict = None,
                               atk_coverage_sampler=None):
        """
        读取参数组合文件，xxx.tsv，解析数据，并生成对用的用例
        :param operator_constraint_data: 算子约束结构化数据
        :param param_combination_list: 算子参数组合用例数据
        :param param_domain_data: 参数属性的值域
        :param target_platform: 执行机环境
        :param case_num: 生成用例的个数，默认为1
        :param jsonl_save_path: JSONL 增量 checkpoint 保存目录，为 None 时不写 checkpoint
        :param json_file_name: jsonl文件的名称，默认为constraints中的算子名称
        :return: List[CaseConfig]
        """
        if operator_constraint_data is None:
            logger.error("Operator constraint data is None")
        operator_name = operator_constraint_data.operator_name
        logger.info(
            f"Start generate cases, operator name : {operator_name}, "
            f"case num : {case_num}, target platform : {target_platform}")
        if param_combination_list is None or len(param_combination_list) == 0:
            logger.error(f"Target platform: {target_platform}, no param combinations match")
            return []
        if dim_axes_scene is not None and dim_axes_scene.effective_layout_params:
            filtered = [
                combo for combo in param_combination_list
                if self._combination_layout_allowed(combo, dim_axes_scene)
            ]
            if len(filtered) != len(param_combination_list):
                logger.warning(
                    "Filtered %s/%s param combinations whose dim_axes layout key is not configured "
                    "for scene %s (effective_layout_params=%s)",
                    len(param_combination_list) - len(filtered), len(param_combination_list),
                    dim_axes_scene.name, list(dim_axes_scene.effective_layout_params),
                )
            param_combination_list = filtered
            if not param_combination_list:
                logger.error(
                    "No param combinations match any dim_axes layout of scene %s: %s",
                    dim_axes_scene.name, list(dim_axes_scene.layouts.keys()),
                )
                return []
        params_role = self.get_params_roles(operator_name)
        # ATK 覆盖规则 3：从约束表达式提取静态轴约束（整除/边界/定值/枚举），
        # 供 ParamShapeModel 在采样时过滤优选候选；跨参数约束仍交 Z3 兜底
        axis_constraints = {}
        if atk_coverage_sampler is not None:
            try:
                axis_constraints = atk_coverage_sampler.extract_static_axis_constraints(
                    operator_constraint_data.constraints_in_parameters)
            except Exception as axis_err:
                logger.warning(
                    "ATK coverage axis constraint extraction failed, skip pre-filter: %s", axis_err)
                axis_constraints = {}
        case_generate_instance = CaseGenerate(operator_name=operator_name,
                                              params_role=params_role,
                                              dim_axes_profile=dim_axes_profile,
                                              dim_axes_scene=dim_axes_scene,
                                              dim_axes_seed=dim_axes_seed,
                                              atk_coverage_fixed_values=atk_coverage_fixed_values,
                                              atk_coverage_sampler=atk_coverage_sampler,
                                              axis_constraints=axis_constraints)
        jsonl_fp = None
        jsonl_file = None
        if jsonl_save_path is not None:
            os.makedirs(jsonl_save_path, exist_ok=True)
            if json_file_name is not None:
                jsonl_file = os.path.join(jsonl_save_path, f"{json_file_name}.jsonl")
            else:
                jsonl_file = os.path.join(jsonl_save_path, f"{operator_name}.jsonl")
            jsonl_fp = open(jsonl_file, "w", encoding="utf-8")
        final_case_list = []
        combination_total = len(param_combination_list)
        case_index = 0
        combination_index = 0
        solve_time = 0
        while case_index < case_num:
            logger.info(
                f"###### Start generate case data, case id : '{case_index}/{case_num}', "
                f"combination index : '{combination_index}/{combination_total}' ######")
            t_start = time.time()
            param_combination = param_combination_list[combination_index % len(param_combination_list)]
            param_combination_dict = {each.param_name: each for each in param_combination.parameter_property}
            dtype_trace.trace("combination", logger, combination=param_combination_dict,
                              key="case:{}".format(case_index),
                              extra="case_index={}".format(case_index))
            try:
                case_config = case_generate_instance.generate_case(param_combination_dict, case_index=case_index)
            except DimAxesError as exc:
                logger.error(
                    "Skip param combination %s for operator %s: %s",
                    combination_index, operator_name, exc)
                combination_index += 1
                solve_time += 1
                if solve_time >= GlobalConfig.Z3_SOLVE_TIME_LIMIT:
                    logger.error(
                        f"Operator : {operator_name} has run Z3 solve {solve_time} times, "
                        f"and all result is failed or unsat")
                    break
                continue
            dtype_trace.trace("case_built", logger, case=case_config,
                              key="case:{}".format(case_index),
                              extra="case_index={}".format(case_index))
            if dim_axes_scene is not None and case_config is not None:
                # dim_axes 的 shape 已确定：把组合阶段的 rank 意图同步为实际秩，
                # 避免软 rank 约束与轴计划硬断言互斥。
                case_inputs = []
                for entry in case_config.inputs:
                    if isinstance(entry, (list, tuple)):
                        case_inputs.extend(entry)
                    else:
                        case_inputs.append(entry)
                for entry in case_inputs:
                    if getattr(entry, "layout", None) and getattr(entry, "shape", None):
                        param_property = param_combination_dict.get(entry.name)
                        shape_property = getattr(param_property, "shape_property", None)
                        if shape_property is not None:
                            shape_property.dim_count = len(entry.shape)
            # 记录“建 shape 时”的 shape 驱动属性（quant_mode / layout_* 等），
            # 求解后若被改写即为属性漂移（会把 HIF8 的 descale 形状配成 MxFP8 等），
            # 必须拒绝该 case，而不是落盘自相矛盾的用例。
            plan_driver_values = self._snapshot_shape_driver_values(case_config, dim_axes_scene)
            correct_status, correct_case = self.correct_case(case=case_config,
                                                             operator_rule_instance=operator_constraint_data,
                                                             param_combinations=param_combination_dict,
                                                             param_domain_data=param_domain_data,
                                                             dim_axes_scene=dim_axes_scene)
            t_end = time.time()
            solve_time += 1
            logger.debug(
                f"Operator solve constraint running, solve time : {solve_time}, solve status : {correct_status}")
            if correct_status:
                # dim_axes plan 一致性硬校验：shape 驱动属性不能漂移；tensor.layout
                # 拆分出的布局属性必须与求解后的标量 layout 属性一致。否则丢弃该 case。
                drift_errors = self._shape_driver_drift_errors(correct_case, plan_driver_values)
                layout_errors = self._layout_consistency_errors(correct_case, dim_axes_scene)
                if drift_errors:
                    logger.error(
                        "Reject case %s: dim_axes shape 驱动属性漂移: %s",
                        case_index, "; ".join(drift_errors),
                    )
                elif layout_errors:
                    logger.error(
                        "Reject case %s: dim_axes layout 属性与 tensor.layout 不一致: %s",
                        case_index, "; ".join(layout_errors),
                    )
                else:
                    # Z3 全程按逻辑视图 L 求解；storage_layout 先按 L 求值 storage_shape，
                    # 再一次性还原物理 shape 并填转置字段
                    self.apply_storage_shapes(correct_case, operator_constraint_data)
                    self.apply_derived_scalar_values(correct_case, operator_constraint_data)
                    self.restore_transpose_physical_shape(correct_case, operator_constraint_data)
                    correct_case.outputs = OperatorCaseGenerator.get_output_param(operator_constraint_data)
                    correct_case.id = case_index
                    dtype_trace.trace("final", logger, case=correct_case,
                                      key="case:{}".format(case_index),
                                      extra="case_index={}".format(case_index))
                    final_case_list.append(correct_case)
                    if jsonl_fp is not None:
                        jsonl_fp.write(correct_case.model_dump_json() + "\n")
                        jsonl_fp.flush()
                    case_index += 1
                    solve_time = 0
                    logger.debug(
                        f"###### Operator constraint solve running, correct case index : '{case_index}/{case_num}' "
                        f"| use time : {t_end - t_start}s ######")
            combination_index += 1
            if solve_time >= GlobalConfig.Z3_SOLVE_TIME_LIMIT:
                logger.error(
                    f"Operator : {operator_name} has run Z3 solve {solve_time} times, "
                    f"and all result is failed or unsat")
                break
        if jsonl_fp is not None:
            jsonl_fp.close()

        # ATK 覆盖规则 9 修复通道：可选参数出现数 < ceil(N/2) 时（PICT 等权 50/50
        # 贴线 + Z3 丢弃偏斜会压到线下，实测 N=10 曾 3/10），取缺席用例以"该参数
        # 出现"的等价组合重生成并替换（重走 Z3 校验；失败保留原用例交 Validator）。
        # 仅 --atk-coverage 启用时生效；修复后重写 jsonl 保持产物一致。
        # 规则 9 修复通道（--atk-coverage 且有 jsonl 落盘时启用）
        if atk_coverage_sampler is not None and jsonl_save_path is not None and final_case_list:
            repaired = self._repair_optional_presence(
                final_case_list=final_case_list,
                case_num=case_num,
                case_generate_instance=case_generate_instance,
                operator_constraint_data=operator_constraint_data,
                param_combination_list=param_combination_list,
                param_domain_data=param_domain_data,
                dim_axes_scene=dim_axes_scene,
                operator_name=operator_name,
            )
            if repaired and jsonl_file:
                try:
                    with open(jsonl_file, "w", encoding="utf-8") as f:
                        for fixed_case in final_case_list:
                            f.write(fixed_case.model_dump_json() + "\n")
                except OSError as rewrite_err:
                    logger.error("Rewrite jsonl after presence repair failed: %s", rewrite_err)

        logger.info(
            f"End generate cases, operator name : {operator_name}, "
            f"case num : {case_num}, target platform : {target_platform}, actual case num : {len(final_case_list)}")
        return final_case_list

    def _repair_optional_presence(self, final_case_list, case_num, case_generate_instance,
                                  operator_constraint_data, param_combination_list,
                                  param_domain_data, dim_axes_scene, operator_name):
        """规则 9 修复通道（单调改进版）：把缺席用例用可选参数强制出现的组合重生成替换。

        收敛保证：
        - 单调改进门：每次替换前模拟全局缺口（Σ max(0, required-出现数)），
          候选替换必须使全局缺口**严格减小**才被接受——修 A 打回 B 的替换
          （缺口不降或反升）直接拒绝，杜绝原地打转；
        - 全局缺口是非负整数且严格递减 ⇒ 替换次数 ≤ 初始总缺口，数学上必然终止；
        - 结构性止损：候选组合尝试穷尽仍无法改进时停止，残余缺口写日志交
          Validator 豁免口径（repair_exhausted），不再无限重试。
        返回是否有修复发生。
        """
        optional_names = []
        for section in ("inputs", "outputs"):
            for param_name, attr in (getattr(operator_constraint_data, section) or {}).items():
                is_opt = getattr(attr, "is_optional", None)
                if getattr(is_opt, "value", is_opt) is True:
                    optional_names.append(param_name)
        if not optional_names:
            return False

        required_min = (case_num + 1) // 2
        repaired_any = False

        def _case_present_params(case):
            return {getattr(inp, "name", None) for inp in case.inputs}

        def _presence_count(param):
            return sum(1 for c in final_case_list
                       if param in _case_present_params(c))

        def _total_deficit():
            return sum(max(0, required_min - _presence_count(p))
                       for p in optional_names)

        def _combo_presence_names(combo):
            return {prop.param_name for prop in combo.parameter_property
                    if getattr(prop, "is_present", False) is True}

        current_deficit = _total_deficit()
        if current_deficit == 0:
            return False
        logger.info(
            "Presence repair start: total deficit=%s across %s optional params",
            current_deficit, len(optional_names))

        # 已达标参数保护集：候选组合按"包含保护参数数"降序优先（软偏好，
        # 不做硬过滤——全部同时出现的组合在多可选参数下可能不存在）
        protected_params = {p for p in optional_names
                            if _presence_count(p) >= required_min}

        rejected_no_improve = 0
        REJECT_BUDGET = 40   # 连续无改进的候选数上限（结构性止损信号）

        for param_name in optional_names:
            present = _presence_count(param_name)
            deficit = required_min - present
            if deficit <= 0:
                continue
            present_combos = []
            for combo in param_combination_list:
                names = _combo_presence_names(combo)
                if param_name not in names:
                    continue
                present_combos.append((len(protected_params & names), combo))
            if not present_combos:
                logger.warning(
                    "Presence repair: no usable present-row combination for optional param '%s'",
                    param_name)
                continue
            present_combos.sort(key=lambda pair: pair[0], reverse=True)
            absent_indices = [
                i for i, c in enumerate(final_case_list)
                if param_name not in _case_present_params(c)
            ]
            combo_cursor = 0
            for idx in reversed(absent_indices):
                if deficit <= 0 or rejected_no_improve >= REJECT_BUDGET:
                    break
                old_case = final_case_list[idx]
                old_present_set = _case_present_params(old_case)
                for attempt in range(len(present_combos)):
                    if rejected_no_improve >= REJECT_BUDGET:
                        break
                    _, combo = present_combos[(combo_cursor + attempt) % len(present_combos)]
                    combo_dict = {each.param_name: each for each in combo.parameter_property}
                    try:
                        new_case = case_generate_instance.generate_case(
                            combo_dict, case_index=getattr(old_case, "id", idx))
                    except Exception as regen_err:
                        logger.debug(
                            "Presence repair regen failed for '%s' case %s: %s",
                            param_name, idx, regen_err)
                        continue
                    if new_case is None:
                        continue
                    correct_status, correct_case = self.correct_case(
                        case=new_case,
                        operator_rule_instance=operator_constraint_data,
                        param_combinations=combo_dict,
                        param_domain_data=param_domain_data,
                        dim_axes_scene=dim_axes_scene,
                    )
                    if not correct_status or correct_case is None:
                        continue
                    # 该参数必须真出现
                    if param_name not in _case_present_params(correct_case):
                        continue
                    # ★ 单调改进门：模拟替换后的全局缺口必须严格减小
                    candidate_present_set = _case_present_params(correct_case)
                    delta = 0
                    for p in optional_names:
                        in_old = p in old_present_set
                        in_new = p in candidate_present_set
                        if in_new and not in_old:
                            cnt = _presence_count(p)
                            if cnt < required_min:
                                delta += 1     # 补了一个缺口的参数
                        elif in_old and not in_new:
                            cnt = _presence_count(p)
                            if cnt <= required_min:
                                delta -= 1     # 打掉了一个本来就不富余的参数
                    if delta <= 0:
                        # 不改进（或倒退）：拒绝该替换，换下一个候选
                        rejected_no_improve += 1
                        logger.debug(
                            "Presence repair rejected non-improving candidate "
                            "for '%s' case %s (delta=%s)", param_name, idx, delta)
                        continue
                    # 接受替换
                    correct_case.id = getattr(old_case, "id", idx)
                    final_case_list[idx] = correct_case
                    deficit -= 1
                    current_deficit = _total_deficit()
                    repaired_any = True
                    combo_cursor += attempt + 1
                    logger.info(
                        "Presence repair: replaced case %s (deficit %s→%s, param '%s')",
                        idx, current_deficit + 1, current_deficit, param_name)
                    break
                if rejected_no_improve >= REJECT_BUDGET:
                    break
            remaining = _presence_count(param_name)
            logger.info(
                "Presence repair for '%s': present %s -> %s (required ≥ %s)",
                param_name, present, remaining, required_min)
            if remaining >= required_min:
                protected_params.add(param_name)

        final_deficit = _total_deficit()
        if final_deficit > 0:
            logger.warning(
                "Presence repair exhausted (rejected=%s): structural deficit=%s remains "
                "for %s; left to Validator exemption",
                rejected_no_improve, final_deficit,
                {p: _presence_count(p) for p in optional_names
                 if _presence_count(p) < required_min})
        else:
            logger.info("Presence repair converged: all optional params meet ≥ %s", required_min)
        return repaired_any

    def dump_case_param(self, case: CaseConfig, operator_rule_instance: OperatorRule,
                        param_combinations: Dict[str, ParameterPropertyData] = None):
        base_path = Path("cases") / f"{case.name}-{int(time.time())}"
        base_path.mkdir(parents=True, exist_ok=True)

        case_path = base_path / "case.json"
        operator_rule_instance_path = base_path / "operator_rule_instance.json"
        param_combinations_path = base_path / "param_combinations.json"

        with open(case_path, 'w', encoding='utf-8') as f:
            json.dump(case.model_dump(), f, ensure_ascii=False, indent=4)

        with open(operator_rule_instance_path, 'w', encoding='utf-8') as f:
            json.dump(operator_rule_instance.model_dump(), f, ensure_ascii=False, indent=4)

        if param_combinations:
            combos_dict = {k: v.model_dump() for k, v in param_combinations.items()}
            with open(param_combinations_path, 'w', encoding='utf-8') as f:
                json.dump(combos_dict, f, ensure_ascii=False, indent=4)

    @staticmethod
    def _flatten_case_inputs(case: CaseConfig) -> list:
        entries = []
        for item in case.inputs:
            if isinstance(item, (list, tuple)):
                entries.extend(entry for entry in item if entry is not None)
            elif item is not None:
                entries.append(item)
        return entries

    @staticmethod
    def _shape_driver_names(dim_axes_scene) -> list:
        """dim_axes 里决定 shape 的属性名：layout 参数 + shape_key_params + variant 条件键。"""
        if dim_axes_scene is None:
            return []
        names: list = []
        for name in list(dim_axes_scene.effective_layout_params) + list(
                dim_axes_scene.shape_key_params):
            if name not in names:
                names.append(name)
        for variant in dim_axes_scene.shape_variants:
            for name in variant.when:
                if name not in names:
                    names.append(name)
        for name in getattr(dim_axes_scene, "attr_axes", None) or {}:
            if name not in names:
                names.append(name)
        return names

    def _snapshot_shape_driver_values(self, case: CaseConfig, dim_axes_scene) -> dict:
        names = self._shape_driver_names(dim_axes_scene)
        if not names:
            return {}
        values = {}
        for entry in self._flatten_case_inputs(case):
            if entry.name not in names:
                continue
            value = getattr(entry, "range_values", None)
            if isinstance(value, list):
                value = value[0] if value else None
            values[entry.name] = value
        return values

    def _shape_driver_drift_errors(self, case: CaseConfig, plan_values: dict) -> list:
        if not plan_values:
            return []
        current = {}
        for entry in self._flatten_case_inputs(case):
            if entry.name not in plan_values:
                continue
            value = getattr(entry, "range_values", None)
            if isinstance(value, list):
                value = value[0] if value else None
            current[entry.name] = value
        errors = []
        for name, expected in plan_values.items():
            actual = current.get(name)
            if str(actual) != str(expected):
                errors.append(f"{name}: plan={expected!r} -> solved={actual!r}")
        return errors

    @staticmethod
    def _combination_layout_key(combination, layout_params) -> str | None:
        props = {prop.param_name: prop for prop in combination.parameter_property}
        parts = []
        for layout_name in layout_params:
            prop = props.get(layout_name)
            if prop is None:
                return None
            value = getattr(prop, "range_value_profile", None)
            if isinstance(value, (list, tuple)):
                value = value[0] if value else None
            if value is None or value == "":
                return None
            parts.append(str(value))
        if not parts:
            return None
        return "_".join(parts) if len(parts) > 1 else parts[0]

    def _combination_layout_allowed(self, combination, dim_axes_scene) -> bool:
        layout_params = list(dim_axes_scene.effective_layout_params)
        if not layout_params:
            return True
        layout_key = self._combination_layout_key(combination, layout_params)
        if layout_key is None:
            return True
        return layout_key in dim_axes_scene.layouts

    @staticmethod
    def _split_composite_layout(layout_key: str, param_count: int) -> list:
        """按 layout_params 数量拆分 dim_axes 复合布局键（与 case_generate 同规则）。"""
        text = str(layout_key)
        if param_count <= 1:
            return [text]
        segments = text.split("_")
        head = segments[: param_count - 1]
        tail = "_".join(segments[param_count - 1:])
        return head + [tail]

    def _layout_consistency_errors(self, case: CaseConfig, dim_axes_scene) -> list:
        """校验 tensor.layout 拆分出的布局属性与用例标量属性是否一致。

        dim_axes 的复合布局（如 TND_PA_BBND）是 shape 的权威来源；若求解后标量
        layout_q/layout_kv（或 quant_mode 驱动的 variant）与 tensor.layout 不再一致，
        说明 shape 与属性已失配（会导致 KV_N/block_size 错位等），必须拒绝该 case。
        """
        if dim_axes_scene is None:
            return []
        order = list(dim_axes_scene.effective_layout_params)
        if not order:
            return []
        entries = []
        for item in case.inputs:
            if isinstance(item, (list, tuple)):
                entries.extend(entry for entry in item if entry is not None)
            elif item is not None:
                entries.append(item)
        case_input_map = {entry.name: entry for entry in entries}
        errors = []
        for entry in entries:
            layout_key = getattr(entry, "layout", None)
            if not layout_key:
                continue
            parts = self._split_composite_layout(layout_key, len(order))
            for index, layout_name in enumerate(order):
                attr = case_input_map.get(layout_name)
                if attr is None:
                    continue
                actual = getattr(attr, "range_values", None)
                if isinstance(actual, list):
                    actual = actual[0] if actual else None
                expected = parts[index] if index < len(parts) else None
                if str(actual) != str(expected):
                    errors.append(
                        f"tensor {entry.name} layout={layout_key} 期望 "
                        f"{layout_name}={expected!r}，实际 {actual!r}"
                    )
                    break
        return errors

    def correct_case(self, case: CaseConfig, operator_rule_instance: OperatorRule, param_domain_data: Dict[str, Any],
                     param_combinations: Dict[str, ParameterPropertyData] = None, dump_case: bool = False,
                     dim_axes_scene=None):
        """
        根据算子参数的约束条件修正参数取值
        self, case: CaseConfig, case_generate_instance: CaseGenerate,
                     inter_param_constraints: List[InterParamConstraint], param_combinations: Dict,
                     is_generate_real_data: bool = False
        :param case: 算子用例对象
        :param param_combinations: 此用例生成时使用的参数组合信息，即pict输出的组合数据
        :param param_domain_data: 参数属性的值域
        :param operator_rule_instance: 算子结构化数据，由模型辅助生成的结构化数据,，已转换为数据的实例
        :param dump_case: 是否将中间过程的数据保存
        :return: 修正后的算子用例
        """
        if dump_case:
            self.dump_case_param(case, operator_rule_instance, param_combinations)

        operator_name = case.name
        params_role = self.get_params_roles(operator_name)
        inter_param_constraints = operator_rule_instance.constraints_in_parameters
        case_generate_instance = CaseGenerate(operator_name=operator_name, params_role=params_role)
        param_constraint_patch = ParamConstraintUtils(case=case, case_generate_instance=case_generate_instance,
                                                      inter_param_constraints=inter_param_constraints,
                                                      param_combinations=param_combinations,
                                                      param_domain_data=param_domain_data,
                                                      operator_rule_data=operator_rule_instance,
                                                      dim_axes_scene=dim_axes_scene)
        correct_status = param_constraint_patch.correct_operator_param()
        for input_data in case.inputs:
            input_data_range_value = DataHandleUtil.abnormal_float_transfer(input_data.range_values)
            input_data.range_values = input_data_range_value
        return correct_status, case

    @staticmethod
    def construct_param_value(constraint_data: InterParamConstraint, case_config: CaseConfig):
        """
        根据参数名称，获取参数的取值，并构建参数和参数取值的联合数据：
        :param constraint_data: 约束数据，包含约束条件表达式字符串、表达式参与参数
        :param case_config: 用例取值
        :return: 结果分两部分，
                 第一部分，参数取值：
                'parameters': {
                    'x1': {'shape': [10, 20, 30], 'dtype': 'float32'},
                    'x2': {'shape': [10, 20, 30], 'dtype': 'float32'},
                },
                第二部分：表达式
                'expression': 'x1.shape[-1] == x2.shape[-1]'
        """
        params_dict = {}
        for param_name in constraint_data.params:
            param_value = case_config.get_input_data_config(name=param_name)
            if param_value is None:
                logger.error(f"Param value is None, param name: {param_name}")
                continue
            params_dict[param_name] = param_value.__dict__
        return params_dict, constraint_data.expr

    def handle_operators_batch(self, param_combination_file_directory: str, operator_constraint_data_directory,
                               case_save_path: str = None, case_num: int = 1,
                               target_platform=RunPlatform.ATLAS_A3_TRAIN_AND_INFER_SERIES.value) -> None:
        """
        从参数组合存储目录下读取所有待生成的组合文件，并处理生成用例，将用例以json形式保存,默认文件名称为算子名称
        :param param_combination_file_directory: 参数组合文件所在目录
        :param operator_constraint_data_directory: 算子结构化数据所在目录,用于获取算子参数的type
        :param case_save_path: 用例保存路径
        :param case_num: 单个算子用例个数
        :param target_platform: 算子用例执行平台设备类型
        :return: None
        """
        if not os.path.exists(param_combination_file_directory):
            raise FileNotFoundError("Param combinations directory not existed")
        if not os.path.exists(operator_constraint_data_directory):
            raise FileNotFoundError("Operator rule path not existed")
        file_list = os.listdir(param_combination_file_directory)
        tsv_file_list = [each.endswith(".tsv") for each in file_list]
        tsv_file_num = len(tsv_file_list)
        logger.info(f"Start handle param combination, operator file num : {tsv_file_num}")
        if case_save_path is None:
            case_save_path = GlobalConfig.CASE_RESULT_SAVE_PATH
        if not os.path.exists(case_save_path):
            os.makedirs(case_save_path)
        data_handle_util = DataHandleUtil()
        for index, file in enumerate(tsv_file_list):
            logger.info(f"Start handle operator data, file index : {index}/{tsv_file_num}, file name : {file}")
            operator_name, _ = os.path.splitext(file)
            operator_rule_data_path = os.path.join(operator_constraint_data_directory, operator_name + ".json")
            operator_rule_data = data_handle_util.handle_operator_rule_data(operator_rule_data_path)
            effective_operator_constraint_data = DataHandleUtil.select_effective_parameters(operator_rule_data,
                                                                                            target_platform=target_platform)
            operator_name, _ = os.path.splitext(file)
            param_domain_data, param_combination_generator = PairwiseParamCombinationGenerator(
                operator_rule_data=operator_rule_data,
                case_num=case_num,
                combination_data_save_path=case_save_path)
            # param_combination_generator = PairwiseParamCombinationGenerator(operator_rule_data=operator_rule_data,
            #                                                                 case_num=case_num)
            param_combination_list = param_combination_generator.get_param_combination_input()
            self.handle_single_operator(operator_constraint_data=effective_operator_constraint_data,
                                        target_platform=target_platform,
                                        case_num=case_num,
                                        param_domain_data=param_domain_data,
                                        param_combination_list=param_combination_list,
                                        jsonl_save_path=case_save_path, json_file_name=operator_name)
            data_handle_util.convert_jsonl_to_json(api_name=operator_name, jsonl_save_path=case_save_path,
                                                   json_save_path=case_save_path)
            logger.info(f"End handle operator data, file index : {index}/{tsv_file_num}, file name : {file}")
        logger.info(f"End handle param combination, operator file num : {len(tsv_file_list)}")