# -*- coding: UTF-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
"""
版权信息：华为技术有限公司，版本所有(C) 2025-2025
修改记录：2025/12/26 10:28
功能：数据处理相关功能
"""
import json
import math
import os

from typing import List, Dict

from pydantic import ValidationError

from agent.generators.atk_common_utils.case_config import CaseConfig
from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import DataMatchMap, GlobalConfig, ParamModelConfig
from agent.generators.data_definition.param_models_def import RunPlatform
from agent.generators.common_model_definition import OperatorRule, ParamAttributes, ValueWithSrcText

logger = LazyLogger()


class DataHandleUtil:

    @staticmethod
    def save_cases_to_json(api_name, generate_case_list: List[CaseConfig], json_save_path):
        """
        保存生成的case数据为JSON文件
        :param api_name: api名称，用来确认json文件名称
        :param generate_case_list: 将生成的case数据保存为json
        :param json_save_path: json保存路径
        :return: None
        """
        logger.info(f"Start save case json, api name : '{api_name}'")
        case_config_json_list = []
        for case_config in generate_case_list:
            case_config_json = case_config.model_dump()
            case_config_json_list.append(case_config_json)
        if not os.path.exists(json_save_path):
            os.makedirs(json_save_path)
        json_save_file = os.path.join(json_save_path, api_name + ".json")
        with open(json_save_file, "w", encoding="utf-8") as f:
            f.write(json.dumps(case_config_json_list, ensure_ascii=False, indent=4))
        logger.info(f"End save case json, api name : '{api_name}'")

    @staticmethod
    def convert_jsonl_to_json(api_name, jsonl_save_path, json_save_path):
        """
        将 .jsonl checkpoint 转换为标准 .json 文件
        :param api_name: api名称，用来确认json文件名称
        :param jsonl_save_path: .jsonl 文件所在目录
        :param json_save_path: 输出 .json 文件目录
        :return: bool
        """
        jsonl_file = os.path.join(jsonl_save_path, api_name + ".jsonl")
        if not os.path.exists(jsonl_file):
            logger.warning(f"JSONL file not found, skip convert: {jsonl_file}")
            return False

        logger.info(f"Start convert jsonl to json, api name : '{api_name}'")
        case_config_json_list = []

        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    case_config_json_list.append(json.loads(line))

        os.makedirs(json_save_path, exist_ok=True)
        json_save_file = os.path.join(json_save_path, api_name + ".json")

        with open(json_save_file, "w", encoding="utf-8") as f:
            json.dump(case_config_json_list, f, ensure_ascii=False, indent=4)

        # 删除原 JSONL 文件
        try:
            os.remove(jsonl_file)
            logger.info(f"Deleted original JSONL file: {jsonl_file}")
        except OSError as e:
            logger.error(f"Failed to delete JSONL file {jsonl_file}: {e}")
            # 不返回 False，因为转换已经成功了
        logger.info(f"End convert jsonl to json, api name : '{api_name}', case count : {len(case_config_json_list)}")
        logger.info(f"Deleted original JSONL file: {jsonl_file}")
        return True

    @staticmethod
    def handle_operator_rule_data(operator_rule_file_path: str) -> OperatorRule | None:
        """
        从约束数据中获取所有约束信息，即inter_parameter_constraints中的数据
        :param operator_rule_file_path: 约束数据rule.json路径
        :return: 所有的参数约束关系数据对象: OperatorRule
        """
        if not os.path.exists(operator_rule_file_path):
            logger.error(f"Operator constraint data file is not find, file path : {operator_rule_file_path}")
            return None
        with open(operator_rule_file_path, "r", encoding="utf-8") as f:
            operator_rule_data = json.load(f)
        try:
            operator_rule_instance = OperatorRule(**operator_rule_data)
        except ValidationError as e:
            logger.error(
                f"Operator constraint data type validation, operator rule file : {operator_rule_file_path}, err msg : {str(e)}")
            operator_rule_instance = None
        return operator_rule_instance

    @staticmethod
    def select_effective_parameters(operator_constraint_data: OperatorRule,
                                    target_platform: str = RunPlatform.DEFAULT_PLATFORM.value) -> OperatorRule | None:
        """
        筛选有效的参数进行处理，1. 只处理{OpName}GetWorkspaceSize方法中，role为input的参数; 2. 根据执行平台选择对应的约束信息;
        :param operator_constraint_data: 原始结构化数据
        :param target_platform: 算子运行平台设备类型
        :return: 筛选有效数据之后约束数据
        """
        logger.debug("Start select effective parameters")
        if not operator_constraint_data:
            logger.error("Operator constraint data is None")
            return None
        if target_platform not in operator_constraint_data.deterministic_computing:
            logger.warning(f"Platform '{target_platform}' not in deterministic_computing")
        operator_constraint_data.deterministic_computing = operator_constraint_data.deterministic_computing.get(
            RunPlatform.DEFAULT_PLATFORM.value, {})
        operator_constraint_data.inputs = DataHandleUtil.select_constraint_by_target(operator_constraint_data.inputs,
                                                                                     target_platform)
        if operator_constraint_data.inputs is None:
            return None
        operator_constraint_data.outputs = DataHandleUtil.select_constraint_by_target(operator_constraint_data.outputs,
                                                                                      target_platform)
        if operator_constraint_data.outputs is None:
            return None
        # constraints_in_parameters can be either Dict[str, List[...]] (keyed by platform)
        # or a flat List[...] (not keyed by platform). Handle both forms.
        if isinstance(operator_constraint_data.constraints_in_parameters, dict):
            if (target_platform not in operator_constraint_data.constraints_in_parameters and
                    GlobalConfig.COMMON_PLATFORM not in operator_constraint_data.constraints_in_parameters):
                logger.warning(
                    f"Platform '{target_platform}' and '{GlobalConfig.COMMON_PLATFORM}' not in constraints_in_parameters")
            target_platform_constraint_data = list(operator_constraint_data.constraints_in_parameters.get(
                target_platform, []))
            common_constraint_data = list(operator_constraint_data.constraints_in_parameters.get(
                GlobalConfig.COMMON_PLATFORM, []))
            target_platform_constraint_data.extend(common_constraint_data)
            operator_constraint_data.constraints_in_parameters = target_platform_constraint_data
        else:
            # constraints_in_parameters is a flat list (not keyed by platform) — use as-is
            pass
        if (target_platform not in operator_constraint_data.dtype_support_description and
                GlobalConfig.COMMON_PLATFORM not in operator_constraint_data.dtype_support_description):
            logger.warning(
                f"Platform '{target_platform}' and '{GlobalConfig.COMMON_PLATFORM}' not in dtype_support_description")
        target_platform_dtype_support_data = operator_constraint_data.dtype_support_description.get(
            target_platform, [])
        common_dtype_support_data = operator_constraint_data.dtype_support_description.get(GlobalConfig.COMMON_PLATFORM,
                                                                                           [])
        target_platform_dtype_support_data.extend(common_dtype_support_data)
        # [BUGFIX] 原代码误赋值为 target_platform_constraint_data（约束列表），
        # 导致 dtype_support_description 变成 InterParamConstraint 对象列表
        operator_constraint_data.dtype_support_description = target_platform_dtype_support_data
        if (target_platform not in operator_constraint_data.format_support_description and
                GlobalConfig.COMMON_PLATFORM not in operator_constraint_data.format_support_description):
            logger.warning(
                f"Platform '{target_platform}' and '{GlobalConfig.COMMON_PLATFORM}' not in format_support_description")
        target_platform_format_support_data = operator_constraint_data.format_support_description.get(
            target_platform, [])
        common_format_support_data = operator_constraint_data.format_support_description.get(
            GlobalConfig.COMMON_PLATFORM, [])
        target_platform_format_support_data.extend(common_format_support_data)
        operator_constraint_data.format_support_description = target_platform_format_support_data
        return operator_constraint_data

    @staticmethod
    def select_constraint_by_target(param_dict: Dict[str, Dict[str, ParamAttributes]], target_platform: str) -> Dict[
                                                                                                                    str, ParamAttributes] | None:
        """
        根据platform的类型筛选
        :param param_dict: 约束数据字典
        :param target_platform: 算子运行平台设备类型
        :return: 符合运行平台的数据
        """
        effective_param_dict = {}
        if param_dict is None:
            return None
        # 兼容"平台在外层"的结构 {平台: {参数: 字段}}（提取器偶发转置）：
        # 若顶层键全是平台名，则转置为期望的 {参数: {平台: 字段}}。
        if isinstance(param_dict, dict) and param_dict:
            top_keys = list(param_dict.keys())
            platform_like = all(
                isinstance(k, str)
                and ("系列产品" in k or "Atlas" in k or "Ascend" in k or "训练" in k or "推理" in k)
                for k in top_keys
            )
            if platform_like:
                transposed: Dict[str, Dict[str, ParamAttributes]] = {}
                ok = True
                for plat, params in param_dict.items():
                    if not isinstance(params, dict):
                        ok = False
                        break
                    for pname, attrs in params.items():
                        transposed.setdefault(pname, {})[plat] = attrs
                if ok:
                    param_dict = transposed
        for param_name, param_attribute in param_dict.items():
            # 兼容扁平结构：inputs 允许 param -> ParamAttributes（平台无关），
            # 此时直接采用该参数详情（对所有平台生效）。
            if isinstance(param_attribute, ParamAttributes):
                effective_param_dict[param_name] = param_attribute
                continue
            if not isinstance(param_attribute, dict):
                effective_param_dict[param_name] = param_attribute
                continue
            if target_platform not in param_attribute and GlobalConfig.COMMON_PLATFORM not in param_attribute:
                # 没有平台键但形如"属性字典"（旧扁平产物）→ 直接当平台属性用。
                attr_keys = {"type", "dtype", "is_optional", "format", "dimensions",
                             "is_operator_param", "allowed_range_value", "description"}
                if any(key in param_attribute for key in attr_keys):
                    effective_param_dict[param_name] = param_attribute
                    continue
                logger.error(
                    f"Platform '{target_platform}' not in param : {param_name} attribute and {GlobalConfig.COMMON_PLATFORM} not in param")
                continue
            effective_param_data = param_attribute.get(target_platform, None)
            effective_param_data = effective_param_data if effective_param_data is not None else param_attribute.get(
                GlobalConfig.COMMON_PLATFORM, None)
            effective_param_dict[param_name] = effective_param_data

        return effective_param_dict

    @staticmethod
    def abnormal_float_transfer(resolved_range):
        if isinstance(resolved_range, float):
            if math.isnan(resolved_range) or math.isinf(resolved_range):
                return str(resolved_range)
            else:
                return resolved_range
        elif isinstance(resolved_range, (list, tuple)):
            return [DataHandleUtil.abnormal_float_transfer(v) for v in resolved_range]
        return resolved_range

    @staticmethod
    def get_relevant_attribute_value(param_name, param_attribute: str | ValueWithSrcText, param_attribute_name: str):
        """
        判断参数的属性是不是不涉及，即param_attribute == “N/A”，涉及返回value，不涉及返回None
        """
        if isinstance(param_attribute, ValueWithSrcText):
            if isinstance(param_attribute.value, list):
                if len(param_attribute.value) == 0:
                    return None, None
            if param_attribute.value == "N/A":
                return None, None
            return param_attribute.value, param_attribute.type
        if isinstance(param_attribute, str) and param_attribute != "N/A":
            # Backward compatibility for constraints produced before
            # normalize_constraints wrapped real fields as ValueWithSrcText.
            return param_attribute, None
        logger.info(
            f"Param : '{param_name}', attribute : '{param_attribute_name}', is not relevant : '{param_attribute}'")
        return None, None

    @staticmethod
    def get_range_data_boundary(dtype: str, data_type:str, range_data) -> List | None:
        """
        解析allowed_value list格式的数据：[0,1] -> [0,1]; [0,null] -> None; [0, inf] -> [0, 对应数据类型的最大值];
        [-inf, 0] -> []
        :param dtype: 数据类型，用于当边界包含inf, -inf时，确认该数据类型的最大值
        :param data_type: 参数类型
        :param range_data: 原始的allowed_range_value
        """
        if len(range_data) < 2:
            return None
        value_boundary = []
        dtype_value = DataHandleUtil.data_dtype_map(data_type=data_type, data_ori_dtype=dtype)
        # 处理下限
        low_boundary = range_data[0]
        if low_boundary == "null":
            return None
        if isinstance(low_boundary, (int, float)):
            value_boundary.append(low_boundary)
        elif low_boundary == "-inf":
            value_boundary.append(DataMatchMap.DTYPE_SPECS.get(dtype_value)[0])
        else:
            return None
        # 处理上限
        high_boundary = range_data[1]
        if high_boundary == "null":
            return None
        if isinstance(high_boundary, (int, float)):
            value_boundary.append(high_boundary)
        elif high_boundary == "inf":
            value_boundary.append(DataMatchMap.DTYPE_SPECS.get(dtype_value)[1])
        else:
            return None
        return value_boundary

    @staticmethod
    def range_value_post_processing(dtype: str, range_value):
        """
        后处理所有的range_value，如果dtype为int， 则range_value中不能出现float
        Args:
            dtype: 数据类型
            range_value: 原始range_value
        Returns: 修复后的range_value
        """
        if dtype in ParamModelConfig.INT_DTYPE:
            if isinstance(range_value, list):
                range_value = [int(v) for v in range_value]
            if isinstance(range_value, float):
                range_value = int(range_value)

        range_value_boundary = DataMatchMap.DTYPE_SPECS.get(dtype)
        if range_value_boundary is not None and range_value_boundary[0] is not None:
            low_boundary = range_value_boundary[0]
            high_boundary = range_value_boundary[1]
            if isinstance(range_value, list):
                clamped = [max(low_boundary, min(high_boundary, v)) for v in range_value]
            else:
                clamped = max(low_boundary, min(high_boundary, range_value))
            if clamped != range_value:
                logger.warning(
                    f"[clampfix-20261021] range_value {range_value} out of dtype '{dtype}' "
                    f"representable range [{low_boundary}, {high_boundary}], clamped to {clamped}")
                range_value = clamped
        return range_value

    @staticmethod
    def data_dtype_map(data_type: str, data_ori_dtype: str) -> str | None:
        """
        根据参数的类型和dtype映射转换之后的dtype，tensor类参数如果是double数据类型，需要映射为fp64,
        标量参数的double数据类型需要映射为double
        :param data_type: 参数类型
        :param data_ori_dtype: 参数数据类型
        :return: 映射之后的数据类型
        """
        if data_type in ParamModelConfig.TENSOR_ATK_TYPE:
            if data_ori_dtype not in DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP:
                logger.error(
                    f"Data type : '{data_type}', Data dtype : '{data_ori_dtype}', dtype not in tensor transfer map")
                return None
            data_dtype = DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP.get(data_ori_dtype)
            return data_dtype
        if data_ori_dtype not in DataMatchMap.ACL_DTYPE_TRANSFER_SCALAR_MAP:
            logger.error(
                f"Data type : '{data_type}', Data dtype : '{data_ori_dtype}', dtype not in scalar transfer map")
            return None
        return DataMatchMap.ACL_DTYPE_TRANSFER_SCALAR_MAP.get(data_ori_dtype)
