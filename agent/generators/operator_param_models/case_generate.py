# -*- coding: UTF-8 -*-
"""
功能：根据pict组合数据，生成用例数据，输入为pict结果，即operator_name_combinations.tsv文件
"""
import ast
import json
import math
import os
import random
from typing import Dict, List

import numpy

from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig
from agent.generators.common_utils.common_dispatcher import CommonDispatcher
from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import ParamModelConfig, GlobalConfig, DataMatchMap
from agent.generators.data_definition.param_models_def import BaseRuleModel, \
    ParamShapeRoleRules, ParamRangeRoleRules, DispatcherTargetType, ParameterPropertyData
from agent.generators.operator_param_models.param_dtype_models import ParamDtypeModel
from agent.generators.operator_param_models.param_range_models import ParamRangeValueModelStatic
from agent.generators.operator_param_models.param_shape_models import ParamShapeModel

logger = LazyLogger()


class CaseGenerate:
    def __init__(self, operator_name, params_role: Dict[str, str], global_role_definitions: Dict = None,
                 dim_axes_profile=None, dim_axes_scene=None, dim_axes_seed: int = 42, atk_coverage_fixed_values=None,
                 atk_coverage_sampler=None, axis_constraints=None):
        self.operator_name = operator_name
        self.dim_axes_profile = dim_axes_profile
        self.dim_axes_scene = dim_axes_scene
        # ATK 覆盖规则 12 的固定取值（param_name → {"range_values":..., "outlier_values":...}），
        # 由 combination_input_generate.generate_range_value_property 阶段写入，
        # 在构造 InputCaseConfig 时覆盖原 param_range。
        self.atk_coverage_fixed_values = atk_coverage_fixed_values or {}
        # ATK 覆盖规则 3：优选轴值采样器 + 静态轴约束（约束优先 → 优选 → 探索）
        self.atk_coverage_sampler = atk_coverage_sampler
        self.axis_constraints = axis_constraints or {}
        self.axis_resolver = None
        if dim_axes_profile is not None and dim_axes_scene is not None:
            from agent.generators.operator_param_models.axis_resolver import AxisShapeResolver

            self.axis_resolver = AxisShapeResolver(dim_axes_scene, seed=dim_axes_seed)
        # 参数的角色，确定每个参数的角色，示例：
        # {
        #   "x1": "role_data_generic",
        #   "x2": "role_data_generic",
        # }
        self.params_role = params_role
        self.default_param_role = ParamModelConfig.DEFAULT_PARAM_ROLE
        self.default_rule_model = CaseGenerate.parse_role_rules(ParamModelConfig.DEFAULT_PARAM_RANGE_RULE)
        # 用于根据数据模型字段选择对应的处理模型，global_role_definitions为预定义的数据模型全集，
        # 从配置文件global_role_definitions.json中加载
        if global_role_definitions is None:
            self.global_role_definitions = CaseGenerate.get_global_role_definitions()
        else:
            self.global_role_definitions = global_role_definitions
        self.param_shape_instance = ParamShapeModel(self.operator_name,
                                                    atk_coverage_sampler=atk_coverage_sampler,
                                                    axis_constraints=self.axis_constraints)

    @staticmethod
    def parse_role_rules(role_rules: List[Dict]):
        """
        解析角色模型规则数据，示例：
        :param role_rules: 角色模型的规则列表
        :return: List[BaseRuleModel]
        """
        dispatcher = CommonDispatcher()
        rule_model_list = []
        for rule in role_rules:
            rule_type = rule.get(GlobalConfig.ROLE_RULE_TYPE_KEY)
            if rule_type is not None:
                try:
                    rule_model = dispatcher.dispatch(rule_type, target_type=DispatcherTargetType.CLASS.value,
                                                     init_dict=rule)
                    rule_model_list.append(rule_model)
                except ValueError as e:
                    logger.error("Param role instance failed, err msg: %s", str(e))
        return rule_model_list

    @staticmethod
    def get_global_role_definitions(global_role_definition_path=None):
        """
        加载参数的角色模型定义, normal，loguniform等要转换为已定义的数据结构
        :param global_role_definition_path: 定义json文件路径，若为None，则使用默认配置：configs/global_role_definitions.json
        :return: Dict，角色定义数据
        """
        if global_role_definition_path is None:
            global_role_definition_path = os.path.join(GlobalConfig.CONFIG_FILES_BASE_PATH,
                                                       ParamModelConfig.GLOBAL_ROLE_DEFINITIONS_PATH)
        with open(global_role_definition_path, "r", encoding="utf-8") as f:
            global_role_definitions = json.load(f)
        roles_name_list = global_role_definitions.get("__ROLE_ONTOLOGY_DOC__", [])
        global_role_definitions_parse = {}
        for role_name in roles_name_list:
            role_models_data = global_role_definitions.get(role_name, {})
            role_models_parse = {}
            for role_model_name, role_rules in role_models_data.items():
                role_rule_models = CaseGenerate.parse_role_rules(role_rules)
                role_models_parse[role_model_name] = role_rule_models
            global_role_definitions_parse[role_name] = role_models_parse
        return global_role_definitions_parse

    def default_return(self, task_name, error_msg, default_return_value, param_name):
        """
        定义参数错误时默认的返回内容，以及打印的日志
        :param task_name: 任务名称，用于标志哪个过程发生错误
        :param error_msg: 错误信息
        :param default_return_value: 默认返回值
        :param param_name: 参数名称
        :return: default_return_value
        """
        logger.error("Task: %s, operator name: %s, param name: %s, err msg : %s, use default value %s",
                     task_name, self.operator_name, param_name, error_msg, default_return_value)
        return default_return_value

    def get_param_rule(self, param_name: str, role_rules: List[BaseRuleModel]) -> BaseRuleModel:
        """
        根据参数组合中设置的range生成模型名称，如SubNormal，选择参数对应的rule
        :param operator_name: 算子名称
        :param param_name: 参数名称
        :param role_rules: 该参数的所有rules
        :return: rule模型，如Normal，或LogUniform，选择其中一个
        """
        if role_rules is None:
            role_rules = self.default_return("Get param rules", "Role rules is None",
                                             self.default_rule_model,
                                             param_name)
        rule_weights = [rule.weight for rule in role_rules]
        if numpy.sum(numpy.abs(rule_weights)) <= 0:
            rule_weights = [1] * len(rule_weights)

        choose_rule = random.choices(role_rules, weights=rule_weights, k=1)[0]
        return choose_rule

    def generate_case(self, param_combination: Dict[str, ParameterPropertyData],
                      case_config_template: CaseConfig = None, case_index: int = 0):
        """
        根据输入的参数取值，生成case data，格式为CaseConfig
        :param param_combination: 一组参数组合数据，参数组合后生成的每一组参数用例取值，用dict表示，第一层key为param_name,
        第二层key为参数属性名称，如Dtype， DataProfile取值属性等,value为参数属性的取值，如：BFLOAT16, SubNormal
        :param case_config_template: case_config模板，如果未提供，初始化生成，
        此时case_config中除inputs和name属性外，其他属性未进行赋值
        :return: CaseConfig
        """
        if case_config_template is None:
            case_config = CaseConfig()
        else:
            case_config = case_config_template
        case_config.name = self.operator_name
        case_config.aclnn_name = self.operator_name
        input_case_list = []
        resolver = self.axis_resolver
        attr_axis_values = {}
        if resolver is not None:
            row_layout = None
            layout_params = resolver.scene.effective_layout_params
            if layout_params:
                parts = []
                for lp in layout_params:
                    layout_property = param_combination.get(lp)
                    if layout_property is not None:
                        parts.append(layout_property.range_value_profile or "")
                    else:
                        parts.append("")
                row_layout = "_".join(parts) if len(parts) > 1 else parts[0]
            case_params = {
                name: getattr(prop, "range_value_profile", None)
                for name, prop in param_combination.items()
            }
            resolver.begin_case(case_index, row_layout, case_params=case_params)
            # 场景 attr_axes：把算子标量属性的值取自 dim_axes 轴（如
            # max_seqlen_q=Q_Smax、max_seqlen_kv=KV_Smax），覆盖原型默认 -1。
            resolved_values = resolver.axis_values
            for attr_name, axis_name in (getattr(resolver.scene, "attr_axes", None) or {}).items():
                try:
                    if axis_name in resolved_values:
                        attr_axis_values[attr_name] = int(resolved_values[axis_name])
                    else:
                        attr_axis_values[attr_name] = int(
                            resolver.resolve_axis_expression(axis_name))
                except Exception as exc:
                    logger.error(
                        f"Resolve attr_axes failed, attr : '{attr_name}', axis : "
                        f"'{axis_name}', error : {exc}")
        for param_name, param_attributes in param_combination.items():
            if param_name in attr_axis_values:
                param_attributes = param_attributes.model_copy(update={
                    "range_value_profile": attr_axis_values[param_name],
                    "is_present": True,
                })
            if getattr(param_attributes, "is_present", True) is False:
                logger.debug(
                    f"Skip absent optional param '{param_name}', operator : '{self.operator_name}'")
                continue
            param_type = param_attributes.param_type
            param_dtype = self.generate_param_dtype(param_name, param_type, param_attributes.dtype)
            param_length = param_attributes.length
            # 这里不过滤非算子参数，避免约束表达式中包含非算子参数求解失败
            # if not param_attributes.is_operator_param:
            #     continue
            # 用于确定可选参数是否设置取值，但是部分可选参数会与必选参数在同一个约束表达式中出现，为了避免表达式求解失败，
            # 这里不对可选参数做概率性选择，全部加入参数集合
            # optional_param_probability = random.random()
            # if param_attributes.is_optional and optional_param_probability > GlobalConfig.OPTIONAL_PARAM_PROBABILITY:
            #     continue
            param_range_profile_ori = param_attributes.range_value_profile
            if param_range_profile_ori is None:
                # 必填参数（is_optional=false）不允许因 range_value_profile=None 被静默跳过：
                # 这类参数（如 aclnnEinsum 的 equation）若缺席，用例在执行期必失败，
                # 静默 continue 会产出"表面 10/10 通过实则缺必填参数"的伪成功用例。
                # 拒绝整个 case 并报错，让生成器重试或上游 constraints.json 修正。
                if not getattr(param_attributes, "is_optional", True):
                    logger.error(
                        f"Reject case, required param '{param_name}' has None range_value_profile "
                        f"(is_optional=false), operator : '{self.operator_name}'")
                    return None
                logger.debug(
                    f"In generate case, operator : '{self.operator_name}', param : '{param_name}', range value ori is None")
                # 如果某个可选参数可取值范围为None，则该参数不参与用例生成，即生成的用例中没有该参数
                continue
            if resolver is not None and param_name in resolver.scene.effective_layout_params:
                # 多 layout 参数时，resolver.layout 是组合名（如 "BSND_PABBND"）；
                # 按 layout_params 声明顺序切分组合名，把每段回填给对应参数，
                # 下游 Z3 看到的是各参数自己的值（如 layoutQ="BSND", layoutKv="PA_BBND"）。
                # 切分时按 layout_params 数量固定段数：前 n-1 段各取一个 _ 分隔的 token，
                # 剩余部分整体作为最后一段（兼容 PA_BBND 这种含 _ 的取值）。
                layout_params_list = resolver.scene.effective_layout_params
                n = len(layout_params_list)
                if n > 1:
                    segments = resolver.layout.split("_")
                    # 前 n-1 段各取一个 token，剩余整体作为最后一段
                    head = segments[:n-1]
                    tail = "_".join(segments[n-1:])
                    split_segments = head + [tail]
                    idx = layout_params_list.index(param_name)
                    segment = split_segments[idx] if idx < len(split_segments) else ""
                else:
                    segment = resolver.layout
                param_attributes = param_attributes.model_copy(
                    update={"range_value_profile": segment})
            if param_type in ParamModelConfig.TENSOR_ATK_TYPE:
                param_shape = self.generate_param_shape(param_name, param_attributes.shape_property.dim_count,
                                                        param_attributes.shape_property.dim_value_profile)
                if param_type == "tensors" and isinstance(param_length, int) and param_length > 1:
                    # tensorList 元素总数 = 单张乘积 × 张数，不能超过 TENSOR_LIST_TOTAL_ELEMENT_LIMIT。
                    # 初值阶段就把张数压下来，否则初值和 Z3 里的总量限制冲突，求解时要逐个丢弃初值重检
                    param_length = min(param_length, max(
                        1, ParamModelConfig.TENSOR_LIST_TOTAL_ELEMENT_LIMIT // math.prod(param_shape)))
                axis_values = None
                layout_name = None
                if resolver is not None:
                    if resolver.managed_tensor(param_name):
                        param_shape, axis_values, layout_name = resolver.resolve(param_name)
                    else:
                        # 未在 dim_axes layouts 声明的张量（如 learnableSink/pseShift/
                        # 左padding/公共前缀）：优先用文档识别出的轴序列 shape_axes，
                        # 复用当前场景 dim_axes 的轴取值范围组装 shape；没有轴序列时
                        # 回退文档/角色 shape，不再 fail-closed。
                        shape_axes = getattr(param_attributes, "shape_axes", None)
                        if isinstance(shape_axes, list) and shape_axes:
                            param_shape, axis_values, layout_name = resolver.resolve_with_axes(
                                param_name, shape_axes)
                        else:
                            logger.debug(
                                "dim_axes uncovered tensor %s (scene=%s) has no shape_axes; "
                                "fallback to document/role shape", param_name, resolver.scene.name)
                            param_shape = self.generate_param_shape(
                                param_name, param_attributes.shape_property.dim_count,
                                param_attributes.shape_property.dim_value_profile)
                else:
                    param_shape = self.generate_param_shape(
                        param_name, param_attributes.shape_property.dim_count,
                        param_attributes.shape_property.dim_value_profile)
                param_range = self.generate_param_range(param_name, param_attributes.range_value_profile, param_dtype,
                                                        param_shape, param_type=param_type)
                input_case_config = InputCaseConfig(name=param_name, type=param_type, dtype=param_dtype,
                                                    shape=param_shape, range_values=param_range,
                                                    format=param_attributes.format, length=param_length,
                                                    axis_values=axis_values, layout=layout_name)
            else:
                param_range = self.generate_param_range(param_name, param_attributes.range_value_profile,
                                                        param_dtype, param_type=param_type)
                input_case_config = InputCaseConfig(name=param_name, type=param_type, dtype=param_dtype,
                                                    range_values=param_range, length=param_length)
            # ATK 覆盖规则 12：浮点 dtype 的 Tensor 参数覆盖为 4 档固定取值
            if param_name in self.atk_coverage_fixed_values:
                fixed = self.atk_coverage_fixed_values[param_name]
                input_case_config.range_values = fixed["range_values"]
                input_case_config.outlier_values = fixed["outlier_values"]
                logger.debug(
                    f"ATK coverage range_distribution injected, operator : '{self.operator_name}', "
                    f"param : '{param_name}', range_values : '{fixed['range_values']}', "
                    f"outlier_values : '{fixed['outlier_values']}'")
            input_case_list.append(input_case_config)
        case_config.inputs = input_case_list
        return case_config

    def generate_param_dtype(self, param_name, param_type, param_dtype_str: str):
        """
        生成参数的的type
        :param param_name: 参数名称
        :param param_type: 参数类型
        :param param_dtype_str: 参数数据类型，即Dict[str, str]:
        {"Dtype":FLOAT32, "DataProfile": "NAN", "DimCount":2, "DimProperty":"Has_Large_Size", "Memory":"NonCountiguous"}
        中的Dtype
        :return: 参数的dtype
        """
        task_name = "generate param dtype"
        if param_dtype_str is None:
            return self.default_return(task_name, "dtype is None", ParamModelConfig.DEFAULT_PARAM_DTYPE, param_name)
        if param_type in ParamModelConfig.TENSOR_ATK_TYPE:
            dtype_transfer_map = DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP
        else:
            dtype_transfer_map = DataMatchMap.ACL_DTYPE_TRANSFER_SCALAR_MAP
        param_dtype_instance = ParamDtypeModel(operator_name=self.operator_name, param_name=param_name,
                                               dtype_transfer_map=dtype_transfer_map)
        param_dtype = param_dtype_instance.generate_param_dtype(param_dtype_str)
        return param_dtype

    def generate_param_shape(self, param_name: str, param_shape_dim_count: int, param_shape_model: str):
        """
        生成参数的shape属性
        :param param_name: 参数名称
        :param param_shape_dim_count: 参数shape的维度参数，即Dict[str, str]:
        {"Dtype":FLOAT32, "DataProfile": "NAN", "DimCount":2, "DimProperty":"Has_Large_Size", "Memory":"NonCountiguous"}
        中的DimCount
        :param param_shape_model: 参数shape模型，即即Dict[str, str]:
        {"Dtype":FLOAT32, "DataProfile": "NAN", "DimCount":2, "DimProperty":"Has_Large_Size", "Memory":"NonCountiguous"}
        中的DimProperty
        :return: shape数据：List
        """
        task_name = "generate param shape"
        logger.debug("Start %s, operator name: %s, param name: %s, param shape model : %s", task_name,
                     self.operator_name, param_name, param_shape_model)
        if param_shape_dim_count is None:
            param_shape_dim_count = self.default_return("generate param shape", "param shape dim count is invalid",
                                                        ParamModelConfig.DEFAULT_TENSOR_SHAPE_DIM, param_name)
        if param_shape_model is None:
            param_shape_model = self.default_return(task_name, "param shape model is None",
                                                    ParamShapeRoleRules.TYPICAL.value, param_name)
        try:
            param_shape_data = self.param_shape_instance.dispatch(param_shape_model, param_shape_dim_count, param_name,
                                                             target_type=DispatcherTargetType.METHOD.value)
        except ValueError as e:
            logger.error("Task name: %s, operator name: %s, param name: %s, err msg : %s", task_name,
                         self.operator_name, param_name, str(e))
            param_shape_model = ParamShapeRoleRules.DEFAULT.value
            param_shape_data = self.param_shape_instance.dispatch(param_shape_model, param_shape_dim_count, param_name,
                                                             target_type=DispatcherTargetType.METHOD.value)

        # ATK 覆盖规则 2 前置保证：指纹碰撞重采样。每个参数维护已用指纹集合，
        # 生成的 shape 指纹撞了已用记录 → 重跑策略最多 3 次；仍撞则接受（退化
        # 池如 Has_Large_Size+ndim=1 恒 [65534]，重试无解，交 Validator 统计）。
        # 仅 --atk-coverage 启用时生效；唯一率本意按"参数实际出现"的用例统计，
        # Z3 丢弃属于生成内部，此处计数与最终统计的偏差由 Validator 兜底。
        if self.atk_coverage_sampler is not None and isinstance(param_shape_data, list):
            seen = self.param_shape_instance.used_fingerprints.setdefault(param_name, set())
            fingerprint = tuple(param_shape_data)
            if fingerprint in seen:
                for _ in range(3):
                    try:
                        candidate = self.param_shape_instance.dispatch(
                            param_shape_model, param_shape_dim_count, param_name,
                            target_type=DispatcherTargetType.METHOD.value)
                    except ValueError:
                        break
                    if isinstance(candidate, list):
                        param_shape_data = candidate
                        fingerprint = tuple(param_shape_data)
                        if fingerprint not in seen:
                            break
            seen.add(fingerprint)
        logger.debug("End %s, operator name: %s, param name: %s, param shape: %s", task_name, self.operator_name,
                     param_name, param_shape_data)
        return param_shape_data

    def generate_param_range(self, param_name: str, param_range_model: str, data_dtype: str, data_size=None,
                             param_type: str = None,
                             is_generate_real_data=False):
        """
        生成参数的具体取值
        :param param_name: 参数名称
        :param param_range_model: 参数属性数据中range模型名字，即Dict[str, str]:
        {"Dtype":FLOAT32, "DataProfile": "NAN", "DimCount":2, "DimProperty":"Has_Large_Size", "Memory":"NonCountiguous"}
        中的DataProfile
        :param data_size: 数据的shape大小，用tuple表示,若为None，则返回数据模型的信息，不返回实际数据
        :param data_dtype: 数据类型
        :param is_generate_real_data: 是否生成真实数据，若为FALSE只保留生成数据模型的名称，用于后续实际执行的时候调用生成真实数据
        :return: input_case, 在输入参数中修改range属性
        """
        task_name = "generate param range"
        logger.debug("Start %s, operator name: %s, param name: %s, is generate real data: %s",
                     task_name, self.operator_name, param_name, is_generate_real_data)
        if (param_range_model not in ParamModelConfig.FLOAT_TENSOR_DATA_PROFILE and
                param_range_model not in ParamModelConfig.INT_TENSOR_DATA_PROFILE):
            logger.debug(
                f"Task: {task_name}, operator name : {self.operator_name}, param name : {param_name}, "
                f"is_generate real data : {is_generate_real_data}, "
                f"range model not in float data models and int data model, use ori model : {param_range_model}")
            return param_range_model
        if param_range_model is None:
            return self.default_return(task_name, "param combination range model is invalid", [],
                                       param_name)
        param_role_name = self.params_role.get(param_name)
        if param_role_name is None:
            param_role_name = self.default_return(task_name, "role is invalid", self.default_param_role,
                                                  param_name)
        param_role_model = self.global_role_definitions.get(param_role_name)
        if param_role_model is None:
            param_role_model = self.default_return(task_name, "role model is None",
                                                   self.global_role_definitions.get(self.default_param_role),
                                                   param_name)
        param_role_rules = param_role_model.get(param_range_model)
        param_rule = self.get_param_rule(param_name, param_role_rules)
        # if is_generate_real_data:
        rule_name = param_rule.type
        logger.debug(
            f"Get param range model rule name, operator name : {self.operator_name}, param name : {param_name}, rule name : {rule_name}")
        rule_instance = ParamRangeValueModelStatic(operator_name=self.operator_name, param_name=param_name)
        try:
            param_range_data = rule_instance.dispatch(rule_name, data_size, data_dtype, param_rule,
                                                      target_type=DispatcherTargetType.METHOD.value)
        except ValueError as e:
            logger.error("Task name: %s, operator name: %s, param name: %s, err msg : %s", task_name,
                         self.operator_name, param_name, str(e))
            rule_name = ParamRangeRoleRules.DEFAULT.value
            param_range_data = rule_instance.dispatch(rule_name, data_size, data_dtype, param_rule,
                                                      target_type=DispatcherTargetType.METHOD.value)
        # else:
        # 保存具体的模型名称以及模型参数，用于后续基于此信息生成具体的tensor填充值，暂时修改为ATK模式
        # param_range_instance = CaseInputRangeModel(param_role=param_role_name,
        #                                            param_range_model_name=param_range_model,
        #                                            param_range_rule=param_rule)
        # param_range_data = param_range_instance.model_dump()

        # ATK 覆盖规则 10 前置落值：标量参数的区间/正态声明在生成侧随机成具体值，
        # 执行侧 ATK 按单值直接使用（gen_boundary_scalar_data 对数值单值即原值），
        # 使 cases.json 携带实际数值供唯一率评估；仅 --atk-coverage 启用时生效。
        # 必须放在下方 int 化之前：浮点区间 [0.01,0.5] 先过 int 化会被截成 [0,0]。
        param_range_data = self._materialize_scalar_value(
            param_name, param_type, data_dtype, param_range_data)
        materialized = isinstance(param_range_data, float) and \
            not float(param_range_data).is_integer()

        if isinstance(param_range_data, list):
            param_range_data = [int(each) for each in param_range_data]
            if len(set(param_range_data)) <= 1:
                param_range_data = param_range_data[0]
        if isinstance(param_range_data, float) and not materialized:
            # 落值产出的小数（如 0.237）保留 float；存量整数 float（如 2.0）
            # 维持 int 化（不改变旧口径，仅保护新落值路径）
            param_range_data = int(param_range_data)

        logger.debug(
            "End generate param range, operator name: %s, param name: %s, is generate real data: %s, param dtype : %s"
            "param range data: %s", self.operator_name, param_name, is_generate_real_data, data_dtype, param_range_data)
        return param_range_data

    def _materialize_scalar_value(self, param_name, param_type, data_dtype, param_range_data):
        """规则 10 前置落值：scalar/attr 的二元数值区间/正态 dict → 具体随机值。

        仅 atk_coverage_sampler 启用时生效（None 时原样返回，存量行为不变）：
        - 二元数值区间 [lo, hi] → random.uniform 落值，round 6 位；
        - 正态 dict {"name":"nd","mean":[lo,hi],"std":[lo,hi]} → 各自区间随机取
          均值/标准差后 random.gauss 落值，round 6 位；
        - Tensor 参数（tensor/tensors）与特殊值字符串（nan/inf/null 等）不动——
          张量区间是分布声明（执行侧逐元素采样），特殊值是 SPECIAL_VALUE 地盘。
        """
        sampler = self.atk_coverage_sampler
        if sampler is None:
            return param_range_data
        if param_type not in ParamModelConfig.SCALAR_ATK_TYPE:
            return param_range_data
        try:
            if (isinstance(param_range_data, (list, tuple)) and len(param_range_data) == 2
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                            for v in param_range_data)):
                lo, hi = float(param_range_data[0]), float(param_range_data[1])
                if lo > hi:
                    lo, hi = hi, lo
                value = round(random.uniform(lo, hi), 6)
                logger.debug(
                    "ATK coverage scalar value materialized (uniform), operator : '%s', "
                    "param : '%s', interval : [%s, %s], value : %s",
                    self.operator_name, param_name, lo, hi, value)
                return value
            if (isinstance(param_range_data, dict)
                    and param_range_data.get("name") == "nd"):
                mean = self._rand_from_pair(param_range_data.get("mean"))
                std = self._rand_from_pair(param_range_data.get("std"))
                if mean is not None and std is not None and std > 0:
                    value = round(random.gauss(mean, std), 6)
                    logger.debug(
                        "ATK coverage scalar value materialized (normal), operator : '%s', "
                        "param : '%s', mean : %s, std : %s, value : %s",
                        self.operator_name, param_name, mean, std, value)
                    return value
        except Exception as mat_err:
            logger.warning(
                "ATK coverage scalar value materialization failed, keep original: %s", mat_err)
        return param_range_data

    @staticmethod
    def _rand_from_pair(pair):
        """nd 配置里的标量或 [lo,hi] → 随机取值（ATK get_mean_and_std 同语义）。"""
        if isinstance(pair, (list, tuple)) and len(pair) == 2 \
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pair):
            lo, hi = float(pair[0]), float(pair[1])
            return random.uniform(min(lo, hi), max(lo, hi))
        if isinstance(pair, (int, float)) and not isinstance(pair, bool):
            return float(pair)
        return None


# ==================== storage_layout 安全求值（分块存储通用通道） ====================

_STORAGE_EVAL_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
}


def _eval_storage_node(node, env, param_name):
    """storage_layout 轴表达式白名单求值：仅整数常量/轴变量/算术/IfExp。

    非白名单节点（函数调用、属性访问、比较等）抛 ValueError，由上层捕获
    后整体放弃（返回 None），绝不执行任意代码。
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError(f"constant {node.value!r} is not int")
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"unknown variable '{node.id}'")
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _STORAGE_EVAL_BINOPS:
        left = _eval_storage_node(node.left, env, param_name)
        right = _eval_storage_node(node.right, env, param_name)
        return _STORAGE_EVAL_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _eval_storage_node(node.operand, env, param_name)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.IfExp):
        condition = _eval_storage_node(node.test, env, param_name)
        if condition:
            return _eval_storage_node(node.body, env, param_name)
        return _eval_storage_node(node.orelse, env, param_name)
    raise ValueError(f"node {type(node).__name__} is not allowed in storage_layout")


def eval_storage_layout(axes, shape, param_name, transposed=None):
    """按逻辑视图 shape 安全求值参数卡 storage_layout，返回物理 storageShape。

    - axes：List[str] 轴表达式（s0..sN 引用逻辑视图 shape 轴，t 引用转置态
      1/0，支持 ``A if t else B`` 条件式），或按转置态选择的分支 dict
      List[{"transposed": bool, "axes": List[str]}]；
    - 白名单 AST 求值：仅允许整数常量、轴变量、+ - * // %、一元正负与
      IfExp；函数调用/属性访问/未知轴/语法错误/除零一律返回 None，不抛出；
    - 任一轴结果非正整数也返回 None；调用方保持 storage==view 旧行为。
    """
    if not axes or not shape:
        return None
    if isinstance(axes, dict):
        axes = [axes]
    if not isinstance(axes, list):
        return None
    exprs = axes
    if axes and isinstance(axes[0], dict):
        if transposed is None:
            logger.error(
                "Param '%s': storage_layout branch dict requires transposed flag, "
                "got None", param_name)
            return None
        want = bool(transposed)
        matched = [
            branch for branch in axes
            if isinstance(branch, dict)
            and isinstance(branch.get("transposed"), bool)
            and branch["transposed"] is want
        ]
        if len(matched) != 1:
            logger.error(
                "Param '%s': storage_layout has %d branch(es) matching "
                "transposed=%s, need exactly 1", param_name, len(matched), want)
            return None
        exprs = matched[0].get("axes")
    if not isinstance(exprs, list) or not exprs:
        logger.error("Param '%s': storage_layout axes is empty or invalid", param_name)
        return None
    flat_shape = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int):
            logger.error(
                "Param '%s': storage_layout requires flat int logical shape, got %s",
                param_name, shape)
            return None
        flat_shape.append(dim)
    env = {f"s{idx}": dim for idx, dim in enumerate(flat_shape)}
    if transposed is not None:
        env["t"] = 1 if transposed else 0
    result = []
    for axis_expr in exprs:
        if not isinstance(axis_expr, str):
            logger.error(
                "Param '%s': storage_layout axis %r is not a string expression",
                param_name, axis_expr)
            return None
        try:
            tree = ast.parse(axis_expr, mode="eval")
            value = _eval_storage_node(tree.body, env, param_name)
        except (SyntaxError, ValueError, ZeroDivisionError, TypeError, RecursionError) as exc:
            logger.error(
                "Param '%s': storage_layout axis %r eval rejected: %s",
                param_name, axis_expr, exc)
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            logger.error(
                "Param '%s': storage_layout axis %r result %s is not a positive int",
                param_name, axis_expr, value)
            return None
        result.append(value)
    return result


# ==================== value_expr 安全求值（标量派生通用通道） ====================

_VALUE_EVAL_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
}
_VALUE_EVAL_FUNCS = {"sqrt": math.sqrt, "abs": abs}


def _eval_value_node(node, env):
    """value_expr 白名单求值：数值常量/标量名/tensor.axis/tensor.shape[i]/
    算术/sqrt()，其余一律 ValueError，绝不执行任意代码。"""
    if isinstance(node, ast.Expression):
        return _eval_value_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"constant {node.value!r} not numeric")
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"unknown variable '{node.id}'")
        return env[node.id]
    if isinstance(node, ast.Attribute):
        if not isinstance(node.value, ast.Name) or node.value.id not in env:
            raise ValueError("attribute base must be a known tensor")
        obj = env[node.value.id]
        if not isinstance(obj, dict):
            raise ValueError(f"'{node.value.id}' is not a tensor")
        if node.attr == "shape":
            return list(obj.get("shape") or [])
        axes = obj.get("axis") or {}
        if node.attr not in axes:
            raise ValueError(f"tensor '{node.value.id}' has no axis '{node.attr}'")
        return axes[node.attr]
    if isinstance(node, ast.Subscript):
        base = _eval_value_node(node.value, env)
        idx = _eval_value_node(node.slice, env)
        if not isinstance(base, list):
            raise ValueError("subscript requires a list (tensor.shape[i])")
        return base[int(idx)]
    if isinstance(node, ast.BinOp) and type(node.op) in _VALUE_EVAL_BINOPS:
        return _VALUE_EVAL_BINOPS[type(node.op)](
            _eval_value_node(node.left, env), _eval_value_node(node.right, env))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_value_node(node.operand, env)
        return -val if isinstance(node.op, ast.USub) else val
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _VALUE_EVAL_FUNCS.get(node.func.id)
        if fn is None or len(node.args) != 1:
            raise ValueError(f"function '{node.func.id}' not allowed")
        return fn(_eval_value_node(node.args[0], env))
    raise ValueError(f"node {type(node).__name__} not allowed in value_expr")


def eval_value_expr(expr, env):
    """标量派生通用求值（白名单 AST）。

    env: ``tensor名 -> {"axis": {轴名: 值}, "shape": [..]}``，标量名 -> 数值。
    非白名单节点/求值错误抛 ValueError，由调用方捕获后放弃（不写入）。
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("value_expr must be a non-empty string")
    return _eval_value_node(ast.parse(expr, mode="eval"), env)