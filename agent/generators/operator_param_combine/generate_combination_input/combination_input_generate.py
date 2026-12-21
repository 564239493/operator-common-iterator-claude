from __future__ import annotations
import ast
import copy
import itertools
import json
import os
import re
from typing import List, Dict, Any, Set, Tuple, TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from agent.generators import OperatorRule, ParamAttributes

from agent.generators.common_model_definition import InterParamConstraint, InterConstraintsRuleType

from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor
from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import (DataMatchMap, GlobalConfig, ParamModelConfig,
                                                       length_candidate_max, length_derive_enabled)
from agent.generators.operator_param_combine.combination_result_generator.constraint.ast_parser import ConstraintParser
from agent.generators.operator_param_combine.combination_result_generator.constraint.evaluator import ConstraintEvaluator
from agent.generators.operator_param_combine.generate_combination_input.combination_constraint_generate import \
    CombinationConstraintGenerate

logger = LazyLogger()

_NO_DEFAULT = object()


class CombinationInputDataModel(BaseModel):
    dtype: List[str]
    range_value: List[Any]
    is_present: List[bool]
    length: List[int] = []
    dimension: List[int] = []
    shape_property: List[str] = []
    format: List[str] = []


class CombinationInputGenerate:
    def __init__(self, operator_rule_data: OperatorRule, case_num: int = 1, json_save_path: str = None,
                 dim_axes_profile=None, dim_axes_scene=None, atk_coverage_sampler=None):
        self.operator_rule_data = operator_rule_data
        self.case_num = case_num
        self.choose_dtype_map_combination = None
        self.choose_format_map_combination = None
        self.json_save_path = json_save_path
        self.dim_axes_profile = dim_axes_profile
        self.dim_axes_scene = dim_axes_scene
        self.atk_coverage_sampler = atk_coverage_sampler
        # ATK 覆盖规则 12 的固定取值（profile_name → range_values/outlier_values），
        # 在 generate_range_value_property_by_dtype 阶段写入，
        # 在 case_generate.py 阶段读取注入 InputCaseConfig。
        self.atk_coverage_fixed_values: Dict[str, Dict[str, Any]] = {}
        self.constraint_generate = CombinationConstraintGenerate(operator_rule_data)

    @staticmethod
    def get_default_range_by_dtype(data_type: str, dtype: str, int_tensor_data_profile, float_tensor_data_profile):
        dtype_value = DataHandleUtil.data_dtype_map(data_type, dtype)
        if dtype_value is None:
            logger.warning(
                f"Get default range value profile failed, dtype : '{dtype}' is not in dtype map, range model is None")
            return [None]
        if dtype_value in ParamModelConfig.FLOAT_DTYPE:
            range_value_profiles = float_tensor_data_profile
        elif dtype_value in ParamModelConfig.INT_DTYPE:
            range_value_profiles = int_tensor_data_profile
        elif dtype_value in ParamModelConfig.BOOL_DTYPE:
            range_value_profiles = ParamModelConfig.BOOL_DATA_PROFILE
        else:
            logger.warning(
                f"Get default range value profile failed, dtype : '{dtype}' is not float / int / bool, range model is None")
            range_value_profiles = [None]
        return range_value_profiles

    @staticmethod
    def get_range_model_by_range(data_type: str, dtype: str, low: int = None, high: int = None):
        """
        如果无法根据allowed_value确定数据range模型，就根据数据类型选择默认模型，如果没有任何一项匹配上，则返回None
        :param data_type: 参数类型
        :param dtype: 数据类型
        :param low : 范围值的下界
        :param high: 范围值的上界
        :return: 返回值
        """
        if low is None and high is None:
            int_tensor_data_profile = ParamModelConfig.INT_TENSOR_DATA_PROFILE
            float_tensor_data_profile = ParamModelConfig.FLOAT_TENSOR_DATA_PROFILE
        elif low > 0:
            int_tensor_data_profile = ParamModelConfig.INT_POS_DATA_PROFILE
            float_tensor_data_profile = ParamModelConfig.FLOAT_POS_TENSOR_DATA_PROFILE
        elif high < 0:
            int_tensor_data_profile = ParamModelConfig.INT_NEG_DATA_PROFILE
            float_tensor_data_profile = ParamModelConfig.FLOAT_NEG_TENSOR_DATA_PROFILE
        else:
            int_tensor_data_profile = ParamModelConfig.INT_TENSOR_DATA_PROFILE
            float_tensor_data_profile = ParamModelConfig.FLOAT_TENSOR_DATA_PROFILE
        range_value_profiles = CombinationInputGenerate.get_default_range_by_dtype(data_type, dtype,
                                                                                   int_tensor_data_profile,
                                                                                   float_tensor_data_profile)
        return range_value_profiles

    def get_param_attribute(self, param_name: str) -> ParamAttributes | None:
        """
        根据参数名称获取参数的属性数据，需要再input以及output中都搜索
        Args:
            param_name: 参数名称
        Returns: 参数属性数据或None，如果input和output中都不存在则返回None
        """
        param_attribute = self.operator_rule_data.inputs.get(param_name)
        if param_attribute is None:
            logger.warning(f"Param : '{param_name}' not in operator input")
            param_attribute = self.operator_rule_data.outputs.get(param_name)
        if param_attribute is None:
            logger.error(f"Param : '{param_name}' not in operator input and output")
        return param_attribute

    def get_length_property(self, param_name: str) -> List[int] | None:
        """
        生成数组参数的length属性
        :param param_name: 参数名称
        :return: 参数的length值
        """
        logger.debug(f"Start generate parameter length, "
                     f"operator name: '{self.operator_rule_data.operator_name}', param name: '{param_name}'")
        # ATK 覆盖规则 14：长度域 1..128 均匀划分为 8 个等价类，等权抽样（ATK 流程）。
        # 文档约束优先：
        #   - array_length 声明为离散枚举（int 值）→ 走原逻辑（文档值优先，PICT 等权组合）
        #   - array_length 声明为区间且跨度 ≥ 一个档位宽 → 8 档按区间夹取
        #   - 区间窄于一个档位 → 走原逻辑（{lo,mid,hi} 保多样性）
        #   - 无声明 → 全量 8 档
        if self.atk_coverage_sampler is not None:
            param_attribute = self.get_param_attribute(param_name)
            length_items = None
            if param_attribute is not None:
                length_value, _ = DataHandleUtil.get_relevant_attribute_value(
                    param_name, param_attribute.array_length, "array_length")
                length_items = length_value or []
            has_discrete = any(isinstance(item, int) for item in length_items)
            has_range = any(isinstance(item, list) and len(item) >= 2 for item in length_items)
            if not length_items:
                # 无声明 → 全量 8 档
                length = self.atk_coverage_sampler.sample_list_length(None)
                if length is not None:
                    logger.debug(
                        f"ATK coverage list_length sampled, operator name : '{self.operator_rule_data.operator_name}', "
                        f"param name : '{param_name}', length : '{length}'")
                    return [length]
            elif has_range and not has_discrete:
                # 区间声明 → 跨度够一个档位才 8 档夹取；窄区间回退原逻辑
                range_item = next(item for item in length_items
                                  if isinstance(item, list) and len(item) >= 2)
                clo, chi = range_item[0], range_item[1]
                if chi - clo >= 16:
                    length = self.atk_coverage_sampler.sample_list_length((clo, chi))
                    if length is not None:
                        logger.debug(
                            f"ATK coverage list_length sampled, operator name : '{self.operator_rule_data.operator_name}', "
                            f"param name : '{param_name}', length : '{length}', constraint : '[{clo},{chi}]'")
                        return [length]
                # 窄区间 → 落回原逻辑
            # 离散枚举声明 或 窄区间 → 原逻辑（文档值优先）
        param_attribute = self.get_param_attribute(param_name)
        if param_attribute is None:
            return None
        length_value, _ = DataHandleUtil.get_relevant_attribute_value(param_name, param_attribute.array_length,
                                                                      "array_length")
        if length_value is None:
            # 文档没写长度：这里先不建 length 列，后面交给 _derive_length_candidates 按约束推。
            # 能推出来的用推出来的长度，推不出来的留空，由求解阶段决定长度。
            # 不再直接当成长度 1，否则遇到 len(x) == 12 这类约束会直接无解。
            logger.info(f"param '{param_name}' array_length not declared, length left open")
            return None
        length_valid_data = set()
        for length in length_value:
            if isinstance(length, list) and len(length) < 2:
                logger.warning(f"Array length data invalid, length should be 2 : '{length}'")
                continue
            if isinstance(length, list):
                # 数组数据的长度，无法枚举的按照最大值，最小值，中间值等价划分
                length_valid_data.add(length[0])
                length_valid_data.add(length[1])
                length_valid_data.add((length[0] + length[1]) // 2)
            elif isinstance(length, int):
                length_valid_data.add(length)
            else:
                logger.warning(f"Array length data invalid, length should be list or int : '{length}'")
        length_valid_data = list(length_valid_data)
        if not length_valid_data:
            logger.info(f"param '{param_name}' array_length has no valid value, length left open")
            return None

        logger.debug(f"End generate parameter length, "
                     f"operator name : '{self.operator_rule_data.operator_name}', param name : '{param_name}', "
                     f"length value : '{length_valid_data}'")
        return length_valid_data

    # 组合阶段求值器能处理的语法节点。约束里如果出现下标、推导式、Lambda 等这里没有的写法，
    # 说明组合阶段本来就判不了，不拿这条约束来推导长度。
    _LENGTH_EVAL_NODES = frozenset({
        ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.Compare, ast.Eq, ast.NotEq, ast.Gt, ast.GtE,
        ast.Lt, ast.LtE, ast.In, ast.NotIn, ast.Call, ast.Name, ast.Attribute, ast.Constant, ast.List,
        ast.Tuple, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.IfExp, ast.Load,
    })

    @staticmethod
    def _length_column_available(column: Tuple[str, str], parameters: Dict[str, Dict[str, List[Any]]],
                                 candidate_set: Set[str]) -> bool:
        """判断约束里用到的列能不能参与试算：其他未声明长度的列表按 1..N 试长度，其余列必须已有候选值。"""
        param, attr = column
        if param not in parameters:
            return False
        if attr == "length" and param in candidate_set:
            return True
        return bool(parameters[param].get(attr))

    @staticmethod
    def _length_constraint_holds(evaluator: ConstraintEvaluator, tree: ast.Expression, context: Dict[str, Any]) -> bool:
        """只有求值结果明确为 True 才算满足；判不了或求值报错都按不满足处理。"""
        try:
            evaluator.context = context
            return evaluator.visit(tree.body) is True
        except Exception:  # noqa: BLE001
            return False

    def _derive_length_candidates(self, parameters: Dict[str, Dict[str, List[Any]]],
                                  param_type_dict: Dict[str, str]) -> None:
        """按约束给“没有声明 array_length”的列表参数推导可以取的长度，并写回 parameters。

        做法：对每个候选长度 1..N，尝试相关列的各种取值组合；只要能找到一组取值，让所有提到
        这个参数长度的约束都成立，就认为这个长度可行。下面几种情况不建 length 列，留给求解阶段：
        一个可行长度都没有、或者相关列取值组合太多（超过 GlobalConfig.LENGTH_WITNESS_COMBO_MAX）。
        如果 1..N 全部可行，说明约束其实没有限制长度：
        - 必选、且没有和其他列表长度关联的参数，退回以前的默认长度 1（保留 length 列，
          后面的约束处理才能继续把 len(p) 改写成 p.length 来过滤组合行）；
        - 可选参数（缺席分支总是成立）和与其他列表长度有关联的参数，保留全部候选；
          否则会漏掉“参数出现且长度为某值”的组合。

        必须在 check_constraint_expr 之前调用：只有先有了 length 列，后面的约束处理才会把
        len(p) 改写成 p.length 并把这条约束保留在组合阶段。
        """
        if not length_derive_enabled():
            return
        max_length = length_candidate_max()
        candidates = [name for name, attrs in parameters.items()
                      if param_type_dict.get(name) in ParamModelConfig.LIST_ATK_TYPE and not attrs.get("length")]
        if not candidates:
            return
        candidate_set = set(candidates)
        param_names = list(parameters.keys())
        parser = ConstraintParser(param_names)
        evaluator = ConstraintEvaluator()
        relevant: Dict[str, List[Tuple[ast.Expression, Set[Tuple[str, str]]]]] = {name: [] for name in candidates}
        for constraint in self.operator_rule_data.constraints_in_parameters:
            expr = getattr(constraint, "expr", None)
            if not isinstance(expr, str) or not expr.strip() or expr.lstrip().startswith("# TODO:"):
                continue
            # 复用组合阶段约束处理的公共步骤：len(p) -> p.length（只改列表参数）、
            # len(p.shape) -> p.dimension。这里传 valid_factor_refs=None，因为长度列正是这一步要建的。
            # 和后面 check_constraint_expr 唯一的区别：那边会对表达不了的子句做拆分降级，这里整条不用。
            text = CombinationConstraintGenerate.preprocess_constraint_expr(
                expr, param_names, param_type_dict, parameters)
            text = CombinationConstraintGenerate.replace_shape_len_to_dimension(text)
            mentioned = [name for name in candidates
                         if re.search(r"(?<![\w.])%s\.length\b" % re.escape(name), text)]
            if not mentioned:
                continue
            try:
                tree = parser.parse(text)
            except Exception as exc:  # noqa: BLE001 解析不了的约束不参与推导
                logger.debug("length derive: skip unparsable constraint '%s': %s", expr[:80], exc)
                continue
            if not {type(node) for node in ast.walk(tree)} <= self._LENGTH_EVAL_NODES:
                continue
            columns = {(node.value.id, node.attr) for node in ast.walk(tree)
                       if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)}
            for name in mentioned:
                relevant[name].append((tree, columns))

        for name in candidates:
            usable = [(tree, columns) for tree, columns in relevant[name]
                      if all(self._length_column_available(column, parameters, candidate_set) for column in columns)]
            if not usable:
                continue
            space: Dict[Tuple[str, str], List[Any]] = {}
            for _, columns in usable:
                for column in columns:
                    if column in space or column == (name, "length"):
                        continue
                    param, attr = column
                    if attr == "length" and param in candidate_set:
                        space[column] = list(range(1, max_length + 1))
                    else:
                        space[column] = list(parameters[param][attr])
            combinations = 1
            for values in space.values():
                combinations *= len(values)
            if combinations * max_length > GlobalConfig.LENGTH_WITNESS_COMBO_MAX:
                logger.info("length derive: skip '%s', %d witness combinations exceed the limit %d",
                            name, combinations * max_length, GlobalConfig.LENGTH_WITNESS_COMBO_MAX)
                continue
            referenced = {param for _, columns in usable for param, _ in columns}
            feasible = []
            for length in range(1, max_length + 1):
                for assignment in itertools.product(*[space[column] for column in space]):
                    context = {param: dict(parameters[param]) for param in referenced}
                    for (param, attr), value in zip(space, assignment):
                        context[param][attr] = value
                    context[name]["length"] = length
                    if all(self._length_constraint_holds(evaluator, tree, context) for tree, _ in usable):
                        feasible.append(length)
                        break
            optional = False in (parameters[name].get("is_present") or [])
            # 如果约束里还引用了别的列表参数的长度，就不能退回默认长度 1：
            # 别的参数可能已经被收窄成别的值，退回 1 会让组合行全被过滤掉
            # （aclnnForeachAddScalarList 就是这样：x 收窄为 2，scalars 退回 1 后一行不剩）。
            linked = any(column[1] == "length" and column[0] != name
                         for _, columns in usable for column in columns)
            if feasible and (len(feasible) < max_length or optional or linked):
                parameters[name]["length"] = feasible
                logger.info("length derive: '%s' candidates %s (from constraints)", name, feasible)
            elif feasible:
                # 必选、没有和其他列表长度关联、而且 1..N 都可行：说明约束其实没有限制长度
                # （长度只出现在加减运算里，比如 aclnnAmin 的 len(out.shape) == len(self.shape) - len(dim)）。
                # 这里退回以前的默认长度 1：保留 length 列，后面的约束处理才能把 len(p) 改写成 p.length
                # 并在组合阶段过滤行。不建列的话所有行都要交给 Z3，实测 aclnnAmin 从 146 秒涨到 718 秒。
                # 求解阶段仍按“长度未固定”处理，约束要求更大的长度时由 Z3 求出来。
                parameters[name]["length"] = [ParamModelConfig.DEFAULT_LIST_LENGTH]
                logger.info("length derive: '%s' not narrowed by constraints (1..%d all feasible), "
                            "fall back to default length %d", name, max_length,
                            ParamModelConfig.DEFAULT_LIST_LENGTH)
            else:
                logger.info("length derive: no feasible length within 1..%d for '%s', length left open",
                            max_length, name)

    def _ndim_coupled_with_other_params(self, param_name) -> bool:
        """规则 5 门控：该参数的 dimension 是否出现在跨参数 shape 约束里。

        如 len(out.shape) >= len(x.shape) 会在 PICT 层翻译为
        out_dimension >= x_dimension ——两参数的 dimension 都被跨参数引用。
        这类参数的 ndim 不能被 v2 单值钉死（单值会砍掉 PICT 组合空间，
        恒假断言 → over_constrained 0 组合，2026-12-18 ForeachMaximumScalarV2
        实证：x_dimension=4、out_dimension=2 违反 >= 关系整轮失败）。
        只识别"单条表达式同时提及两个及以上参数的 shape/len/dimension"；
        单参数自约束（如 x.shape[1]%16==0）不影响组合空间，不在此列。
        """
        try:
            constraints = self.operator_rule_data.constraints_in_parameters or []
            param_pat = re.compile(r"(?<![\w.])%s\s*\.\s*shape\b|(?<![\w.])len\s*\(\s*%s\s*\.\s*shape\s*\)"
                                   % (re.escape(param_name), re.escape(param_name)))
            for constraint in constraints:
                expr = getattr(constraint, "expr", None)
                if not isinstance(expr, str) or not expr.strip():
                    continue
                if not param_pat.search(expr):
                    continue
                # 该参数 shape 被提及；再看表达式是否还提及其它参数的 shape/len
                other_pat = re.compile(
                    r"(?<![\w.])(?P<p>[A-Za-z_]\w*)\s*\.\s*shape\b|len\s*\(\s*(?P<q>[A-Za-z_]\w*)\s*\.\s*shape\s*\)")
                for match in other_pat.finditer(expr):
                    for name in (match.group("p"), match.group("q")):
                        if name and name != param_name:
                            return True
            return False
        except Exception:
            return False

    def generate_dimension_property(self, param_name) -> List[int] | None:
        """
        生成参数的shape属性包含的数据全集，用于构建combination，包含shape的维度以及生成其中取值的模型名称：
        Has_Large_Size，Has_Size_1，Has_Odd_Size，Typical
        :return: shape所有属性取值
        """
        logger.debug(
            f"Start generate parameter shape property, "
            f"operator name : '{self.operator_rule_data.operator_name}', param name : '{param_name}'")
        # ATK 覆盖规则 5：在参数声明的 ndim 域内按权重比例抽样（ATK 流程，dim_axes 为 None 时生效）。
        # 权重表 5/20/20/20/20/1/1/1 是全量参考比例；参数域是子集时（如 [5,6]）
        # 按子集内权重比例划分（20:1），不是对全量 1..8 抽样。
        # 跨参数 shape 约束参与的参数除外：其 dimension 会被 PICT 翻成跨参数断言
        # （out_dimension >= x_dimension），单值钉死会砍掉组合空间 → over_constrained；
        # 这类参数退回声明域/默认域等权组合，交 PICT+Z3 联合求解。
        if (self.atk_coverage_sampler is not None and self.dim_axes_profile is None
                and not self._ndim_coupled_with_other_params(param_name)):
            declared_dims = None
            param_attribute = self.get_param_attribute(param_name)
            if param_attribute is not None:
                dim_value, _ = DataHandleUtil.get_relevant_attribute_value(
                    param_name, param_attribute.dimensions, "dimensions")
                if dim_value:
                    declared_dims = dim_value
            ndim = self.atk_coverage_sampler.sample_ndim(declared_dims)
            if ndim is not None:
                logger.debug(
                    f"ATK coverage ndim sampled, operator name : '{self.operator_rule_data.operator_name}', "
                    f"param name : '{param_name}', declared domain : '{declared_dims}', ndim : '{ndim}'")
                return [ndim]
        param_attribute = self.get_param_attribute(param_name)
        if param_attribute is None:
            return None
        dim_value, _ = DataHandleUtil.get_relevant_attribute_value(param_name, param_attribute.dimensions, "dimensions")
        if dim_value is None:
            dim_count = ParamModelConfig.DEFAULT_TENSOR_SHAPE_SET
        else:
            dim_count = dim_value
        logger.debug(
            f"End generate parameter shape property, operator name : '{self.operator_rule_data.operator_name}', "
            f"param name : '{param_name}', dim count : '{dim_count}'")
        return dim_count

    def generate_shape_property(self, param_name) -> List[str] | None:
        """
        生成参数的shape描述属性，包含shape的维度以及生成其中取值的模型名称：Has_Large_Size，Has_Size_1，Has_Odd_Size，Typical
        :return: shape属性取值，dim_count, dim_value_profile
        """
        logger.debug(
            f"Start generate parameter shape property, "
            f"operator name : '{self.operator_rule_data.operator_name}', param name : '{param_name}'")
        if self.dim_axes_profile is not None and self.dim_axes_scene is not None:
            shape_value_profile = ["Profile"]
        else:
            shape_value_profile = ParamModelConfig.DIM_VALUE_PROFILE_LIST
        logger.debug(
            f"End generate parameter shape property, operator name : '{self.operator_rule_data.operator_name}', "
            f"param name : '{param_name}', shape property : '{shape_value_profile}'")
        return shape_value_profile

    def generate_dtype_property(self, param_name: str) -> List[str] | None:
        """
        选择参数的数据类型,如果dtype_map不为空，则在dtype_map中选择一组数据类型作为参数的数据类型，
        否则从parameter_constraints的合法值随机选择
        :param param_name: 参数名称
        :return: 数据类型
        """
        logger.debug(
            f"Start generate dtype property,"
            f"operator name : '{self.operator_rule_data.operator_name}',param name : '{param_name}'")
        param_attribute = self.get_param_attribute(param_name)
        if param_attribute is None:
            return None
        dtype_set, _ = DataHandleUtil.get_relevant_attribute_value(param_name, param_attribute.dtype, "dtype")
        if not dtype_set:
            logger.error(
                f"Generate dtype property, param name : '{param_name}', dtype set is empty, use default data dtype")
            return ParamModelConfig.DEFAULT_PARAM_DTYPE_SET
        valid_dtype_set = [each for each in dtype_set if each not in ParamModelConfig.UNSUPPORT_DTYPE]
        # 此处只需要将inputs中的dtype取值作为dtype值域,不能在dyupe_support_map中随机选择一组作为完整的值域
        logger.debug(
            f"End generate dtype property, "
            f"operator name: '{self.operator_rule_data.operator_name}', param name: '{param_name}', dtype: '{valid_dtype_set}'")
        return valid_dtype_set

    def generate_format_property(self, param_name: str) -> List[str] | None:
        """
        选择format,如果不format_support_description为空，则在format_support_description中选择一组数据类型作为参数的format，
        否则从parameter_constraints的合法值随机选择
        :param param_name: 参数名称
        :return: 数据类型
        """
        logger.debug(
            f"Start generate format property,"
            f"operator name : '{self.operator_rule_data.operator_name}',param name : '{param_name}'")
        param_attribute = self.get_param_attribute(param_name)
        if param_attribute is None:
            return None
        format_set, _ = DataHandleUtil.get_relevant_attribute_value(param_name, param_attribute.format, "format")
        if not format_set:
            logger.error(
                f"Generate format property, param name : '{param_name}', format set is empty or None")
            return None
        # 此处只需要将inputs中的dtype取值作为dtype值域,不能在dyupe_support_map中随机选择一组作为完整的值域
        logger.debug(
            f"End generate format property, "
            f"operator name: '{self.operator_rule_data.operator_name}', param name: '{param_name}', format: '{format_set}'")
        return format_set

    def generate_range_value_property_by_dtype(self, param_name: str, data_type: str, dtype: str) -> List[
                                                                                                         str | int | float | bool] | None:
        """
        生成参数的取值范围属性,检查parameter_constraint.allowed_values和parameter_constraint.not_allowed_values，
        1. 如果合法取值指定的固定取值，则设置为该值，如allowed_values = [0.01]
        2. 如果合法取值指定的是取值范围，则离散化为：[ min_val ], [ max_val ], [ mid_val ], [ near_min_val ],
        [ near_max_val ], Normal. (Also include NaN if the type is float)
        3. 如果未指定任何信息：则离散化为：(Float): PosNormal, NegNormal, Zero, NaN, PosInf, NegInf, SubNormal
        (Integer): Pos, Neg, Zero, Max, Min
        :param data_type: 参数类型
        :param param_name: 参数名称
        :param dtype: 数据类型
        :return: 数据取值模型名称或具体值
        """
        logger.debug(f"Start generate param range_value_property, "
                     f"operator name : '{self.operator_rule_data.operator_name}', param name : '{param_name}'...")
        param_attribute = self.get_param_attribute(param_name)
        if param_attribute is None:
            return None
        default_data_profile = CombinationInputGenerate.get_range_model_by_range(data_type, dtype)
        allowed_values, value_type = DataHandleUtil.get_relevant_attribute_value(param_name,
                                                                                 param_attribute.allowed_range_value,
                                                                                 "allowed_range_value")
        if allowed_values is None or len(allowed_values) == 0:
            dtype_value = DataHandleUtil.data_dtype_map(data_type, dtype)
            if dtype_value in ParamModelConfig.STRING_DTYPE:
                default_data_profile = ["None"]
            logger.debug(
                f"Generate range value property, param name : '{param_name}', allowed range value set is None or empty, "
                f"return default : {default_data_profile}")
            return default_data_profile

        if value_type == "enum":
            logger.debug(
                f"param : '{param_name}', range value type : '{value_type}', range value : '{allowed_values}'")
            return allowed_values

        valid_range_data = []
        for select_allowed_value in allowed_values:
            if isinstance(select_allowed_value, list):
                allowed_value_boundary = DataHandleUtil.get_range_data_boundary(dtype, data_type=data_type,
                                                                                range_data=select_allowed_value)
                if allowed_value_boundary is None:
                    logger.error(
                        f"Operator: '{self.operator_rule_data.operator_name}', param: '{param_name}', "
                        f"dtype : '{dtype}', range value: '{allowed_values}'. solve failed, "
                        f"use default data profile : {default_data_profile}")
                    continue
                low = select_allowed_value[0]
                high = select_allowed_value[1]
                # 小跨度整型区间直接物化为枚举值（如 [[0,2]] -> [0,1,2]），
                # 避免符号化后被 SHAPE_DIM_VALUES 替换丢失原区间语义（groupListType 案例，G-1）。
                inner_dtype = DataMatchMap.ACL_DTYPE_TRANSFER_SCALAR_MAP.get(dtype)
                if inner_dtype in ParamModelConfig.INT_DTYPE and isinstance(low, int) and isinstance(high, int) \
                        and 0 <= high - low <= ParamModelConfig._SMALL_RANGE_ENUM_MAX_SPAN:
                    valid_range_data.extend(range(low, high + 1))
                    logger.debug(
                        f"Small int range enumerated, param name : '{param_name}', "
                        f"range : [{low}, {high}] -> {list(range(low, high + 1))}")
                    continue
                range_value_profile_list = CombinationInputGenerate.get_range_model_by_range(data_type=data_type,
                                                                                             dtype=dtype, low=low,
                                                                                             high=high)
                logger.debug(
                    f"Get data profile by dtype, param name : '{param_name}', range value : '{select_allowed_value}', "
                    f"data profile list: {range_value_profile_list}")
                valid_range_data.extend(range_value_profile_list)
            elif isinstance(select_allowed_value, str) and ExpressionPreprocessor.validate_expression_without_bool(
                    str(select_allowed_value)):
                logger.debug(
                    f"Get data profile by str, param name : '{param_name}', range value : '{select_allowed_value}', "
                    f"data profile list: {select_allowed_value}")
                valid_range_data.append(select_allowed_value)
            elif isinstance(select_allowed_value, (int, float, bool)):
                logger.debug(
                    f"Get data profile by int/float/bool, param name : '{param_name}', range value : '{select_allowed_value}', "
                    f"data profile list: {select_allowed_value}")
                valid_range_data.append(select_allowed_value)
            else:
                logger.error(
                    f"Can't match allowed values, use default function, operator name : '{self.operator_rule_data.operator_name}', "
                    f"param name : '{param_name}', allowed_values : '{allowed_values}'")
        logger.debug(
            f"End generate range value property, operator name : '{self.operator_rule_data.operator_name}', "
            f"param name : '{param_name}', value profile : '{valid_range_data}'")
        return valid_range_data

    def generate_range_value_property(self, param_name, data_type: str, dtype_list):
        """
        选择每个数据类型关联的range_value
        Args:
            data_type: 参数类型
            param_name: 参数名称
            dtype_list: dtype_list
        Returns: 所有关联的data_profile
        """
        # ATK 覆盖规则 12：浮点 dtype 的 Tensor 参数按 8/16/24/32 权重抽 4 档之一。
        # 文档约束优先：参数声明了 allowed_range_value（enum/range）→ 走原逻辑，
        # 4 档分布只作用于"无取值声明"的浮点 Tensor（默认场景）。
        # 一条用例（PICT 组合）里同一参数的所有 dtype 共用同一档位，
        # 避免 fp16 走 uniform_small 而 fp32 走 normal 的不一致。
        if self.atk_coverage_sampler is not None and data_type in ParamModelConfig.TENSOR_ATK_TYPE:
            declared_range_values = None
            param_attribute = self.get_param_attribute(param_name)
            if param_attribute is not None:
                declared_range_values, _ = DataHandleUtil.get_relevant_attribute_value(
                    param_name, param_attribute.allowed_range_value, "allowed_range_value")
            if not declared_range_values:
                # 检查 dtype_list 是否全部是浮点类型
                all_float = all(
                    self.atk_coverage_sampler.is_float_dtype(
                        DataHandleUtil.data_dtype_map(data_type, d))
                    for d in dtype_list if d is not None
                ) if dtype_list else False
                if all_float and dtype_list:
                    # 用第一个 dtype 做抽样判定（所有浮点 dtype 共用同一档）
                    first_dtype = DataHandleUtil.data_dtype_map(data_type, dtype_list[0])
                    profile_name, fixed = self.atk_coverage_sampler.sample_range_distribution(first_dtype)
                    if profile_name is not None:
                        # 记录固定取值，case_generate 阶段读取注入 InputCaseConfig
                        self.atk_coverage_fixed_values[param_name] = fixed
                        logger.debug(
                            f"ATK coverage range_distribution sampled, operator : '{self.operator_rule_data.operator_name}', "
                            f"param : '{param_name}', profile : '{profile_name}', dtype_list : '{dtype_list}'")
                        return [profile_name]
            else:
                logger.debug(
                    f"ATK coverage rule12 skipped, param : '{param_name}' has declared "
                    f"allowed_range_value : '{declared_range_values}', use original logic")

        total_range_value_data = []
        for dtype_value in dtype_list:
            range_value_profile = self.generate_range_value_property_by_dtype(param_name, data_type=data_type,
                                                                              dtype=dtype_value)
            if range_value_profile is None:
                continue
            total_range_value_data.extend(range_value_profile)

        if total_range_value_data and self._is_non_tensor_int_symbolic(param_name, total_range_value_data):
            return ParamModelConfig.SHAPE_DIM_VALUES

        seen = set()
        deduped = []
        for item in total_range_value_data:
            # 去重键构造：list 需可哈希。扁平数值数组（如 tuningConfig 的 [256,0,-1]、
            # alltoAllAxes 的 [-2,-1]）tuple 化即可；嵌套 list（如 [[128,512],0,-1]）
            # 的 tuple 内含 list，哈希时才报 TypeError——用 hash() 探测，不可哈希则
            # 放弃去重直接保留（数量级小，重复无害），避免 'unhashable type: list'
            # 崩溃（2026-10-16 G-2 落地教训）。
            key = item
            if isinstance(item, list):
                candidate = tuple(item)
                try:
                    hash(candidate)
                    key = candidate
                except TypeError:
                    key = None
            if key is None or key not in seen:
                if key is not None:
                    seen.add(key)
                deduped.append(item)
        return deduped

    def _is_non_tensor_int_symbolic(self, param_name: str, values: List) -> bool:
        """
        判断参数是不是int类型的非Tensor参数，一般为非算子参数，如BS，K，用于辅助表示Tensor的shape中某个维度
        Args:
            param_name: 参数名
            values: 当前已有的此参数的取值，如果没有range_value，按照默认的值填充：SHAPE_DIM_VALUES

        Returns:

        """
        param_attribute = self.get_param_attribute(param_name)
        if param_attribute is None:
            return False
        param_type_ori, _ = DataHandleUtil.get_relevant_attribute_value(
            param_name, param_attribute.type, "type"
        )
        param_type = DataMatchMap.ACL_TYPE_TRANSFER_ATK_MAP.get(
            param_type_ori, ParamModelConfig.DEFAULT_ATK_TYPE
        )
        if param_type in ParamModelConfig.TENSOR_ATK_TYPE:
            return False
        return bool(values) and all(v in ParamModelConfig.INT_TENSOR_DATA_PROFILE for v in values)

    def generate_is_present_property(self, param_name):
        """
        确定参数是否为必选，如果是必选，则is_present为[True]，否则为[True,False]
        Args:
            param_name: 参数名称
        Returns: List
        """
        logger.debug(
            f"Start generate is present property,"
            f"operator name : '{self.operator_rule_data.operator_name}',param name : '{param_name}'")
        param_attribute = self.get_param_attribute(param_name)
        if param_attribute is None:
            return None
        is_optional_set, _ = DataHandleUtil.get_relevant_attribute_value(param_name, param_attribute.is_optional,
                                                                         "is_optional")
        if is_optional_set is None:
            logger.error(
                f"Generate 'is present' property, param name : '{param_name}', is present set is empty or None")
            return None

        if is_optional_set:
            is_present_set = [True, False]
        else:
            is_present_set = [True]
        logger.debug(
            f"End generate is present property, operator name : '{self.operator_rule_data.operator_name}', "
            f"param name : '{param_name}', is optional : '{is_optional_set}', is present set : '{is_present_set}'")
        return is_present_set

    def _resolve_scalar_default(self, param_name, input_attribute, range_value_profile):
        """解析可选标量默认值：优先 constraints.default_value 字段，其次 allowed_range 单值回退。"""
        raw = getattr(input_attribute, "default_value", None)
        if raw is not None:
            try:
                val, _ = DataHandleUtil.get_relevant_attribute_value(param_name, raw, "default_value")
            except Exception:
                val = None
            if not (val is None or val == "" or val == "N/A" or val == [] or val == {}):
                return val
        if isinstance(range_value_profile, list) and len(range_value_profile) == 1:
            only = range_value_profile[0]
            if only is not None:
                return only
        return _NO_DEFAULT

    @staticmethod
    def _same_scalar(left, right) -> bool:
        """类型敏感的标量相等（避免 Python ``False == 0`` 把 bool/int 混为一谈）。"""
        return type(left) is type(right) and left == right

    def _fallback_scalar_default(self, dtype_norm, range_value_profile):
        """可选标量缺 default_value 时的兜底默认值（保证"不传"也带合法显式值）。

        - 有候选域且 dtype 零值（int→0 / bool→False / float→0.0 / string→""）
          在域内：取零值；
        - 有候选域但零值不在域内：取域内第一个标量候选，避免写出非法值；
        - 无候选域：按 dtype 取零值。
        """
        candidates = [
            value for value in (range_value_profile or [])
            if not isinstance(value, (list, dict, tuple, set))
        ]
        dtype_text = str(dtype_norm or "").lower()
        if dtype_text in ParamModelConfig.BOOL_DTYPE:
            zero = False
        elif dtype_text in ParamModelConfig.INT_DTYPE:
            zero = 0
        elif dtype_text in ParamModelConfig.FLOAT_DTYPE:
            zero = 0.0
        elif dtype_text in ParamModelConfig.STRING_DTYPE:
            zero = ""
        else:
            zero = 0
        if not candidates:
            return zero
        if any(self._same_scalar(candidate, zero) for candidate in candidates):
            return zero
        return candidates[0]

    @staticmethod
    def _split_composite_layout(layout_key: str, param_count: int) -> List[str]:
        """按 layout_params 顺序把复合布局键拆成各参数对应的布局段。"""
        text = str(layout_key)
        if param_count <= 1:
            return [text]
        segments = text.split("_")
        head = segments[: param_count - 1]
        tail = "_".join(segments[param_count - 1:])
        return head + [tail]

    def _narrow_layout_values(self, param_name, layout_param_names, range_value_profile):
        """按 dim_axes 场景已配置的 layouts 收窄 layout 参数取值域。

        单 layout 参数（layout_param）：layouts 键即该参数取值（如 BSND/TND）。
        多 layout 参数（layout_params）：layouts 键为按声明顺序拼接的组合键（如
        TND_PA_BBND），取对应位置分段作为该参数的合法取值；组合级配对合法性由
        生成组合按场景 layouts 键过滤（见 batch_case_generate）。
        """
        layouts = self.dim_axes_scene.layouts
        count = len(layout_param_names)
        if count <= 1:
            valid_values = list(layouts.keys())
        else:
            idx = layout_param_names.index(param_name)
            valid_values = []
            for layout_key in layouts:
                segments = self._split_composite_layout(layout_key, count)
                if idx < len(segments) and segments[idx] not in valid_values:
                    valid_values.append(segments[idx])
        raw_values = (
            range_value_profile
            if isinstance(range_value_profile, (list, tuple))
            else ([range_value_profile] if range_value_profile is not None else [])
        )
        candidates = [value for value in raw_values if value in valid_values]
        return candidates or valid_values

    def generate_combination_input_data(self):
        """
        获取组合覆盖算法需要输入数据
        Returns: dict/json
        """
        combination_input_data = {}
        parameters = {}
        all_param_info = copy.deepcopy(self.operator_rule_data.inputs)
        all_param_info.update(self.operator_rule_data.outputs)
        valid_expr_list = []
        param_type_dict = {}
        for param_name, input_attribute in all_param_info.items():
            param_type_ori, _ = DataHandleUtil.get_relevant_attribute_value(param_name,
                                                                            input_attribute.type, "type")
            param_type = DataMatchMap.ACL_TYPE_TRANSFER_ATK_MAP.get(param_type_ori,
                                                                    ParamModelConfig.DEFAULT_ATK_TYPE)
            param_dtype = self.generate_dtype_property(param_name)
            if param_dtype is None:
                continue
            param_type_dict[param_name] = param_type
            range_value_profile = self.generate_range_value_property(param_name, param_type, param_dtype)

            if self.dim_axes_scene is not None:
                layout_param_names = self.dim_axes_scene.effective_layout_params
                if param_name in layout_param_names:
                    range_value_profile = self._narrow_layout_values(
                        param_name, layout_param_names, range_value_profile)

            # 可选标量默认值：即使选择"不传"也强制以默认值写入用例（避免下游把缺席当 None）。
            is_optional_val, _ = DataHandleUtil.get_relevant_attribute_value(
                param_name, input_attribute.is_optional, "is_optional")
            is_scalar_param = param_type not in ParamModelConfig.TENSOR_ATK_TYPE
            # 单个标量（aclScalar/torch 标量 attr）——不含 aclIntArray/aclScalarList 这类列表。
            is_single_scalar = param_type in ParamModelConfig.SCALAR_ATK_TYPE
            dtype_head = param_dtype[0] if isinstance(param_dtype, list) and param_dtype else param_dtype
            dtype_norm = DataHandleUtil.data_dtype_map(param_type, dtype_head) if dtype_head else None
            default_value = self._resolve_scalar_default(param_name, input_attribute, range_value_profile)
            # 非必传的单个标量不能"缺席"：缺 default_value 时补 dtype 零值兜底，
            # 保证 cases.json 里一定有该标量且带显式值（下游 TTK 调用不接受 None）。
            if bool(is_optional_val) and is_single_scalar and default_value is _NO_DEFAULT:
                default_value = self._fallback_scalar_default(dtype_norm, range_value_profile)
            force_default_present = False
            if bool(is_optional_val) and is_scalar_param and default_value is not _NO_DEFAULT:
                # 有显式 allowed_range（enum/range，多取值）→ 把默认值并入原取值域，
                # 既保证"不传时带默认值"，又保留其它合法取值（如 mask_mode 的 3、
                # return_softmax_lse 的 True）的覆盖；无显式域（只有默认值）→ 收成默认值。
                # 同时剔除 None 候选，确保强制 present 时不会生成"present 但值为 None"的行。
                allowed_vals, _vt = DataHandleUtil.get_relevant_attribute_value(
                    param_name, input_attribute.allowed_range_value, "allowed_range_value")
                if allowed_vals and isinstance(range_value_profile, list):
                    merged = [value for value in range_value_profile if value is not None]
                    if not any(self._same_scalar(value, default_value) for value in merged):
                        merged.append(default_value)
                    range_value_profile = merged or [default_value]
                else:
                    range_value_profile = [default_value]
                force_default_present = True
            # layout/格式等结构性 string 参数必须始终携带（否则用例缺 layout、shape/约束对不上），
            # 仅强制 present、不改其取值域。
            force_structure_present = is_scalar_param and ("layout" in param_name.lower())
            force_present = force_default_present or force_structure_present

            is_range_value_all_none = len(range_value_profile) > 0 and all(x is None for x in range_value_profile)

            # 如果某个参数可取值范围只有None，则该参数不参与组合以及后续用例生成，即生成的用例中没有该参数
            if is_range_value_all_none:
                logger.debug(
                    f"In combination input data generate, operator : '{self.operator_rule_data.operator_name}', "
                    f"param : '{param_name}', range value only has None")
                continue

            is_present = [True] if force_present else self.generate_is_present_property(param_name)
            if is_present is None:
                continue
            input_data = CombinationInputDataModel(dtype=param_dtype, range_value=range_value_profile,
                                                   is_present=is_present)
            range_value_expr = CombinationConstraintGenerate.get_param_range_value_expr(param_name=param_name,
                                                                                        param_type=param_type,
                                                                                        dtype_list=param_dtype,
                                                                                        range_value_profile=range_value_profile)
            if range_value_expr is not None:
                valid_expr_list.append(range_value_expr)
            if param_type in ParamModelConfig.TENSOR_ATK_TYPE:
                if self.dim_axes_scene is not None:
                    rank_options = self.dim_axes_scene.rank_options(param_name)
                    dimension = rank_options or self.generate_dimension_property(param_name)
                else:
                    dimension = self.generate_dimension_property(param_name)
                if dimension is not None:
                    input_data.dimension = dimension
                shape_property = self.generate_shape_property(param_name)
                if shape_property is not None:
                    input_data.shape_property = shape_property
                format_property = self.generate_format_property(param_name)
                if format_property is not None:
                    input_data.format = format_property
            if param_type in ParamModelConfig.LIST_ATK_TYPE:
                length_property = self.get_length_property(param_name)
                if length_property is not None:
                    input_data.length = length_property
            parameters[param_name] = input_data.model_dump()
        combination_input_data["parameters"] = parameters
        self.constraint_generate.propagate_constraint_values(parameters, param_type_dict)
        # 没有声明长度的列表参数：先按约束推导可行长度，这样后面的约束处理才能把 len(p)
        # 改写成 p.length 并保留约束参与组合。
        self._derive_length_candidates(parameters, param_type_dict)
        valid_expr_list.extend(
            self.constraint_generate.check_constraint_expr(parameters=parameters, param_type_dict=param_type_dict))
        dtype_support_constraint, dtype_relation_param = self.constraint_generate.solve_dtype_support_description()
        format_support_constraint, format_relation_param = self.constraint_generate.solve_format_support_map()
        if dtype_support_constraint:
            valid_expr_list.append(dtype_support_constraint)
            dtype_constraint_in_param = InterParamConstraint(expr_type=InterConstraintsRuleType.TYPE_DEPENDENCY.value,
                                                             expr=dtype_support_constraint,
                                                             relation_params=dtype_relation_param)
            self.operator_rule_data.constraints_in_parameters.append(dtype_constraint_in_param)
        if format_support_constraint:
            valid_expr_list.append(format_support_constraint)
            format_constraint_in_param = InterParamConstraint(expr_type=InterConstraintsRuleType.FORMAT_EQUALITY.value,
                                                              expr=format_support_constraint,
                                                              relation_params=format_relation_param)
            self.operator_rule_data.constraints_in_parameters.append(format_constraint_in_param)
        combination_input_data["constraints"] = valid_expr_list

        return combination_input_data

    def save_input_data(self, input_data: Dict, save_directory=None):
        if self.json_save_path is None and save_directory is None:
            logger.debug("Json_save_path is None, don't save input data to json file")
            return
        if save_directory is None:
            save_directory = self.json_save_path
        if not os.path.exists(save_directory):
            os.makedirs(save_directory)
        save_path = os.path.join(save_directory, self.operator_rule_data.operator_name + "_domain_data.json")
        input_data_dict = json.dumps(input_data, ensure_ascii=False, indent=4)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(input_data_dict)
        logger.debug(f"Save input data to json file, path : {save_path}")