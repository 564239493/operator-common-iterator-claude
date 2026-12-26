# -*- coding: UTF-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
"""
版权信息：华为技术有限公司，版本所有(C) 2025-2025
修改记录：2026/1/5 19:44
功能：参数约束关系实现
"""
import ast
import copy
import re
from collections import defaultdict
from typing import List, Dict, Any

import z3
from pydantic import BaseModel

from agent.generators.atk_common_utils.case_config import CaseConfig
from agent.generators.common_model_definition import InterParamConstraint, OperatorRule
from agent.generators.common_utils.common_dispatcher import CommonDispatcher
from agent.generators.common_utils import dtype_trace
from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor
from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import (DataMatchMap, GlobalConfig, ParamModelConfig,
                                                       length_candidate_max)
from agent.generators.data_definition.param_models_def import ParameterPropertyData, ParamRangeValueType, \
    ParamShapeRoleRules
from agent.generators.operator_param_combine.combination_result_generator.constraint.remover import \
    remove_missing_param_exprs
from agent.generators.operator_param_combine.generate_combination_input.combination_constraint_generate import \
    CombinationConstraintGenerate
from agent.generators.operator_param_models.case_generate import CaseGenerate
from agent.generators.operator_param_models.param_shape_models import ParamShapeModel
from agent.generators.param_constraint_solve.customize_expression_solver_utils import CustomizeConstraintPatch
from agent.generators.param_constraint_solve.case_expr_evaluator import build_namespace, eval_constraint
from agent.generators.param_constraint_solve.static_prefilter import (
    run_static_prefilter,
    static_prefilter_enabled,
    static_prefilter_repair_enabled,
)
from agent.generators.param_constraint_solve.z3_expression_solver_utils import (
    Z3ConstraintBuilder,
    ASTtoZ3Converter,
    MAX_STATIC_UNROLL,
)
from agent.generators.param_constraint_solve.length_bounds import (
    parse_array_length_upper,
    resolve_unroll_window,
    sum_window_len_refs,
)

logger = LazyLogger()

# ATK 覆盖新路径：最近一次“约束转换失败被 fail-closed 丢弃”的原因，供生成报告使用。
# 仅当 GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES=True 时写入（旧路径不受影响）。
LAST_CONSTRAINT_CONVERSION_FAILURES: List[Dict[str, Any]] = []


class ParamSetValueFlag(BaseModel):
    dtype: bool = False
    shape: bool = False
    range_values: bool = False
    format: bool = False
    length: bool = False


# ---------------------------------------------------------------------------
# all()/any() 定长展开：静态长度解析
# ---------------------------------------------------------------------------
# 背景：`array_length` 固定（或约束写了 `len(p) == N`）之后，`all(<pred> for v in p.range_value)`
# 仍被编码成 `ForAll(k, 0<=k<Length(p) => ...)`，Z3 不会因为长度有常数上界就退化成点对点
# 子句，长数组求解明显变慢。这里用纯 AST 解析出「唯一确定的长度」，交给 builder 在转换期
# 展开成 And/Or，约束文件保持紧凑写法。
# 只认**合取式**里的事实：带 `or`/`not`/`if-else` 的约束可能只是某个分支成立，不能据此断言长度。


def _is_static_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _len_target_name(node):
    """把 `len(p)` / `p.length` 归一成参数名，其余形态返回 None。"""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
    ):
        return node.args[0].id
    if isinstance(node, ast.Attribute) and node.attr == "length" and isinstance(node.value, ast.Name):
        return node.value.id
    return None


def _is_conjunctive(tree) -> bool:
    """表达式是否只由 and/比较组成（无 or、not、条件表达式）。"""
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp) and not isinstance(node.op, ast.And):
            return False
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return False
        if isinstance(node, ast.IfExp):
            return False
    return True


def _exact_len_facts(tree) -> tuple[dict, list]:
    """抽取 `len(p) == N` 常量事实与 `len(p) == len(q)` 等长边（支持链式比较）。"""
    constants: dict[str, set] = {}
    edges: list[tuple[str, str]] = []

    def add_constant(name, value):
        constants.setdefault(name, set()).add(value)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        left_node = node.left
        for op, right_node in zip(node.ops, node.comparators):
            if isinstance(op, ast.Eq):
                left_name = _len_target_name(left_node)
                right_name = _len_target_name(right_node)
                if left_name and isinstance(right_node, ast.Constant) and _is_static_int(right_node.value):
                    add_constant(left_name, right_node.value)
                elif right_name and isinstance(left_node, ast.Constant) and _is_static_int(left_node.value):
                    add_constant(right_name, left_node.value)
                elif left_name and right_name:
                    edges.append((left_name, right_name))
            left_node = right_node
    return constants, edges


def _shape_len_target_name(node):
    """把 `len(p.shape)` / `len(p[i].shape)` 归一成参数名，其余形态返回 None。"""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "len" and len(node.args) == 1):
        return None
    arg = node.args[0]
    if not (isinstance(arg, ast.Attribute) and arg.attr == "shape"):
        return None
    owner = arg.value
    if isinstance(owner, ast.Name):
        return owner.id
    if isinstance(owner, ast.Subscript) and isinstance(owner.value, ast.Name):
        return owner.value.id
    return None


def _is_static_int_node(node) -> bool:
    """`3` / `-1` 这类写死的整数下标（不随循环变量变化）。"""
    if isinstance(node, ast.Constant):
        return _is_static_int(node.value)
    return (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant) and _is_static_int(node.operand.value))


def _shape_ref_names(exprs) -> set:
    """约束里按轴引用过 shape 的参数名：`len(p.shape)` 与 `p.shape[<符号>]`（常量下标不算）。"""
    names = set()
    for expr in exprs or []:
        if not isinstance(expr, str) or not expr.strip():
            continue
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            target = _shape_len_target_name(node)
            if target:
                names.add(target)
                continue
            if not isinstance(node, ast.Subscript):
                continue
            value = node.value
            if not (isinstance(value, ast.Attribute) and value.attr == "shape"):
                continue
            owner = value.value
            if isinstance(owner, ast.Name):
                if not _is_static_int_node(node.slice):
                    names.add(owner.id)
            elif isinstance(owner, ast.Subscript) and isinstance(owner.value, ast.Name):
                names.add(owner.value.id)
    return names


def _len_ref_names(exprs) -> set:
    """约束里用 `len(p)` / `p.length` 引用过长度的参数名。"""
    names = set()
    for expr in exprs or []:
        if not isinstance(expr, str) or not expr.strip():
            continue
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            target = _len_target_name(node)
            if target:
                names.add(target)
    return names


def _sum_range_len_refs(exprs) -> set:
    """`sum(... for i in range(...))` 展开窗口里引用长度的参数名。

    只认 ``sum`` 生成式/列表推导、单条 ``for ... in range(...)`` 且 ``range()``
    参数里出现的 ``len(p)`` / ``p.length``：这些参数的长度上界决定展开窗口，
    超阈值截断只落在它们身上。``sum`` 外的 ``range(len(p))`` 量词不算窗口。
    """
    names = set()
    for expr in exprs or []:
        if not isinstance(expr, str) or not expr.strip():
            continue
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "sum" and len(node.args) == 1):
                continue
            container = node.args[0]
            if not isinstance(container, (ast.GeneratorExp, ast.ListComp)):
                continue
            for comprehension in container.generators:
                iter_node = comprehension.iter
                if not (isinstance(iter_node, ast.Call)
                        and isinstance(iter_node.func, ast.Name)
                        and iter_node.func.id == "range"):
                    continue
                for arg in iter_node.args:
                    for sub_node in ast.walk(arg):
                        target = _len_target_name(sub_node)
                        if target:
                            names.add(target)
    return names


def _rank_upper_facts(tree, name_of=_shape_len_target_name) -> dict:
    """合取式里 `len(...)` 的静态上界：name -> {上界, ...}。

    ``name_of`` 选择识别形态：默认 ``len(p.shape)``（维度个数），传 ``_len_target_name``
    则识别 ``len(p)``（列表长度）。只认 `<=` / `<` / `==` / `in [..]` 的整数常量
    （含链式比较）；整棵树须已是合取式（由调用方保证），否则界可能只在某个分支成立。
    """
    facts = {}

    def add(name, value):
        # 0 维/空列表无下标可展开；超上限由 set_static_* 过滤
        if _is_static_int(value) and value >= 1:
            facts.setdefault(name, set()).add(value)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        left_node = node.left
        for op, right_node in zip(node.ops, node.comparators):
            shape_name = name_of(left_node)
            right_is_int = isinstance(right_node, ast.Constant) and _is_static_int(right_node.value)
            if isinstance(op, (ast.LtE, ast.Lt, ast.Eq)) and shape_name and right_is_int:
                add(shape_name, right_node.value - 1 if isinstance(op, ast.Lt) else right_node.value)
            else:
                right_name = name_of(right_node)
                left_is_int = isinstance(left_node, ast.Constant) and _is_static_int(left_node.value)
                if isinstance(op, (ast.GtE, ast.Gt, ast.Eq)) and right_name and left_is_int:
                    add(right_name, left_node.value - 1 if isinstance(op, ast.Gt) else left_node.value)
                elif isinstance(op, ast.In) and shape_name and isinstance(right_node, (ast.List, ast.Tuple)):
                    values = [elem.value for elem in right_node.elts
                              if isinstance(elem, ast.Constant) and _is_static_int(elem.value)]
                    if values:
                        add(shape_name, max(values))
            left_node = right_node
    return facts


def _upper_from_exprs(exprs, param_name, name_of=_shape_len_target_name):
    """多条合取约束里 `len(...)` 的静态上界，多个候选取最小；推不出返回 None。"""
    upper = None
    for expr in exprs or []:
        if not isinstance(expr, str) or not expr.strip():
            continue
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            continue
        if not _is_conjunctive(tree):
            continue
        for value in _rank_upper_facts(tree, name_of).get(param_name, ()):
            upper = value if upper is None else min(upper, value)
    return upper


def _rank_upper_from_exprs(exprs, param_name):
    """多条合取约束里 `len(p.shape)` 的静态上界，多个候选取最小；推不出返回 None。"""
    return _upper_from_exprs(exprs, param_name, _shape_len_target_name)


def _len_upper_from_exprs(exprs, param_name):
    """多条合取约束里 `len(p)` 的静态上界，多个候选取最小；推不出返回 None。"""
    return _upper_from_exprs(exprs, param_name, _len_target_name)


def resolve_static_lengths(exprs, hard_lengths=None, param_names=None) -> dict:
    """从约束表达式与组合期硬钉长度解析出「唯一确定的长度」。

    :param exprs: 约束表达式文本列表
    :param hard_lengths: 已在变量声明期硬钉的长度（非 free-length 参数的组合长度）
    :param param_names: 参数名清单，用于兼容 Python 关键字参数名
    :return: param -> length；只返回能唯一确定且 1..MAX_STATIC_UNROLL 的参数
    """
    hard = {
        str(name): value
        for name, value in (hard_lengths or {}).items()
        if _is_static_int(value) and value >= 1
    }
    parent: dict[str, str] = {}

    def find(name):
        parent.setdefault(name, name)
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    constants: dict[str, set] = {}
    for expr in exprs or []:
        if not isinstance(expr, str) or not expr.strip():
            continue
        try:
            tree = ExpressionPreprocessor.parse_expression(expr, param_names)
        except SyntaxError:
            continue
        if not _is_conjunctive(tree):
            continue
        expr_constants, edges = _exact_len_facts(tree)
        for name, values in expr_constants.items():
            constants.setdefault(name, set()).update(values)
        for left, right in edges:
            union(left, right)

    members = set(parent) | set(hard) | set(constants)
    by_root: dict[str, list[str]] = {}
    for name in members:
        by_root.setdefault(find(name), []).append(name)

    resolved: dict[str, int] = {}
    for names in by_root.values():
        values = set()
        for name in names:
            if name in hard:
                values.add(hard[name])
            values.update(constants.get(name, set()))
        if len(values) != 1:
            continue
        value = values.pop()
        if 1 <= value <= MAX_STATIC_UNROLL:
            for name in names:
                resolved[name] = value
        else:
            logger.debug(f"Static length {value} exceeds unroll limit {MAX_STATIC_UNROLL}, keep quantifier")
    return resolved


# ---------------------------------------------------------------------------
# reduce 类算子输出 shape 确定性派生（keepDim=false 去轴 / true 置 1）
# ---------------------------------------------------------------------------
# 轴参数名提示集合（小写匹配）。reduce 语义由「同时存在轴参数 + keepDim 参数」共同标识，
# 避免把仅带 dim 的切分/门控算子（如 GeGluV3，无 keepDim）误纳入。
_REDUCE_DIM_PARAM_NAMES = {
    "dim", "dims", "axis", "axes", "reduce_dim", "reduce_dims", "reduce_axis", "reduce_axes",
}
_REDUCE_KEEPDIM_PARAM_NAMES = {
    "keepdim", "keepdims", "keep_dim", "keep_dims",
}
# 源 tensor 名称提示（关系约束缺失时的兜底）
_REDUCE_SOURCE_PARAM_NAMES = ("self", "x", "input", "input_x", "in", "lhs", "src")
# 可作为输出 shape 派生依据的约束类型（按 relation_params 定位源 tensor，不解析表达式）
_REDUCE_OUTPUT_SHAPE_DEP_TYPES = {"shape_dependency", "shape_value_dependency"}


def _as_case_input_map(case) -> Dict[str, Any]:
    """把 CaseConfig.inputs（可能含嵌套 list）摊平为 {param_name: InputCaseConfig}。"""
    by_name: Dict[str, Any] = {}
    for item in getattr(case, "inputs", None) or []:
        items = item if isinstance(item, (list, tuple)) else [item]
        for sub_item in items:
            name = getattr(sub_item, "name", None)
            if name:
                by_name[name] = sub_item
    return by_name


def normalize_reduce_axes(raw_axes, rank: int):
    """对轴序列做去重 + 负轴归一化。

    保留首次出现顺序；任一轴归一化后越界（<0 或 >=rank）返回 None（调用方拒产）。
    """
    normalized: List[int] = []
    for axis in raw_axes:
        try:
            axis = int(axis)
        except (TypeError, ValueError):
            return None
        if axis < 0:
            axis += rank
        if axis < 0 or axis >= rank:
            return None
        if axis not in normalized:
            normalized.append(axis)
    return normalized


def _extract_reduce_axes(dim_case):
    """从轴参数提取执行器视角的原始轴序列。

    镜像执行层 `_expand_attrs_input` 对带 length 的 attrs 展开语义：length>0 时
    标量复制 length 份、list 长度不等时以首元素复制 length 份；否则按 list/标量原样。
    """
    range_value = getattr(dim_case, "range_values", None)
    length = getattr(dim_case, "length", None)
    try:
        length = int(length) if length is not None else None
    except (TypeError, ValueError):
        length = None
    if length is not None and length > 0:
        if isinstance(range_value, (list, tuple)):
            rv_list = list(range_value)
        elif range_value is not None:
            rv_list = [range_value]
        else:
            rv_list = []
        if len(rv_list) == length:
            return rv_list
        if len(rv_list) == 1:
            return rv_list * length
        if not rv_list:
            return []
        return [rv_list[0]] * length
    if range_value is None:
        return None
    if isinstance(range_value, (list, tuple)):
        return list(range_value)
    return [range_value]


def _resolve_reduce_source(output_name, output_names, dim_param, keepdim_param, by_name, constraints):
    """定位被 reduce 的源 tensor：优先关系约束 relation_params，其次名称提示兜底。"""
    for dependency in constraints or []:
        if getattr(dependency, "expr_type", None) not in _REDUCE_OUTPUT_SHAPE_DEP_TYPES:
            continue
        relation_params = list(getattr(dependency, "relation_params", None) or [])
        if output_name not in relation_params:
            continue
        for param_name in relation_params:
            if param_name in output_names or param_name in (dim_param, keepdim_param):
                continue
            case_input = by_name.get(param_name)
            if (case_input is not None and case_input.type in ParamModelConfig.TENSOR_ATK_TYPE
                    and case_input.shape is not None):
                return param_name
    for hint in _REDUCE_SOURCE_PARAM_NAMES:
        for param_name, case_input in by_name.items():
            if (param_name.lower() == hint and case_input.type in ParamModelConfig.TENSOR_ATK_TYPE
                    and case_input.shape is not None):
                return param_name
    return None


def derive_reduce_output_shapes(case, operator_rule_data) -> bool:
    """reduce 类算子输出 shape 确定性派生 + 轴参数去重/负轴归一化。

    对同时声明 dim/axis 轴参数与 keepDim/keepdim 布尔参数的算子，不再把 out.shape
    作为自由变量交 Z3 随机求解，而是按 self/dim/keepDim 确定性派生：
      - keepDim=true：非 reduce 轴取 self 对应轴，reduce 轴置 1；
      - keepDim=false：按序去除 reduce 轴后的 self 子序列。
    同时把轴参数归一化（去重 + 负轴转正）后原地回写，从源头杜绝重复轴/越界轴用例。

    非 reduce（缺 dim 或 keepDim）或无法定位源 tensor 时原样返回 True（不改动）。
    轴归一化后越界返回 False，由上层拒产该 case。函数幂等，可重复调用。
    """
    outputs = getattr(operator_rule_data, "outputs", None) or {}
    output_names = list(outputs.keys()) if hasattr(outputs, "keys") else list(outputs)
    if not output_names:
        return True
    by_name = _as_case_input_map(case)
    dim_param = None
    keepdim_param = None
    for param_name in by_name:
        lower_name = param_name.lower()
        if dim_param is None and lower_name in _REDUCE_DIM_PARAM_NAMES:
            dim_param = param_name
        if keepdim_param is None and lower_name in _REDUCE_KEEPDIM_PARAM_NAMES:
            keepdim_param = param_name
    if dim_param is None or keepdim_param is None:
        return True
    dim_case = by_name.get(dim_param)
    keepdim_case = by_name.get(keepdim_param)
    if dim_case is None or keepdim_case is None:
        return True

    constraints = getattr(operator_rule_data, "constraints_in_parameters", None)
    if isinstance(constraints, dict):
        constraints = [item for value in constraints.values() if isinstance(value, list)
                       for item in value]
    output_name_set = set(output_names)
    source_param = None
    for output_name in output_names:
        source_param = _resolve_reduce_source(output_name, output_name_set, dim_param, keepdim_param,
                                              by_name, constraints)
        if source_param is not None:
            break
    if source_param is None:
        logger.debug(
            f"Skip reduce output derivation, source tensor not located, "
            f"operator name : '{getattr(operator_rule_data, 'operator_name', '')}'")
        return True

    source_shape = list(by_name[source_param].shape or [])
    rank = len(source_shape)
    raw_axes = _extract_reduce_axes(dim_case)
    if raw_axes is None:
        return True
    axes = normalize_reduce_axes(raw_axes, rank)
    if axes is None:
        logger.error(
            f"Reduce axis out of range after normalization, operator name : "
            f"'{getattr(operator_rule_data, 'operator_name', '')}', dim : {raw_axes}, "
            f"source : '{source_param}', rank : {rank}")
        return False

    # 轴参数原地回写：去重 + 负轴归一化。带 length 的列表类轴参数必须同步收敛
    # length，否则执行层仍按原 length 复制首元素 → 重复轴无法根除；list 形态直接
    # 写归一化轴序列，标量形态写首个归一化轴。
    if getattr(dim_case, "length", None) is not None:
        dim_case.__setattr__("range_values", list(axes))
        dim_case.__setattr__("length", len(axes))
    else:
        dim_case.__setattr__("range_values", axes[0] if axes else 0)

    keep_dim = bool(keepdim_case.range_values)
    axis_set = set(axes)
    derived_shape = ([1 if i in axis_set else source_shape[i] for i in range(rank)] if keep_dim
                     else [source_shape[i] for i in range(rank) if i not in axis_set])
    for output_name in output_names:
        output_case = by_name.get(output_name)
        if output_case is None or getattr(output_case, "type", None) not in ParamModelConfig.TENSOR_ATK_TYPE:
            continue
        output_case.__setattr__("shape", list(derived_shape))
        logger.info(
            f"Derive reduce output shape, operator name : "
            f"'{getattr(operator_rule_data, 'operator_name', '')}', output : '{output_name}', "
            f"keepDim : {keep_dim}, dim : {axes}, shape : {derived_shape}")
    return True


class ParamConstraintUtils(CommonDispatcher):
    # 真实参数名白名单由 __init__ 按算子参数表填充；只补全部分属性的实例取空表，
    # 此时不做 Python 关键字参数名的别名还原，行为与未引入该白名单时一致。
    _expr_param_names: List[str] = []

    def __init__(self, case: CaseConfig, case_generate_instance: CaseGenerate,
                 inter_param_constraints: List[InterParamConstraint], operator_rule_data: OperatorRule,
                 param_combinations: Dict[str, ParameterPropertyData] = None,
                 param_domain_data: Dict[str, Any] = None,
                 is_generate_real_data: bool = False,
                 dim_axes_scene=None):
        self.inter_param_constraints = inter_param_constraints
        # dim_axes 场景：其 layout 参数与 shape_key_params 是“布局计划”的驱动属性，
        # 求解阶段必须与轴计划 shape 一起钉死，不能被 Z3 改写（否则 shape 与属性失配）。
        self.dim_axes_scene = dim_axes_scene
        # 形如{'x1': {'DType': 'BFLOAT16', 'DataProfile': 'NaN', 'DimCount': '2', 'DimProperty': 'Has_Large_Size',
        # 'DataProfile': 'SubNormal', 'Memory': 'Contiguous'}, 'epsilon': {'Value': '1e-5'},
        # 'additionalOutput': {'Mode': 'True'}}
        self.param_combinations = param_combinations
        self.param_domain_data = param_domain_data
        self.operator_rule_data = operator_rule_data
        # 是否生成真实数据，若为FALSE只保留生成数据模型的名称，用于后续实际执行的时候调用生成真实数据
        self.is_generate_real_data = is_generate_real_data
        # 数据生成实例，用于在不满足约束条件时，重新生成参数的数据
        self.case_generate_instance = case_generate_instance
        self.operator_name = case.name
        self.case = case
        self.case_input_map = {case_input.name: case_input for case_input in case.inputs}
        self.broadcast_master_params = defaultdict(List[InterParamConstraint])
        self.has_set_value_param = defaultdict(ParamSetValueFlag)
        self.relation_params = list(operator_rule_data.inputs.keys())
        # 表达式语法校验/解析的关键字参数名白名单（真实参数名口径）。
        # 仅用于把 `from` 这类 Python 关键字参数名在 expr 文本层转义为 `from_`。
        self._expr_param_names = list(operator_rule_data.inputs.keys()) + list(
            getattr(operator_rule_data, "outputs", {}) or {})
        self.customize_constraint_patch = CustomizeConstraintPatch(case=case,
                                                                   case_generate_instance=case_generate_instance,
                                                                   inter_param_constraints=inter_param_constraints,
                                                                   operator_rule_data=operator_rule_data,
                                                                   param_combinations=param_combinations,
                                                                   is_generate_real_data=is_generate_real_data)
        self.dtype_domain_data, self.format_domain_data = self.get_param_domain_value()
        self._LEN_REF_RE = re.compile(r"\blen\(\s*([A-Za-z_]\w*)\s*\)")
        # H-5：识别「秩被跨参数关系式约束」的参数（len(P.shape) 形态引用）
        self._RANK_COUPLED_RE = re.compile(r"len\(\s*(\w+)\.shape\s*\)")
        # 非文档来源的维度个数上限，稍后并入 domain_static
        self._rank_hard_exprs: List[str] = []

    def get_param_domain_value(self) -> tuple[Dict[str, List], Dict[str, List]]:
        """
        获取所有参数的dtype和format的值域，用于构建求解条件
        :return: 每个参数dtype的值域数据和format值域数据
        """
        dtype_domain_data = {}
        format_domain_data = {}
        for param_name in self.case_input_map.keys():
            param_type = self.case_input_map.get(param_name).type
            dtype_domain = self.param_domain_data.get("parameters", {}).get(param_name, {}).get("dtype")
            format_domain = self.param_domain_data.get("parameters", {}).get(param_name, {}).get("format")
            dtype_domain = [DataHandleUtil.data_dtype_map(param_type, dtype) for dtype in dtype_domain]
            if dtype_domain:
                dtype_domain_data[param_name] = dtype_domain
            if format_domain:
                format_domain_data[param_name] = format_domain
        return dtype_domain_data, format_domain_data

    def is_param_all_input(self, relation_params: List[str]):
        """
        判断参数的角色是否都为输入
        :param relation_params: 约束相关的参数名称
        """
        for param_name in relation_params:
            if param_name not in self.case_input_map:
                logger.error(f"Can't match this parameter in input params, param name : {param_name}")
                return False
        return True

    def set_has_value_param_status(self, param_name, constraint_type: str):
        """
        将已确定的参数的属性的状态在self.has_set_value_param中设置为True，
        :param param_name: 参数名称
        :param constraint_type: 约束的类型
        :return: None
        """
        param_set_value_flag = self.has_set_value_param.get(param_name, ParamSetValueFlag())
        for type_key, type_list in DataMatchMap.CONSTRAINT_TYPE_MAP.items():
            if constraint_type in type_list:
                param_set_value_flag.__setattr__(type_key, True)
        self.has_set_value_param[param_name] = param_set_value_flag

    def correct_operator_param(self):
        """
        修复case的参数，在源数据上修改
        :return: None
        """
        logger.info(f"Start correct case param, operator name : {self.operator_name}")
        customize_constraints = []
        z3_constraints = []

        for constraint_relation in self.inter_param_constraints:
            relation_type = constraint_relation.expr_type
            if relation_type in ParamModelConfig.STRICT_CONSTRAINT_TYPE:
                customize_constraints.append(constraint_relation)
            else:
                # 这里用于筛选输出参数，如果约束表达式中包含输出参数，此表达式不进行处理，但有些情况下，表达式中除了关于输出参数的表达式，
                # 还可能有只包含输入参数的子表达式，如果不处理可能会导致部分表达式不生效
                # if not self.is_param_all_input(constraint_relation.relation_params):
                #     continue
                logger.debug(f"Relation type : {relation_type}, expr : {constraint_relation.expr}, use z3 solver")
                z3_constraints.append(constraint_relation)
        if not self.solve_z3_constraints(z3_constraints):
            logger.error(
                f"Correct case param failed because Z3 constraints are "
                f"invalid or unsatisfied, operator name : {self.operator_name}"
            )
            return False
        for customize_constraint in customize_constraints:
            relation_type = customize_constraint.expr_type
            logger.debug(f"Relation type : {relation_type}, use strict constraint logical")
            strict_check_result, relation_params = self.customize_constraint_patch.dispatch(relation_type,
                                                                                            customize_constraint)
            if not strict_check_result:
                logger.debug(
                    f"Relation type : {relation_type}, use strict constraint logical failed, "
                    f"check result : {strict_check_result}")
                return False
            for param_name in relation_params:
                self.set_has_value_param_status(param_name, relation_type)
            logger.debug(f"Relation type : {relation_type}, use strict constraint logical success")
        logger.info(f"End correct case param, operator name : {self.operator_name}")
        return True

    @staticmethod
    def adapter_dtype_in_expr(expr: str) -> str:
        """
        适配表达式中的数据类型，如原始表达式中为INT4, 统一替换为int, INT8统一替换为int8,
        需要替换的值位于DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP
        :param expr: 需要被替换的表达式
        :return: 替换之后的表达式
        """
        if not isinstance(expr, str):
            logger.info(f"Expr type is not string, can't be replace, expr : {expr}")
            return expr
        for key, value in DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP.items():
            if isinstance(expr, str):
                expr = re.sub(rf"\b{re.escape(key)}\b", value, expr)
        return expr

    def choice_no_conflicts_expr(self, builder: Z3ConstraintBuilder, param_union_expr: List[str],
                                 param_static_expr_list: List[str]) -> None:
        """
        筛选和参数静态表达式不冲突的初始值表达式。
        使用 Z3 push/pop 增量检测，避免重复创建求解器。同时将确认不冲突的表达式永久添加至 builder。

        :param builder: 已声明变量并添加了 JSON 约束的 Z3ConstraintBuilder 实例
        :param param_union_expr: 关联表达式列表（会被原地修改）
        :param param_static_expr_list: 参数静态表达式列表
        """
        if not param_static_expr_list:
            return

        # 快速路径：一次添加全部，若 SAT 直接返回
        builder.solver.push()
        for static_expr in param_static_expr_list:
            replace_expr = ExpressionPreprocessor.apply_keyword_replace(static_expr)
            if ExpressionPreprocessor.validate_expression(replace_expr, self._expr_param_names):
                tree = ExpressionPreprocessor.parse_expression(replace_expr, self._expr_param_names)
                converter = ASTtoZ3Converter(builder)
                z3_constraint = converter.visit(tree.body)
                if z3_constraint is not None:
                    builder.solver.assert_and_track(z3_constraint, f"batch_chk:{static_expr[:50]}")
        check_status = builder.solver.check()
        if check_status == z3.sat:
            builder.solver.pop()
            # 永久添加所有静态表达式
            for static_expr in param_static_expr_list:
                param_union_expr.append(static_expr)
                replace_expr = ExpressionPreprocessor.apply_keyword_replace(static_expr)
                if ExpressionPreprocessor.validate_expression(replace_expr, self._expr_param_names):
                    tree = ExpressionPreprocessor.parse_expression(replace_expr, self._expr_param_names)
                    converter = ASTtoZ3Converter(builder)
                    z3_constraint = converter.visit(tree.body)
                    if z3_constraint is not None:
                        builder.solver.assert_and_track(z3_constraint, f"perm:{static_expr[:50]}")
            logger.debug(f"Batch check SAT, all {len(param_static_expr_list)} exprs kept")
            return
        elif check_status == z3.unknown:
            logger.error(f"Batch check SAT, unknown reason : {builder.solver.reason_unknown()}")
        else:
            unsat_core = builder.solver.unsat_core()
            logger.warning(f"Batch check SAT, unsat_core is {unsat_core}")
        builder.solver.pop()
        try:
            # 快速路径：一次添加全部，若 SAT 直接返回
            builder.solver.push()
            for static_expr in param_static_expr_list:
                replace_expr = ExpressionPreprocessor.apply_keyword_replace(static_expr)
                if ExpressionPreprocessor.validate_expression(replace_expr, self._expr_param_names):
                    tree = ExpressionPreprocessor.parse_expression(replace_expr, self._expr_param_names)
                    converter = ASTtoZ3Converter(builder)
                    z3_constraint = converter.visit(tree.body)
                    if z3_constraint is not None:
                        builder.solver.assert_and_track(z3_constraint, f"batch_chk:{static_expr[:50]}")
                        logger.debug(
                            f"Operator name : '{self.operator_name}', add static expr success : '{static_expr}'")
        except Exception as e:
            logger.error(f"Operator name : {self.operator_name}, add static expr failed : '{str(e)}'")
            return
        try:
            if builder.solver.check() == z3.sat:
                builder.solver.pop()
                # 永久添加所有静态表达式
                for static_expr in param_static_expr_list:
                    param_union_expr.append(static_expr)
                    replace_expr = ExpressionPreprocessor.apply_keyword_replace(static_expr)
                    if ExpressionPreprocessor.validate_expression(replace_expr, self._expr_param_names):
                        tree = ExpressionPreprocessor.parse_expression(replace_expr, self._expr_param_names)
                        converter = ASTtoZ3Converter(builder)
                        z3_constraint = converter.visit(tree.body)
                        if z3_constraint is not None:
                            builder.solver.assert_and_track(z3_constraint, f"perm:{static_expr}")
                logger.debug(f"Batch check SAT, all {len(param_static_expr_list)} exprs kept")
                return
            builder.solver.pop()
        except Exception as e:
            logger.error(f"Operator name : {self.operator_name}, check conflict expr failed : '{str(e)}'")
            return

        # 回退路径：逐个 push/pop 增量检测
        for static_expr in param_static_expr_list:
            builder.solver.push()
            try:
                replace_expr = ExpressionPreprocessor.apply_keyword_replace(static_expr)
                is_sat = False
                if ExpressionPreprocessor.validate_expression(replace_expr, self._expr_param_names):
                    tree = ExpressionPreprocessor.parse_expression(replace_expr, self._expr_param_names)
                    converter = ASTtoZ3Converter(builder)
                    z3_constraint = converter.visit(tree.body)
                    if z3_constraint is not None:
                        builder.solver.assert_and_track(z3_constraint, f"chk:{static_expr[:50]}")
                        check_status = builder.solver.check()
                        if check_status == z3.sat:
                            is_sat = True
                        elif check_status == z3.unknown:
                            logger.error(f"chk:{static_expr[:50]}, unknown reason : {builder.solver.reason_unknown()}")
                        else:
                            unsat_core = builder.solver.unsat_core()
                            logger.warning(f"chk:{static_expr[:50]}, unsat_core is {unsat_core}")
            finally:
                builder.solver.pop()
        try:
            for static_expr in param_static_expr_list:
                builder.solver.push()
                try:
                    replace_expr = ExpressionPreprocessor.apply_keyword_replace(static_expr)
                    is_sat = False
                    if ExpressionPreprocessor.validate_expression(replace_expr, self._expr_param_names):
                        tree = ExpressionPreprocessor.parse_expression(replace_expr, self._expr_param_names)
                        converter = ASTtoZ3Converter(builder)
                        z3_constraint = converter.visit(tree.body)
                        if z3_constraint is not None:
                            builder.solver.assert_and_track(z3_constraint, f"chk:{static_expr}")
                            if builder.solver.check() == z3.sat:
                                is_sat = True
                finally:
                    builder.solver.pop()

                if is_sat:
                    logger.debug(f"Check param value expr, result : no conflicts, expr : {static_expr}")
                    param_union_expr.append(static_expr)
                    # 永久添加
                    replace_expr = ExpressionPreprocessor.apply_keyword_replace(static_expr)
                    if ExpressionPreprocessor.validate_expression(replace_expr, self._expr_param_names):
                        tree = ExpressionPreprocessor.parse_expression(replace_expr, self._expr_param_names)
                        converter = ASTtoZ3Converter(builder)
                        z3_constraint = converter.visit(tree.body)
                        if z3_constraint is not None:
                            builder.solver.assert_and_track(z3_constraint, f"perm:{static_expr}")
        except Exception as e:
            logger.error(f"Operator name : {self.operator_name}, feedback conflict expr failed : '{str(e)}'")
            return

    def choice_no_conflicts_expr_core(self, builder: Z3ConstraintBuilder, param_union_expr: List[str],
                                      param_static_expr_list: List[str]) -> None:
        """
        core 模式：用 unsat_core 驱动筛选与参数静态表达式不冲突的初始值表达式（实验性）。

        把每条 static 以软约束 ``Implies(tag, z)`` 加入（一次 push），然后用
        ``check(assumptions=tags)`` 检测：SAT 则全部保留；UNSAT 则取 unsat_core，
        从 assume 集移除一个冲突 tag 再检，直至 SAT 或 UNKNOWN。最后 pop 并把仍在 assume
        中的 static 永久加入 builder。相比 ``choice_no_conflicts_expr`` 的 O(N) 次
        push/check/pop，此处为 O(冲突数) 次 check。

        注意：``assert_and_track`` 会把 tag 钉死 true（无法用 assumptions 选择性关闭），
        故改用 ``solver.add(Implies(tag, z))`` 实现真正的软约束 + ``check(*tags)`` +
        ``unsat_core()``，与 Java 端 ``choiceNoConflictsExprCore`` 一致。

        :param builder: 已声明变量并添加了 JSON 约束的 Z3ConstraintBuilder 实例
        :param param_union_expr: 关联表达式列表（会被原地修改）
        :param param_static_expr_list: 参数静态表达式列表
        """
        if not param_static_expr_list:
            return

        def _build_constraint(expr_str: str):
            """对应 Java buildConstraint：关键字替换 + 语法校验 + AST→Z3 表达式。"""
            replaced = ExpressionPreprocessor.apply_keyword_replace(expr_str)
            if not ExpressionPreprocessor.validate_expression(
                    replaced, self._expr_param_names):
                return None
            tree = ExpressionPreprocessor.parse_expression(
                replaced, self._expr_param_names)
            return ASTtoZ3Converter(builder).visit(tree.body)

        builder.solver.push()
        # static_expr -> 软约束 tag（仅对可成功构建的表达式建 tag）
        tag_of: Dict[str, z3.BoolRef] = {}

        # 输出/派生侧参数优先于顺序参数丢弃，避免原版先丢输入致 Z3 凭空重造 shape 而超时。
        param_of_tag: Dict[z3.BoolRef, str] = {}
        output_param_names = set(self.operator_rule_data.outputs.keys()) \
            if getattr(self.operator_rule_data, "outputs", None) else set()
        # 派生侧参数自动识别
        derived_param_names = self._detect_derived_params(
            self.inter_param_constraints, set(self.case_input_map.keys()))

        for idx, static_expr in enumerate(param_static_expr_list):
            try:
                z3_constraint = _build_constraint(static_expr)
                if z3_constraint is not None:
                    # chk_core 前缀 + idx 保证 tag 唯一，避免与 naive 模式的 chk: 撞名
                    tag = z3.Bool(f"chk_core:{idx}:{static_expr[:40]}")
                    builder.solver.add(z3.Implies(tag, z3_constraint))
                    tag_of[static_expr] = tag
                    # 从静态表达式反解所属参数名，建立 tag→参数名映射供丢选择判别输出/派生侧。
                    name_match = re.match(r"^(?:len\()?(\w+)[.\)]", static_expr)
                    if name_match:
                        param_of_tag[tag] = name_match.group(1)
            except Exception as e:
                logger.error(f"choice_no_conflicts_expr_core, failed , expr : '{static_expr}', err msg : {str(e)}")

        assume = list(tag_of.values())
        iters = 0
        while assume:
            iters += 1
            check_status = builder.solver.check(*assume)
            if check_status == z3.sat:
                break
            if check_status == z3.unknown:
                logger.warning(
                    f"[choice_core] check UNKNOWN (iters={iters}, assume={len(assume)}/{len(tag_of)}) "
                    f"reason: {builder.solver.reason_unknown()}")
                break
            # UNSAT：取 unsat_core，从 assume 集移除一个冲突 tag
            unsat_core = builder.solver.unsat_core()
            core_list = list(unsat_core)
            if not core_list:
                logger.warning("[choice_core] empty unsat_core on UNSAT — base infeasible?")
                break
            core_set = set(core_list)
            # 按输出 > 派生 > 原版序三级优先级丢弃
            candidates = [tag for tag in assume if tag in core_set]
            if not candidates:
                logger.warning("[choice_core] unsat_core contains no static tag — base infeasible?")
                break
            # 三级丢弃优先级：输出 > 派生 > 原版顺序；但（`len(X.shape) in/== N`）从输出优先豁免、降为保底。
            def _is_rank_pin(expr_str):
                return bool(re.match(r'^len\(\w+(\.shape)?\)\s*(in\b|==)', expr_str or ''))

            def _expr_of(tag):
                return next((e for e, tg in tag_of.items() if tg is tag), '')

            # 冲突候选同时含 scalar seed（组合层
            # 多样性意图载体）与非 seed 物化候选时，优先弃非 seed——seed 注册
            # 晚于 shape 静态式，注册顺序兜底会反向弃 seed
            def _is_scalar_seed(expr_str):
                return bool(re.match(r'^(\w+)\.range_value == ', expr_str or ''))

            # 种子最后扔。先把本轮冲突候选分成种子与非种子，
            # 只要还有非种子候选，三级规则就只在非种子里选，种子不进入候选池。
            # 旧 I-2 的触发条件是「本轮冲突候选里同时有种子和非种子」，而矛盾核
            # 构成不稳定, 扔种子那轮核里只剩种子，旧条件不触发），
            # 故改为无条件优先非种子。仅当本轮冲突候选全是种子（说明种子与硬约束
            # 本身矛盾）时，候选池回落到全部候选。
            seed_candidates = [t for t in candidates if _is_scalar_seed(_expr_of(t))]
            pool = [t for t in candidates if t not in set(seed_candidates)] or candidates

            output_candidates = [t for t in pool
                                 if param_of_tag.get(t) in output_param_names
                                 and not _is_rank_pin(_expr_of(t))]
            derived_candidates = [t for t in pool
                                  if param_of_tag.get(t) in derived_param_names]
            if output_candidates:
                to_remove = output_candidates[0]
                logger.info(
                    f"[choice_core] drop-priority: output-side static preferred, "
                    f"param : '{param_of_tag.get(to_remove)}'")
            elif derived_candidates:
                to_remove = derived_candidates[0]
                logger.info(
                    f"[choice_core] drop-priority: derived-side static preferred, "
                    f"param : '{param_of_tag.get(to_remove)}'")
            else:
                to_remove = pool[0]
            dropped_expr = next(
                (expr for expr, tag in tag_of.items() if tag is to_remove), None)
            # full_core 全量转 debug；真正需要人看的是"被丢静态撞上了不在 assume
            # 中的硬约束"（json: / perm_domain: 标签）——candidates 只是 core ∩ assume，
            # 这些硬约束标签会被过滤掉，造成"单条 static 独自冲突"的假象，
            # 故对此情形打精准告警。
            hard_tags = [t for t in core_list if t not in set(assume)]
            if hard_tags:
                logger.warning(
                    f"[choice_core] static '{dropped_expr}' conflicts with hard constraint(s) "
                    f"{[str(t) for t in hard_tags]} — dropping static, hard constraints kept")
            logger.debug(
                f"[choice_core] unsat_core iters={iters} ({len(candidates)} static): "
                f"{[_expr_of(t) for t in candidates]} | full_core({len(core_list)}): "
                f"{[str(t) for t in core_list]}")
            assume.remove(to_remove)
            logger.warning(
                f"[choice_core] drop conflicting static : '{dropped_expr}'")

        logger.info(f"[choice_core] iters={iters}, kept {len(assume)}/{len(tag_of)} statics")
        builder.solver.pop()

        # 永久加入仍在 assume 中的 static
        kept = set(assume)
        for static_expr, tag in tag_of.items():
            if tag in kept:
                param_union_expr.append(static_expr)
                z3_constraint = _build_constraint(static_expr)
                if z3_constraint is not None:
                    builder.solver.assert_and_track(z3_constraint, f"perm_core:{static_expr[:50]}")

    @staticmethod
    def _detect_derived_params(inter_param_constraints, param_universe) -> set:
        """从约束表达式的比较结构自动识别"派生侧"参数（被其他参数决定的一方）。

        识别规则（保守，只取无歧义信号）：
        - 遍历每条约束表达式 AST 中的比较节点（==/!=/>/>=/</<=）；
        - 若某比较的左右两侧参数集**不相交**、且一侧恰为**单参数**、另一侧含
          **≥2 个参数**，则单参数侧判定为派生侧。典型形态：
          ``len(result.shape) == max(len(self.shape), len(target.shape))``
          → result 是被 self/target 决定的一方；
        - 单参数 vs 单参数（如 ``a.shape[i] == b.shape[i]``）视为对称约束，
          不判向；与常量比较（``beta.range_value >= 0``）无参数对方，跳过。

        仅影响丢弃优先级（第 2 级，介于输出参数与原版顺序之间），不影响约束
        语义与求解正确性；误判的代价只是丢了一个本不该优先丢的静态，Z3 仍会
        求解出合法解。

        :param inter_param_constraints: 约束列表（InterParamConstraint 或含 expr 键的 dict）
        :param param_universe: 参数名全集（case 输入输出），用于过滤循环变量等噪音
        :return: 派生侧参数名集合
        """
        derived = set()
        if not param_universe:
            return derived
        for constraint in inter_param_constraints or []:
            expr = getattr(constraint, "expr", None)
            if isinstance(constraint, dict):
                expr = constraint.get("expr")
            if not expr or not isinstance(expr, str):
                continue
            try:
                replaced = ExpressionPreprocessor.apply_keyword_replace(expr)
                if not ExpressionPreprocessor.validate_expression(replaced, param_universe):
                    continue
                tree = ExpressionPreprocessor.parse_expression(replaced, param_universe)
            except Exception:
                continue
            # comprehension 循环变量（i/idx 等）不是参数，排除
            loop_vars = {n.target.id for n in ast.walk(tree)
                         if isinstance(n, ast.comprehension)
                         and isinstance(n.target, ast.Name)}

            def _params(node):
                return {n.id for n in ast.walk(node)
                        if isinstance(n, ast.Name)
                        and n.id in param_universe
                        and n.id not in loop_vars}

            def _is_bare_attr(node):
                """裸属性链（Name/Attribute/Subscript，无 Call/运算/条件表达式）。"""
                return not any(isinstance(n, (ast.Call, ast.BinOp, ast.UnaryOp,
                                              ast.BoolOp, ast.IfExp))
                               for n in ast.walk(node))

            for node in ast.walk(tree):
                if not (isinstance(node, ast.Compare) and len(node.ops) == 1
                        and isinstance(node.ops[0], (ast.Eq, ast.NotEq, ast.Gt,
                                                     ast.GtE, ast.Lt, ast.LtE))):
                    continue
                left_params = _params(node.left)
                right_params = _params(node.comparators[0])
                if not left_params or not right_params:
                    continue
                if not left_params.isdisjoint(right_params):
                    continue
                if len(left_params) == 1 and len(right_params) >= 2:
                    derived |= left_params
                elif len(right_params) == 1 and len(left_params) >= 2:
                    derived |= right_params
                elif len(left_params) == 1 and len(right_params) == 1:
                    # 单 vs 单：仅当一侧为裸属性链、另一侧含计算（a == f(b) 形态，
                    # 如 weightScale == f(weight)）时，裸属性侧判为派生侧；
                    # 两侧均裸（a.shape == b.shape）或均含计算视为对称，不判向。
                    # 已知局限：计算式在左侧的写法（f(a) == b）会判反向——文档
                    # 约定派生方通常裸写在左侧，误判仅影响丢弃优先级不影响正确性。
                    left_bare = _is_bare_attr(node.left)
                    right_bare = _is_bare_attr(node.comparators[0])
                    if left_bare and not right_bare:
                        derived |= left_params
                    elif right_bare and not left_bare:
                        derived |= right_params
        return derived

    def build_param_dtype_constraint(self, constraint_exprs: List[str],
                                     builder: Z3ConstraintBuilder, check: bool = True) -> None:
        """
        查找是否有参数的dtype属性取值已确定，如果有，是否和已有的规则冲突，如不冲突，则添加为求解条件，避免每次求解结构都相同，如冲突，则不添加
        :param constraint_exprs: 约束表达式对象（会被原地修改）
        :param builder: Z3求解器构建器
        :param check: 是否立即执行冲突检测
        """
        static_value_exprs = []
        relation_param = list(self.case_input_map.keys())
        for param in relation_param:
            if param not in builder.var_map:
                logger.debug(
                    f"Skip dtype constraint of undeclared param : '{param}'")
                continue
            param_dtype = self.case_input_map.get(param).dtype
            # 仅对可识别的张量 dtype 生成静态约束。None/NoneType 等占位(例如仅支持 None
            # 的预留 tensor 参数)不是可求解 dtype，若原样注入 `param.dtype == 'NoneType'`
            # 会让 convert_operand 抛 "Unknown dtype string"。DTYPE_SPECS 的键与 Z3 层
            # DTYPE_MAP 一致，据此过滤即可精确跳过不可识别项。
            if param_dtype is None or str(param_dtype) not in DataMatchMap.DTYPE_SPECS:
                continue
            static_value_exprs.append(f"{param}.dtype == '{param_dtype}'")
        if check:
            self.choice_no_conflicts_expr(builder=builder, param_union_expr=constraint_exprs,
                                          param_static_expr_list=static_value_exprs)
        else:
            constraint_exprs.extend(static_value_exprs)

    def build_param_range_value_constraint(self, constraint_exprs: List[str],
                                           builder: Z3ConstraintBuilder, check: bool = True,
                                           hard_static_expr_list: List[str] | None = None) -> None:
        """
        对于range_value，如果range_value是浮点数或整数，则直接加入求解条件表达式，否则不加入求解表达式
        :param constraint_exprs: 约束条件数据（会被原地修改）
        :param builder: Z3求解器构建器
        :param check: 是否立即执行冲突检测
        :param hard_static_expr_list: 标量参数的取值域静态表达式硬约束输出列表（可
            选）。标量参数（非 TENSOR_ATK_TYPE）的 allowed_range_value 是文档声明
            的合法取值域，不允许在冲突消解中被当作偏好丢弃；传入该列表时，标量
            域表达式改写入此列表，由 solve_z3_constraints 在偏好消解前永久断言。
            tensor 参数的 range_value 是数据内容区间，仍按偏好静态参与消解。
        """
        static_range_value_expr_list = []
        scalar_range_value_attr_name = "range_value"
        list_tensor_range_value_attr_name = "range_value[0]"
        relation_params = list(self.case_input_map.keys())
        for param_name in relation_params:
            if param_name not in builder.var_map:
                logger.debug(
                    f"Skip range value constraint of undeclared param : '{param_name}'")
                continue
            param_attr = self.operator_rule_data.inputs.get(param_name)
            if param_attr is None:
                param_attr = self.operator_rule_data.outputs.get(param_name)
            if param_attr is None:
                continue
            param_range_value_constraint, value_type = DataHandleUtil.get_relevant_attribute_value(
                param_name, param_attr.allowed_range_value, "allowed_range_value")
            if param_range_value_constraint is None:
                continue
            param_type = self.case_input_map.get(param_name).type
            z3_param_type = DataMatchMap.Z3_VAR_TYPE_MAP.get(param_type, "tensor")
            if z3_param_type in ParamModelConfig.TENSOR_ATK_TYPE:
                range_value_attr_name = list_tensor_range_value_attr_name
            else:
                range_value_attr_name = scalar_range_value_attr_name
            param_range_value_expr_list = []
            for value_rule in param_range_value_constraint:
                if value_type == ParamRangeValueType.ENUM.value:
                    if value_rule is None:
                        param_range_value_expr_list.append(f"{param_name} is {value_rule}")
                    elif isinstance(value_rule, str):
                        param_range_value_expr_list.append(f"{param_name}.{range_value_attr_name} == '{value_rule}'")
                    elif isinstance(value_rule, list):
                        value_rule_expr_list = []
                        for val_index, val in enumerate(value_rule):
                            value_rule_expr_list.append(f"{param_name}[{val_index}] == {val}")
                        value_rule_expr_str = " and ".join(value_rule_expr_list)
                        value_rule_expr_str = f"({value_rule_expr_str})"
                        param_range_value_expr_list.append(value_rule_expr_str)
                    else:
                        param_range_value_expr_list.append(f"{param_name}.{range_value_attr_name} == {value_rule}")
                else:
                    if isinstance(value_rule, (list, tuple)) and len(value_rule) >= 2:
                        param_range_value_expr_list.append(
                            f"({param_name}.{range_value_attr_name} >= {value_rule[0]} and {param_name}.{range_value_attr_name} <= {value_rule[1]})")
                    elif isinstance(value_rule, (int, float, bool)):
                        # Some extracted torch_npu defaults are represented as
                        # an exact scalar even when the outer rule is tagged
                        # as range. Treat that as a singleton domain instead
                        # of calling len() on the scalar.
                        param_range_value_expr_list.append(
                            f"{param_name}.{range_value_attr_name} == {value_rule}"
                        )
                    else:
                        logger.error(
                            f"Param name : {param_name}, allowed range value is invalid, type : 'range', value : '{value_rule}'")
            param_range_value_expr = " or ".join(param_range_value_expr_list)
            if (hard_static_expr_list is not None
                    and z3_param_type not in ParamModelConfig.TENSOR_ATK_TYPE):
                # 标量取值域 → 硬约束通道，不参与冲突丢弃（防域外解，见
                # solve_z3_constraints 注释）
                hard_static_expr_list.append(param_range_value_expr)
            else:
                static_range_value_expr_list.append(param_range_value_expr)
        if check:
            self.choice_no_conflicts_expr(builder=builder, param_union_expr=constraint_exprs,
                                          param_static_expr_list=static_range_value_expr_list)
        else:
            constraint_exprs.extend(static_range_value_expr_list)

    def build_param_range_value_seed_constraint(self, constraint_exprs: List[str],
                                                builder: Z3ConstraintBuilder, check: bool = True) -> None:
        """把 list 型参数（attrs/scalars/tensors）的 per-row 取值钉入 Z3 求解。

        背景（aclnnAffineGrid theta.shape[0]==1 实证）：PICT 给 size.range_value
        分配的标量（如 128）传入 ListVar 后仅存入 _range_spec —— 既不构成约束
        （_add_initial_range_constraints 已禁用），也不参与求解。导致 size 元素
        仅剩 JSON 表达式约束，size[0] 贴 '0<x' 下界取 1，theta.shape[0] 恒为 1，
        per-row 多样性全链路丢失。dtype/format/shape/length 四个静态通道都读
        per-row 值，唯独 range_value 缺失 —— 本方法补上这条通道。

        # 按 Z3 变量类型分流：
            # - tensor / tensor_list：range_value 是数据内容区间，不走等值钉值（维持现状跳过）
            # - list（attrs/scalars 数组型）：走已有的「整数组等值」钉值（L850-861 现状保留）
            # - scalar（枚举型标量，如 groupListType/actType）：新增——组合层选定的枚举值
            #   必须以软静态种子钉入 Z3，否则在语义等价类（如 C-019 中 glt∈{0,1} 同分支）
            #   内被 Z3 模型偏好覆盖，组合多样性在物化层丢失（2026-10-17 glt 全灭为 1 实证）。

        安全性：走偏好静态通道（choice_core 冲突消解），种子与 JSON 约束冲突时
        丢弃种子保 JSON 约束，不会整 case UNSAT —— 与 dtype/length 通道同模式。
        """
        seed_static_value_expr_list = []
        relation_param = list(self.case_input_map.keys())
        for param in relation_param:
            if param not in builder.var_map:
                logger.debug(
                    f"Skip range value seed of undeclared param : '{param}'")
                continue
            case_input = self.case_input_map.get(param)
            # 这里处理标量参数
            z3_var_type = DataMatchMap.Z3_VAR_TYPE_MAP.get(case_input.type)
            if z3_var_type in ("tensor", "tensor_list"):
                logger.debug(
                    f"Range value seed skipped, tensor-type param uses content-range "
                    f"semantics, param name : '{param}', seed : '{case_input.range_values}'")
                continue
            if z3_var_type in ParamModelConfig.SCALAR_ATK_TYPE:
                scalar_seed = case_input.range_values
                # 仅构建「数值/布尔字面量」形态（组合层物化的枚举值）；profile 名
                # （'Pos' 等）与 None 不钉——它们本就不是具体取值
                if isinstance(scalar_seed, (int, float, bool)):
                    seed_expr = "{param_name}.range_value == {seed_value}".format(
                        param_name=param, seed_value=scalar_seed)
                    logger.debug(
                        f"Range value seed constraint (scalar), param name : '{param}', "
                        f"seed expr : '{seed_expr}'")
                    seed_static_value_expr_list.append(seed_expr)
                else:
                    logger.debug(
                        f"Range value seed skipped, non-literal scalar seed (profile name?), "
                        f"param name : '{param}', seed : '{scalar_seed}'")
                continue
            # 这里处理 list 型参数（attrs/scalars/tensors）；tensor/scalar 各有
            # 自己的取值通道（tensor 的 range_value 是数据内容区间，scalar 的
            # build_param_range_value_constraint 已按源 JSON 域处理）
            if case_input.type not in ParamModelConfig.LIST_ATK_TYPE:
                continue
            # tensorList类参数的取值范围如果是区间[-1,1]，不适合使用x.range_value = [-1,1]来表达，表达式左边是数组变量，后边是数值变量，
            # Z3无法将[-1,1]识别为数组，这类表达式不要加入求解模型，scalars/attrs 类型（如 tuningConfigOptional）不受影响，照常生成
            if DataMatchMap.Z3_VAR_TYPE_MAP.get(case_input.type) == "tensor_list":
                logger.debug(
                    f"Range value seed skipped, tensor_list param does not support "
                    f"'equal to list' form, param name : '{param}', "
                    f"seed : '{case_input.range_values}'")
                continue
            range_value_seed = case_input.range_values
            if range_value_seed is None:
                continue
            if isinstance(range_value_seed, list):
                if not range_value_seed:
                    continue
                # list 形态：整个数组的取值即 per-row 选择（如 alltoAllAxes 的
                # [-2,-1]）。元素需为数值字面量，profile 名（如 'Pos'）跳过
                if not all(isinstance(element, (int, float, bool)) for element in range_value_seed):
                    logger.debug(
                        f"Range value seed skipped, non-numeric elements, param name : '{param}', "
                        f"seed : '{range_value_seed}'")
                    continue
                seed_expr = "{param_name}.range_value == {seed_value}".format(
                    param_name=param, seed_value=range_value_seed)
            elif isinstance(range_value_seed, (int, float)):
                # 标量形态：维度代表值（如 SHAPE_DIM_VALUES 的 128），钉住首元素
                seed_expr = "{param_name}.range_value[0] == {seed_value}".format(
                    param_name=param, seed_value=range_value_seed)
            else:
                # profile 名（'Pos'/'Max' 等）或其他形态：无对应 Z3 钉住语义，跳过
                logger.debug(
                    f"Range value seed skipped, unsupported seed form, param name : '{param}', "
                    f"seed : '{range_value_seed}'")
                continue
            logger.debug(
                f"Range value seed constraint, param name : '{param}', seed expr : '{seed_expr}'")
            seed_static_value_expr_list.append(seed_expr)
        if check:
            self.choice_no_conflicts_expr(builder=builder, param_union_expr=constraint_exprs,
                                          param_static_expr_list=seed_static_value_expr_list)
        else:
            constraint_exprs.extend(seed_static_value_expr_list)

    def build_param_shape_len_constraint(self, constraint_exprs: List[str], builder: Z3ConstraintBuilder,
                                         check: bool = True,
                                         hard_static_expr_list: List[str] | None = None) -> None:
        """
        基于约束数据冲的dimension创建shape的len条件
        :param constraint_exprs: 约束表达式对象（会被原地修改）
        :param builder: Z3求解器构建器
        :param check: 是否立即执行冲突检测
        :param hard_static_expr_list: tensor 秩（len(shape)）静态表达式硬约束输出列表（可选）。
            tensor 维度是文档声明的结构硬约束，不允许在冲突消解中被当作偏好丢弃（防静默
            降秩：rank 表达式被丢后 shape 长度失去约束，解出 rank 1/2 的 self，设备
            CheckTbcShape 才失败）。传入时秩表达式写入此列表，由 solve_z3_constraints
            在偏好消解前永久断言；与硬约束集冲突时 whole solve UNSAT → 返回 False →
            上层按 param combination 轮换重试，快速失败不产错秩用例。
        """
        shape_len_static_value_expr_list = []
        relation_params = list(self.case_input_map.keys())
        for param_name in relation_params:
            # is_present=False 的参数不会在 Z3 声明（declare_param_in_z3 跳过），
            # 引用其 .shape 的静态式在 AST→Z3 转换期必抛异常，直接不生成。
            if param_name not in builder.var_map:
                logger.debug(
                    f"Skip shape len constraint of undeclared param : '{param_name}'")
                continue
            param_ori_data = self.operator_rule_data.inputs.get(
                param_name) if param_name in self.operator_rule_data.inputs else self.operator_rule_data.outputs.get(
                param_name)
            if param_ori_data is None:
                continue
            param_shape_dimension, _ = DataHandleUtil.get_relevant_attribute_value(param_name,
                                                                                   param_ori_data.dimensions,
                                                                                   "dimensions")
            # 如果参数的shape属性为None，表明该参数不是tensor，没有shape属性，不需要添加shape约束
            if param_shape_dimension is None:
                continue
            if isinstance(param_shape_dimension, list):
                param_shape_dimension = list(set(param_shape_dimension))
                shape_len_expr = f"len({param_name}.shape) in {param_shape_dimension}"
            elif isinstance(param_shape_dimension, int):
                shape_len_expr = f"len({param_name}.shape) == {param_shape_dimension}"
            else:
                logger.warning(f"Can't get valid tensor dimension data, param name : {param_name}")
                continue
            # 文档tensor的秩数值域（len(shape) in/== N）是结构硬约束，走 hard_static_expr_list
            # 由 solve_z3_constraints 以 perm_domain 永久断言（防静默降秩，见 docstring）。
            # 组合行的 dim_count 是 PICT 看不到跨参数关系式下的盲采先验，与 JSON 关系式
            # （如 len(biasOptional.shape) == 2 and ...）可能矛盾（实测 biasOptional 1 vs 2），
            # 故钉值走软静态通道：与硬约束冲突时由 choice_no_conflicts_expr_core 摘除
            # （_is_rank_pin 使其在丢弃序中垫底），秩由硬约束接管；硬约束集合自身矛盾
            # （文档秩域 × JSON 关系式互斥）则 whole solve UNSAT fail-fast，由用户修数据。
            intent_dim = None
            if self.param_combinations is not None:
                property_data = self.param_combinations.get(param_name)
                shape_property = getattr(property_data, "shape_property", None)
                intent_dim = getattr(shape_property, "dim_count", None)
            if (isinstance(param_shape_dimension, list)
                    and isinstance(intent_dim, int)
                    and intent_dim in param_shape_dimension):
                intent_expr = f"len({param_name}.shape) == {intent_dim}"
                shape_len_static_value_expr_list.append(intent_expr)
                logger.debug(
                    f"Rank intent pinned (soft), param name : '{param_name}', expr : '{intent_expr}'")
            if hard_static_expr_list is not None:
                hard_static_expr_list.append(shape_len_expr)
            else:
                shape_len_static_value_expr_list.append(shape_len_expr)

        if check:
            self.choice_no_conflicts_expr(builder=builder, param_union_expr=constraint_exprs,
                                          param_static_expr_list=shape_len_static_value_expr_list)
        else:
            constraint_exprs.extend(shape_len_static_value_expr_list)

    def build_param_shape_constraint(self, constraint_exprs: List[str],
                                     builder: Z3ConstraintBuilder, check: bool = True) -> None:
        """
        对于shape,如果该参数的parameter_constraints中shape约束没有axis_value的约束表达式，则不添加确定值的约束，避免约束冲突，
        此时将axis_value中的约束表达式添加至列表中，如果没有axis_value的约束表达式，则将shape当前取值添加至表达式列表
        :param constraint_exprs: 约束表达式对象（会被原地修改）
        :param builder: Z3求解器构建器
        :param check: 是否立即执行冲突检测
        """
        shape_static_value_expr_list = []
        relation_params = list(self.case_input_map.keys())
        for param_name in relation_params:
            if param_name not in builder.var_map:
                logger.debug(
                    f"Skip shape constraint of undeclared param : '{param_name}'")
                continue
            if param_name not in self.case_input_map:
                continue
            case_param_shape = self.case_input_map.get(param_name).shape
            # 如果参数的shape属性为None，表明该参数不是tensor，没有shape属性，不需要添加shape约束
            if case_param_shape is None:
                continue
            shape_static_value_expr_list.append(f"{param_name}.shape == {case_param_shape}")

        if check:
            self.choice_no_conflicts_expr(builder=builder, param_union_expr=constraint_exprs,
                                          param_static_expr_list=shape_static_value_expr_list)
        else:
            constraint_exprs.extend(shape_static_value_expr_list)

    def build_axis_plan_hard_exprs(self, builder: Z3ConstraintBuilder) -> List[str]:
        """dim_axes 分支：把轴计划产出的 shape 作为不可丢弃的硬断言。

        InputCaseConfig.layout 非空表示该张量来自 dim_axes 场景；此时 shape 已由
        配置确定，不能再作为软偏好被冲突消解丢弃。未在 Z3 中声明的参数
        （如缺席的可选参数）跳过，避免硬断言失败。
        """
        exprs: List[str] = []
        for param_name, case_input in self.case_input_map.items():
            layout = getattr(case_input, "layout", None)
            shape = getattr(case_input, "shape", None)
            if not layout or not shape:
                continue
            if param_name not in builder.var_map:
                continue
            exprs.append(f"len({param_name}.shape) == {len(shape)}")
            for index, value in enumerate(shape):
                exprs.append(f"{param_name}.shape[{index}] == {int(value)}")
        exprs.extend(self._build_layout_plan_pin_exprs(builder))
        return exprs

    def _build_layout_plan_pin_exprs(self, builder: Z3ConstraintBuilder) -> List[str]:
        """把 dim_axes 布局计划的驱动属性钉死到初值。

        layout 参数（如 layout_q/layout_kv）与 shape_key_params（如 quant_mode）
        是 shape 的驱动属性：轴计划已经按初值建好 shape，求解阶段若再改写这些
        属性，就会出现“shape 用 A 布局、属性写 B 布局”的自相矛盾用例（PA 场景
        block_size/KV_N 错位、MxFP8 descale 被写成 per-tensor 等）。这里像 shape
        一样把它们作为硬等式断言；与该计划冲突的组合会被判 UNSAT 并在上层换下一
        个组合，而不是静默改写布局。
        """
        scene = getattr(self, "dim_axes_scene", None)
        if scene is None:
            return []
        driver_names: List[str] = []
        for name in list(scene.effective_layout_params) + list(scene.shape_key_params):
            if name not in driver_names:
                driver_names.append(name)
        for variant in scene.shape_variants:
            for name in variant.when:
                if name not in driver_names:
                    driver_names.append(name)
        # attr_axes（如 max_seqlen_q=Q_Smax）由轴计划派生，必须钉死，避免被求解器改写。
        for name in getattr(scene, "attr_axes", None) or {}:
            if name not in driver_names:
                driver_names.append(name)
        # layout_out / layout_q_descale 等也是按布局计划固定的结构性属性，
        # 一起钉住，避免只钉 q/kv 时输出/descale 的 layout 与 shape 失配。
        for name in self.case_input_map:
            if "layout" in str(name).lower() and name not in driver_names:
                driver_names.append(name)
        exprs: List[str] = []
        for name in driver_names:
            case_input = self.case_input_map.get(name)
            if case_input is None or name not in builder.var_map:
                continue
            value = getattr(case_input, "range_values", None)
            if isinstance(value, list):
                if not value:
                    continue
                value = value[0]
            if not isinstance(value, (bool, int, float, str)):
                continue
            exprs.append(f"{name}.range_value == {value!r}")
        return exprs

    def build_param_format_constraint(self, constraint_exprs: List[str],
                                      builder: Z3ConstraintBuilder, check: bool = True) -> None:
        """
        查找是否有参数的format属性取值已确定，如果有，是否和已有的规则冲突，如不冲突，则添加为求解条件，避免每次求解结构都相同，如冲突，则不添加
        :param constraint_exprs: 约束表达式对象（会被原地修改）
        :param builder: Z3求解器构建器
        :param check: 是否立即执行冲突检测
        """
        format_static_value_expr_list = []
        relation_param = list(self.case_input_map.keys())
        for param in relation_param:
            if param not in builder.var_map:
                logger.debug(
                    f"Skip format constraint of undeclared param : '{param}'")
                continue
            if self.case_input_map.get(param).format is not None:
                format_static_value_expr_list.append(f"{param}.format == '{self.case_input_map.get(param).format}'")
        if check:
            self.choice_no_conflicts_expr(builder=builder, param_union_expr=constraint_exprs,
                                          param_static_expr_list=format_static_value_expr_list)
        else:
            constraint_exprs.extend(format_static_value_expr_list)

    def build_param_length_constraint(self, constraint_exprs: List[str],
                                      builder: Z3ConstraintBuilder, check: bool = True) -> None:
        length_static_value_expr_list = []
        relation_param = list(self.case_input_map.keys())
        for param in relation_param:
            if param not in builder.var_map:
                logger.debug(
                    f"Skip length constraint of undeclared param : '{param}'")
                continue
            case_param = self.case_input_map.get(param)
            if case_param.type not in ParamModelConfig.LIST_ATK_TYPE:
                continue
            # array_length_expr 产出的长度偏好是关系表达式（如 query.shape[0] + 1），
            # 与 shape 一起交给 Z3 求解，避免生成期锚点 shape 被后续改写导致不一致。
            param_property = self.param_combinations.get(param) if self.param_combinations else None
            length_pref_expr = getattr(param_property, "length_pref_expr", None)
            if length_pref_expr:
                logger.debug(
                    f"******************* param.length_pref : len({param}) == {length_pref_expr} ******************")
                length_static_value_expr_list.append(f"len({param}) == {length_pref_expr}")
            elif case_param.length is not None:
                logger.debug(
                    f"******************* param.length : len({param}) == {case_param.length} ******************")
                length_static_value_expr_list.append(f"len({param}) == {case_param.length}")
        if check:
            self.choice_no_conflicts_expr(builder=builder, param_union_expr=constraint_exprs,
                                          param_static_expr_list=length_static_value_expr_list)
        else:
            constraint_exprs.extend(length_static_value_expr_list)

    def _shape_dim_cap_exempt_params(self, builder: Z3ConstraintBuilder, constraints) -> set:
        """找出不加"65535"限制的 tensor 参数。

        只有从词表类参数出发的才不加限制：
        一是按参数名查到的 shape 候选池在 SHAPE_DIM_CAP_EXEMPT_POOLS 里（如词表大小池，本身就有 100000、150000 这样的值）；
        二是和这类参数整个 shape 相等（``X.shape == Y.shape``）的参数，两者的维必须相同，限制它就等于限制了前者。
        两个都是普通参数的 ``X.shape == Y.shape`` 不在此列，两边都照常限制。
        """
        # 候选池按参数名查：优先复用组合阶段建好的模型，没有就新建一个
        shape_model = (getattr(getattr(self, "case_generate_instance", None), "param_shape_instance", None)
                       or ParamShapeModel(self.operator_name))
        tensors = {name for name, var in builder.var_map.items()
                   if getattr(var, "type", None) in ("tensor", "tensor_list")}
        exempt = {name for name in tensors
                  if shape_model.get_strategy_pool(ParamShapeRoleRules.TYPICAL.value, name)[2]
                  in ParamModelConfig.SHAPE_DIM_CAP_EXEMPT_POOLS}
        partners = defaultdict(set)
        for constraint in constraints or []:
            expr = getattr(constraint, "expr", None)
            if not isinstance(expr, str) or not expr.strip():
                continue
            try:
                replaced = ExpressionPreprocessor.apply_keyword_replace(expr)
                if not ExpressionPreprocessor.validate_expression(replaced, self._expr_param_names):
                    continue
                tree = ExpressionPreprocessor.parse_expression(replaced, self._expr_param_names)
            except Exception:  # noqa: BLE001 表达式解析失败就跳过这条
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.Eq)):
                    continue
                names = [operand.value.id for operand in [node.left, *node.comparators]
                         if isinstance(operand, ast.Attribute) and operand.attr == "shape"
                         and isinstance(operand.value, ast.Name) and operand.value.id in tensors]
                for name in names:
                    partners[name].update(names)
        stack = list(exempt)
        while stack:
            for name in partners.get(stack.pop(), ()):
                if name not in exempt:
                    exempt.add(name)
                    stack.append(name)
        if exempt:
            logger.info(f"[DimCap] tensor params without 65535 cap (exempt pool / shape-equal partners) "
                        f": '{sorted(exempt)}'")
        return exempt

    def build_shape_dim_cap_constraint(self, constraint_exprs: List[str], builder: Z3ConstraintBuilder,
                                       exempt_params: set) -> None:
        """给每个 tensor 加一条"所有维都不超过 65535"的求解条件。

        候选池给出的初值本来不超过 65535，但初值和文档约束冲突被丢弃后，Z3 会重新取值，可能取到接近 1 亿。
        这条条件只在和文档约束冲突时才丢弃，所以文档要求某一维更大时仍然按文档取值。
        每个 tensor 只写一条 all(...)、不按维拆开：按维拆开在高维算子上条件数太多，会明显拖慢求解。
        """
        cap = ParamModelConfig.TENSOR_SHAPE_MAX_VALUE
        if GlobalConfig.ATK_COVERAGE_SHAPE_DIM_CAP:
            # 新路径（atk_coverage）：单维上限放宽到 262145（39 个优选轴值里最大的）。
            # 旧路径该标志为 None，仍是 65535。
            cap = int(GlobalConfig.ATK_COVERAGE_SHAPE_DIM_CAP)
        elif GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT:
            # dim_axes 命中算子：张量维由场景决定，可合法超过 65535（如 Q_T=B*Q_S）。
            # 跳过每维 65535 兜底，避免与场景固定维（perm_domain）冲突导致 unsat。
            return
        constraint_exprs.extend(
            f"all(d <= {cap} for d in {name}.shape)"
            for name, var in builder.var_map.items()
            if getattr(var, "type", None) in ("tensor", "tensor_list") and name not in exempt_params)

    def set_param_is_present(self, builder: Z3ConstraintBuilder):
        """
        设置求解器中is_present的取值，因为在组合生成阶段，已根据allowed_range_value和部分is_None表达式，预处理参数的is_present取值，
        这里直接取组合中参数的is_present取值
        :param builder: z3求解器实例
        """
        for param_name in self.case_input_map:
            param_property_data = self.param_combinations.get(param_name)
            if param_property_data is None:
                is_present_value = False
            else:
                is_present_value = param_property_data.is_present if hasattr(param_property_data,
                                                                             "is_present") else False
            if param_name not in builder.var_map:
                continue
            builder.solver.add(builder.var_map[param_name].is_present == is_present_value)

    def solve_no_present_param_in_constraint(self, constraints):
        """
        对于表达式中的 is None 和 is not None,根据is_present属性进行后处理，如果is_present为False,则将表达式中的和此参数相关的子表达式，
        如x is None 整个替换为True
        """
        constraint_after_solve_none = []
        existing_params = set()
        if self.param_combinations is not None:
            for param_name, property_data in self.param_combinations.items():
                if property_data.is_present:
                    existing_params.add(param_name)

        for constraint in constraints:
            # 处理当前参数和约束相关的参数，如果参数不在case_input_map中，则认为其is_present为False
            expr_ori = constraint.expr
            if expr_ori is None or expr_ori.strip() == "":
                continue
            logger.debug("Solve none in constraint : ")
            logger.debug(f"     ori expr : '{expr_ori}'")
            new_expr = remove_missing_param_exprs(
                expression=expr_ori, existing_params=existing_params,
                param_names=self._expr_param_names)
            logger.debug(f"after replace : '{new_expr}'")
            constraint_solve_none = copy.deepcopy(constraint)
            constraint_solve_none.expr = new_expr
            constraint_after_solve_none.append(constraint_solve_none)
        return constraint_after_solve_none

    def _length_coupled_params(self, z3_constraints) -> set:
        """返回"长度被跨参数约束引用"的参数名集合。

        这些参数的长度若在变量声明期被硬钉（TensorListVar 的
        solver.add(self.length == 组合值) / ListVar 的
        solver.add(z3.Length(z3_var) == 组合值)），则约束中跨参数长度等式
        （如 len(x) == len(weight) == len(out)）退化为常数间算术 → 必然
        UNSAT；而组合阶段的长度偏好走 choice_no_conflicts_expr_core 的
        【软】约束通道，无权剔除 base 中的硬钉。将此类参数置 length=None
        交 Z3 自由求解；PICT 组合值仍由 build_param_length_constraint 以
        软静态保留，一致时优先、冲突时自动放宽。

        参数引用提取复用 CombinationConstraintGenerate._FACTOR_REF_RE
        （param.attr 形态）并上 len(P) 直接引用的并集，避免裸标识符正则
        把 len/shape/min 等函数名与属性名误计为参数。
        """
        operator_params = set(self.case_input_map.keys())
        coupled: set = set()
        for constraint in z3_constraints or []:
            expr = getattr(constraint, "expr", "") or ""
            if not expr:
                continue
            params_in_expr = {
                match.group("prev")
                for match in CombinationConstraintGenerate._FACTOR_REF_RE.finditer(expr)
                if match.group("prev")
            }
            params_in_expr |= set(self._LEN_REF_RE.findall(expr))
            params_in_expr &= operator_params
            if len(params_in_expr) < 2:  # 只认跨参数表达式
                continue
            for param_name in self._LEN_REF_RE.findall(expr):
                if param_name in operator_params and (params_in_expr - {param_name}):
                    coupled.add(param_name)
        return coupled

    def _static_lengths_for_unroll(self, constraints, free_len) -> dict:
        """收集可静态确定长度的 list 参数，供 all()/any() 定长展开。

        两类来源（都要求参数在本组合中 present 且 Z3 类型为 list/Seq）：
        - 变量声明期已硬钉的组合长度（非 free-length 参数的 `length`）；
        - 合取约束里唯一可推的 `len(p) == N` / `len(p) == len(q)` 常量。
        free-length 参数的组合长度是 PICT 软偏好，不能当作硬事实。
        """
        hard_lengths = {}
        for param_name, param_info in self.case_input_map.items():
            if param_name in free_len:
                continue
            if DataMatchMap.Z3_VAR_TYPE_MAP.get(param_info.type) != "list":
                continue
            combination = self.param_combinations.get(param_name) if self.param_combinations else None
            if combination is not None and not combination.is_present:
                continue
            length = getattr(param_info, "length", None)
            if _is_static_int(length) and length >= 1:
                hard_lengths[param_name] = length
        return resolve_static_lengths(
            [getattr(constraint, "expr", "") or "" for constraint in constraints or []],
            hard_lengths,
            self._expr_param_names,
        )

    def _param_ori_data(self, param_name):
        """按名字取参数卡：inputs 优先，其次 outputs。"""
        if param_name in self.operator_rule_data.inputs:
            return self.operator_rule_data.inputs.get(param_name)
        return self.operator_rule_data.outputs.get(param_name)

    def _static_length_max_for_unroll(self, constraints=None, builder=None) -> dict:
        """收集列表参数的长度上限，供 ``range(len(p))`` / ``sum()`` 展开推导静态窗口。

        取值优先级（与维度个数上限的文档档同构，实现在 ``length_bounds.resolve_length_upper``，
        与取证脚本 ``scripts/verify_relation_exprs.py`` 共用同一份代码）：
        ① 文档 ``array_length`` 声明的上限（枚举取 max / 区间取最大上端）；
        ② 合取约束里 ``len(p) <= N`` / ``< N`` / ``in [...]`` 推出的上界（含链式比较；
        精确长度 ``len(p) == N`` 归 ``_static_lengths_for_unroll`` 管，这里顺带也能得到
        同样的界）。两档都没有则不登记（列表长度没有兜底档），转换器随之拒绝展开该
        表达式（fail-closed）。

        上界超过静态展开阈值时，只有作为 ``sum()`` 窗口的参数才截断到阈值
        （``length_bounds.resolve_unroll_window``），其余参数照旧不登记、量词保持原样。
        截断后 ``len(p) <= 阈值`` 与文档档上界一并并入硬断言：冲突消解会丢弃软表达式，
        丢弃后展开只覆盖 ``[0, 界)``，原不等式被悄悄削弱。

        :param constraints: 本轮 ``constraints_in_parameters`` 条目（取 ``.expr``）
        :param builder: 已建好的求解器，用于跳过未声明的参数
        :return: 参数名 -> 长度上界
        """
        length_max = {}
        self._len_hard_exprs = []
        exprs = [getattr(constraint, "expr", "") or "" for constraint in constraints or []]
        sum_refs = sum_window_len_refs(exprs)
        for param_name in sorted(_len_ref_names(exprs)):
            param_info = self.case_input_map.get(param_name)
            if param_info is None or DataMatchMap.Z3_VAR_TYPE_MAP.get(
                    getattr(param_info, "type", None)) not in ("list", "tensor_list"):
                continue
            combination = self.param_combinations.get(param_name) if self.param_combinations else None
            if combination is not None and not combination.is_present:
                continue
            if builder is not None and param_name not in builder.var_map:
                continue
            # ① 文档 array_length；推不出再看 ② 约束文本（文档优先、不回退）。
            # 取值优先级、阈值与截断范围统一在 length_bounds，取证脚本调同一份实现。
            param_ori_data = self._param_ori_data(param_name)
            bound, declared = resolve_unroll_window(
                param_name,
                getattr(param_ori_data, "array_length", None) if param_ori_data else None,
                exprs,
                allow_clamp=param_name in sum_refs)
            if bound is None:
                continue
            if declared is not None:
                logger.warning(
                    f"[Unroll] list length bound for '{param_name}' narrowed to {bound} : "
                    f"declared upper bound {declared} exceeds the static unroll limit, "
                    f"generation is limited to len({param_name}) <= {bound}")
            length_max[param_name] = bound
            self._len_hard_exprs.append(f"len({param_name}) <= {bound}")
        if length_max:
            logger.debug(f"[Unroll] Static list length bounds: {length_max}")
        return length_max

    def _rank_max_from_doc(self) -> dict:
        """文档 `dimensions` 声明的维度个数上限，已由
        ``build_param_shape_len_constraint`` 硬断言，不会被冲突消解丢弃。
        """
        rank_max = {}
        for param_name in self.case_input_map.keys():
            param_ori_data = (self.operator_rule_data.inputs.get(param_name)
                              if param_name in self.operator_rule_data.inputs
                              else self.operator_rule_data.outputs.get(param_name))
            if param_ori_data is None:
                continue
            dims, _ = DataHandleUtil.get_relevant_attribute_value(
                param_name, param_ori_data.dimensions, "dimensions")
            if isinstance(dims, int) and not isinstance(dims, bool):
                values = [dims]
            elif isinstance(dims, list):
                values = [v for v in dims if isinstance(v, int) and not isinstance(v, bool)]
            else:
                # None / 非法形态：推不出维度个数上限，对应量词保持原样。
                continue
            if values:
                # tensor_list 的 ``p.shape`` 落到单个元素的 shape seq 常量
                # ``<name>.elem.shape``（TensorListVar.elem_shape），普通 tensor 才是
                # ``<name>.shape``。键必须与 param_var_definition 一致，否则转换器
                # 查表落空、range() 量词不会展开（ScatterList C-002 实测）。
                case_input = self.case_input_map.get(param_name)
                z3_type = DataMatchMap.Z3_VAR_TYPE_MAP.get(
                    getattr(case_input, "type", None)) if case_input is not None else None
                suffix = "elem.shape" if z3_type == "tensor_list" else "shape"
                rank_max[f"{param_name}.{suffix}"] = max(values)
        return rank_max

    def _static_rank_max_for_unroll(self, constraints=None, builder=None) -> dict:
        """收集维度个数上限，供 range() 量词守护式展开。

        取值优先级：文档 `dimensions` 声明的上限 → 约束里 `len(p.shape) <= N` / `in [...]`
        推出的上限 → 默认 ``DEFAULT_TENSOR_SHAPE_DIM_MAX``（与 PICT 组合期口径一致）。

        后两者的界由本层推出，调用方须并入 domain_static 硬断言：冲突消解会丢弃软表达式，
        丢弃后展开只覆盖 `[0, 界)`，原约束被悄悄削弱。

        :param constraints: 本轮 ``constraints_in_parameters`` 条目（取 ``.expr``）
        :param builder: 已建好的求解器，用于跳过未声明的参数
        :return: ``"<param>.shape"`` -> 上界
        """
        rank_max = self._rank_max_from_doc()
        self._rank_hard_exprs = []
        exprs = [getattr(constraint, "expr", "") or "" for constraint in constraints or []]
        for param_name in sorted(_shape_ref_names(exprs)):
            key = f"{param_name}.shape"
            if key in rank_max:
                continue
            case_input = self.case_input_map.get(param_name)
            # tensor_list 的界只认文档（elem.shape 断言路径未验证）
            if case_input is None or DataMatchMap.Z3_VAR_TYPE_MAP.get(
                    getattr(case_input, "type", None)) != "tensor":
                continue
            if builder is not None and param_name not in builder.var_map:
                continue
            bound = _rank_upper_from_exprs(exprs, param_name)
            if bound is None:
                bound = ParamModelConfig.DEFAULT_TENSOR_SHAPE_DIM_MAX
            if not 1 <= bound <= MAX_STATIC_UNROLL:
                continue
            rank_max[key] = bound
            self._rank_hard_exprs.append(f"len({param_name}.shape) <= {bound}")
        if self._rank_hard_exprs:
            logger.debug(f"[Unroll] Static shape rank bounds: {rank_max}")
        return rank_max

    def _static_scalar_ranges_for_unroll(self, constraints, builder) -> dict:
        """从硬约束解析标量参数的取值区间，供 range() 量词的符号界展开。

        只认合取上下文里的四种形态（``p`` 指 ``p.range_value`` 或裸参数名）：
        ``lo <= p <= hi``（含链式）、``p <= hi``、``lo <= p``、``p in [v1, ...]``。
        边界表达式必须能用 ``_int_bounds`` 推出静态区间（如 ``len(x.shape) - 1``，
        依赖已登记的维度个数上限）；推不出就整条丢弃，宁可不展开。

        这些区间展开时会一并断言进求解器，所以本方法只决定「能否展开」，
        不改变约束本身的强弱。

        :return: param -> (lo, hi)
        """
        converter = ASTtoZ3Converter(builder)
        lower_bounds, upper_bounds = {}, {}

        def note_lower(name, value):
            lower_bounds[name] = max(lower_bounds.get(name, value), value)

        def note_upper(name, value):
            upper_bounds[name] = min(upper_bounds.get(name, value), value)

        def expr_bounds(node):
            try:
                converted = converter.visit(node)
            except Exception:  # noqa: BLE001 推导期失败只是放弃展开
                return None
            if converted is None:
                return None
            return converter._int_bounds(converted)

        def param_name(node):
            """比较项是标量参数取值时返回参数名。"""
            if isinstance(node, ast.Attribute) and node.attr == "range_value" \
                    and isinstance(node.value, ast.Name):
                return node.value.id
            if isinstance(node, ast.Name):
                return node.id
            return None

        def is_scalar(name):
            case_input = self.case_input_map.get(name)
            if case_input is None:
                return False
            return DataMatchMap.Z3_VAR_TYPE_MAP.get(getattr(case_input, "type", None)) == "scalar"

        for constraint_expr in constraints or []:
            text = getattr(constraint_expr, "expr", None)
            if not isinstance(text, str) or not text.strip():
                continue
            try:
                tree = ExpressionPreprocessor.parse_expression(
                    text, self._expr_param_names)
            except SyntaxError:
                continue
            if not _is_conjunctive(tree):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Compare):
                    continue
                left, ops = node.left, node.ops
                for op, right in zip(ops, node.comparators):
                    if isinstance(op, ast.In) and isinstance(right, (ast.List, ast.Tuple)):
                        name = param_name(left)
                        values = [item.value for item in right.elts
                                  if isinstance(item, ast.Constant)
                                  and isinstance(item.value, int)
                                  and not isinstance(item.value, bool)]
                        if name and is_scalar(name) and len(values) == len(right.elts) and values:
                            note_lower(name, min(values))
                            note_upper(name, max(values))
                        left = right
                        continue
                    if not isinstance(op, (ast.LtE, ast.Lt, ast.GtE, ast.Gt)):
                        left = right
                        continue
                    # `left <op> p` → 由 left 定界；`p <op> right` → 由 right 定界。
                    # 取边界的保守端当超集：下界用 min(left)，上界用 max(right)，
                    # 严格不等式因此天然成立（只是区间略宽，不改变约束力）。
                    left_name, right_name = param_name(left), param_name(right)
                    if right_name and is_scalar(right_name):
                        bounds = expr_bounds(left)
                        if bounds is not None:
                            if isinstance(op, (ast.LtE, ast.Lt)):
                                note_lower(right_name, bounds[0])
                            else:
                                note_upper(right_name, bounds[1])
                    elif left_name and is_scalar(left_name):
                        bounds = expr_bounds(right)
                        if bounds is not None:
                            if isinstance(op, (ast.LtE, ast.Lt)):
                                note_upper(left_name, bounds[1])
                            else:
                                note_lower(left_name, bounds[0])
                    left = right

        ranges = {}
        for name in set(lower_bounds) & set(upper_bounds):
            lo, hi = lower_bounds[name], upper_bounds[name]
            if lo <= hi:
                ranges[name] = (lo, hi)
        return ranges

    def declare_param_in_z3(self, builder: Z3ConstraintBuilder, is_print_log=False, free_length_params=None):
        """
        声明每个变量，指定变量的type(Tensor, scalar，list)，以及数据类型(float, int, string, bool)
        :param is_print_log: 日志中是否打印详细信息
        :param builder: z3求解器实例
        :param free_length_params: 长度交由Z3自由求解的参数名集合（长度被跨参数
            约束引用的参数）。这些参数声明期不硬性设置length属性值，PICT 组合值仍经
            build_param_length_constraint 以软静态偏好保留，一致时优先、冲突时放宽。
        :return: None
        """
        free_length_params = free_length_params or set()
        for param_name in self.case_input_map.keys():
            param_info = self.case_input_map.get(param_name)
            if not param_info:
                continue
            param_property_data = self.param_combinations.get(param_name)
            is_present_value = (True if param_name in self.operator_rule_data.outputs
                                else (param_property_data.is_present
                                      if param_property_data is not None else False))
            if not is_present_value:
                continue
            param_type = param_info.type
            z3_param_type = DataMatchMap.Z3_VAR_TYPE_MAP.get(param_type, "tensor")
            param_dtype = param_info.dtype
            param_length = param_info.length
            range_values = self.case_input_map.get(param_name).range_values
            if param_type in ParamModelConfig.TENSOR_ATK_TYPE:
                dtype_domain = self.dtype_domain_data.get(param_name)
                format_domain = self.format_domain_data.get(param_name)
                # tensor 分支：仅 tensor_list 接受 length；被跨参数长度关系引用的
                # 参数（free_length_params）不硬钉，交 Z3 求解（普通 tensor 维持
                # 原语义传 None）
                length_arg = (None if z3_param_type != "tensor_list" or param_name in free_length_params
                              else param_length)
                builder.declare_var(param_name, type_hint=z3_param_type, dtype=param_dtype, allowed_dtypes=dtype_domain,
                                    allowed_formats=format_domain, range_value=range_values,
                                    length=length_arg, is_print_log=is_print_log)
            else:
                # 非 tensor 分支：list 类型（scalars/attrs，aclIntArray 等）的
                # ListVar 构造期同样 z3.Length(z3_var) == length 硬钉，存在与
                # tensor_list 同构的跨参数 UNSAT 风险，按同一规则释放；scalar
                # 类型不接收 length（declare_var 工厂截断），显式传 None 消除误导
                length_arg = (None
                              if z3_param_type != "list" or param_name in free_length_params
                              else param_length)
                builder.declare_var(param_name, z3_param_type, dtype=param_dtype, range_value=range_values,
                                    length=length_arg, is_print_log=is_print_log)

        self.set_param_is_present(builder)

    def _post_check_tensor_rank_and_elements(self) -> bool:
        """落盘前用真 Python 语义复核 tensor 秩与元素总数（防静默降秩回归）。

        消费 case_expr_evaluator 的 build_namespace/eval_constraint，对每个 tensor 参数
        按文档声明 dimensions 复核 len(param.shape)（int → ==，list → in），并以真
        Python 乘积复核元素总数不超过 TENSOR_TENSOR_ELEMENT_LIMIT。任一不满足即返回
        False，交由上层拒产该 case（快速失败，不落错秩/超限用例）。eval 本身失败
        （ok=None，如 shape 为 None、expr 含未暴露属性）按 fail-open 跳过，不阻断。
        """
        namespace = build_namespace(self.case_input_map)
        element_limit = ParamModelConfig.TENSOR_TENSOR_ELEMENT_LIMIT
        for param_name, case_param in self.case_input_map.items():
            case_param_shape = getattr(case_param, "shape", None)
            if case_param_shape is None:
                continue
            param_ori_data = self.operator_rule_data.inputs.get(
                param_name) if param_name in self.operator_rule_data.inputs else self.operator_rule_data.outputs.get(
                param_name)
            if param_ori_data is None:
                continue
            param_shape_dimension, _ = DataHandleUtil.get_relevant_attribute_value(
                param_name, param_ori_data.dimensions, "dimensions")
            if param_shape_dimension is None:
                continue
            if isinstance(param_shape_dimension, list):
                rank_expr = f"len({param_name}.shape) in {list(set(param_shape_dimension))}"
            elif isinstance(param_shape_dimension, int):
                rank_expr = f"len({param_name}.shape) == {param_shape_dimension}"
            else:
                continue
            ok, err = eval_constraint(rank_expr, namespace)
            if ok is False:
                logger.error(
                    f"Post-check tensor rank violated, operator name : '{self.operator_name}', "
                    f"param name : '{param_name}', shape : {case_param_shape}, expr : '{rank_expr}'")
                return False
            if ok is None:
                logger.warning(
                    f"Post-check tensor rank eval skipped (fail-open), param name : '{param_name}', "
                    f"expr : '{rank_expr}', err : '{err}'")
            try:
                product = 1
                for dim in case_param_shape:
                    product *= int(dim)
            except (TypeError, ValueError) as e:
                logger.warning(
                    f"Post-check tensor elements skipped (fail-open), param name : '{param_name}', "
                    f"shape : {case_param_shape}, err msg : '{str(e)}'")
                continue
            if not GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT and product > element_limit:
                logger.error(
                    f"Post-check tensor elements exceeded limit, operator name : '{self.operator_name}', "
                    f"param name : '{param_name}', shape : {case_param_shape}, "
                    f"elements : {product}, limit : {element_limit}")
                return False
        return True

    def _open_length_params(self) -> set:
        """找出文档没有写 array_length 的列表参数（只算本次组合里会出现的参数）。

        这些参数的长度交给 Z3 求解：组合行没给长度的先设成 1，只作为偏好，冲突时可以丢掉；
        组合行给了长度（值域传播或组合阶段推导来的）就沿用。要不要加候选上限由
        _open_length_bounds 决定：约束已经把长度唯一确定的参数不加；
        组合行长度更大的参数把上限放宽到行里的值（最多到 GlobalConfig.LENGTH_ROW_RAISE_MAX）。
        """
        result = set()
        for param_name, param_info in self.case_input_map.items():
            if param_info.type not in ParamModelConfig.LIST_ATK_TYPE:
                continue
            combination = self.param_combinations.get(param_name) if self.param_combinations else None
            if combination is not None and not combination.is_present:
                continue
            param_ori_data = self._param_ori_data(param_name)
            declared = parse_array_length_upper(
                getattr(param_ori_data, "array_length", None) if param_ori_data else None)
            if declared is None:
                result.add(param_name)
        return result

    @staticmethod
    def _open_bound_expr(name: str, bound: int) -> str:
        """未声明长度参数的上限表达式，断言和登记窗口共用同一份文本。"""
        return f"len({name}) <= {bound}"

    @staticmethod
    def _domain_track_name(domain_expr: str) -> str:
        """硬断言的跟踪名，用来在 unsat core 里认出是哪条域约束。"""
        return f"perm_domain:{domain_expr[:50]}"

    def _open_length_bounds(self, open_len, builder, static_lengths, length_max, open_bound) -> Dict[str, int]:
        """给未声明长度的参数算出要登记的长度上限（同一批值后面会作为硬约束加入求解器）。

        约束已经把长度唯一确定的参数（static_lengths）不加上限：它已经被钉死，
        再压上限只会让它必然无解。

        组合行已经给出更大的长度（来自值域传播或候选推导）时，上限放宽到行里的长度：
        上限是硬约束，行里的长度只是偏好，压在候选上限会把这一行本来能覆盖的大长度全部丢掉。
        行里的长度超过 GlobalConfig.LENGTH_ROW_RAISE_MAX 时仍按候选上限处理：
        放得太宽会让 all()/any() 按长列表展开，实测 128 行稳定超时（aclnnSparseLightningIndexerGradKLLossV2 90s → 666s）。
        """
        bounds: Dict[str, int] = {}
        raise_max = min(MAX_STATIC_UNROLL, int(GlobalConfig.LENGTH_ROW_RAISE_MAX))
        for param_name in sorted(open_len):
            if param_name not in builder.var_map or param_name in static_lengths:
                continue
            row_length = getattr(self.case_input_map.get(param_name), "length", None)
            bound = open_bound
            if _is_static_int(row_length) and open_bound < row_length <= raise_max:
                bound = row_length
            bounds[param_name] = min(length_max.get(param_name, bound), bound)
        return bounds

    def _unsat_core_has_open_bound(self, builder) -> bool:
        """判断整体求解无解是不是长度上限造成的。

        上限约束是以 ``perm_domain:len(p) <= N`` 的名字加入求解器的。只有 unsat core（冲突原因集合）
        里出现这类名字，才说明去掉上限可能解开，值得重试。取不到 core 时按“可能有关”处理，宁可多试一次。
        """
        tracks = getattr(self, "_open_bound_tracks", None) or set()
        if not tracks:
            return False
        try:
            core = builder.solver.unsat_core()
        except Exception:  # noqa: BLE001 取不到 core 时按“可能有关”处理
            return True
        # 每个跟踪名对应一个新建的 Boolean 常量，str() 拿到的就是断言名
        return any(str(ref) in tracks for ref in core)

    def solve_z3_constraints(self, z3_constraints: List[InterParamConstraint]):
        """
        针对所有的参数关联表达式，使用z3求解器求解
        :param: z3_constraints: 表达式列表，包含所有需要求解的表达式
        """
        open_len = self._open_length_params()
        # 先带上长度上限解一次：有上限时 range(len(p)) / sum() 能按固定窗口展开，大部分情况更快。
        # 只有整体无解、并且冲突原因里确实有上限约束时，才去掉上限再解一次，避免把合法的大长度封死。
        # 超时（unknown）、求解前的失败、以及和上限无关的无解（这一行本来就无解）都不重试，
        # 免得白跑一遍完整求解。
        bound = length_candidate_max() if open_len else None
        if self._solve_z3_constraints_once(z3_constraints, open_bound=bound, open_len=open_len):
            return True
        if not open_len or self._last_solve_status != z3.unsat or not self._last_solve_bound_hit:
            return False
        logger.info("Open-length bound left the case unsolved; retry once without the bound")
        return self._solve_z3_constraints_once(z3_constraints, open_bound=None, open_len=open_len)

    def _solve_z3_constraints_once(self, z3_constraints: List[InterParamConstraint], open_bound: int | None,
                                   open_len: set | None = None):
        """执行一次完整求解。

        open_bound 是未声明长度参数的上限，None 表示不加；其余和 solve_z3_constraints 一样。
        open_len 由调用方传入（solve_z3_constraints 只算一次，重试时沿用同一份）；直接调用传 None 会自己算。

        失败时把整体求解结论记在 self._last_solve_status（z3.unsat / z3.unknown / None）和
        self._last_solve_bound_hit（是否因为上限才无解），供 solve_z3_constraints 判断要不要去掉上限重解。
        """
        self._last_solve_status = None
        self._last_solve_bound_hit = False
        self._open_bound_tracks: set = set()
        logger.info(f"Start solving solution of constraints by Z3, operator name : {self.operator_name}")
        builder = Z3ConstraintBuilder()
        # 文档没写长度的列表参数：声明变量时不要硬钉 length，交给 Z3 求解；
        # 组合行也没给长度的先设成 1，只作为软偏好，预检或冲突消解时可以丢掉。
        # 这样预检能拿到确定长度，不会在“长度未知”上来回消解冲突。
        if open_len is None:
            open_len = self._open_length_params()
        for param_name in open_len:
            if self.case_input_map[param_name].length is None:
                self.case_input_map[param_name].length = ParamModelConfig.DEFAULT_LIST_LENGTH
        if open_len:
            logger.info(f"Open lengths (array_length not declared) : '{sorted(open_len)}'")
        # 长度被跨参数约束引用的参数：声明期不硬性设置length，交 Z3 统筹求解。
        # 否则PICT 逐参数独立采样的长度值（如 len(x)=1/len(weight)=128）与
        # len(x)==len(weight)==len(out) 类关系在 base 硬钉下必然 UNSAT
        coupled_len = self._length_coupled_params(z3_constraints)
        if coupled_len:
            logger.info(f"Free (Z3-solved) lengths for cross-parameter coupled params : '{sorted(coupled_len)}'")
        # 没有声明长度的列表（open_len）同样按自由长度处理，上面的 Open lengths 日志已经列过
        free_len = coupled_len | open_len
        self.declare_param_in_z3(builder=builder, is_print_log=True, free_length_params=free_len)
        constraint_after_solve_no = self.solve_no_present_param_in_constraint(z3_constraints)
        # all()/any() 定长展开：长度已确定的参数，量词在转换期展开成逐元素 And/Or
        # （约束文本不变，逻辑见 resolve_static_lengths）。
        static_lengths = self._static_lengths_for_unroll(constraint_after_solve_no, free_len)
        if static_lengths:
            builder.set_static_lengths(
                {name: value for name, value in static_lengths.items() if name in builder.var_map}
            )
        # 列表长度上限，供 range(len(p)) / sum() 展开推导静态窗口
        length_max = self._static_length_max_for_unroll(constraint_after_solve_no, builder)
        # 给未声明长度的参数登记窗口上限：展开后的表达式每项都带条件判断，下面的硬约束保证窗口内结果准确。
        open_bounds: Dict[str, int] = {}
        if open_bound is not None:
            open_bounds = self._open_length_bounds(open_len, builder, static_lengths, length_max, open_bound)
            length_max.update(open_bounds)
            # 上限约束用 perm_domain: 为跟踪名加入求解器，重解前靠它判断无解是不是上限造成的
            self._open_bound_tracks = {
                self._domain_track_name(self._open_bound_expr(name, bound))
                for name, bound in open_bounds.items()
            }
        if length_max:
            builder.set_static_length_max(length_max)
        # range() 展开的循环上界，取值规则见 _static_rank_max_for_unroll
        rank_max = self._static_rank_max_for_unroll(constraint_after_solve_no, builder)
        if rank_max:
            builder.set_static_rank_max(rank_max)
        # range() 量词的符号界（如 range(0, axis.range_value)）：标量参数没有文档声明的
        # 取值范围，只能从硬约束 `lo <= p.range_value <= hi` 推；必须在 rank_max 之后，
        # 因为界本身常用 len(p.shape) 表达。
        param_ranges = self._static_scalar_ranges_for_unroll(constraint_after_solve_no, builder)
        if param_ranges:
            builder.set_static_param_ranges(param_ranges)
        expr_list = []
        for constraint_expr in constraint_after_solve_no:
            expr = constraint_expr.expr
            if expr is None or not expr:
                continue
            stripped = expr.strip()
            if stripped == "True":
                # 所有子式都涉及缺失参数，约束空泛满足，无约束力，跳过
                logger.debug(f"Skip vacuous constraint (True): '{expr}'")
                continue
            if stripped == "False":
                # 约束恒假（如缺失参数的 is not None），标记冲突后跳过
                logger.error(f"Constraint evaluates to False (conflict): '{expr}'")
                return False
            expr_list.append(expr)

        # 先添加 JSON 约束到求解器
        json_expr_dict = {f"json:{expr}": expr for expr in expr_list}
        builder.add_constraints(expr_str_dict=json_expr_dict)

        # fail-closed：任何 JSON 约束真实转换失败（非 todo_skip）即阻断该 case，
        # 禁止静默丢弃约束后产出缺约束的"伪 SAT"非法用例（曾致
        # aclnnApplyAdamWQuant absmax 尺寸失控 → NPU aivec 崩溃）。
        real_drops = [d for d in builder.dropped_constraints if d.get("reason") != "todo_skip"]
        if real_drops:
            logger.error(
                f"operator name : '{self.operator_name}', "
                f"{len(real_drops)} constraint(s) failed to convert and were "
                f"dropped (fail-closed): {[d.get('expr') for d in real_drops]}"
            )
            try:
                if GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES:
                    LAST_CONSTRAINT_CONVERSION_FAILURES.extend([
                        {"name": str(d.get("name") or ""),
                         "error": str(d.get("error") or "")[:500],
                         "expr": str(d.get("expr") or "")[:2000]}
                        for d in real_drops
                    ])
            except Exception:  # noqa: BLE001 - 记录失败不影响 fail-closed 判定
                pass
            return False

        # 收集所有静态表达式，一次性批量冲突检测（5 次 choice_no_conflicts_expr → 1 次）
        all_static = []
        domain_static = []
        self.build_param_dtype_constraint(all_static, builder, check=False)
        self.build_param_format_constraint(all_static, builder, check=False)
        self.build_param_shape_constraint(all_static, builder, check=False)
        self.build_param_range_value_constraint(all_static, builder, check=False,
                                                hard_static_expr_list=domain_static)
        self.build_param_range_value_seed_constraint(all_static, builder, check=False)
        self.build_param_shape_len_constraint(all_static, builder, check=False,
                                              hard_static_expr_list=domain_static)
        # 非文档来源的维度个数上限须与文档域同权硬断言，否则会被偏好消解丢弃
        domain_static.extend(getattr(self, "_rank_hard_exprs", None) or [])
        # 同理：约束推出的列表长度上限也必须硬断言，否则 range(len(p)) / sum() 的展开窗口会大于实际可达长度，原不等式被悄悄削弱
        domain_static.extend(getattr(self, "_len_hard_exprs", None) or [])
        # 未声明长度的上限同样是硬约束，和登记的展开窗口用同一个值
        domain_static.extend(self._open_bound_expr(name, bound) for name, bound in sorted(open_bounds.items()))
        # dim_axes 分支：轴计划值必须硬断言，不能被偏好消解改写
        domain_static.extend(self.build_axis_plan_hard_exprs(builder))
        self.build_param_length_constraint(all_static, builder, check=False)
        # 每个 tensor"所有维 <= 65535"的求解条件，放在初值之后：冲突时先丢初值，后丢它
        self.build_shape_dim_cap_constraint(
            all_static, builder,
            self._shape_dim_cap_exempt_params(builder, constraint_after_solve_no))

        # 文档声明的标量取值域（allowed_range_value enum/range）是硬约束：在偏好
        # 消解之前永久断言。旧实现把它与 dtype/长度等偏好静态同权重送入
        # choice_no_conflicts_expr_core，联合不可满足时 unsat_core 可能丢掉域
        # 约束，标量随即漂到文档域外——20260917 run iter_001 FC-001 实证：
        # groupType enum [-1,0,2] 被丢后解出 4/5，全部 not(gt==X) 门控对域外值
        # 空真，生成非法用例。域约束先断言后，与偏好冲突时消解只会丢弃偏好
        # 静态；与硬约束集（JSON 关系约束）本身冲突时 whole solve UNSAT →
        # 返回 False → 上层按 param combination 轮换重试，快速失败不产非法用例。
        for domain_expr in domain_static:
            if not domain_expr or not domain_expr.strip():
                continue
            try:
                replaced = ExpressionPreprocessor.apply_keyword_replace(domain_expr)
                if not ExpressionPreprocessor.validate_expression(
                        replaced, self._expr_param_names):
                    logger.error(
                        f"Domain static expr invalid, skip hard assert : '{domain_expr}'")
                    continue
                tree = ExpressionPreprocessor.parse_expression(
                    replaced, self._expr_param_names)
                z3_constraint = ASTtoZ3Converter(builder).visit(tree.body)
                if z3_constraint is not None:
                    builder.solver.assert_and_track(
                        z3_constraint, self._domain_track_name(domain_expr))
            except Exception as e:
                logger.error(
                    f"hard domain static assert failed, expr : '{domain_expr}', "
                    f"err msg : '{str(e)}'")

        # 确定性预检。进 Z3 冲突消解之前，先用 Python 把采样值代入文档约束逐条求值，按固定顺序摘掉必然冲突的软静态
        # 修复优先（STATIC_PREFILTER_REPAIR）开启时，本该摘的软静态先就地修复并写回采样值。
        if all_static and static_prefilter_enabled():
            all_static = run_static_prefilter(
                operator_name=self.operator_name,
                case_input_map=self.case_input_map,
                constraint_exprs=expr_list + [d for d in domain_static if d and d.strip()],
                static_exprs=all_static,
                output_params=set(getattr(self.operator_rule_data, "outputs", None) or {}),
                derived_params=self._detect_derived_params(
                    self.inter_param_constraints, set(self.case_input_map.keys())),
                param_names=self._expr_param_names,
                repair=static_prefilter_repair_enabled()).static_exprs
            dtype_trace.trace("prefilter", logger, case=self.case,
                              key="case:{}".format(getattr(self.case, "id", "")),
                              extra="statics_left={}".format(len(all_static)))

        if all_static:
            self.choice_no_conflicts_expr_core(builder=builder, param_union_expr=expr_list,
                                               param_static_expr_list=all_static)

        logger.info("Start whole expr solve")
        try:
            solver_result = builder.solve()
        except Exception as e:
            logger.error(f"operator name : '{self.operator_name}',Constraint set solve failed, err msg : '{str(e)}'")
            return False
        if not solver_result:
            self._last_solve_status = builder.last_check
            self._last_solve_bound_hit = self._unsat_core_has_open_bound(builder)
            logger.error(
                f"Z3 solver error, no solution can satisfy constraints, operator name : {self.operator_name}")
            logger.error(
                "Hard constraint set itself is conflicting (see 'Causes of Constraint Conflicts' "
                "unsat_core entries above, json:/perm_domain:) — please check the constraint set "
                "in the input data")
            return False
        logger.info(f"End solving solution of constraints by Z3, operator name : {self.operator_name}")

        absent_params = []

        for param_name in self.case_input_map:
            if param_name not in solver_result or solver_result.get(param_name).get("is_present") is False:
                absent_params.append(param_name)
        self.case.inputs = [inp for inp in self.case.inputs if inp.name not in absent_params]
        for param_name in absent_params:
            self.case_input_map.pop(param_name)

        for param_name in self.case_input_map.keys():
            property_dict = solver_result.get(param_name, {})
            for field_name in ParamSetValueFlag.model_fields.keys():
                # 参数必须在case_input_map中，且数据值不为None，如非tensor参数没有shape属性，但是Z3求解器会对表达式涉及到的所有参数所有属性都会求解
                param_attr_ori_status = param_name in self.case_input_map and getattr(
                    self.case_input_map.get(param_name), field_name, None) is not None
                attr_value = property_dict.get(field_name, None)
                if field_name == "shape":
                    if not param_attr_ori_status:
                        # 非 tensor 参数（尤其单函数算子的标量指针输出，如
                        # weightTensorSize / dstShape）本来就没有 shape 属性；
                        # 不能因为 Z3 没解出 shape 就把整条输出判失败。
                        continue
                    # shape 与"未解析"必须区分：rank-0 的 [] 是合法解，不能当作 None 跳过
                    if property_dict.get("shape_resolved"):
                        self.case_input_map[param_name].__setattr__(field_name, attr_value)
                    elif param_name in self.operator_rule_data.outputs:
                        logger.error(
                            f"Output shape unresolved by Z3, operator name : "
                            f"'{self.operator_name}', param name : '{param_name}'")
                        return False
                    continue
                if field_name == "length":
                    # tensor_list 的 length 由 Z3 求解为自由变量（采样器未钉值时 length=None、
                    # ori_status=False），但 Z3 已解出 len（受 cross_param 如 len(x)<=128、
                    # len(A)==len(B) 约束，并主动规避触发 sum()/shape 重约束的 len=1）。
                    # 必须回写该解，否则 cases.json length=None 致执行器默认 len=1 违反约束
                    # （tensorList-len Z3 逃逸）。仅写 >0 的解，丢弃 resolve_model 的 0 默认（未解）。
                    # 非 tensor_list 参数其 Var 不返回 length，attr_value=None 自然跳过。
                    if attr_value is not None and attr_value > 0:
                        self.case_input_map[param_name].__setattr__(field_name, attr_value)
                elif param_attr_ori_status and attr_value is not None:
                    self.case_input_map[param_name].__setattr__(field_name, attr_value)
        # dtype 可能在冲突消解中被改写，而 range_values 未被约束引用时不回写；
        # 统一按最终 dtype 再裁剪一次（支持标量与 [min,max]）。
        for _name, _inp in self.case_input_map.items():
            _rv = getattr(_inp, "range_values", None)
            _dt = getattr(_inp, "dtype", None)
            if _rv is None or _dt is None:
                continue
            try:
                _dt_key = DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP.get(
                    str(_dt), str(_dt)).lower()
                _new_rv = DataHandleUtil.range_value_post_processing(_dt_key, _rv)
            except (TypeError, ValueError, OverflowError) as e:
                # range 可能是 [None] / NaN / inf / 嵌套列表 / 非数值，无法按 dtype
                # 收窄；跳过该参数而不是中断整轮生成。
                logger.warning(
                    f"[dtype-range-reconcile] skip {self.operator_name}.{_name}: {e}")
                continue
            if _new_rv != _rv:
                logger.warning(f"[dtype-range-reconcile] {self.operator_name}.{_name}: "
                               f"dtype={_dt_key}, range {_rv} -> {_new_rv}")
                _inp.range_values = _new_rv
        # reduce 类算子：out 是派生输出，不把 out.shape 当自由变量；按 self/dim/keepDim
        # 确定性派生（keepDim=false 去轴 / true 置 1），并就地归一化 dim（去重 + 负轴转正），
        # 从源头消除 CheckShape（out 轴任意）与 CheckDimValid（重复轴）失败。派生先于下方
        # 秩复核，保证复核的是最终派生 shape。
        if not derive_reduce_output_shapes(self.case, self.operator_rule_data):
            logger.error(
                f"Reject case, reduce axis out of range after normalization, "
                f"operator name : '{self.operator_name}'")
            return False
        # 生成优先：Z3 已给出解后直接保留用例。旧的 Python PostCheck 会再次 eval
        # constraints_in_parameters，并把“伪 SAT”用例 fail-closed 丢弃；复杂算子中
        # Param 包装、可选参数和 SeqSort 语义不完整，曾导致 0/10 用例全部被误杀。
        # 仅保留收窄后的秩/元素总数后置复核（case_expr_evaluator 真 Python 语义），
        # 命中秩违例或元素超限才拒产；其余合法性仍由后续 TTK/ATK 执行结果观察。
        if not self._post_check_tensor_rank_and_elements():
            logger.error(
                f"Post-check rejected resolved case (tensor rank/elements), "
                f"operator name : '{self.operator_name}'")
            return False
        # 关系式复核（fail-closed）：shape_equality / shape_broadcast 等必须在最终 case
        # 上成立；否则拒绝落盘，避免"Z3 解过、case 未回写"的非法用例。
        namespace = build_namespace(self.case_input_map)
        for relation in constraint_after_solve_no:
            if relation.expr_type not in {
                    "shape_equality", "shape_broadcast", "shape_choice",
                    "shape_dependency", "shape_value_dependency"}:
                continue
            ok, err = eval_constraint(relation.expr, namespace)
            if ok is False:
                logger.error(
                    f"Post-check relation violated, operator name : "
                    f"'{self.operator_name}', expr : '{relation.expr}', err : '{err}'")
                return False
        dtype_trace.trace("z3_done", logger, case=self.case,
                          key="case:{}".format(getattr(self.case, "id", "")))
        return True
