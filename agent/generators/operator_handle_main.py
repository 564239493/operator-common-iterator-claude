# -*- coding: UTF-8 -*-
"""
功能：算子参数主函数入口
"""
from __future__ import annotations
import argparse
import os.path
import time
from typing import List, Mapping, Union

from pydantic import ValidationError

from agent.generators.common_model_definition import OperatorRule
from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.common_utils.logger_util import LazyLogger, init_logger, DocumentLogContext
from agent.generators.data_definition.constants import GlobalConfig
from agent.generators.data_definition.param_models_def import RunPlatform
# [PAIRWISE] 替换旧随机生成器为 Pairwise 策略生成器
from agent.generators.operator_param_combine.param_combination_generate import ParamCombinationGenerator
from agent.generators.operator_param_combine.combination_generator_main import PairwiseParamCombinationGenerator
from agent.generators.operator_param_models.batch_case_generate import OperatorCaseGenerator
from agent.generators.param_constraint_solve.param_constraint_utils import derive_reduce_output_shapes

logger = LazyLogger()


def _build_constraint_data(operator_constraint: Union[str, os.PathLike, Mapping]) -> Union[OperatorRule, None]:
    """根据入参类型构造 ``OperatorRule`` 约束对象。

    Args:
        operator_constraint: 支持以下两种类型：
            * **str / os.PathLike** — 算子约束 JSON 文件路径
            * **Mapping (dict)** — 已解析的算子约束 JSON 字典

    Returns:
        构造好的 ``OperatorRule`` 对象；若读取或校验失败则返回 ``None``。
    """
    if isinstance(operator_constraint, (str, os.PathLike)):
        return DataHandleUtil.handle_operator_rule_data(operator_constraint)
    if isinstance(operator_constraint, Mapping):
        try:
            return OperatorRule(**dict(operator_constraint))
        except ValidationError as e:
            logger.error(
                f"Operator constraint data validation failed, err msg : {str(e)}")
            return None
    logger.error(
        f"Unsupported operator_constraint type : {type(operator_constraint).__name__}, "
        f"expected str / os.PathLike / Mapping")
    return None


def _resolve_operator_name(operator_constraint: Union[str, os.PathLike, Mapping],
                           operator_rule: OperatorRule) -> str:
    """从入参与已构造的 ``OperatorRule`` 中提取算子名。

    优先使用规则对象上的 ``operator_name`` 字段；若不存在则从文件路径 / 字典名中尝试推断。
    """
    if operator_rule is not None and getattr(operator_rule, "operator_name", ""):
        return operator_rule.operator_name
    if isinstance(operator_constraint, (str, os.PathLike)):
        return os.path.splitext(os.path.basename(os.fspath(operator_constraint)))[0]
    return ""


def single_operator_handle(operator_constraint, platform=RunPlatform.ATLAS_A3_TRAIN_AND_INFER_SERIES.value,
                           case_num=1, jsonl_save_path=None, json_file_name=None,
                           combination_strategy="constructive", pict_enabled=True,
                           row_completion_mode="off", row_completion_target_columns=None,
                           constructive_retry_limit=12, cluster_sample_k=48,dim_axes_config_path=None, dim_axes_scene=None,
                           dim_axes_enabled: bool = True,
                           seed: int = 42,
                           atk_coverage_enabled: bool = False) -> tuple[List, str]:
    """
    算子用例生成的主入口。

    支持两种入参形式：

    1. **约束文件路径（兼容旧用法）**

       .. code-block:: python

           single_operator_handle("/path/to/aclnnFoo_constraints.json",
                                  platform="Atlas A3 训练系列产品/Atlas A3 推理系列产品",
                                  case_num=10)

    2. **约束 JSON 字典（推荐用法）**

       上层（节点 / 路由 / MCP）通常已经从 ``document_versions.json_constraints`` 字段读到
       Python 字典对象，此时可以直接传入而无需在调用方做额外的 IO：

       .. code-block:: python

           cases = single_operator_handle(constraints_dict, case_num=10)

    :param operator_constraint: 算子约束文件路径 *或* 约束 JSON 字典
    :param platform: 执行机对应的平台
        - "Atlas 推理系列产品" -> Platform_G2
        - "Atlas A3 训练系列产品" -> Platform_G1
    :param case_num: 生成用例个数
    :param jsonl_save_path: jsonl文件保存路径
    :param json_file_name: json文件名称，默认为constraints的名字
    :param combination_strategy: 组合生成策略：constructive（默认）/ backtrack（旧行为）
    :param pict_enabled: 是否尝试真实 PICT；False 时直接用 in_process 生成
    :param row_completion_mode: 稀有行就地成套化：off（默认）/ dry（只统计）/ apply（写回）
    :param row_completion_target_columns: 要锁定的目标列（如 ["x_dtype"]）；None 时按约束分支自动推导
    :param constructive_retry_limit: 构造式生成的整行重试上限
    :param cluster_sample_k: 构造式生成每行抽样的簇元组个数
    :return: ``List[CaseConfig]``，已通过 inter-parameter 约束求解与修正
    """
    # 正式生成代码依赖 ``init_logger`` 初始化文件 logger，这里做一次惰性兜底。
    try:
        from agent.generators.common_utils.logger_util import init_logger as _init_logger, get_logger as _get_logger
        try:
            _get_logger()
        except RuntimeError:
            _init_logger(log_name="operator_generator", log_dir="./logs/generator")
    except Exception:  # pragma: no cover - 防呆
        pass

    operator_case_generate = OperatorCaseGenerator()
    operator_constraint_data = _build_constraint_data(operator_constraint)
    if operator_constraint_data is None:
        logger.error("Failed to build operator constraint data, abort generation")
        return [], ""
    operator_name = _resolve_operator_name(operator_constraint, operator_constraint_data)
    logger.info(f"Start handle operator, operator name : {operator_name}")

    dim_axes_profile = None
    if dim_axes_enabled:
        try:
            from agent.generators.operator_param_models.dim_axes import (
                DimAxesError, load_dim_axes, resolve_scene,
            )

            dim_axes_config = load_dim_axes(dim_axes_config_path, strict=True)
            dim_axes_profile, dim_axes_scene, scene_reason = resolve_scene(
                dim_axes_config, operator_name, dim_axes_scene
            )
            if dim_axes_profile is not None and dim_axes_scene is None:
                logger.warning(
                    "dim_axes matched operator %s but scene not resolved (%s); "
                    "available scenes: %s; fallback to legacy shape logic",
                    operator_name, scene_reason,
                    list(dim_axes_profile.scenes.keys()),
                )
            if dim_axes_scene is not None:
                required = dim_axes_scene.required_cases()
                if case_num < required:
                    raise DimAxesError(
                        f"dim_axes 场景 {dim_axes_scene.name} 需要至少 {required} 条用例才能覆盖"
                        f"典型值/区间代表值与全部布局，当前 case_num={case_num}"
                    )
        except Exception as dim_axes_err:
            logger.error("dim_axes config rejected: %s", dim_axes_err)
            raise
    else:
        # dim_axes 是 TTK 专属流程；非 TTK（如 ATK）不加载 dim_axes，
        # 走文档驱动的 legacy shape 逻辑。
        logger.info(
            "dim_axes disabled for operator %s (dim_axes_enabled=False); "
            "using legacy shape logic",
            operator_name,
        )
    GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT = dim_axes_scene is not None

    # ATK 用例覆盖规则（ATK 流程专用，TTK 走 dim_axes 不启用 atk_coverage_sampler）
    atk_coverage_sampler = None
    if atk_coverage_enabled and not dim_axes_enabled:
        try:
            from agent.generators.operator_param_models.atk_coverage_sampler import AtkCoverageSampler
            atk_coverage_sampler = AtkCoverageSampler()
            logger.info("ATK coverage enabled for operator %s (ATK mode)", operator_name)
        except Exception as atk_cov_err:
            logger.warning("ATK coverage init failed, fallback to default: %s", atk_cov_err)
            atk_coverage_sampler = None

    effective_operator_constraint_data = DataHandleUtil.select_effective_parameters(operator_constraint_data,
                                                                                    target_platform=platform)
    if effective_operator_constraint_data is None:
        logger.error(f"Effective operator rule data is None, operator name : {operator_name}")
        return [], operator_name
    param_combination_generator = PairwiseParamCombinationGenerator(
        operator_rule_data=effective_operator_constraint_data, case_num=case_num,
        combination_data_save_path=jsonl_save_path,
        combination_strategy=combination_strategy,
        constructive_retry_limit=constructive_retry_limit,
        cluster_sample_k=cluster_sample_k,
        pict_enabled=pict_enabled,
        row_completion_enabled=row_completion_mode in ("dry", "apply"),
        row_completion_dry_run=row_completion_mode != "apply",
        row_completion_target_columns=row_completion_target_columns,
        dim_axes_profile=dim_axes_profile, dim_axes_scene=dim_axes_scene,
        atk_coverage_sampler=atk_coverage_sampler)
    param_domain_data, param_combination_list = param_combination_generator.get_param_combination_input()
    case_list = operator_case_generate.handle_single_operator(
        operator_constraint_data=effective_operator_constraint_data, param_domain_data=param_domain_data,
        param_combination_list=param_combination_list, target_platform=platform,
        case_num=case_num, jsonl_save_path=jsonl_save_path, json_file_name=json_file_name,
        dim_axes_profile=dim_axes_profile, dim_axes_scene=dim_axes_scene, dim_axes_seed=seed,
        atk_coverage_fixed_values=param_combination_generator.atk_coverage_fixed_values,
        atk_coverage_sampler=atk_coverage_sampler)
    # reduce 类算子输出 shape 派生兜底：权威落盘在 correct_case→solve_z3_constraints 已完成，
    # 这里对返回列表再跑一次（幂等），保证直接消费返回值的调用方也拿到派生后的 out.shape。
    final_case_list = []
    for case in case_list or []:
        if derive_reduce_output_shapes(case, effective_operator_constraint_data):
            final_case_list.append(case)
        else:
            logger.error(
                f"Drop case from returned list, reduce axis out of range, "
                f"operator name : '{operator_name}', case id : {getattr(case, 'id', None)}")
    return final_case_list, operator_name


def batch_operator_handel(operator_constraint_directory, operators: List = None,
                          platform=RunPlatform.ATLAS_A3_TRAIN_AND_INFER_SERIES.value,
                          case_save_path=None, case_num=1, row_completion_mode="off"):
    """
    批量处理算子
    :param operator_constraint_directory: 算子约束文件目录
    :param operators: 需要生成用例的算子的名称
    :param platform: 执行机对应平台
    :param case_save_path: 用例保存路径
    :param case_num: 生成用例的个数
    :param row_completion_mode: 稀有行就地成套化：off / dry / apply
    :return: None
    """
    init_logger(log_name="main")
    data_handle_utils = DataHandleUtil()
    if not os.path.exists(operator_constraint_directory):
        raise FileNotFoundError("Operator constraint directory not existed")
    file_list = os.listdir(operator_constraint_directory)
    if operators is not None and len(operators) == 0:
        logger.error("Operators is empty, no operator need to be solve")
        return
    # 默认算子识别结果的文件为json文件
    operator_constraint_file_list = [file_name for file_name in file_list if file_name.endswith(".json")]
    operator_constraint_num = len(operator_constraint_file_list)
    logger.info(f"Start handle operator constraint, operator file num : {operator_constraint_num}")
    if case_save_path is None:
        case_save_path = GlobalConfig.CASE_RESULT_SAVE_PATH
    for index, file in enumerate(operator_constraint_file_list):
        operator_constraint_path = os.path.join(operator_constraint_directory, file)
        logger.info(
            f"Start handle operator, file index : {index + 1}/{operator_constraint_num}, "
            f"operator constraint path : {operator_constraint_path}")
        operator_name, _ = os.path.splitext(file)
        case_save_file = os.path.join(case_save_path, operator_name)
        if not os.path.exists(case_save_path):
            os.makedirs(case_save_path)
        if operators is not None and operator_name not in operators:
            logger.error(f"Operators is not None and {operator_name} not in operators")
            continue
        time_str = time.strftime("%Y%m%d%H%M%S", time.localtime())
        with DocumentLogContext(f"{operator_name}_{time_str}"):
            single_operator_handle(operator_constraint_path, platform=platform,
                                   case_num=case_num, jsonl_save_path=case_save_file, json_file_name=operator_name,
                                   row_completion_mode=row_completion_mode)
            data_handle_utils.convert_jsonl_to_json(api_name=operator_name, jsonl_save_path=case_save_path,
                                                     json_save_path=case_save_file)

        logger.info(
            f"End handle operator, file index : {index + 1}/{operator_constraint_num}, "
            f"operator constraint path : {operator_constraint_path}")
    logger.info(f"End handle operator constraint, operator file num : {operator_constraint_num}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator_constraint_directory", type=str, required=False, default=None,
                        help="Operator constraint json file directory")
    parser.add_argument("--operator_constraint_path", type=str, required=False, default=None,
                        help="Operator constraint json path")
    parser.add_argument("--platform", type=str, default=RunPlatform.ATLAS_A3_TRAIN_AND_INFER_SERIES.value,
                        required=False,
                        help="Test case executor environment platform")
    parser.add_argument("--case_save_path", type=str, default="output", required=False,
                        help="Case result json save path")
    parser.add_argument("--operators", type=str, default=None, required=False,
                        help="Name of the operator to be generated")
    parser.add_argument("--case_num", type=int, default=1, required=False,
                        help="Name of the operator to be generated")
    parser.add_argument("--row_completion_target_columns", type=str, default=None, required=False,
                        help="逗号分隔的目标列（如 x_dtype）；缺省按约束分支自动推导")
    parser.add_argument("--row_completion", type=str, default="apply", required=False,
                        choices=["off", "dry", "apply"],
                        help="稀有行就地成套化：默认 apply（写回）；dry 只统计；off 关闭")
    parser.add_argument("--combination_strategy", type=str, default="constructive", required=False,
                        choices=["constructive", "backtrack"],
                        help="参数组合生成策略")
    parser.add_argument("--disable_pict", action="store_true", required=False,
                        help="跳过真实 PICT，直接用 in_process 生成")
    args = parser.parse_args()
    if args.operator_constraint_directory is None and args.operator_constraint_path is None:
        raise ValueError("operator_constraint_directory and operator_constraint_path cannot be empty at the same time")
    elif args.operator_constraint_directory is not None:
        operators = args.operators.split(",") if args.operators is not None else None
        batch_operator_handel(operator_constraint_directory=args.operator_constraint_directory, operators=operators,
                              platform=args.platform, case_save_path=args.case_save_path, case_num=args.case_num,
                              row_completion_mode=args.row_completion)
    else:
        operator_name, _ = os.path.splitext(os.path.basename(args.operator_constraint_path))
        time_str = time.strftime("%Y%m%d%H%M%S", time.localtime())
        init_logger(log_name=operator_name + "_" + time_str)
        single_operator_handle(operator_constraint=args.operator_constraint_path,
                               platform=args.platform, case_num=args.case_num,
                               jsonl_save_path=args.case_save_path, json_file_name=operator_name,
                               row_completion_mode=args.row_completion,
                               row_completion_target_columns=(
                                   args.row_completion_target_columns.split(",")
                                   if args.row_completion_target_columns else None),
                               combination_strategy=args.combination_strategy,
                               pict_enabled=not args.disable_pict)
        DataHandleUtil.convert_jsonl_to_json(api_name=operator_name, jsonl_save_path=args.case_save_path,
                                              json_save_path=args.case_save_path)


if __name__ == '__main__':
    main()