# -*- coding: UTF-8 -*-
"""特殊值单测共用小工具：约束夹具、effective rule、主体索引、合成声明。

模块名带 ``sv_`` 前缀：``tests/atk_coverage/helpers.py`` 同名且两个目录都不是包，
同进程收集时 ``helpers`` 会被缓存成兄弟目录那份，导致 ``ImportError`` 中断整个
pytest 运行。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = ROOT / "runs"


def constraints(run_dir: str) -> Path:
    """按 run 目录名取 ``runs/<run 目录名>/iter_001/constraints.json``。

    约束文件是任务产物，不入库（``runs/`` 被 .gitignore 忽略）。本机没有这个任务目录时
    跳过（与 ``tests/atk_coverage/helpers.py`` 同一口径），不硬依赖未入库的夹具副本。
    """
    import pytest

    path = RUNS_DIR / run_dir / "iter_001" / "constraints.json"
    if not path.is_file():
        pytest.skip(f"缺少约束文件 {path}（把该任务的 constraints.json 放到这个路径后再跑）",
                    allow_module_level=True)
    return path


def effective_rule(path: Path):
    """读约束文件，按第一个支持平台选有效参数。"""
    from agent.generators.common_utils.data_handle_utils import DataHandleUtil
    from agent.generators.operator_handle_main import _build_constraint_data

    rule = _build_constraint_data(json.loads(Path(path).read_text(encoding="utf-8")))
    assert rule is not None
    result = DataHandleUtil.select_effective_parameters(rule, target_platform=rule.product_support[0])
    assert result is not None
    return result


def subjects_of(path: Path):
    from agent.generators.atk_coverage.common import build_subject_index

    return build_subject_index(effective_rule(path))


def run_generate(run_dir: str):
    """对 ``run_dir`` 约束跑一遍目标推导 + 特殊值生成。

    返回 ``(constraints_path, effective, targets, result)``；重求解算子（Abs/Foreach/BMM）
    的结果由 ``conftest.py`` 的会话级夹具复用，避免各测试模块重复求解。
    """
    from agent.generators.atk_coverage.common import build_subject_index
    from agent.generators.atk_coverage.special_value import derive_targets, load_spec
    from agent.generators.atk_coverage.special_value.generate import generate_special_cases

    path = constraints(run_dir)
    effective = effective_rule(path)
    spec = load_spec()
    targets = derive_targets(spec, build_subject_index(effective), effective_rule=effective)
    return path, effective, targets, generate_special_cases(
        effective, targets, spec=spec)


def param_info(name, *, atk_type="tensor", dtype=("fp16",), dimensions=(2,), origin="input",
               is_optional=False, formats=("ND",), allowed=(), allowed_type=None):
    """合成一个 ParamInfo（字段与 atk_coverage.common.ParamInfo 对齐）。"""
    from agent.generators.atk_coverage.common import ParamInfo

    return ParamInfo(
        name=name,
        origin=origin,
        atk_type=atk_type,
        is_optional=is_optional,
        dtype_values=tuple(dtype),
        dimension_values=tuple(dimensions),
        format_values=tuple(formats),
        allowed_values=tuple(allowed),
        allowed_type=allowed_type,
    )


def subject_index(*infos):
    """按给定顺序合成主体索引（params 保序，先输入后输出由调用方保证）。"""
    from agent.generators.atk_coverage.common import SubjectIndex

    params = {info.name: info for info in infos}
    return SubjectIndex(
        params=params,
        tensors=tuple(p for p in params.values() if p.is_tensor),
        list_tensors=tuple(p for p in params.values() if p.is_list_tensor),
        optional_params=tuple(p for p in params.values()
                              if p.origin == "input" and p.is_optional),
        scalar_params=tuple(p for p in params.values() if p.is_numeric_scalar),
        enum_params=(),
        float_tensor_params=tuple(p for p in params.values() if p.is_float_tensor),
    )
