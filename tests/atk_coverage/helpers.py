# -*- coding: UTF-8 -*-
"""覆盖规则单测共用的小工具：约束文件路径、effective rule、声明夹具、按规则 id 取结果。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "runs"


def constraints(run_dir: str) -> Path:
    """按 run 目录名取 `runs/<run 目录名>/iter_001/constraints.json`。

    约束文件是任务产物，不入库（`runs/` 被 .gitignore 忽略）。本机没有这个任务目录时整个
    测试模块跳过；要跑这些用例，把对应的约束文件放到上面这个路径。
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


def rule_result(report, rule_id: str):
    """覆盖报告里某条规则的结果。"""
    for item in report["rules"]:
        if item["rule_id"] == rule_id:
            return item
    raise AssertionError(f"rule {rule_id} missing")


def tensor_attr(**kw):
    """约束文件里一个 Tensor 参数的声明；`kw` 覆盖默认字段。"""
    base = {
        "type": {"value": "aclTensor"},
        "dtype": {"value": ["FLOAT16"]},
        "dimensions": {"value": [2]},
        "format": {"value": ["ND"]},
        "is_optional": {"value": False},
        "allowed_range_value": {"value": []},
        "array_length": {"value": []},
    }
    base.update(kw)
    return base


def list_attr(**kw):
    """约束文件里一个 list(Tensor) 参数的声明。"""
    fields = {"type": {"value": "aclTensorList"}, "array_length": {"value": [2, 8]}}
    fields.update(kw)
    return tensor_attr(**fields)


def rule20_plan(exprs, names):
    """规则 20 后处理用到的 plan 字段。"""
    from agent.generators.atk_coverage.common import load_spec

    return SimpleNamespace(
        spec=load_spec(), rule=SimpleNamespace(constraints_in_parameters=[]),
        model={"constraints": list(exprs)}, seed=42,
        subjects=SimpleNamespace(list_tensors=tuple(SimpleNamespace(name=n) for n in names)))
