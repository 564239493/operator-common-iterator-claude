# -*- coding: UTF-8 -*-
"""特殊值单测的会话级夹具：日志初始化 + 共享的生成结果。

Abs / Foreach / BatchMatMulWeightNz 三个真实夹具的生成结果在会话内只跑一次，
供 ``test_generate.py`` / ``test_execution.py`` 各测试共享（避免每个模块重复求解）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sv_helpers import run_generate

ROOT = Path(__file__).resolve().parents[3]
ABS_RUN = "aclnnAbs-20261031-102357-991022"
FOREACH_RUN = "aclnnForeachAddListInplace-20261104-171314-039906"
BMM_RUN = "aclnnBatchMatMulWeightNz-20261104-033246-189060"


@pytest.fixture(autouse=True, scope="session")
def _init_logger():
    """初始化项目全局日志（生成器内部通过 get_logger() 取全局实例）。

    初始化失败应当让测试立刻失败，不能吞异常。
    """
    from agent.generators.common_utils.logger_util import init_logger

    init_logger(log_name="test_atk_special_value",
                log_dir=str(ROOT / "logs" / "atk_special_value_test"))
    yield


@pytest.fixture(scope="session")
def abs_run():
    """Abs：``(constraints_path, effective, targets, result)``，会话内只生成一次。"""
    return run_generate(ABS_RUN)


@pytest.fixture(scope="session")
def abs_result(abs_run):
    """Abs：``(effective, targets, result)``（生成类测试共用）。"""
    _path, effective, targets, result = abs_run
    return effective, targets, result


@pytest.fixture(scope="session")
def foreach_run():
    return run_generate(FOREACH_RUN)


@pytest.fixture(scope="session")
def foreach_result(foreach_run):
    _path, effective, targets, result = foreach_run
    return effective, targets, result


@pytest.fixture(scope="session")
def bmm_run():
    return run_generate(BMM_RUN)


@pytest.fixture(scope="session")
def bmm_result(bmm_run):
    """BatchMatMulWeightNz：``(constraints_path, result)``（转置回归测试共用）。"""
    path, _effective, _targets, result = bmm_run
    return path, result


@pytest.fixture(scope="session")
def artifacts(abs_run, tmp_path_factory):
    """Abs 的落盘产物：``(constraints_path, plan_path, cases_path)``。"""
    path, _effective, _targets, result = abs_run
    out = tmp_path_factory.mktemp("sv_validator")
    plan = out / "special_value_plan.json"
    cases = out / "cases_special.json"
    plan.write_text(json.dumps(result.plan_dict(), ensure_ascii=False), encoding="utf-8")
    cases.write_text(json.dumps(result.cases(), ensure_ascii=False), encoding="utf-8")
    return path, plan, cases
