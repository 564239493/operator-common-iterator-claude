# -*- coding: UTF-8 -*-
"""覆盖规则单测的公共夹具：生成器模块要先初始化日志。"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True, scope="session")
def _init_logger():
    from agent.generators.common_utils.logger_util import init_logger

    try:
        init_logger(log_name="test_atk_coverage", log_dir=str(ROOT / "logs" / "atk_coverage_test"))
    except Exception:
        pass
    yield
