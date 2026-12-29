# -*- coding: UTF-8 -*-
"""INVALID 单测的日志初始化。"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True, scope="session")
def _init_logger():
    from agent.generators.common_utils.logger_util import init_logger

    # 仓库 logs/ 在部分机器上受 ACL 保护，单测日志写到系统临时目录。
    init_logger(log_name="test_atk_invalid",
                log_dir=str(Path(tempfile.gettempdir()) / "atk_invalid_test"))
    yield
