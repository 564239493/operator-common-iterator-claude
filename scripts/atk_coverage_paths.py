#!/usr/bin/env python3
"""覆盖模式产物在迭代目录里的位置。

写用 ``coverage_path``（一律新位置），读用 ``resolve``（新位置优先，回落到迭代根）。
不带覆盖规则的运行不创建 ``atk_coverage/``；历史 run 留在迭代根，靠回落继续可读。

    iter_001/
      atk_coverage/            结论链：汇总、门禁报告、两类报告、目标记录
      atk_coverage/generation/ 生成过程材料
      atk_coverage/execution/  执行结果、日志、batches/
"""
from __future__ import annotations

from pathlib import Path

COVERAGE_DIRNAME = "atk_coverage"
GENERATION_SUBDIR = "generation"
EXECUTION_SUBDIR = "execution"
BATCHES_DIRNAME = "batches"
GENERATION_PHASES_NAME = "generation_phases.json"


def coverage_dir(iter_dir: Path) -> Path:
    return Path(iter_dir) / COVERAGE_DIRNAME


def generation_dir(iter_dir: Path) -> Path:
    return coverage_dir(iter_dir) / GENERATION_SUBDIR


def execution_dir(iter_dir: Path) -> Path:
    return coverage_dir(iter_dir) / EXECUTION_SUBDIR


def batches_dir(iter_dir: Path) -> Path:
    """分批工作目录的根（三类的批次目录与锁都在这里）。"""
    return execution_dir(iter_dir) / BATCHES_DIRNAME


def coverage_path(iter_dir: Path, name: str, subdir: str | None = None) -> Path:
    """写：产物在新布局里的路径。"""
    base = coverage_dir(iter_dir)
    if subdir:
        base = base / subdir
    return base / name


def resolve(iter_dir: Path, name: str, subdir: str | None = None) -> Path:
    """读：新位置有就用，没有回落到迭代根。"""
    new = coverage_path(iter_dir, name, subdir)
    if new.exists():
        return new
    return Path(iter_dir) / name


def generation_phases_path(iter_dir: Path) -> Path:
    """写：覆盖模式三类用例的阶段进度（生成期间）。"""
    return coverage_path(iter_dir, GENERATION_PHASES_NAME, GENERATION_SUBDIR)
