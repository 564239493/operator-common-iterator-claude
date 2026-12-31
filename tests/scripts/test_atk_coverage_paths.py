# -*- coding: UTF-8 -*-
"""覆盖产物定位函数（写新位置、读新位置优先并回落到迭代根）单测。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.atk_coverage_paths as paths  # noqa: E402


def test_write_paths_are_always_new_layout(tmp_path):
    assert paths.coverage_dir(tmp_path) == tmp_path / "atk_coverage"
    assert paths.generation_dir(tmp_path) == tmp_path / "atk_coverage" / "generation"
    assert paths.execution_dir(tmp_path) == tmp_path / "atk_coverage" / "execution"
    assert paths.batches_dir(tmp_path) == tmp_path / "atk_coverage" / "execution" / "batches"
    assert paths.coverage_path(tmp_path, "special_value_plan.json") == (
        tmp_path / "atk_coverage" / "special_value_plan.json")
    assert paths.coverage_path(tmp_path, "atk_coverage_report.json", paths.GENERATION_SUBDIR) == (
        tmp_path / "atk_coverage" / "generation" / "atk_coverage_report.json")
    # 写不创建任何东西
    assert not (tmp_path / "atk_coverage").exists()


def test_read_prefers_new_then_falls_back_to_iter_root(tmp_path):
    name = "special_value_plan.json"
    assert paths.resolve(tmp_path, name) == tmp_path / name
    new = paths.coverage_path(tmp_path, name)
    new.parent.mkdir(parents=True)
    new.write_text("{}", encoding="utf-8")
    assert paths.resolve(tmp_path, name) == new
    # 新位置有文件时不再看迭代根
    (tmp_path / name).write_text("{}", encoding="utf-8")
    assert paths.resolve(tmp_path, name) == new


def test_read_falls_back_for_subdir_and_directories(tmp_path):
    assert paths.resolve(tmp_path, "execution_logs_special", paths.EXECUTION_SUBDIR) == (
        tmp_path / "execution_logs_special")
    new = paths.coverage_path(tmp_path, "execution_logs_special", paths.EXECUTION_SUBDIR)
    new.mkdir(parents=True)
    assert paths.resolve(tmp_path, "execution_logs_special", paths.EXECUTION_SUBDIR) == new
