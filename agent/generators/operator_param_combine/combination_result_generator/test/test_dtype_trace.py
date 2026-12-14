"""dtype_trace 埋点的单元测试（多属性差异快照）。"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent.generators.common_utils import dtype_trace
from agent.generators.common_utils.logger_util import init_logger


@pytest.fixture(autouse=True)
def _clean_state(tmp_path):
    """每个用例前后都清空快照，避免相互干扰。"""
    init_logger(log_name="test_dtype_trace", log_dir=str(tmp_path),
                log_level=logging.DEBUG, console_output=False)
    dtype_trace.reset()
    yield
    dtype_trace.reset()


class _CapturingLogger:
    """收集日志消息的假 logger（同时提供级别查询）。"""

    def __init__(self, level=logging.DEBUG):
        self.messages = []
        self.level = level

    def debug(self, message):
        self.messages.append(message)

    def isEnabledFor(self, level):
        return level >= self.level


def _case(entries, nested=False):
    """构造含若干参数与属性的用例替身。"""
    items = [SimpleNamespace(**item) for item in entries]
    return SimpleNamespace(inputs=[items] if nested else items)


def test_first_stage_prints_snapshot():
    logger = _CapturingLogger()
    dtype_trace.trace("combination", logger, combination={
        "a": SimpleNamespace(dtype="FP16"), "b": SimpleNamespace(dtype="INT8")},
        key="case:0", extra="case_index=0")
    assert logger.messages == [
        "[attr-trace] stage=combination snapshot=[a.dtype=FP16, b.dtype=INT8] case_index=0"]


def test_unchanged_stage_prints_empty_diff():
    logger = _CapturingLogger()
    case = _case([{"name": "a", "dtype": "fp16"}])
    dtype_trace.trace("case_built", logger, case=case, key="case:1")
    dtype_trace.trace("z3_done", logger, case=case, key="case:1")
    assert logger.messages[1] == "[attr-trace] stage=z3_done changed=[]"


def test_changed_attribute_is_reported_with_old_and_new_value():
    logger = _CapturingLogger()
    dtype_trace.trace("case_built", logger, case=_case([{"name": "a", "dtype": "int8"}]), key="case:2")
    dtype_trace.trace("z3_done", logger, case=_case([{"name": "a", "dtype": "fp16"}]), key="case:2")
    assert logger.messages[1] == "[attr-trace] stage=z3_done changed=[a.dtype: int8→fp16]"


def test_multiple_attributes_are_tracked():
    logger = _CapturingLogger()
    before = _case([{"name": "a", "dtype": "int8", "is_present": True}])
    after = _case([{"name": "a", "dtype": "int8", "is_present": False}])
    attrs = ("dtype", "is_present")
    dtype_trace.trace("prefilter", logger, case=before, attrs=attrs, key="case:3")
    dtype_trace.trace("z3_done", logger, case=after, attrs=attrs, key="case:3")
    assert logger.messages[1] == "[attr-trace] stage=z3_done changed=[a.is_present: True→False]"


def test_list_value_is_normalized_for_display():
    logger = _CapturingLogger()
    case = _case([{"name": "a", "shape": [2, 3]}])
    dtype_trace.trace("final", logger, case=case, attrs=("shape",), key="case:4")
    assert logger.messages == ["[attr-trace] stage=final snapshot=[a.shape=[2,3]]"]


def test_snapshot_and_diff_are_capped():
    logger = _CapturingLogger()
    many = _case([{"name": "p{}".format(index), "dtype": "fp16"} for index in range(5)])
    dtype_trace.trace("case_built", logger, case=many, key="case:5", max_params=2)
    assert logger.messages[0] == (
        "[attr-trace] stage=case_built snapshot=[p0.dtype=fp16, p1.dtype=fp16, …(+3)]")
    changed = _case([{"name": "p{}".format(index), "dtype": "int8"} for index in range(5)])
    dtype_trace.trace("z3_done", logger, case=changed, key="case:5", max_changes=2)
    assert logger.messages[1].startswith("[attr-trace] stage=z3_done changed=[")
    assert "…(+3)" in logger.messages[1]


def test_no_output_when_debug_disabled():
    logger = _CapturingLogger(level=logging.INFO)
    dtype_trace.trace("case_built", logger, case=_case([{"name": "a", "dtype": "fp16"}]), key="case:6")
    assert logger.messages == []


def test_snapshot_is_cleared_after_final_stage():
    logger = _CapturingLogger()
    dtype_trace.trace("case_built", logger, case=_case([{"name": "a", "dtype": "int8"}]), key="case:7")
    dtype_trace.trace("final", logger, case=_case([{"name": "a", "dtype": "fp16"}]), key="case:7")
    dtype_trace.trace("case_built", logger, case=_case([{"name": "a", "dtype": "bf16"}]), key="case:7")
    assert logger.messages[1] == "[attr-trace] stage=final changed=[a.dtype: int8→fp16]"
    assert logger.messages[2] == "[attr-trace] stage=case_built snapshot=[a.dtype=bf16]"


def test_trace_never_raises_on_broken_case():
    logger = _CapturingLogger()
    dtype_trace.trace("z3_done", logger, case=object(), key="case:8")
    assert logger.messages == ["[attr-trace] stage=z3_done snapshot=[]"]