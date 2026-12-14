"""row_completion 就地成套化的单元测试（方案见 §10.11）。"""

from __future__ import annotations

import ast
import logging

import pytest

from agent.generators.common_utils.logger_util import init_logger
from agent.generators.operator_param_combine.combination_result_generator.generator import row_completion

PARAM_NAMES = ["x", "weight", "out", "actType"]
TARGET = ["x_dtype"]
WHITELIST = (
    "x.dtype == 'HIFLOAT8' and weight.dtype == 'HIFLOAT8' and out.dtype in ['BF16', 'FP16']"
    " or x.dtype == 'INT8' and weight.dtype == 'INT8' and out.dtype == 'FP16'"
)
ACT_GATE = "actType.range_value == 0 or x.dtype == 'INT8'"
EXPRESSIONS = [WHITELIST, ACT_GATE]


@pytest.fixture(autouse=True)
def _init_logger(tmp_path):
    init_logger(log_name="test_row_completion", log_dir=str(tmp_path),
                log_level=logging.WARNING, console_output=False)


def _row(x_dtype, weight_dtype, out_dtype, act=1):
    """构造最小组合行。"""
    return {
        "x": {"dtype": x_dtype},
        "weight": {"dtype": weight_dtype},
        "out": {"dtype": out_dtype},
        "actType": {"range_value": act},
    }


DOMAINS = {
    "x": {"dtype": ["HIFLOAT8", "INT8", "FP16"]},
    "weight": {"dtype": ["HIFLOAT8", "INT8", "FP16"]},
    "out": {"dtype": ["BF16", "FP16"]},
    "actType": {"range_value": [0, 1, 2]},
}


def test_dnf_handles_nested_or_and_negative_constants():
    dnf = row_completion.to_dnf(ast.parse("(a.b in [0, -1] or a.c == 2) and d.e == 3", mode="eval").body)
    assert [sorted(literal[1] for literal in conjunction) for conjunction in dnf] == [
        ["a_b", "d_e"], ["a_c", "d_e"]]
    values = {literal[1]: literal[2] for conjunction in dnf for literal in conjunction}
    assert values["a_b"] == [0, -1]


def test_extract_branches_collects_all_pins():
    branches = row_completion.extract_branches(EXPRESSIONS)
    assert branches
    assert {branch.pins["x_dtype"] for branch in branches if "x_dtype" in branch.pins} == {
        "HIFLOAT8", "INT8"}


def test_select_target_columns_prefers_most_pinned_column():
    branches = row_completion.extract_branches(EXPRESSIONS)
    assert row_completion.select_target_columns(branches, DOMAINS, 1, min_distinct_values=2) == ["x_dtype"]


def test_rare_anchor_uses_row_frequency_not_type_names():
    rows = [dict(_row("HIFLOAT8", "INT8", "FP16", 1)) for _ in range(1)]
    rows += [dict(_row("INT8", "INT8", "FP16", 0)) for _ in range(4)]
    anchors = row_completion.rare_anchor(
        rows[0], ["x_dtype"], {("x_dtype", "HIFLOAT8"): 1, ("x_dtype", "INT8"): 4}, 5)
    assert anchors == {"x_dtype": "HIFLOAT8"}


def test_already_legal_row_is_untouched():
    # HIFLOAT8 属稀有值；该支要求 weight 同族、out∈{BF16,FP16}、actType 门控为 0
    rows = [_row("HIFLOAT8", "HIFLOAT8", "BF16", act=0)]
    report = row_completion.complete_rows(rows, EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET)
    assert report.already_legal == 1
    assert rows[0]["x"]["dtype"] == "HIFLOAT8"


def test_non_rare_row_is_skipped():
    # 5 行里 FP16 占 4 行（80%），按频次不属于罕见，应跳过
    rows = [_row("FP16", "FP16", "FP16", act=0) for _ in range(4)]
    rows.append(_row("HIFLOAT8", "HIFLOAT8", "BF16", act=0))
    report = row_completion.complete_rows(rows, EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET)
    assert report.skipped == 4
    assert report.rows_targeted == 1
    assert report.already_legal == 1


def test_rare_row_is_completed_and_anchor_kept():
    rows = [_row("HIFLOAT8", "INT8", "FP16", act=1)]
    report = row_completion.complete_rows(rows, EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET, dry_run=False)
    assert report.completed == 1
    assert rows[0]["x"]["dtype"] == "HIFLOAT8"
    assert rows[0]["weight"]["dtype"] == "HIFLOAT8"


def test_dry_run_keeps_rows_unchanged():
    rows = [_row("HIFLOAT8", "INT8", "FP16", act=1)]
    before = [dict(item) for item in rows]
    report = row_completion.complete_rows(rows, EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET, dry_run=True)
    assert report.completed == 1
    assert rows == before


def test_unfixable_row_reports_not_fixed():
    # 约束里没有任何以 HIFLOAT8 为锚的分支 -> 无法成套
    rows = [_row("HIFLOAT8", "INT8", "FP16", act=1)]
    report = row_completion.complete_rows(
        rows, ["x.dtype == 'INT8' and weight.dtype == 'INT8'"], PARAM_NAMES, DOMAINS, target_columns=TARGET, dry_run=True)
    assert report.not_fixed == 1


def test_budget_is_reported_instead_of_raising():
    rows = [_row("HIFLOAT8", "INT8", "FP16", act=1)]
    report = row_completion.complete_rows(rows, EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET,
                                          row_budget_ms=0.0, max_nodes=1)
    assert report.budget + report.not_fixed >= 1


def test_deterministic_outcomes():
    first = row_completion.complete_rows([_row("HIFLOAT8", "INT8", "FP16", act=1)],
                                         EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET)
    second = row_completion.complete_rows([_row("HIFLOAT8", "INT8", "FP16", act=1)],
                                          EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET)
    assert [item.status for item in first.outcomes] == [item.status for item in second.outcomes]


def test_stats_contains_required_fields():
    report = row_completion.complete_rows([_row("INT8", "INT8", "FP16", act=0)],
                                          EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET)
    stats = report.stats()
    for key in ("rows_total", "rows_targeted", "target_columns", "already_legal", "completed",
                "not_fixed", "budget", "skipped", "elapsed_ms", "dry_run", "outcomes"):
        assert key in stats

def test_stats_reports_change_magnitude():
    rows = [_row("HIFLOAT8", "INT8", "FP16", act=1)]
    report = row_completion.complete_rows(rows, EXPRESSIONS, PARAM_NAMES, DOMAINS,
                                          dry_run=False, target_columns=TARGET)
    stats = report.stats()
    assert report.completed == 1
    assert stats["changed_columns_max"] >= 1
    assert stats["changed_columns_avg"] == stats["changed_columns_max"]
    assert stats["outcomes"][0]["changed_count"] == stats["changed_columns_max"]


def test_diagnosis_is_empty_when_something_completed():
    report = row_completion.complete_rows([_row("HIFLOAT8", "INT8", "FP16", act=1)],
                                          EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET)
    assert row_completion.completion_diagnosis(report, "aclnnFake") == ""


def test_diagnosis_hints_explicit_targets_when_auto_empty():
    report = row_completion.complete_rows([_row("HIFLOAT8", "INT8", "FP16", act=1)],
                                          EXPRESSIONS, PARAM_NAMES, DOMAINS,
                                          target_columns=[], max_target_columns=0)
    text = row_completion.completion_diagnosis(report, "aclnnFake")
    assert "自动推导未找到可用目标列" in text
    assert "--row_completion_target_columns" in text
    assert "aclnnFake" in text


def test_diagnosis_mentions_already_legal_rows():
    rows = [_row("HIFLOAT8", "HIFLOAT8", "BF16", act=0)]
    report = row_completion.complete_rows(rows, EXPRESSIONS, PARAM_NAMES, DOMAINS, target_columns=TARGET)
    text = row_completion.completion_diagnosis(report, "aclnnFake")
    assert "本来就合法" in text


def test_diagnosis_mentions_not_fixed_rows():
    report = row_completion.complete_rows(
        [_row("HIFLOAT8", "INT8", "FP16", act=1)],
        ["x.dtype == 'INT8' and weight.dtype == 'INT8'"], PARAM_NAMES, DOMAINS,
        target_columns=TARGET)
    text = row_completion.completion_diagnosis(report, "aclnnFake")
    assert "找不到合法补齐" in text