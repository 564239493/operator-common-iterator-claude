# -*- coding: UTF-8 -*-
"""ATK 覆盖规则汇总（总结论 / 待人工核对清单 / 与上一轮对比）单测。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.atk_coverage_summary as summary_mod  # noqa: E402


def _cov(iter_dir, name, subdir=None):
    """覆盖产物在新布局里的路径。"""
    path = iter_dir / "atk_coverage"
    if subdir:
        path = path / subdir
    return path / name


def _batch_root(iter_dir):
    return iter_dir / "atk_coverage" / "execution" / "batches"


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _report(rules, *, errors=None, extra=None):
    counts = {"total_rules": len(rules)}
    for rule in rules:
        status = rule["status"].lower()
        counts[status] = counts.get(status, 0) + 1
    data = {
        "summary": counts,
        "rules": rules,
        "errors": errors or [],
    }
    if extra:
        data.update(extra)
    return data


def _rule(rule_id, status, gap=(), exempt=()):
    return {
        "rule_id": rule_id,
        "status": status,
        "gap_detail": list(gap),
        "exempt_detail": list(exempt),
    }


def _execution(passed=0, failed=0, status="success", engine_error="", records=None):
    records = records if records is not None else [
        {"id": i, "run_result": "pass" if i < passed else "fail"}
        for i in range(passed + failed)
    ]
    return {
        "status": status,
        "mode": "real",
        "passed": passed,
        "failed": failed,
        "total": passed + failed,
        "records": records,
        "engine_error": engine_error,
        "plog": {"status": "disabled"},
    }


def _make_iter(tmp_path, name="iter_001", *, case_types=("normal", "special", "invalid")):
    run_dir = tmp_path / "run"
    iter_dir = run_dir / name
    iter_dir.mkdir(parents=True, exist_ok=True)
    _write(run_dir / "run_state.json", {
        "atk_standard": "commercial",
        "atk_case_types": list(case_types),
        "case_count": 10,
    })
    return iter_dir


def _normal_case(i, *, metadata_only=False):
    return {"id": i, "inputs": [{"name": "x", "shape": [2]}]}


def _special_case(i, *, rule_id="boundary_bottom.v1", metadata_only=False):
    return {
        "id": i,
        "inputs": [],
        "special_value": {
            "target_id": f"sv_{i}", "rule_id": rule_id,
            "metadata_only": metadata_only, "tensor_bytes": 10,
        },
    }


def _invalid_case(i, *, rule_id="unsupported_dtype", metadata_only=False):
    return {
        "id": i,
        "inputs": [],
        "invalid": {
            "target_id": f"iv_{i}", "rule_id": rule_id,
            "metadata_only": metadata_only, "tensor_bytes": 10,
        },
    }


def _invalid_executed_plan(statuses):
    """statuses: {case_id: output_status}"""
    slots = []
    for case_id, status in statuses.items():
        slots.append({
            "slot_id": f"s{case_id}",
            "case_id": case_id,
            "status": "HIT",
            "execution": {
                "case_id": case_id,
                "output_status": status,
                "executed": True,
                "passed": True if status == "PASSED" else (False if status == "FAILED" else None),
                "run_result": {"PASSED": "pass", "FAILED": "fail"}.get(status),
                "failure_reason": "shape mismatch" if status == "FAILED" else None,
                "failure_detail": None,
                "attribution": "PENDING" if status == "FAILED" else None,
            },
        })
    counts = {"executed": len(slots), "passed": 0, "failed": 0, "uninterpretable": 0}
    for status in statuses.values():
        if status == "PASSED":
            counts["passed"] += 1
        elif status == "FAILED":
            counts["failed"] += 1
        elif status == "UNINTERPRETABLE":
            counts["uninterpretable"] += 1
    return {
        "targets": [{"target_id": "iv_t", "rule_id": "unsupported_dtype", "slots": slots}],
        "execution_summary": {
            "records": len(slots), "status": "success", "engine_error": "",
            "slots": len(slots), "constructed": len(slots),
            "not_executed": 0, "attribution_pending": counts["failed"], **counts,
        },
    }


def _setup_pass(tmp_path):
    iter_dir = _make_iter(tmp_path)
    _write(iter_dir / "cases.json", [_normal_case(0), _normal_case(1)])
    _write(_cov(iter_dir, "atk_coverage_report.json", "generation"), _report([
        _rule("normal_total.v1", "PASS"),
        _rule("shape_axis_diversity.v1", "PASS", exempt=["x: 可豁免"]),
    ]))
    _write(iter_dir / "execution_result.json", _execution(passed=2, failed=0))

    _write(iter_dir / "cases_special.json", [_special_case(0), _special_case(1)])
    _write(_cov(iter_dir, "atk_special_value_report.json"), _report(
        [_rule("boundary_bottom.v1", "PASS")],
        extra={"counts": {"HIT": 2},
               "execution": {"summary": {
                   "records": 2, "status": "success", "engine_error": "",
                   "constructed": 2, "executed": 2, "passed": 2, "precision_failed": 0,
                   "failed": 0, "uninterpretable": 0, "not_executed": 0,
                   "orphan_records": 0}}},
    ))
    _write(_cov(iter_dir, "execution_result_special.json", "execution"), _execution(passed=2, failed=0))

    _write(iter_dir / "cases_invalid.json", [_invalid_case(0), _invalid_case(1)])
    _write(_cov(iter_dir, "atk_invalid_report.json"), _report([
        _rule("unsupported_dtype", "PASS"),
    ]))
    _write(_cov(iter_dir, "invalid_plan.executed.json"),
           _invalid_executed_plan({0: "FAILED", 1: "FAILED"}))
    _write(_cov(iter_dir, "execution_result_invalid.json", "execution"), _execution(passed=0, failed=2))
    return iter_dir


def test_all_pass_overall(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    data = summary_mod.build_summary(iter_dir)
    assert data["overall"]["conclusion"] == "通过"
    assert data["overall"]["classes"] == {"normal": "通过", "special": "通过", "invalid": "通过"}
    assert data["overall"]["reasons"] == []
    # 正常类豁免明细原样带出
    assert data["classes"]["normal"]["exemptions"] == [
        {"rule_id": "shape_axis_diversity.v1", "detail": "x: 可豁免"}]
    # 异常类执行失败原因清单
    failed = data["classes"]["invalid"]["human_review"]["failed_reasons"]
    assert len(failed) == 2
    assert failed[0]["failure_reason"] == "shape mismatch"
    assert failed[0]["attribution"] == "PENDING"
    assert data["classes"]["invalid"]["human_review"]["passed_or_uninterpretable"] == []


def test_normal_gap_fails(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(_cov(iter_dir, "atk_coverage_report.json", "generation"), _report([
        _rule("normal_total.v1", "PASS"),
        _rule("tensor_dtype.v1", "GAP", gap=["x: FLOAT16 实际 0，允许范围 [2,3]"]),
    ]))
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["normal"]["conclusion"] == "未通过"
    assert data["overall"]["conclusion"] == "未通过"
    assert data["classes"]["normal"]["gaps"][0]["rule_id"] == "tensor_dtype.v1"


def test_normal_execution_failed_fails(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(iter_dir / "execution_result.json", _execution(passed=1, failed=1))
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["normal"]["conclusion"] == "未通过"


def test_normal_missing_execution_is_incomplete(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    (iter_dir / "execution_result.json").unlink()
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["normal"]["conclusion"] == "未完成"
    assert data["overall"]["conclusion"] == "未完成"


def test_normal_partial_records_is_incomplete(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(iter_dir / "execution_result.json", _execution(passed=1, failed=0))
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["normal"]["conclusion"] == "未完成"
    assert data["classes"]["normal"]["completeness"]["expected"] == 2
    assert data["classes"]["normal"]["completeness"]["executed"] == 1


def test_batch_plan_pending_marks_incomplete(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(_batch_root(iter_dir) / "normal" / "batch_plan.json", {
        "class": "normal",
        "params": {},
        "batches": [
            {"batch_id": "b001", "dir": "batch_001", "kind": "smoke",
             "case_indexes": [0], "status": "done"},
            {"batch_id": "b002", "dir": "batch_002", "kind": "normal",
             "case_indexes": [1], "status": "incomplete", "reason": "超时"},
        ],
        "excluded": {"metadata_only": [], "special_rules": {}, "invalid_rules": {}},
    })
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["normal"]["conclusion"] == "未完成"
    assert data["classes"]["normal"]["batches"]["all_done"] is False
    assert data["classes"]["normal"]["batches"]["unfinished"] == ["b002"]
    assert data["overall"]["conclusion"] == "未完成"


def test_special_gap_fails_and_missing_execution_block_incomplete(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    report = json.loads((_cov(iter_dir, "atk_special_value_report.json")).read_text(encoding="utf-8"))
    report["rules"] = [_rule("boundary_bottom.v1", "GAP", gap=["sv_0: NOT_EXECUTABLE"])]
    report["summary"] = {"total_rules": 1, "pass": 0, "gap": 1,
                         "not_applicable": 0, "unreachable": 0, "unverifiable": 0,
                         "not_implemented": 0, "exempt": 0}
    _write(_cov(iter_dir, "atk_special_value_report.json"), report)
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["special"]["conclusion"] == "未通过"

    # 去掉执行块（生成期报告未带 --execution 复核）→ 未完成
    iter_dir2 = _setup_pass(tmp_path / "second")
    report2 = json.loads(_cov(iter_dir2, "atk_special_value_report.json").read_text(encoding="utf-8"))
    report2.pop("execution", None)
    _write(_cov(iter_dir2, "atk_special_value_report.json"), report2)
    data2 = summary_mod.build_summary(iter_dir2)
    assert data2["classes"]["special"]["conclusion"] == "未完成"
    assert any("执行复核" in r for r in data2["classes"]["special"]["reasons"])


def test_special_metadata_only_counts_as_excluded_expected(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(iter_dir / "cases_special.json", [
        _special_case(0), _special_case(1, metadata_only=True)])
    # 已执行数 1 应对应应执行数 1（用例 2 − metadata_only 1）
    report = json.loads((_cov(iter_dir, "atk_special_value_report.json")).read_text(encoding="utf-8"))
    report["execution"]["summary"].update({
        "executed": 1, "passed": 1, "failed": 0, "not_executed": 1, "constructed": 2})
    _write(_cov(iter_dir, "atk_special_value_report.json"), report)
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["special"]["completeness"]["expected"] == 1
    assert data["classes"]["special"]["conclusion"] == "通过"


def test_invalid_execution_passed_or_uninterpretable_fails(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(_cov(iter_dir, "invalid_plan.executed.json"),
           _invalid_executed_plan({0: "FAILED", 1: "PASSED"}))
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["invalid"]["conclusion"] == "未通过"
    review = data["classes"]["invalid"]["human_review"]
    assert [x["case_id"] for x in review["passed"]] == [1]

    _write(_cov(iter_dir, "invalid_plan.executed.json"),
           _invalid_executed_plan({0: "FAILED", 1: "UNINTERPRETABLE"}))
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["invalid"]["conclusion"] == "未通过"
    assert [x["case_id"] for x in data["classes"]["invalid"]["human_review"]["uninterpretable"]] == [1]


def test_invalid_generation_gap_fails(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(_cov(iter_dir, "atk_invalid_report.json"), _report([
        _rule("unsupported_dtype", "GAP", gap=["iv_0: GAP"]),
    ]))
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["invalid"]["conclusion"] == "未通过"


def test_invalid_missing_executed_plan_incomplete(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    (_cov(iter_dir, "invalid_plan.executed.json")).unlink()
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["invalid"]["conclusion"] == "未完成"


def test_invalid_missing_execution_result_is_incomplete(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    (_cov(iter_dir, "execution_result_invalid.json", "execution")).unlink()
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["invalid"]["conclusion"] == "未完成"
    assert any("execution_result_invalid.json" in r
               for r in data["classes"]["invalid"]["reasons"])


def test_expected_count_is_not_reduced_twice_by_generate_result(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(iter_dir / "cases_special.json", [
        _special_case(0), _special_case(1, metadata_only=True)])
    # 生成结果里的剔除统计已含 metadata_only
    _write(_cov(iter_dir, "execution_result_special_generate.json", "execution"), {
        "metadata_only_filter": {"excluded": 1},
        "special_rule_filter": {"excluded": 0},
    })
    report = json.loads((_cov(iter_dir, "atk_special_value_report.json")).read_text(encoding="utf-8"))
    report["execution"]["summary"].update({
        "executed": 1, "passed": 1, "failed": 0, "not_executed": 1, "constructed": 2})
    _write(_cov(iter_dir, "atk_special_value_report.json"), report)
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["special"]["completeness"]["expected"] == 1
    assert data["classes"]["special"]["conclusion"] == "通过"


def test_empty_special_and_invalid_pass_without_execution(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(iter_dir / "cases_special.json", [])
    (_cov(iter_dir, "execution_result_special.json", "execution")).unlink()
    report = json.loads((_cov(iter_dir, "atk_special_value_report.json")).read_text(encoding="utf-8"))
    report.pop("execution", None)
    _write(_cov(iter_dir, "atk_special_value_report.json"), report)
    _write(iter_dir / "cases_invalid.json", [])
    (_cov(iter_dir, "execution_result_invalid.json", "execution")).unlink()
    (_cov(iter_dir, "invalid_plan.executed.json")).unlink()

    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["special"]["conclusion"] == "通过（空）"
    assert data["classes"]["invalid"]["conclusion"] == "通过（空）"
    assert data["overall"]["conclusion"] == "通过"

    # 有 GAP 时仍是未通过
    report["rules"] = [_rule("boundary_bottom.v1", "GAP", gap=["sv_0: NOT_EXECUTABLE"])]
    report["summary"] = {"total_rules": 1, "pass": 0, "gap": 1}
    _write(_cov(iter_dir, "atk_special_value_report.json"), report)
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["special"]["conclusion"] == "未通过"


def test_all_skipped_batches_count_as_empty(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(_batch_root(iter_dir) / "special" / "batch_plan.json", {
        "class": "special",
        "params": {},
        "batches": [
            {"batch_id": "b001", "dir": "batch_001", "kind": "normal",
             "case_indexes": [0, 1], "status": "skipped", "reason": "大占用"},
        ],
        "excluded": {"metadata_only": [], "special_rules": {}, "invalid_rules": {}},
    })
    (_cov(iter_dir, "execution_result_special.json", "execution")).unlink()
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["special"]["completeness"]["expected"] == 0
    assert data["classes"]["special"]["conclusion"] == "通过（空）"


def test_empty_normal_stays_incomplete(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(iter_dir / "cases.json", [])
    (iter_dir / "execution_result.json").unlink()
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["normal"]["conclusion"] == "未完成"
    assert any("应执行数为 0" in r for r in data["classes"]["normal"]["reasons"])
    assert data["overall"]["conclusion"] == "未完成"


def test_missing_report_does_not_raise_and_marks_incomplete(tmp_path):
    iter_dir = _make_iter(tmp_path, case_types=("normal",))
    _write(iter_dir / "cases.json", [_normal_case(0)])
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["normal"]["report"]["missing"] is True
    assert data["classes"]["normal"]["conclusion"] == "未完成"
    assert data["classes"]["special"]["applicable"] is False
    assert data["classes"]["invalid"]["applicable"] is False
    assert data["overall"]["classes"] == {"normal": "未完成"}


def test_ecosystem_skips_invalid_class(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(tmp_dir_run_state(iter_dir), {
        "atk_standard": "ecosystem",
        "atk_case_types": ["normal", "special"],
        "case_count": 10,
    })
    data = summary_mod.build_summary(iter_dir)
    assert data["classes"]["invalid"]["applicable"] is False
    assert data["overall"]["conclusion"] == "通过"
    assert "invalid" not in data["overall"]["classes"]


def tmp_dir_run_state(iter_dir: Path) -> Path:
    return iter_dir.parent / "run_state.json"


def test_comparison_reports_regressions_and_new_unreachable(tmp_path):
    prev_dir = _setup_pass(tmp_path / "prev")
    prev_report = json.loads(_cov(prev_dir, "atk_coverage_report.json", "generation").read_text(encoding="utf-8"))
    prev_report["rules"] = [
        _rule("normal_total.v1", "PASS"),
        _rule("tensor_dtype.v1", "PASS"),
        _rule("tensor_ndim.v1", "UNREACHABLE"),
        _rule("tensor_format.v1", "GAP", gap=["x: a"]),
    ]
    prev_report["summary"]["gap"] = 1
    _write(_cov(prev_dir, "atk_coverage_report.json", "generation"), prev_report)

    cur_dir = _setup_pass(tmp_path / "cur")
    cur_report = json.loads(_cov(cur_dir, "atk_coverage_report.json", "generation").read_text(encoding="utf-8"))
    cur_report["rules"] = [
        _rule("normal_total.v1", "PASS"),
        _rule("tensor_dtype.v1", "GAP", gap=["x: 少了"]),
        _rule("tensor_ndim.v1", "UNREACHABLE"),
        _rule("tensor_format.v1", "GAP", gap=["x: a", "x: b"]),
        _rule("optional_presence.v4", "UNREACHABLE"),
    ]
    cur_report["summary"]["gap"] = 2
    _write(_cov(cur_dir, "atk_coverage_report.json", "generation"), cur_report)

    data = summary_mod.build_summary(cur_dir, prev_dir)
    comp = data["comparison"]
    assert comp["available"] is True
    regressions = {(r["class"], r["rule_id"], r["cur_status"]) for r in comp["regressions"]}
    assert ("normal", "tensor_dtype.v1", "GAP") in regressions
    new_unreachable = {(u["class"], u["rule_id"]) for u in comp["new_unreachable"]}
    assert ("normal", "optional_presence.v4") in new_unreachable
    assert all(u["rule_id"] != "tensor_ndim.v1" for u in comp["new_unreachable"])
    increased = {(g["class"], g["rule_id"]): (g["prev_count"], g["cur_count"])
                 for g in comp["gap_detail_increased"]}
    assert increased[("normal", "tensor_format.v1")] == (1, 2)
    assert increased[("normal", "tensor_dtype.v1")] == (0, 1)
    assert comp["gap_counts"]["normal"] == {"prev": 1, "cur": 2}


def test_comparison_unavailable_without_prev(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    data = summary_mod.build_summary(iter_dir)
    assert data["comparison"]["available"] is False
    data2 = summary_mod.build_summary(iter_dir, tmp_path / "nope")
    assert data2["comparison"]["available"] is False


def test_cli_writes_json_and_markdown(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    assert summary_mod.main(["--iter-dir", str(iter_dir)]) == 0
    json_path = _cov(iter_dir, "atk_coverage_summary.json")
    md_path = _cov(iter_dir, "atk_coverage_summary.md")
    assert json_path.is_file() and md_path.is_file()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["overall"]["conclusion"] == "通过"
    md = md_path.read_text(encoding="utf-8")
    assert "# ATK 用例覆盖规则汇总" in md
    assert "总结论" in md
    assert "待人工核对清单" in md
    assert "shape mismatch" in md


def test_cli_missing_iter_dir_exit_2(tmp_path):
    assert summary_mod.main(["--iter-dir", str(tmp_path / "missing")]) == 2


# ── 未执行目标如实记录 / 异常标记 / 失败明细 ────────────────────────────────


def _special_ledger(iter_dir, entries):
    _write(_cov(iter_dir, "special_value_plan.json"), {"targets": [
        {"target_id": tid, "rule_id": rule_id, "status": status,
         "generated_status": status, "execution": execution}
        for tid, rule_id, status, execution in entries
    ]})


def test_special_not_run_is_recorded_and_blocks_pass(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    report = json.loads((_cov(iter_dir, "atk_special_value_report.json")).read_text(encoding="utf-8"))
    report["execution"]["not_green"] = ["EXECUTION_NOT_RUN"]
    report["execution_ok"] = False
    _write(_cov(iter_dir, "atk_special_value_report.json"), report)
    _special_ledger(iter_dir, [
        ("sv_0", "boundary_top.v2", "HIT", {"executed": False, "passed": None, "case_id": 0}),
        ("sv_1", "boundary_bottom.v1", "HIT", {"executed": True, "passed": True, "case_id": 1}),
    ])
    data = summary_mod.build_summary(iter_dir)
    sp = data["classes"]["special"]
    assert sp["conclusion"] == "未完成"
    assert any("EXECUTION_NOT_RUN" in r for r in sp["reasons"])
    assert sp["execution"]["not_green"] == ["EXECUTION_NOT_RUN"]
    assert sp["execution"]["execution_ok"] is False
    assert [t["target_id"] for t in sp["execution"]["unexecuted_targets"]] == ["sv_0"]
    md = summary_mod.render_markdown(data)
    assert "未执行目标（如实记录）" in md
    assert "sv_0" in md
    assert "EXECUTION_NOT_RUN" in md

    # 有 GAP 时未执行也一并记进原因（仍判未通过）
    report["rules"] = [_rule("boundary_bottom.v1", "GAP", gap=["sv_1: NOT_EXECUTABLE"])]
    report["summary"] = {"total_rules": 1, "pass": 0, "gap": 1,
                         "not_applicable": 0, "unreachable": 0, "unverifiable": 0,
                         "not_implemented": 0, "exempt": 0}
    _write(_cov(iter_dir, "atk_special_value_report.json"), report)
    data2 = summary_mod.build_summary(iter_dir)
    assert data2["classes"]["special"]["conclusion"] == "未通过"
    assert any("EXECUTION_NOT_RUN" in r for r in data2["classes"]["special"]["reasons"])


def test_invalid_passed_case_marked_anomaly_and_detail_in_md(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(_cov(iter_dir, "invalid_plan.executed.json"),
           _invalid_executed_plan({0: "FAILED", 1: "PASSED"}))
    plan = json.loads((_cov(iter_dir, "invalid_plan.executed.json")).read_text(encoding="utf-8"))
    for target in plan["targets"]:
        for slot in target["slots"]:
            if slot["case_id"] == 0:
                slot["execution"]["failure_detail"] = (
                    "aclnnResizeGetWorkspaceSize failed! error code: 161001 | "
                    "AclNN_Parameter_Error(EZ1001): Expected a proper Tensor but got null")
    _write(_cov(iter_dir, "invalid_plan.executed.json"), plan)
    data = summary_mod.build_summary(iter_dir)
    passed = data["classes"]["invalid"]["human_review"]["passed"]
    assert passed[0]["anomaly"] is True
    assert passed[0]["review"] == "记为异常，人工核查"
    md = summary_mod.render_markdown(data)
    assert "记为异常，待人工核查" in md
    assert "记为异常，人工核查" in md
    assert "failure_detail（摘要）" in md
    assert "AclNN_Parameter_Error(EZ1001)" in md


def test_batch_view_lists_only_unfinished_batches(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _write(_batch_root(iter_dir) / "normal" / "batch_plan.json", {
        "class": "normal",
        "params": {},
        "batches": [
            {"batch_id": "b001", "dir": "batch_001", "kind": "smoke",
             "case_indexes": [0], "status": "done"},
            {"batch_id": "b002", "dir": "batch_002", "kind": "normal",
             "case_indexes": [1], "status": "skipped", "reason": "大占用"},
            {"batch_id": "b003", "dir": "batch_003", "kind": "large",
             "case_indexes": [2], "status": "skipped", "reason": "大占用"},
            {"batch_id": "b004", "dir": "batch_004", "kind": "normal",
             "case_indexes": [3], "status": "incomplete", "reason": "超时"},
        ],
        "excluded": {"metadata_only": [], "special_rules": {}, "invalid_rules": {}},
    })
    data = summary_mod.build_summary(iter_dir)
    view = data["classes"]["normal"]["batches"]
    assert [b["batch_id"] for b in view["batches"]] == ["b004"]
    assert view["status_counts"] == {"done": 1, "skipped": 2, "incomplete": 1}
    assert view["skipped_reason_counts"] == {"大占用": 2}
    assert view["unfinished"] == ["b004"]
    md = summary_mod.render_markdown(data)
    assert "下表只列未完成批次" in md
    assert "| b004 |" in md and "| b001 |" not in md


def test_failure_reason_keeps_only_first_line(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    plan = _invalid_executed_plan({0: "FAILED", 1: "FAILED"})
    slots = plan["targets"][0]["slots"]
    slots[0]["execution"]["failure_reason"] = (
        "aclnnAbs_0 on atk.tasks.celery_tasks.celery_run_aclnn_task task failed.\n"
        "run opp task failed!\n"
        "Traceback (most recent call last):\n"
        '  File "opp_tasks.py", line 515, in run_opp_task\n'
        '    raise RuntimeError("run opp task failed!")\n'
        "RuntimeError: run opp task failed!")
    slots[1]["execution"]["failure_reason"] = "单行原因"
    _write(_cov(iter_dir, "invalid_plan.executed.json"), plan)
    data = summary_mod.build_summary(iter_dir)
    human = data["classes"]["invalid"]["human_review"]
    assert [f["failure_reason"] for f in human["failed_reasons"]] == [
        "aclnnAbs_0 on atk.tasks.celery_tasks.celery_run_aclnn_task task failed.", "单行原因"]
    assert "Traceback" not in json.dumps(human, ensure_ascii=False)
    assert "完整原文在 invalid_plan.executed.json" in human["note"]


# ── 旧布局回落 / 跨布局对比 ────────────────────────────────────────────────


def _to_old_layout(iter_dir: Path) -> None:
    """把 atk_coverage/ 下的文件搬回迭代根，模拟迁移前的 run。"""
    for path in sorted((iter_dir / "atk_coverage").rglob("*"), reverse=True):
        if path.is_file():
            path.replace(iter_dir / path.name)


def test_old_layout_iter_is_still_readable(tmp_path):
    iter_dir = _setup_pass(tmp_path)
    _to_old_layout(iter_dir)
    data = summary_mod.build_summary(iter_dir)
    assert data["overall"]["conclusion"] == "通过"
    assert data["classes"]["normal"]["report"]["path"] == str(
        iter_dir / "atk_coverage_report.json")
    assert data["classes"]["special"]["report"]["path"] == str(
        iter_dir / "atk_special_value_report.json")
    assert data["classes"]["invalid"]["execution"]["present"] is True
    # 汇总默认写到新位置
    assert summary_mod.main(["--iter-dir", str(iter_dir)]) == 0
    assert _cov(iter_dir, "atk_coverage_summary.json").is_file()


def test_comparison_across_layouts(tmp_path):
    prev_dir = _setup_pass(tmp_path / "prev")
    _to_old_layout(prev_dir)
    cur_dir = _setup_pass(tmp_path / "cur")
    data = summary_mod.build_summary(cur_dir, prev_dir)
    assert data["comparison"]["available"] is True
    assert data["comparison"]["gap_counts"]["normal"] == {"prev": 0, "cur": 0}
