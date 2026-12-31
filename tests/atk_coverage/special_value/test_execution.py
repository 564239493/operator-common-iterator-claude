# -*- coding: UTF-8 -*-
"""特殊值执行回写、独立校验器与逐规则报告单测。"""
from __future__ import annotations

import json

import pytest

from agent.generators.atk_coverage.special_value import load_spec
from agent.generators.atk_coverage.special_value.execution import (
    STATUS_NOT_EXECUTABLE,
    apply_execution,
    summarize,
    truthy_pass,
)
from scripts.validate_atk_special_value import validate

INF_NAN_MODES = load_spec().inf_nan_modes


# ---- 执行回写 ----

def _target(target_id, kind, *, mode=None, status="HIT", case_id=None, dtype="fp32"):
    return {
        "target_id": target_id, "rule_id": f"{kind}.v2", "kind": kind, "dtype": dtype,
        "ndim": 1, "axis": None, "mode": mode, "status": status, "reason": "",
        "evidence": {"dtype": dtype, "ndim": 1, "mode": mode}, "case_id": case_id,
        "notes": [],
    }


def _case(case_id, target_id, *, dtype="fp32", shape=(1,), length=None, metadata_only=False):
    entry = {"name": "self", "type": "tensor", "dtype": dtype, "shape": list(shape)}
    if length is not None:
        entry["length"] = length
    return {
        "id": case_id, "inputs": [entry],
        "special_value": {"target_id": target_id, "main_tensor": "self",
                          "metadata_only": metadata_only},
    }


def _record(case_id, run_result="SUCCESS", *, precision=True, max_diff=0.0,
            failure_reason=None, case_json=None, detail=True):
    extra = {}
    if precision is not None:
        extra["cpu_0_精度通过"] = precision
    if detail:
        extra["精度详情"] = (
            "{'cpu_0': [{'filename': 'output_0.pt', 'result': True, "
            f"'max_diff': {max_diff}, 'diff_percent': 100.0}}]}}")
    return {
        "id": str(case_id), "run_result": run_result, "failure_reason": failure_reason,
        "case_json": case_json if case_json is not None else {
            "id": case_id, "inputs": [{"name": "self", "dtype": "fp32", "shape": [1]}]},
        "extra": extra,
    }


def _execution(records, **extra):
    payload = {
        "status": "success", "engine_error": "", "remote_output_dir": "/tmp/out",
        "task_report_data": {"report_records": records, "parse_error": None},
    }
    payload.update(extra)
    return payload


def _plan_and_cases():
    plan = {
        "standard": "commercial", "spec_version": "1.1", "spec_sha256": "abc",
        "platform": "Atlas A2系列产品",
        "targets": [
            _target("t1", "boundary_bottom", case_id=0),
            _target("t2", "content", mode="full_zero", case_id=1),
            _target("t3", "content", mode="full_pos_inf", case_id=2),
            _target("t4", "boundary_top", status="METADATA_ONLY", case_id=3),
            _target("t5", "boundary_bottom", status="EXEMPT", case_id=None),
        ],
        "counts": {},
    }
    cases = [
        _case(0, "t1"),
        _case(1, "t2"),
        _case(2, "t3"),
        _case(3, "t4", shape=(4294967297,), metadata_only=True),
    ]
    plan["counts"] = {"HIT": 3, "METADATA_ONLY": 1, "EXEMPT": 1, "planned": 5}
    return plan, cases


def test_truthy_pass_keeps_unknown_distinct_from_failure():
    assert truthy_pass("SUCCESS") is True
    assert truthy_pass("FAILED") is False
    assert truthy_pass("失败") is False
    assert truthy_pass(None) is None
    assert truthy_pass("") is None
    assert truthy_pass("SKIPPED") is None


def test_apply_execution_downgrades_failed_target():
    plan, cases = _plan_and_cases()
    log = "\n".join([
        "[2026-12-28 03:39:27,040] [ERROR] [ForkPoolWorker-2] [2570] [opp_tasks.py:455]  "
        "case 1 run opp failed: aclnnExample run error!",
        "Traceback (most recent call last):",
        '  File "/usr/local/lib/python3.10/dist-packages/atk/tasks/backends/backend.py", '
        "line 348, in forward_run",
        "RuntimeError: Expected 2D or 3D tensor, but got: [0, 2]",
        "[2026-12-28 03:39:27,070] [INFO] [ForkPoolWorker-4] [opp_tasks.py:493]  "
        "[case 2] start run CPU OPP TASK.",
    ])
    execution = _execution([
        _record(0),
        _record(1, "FAILED", failure_reason="run opp task failed!\n" + "x" * 5000),
        _record(2),
    ], log_content=log)
    updated, problems = apply_execution(plan, cases, execution,
                                        inf_nan_modes=INF_NAN_MODES, source="exec.json")

    assert problems == []
    by_id = {item["target_id"]: item for item in updated["targets"]}
    assert by_id["t1"]["execution"]["run_result"] == "SUCCESS"   # ATK 报告原值
    assert by_id["t1"]["execution"]["passed"] is True
    failed = by_id["t2"]
    assert failed["status"] == STATUS_NOT_EXECUTABLE
    assert failed["generated_status"] == "HIT"
    assert failed["reason"] == "EXECUTION_FAILED"
    evidence = failed["evidence"]["execution"]
    assert evidence["kind"] == "execution_failed"
    assert evidence["failure_reason"].startswith("run opp task failed!")
    assert evidence["failure_reason"].endswith("[truncated]")
    # xlsx 的 failure_reason 只有泛化信息，真正原因从 atk.log 摘出来
    assert "RuntimeError: Expected 2D or 3D tensor, but got: [0, 2]" in evidence["failure_detail"]
    assert 'File "' not in evidence["failure_detail"]
    # 原目标记录不被修改
    assert plan["targets"][1]["status"] == "HIT"
    assert "execution" not in plan["targets"][1]


def test_three_state_summary_counts():
    plan, cases = _plan_and_cases()
    execution = _execution([_record(0), _record(1, "FAILED"), _record(2)])
    updated, _ = apply_execution(plan, cases, execution, inf_nan_modes=INF_NAN_MODES)
    summary = updated["execution_summary"]

    assert summary["constructed"] == 4          # t1..t4 有用例
    assert summary["executed"] == 3             # t4 (METADATA_ONLY) 没随批
    assert summary["passed"] == 2
    assert summary["failed"] == 1
    assert summary["not_executed"] == 1
    assert summary["downgraded"] == 1
    assert summary["records"] == 3
    assert updated["counts"][STATUS_NOT_EXECUTABLE] == 1
    assert updated["counts"]["HIT"] == 2
    assert updated["counts"]["planned"] == 5


def test_precision_is_recorded_but_not_judged():
    """精度只记录：运行 SUCCESS 即 PASSED；精度不通过不影响状态，也不降级。"""
    plan, cases = _plan_and_cases()
    execution = _execution([
        _record(0, precision=False, max_diff=1.0),   # 有限值：精度不通过
        _record(1, precision=False, max_diff=1.0),
        _record(2, precision=False, max_diff=1.0),   # Inf 模式：精度结论不可信
    ])
    updated, _ = apply_execution(plan, cases, execution, inf_nan_modes=INF_NAN_MODES)
    by_id = {item["target_id"]: item for item in updated["targets"]}

    assert by_id["t1"]["execution"]["passed"] is True
    assert by_id["t1"]["execution"]["precision_pass"] is False
    assert by_id["t1"]["execution"]["precision_applicable"] is True
    assert by_id["t1"]["execution"]["max_diff"] == 1.0
    assert by_id["t2"]["execution"]["passed"] is True
    assert by_id["t3"]["execution"]["passed"] is True
    assert by_id["t3"]["execution"]["precision_applicable"] is False
    # 精度不通过不算问题：状态不降级，三态里仍算通过
    assert by_id["t1"]["status"] == "HIT"
    assert updated["execution_summary"]["passed"] == 3
    # precision_failed 只是记录：只数"精度可信且不通过"的
    assert updated["execution_summary"]["precision_failed"] == 2


def test_missing_precision_column_does_not_affect_verdict():
    plan, cases = _plan_and_cases()
    execution = _execution([_record(0, precision=None, detail=False)])
    updated, _ = apply_execution(plan, cases, execution, inf_nan_modes=INF_NAN_MODES)
    assert updated["targets"][0]["execution"]["passed"] is True
    assert updated["targets"][0]["execution"]["precision_pass"] is None
    assert updated["execution_summary"]["passed"] == 1


def test_unknown_run_result_is_not_treated_as_failure():
    plan, cases = _plan_and_cases()
    execution = _execution([_record(0, "SKIPPED"), _record(1), _record(2)])
    updated, _ = apply_execution(plan, cases, execution, inf_nan_modes=INF_NAN_MODES)
    by_id = {item["target_id"]: item for item in updated["targets"]}
    assert by_id["t1"]["execution"]["run_result"] == "SKIPPED"
    assert by_id["t1"]["execution"]["passed"] is None
    assert by_id["t1"]["status"] == "HIT"
    assert updated["execution_summary"]["uninterpretable"] == 1


def test_not_executed_keeps_status():
    plan, cases = _plan_and_cases()
    updated, _ = apply_execution(plan, cases, _execution([]), inf_nan_modes=INF_NAN_MODES)
    by_id = {item["target_id"]: item for item in updated["targets"]}
    assert by_id["t1"]["execution"]["executed"] is False
    assert by_id["t1"]["execution"]["run_result"] is None
    assert by_id["t1"]["execution"]["passed"] is None
    assert by_id["t1"]["status"] == "HIT"
    assert updated["execution_summary"]["not_executed"] == 4


def test_record_not_matching_case_is_uninterpretable():
    plan, cases = _plan_and_cases()
    mismatched = _record(0, case_json={"id": 0, "inputs": [
        {"name": "self", "dtype": "fp32", "shape": [7]}]})
    updated, problems = apply_execution(plan, cases, _execution([mismatched]),
                                        inf_nan_modes=INF_NAN_MODES)
    assert updated["targets"][0]["execution"]["passed"] is None
    assert updated["targets"][0]["execution"]["mismatch"]
    assert any("shape [7]" in text for text in problems)


def test_list_length_is_compared_with_expanded_record():
    plan, cases = _plan_and_cases()
    cases[0] = _case(0, "t1", length=3)
    expanded = {"id": 0, "inputs": [[
        {"name": "self", "dtype": "fp32", "shape": [1]} for _ in range(2)]]}
    _, problems = apply_execution(plan, cases, _execution([_record(0, case_json=expanded)]),
                                  inf_nan_modes=INF_NAN_MODES)
    assert any("展开 2 个元素 != 用例长度 3" in text for text in problems)


def test_orphan_record_is_reported():
    plan, cases = _plan_and_cases()
    _, problems = apply_execution(plan, cases, _execution([_record(0), _record(99)]),
                                  inf_nan_modes=INF_NAN_MODES)
    assert any("用例 id 99" in text for text in problems)


def test_rerun_success_restores_status_and_is_idempotent():
    plan, cases = _plan_and_cases()
    failed = _execution([_record(0), _record(1, "FAILED"), _record(2)])
    first, _ = apply_execution(plan, cases, failed, inf_nan_modes=INF_NAN_MODES)
    again, _ = apply_execution(first, cases, failed, inf_nan_modes=INF_NAN_MODES)
    assert json.dumps(first, sort_keys=True) == json.dumps(again, sort_keys=True)

    passed = _execution([_record(0), _record(1), _record(2)])
    restored, _ = apply_execution(first, cases, passed, inf_nan_modes=INF_NAN_MODES)
    by_id = {item["target_id"]: item for item in restored["targets"]}
    assert by_id["t2"]["status"] == "HIT"
    assert by_id["t2"]["generated_status"] == "HIT"
    assert "execution" not in by_id["t2"]["evidence"]
    assert restored["execution_summary"]["restored"] == 1


def test_rerun_without_verdict_keeps_not_executable():
    """重跑没有给出明确结论（run_result 判读不了 / 未随批）时不能把失败状态恢复。"""
    plan, cases = _plan_and_cases()
    failed = _execution([_record(0), _record(1, "FAILED"), _record(2)])
    first, _ = apply_execution(plan, cases, failed, inf_nan_modes=INF_NAN_MODES)

    unknown = _execution([_record(0), _record(1, "???"), _record(2)])
    again, _ = apply_execution(first, cases, unknown, inf_nan_modes=INF_NAN_MODES)
    by_id = {item["target_id"]: item for item in again["targets"]}
    assert by_id["t2"]["status"] == STATUS_NOT_EXECUTABLE
    assert again["execution_summary"]["restored"] == 0

    missing, _ = apply_execution(first, cases, _execution([_record(0), _record(2)]),
                                 inf_nan_modes=INF_NAN_MODES)
    by_id = {item["target_id"]: item for item in missing["targets"]}
    assert by_id["t2"]["status"] == STATUS_NOT_EXECUTABLE
    assert missing["execution_summary"]["restored"] == 0


def test_engine_error_marks_nothing_executed():
    plan, cases = _plan_and_cases()
    execution = _execution([], status="error", engine_error="SSH 连接失败")
    updated, _ = apply_execution(plan, cases, execution, inf_nan_modes=INF_NAN_MODES)
    assert updated["execution_summary"]["engine_error"] == "SSH 连接失败"
    assert updated["execution_summary"]["not_executed"] == 4
    assert all(item["status"] != STATUS_NOT_EXECUTABLE for item in updated["targets"])


def test_summarize_does_not_trust_ledger_execution_block():
    plan, cases = _plan_and_cases()
    plan["targets"][1]["execution"] = {"run_result": "SUCCESS", "passed": True}
    blocks, summary, _ = summarize(plan, cases, _execution([_record(1, "FAILED")]),
                                   inf_nan_modes=INF_NAN_MODES)
    assert blocks["t2"]["run_result"] == "FAILED"
    assert blocks["t2"]["passed"] is False
    assert summary["failed"] == 1


def test_failure_detail_from_log_returns_none_without_match():
    from agent.generators.atk_coverage.special_value.execution import failure_detail_from_log

    assert failure_detail_from_log(None, "1") is None
    assert failure_detail_from_log("case 2 run opp failed: boom", "1") is None


def test_failure_detail_from_log_skips_report_table_rows():
    from agent.generators.atk_coverage.special_value.execution import failure_detail_from_log

    log = "\n".join([
        "[2026-12-28 09:46:00,288] [ERROR] [w] [opp_tasks.py:513]  case 7 run opp failed: "
        "标杆输出为空，请检查标杆是否运行失败或者没有输出",
        "[2026-12-28 09:46:00,482] [INFO] [ResultProcess-5] [reports.py:141]  ",
        "|   id_7   | pyaclnn_0_input_bytes | cpu_0_input_bytes | accuracy |",
        "| pyaclnn_0 |          None         |        None       |    -     |",
        "[2026-12-28 09:46:00,634] [ERROR] [w] [celery_base_task.py:91]  aclnnFoo_7 task failed.",
        "RuntimeError: run opp task failed!",
    ])
    detail = failure_detail_from_log(log, "7")
    assert detail is not None
    assert "标杆输出为空" in detail
    assert "pyaclnn_0_input_bytes" not in detail


def _execution_for(cases, *, failed_ids=(), metadata_only=False):
    records = []
    for case in cases:
        block = case.get("special_value") or {}
        if block.get("metadata_only") and not metadata_only:
            continue
        records.append({
            "id": str(case["id"]),
            "run_result": "FAILED" if case["id"] in failed_ids else "SUCCESS",
            "failure_reason": "run opp task failed!" if case["id"] in failed_ids else None,
            "case_json": {"id": case["id"], "inputs": case["inputs"]},
            "extra": {"cpu_0_精度通过": True, "精度详情": "{'cpu_0': [{'max_diff': 0.0}]}"},
        })
    return {"status": "success", "engine_error": "",
            "task_report_data": {"report_records": records, "parse_error": None}}


def _write(tmp_path, name, payload):
    path = tmp_path / name
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_validator_reports_three_state(artifacts, tmp_path):
    from scripts.validate_atk_special_value import validate

    constraints_path, plan_path, cases_path = artifacts
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    execution = _execution_for(cases)
    updated, problems = apply_execution(plan, cases, execution,
                                        inf_nan_modes=INF_NAN_MODES)
    assert problems == []
    written = _write(tmp_path, "plan_exec.json", updated)
    execution_path = _write(tmp_path, "execution.json", execution)

    report = validate(constraints_path, written, cases_path, execution_path=execution_path)

    assert report["errors"] == [], report["errors"]
    assert report["execution_ok"] is True
    coverage = report["coverage"]
    assert coverage["constructed"] == coverage["executed"] + coverage["not_executed"]
    assert coverage["passed"] == coverage["executed"]
    # Abs 的 complex 目标 ENGINE_ERROR + random_inf_range 不可构造 → 生成侧仍非全绿
    assert report["generation_ok"] is False
    assert report["ok"] is False


def test_validator_flags_unwritten_execution(artifacts, tmp_path):
    from scripts.validate_atk_special_value import validate

    constraints_path, plan_path, cases_path = artifacts
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    execution_path = _write(tmp_path, "execution.json", _execution_for(cases))

    report = validate(constraints_path, plan_path, cases_path, execution_path=execution_path)

    assert any("目标记录缺少 execution 块" in err for err in report["errors"])
    assert report["execution_ok"] is False


def test_validator_flags_failed_target_still_counted_as_hit(artifacts, tmp_path):
    from scripts.validate_atk_special_value import validate

    constraints_path, plan_path, cases_path = artifacts
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    hit = next(item for item in plan["targets"] if item["status"] == "HIT")
    execution = _execution_for(cases, failed_ids={hit["case_id"]})
    execution_path = _write(tmp_path, "execution.json", execution)

    report = validate(constraints_path, plan_path, cases_path, execution_path=execution_path)

    assert any("真机运行失败却仍记" in err for err in report["errors"])
    assert "EXECUTION_FAILED" in report["execution"]["not_green"]

    updated, _ = apply_execution(plan, cases, execution, inf_nan_modes=INF_NAN_MODES)
    written = _write(tmp_path, "plan_exec.json", updated)
    report = validate(constraints_path, written, cases_path, execution_path=execution_path)
    assert report["errors"] == [], report["errors"]
    assert report["counts"].get(STATUS_NOT_EXECUTABLE) == 1
    assert report["execution"]["target_results"][hit["target_id"]]["passed"] is False



# ---- 校验器与逐规则报告 ----

def test_validator_recomputes_targets_and_finds_no_errors(artifacts):
    path, plan, cases = artifacts
    report = validate(path, plan, cases)

    assert report["errors"] == [], report["errors"]
    assert report["expected_targets"] == report["ledger_targets"]
    # Abs 的 complex32/64 目标因求解器不支持 dtype 记 ENGINE_ERROR → 报告非全绿（诚实信号）
    assert "ENGINE_ERROR" in report["not_green"]
    assert report["ok"] is False


def test_validator_detects_tampered_shape(artifacts, tmp_path):
    path, plan, cases = artifacts
    payload = json.loads(cases.read_text(encoding="utf-8"))
    for case in payload:
        if case["special_value"]["rule_id"] == "boundary_bottom.v2":
            main = next(e for e in case["inputs"] if e["name"] == "self")
            main["shape"] = [2] * len(main["shape"])
            break
    else:  # pragma: no cover
        pytest.skip("没有 bottom 用例可篡改")

    tampered = tmp_path / "cases_tampered.json"
    tampered.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    report = validate(path, plan, tampered)

    assert report["ok"] is False
    assert any("bottom" in err for err in report["errors"]), report["errors"]


def test_validator_detects_missing_target(artifacts, tmp_path):
    path, plan, cases = artifacts
    ledger = json.loads(plan.read_text(encoding="utf-8"))
    ledger["targets"] = ledger["targets"][1:]
    trimmed = tmp_path / "plan_trimmed.json"
    trimmed.write_text(json.dumps(ledger, ensure_ascii=False), encoding="utf-8")

    report = validate(path, trimmed, cases)
    assert report["ok"] is False
    assert any("目标记录缺少期望目标" in err for err in report["errors"])


def test_validator_detects_missing_case(artifacts, tmp_path):
    path, plan, cases = artifacts
    payload = json.loads(cases.read_text(encoding="utf-8"))
    # 删掉一条 HIT 用例 → 目标记录说 HIT 但没有对应用例
    for index, case in enumerate(payload):
        if case["special_value"]["rule_id"] == "tensor_rank0.v2":
            payload.pop(index)
            break
    trimmed = tmp_path / "cases_trimmed.json"
    trimmed.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    report = validate(path, plan, trimmed)
    assert report["ok"] is False
    assert any("没有对应用例" in err for err in report["errors"])


def _tampered_plan(plan, tmp_path, name, mutate):
    ledger = json.loads(plan.read_text(encoding="utf-8"))
    mutate(ledger)
    out = tmp_path / name
    out.write_text(json.dumps(ledger, ensure_ascii=False), encoding="utf-8")
    return out


def test_validator_detects_duplicate_target_id(artifacts, tmp_path):
    path, plan, cases = artifacts
    tampered = _tampered_plan(
        plan, tmp_path, "plan_dup.json",
        lambda ledger: ledger["targets"].append(dict(ledger["targets"][0])))
    report = validate(path, tampered, cases)
    assert any("target_id 重复" in err for err in report["errors"])


def test_validator_detects_tampered_counts(artifacts, tmp_path):
    path, plan, cases = artifacts
    tampered = _tampered_plan(
        plan, tmp_path, "plan_counts.json",
        lambda ledger: ledger["counts"].__setitem__("HIT", ledger["counts"]["HIT"] + 1))
    report = validate(path, tampered, cases)
    assert any("counts.HIT" in err for err in report["errors"])


def test_validator_detects_wrong_not_generated_entry(artifacts, tmp_path):
    path, plan, cases = artifacts
    ledger = json.loads(plan.read_text(encoding="utf-8"))
    if ledger.get("not_generated"):
        mutate = lambda data: data["not_generated"].pop()  # noqa: E731
        needle = "not_generated 缺少期望条目"
    else:
        # 该夹具没有 not_generated 条目：反向验证"多出条目"也能被发现
        mutate = lambda data: data.setdefault("not_generated", []).append({  # noqa: E731
            "target_id": "tensor_rank0.v2|self|fp32|ndim=0",
            "status": "NOT_GENERATED", "reason": "RANK0_NOT_DECLARED",
        })
        needle = "not_generated 多出条目"
    tampered = _tampered_plan(
        plan, tmp_path, "plan_not_generated.json", mutate)
    report = validate(path, tampered, cases)
    assert any(needle in err for err in report["errors"]), report["errors"]


def test_validator_detects_orphan_case(artifacts, tmp_path):
    path, plan, cases = artifacts
    payload = json.loads(cases.read_text(encoding="utf-8"))
    payload.append({**payload[0], "id": 9999,
                    "special_value": {**payload[0]["special_value"],
                                      "target_id": "not.in.ledger"}})
    tampered = tmp_path / "cases_orphan.json"
    tampered.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    report = validate(path, plan, tampered)
    assert any("孤儿用例" in err for err in report["errors"])


def test_validator_rejects_unknown_standard_without_raising(artifacts, tmp_path):
    path, plan, cases = artifacts
    tampered = _tampered_plan(
        plan, tmp_path, "plan_standard.json",
        lambda ledger: ledger.__setitem__("standard", "enterprise"))
    report = validate(path, tampered, cases)
    assert report["ok"] is False
    assert any("未知 standard" in err for err in report["errors"])


def test_validator_detects_platform_mismatch(artifacts, tmp_path):
    path, plan, cases = artifacts
    real_platform = json.loads(path.read_text(encoding="utf-8"))["product_support"][0]
    tampered = _tampered_plan(
        plan, tmp_path, "plan_platform.json",
        lambda ledger: ledger.__setitem__("platform", "别的平台"))
    report = validate(path, tampered, cases, platform=real_platform)
    assert report["ok"] is False
    assert any("与目标记录里的" in err for err in report["errors"])


def test_validator_reports_per_rule_statuses_and_summary(artifacts):
    path, plan, cases = artifacts
    report = validate(path, plan, cases)
    spec = load_spec()
    rules = report["rules"]
    assert [rule["rule_id"] for rule in rules] == [rule.id for rule in spec.rules]
    assert [rule["index"] for rule in rules] == list(range(1, len(spec.rules) + 1))
    allowed = {"PASS", "GAP", "UNREACHABLE", "NOT_APPLICABLE", "UNVERIFIABLE",
               "NOT_IMPLEMENTED"}
    for rule in rules:
        assert rule["status"] in allowed
        assert isinstance(rule["details"], dict)
        assert isinstance(rule["gap_detail"], list)
        assert isinstance(rule["exempt_detail"], list)
    summary = report["summary"]
    assert summary["total_rules"] == len(spec.rules) == 6
    for key, status in (("pass", "PASS"), ("gap", "GAP"),
                        ("not_applicable", "NOT_APPLICABLE"),
                        ("unreachable", "UNREACHABLE")):
        assert summary[key] == sum(1 for rule in rules if rule["status"] == status)
    by_id = {rule["rule_id"]: rule for rule in rules}
    # Abs 的主 Tensor 是 Tensor 不是 list(Tensor) → 规则 6 不适用
    assert by_id["tensorlist_length.v2"]["status"] == "NOT_APPLICABLE"
    assert by_id["tensorlist_length.v2"]["details"]["reason"] == "MAIN_TENSOR_NOT_LIST"
    # Abs 有 complex dtype 目标 ENGINE_ERROR / random_inf_range 不可构造 → 内容规则 GAP
    assert by_id["inf_nan_zero.v2"]["status"] == "GAP"
    assert by_id["inf_nan_zero.v2"]["gap_detail"]
    assert report["spec_version"] == spec.version


def test_rule_results_cover_pass_unreachable_and_not_applicable():
    from types import SimpleNamespace
    from agent.generators.atk_coverage.special_value.report import build_rule_results
    from agent.generators.atk_coverage.special_value.targets import SpecialTarget, TargetSet

    spec = load_spec()

    def _target(rule_id, target_id, kind, **extra):
        return SpecialTarget(target_id=target_id, rule_id=rule_id, kind=kind,
                             main_tensor="x", dtype="fp32", **extra)

    expected = TargetSet(
        standard="commercial", spec_version=spec.version, spec_sha256=spec.sha256,
        main_tensor=SimpleNamespace(name="x"),  # 非 None：有主 Tensor
        targets=[
            _target("boundary_bottom.v2", "t-bottom", "boundary_bottom"),
            _target("boundary_top.v2", "t-top", "boundary_top"),
            _target("tensorlist_length.v2", "t-len", "list_length"),
            _target("empty.v2", "t-empty", "empty"),
        ],
        not_generated=[_target("tensor_rank0.v2", "t-rank0", "rank0",
                               status="NOT_GENERATED", reason="RANK0_NOT_DECLARED")],
        notes=[{"kind": "rule", "rule_id": "inf_nan_zero.v2",
                "reason": "NDIM_DOMAIN_EMPTY"}],
    )
    ledger = [
        {"target_id": "t-bottom", "status": "HIT", "reason": ""},
        {"target_id": "t-top", "status": "EXEMPT", "reason": "SOLVER_UNSAT"},
        {"target_id": "t-len", "status": "HIT", "reason": ""},
        {"target_id": "t-empty", "status": "GAP", "reason": "SOLVER_UNKNOWN"},
    ]
    rules, summary = build_rule_results(
        spec, expected=expected, ledger_items=ledger, length_blocked={"t-len"})
    by_id = {rule["rule_id"]: rule for rule in rules}
    assert by_id["boundary_bottom.v2"]["status"] == "PASS"
    assert by_id["boundary_top.v2"]["status"] == "UNREACHABLE"
    assert by_id["boundary_top.v2"]["exempt_detail"] == ["t-top: SOLVER_UNSAT"]
    assert by_id["tensor_rank0.v2"]["status"] == "NOT_APPLICABLE"
    assert by_id["tensor_rank0.v2"]["details"]["reason"] == "RANK0_NOT_DECLARED"
    assert by_id["inf_nan_zero.v2"]["status"] == "NOT_APPLICABLE"
    assert by_id["inf_nan_zero.v2"]["details"]["reason"] == "NDIM_DOMAIN_EMPTY"
    assert by_id["empty.v2"]["status"] == "GAP"
    assert by_id["empty.v2"]["gap_detail"] == ["t-empty: GAP（SOLVER_UNKNOWN）"]
    assert by_id["tensorlist_length.v2"]["status"] == "GAP"
    assert "工程限额" in by_id["tensorlist_length.v2"]["gap_detail"][0]
    assert summary["pass"] == 1 and summary["unreachable"] == 1
    assert summary["gap"] == 2 and summary["not_applicable"] == 2
    assert summary["exempt"] == 1

    # 没有主 Tensor：6 条规则全部不适用
    no_tensor = TargetSet(
        standard="commercial", spec_version=spec.version, spec_sha256=spec.sha256,
        main_tensor=None,
        notes=[{"kind": "main_tensor", "reason": "NO_TENSOR_INPUT", "candidates": []}],
    )
    rules, summary = build_rule_results(spec, expected=no_tensor, ledger_items=[])
    assert all(rule["status"] == "NOT_APPLICABLE" for rule in rules)
    assert all(rule["details"]["reason"] == "NO_TENSOR_INPUT" for rule in rules)
    assert summary["not_applicable"] == 6


def test_markdown_report_lists_rules_and_gaps(artifacts):
    from scripts.validate_atk_special_value import render_markdown

    path, plan, cases = artifacts
    report = validate(path, plan, cases)
    text = render_markdown(report, plan_path=plan, cases_path=cases, constraints_path=path)
    assert "# 特殊值（SPECIAL_VALUE）用例校验报告" in text
    assert "## 规则一览（6 条）" in text
    for rule in report["rules"]:
        assert rule["rule_id"] in text
    assert "## 不满足（GAP）明细" in text
    assert "NOT_APPLICABLE" in text
    assert "PASS" in text and "GAP" in text


def test_validator_counts_reject_unknown_status_key(artifacts, tmp_path):
    path, plan, cases = artifacts
    tampered = _tampered_plan(
        plan, tmp_path, "plan_extra_counts.json",
        lambda ledger: ledger["counts"].__setitem__("FAKE_STATUS", 5))
    report = validate(path, tampered, cases)
    assert any("不是目标记录里的状态" in err for err in report["errors"]), report["errors"]


def test_validator_allows_not_executable_without_new_verdict(artifacts, tmp_path):
    """失败重跑但本次未随批 / 无记录（passed=None）时，NOT_EXECUTABLE 保持原状不报错。"""
    path, plan, cases_path = artifacts
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    ledger = json.loads(plan.read_text(encoding="utf-8"))
    target = next(item for item in ledger["targets"] if item["status"] == "HIT")
    target["status"] = STATUS_NOT_EXECUTABLE
    target["generated_status"] = "HIT"
    target["reason"] = "EXECUTION_FAILED"
    target["execution"] = {"run_result": None, "passed": None}
    execution = _execution_for(cases)
    execution["task_report_data"]["report_records"] = [
        record for record in execution["task_report_data"]["report_records"]
        if str(record["id"]) != str(target["case_id"])
    ]
    written = _write(tmp_path, "plan_not_exec_no_record.json", ledger)
    execution_path = _write(tmp_path, "execution_no_record.json", execution)

    report = validate(path, written, cases_path, execution_path=execution_path)

    assert not any("记 NOT_EXECUTABLE" in err for err in report["errors"]), report["errors"]
    # 执行侧未覆盖项：HIT 目标没有执行记录
    assert "EXECUTION_NOT_RUN" in report["execution"]["not_green"]
    assert report["execution_ok"] is False


def test_validator_detects_special_value_block_mismatch(artifacts, tmp_path):
    path, plan, cases = artifacts
    payload = json.loads(cases.read_text(encoding="utf-8"))
    payload[0]["special_value"]["rule_id"] = "bogus_rule.v2"
    tampered = tmp_path / "cases_block_mismatch.json"
    tampered.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    report = validate(path, plan, tampered)
    assert any("special_value.rule_id" in err for err in report["errors"]), report["errors"]
