# -*- coding: UTF-8 -*-
"""分批执行（plan / run / merge）单测。"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.execute_case_batches as batches  # noqa: E402


def _batch_root(iter_dir):
    """批次工作目录的根。"""
    return iter_dir / "atk_coverage" / "execution" / "batches"


def _execution_dir(iter_dir):
    """特殊值 / 异常值合并结果与日志的目录。"""
    return iter_dir / "atk_coverage" / "execution"


def _special_case(idx, tensor_bytes, *, rule_id="boundary_bottom.v1", metadata_only=False):
    return {
        "id": idx,
        "inputs": [],
        "special_value": {
            "target_id": f"t{idx}",
            "rule_id": rule_id,
            "metadata_only": metadata_only,
            "tensor_bytes": tensor_bytes,
        },
    }


# ── plan / 切分 ─────────────────────────────────────────────────────────────


def test_plan_slicing_smoke_normal_large_and_exclusions():
    cases = [
        _special_case(0, 100),
        _special_case(1, 100),
        _special_case(2, 100, rule_id="boundary_top.v2"),
        _special_case(3, 10_000),  # large
        _special_case(4, 100),
        _special_case(5, 100, metadata_only=True),
        _special_case(6, 100),
    ]
    params = dict(batches.DEFAULT_PARAMS)
    params.update({
        "max_cases": 2,
        "max_bytes": 250,
        "large_bytes": 1000,
        "smoke_cases": 2,
    })
    plan = batches.build_plan(
        cases, class_name="special", source_name="cases_special.json", params=params,
        exclude_special_rules=["boundary_top.v2"],
    )
    assert plan["class"] == "special"
    assert plan["source"] == "cases_special.json"
    batch_list = plan["batches"]
    kinds = [b["kind"] for b in batch_list]
    # 冒烟 2 条（case 0、1），普通批（case 4、6），大占用批（case 3）排在最后
    assert kinds == ["smoke", "normal", "large"]
    assert batch_list[0]["case_indexes"] == [0, 1]
    assert batch_list[1]["case_indexes"] == [4, 6]
    assert batch_list[2]["case_indexes"] == [3]
    assert batch_list[2]["timeout_seconds"] == params["large_run_timeout"]
    assert batch_list[0]["timeout_seconds"] == params["run_timeout"]
    assert [b["batch_id"] for b in batch_list] == ["b001", "b002", "b003"]
    assert [b["dir"] for b in batch_list] == ["batch_001", "batch_002", "batch_003"]
    assert plan["excluded"]["metadata_only"] == [5]
    assert plan["excluded"]["special_rules"] == {"boundary_top.v2": [2]}
    assert all(b["status"] == "pending" for b in batch_list)


def test_plan_packs_by_max_bytes_and_unknown_bytes():
    cases = [
        _special_case(0, 100),
        _special_case(1, 100),
        {"id": 2, "inputs": [{"name": "x", "type": "tensor", "shape": [0], "dtype": "fp16"}]},  # 字节判不了
        _special_case(3, 10),
    ]
    params = dict(batches.DEFAULT_PARAMS)
    params.update({"max_cases": 10, "max_bytes": 150, "large_bytes": 1000, "smoke_cases": 0})
    plan = batches.build_plan(
        cases, class_name="normal", source_name="cases.json", params=params)
    batch_list = plan["batches"]
    assert [b["kind"] for b in batch_list] == ["normal", "normal"]
    assert batch_list[0]["case_indexes"] == [0]
    assert batch_list[0]["unknown_bytes"] == 0
    assert batch_list[1]["case_indexes"] == [1, 2, 3]
    assert batch_list[1]["unknown_bytes"] == 1
    assert batch_list[1]["estimated_bytes"] == 110


def test_plan_single_case_larger_than_max_bytes_still_batched():
    cases = [_special_case(0, 900), _special_case(1, 10)]
    params = dict(batches.DEFAULT_PARAMS)
    params.update({"max_cases": 10, "max_bytes": 500, "large_bytes": 1000, "smoke_cases": 0})
    plan = batches.build_plan(
        cases, class_name="special", source_name="cases_special.json", params=params)
    assert [b["case_indexes"] for b in plan["batches"]] == [[0], [1]]


def test_plan_include_metadata_only_and_skip_batch():
    cases = [_special_case(0, 100, metadata_only=True), _special_case(1, 100)]
    params = dict(batches.DEFAULT_PARAMS)
    params.update({"include_metadata_only": True, "smoke_cases": 0, "max_cases": 1})
    plan = batches.build_plan(
        cases, class_name="invalid", source_name="cases_invalid.json", params=params,
        skip_batches=["b002"],
    )
    assert plan["excluded"]["metadata_only"] == []
    assert [b["case_indexes"] for b in plan["batches"]] == [[0], [1]]
    assert plan["batches"][1]["status"] == "skipped"
    with pytest.raises(ValueError):
        batches.build_plan(
            cases, class_name="invalid", source_name="cases_invalid.json", params=params,
            skip_batches=["b999"],
        )


def test_plan_cli_writes_plan_under_class_dir(tmp_path):
    iter_dir = tmp_path / "iter_001"
    iter_dir.mkdir()
    (iter_dir / "cases_special.json").write_text(
        json.dumps([_special_case(0, 10), _special_case(1, 20)]), encoding="utf-8")
    code = batches.main([
        "plan", "--iter-dir", str(iter_dir), "--class", "special",
        "--max-cases", "1", "--smoke-cases", "0", "--large-bytes", "0",
    ])
    assert code == 0
    plan_path = _batch_root(iter_dir) / "special" / "batch_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["class"] == "special"
    assert len(plan["batches"]) == 2
    assert plan["source_case_count"] == 2


# ── 完成判定 ────────────────────────────────────────────────────────────────


def _result(status="success", *, passed=2, failed=0, record_count=2, engine_error=""):
    return {
        "status": status,
        "passed": passed,
        "failed": failed,
        "total": passed + failed,
        "records": [{"id": i} for i in range(record_count)],
        "engine_error": engine_error,
        "task_report_data": {"record_count": record_count, "passed": passed, "failed": failed},
    }


def test_classify_done():
    kind, reason = batches.classify_batch_result(_result(), 2)
    assert kind == "done" and reason == ""


def test_classify_timeout_is_incomplete_even_with_engine_error():
    res = _result(status="timeout", passed=0, failed=0, record_count=0,
                  engine_error="未找到输出目录")
    assert batches.classify_batch_result(res, 2)[0] == "incomplete_timeout"


def test_classify_count_mismatch_and_missing():
    assert batches.classify_batch_result(_result(record_count=1), 2)[0] == "incomplete_count"
    assert batches.classify_batch_result(_result(record_count=3), 2)[0] == "incomplete_count"
    assert batches.classify_batch_result(None, 2)[0] == "failed"


def test_classify_hard_failure():
    assert batches.classify_batch_result(_result(status="error"), 2)[0] == "failed"
    assert batches.classify_batch_result(_result(engine_error="SSH 连接失败"), 2)[0] == "failed"
    bad_report = _result()
    bad_report["task_report_data"]["parse_error"] = "xlsx 损坏"
    assert batches.classify_batch_result(bad_report, 2)[0] == "failed"


# ── run（替换子进程） ────────────────────────────────────────────────────────


def _make_iter(tmp_path):
    run_dir = tmp_path / "run"
    iter_dir = run_dir / "iter_001"
    iter_dir.mkdir(parents=True)
    (run_dir / "run_state.json").write_text(json.dumps({
        "operator_doc": str(run_dir / "inputs" / "aclnnX.md"),
        "atk_case_types": ["normal"],
    }), encoding="utf-8")
    (run_dir / "inputs").mkdir()
    (run_dir / "inputs" / "aclnnX.md").write_text("# doc", encoding="utf-8")
    (iter_dir / "constraints.json").write_text(json.dumps({
        "operator_name": "aclnnX", "product_support": ["AtlasA2"],
    }), encoding="utf-8")
    return run_dir, iter_dir


def test_run_retries_timeout_with_doubled_timeout(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases_special.json").write_text(
        json.dumps([_special_case(0, 10), _special_case(1, 10)]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "special" / "batch_plan.json"
    assert batches.main([
        "plan", "--iter-dir", str(iter_dir), "--class", "special",
        "--smoke-cases", "0", "--large-bytes", "0", "--retry-on-timeout", "1",
        "--run-timeout", "100",
    ]) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    batch_dir = plan_path.parent / plan["batches"][0]["dir"]
    calls = []
    real_timeouts = []

    def fake_invoke(cmd, cwd=ROOT, log_path=None):
        calls.append(list(cmd))
        if "--generate" in cmd:
            (batch_dir / "cases_executor.py").write_text("x = 1\n", encoding="utf-8")
            (batch_dir / "cases_expanded.json").write_text("[]", encoding="utf-8")
            (batch_dir / "generate_result.json").write_text(
                json.dumps({"status": "generate", "engine_error": ""}), encoding="utf-8")
            return 0, "", ""
        if cmd[1].endswith("validate_artifacts.py"):
            return 0, '{"valid": true, "errors": []}', ""
        real_timeouts.append(float(cmd[cmd.index("--run-timeout") + 1]))
        if len(real_timeouts) == 1:
            (batch_dir / "execution_result.json").write_text(
                json.dumps({"status": "timeout", "engine_error": "", "duration": 1.0}),
                encoding="utf-8")
        else:
            (batch_dir / "execution_result.json").write_text(
                json.dumps(_result(record_count=2)), encoding="utf-8")
        return 0, "", ""

    monkeypatch.setattr(batches, "_invoke", fake_invoke)
    code = batches.main(["run", "--iter-dir", str(iter_dir), "--class", "special"])
    assert code == 0
    assert real_timeouts == [100.0, 200.0]
    updated = json.loads(plan_path.read_text(encoding="utf-8"))
    batch = updated["batches"][0]
    assert batch["status"] == "done"
    assert batch["attempts"] == 2
    assert batch["timeout_seconds"] == 200.0
    generated = [c for c in calls if "--generate" in c]
    assert len(generated) == 1
    assert "--run-timeout" in generated[0]


def test_run_hard_failure_stops_and_resume_skips_done(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    cases = [_special_case(i, 10) for i in range(3)]
    (iter_dir / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert batches.main([
        "plan", "--iter-dir", str(iter_dir), "--class", "normal",
        "--max-cases", "1", "--smoke-cases", "0", "--large-bytes", "0",
    ]) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert len(plan["batches"]) == 3
    # 第一批直接 done，第二批 engine_error 硬故障，第三批不跑
    invoked_for = []

    def fake_invoke(cmd, cwd=ROOT, log_path=None):
        if "--generate" in cmd:
            bdir = Path(cmd[cmd.index("--output") + 1]).parent
            (bdir / "cases_executor.py").write_text("x = 1\n", encoding="utf-8")
            (bdir / "cases_expanded.json").write_text("[]", encoding="utf-8")
            (bdir / "generate_result.json").write_text(
                json.dumps({"status": "generate", "engine_error": ""}), encoding="utf-8")
            return 0, "", ""
        if cmd[1].endswith("validate_artifacts.py"):
            return 0, '{"valid": true}', ""
        out = Path(cmd[cmd.index("--output") + 1])
        invoked_for.append(out.parent.name)
        if out.parent.name == "batch_001":
            out.write_text(json.dumps(_result(record_count=1)), encoding="utf-8")
        else:
            out.write_text(json.dumps(_result(status="error", engine_error="SSH 连接失败")),
                           encoding="utf-8")
        return 0, "", ""

    monkeypatch.setattr(batches, "_invoke", fake_invoke)
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2
    updated = json.loads(plan_path.read_text(encoding="utf-8"))
    statuses = [b["status"] for b in updated["batches"]]
    assert statuses == ["done", "failed", "pending"]
    assert "SSH" in updated["batches"][1]["reason"]
    assert invoked_for == ["batch_001", "batch_002"]

    # 续跑：跳过 done 的 batch_001，只重做 batch_002 与 batch_003
    invoked_for.clear()

    def fake_invoke_ok(cmd, cwd=ROOT, log_path=None):
        if "--generate" in cmd:
            bdir = Path(cmd[cmd.index("--output") + 1]).parent
            if not (bdir / "generate_result.json").is_file():
                (bdir / "cases_executor.py").write_text("x = 1\n", encoding="utf-8")
                (bdir / "cases_expanded.json").write_text("[]", encoding="utf-8")
                (bdir / "generate_result.json").write_text(
                    json.dumps({"status": "generate", "engine_error": ""}), encoding="utf-8")
            return 0, "", ""
        if cmd[1].endswith("validate_artifacts.py"):
            return 0, '{"valid": true}', ""
        out = Path(cmd[cmd.index("--output") + 1])
        invoked_for.append(out.parent.name)
        out.write_text(json.dumps(_result(record_count=1)), encoding="utf-8")
        return 0, "", ""

    monkeypatch.setattr(batches, "_invoke", fake_invoke_ok)
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert invoked_for == ["batch_002", "batch_003"]
    final = json.loads(plan_path.read_text(encoding="utf-8"))
    assert [b["status"] for b in final["batches"]] == ["done", "done", "done"]


# ── merge ───────────────────────────────────────────────────────────────────


def _write_batch_result(batch_dir: Path, *, passed, failed, plog_status="collected",
                        log_text="", error_text=""):
    batch_dir.mkdir(parents=True, exist_ok=True)
    records = [{"id": i, "run_result": "pass" if i < passed else "fail"}
               for i in range(passed + failed)]
    plog_dir = batch_dir / "execution_logs" / "plog"
    raw_dir = plog_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "device.log").write_text(f"log {batch_dir.name}", encoding="utf-8")
    error_summary = plog_dir / "error_summary.log"
    error_summary.write_text(error_text, encoding="utf-8")
    manifest = plog_dir / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    result = {
        "status": "success" if failed == 0 else "failed",
        "mode": "real",
        "passed": passed,
        "failed": failed,
        "total": passed + failed,
        "records": records,
        "engine_error": "",
        "duration": 1.5,
        "stdout": f"stdout {batch_dir.name}",
        "stderr": "",
        "log_content": log_text,
        "task_report_data": {
            "report_path": None,
            "sheet_name": "S1",
            "record_count": passed + failed,
            "passed": passed,
            "failed": failed,
            "report_records": records,
            "parse_error": None,
        },
        "plog": {
            "status": plog_status,
            "remote_plog_dir": "/root/ascend/log/debug",
            "local_dir": str(plog_dir.resolve()),
            "raw_dir": str(raw_dir.resolve()),
            "error_summary": str(error_summary.resolve()),
            "manifest": str(manifest.resolve()),
            "file_count": 1,
            "error_count": len(error_text.splitlines()),
            "grep_exit_code": 0,
            "tar_exit_code": 0,
            "collection_error": "",
        },
    }
    (batch_dir / "execution_result.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def test_merge_sums_and_validates(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps([
        {"id": 0, "inputs": []}, {"id": 1, "inputs": []}, {"id": 2, "inputs": []},
    ]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert batches.main([
        "plan", "--iter-dir", str(iter_dir), "--class", "normal",
        "--max-cases", "2", "--smoke-cases", "0", "--large-bytes", "0",
    ]) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    b1 = plan_path.parent / plan["batches"][0]["dir"]
    b2 = plan_path.parent / plan["batches"][1]["dir"]
    _write_batch_result(b1, passed=2, failed=0, error_text="err b1\n")
    _write_batch_result(b2, passed=0, failed=1, error_text="err b2\n")
    for batch in plan["batches"]:
        batch["status"] = "done"
        batch["duration_seconds"] = 1.5
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    code = batches.main(["merge", "--iter-dir", str(iter_dir), "--class", "normal"])
    assert code == 0
    merged_path = iter_dir / "execution_result.json"
    merged = json.loads(merged_path.read_text(encoding="utf-8"))
    assert merged["passed"] == 2
    assert merged["failed"] == 1
    assert merged["total"] == 3
    assert merged["status"] == "failed"
    assert merged["engine_error"] == ""
    assert len(merged["records"]) == 3
    assert merged["task_report_data"]["record_count"] == 3
    assert merged["task_report_data"]["passed"] == 2
    assert merged["task_report_data"]["failed"] == 1
    assert [b["batch_id"] for b in merged["batches"]] == ["b001", "b002"]
    assert merged["plog"]["status"] == "collected"
    assert merged["plog"]["file_count"] == 2
    assert merged["plog"]["error_count"] == 2
    assert Path(merged["plog"]["raw_dir"]).is_dir()
    assert (Path(merged["plog"]["raw_dir"]) / "batch_001" / "device.log").is_file()
    assert (Path(merged["plog"]["raw_dir"]) / "batch_002" / "device.log").is_file()
    error_text = Path(merged["plog"]["error_summary"]).read_text(encoding="utf-8")
    assert "err b1" in error_text and "err b2" in error_text
    # 合并结果必须能过 validate_artifacts execution
    from scripts.validate_artifacts import validate_execution
    assert validate_execution(merged) == []


def test_merge_refuses_when_not_all_done(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases_special.json").write_text(
        json.dumps([_special_case(0, 10)]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "special" / "batch_plan.json"
    assert batches.main([
        "plan", "--iter-dir", str(iter_dir), "--class", "special",
        "--smoke-cases", "0", "--large-bytes", "0",
    ]) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["batches"][0]["status"] = "incomplete"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    assert batches.main(["merge", "--iter-dir", str(iter_dir), "--class", "special"]) == 2
    assert not (_execution_dir(iter_dir) / "execution_result_special.json").exists()


def test_merge_ignores_skipped_batches(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps([
        {"id": 0, "inputs": []}, {"id": 1, "inputs": []},
    ]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert batches.main([
        "plan", "--iter-dir", str(iter_dir), "--class", "normal",
        "--max-cases", "1", "--smoke-cases", "0", "--large-bytes", "0",
        "--skip-batch", "b002",
    ]) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    b1 = plan_path.parent / plan["batches"][0]["dir"]
    _write_batch_result(b1, passed=1, failed=0)
    plan["batches"][0]["status"] = "done"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    assert batches.main(["merge", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    merged = json.loads((iter_dir / "execution_result.json").read_text(encoding="utf-8"))
    assert merged["passed"] == 1 and merged["total"] == 1
    assert [b["batch_id"] for b in merged["batches"]] == ["b001"]


# ── 产物指纹与旧结果清理 ────────────────────────────────────────────────────


def _plan_normal(iter_dir, *, max_cases=1, extra=()):
    return batches.main([
        "plan", "--iter-dir", str(iter_dir), "--class", "normal",
        "--max-cases", str(max_cases), "--smoke-cases", "0", "--large-bytes", "0",
        *extra,
    ])


def _set_statuses(plan_path: Path, statuses):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    for batch, status in zip(plan["batches"], statuses):
        batch["status"] = status
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    return plan


def _fake_generate(bdir: Path):
    (bdir / "cases_executor.py").write_text("x = 1\n", encoding="utf-8")
    (bdir / "cases_expanded.json").write_text("[]", encoding="utf-8")
    (bdir / "generate_result.json").write_text(
        json.dumps({"status": "generate", "engine_error": ""}), encoding="utf-8")


def _recording_invoke(events):
    def fake_invoke(cmd, cwd=ROOT, log_path=None):
        if "--generate" in cmd:
            bdir = Path(cmd[cmd.index("--output") + 1]).parent
            stale = [name for name in ("cases_expanded.json", "generate_result.json",
                                       "execution_result.json", "generate_ready.json")
                     if (bdir / name).exists()]
            events.append(("generate", bdir.name, stale))
            _fake_generate(bdir)
            return 0, "", ""
        if cmd[1].endswith("validate_artifacts.py"):
            return 0, '{"valid": true}', ""
        out = Path(cmd[cmd.index("--output") + 1])
        events.append(("real", out.parent.name,
                       (out.parent / "execution_result.json").exists(),
                       cmd[cmd.index("--remote-suffix") + 1]))
        count = len(json.loads((out.parent / "cases.json").read_text(encoding="utf-8")))
        out.write_text(json.dumps(_result(record_count=count)), encoding="utf-8")
        return 0, "", ""

    return fake_invoke


def test_plan_records_cases_sha256():
    cases = [{"id": 0, "inputs": []}, {"id": 1, "inputs": []}]
    params = dict(batches.DEFAULT_PARAMS)
    params.update({"max_cases": 1, "smoke_cases": 0, "large_bytes": 0})
    plan = batches.build_plan(cases, class_name="normal", source_name="cases.json", params=params)
    for batch in plan["batches"]:
        subset = [cases[index] for index in batch["case_indexes"]]
        assert batch["cases_sha256"] == batches._cases_sha256(subset)


def test_replan_with_changed_batches_clears_stale_artifacts(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": i, "inputs": []} for i in range(3)]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert _plan_normal(iter_dir, max_cases=1) == 0

    events = []
    monkeypatch.setattr(batches, "_invoke", _recording_invoke(events))
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert [b["status"] for b in json.loads(
        plan_path.read_text(encoding="utf-8"))["batches"]] == ["done", "done", "done"]

    # 重新切批：batch_001 从 1 条变成 2 条，旧产物不能再用
    events.clear()
    assert _plan_normal(iter_dir, max_cases=2) == 0
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    generates = [e for e in events if e[0] == "generate"]
    reals = [e for e in events if e[0] == "real"]
    assert [e[1] for e in generates] == ["batch_001", "batch_002"]
    assert all(e[2] == [] for e in generates), generates
    assert [e[1] for e in reals] == ["batch_001", "batch_002"]
    assert all(e[2] is False for e in reals), reals
    assert [e[3] for e in reals] == ["_normal_b001", "_normal_b002"]
    b1 = plan_path.parent / "batch_001"
    assert [c["id"] for c in json.loads((b1 / "cases.json").read_text(encoding="utf-8"))] == [0, 1]


def test_real_run_without_new_result_is_not_read_as_previous_result(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": i, "inputs": []} for i in range(2)]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert _plan_normal(iter_dir) == 0

    events = []
    monkeypatch.setattr(batches, "_invoke", _recording_invoke(events))
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0

    # 两批都退回 pending；这次 real 退出码 2 且没写结果
    _set_statuses(plan_path, ["pending", "pending"])
    calls = []

    def fake_invoke(cmd, cwd=ROOT, log_path=None):
        if cmd[1].endswith("validate_artifacts.py"):
            return 0, '{"valid": true}', ""
        calls.append("generate" if "--generate" in cmd else "real")
        return 2, "", ""

    monkeypatch.setattr(batches, "_invoke", fake_invoke)
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2
    updated = json.loads(plan_path.read_text(encoding="utf-8"))
    assert [b["status"] for b in updated["batches"]] == ["failed", "pending"]
    assert "退出码 2" in updated["batches"][0]["reason"]
    # 用例没变：generate 产物仍然有效，不重跑 generate
    assert calls == ["real"]


def test_generate_is_reused_only_for_unchanged_cases(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": i, "inputs": []} for i in range(2)]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert _plan_normal(iter_dir) == 0

    events = []
    monkeypatch.setattr(batches, "_invoke", _recording_invoke(events))
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert len([e for e in events if e[0] == "generate"]) == 2

    # 用例没变：generate 产物带同一份指纹，直接复用
    _set_statuses(plan_path, ["pending", "pending"])
    events.clear()
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert [e[0] for e in events] == ["real", "real"]

    # 指纹对不上（产物被换过）：重新 generate
    _set_statuses(plan_path, ["pending", "pending"])
    (plan_path.parent / "batch_001" / "generate_ready.json").write_text(
        json.dumps({"cases_sha256": "0" * 64}), encoding="utf-8")
    events.clear()
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert [e[0] for e in events] == ["generate", "real", "real"]


def test_source_changed_after_plan_stops_run_and_merge(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    cases_path = iter_dir / "cases.json"
    cases_path.write_text(json.dumps([{"id": 0, "inputs": []}]), encoding="utf-8")
    assert _plan_normal(iter_dir) == 0
    cases_path.write_text(json.dumps(
        [{"id": 0, "inputs": []}, {"id": 1, "inputs": []}]), encoding="utf-8")
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2
    assert batches.main(["merge", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2
    assert not (iter_dir / "execution_result.json").exists()


# ── 重新 plan 沿用已完成批次 ────────────────────────────────────────────────


def test_replan_keeps_done_and_skipped_batches_with_same_cases(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": i, "inputs": []} for i in range(3)]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert _plan_normal(iter_dir) == 0

    events = []
    monkeypatch.setattr(batches, "_invoke", _recording_invoke(events))
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert len([e for e in events if e[0] == "real"]) == 3

    # 重新 plan 并屏蔽第三批：前两批沿用 done，不再重跑
    events.clear()
    assert _plan_normal(iter_dir, extra=("--skip-batch", "b003")) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert [b["status"] for b in plan["batches"]] == ["done", "done", "skipped"]
    assert plan["carried_over"] == {"done": 2, "skipped": 0}
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert events == []
    merged, errors = batches.merge_batches(plan, iter_dir=iter_dir, class_name="normal")
    assert errors == []
    assert [b["batch_id"] for b in merged["batches"]] == ["b001", "b002"]

    # 再次 plan 不带屏蔽：第三批沿用上一版的屏蔽
    assert _plan_normal(iter_dir) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert [b["status"] for b in plan["batches"]] == ["done", "done", "skipped"]
    assert plan["carried_over"] == {"done": 2, "skipped": 1}

    # --fresh：全部回到 pending
    assert _plan_normal(iter_dir, extra=("--fresh",)) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert [b["status"] for b in plan["batches"]] == ["pending", "pending", "pending"]
    assert plan["carried_over"] == {"done": 0, "skipped": 0}


def test_replan_does_not_keep_done_without_valid_result(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": i, "inputs": []} for i in range(2)]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert _plan_normal(iter_dir) == 0

    events = []
    monkeypatch.setattr(batches, "_invoke", _recording_invoke(events))
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0

    # 第一批的结果丢了：不再算 done
    (plan_path.parent / "batch_001" / "execution_result.json").unlink()
    assert _plan_normal(iter_dir) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert [b["status"] for b in plan["batches"]] == ["pending", "done"]
    assert plan["carried_over"] == {"done": 1, "skipped": 0}

    # 第一批的用例文件被换过：指纹对不上，不再算 done
    (plan_path.parent / "batch_001" / "cases.json").write_text("[]", encoding="utf-8")
    assert _plan_normal(iter_dir) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert [b["status"] for b in plan["batches"]] == ["pending", "done"]
    assert plan["carried_over"] == {"done": 1, "skipped": 0}


# ── 脱离会话启动 / 状态 / 迭代级锁 ──────────────────────────────────────────


def _status(iter_dir, class_name=None):
    """跑 status（JSON 模式）并返回打印的 JSON。"""
    import contextlib
    import io
    buf = io.StringIO()
    argv = ["status", "--iter-dir", str(iter_dir), "--json"]
    if class_name:
        argv += ["--class", class_name]
    with contextlib.redirect_stdout(buf):
        assert batches.main(argv) == 0
    return json.loads(buf.getvalue())


def _status_text(iter_dir, class_name=None):
    """跑 status（默认文本模式）并返回那一行。"""
    import contextlib
    import io
    buf = io.StringIO()
    argv = ["status", "--iter-dir", str(iter_dir)]
    if class_name:
        argv += ["--class", class_name]
    with contextlib.redirect_stdout(buf):
        assert batches.main(argv) == 0
    return buf.getvalue().strip()


def test_run_records_progress_and_status_reports_finished(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": 0, "inputs": []}, {"id": 1, "inputs": []}]), encoding="utf-8")
    assert _plan_normal(iter_dir) == 0

    before = _status(iter_dir, "normal")
    assert before["classes"][0]["runner"]["state"] == "idle"
    assert before["classes"][0]["unfinished"] == ["b001", "b002"]

    events = []
    monkeypatch.setattr(batches, "_invoke", _recording_invoke(events))
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0

    after = _status(iter_dir, "normal")
    entry = after["classes"][0]
    assert entry["runner"]["state"] == "finished"
    assert entry["runner"]["exit_code"] == 0
    assert entry["all_done"] is True
    assert entry["unfinished"] == []
    assert after["locked"] is False
    # 用例数与批次数两套口径
    assert entry["done_cases"] == 2 and entry["total_cases"] == 2
    assert entry["done_batches"] == 2 and entry["runnable_batches"] == 2
    assert _status_text(iter_dir, "normal").endswith("normal 2/2 (100%) 2/2批 done")


def test_launch_starts_detached_run_and_status_follows_it(tmp_path, monkeypatch):
    import types
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps([{"id": 0, "inputs": []}]), encoding="utf-8")
    assert _plan_normal(iter_dir) == 0

    spawned = []

    def fake_popen(cmd, **kwargs):
        spawned.append((list(cmd), kwargs))
        return types.SimpleNamespace(pid=os.getpid())

    monkeypatch.setattr(batches.subprocess, "Popen", fake_popen)
    assert batches.main(["launch", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert len(spawned) == 1
    cmd, kwargs = spawned[0]
    assert cmd[1].endswith("execute_case_batches.py")
    assert cmd[2:5] == ["run", "--iter-dir", str(iter_dir)]
    assert kwargs["stdin"] is batches.subprocess.DEVNULL
    if sys.platform == "win32":
        assert kwargs["creationflags"] & batches._CREATE_BREAKAWAY_FROM_JOB
        assert kwargs["creationflags"] & batches._CREATE_NEW_PROCESS_GROUP
    else:
        assert kwargs["start_new_session"] is True

    running = _status(iter_dir, "normal")
    assert running["classes"][0]["runner"]["state"] == "running"

    # 另一类已有在跑的批次时拒绝启动
    assert batches.main(["launch", "--iter-dir", str(iter_dir), "--class", "special"]) == 2
    assert len(spawned) == 1

    # 脱离出去的 run 跑完后，status 记 finished
    events = []
    monkeypatch.setattr(batches, "_invoke", _recording_invoke(events))
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    done = _status(iter_dir, "normal")
    assert done["classes"][0]["runner"]["state"] == "finished"
    assert done["classes"][0]["runner"]["exit_code"] == 0


def test_status_reports_ended_when_recorded_process_is_gone(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps([{"id": 0, "inputs": []}]), encoding="utf-8")
    assert _plan_normal(iter_dir) == 0
    progress = _batch_root(iter_dir) / "normal" / "run_progress.json"
    progress.write_text(json.dumps({
        "state": "running", "pid": 0x7FFFFFF0, "exit_code": None,
    }), encoding="utf-8")
    entry = _status(iter_dir, "normal")["classes"][0]
    assert entry["runner"]["state"] == "ended"
    assert entry["runner"]["pid_alive"] is False


def test_lock_blocks_second_plan_run_or_merge_in_same_iter(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps([{"id": 0, "inputs": []}]), encoding="utf-8")
    assert _plan_normal(iter_dir) == 0

    events = []
    monkeypatch.setattr(batches, "_invoke", _recording_invoke(events))
    lock = batches._IterLock(iter_dir, "test")
    lock.acquire()
    try:
        assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2
        assert batches.main(["plan", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2
        assert batches.main(["merge", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2
        assert batches.main(["launch", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2
        assert events == []
        assert _status(iter_dir, "normal")["locked"] is True
    finally:
        lock.release()

    # 锁释放后照常执行
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert [e[0] for e in events].count("real") == 1


def test_plan_reports_runnable_batches(tmp_path, capsys):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": i, "inputs": []} for i in range(3)]), encoding="utf-8")
    assert _plan_normal(iter_dir, extra=("--skip-batch", "b002", "--skip-batch", "b003")) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["runnable_batches"] == 1
    # 全部 skipped 时 launch 拒绝
    assert _plan_normal(
        iter_dir,
        extra=("--skip-batch", "b001", "--skip-batch", "b002", "--skip-batch", "b003"),
    ) == 0
    assert batches.main(["launch", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2


def test_resume_flag_is_removed(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    with pytest.raises(SystemExit) as exc:
        batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal", "--resume"])
    assert exc.value.code == 2


# ── 进度行（用例数为主、批次数为辅）────────────────────────────────────────


def _entry(**overrides):
    entry = {
        "class": "normal", "plan": "batch_plan.json",
        "runnable_batches": 76, "done_batches": 19, "skipped_batches": 0,
        "total_cases": 1000, "done_cases": 247, "unfinished": ["b020"],
        "current": None, "stopped": None, "eta_seconds": None,
        "runner": {"state": "idle"},
    }
    entry.update(overrides)
    return entry


def _line(*entries, elapsed=512.3, locked=False):
    return batches._format_status_line({
        "elapsed_seconds": elapsed, "locked": locked, "classes": list(entries)})


def test_status_line_running_shows_cases_batches_current_and_eta():
    line = _line(_entry(
        runner={"state": "running"},
        current={"batch_id": "b020", "kind": "normal", "cases": 13,
                 "timeout_seconds": 1800, "elapsed_seconds": 95},
        eta_seconds=2520,
    ))
    assert line == ("elapsed=512.3s | normal 247/1000 (25%) 19/76批 "
                   "running b020(13条) 95s/1800s eta≈42m")


def test_status_line_large_batch_shows_kind_and_longer_timeout():
    line = _line(_entry(
        runner={"state": "running"},
        current={"batch_id": "b021", "kind": "large", "cases": 1,
                 "timeout_seconds": 3600, "elapsed_seconds": 95},
    ))
    assert "running b021 large(1条) 95s/3600s" in line
    assert "eta" not in line  # 还没有已完成批次时不估


def test_status_line_pending_done_stopped_ended_and_skipped():
    assert _line(_entry()).endswith("normal 247/1000 (25%) 19/76批 pending")
    assert _line(_entry(unfinished=[])).endswith("normal 247/1000 (25%) 19/76批 done")
    stopped = _line(_entry(
        runner={"state": "finished"},
        stopped={"batch_id": "b020", "status": "incomplete",
                 "reason": "远端执行超时（atk_timeout 内未完成）"},
    ))
    assert stopped.endswith("19/76批 stopped b020 incomplete: 远端执行超时（atk_timeout 内未完成）")
    long_reason = _line(_entry(
        runner={"state": "finished"},
        stopped={"batch_id": "b020", "status": "failed", "reason": "x" * 80},
    ))
    assert long_reason.endswith("x" * 60 + "…")
    ended = _line(_entry(runner={"state": "ended"}))
    assert ended.endswith("19/76批 ended（进程已不在，日志 run_console.log）")
    skipped = _line(_entry(skipped_batches=2, runnable_batches=74))
    assert " 19/74批 (+2 skipped) pending" in skipped
    assert _line(_entry(), locked=True).startswith("elapsed=512.3s locked=true | ")


def test_status_line_skips_classes_without_plan():
    assert _line(_entry(plan=None), _entry()).count("normal") == 1


def test_status_line_crashed_and_all_done_wins_over_dead_runner():
    crashed = _line(_entry(runner={"state": "crashed"}))
    assert crashed.endswith("19/76批 crashed（进程异常退出，日志 run_console.log）")
    # 批次全部完成时，即使运行进程已不在也显示 done
    assert _line(_entry(unfinished=[], runner={"state": "ended"})).endswith("19/76批 done")
    assert _line(_entry(unfinished=[], runner={"state": "crashed"})).endswith("19/76批 done")


def test_status_text_counts_cases_and_marks_running_batch(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": i, "inputs": []} for i in range(4)]), encoding="utf-8")
    assert _plan_normal(iter_dir) == 0
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["batches"][0].update({"status": "done", "duration_seconds": 120.0})
    plan["batches"][1].update({"status": "running", "started_epoch": time.time() - 95})
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    (plan_path.parent / "run_progress.json").write_text(json.dumps({
        "state": "running", "pid": os.getpid(), "started_epoch": time.time() - 500,
    }), encoding="utf-8")

    line = _status_text(iter_dir, "normal")
    assert "normal 1/4 (25%) 1/4批 running b002(1条)" in line
    assert "eta≈" in line
    entry = _status(iter_dir, "normal")["classes"][0]
    assert entry["done_cases"] == 1 and entry["total_cases"] == 4
    assert entry["current"]["batch_id"] == "b002"
    assert entry["current"]["elapsed_seconds"] >= 94


# ── 本地过期产物清理 ────────────────────────────────────────────────────────


def test_rerun_clears_stale_local_execution_logs(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": 0, "inputs": []}]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert _plan_normal(iter_dir) == 0
    batch_dir = plan_path.parent / "batch_001"
    logs_dir = batch_dir / "execution_logs"
    (logs_dir / "plog" / "raw").mkdir(parents=True)
    (logs_dir / "old_report.xlsx").write_text("stale", encoding="utf-8")
    (logs_dir / "plog" / "raw" / "old.log").write_text("stale", encoding="utf-8")
    seen = {}

    def fake_invoke(cmd, cwd=ROOT, log_path=None):
        if "--generate" in cmd:
            _fake_generate(batch_dir)
            return 0, "", ""
        if cmd[1].endswith("validate_artifacts.py"):
            return 0, '{"valid": true}', ""
        seen["stale_exists"] = (
            (logs_dir / "old_report.xlsx").exists()
            or (logs_dir / "plog" / "raw" / "old.log").exists())
        (logs_dir / "plog" / "raw").mkdir(parents=True, exist_ok=True)
        (logs_dir / "plog" / "raw" / "new.log").write_text("new", encoding="utf-8")
        out = Path(cmd[cmd.index("--output") + 1])
        out.write_text(json.dumps(_result(record_count=1)), encoding="utf-8")
        return 0, "", ""

    monkeypatch.setattr(batches, "_invoke", fake_invoke)
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert seen["stale_exists"] is False
    assert (logs_dir / "plog" / "raw" / "new.log").is_file()
    assert not (logs_dir / "old_report.xlsx").exists()


def test_merge_clears_stale_merged_raw(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": 0, "inputs": []}]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert _plan_normal(iter_dir) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    b1 = plan_path.parent / plan["batches"][0]["dir"]
    _write_batch_result(b1, passed=1, failed=0)
    plan["batches"][0]["status"] = "done"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    merged_raw = iter_dir / "execution_logs" / "plog" / "raw" / "batch_001"
    merged_raw.mkdir(parents=True)
    (merged_raw / "stale.log").write_text("old", encoding="utf-8")
    (iter_dir / "execution_logs" / "plog" / "raw" / "batch_999").mkdir()
    (iter_dir / "execution_logs" / "plog" / "raw" / "batch_999" / "x.log").write_text(
        "old", encoding="utf-8")

    assert batches.main(["merge", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert not (merged_raw / "stale.log").exists()
    assert (merged_raw / "device.log").is_file()
    assert not (iter_dir / "execution_logs" / "plog" / "raw" / "batch_999").exists()


# ── 多余产物清理 / 锁记录 / 进程已不在的进度 ────────────────────────────────


def test_done_batch_drops_runner_result_copy(tmp_path, monkeypatch):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": 0, "inputs": []}, {"id": 1, "inputs": []}]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert _plan_normal(iter_dir, max_cases=2) == 0
    batch_dir = plan_path.parent / "batch_001"

    def fake_invoke(cmd, cwd=ROOT, log_path=None):
        if "--generate" in cmd:
            _fake_generate(batch_dir)
            return 0, "", ""
        if cmd[1].endswith("validate_artifacts.py"):
            return 0, '{"valid": true}', ""
        out = Path(cmd[cmd.index("--output") + 1])
        logs = out.parent / "execution_logs"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "result.json").write_text(json.dumps({"status": "success"}), encoding="utf-8")
        (logs / "atk.log").write_text("atk", encoding="utf-8")
        out.write_text(json.dumps(_result(record_count=2)), encoding="utf-8")
        return 0, "", ""

    monkeypatch.setattr(batches, "_invoke", fake_invoke)
    assert batches.main(["run", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert (batch_dir / "execution_result.json").is_file()
    assert not (batch_dir / "execution_logs" / "result.json").exists()
    assert (batch_dir / "execution_logs" / "atk.log").is_file()


def test_merge_removes_result_copies_and_skipped_leftovers(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps(
        [{"id": i, "inputs": []} for i in range(3)]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    assert _plan_normal(iter_dir) == 0
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    b1 = plan_path.parent / "batch_001"
    b2 = plan_path.parent / "batch_002"
    b3 = plan_path.parent / "batch_003"
    _write_batch_result(b1, passed=1, failed=0)
    (b1 / "execution_logs" / "result.json").write_text("{}", encoding="utf-8")
    # b002：被屏蔽，中断的运行里留下了生成产物，没有执行结果
    b2.mkdir()
    _fake_generate(b2)
    (b2 / "cases.json").write_text("[]", encoding="utf-8")
    # b003：被屏蔽，但目录里有执行结果（之前跑过），不删
    _write_batch_result(b3, passed=1, failed=0)
    plan["batches"][0]["status"] = "done"
    plan["batches"][1].update({"status": "skipped", "reason": "大占用"})
    plan["batches"][2].update({"status": "skipped", "reason": "大占用"})
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    assert batches.main(["merge", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
    assert not (b1 / "execution_logs" / "result.json").exists()
    assert (b1 / "execution_logs" / "plog" / "manifest.json").is_file()
    assert not b2.exists()
    assert (b3 / "execution_result.json").is_file()


def test_lock_file_keeps_only_current_holder(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps([{"id": 0, "inputs": []}]), encoding="utf-8")
    lock_path = _batch_root(iter_dir) / ".lock"
    assert _plan_normal(iter_dir) == 0
    assert lock_path.read_text(encoding="utf-8").strip() == ""

    lock = batches._IterLock(iter_dir, "test")
    lock.acquire()
    try:
        # 持锁期间别的句柄读不了被锁的字节，这里用持锁句柄自己读
        lock._fh.seek(0)
        held = lock._fh.read().decode("utf-8")
        assert [json.loads(line)["command"] for line in held.splitlines() if line.strip()] == ["test"]
    finally:
        lock.release()
    assert lock_path.read_text(encoding="utf-8").strip() == ""

    # 再跑一条命令：上一条命令的记录不会留在文件里
    assert _plan_normal(iter_dir) == 0
    assert lock_path.read_text(encoding="utf-8").strip() == ""


def test_stale_runner_is_settled_by_next_command_and_elapsed_is_frozen(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps([{"id": 0, "inputs": []}]), encoding="utf-8")
    assert _plan_normal(iter_dir) == 0
    progress = _batch_root(iter_dir) / "normal" / "run_progress.json"
    plan_path = _batch_root(iter_dir) / "normal" / "batch_plan.json"
    now = time.time()
    progress.write_text(json.dumps({
        "state": "running", "pid": 0x7FFFFFF0, "exit_code": None,
        "started_epoch": now - 5000, "started_at": "2026-01-01T00:00:00Z",
    }), encoding="utf-8")
    for path in (progress, plan_path):
        os.utime(path, (now - 4900, now - 4900))

    entry = _status(iter_dir, "normal")["classes"][0]
    assert entry["runner"]["state"] == "ended"  # status 只读，不改文件
    assert 95 <= entry["elapsed_seconds"] <= 105  # 按最后一次写入时间冻结
    assert json.loads(progress.read_text(encoding="utf-8"))["state"] == "running"

    assert _plan_normal(iter_dir) == 0  # 会改状态的命令补记终态
    settled = json.loads(progress.read_text(encoding="utf-8"))
    assert settled["state"] == "crashed"
    assert abs(settled["finished_epoch"] - (now - 4900)) < 2
    after = _status(iter_dir, "normal")["classes"][0]
    assert after["runner"]["state"] == "crashed"
    assert 95 <= after["elapsed_seconds"] <= 105


# ── 新旧布局 ────────────────────────────────────────────────────────────────


def test_new_layout_special_merge_writes_under_execution(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases_special.json").write_text(
        json.dumps([_special_case(0, 10)]), encoding="utf-8")
    plan_path = _batch_root(iter_dir) / "special" / "batch_plan.json"
    assert batches.main([
        "plan", "--iter-dir", str(iter_dir), "--class", "special",
        "--smoke-cases", "0", "--large-bytes", "0",
    ]) == 0
    assert plan_path.is_file()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    _write_batch_result(plan_path.parent / plan["batches"][0]["dir"], passed=1, failed=0)
    plan["batches"][0]["status"] = "done"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    assert batches.main(["merge", "--iter-dir", str(iter_dir), "--class", "special"]) == 0
    assert (_execution_dir(iter_dir) / "execution_result_special.json").is_file()
    assert (_execution_dir(iter_dir) / "execution_logs_special" / "plog" / "manifest.json").is_file()
    assert not (iter_dir / "execution_result_special.json").exists()


def test_old_layout_plan_keeps_its_own_paths(tmp_path):
    """迁移前建好的计划留在 execution_batches/，status / merge 都跟着它走。"""
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases_special.json").write_text(
        json.dumps([_special_case(0, 10)]), encoding="utf-8")
    assert batches.main([
        "plan", "--iter-dir", str(iter_dir), "--class", "special",
        "--smoke-cases", "0", "--large-bytes", "0",
    ]) == 0
    new_root = _batch_root(iter_dir)
    old_dir = iter_dir / "execution_batches" / "special"
    old_dir.mkdir(parents=True)
    (new_root / "special" / "batch_plan.json").replace(old_dir / "batch_plan.json")
    (new_root / ".lock").unlink()
    for directory in (new_root / "special", new_root, new_root.parent, new_root.parent.parent):
        directory.rmdir()

    assert _status(iter_dir, "special")["classes"][0]["unfinished"] == ["b001"]
    plan = json.loads((old_dir / "batch_plan.json").read_text(encoding="utf-8"))
    _write_batch_result(old_dir / plan["batches"][0]["dir"], passed=1, failed=0)
    plan["batches"][0]["status"] = "done"
    (old_dir / "batch_plan.json").write_text(json.dumps(plan), encoding="utf-8")

    assert batches.main(["merge", "--iter-dir", str(iter_dir), "--class", "special"]) == 0
    assert (iter_dir / "execution_result_special.json").is_file()
    assert (iter_dir / "execution_logs_special" / "plog" / "manifest.json").is_file()
    assert not (_execution_dir(iter_dir) / "execution_result_special.json").exists()


def test_legacy_lock_still_blocks_commands(tmp_path):
    run_dir, iter_dir = _make_iter(tmp_path)
    (iter_dir / "cases.json").write_text(json.dumps([{"id": 0, "inputs": []}]), encoding="utf-8")
    legacy = iter_dir / "execution_batches" / ".lock"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("\n", encoding="utf-8")
    lock = batches._IterLock(iter_dir, "old", path=legacy)
    lock.acquire()
    try:
        assert batches.main(["plan", "--iter-dir", str(iter_dir), "--class", "normal"]) == 2
        assert _status(iter_dir, "normal")["locked"] is True
    finally:
        lock.release()
    assert batches.main(["plan", "--iter-dir", str(iter_dir), "--class", "normal"]) == 0
