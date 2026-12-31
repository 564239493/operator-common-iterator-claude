# -*- coding: UTF-8 -*-
"""generation_progress.py 的文本显示与覆盖计数单测。"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import generation_progress as gp  # noqa: E402


def _summary(*, coverage=True, special=None, invalid=None, total=1000, case_types=None):
    summary = {"total": total, "platforms": {"Atlas A2系列产品": 1000},
               "selected_platform": "Atlas A2系列产品"}
    if coverage:
        summary["atk_coverage"] = {}
        summary["atk_case_types"] = list(case_types or ("normal", "special", "invalid"))
        summary["special_value"] = special if special is not None else {"status": "ok", "cases": 12}
        summary["invalid"] = invalid if invalid is not None else {"status": "ok", "cases": 9}
    return summary


def test_running_line():
    payload = {
        "elapsed_seconds": 139.4,
        "state": "running",
        "pid": 8288,
        "pid_alive": True,
        "per_platform": {
            "Atlas A2系列产品": {"done": 0, "requested": 1000, "status": "running"},
        },
    }
    assert gp._format_line(payload) == (
        "elapsed=139.4s state=running pid=8288 pid_alive=true | "
        "Atlas A2系列产品 done=0/1000"
    )


def test_running_line_without_platforms():
    payload = {"elapsed_seconds": 1, "state": "running", "pid": 1,
               "pid_alive": True, "per_platform": {}}
    assert gp._format_line(payload).endswith("| (暂无平台进度)")


def test_complete_coverage_line_has_three_counts():
    counts = gp._case_counts(_summary())
    assert counts == {
        "normal": 1000,
        "special_value": {"status": "ok", "cases": 12},
        "invalid": {"status": "ok", "cases": 9},
    }
    payload = {"elapsed_seconds": 10, "state": "complete", "pid": 1,
               "pid_alive": False, "case_counts": counts}
    assert gp._format_line(payload) == (
        "elapsed=10.0s state=complete pid=1 pid_alive=false | "
        "正常值 1000 条 特殊值 12 条 异常值 9 条"
    )


def test_complete_coverage_line_omits_types_not_involved():
    summary = _summary(case_types=("normal", "special"))
    counts = gp._case_counts(summary)
    payload = {"elapsed_seconds": 10, "state": "complete", "pid": 1,
               "pid_alive": False, "case_counts": counts,
               "case_types": gp._involved_types(summary)}
    assert gp._format_line(payload).endswith("| 正常值 1000 条 特殊值 12 条")
    assert gp._involved_types(_summary(coverage=False)) is None


def test_complete_coverage_disabled_error_and_missing_counts():
    counts = gp._case_counts(_summary(
        special={"status": "disabled"},
        invalid={"status": "error"},
    ))
    text = gp._format_case_counts(counts)
    assert text == "正常值 1000 条 特殊值 未启用 异常值 生成失败"
    missing = gp._format_case_counts({"normal": None, "special_value": {}, "invalid": {}})
    assert missing == "正常值 无 特殊值 无 异常值 无"


def test_complete_non_coverage_line_uses_total():
    summary = _summary(coverage=False, total=2000)
    counts = gp._case_counts(summary)
    assert counts == {"normal": 2000}
    payload = {"elapsed_seconds": 10, "state": "complete", "pid": 1,
               "pid_alive": False, "total": 2000, "case_counts": counts}
    assert gp._format_line(payload).endswith("| total=2000")


def test_failed_line_uses_first_nonempty_line_and_truncates():
    payload = {"elapsed_seconds": 1, "state": "failed", "pid": 1,
               "pid_alive": False,
               "error": "\n\nRuntimeError: boom\nsecond line\n" + "x" * 300}
    line = gp._format_line(payload)
    assert line == "elapsed=1.0s state=failed pid=1 pid_alive=false | RuntimeError: boom"
    long_line = gp._format_line({
        "elapsed_seconds": 1, "state": "failed", "pid": 1,
        "pid_alive": False, "error": "z" * 300,
    })
    assert long_line.endswith("| " + "z" * 200)


def test_case_counts_prefers_selected_platform_over_total():
    summary = _summary(total=2000)
    summary["platforms"] = {"Atlas A2系列产品": 1000, "Atlas A3系列产品": 1000}
    summary["selected_platform"] = "Atlas A3系列产品"
    assert gp._case_counts(summary)["normal"] == 1000


def test_status_watch_default_text_and_json_flag():
    _, fmt = gp._parse_status(["--output-dir", str(ROOT)])
    assert fmt == "compact"
    _, fmt = gp._parse_status(["--output-dir", str(ROOT), "--json"])
    assert fmt == "json"
    _, _, fmt = gp._parse_watch(["--output-dir", str(ROOT)])
    assert fmt == "compact"
    _, _, fmt = gp._parse_watch(["--output-dir", str(ROOT), "--json"])
    assert fmt == "json"


def test_launch_parser_stays_json_only():
    output_dir, console_log, passthrough = gp._parse_launch(
        ["--output-dir", str(ROOT), "--", "--count", "1"]
    )
    assert output_dir == ROOT.resolve()
    assert console_log == (ROOT / "generation_console.log").resolve()
    assert passthrough == ["--count", "1"]


def _write_marker(tmp_path, started):
    (tmp_path / "generation_progress.json").write_text(json.dumps({
        "state": "running", "pid": 0x7FFFFFF0, "started_epoch": started,
        "requested": 10,
        "console_log": str(tmp_path / "generation_console.log"),
    }), encoding="utf-8")


def test_complete_elapsed_is_frozen_at_summary_time(tmp_path):
    now = time.time()
    _write_marker(tmp_path, now - 1000)
    summary = tmp_path / "generation_summary.json"
    summary.write_text(json.dumps({"total": 10, "platforms": {"P": 10}}), encoding="utf-8")
    os.utime(summary, (now - 100, now - 100))

    first = gp._status_payload(tmp_path)
    assert first["state"] == "complete"
    assert 899 <= first["elapsed_seconds"] <= 901
    # 再采一次不随时间增长
    second = gp._status_payload(tmp_path)
    assert second["elapsed_seconds"] == first["elapsed_seconds"]


def test_failed_elapsed_is_frozen_at_last_console_write(tmp_path):
    now = time.time()
    _write_marker(tmp_path, now - 1000)
    console = tmp_path / "generation_console.log"
    console.write_text("boom\n", encoding="utf-8")
    os.utime(console, (now - 100, now - 100))

    payload = gp._status_payload(tmp_path)
    assert payload["state"] == "failed"
    assert 899 <= payload["elapsed_seconds"] <= 901


def _running_payload(**extra):
    payload = {
        "elapsed_seconds": 253.0, "state": "running", "pid": 13968, "pid_alive": True,
        "requested": 100,
        "per_platform": {
            "Atlas A2系列产品": {"done": 100, "requested": 100, "status": "complete"},
        },
    }
    payload.update(extra)
    return payload


def _phases(case_types, **states):
    return {"case_types": list(case_types), "phases": dict(states)}


def test_running_coverage_line_lists_each_class_and_eta():
    payload = _running_payload(
        phases=_phases(
            ("normal", "special", "invalid"),
            normal={"state": "done", "cases": 100},
            special={"state": "running", "done": 37, "total": 270},
            invalid={"state": "pending"},
        ),
        eta_seconds=80.0, eta_lower_bound=True,
    )
    assert gp._format_line(payload) == (
        "elapsed=253.0s state=running pid=13968 pid_alive=true | "
        "正常值 100/100 | 特殊值 目标 37/270 | 异常值 未开始 | 预计剩余 ≥1m20s"
    )


def test_running_coverage_line_omits_types_not_involved():
    payload = _running_payload(
        requested=1000,
        per_platform={"Atlas A2系列产品": {"done": 67, "requested": 1000, "status": "running"}},
        phases=_phases(("normal",), normal={"state": "running"}),
    )
    assert gp._format_line(payload).endswith("| 正常值 67/1000")


def test_running_coverage_phase_states():
    def _line(**states):
        return gp._format_line(_running_payload(
            phases=_phases(("normal", "special", "invalid"), **states)))

    assert _line(
        normal={"state": "done", "cases": 100},
        special={"state": "running"},
        invalid={"state": "pending"},
    ).endswith("| 正常值 100/100 | 特殊值 生成中 | 异常值 未开始")
    assert _line(
        normal={"state": "done", "cases": 100},
        special={"state": "error"},
        invalid={"state": "done", "cases": 71},
    ).endswith("| 正常值 100/100 | 特殊值 失败 | 异常值 71 条")


def test_eta_is_plain_when_no_later_phase_is_pending():
    payload = _running_payload(
        phases=_phases(
            ("normal", "invalid"),
            normal={"state": "done", "cases": 100},
            invalid={"state": "running", "done": 5, "total": 18},
        ),
        eta_seconds=45.0, eta_lower_bound=False,
    )
    assert gp._format_line(payload).endswith("| 预计剩余 45s")


def test_duration_formatting():
    assert gp._format_duration(45) == "45s"
    assert gp._format_duration(80) == "1m20s"
    assert gp._format_duration(3725) == "1h02m"


def test_estimate_remaining_uses_running_phase_rate():
    now = 1100.0
    normal = _phases(
        ("normal", "special"),
        normal={"state": "running", "started_epoch": 1000.0},
        special={"state": "pending"},
    )
    per_platform = {"P": {"done": 50, "requested": 100, "status": "running"}}
    # 100 秒出 50 条 → 剩 50 条还要 100 秒；特殊值还没开始，所以是下限
    assert gp._estimate_remaining(normal, per_platform, 100, now) == (100.0, True)
    # 还没有可测进度
    assert gp._estimate_remaining(
        normal, {"P": {"done": 0, "requested": 100}}, 100, now) is None

    special = _phases(
        ("normal", "special", "invalid"),
        normal={"state": "done", "cases": 100},
        special={"state": "running", "started_epoch": 1000.0, "done": 90, "total": 270},
        invalid={"state": "done", "cases": 71},
    )
    # 200 秒出 90 个目标 → 剩 180 个还要 400 秒；后面没有未开始的阶段
    assert gp._estimate_remaining(special, per_platform, 100, 1200.0) == (400.0, False)
    # 没有阶段在运行（两次采样之间）
    idle = _phases(("normal",), normal={"state": "done", "cases": 100})
    assert gp._estimate_remaining(idle, per_platform, 100, now) is None


def _write_running_iter(tmp_path, *, coverage):
    now = time.time()
    _write_marker(tmp_path, now - 100)
    (tmp_path / "generation_console.log").write_text("working\n", encoding="utf-8")
    checkpoint = tmp_path / "jsonl_checkpoints" / "P"
    checkpoint.mkdir(parents=True)
    (checkpoint / "op.jsonl").write_text("{}\n{}\n{}\n{}\n", encoding="utf-8")
    if coverage:
        phases_path = tmp_path / "atk_coverage" / "generation" / "generation_phases.json"
        phases_path.parent.mkdir(parents=True)
        phases_path.write_text(json.dumps({
            "case_types": ["normal", "special"],
            "phases": {
                "normal": {"state": "running", "started_epoch": now - 100},
                "special": {"state": "pending"},
            },
        }), encoding="utf-8")


def test_status_payload_reads_phases_file(tmp_path):
    _write_running_iter(tmp_path, coverage=True)
    payload = gp._status_payload(tmp_path)
    assert payload["state"] == "running"
    assert payload["phases"]["case_types"] == ["normal", "special"]
    assert payload["eta_lower_bound"] is True
    assert gp._format_line(payload).endswith(
        "| 正常值 4/10 | 特殊值 未开始 | 预计剩余 ≥2m30s")


def test_status_payload_without_phases_file_keeps_original_line(tmp_path):
    _write_running_iter(tmp_path, coverage=False)
    payload = gp._status_payload(tmp_path)
    assert payload["state"] == "running"
    assert "phases" not in payload
    assert gp._format_line(payload).endswith("| P done=4/10")


def test_status_payload_ignores_phases_file_from_earlier_run(tmp_path):
    _write_running_iter(tmp_path, coverage=True)
    phases_path = tmp_path / "atk_coverage" / "generation" / "generation_phases.json"
    stale = json.loads(phases_path.read_text(encoding="utf-8"))
    stale["phases"] = {
        "normal": {"state": "done", "started_epoch": time.time() - 500, "cases": 5},
        "special": {"state": "done", "started_epoch": time.time() - 400, "cases": 290},
    }
    phases_path.write_text(json.dumps(stale), encoding="utf-8")

    payload = gp._status_payload(tmp_path)
    assert payload["state"] == "running"
    assert "phases" not in payload
    assert gp._format_line(payload).endswith("| P done=4/10")
