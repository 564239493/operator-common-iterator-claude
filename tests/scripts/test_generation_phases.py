# -*- coding: UTF-8 -*-
"""覆盖模式三类用例阶段进度（generate_cases._PhaseProgress）单测。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import generate_cases  # noqa: E402


def _read(tmp_path):
    path = tmp_path / "atk_coverage" / "generation" / "generation_phases.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_only_involved_types_are_registered(tmp_path):
    generate_cases._PhaseProgress(tmp_path, ("normal", "special"))
    data = _read(tmp_path)
    assert data["case_types"] == ["normal", "special"]
    assert data["phases"] == {
        "normal": {"state": "pending"},
        "special": {"state": "pending"},
    }


def test_phase_lifecycle(tmp_path):
    phases = generate_cases._PhaseProgress(tmp_path, ("normal", "special", "invalid"))
    phases.start("normal")
    assert _read(tmp_path)["phases"]["normal"]["state"] == "running"
    phases.finish("normal", cases=100)

    phases.start("special")
    report = phases.callback("special")
    report(0, 270)
    assert _read(tmp_path)["phases"]["special"]["done"] == 0
    report(37, 270)
    phases.finish("special", cases=267)

    phases.start("invalid")
    phases.finish("invalid", state="error")

    data = _read(tmp_path)["phases"]
    assert data["normal"]["state"] == "done"
    assert data["normal"]["cases"] == 100
    assert data["special"]["state"] == "done"
    assert data["special"]["done"] == 37
    assert data["special"]["total"] == 270
    assert data["special"]["cases"] == 267
    assert data["invalid"]["state"] == "error"
    assert "cases" not in data["invalid"]

    # 阶段结束后回调不再改写
    report(1, 2)
    assert _read(tmp_path)["phases"]["special"]["done"] == 37


def test_uninvolved_type_is_ignored(tmp_path):
    phases = generate_cases._PhaseProgress(tmp_path, ("normal",))
    phases.start("special")
    phases.callback("special")(1, 2)
    phases.finish("special", cases=9)
    assert _read(tmp_path)["phases"] == {"normal": {"state": "pending"}}


def test_write_failure_does_not_break_generation(tmp_path, monkeypatch):
    def _boom(path, payload):
        raise OSError("disk full")

    monkeypatch.setattr(generate_cases, "_atomic_write_json", _boom)
    phases = generate_cases._PhaseProgress(tmp_path, ("normal", "special"))
    phases.start("normal")
    phases.callback("normal")(1, 2)
    phases.finish("normal", cases=2)
