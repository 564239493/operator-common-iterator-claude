# -*- coding: UTF-8 -*-
"""用例级规则索引（atk_coverage_case_rules.json）单测。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.atk_coverage.plan import SlotPlan  # noqa: E402
from agent.generators.atk_coverage.postcheck import _write_case_rule_index  # noqa: E402


def test_note_slot_rule_ignores_bad_slots_and_dedups():
    plan = SlotPlan.__new__(SlotPlan)
    plan.slot_rules = [set(), set()]
    plan.note_slot_rule("tensor_dtype.v1", [0, 1, 0, 5, -1, "x"])
    plan.note_slot_rule("tensor_dtype.v1", [1])
    plan.note_slot_rule(None, [0])
    assert plan.slot_rules == [{"tensor_dtype.v1"}, {"tensor_dtype.v1"}]


def test_write_case_rule_index(tmp_path):
    plan = SimpleNamespace(
        slot_rules=[{"tensor_dtype.v1", "optional_presence.v4"}, {"tensor_dtype.v1"}, set()],
        case_row=lambda case_id: {0: 0, 1: 1, 2: 2}.get(case_id),
    )
    cases = [SimpleNamespace(id=0), SimpleNamespace(id=1), SimpleNamespace(id=2)]
    _write_case_rule_index(tmp_path, plan, cases)
    payload = json.loads((tmp_path / "atk_coverage_case_rules.json").read_text(encoding="utf-8"))
    assert payload["n_cases"] == 3
    assert payload["cases"]["0"] == ["optional_presence.v4", "tensor_dtype.v1"]
    assert payload["cases"]["1"] == ["tensor_dtype.v1"]
    assert payload["cases"]["2"] == []
    assert payload["rules"]["tensor_dtype.v1"] == [0, 1]
    assert payload["rules"]["optional_presence.v4"] == [0]
    # 口径说明：只登记按槽位分配取值的规则，其余规则以校验报告为准
    assert "判定以规则校验报告为准" in payload["scope"]
    assert "atk_coverage_gate_report.json" in payload["scope"]


def test_write_case_rule_index_skips_without_plan(tmp_path):
    _write_case_rule_index(tmp_path, None, [SimpleNamespace(id=0)])
    assert not (tmp_path / "atk_coverage_case_rules.json").exists()
