# -*- coding: UTF-8 -*-
"""覆盖生成逐条写 JSONL 断点（以及异常清理）单测。"""
from __future__ import annotations

import json
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.atk_coverage import generate  # noqa: E402


@contextmanager
def _workdir():
    path = Path(mkdtemp(prefix=".tmp_jsonl_"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class _FakeCase:
    def __init__(self, case_id: int):
        self.id = case_id

    def model_dump_json(self, **kwargs):
        assert kwargs.get("serialize_as_any") is True
        return json.dumps({"id": self.id})


def test_direct_generation_writes_each_case_as_jsonl(monkeypatch):
    def fake_impl(*args, **kwargs):
        on_case = kwargs["on_case"]
        cases = [_FakeCase(0), _FakeCase(1)]
        for case in cases:
            on_case(case)
        return cases, [], [], 2, []

    monkeypatch.setattr(generate, "_generate_direct_cases_impl", fake_impl)
    with _workdir() as workdir:
        cases, errors, *_ = generate._generate_direct_cases(
            None, None, None, None, None, None, "op", 2,
            jsonl_save_path=workdir, json_file_name="op")

        assert len(cases) == 2 and errors == []
        lines = (Path(workdir) / "op.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line) for line in lines] == [{"id": 0}, {"id": 1}]


def test_direct_generation_uses_operator_name_when_filename_missing(monkeypatch):
    def fake_impl(*args, **kwargs):
        kwargs["on_case"](_FakeCase(7))
        return [_FakeCase(7)], [], [], 1, []

    monkeypatch.setattr(generate, "_generate_direct_cases_impl", fake_impl)
    with _workdir() as workdir:
        generate._generate_direct_cases(
            None, None, None, None, None, None, "my_op", 1,
            jsonl_save_path=workdir, json_file_name=None)
        assert (Path(workdir) / "my_op.jsonl").is_file()


def test_direct_generation_removes_partial_jsonl_on_exception(monkeypatch):
    def failing_impl(*args, **kwargs):
        kwargs["on_case"](_FakeCase(0))
        raise RuntimeError("generation aborted")

    monkeypatch.setattr(generate, "_generate_direct_cases_impl", failing_impl)
    with _workdir() as workdir:
        target = Path(workdir) / "op.jsonl"
        try:
            generate._generate_direct_cases(
                None, None, None, None, None, None, "op", 2,
                jsonl_save_path=workdir, json_file_name="op")
        except RuntimeError:
            pass
        else:  # pragma: no cover - 上面必须抛出
            raise AssertionError("exception was swallowed")
        assert not target.exists()
