# -*- coding: UTF-8 -*-
"""显式用例文件模式（特殊值执行链）单测。

覆盖：
- 远端 cases / executor 文件名后缀与 output_root 覆盖（默认取值逐字不变）；
- 显式模式不重解析平台、**不覆盖写** ``iter_dir/cases.json``；
- 正常链路的 executor glob 不再把 ``cases_special*.py`` 收进来；
- 运行前后输出目录比对（拒绝把上一次运行的报告当成本次结果）；
- 新增字段的校验；
- CLI 侧后缀派生、平台推断排除保留 stem、fingerprint 记录实际用例文件；
- generate 模式端到端（显式 / 默认各一次）。

全部无 SSH：只用 generate 模式与纯函数。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

try:  # runner 的 import 链需要 asyncssh
    import asyncssh  # noqa: F401
except ImportError:  # pragma: no cover - 环境缺依赖时跳过
    runner = None
else:
    from executer import runner

requires_runner = pytest.mark.skipif(
    runner is None, reason="runner import chain requires asyncssh"
)

SIGNATURE = (
    "aclnnStatus aclnnExampleGetWorkspaceSize("
    "const aclTensor *x, aclTensor *out, "
    "uint64_t *workspaceSize, aclOpExecutor **executor)"
)


def _server_info(platforms=("AtlasA2",)):
    return {
        "ip": "127.0.0.1",
        "username": "u",
        "password": "p",
        "platforms": list(platforms),
        "remote_paths": {
            "cases_dir": "/remote/cases",
            "executor_dir": "/remote/executors",
            "output_root": "/remote/out",
        },
    }


def _cases():
    return [{
        "name": "aclnnExample",
        "aclnn_name": "aclnnExample",
        "outputs": "out",
        "api_type": "function",
        "aclnn_api_type": "aclnn_function",
        "inputs": [
            {
                "name": "x", "type": "tensor", "required": True,
                "dtype": "fp32", "shape": [1], "range_values": [0, 1],
            },
        ],
    }]


def _request(tmp_path, *, cases_path, iter_dir, **overrides):
    kwargs = dict(
        cases_path=cases_path,
        server_info=_server_info(),
        operator_name="aclnnExample",
        run_id="unit-test",
        artifact_dir=tmp_path / "artifacts",
        project_root=tmp_path,
        iter_dir=iter_dir,
    )
    kwargs.update(overrides)
    return runner.RunRequest(**kwargs)


# ── RemotePaths ────────────────────────────────────────────────────────────

@requires_runner
def test_remote_paths_default_names_unchanged():
    remote = runner.RemotePaths.from_server_info(_server_info())
    assert remote.suffix == ""
    assert remote.output_root == "/remote/out"
    assert remote.cases_path("aclnnFoo") == "/remote/cases/aclnnFoo_cases_expanded.json"
    assert remote.executor_path("aclnnFoo") == "/remote/executors/aclnnFoo_executor.py"


@requires_runner
def test_remote_paths_suffix_and_output_root_override():
    remote = runner.RemotePaths.from_server_info(
        _server_info(), suffix="_special", output_root="/remote/out_special"
    )
    assert remote.cases_path("aclnnFoo") == (
        "/remote/cases/aclnnFoo_cases_special_expanded.json"
    )
    assert remote.executor_path("aclnnFoo") == (
        "/remote/executors/aclnnFoo_special_executor.py"
    )
    assert remote.output_root == "/remote/out_special"


@requires_runner
def test_remote_paths_missing_output_root_still_fails_closed():
    info = _server_info()
    info["remote_paths"].pop("output_root")
    with pytest.raises(ValueError, match="output_root"):
        runner.RemotePaths.from_server_info(info)
    # 显式覆盖时不再要求 servers.json 里的 output_root
    remote = runner.RemotePaths.from_server_info(info, output_root="/remote/out2")
    assert remote.output_root == "/remote/out2"


# ── 字段校验 ───────────────────────────────────────────────────────────────

@requires_runner
def test_validate_request_scope_accepts_defaults(tmp_path):
    req = _request(tmp_path, cases_path=tmp_path / "cases.json", iter_dir=tmp_path)
    assert runner.validate_request_scope(req) is None


@requires_runner
@pytest.mark.parametrize("overrides, needle", [
    ({"cases_scope": "bogus"}, "cases_scope"),
    ({"remote_suffix": "_special/../x"}, "remote_suffix"),
    ({"remote_suffix": "a b"}, "remote_suffix"),
    ({"output_root_override": "  "}, "output_root_override"),
    ({"output_root_override": "/tmp/a'b"}, "output_root_override"),
    ({"output_root_override": "/tmp/a\nb"}, "output_root_override"),
])
def test_validate_request_scope_rejects_bad_values(tmp_path, overrides, needle):
    req = _request(
        tmp_path, cases_path=tmp_path / "cases.json", iter_dir=tmp_path, **overrides
    )
    error = runner.validate_request_scope(req)
    assert error is not None and needle in error


@requires_runner
def test_run_cases_rejects_invalid_scope(tmp_path):
    req = _request(
        tmp_path,
        cases_path=tmp_path / "cases.json",
        iter_dir=tmp_path,
        cases_scope="bogus",
    )
    payload = runner.run_cases("generate", [], request=req)
    assert payload["status"] == "error"
    assert "cases_scope" in payload["engine_error"]


# ── 输出目录归属 ───────────────────────────────────────────────────────────

@requires_runner
def test_select_fresh_output_dir_passthrough_when_not_explicit():
    assert runner._select_fresh_output_dir("/a", "/a", explicit=False) == ("/a", None)
    assert runner._select_fresh_output_dir(None, None, explicit=False) == (None, None)


@requires_runner
def test_select_fresh_output_dir_rejects_unchanged_dir():
    path, error = runner._select_fresh_output_dir("/a", "/a", explicit=True)
    assert path is None
    assert error is not None and "未产出新的远端输出目录" in error


@requires_runner
def test_select_fresh_output_dir_accepts_new_dir():
    assert runner._select_fresh_output_dir("/a", "/b", explicit=True) == ("/b", None)
    # 运行前没有目录、运行后也没有：不报错（由既有"未找到输出目录"分支处理）
    assert runner._select_fresh_output_dir(None, None, explicit=True) == (None, None)


@requires_runner
def test_count_uploaded_cases(tmp_path):
    assert runner._count_uploaded_cases(tmp_path / "missing.json") is None
    listed = tmp_path / "cases_expanded.json"
    listed.write_text(json.dumps([{"a": 1}, {"a": 2}]), encoding="utf-8")
    assert runner._count_uploaded_cases(listed) == 2
    obj = tmp_path / "obj.json"
    obj.write_text(json.dumps({"a": 1}), encoding="utf-8")
    assert runner._count_uploaded_cases(obj) is None


# ── executor glob ──────────────────────────────────────────────────────────

@requires_runner
def test_resolve_generated_executors_excludes_reserved_stem(tmp_path):
    for name in ("cases_executor.py", "cases_aclnnFoo.py", "cases_special_executor.py"):
        (tmp_path / name).write_text("", encoding="utf-8")

    normal = [p.name for p in runner._resolve_generated_executors(tmp_path, "cases")]
    assert normal == ["cases_aclnnFoo.py", "cases_executor.py"]

    special = [
        p.name for p in runner._resolve_generated_executors(tmp_path, "cases_special")
    ]
    assert special == ["cases_special_executor.py"]


# ── 用例文件解析 ───────────────────────────────────────────────────────────

@requires_runner
def test_explicit_scope_uses_given_file_and_keeps_cases_json(tmp_path):
    iter_dir = tmp_path / "iter_001"
    iter_dir.mkdir()
    (iter_dir / "cases.json").write_text("SENTINEL", encoding="utf-8")
    (iter_dir / "cases_AtlasA2.json").write_text('[{"platform": true}]', encoding="utf-8")
    special = iter_dir / "cases_special.json"
    special.write_text(json.dumps(_cases()), encoding="utf-8")

    req = _request(
        tmp_path,
        cases_path=special,
        iter_dir=iter_dir,
        cases_scope="explicit",
        remote_suffix="_special",
    )
    path, error = asyncio.run(runner._resolve_iter_cases_for_server(req))

    assert error is None
    assert path == special
    # 显式模式既不覆盖写 cases.json，也不碰平台用例文件
    assert (iter_dir / "cases.json").read_text(encoding="utf-8") == "SENTINEL"
    assert (iter_dir / "cases_AtlasA2.json").read_text(encoding="utf-8") == (
        '[{"platform": true}]'
    )


@requires_runner
def test_explicit_scope_missing_file_fails_closed(tmp_path):
    iter_dir = tmp_path / "iter_001"
    iter_dir.mkdir()
    req = _request(
        tmp_path,
        cases_path=iter_dir / "cases_special.json",
        iter_dir=iter_dir,
        cases_scope="explicit",
    )
    path, error = asyncio.run(runner._resolve_iter_cases_for_server(req))
    assert path is None
    assert error is not None and "显式用例文件不存在" in error


@requires_runner
def test_auto_scope_still_copies_platform_file(tmp_path):
    """默认路径行为不变：平台用例文件仍被复制到 iter_dir/cases.json。"""
    iter_dir = tmp_path / "iter_001"
    iter_dir.mkdir()
    (iter_dir / "cases.json").write_text("OLD", encoding="utf-8")
    (iter_dir / "cases_AtlasA2.json").write_text('[{"platform": true}]', encoding="utf-8")

    req = _request(tmp_path, cases_path=iter_dir / "cases.json", iter_dir=iter_dir)
    path, error = asyncio.run(runner._resolve_iter_cases_for_server(req))

    assert error is None
    assert path == iter_dir / "cases.json"
    assert (iter_dir / "cases.json").read_text(encoding="utf-8") == '[{"platform": true}]'


# ── generate 模式端到端 ────────────────────────────────────────────────────

def _prepare_iter(tmp_path, cases_name):
    iter_dir = tmp_path / "iter_001"
    iter_dir.mkdir()
    (iter_dir / "constraints.json").write_text(
        json.dumps({"function_signature": SIGNATURE}), encoding="utf-8"
    )
    (iter_dir / cases_name).write_text(
        json.dumps(_cases(), ensure_ascii=False), encoding="utf-8"
    )
    return iter_dir


@requires_runner
def test_generate_mode_explicit_writes_special_artifacts(tmp_path):
    pytest.importorskip("jinja2")
    iter_dir = _prepare_iter(tmp_path, "cases_special.json")
    (iter_dir / "cases.json").write_text("SENTINEL", encoding="utf-8")

    req = _request(
        tmp_path,
        cases_path=iter_dir / "cases_special.json",
        iter_dir=iter_dir,
        cases_scope="explicit",
        remote_suffix="_special",
    )
    payload = runner.run_cases("generate", _cases(), request=req)

    assert payload["status"] == "generate", payload.get("engine_error")
    assert (iter_dir / "cases_special_expanded.json").is_file()
    assert (iter_dir / "cases_special_executor.py").is_file()
    # 正常用例文件一个字节都没动
    assert (iter_dir / "cases.json").read_text(encoding="utf-8") == "SENTINEL"

    keys = {item["key"] for item in payload["generate_artifacts"]}
    assert keys == {"cases_special_expanded.json", "cases_special_executor.py"}

    remote_paths = payload["generate_remote_paths"]
    assert remote_paths["cases_special_expanded.json"].endswith(
        "aclnnExample_cases_special_expanded.json"
    )
    assert remote_paths["cases_special_executor.py"].endswith(
        "aclnnExample_special_executor.py"
    )
    assert "aclnnExample_cases_special_expanded.json" in payload["generate_atk_command"]
    assert "aclnnExample_special_executor.py" in payload["generate_atk_command"]


@requires_runner
def test_generate_mode_default_labels_unchanged(tmp_path):
    pytest.importorskip("jinja2")
    iter_dir = _prepare_iter(tmp_path, "cases.json")

    req = _request(tmp_path, cases_path=iter_dir / "cases.json", iter_dir=iter_dir)
    payload = runner.run_cases("generate", _cases(), request=req)

    assert payload["status"] == "generate", payload.get("engine_error")
    keys = {item["key"] for item in payload["generate_artifacts"]}
    assert keys == {"cases_expanded.json", "cases_executor.py"}
    remote_paths = payload["generate_remote_paths"]
    assert remote_paths["cases_expanded.json"].endswith(
        "aclnnExample_cases_expanded.json"
    )
    assert remote_paths["cases_executor.py"].endswith("aclnnExample_executor.py")


# ── CLI 侧辅助函数 ─────────────────────────────────────────────────────────

def test_derive_remote_suffix():
    from scripts.execute_cases import _derive_remote_suffix

    assert _derive_remote_suffix(Path("cases_special.json"), None) == "_special"
    assert _derive_remote_suffix(Path("cases.json"), None) == ""
    assert _derive_remote_suffix(Path("my_cases.json"), None) == "_my_cases"
    assert _derive_remote_suffix(Path("cases_special.json"), "_x") == "_x"


def test_platform_inference_skips_reserved_stems(tmp_path):
    from scripts.execute_cases import _load_operator_supported_platforms

    (tmp_path / "cases_AtlasA2.json").write_text("[]", encoding="utf-8")
    (tmp_path / "cases_special.json").write_text("[]", encoding="utf-8")
    (tmp_path / "cases_special_expanded.json").write_text("[]", encoding="utf-8")

    assert _load_operator_supported_platforms(tmp_path) == ["AtlasA2"]


def test_apply_remote_dir_overrides():
    from scripts.execute_cases import _apply_remote_dir_overrides

    server = {
        "ip": "127.0.0.1",
        "remote_paths": {
            "cases_dir": "/data/cases",
            "executor_dir": "/data/executors",
            "output_root": "/data/out",
        },
    }
    original = dict(server["remote_paths"])

    # 不传覆盖时原样返回
    same = _apply_remote_dir_overrides(
        dict(server), cases_dir=None, executor_dir=None
    )
    assert same["remote_paths"] == original

    overridden = _apply_remote_dir_overrides(
        dict(server), cases_dir="/tmp/probe/cases", executor_dir=None
    )
    assert overridden["remote_paths"] == {
        "cases_dir": "/tmp/probe/cases",
        "executor_dir": "/data/executors",
        "output_root": "/data/out",
    }
    # 原 dict 不被改写（调用方传的是副本）
    assert server["remote_paths"] == original


def test_artifact_fingerprints_records_actual_cases_file(tmp_path):
    from scripts.execute_cases import _artifact_fingerprints

    (tmp_path / "cases.json").write_text("[]", encoding="utf-8")
    special = tmp_path / "cases_special.json"
    special.write_text("[]", encoding="utf-8")

    default = _artifact_fingerprints(tmp_path, special)
    assert default["cases_json"]["path"] == str((tmp_path / "cases.json").resolve())

    explicit = _artifact_fingerprints(tmp_path, special, cases_json_path=special)
    assert explicit["cases_json"]["path"] == str(special.resolve())


# ── METADATA_ONLY 执行开关 ─────────────────────────────────────────────────

def _cases_with_metadata_only():
    normal = _cases()[0]
    normal["id"] = 0
    normal["special_value"] = {"target_id": "bottom", "metadata_only": False}
    heavy = json.loads(json.dumps(normal))
    heavy["id"] = 1
    heavy["special_value"] = {"target_id": "top", "metadata_only": True}
    return [normal, heavy]


def _prepare_metadata_iter(tmp_path, cases):
    iter_dir = tmp_path / "iter_001"
    iter_dir.mkdir()
    (iter_dir / "constraints.json").write_text(
        json.dumps({"function_signature": SIGNATURE}), encoding="utf-8"
    )
    (iter_dir / "cases_special.json").write_text(
        json.dumps(cases, ensure_ascii=False), encoding="utf-8"
    )
    return iter_dir


@requires_runner
def test_metadata_only_cases_are_excluded_by_default(tmp_path):
    pytest.importorskip("jinja2")
    cases = _cases_with_metadata_only()
    iter_dir = _prepare_metadata_iter(tmp_path, cases)
    req = _request(
        tmp_path,
        cases_path=iter_dir / "cases_special.json",
        iter_dir=iter_dir,
        cases_scope="explicit",
        remote_suffix="_special",
    )
    payload = runner.run_cases("generate", cases, request=req)

    assert payload["status"] == "generate", payload.get("engine_error")
    expanded = json.loads(
        (iter_dir / "cases_special_expanded.json").read_text(encoding="utf-8")
    )
    assert [case["id"] for case in expanded] == [0]
    assert payload["metadata_only_filter"]["excluded"] == 1
    assert payload["metadata_only_filter"]["excluded_ids"] == [1]
    # 源用例文件不动
    source = json.loads((iter_dir / "cases_special.json").read_text(encoding="utf-8"))
    assert len(source) == 2


@requires_runner
def test_metadata_only_cases_included_with_flag(tmp_path):
    pytest.importorskip("jinja2")
    cases = _cases_with_metadata_only()
    iter_dir = _prepare_metadata_iter(tmp_path, cases)
    req = _request(
        tmp_path,
        cases_path=iter_dir / "cases_special.json",
        iter_dir=iter_dir,
        cases_scope="explicit",
        remote_suffix="_special",
        include_metadata_only=True,
    )
    payload = runner.run_cases("generate", cases, request=req)

    assert payload["status"] == "generate", payload.get("engine_error")
    expanded = json.loads(
        (iter_dir / "cases_special_expanded.json").read_text(encoding="utf-8")
    )
    assert [case["id"] for case in expanded] == [0, 1]
    assert "metadata_only_filter" not in payload


@requires_runner
def test_all_metadata_only_fails_closed(tmp_path):
    pytest.importorskip("jinja2")
    cases = _cases_with_metadata_only()[1:]
    iter_dir = _prepare_metadata_iter(tmp_path, cases)
    req = _request(
        tmp_path,
        cases_path=iter_dir / "cases_special.json",
        iter_dir=iter_dir,
        cases_scope="explicit",
        remote_suffix="_special",
    )
    payload = runner.run_cases("generate", cases, request=req)

    assert payload["status"] == "error"
    assert "--include-metadata-only" in payload["engine_error"]


@requires_runner
def test_normal_cases_are_not_touched_by_the_filter(tmp_path):
    listed = tmp_path / "cases_expanded.json"
    listed.write_text(json.dumps([{"id": 0}, {"id": 1}]), encoding="utf-8")
    before = listed.read_text(encoding="utf-8")

    stats = runner._drop_metadata_only_cases(listed)

    assert stats == {"total": 2, "kept": 2, "excluded": 0, "excluded_ids": []}
    assert listed.read_text(encoding="utf-8") == before


def _cases_with_rules():
    bottom = _cases()[0]
    bottom["id"] = 0
    bottom["special_value"] = {
        "target_id": "bottom", "rule_id": "boundary_bottom.v2", "metadata_only": False}
    top = json.loads(json.dumps(bottom))
    top["id"] = 1
    top["special_value"] = {
        "target_id": "top", "rule_id": "boundary_top.v2", "metadata_only": False}
    return [bottom, top]


@requires_runner
def test_excluded_special_rules_drop_matching_cases(tmp_path):
    pytest.importorskip("jinja2")
    cases = _cases_with_rules()
    iter_dir = _prepare_metadata_iter(tmp_path, cases)
    req = _request(
        tmp_path,
        cases_path=iter_dir / "cases_special.json",
        iter_dir=iter_dir,
        cases_scope="explicit",
        remote_suffix="_special",
        exclude_special_rules=("boundary_top.v2",),
    )
    payload = runner.run_cases("generate", cases, request=req)

    assert payload["status"] == "generate", payload.get("engine_error")
    expanded = json.loads(
        (iter_dir / "cases_special_expanded.json").read_text(encoding="utf-8")
    )
    assert [case["id"] for case in expanded] == [0]
    stats = payload["special_rule_filter"]
    assert stats["excluded"] == 1 and stats["excluded_ids"] == [1]
    assert stats["excluded_by_rule"] == {"boundary_top.v2": 1}
    # 源用例文件不动
    source = json.loads((iter_dir / "cases_special.json").read_text(encoding="utf-8"))
    assert len(source) == 2


@requires_runner
def test_excluded_special_rules_all_dropped_fails_closed(tmp_path):
    pytest.importorskip("jinja2")
    cases = _cases_with_rules()
    iter_dir = _prepare_metadata_iter(tmp_path, cases)
    req = _request(
        tmp_path,
        cases_path=iter_dir / "cases_special.json",
        iter_dir=iter_dir,
        cases_scope="explicit",
        remote_suffix="_special",
        exclude_special_rules=("boundary_top.v2", "boundary_bottom.v2"),
    )
    payload = runner.run_cases("generate", cases, request=req)

    assert payload["status"] == "error"
    assert "--exclude-special-rules" in payload["engine_error"]


@requires_runner
def test_excluded_special_rules_leave_normal_cases_untouched(tmp_path):
    listed = tmp_path / "cases_expanded.json"
    listed.write_text(json.dumps([{"id": 0}, {"id": 1}]), encoding="utf-8")
    before = listed.read_text(encoding="utf-8")

    assert runner._drop_excluded_special_rules(listed, ("boundary_top.v2",)) is None
    assert listed.read_text(encoding="utf-8") == before


def _cases_with_invalid_rules():
    first = json.loads(json.dumps(_cases()[0]))
    first["id"] = 0
    first["invalid"] = {
        "target_id": "E0b:x", "rule_id": "required_absence", "metadata_only": False}
    second = json.loads(json.dumps(first))
    second["id"] = 1
    second["invalid"] = {
        "target_id": "E1:x", "rule_id": "unsupported_dtype", "metadata_only": False}
    return [first, second]


@requires_runner
def test_excluded_invalid_rules_drop_matching_cases_in_generate(tmp_path):
    pytest.importorskip("jinja2")
    cases = _cases_with_invalid_rules()
    iter_dir = _prepare_metadata_iter(tmp_path, cases)
    (iter_dir / "cases_invalid.json").write_text(
        json.dumps(cases, ensure_ascii=False), encoding="utf-8"
    )
    req = _request(
        tmp_path,
        cases_path=iter_dir / "cases_invalid.json",
        iter_dir=iter_dir,
        cases_scope="explicit",
        remote_suffix="_invalid",
        exclude_invalid_rules=("unsupported_dtype",),
    )
    payload = runner.run_cases("generate", cases, request=req)

    assert payload["status"] == "generate", payload.get("engine_error")
    expanded = json.loads(
        (iter_dir / "cases_invalid_expanded.json").read_text(encoding="utf-8")
    )
    assert [case["id"] for case in expanded] == [0]
    stats = payload["invalid_rule_filter"]
    assert stats["excluded"] == 1 and stats["excluded_ids"] == [1]
    assert stats["excluded_by_rule"] == {"unsupported_dtype": 1}
    # 源用例文件不动
    source = json.loads(
        (iter_dir / "cases_invalid.json").read_text(encoding="utf-8"))
    assert len(source) == 2
