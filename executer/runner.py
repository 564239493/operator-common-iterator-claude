"""Top-level entry point for the project-local executer.

Mirrors the responsibilities of the reference ``executer.run_atk`` node —
SSH connect → SFTP upload cases + executor → run ``atk node --backend cpu
task`` → discover & download report → parse xlsx → return a flat
``execution_result.json``-shaped dict.

Differences from the reference:

* The LLM ``exec_generate_atk`` step that *produced* the ATK executor
  file is replaced by the deterministic ``executer/resources/generator.py``.
  Both the operator signature
  constraints.json function_signature and the code-generation script
  (``generator.py``) live next to the executer.
* The LLM ``exec_cpu_derivation`` step is dropped from Python entirely.
  The CPU golden derivation prompt from the reference has been promoted
  to a skill at ``.opencode/skills/atc-cpu-golden-derivation/SKILL.md``;
  Python only does deterministic actions (per ``AGENTS.md``).
* With the LLM step gone, the ``ChatOpenAI`` /
  ``Settings(active_api_key=...)`` import chain is gone too — no more
  ``ZAI_API_KEY`` placeholder blocking the EXECUTE stage.
* Uses :mod:`executer.ssh` and :mod:`executer.report_parser` exclusively
  — never reaches into ``operator-agent`` or ``operator-common-iterator``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import ComparisonResult, ExecutionResult, FusionPhase
from .plog import DEFAULT_PLOG_DIR, collect_plog_snapshot
from .report_parser import parse_fusion_comparison, parse_xlsx_report
from .ssh import (
    CommandResult,
    SSHEngineError,
    ServerEndpoint,
    check_remote_dir_has_files,
    connect,
    download_file,
    find_latest_output_dir,
    list_dir,
    move_remote,
    run,
    upload_file,
)

logger = logging.getLogger(__name__)

_DEFAULT_ENV_INIT = "cd /home/operator_atk && source /home/marine/miniconda3/etc/profile.d/conda.sh && conda activate atk_env"
_DEFAULT_ATK_TIMEOUT = 1800.0

# Valid transfer-mode values for servers.json → ``transfer_mode`` field.
_VALID_TRANSFER_MODES = {"auto", "scp", "sftp"}

# ── 显式用例文件模式（特殊值等"非平台"用例文件）─────────────────────────────
# ``cases_scope="explicit"`` 时 runner 直接使用 ``RunRequest.cases_path``，
# 不做平台重解析、不覆盖写 ``iter_dir/cases.json``。
_CASES_SCOPE_AUTO = "auto"
_CASES_SCOPE_EXPLICIT = "explicit"
_VALID_CASES_SCOPES = frozenset({_CASES_SCOPE_AUTO, _CASES_SCOPE_EXPLICIT})

# 保留的用例文件 stem：不会被平台推断当成产品名，也不会被正常链路
# （``stem="cases"``）的 executor glob 收进来。
RESERVED_CASES_STEMS: tuple[str, ...] = ("cases_special", "cases_invalid")

# 远端文件名后缀只允许字母 / 数字 / ``.`` ``_`` ``-``，避免拼进远端路径。
_SAFE_REMOTE_SUFFIX_RE = re.compile(r"[A-Za-z0-9_.-]*")


@dataclass(frozen=True)
class RemotePaths:
    """Per-server remote directory layout for cases, executor, and output.

    Resolved from ``servers.json`` → ``remote_paths`` sub-object.  All
    three fields (``cases_dir``, ``executor_dir``, ``output_root``) are
    **required** in ``servers.json``; no hardcoded fallback is provided.

    ``suffix`` 是可选的远端文件名后缀（显式用例文件模式用，如 ``"_special"``）：
    默认空串时 ``cases_path`` / ``executor_path`` 的返回值与改动前逐字相同。
    """

    cases_dir: str
    executor_dir: str
    output_root: str
    suffix: str = ""

    @classmethod
    def from_server_info(
        cls,
        server_info: dict[str, Any],
        *,
        suffix: str = "",
        output_root: str | None = None,
    ) -> "RemotePaths":
        """Build from a ``servers.json`` server row.

        Requires the ``remote_paths`` sub-object with all three fields
        (``cases_dir``, ``executor_dir``, ``output_root``).  Raises
        ``ValueError`` if ``remote_paths`` is missing or incomplete.

        ``suffix`` 追加到远端 cases / executor 文件名上，避免两次执行互相覆盖；
        ``output_root`` 非 None 时覆盖 ``servers.json`` 里的输出根目录（用于隔离
        正常 / 特殊值两次执行的远端输出）。
        """
        rp = server_info.get("remote_paths")
        if not isinstance(rp, dict):
            raise ValueError(
                "servers.json 缺少 remote_paths 配置（需包含 cases_dir, "
                "executor_dir, output_root 三个字段）"
            )
        cases_dir = str(rp.get("cases_dir") or "").strip()
        executor_dir = str(rp.get("executor_dir") or "").strip()
        configured_root = str(rp.get("output_root") or "").strip()
        override = str(output_root).strip() if output_root is not None else ""
        if output_root is not None and not override:
            raise ValueError("output_root 覆盖值不能为空")
        resolved_root = override or configured_root
        missing = [
            name for name, val in (
                ("cases_dir", cases_dir),
                ("executor_dir", executor_dir),
                ("output_root", resolved_root),
            ) if not val
        ]
        if missing:
            raise ValueError(
                f"servers.json remote_paths 缺少必填字段: {', '.join(missing)}"
            )
        return cls(
            cases_dir=cases_dir,
            executor_dir=executor_dir,
            output_root=resolved_root,
            suffix=str(suffix or ""),
        )

    def cases_path(self, operator_name: str) -> str:
        """Remote SFTP/SCP destination for the expanded cases JSON."""
        return f"{self.cases_dir}/{operator_name}_cases{self.suffix}_expanded.json"

    def executor_path(self, operator_name: str) -> str:
        """Remote SFTP/SCP destination for the ATK executor script."""
        return f"{self.executor_dir}/{operator_name}{self.suffix}_executor.py"


def _resolve_transfer_mode(server_info: dict[str, Any]) -> str:
    """Extract and normalise the ``transfer_mode`` from a server row.

    Returns one of ``_VALID_TRANSFER_MODES``.  Unknown values are
    logged and fall back to ``"auto"`` so a typo doesn't silently
    skip uploads.
    """
    raw = str(server_info.get("transfer_mode") or "auto").strip().lower()
    if raw not in _VALID_TRANSFER_MODES:
        logger.warning(
            "transfer_mode=%r 不合法 (合法值: %s), 回退为 auto",
            raw, ", ".join(sorted(_VALID_TRANSFER_MODES)),
        )
        return "auto"
    return raw


def _resolve_plog_config(server_info: dict[str, Any]) -> tuple[bool, str]:
    """Resolve PLOG collection config for the ATK chain.

    Mirrors ``executer/ttk_runner.py`` so both chains behave consistently:
    ``atk.collect_plog`` / ``atk.plog_dir`` win when present, otherwise fall
    back to the machine-level ``ttk.*`` values (PLOG lives under a device-side
    directory shared by both frameworks), otherwise the plog defaults.
    """
    atk_cfg = server_info.get("atk") or {}
    ttk_cfg = server_info.get("ttk") or {}
    if "collect_plog" in atk_cfg:
        collect_plog = atk_cfg.get("collect_plog", True) is not False
    else:
        collect_plog = ttk_cfg.get("collect_plog", True) is not False
    plog_dir = str(
        atk_cfg.get("plog_dir") or ttk_cfg.get("plog_dir") or DEFAULT_PLOG_DIR
    ).strip()
    return collect_plog, plog_dir

# ── Local generator assets (mirrored from operator-common-iterator) ───────

_RESOURCES_DIR = Path(__file__).resolve().parent / "resources"
_GENERATOR_SCRIPT = _RESOURCES_DIR / "generator.py"

_GENERATOR_TIMEOUT = 60.0


# ── Configuration validation ──────────────────────────────────────────────


@dataclass(frozen=True)
class RunRequest:
    """Validated inputs for :func:`run_cases` real mode."""

    cases_path: Path
    server_info: dict[str, Any]
    operator_name: str
    run_id: str
    artifact_dir: Path
    project_root: Path
    task_type: str = "accuracy"
    env_init: str | None = None
    atk_timeout: float = _DEFAULT_ATK_TIMEOUT
    iter_dir: Path | None = None  # runs/<run-id>/iter_NNN — used to find constraints.json + generation_summary.json for platform filtering
    execution_strategy: str = "default"  # default | fusion；fusion 走通算融合 4 步流程
    case_count: int | None = None  # fusion 透传 atk -e {num}（本次实际执行用例数）
    # ── 显式用例文件模式（默认值保持既有行为不变）──────────────────────────
    cases_scope: str = "auto"  # auto=按平台重解析并覆盖写 cases.json；explicit=直接用 cases_path
    remote_suffix: str = ""  # 远端 cases/executor 文件名后缀（如 "_special"），避免两次执行互相覆盖
    output_root_override: str | None = None  # 本次运行的远端输出根目录（隔离正常/特殊值输出）
    # METADATA_ONLY（单用例张量合计超 32 GiB）默认不随批上传；显式开启才送真机
    include_metadata_only: bool = False
    # 按 special_value.rule_id 剔出上传批次（如大内存的 boundary_top.v2）；空 = 不剔
    exclude_special_rules: tuple[str, ...] = ()
    # 按 invalid.rule_id 剔出上传批次；空 = 不剔
    exclude_invalid_rules: tuple[str, ...] = ()


def validate_request_scope(req: "RunRequest") -> str | None:
    """校验显式用例文件模式相关字段；合法返回 ``None``，否则返回错误信息。

    只校验新增字段，不触碰既有字段的校验逻辑；默认取值（``auto`` / 空后缀 /
    不覆盖 ``output_root``）一律通过，因此默认路径行为不变。
    """
    if req.cases_scope not in _VALID_CASES_SCOPES:
        return (
            f"未知 cases_scope: {req.cases_scope!r}（仅支持 "
            f"{_CASES_SCOPE_AUTO} / {_CASES_SCOPE_EXPLICIT}）"
        )
    if not _SAFE_REMOTE_SUFFIX_RE.fullmatch(req.remote_suffix or ""):
        return (
            f"remote_suffix 含非法字符: {req.remote_suffix!r}"
            "（仅允许字母 / 数字 / . _ -）"
        )
    if req.output_root_override is not None:
        text = str(req.output_root_override).strip()
        if not text:
            return "output_root_override 不能为空字符串"
        # 该值会被拼进 ``ls -1td '<root>'/<prefix>*``；单引号与换行会破坏命令。
        if any(ch in text for ch in ("'", "\n", "\r")):
            return f"output_root_override 含非法字符: {req.output_root_override!r}"
    return None


def _select_fresh_output_dir(
    pre_run_dir: str | None,
    output_dir: str | None,
    *,
    explicit: bool,
) -> tuple[str | None, str | None]:
    """显式模式下拒绝"运行前后最新目录相同"的旧输出。

    返回 ``(可用目录, 错误信息)``。非显式模式原样返回，保持默认路径行为不变。

    背景：``find_latest_output_dir`` 在共享 ``output_root`` 下按算子前缀取最新
    目录。特殊值执行若启动失败、没产出新目录，就会把刚跑完的正常用例输出当成
    特殊值结果下载下来。
    """
    if not explicit or output_dir is None:
        return output_dir, None
    if pre_run_dir is not None and output_dir == pre_run_dir:
        return None, (
            "本次运行未产出新的远端输出目录（最新目录与运行前相同: "
            f"{output_dir}）；拒绝下载旧报告，避免把上一次运行的结果当成本次结果"
        )
    return output_dir, None


def _count_uploaded_cases(expanded_cases: Path) -> int | None:
    """本次上传的展开用例条数；读不出来返回 ``None``（不阻断）。"""
    try:
        payload = json.loads(Path(expanded_cases).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return len(payload) if isinstance(payload, list) else None


def _case_special_block(case: Any) -> dict[str, Any]:
    block = case.get("special_value") if isinstance(case, dict) else None
    return block if isinstance(block, dict) else {}


def _is_metadata_only_case(case: Any) -> bool:
    """用例是否带 ``special_value`` / ``invalid`` 的 metadata_only 标记。"""
    if _case_special_block(case).get("metadata_only") is True:
        return True
    block = case.get("invalid") if isinstance(case, dict) else None
    return isinstance(block, dict) and block.get("metadata_only") is True


def _metadata_only_stats(kept: list[Any], dropped: list[Any]) -> dict[str, Any]:
    return {
        "total": len(kept) + len(dropped),
        "kept": len(kept),
        "excluded": len(dropped),
        "excluded_ids": [case.get("id") for case in dropped if isinstance(case, dict)],
    }


def split_metadata_only_cases(cases_path: Path) -> tuple[list[Any], list[Any]]:
    """展开后的用例按 ``special_value.metadata_only`` 分成 ``(保留, 超限)`` 两组。"""
    try:
        payload = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SSHEngineError(f"展开用例文件无法读取: {cases_path} ({exc})") from exc
    if not isinstance(payload, list):
        raise SSHEngineError(f"展开用例文件不是数组: {cases_path}")
    kept: list[Any] = []
    dropped: list[Any] = []
    for case in payload:
        (dropped if _is_metadata_only_case(case) else kept).append(case)
    return kept, dropped


def _drop_metadata_only_cases(cases_path: Path, *,
                              destination: Path | None = None) -> dict[str, Any]:
    """未开启 ``--include-metadata-only`` 时把 METADATA_ONLY 用例剔出上传批次。

    ``destination`` 为 None 时原地重写（generate 模式的产物就是待上传批次）；给定时
    写副本、不动原文件（real 模式不修改 iter_dir 里的产物）。返回统计，写进结果。
    """
    kept, dropped = split_metadata_only_cases(cases_path)
    stats = _metadata_only_stats(kept, dropped)
    if dropped:
        target = Path(destination) if destination is not None else Path(cases_path)
        target.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def _drop_excluded_special_rules(
    cases_path: Path,
    rules: tuple[str, ...] | list[str],
    *,
    destination: Path | None = None,
) -> dict[str, Any] | None:
    """按 ``special_value.rule_id`` 剔出用例（如大内存的 ``boundary_top.v2``）。

    与 METADATA_ONLY 过滤同一套语义：``destination`` 为 None 时原地重写，否则写
    副本不动原文件。没有命中任何规则时返回 ``None``（不往结果里加字段）；全部
    用例都被剔掉时抛 :class:`SSHEngineError`（没有可上传的用例，fail-closed）。
    """
    wanted = {str(rule) for rule in (rules or ()) if str(rule)}
    if not wanted:
        return None
    try:
        payload = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SSHEngineError(f"展开用例文件无法读取: {cases_path} ({exc})") from exc
    if not isinstance(payload, list):
        raise SSHEngineError(f"展开用例文件不是数组: {cases_path}")
    kept: list[Any] = []
    dropped: list[Any] = []
    for case in payload:
        if _case_special_block(case).get("rule_id") in wanted:
            dropped.append(case)
        else:
            kept.append(case)
    if not dropped:
        return None
    if not kept:
        raise SSHEngineError(
            f"展开后的用例全部被 --exclude-special-rules 剔除（{sorted(wanted)}），"
            "没有可上传的用例"
        )
    target = Path(destination) if destination is not None else Path(cases_path)
    target.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    by_rule: dict[str, int] = {}
    for case in dropped:
        rule_id = str(_case_special_block(case).get("rule_id") or "")
        by_rule[rule_id] = by_rule.get(rule_id, 0) + 1
    return {
        "total": len(payload),
        "kept": len(kept),
        "excluded": len(dropped),
        "excluded_ids": [case.get("id") for case in dropped if isinstance(case, dict)],
        "excluded_by_rule": by_rule,
    }


def _drop_excluded_invalid_rules(
    cases_path: Path,
    rules: tuple[str, ...] | list[str],
    *,
    destination: Path | None = None,
) -> dict[str, Any] | None:
    """按 ``invalid.rule_id`` 剔出用例；与特殊值过滤同一套语义。"""
    wanted = {str(rule) for rule in (rules or ()) if str(rule)}
    if not wanted:
        return None
    try:
        payload = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SSHEngineError(f"展开用例文件无法读取: {cases_path} ({exc})") from exc
    if not isinstance(payload, list):
        raise SSHEngineError(f"展开用例文件不是数组: {cases_path}")
    kept, dropped = _split_invalid_rule_cases(payload, wanted)
    if not dropped:
        return None
    if not kept:
        raise SSHEngineError(
            f"展开后的用例全部被 --exclude-invalid-rules 剔除（{sorted(wanted)}），"
            "没有可上传的用例"
        )
    target = Path(destination) if destination is not None else Path(cases_path)
    target.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    by_rule: dict[str, int] = {}
    for case in dropped:
        block = case.get("invalid") if isinstance(case, dict) else None
        rule_id = str(block.get("rule_id") if isinstance(block, dict) else "")
        by_rule[rule_id] = by_rule.get(rule_id, 0) + 1
    return {
        "total": len(payload),
        "kept": len(kept),
        "excluded": len(dropped),
        "excluded_ids": [case.get("id") for case in dropped if isinstance(case, dict)],
        "excluded_by_rule": by_rule,
    }


def _split_invalid_rule_cases(payload: list[Any],
                              wanted: set[str]) -> tuple[list[Any], list[Any]]:
    kept: list[Any] = []
    dropped: list[Any] = []
    for case in payload:
        block = case.get("invalid") if isinstance(case, dict) else None
        rule_id = block.get("rule_id") if isinstance(block, dict) else None
        if rule_id in wanted:
            dropped.append(case)
        else:
            kept.append(case)
    return kept, dropped


def _resolve_env_init(
    req_env_init: str | None,
    server_info: dict[str, Any],
) -> str:
    """Resolve the env-init command with full priority chain.

    Priority:
      1. CLI ``--env-init`` (passed as ``RunRequest.env_init``)
      2. ``server_info["env_init"]`` — full shell command (new field)
      3. ``server_info["env_init_script"]`` — legacy field (script path
         or full command, as used in existing servers.json files)
      4. ``_DEFAULT_ENV_INIT`` — hardcoded fallback
    """
    if req_env_init and req_env_init.strip():
        return req_env_init.strip()
    server_env = server_info.get("env_init")
    if isinstance(server_env, str) and server_env.strip():
        return server_env.strip()
    script = server_info.get("env_init_script")
    if isinstance(script, str) and script.strip():
        return script.strip()
    return _DEFAULT_ENV_INIT


def _looks_like_placeholder(value: Any) -> bool:
    """Heuristic: detect unfilled template values in ``server_info``."""
    if not value:
        return True
    text = str(value).strip().lower()
    if not text:
        return True
    return any(
        marker in text
        for marker in ("replace-me", "your-", "<", "todo", "changeme")
    )


def validate_server_info(
    server_info: dict[str, Any] | None,
    *,
    strict: bool = True,
) -> str | None:
    """Return ``None`` if usable, else a short user-facing error message.

    Mirrors the runtime guard from ``scripts/runtime_config.py`` but runs
    locally so the executer is self-contained.  Strict-check on
    ``password`` placeholder — that's exactly what tripped the previous
    ``environment-blocked (ZAI_API_KEY 占位符未替换)`` style failure on
    the old cross-project path.

    When ``strict=False`` (generate mode), password placeholder values
    are tolerated — the caller won't open an SSH connection, so it only
    needs the field to be *present* (for platform selection), not real.
    """
    if not isinstance(server_info, dict):
        return "server_info 缺失或不是 JSON object"
    for key in ("ip", "username", "password"):
        if not str(server_info.get(key) or "").strip():
            return f"server_info.{key} 必填且不能为空"
    if strict and _looks_like_placeholder(server_info.get("password")):
        return (
            "server_info.password 仍为占位符 (replace-me / your-...), "
            "请在 servers.json 中填写真实口令后再执行。"
        )
    if not isinstance(server_info.get("platforms"), list) or not server_info[
        "platforms"
    ]:
        return "server_info.platforms 必须是非空数组"
    return None




# ── Path helpers ───────────────────────────────────────────────────────────


def _server_supports_npu(server_info: dict[str, Any]) -> bool:
    """Return whether a ``servers.json`` row declares NPU support."""
    value = server_info.get("supports_npu")
    if value is None:
        value = server_info.get("support_npu")
    if value is None:
        value = server_info.get("npu")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def _build_atk_command(
    operator_name: str,
    task_type: str,
    env_init: str,
    remote_paths: RemotePaths,
    *,
    supports_npu: bool = False,
) -> str:
    """Compose the ATK command for the remote host."""
    cases_remote = remote_paths.cases_path(operator_name)
    executor_remote = remote_paths.executor_path(operator_name)
    node_prefix = (
        "atk node --backend pyaclnn --devices 0 node --backend cpu task "
        if supports_npu
        else "atk node --backend cpu task "
    )
    return (
        f"{env_init} && "
        f"{node_prefix}"
        f"-c {cases_remote} "
        f"-p {executor_remote} "
        f"--task {task_type}"
    )


def _build_fusion_atk_command(
    phase: str,
    operator_name: str,
    remote_paths: "RemotePaths",
    devices: list[int],
    num: int,
    env_init: str,
    *,
    out_path_t1: str | None = None,
    out_path_t2: str | None = None,
) -> str:
    """Compose the ATK dist command for a fusion phase.

    phase ∈ {"cpu_benchmark", "npu_cascaded", "accuracy_load"}.
    ``devices`` is the ``(card_1, card_2)`` pair from servers.json
    ``fusion_devices``.  ``num`` is the case count passed through to
    atk ``-e``.  See scheme.html 3.1 for the command template.
    """
    cases_remote = remote_paths.cases_path(operator_name)
    executor_remote = remote_paths.executor_path(operator_name)
    if len(devices) < 2:
        raise ValueError("fusion 需要 2 张卡 (fusion_devices)")
    c1, c2 = devices[0], devices[1]
    common = (
        f"-c {cases_remote} -p {executor_remote} "
        f"--save_data output -mt 1 -e {num}"
    )
    prefix = f"{env_init} && "
    if phase == "cpu_benchmark":
        return (
            f"{prefix}atk node --backend dist --name cpu "
            f"--devices {c1},{c2} --dist_backend gloo "
            f"task {common} --task accuracy"
        )
    if phase == "npu_cascaded":
        return (
            f"{prefix}atk node --backend dist --name npu_bm "
            f"--devices {c1},{c2} --dist_backend hccl --is_bm true "
            f"task {common} --task accuracy"
        )
    if phase == "accuracy_load":
        out_ref = out_path_t2 or ""
        out_ref_t1 = out_path_t1 or ""
        return (
            f"{prefix}atk node --backend pyaclnn --is_dist true --task accuracy "
            f"--devices {c1},{c2} "
            f"node --backend dist --output_path {out_ref} "
            f"--name npu_bm --devices {c1},{c2} --task accuracy_load "
            f"task {common} -bmo {out_ref_t1}"
        )
    raise ValueError(f"未知 fusion phase: {phase!r}")


def _load_fusion_thresholds(operator_name: str) -> dict[str, Any] | None:
    """Read ``cv_fused_double_benchmark`` thresholds from acc_config.txt.

    Record-only — feeds ``comparison_result.thresholds`` so the report
    carries the reference thresholds alongside the actual ratios.  Any
    failure returns ``None`` (comparison still records ``actual``).
    """
    try:
        from .resources.generator import load_acc_config

        acc = load_acc_config(operator_name)
    except Exception as exc:  # pragma: no cover — best effort
        logger.warning(
            "fusion thresholds: load_acc_config failed for %s: %s",
            operator_name,
            exc,
        )
        return None
    if isinstance(acc, dict):
        bm = acc.get("cv_fused_double_benchmark")
        return bm if isinstance(bm, dict) else None
    return None


def _safe_operator(value: str) -> str:
    """Make ``operator_name`` shell-safe for use in remote paths."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", value).strip("_") or "operator"
    return cleaned


def _resolve_cache_dir(
    req: RunRequest, operator_name: str
) -> Path:
    """ATK artifact staging dir.

    The CLI passes ``RunRequest.artifact_dir``; under the project's
    artifact contract this is ``runs/<run-id>/iter_NNN/execution_logs/``,
    so ATK log / xlsx report land next to the iter's
    ``execution_result.json``.  Falls back to ``<project_root>/execution_results/...``
    only for ad-hoc invocations that bypass the iter layout.
    """
    if req.artifact_dir:
        cache = req.artifact_dir
    else:
        safe_operator = _safe_operator(operator_name)
        safe_run = re.sub(r"[^A-Za-z0-9_.-]", "_", req.run_id)[:48] or "run"
        cache = (
            req.project_root
            / "execution_results"
            / safe_operator
            / safe_run
        )
    cache.mkdir(parents=True, exist_ok=True)
    return cache


# ── ATK executor generation ────────────────────────────────────────────────




def _read_optional_json(path: Path) -> dict[str, Any] | None:
    """Best-effort JSON reader — returns None for missing / malformed files.

    Cases files coming from external sources (the project contract is one
    run_dir/iter_NNN/ but the CLI may pass a path elsewhere) —
    we should never crash the orchestrator on a missing summary file.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def _platform_to_cases_filename(platform: str) -> str:
    """``Atlas A2 ... / Atlas A2 ...`` → ``cases_Atlas A2 ... _Atlas A2 ....json``.

    Per-platform cases filename mirrors ``scripts/generate_cases.py``:
    replace ``/`` with ``_`` (only char illegal in Windows filenames);
    spaces, Chinese, ``_`` etc. survive intact because ``Path`` handles
    them and we never shell-quote these names on the remote side.
    """
    safe = platform.replace("/", "_")
    return f"cases_{safe}.json"


async def _resolve_iter_cases_for_server(
    req: RunRequest,
) -> tuple[Path | None, str | None]:
    """Pick the per-platform ``cases_<platform>.json`` matching the server.

    Generation writes one file per ``product_support`` entry, named
    ``cases_<sanitized_platform>.json``.  This helper scans the iter_dir
    and copies the matching one to ``iter_dir/cases.json`` so the
    downstream tools (generator.py → atk command) only ever see a file
    called ``cases.json``.  The copied ``cases.json`` is what generator
    expands into ``cases_expanded.json`` for SFTP-upload.

    Returns ``(cases_path, error)``.  When ``cases_path`` is non-None,
    the executor should consume it as if it were the original
    ``cases.json``.
    """
    if req.cases_scope == _CASES_SCOPE_EXPLICIT:
        # 显式模式：直接用调用方给的文件。不做平台重解析、不覆盖写
        # iter_dir/cases.json（否则会把正常用例换掉 / 覆盖掉）。
        if not req.cases_path.is_file():
            return None, f"显式用例文件不存在: {req.cases_path}"
        logger.info(
            "explicit cases: %s (不重解析平台、不覆盖 cases.json)", req.cases_path
        )
        return req.cases_path, None

    iter_dir = req.iter_dir or req.cases_path.parent

    server_platforms = req.server_info.get("platforms") or []
    if not isinstance(server_platforms, list) or not server_platforms:
        return None, "server_info.platforms 为空, 无法选择产品用例"

    # Try each server platform (in priority order) until we find a file.
    for platform in server_platforms:
        candidate = iter_dir / _platform_to_cases_filename(platform)
        if candidate.is_file():
            target = iter_dir / "cases.json"
            target.write_bytes(candidate.read_bytes())
            logger.info(
                "platform_select: %s -> iter_dir/cases.json (%d bytes)",
                candidate.name,
                target.stat().st_size,
            )
            return target, None

    # Fallback: legacy layout — single combined ``cases.json`` in iter_dir.
    legacy = iter_dir / "cases.json"
    if legacy.is_file():
        logger.info(
            "platform_select: no per-platform file, using legacy %s",
            legacy,
        )
        return legacy, None

    available = sorted(p.name for p in iter_dir.glob("cases_*.json"))
    return None, (
        "未找到匹配 server.platforms={} 的产品用例文件；"
        "iter_dir 下可用的有: {}".format(
            server_platforms, available or "(none)"
        )
    )


def _run_generator_blocking(cmd: list[str]) -> tuple[int, str, str]:
    """Synchronous wrapper for ``subprocess.run`` (called via thread pool).

    The reference's ``exec_generate_atk`` used ``subprocess.run`` with
    ``encoding="utf-8", errors="replace"`` — that choice is mandatory on
    Windows: ``text=True`` alone defaults to ``locale.getpreferredencoding``
    (cp1252) and the internal reader will raise ``UnicodeDecodeError`` the
    moment the child writes a UTF-8 byte it can't decode.
    """
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_GENERATOR_TIMEOUT,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _resolve_generated_executors(output_dir: Path, stem: str) -> list[Path]:
    """Find executor files emitted by ``generator.py``.

    Generator writes either ``{stem}.py`` (single-op pass) or
    ``{stem}_{op_name}.py`` (multi-op).  We pick up every match in the
    output dir so the SSH step can ship whichever the ATK framework needs.

    显式用例文件模式会写出 ``cases_special*.py``；``stem="cases"`` 时必须把它们
    排除，否则正常链路会把特殊值的 executor 当成自己的产物收进来（多校验、多
    上传一份无关文件）。默认路径下这类文件不存在，过滤不改变行为。
    """
    candidates = sorted(output_dir.glob(f"{stem}*.py"))
    reserved = tuple(
        name for name in RESERVED_CASES_STEMS
        if name != stem and name.startswith(stem)
    )
    if reserved:
        candidates = [p for p in candidates if not p.name.startswith(reserved)]
    return candidates


async def _generate_atk_executor(
    req: RunRequest,
    work_dir: Path,
) -> dict[str, Any]:
    """Run ``generator.py`` locally to produce the per-operator executor.

    Returns a dict with keys ``executor_files`` and ``expanded_cases``.
    Both are local Paths; the caller is responsible for SFTP-upload.
    Surfaced as an :class:`SSHEngineError` so it integrates with the same
    fail-fast envelope — generator failures are not case failures.
    """
    if not _GENERATOR_SCRIPT.is_file():
        raise SSHEngineError(
            f"executor generator script missing: {_GENERATOR_SCRIPT}"
        )
    # 签名来源：constraints.json 的 function_signature（不再查 aclnn_extracted.txt）
    constraints_path = (req.iter_dir or req.cases_path.parent) / "constraints.json"
    if not constraints_path.is_file():
        raise SSHEngineError(
            f"constraints.json not found: {constraints_path} — "
            "无法获取算子接口定义（function_signature）"
        )
    try:
        constraints_data = json.loads(
            constraints_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise SSHEngineError(
            f"constraints.json unreadable: {constraints_path} ({exc})"
        )
    function_signature = str(
        (constraints_data or {}).get("function_signature") or ""
    ).strip()
    if not function_signature:
        raise SSHEngineError(
            f"constraints.json 缺少 function_signature 字段: {constraints_path}"
        )

    work_dir.mkdir(parents=True, exist_ok=True)

    # mini 签名表（generator.py --signatures 表格式: <算子名> <完整签名>）
    signatures_file = work_dir / "signatures_from_constraints.txt"
    signatures_file.write_text(
        f"{req.operator_name} {function_signature}\n", encoding="utf-8"
    )

    # Generator uses the cases.json basename for its outputs (e.g.
    # cases.json → cases_expanded.json + cases_<op>.py).  Stage the
    # copy + outputs in ``work_dir`` so they sit alongside the original
    # cases.json at iter root (per the project's artifact layout).
    stem = req.cases_path.stem  # e.g. "cases"
    cases_copy = work_dir / f"{stem}.json"
    cases_copy.write_bytes(req.cases_path.read_bytes())

    output_target = work_dir / f"{stem}_executor.py"

    cmd = [
        sys.executable,
        str(_GENERATOR_SCRIPT),
        str(cases_copy),
        "-o",
        str(output_target),
        "--signatures",
        str(signatures_file),
        "--acc-config",
        str(_RESOURCES_DIR / "acc_config.txt"),
    ]

    try:
        returncode, stdout, stderr = await asyncio.to_thread(
            _run_generator_blocking, cmd
        )
    except subprocess.TimeoutExpired as exc:
        raise SSHEngineError(
            f"generator.py 超时 ({_GENERATOR_TIMEOUT}s) — cases.json 过大?"
        ) from exc

    if returncode != 0:
        raise SSHEngineError(
            f"generator.py 退出码 {returncode}; stderr={stderr.strip() or '(empty)'}"
        )

    executor_files = _resolve_generated_executors(work_dir, stem)
    if not executor_files:
        raise SSHEngineError(
            "generator.py 未生成任何 executor .py 文件 — "
            "请确认 cases.json 含 aclnn_name 且 constraints.json 提供 function_signature。"
        )

    expanded = work_dir / f"{stem}_expanded.json"
    if not expanded.is_file():
        candidates = sorted(work_dir.glob(f"{stem}_expanded*.json"))
        if not candidates:
            raise SSHEngineError(
                f"generator.py 未写出 expanded cases JSON; stdout={stdout.strip() or '(empty)'}"
            )
        expanded = candidates[0]

    logger.info(
        "generate_atk: produced %d executor file(s) + %s -> %s",
        len(executor_files),
        expanded.name,
        work_dir,
    )

    metadata_only_stats: dict[str, Any] | None = None
    if not req.include_metadata_only:
        metadata_only_stats = _drop_metadata_only_cases(expanded)
        if metadata_only_stats["kept"] == 0:
            raise SSHEngineError(
                "展开后的用例全部是 METADATA_ONLY（字节超限），未开启 "
                "--include-metadata-only，没有可上传的用例"
            )
        if metadata_only_stats["excluded"]:
            logger.info(
                "generate_atk: 默认不随批，已剔除 %d 条 METADATA_ONLY 用例",
                metadata_only_stats["excluded"],
            )
        else:
            # 没有可剔的用例：不往结果里加字段，正常链路的产物保持原样
            metadata_only_stats = None

    special_rule_stats = _drop_excluded_special_rules(
        expanded, req.exclude_special_rules)
    if special_rule_stats:
        logger.info(
            "generate_atk: 按 --exclude-special-rules 剔除 %d 条用例 %s",
            special_rule_stats["excluded"], special_rule_stats["excluded_by_rule"],
        )
    invalid_rule_stats = _drop_excluded_invalid_rules(
        expanded, req.exclude_invalid_rules)
    if invalid_rule_stats:
        logger.info(
            "generate_atk: 按 --exclude-invalid-rules 剔除 %d 条用例 %s",
            invalid_rule_stats["excluded"], invalid_rule_stats["excluded_by_rule"],
        )

    return {
        "executor_files": executor_files,
        "expanded_cases": expanded,
        "generator_stdout": stdout,
        "metadata_only": metadata_only_stats,
        "special_rule_filter": special_rule_stats,
        "invalid_rule_filter": invalid_rule_stats,
    }


# ── Execution logging ───────────────────────────────────────────────────────


def _setup_execution_log(log_dir: Path) -> logging.FileHandler | None:
    """Add a file handler so every run leaves a persistent audit trail.

    The handler writes to ``<log_dir>/execution.log`` (UTF-8, append mode
    if the file already exists).  Returns the handler so the caller can
    remove it after the run completes — keeps the logger clean for the
    next invocation.
    """
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    log_path = log_dir / "execution.log"
    try:
        handler = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s | %(message)s"
            )
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        return handler
    except OSError as exc:
        logger.warning("cannot open execution log %s: %s", log_path, exc)
        return None


def _cleanup_log_handler(handler: logging.FileHandler | None) -> None:
    """Remove and close a log handler installed by :func:`_setup_execution_log`."""
    if handler is not None:
        try:
            logger.removeHandler(handler)
            handler.close()
        except Exception:
            pass  # best-effort cleanup

async def _downlaod_fusion_logs(
    conn: asyncssh.SSHClientConnection,
    phase_output_dir: str | None,
    local_log_dir: Path,
    phase_name:str,
    transfer_mode: str,
):
    """Download fusion phase logs from the remote host to local log dir.
   
   Creates ``local_log_dir/{phase_name}/`` and downloads the log there.
   Silently skips if ``phase_output_dir`` is None or log is missing.   
    """
    if not phase_output_dir:
        return
    remote_log_path = f"{phase_output_dir}/log/atk.log"
    local_phase_dir = local_log_dir / phase_name
    local_log_path = local_phase_dir / "atk.log"
    
    try:
        local_phase_dir.mkdir(parents=True, exist_ok=True)
        await download_file(conn, remote_log_path, local_log_path, transfer_mode=transfer_mode,)
        logger.info("[fusion log] downloaded %s -> %s", remote_log_path, local_log_path)
    except Exception as e:
        logger.warning("[fusion log] failed to download %s for phase %s: %s", remote_log_path, phase_name, e)

def _executor_validation_errors(executor_files: list[Path]) -> list[str]:
    """Return upload-blocking errors for generated executor files."""
    from scripts.validate_artifacts import validate_executor

    return [
        f"{executor_path.name}: {error}"
        for executor_path in executor_files
        for error in validate_executor(str(executor_path))
    ]


# ── Orchestrator ───────────────────────────────────────────────────────────


async def _execute_generate(req: RunRequest) -> ExecutionResult:
    """Run the local-only preparation steps of :class:`RunRequest`.

    Skips SSH / ATK / report parsing — stops after generator.py writes
    ``cases_expanded.json`` and ``cases_<op>_executor.py`` to iter_dir.
    The user can SFTP-upload those files manually and run the exact atk
    command surfaced in ``scripts/execute_cases.py --generate``.

    Used to validate the executor pipeline without a remote host
    available.  ``status="generate"`` so callers can distinguish from
    real outcomes.
    """
    operator_name = _safe_operator(req.operator_name)
    result = ExecutionResult(status="generate")
    overall_start = time.monotonic()

    log_dir = req.iter_dir or _resolve_cache_dir(req, operator_name)
    log_handler = _setup_execution_log(log_dir)
    logger.info(
        "===== generate start: operator=%s run_id=%s transfer_mode=%s =====",
        operator_name,
        req.run_id,
        _resolve_transfer_mode(req.server_info),
    )

    try:
        # Generate only needs field presence + valid platforms — it won't
        # open an SSH connection, so placeholder passwords are tolerated.
        server_error = validate_server_info(req.server_info, strict=False)
        if server_error:
            result.status = "error"
            result.error_message = server_error
            result.duration = time.monotonic() - overall_start
            return result

        cache_dir = _resolve_cache_dir(req, operator_name)
        remote = RemotePaths.from_server_info(
            req.server_info,
            suffix=req.remote_suffix,
            output_root=req.output_root_override,
        )
        transfer_mode = _resolve_transfer_mode(req.server_info)

        # Platform selection: same as _execute_real section 1.
        scoped_cases_path, select_error = await _resolve_iter_cases_for_server(req)
        if scoped_cases_path is None:
            logger.error("generate: %s", select_error)
            result.status = "error"
            result.error_message = select_error or "无法选择产品用例文件"
            result.duration = time.monotonic() - overall_start
            return result

        scoped_request = RunRequest(
            cases_path=scoped_cases_path,
            server_info=req.server_info,
            operator_name=req.operator_name,
            run_id=req.run_id,
            artifact_dir=req.artifact_dir,
            project_root=req.project_root,
            task_type=req.task_type,
            env_init=req.env_init,
            atk_timeout=req.atk_timeout,
            iter_dir=req.iter_dir,
            cases_scope=req.cases_scope,
            remote_suffix=req.remote_suffix,
            output_root_override=req.output_root_override,
            include_metadata_only=req.include_metadata_only,
            exclude_special_rules=req.exclude_special_rules,
            exclude_invalid_rules=req.exclude_invalid_rules,
        )

        generator_work_dir = req.iter_dir or cache_dir

        try:
            generated = await _generate_atk_executor(
                scoped_request, generator_work_dir
            )
        except SSHEngineError as exc:
            logger.exception(
                "generate: ATK executor generation failed for %s",
                operator_name,
            )
            result.status = "error"
            result.error_message = f"生成 ATK executor 失败: {exc}"
            result.duration = time.monotonic() - overall_start
            return result

        executor_files = generated["executor_files"]
        expanded_cases = generated["expanded_cases"]
        result.metadata_only_filter = generated.get("metadata_only")
        result.special_rule_filter = generated.get("special_rule_filter")
        result.invalid_rule_filter = generated.get("invalid_rule_filter")

        atk_command = _build_atk_command(
            operator_name,
            req.task_type,
            _resolve_env_init(req.env_init, req.server_info),
            remote,
            supports_npu=_server_supports_npu(req.server_info),
        )
        # 显式模式下标签按实际文件名派生（cases_special_expanded.json /
        # cases_special_executor.py），否则 generate_atk_command 与
        # generate_remote_paths 会对不上；默认模式保持既有固定标签不变。
        if req.cases_scope == _CASES_SCOPE_EXPLICIT:
            expanded_label = expanded_cases.name
            executor_label = executor_files[0].name
        else:
            expanded_label = "cases_expanded.json"
            executor_label = "cases_executor.py"
        remote_paths_map = {
            expanded_label: remote.cases_path(operator_name),
            executor_label: remote.executor_path(operator_name),
        }

        # Only list files the user needs to SFTP-upload.  ``cases.json`` is
        # the intermediate source for generator.py and stays local — it is
        # NOT consumed by ATK on the remote host.
        result.set_generate_artifacts(
            {
                expanded_label: expanded_cases,
                executor_label: executor_files[0],
            },
            atk_command=atk_command,
            remote_paths=remote_paths_map,
        )
        logger.info(
            "generate: source cases.json = %s", scoped_cases_path
        )
        if len(executor_files) > 1:
            logger.warning(
                "generate: generator produced %d executor files; "
                "the first (operator-prefixed) is the one ATK consumes.",
                len(executor_files),
            )

        result.duration = time.monotonic() - overall_start
        logger.info(
            "generate: ok for %s (%.2fs) -> %s",
            operator_name,
            result.duration,
            generator_work_dir,
        )
        for label, path in result._generate_artifacts.items():  # type: ignore[union-attr]
            logger.info("  %s -> %s", label, path)
        logger.info("generate atk command: %s", atk_command)
        logger.info(
            "===== generate done: operator=%s status=%s duration=%.2fs =====",
            operator_name,
            result.status,
            result.duration,
        )
        return result
    finally:
        _cleanup_log_handler(log_handler)


async def _execute_real(req: RunRequest) -> ExecutionResult:
    """Run :class:`RunRequest` end-to-end.  Returns — never raises."""
    operator_name = _safe_operator(req.operator_name)
    result = ExecutionResult()
    overall_start = time.monotonic()

    # PLOG 采集配置前置解析：所有退出路径都携带 plog 元信息
    # (validate_execution 对 mode=real 要求 plog 字段)。
    server_cfg = req.server_info if isinstance(req.server_info, dict) else {}
    supports_npu = _server_supports_npu(server_cfg)
    collect_plog, plog_dir = _resolve_plog_config(server_cfg)
    plog_info: dict[str, Any] = {
        "status": "not_applicable" if not supports_npu else "not_attempted",
        "remote_plog_dir": plog_dir,
    }
    result.plog = plog_info
    execution_started = False

    # --- execution audit log ------------------------------------------------
    log_dir = req.iter_dir or _resolve_cache_dir(req, operator_name)
    log_handler = _setup_execution_log(log_dir)
    logger.info(
        "===== execute start: operator=%s run_id=%s mode=real =====",
        operator_name,
        req.run_id,
    )

    server_error = validate_server_info(req.server_info)
    if server_error:
        _cleanup_log_handler(log_handler)
        result.status = "error"
        result.error_message = server_error
        result.duration = time.monotonic() - overall_start
        return result

    endpoint = ServerEndpoint.from_server_row(req.server_info)
    cache_dir = _resolve_cache_dir(req, operator_name)
    remote = RemotePaths.from_server_info(
        req.server_info,
        suffix=req.remote_suffix,
        output_root=req.output_root_override,
    )
    transfer_mode = _resolve_transfer_mode(req.server_info)
    env_init = _resolve_env_init(req.env_init, req.server_info)

    logger.info(
        "execute_cases: operator=%s server=%s task=%s transfer_mode=%s",
        operator_name,
        endpoint.host,
        req.task_type,
        transfer_mode,
    )

    # ── 1. Pick the per-platform cases file matching the server ─────────
    # Generation writes one ``cases_<platform>.json`` per product_support
    # entry; we copy the matching one to ``iter_dir/cases.json`` so the
    # downstream pipeline (generator.py → ATK) sees a single canonical
    # input file.  Without this, ATK would still consume only the server's
    # platform subset, but the xlsx's ``total`` would be 10 instead of 30
    # without an obvious reason, and the executor would have no place to
    # write the platform-annotated ATK report.
    scoped_cases_path, select_error = await _resolve_iter_cases_for_server(req)
    if scoped_cases_path is None:
        logger.error(
            "execute_cases: per-platform cases selection failed: %s",
            select_error,
        )
        result.status = "error"
        result.error_message = select_error or "无法选择产品用例文件"
        result.duration = time.monotonic() - overall_start
        _cleanup_log_handler(log_handler)
        return result

    scoped_request = RunRequest(
        cases_path=scoped_cases_path,
        server_info=req.server_info,
        operator_name=req.operator_name,
        run_id=req.run_id,
        artifact_dir=req.artifact_dir,
        project_root=req.project_root,
        task_type=req.task_type,
        env_init=req.env_init,
        atk_timeout=req.atk_timeout,
            iter_dir=req.iter_dir,
            execution_strategy=req.execution_strategy,
            case_count=req.case_count,
            cases_scope=req.cases_scope,
            remote_suffix=req.remote_suffix,
            output_root_override=req.output_root_override,
            include_metadata_only=req.include_metadata_only,
            exclude_special_rules=req.exclude_special_rules,
            exclude_invalid_rules=req.exclude_invalid_rules,
        )

    # ── 2. Locate generate-generated executor + expanded cases ───────
    # real 模式不再重生成: 通用模板在生成时直接内联 mock CPU golden（无
    # TODO 标记，无需生成后推导改写），专属模板则直接产出完整实现。若在此
    # 重调 ``_generate_atk_executor``，会覆盖 ``--generate`` 已落盘的 executor。
    # 生成职责已整体移到 ``--generate``；real 只复用 iter_dir 里已落盘的
    # executor + expanded.
    #
    # ``scoped_request.cases_path`` 经 ``_resolve_iter_cases_for_server``
    # 定到 ``iter_dir/cases.json`` (stem="cases"), 与 generate 一致, 因此
    # 这里 ``_resolve_generated_executors(iter_dir, "cases")`` 能命中 generate
    # 写出的 ``cases_executor.py`` (或 ``cases_<op>_executor.py`` 多算子情形).
    generator_work_dir = req.iter_dir or cache_dir
    stem = scoped_request.cases_path.stem
    expanded = generator_work_dir / f"{stem}_expanded.json"
    executor_files = _resolve_generated_executors(generator_work_dir, stem)
    if not executor_files or not expanded.is_file():
        missing: list[str] = []
        if not executor_files:
            missing.append(f"{stem}_executor.py")
        if not expanded.is_file():
            missing.append(expanded.name)
        logger.error(
            "execute_cases: real 模式缺少 generate 产物 %s (iter_dir=%s)",
            ", ".join(missing), generator_work_dir,
        )
        result.status = "error"
        result.error_message = (
            f"real 模式需先跑 --generate 生成: {', '.join(missing)} "
            f"(iter_dir={generator_work_dir})"
        )
        result.duration = time.monotonic() - overall_start
        _cleanup_log_handler(log_handler)
        return result
    generated = {
        "executor_files": executor_files,
        "expanded_cases": expanded,
    }

    # METADATA_ONLY 默认不随批：剔除后只上传副本，不改 iter_dir 里的产物。
    upload_cases_path = generated["expanded_cases"]
    try:
        if not req.include_metadata_only:
            kept, dropped = split_metadata_only_cases(upload_cases_path)
            if dropped:
                upload_cases_path = cache_dir / f"{expanded.stem}.upload.json"
                upload_cases_path.write_text(
                    json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
                result.metadata_only_filter = _metadata_only_stats(kept, dropped)
                logger.info(
                    "execute_real: 默认不随批，已剔除 %d 条 METADATA_ONLY 用例",
                    result.metadata_only_filter["excluded"],
                )
            if not kept:
                result.status = "error"
                result.error_message = (
                    "展开后的用例全部是 METADATA_ONLY（字节超限），未开启 "
                    "--include-metadata-only，没有可上传的用例"
                )
                result.duration = time.monotonic() - overall_start
                _cleanup_log_handler(log_handler)
                return result
        if req.exclude_special_rules:
            dest = (upload_cases_path
                    if upload_cases_path != generated["expanded_cases"]
                    else cache_dir / f"{expanded.stem}.upload.json")
            rule_stats = _drop_excluded_special_rules(
                upload_cases_path, req.exclude_special_rules, destination=dest)
            if rule_stats:
                upload_cases_path = dest
                result.special_rule_filter = rule_stats
                logger.info(
                    "execute_real: 按 --exclude-special-rules 剔除 %d 条用例 %s",
                    rule_stats["excluded"], rule_stats["excluded_by_rule"],
                )
        if req.exclude_invalid_rules:
            dest = (upload_cases_path
                    if upload_cases_path != generated["expanded_cases"]
                    else cache_dir / f"{expanded.stem}.upload.json")
            invalid_stats = _drop_excluded_invalid_rules(
                upload_cases_path, req.exclude_invalid_rules, destination=dest)
            if invalid_stats:
                upload_cases_path = dest
                result.invalid_rule_filter = invalid_stats
                logger.info(
                    "execute_real: 按 --exclude-invalid-rules 剔除 %d 条用例 %s",
                    invalid_stats["excluded"], invalid_stats["excluded_by_rule"],
                )
    except SSHEngineError as exc:
        result.status = "error"
        result.error_message = str(exc)
        result.duration = time.monotonic() - overall_start
        _cleanup_log_handler(log_handler)
        return result

    # Agent 流程之外（人工 CLI、恢复执行、第三方调度）也可能直接进入 real。
    # 因此必须在 runner 内再次执行门禁，不能只依赖提示词要求。通用模板的
    # mock golden 与稳健绑定随生成直接可用；门禁继续拦截生成器回归产出
    # dummy 标记的异常产物，专属模板无标记自然通过。
    executor_errors = _executor_validation_errors(executor_files)
    if executor_errors:
        result.status = "error"
        result.error_message = (
            "real 模式执行前 executor 校验失败: "
            + "; ".join(executor_errors)
        )
        result.duration = time.monotonic() - overall_start
        logger.error("execute_real: %s", result.error_message)
        _cleanup_log_handler(log_handler)
        return result
    logger.info(
        "execute_real: reuse generate executor=%s expanded=%s (no regeneration)",
        executor_files[0], expanded,
    )

    # ── 3. Connect ────────────────────────────────────────────────────
    try:
        conn = await connect(endpoint, timeout=30.0)
    except SSHEngineError as exc:
        logger.exception(
            "execute_cases: SSH connect failed for %s", operator_name
        )
        result.status = "error"
        result.error_message = f"SSH 连接失败: {exc}"
        result.duration = time.monotonic() - overall_start
        _cleanup_log_handler(log_handler)
        return result

    try:
        # ── 4. Upload cases + executors ────────────────────────────────
        try:
            await upload_file(
                conn,
                str(upload_cases_path),
                remote.cases_path(operator_name),
                transfer_mode=transfer_mode,
            )
            # Generator may emit multiple files (multi-op); ATK only
            # consumes the operator_name-prefixed one — use the first.
            await upload_file(
                conn,
                str(generated["executor_files"][0]),
                remote.executor_path(operator_name),
                transfer_mode=transfer_mode,
            )
        except SSHEngineError as exc:
            logger.exception(
                "execute_cases: upload failed for %s", operator_name
            )
            result.status = "error"
            result.error_message = f"上传失败: {exc}"
            result.duration = time.monotonic() - overall_start
            _cleanup_log_handler(log_handler)
            return result

        # ── 5. Run atk command ─────────────────────────────────────────
        cmd = _build_atk_command(
            operator_name,
            req.task_type,
            env_init,
            remote,
            supports_npu=_server_supports_npu(req.server_info),
        )
        logger.info("execute_cases: running %s", cmd)

        # 显式模式：记录运行前的最新输出目录，运行后要求出现"新目录"，否则
        # atk 没产出时会把上一次（正常用例）的报告当成本次结果下载。
        pre_run_output_dir: str | None = None
        if req.cases_scope == _CASES_SCOPE_EXPLICIT:
            try:
                pre_run_output_dir = await find_latest_output_dir(
                    conn, remote.output_root, operator_name
                )
            except SSHEngineError as exc:
                logger.warning("execute_cases: 运行前输出目录快照失败: %s", exc)

        timed_out = False
        cmd_result: CommandResult | None = None
        try:
            execution_started = True
            cmd_result = await run(conn, cmd, timeout=req.atk_timeout)
        except SSHEngineError as exc:
            if "超时" in str(exc):
                timed_out = True
                cmd_result = CommandResult(
                    exit_code=-1,
                    stdout="",
                    stderr=str(exc),
                    duration=req.atk_timeout,
                )
                logger.warning(
                    "execute_cases: remote atk command timed out for %s",
                    operator_name,
                )
            else:
                logger.exception(
                    "execute_cases: remote atk command failed for %s",
                    operator_name,
                )
                if execution_started:
                    plog_info = await collect_plog_snapshot(
                        conn,
                        remote_run_dir=remote.output_root,
                        artifact_dir=cache_dir,
                        plog_dir=plog_dir,
                        transfer_mode=transfer_mode,
                        enabled=collect_plog and supports_npu,
                    )
                    result.plog = plog_info
                result.status = "error"
                result.error_message = str(exc)
                result.duration = time.monotonic() - overall_start
                _cleanup_log_handler(log_handler)
                return result

        assert cmd_result is not None  # for type-checkers
        result.exit_code = cmd_result.exit_code
        result.stdout = cmd_result.stdout
        result.stderr = cmd_result.stderr
        if timed_out:
            result.status = "timeout"
        elif cmd_result.exit_code == 0:
            result.status = "success"
        else:
            result.status = "failed"

        # ── 6. Discover + download + parse outputs ─────────────────────
        try:
            output_dir = await find_latest_output_dir(
                conn, remote.output_root, operator_name
            )
        except SSHEngineError as exc:
            logger.warning("execute_cases: listdir failed: %s", exc)
            output_dir = None

        output_dir, stale_error = _select_fresh_output_dir(
            pre_run_output_dir,
            output_dir,
            explicit=req.cases_scope == _CASES_SCOPE_EXPLICIT,
        )
        if stale_error:
            logger.error("execute_cases: %s", stale_error)
            result.status = "error"
            result.error_message = stale_error

        result.remote_output_dir = output_dir

        if output_dir:
            remote_report_dir = f"{output_dir}/report"
            remote_log_path = f"{output_dir}/log/atk.log"

            local_log_path = cache_dir / "atk.log"
            remote_entries = await list_dir(
                conn, remote_report_dir, transfer_mode=transfer_mode
            )
            for entry in remote_entries:
                await download_file(
                    conn,
                    f"{remote_report_dir}/{entry}",
                    cache_dir / entry,
                    transfer_mode=transfer_mode,
                )
            await download_file(
                conn, remote_log_path, local_log_path,
                transfer_mode=transfer_mode,
            )

            report_data = parse_xlsx_report(cache_dir)
            result.task_report_data = report_data

            if req.cases_scope == _CASES_SCOPE_EXPLICIT:
                expected = _count_uploaded_cases(upload_cases_path)
                if expected is not None and report_data.record_count > expected:
                    logger.warning(
                        "execute_cases: 报告记录数 %d 多于本次上传的用例数 %d，"
                        "报告可能不属于本次运行（仅提示，不改状态）",
                        report_data.record_count,
                        expected,
                    )

            log_content = ""
            if local_log_path.exists():
                try:
                    log_content = local_log_path.read_text(
                        encoding="utf-8", errors="replace"
                    )
                    if len(log_content) > 200_000:
                        log_content = (
                            log_content[:200_000]
                            + "\n... [log truncated]"
                        )
                except Exception as exc:
                    logger.warning(
                        "execute_cases: failed to read atk.log: %s", exc
                    )
            result.log_content = log_content

            if req.cases_scope == _CASES_SCOPE_EXPLICIT and log_content:
                remote_cases_name = Path(remote.cases_path(operator_name)).name
                if remote_cases_name not in log_content:
                    logger.warning(
                        "execute_cases: atk.log 未提及本次上传的用例文件 %s，"
                        "无法从日志确认报告归属（仅提示）",
                        remote_cases_name,
                    )

            if report_data.parse_error:
                logger.warning(
                    "execute_cases: report parse error for %s: %s",
                    operator_name,
                    report_data.parse_error,
                )
            logger.info(
                "execute_cases: extracted %d records (%d passed / %d failed) for %s",
                report_data.record_count,
                report_data.passed,
                report_data.failed,
                operator_name,
            )
        else:
            logger.warning(
                "execute_cases: no output dir under %s for %s",
                remote.output_root,
                operator_name,
            )
            if not result.error_message:
                result.error_message = (
                    f"未找到 {operator_name}_ 前缀的输出目录 "
                    f"({remote.output_root})"
                )

        # ── 6.5 PLOG 快照（与 TTK 链一致，真实执行后必采一次） ───────
        if plog_info.get("status") == "not_attempted":
            plog_info = await collect_plog_snapshot(
                conn,
                remote_run_dir=output_dir or remote.output_root,
                artifact_dir=cache_dir,
                plog_dir=plog_dir,
                transfer_mode=transfer_mode,
                enabled=collect_plog and supports_npu,
            )
            result.plog = plog_info

        # ── 7. Final classification ────────────────────────────────────
        if (
            result.status == "failed"
            and not result.task_report_data.report_records
        ):
            if not result.error_message:
                result.error_message = (
                    f"atk 命令退出码={result.exit_code}, 且未解析出任何用例记录"
                )
            # If we never even found an output dir, treat it as engine error
            # so downstream consumers don't masquerade as business failure.
            if not output_dir:
                result.status = "error"

    finally:
        try:
            conn.close()
        except Exception:  # pragma: no cover — cleanup best effort
            pass

    result.duration = time.monotonic() - overall_start

    # Persist a sibling result.json so the per-run cache dir carries
    # everything an operator needs to inspect / replay without re-running.
    try:
        (cache_dir / "result.json").write_text(
            result.model_dump_json(indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:  # pragma: no cover — best effort
        logger.warning(
            "execute_cases: failed to write result.json: %s", exc
        )

    logger.info(
        "===== execute done: operator=%s status=%s passed=%d failed=%d duration=%.2fs =====",
        operator_name,
        result.status,
        result.task_report_data.passed,
        result.task_report_data.failed,
        result.duration,
    )
    _cleanup_log_handler(log_handler)
    return result


async def _execute_fusion(req: RunRequest) -> ExecutionResult:
    """Run the 4-step fusion flow for 通算融合 operators. Returns — never raises.

    Steps: ① CPU 标杆 (dist cpu/gloo) ② NPU 级联标杆 (dist npu_bm/hccl/is_bm)
    ③ dist_cpu→cpu_benchmark 改名 ④ 精度对比 (accuracy_load).  成败只看执行
    (atk exit + 路径门禁), 精度对比结果记入 ``comparison_result`` 不入成败.
    See scheme.html 3.4.2 / 3.4.3.
    """
    operator_name = _safe_operator(req.operator_name)
    result = ExecutionResult()
    result.execution_strategy = "fusion"
    overall_start = time.monotonic()

    # PLOG 采集配置前置解析：任何 _bail 路径也携带 plog 元信息。
    server_cfg = req.server_info if isinstance(req.server_info, dict) else {}
    supports_npu = _server_supports_npu(server_cfg)
    collect_plog, plog_dir = _resolve_plog_config(server_cfg)
    plog_info: dict[str, Any] = {
        "status": "not_applicable" if not supports_npu else "not_attempted",
        "remote_plog_dir": plog_dir,
    }
    result.plog = plog_info

    log_dir = req.iter_dir or _resolve_cache_dir(req, operator_name)
    log_handler = _setup_execution_log(log_dir)
    logger.info(
        "===== execute start: operator=%s run_id=%s mode=real strategy=fusion =====",
        operator_name,
        req.run_id,
    )

    def _bail(msg: str) -> ExecutionResult:
        result.status = "error"
        result.error_message = msg
        result.duration = time.monotonic() - overall_start
        _cleanup_log_handler(log_handler)
        return result

    # ── 0. Pre-flight: server fusion config + num ───────────────────
    server_error = validate_server_info(req.server_info)
    if server_error:
        return _bail(server_error)
    if not req.server_info.get("supports_fusion"):
        return _bail(
            "fusion 策略需要 servers.json 声明 supports_fusion=true；"
            "缺失时停止并提示用户补充配置，禁止静默回退"
        )
    fusion_devices = req.server_info.get("fusion_devices")
    if not (
        isinstance(fusion_devices, list)
        and len(fusion_devices) == 2
        and all(isinstance(d, int) and d >= 0 for d in fusion_devices)
    ):
        return _bail(
            "fusion 策略需要 servers.json 配置 fusion_devices "
            "(长度 2 非负整数数组 card_1, card_2)"
        )
    num = req.case_count
    if not num or num <= 0:
        return _bail("fusion 策略需要 --num (本次实际执行用例数) 透传 atk -e")

    endpoint = ServerEndpoint.from_server_row(req.server_info)
    cache_dir = _resolve_cache_dir(req, operator_name)
    remote = RemotePaths.from_server_info(
        req.server_info,
        suffix=req.remote_suffix,
        output_root=req.output_root_override,
    )
    transfer_mode = _resolve_transfer_mode(req.server_info)
    env_init = _resolve_env_init(req.env_init, req.server_info)

    logger.info(
        "execute_cases: operator=%s server=%s strategy=fusion devices=%s num=%s",
        operator_name,
        endpoint.host,
        fusion_devices,
        num,
    )

    # ── 1. Locate generate artifacts (real 不重生成) ─────────────────
    scoped_cases_path, select_error = await _resolve_iter_cases_for_server(req)
    if scoped_cases_path is None:
        logger.error(
            "execute_cases fusion: per-platform cases selection failed: %s",
            select_error,
        )
        return _bail(select_error or "无法选择产品用例文件")
    generator_work_dir = req.iter_dir or cache_dir
    stem = scoped_cases_path.stem
    expanded = generator_work_dir / f"{stem}_expanded.json"
    remote_stem = Path(remote.cases_path(operator_name)).stem
    executor_files = _resolve_generated_executors(generator_work_dir, stem)
    if not executor_files or not expanded.is_file():
        missing: list[str] = []
        if not executor_files:
            missing.append(f"{stem}_executor.py")
        if not expanded.is_file():
            missing.append(f"{stem}_expanded.json")
        return _bail(
            f"fusion real 模式缺少 generate 产物 {', '.join(missing)} "
            f"(iter_dir={generator_work_dir})"
        )
    cases_executor_local = executor_files[0]

    executor_errors = _executor_validation_errors(executor_files)
    if executor_errors:
        return _bail(
            "fusion real 模式执行前 executor 校验失败: "
            + "; ".join(executor_errors)
        )

    # ── 2. Connect + upload ──────────────────────────────────────────
    try:
        conn = await connect(endpoint, timeout=30.0)
    except SSHEngineError as exc:
        logger.exception(
            "execute_cases fusion: SSH connect failed for %s", operator_name
        )
        return _bail(f"SSH 连接失败: {exc}")

    phases: list[FusionPhase] = []
    out_t1: str | None = None
    out_t2: str | None = None
    comparison: ComparisonResult | None = None
    failed_phase: str | None = None
    failed_reason: str = ""
    last_exit: int | None = None

    try:
        try:
            await upload_file(
                conn,
                str(expanded),
                remote.cases_path(operator_name),
                transfer_mode=transfer_mode,
            )
            await upload_file(
                conn,
                str(cases_executor_local),
                remote.executor_path(operator_name),
                transfer_mode=transfer_mode,
            )
        except SSHEngineError as exc:
            logger.exception(
                "execute_cases fusion: upload failed for %s", operator_name
            )
            failed_phase = "upload"
            failed_reason = f"上传失败: {exc}"

        # ── Step 1: CPU 标杆 (dist + gloo) ───────────────────────────
        if failed_phase is None:
            cmd1 = _build_fusion_atk_command(
                "cpu_benchmark", operator_name, remote, fusion_devices, num, env_init
            )
            logger.info("[fusion step1 cpu_benchmark] command: %s", cmd1)
            t = time.monotonic()
            try:
                r1 = await run(conn, cmd1, timeout=req.atk_timeout)
            except SSHEngineError as exc:
                logger.exception(
                    "[fusion step1] atk run failed for %s", operator_name
                )
                phases.append(
                    FusionPhase(
                        phase="cpu_benchmark", command=cmd1, exit_code=None,
                        duration=time.monotonic() - t, output_dir=None,
                        dir_check_passed=False,
                    )
                )
                failed_phase = "cpu_benchmark"
                failed_reason = str(exc)
            else:
                last_exit = r1.exit_code
                logger.info(
                    "[fusion step1] exit=%d duration=%.2fs stderr_head=%s",
                    r1.exit_code, r1.duration, (r1.stderr or "")[:500],
                )
                out_t1 = await find_latest_output_dir(
                    conn, remote.output_root, operator_name
                )
                ok0 = (
                    await check_remote_dir_has_files(
                        conn, f"{out_t1}/output/dist_cpu/{remote_stem}/0/rank_0"
                    )
                    if out_t1
                    else False
                )
                ok1 = (
                    await check_remote_dir_has_files(
                        conn, f"{out_t1}/output/dist_cpu/{remote_stem}/0/rank_1"
                    )
                    if out_t1
                    else False
                )
                logger.info(
                    "[fusion step1] out_t1=%s dir_check rank_0=%s rank_1=%s",
                    out_t1, ok0, ok1,
                )
                phases.append(
                    FusionPhase(
                        phase="cpu_benchmark", command=cmd1, exit_code=r1.exit_code,
                        duration=time.monotonic() - t, output_dir=out_t1,
                        dir_check_passed=(ok0 and ok1),
                    )
                )
                if r1.exit_code != 0 or not out_t1 or not (ok0 and ok1):
                    failed_phase = "cpu_benchmark"
                    failed_reason = (
                        f"exit={r1.exit_code} out_t1={out_t1} "
                        f"rank_0={ok0} rank_1={ok1}"
                    )
                await _downlaod_fusion_logs(conn, out_t1, cache_dir, "cpu_benchmark", transfer_mode)

        # ── Step 2: NPU 级联标杆 (dist + hccl + is_bm) ──────────────
        if failed_phase is None:
            cmd2 = _build_fusion_atk_command(
                "npu_cascaded", operator_name, remote, fusion_devices, num, env_init
            )
            logger.info("[fusion step2 npu_cascaded] command: %s", cmd2)
            t = time.monotonic()
            try:
                r2 = await run(conn, cmd2, timeout=req.atk_timeout)
            except SSHEngineError as exc:
                logger.exception(
                    "[fusion step2] atk run failed for %s", operator_name
                )
                phases.append(
                    FusionPhase(
                        phase="npu_cascaded", command=cmd2, exit_code=None,
                        duration=time.monotonic() - t, output_dir=None,
                        dir_check_passed=False,
                    )
                )
                failed_phase = "npu_cascaded"
                failed_reason = str(exc)
            else:
                last_exit = r2.exit_code
                logger.info(
                    "[fusion step2] exit=%d duration=%.2fs stderr_head=%s",
                    r2.exit_code, r2.duration, (r2.stderr or "")[:500],
                )
                out_t2 = await find_latest_output_dir(
                    conn, remote.output_root, operator_name
                )
                ok0b = (
                    await check_remote_dir_has_files(
                        conn, f"{out_t2}/output/dist_npu_bm/{remote_stem}/0/rank_0"
                    )
                    if out_t2
                    else False
                )
                ok1b = (
                    await check_remote_dir_has_files(
                        conn, f"{out_t2}/output/dist_npu_bm/{remote_stem}/0/rank_1"
                    )
                    if out_t2
                    else False
                )
                logger.info(
                    "[fusion step2] out_t2=%s dir_check rank_0=%s rank_1=%s",
                    out_t2, ok0b, ok1b,
                )
                phases.append(
                    FusionPhase(
                        phase="npu_cascaded", command=cmd2, exit_code=r2.exit_code,
                        duration=time.monotonic() - t, output_dir=out_t2,
                        dir_check_passed=(ok0b and ok1b),
                    )
                )
                if r2.exit_code != 0 or not out_t2 or not (ok0b and ok1b):
                    failed_phase = "npu_cascaded"
                    failed_reason = (
                        f"exit={r2.exit_code} out_t2={out_t2} "
                        f"rank_0={ok0b} rank_1={ok1b}"
                    )
                await _downlaod_fusion_logs(conn, out_t2, cache_dir, "npu_cascaded", transfer_mode)

        # ── Step 3: rename dist_cpu → cpu_benchmark ─────────────────
        if failed_phase is None and out_t1:
            src = f"{out_t1}/output/dist_cpu"
            dst = f"{out_t1}/output/cpu_benchmark"
            logger.info("[fusion step3 rename] command: mv %s %s", src, dst)
            t = time.monotonic()
            try:
                r3 = await move_remote(conn, src, dst, timeout=60.0)
            except SSHEngineError as exc:
                logger.exception("[fusion step3] rename failed: %s", exc)
                phases.append(
                    FusionPhase(
                        phase="rename", command=f"mv {src} {dst}", exit_code=None,
                        duration=time.monotonic() - t, output_dir=None,
                        dir_check_passed=None,
                    )
                )
                failed_phase = "rename"
                failed_reason = str(exc)
            else:
                logger.info("[fusion step3] exit=%d", r3.exit_code)
                phases.append(
                    FusionPhase(
                        phase="rename", command=f"mv {src} {dst}", exit_code=r3.exit_code,
                        duration=time.monotonic() - t, output_dir=None,
                        dir_check_passed=None,
                    )
                )
                if r3.exit_code != 0:
                    failed_phase = "rename"
                    failed_reason = f"mv exit={r3.exit_code}"

        # ── Step 4: 精度对比 (accuracy_load) — 记录性, 不入成败 ──────
        # atk 客户端在任务完成后因 celery 结果后端 sqlite 损坏
        # (UNIQUE constraint failed: celery_taskmeta.task_id) 不退出,
        # 阻塞 `await run` 至 SSH 超时 (1800s)。atk 任务本身在 ~40s 内
        # 成功完成并写出 out_t2/report/*.xlsx。故改为: 后台启动 atk
        # 命令 (子 shell 继承 conda 函数, disown 续活), 轮询 xlsx 出现
        # 即解析, 不阻塞在挂死的客户端上。step4 记录性: 超时/无 xlsx
        # 只置 comparison=None, 不设 failed_phase, 不阻断 step1~3 成功。
        if failed_phase is None and out_t2:
            cmd4 = _build_fusion_atk_command(
                "accuracy_load", operator_name, remote, fusion_devices, num,
                env_init,
                out_path_t2=f"{out_t1}/output" if out_t1 else None,
                out_path_t1=f"{out_t2}/output",
            )
            logger.info("[fusion step4 accuracy_load] command: %s", cmd4)
            t = time.monotonic()
            bg_log = f"/data/atk-space/runs/step4_{operator_name}.fg.log"
            # `( cmd4 )` 子 shell 继承父 shell 的 conda 函数; `& disown`
            # 让后台任务脱离作业表, 父 shell 退出时不发 SIGHUP。
            bg_cmd = (
                f"( {cmd4} ) > {bg_log} 2>&1 & disown; echo STEP4_LAUNCHED"
            )
            try:
                bg_res = await run(conn, bg_cmd, timeout=30.0)
                logger.info(
                    "[fusion step4] background launched: %s",
                    (bg_res.stdout or "")[:200],
                )
            except SSHEngineError as exc:
                logger.warning(
                    "[fusion step4] background launch failed: %s", exc
                )
            # 轮询 out_t2/report 的 xlsx (atk 任务完成标志)
            remote_report_dir = f"{out_t2}/report"
            xlsx_name: str | None = None
            deadline = time.monotonic() + req.atk_timeout
            while time.monotonic() < deadline:
                await asyncio.sleep(15)
                try:
                    entries = await list_dir(
                        conn, remote_report_dir, transfer_mode=transfer_mode
                    )
                except Exception:
                    entries = []
                for entry in entries:
                    name = entry.rsplit("/", 1)[-1] if "/" in entry else entry
                    if name.lower().endswith(".xlsx"):
                        xlsx_name = name
                        break
                if xlsx_name:
                    break
            phases.append(
                FusionPhase(
                    phase="accuracy_load", command=cmd4, exit_code=None,
                    duration=time.monotonic() - t, output_dir=out_t2,
                    dir_check_passed=None,
                )
            )
            logger.info(
                "[fusion step4] poll done in %.1fs xlsx=%s",
                time.monotonic() - t, xlsx_name,
            )
            # 解析精度对比 (记录性, 不入成败)
            try:
                local_report_dir = cache_dir / "fusion_accuracy_load_report"
                local_report_dir.mkdir(parents=True, exist_ok=True)
                if xlsx_name:
                    await download_file(
                        conn,
                        f"{remote_report_dir}/{xlsx_name}",
                        local_report_dir / xlsx_name,
                        transfer_mode=transfer_mode,
                    )
                comparison = parse_fusion_comparison(
                    local_report_dir,
                    thresholds=_load_fusion_thresholds(operator_name),
                )
            except Exception as exc:
                logger.warning(
                    "[fusion step4] comparison parse failed (non-fatal): %s",
                    exc,
                )
                comparison = None

        # ── PLOG 快照（与 TTK 链一致，NPU phase 执行后必采一次） ───────
        if plog_info.get("status") == "not_attempted":
            plog_info = await collect_plog_snapshot(
                conn,
                remote_run_dir=out_t2 or out_t1 or remote.output_root,
                artifact_dir=cache_dir,
                plog_dir=plog_dir,
                transfer_mode=transfer_mode,
                enabled=collect_plog and supports_npu,
            )
            result.plog = plog_info
    finally:
        try:
            conn.close()
        except Exception:  # pragma: no cover — cleanup best effort
            pass

    # ── Assemble result (成败只看执行) ──────────────────────────────
    result.fusion_phases = phases
    result.comparison_result = comparison
    result.exit_code = last_exit
    result.remote_output_dir = out_t2 or out_t1
    result.duration = time.monotonic() - overall_start
    if failed_phase:
        result.status = "failed"
        result.error_message = (
            f"fusion step failed: {failed_phase} ({failed_reason})"
        )
        result.task_report_data.passed = 0
        result.task_report_data.failed = num
        result.task_report_data.record_count = num
    else:
        result.status = "success"
        result.task_report_data.passed = num
        result.task_report_data.failed = 0
        result.task_report_data.record_count = num

    try:
        (cache_dir / "result.json").write_text(
            result.model_dump_json(indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception as exc:  # pragma: no cover — best effort
        logger.warning(
            "execute_cases fusion: failed to write result.json: %s", exc
        )

    logger.info(
        "===== execute done: operator=%s strategy=fusion status=%s "
        "passed=%d failed=%d duration=%.2fs =====",
        operator_name,
        result.status,
        result.task_report_data.passed,
        result.task_report_data.failed,
        result.duration,
    )
    _cleanup_log_handler(log_handler)
    return result


# ── Public API ─────────────────────────────────────────────────────────────


def _mock_execute(cases: list[dict[str, Any]], fail_every: int) -> ExecutionResult:
    """Deterministic local mock — same contract as the CLI's mock mode."""
    records = []
    for index, case in enumerate(cases, start=1):
        failed = fail_every > 0 and index % fail_every == 0
        records.append(
            {
                "id": str(case.get("id") if isinstance(case, dict) else index),
                "run_result": "fail" if failed else "pass",
                "failure_reason": (
                    "MOCK_CONSTRAINT_MISMATCH: deterministic diagnostic failure"
                    if failed
                    else ""
                ),
                "case_json": case,
            }
        )
    passed = sum(item["run_result"] == "pass" for item in records)
    failed = len(records) - passed
    result = ExecutionResult(status="success" if failed == 0 else "failed")
    result.task_report_data.record_count = len(records)
    result.task_report_data.passed = passed
    result.task_report_data.failed = failed
    payload_records: list = []
    from .models import ReportRecord

    for item in records:
        payload_records.append(
            ReportRecord(
                id=item["id"],
                run_result=item["run_result"],
                failure_reason=item["failure_reason"],
                case_json=item["case_json"],
            )
        )
    result.task_report_data.report_records = payload_records
    return result


def run_cases(
    mode: str,
    cases: list[dict[str, Any]],
    *,
    request: RunRequest | None = None,
    fail_every: int = 3,
) -> dict[str, Any]:
    """Drive mock or real mode and return the flat ``execution_result.json``.

    Parameters
    ----------
    mode:
        ``"mock"`` runs deterministic local data; ``"real"`` requires
        :class:`RunRequest` and opens an SSH connection.
    cases:
        The case list (a Python object, not a path).  Used by mock mode;
        real mode reads from ``request.cases_path``.
    request:
        Required for ``mode=="real"``.
    fail_every:
        Mock only — every Nth case is marked fail for round-trip testing.

    Returns
    -------
    dict
        Conforming to the project-wide artifact contract — keys include
        ``status``, ``mode``, ``passed``, ``failed``, ``total``, ``records``,
        ``engine_error``.  Validation runs ``scripts/validate_artifacts.py
        execution <output>`` against this payload.
    """
    if mode == "mock":
        result = _mock_execute(cases, fail_every=fail_every)
        payload = result.to_flat()
        payload["mode"] = "mock"
        return payload

    if mode not in ("real", "generate"):
        return {
            "status": "error",
            "mode": mode,
            "passed": 0,
            "failed": 0,
            "total": 0,
            "records": [],
            "engine_error": f"未知执行模式: {mode!r}; 仅支持 mock / real / generate。",
        }

    if request is None:
        return {
            "status": "error",
            "mode": mode,
            "passed": 0,
            "failed": 0,
            "total": 0,
            "records": [],
            "engine_error": (
                "real/generate 模式必须通过 RunRequest 提供 "
                "cases_path 和 server_info。"
            ),
        }

    scope_error = validate_request_scope(request)
    if scope_error:
        return {
            "status": "error",
            "mode": mode,
            "passed": 0,
            "failed": 0,
            "total": 0,
            "records": [],
            "engine_error": scope_error,
        }

    if mode == "generate":
        try:
            result = asyncio.run(_execute_generate(request))
        except Exception as exc:
            logger.exception("execute_cases: generate crashed")
            return {
                "status": "error",
                "mode": "generate",
                "passed": 0,
                "failed": 0,
                "total": 0,
                "records": [],
                "engine_error": f"generate 捕获未处理异常: {exc}",
            }
        payload = result.to_flat()
        payload["mode"] = "generate"
        return payload

    try:
        if request.execution_strategy == "fusion":
            result = asyncio.run(_execute_fusion(request))
        else:
            result = asyncio.run(_execute_real(request))
    except Exception as exc:
        logger.exception("execute_cases: unexpected exception")
        return {
            "status": "error",
            "mode": "real",
            "passed": 0,
            "failed": 0,
            "total": 0,
            "records": [],
            "engine_error": f"execute_cases 捕获未处理异常: {exc}",
        }
    return result.to_flat()


# ── Convenience helper for scripts/execute_cases.py ────────────────────────


def load_cases_payload(cases_path: Path) -> list[dict[str, Any]]:
    """Read & minimal-validate a cases.json file.

    Raises ``SystemExit`` (so the CLI script exits cleanly with a user-
    facing message) on missing/empty/malformed input.  Mirrors the
    pre-existing behavior in :mod:`scripts.execute_cases`.
    """
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise SystemExit("cases must be a non-empty JSON array")
    return payload


__all__ = [
    "RemotePaths",
    "RunRequest",
    "load_cases_payload",
    "run_cases",
    "validate_server_info",
]
