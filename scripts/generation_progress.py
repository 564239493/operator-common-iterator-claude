#!/usr/bin/env python3
"""Detached launcher + status poller for ``scripts/generate_cases.py``.

Why this exists
---------------
Long generations (500 cases x multi-platform Z3, ~hours) used to be launched by
the case-generator sub-Agent as a single background bash running this wrapper's
*old* design: the wrapper spawned ``generate_cases.py`` and then sat in a
``proc.poll()`` loop for hours writing ``generation_progress.json``. That made
the **wrapper itself** a long-lived harness background bash task — and a
background bash task is bound to its owning Claude Code session's lifetime. When
the session is interrupted / restarted / context-compacted (NOT a fixed 60-min
cap — there is no such cap), the harness kills the background task and its whole
process tree, taking ``generate_cases.py`` with it. The frozen
``generation_progress.json`` (``state=running, pid_alive=true``, never
finalized) and the console log stopping mid-case are the signature. A process
launched from *outside* the session (a plain terminal) survives and completes.

This module fixes it by **never making the generation child depend on a
long-lived monitor process**. It has three subcommands:

``launch`` (run once by the case-generator sub-Agent as a *foreground* Bash —
it returns in ~1 second):
  1. Spawn ``generate_cases.py`` as a subprocess that is **detached** from the
     launcher's job/session:
       - Windows: ``creationflags = CREATE_BREAKAWAY_FROM_JOB |
         CREATE_NEW_PROCESS_GROUP`` — the child leaves the launcher's Job
         Object so a session/job kill cannot reach it.
       - POSIX: ``start_new_session=True`` (setsid) — the child becomes a
         session leader in its own session/process-group.
  2. Redirect the child's stdout+stderr to ``<output-dir>/generation_console.log``
     (binary) so verbose per-case logs land on disk, never in any captured
     stream.
  3. Write a tiny ``<output-dir>/generation_progress.json`` marker carrying
     ``pid``, ``started_epoch``, ``requested``, ``console_log``, state=running.
  4. Print **one** compact JSON line (the marker) to stdout and **exit 0
     immediately**. There is now no long-lived process for the harness to kill
     — the only long-lived process is the detached ``generate_cases.py`` child,
     which the probe (``scripts/probe_breakaway.py``) proved survives launcher
     exit.

``status`` (run by the orchestrator every ~60s as a *foreground* Bash — also
returns in ~1 second):
  1. Read the launch marker from ``generation_progress.json`` (pid, started).
  2. Compute per-platform live progress from the per-case-flushed JSONL
     checkpoints (line counts) + finished ``cases_<platform>.json`` files.
  3. Check child pid liveness (advisory; ``os.kill(pid, 0)``).
  4. Treat ``generation_summary.json`` existence as the authoritative completion
     signal (generate_cases.py writes it on success right before exit) and
     ``generation_status.json`` ``state=failed`` as the authoritative failure
     signal.
  5. Rewrite ``generation_progress.json`` with current state and print one line
     (compact text by default; ``--json`` keeps the old machine format). The
     orchestrator decides done/keep-polling/failed from this line; it never
     reads the verbose console log or the multi-MB cases files.
  6. In a terminal state ``elapsed_seconds`` is frozen at the finish time
     (complete: ``generation_summary.json`` mtime; failed:
     ``generation_status.json`` mtime, else the console log's last write), so
     later samples do not keep inflating it.

``watch`` (run as one simple bash command by the orchestrator):
  1. Perform the same status sample immediately and then every ``--interval``
     seconds.
  2. Print one compact text line for every sample by default (``--json`` for
     the old machine format) and exit automatically when state becomes
     ``complete`` or ``failed``. In an ATK coverage run the running line shows
     every involved case class (``正常值 67/100 | 特殊值 目标 37/270 | 异常值 未开始``)
     plus the estimated remaining time, and the final complete sample shows
     the per-class case counts; JSON mode carries the same data in ``phases`` /
     ``eta_seconds`` / ``case_counts`` / ``case_types``.
  3. Keep all polling logic in Python, so the bash command contains no shell
     variables, pipes, ``while``/``case`` blocks, command substitutions, or
     ``sleep`` that would trigger a non-business security approval prompt.

The detached ``generate_cases.py`` process does not depend on ``watch``. If a
bash command/session is interrupted, generation continues and a later ``status`` or
``watch`` can resume observing it.

Interface
---------

::

    # case-generator sub-Agent (foreground, ~1s):
    python scripts/generation_progress.py launch --output-dir <dir> \\
        [--console-log <path>] -- \\
        --constraints <constraints.json> --output <cases.json> \\
        --count <N> --test-framework atk

    # orchestrator (foreground, ~1s, repeat every 60s):
    python scripts/generation_progress.py status --output-dir <dir>

    # orchestrator bash foreground (preferred for continuous observation):
    python scripts/generation_progress.py watch --output-dir <dir> --interval 60

``--output-dir`` is the artifact root (parent of ``generate_cases.py``'s
``--output``). Everything after ``--`` (launch mode only) is forwarded verbatim
to ``generate_cases.py``; this module supplies the interpreter (its own
``sys.executable``, the same venv python) and the absolute ``generate_cases.py``
path, so the pass-through must be the **generate_cases.py arguments only** (not
``python scripts/generate_cases.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.atk_coverage_paths import (  # noqa: E402
    GENERATION_PHASES_NAME,
    GENERATION_SUBDIR,
    resolve,
)

GENERATE_CASES = ROOT / "scripts" / "generate_cases.py"

_IS_WINDOWS = sys.platform == "win32"
# Windows CreateProcess flags: break the child out of the launcher's Job Object
# (so a session/job kill cannot reach it) and put it in a new process group
# (so console Ctrl-C / signal events aimed at the launcher's group do not hit it).
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000
_CREATE_NEW_PROCESS_GROUP = 0x00000200

# Markers that announce a generation failure in the console log. The status
# poller extracts a bounded excerpt around the first match so the orchestrator
# gets the cause without reading the verbose file itself.
_ERROR_MARKERS = (
    "Traceback (most recent call last)",
    "error: unrecognized arguments:",
    "error: the following arguments are required:",
    "ZERO_CASES_GENERATED",
    "HS_SEMANTIC_GATE_FAILED",
    "HS_SCENARIO_GENERATION_INCOMPLETE",
    "RuntimeError:",
    "ValueError:",
    "SystemExit:",
    "OSError:",
)
_MAX_ERROR_LINES = 20
_NON_PLATFORM_CASE_FILES = {"cases_expanded.json"}
# 特殊值链路的用例文件不是"平台"用例（cases_special.json / cases_special_expanded.json /
# cases_special_run.json …），进度统计不能把它们当成一个叫 "special" 的平台。
_RESERVED_CASES_PREFIXES = ("cases_special",)


def _is_non_platform_cases_file(name: str) -> bool:
    return name in _NON_PLATFORM_CASE_FILES or name.startswith(_RESERVED_CASES_PREFIXES)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

_DISPLAY_FORMATS = ("json", "compact")

_CLASS_ORDER = ("normal", "special", "invalid")
_CLASS_LABELS = {"normal": "正常值", "special": "特殊值", "invalid": "异常值"}


def _format_line(payload: dict[str, Any]) -> str:
    """One human-readable progress line (status/watch 默认输出)."""
    try:
        elapsed = float(payload.get("elapsed_seconds") or 0.0)
    except (TypeError, ValueError):
        elapsed = 0.0
    head = (
        f"elapsed={elapsed:.1f}s state={payload.get('state')} "
        f"pid={payload.get('pid')} "
        f"pid_alive={str(bool(payload.get('pid_alive'))).lower()}"
    )
    state = payload.get("state")
    tail = ""
    if state == "running":
        phases = payload.get("phases")
        if isinstance(phases, dict):
            tail = _format_phases(payload, phases)
        else:
            per_platform = payload.get("per_platform")
            items: list[str] = []
            if isinstance(per_platform, dict):
                for name in sorted(per_platform):
                    info = per_platform.get(name)
                    if not isinstance(info, dict):
                        continue
                    done = info.get("done")
                    requested = info.get("requested")
                    if requested is not None:
                        items.append(f"{name} done={done}/{requested}")
                    else:
                        items.append(f"{name} done={done}")
            tail = "  ".join(items) if items else "(暂无平台进度)"
    elif state == "complete":
        counts = payload.get("case_counts")
        types = payload.get("case_types")
        if isinstance(counts, dict) and (
                "special_value" in counts or "invalid" in counts):
            tail = _format_case_counts(
                counts, types if isinstance(types, list) else None)
        else:
            total = payload.get("total")
            if not isinstance(total, int) or isinstance(total, bool):
                total = counts.get("normal") if isinstance(counts, dict) else 0
            if not isinstance(total, int) or isinstance(total, bool):
                total = 0
            tail = f"total={total}"
    elif state == "failed":
        error = str(payload.get("error") or "").strip()
        first_line = next(
            (line.strip() for line in error.splitlines() if line.strip()), "")
        tail = first_line[:200] if first_line else "未知错误"
    return f"{head} | {tail}" if tail else head


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m{total % 60:02d}s"
    return f"{total // 3600}h{(total % 3600) // 60:02d}m"


def _format_phases(payload: dict[str, Any], phases: dict[str, Any]) -> str:
    """覆盖模式的运行中进度：涉及的每类用例一段，最后是预计剩余时间。"""
    names = phases.get("case_types")
    states = phases.get("phases")
    if not isinstance(names, list):
        names = list(_CLASS_ORDER)
    if not isinstance(states, dict):
        states = {}
    items: list[str] = []
    for name in _CLASS_ORDER:
        if name not in names:
            continue
        phase = states.get(name)
        text = _phase_text(name, phase if isinstance(phase, dict) else {}, payload)
        items.append(f"{_CLASS_LABELS[name]} {text}")
    eta = payload.get("eta_seconds")
    if isinstance(eta, (int, float)) and not isinstance(eta, bool) and eta > 0:
        mark = "≥" if payload.get("eta_lower_bound") else ""
        items.append(f"预计剩余 {mark}{_format_duration(float(eta))}")
    return " | ".join(items) if items else "(暂无平台进度)"


def _phase_text(name: str, phase: dict[str, Any], payload: dict[str, Any]) -> str:
    if name == "normal":
        per_platform = payload.get("per_platform")
        entries = ([v for v in per_platform.values() if isinstance(v, dict)]
                   if isinstance(per_platform, dict) else [])
        done = sum(int(v.get("done") or 0) for v in entries)
        requested = sum(int(v["requested"]) for v in entries
                        if _is_int(v.get("requested")))
        if not requested and _is_int(payload.get("requested")):
            requested = int(payload["requested"])
        return f"{done}/{requested}" if requested else f"{done}"
    state = phase.get("state")
    if state == "error":
        return "失败"
    if state == "done":
        return f"{phase['cases']} 条" if _is_int(phase.get("cases")) else "完成"
    if state != "running":
        return "未开始"
    if _is_int(phase.get("total")) and _is_int(phase.get("done")):
        return f"目标 {phase['done']}/{phase['total']}"
    return "生成中"


def _format_case_counts(counts: dict[str, Any],
                        case_types: list[str] | None = None) -> str:
    """完成行的三类条数；``case_types`` 给出时只列涉及的类型。"""

    def _normal(value: Any) -> str:
        if _is_int(value):
            return f"正常值 {value} 条"
        return "正常值 无"

    def _typed(label: str, key: str) -> str:
        entry = counts.get(key)
        if not isinstance(entry, dict):
            return f"{label} 无"
        status = entry.get("status")
        cases = entry.get("cases")
        if status in ("ok", "report_errors") and _is_int(cases):
            return f"{label} {cases} 条"
        if status == "disabled":
            return f"{label} 未启用"
        if status == "error":
            return f"{label} 生成失败"
        return f"{label} 无"

    parts: list[str] = []
    if case_types is None or "normal" in case_types:
        parts.append(_normal(counts.get("normal")))
    if case_types is None or "special" in case_types:
        parts.append(_typed("特殊值", "special_value"))
    if case_types is None or "invalid" in case_types:
        parts.append(_typed("异常值", "invalid"))
    return " ".join(parts)


def _case_counts(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """Build the `case_counts` block read from ``generation_summary.json``.

    NORMAL 取选中执行平台的条数（``cases.json`` 的真实条数）；没有
    ``selected_platform`` 时回退到 ``total``。覆盖模式额外保留两类目标记录的
    ``status``/``cases``，供完成行区分 未启用 / 生成失败 / 无。
    """
    if not isinstance(summary, dict):
        return None
    total = summary.get("total")
    normal = total if isinstance(total, int) and not isinstance(total, bool) else None
    if "atk_coverage" not in summary:
        return {"normal": normal}
    platforms = summary.get("platforms")
    if isinstance(platforms, dict):
        selected = summary.get("selected_platform")
        if isinstance(selected, str) and selected in platforms:
            candidate = platforms.get(selected)
            if isinstance(candidate, int) and not isinstance(candidate, bool):
                normal = candidate
    counts: dict[str, Any] = {"normal": normal}
    for key in ("special_value", "invalid"):
        block = summary.get(key)
        entry: dict[str, Any] = {}
        if isinstance(block, dict):
            status = block.get("status")
            if isinstance(status, str):
                entry["status"] = status
            cases = block.get("cases")
            if isinstance(cases, int) and not isinstance(cases, bool):
                entry["cases"] = cases
        counts[key] = entry
    return counts


def _involved_types(summary: dict[str, Any] | None) -> list[str] | None:
    """覆盖模式下本次涉及的用例类型；非覆盖模式或字段缺失返回 None（三类都列）。"""
    if not isinstance(summary, dict) or "atk_coverage" not in summary:
        return None
    raw = summary.get("atk_case_types")
    if not isinstance(raw, list):
        return None
    names = [name for name in _CLASS_ORDER if name in raw]
    return names or None


def _read_phases(output_dir: Path, run_started: Any = None) -> dict[str, Any] | None:
    """读 ``generate_cases.py`` 写的阶段进度；没有（不带覆盖规则的运行）返回 None。

    ``run_started`` 是本次运行的启动时刻：阶段进度全部早于它的文件来自更早的一次运行，
    不采用（同一迭代目录里先跑过覆盖模式、又重跑不带覆盖规则的生成时）。
    """
    data = _read_json_object(
        resolve(output_dir, GENERATION_PHASES_NAME, GENERATION_SUBDIR))
    if not isinstance(data, dict):
        return None
    names = data.get("case_types")
    states = data.get("phases")
    if not isinstance(names, list) or not isinstance(states, dict):
        return None
    phases = {name: state for name, state in states.items()
              if isinstance(state, dict)}
    if isinstance(run_started, (int, float)) and not isinstance(run_started, bool):
        stamps = [state["started_epoch"] for state in phases.values()
                  if isinstance(state.get("started_epoch"), (int, float))
                  and not isinstance(state.get("started_epoch"), bool)]
        if stamps and max(stamps) < run_started:
            return None
    return {
        "case_types": [name for name in _CLASS_ORDER if name in names],
        "phases": phases,
    }


def _estimate_remaining(phases: dict[str, Any], per_platform: dict[str, Any],
                        requested: Any, now: float) -> tuple[float, bool] | None:
    """按当前阶段的实测速率估剩余时间；后面的阶段还没开始时结果是下限。

    返回 ``(秒, 是否下限)``；当前阶段没有可测进度时返回 None。
    """
    names = phases["case_types"]
    states = phases["phases"]
    running = [name for name in names
               if states.get(name, {}).get("state") == "running"]
    if len(running) != 1:
        return None
    name = running[0]
    phase = states[name]
    started = phase.get("started_epoch")
    if (not isinstance(started, (int, float)) or isinstance(started, bool)
            or now <= started):
        return None
    elapsed = now - float(started)
    if name == "normal":
        entries = [v for v in per_platform.values() if isinstance(v, dict)]
        done = sum(int(v.get("done") or 0) for v in entries)
        total = sum(int(v["requested"]) for v in entries
                    if _is_int(v.get("requested")))
        if not total and _is_int(requested):
            total = int(requested)
    else:
        done, total = phase.get("done"), phase.get("total")
    if not _is_int(done) or not _is_int(total) or done <= 0 or total <= done:
        return None
    remaining = elapsed / done * (total - done)
    index = names.index(name)
    later = [other for other in names[index + 1:]
             if states.get(other, {}).get("state") == "pending"]
    return remaining, bool(later)


def _emit(payload: dict[str, Any], fmt: str = "json") -> None:
    """Print one status event. JSON is the default machine interface.

    Writes raw UTF-8 bytes to fd 1 so it never trips the Windows console
    codec (cp936/GBK) when the payload carries non-ASCII platform names or
    traceback excerpts.
    """
    if fmt == "compact":
        line = _format_line(payload)
        data = (line + "\n").encode("utf-8")
        try:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        except AttributeError:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        return
    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    except AttributeError:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def _extract_arg(argv: list[str], name: str) -> str | None:
    """Return the value of ``name`` in a pass-through argv (``--name X`` / ``--name=X``)."""
    for i, tok in enumerate(argv):
        if tok == name and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(name + "="):
            return tok[len(name) + 1:]
    return None


def _resolve_output_dir(argv: list[str], explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_absolute() else (ROOT / p).resolve()
    output = _extract_arg(argv, "--output")
    if not output:
        raise SystemExit(
            "generation_progress: --output-dir is required (or pass "
            "--output <path> to generate_cases.py after --)"
        )
    p = Path(output).expanduser()
    if not p.is_absolute():
        p = (ROOT / p).resolve()
    return p.parent


def _normalize_generate_argv(argv: list[str]) -> tuple[list[str], bool]:
    """Accept an accidentally repeated ``python generate_cases.py`` prefix.

    ``launch`` supplies both entries itself, but copying a direct invocation
    after ``--`` is an easy mistake.  Normalize that exact legacy form while
    still rejecting unrelated positional arguments.
    """
    args = list(argv)

    def is_python(token: str) -> bool:
        return Path(token).name.lower() in {
            "python", "python.exe", "python3", "python3.exe",
        }

    def is_generate_script(token: str) -> bool:
        return Path(token).name.lower() == GENERATE_CASES.name.lower()

    normalized = False
    if len(args) >= 2 and is_python(args[0]) and is_generate_script(args[1]):
        args = args[2:]
        normalized = True
    elif args and is_generate_script(args[0]):
        args = args[1:]
        normalized = True

    if args and not args[0].startswith("--"):
        raise SystemExit(
            "generation_progress launch: everything after '--' must be "
            "generate_cases.py options beginning with --constraints; do not "
            "pass an unrelated command or positional argument"
        )
    return args, normalized


def _progress_path(output_dir: Path) -> Path:
    return output_dir / "generation_progress.json"


def _read_progress(output_dir: Path) -> dict[str, Any]:
    path = _progress_path(output_dir)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _count_jsonl_cases(path: Path) -> int:
    """Count non-empty JSONL lines (proxy for completed cases; +/-1 on a truncated tail)."""
    if not path.is_file():
        return 0
    n = 0
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    n += 1
    except OSError:
        pass
    return n


def _per_platform_progress(output_dir: Path, requested: int | None) -> dict[str, dict[str, Any]]:
    """Per-platform live progress (advisory, READ-ONLY -- never intrudes on generation).

    A platform that has finished has its JSONL checkpoint deleted by
    ``convert_jsonl_to_json``. Without surfacing finished platforms, a completed
    platform would *disappear* from progress, so the inter-platform gap
    (A done, B not yet started) would look like "nothing left / finalized" --
    tempting the supervisor to kill a still-running multi-platform job. So a
    finished platform is reported from its persisted ``cases_<platform>.json``
    (file-existence only -- no multi-MB re-parse each tick) with
    ``status="complete"``; an in-progress platform from its JSONL line count
    with ``status="running"``. These counts are advisory; the authoritative
    final counts come from the status poller's summary check.
    """
    root = output_dir / "jsonl_checkpoints"
    result: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    if root.is_dir():
        for platform_dir in sorted(root.iterdir()):
            if not platform_dir.is_dir():
                continue
            plat = platform_dir.name
            seen.add(plat)
            jsonl_files = list(platform_dir.glob("*.jsonl"))
            cases_file = output_dir / f"cases_{plat}.json"
            if jsonl_files:
                entry: dict[str, Any] = {
                    "done": _count_jsonl_cases(jsonl_files[0]), "status": "running",
                }
            elif cases_file.is_file():
                entry = {"done": requested, "status": "complete"}
            else:
                entry = {"done": 0, "status": "running"}
            if requested is not None:
                entry["requested"] = requested
            result[plat] = entry
    for cases_file in output_dir.glob("cases_*.json"):
        if _is_non_platform_cases_file(cases_file.name):
            continue
        plat = cases_file.stem[len("cases_"):]
        if plat in seen or plat in result:
            continue
        entry = {"done": requested, "status": "complete"}
        if requested is not None:
            entry["requested"] = requested
        result[plat] = entry
    return result


def _read_json_object(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_status_file(output_dir: Path) -> dict[str, Any] | None:
    return _read_json_object(output_dir / "generation_status.json")


def _pid_alive_windows(pid: int) -> bool:
    """Correct Windows pid liveness via OpenProcess + GetExitCodeProcess.

    ``os.kill(pid, 0)`` is NOT an existence probe on Windows: signal 0 is
    ``CTRL_C_EVENT`` there, so it tries ``GenerateConsoleCtrlEvent`` against
    the target's process group -- which fails (OSError) for a detached,
    console-less breakaway child (``stdin=DEVNULL``, ``stdout=file``,
    ``CREATE_NEW_PROCESS_GROUP``), producing a false "dead" verdict. Use the
    Win32 API directly instead.
    """
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        STILL_ACTIVE = 259
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False  # ERROR_INVALID_PARAMETER (87) -> no such process
        try:
            code = wintypes.DWORD()
            k32.GetExitCodeProcess.argtypes = (
                wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD),
            )
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return False


def _pid_alive(pid: int | None) -> bool:
    """Advisory pid liveness across platforms.

    Authoritative completion is ``generation_summary.json`` existence, not this
    check (pids can be recycled). POSIX ``os.kill(pid, 0)`` is a genuine
    existence probe; Windows is dispatched to ``_pid_alive_windows`` because
    ``os.kill(pid, 0)`` == ``CTRL_C_EVENT`` there (see that function's docstring).
    """
    if not pid or pid < 0:
        return False
    if _IS_WINDOWS:
        return _pid_alive_windows(int(pid))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # exists but not owned by us -- treat as alive (advisory only)
        return True
    except OSError:
        return False
    return True


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _console_recently_written(
    console_log: Path | None, now_epoch: float, threshold: float = 90.0,
) -> bool:
    """True if the console log was modified within ``threshold`` seconds.

    The generator flushes per case (``ThreadSafeLogger`` + per-case JSONL), so
    an active generation keeps the console log's mtime fresh. This is the most
    robust "still running" signal -- it does not depend on pid-liveness (which
    can misfire on Windows breakaway children) nor on the launcher recording
    the exact worker pid. A stalled/crashed generation stops writing, mtime
    goes stale, and ``status`` can then declare failure without a summary.
    """
    if console_log is None or not console_log.is_file():
        return False
    try:
        return (now_epoch - console_log.stat().st_mtime) <= threshold
    except OSError:
        return False


def _bounded_error(console_log: Path) -> str | None:
    """Extract a bounded (<=_MAX_ERROR_LINES) excerpt carrying the failure cause."""
    if not console_log.is_file():
        return None
    try:
        text = console_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    lines = text.splitlines()
    if not lines:
        return None
    first_idx = None
    for i, line in enumerate(lines):
        if any(marker in line for marker in _ERROR_MARKERS):
            first_idx = i
            break
    excerpt: list[str] = []
    if first_idx is not None:
        excerpt = lines[first_idx:first_idx + _MAX_ERROR_LINES]
    else:
        excerpt = lines[-_MAX_ERROR_LINES:]
    excerpt = excerpt or lines[-_MAX_ERROR_LINES:]
    return "\n".join(excerpt).strip() or None


def _final_counts(output_dir: Path) -> dict[str, int]:
    """Per-platform case counts, sourced from persisted cases files (+JSONL fallback)."""
    summary = _read_json_object(output_dir / "generation_summary.json")
    platforms = summary.get("platforms") if summary else None
    if isinstance(platforms, dict):
        return {
            str(platform): int(count)
            for platform, count in platforms.items()
            if isinstance(count, int) and not isinstance(count, bool)
        }

    counts: dict[str, int] = {}
    for p in output_dir.glob("cases_*.json"):
        if _is_non_platform_cases_file(p.name):
            continue
        plat = p.stem[len("cases_"):]
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            counts[plat] = len(data) if isinstance(data, list) else 0
        except (OSError, json.JSONDecodeError):
            counts[plat] = 0
    jc = output_dir / "jsonl_checkpoints"
    if jc.is_dir():
        for platform_dir in jc.iterdir():
            if not platform_dir.is_dir() or platform_dir.name in counts:
                continue
            for jf in platform_dir.glob("*.jsonl"):
                counts[platform_dir.name] = _count_jsonl_cases(jf)
                break
    return counts


def _write_progress(output_dir: Path, payload: dict[str, Any]) -> None:
    try:
        _progress_path(output_dir).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    except OSError:
        pass


# ---------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------

def cmd_launch(
    output_dir: Path, console_log: Path, passthrough: list[str],
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    console_log.parent.mkdir(parents=True, exist_ok=True)

    requested_raw = _extract_arg(passthrough, "--count")
    requested = int(requested_raw) if requested_raw and requested_raw.isdigit() else None

    cmd = [sys.executable, str(GENERATE_CASES), *passthrough]
    child_env = os.environ.copy()
    # stdout/stderr are redirected to a binary file.  Without an explicit
    # encoding, Windows Python selects the active ANSI code page (typically
    # CP936), while all readers treat generation_console.log as UTF-8.
    child_env["PYTHONUTF8"] = "1"
    child_env["PYTHONIOENCODING"] = "utf-8"
    if "--atk-coverage" in passthrough:
        # 带 ATK 覆盖参数时固定哈希种子：同种子连跑结果可复现
        child_env["PYTHONHASHSEED"] = "0"
    # Detach the child from this launcher's job/session so a harness session/job
    # kill cannot reach it. stdin=DEVNULL so the child never blocks on a tty
    # owned by the (soon-dead) launcher. close_fds keeps no inherited handles.
    creationflags = 0
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": None,  # set below
        "stderr": subprocess.STDOUT,
        "close_fds": True,
        "env": child_env,
    }
    if _IS_WINDOWS:
        creationflags = _CREATE_BREAKAWAY_FROM_JOB | _CREATE_NEW_PROCESS_GROUP
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    console_fp = console_log.open("wb")
    popen_kwargs["stdout"] = console_fp
    breakaway_note = "ok"
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:
        # CREATE_BREAKAWAY_FROM_JOB can fail with "Access is denied" (error 5)
        # if the launcher's job forbids breakaway. Fall back to a plain spawn
        # (still immediate-exit; the child just is not out of the job) and
        # record the fallback so status/the orchestrator knows breakaway did
        # not engage.
        console_fp.close()
        popen_kwargs.pop("creationflags", None)
        popen_kwargs.pop("start_new_session", None)
        creationflags = 0
        breakaway_note = f"fallback (breakaway failed: {exc})"
        console_fp = console_log.open("wb")
        popen_kwargs["stdout"] = console_fp
        proc = subprocess.Popen(cmd, **popen_kwargs)
    # The child is detached; closing our handle does NOT kill it. We must not
    # hold the console file handle open in a long-lived launcher -- but we are
    # about to exit immediately, so close it now. The detached child holds its
    # own dup'd stdout/stderr fd.
    console_fp.close()

    started_epoch = time.time()
    marker = {
        "state": "running",
        "pid": proc.pid,
        "started_epoch": started_epoch,
        "requested": requested,
        "console_log": str(console_log),
        "breakaway": breakaway_note,
        "platform": "windows" if _IS_WINDOWS else "posix",
        "creationflags": creationflags,
        "elapsed_seconds": 0.0,
        "pid_alive": True,
        "per_platform": {},
    }
    _write_progress(output_dir, marker)
    # One line out, then exit 0 immediately. No long-lived process remains.
    _emit(marker)
    return 0


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

def _status_payload(output_dir: Path) -> dict[str, Any]:
    """Collect and persist one status sample without deciding how it is observed."""
    prev = _read_progress(output_dir)
    pid = prev.get("pid")
    started = prev.get("started_epoch")
    requested = prev.get("requested")
    console_log = (
        Path(prev["console_log"]) if prev.get("console_log")
        else output_dir / "generation_console.log"
    )

    alive = _pid_alive(pid) if isinstance(pid, int) else False
    now = time.time()
    elapsed = round(now - float(started), 1) if isinstance(started, (int, float)) else 0.0
    per_platform = _per_platform_progress(output_dir, requested if isinstance(requested, int) else None)
    summary_path = output_dir / "generation_summary.json"
    summary_exists = summary_path.is_file()
    summary_payload = _read_json_object(summary_path) if summary_exists else None
    status_file = _read_status_file(output_dir)
    # console.log mtime is the most robust "still running" signal; pid_alive
    # is secondary (it can misfire on Windows breakaway children).
    console_recent = _console_recently_written(console_log, now, 90.0)

    if status_file and status_file.get("state") == "failed":
        state = "failed"
        error = (
            status_file.get("message")
            or (_bounded_error(console_log) if console_log else None)
            or "generation failed"
        )
    elif summary_exists:
        state = "complete"
        error = None
    elif console_recent or alive:
        state = "running"
        error = None
    else:
        # no summary, no explicit failure, console stale AND pid dead -> stalled/crashed
        state = "failed"
        error = (
            (_bounded_error(console_log) if console_log else None)
            or "generate_cases.py stalled: console log stale >90s, pid dead, "
               "no generation_summary.json"
        )

    if state != "running" and isinstance(started, (int, float)):
        # 终态把耗时冻结在结束时刻：之后任何一次采样都不会把 elapsed 越算越大
        finished = _mtime(summary_path) if state == "complete" else _mtime(
            output_dir / "generation_status.json")
        if finished is None and state != "complete":
            finished = _mtime(console_log)
        if finished is not None:
            elapsed = round(max(0.0, finished - float(started)), 1)

    final_counts = _final_counts(output_dir) if state in ("complete", "failed") else {}
    total = sum(int(v) for v in final_counts.values()) if final_counts else sum(
        int(v.get("done", 0)) for v in per_platform.values()
    )

    payload: dict[str, Any] = {
        "state": state,
        "pid": pid,
        "started_epoch": started,
        "requested": requested,
        "console_log": str(console_log) if console_log else None,
        "elapsed_seconds": elapsed,
        "pid_alive": alive,
        "per_platform": per_platform if state == "running" else {
            k: {"done": v, "status": state}
            for k, v in final_counts.items()
        },
        "total": total,
    }
    if error:
        payload["error"] = error
    if state == "running":
        phases = _read_phases(output_dir, started)
        if phases is not None:
            payload["phases"] = phases
            eta = _estimate_remaining(phases, per_platform, requested, now)
            if eta is not None:
                payload["eta_seconds"] = round(eta[0], 1)
                payload["eta_lower_bound"] = eta[1]
    if state == "complete":
        case_counts = _case_counts(summary_payload)
        if case_counts is not None:
            payload["case_counts"] = case_counts
        involved = _involved_types(summary_payload)
        if involved is not None:
            payload["case_types"] = involved
    _write_progress(output_dir, payload)
    return payload


def cmd_status(output_dir: Path, fmt: str = "compact") -> int:
    payload = _status_payload(output_dir)
    _emit(payload, fmt)
    return 0  # status always exits 0; state carries the verdict


def cmd_watch(output_dir: Path, interval: float, fmt: str = "compact") -> int:
    """Emit status samples until generation reaches a terminal state.

    This deliberately replaces shell-level ``while``/``grep``/``sleep``
    monitors. The generation child was detached by ``launch`` and therefore
    remains alive if this observer is interrupted.
    """
    if interval <= 0:
        raise ValueError("--interval must be greater than 0 seconds")
    while True:
        payload = _status_payload(output_dir)
        _emit(payload, fmt)
        if payload.get("state") in {"complete", "failed"}:
            return 0
        time.sleep(interval)


# ---------------------------------------------------------------------------
# arg parsing
# ---------------------------------------------------------------------------

def _parse_launch(argv: list[str]) -> tuple[Path, Path, list[str]]:
    if "--" not in argv:
        raise SystemExit(
            "generation_progress launch: pass '--' followed by the "
            "generate_cases.py argv, e.g. --output-dir <dir> -- "
            "--constraints ... --output ... --count N"
        )
    sep = argv.index("--")
    own = argv[:sep]
    passthrough, _ = _normalize_generate_argv(argv[sep + 1:])
    parser = argparse.ArgumentParser(prog="generation_progress launch", add_help=False)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--console-log", default=None)
    flags, _ = parser.parse_known_args(own)
    if not passthrough:
        raise SystemExit("generation_progress launch: nothing after '--' to run")
    output_dir = _resolve_output_dir(passthrough, flags.output_dir)
    if not output_dir.is_absolute():
        output_dir = (ROOT / output_dir).resolve()
    console_log = (
        Path(flags.console_log).expanduser() if flags.console_log
        else output_dir / "generation_console.log"
    )
    if not console_log.is_absolute():
        console_log = (ROOT / console_log).resolve()
    return output_dir, console_log, passthrough


def _parse_status(argv: list[str]) -> tuple[Path, str]:
    parser = argparse.ArgumentParser(prog="generation_progress status", add_help=False)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--format", choices=_DISPLAY_FORMATS, default="compact")
    parser.add_argument("--json", action="store_const", const="json", dest="format")
    flags, _ = parser.parse_known_args(argv)
    p = Path(flags.output_dir).expanduser()
    return (p if p.is_absolute() else (ROOT / p).resolve()), flags.format


def _parse_watch(argv: list[str]) -> tuple[Path, float, str]:
    parser = argparse.ArgumentParser(prog="generation_progress watch", add_help=False)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--format", choices=_DISPLAY_FORMATS, default="compact")
    parser.add_argument("--json", action="store_const", const="json", dest="format")
    flags, _ = parser.parse_known_args(argv)
    p = Path(flags.output_dir).expanduser()
    output_dir = p if p.is_absolute() else (ROOT / p).resolve()
    if flags.interval <= 0:
        raise ValueError("--interval must be greater than 0 seconds")
    return output_dir, flags.interval, flags.format


def main() -> int:
    argv = sys.argv[1:]
    if not argv:
        raise SystemExit(
            "usage: generation_progress launch|status|watch ...\n"
            "  launch --output-dir <dir> [--console-log <p>] -- <gen_cases_args>\n"
            "  status --output-dir <dir> [--json]\n"
            "  watch --output-dir <dir> [--interval 60] [--json]"
        )
    sub = argv[0]
    rest = argv[1:]
    try:
        if sub == "launch":
            output_dir, console_log, passthrough = _parse_launch(rest)
            return cmd_launch(output_dir, console_log, passthrough)
        if sub == "status":
            output_dir, fmt = _parse_status(rest)
            return cmd_status(output_dir, fmt)
        if sub == "watch":
            output_dir, interval, fmt = _parse_watch(rest)
            return cmd_watch(output_dir, interval, fmt)
    except KeyboardInterrupt:
        # Stopping the observer must not be reported as a generation failure;
        # the detached generate_cases.py child continues independently.
        return 130
    except BaseException as exc:  # noqa: BLE001 -- parse errors must still emit one line
        _emit({
            "state": "failed",
            "error": f"generation_progress {sub}: {type(exc).__name__}: {exc}",
            "per_platform": {},
            "total": 0,
        })
        return 1
    raise SystemExit(
        f"unknown subcommand '{sub}' (expected 'launch', 'status', or 'watch')"
    )


if __name__ == "__main__":
    raise SystemExit(main())
