#!/usr/bin/env python3
"""ATK 覆盖规则多用例 / 大占用用例的分批执行（plan / run / merge / launch / status）。

只在 ``run_state.atk_coverage == true`` 的流程里被调用；不带覆盖规则的原有用例
执行仍走 ``scripts/execute_cases.py`` 的单批链路。批次工作目录在
``<iter>/atk_coverage/execution/batches/<class>/`` 下（normal / special / invalid 各类一份，
同类互不覆盖）：

    atk_coverage/execution/batches/<class>/batch_plan.json
    atk_coverage/execution/batches/<class>/run_progress.json
    atk_coverage/execution/batches/<class>/run_console.log
    atk_coverage/execution/batches/<class>/batch_001/
        cases.json / constraints.json / cases_expanded.json / cases_executor.py
        generate_result.json / execution_result.json / execution_logs/

迁移前已建好的计划留在 ``<iter>/execution_batches/<class>/``，本类后续的 run / merge /
status 都跟着计划所在的位置走，不搬历史目录；合并结果与日志同理：special / invalid 的新计划
写 ``<iter>/atk_coverage/execution/``，normal 的 ``execution_result.json`` 与
``execution_logs/`` 始终在迭代根。

子命令：

* ``plan``  —— 按 metadata_only / 显式屏蔽规则 / 大占用阈值 / 条数与字节上限切批，
  冒烟批在最前，大占用批一条一批排在普通批之后，不洗牌。重新 plan 时沿用上一版里
  用例完全相同且仍有效的 done / skipped 批次（``--fresh`` 不沿用）。
* ``run``   —— 按计划**串行**跑批（显式模式 generate → executor 自检 → real），
  每批完成判定：status 为 success/failed、报告记录数 == 上传条数、engine_error 为空；
  超时或记录数不足记 incomplete 并按重试次数重试（超时每次加倍），硬故障不重试；
  任一未完成即停；再次运行就是续跑，跳过 done 的批。
* ``merge`` —— 全部非 skipped 批次 done 后才合并，合并结果必须通过
  ``validate_artifacts.validate_execution``；未完成时不写目标文件。合并成功后清掉
  本类批次目录里的多余产物（见下"产物清理"）。
* ``launch`` —— 把 ``run`` 作为脱离会话的子进程启动后立即返回（长任务用），输出落
  ``run_console.log``，进度落 ``run_progress.json``。
* ``status`` / ``watch`` —— 只读查看批次状态与 ``run`` 是否还在跑（watch 按间隔
  采样，直到没有批次在跑）。默认每个采样输出一行文本进度：已完成用例 / 应执行用例
  （百分比）、已完成批 / 总批、状态、当前批次（条数、已用时 / 超时）和按已完成批次
  估的剩余时间；``--json`` 输出完整字段。

``plan`` / ``run`` / ``merge`` 持有 ``<iter>/atk_coverage/execution/batches/.lock``：同一轮
同一时刻只允许其中一个（不分类别）；迁移前遗留的 ``<iter>/execution_batches/.lock`` 还在时
一并持有。锁文件里只留当前持有者一条记录，命令结束时清空。

产物清理（都不动合并结果引用的 ``cases.json`` / ``cases_executor.py`` /
``cases_expanded.json`` / ``constraints.json``，它们记在合并结果的 ``input_artifacts``
里由 ``validate_artifacts`` 按指纹核对）：

* 每批 ``execution_logs/result.json`` —— 执行器在日志目录里留的同一次结果副本，
  与本批 ``execution_result.json`` 重复且没有脚本读它，批次 done 后删除。
* 被屏蔽批次在中断的运行里留下的目录 —— 没有执行结果，重新启用该批次时会重新
  生成，合并成功后删除。

``run_progress.json`` 记 running 但进程已不在时，``plan`` / ``run`` / ``merge`` /
``launch`` 会补记 ``crashed``（结束时刻取最后一次写入时间）；``status`` / ``watch``
不改文件，只按最后一次写入时间冻结耗时。

远端残留进程（客户端超时后远端 atk 是否还活着）尚未真机确认，脚本不自动清理；
超时后续跑前需人工确认远端没有残留进程。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.atk_coverage_paths import (  # noqa: E402
    batches_dir,
    execution_dir,
    resolve,
)

CLASSES = ("normal", "special", "invalid")
CLASS_CASES = {
    "normal": "cases.json",
    "special": "cases_special.json",
    "invalid": "cases_invalid.json",
}
CLASS_RESULT = {
    "normal": "execution_result.json",
    "special": "execution_result_special.json",
    "invalid": "execution_result_invalid.json",
}
CLASS_LOGS = {
    "normal": "execution_logs",
    "special": "execution_logs_special",
    "invalid": "execution_logs_invalid",
}

# 默认参数（批次参数可配；plan 时写入 batch_plan.json 的 params）。
DEFAULT_PARAMS: Dict[str, Any] = {
    "max_cases": 500,
    "max_bytes": 8 * 1024 ** 3,          # 8 GiB
    "large_bytes": 2 * 1024 ** 3,        # 2 GiB 以上单独成批
    "smoke_cases": 3,
    "run_timeout": 1800.0,
    "large_run_timeout": 3600.0,
    "retry_on_timeout": 1,
    "include_metadata_only": False,
}

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_INCOMPLETE = "incomplete"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"

_LOG_TRUNCATE = 200_000

# Windows CreateProcess 标志：让子进程脱离启动它的作业对象与会话进程组，
# 会话被终止时不会被一起带走。
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000
_CREATE_NEW_PROCESS_GROUP = 0x00000200


# ── 小工具 ──────────────────────────────────────────────────────────────────


def _setup_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_optional(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        return _load_json(path)
    except (OSError, ValueError):
        return None


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False, default=str)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def _dump_cases(cases: Sequence[Dict[str, Any]]) -> bytes:
    """一批用例的落盘字节；同一批用例每次写出的内容一致。"""
    return json.dumps(list(cases), ensure_ascii=False, indent=2, default=str).encode("utf-8")


def _cases_sha256(cases: Sequence[Dict[str, Any]]) -> str:
    return hashlib.sha256(_dump_cases(cases)).hexdigest()


_STALE_BATCH_FILES = (
    "generate_result.json", "generate_ready.json", "execution_result.json",
    "cases_expanded.json",
)


def _clear_execution_logs(batch_dir: Path) -> None:
    """清掉本批上一次运行留在本地的执行日志（旧的 xlsx 报告、atk.log、PLOG 原始日志）。

    只清理本批 ``execution_logs/`` 下的过期本地产物，不动远端，也不动本轮的产物。
    """
    logs_dir = batch_dir / "execution_logs"
    if logs_dir.is_dir():
        shutil.rmtree(logs_dir)


def _clear_batch_artifacts(batch_dir: Path) -> None:
    """删掉本批上一次留下的生成与执行产物（用例内容变了就不能再用）。"""
    for name in _STALE_BATCH_FILES:
        path = batch_dir / name
        if path.is_file():
            path.unlink()
    for pattern in ("cases*.py", "cases*_expanded*.json"):
        for path in batch_dir.glob(pattern):
            if path.is_file():
                path.unlink()
    _clear_execution_logs(batch_dir)


def _prune_runner_result_copy(batch_dir: Path) -> None:
    """删掉执行器在日志目录里留的 ``result.json``。

    它与本批 ``execution_result.json`` 是同一次结果的两份（stdout / stderr / log_content
    重复），没有脚本读它；本批结果已落盘后不再保留。
    """
    copy_path = batch_dir / "execution_logs" / "result.json"
    if not copy_path.is_file() or not (batch_dir / "execution_result.json").is_file():
        return
    try:
        copy_path.unlink()
    except OSError:
        pass


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fingerprint(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    content = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
        "mtime_ns": path.stat().st_mtime_ns,
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _last_write_epoch(*paths: Path) -> Optional[float]:
    """这些文件里最后一次写入的时刻（都没有则 None）。"""
    times = [path.stat().st_mtime for path in paths if path.is_file()]
    return max(times) if times else None


def _truncate_log(text: str) -> str:
    if len(text) <= _LOG_TRUNCATE:
        return text
    return text[:_LOG_TRUNCATE] + "\n... [log truncated]"


def _class_dir(iter_dir: Path, class_name: str) -> Path:
    """本类批次目录：已有计划在旧位置就留在旧位置，否则用新位置。"""
    new = batches_dir(iter_dir) / class_name
    if (new / "batch_plan.json").is_file():
        return new
    old = Path(iter_dir) / "execution_batches" / class_name
    if (old / "batch_plan.json").is_file():
        return old
    return new


def _new_layout(iter_dir: Path, class_dir: Path) -> bool:
    return batches_dir(iter_dir) in class_dir.parents


def _result_path(iter_dir: Path, class_name: str, class_dir: Path) -> Path:
    """合并结果的位置：normal 始终在迭代根；special / invalid 跟批次目录的布局。"""
    name = CLASS_RESULT[class_name]
    if class_name != "normal" and _new_layout(iter_dir, class_dir):
        return execution_dir(iter_dir) / name
    return Path(iter_dir) / name


def _logs_root(iter_dir: Path, class_name: str, class_dir: Path) -> Path:
    """合并日志根的位置，规则同 ``_result_path``。"""
    name = CLASS_LOGS[class_name]
    if class_name != "normal" and _new_layout(iter_dir, class_dir):
        return execution_dir(iter_dir) / name
    return Path(iter_dir) / name


def _plan_path(iter_dir: Path, class_name: str) -> Path:
    return _class_dir(iter_dir, class_name) / "batch_plan.json"


def _run_progress_path(iter_dir: Path, class_name: str) -> Path:
    return _class_dir(iter_dir, class_name) / "run_progress.json"


def _console_log_path(iter_dir: Path, class_name: str) -> Path:
    return _class_dir(iter_dir, class_name) / "run_console.log"


class _LockBusy(Exception):
    """同一轮已有 plan / run / merge 在执行。"""


class _IterLock:
    """``<iter>/atk_coverage/execution/batches/.lock`` 的非阻塞独占锁（不分类别）。

    进程结束或文件句柄关闭时由操作系统自动释放；持锁进程崩溃不会留下死锁。
    文件里只留当前持有者一条记录（``record=False`` 的探测不改内容），命令结束时清空。
    """

    def __init__(self, iter_dir: Path, command: str, *, record: bool = True,
                 path: Optional[Path] = None) -> None:
        self._path = path or (batches_dir(iter_dir) / ".lock")
        self._command = command
        self._record = record
        self._fh = None

    def acquire(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fh = self._path.open("a+b")
        try:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"\n")
                fh.flush()
            fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise _LockBusy(f"同一轮已有 plan / run / merge 在执行（锁: {self._path}）")
        if self._record:
            # 持锁期间覆盖写：上一次命令崩溃留下的旧记录在这里被清掉
            fh.truncate(0)
            fh.write(json.dumps({
                "pid": os.getpid(), "command": self._command, "started_at": _now_iso(),
            }, ensure_ascii=False).encode("utf-8") + b"\n")
            fh.flush()
        self._fh = fh

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            if self._record:
                # 清空记录后再解锁：别的进程要等解锁后才能写自己的记录
                fh.truncate(0)
                fh.write(b"\n")
                fh.flush()
            fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def _legacy_lock_path(iter_dir: Path) -> Path:
    return Path(iter_dir) / "execution_batches" / ".lock"


def _lock_paths(iter_dir: Path) -> List[Path]:
    """本轮用到的锁位置：新布局的锁，以及迁移前遗留的旧锁（还在才用）。"""
    paths = [batches_dir(iter_dir) / ".lock"]
    legacy = _legacy_lock_path(iter_dir)
    if legacy.exists():
        paths.append(legacy)
    return paths


def _lock_busy(iter_dir: Path) -> bool:
    """锁是否被别的进程持有（只探测，不记录、不创建文件）。"""
    for path in _lock_paths(iter_dir):
        if not path.exists():
            continue
        lock = _IterLock(iter_dir, "probe", record=False, path=path)
        try:
            lock.acquire()
        except _LockBusy:
            return True
        lock.release()
    return False


def _update_run_progress(iter_dir: Path, class_name: str, **fields: Any) -> Dict[str, Any]:
    path = _run_progress_path(iter_dir, class_name)
    payload = _load_optional(path)
    payload = payload if isinstance(payload, dict) else {}
    payload.update(fields)
    _atomic_write_json(path, payload)
    return payload


def _settle_runner(iter_dir: Path, class_name: str) -> None:
    """``run_progress.json`` 记 running 但进程已不在时补记 crashed。

    只在会改状态的命令里调用（这些命令要么持有迭代锁，要么已确认没有别的命令在跑）。
    结束时刻取最后一次写入时间（控制台日志 / 进度文件 / 批次计划里最新的）。
    """
    path = _run_progress_path(iter_dir, class_name)
    progress = _load_optional(path)
    if not isinstance(progress, dict) or progress.get("state") != "running":
        return
    if _pid_alive(progress.get("pid")):
        return
    finished = _last_write_epoch(
        _console_log_path(iter_dir, class_name), path, _plan_path(iter_dir, class_name))
    finished = finished if finished is not None else time.time()
    _update_run_progress(
        iter_dir, class_name, state="crashed",
        finished_epoch=finished, finished_at=_iso(finished))


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        # Windows 上 os.kill(pid, 0) 是 CTRL_C_EVENT，不是存在性探测；用 OpenProcess。
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                code = wintypes.DWORD()
                k32.GetExitCodeProcess.argtypes = (
                    wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
                if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(handle)
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _cases_from_payload(payload: Any, path: Path) -> List[Dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        return payload["cases"]
    if isinstance(payload, list):
        return payload
    raise SystemExit(f"用例文件必须是数组或含 cases 数组的对象: {path}")


def _case_block(case: Any, key: str) -> Dict[str, Any]:
    block = case.get(key) if isinstance(case, dict) else None
    return block if isinstance(block, dict) else {}


def _is_metadata_only(case: Any) -> bool:
    if not isinstance(case, dict):
        return False
    for key in ("special_value", "invalid"):
        if _case_block(case, key).get("metadata_only") is True:
            return True
    return False


def _case_id(case: Any, index: int) -> Any:
    if isinstance(case, dict) and case.get("id") is not None:
        return case.get("id")
    return index


def estimate_case_bytes(case: Any) -> Optional[int]:
    """估算一条用例的张量字节数；判不了返回 None（装箱时按 0 计并计入 unknown_bytes）。"""
    if not isinstance(case, dict):
        return None
    for key in ("special_value", "invalid"):
        block = _case_block(case, key)
        value = block.get("tensor_bytes")
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    try:
        from agent.generators.atk_coverage.common import case_tensor_bytes, flatten_inputs
        return case_tensor_bytes(flatten_inputs(case.get("inputs")))
    except Exception:  # noqa: BLE001 - 估算失败按未知处理
        return None


# ── plan ────────────────────────────────────────────────────────────────────


def build_plan(
    cases: Sequence[Dict[str, Any]],
    *,
    class_name: str,
    source_name: str,
    params: Dict[str, Any],
    exclude_special_rules: Sequence[str] = (),
    exclude_invalid_rules: Sequence[str] = (),
    skip_batches: Sequence[str] = (),
) -> Dict[str, Any]:
    """切分批次，返回 batch_plan 结构。"""
    excluded: Dict[str, Any] = {
        "metadata_only": [],
        "special_rules": {},
        "invalid_rules": {},
    }
    candidates: List[Tuple[int, Any, Optional[int]]] = []
    special_set = set(exclude_special_rules or ())
    invalid_set = set(exclude_invalid_rules or ())
    for index, case in enumerate(cases):
        case_id = _case_id(case, index)
        if _is_metadata_only(case) and not params.get("include_metadata_only"):
            excluded["metadata_only"].append(case_id)
            continue
        if special_set and isinstance(case, dict) and isinstance(case.get("special_value"), dict):
            rule_id = _case_block(case, "special_value").get("rule_id")
            if rule_id in special_set:
                excluded["special_rules"].setdefault(str(rule_id), []).append(case_id)
                continue
        if invalid_set and isinstance(case, dict) and isinstance(case.get("invalid"), dict):
            rule_id = _case_block(case, "invalid").get("rule_id")
            if rule_id in invalid_set:
                excluded["invalid_rules"].setdefault(str(rule_id), []).append(case_id)
                continue
        candidates.append((index, case_id, estimate_case_bytes(case)))

    large_bytes = int(params.get("large_bytes") or 0)
    large: List[Tuple[int, Any, Optional[int]]] = []
    ordinary: List[Tuple[int, Any, Optional[int]]] = []
    for item in candidates:
        size = item[2]
        if large_bytes > 0 and size is not None and size > large_bytes:
            large.append(item)
        else:
            ordinary.append(item)

    batches: List[Dict[str, Any]] = []

    def _make_batch(kind: str, items: Sequence[Tuple[int, Any, Optional[int]]]) -> Dict[str, Any]:
        number = len(batches) + 1
        return {
            "batch_id": f"b{number:03d}",
            "dir": f"batch_{number:03d}",
            "kind": kind,
            "case_indexes": [item[0] for item in items],
            "case_ids": [item[1] for item in items],
            "cases_sha256": _cases_sha256([cases[item[0]] for item in items]),
            "estimated_bytes": sum(item[2] or 0 for item in items),
            "unknown_bytes": sum(1 for item in items if item[2] is None),
            "timeout_seconds": float(
                params["large_run_timeout"] if kind == "large" else params["run_timeout"]
            ),
            "status": STATUS_PENDING,
            "reason": "",
        }

    smoke_n = max(0, int(params.get("smoke_cases") or 0))
    if smoke_n and ordinary:
        smoke_items = ordinary[:smoke_n]
        ordinary = ordinary[smoke_n:]
        batches.append(_make_batch("smoke", smoke_items))

    max_cases = int(params.get("max_cases") or 0)
    max_bytes = int(params.get("max_bytes") or 0)
    current: List[Tuple[int, Any, Optional[int]]] = []
    current_bytes = 0
    for item in ordinary:
        size = item[2] or 0
        fits = (
            (max_cases <= 0 or len(current) < max_cases)
            and (max_bytes <= 0 or current_bytes + size <= max_bytes or not current)
        )
        if current and not fits:
            batches.append(_make_batch("normal", current))
            current = []
            current_bytes = 0
        current.append(item)
        current_bytes += size
    if current:
        batches.append(_make_batch("normal", current))

    # 大占用批排在普通批之后，一条一批
    for item in large:
        batches.append(_make_batch("large", [item]))

    for batch in batches:
        if batch["batch_id"] in set(skip_batches or ()):
            batch["status"] = STATUS_SKIPPED
            batch["reason"] = "批次计划标记 skipped（白盒核对后屏蔽）"
    unknown_skips = sorted(set(skip_batches or ()) - {b["batch_id"] for b in batches})
    if unknown_skips:
        raise ValueError(f"--skip-batch 指定了不存在的批次: {unknown_skips}")

    return {
        "source": source_name,
        "class": class_name,
        "estimated_bytes_total": sum(b["estimated_bytes"] for b in batches),
        "params": {
            "max_cases": max_cases,
            "max_bytes": max_bytes,
            "large_bytes": large_bytes,
            "smoke_cases": smoke_n,
            "run_timeout": float(params.get("run_timeout") or 0),
            "large_run_timeout": float(params.get("large_run_timeout") or 0),
            "retry_on_timeout": int(params.get("retry_on_timeout") or 0),
            "include_metadata_only": bool(params.get("include_metadata_only")),
            "exclude_special_rules": list(exclude_special_rules or ()),
            "exclude_invalid_rules": list(exclude_invalid_rules or ()),
        },
        "batches": batches,
        "excluded": excluded,
        "updated_at": _now_iso(),
    }


def _cmd_plan(args: argparse.Namespace) -> int:
    iter_dir = Path(args.iter_dir).resolve()
    source = Path(args.cases) if args.cases else resolve(iter_dir, CLASS_CASES[args.class_name])
    if not source.is_file():
        print(json.dumps({"ok": False, "error": f"用例文件不存在: {source}"}, ensure_ascii=False))
        return 2
    payload = _load_json(source)
    cases = _cases_from_payload(payload, source)
    try:
        from scripts.execute_cases import (
            _parse_exclude_invalid_rules,
            _parse_exclude_special_rules,
        )
        exclude_special = _parse_exclude_special_rules(args.exclude_special_rules)
        exclude_invalid = _parse_exclude_invalid_rules(args.exclude_invalid_rules)
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    params = dict(DEFAULT_PARAMS)
    for key in ("max_cases", "max_bytes", "large_bytes", "smoke_cases",
                "retry_on_timeout"):
        value = getattr(args, key)
        if value is not None:
            params[key] = value
    for key in ("run_timeout", "large_run_timeout"):
        value = getattr(args, key)
        if value is not None:
            params[key] = value
    if args.include_metadata_only:
        params["include_metadata_only"] = True
    try:
        plan = build_plan(
            cases, class_name=args.class_name, source_name=source.name, params=params,
            exclude_special_rules=exclude_special,
            exclude_invalid_rules=exclude_invalid,
            skip_batches=args.skip_batch or (),
        )
    except ValueError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 2
    plan["source_path"] = str(source.resolve())
    plan["source_sha256"] = _sha256_file(source)
    plan["source_case_count"] = len(cases)
    path = _plan_path(iter_dir, args.class_name)
    previous = None if args.fresh else _load_optional(path)
    plan["carried_over"] = _carry_over_previous(plan, previous, iter_dir, args.class_name)
    _atomic_write_json(path, plan)
    print(json.dumps({
        "ok": True,
        "plan": str(path),
        "class": args.class_name,
        "carried_over": plan["carried_over"],
        "runnable_batches": sum(
            1 for b in plan["batches"] if b["status"] != STATUS_SKIPPED),
        "batches": [
            {k: b[k] for k in ("batch_id", "kind", "timeout_seconds", "status")}
            | {"cases": len(b["case_indexes"])}
            for b in plan["batches"]
        ],
        "excluded": {k: (len(v) if isinstance(v, list) else v)
                     for k, v in plan["excluded"].items()},
        "estimated_bytes_total": plan["estimated_bytes_total"],
        "params": plan["params"],
    }, ensure_ascii=False, indent=2))
    return 0


# ── run ─────────────────────────────────────────────────────────────────────


def _resolve_doc(iter_dir: Path, explicit: Optional[str]) -> Optional[Path]:
    if explicit:
        path = Path(explicit)
        return path if path.is_absolute() else (ROOT / path)
    run_dir = iter_dir.parent
    state_path = run_dir / "run_state.json"
    if state_path.is_file():
        try:
            state = _load_json(state_path)
        except Exception:  # noqa: BLE001
            state = {}
        raw = str(state.get("operator_doc") or "").strip()
        if raw:
            candidate = Path(raw)
            for path in ([candidate] if candidate.is_absolute()
                         else [ROOT / candidate, run_dir / candidate, run_dir / "inputs" / candidate.name]):
                if path.is_file():
                    return path
    inputs_dir = run_dir / "inputs"
    if inputs_dir.is_dir():
        docs = sorted(inputs_dir.glob("*.md"))
        if len(docs) == 1:
            return docs[0]
    return None


def _resolve_operator(iter_dir: Path, doc: Optional[Path], explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    constraints_path = iter_dir / "constraints.json"
    if constraints_path.is_file():
        try:
            constraints = _load_json(constraints_path)
        except Exception:  # noqa: BLE001
            constraints = {}
        if isinstance(constraints, dict) and constraints.get("operator_name"):
            return str(constraints["operator_name"])
    return doc.stem if doc is not None else "operator"


def _invoke(cmd: Sequence[str], *, cwd: Path = ROOT,
            log_path: Optional[Path] = None) -> Tuple[int, str, str]:
    """执行子进程；独立函数便于单测替换。

    给了 ``log_path`` 时子进程输出追加写到该文件、不进内存（长批次输出量大）；
    不给时捕获到内存（只用于输出很短的校验命令）。
    """
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as fh:
            fh.write(f"\n===== {' '.join(str(part) for part in cmd[1:3])} =====\n".encode("utf-8"))
            proc = subprocess.run(list(cmd), cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT)
        return proc.returncode, "", ""
    proc = subprocess.run(
        list(cmd), cwd=str(cwd), capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _log_tail(log_path: Path, limit: int = 400) -> str:
    """日志文件末尾一段，供失败原因引用。"""
    if not log_path.is_file():
        return ""
    try:
        with log_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - limit * 4))
            data = fh.read()
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace").strip()[-limit:]


def _executor_valid(batch_dir: Path) -> Tuple[bool, str]:
    executor = batch_dir / "cases_executor.py"
    code, out, err = _invoke([
        sys.executable, str(ROOT / "scripts" / "validate_artifacts.py"),
        "executor", str(executor),
    ])
    if code == 0 and '"valid": true' in out.replace("\n", " "):
        return True, ""
    detail = out.strip() or err.strip() or f"exit={code}"
    return False, detail[:500]


def classify_batch_result(
    result: Optional[Dict[str, Any]],
    uploaded: int,
) -> Tuple[str, str]:
    """按 8.2.7 判定单批执行结果，返回 (类别, 原因)。

    类别：``done`` / ``incomplete_timeout`` / ``incomplete_count`` / ``failed``。
    """
    if not isinstance(result, dict):
        return "failed", "未产出 execution_result.json"
    status = result.get("status")
    engine_error = str(result.get("engine_error") or "").strip()
    trd = result.get("task_report_data")
    record_count = None
    if isinstance(trd, dict) and isinstance(trd.get("record_count"), int):
        record_count = trd["record_count"]
    else:
        records = result.get("records")
        record_count = len(records) if isinstance(records, list) else 0
    if status == "timeout":
        return "incomplete_timeout", f"远端执行超时（atk_timeout 内未完成）"
    if status == "error" or engine_error:
        return "failed", engine_error or "执行引擎错误（status=error）"
    if status not in ("success", "failed"):
        return "failed", f"未知执行状态: {status!r}"
    if isinstance(trd, dict) and str(trd.get("parse_error") or "").strip():
        return "failed", f"报告解析失败: {trd.get('parse_error')}"
    if record_count != uploaded:
        return "incomplete_count", f"报告记录数 {record_count} != 上传条数 {uploaded}"
    return "done", ""


def _write_batch_cases(plan: Dict[str, Any], iter_dir: Path, class_name: str,
                       batch: Dict[str, Any], batch_dir: Path) -> Tuple[Path, str]:
    source_path = Path(plan.get("source_path")
                       or resolve(iter_dir, plan.get("source") or CLASS_CASES[class_name]))
    payload = _load_json(source_path)
    cases = _cases_from_payload(payload, source_path)
    subset = [cases[index] for index in batch["case_indexes"]]
    data = _dump_cases(subset)
    sha = hashlib.sha256(data).hexdigest()
    cases_path = batch_dir / "cases.json"
    previous = cases_path.read_bytes() if cases_path.is_file() else None
    if previous != data:
        # 用例内容变了：上一轮的生成产物和执行结果都不能再用
        _clear_batch_artifacts(batch_dir)
        _atomic_write_bytes(cases_path, data)
    batch["cases_sha256"] = sha
    constraints = iter_dir / "constraints.json"
    if constraints.is_file():
        target = batch_dir / "constraints.json"
        if not target.is_file() or target.read_bytes() != constraints.read_bytes():
            target.write_bytes(constraints.read_bytes())
    return cases_path, sha


def _generate_command(
    cases_path: Path, batch_dir: Path, class_name: str, batch_id: str, doc: Path,
    operator: str, server_config: str, timeout: float, include_metadata_only: bool,
) -> List[str]:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "execute_cases.py"),
        "--generate", "--cases-scope", "explicit",
        "--cases", str(cases_path),
        "--output", str(batch_dir / "generate_result.json"),
        "--remote-suffix", f"_{class_name}_{batch_id}",
        "--artifact-dir", str(batch_dir / "execution_logs"),
        "--doc", str(doc), "--operator", operator,
        "--server-config", server_config,
        "--run-timeout", str(timeout),
    ]
    if include_metadata_only:
        cmd.append("--include-metadata-only")
    return cmd


def _real_command(
    cases_path: Path, batch_dir: Path, class_name: str, batch_id: str, doc: Path,
    operator: str, server_config: str, timeout: float, include_metadata_only: bool,
) -> List[str]:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "execute_cases.py"),
        "--cases-scope", "explicit",
        "--cases", str(cases_path),
        "--output", str(batch_dir / "execution_result.json"),
        "--remote-suffix", f"_{class_name}_{batch_id}",
        "--artifact-dir", str(batch_dir / "execution_logs"),
        "--doc", str(doc), "--operator", operator,
        "--server-config", server_config,
        "--run-timeout", str(timeout),
    ]
    if include_metadata_only:
        cmd.append("--include-metadata-only")
    return cmd


def _generate_ready(batch_dir: Path, cases_sha256: str) -> bool:
    """本批的 generate 产物是否还在、且确实是用当前这批用例生成的。"""
    marker_path = batch_dir / "generate_ready.json"
    if not (marker_path.is_file()
            and (batch_dir / "generate_result.json").is_file()
            and (batch_dir / "cases_executor.py").is_file()
            and (batch_dir / "cases_expanded.json").is_file()):
        return False
    try:
        marker = _load_json(marker_path)
        gen = _load_json(batch_dir / "generate_result.json")
    except (OSError, ValueError):
        return False
    if not isinstance(marker, dict) or marker.get("cases_sha256") != cases_sha256:
        return False
    return (isinstance(gen, dict) and gen.get("status") == "generate"
            and not str(gen.get("engine_error") or "").strip())


def _source_mismatch(plan: Dict[str, Any], iter_dir: Path, class_name: str) -> Optional[str]:
    """用例文件与 plan 时不一致就返回原因（批次是按 plan 时的用例切出来的）。"""
    recorded = str(plan.get("source_sha256") or "")
    if not recorded:
        return None
    source_path = Path(plan.get("source_path")
                       or resolve(iter_dir, plan.get("source") or CLASS_CASES[class_name]))
    if not source_path.is_file():
        return f"用例文件不存在: {source_path}"
    if _sha256_file(source_path) != recorded:
        return f"用例文件在 plan 之后变了: {source_path}；请重新 plan"
    return None


def _batch_key(batch: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(batch.get("dir") or ""),
        tuple(batch.get("case_indexes") or ()),
        tuple(str(item) for item in (batch.get("case_ids") or [])),
        str(batch.get("cases_sha256") or ""),
    )


def _batch_still_done(batch: Dict[str, Any], batch_dir: Path) -> bool:
    """批次目录里的用例与执行结果是否仍对应这批用例、且结果仍判 done。"""
    cases_path = batch_dir / "cases.json"
    result_path = batch_dir / "execution_result.json"
    if not (cases_path.is_file() and result_path.is_file()):
        return False
    if hashlib.sha256(cases_path.read_bytes()).hexdigest() != str(batch.get("cases_sha256") or ""):
        return False
    result = _load_optional(result_path)
    return classify_batch_result(result, len(batch.get("case_indexes") or []))[0] == "done"


def _carry_over_previous(plan: Dict[str, Any], previous: Optional[Any],
                         iter_dir: Path, class_name: str) -> Dict[str, int]:
    """重新 plan 时沿用上一版里已完成 / 已屏蔽且用例完全相同的批次。"""
    carried = {"done": 0, "skipped": 0}
    if not isinstance(previous, dict):
        return carried
    if previous.get("class") != plan.get("class"):
        return carried
    if previous.get("source_sha256") != plan.get("source_sha256"):
        return carried
    old_by_key = {
        _batch_key(old): old
        for old in (previous.get("batches") or [])
        if isinstance(old, dict)
    }
    for batch in plan.get("batches") or []:
        if batch.get("status") == STATUS_SKIPPED:
            continue  # 这次 plan 显式屏蔽的
        old = old_by_key.get(_batch_key(batch))
        if old is None:
            continue
        old_status = old.get("status")
        if old_status == STATUS_SKIPPED:
            batch["status"] = STATUS_SKIPPED
            batch["reason"] = "沿用上一版计划的屏蔽"
            carried["skipped"] += 1
        elif old_status == STATUS_DONE and _batch_still_done(
                batch, _class_dir(iter_dir, class_name) / batch["dir"]):
            for name in ("attempts", "duration_seconds", "timeout_seconds"):
                if name in old:
                    batch[name] = old[name]
            batch["status"] = STATUS_DONE
            batch["reason"] = ""
            carried["done"] += 1
    return carried


def run_batch(
    batch: Dict[str, Any],
    *,
    plan: Dict[str, Any],
    iter_dir: Path,
    class_name: str,
    doc: Optional[Path],
    operator: str,
    server_config: str,
    on_update,
) -> Tuple[str, str]:
    """执行一批（含超时/记录数不足重试）；返回 (status, reason) 并写回 batch。"""
    batch_id = batch["batch_id"]
    batch_dir = _class_dir(iter_dir, class_name) / batch["dir"]
    batch_dir.mkdir(parents=True, exist_ok=True)
    uploaded = len(batch["case_indexes"])
    params = plan.get("params") or {}
    retries = max(0, int(params.get("retry_on_timeout") or 0))
    include_metadata_only = bool(params.get("include_metadata_only"))
    log_path = batch_dir / "execute_cases.log"
    result_path = batch_dir / "execution_result.json"

    if doc is None:
        batch["status"] = STATUS_FAILED
        batch["reason"] = "找不到算子文档快照（--doc 或 run_state.operator_doc）"
        return batch["status"], batch["reason"]

    cases_path, cases_sha256 = _write_batch_cases(plan, iter_dir, class_name, batch, batch_dir)
    if not _generate_ready(batch_dir, cases_sha256):
        gen_cmd = _generate_command(
            cases_path, batch_dir, class_name, batch_id, doc, operator, server_config,
            float(batch["timeout_seconds"]), include_metadata_only,
        )
        code, _out, _err = _invoke(gen_cmd, log_path=log_path)
        gen_path = batch_dir / "generate_result.json"
        gen_payload = None
        if gen_path.is_file():
            try:
                gen_payload = _load_json(gen_path)
            except Exception:  # noqa: BLE001
                gen_payload = None
        if (code != 0 or not isinstance(gen_payload, dict)
                or gen_payload.get("status") != "generate"
                or str(gen_payload.get("engine_error") or "").strip()):
            detail = ""
            if isinstance(gen_payload, dict):
                detail = str(gen_payload.get("engine_error") or "")
            tail = _log_tail(log_path)
            batch["status"] = STATUS_FAILED
            batch["reason"] = (
                "generate 失败" + (f": {detail}" if detail else "")
                + (f" (exit={code})" if code else "")
                + (f" {tail}" if not detail and tail else "")
            )
            return batch["status"], batch["reason"]
        _atomic_write_json(batch_dir / "generate_ready.json", {
            "cases_sha256": cases_sha256,
            "generated_at": _now_iso(),
        })

    ok, detail = _executor_valid(batch_dir)
    if not ok:
        batch["status"] = STATUS_FAILED
        batch["reason"] = f"executor 自检未通过: {detail}"
        return batch["status"], batch["reason"]

    timeout = float(batch["timeout_seconds"])
    total_duration = 0.0
    attempts = 0
    last_status = STATUS_INCOMPLETE
    last_reason = ""
    while True:
        attempts += 1
        batch["attempts"] = attempts
        # 上一轮的结果先删掉：这次没写出新结果就不能拿旧结果判定
        if result_path.is_file():
            result_path.unlink()
        # 上一轮留在本地的执行日志（xlsx / atk.log / PLOG 原始日志）同样过期，先清掉
        _clear_execution_logs(batch_dir)
        real_cmd = _real_command(
            cases_path, batch_dir, class_name, batch_id, doc, operator, server_config,
            timeout, include_metadata_only,
        )
        code, _out, _err = _invoke(real_cmd, log_path=log_path)
        result = None
        attempt_note = ""
        if result_path.is_file():
            try:
                result = _load_json(result_path)
            except Exception as exc:  # noqa: BLE001
                result = None
                attempt_note = f"execution_result.json 无法读取: {exc}"
        elif code != 0:
            batch["status"] = STATUS_FAILED
            batch["reason"] = (
                f"execute_cases 退出码 {code}，未产出 execution_result.json "
                f"{_log_tail(log_path)}").strip()
            batch["duration_seconds"] = round(total_duration, 3)
            batch["timeout_seconds"] = timeout
            return batch["status"], batch["reason"]
        else:
            attempt_note = "未产出 execution_result.json"
        if attempt_note:
            last_status = STATUS_INCOMPLETE
            last_reason = attempt_note
            if attempts > retries:
                break
            batch["reason"] = f"第 {attempts} 次未完成（{attempt_note}），重试"
            on_update()
            continue
        if isinstance(result, dict):
            try:
                total_duration += float(result.get("duration") or 0.0)
            except (TypeError, ValueError):
                pass
        kind, reason = classify_batch_result(result, uploaded)
        if kind == "done":
            batch["status"] = STATUS_DONE
            batch["reason"] = ""
            batch["duration_seconds"] = round(total_duration, 3)
            batch["timeout_seconds"] = timeout
            _prune_runner_result_copy(batch_dir)
            return batch["status"], batch["reason"]
        if kind == "failed":
            batch["status"] = STATUS_FAILED
            batch["reason"] = reason
            batch["duration_seconds"] = round(total_duration, 3)
            batch["timeout_seconds"] = timeout
            return batch["status"], batch["reason"]
        # incomplete：超时或记录数不符
        last_status = STATUS_INCOMPLETE
        last_reason = reason
        if attempts > retries:
            break
        if kind == "incomplete_timeout":
            timeout *= 2
        batch["timeout_seconds"] = timeout
        batch["reason"] = f"第 {attempts} 次未完成（{reason}），重试"
        on_update()

    batch["status"] = last_status
    batch["reason"] = last_reason
    batch["duration_seconds"] = round(total_duration, 3)
    batch["timeout_seconds"] = timeout
    return batch["status"], batch["reason"]


def _cmd_run(args: argparse.Namespace) -> int:
    iter_dir = Path(args.iter_dir).resolve()
    _update_run_progress(
        iter_dir, args.class_name, state="running", pid=os.getpid(),
        started_epoch=time.time(), started_at=_now_iso(),
        finished_epoch=None, exit_code=None, command="run")
    try:
        code = _run_batches(args, iter_dir)
    except BaseException:
        _update_run_progress(
            iter_dir, args.class_name, state="crashed", finished_epoch=time.time())
        raise
    _update_run_progress(
        iter_dir, args.class_name, state="finished", exit_code=code,
        finished_epoch=time.time(), finished_at=_now_iso())
    return code


def _run_batches(args: argparse.Namespace, iter_dir: Path) -> int:
    path = _plan_path(iter_dir, args.class_name)
    if not path.is_file():
        print(json.dumps({"ok": False, "error": f"批次计划不存在: {path}"}, ensure_ascii=False))
        return 2
    plan = _load_json(path)
    problem = _source_mismatch(plan, iter_dir, args.class_name)
    if problem:
        print(json.dumps({"ok": False, "error": problem}, ensure_ascii=False))
        return 2
    params = plan.get("params") or {}
    doc = _resolve_doc(iter_dir, args.doc)
    operator = _resolve_operator(iter_dir, doc, args.operator)
    server_config = args.server_config or "servers.json"

    def _save() -> None:
        plan["updated_at"] = _now_iso()
        _atomic_write_json(path, plan)

    results: List[Dict[str, Any]] = []
    stopped: Optional[Dict[str, Any]] = None
    for batch in plan.get("batches") or []:
        status = batch.get("status")
        if status == STATUS_SKIPPED:
            results.append({"batch_id": batch["batch_id"], "status": status, "reason": batch.get("reason", "")})
            continue
        if status == STATUS_DONE:
            results.append({"batch_id": batch["batch_id"], "status": status, "reason": ""})
            continue
        if status == STATUS_RUNNING:
            batch["reason"] = "上次运行中断（running），按 pending 重做"
        batch["status"] = STATUS_RUNNING
        batch["started_epoch"] = time.time()
        _save()
        final_status, reason = run_batch(
            batch, plan=plan, iter_dir=iter_dir, class_name=args.class_name,
            doc=doc, operator=operator, server_config=server_config, on_update=_save,
        )
        _save()
        results.append({"batch_id": batch["batch_id"], "status": final_status, "reason": reason})
        if final_status in (STATUS_FAILED, STATUS_INCOMPLETE):
            stopped = {"batch_id": batch["batch_id"], "status": final_status, "reason": reason}
            break

    all_done = all(
        b.get("status") in (STATUS_DONE, STATUS_SKIPPED)
        for b in (plan.get("batches") or [])
    )
    payload = {
        "ok": all_done,
        "class": args.class_name,
        "plan": str(path),
        "batches": results,
        "stopped": stopped,
        "all_done": all_done,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if all_done else 2


# ── merge ───────────────────────────────────────────────────────────────────


def _concat_logs(parts: Sequence[Tuple[str, str]]) -> str:
    chunks = []
    for batch_id, text in parts:
        chunks.append(f"===== batch {batch_id} =====\n{text or ''}")
    return _truncate_log("\n\n".join(chunks))


def _merge_task_report(results: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Dict[str, Any]:
    """results: [(batch, batch_result)]，按批顺序合并 task_report_data。"""
    report_path = None
    sheet_name = None
    parse_error = None
    record_count = 0
    passed = 0
    failed = 0
    report_records: List[Any] = []
    for batch, result in results:
        trd = result.get("task_report_data")
        trd = trd if isinstance(trd, dict) else {}
        if report_path is None and trd.get("report_path"):
            report_path = trd.get("report_path")
        if sheet_name is None and trd.get("sheet_name"):
            sheet_name = trd.get("sheet_name")
        if parse_error is None and str(trd.get("parse_error") or "").strip():
            parse_error = trd.get("parse_error")
        if isinstance(trd.get("record_count"), int):
            record_count += int(trd["record_count"])
        elif isinstance(result.get("records"), list):
            record_count += len(result["records"])
        if isinstance(trd.get("passed"), int):
            passed += int(trd["passed"])
        else:
            passed += int(result.get("passed") or 0)
        if isinstance(trd.get("failed"), int):
            failed += int(trd["failed"])
        else:
            failed += int(result.get("failed") or 0)
        if isinstance(trd.get("report_records"), list):
            report_records.extend(trd["report_records"])
    return {
        "report_path": report_path,
        "sheet_name": sheet_name,
        "record_count": record_count,
        "passed": passed,
        "failed": failed,
        "report_records": report_records,
        "parse_error": parse_error,
    }


def _merge_plog(
    logs_root: Path,
    results: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
) -> Dict[str, Any]:
    plog_dir = logs_root / "plog"
    raw_root = plog_dir / "raw"
    error_summary = plog_dir / "error_summary.log"
    manifest_path = plog_dir / "manifest.json"
    # 合并输出目录先清空：只保留本轮各批的原始日志，不残留上一次合并的旧文件
    if raw_root.is_dir():
        shutil.rmtree(raw_root)
    raw_root.mkdir(parents=True, exist_ok=True)
    error_chunks: List[str] = []
    per_batch: List[Dict[str, Any]] = []
    statuses: List[str] = []
    collection_errors: List[str] = []
    file_count = 0
    error_count = 0
    remote_dir = ""
    for batch, result in results:
        plog = result.get("plog") if isinstance(result.get("plog"), dict) else {}
        status = str(plog.get("status") or "not_attempted")
        statuses.append(status)
        if not remote_dir and str(plog.get("remote_plog_dir") or "").startswith("/"):
            remote_dir = str(plog["remote_plog_dir"])
        file_count += int(plog.get("file_count") or 0)
        error_count += int(plog.get("error_count") or 0)
        if plog.get("collection_error"):
            collection_errors.append(f"{batch['batch_id']}: {plog['collection_error']}")
        source_raw = Path(str(plog.get("raw_dir") or "")) if plog.get("raw_dir") else None
        target_raw = raw_root / batch["dir"]
        copied = False
        if source_raw is not None and source_raw.is_dir():
            target_raw.mkdir(parents=True, exist_ok=True)
            for entry in sorted(source_raw.rglob("*")):
                if entry.is_file():
                    rel = entry.relative_to(source_raw)
                    destination = target_raw / rel
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(entry, destination)
            copied = True
        else:
            target_raw.mkdir(parents=True, exist_ok=True)
        summary_path = Path(str(plog.get("error_summary") or "")) if plog.get("error_summary") else None
        text = ""
        if summary_path is not None and summary_path.is_file():
            text = summary_path.read_text(encoding="utf-8", errors="replace")
        error_chunks.append(f"===== batch {batch['batch_id']} ({batch['dir']}) =====\n{text}")
        per_batch.append({
            "batch_id": batch["batch_id"],
            "status": status,
            "file_count": int(plog.get("file_count") or 0),
            "error_count": int(plog.get("error_count") or 0),
            "raw_dir": str(target_raw.resolve()),
            "source_raw_dir": str(source_raw) if source_raw is not None else None,
            "raw_copied": copied,
        })
    error_summary.write_text("\n\n".join(error_chunks), encoding="utf-8")
    if not statuses:
        merged_status = "not_attempted"
    elif "error" in statuses:
        merged_status = "error"
    elif "missing" in statuses:
        merged_status = "missing"
    elif all(s == "disabled" for s in statuses):
        merged_status = "disabled"
    elif all(s == "not_applicable" for s in statuses):
        merged_status = "not_applicable"
    elif "not_attempted" in statuses:
        merged_status = "not_attempted"
    else:
        merged_status = "collected"
    collection_error = ""
    if merged_status in ("error", "missing"):
        collection_error = "; ".join(collection_errors) or f"批次 PLOG 状态: {statuses}"
    manifest_payload = {
        "status": merged_status,
        "remote_plog_dir": remote_dir or "/root/ascend/log/debug",
        "file_count": file_count,
        "error_count": error_count,
        "batches": per_batch,
        "note": "合并 PLOG：error_summary 为各批串接；raw 下按批目录复制原始日志",
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "status": merged_status,
        "remote_plog_dir": remote_dir or "/root/ascend/log/debug",
        "local_dir": str(plog_dir.resolve()),
        "raw_dir": str(raw_root.resolve()),
        "error_summary": str(error_summary.resolve()),
        "manifest": str(manifest_path.resolve()),
        "file_count": file_count,
        "error_count": error_count,
        "grep_exit_code": 0,
        "tar_exit_code": 0,
        "collection_error": collection_error,
    }


def merge_batches(
    plan: Dict[str, Any],
    *,
    iter_dir: Path,
    class_name: str,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """合并全部 done 批次；未全部完成返回 (None, 原因)。"""
    errors: List[str] = []
    batches = plan.get("batches") or []
    unfinished = [
        f"{b['batch_id']}={b.get('status')}"
        for b in batches
        if b.get("status") not in (STATUS_DONE, STATUS_SKIPPED)
    ]
    if unfinished:
        return None, [f"批次未全部完成，不写合并结果: {', '.join(unfinished)}"]

    loaded: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for batch in batches:
        if batch.get("status") == STATUS_SKIPPED:
            continue
        result_path = _class_dir(iter_dir, class_name) / batch["dir"] / "execution_result.json"
        try:
            result = _load_json(result_path)
        except (OSError, ValueError) as exc:
            errors.append(f"{batch['batch_id']}: 无法读取 {result_path} ({exc})")
            continue
        if not isinstance(result, dict):
            errors.append(f"{batch['batch_id']}: execution_result.json 不是对象")
            continue
        loaded.append((batch, result))
    if errors:
        return None, errors
    if not loaded:
        return None, ["没有可合并的批次（全部 skipped？）"]

    passed = sum(int(result.get("passed") or 0) for _, result in loaded)
    failed = sum(int(result.get("failed") or 0) for _, result in loaded)
    total = sum(int(result.get("total") or 0) for _, result in loaded)
    if passed + failed != total:
        # 以各批 passed/failed 为准（既有执行结果保证 passed + failed == total）
        total = passed + failed
    records: List[Any] = []
    for _, result in loaded:
        if isinstance(result.get("records"), list):
            records.extend(result["records"])

    class_dir = _class_dir(iter_dir, class_name)
    logs_root = _logs_root(iter_dir, class_name, class_dir)
    plog = _merge_plog(logs_root, loaded)

    source_path = Path(plan.get("source_path")
                       or resolve(iter_dir, plan.get("source") or CLASS_CASES[class_name]))
    input_artifacts: Dict[str, Any] = {}
    for name, path in (
        ("constraints", iter_dir / "constraints.json"),
        ("cases_json", source_path),
    ):
        fp = _fingerprint(path)
        if fp is not None:
            input_artifacts[name] = fp
    for batch in batches:
        if batch.get("status") == STATUS_SKIPPED:
            continue
        batch_dir = _class_dir(iter_dir, class_name) / batch["dir"]
        prefix = f"batch_{batch['batch_id']}"
        for name, path in (
            ("cases_json", batch_dir / "cases.json"),
            ("cases_executor", batch_dir / "cases_executor.py"),
            ("cases_expanded", batch_dir / "cases_expanded.json"),
            ("constraints", batch_dir / "constraints.json"),
        ):
            fp = _fingerprint(path)
            if fp is not None:
                input_artifacts[f"{prefix}_{name}"] = fp

    first = loaded[0][1]
    merged: Dict[str, Any] = {
        "status": "success" if failed == 0 else "failed",
        "mode": str(first.get("mode") or "real"),
        "passed": passed,
        "failed": failed,
        "total": total,
        "records": records,
        "engine_error": "",
        "duration": round(sum(float(result.get("duration") or 0.0) for _, result in loaded), 3),
        "stdout": _concat_logs([(b["batch_id"], str(r.get("stdout") or "")) for b, r in loaded]),
        "stderr": _concat_logs([(b["batch_id"], str(r.get("stderr") or "")) for b, r in loaded]),
        "log_content": _concat_logs(
            [(b["batch_id"], str(r.get("log_content") or "")) for b, r in loaded]),
        "task_report_data": _merge_task_report(loaded),
        "plog": plog,
        "batches": [
            {
                "batch_id": b["batch_id"],
                "dir": b["dir"],
                "kind": b.get("kind", ""),
                "case_count": len(b.get("case_indexes") or []),
                "status": b.get("status"),
                "duration_seconds": b.get("duration_seconds", 0.0),
            }
            for b, _ in loaded
        ],
        "input_artifacts": input_artifacts,
    }
    merged["execution_strategy"] = first.get("execution_strategy") or "default"
    return merged, []


def _cleanup_after_merge(plan: Dict[str, Any], *, iter_dir: Path, class_name: str) -> None:
    """合并成功后清掉本类批次目录里的多余产物（见模块 docstring「产物清理」）。"""
    for batch in plan.get("batches") or []:
        if not isinstance(batch, dict):
            continue
        dir_name = batch.get("dir")
        if not isinstance(dir_name, str) or not dir_name or Path(dir_name).name != dir_name:
            continue
        batch_dir = _class_dir(iter_dir, class_name) / dir_name
        if not batch_dir.is_dir():
            continue
        status = batch.get("status")
        if status == STATUS_DONE:
            _prune_runner_result_copy(batch_dir)
        elif status == STATUS_SKIPPED and not (batch_dir / "execution_result.json").is_file():
            shutil.rmtree(batch_dir, ignore_errors=True)


def _cmd_merge(args: argparse.Namespace) -> int:
    iter_dir = Path(args.iter_dir).resolve()
    path = _plan_path(iter_dir, args.class_name)
    if not path.is_file():
        print(json.dumps({"ok": False, "error": f"批次计划不存在: {path}"}, ensure_ascii=False))
        return 2
    plan = _load_json(path)
    problem = _source_mismatch(plan, iter_dir, args.class_name)
    if problem:
        print(json.dumps({"ok": False, "error": problem}, ensure_ascii=False))
        return 2
    merged, errors = merge_batches(plan, iter_dir=iter_dir, class_name=args.class_name)
    if merged is None:
        print(json.dumps({"ok": False, "errors": errors}, ensure_ascii=False, indent=2))
        return 2
    try:
        from scripts.validate_artifacts import validate_execution
    except ModuleNotFoundError:  # pragma: no cover - 脚本目录方式运行
        sys.path.insert(0, str(ROOT / "scripts"))
        from validate_artifacts import validate_execution  # type: ignore
    validation_errors = validate_execution(merged)
    if validation_errors:
        print(json.dumps({
            "ok": False,
            "errors": [f"合并结果未通过 validate_artifacts execution: {e}" for e in validation_errors],
        }, ensure_ascii=False, indent=2))
        return 2
    target = (Path(args.output) if args.output
              else _result_path(iter_dir, args.class_name, _class_dir(iter_dir, args.class_name)))
    _atomic_write_json(target, merged)
    _cleanup_after_merge(plan, iter_dir=iter_dir, class_name=args.class_name)
    print(json.dumps({
        "ok": True,
        "target": str(target),
        "class": args.class_name,
        "status": merged["status"],
        "passed": merged["passed"],
        "failed": merged["failed"],
        "total": merged["total"],
        "batches": [b["batch_id"] for b in merged["batches"]],
        "plog_status": merged["plog"]["status"],
    }, ensure_ascii=False, indent=2))
    return 0


# ── launch / status / watch ─────────────────────────────────────────────────


def _running_class(iter_dir: Path) -> Optional[str]:
    """仍在跑的类别（run_progress 记 running 且进程活着）。"""
    for class_name in CLASSES:
        progress = _load_optional(_run_progress_path(iter_dir, class_name))
        if (isinstance(progress, dict) and progress.get("state") == "running"
                and _pid_alive(progress.get("pid"))):
            return class_name
    return None


def _cmd_launch(args: argparse.Namespace) -> int:
    """把 run 作为脱离会话的子进程启动后立即返回（不占锁、不等待）。"""
    iter_dir = Path(args.iter_dir).resolve()
    class_name = args.class_name
    path = _plan_path(iter_dir, class_name)
    if not path.is_file():
        print(json.dumps({"ok": False, "error": f"批次计划不存在: {path}"}, ensure_ascii=False))
        return 2
    plan = _load_json(path)
    problem = _source_mismatch(plan, iter_dir, class_name)
    if problem:
        print(json.dumps({"ok": False, "error": problem}, ensure_ascii=False))
        return 2
    if not [b for b in (plan.get("batches") or [])
            if isinstance(b, dict) and b.get("status") != STATUS_SKIPPED]:
        print(json.dumps({"ok": False, "error": "没有可执行的批次（全部 skipped）"},
                         ensure_ascii=False))
        return 2
    running = _running_class(iter_dir)
    if running:
        print(json.dumps({
            "ok": False,
            "error": f"{running} 类批次仍在运行，同一轮不能同时启动另一类",
        }, ensure_ascii=False))
        return 2
    if _lock_busy(iter_dir):
        print(json.dumps({
            "ok": False, "error": "同一轮已有 plan / run / merge 在执行",
        }, ensure_ascii=False))
        return 2
    for name in CLASSES:
        _settle_runner(iter_dir, name)

    cmd = [sys.executable, str(Path(__file__).resolve()),
           "run", "--iter-dir", str(iter_dir), "--class", class_name]
    for name, value in (("--doc", args.doc), ("--operator", args.operator),
                        ("--server-config", args.server_config)):
        if value:
            cmd.extend([name, value])
    console_log = _console_log_path(iter_dir, class_name)
    console_log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    popen_kwargs: Dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stderr": subprocess.STDOUT,
        "close_fds": True,
        "env": env,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = _CREATE_BREAKAWAY_FROM_JOB | _CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
    breakaway = "ok"
    fp = console_log.open("ab")
    try:
        try:
            proc = subprocess.Popen(cmd, stdout=fp, **popen_kwargs)
        except OSError as exc:
            # 启动方的作业对象禁止脱离时退回普通启动（仍然立即返回，只是没脱离作业对象）
            popen_kwargs.pop("creationflags", None)
            popen_kwargs.pop("start_new_session", None)
            proc = subprocess.Popen(cmd, stdout=fp, **popen_kwargs)
            breakaway = f"fallback（脱离作业对象失败: {exc}）"
    finally:
        fp.close()

    current = _load_optional(_run_progress_path(iter_dir, class_name))
    if (isinstance(current, dict) and current.get("pid") == proc.pid
            and current.get("state") in ("finished", "crashed")):
        marker = current  # 子进程已经跑完，不要用 running 覆盖
    else:
        marker = _update_run_progress(
            iter_dir, class_name, state="running", pid=proc.pid,
            started_epoch=time.time(), started_at=_now_iso(),
            finished_epoch=None, exit_code=None, command="run",
            console_log=str(console_log), breakaway=breakaway)
    print(json.dumps({"ok": True, "class": class_name, **marker}, ensure_ascii=False))
    return 0


def _batch_cases(batch: Dict[str, Any]) -> int:
    return len(batch.get("case_indexes") or [])


def _eta_seconds(batches: Sequence[Dict[str, Any]], now: float) -> Optional[float]:
    """按已完成批次的实际耗时估剩余时间（同 kind 优先，没有同 kind 就用全体平均）。"""
    by_kind: Dict[str, List[float]] = {}
    done_all: List[float] = []
    for batch in batches:
        if batch.get("status") != STATUS_DONE:
            continue
        duration = batch.get("duration_seconds")
        if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0:
            by_kind.setdefault(str(batch.get("kind") or ""), []).append(float(duration))
            done_all.append(float(duration))
    if not done_all:
        return None
    overall = sum(done_all) / len(done_all)
    eta = 0.0
    for batch in batches:
        status = batch.get("status")
        if status in (STATUS_DONE, STATUS_SKIPPED):
            continue
        durations = by_kind.get(str(batch.get("kind") or ""))
        estimate = sum(durations) / len(durations) if durations else overall
        if status == STATUS_RUNNING:
            started = batch.get("started_epoch")
            if isinstance(started, (int, float)) and not isinstance(started, bool):
                estimate = max(0.0, estimate - max(0.0, now - float(started)))
        eta += estimate
    return eta


def _format_duration(seconds: Any) -> str:
    try:
        total = int(round(float(seconds)))
    except (TypeError, ValueError):
        return "?"
    if total < 60:
        return f"{total}s"
    if total < 3600:
        return f"{total // 60}m"
    return f"{total // 3600}h{(total % 3600) // 60:02d}m"


def _format_status_line(payload: Dict[str, Any]) -> str:
    """一行文本进度：每类一段「已完成用例/应执行用例 (百分比) 已完成批/总批 状态 …」。"""
    elapsed = payload.get("elapsed_seconds")
    head = (f"elapsed={float(elapsed):.1f}s"
            if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool)
            else "elapsed=?")
    if payload.get("locked"):
        head += " locked=true"
    segments: List[str] = []
    for entry in payload.get("classes") or []:
        if not entry.get("plan"):
            continue
        total_cases = int(entry.get("total_cases") or 0)
        done_cases = int(entry.get("done_cases") or 0)
        total_batches = int(entry.get("runnable_batches") or 0)
        done_batches = int(entry.get("done_batches") or 0)
        percent = int(round(done_cases / total_cases * 100)) if total_cases else 0
        segment = (f"{entry.get('class')} {done_cases}/{total_cases} ({percent}%) "
                   f"{done_batches}/{total_batches}批")
        skipped = int(entry.get("skipped_batches") or 0)
        if skipped:
            segment += f" (+{skipped} skipped)"
        runner_state = (entry.get("runner") or {}).get("state")
        current = entry.get("current")
        stopped = entry.get("stopped")
        if runner_state == "running":
            segment += " running"
            if isinstance(current, dict):
                kind = str(current.get("kind") or "")
                kind_text = f" {kind}" if kind and kind != "normal" else ""
                segment += f" {current.get('batch_id')}{kind_text}({current.get('cases')}条)"
                timeout = current.get("timeout_seconds")
                if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
                    batch_elapsed = current.get("elapsed_seconds")
                    elapsed_text = (
                        f"{int(round(float(batch_elapsed)))}s"
                        if isinstance(batch_elapsed, (int, float))
                        and not isinstance(batch_elapsed, bool) else "?")
                    segment += f" {elapsed_text}/{int(round(float(timeout)))}s"
            eta = entry.get("eta_seconds")
            if isinstance(eta, (int, float)) and not isinstance(eta, bool):
                segment += f" eta≈{_format_duration(eta)}"
        elif not entry.get("unfinished"):
            segment += " done"
        elif runner_state == "ended":
            segment += " ended（进程已不在，日志 run_console.log）"
        elif runner_state == "crashed":
            segment += " crashed（进程异常退出，日志 run_console.log）"
        elif runner_state == "finished":
            segment += " stopped"
            if isinstance(stopped, dict):
                segment += f" {stopped.get('batch_id')} {stopped.get('status')}"
                reason = str(stopped.get("reason") or "")
                if reason:
                    segment += f": {reason[:60]}{'…' if len(reason) > 60 else ''}"
        else:
            segment += " pending"
        segments.append(segment)
    return f"{head} | " + " | ".join(segments) if segments else head


def _class_status(iter_dir: Path, class_name: str) -> Dict[str, Any]:
    plan_path = _plan_path(iter_dir, class_name)
    plan = _load_optional(plan_path)
    batches: List[Dict[str, Any]] = []
    if isinstance(plan, dict):
        batches = [b for b in (plan.get("batches") or []) if isinstance(b, dict)]
    counts: Dict[str, int] = {}
    unfinished: List[str] = []
    runnable = 0
    total_cases = 0
    done_cases = 0
    for batch in batches:
        status = str(batch.get("status"))
        counts[status] = counts.get(status, 0) + 1
        if status != STATUS_SKIPPED:
            runnable += 1
            total_cases += _batch_cases(batch)
            if status == STATUS_DONE:
                done_cases += _batch_cases(batch)
            else:
                unfinished.append(str(batch.get("batch_id")))
    progress = _load_optional(_run_progress_path(iter_dir, class_name))
    progress = progress if isinstance(progress, dict) else {}
    recorded = progress.get("state")
    pid = progress.get("pid")
    alive = recorded == "running" and _pid_alive(pid)
    if recorded == "running":
        state = "running" if alive else "ended"  # ended：进程没了且没记退出码
    elif recorded in ("finished", "crashed"):
        state = str(recorded)
    else:
        state = "idle"
    console_log = (Path(progress["console_log"]) if progress.get("console_log")
                   else _console_log_path(iter_dir, class_name))
    runner: Dict[str, Any] = {
        "state": state,
        "pid": pid,
        "pid_alive": alive,
        "exit_code": progress.get("exit_code"),
        "started_at": progress.get("started_at"),
        "finished_at": progress.get("finished_at"),
        "console_log": str(console_log),
    }
    tail = _log_tail(console_log, limit=600)
    if tail:
        runner["log_tail"] = tail

    now = time.time()
    started_epoch = progress.get("started_epoch")
    finished_epoch = progress.get("finished_epoch")
    elapsed: Optional[float] = None
    if isinstance(started_epoch, (int, float)) and not isinstance(started_epoch, bool):
        if isinstance(finished_epoch, (int, float)) and not isinstance(finished_epoch, bool):
            end = float(finished_epoch)
        elif state == "ended":
            # 进程已不在又没记结束时刻：按最后一次写入时间算，耗时不随查询时刻增长
            last = _last_write_epoch(
                console_log, _run_progress_path(iter_dir, class_name), plan_path)
            end = last if last is not None else now
        else:
            end = now
        elapsed = round(max(0.0, end - float(started_epoch)), 1)

    current: Optional[Dict[str, Any]] = None
    for batch in batches:
        if batch.get("status") == STATUS_RUNNING:
            batch_started = batch.get("started_epoch")
            batch_elapsed = (round(max(0.0, now - float(batch_started)), 1)
                             if isinstance(batch_started, (int, float))
                             and not isinstance(batch_started, bool) else None)
            current = {
                "batch_id": batch.get("batch_id"),
                "kind": batch.get("kind", ""),
                "cases": _batch_cases(batch),
                "timeout_seconds": batch.get("timeout_seconds"),
                "elapsed_seconds": batch_elapsed,
            }
            break
    stopped: Optional[Dict[str, Any]] = None
    if state == "finished" and unfinished:
        first = next((b for b in batches
                      if b.get("status") not in (STATUS_DONE, STATUS_SKIPPED)), None)
        if first is not None:
            stopped = {
                "batch_id": first.get("batch_id"),
                "status": first.get("status"),
                "reason": str(first.get("reason") or ""),
            }
    return {
        "class": class_name,
        "plan": str(plan_path) if isinstance(plan, dict) else None,
        "status_counts": counts,
        "runnable_batches": runnable,
        "done_batches": counts.get(STATUS_DONE, 0),
        "skipped_batches": counts.get(STATUS_SKIPPED, 0),
        "total_cases": total_cases,
        "done_cases": done_cases,
        "unfinished": unfinished,
        "all_done": isinstance(plan, dict) and not unfinished,
        "current": current,
        "stopped": stopped,
        "eta_seconds": _eta_seconds(batches, now) if state == "running" else None,
        "elapsed_seconds": elapsed,
        "runner": runner,
    }


def _status_payload(iter_dir: Path, class_name: Optional[str]) -> Dict[str, Any]:
    classes = [class_name] if class_name else list(CLASSES)
    entries = [_class_status(iter_dir, name) for name in classes]
    elapsed: Optional[float] = None
    for entry in entries:
        value = entry.get("elapsed_seconds")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if (entry.get("runner") or {}).get("state") == "running":
            elapsed = value
            break
        elapsed = value if elapsed is None else max(elapsed, value)
    return {
        "iter_dir": str(iter_dir),
        "locked": _lock_busy(iter_dir),
        "elapsed_seconds": elapsed,
        "classes": entries,
    }


def _cmd_status(args: argparse.Namespace) -> int:
    iter_dir = Path(args.iter_dir).resolve()
    payload = _status_payload(iter_dir, args.class_name)
    if args.json:
        print(json.dumps({"ok": True, **payload}, ensure_ascii=False, indent=2))
    else:
        print(_format_status_line(payload), flush=True)
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    """按间隔采样；没有批次在跑且没人持锁时退出。"""
    if args.interval <= 0:
        print(json.dumps({"ok": False, "error": "--interval 必须大于 0"},
                         ensure_ascii=False))
        return 2
    iter_dir = Path(args.iter_dir).resolve()
    while True:
        payload = _status_payload(iter_dir, args.class_name)
        if args.json:
            line = {
                "locked": payload["locked"],
                "classes": {
                    c["class"]: {
                        "unfinished": c["unfinished"],
                        "runner": c["runner"]["state"],
                        "exit_code": c["runner"]["exit_code"],
                    }
                    for c in payload["classes"]
                },
            }
            print(json.dumps(line, ensure_ascii=False), flush=True)
        else:
            print(_format_status_line(payload), flush=True)
        if not payload["locked"] and all(
                c["runner"]["state"] != "running" for c in payload["classes"]):
            return 0
        time.sleep(args.interval)


# ── CLI ─────────────────────────────────────────────────────────────────────


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--iter-dir", required=True)
    parser.add_argument("--class", dest="class_name", choices=CLASSES, default="normal")
    parser.add_argument("--doc", default=None, help="算子文档快照；缺省取 run_state.operator_doc 或 inputs/*.md")
    parser.add_argument("--operator", default=None, help="算子名；缺省取 constraints.json.operator_name")
    parser.add_argument("--server-config", default="servers.json")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ATK 覆盖规则多用例 / 大占用用例分批执行")
    sub = parser.add_subparsers(dest="command", required=True)

    plan_p = sub.add_parser("plan", help="切分批次并写 batch_plan.json")
    plan_p.add_argument("--iter-dir", required=True)
    plan_p.add_argument("--class", dest="class_name", choices=CLASSES, default="normal")
    plan_p.add_argument("--cases", default=None, help="用例文件；缺省按 class 取 iter 目录下固定文件名")
    plan_p.add_argument("--max-cases", type=int, default=None, help="每批条数上限；0=不限")
    plan_p.add_argument("--max-bytes", type=int, default=None, help="每批估算字节上限；0=不限")
    plan_p.add_argument("--large-bytes", type=int, default=None, help="超过即单独成批；0=不启用")
    plan_p.add_argument("--smoke-cases", type=int, default=None, help="冒烟批条数；0=不要冒烟批")
    plan_p.add_argument("--run-timeout", type=float, default=None, help="普通批超时（秒）")
    plan_p.add_argument("--large-run-timeout", type=float, default=None, help="大占用批超时（秒）")
    plan_p.add_argument("--retry-on-timeout", type=int, default=None, help="超时/记录数不足重试次数")
    plan_p.add_argument("--include-metadata-only", action="store_true",
                        help="把 metadata_only 用例也编入批次（缺省剔除并记入 excluded）")
    plan_p.add_argument("--exclude-special-rules", default=None, help="逗号分隔特殊值规则 id")
    plan_p.add_argument("--exclude-invalid-rules", default=None, help="逗号分隔异常值规则 id")
    plan_p.add_argument("--skip-batch", action="append", default=None,
                        help="把指定批次标 skipped（可重复）")
    plan_p.add_argument("--fresh", action="store_true",
                        help="不沿用上一版计划里已 done / skipped 的批次")
    plan_p.set_defaults(func=_cmd_plan, takes_lock=True)

    run_p = sub.add_parser("run", help="按计划串行执行批次（跳过 done；再次运行即续跑）")
    _add_run_options(run_p)
    run_p.set_defaults(func=_cmd_run, takes_lock=True)

    merge_p = sub.add_parser("merge", help="全部批次 done 后合并执行结果")
    merge_p.add_argument("--iter-dir", required=True)
    merge_p.add_argument("--class", dest="class_name", choices=CLASSES, default="normal")
    merge_p.add_argument("--output", default=None, help="合并结果路径；缺省写 iter 下固定文件名")
    merge_p.set_defaults(func=_cmd_merge, takes_lock=True)

    launch_p = sub.add_parser("launch", help="把 run 作为脱离会话的子进程启动后立即返回")
    _add_run_options(launch_p)
    launch_p.set_defaults(func=_cmd_launch)

    status_p = sub.add_parser("status", help="查看批次状态与 run 是否还在跑（只读）")
    status_p.add_argument("--iter-dir", required=True)
    status_p.add_argument("--class", dest="class_name", choices=CLASSES, default=None)
    status_p.add_argument("--json", action="store_true",
                          help="输出完整 JSON（默认一行文本进度）")
    status_p.set_defaults(func=_cmd_status)

    watch_p = sub.add_parser("watch", help="按间隔采样 status，直到没有批次在跑")
    watch_p.add_argument("--iter-dir", required=True)
    watch_p.add_argument("--class", dest="class_name", choices=CLASSES, default=None)
    watch_p.add_argument("--interval", type=float, default=60.0, help="采样间隔（秒）")
    watch_p.add_argument("--json", action="store_true",
                         help="输出完整 JSON（默认一行文本进度）")
    watch_p.set_defaults(func=_cmd_watch)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _setup_stdout()
    parser = _build_parser()
    args = parser.parse_args(argv)
    locks: List[_IterLock] = []
    if getattr(args, "takes_lock", False):
        iter_dir = Path(args.iter_dir).resolve()
        for path in _lock_paths(iter_dir):
            lock = _IterLock(iter_dir, args.command, path=path)
            try:
                lock.acquire()
            except _LockBusy as exc:
                for held in locks:
                    held.release()
                print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
                return 2
            locks.append(lock)
        _settle_runner(iter_dir, args.class_name)
    try:
        return int(args.func(args))
    finally:
        for lock in locks:
            lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
