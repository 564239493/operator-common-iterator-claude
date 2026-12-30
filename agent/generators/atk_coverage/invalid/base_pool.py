# -*- coding: UTF-8 -*-
"""INVALID 基准用例池：读取/现生成、基准复查、截断。"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.generators.negative_case_generator.generator import _load_base_cases

from .verify import Evaluator, base_recheck


@dataclass
class BasePool:
    payloads: List[Dict[str, Any]] = field(default_factory=list)
    source: str = ""
    generated: bool = False
    n_requested: int = 0
    shortfall: int = 0
    truncated: int = 0
    generation_error: str = ""
    rejected: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[Dict[str, Any]] = field(default_factory=list)


def _payload_from_object(item: Any) -> Optional[Dict[str, Any]]:
    if isinstance(item, dict):
        return copy.deepcopy(item)
    dump_json = getattr(item, "model_dump_json", None)
    if callable(dump_json):
        try:
            return json.loads(dump_json(serialize_as_any=True))
        except Exception:  # noqa: BLE001
            try:
                return json.loads(dump_json())
            except Exception:
                return None
    dump = getattr(item, "model_dump", None)
    if callable(dump):
        try:
            return copy.deepcopy(dump())
        except Exception:  # noqa: BLE001
            return None
    return None


def payloads_from_source(base_cases: Any) -> List[Dict[str, Any]]:
    if isinstance(base_cases, (str, Path)):
        return _load_base_cases(base_cases)
    raw = base_cases
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        raise ValueError("base_cases 必须是 cases 数组或 cases.json 路径")
    payloads: List[Dict[str, Any]] = []
    for item in raw:
        payload = _payload_from_object(item)
        if payload is not None:
            payloads.append(payload)
    return payloads


def _generate_payloads(effective, n_requested: int, seed: int) -> tuple:
    from ..common import load_spec as load_normal_spec
    from ..generate import run_direct_generation

    try:
        effective_copy = effective.model_copy(deep=True)
    except Exception:  # noqa: BLE001
        effective_copy = copy.deepcopy(effective)
    normal_spec = load_normal_spec()
    cases, _plan, _model, report = run_direct_generation(
        effective_copy, spec=normal_spec, n=n_requested, seed=seed)
    payloads: List[Dict[str, Any]] = []
    for case in cases or []:
        payload = _payload_from_object(case)
        if payload is not None:
            payloads.append(payload)
    return payloads, {
        "n_requested": n_requested,
        "n_generated": len(cases or []),
        "n_kept_by_normal": len(payloads),
        "postcheck_rejected": len((report or {}).get("rejected") or []),
    }


def load_base_pool(effective, spec, ruleset, evaluator: Evaluator, *,
                   base_cases: Any = None,
                   source: str = "",
                   target_count: int = 0,
                   seed: int = 42,
                   base_pool_max: Optional[int] = None) -> BasePool:
    cap = int(base_pool_max if base_pool_max is not None else spec.base_pool_max)
    cap = max(1, cap)
    pool = BasePool(source=source)
    if base_cases is not None:
        raw_payloads = payloads_from_source(base_cases)
        pool.source = source or "provided"
    else:
        if int(target_count) <= 0:
            pool.source = "not_needed"
            return pool
        n_requested = min(int(target_count), cap)
        pool.generated = True
        pool.n_requested = n_requested
        try:
            raw_payloads, generate_info = _generate_payloads(effective, n_requested, seed)
            pool.notes.append({"kind": "base_generation", **generate_info})
        except Exception as exc:  # noqa: BLE001 - 记下生成失败的原因
            raw_payloads = []
            pool.generation_error = f"{type(exc).__name__}: {exc}"
            pool.notes.append({
                "kind": "base_generation_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "n_requested": n_requested,
            })
        pool.source = "generated"

    accepted: List[Dict[str, Any]] = []
    for index, payload in enumerate(raw_payloads):
        ok, problems = base_recheck(payload, evaluator, spec)
        if not ok:
            pool.rejected.append({
                "index": index,
                "base_case_id": payload.get("id"),
                "problems": problems[:8],
            })
            continue
        accepted.append(payload)

    if len(accepted) > cap:
        pool.truncated = len(accepted) - cap
        accepted = accepted[:cap]
    pool.payloads = accepted
    if pool.generated:
        pool.shortfall = max(0, pool.n_requested - len(accepted))
    if pool.truncated:
        pool.notes.append({"kind": "base_pool_truncated", "kept": cap,
                           "truncated": pool.truncated})
    return pool
