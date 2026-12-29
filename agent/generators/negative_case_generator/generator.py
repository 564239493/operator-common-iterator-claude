# -*- coding: UTF-8 -*-
"""Negative (exception) case generation.

Pipeline
--------
1. choose one platform from ``constraints.json``;
2. build the rule inventory for that platform:
     * parameter-card domain fields (dtype / dimensions / format /
       array_length / allowed_range_value / is_optional)
     * ``constraints_in_parameters`` expressions
3. generate a small pool of valid base cases with the existing positive
   generator;
4. for each rule, mutate a valid base case (change one attribute), evaluate
   all rules with real Python semantics, and keep candidates that violate the
   target rule;
5. write ``cases_negative.json`` + manifest + coverage + meta (+ xlsx).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.generators.atk_common_utils.case_config import CaseConfig
from agent.generators.common_utils.logger_util import get_logger, init_logger
from agent.generators.operator_handle_main import single_operator_handle

from .evaluator import compile_rules, evaluate_case
from .models import Mutation, Rule
from .mutator import _is_tensor_entry, generate_mutations
from .rules import collect_rules, list_platforms, select_platform

SCHEMA_VERSION = "1.0"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _ensure_logger(log_dir: Path) -> None:
    try:
        get_logger()
    except Exception:
        log_dir.mkdir(parents=True, exist_ok=True)
        init_logger(
            log_name="negative_case_generator",
            log_dir=str(log_dir),
            console_output=False,
        )


def _validate_case_payload(payload: Dict[str, Any]) -> Tuple[bool, str]:
    try:
        CaseConfig(**payload)
        return True, ""
    except Exception as exc:
        return False, "%s: %s" % (type(exc).__name__, exc)


def _shape_lists(shape: Any) -> List[List[Any]]:
    if not isinstance(shape, list) or not shape:
        return []
    if isinstance(shape[0], list):
        return [s for s in shape if isinstance(s, list)]
    return [shape]


def _constructible(payload: Dict[str, Any]) -> Tuple[bool, str]:
    element_limit = 2_147_483_648
    for entry in payload.get("inputs") or []:
        if not isinstance(entry, dict):
            continue
        for shape in _shape_lists(entry.get("shape")):
            if len(shape) > 8:
                return False, "rank>8"
            product = 1
            for dim in shape:
                if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
                    return False, "shape dim must be a non-negative int"
                product *= dim
            if product > element_limit:
                return False, "element count exceeds limit"
        length = entry.get("length")
        if length is not None:
            if not isinstance(length, int) or isinstance(length, bool) or length < 0:
                return False, "length must be a non-negative int"
    return True, ""


def _case_hash(payload: Dict[str, Any]) -> str:
    normalized = copy.deepcopy(payload)
    normalized.pop("id", None)
    text = json.dumps(normalized, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dump_json(path: Path, payload: Any, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=indent, default=str),
        encoding="utf-8",
    )


def _sanitize(text: str, fallback: str = "platform") -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", text or "").strip("_")
    return cleaned[:60] or fallback


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# base cases
# ---------------------------------------------------------------------------


def _generate_base_cases(
    constraints: Dict[str, Any],
    platform: str,
    base_count: int,
    seed: int,
    work_dir: Path,
) -> List[Dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    cases, _operator_name = single_operator_handle(
        copy.deepcopy(constraints),
        platform=platform,
        case_num=base_count,
        jsonl_save_path=str(work_dir),
        combination_strategy="constructive",
        pict_enabled=True,
        seed=seed,
    )
    return [case.model_dump() for case in (cases or [])]


def _load_base_cases(source: Any) -> List[Dict[str, Any]]:
    """Load positive cases produced earlier in the same task.

    Accepts:
      * a ``.json`` file containing a JSON array (or ``{"cases": [...]}``)
      * a ``.jsonl`` file with one case JSON object per line
        (the format written by ``single_operator_handle``)
      * a directory containing exactly one ``.jsonl`` file
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            candidates = sorted(path.glob("*.jsonl"))
            if len(candidates) != 1:
                raise ValueError(
                    "base-cases directory must contain exactly one .jsonl file; "
                    "found: %s" % [p.name for p in candidates]
                )
            path = candidates[0]
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            data = []
            for line_no, line in enumerate(text.splitlines(), start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(
                        "invalid JSONL at %s:%d: %s" % (path, line_no, exc)
                    ) from exc
        else:
            data = json.loads(text)
    else:
        data = source
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        data = data["cases"]
    if not isinstance(data, list):
        raise ValueError("base cases must be a JSON array or JSONL of cases")
    payloads: List[Dict[str, Any]] = []
    for item in data:
        if isinstance(item, dict):
            payloads.append(copy.deepcopy(item))
    return payloads


# ---------------------------------------------------------------------------
# xlsx report
# ---------------------------------------------------------------------------


def _write_xlsx(
    path: Path,
    operator: str,
    platform: str,
    rules: List[Rule],
    manifest_cases: List[Dict[str, Any]],
) -> bool:
    try:
        from openpyxl import Workbook
    except Exception:
        return False
    workbook = Workbook()
    summary = workbook.active
    summary.title = "Summary"
    summary.append(["item", "value"])
    status_counts: Dict[str, int] = {}
    for rule in rules:
        status_counts[rule.status] = status_counts.get(rule.status, 0) + 1
    summary.append(["operator", operator])
    summary.append(["platform", platform])
    summary.append(["rules_total", len(rules)])
    summary.append(["cases_total", len(manifest_cases)])
    for status, count in sorted(status_counts.items()):
        summary.append(["rules_" + status, count])

    rule_sheet = workbook.create_sheet("Rules")
    rule_sheet.append([
        "rule_id", "kind", "source", "param", "attr", "constraint_ids",
        "change_target", "expr", "status", "case_ids", "reason",
    ])
    for rule in rules:
        rule_sheet.append([
            rule.rule_id, rule.kind, rule.source, rule.param or "",
            rule.attr or "", ",".join(rule.constraint_ids),
            rule.change_target, rule.expr, rule.status,
            ",".join(str(i) for i in rule.case_ids), rule.reason,
        ])

    case_sheet = workbook.create_sheet("Cases")
    case_sheet.append([
        "case_id", "rule_id", "rule_expr", "param", "field", "old", "new",
        "collateral_count", "not_evaluable_count",
    ])
    for item in manifest_cases:
        mutation = item.get("mutation") or {}
        case_sheet.append([
            item.get("case_id"), item.get("rule_id"), item.get("rule_expr"),
            mutation.get("param"), mutation.get("field"),
            json.dumps(mutation.get("old"), ensure_ascii=False, default=str),
            json.dumps(mutation.get("new"), ensure_ascii=False, default=str),
            len(item.get("collateral_violations") or []),
            len(item.get("not_evaluable_rules") or []),
        ])
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(str(path))
    return True


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------


def generate_negative_cases(
    constraints: Any,
    *,
    platform: Optional[str] = None,
    out_dir: Optional[Any] = None,
    base_count: int = 5,
    per_rule: int = 1,
    seed: int = 42,
    max_candidates: int = 300,
    limit_rules: Optional[int] = None,
    dry_run: bool = False,
    save_base_cases: bool = True,
    base_cases: Optional[Any] = None,
) -> Dict[str, Any]:
    """Generate negative cases for one platform of one operator.

    :param constraints: path to a constraints.json or the parsed dict
    :param platform: platform bucket name; mandatory when several are present
    :param out_dir: output directory (default ``output/negative/<op>_<platform>``)
    :param base_count: number of valid base cases generated first
    :param per_rule: number of negative cases to generate per rule
    :param seed: random seed forwarded to the positive generator
    :param max_candidates: candidate mutations tried per rule
    :param limit_rules: only process the first N rules (debug / smoke tests)
    :param dry_run: only write the rule inventory, do not generate cases
    :return: summary dict
    """
    started = time.time()
    if isinstance(constraints, (str, Path)):
        constraints_path = Path(constraints).resolve()
        raw = json.loads(constraints_path.read_text(encoding="utf-8"))
        source_path = str(constraints_path)
        constraints_sha = hashlib.sha256(constraints_path.read_bytes()).hexdigest()
    elif isinstance(constraints, dict):
        raw = copy.deepcopy(constraints)
        source_path = "<memory>"
        constraints_sha = hashlib.sha256(
            json.dumps(raw, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    else:
        raise TypeError("constraints must be a path or a dict")

    operator_name = str(raw.get("operator_name") or "operator")
    available_platforms = list_platforms(raw)
    selected_platform = select_platform(raw, platform)

    if out_dir is None:
        out_path = (
            Path.cwd() / "output" / "negative"
            / ("%s_%s" % (operator_name, _sanitize(selected_platform)))
        )
    else:
        out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    _ensure_logger(out_path / "logs")

    effective_operator, cards, rules, param_names = collect_rules(
        raw, selected_platform
    )
    operator_name = effective_operator or operator_name
    compiled, compile_errors = compile_rules(rules, param_names)
    for rule in rules:
        if rule.rule_id in compile_errors:
            rule.status = "unconvertible"
            rule.reason = compile_errors[rule.rule_id]

    order_map = {name: card["order"] for name, card in cards.items()}

    meta = {
        "schema_version": SCHEMA_VERSION,
        "operator": operator_name,
        "platform": selected_platform,
        "available_platforms": available_platforms,
        "constraints_source": source_path,
        "constraints_sha256": constraints_sha,
        "seed": seed,
        "base_count": base_count,
        "per_rule": per_rule,
        "max_candidates": max_candidates,
        "dry_run": dry_run,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parts": {},
    }

    rule_payload = {
        "schema_version": SCHEMA_VERSION,
        "operator": operator_name,
        "platform": selected_platform,
        "rules_total": len(rules),
        "rules": [rule.to_dict() for rule in rules],
    }
    _dump_json(out_path / "rules.json", rule_payload)

    if dry_run:
        _write_coverage(out_path, operator_name, selected_platform, rules)
        _dump_json(out_path / "meta.json", meta)
        return {
            "operator": operator_name,
            "platform": selected_platform,
            "out_dir": str(out_path),
            "dry_run": True,
            "rules_total": len(rules),
            "rules_by_kind": _count_by(rules, "kind"),
            "rules_by_source": _count_by(rules, "source"),
            "unconvertible": len(compile_errors),
        }

    # ---- base cases ----
    if base_cases is not None:
        base_payloads = _load_base_cases(base_cases)
        base_origin = "provided"
        if isinstance(base_cases, (str, Path)):
            meta["base_source"] = str(Path(base_cases).resolve())
    else:
        work_dir = out_path / "_work"
        base_payloads = _generate_base_cases(
            raw, selected_platform, base_count, seed, work_dir
        )
        base_origin = "generated"
    meta["base_origin"] = base_origin
    meta["base_generated"] = len(base_payloads)

    rule_map = {rule.rule_id: rule for rule in rules}
    base_evaluations: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for payload in base_payloads:
        valid, _err = _validate_case_payload(payload)
        if not valid:
            continue
        constructible, _ = _constructible(payload)
        if not constructible:
            continue
        evaluation = evaluate_case(
            compiled, payload.get("inputs") or [], param_names
        )
        base_evaluations.append((payload, evaluation))

    # A rule that is false on every positive base case contradicts the positive
    # generator (e.g. a hand-synthesized presence rule). Drop it and report it
    # in coverage instead of rejecting all base cases.
    if base_evaluations:
        false_counts: Dict[str, int] = {}
        for _payload, evaluation in base_evaluations:
            for rid, (value, _e) in evaluation.items():
                if value is False:
                    false_counts[rid] = false_counts.get(rid, 0) + 1
        for rid, count in false_counts.items():
            if count == len(base_evaluations) and rid in rule_map:
                rule = rule_map[rid]
                rule.status = "inconsistent_with_base"
                rule.reason = "rule is false on every positive base case"
                compiled.pop(rid, None)

    usable_bases: List[Dict[str, Any]] = []
    base_rejections: Dict[str, int] = {}
    for payload, _evaluation in base_evaluations:
        evaluation = evaluate_case(
            compiled, payload.get("inputs") or [], param_names
        )
        false_rules = [
            rid for rid, (value, _e) in evaluation.items() if value is False
        ]
        if false_rules:
            for rid in false_rules:
                base_rejections[rid] = base_rejections.get(rid, 0) + 1
            continue
        usable_bases.append(payload)

    if save_base_cases and base_payloads:
        _dump_json(out_path / "base_cases.json", base_payloads, indent=2)

    if not usable_bases:
        meta["error"] = "no valid base case produced"
        meta["base_rejections"] = base_rejections
        meta["elapsed_seconds"] = round(time.time() - started, 3)
        _dump_json(out_path / "meta.json", meta)
        _write_coverage(out_path, operator_name, selected_platform, rules)
        raise RuntimeError(
            "no valid base case could be produced for platform %r "
            "(base_generated=%d, rejected rules=%s)"
            % (selected_platform, len(base_payloads), sorted(base_rejections)[:10])
        )

    # ---- per-rule negative case generation ----
    all_cases: List[Dict[str, Any]] = []
    manifest_cases: List[Dict[str, Any]] = []
    processed_rules = 0
    for rule in rules:
        if (
            rule.status in ("unconvertible", "inconsistent_with_base")
            or rule.rule_id not in compiled
        ):
            continue
        if limit_rules is not None and processed_rules >= limit_rules:
            rule.status = "skipped_limit"
            rule.reason = "limit_rules reached"
            continue
        processed_rules += 1

        clean: List[Dict[str, Any]] = []
        collateral_fallback: List[Dict[str, Any]] = []
        seen_hashes = set()
        attempts = 0
        for base_index, base in enumerate(usable_bases):
            if len(clean) >= per_rule:
                break
            for payload, mutation in generate_mutations(
                rule, base, cards, param_names, order_map
            ):
                attempts += 1
                if attempts > max_candidates:
                    break
                valid, _err = _validate_case_payload(payload)
                if not valid:
                    continue
                constructible, _ = _constructible(payload)
                if not constructible:
                    continue
                evaluation = evaluate_case(
                    compiled, payload.get("inputs") or [], param_names
                )
                target_value, _target_err = evaluation.get(
                    rule.rule_id, (None, None)
                )
                if target_value is not False:
                    continue
                collateral = [
                    rid for rid, (value, _e) in evaluation.items()
                    if rid != rule.rule_id and value is False
                ]
                not_evaluable = [
                    rid for rid, (value, _e) in evaluation.items()
                    if rid != rule.rule_id and value is None
                ]
                digest = _case_hash(payload)
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                record = {
                    "payload": payload,
                    "mutation": mutation,
                    "collateral": collateral,
                    "not_evaluable": not_evaluable,
                    "base_index": base_index,
                }
                if collateral:
                    collateral_fallback.append(record)
                else:
                    clean.append(record)
                if len(clean) >= per_rule:
                    break
            if attempts > max_candidates:
                break

        chosen = clean[:per_rule]
        if len(chosen) < per_rule:
            chosen.extend(collateral_fallback[: per_rule - len(chosen)])

        if not chosen:
            rule.status = "not_violated"
            rule.reason = (
                "no candidate mutation violated the target rule "
                "(tried %d candidates)" % attempts
            )
            continue

        rule.status = "violated"
        rule.reason = ""
        for record in chosen:
            case_id = len(all_cases)
            payload = record["payload"]
            payload["id"] = case_id
            all_cases.append(payload)
            rule.case_ids.append(case_id)
            mutation: Mutation = record["mutation"]
            manifest_cases.append({
                "case_id": case_id,
                "rule_id": rule.rule_id,
                "rule_kind": rule.kind,
                "rule_expr": rule.expr,
                "rule_description": rule.description,
                "target": {
                    "param": rule.param,
                    "attr": rule.attr,
                    "constraint_ids": list(rule.constraint_ids),
                },
                "mutation": mutation.to_dict(),
                "collateral_violations": record["collateral"],
                "not_evaluable_rules": record["not_evaluable"],
                "verification": {
                    "target_false": True,
                    "collateral_count": len(record["collateral"]),
                    "not_evaluable_count": len(record["not_evaluable"]),
                },
            })

    for new_id, case in enumerate(all_cases):
        case["id"] = new_id

    _dump_json(out_path / "cases_negative.json", all_cases, indent=4)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "operator": operator_name,
        "platform": selected_platform,
        "constraints_sha256": constraints_sha,
        "seed": seed,
        "rules": [rule.to_dict() for rule in rules],
        "cases": manifest_cases,
    }
    _dump_json(out_path / "cases_negative_manifest.json", manifest, indent=2)
    coverage = _write_coverage(out_path, operator_name, selected_platform, rules)

    status_counts = coverage["by_status"]
    xlsx_ok = _write_xlsx(
        out_path / "coverage.xlsx", operator_name, selected_platform,
        rules, manifest_cases,
    )
    meta["parts"] = {
        "cases": len(all_cases),
        "violated_rules": status_counts.get("violated", 0),
        "not_violated_rules": status_counts.get("not_violated", 0),
        "unconvertible_rules": status_counts.get("unconvertible", 0),
        "coverage_xlsx": xlsx_ok,
    }
    meta["base_rejections"] = base_rejections
    meta["elapsed_seconds"] = round(time.time() - started, 3)
    _dump_json(out_path / "meta.json", meta)

    return {
        "operator": operator_name,
        "platform": selected_platform,
        "out_dir": str(out_path),
        "dry_run": False,
        "rules_total": len(rules),
        "cases_total": len(all_cases),
        "by_status": status_counts,
        "rules_by_kind": _count_by(rules, "kind"),
        "rules_by_source": _count_by(rules, "source"),
        "base_generated": len(base_payloads),
        "base_usable": len(usable_bases),
        "elapsed_seconds": meta["elapsed_seconds"],
    }


def _count_by(rules: List[Rule], field: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for rule in rules:
        value = str(getattr(rule, field, "") or "")
        counts[value] = counts.get(value, 0) + 1
    return counts


def _write_coverage(
    out_path: Path, operator: str, platform: str, rules: List[Rule]
) -> Dict[str, Any]:
    by_status: Dict[str, int] = {}
    for rule in rules:
        by_status[rule.status] = by_status.get(rule.status, 0) + 1
    payload = {
        "schema_version": SCHEMA_VERSION,
        "operator": operator,
        "platform": platform,
        "rules_total": len(rules),
        "by_status": by_status,
        "by_kind": _count_by(rules, "kind"),
        "by_source": _count_by(rules, "source"),
        "rules": [
            {
                "rule_id": rule.rule_id,
                "kind": rule.kind,
                "source": rule.source,
                "param": rule.param,
                "attr": rule.attr,
                "status": rule.status,
                "case_ids": list(rule.case_ids),
                "reason": rule.reason,
            }
            for rule in rules
        ],
    }
    _dump_json(out_path / "coverage.json", payload)
    return payload
