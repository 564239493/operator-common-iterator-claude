#!/usr/bin/env python3
"""Advisory check: optional parameters whose presence is never conditioned on another parameter.

背景：文档写“当 X 时必须（不）传入 / 必须不为空”时，若 constraints 里只有值域守卫
（`p is None or ...`）或把场景定义代换成 self-referential presence 条件，Optional
参数的存在性就会在生成阶段完全自由随机（flash_attn `block_table` 即典型：与
`layout_kv=PA_*` 无任何关联，产出 38 条 PA_NZ 缺 block_table + 14 条非 PA 多
block_table 用例）。

本脚本把每个 Optional 参数的 presence 关系翻译成「被哪个其他参数条件强制
present/absent」，列出**没有任何其他参数条件约束其存在性**的 Optional 参数，
供 constraint-checker 逐参数对照文档核对。

用法::

    python scripts/check_presence_binding.py <constraints.json> [--platform P] [--json]
    python scripts/check_presence_binding.py <constraints.json> --enforce

退出码：默认 0（advisory）；``--enforce`` 且存在未绑定 Optional 参数时 2；
输入错误 1。
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.normalize_presence_semantics import (  # noqa: E402
    _analyze_expr,
    _presence_atom,
    _render,
)

SCHEMA_VERSION = "1.0"


def _force_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def _attr_value(attributes: Any, field: str) -> Any:
    if not isinstance(attributes, dict):
        return None
    raw = attributes.get(field)
    if isinstance(raw, dict):
        return raw.get("value")
    return raw


def _optional_params(constraints: dict[str, Any]) -> list[str]:
    params: list[str] = []
    for section in ("inputs", "outputs"):
        block = constraints.get(section)
        if not isinstance(block, dict):
            continue
        for name, attributes in block.items():
            if _attr_value(attributes, "is_optional") is True:
                params.append(str(name))
    return params


def _relations(constraints: dict[str, Any], platform: str | None):
    raw = constraints.get("constraints_in_parameters") or {}
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if not isinstance(raw, dict):
        return []
    if platform and isinstance(raw.get(platform), list):
        return [item for item in raw[platform] if isinstance(item, dict)]
    first = next((items for items in raw.values() if isinstance(items, list)), [])
    return [item for item in first if isinstance(item, dict)]


def _condition_names(condition: str, known_params: set[str]) -> set[str]:
    text = str(condition or "").strip()
    if not text:
        return set()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return set()
    return {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id in known_params
    }


def _analyze_ifexp_presence(expr: str) -> list[dict[str, Any]]:
    """Handle ``(p is not None) if cond else True`` style presence relations."""
    text = str(expr or "").strip()
    if not text:
        return []
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return []
    buckets: dict[str, dict[str, list[str]]] = {}

    def add(param: str, kind: str, condition: str) -> None:
        bucket = buckets.setdefault(param, {"present": [], "absent": []})
        bucket[kind].append(condition)

    current: ast.AST = tree.body
    while isinstance(current, ast.IfExp):
        atom = _presence_atom(current.body)
        if atom is not None:
            param, is_present = atom
            add(param, "present" if is_present else "absent", _render(current.test))
        current = current.orelse
    atom = _presence_atom(current)
    if atom is not None:
        param, is_present = atom
        add(param, "present" if is_present else "absent", "True")

    results: list[dict[str, Any]] = []
    for param, bucket in buckets.items():
        results.append({
            "param": param,
            "present_required_when": bucket["present"],
            "absent_required_when": bucket["absent"],
        })
    return results


def _presence_items(expr: str) -> list[dict[str, Any]]:
    items = _analyze_expr(expr)
    if items:
        return items
    return _analyze_ifexp_presence(expr)


def _declared_params(constraints: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for section in ("inputs", "outputs"):
        block = constraints.get(section)
        if isinstance(block, dict):
            names.update(str(name) for name in block)
    return names


def analyze(constraints: dict[str, Any], platform: str | None = None) -> dict[str, Any]:
    optional = _optional_params(constraints)
    optional_set = set(optional)
    known_params = _declared_params(constraints)
    relation_entries: list[dict[str, Any]] = []
    bound: dict[str, list[dict[str, Any]]] = {name: [] for name in optional}

    for relation in _relations(constraints, platform):
        expr = str(relation.get("expr", ""))
        if not expr.strip() or expr.strip().startswith("# TODO:"):
            continue
        presence = _presence_items(expr)
        if not presence:
            continue
        for item in presence:
            param = str(item.get("param", ""))
            if param not in optional_set:
                continue
            for kind, key in (("present", "present_required_when"),
                              ("absent", "absent_required_when")):
                for condition in item.get(key) or []:
                    names = _condition_names(condition, known_params)
                    foreign = sorted(names - {param})
                    entry = {
                        "id": relation.get("id", ""),
                        "kind": kind,
                        "condition": condition,
                        "condition_params": sorted(names),
                        "bound_by_other_param": bool(foreign),
                    }
                    bound[param].append(entry)
                    relation_entries.append({"param": param, **entry})

    uncoupled = sorted(
        name for name in optional
        if not any(entry["bound_by_other_param"] for entry in bound[name])
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "platform": platform,
        "optional_params": sorted(optional),
        "uncoupled_optional_params": uncoupled,
        "presence_conditions": relation_entries,
        "summary": {
            "optional_count": len(optional),
            "uncoupled_count": len(uncoupled),
        },
    }


def main() -> int:
    _force_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("constraints", help="constraints.json 路径")
    parser.add_argument("--platform", default=None)
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--output", type=Path, default=None, help="写入 JSON 报告路径")
    parser.add_argument(
        "--enforce",
        action="store_true",
        help="存在未绑定 Optional 参数时 exit 2（默认 advisory exit 0）",
    )
    args = parser.parse_args()

    try:
        payload = json.loads(Path(args.constraints).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"读取 constraints 失败: {exc}", file=sys.stderr)
        return 1

    report = analyze(payload, args.platform)
    if args.output is not None:
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            "optional={} uncoupled={}".format(
                report["summary"]["optional_count"],
                report["summary"]["uncoupled_count"],
            )
        )
        for name in report["uncoupled_optional_params"]:
            print(f"  [uncoupled] {name}")
        for entry in report["presence_conditions"]:
            if entry["bound_by_other_param"]:
                print(
                    f"  {entry['param']}: {entry['kind']} required when "
                    f"{entry['condition']} ({entry['id']})"
                )

    if args.enforce and report["uncoupled_optional_params"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
