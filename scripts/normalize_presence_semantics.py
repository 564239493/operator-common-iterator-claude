#!/usr/bin/env python3
"""把 presence_dependency 约束规范化为「参数 何时 present / 何时 absent」。

背景：文档里“当 layout=TND 时必须传入 cu_seqlens”这类条件必传，正确写法是
``(layout != "TND") or (cu_seqlens is not None)``；写成 ``(layout == "TND") or
(cu_seqlens is not None)`` 方向就反了（变成“非 TND 才要传”），但布尔式本身仍可读、
checker 很容易漏看。本脚本把每条 presence 约束翻译成一行人类可核对的语义：

    cu_seqlens_kv is present iff (layout_kv.range_value == 'TND')

checker 只需拿这行和文档“当 X 必须传入”原文比对方向即可，不再靠肉眼解析布尔式。

用法：
  python scripts/normalize_presence_semantics.py <constraints.json> [--json] [--platform P]
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Iterable

_FLIP_CMP = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}


def _presence_atom(node: ast.AST) -> tuple[str, bool] | None:
    """`Name is None` -> (name, False)；`Name is not None` -> (name, True)。"""
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return None
    left, op, right = node.left, node.ops[0], node.comparators[0]
    if not (isinstance(left, ast.Name) and isinstance(right, ast.Constant)
            and right.value is None):
        return None
    if isinstance(op, ast.Is):
        return left.id, False
    if isinstance(op, ast.IsNot):
        return left.id, True
    return None


def _conjuncts(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        out: list[ast.AST] = []
        for value in node.values:
            out.extend(_conjuncts(value))
        return out
    return [node]


def _negate(node: ast.AST) -> ast.AST:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return node.operand
    if (isinstance(node, ast.Compare) and len(node.ops) == 1
            and type(node.ops[0]) in _FLIP_CMP):
        return ast.Compare(
            left=node.left,
            ops=[_FLIP_CMP[type(node.ops[0])]()],
            comparators=node.comparators,
        )
    if isinstance(node, ast.BoolOp):
        flipped = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        return ast.BoolOp(op=flipped, values=[_negate(value) for value in node.values])
    return ast.UnaryOp(op=ast.Not(), operand=node)


def _render(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:  # pragma: no cover - defensive
        return "<unparseable>"


def _or_guards(guards: list[ast.AST]) -> ast.AST:
    if len(guards) == 1:
        return guards[0]
    return ast.BoolOp(op=ast.Or(), values=guards)


def _match_guard_presence(node: ast.AST) -> tuple[str, str, ast.AST] | None:
    """匹配 `(guard...) or (p is None / is not None)`。

    返回 (param, kind, condition)，其中:
    - kind == "present"：条件为真时 p 必须 present（`(guard) or (p is not None)`）；
    - kind == "absent" ：条件为真时 p 必须 absent（`(guard) or (p is None)`）；
    condition 是“必须 present/absent”的触发条件（即 guard 的取反）。
    """
    if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)):
        return None
    found = [(index, _presence_atom(value)) for index, value in enumerate(node.values)]
    found = [(index, atom) for index, atom in found if atom is not None]
    if len(found) != 1:
        return None
    index, (param, is_present) = found[0]
    guards = [value for i, value in enumerate(node.values) if i != index]
    condition = _negate(_or_guards(guards))
    ast.fix_missing_locations(condition)
    return param, ("present" if is_present else "absent"), condition


def _relations(constraints: dict[str, Any], platform: str | None
               ) -> Iterable[dict[str, Any]]:
    raw = constraints.get("constraints_in_parameters") or {}
    if isinstance(raw, list):
        yield from (item for item in raw if isinstance(item, dict))
        return
    if not isinstance(raw, dict):
        return
    if platform and isinstance(raw.get(platform), list):
        yield from (item for item in raw[platform] if isinstance(item, dict))
        return
    first = next((items for items in raw.values() if isinstance(items, list)), [])
    yield from (item for item in first if isinstance(item, dict))


def _analyze_expr(expr: str) -> list[dict[str, Any]]:
    """把一条 expr 拆成若干「param -> present_when / absent_when」。"""
    text = str(expr or "").strip()
    if not text or text.startswith("# TODO:"):
        return []
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return []
    buckets: dict[str, dict[str, list[str]]] = {}
    for conjunct in _conjuncts(tree.body):
        matched = _match_guard_presence(conjunct)
        if matched is None:
            continue
        param, kind, condition = matched
        bucket = buckets.setdefault(param, {"present": [], "absent": []})
        bucket[kind].append(_render(condition))
    results: list[dict[str, Any]] = []
    for param, bucket in buckets.items():
        present_when = bucket["present"]
        absent_when = bucket["absent"]
        if present_when and absent_when:
            semantic = (
                f"{param} is present iff ({' or '.join(present_when)}); "
                f"absent iff ({' or '.join(absent_when)})"
            )
        elif present_when:
            semantic = f"{param} is required present when ({' or '.join(present_when)})"
        else:
            semantic = f"{param} is required absent when ({' or '.join(absent_when)})"
        results.append({
            "param": param,
            "present_required_when": present_when,
            "absent_required_when": absent_when,
            "semantic": semantic,
        })
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("constraints", help="constraints.json 路径")
    parser.add_argument("--platform", default=None)
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    try:
        payload = json.loads(Path(args.constraints).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"读取 constraints 失败: {exc}", file=sys.stderr)
        return 2

    report: list[dict[str, Any]] = []
    for relation in _relations(payload, args.platform):
        if str(relation.get("expr_type", "")) != "presence_dependency" \
                and " is None" not in str(relation.get("expr", "")) \
                and " is not None" not in str(relation.get("expr", "")):
            continue
        presence = _analyze_expr(relation.get("expr", ""))
        if not presence:
            continue
        report.append({
            "id": relation.get("id", ""),
            "expr_type": relation.get("expr_type", ""),
            "relation_params": relation.get("relation_params", []),
            "expr": relation.get("expr", ""),
            "presence": presence,
        })

    if args.json:
        print(json.dumps({"presence_relations": report}, ensure_ascii=False, indent=2))
        return 0

    if not report:
        print("(no presence_dependency relations normalized)")
        return 0
    for entry in report:
        print(f"{entry['id']} [{entry['expr_type']}] params={entry['relation_params']}")
        for item in entry["presence"]:
            print(f"  - {item['semantic']}")
        print(f"    expr: {entry['expr']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
