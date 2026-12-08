#!/usr/bin/env python3
"""输出参数约束覆盖闸门：``critical_output_unconstrained``。

背景（见 ``算子floor与不支持函数分析`` 第 2、6 节）：旧门禁只校验「约束文件结构合法、
约束不矛盾、expr 语法通过」，唯独不校验「有没有约束」。一个输出参数 0 条约束，
和 100 条约束，在门禁眼里是一样的——`aclnnCalculateMatmulWeightSize` 的输出
``weightTensorSize`` 一条表达式都没有，30/30 用例输出全错，``quality_gate.json``
仍然是 ``passed``。

本脚本把这条判断做成确定性闸门（纯标准库，不 import ``agent`` 包、不跑 Z3）：

* 逐个输出参数统计 ``constraints_in_parameters`` 里对它的引用，并按引用形态分级：
  - ``value``：值/形状派生（裸参数名、``out.range_value``、``out.shape[i]``、
    ``out.shape == x.shape`` 等）——真正把输出与输入绑定的关系；
  - ``rank``：只表达秩（``len(out.shape)`` / ``out.dimension`` / ``len(out)``）；
  - ``attr``：只做筛选（``dtype`` / ``format`` / ``is_present``）；
  - ``todo``：只被 ``# TODO:`` 约束引用（solver 明确跳过，不产生约束力）；
  - ``none``：完全没被任何约束引用。
* **blocking**：任一平台（逐平台口径，与 ``generate_cases`` 逐平台生成一致）的
  任一输出参数 0 引用 —— 输出与输入彻底脱钩，必然产出错用例；
* **advisory**：只被 ``rank`` / ``attr`` / ``todo`` 引用 —— 无法证明派生关系
  存在，但不直接判定为错，留给人工/诊断阶段判断。

退出码：

* ``0`` —— 无 blocking（``--enforce`` 下也通过）；
* ``2`` —— 存在 blocking（仅在 ``--enforce`` 时让退出码非 0；默认只落盘报告，
  供生成阶段旁路采集，不阻断生成）；
* ``1`` —— 输入文件缺失 / JSON 非法 / 结构不可识别。

用法::

    # 生成阶段旁路采集（不阻断生成）
    python scripts/check_constraint_coverage.py \
        --constraints runs/<run>/iter_001/constraints.json \
        --output runs/<run>/iter_001/constraint_coverage.json

    # GATE 阶段强制闸门（blocking → exit 2）
    python scripts/check_constraint_coverage.py \
        --constraints runs/<run>/iter_001/constraints.json \
        --output runs/<run>/iter_001/constraint_coverage.json --enforce
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
GATE_ID = "critical_output_unconstrained"

# 输出参数上属于“值/形状派生”的属性：出现即代表把输出与输入绑定
_DERIVED_ATTRS = frozenset({"shape", "range_value", "dimension", "length"})
# 只用于筛选的属性：不构成派生关系
_FILTER_ATTRS = frozenset({"dtype", "format", "is_present", "is_support_discontinuous"})

_LEVEL_ORDER = {"none": 0, "attr": 1, "rank": 2, "todo": 3, "value": 4}


def _force_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def _iter_constraint_buckets(value: dict):
    """逐平台产出 (platform, constraint_list)；兼容「扁平 list」与「平台字典」两种形态。"""
    raw = value.get("constraints_in_parameters", {})
    if isinstance(raw, list):
        yield "(default)", raw
        return
    if isinstance(raw, dict):
        for platform, constraints in raw.items():
            if isinstance(constraints, list):
                yield str(platform), constraints


def _normalize_null(expr: str) -> str:
    """把裸 ``null`` 归一为 ``None``（tokenizer 安全，token 级而非子串替换）。"""
    out: list[str] = []
    token: list[str] = []

    def flush() -> None:
        text = "".join(token)
        out.append("None" if text == "null" else text)
        token.clear()

    quote: str | None = None
    for char in expr:
        if quote is not None:
            out.append(char)
            if char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            flush()
            quote = char
            out.append(char)
            continue
        if char.isalnum() or char == "_":
            token.append(char)
        else:
            flush()
            out.append(char)
    flush()
    return "".join(out)


def _attribute_target(node: ast.AST) -> tuple[str, str] | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.value.id, node.attr
    return None


def _reference_level(expr: str, output_name: str) -> str:
    """返回单条约束对某个输出参数的引用等级：value / rank / attr / none。"""
    try:
        tree = ast.parse(_normalize_null(expr), mode="eval")
    except (SyntaxError, ValueError):
        # 无法解析：按文本出现判定为 value（保守，避免漏报派生关系）
        return "value" if output_name in expr else "none"

    len_args = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "len" and len(node.args) == 1):
            len_args.add(id(node.args[0]))

    attr_hosts = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            attr_hosts.add(id(node.value))

    level = "none"
    for node in ast.walk(tree):
        target = _attribute_target(node)
        if target is not None and target[0] == output_name:
            param, attr = target
            if attr in _FILTER_ATTRS:
                level = max(level, "attr", key=_LEVEL_ORDER.__getitem__)
                continue
            if attr in _DERIVED_ATTRS:
                # `len(out.shape)` 只表达秩；`out.shape[i]` 由 Subscript 分支覆盖
                if id(node) in len_args:
                    level = max(level, "rank", key=_LEVEL_ORDER.__getitem__)
                else:
                    level = max(level, "value", key=_LEVEL_ORDER.__getitem__)
            continue
        if isinstance(node, ast.Name) and node.id == output_name and id(node) not in attr_hosts:
            # 裸参数名：`len(out)` 是列表长度（秩口径），其余裸名参与算术/等式是值派生
            if id(node) in len_args:
                level = max(level, "rank", key=_LEVEL_ORDER.__getitem__)
            else:
                level = max(level, "value", key=_LEVEL_ORDER.__getitem__)
        if isinstance(node, ast.Subscript):
            sub_target = _attribute_target(node.value)
            if sub_target is not None and sub_target[0] == output_name:
                if sub_target[1] in _DERIVED_ATTRS:
                    level = max(level, "value", key=_LEVEL_ORDER.__getitem__)
            elif isinstance(node.value, ast.Name) and node.value.id == output_name:
                # 列表/数组输出的逐元素取值 `out[i]`
                level = max(level, "value", key=_LEVEL_ORDER.__getitem__)
    return level


def _is_todo(constraint: dict) -> bool:
    expr = constraint.get("expr", "")
    return isinstance(expr, str) and expr.lstrip().startswith("# TODO:")


def _constraint_lines(constraint: dict) -> list[int]:
    lines = constraint.get("src_txt_line")
    if isinstance(lines, list):
        return [int(line) for line in lines if isinstance(line, (int, float))]
    return []


def build_coverage(value: dict, constraints_path: Path) -> dict:
    """计算逐平台输出参数约束覆盖报告。"""
    outputs = [str(name) for name in (value.get("outputs") or {})]
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE_ID,
        "operator_name": str(value.get("operator_name", "")),
        "constraints_file": str(constraints_path),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "outputs": outputs,
        "status": "passed",
        "blocking_outputs": [],
        "advisory_outputs": [],
        "platforms": {},
        "counts": {
            "outputs": len(outputs),
            "value_constrained": 0,
            "rank_only": 0,
            "attr_only": 0,
            "todo_only": 0,
            "unconstrained": 0,
        },
    }
    if not outputs:
        report["status"] = "passed"
        report["note"] = "constraints.json has no outputs section; nothing to check"
        return report

    for platform, constraints in _iter_constraint_buckets(value):
        if not isinstance(constraints, list):
            continue
        per_output: dict[str, dict[str, Any]] = {}
        for output_name in outputs:
            refs: list[dict[str, Any]] = []
            level = "none"
            for constraint in constraints:
                if not isinstance(constraint, dict):
                    continue
                expr = constraint.get("expr", "")
                if not isinstance(expr, str) or not expr.strip():
                    continue
                item_level = _reference_level(expr, output_name)
                if item_level == "none":
                    continue
                if _is_todo(constraint):
                    item_level = "todo"
                if _LEVEL_ORDER[item_level] > _LEVEL_ORDER[level]:
                    level = item_level
                refs.append({
                    "id": constraint.get("id", ""),
                    "expr_type": constraint.get("expr_type", ""),
                    "expr": expr,
                    "level": item_level,
                    "src_txt_line": _constraint_lines(constraint),
                })
            per_output[output_name] = {
                "level": level,
                "reference_count": len(refs),
                "references": refs,
            }

        unconstrained = sorted(
            name for name, item in per_output.items() if item["level"] == "none"
        )
        advisory = sorted(
            name for name, item in per_output.items()
            if item["level"] in {"rank", "attr", "todo"}
        )
        report["platforms"][platform] = {
            "unconstrained_outputs": unconstrained,
            "advisory_outputs": advisory,
            "outputs": per_output,
        }
        for name in unconstrained:
            report["blocking_outputs"].append({"platform": platform, "output": name})
        for name in advisory:
            report["advisory_outputs"].append(
                {"platform": platform, "output": name, "level": per_output[name]["level"]}
            )

    if report["blocking_outputs"]:
        report["status"] = "blocking"
    # 汇总计数按“平台×输出”口径，便于全局看比例
    total_slots = sum(len(bucket["outputs"]) for bucket in report["platforms"].values())
    report["counts"]["outputs"] = total_slots
    report["counts"]["value_constrained"] = sum(
        1 for bucket in report["platforms"].values()
        for item in bucket["outputs"].values() if item["level"] == "value"
    )
    report["counts"]["rank_only"] = sum(
        1 for bucket in report["platforms"].values()
        for item in bucket["outputs"].values() if item["level"] == "rank"
    )
    report["counts"]["attr_only"] = sum(
        1 for bucket in report["platforms"].values()
        for item in bucket["outputs"].values() if item["level"] == "attr"
    )
    report["counts"]["todo_only"] = sum(
        1 for bucket in report["platforms"].values()
        for item in bucket["outputs"].values() if item["level"] == "todo"
    )
    report["counts"]["unconstrained"] = len(report["blocking_outputs"])
    return report


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> int:
    _force_utf8_stdio()
    parser = argparse.ArgumentParser(
        description=(
            f"输出参数约束覆盖闸门（{GATE_ID}）：输出参数 0 条约束 → blocking。"
        )
    )
    parser.add_argument("--constraints", required=True, help="constraints.json 路径")
    parser.add_argument(
        "--output",
        default=None,
        help="报告落盘路径（默认 <constraints 目录>/constraint_coverage.json）",
    )
    parser.add_argument(
        "--enforce",
        action="store_true",
        help="存在 blocking 时以 exit 2 失败（GATE 用）；默认只落盘，不阻断生成",
    )
    parser.add_argument(
        "--print-report", action="store_true", help="把完整报告打印到 stdout",
    )
    args = parser.parse_args()

    constraints_path = Path(args.constraints)
    if not constraints_path.is_file():
        print(json.dumps({
            "valid": False,
            "gate": GATE_ID,
            "errors": [f"constraints file not found: {constraints_path}"],
        }, ensure_ascii=False, indent=2))
        return 1
    try:
        value = _read_json(constraints_path)
        report = build_coverage(value, constraints_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({
            "valid": False,
            "gate": GATE_ID,
            "errors": [f"{type(exc).__name__}: {exc}"],
        }, ensure_ascii=False, indent=2))
        return 1

    output_path = (
        Path(args.output)
        if args.output
        else constraints_path.parent / "constraint_coverage.json"
    )
    try:
        _write_json(output_path, report)
    except OSError as exc:
        print(json.dumps({
            "valid": False,
            "gate": GATE_ID,
            "errors": [f"failed to write report: {exc}"],
        }, ensure_ascii=False, indent=2))
        return 1

    print(json.dumps({
        "valid": report["status"] == "passed",
        "gate": GATE_ID,
        "status": report["status"],
        "operator_name": report["operator_name"],
        "report": str(output_path),
        "unconstrained_outputs": report["blocking_outputs"],
        "advisory_outputs": [
            {"platform": item["platform"], "output": item["output"], "level": item["level"]}
            for item in report["advisory_outputs"]
        ],
    }, ensure_ascii=False, indent=2))
    if args.print_report:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.enforce and report["status"] == "blocking":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
