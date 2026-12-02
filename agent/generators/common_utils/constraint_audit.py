# -*- coding: UTF-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
约束丢弃 / 降级审计台账（进程内单例）。

背景（见 `算子floor与不支持函数分析` 第 2、3 层）：生成链上有三处会把「写不出来的
约束」静默丢掉后继续跑——组合阶段子句摘除、PICT 编译失败、PICT 求值异常（行放行）。
丢弃本身对**过滤器型**约束可以接受（少筛一层），但对**派生型**约束（输出形状/数值
等于输入表达式）等于输出与输入脱钩，用例必然全错。历史实现把两者一视同仁，
1420 次丢弃只躺在 console log 里，run 目录里查不到。

本模块提供两件事：

1. :func:`classify_constraint` —— 按「是否在等式里引用输出参数的形状/取值」
   区分 ``derived``（派生型）与 ``filter``（过滤器型）。无法解析时按文本是否
   命中输出参数名判定，命中即视为 ``derived``（fail-closed 方向）。
2. 进程级台账 —— :func:`record_drop` / :func:`snapshot` / :func:`reset`，
   由 ``scripts/generate_cases.py`` 在生成结束（或失败）时落盘
   ``dropped_constraints.json``，并写进 ``generation_summary.json``。
   同一 (来源, 表达式, 错误码, 类型) 只保留一条记录并累计 ``count``，避免单批
   上千行时刷屏。

台账只做记录与分类，不改变任何既有丢弃/放行决策；是否 fail-closed 由调用方
（``engine.build_constraint`` 对编译失败、``check_constraint_expr`` 对整条丢弃）
决定。
"""
from __future__ import annotations

import ast
import re
import threading
from typing import Iterable, Mapping, Optional

DERIVED = "derived"
FILTER = "filter"

# 输出参数上“值/形状派生”类属性：出现在等式里即视为派生型约束
_DERIVED_ATTRS = frozenset({"shape", "range_value", "dimension", "length"})
# 仅用于筛选的属性：dtype / format / is_present / is_support_discontinuous
_FILTER_ATTRS = frozenset({
    "dtype", "format", "is_present", "is_support_discontinuous",
    "allowed_range_value",
})

_IDENT_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_]\w*")


class DerivedConstraintError(RuntimeError):
    """派生型约束无法落地（编译失败 / 整条丢弃）时的 fail-closed 异常。

    抛出即表示「输出与输入的派生关系丢了」，继续生成只会产出语义全错的用例，
    因此必须让上层按 0 用例 / 失败处理，而不是输出一份“门禁照绿”的假成果。
    """

    def __init__(self, message: str, failures: Optional[list] = None):
        self.failures = list(failures or [])
        super().__init__(message)


def _mentions(expr: str, names: Iterable[str]) -> bool:
    """表达式文本是否出现某个参数名（标识符边界匹配，避免子串误命中）。"""
    ids = set(_IDENT_RE.findall(expr or ""))
    return any(name in ids for name in names)


def _attribute_target(node: ast.AST) -> Optional[tuple[str, str]]:
    """返回 ``Name.attr`` 形态的 (参数名, 属性名)。"""
    if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)):
        return node.value.id, node.attr
    return None


def _derived_side(node: ast.AST, outputs: frozenset[str]) -> bool:
    """等式某一侧是否把输出参数当作「值/形状」使用（而不是只做 dtype/format 过滤）。"""
    # 属性访问的宿主名（`out` in `out.shape`）不算“裸名参与等式”
    attr_hosts = {
        id(child.value)
        for child in ast.walk(node)
        if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name)
    }
    for child in ast.walk(node):
        if (isinstance(child, ast.Name) and child.id in outputs
                and id(child) not in attr_hosts):
            # 裸参数名参与等式 → 取值派生（如 `out == H * 8`）
            return True
        if isinstance(child, ast.Subscript):
            # `out.shape[i]` 下标 → 具体维度的派生关系
            target = _attribute_target(child.value)
            if target is not None and target[0] in outputs and target[1] in _DERIVED_ATTRS:
                return True
        target = _attribute_target(child)
        if target is not None:
            param, attr = target
            if param in outputs and attr in _DERIVED_ATTRS:
                # 排除 `len(out.shape)`（rank 过滤）：该 shape 属性是 len() 的唯一
                # 实参时只表达秩，不是形状/取值派生。
                if not getattr(child, "_parent_is_len", False):
                    return True
    return False


def _mark_len_args(tree: ast.AST) -> None:
    """给 ``len(x.shape)`` 里的 shape 属性节点打标记，便于区分 rank 过滤与派生等式。"""
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "len" and len(node.args) == 1):
            arg = node.args[0]
            if isinstance(arg, (ast.Attribute, ast.Subscript)):
                arg._parent_is_len = True  # type: ignore[attr-defined]


def classify_constraint(expr: str, output_param_names: Optional[Iterable[str]]) -> str:
    """把一条约束分类为 ``derived``（派生型）或 ``filter``（过滤器型）。

    判定规则（保守、可解释）：

    - 表达式没有引用任何输出参数 → ``filter``；
    - 存在 ``==`` 比较，且某一侧把输出参数当作「值/形状」使用
      （裸名、``.shape`` / ``.range_value`` / ``.dimension`` / ``.length``、
      ``out.shape[i]`` 下标）→ ``derived``；
    - 只比较 ``dtype`` / ``format`` / ``is_present`` 等筛选属性，或只出现
      ``len(out.shape)`` 这类 rank 过滤 → ``filter``；
    - 表达式无法解析但文本命中输出参数名 → ``derived``（fail-closed 方向）。

    :param expr: 约束表达式原文
    :param output_param_names: 输出参数名集合；为空时一律 ``filter``（调用方
        没有输出信息时不做 fail-closed 判定）
    :return: ``"derived"`` 或 ``"filter"``
    """
    names = {str(name) for name in (output_param_names or ()) if name}
    if not names or not isinstance(expr, str) or not expr.strip():
        return FILTER
    outputs = frozenset(names)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return DERIVED if _mentions(expr, outputs) else FILTER
    _mark_len_args(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(isinstance(op, ast.Eq) for op in node.ops):
            sides = [node.left, *node.comparators]
            if any(_derived_side(side, outputs) for side in sides):
                return DERIVED
    return FILTER


# ==========================================
# 进程级丢弃台账
# ==========================================
_LOCK = threading.Lock()
_RECORDS: "dict[tuple, dict]" = {}


def record_drop(
    *,
    source: str,
    expr: str,
    reason: str,
    code: str = "",
    kind: str = FILTER,
    param: Optional[str] = None,
) -> None:
    """记录一次约束丢弃/降级。

    :param source: 丢弃发生的位置，取值如 ``combination_prune`` / ``pict_compile`` /
        ``pict_eval`` / ``z3_convert``
    :param expr: 被丢弃的约束表达式原文
    :param reason: 人可读原因（含异常类型与消息）
    :param code: 机器可读错误码（异常类名或业务错误码）
    :param kind: ``derived`` / ``filter``（见 :func:`classify_constraint`）
    :param param: 相关参数名（可选）
    """
    key = (source, expr or "", code or "", kind)
    with _LOCK:
        record = _RECORDS.get(key)
        if record is None:
            _RECORDS[key] = {
                "source": source,
                "expr": expr or "",
                "reason": reason,
                "code": code or "",
                "kind": kind,
                "param": param,
                "count": 1,
            }
        else:
            record["count"] += 1


def reset() -> None:
    """清空台账（每次生成入口开始时调用，避免跨平台/跨算子串数据）。"""
    with _LOCK:
        _RECORDS.clear()


def snapshot() -> dict:
    """导出当前台账：总数、按来源/类型分组计数与逐条记录。"""
    with _LOCK:
        entries = [dict(record) for record in _RECORDS.values()]
    by_source: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    derived_by_source: dict[str, int] = {}
    total = 0
    for entry in entries:
        count = int(entry.get("count", 0))
        total += count
        source = str(entry.get("source", "unknown"))
        kind = str(entry.get("kind", FILTER))
        by_source[source] = by_source.get(source, 0) + count
        by_kind[kind] = by_kind.get(kind, 0) + count
        if kind == DERIVED:
            derived_by_source[source] = derived_by_source.get(source, 0) + count
    return {
        "total_drops": total,
        "distinct_expressions": len(entries),
        "derived_drops": by_kind.get(DERIVED, 0),
        "filter_drops": by_kind.get(FILTER, 0),
        "by_source": by_source,
        "by_kind": by_kind,
        "derived_drops_by_source": derived_by_source,
        "entries": sorted(
            entries,
            key=lambda item: (item.get("kind") != DERIVED, item.get("source", ""),
                              item.get("expr", "")),
        ),
    }


def derived_entries(entries_snapshot: Optional[Mapping] = None) -> list:
    """返回台账中的派生型丢弃记录（供 gate / 汇总判定 blocking）。"""
    data = entries_snapshot if entries_snapshot is not None else snapshot()
    return [entry for entry in data.get("entries", []) if entry.get("kind") == DERIVED]
