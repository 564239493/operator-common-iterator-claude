# -*- coding: UTF-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
"""
功能：把 ``array_length_expr`` 的候选 token 转成生成期的长度偏好表达式。

支持两类 token：
- 场景轴：``1`` / ``"B"`` / ``">B"`` / ``"B + 1"``，由 ``AxisShapeResolver`` 用 dim_axes
  场景轴求值成整数；
- 参数锚点：``"query.shape[0]"`` / ``">query.shape[0]"``，直接产出关系表达式
  （``query.shape[0] + 1``），交给 Z3 与 shape 一起求解，避免依赖生成顺序或
  依赖生成期 shape 之后不会被改写。
"""
from __future__ import annotations

import re
from typing import List, Optional

from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.operator_param_models.dim_axes import DimAxesError, _is_int

logger = LazyLogger()

_LENGTH_REL_OPS = (">=", "<=", "==", ">", "<")
_ANCHOR_EXPR_RE = re.compile(r"\.shape\s*\[|\blen\s*\(")


def _split_operator(token: str):
    """拆分比较前缀与轴表达式，并归一全角括号/多余空白。"""
    text = token.replace("（", "(").replace("）", ")").strip()
    while text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    op = ""
    for candidate in _LENGTH_REL_OPS:
        if text.startswith(candidate):
            op = candidate
            text = text[len(candidate):].strip()
            break
    return op, text


def _is_anchor_expr(expr: str) -> bool:
    return bool(_ANCHOR_EXPR_RE.search(expr))


def _relation_pref(op: str, expr: str) -> str:
    """把锚点表达式转成“取代表值”的等式右侧。"""
    wrapped = f"({expr})"
    if op == ">":
        return f"{wrapped} + 1"
    if op == "<":
        return f"{wrapped} - 1"
    return expr


def _token_to_pref(token, resolver) -> Optional[str]:
    if _is_int(token):
        return str(int(token)) if token >= 1 else None
    if not isinstance(token, str):
        return None
    op, expr = _split_operator(token)
    if not expr:
        return None
    if _is_anchor_expr(expr):
        return _relation_pref(op, expr)
    if resolver is None:
        return None
    try:
        value = int(resolver.resolve_axis_expression(expr))
    except DimAxesError as exc:
        logger.warning("Skip unresolved array length token %r: %s", token, exc)
        return None
    if op == ">":
        value += 1
    elif op == "<":
        value -= 1
    return str(value) if value >= 1 else None


def resolve_length_preference(tokens, case_index: int, resolver) -> Optional[str]:
    """按用例轮转候选并返回长度偏好表达式；全部无法解析时返回 None。"""
    if not isinstance(tokens, (list, tuple)) or not tokens:
        return None
    prefs: List[str] = []
    for token in tokens:
        pref = _token_to_pref(token, resolver)
        if pref:
            prefs.append(pref)
    if not prefs:
        return None
    return prefs[int(case_index) % len(prefs)]
