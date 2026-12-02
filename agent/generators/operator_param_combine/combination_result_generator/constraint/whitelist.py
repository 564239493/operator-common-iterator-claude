"""
Constraint Whitelist — 单一真源（Single Source of Truth）。

Module:
    M2 Constraint AST Adapter

Responsibility:
    统一维护「允许哪些内建函数被约束表达式调用」这一知识。
    Gate1 准入（`_ALLOWED_NAMES`）、执行期注册（`_DEFAULT_FUNCTIONS`）、
    脚本参数提取（`_expr_param_names`）一律由此派生，不再各自手工维护。
"""
from __future__ import annotations

import math
from typing import Callable


def _ceil_div(a, b):
    """向上取整除法（整数运算，不经过浮点）。"""
    return -((-a) // b)


def _ceil_align(a, b):
    """向上对齐到 b 的倍数。"""
    return -((-a) // b) * b


def _floor_div(a, b):
    """向下取整除法（整数运算，不经过浮点）。"""
    return a // b


ALLOWED_CALLABLES: dict[str, Callable] = {
    "len": len,
    "abs": abs,
    "any": any,
    "all": all,
    "min": min,
    "max": max,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "sum": sum,
    "prod": math.prod,
    # 向上取整除法 / 向上对齐（与 Z3 求解链 / 执行期求值器同名同步）
    "ceil": math.ceil, "Ceil": math.ceil,
    "ceildiv": _ceil_div, "ceilDiv": _ceil_div, "CeilDiv": _ceil_div,
    "ceil_align": _ceil_align, "CeilAlign": _ceil_align, "AlignUp": _ceil_align,
    "RoundUp": _ceil_align,
    # 向下取整除法（与 ceil 对称）
    "floor": math.floor, "Floor": math.floor,
    "floordiv": _floor_div, "floorDiv": _floor_div, "FloorDiv": _floor_div,
}

ALLOWED_CONSTANT_NAMES: frozenset[str] = frozenset({"True", "False", "None"})

ALLOWED_NAMES: frozenset[str] = frozenset(ALLOWED_CALLABLES) | ALLOWED_CONSTANT_NAMES