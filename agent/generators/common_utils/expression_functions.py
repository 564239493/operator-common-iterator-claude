# -*- coding: UTF-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
约束表达式中「取整 / 对齐 / 开方」类函数的纯 Python 实现（唯一真源）。

本模块只提供确定性数值语义，不依赖 Z3 / PICT / AST，供两侧共同引用：

- ``case_expr_evaluator.SAFE_BUILTINS``（执行期/复检：把约束 expr 当真 Python 求值）
- ``constraint/whitelist.ALLOWED_CALLABLES``（PICT 组合闸门 Gate1 准入与行过滤求值）

两侧若各写一份实现，就会出现「同一表达式在两条链上语义不同」的历史问题
（ceil 只在 Z3 生效、abs 反过来 Z3 不认，见
``算子floor与不支持函数分析`` 第 5.1 节）。新增取整/对齐语义的函数必须加在这里，
再由两侧引用，禁止各写一份。
"""
import math


def ceil_div(a, b):
    """向上取整除法 `ceil(a / b)`（整数运算，不经过浮点）。"""
    return -((-a) // b)


def floor_div(a, b):
    """向下取整除法 `floor(a / b)`（整数运算，不经过浮点）。"""
    return a // b


def ceil_align(a, b):
    """向上对齐到 b 的倍数（= `ceil(a/b)*b`）。"""
    return -((-a) // b) * b


def ceil_div_any(a, b):
    """`ceil(a / b)` 的求值实现：整数操作数走精确整数运算，其余退回 `math.ceil`。

    `ceil(A / B)` 里的 `/` 在 Python 是浮点真除法，操作数超过 2^53 时相邻整数
    无法区分（`(2**53 + 1) / 1` 会变回 `2**53`），`math.ceil` 之后结果就错了。
    执行期在求值前把 `ceil(A / B)` 整体改写成本函数，与求解期的整数带编码同语义。
    """
    if (isinstance(a, int) and isinstance(b, int)
            and not isinstance(a, bool) and not isinstance(b, bool)):
        return -((-a) // b)
    return math.ceil(a / b)


def floor_div_any(a, b):
    """`floor(a / b)` 的求值实现：整数操作数走精确整数运算，其余退回 `math.floor`。

    与 :func:`ceil_div_any` 对称，避免 `floor(A / B)` 中 `/` 的真除法在 >2^53 时丢精度。
    """
    if (isinstance(a, int) and isinstance(b, int)
            and not isinstance(a, bool) and not isinstance(b, bool)):
        return a // b
    return math.floor(a / b)


def sqrt_value(x):
    """`sqrt(x)` 的求值实现：非负整数完全平方返回精确整数，否则 `math.sqrt`。"""
    if isinstance(x, int) and not isinstance(x, bool) and x >= 0:
        root = math.isqrt(x)
        return root if root * root == x else math.sqrt(x)
    return math.sqrt(x)
