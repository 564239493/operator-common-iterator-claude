# -*- coding: UTF-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
"""
功能：维度轴取值配置（dim_axes）的加载、校验与轴值排班。

配置只建模轴：每个场景一套 axes（典型值/区间/派生表达式），每个布局声明
"张量 -> 轴序列"。生成阶段按轴查表取值、按布局组装 shape，不读取
shape_definitions.json。
"""
from __future__ import annotations

import ast
import hashlib
import json
import operator
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import ParamModelConfig

logger = LazyLogger()

DEFAULT_DIM_AXES_PATH = Path(__file__).resolve().parents[1] / "configs" / "dim_axes.json"

_AXIS_MODEL_KEYS = {"typical", "ranges", "range", "sampler", "expr"}
# 分区轴：axes 值为 {子区间名: {typical, range/ranges, typical_perc}}，
# 每个子区间独立给出典型值与区间，用例按子区间均分后再按 typical_perc 选典型/随机。
_PART_KEYS = {"typical", "ranges", "range", "typical_perc"}
_SEGMENT_KEYS = {"gt", "ge", "lt", "le"}
_ALLOWED_EXPR_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Name,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.FloorDiv,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Load,
)

# 场景级 asserts 额外允许比较/布尔节点（如 "qN <= 128"、"qN % kvN == 0"）。
_ASSERT_COMPARE_OPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_ASSERT_EXTRA_NODES = (
    ast.Compare,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
    ast.And,
    ast.Or,
)


class DimAxesError(RuntimeError):
    """维度轴配置错误或生成阶段无法满足配置。"""


def _stable_int(*parts: Any) -> int:
    text = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _rng(*parts: Any) -> random.Random:
    return random.Random(_stable_int(*parts))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_token_list(raw: Any, where: str, errors: List[str]) -> List[Any]:
    if not isinstance(raw, list) or not raw:
        errors.append(f"{where}: 轴序列必须是非空列表")
        return []
    tokens: List[Any] = []
    for index, token in enumerate(raw):
        if isinstance(token, str):
            if not token.strip():
                errors.append(f"{where}[{index}]: 轴名不能为空")
            tokens.append(token)
        elif _is_int(token):
            if token < 1:
                errors.append(f"{where}[{index}]: 常量维必须 >= 1，当前 {token}")
            tokens.append(token)
        else:
            errors.append(f"{where}[{index}]: token 只能是轴名或整数，当前 {token!r}")
    return tokens


@dataclass
class Segment:
    lo: int
    hi: int

    def as_text(self) -> str:
        return f"[{self.lo},{self.hi}]"


@dataclass
class AxisPart:
    """分区轴的一个子区间。

    ``typical`` 为该子区间内的典型值，``segments`` 为该子区间的取值区间，
    ``typical_perc`` 为命中该子区间时取典型值的概率（其余概率在区间内随机）。
    """

    name: str
    typical: List[int] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    typical_perc: float = 0.6

    def as_text(self) -> str:
        spans = ",".join(segment.as_text() for segment in self.segments)
        return f"{self.name}{{{spans}}}"


@dataclass
class AxisSpec:
    name: str
    typical: List[int] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    expr: Optional[str] = None
    expr_ast: Optional[ast.AST] = None
    depends_on: List[str] = field(default_factory=list)
    # Sampling mode. "ranges" = legacy per-segment sampling (typical + each
    # segment lo, then random within a rotated/chosen segment). "sobol" =
    # low-discrepancy sampling over one overall span, giving a balanced
    # distribution without hand-writing many small segments.
    sampler: str = "ranges"
    plain_range: Optional[Segment] = None
    # 分区轴：把整体取值范围拆成多个子区间，每个子区间有自己的典型值/区间/
    # 典型值概率。非空时优先于 typical/segments/sampler。
    parts: List[AxisPart] = field(default_factory=list)
    _sobol_cache: List[int] = field(default_factory=list, repr=False, compare=False)

    @property
    def is_expr(self) -> bool:
        return self.expr is not None

    @property
    def is_partitioned(self) -> bool:
        return bool(self.parts)

    def span(self) -> Optional[Tuple[int, int]]:
        """Overall ``[lo, hi]`` range used by the Sobol sampler."""
        if self.parts:
            lowers: List[int] = []
            uppers: List[int] = []
            for part in self.parts:
                for segment in part.segments:
                    lowers.append(segment.lo)
                    uppers.append(segment.hi)
                lowers.extend(part.typical)
                uppers.extend(part.typical)
            if lowers and uppers:
                return min(lowers), max(uppers)
        if self.plain_range is not None:
            return self.plain_range.lo, self.plain_range.hi
        if self.segments:
            return self.segments[0].lo, self.segments[-1].hi
        if self.typical:
            return min(self.typical), max(self.typical)
        return None

    def coverage_schedule(self) -> List[int]:
        """Coverage representative values.

        - ``parts``: one representative per sub-range (its first typical, else
          the sub-range low bound), so case count scales with sub-range count.
        - ``ranges``: typical first, then each segment's low bound.
        - ``sobol``: typical first, then the span endpoints (so boundary
          values are still exercised); the rest come from the Sobol sequence.
        """
        if self.parts:
            values: List[int] = []
            for part in self.parts:
                if part.typical:
                    values.append(part.typical[0])
                elif part.segments:
                    values.append(part.segments[0].lo)
            return list(dict.fromkeys(values))
        values = list(self.typical)
        if self.sampler == "sobol":
            span = self.span()
            if span is not None:
                values.extend([span[0], span[1]])
        else:
            for segment in self.segments:
                values.append(segment.lo)
        return list(dict.fromkeys(values))

    def _sobol_at(self, position: int, seed: int) -> int:
        span = self.span()
        if span is None:
            raise DimAxesError(
                f"轴 {self.name} 使用 sobol 采样但无法确定取值区间"
            )
        lo, hi = span
        if lo >= hi:
            return int(lo)
        need = position + 1
        if len(self._sobol_cache) < need:
            # Sobol balance is best at powers of two, and the sequence is
            # prefix-stable, so regenerate up to the next power of two.
            n = 1
            while n < need:
                n <<= 1
            from scipy.stats import qmc

            sampler = qmc.Sobol(
                d=1,
                scramble=True,
                seed=_stable_int(seed, "sobol", self.name) % (2**31),
            )
            points = sampler.integers(
                l_bounds=[lo], u_bounds=[hi], n=n, endpoint=True
            )
            self._sobol_cache = [int(value) for value in points.reshape(-1)]
        return int(self._sobol_cache[position])

    def _value_at_partition(self, index: int, seed: int, axis_pick: str) -> int:
        """分区轴采样：用例在各子区间之间均分，子区间内按典型值概率取值。

        - ``scheduled``：``part = index % len(parts)``，保证各子区间用例数均分；
          同一子区间内的第 ``index // len(parts)`` 次命中用于轮转典型值。
        - ``random``：按确定性 rng 随机选子区间（仍按 ``typical_perc`` 选典型/随机）。
        """
        part_count = len(self.parts)
        if axis_pick == "scheduled":
            part = self.parts[index % part_count]
            ordinal = index // part_count
        else:
            rng_part = _rng(seed, axis_pick, self.name, index, "part")
            part = rng_part.choice(self.parts)
            ordinal = index
        if not part.segments:
            raise DimAxesError(
                f"分区轴 {self.name} 的子区间 {part.name} 缺少区间，无法采样"
            )
        rng = _rng(seed, axis_pick, self.name, index, "draw")
        if part.typical and rng.random() < part.typical_perc:
            return int(part.typical[ordinal % len(part.typical)])
        segment = part.segments[0] if len(part.segments) == 1 else rng.choice(part.segments)
        return rng.randint(segment.lo, segment.hi)

    def value_at(self, index: int, seed: int, axis_pick: str) -> int:
        if self.is_expr:
            raise DimAxesError(f"派生轴 {self.name} 不应走采样")
        if self.parts:
            return self._value_at_partition(index, seed, axis_pick)
        schedule = self.coverage_schedule()
        if index < len(schedule):
            return schedule[index]
        if self.sampler == "sobol":
            return self._sobol_at(index - len(schedule), seed)
        if self.segments:
            rng = _rng(seed, axis_pick, self.name, index)
            if axis_pick == "scheduled":
                segment = self.segments[index % len(self.segments)]
            else:
                segment = rng.choice(self.segments)
            return rng.randint(segment.lo, segment.hi)
        if not self.typical:
            raise DimAxesError(f"轴 {self.name} 既没有 typical/ranges 也没有 expr")
        return self.typical[index % len(self.typical)]


@dataclass
class ShapeVariant:
    """按"额外 shape-defining 参数"（如 quant_mode）覆盖部分张量轴序的变体。

    在 ``layouts`` 基础形状之上叠加：``when`` 用参数取值匹配（``"*"`` 通配表示
    "与某参数无关"），``tensors`` 只列出需要覆盖的张量轴序，其余沿用 ``layouts``。
    多个变体命中时按 specificity（非通配键数量）取胜，同优先级歧义 fail-closed。
    """

    when: Dict[str, Any] = field(default_factory=dict)
    tensors: Dict[str, List[Any]] = field(default_factory=dict)

    @staticmethod
    def _value_equal(expected: Any, actual: Any) -> bool:
        if isinstance(expected, list):
            return any(ShapeVariant._value_equal(item, actual) for item in expected)
        if expected == "*":
            return True
        if expected == actual:
            return True
        return str(expected) == str(actual)

    def matches(self, case_params: Dict[str, Any]) -> bool:
        for key, expected in self.when.items():
            if isinstance(expected, str) and expected == "*":
                continue
            if key not in case_params:
                return False
            if not self._value_equal(expected, case_params[key]):
                return False
        return True

    def specificity(self) -> int:
        return sum(
            0 if (isinstance(v, str) and v == "*") else 1
            for v in self.when.values()
        )


@dataclass
class SceneSpec:
    name: str
    layout_param: Optional[str]
    axis_pick: str
    axes: Dict[str, AxisSpec]
    layouts: Dict[str, Dict[str, List[Any]]]
    layout_pick: str = "round_robin"
    layout_params: Optional[List[str]] = None
    # 场景级断言：(原文, 语法树, 依赖轴)。每个用例解析完轴后逐条校验，
    # 不满足直接报错，避免越界/非法组合被静默生成。
    asserts: List[Tuple[str, ast.AST, List[str]]] = field(default_factory=list)
    # 需要从 axis_values 提升为 TTK CSV ``attributes`` 的轴名清单（用于把
    # 场景派生的 Smax 等边界值交给 csv-plugin 消费，如非等分 cu_seqlens）。
    csv_attr_axes: List[str] = field(default_factory=list)
    # 把场景轴值回填到算子标量属性的映射：{参数名: 轴名}。例如
    # {"max_seqlen_q": "Q_Smax", "max_seqlen_kv": "KV_Smax"}——这些属性在
    # cases.json 中必须是轴值（而不是原型默认 -1），且随该布局计划钉死。
    attr_axes: Dict[str, str] = field(default_factory=dict)
    # 额外参与 shape 决定的参数名（如 quant_mode）。为空时等价纯 layouts 场景。
    shape_key_params: List[str] = field(default_factory=list)
    # 在 layouts 基础形状之上按额外参数覆盖部分张量的变体（向后兼容：空=旧行为）。
    shape_variants: List[ShapeVariant] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def effective_layout_params(self) -> List[str]:
        if self.layout_params:
            return list(self.layout_params)
        return [self.layout_param] if self.layout_param else []

    @property
    def layout_names(self) -> List[str]:
        return list(self.layouts.keys())

    def tensor_names(self) -> List[str]:
        names: List[str] = []
        for orders in self.layouts.values():
            for name in orders:
                if name not in names:
                    names.append(name)
        return names

    def rank_options(self, param_name: str) -> List[int]:
        names = {param_name, self.layout_tensor_key(param_name)}
        ranks = {
            len(orders[name])
            for orders in self.layouts.values()
            for name in names
            if name in orders
        }
        # 额外的 shape_variants 可能给出不同秩（如 HIF8 descale 为 [1]），
        # 必须纳入枚举，否则组合层不会生成该秩的取值行。
        for variant in self.shape_variants:
            for name, tokens in variant.tensors.items():
                if name in names:
                    ranks.add(len(tokens))
        return sorted(ranks)

    def required_cases(self) -> int:
        length = len(self.layouts)
        for axis in self.axes.values():
            if axis.is_expr:
                continue
            length = max(length, len(axis.coverage_schedule()))
        return max(length, 1)

    def used_axes(self, layout: str) -> set[str]:
        cached = getattr(self, "_used_axes_cache", None)
        if cached is None:
            cached = {}
            self._used_axes_cache = cached
        if layout in cached:
            return cached[layout]
        used: set[str] = set()
        orders = self.layouts.get(layout, {})
        stack: List[str] = []
        for tokens in orders.values():
            for token in tokens:
                if isinstance(token, str):
                    stack.append(token)
        while stack:
            name = stack.pop()
            if name in used or name not in self.axes:
                continue
            used.add(name)
            stack.extend(self.axes[name].depends_on)
        cached[layout] = used
        return used

    def match_variant(self, case_params: Optional[Dict[str, Any]]) -> Optional[ShapeVariant]:
        """按本用例参数取值匹配 shape 变体；无变体/无命中返回 None。"""
        if not self.shape_variants:
            return None
        params = case_params or {}
        matched = [v for v in self.shape_variants if v.matches(params)]
        if not matched:
            return None
        best = max(v.specificity() for v in matched)
        top = [v for v in matched if v.specificity() == best]
        if len(top) > 1:
            raise DimAxesError(
                f"场景 {self.name} 命中多个同优先级 shape_variants"
                f"（specificity={best}）: {[v.when for v in top]}"
            )
        return top[0]

    def tensor_orders_for(self, layout: str,
                          variant: Optional[ShapeVariant]) -> Dict[str, List[Any]]:
        """layouts 基础轴序 + 变体按张量覆盖后的最终轴序。"""
        orders = dict(self.layouts.get(layout, {}))
        if variant is not None:
            for tensor_name, tokens in variant.tensors.items():
                orders[tensor_name] = tokens
        return orders

    def used_axes_for(self, layout: str,
                      variant: Optional[ShapeVariant]) -> set[str]:
        """layouts+变体最终轴序引用到的轴及其派生依赖。"""
        orders = self.tensor_orders_for(layout, variant)
        used: set[str] = set()
        stack: List[str] = []
        for tokens in orders.values():
            for token in tokens:
                if isinstance(token, str):
                    stack.append(token)
        while stack:
            name = stack.pop()
            if name in used or name not in self.axes:
                continue
            used.add(name)
            stack.extend(self.axes[name].depends_on)
        return used

    def topological_axes(self) -> List[str]:
        return self._topological_axes()

    def _topological_axes(self) -> List[str]:
        ordered: List[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                raise DimAxesError(f"派生轴表达式存在循环依赖: {name}")
            visiting.add(name)
            for dep in self.axes[name].depends_on:
                if dep in self.axes:
                    visit(dep)
            visiting.discard(name)
            visited.add(name)
            ordered.append(name)

        for name in self.axes:
            visit(name)
        return ordered

    def resolve_axis_values(self, case_index: int, seed: int) -> Dict[str, int]:
        values: Dict[str, int] = {}
        for name in self._topological_axes():
            axis = self.axes[name]
            if axis.is_expr:
                values[name] = int(_eval_expr(axis.expr_ast, values, name))
            else:
                values[name] = axis.value_at(case_index, seed, self.axis_pick)
        self.evaluate_asserts(values)
        return values

    def assert_axis_names(self) -> set[str]:
        """场景级 asserts 引用的全部轴名。"""
        names: set[str] = set()
        for _text, _tree, deps in self.asserts:
            names.update(deps)
        return names

    def evaluate_asserts(self, values: Dict[str, int]) -> None:
        """逐条校验场景级 asserts；不满足/缺少依赖轴一律抛 DimAxesError。

        这些断言是"用户设定的轴值必须满足的硬条件"（例如 qN<=128、
        G==qN//kvN），生成器不会为了满足断言去改动轴值，只会报错提示用户
        检查 dim_axes.json。
        """
        for text, tree, deps in self.asserts:
            missing = [dep for dep in deps if dep not in values]
            if missing:
                raise DimAxesError(
                    f"场景 {self.name} 断言 {text!r} 引用的轴 {missing} 未被解析；"
                    f"请确保断言涉及的轴出现在所有布局中"
                )
            try:
                ok = _eval_assert_node(tree.body, values)
            except ZeroDivisionError as exc:
                raise DimAxesError(
                    f"场景 {self.name} 断言 {text!r} 求值除零: {exc}"
                ) from exc
            if not ok:
                raise DimAxesError(
                    f"场景 {self.name} 断言不满足: {text!r}，当前轴值: {values}；"
                    f"生成器不会自动改动轴值，请检查 dim_axes.json 该场景的轴取值"
                )

    def resolve_layout(self, case_index: int, row_layout: Optional[str]) -> str:
        # 关键：当组合/约束已经给出 layout_param 的取值时，必须优先采用它，
        # 不能再按 case_index 轮转覆盖，否则会出现“inputLayout=BSH 但张量按 TND 生成”
        # 这类自相矛盾用例。round_robin 仅在没有可用取值时兜底。
        if row_layout not in (None, ""):
            if row_layout not in self.layouts:
                raise DimAxesError(
                    f"场景 {self.name} 的 layout_param={self.effective_layout_params} 取到未配置布局 "
                    f"{row_layout!r}，可用布局: {self.layout_names}"
                )
            return row_layout
        if self.layout_pick == "round_robin":
            return self.layout_names[case_index % len(self.layout_names)]
        if self.effective_layout_params:
            raise DimAxesError(
                f"场景 {self.name} 需要 layout_param={self.effective_layout_params} 的取值，但组合结果中没有"
            )
        return self.layout_names[case_index % len(self.layout_names)]

    def _all_order_maps(self) -> List[Dict[str, List[Any]]]:
        maps: List[Dict[str, List[Any]]] = list(self.layouts.values())
        for variant in self.shape_variants:
            maps.append(variant.tensors)
        return maps

    def layout_tensor_key(self, param_name: str) -> str:
        """Map an ACLNN param name to the layout tensor key used in this scene.

        dim_axes layouts use base tensor names (``blockTable``, ``attenMask``),
        while ACLNN optional params carry an ``Optional`` suffix
        (``blockTableOptional``). Match the base name so optional tensors present in
        a case can also be planned, instead of failing "layout does not cover".
        """
        for orders in self._all_order_maps():
            if param_name in orders:
                return param_name
        for suffix in ("Optional", "optional"):
            if param_name.endswith(suffix):
                base = param_name[: -len(suffix)]
                for orders in self._all_order_maps():
                    if base in orders:
                        return base
        return param_name

    def build_shape_from_tokens(self, tokens: List[Any], axis_values: Dict[str, int]):
        """按给定轴 token 序列组装 shape（字符串=轴名、整数=常量维）。

        与 ``build_tensor_shape`` 共用同一组装逻辑，供"未在 layouts 声明、
        但由文档 shape 识别出轴序"的张量（如 learnableSink/pseShift）使用。
        """
        shape: List[int] = []
        used: Dict[str, int] = {}

        def record(name: str) -> None:
            if name in used or name not in axis_values:
                return
            used[name] = axis_values[name]
            for dep in self.axes[name].depends_on:
                record(dep)

        for token in tokens:
            if _is_int(token):
                shape.append(int(token))
            else:
                if token not in axis_values:
                    raise DimAxesError(f"轴序引用未解析轴 {token!r}（场景 {self.name}）")
                shape.append(axis_values[token])
                record(token)
        return shape, used

    def build_tensor_shape(self, layout: str, param_name: str,
                           axis_values: Dict[str, int],
                           variant: Optional[ShapeVariant] = None):
        orders = self.tensor_orders_for(layout, variant)
        key = self.layout_tensor_key(param_name)
        if key not in orders:
            raise DimAxesError(
                f"布局 {layout} 未定义张量 {param_name!r} 的轴序列（场景 {self.name}）"
            )
        return self.build_shape_from_tokens(orders[key], axis_values)

    def resolve_axes_for_tokens(self, tokens: List[Any], case_index: int,
                                seed: int) -> Dict[str, int]:
        """为任意轴 token 序列按当前用例解析轴值（含派生轴依赖）。

        与 ``resolve_axis_values`` 不同：这里不限于当前布局使用的轴，而是按传入
        token 序列把需要的场景轴（含 expr 派生轴）都解析出来，供未在 layouts
        中声明的张量复用 dim_axes 场景轴值。
        """
        base_axes: set[str] = set()
        for token in tokens:
            if isinstance(token, str) and token in self.axes:
                self._base_axes(token, base_axes)
        values: Dict[str, int] = {}
        for name in self._topological_axes():
            spec = self.axes[name]
            if spec.is_expr:
                if all(dep in values for dep in spec.depends_on):
                    values[name] = int(_eval_expr(spec.expr_ast, values, name))
            elif name in base_axes:
                values[name] = spec.value_at(case_index, seed, self.axis_pick)
        return values

    def _base_axes(self, name: str, sink: set[str]) -> None:
        spec = self.axes[name]
        if not spec.is_expr:
            sink.add(name)
            return
        for dep in spec.depends_on:
            self._base_axes(dep, sink)

    def enforce_element_limit(self, layout: str, values: Dict[str, int],
                              limit: int = ParamModelConfig.TENSOR_TENSOR_ELEMENT_LIMIT,
                              variant: Optional[ShapeVariant] = None
                              ) -> Dict[str, int]:
        """校验每个张量元素总数 < limit，超限直接报错。

        dim_axes 的取值是用户显式设定的"生成事实"，这里**绝不自动改动轴值**
        （旧实现会按优先级静默降级轴值）。一旦某个张量元素数达到上限，就抛出
        DimAxesError，提示用户缩小 dim_axes.json 中该场景相关轴的 typical/ranges。
        """
        worst_tensor = None
        worst_product = 0
        for param_name, tokens in self.tensor_orders_for(layout, variant).items():
            product = 1
            for token in tokens:
                product *= int(token) if _is_int(token) else int(values[token])
            if product > worst_product:
                worst_product = product
                worst_tensor = param_name
        if worst_product >= limit:
            raise DimAxesError(
                f"场景 {self.name} 布局 {layout} 的张量 {worst_tensor} 元素数 "
                f"{worst_product} >= 上限 {limit}；生成器不会自动改动 dim_axes.json "
                f"中设定的轴值，请缩小该场景相关轴的 typical/ranges 后重试。"
                f"当前轴值: {values}"
            )
        return values


@dataclass
class Profile:
    id: str
    operators: List[str]
    exclude: List[str]
    scenes: Dict[str, SceneSpec]

    def matches(self, operator_name: str) -> bool:
        import fnmatch

        if not any(fnmatch.fnmatch(operator_name, pattern) for pattern in self.operators):
            return False
        if any(fnmatch.fnmatch(operator_name, pattern) for pattern in self.exclude):
            return False
        return True


@dataclass
class DimAxesConfig:
    version: int
    profiles: List[Profile]
    path: Optional[str] = None
    errors: List[str] = field(default_factory=list)

    def resolve_profile(self, operator_name: str) -> Optional[Profile]:
        for profile in self.profiles:
            if profile.matches(operator_name):
                return profile
        return None

    def list_scenes(self, operator_name: str) -> List[str]:
        profile = self.resolve_profile(operator_name)
        return list(profile.scenes.keys()) if profile else []


def _normalize_segment(raw: Any, where: str, errors: List[str]) -> Optional[Segment]:
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2 or not _is_int(raw[0]) or not _is_int(raw[1]):
            errors.append(f"{where}: 区间简写必须是 [lo, hi] 两个整数")
            return None
        lo, hi, lo_open, hi_open = raw[0], raw[1], False, False
    elif isinstance(raw, dict):
        unknown = set(raw) - _SEGMENT_KEYS
        if unknown:
            errors.append(f"{where}: 区间对象含未知字段 {sorted(unknown)}")
            return None
        if ("ge" in raw) == ("gt" in raw):
            errors.append(f"{where}: 下界必须且只能写 ge/gt 之一")
            return None
        if ("le" in raw) == ("lt" in raw):
            errors.append(f"{where}: 上界必须且只能写 le/lt 之一")
            return None
        lo, lo_open = (raw["ge"], False) if "ge" in raw else (raw["gt"], True)
        hi, hi_open = (raw["le"], False) if "le" in raw else (raw["lt"], True)
        if not _is_int(lo) or not _is_int(hi):
            errors.append(f"{where}: 区间端点必须是整数")
            return None
    else:
        errors.append(f"{where}: 区间必须是 [lo, hi] 或 {{ge/gt, le/lt}} 对象")
        return None

    lo_i = lo + 1 if lo_open else lo
    hi_i = hi - 1 if hi_open else hi
    if lo_i > hi_i:
        errors.append(f"{where}: 整数域内区间为空 -> [{lo_i}, {hi_i}]")
        return None
    if lo_i < 1:
        errors.append(f"{where}: shape 轴不允许小于 1 -> {lo_i}")
        return None
    return Segment(lo_i, hi_i)


def _validate_expr(expr: str, axis_names: set[str], where: str,
                   errors: List[str]) -> Tuple[Optional[ast.AST], List[str]]:
    if not isinstance(expr, str) or not expr.strip():
        errors.append(f"{where}: expr 必须是非空字符串")
        return None, []
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        errors.append(f"{where}: expr 语法错误: {exc}")
        return None, []
    deps: List[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_EXPR_NODES):
            errors.append(f"{where}: expr 含不允许的语法节点 {type(node).__name__}")
            return None, []
        if isinstance(node, ast.Name):
            if node.id not in axis_names:
                errors.append(f"{where}: expr 引用未定义轴 {node.id!r}")
                return None, []
            deps.append(node.id)
        if isinstance(node, ast.Constant) and not _is_int(node.value):
            errors.append(f"{where}: expr 只允许整数常量，当前 {node.value!r}")
            return None, []
    return tree, list(dict.fromkeys(deps))


def _eval_expr(tree: Optional[ast.AST], values: Dict[str, int], axis_name: str) -> int:
    if tree is None:
        raise DimAxesError(f"派生轴 {axis_name} 的表达式未成功解析")
    try:
        result = _eval_node(tree.body, values)
    except ZeroDivisionError as exc:
        raise DimAxesError(f"派生轴 {axis_name} 表达式除零: {exc}") from exc
    if not _is_int(result):
        raise DimAxesError(f"派生轴 {axis_name} 表达式结果不是整数: {result!r}")
    return int(result)


def _eval_node(node: ast.AST, values: Dict[str, int]) -> int:
    if isinstance(node, ast.Constant):
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id not in values:
            raise DimAxesError(f"表达式引用的轴 {node.id!r} 尚无取值")
        return int(values[node.id])
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, values)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, values)
        right = _eval_node(node.right, values)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ZeroDivisionError("floor division by zero")
            return left // right
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ZeroDivisionError("modulo by zero")
            return left % right
    raise DimAxesError(f"不支持的表达式节点: {type(node).__name__}")


def _validate_assert_expr(expr: str, axis_names: set[str], where: str,
                          errors: List[str]) -> Tuple[Optional[ast.AST], List[str]]:
    """校验场景级断言表达式：整数算术 + 比较 + and/or，只引用已定义轴。"""
    if not isinstance(expr, str) or not expr.strip():
        errors.append(f"{where}: assert 必须是非空字符串")
        return None, []
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        errors.append(f"{where}: assert 语法错误: {exc}")
        return None, []
    allowed = set(_ALLOWED_EXPR_NODES) | set(_ASSERT_EXTRA_NODES)
    deps: List[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, tuple(allowed)):
            errors.append(f"{where}: assert 含不允许的语法节点 {type(node).__name__}")
            return None, []
        if isinstance(node, ast.Name):
            if node.id not in axis_names:
                errors.append(f"{where}: assert 引用未定义轴 {node.id!r}")
                return None, []
            deps.append(node.id)
        if isinstance(node, ast.Constant) and not _is_int(node.value):
            errors.append(f"{where}: assert 只允许整数常量，当前 {node.value!r}")
            return None, []
    return tree, list(dict.fromkeys(deps))


def _eval_assert_node(node: ast.AST, values: Dict[str, int]) -> bool:
    """求值场景级断言（返回布尔）。数值子表达式复用 `_eval_node`。"""
    if isinstance(node, ast.BoolOp):
        results = [_eval_assert_node(value, values) for value in node.values]
        if isinstance(node.op, ast.And):
            return all(results)
        if isinstance(node.op, ast.Or):
            return any(results)
        raise DimAxesError(f"不支持的布尔运算: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, values)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_node(comparator, values)
            fn = _ASSERT_COMPARE_OPS.get(type(op))
            if fn is None:
                raise DimAxesError(f"不支持的比较运算: {type(op).__name__}")
            if not fn(left, right):
                return False
            left = right
        return True
    return bool(_eval_node(node, values))


def _looks_like_parts(raw: Any) -> bool:
    """判断轴模型是否为「分区轴」：键全部是子区间名，值是子区间对象。

    只要出现任一标准轴字段（typical/ranges/range/sampler/expr）就按标准轴处理，
    避免与旧配置混淆。
    """
    if not isinstance(raw, dict) or not raw:
        return False
    if set(raw) & _AXIS_MODEL_KEYS:
        return False
    return all(isinstance(value, dict) for value in raw.values())


def _validate_parts_axis(name: str, raw: Dict[str, Any], where: str,
                         errors: List[str]) -> Optional[AxisSpec]:
    parts: List[AxisPart] = []
    for part_name, part_raw in raw.items():
        pwhere = f"{where}.{part_name}"
        if not isinstance(part_name, str) or not part_name.strip():
            errors.append(f"{pwhere}: 子区间名必须是非空字符串")
            continue
        if not isinstance(part_raw, dict):
            errors.append(f"{pwhere}: 子区间必须是对象")
            continue
        unknown = set(part_raw) - _PART_KEYS
        if unknown:
            errors.append(f"{pwhere}: 子区间含未知字段 {sorted(unknown)}")
            continue

        typical_raw = part_raw.get("typical", [])
        if typical_raw is None:
            typical_raw = []
        if not isinstance(typical_raw, list):
            errors.append(f"{pwhere}.typical 必须是列表")
            continue
        typical: List[int] = []
        for index, value in enumerate(typical_raw):
            if not _is_int(value) or value < 1:
                errors.append(f"{pwhere}.typical[{index}] 必须是 >=1 的整数")
                continue
            typical.append(value)

        if "range" in part_raw and "ranges" in part_raw:
            errors.append(f"{pwhere}: range 与 ranges 互斥")
            continue
        segments: List[Segment] = []
        if "range" in part_raw:
            segment = _normalize_segment(part_raw["range"], f"{pwhere}.range", errors)
            if segment is None:
                continue
            segments.append(segment)
        elif "ranges" in part_raw:
            ranges_raw = part_raw["ranges"]
            if not isinstance(ranges_raw, list) or not ranges_raw:
                errors.append(f"{pwhere}.ranges 必须是非空列表")
                continue
            for index, segment_raw in enumerate(ranges_raw):
                segment = _normalize_segment(
                    segment_raw, f"{pwhere}.ranges[{index}]", errors)
                if segment is not None:
                    segments.append(segment)
        if not segments:
            errors.append(f"{pwhere}: 子区间必须提供 range 或 ranges 取值区间")
            continue
        segments.sort(key=lambda item: item.lo)
        for previous, current in zip(segments, segments[1:]):
            if current.lo <= previous.hi:
                errors.append(
                    f"{pwhere}.ranges 段重叠: {previous.as_text()} 与 {current.as_text()}"
                )

        typical_perc = part_raw.get("typical_perc", 0.6)
        if (isinstance(typical_perc, bool)
                or not isinstance(typical_perc, (int, float))
                or not 0.0 <= float(typical_perc) <= 1.0):
            errors.append(f"{pwhere}.typical_perc 必须是 [0,1] 内数值")
            typical_perc = 0.6
        for value in typical:
            if not any(segment.lo <= value <= segment.hi for segment in segments):
                errors.append(
                    f"{pwhere}.typical 取值 {value} 不在子区间 "
                    f"{[segment.as_text() for segment in segments]} 内"
                )
        parts.append(AxisPart(
            name=part_name,
            typical=list(dict.fromkeys(typical)),
            segments=segments,
            typical_perc=float(typical_perc),
        ))

    if not parts:
        errors.append(f"{where}: 分区轴至少需要一个有效子区间")
        return None
    parts.sort(key=lambda part: part.segments[0].lo)
    for previous, current in zip(parts, parts[1:]):
        if current.segments[0].lo <= previous.segments[-1].hi:
            errors.append(
                f"{where}: 子区间 {previous.as_text()} 与 {current.as_text()} 重叠"
            )
    return AxisSpec(name=name, parts=parts)


def _validate_axis_model(name: str, raw: Any, axis_names: set[str], where: str,
                         errors: List[str]) -> Optional[AxisSpec]:
    if not isinstance(raw, dict):
        errors.append(f"{where}: 轴模型必须是对象")
        return None
    if _looks_like_parts(raw):
        return _validate_parts_axis(name, raw, where, errors)
    unknown = set(raw) - _AXIS_MODEL_KEYS
    if unknown:
        errors.append(f"{where}: 轴模型含未知字段 {sorted(unknown)}")
        return None

    if "expr" in raw:
        if any(key in raw for key in ("typical", "ranges", "range", "sampler")):
            errors.append(f"{where}: expr 与 typical/ranges/range/sampler 互斥")
            return None
        tree, deps = _validate_expr(raw["expr"], axis_names - {name}, where, errors)
        return AxisSpec(name=name, expr=raw["expr"], expr_ast=tree, depends_on=deps)

    typical_raw = raw.get("typical", [])
    if typical_raw is None:
        typical_raw = []
    if not isinstance(typical_raw, list):
        errors.append(f"{where}.typical 必须是列表")
        return None
    typical: List[int] = []
    for index, value in enumerate(typical_raw):
        if not _is_int(value) or value < 1:
            errors.append(f"{where}.typical[{index}] 必须是 >=1 的整数")
            continue
        typical.append(value)

    sampler = raw.get("sampler")
    if sampler is None:
        # A single ``range`` implies balanced (Sobol) sampling by default;
        # ``ranges`` keeps the legacy per-segment behavior for compatibility.
        sampler = "sobol" if "range" in raw else "ranges"
    if sampler not in ("ranges", "sobol"):
        errors.append(
            f"{where}.sampler 只能是 'ranges' 或 'sobol'，当前 {sampler!r}"
        )
        return None
    if "range" in raw and "ranges" in raw:
        errors.append(f"{where}: range 与 ranges 互斥")
        return None
    plain_range: Optional[Segment] = None
    if "range" in raw:
        plain_range = _normalize_segment(raw["range"], f"{where}.range", errors)
        if plain_range is None:
            return None

    ranges_raw = raw.get("ranges", [])
    if ranges_raw is None:
        ranges_raw = []
    if not isinstance(ranges_raw, list):
        errors.append(f"{where}.ranges 必须是列表")
        return None
    segments: List[Segment] = []
    for index, segment_raw in enumerate(ranges_raw):
        segment = _normalize_segment(segment_raw, f"{where}.ranges[{index}]", errors)
        if segment is not None:
            segments.append(segment)
    segments.sort(key=lambda item: item.lo)
    for previous, current in zip(segments, segments[1:]):
        if current.lo <= previous.hi:
            errors.append(
                f"{where}.ranges 段重叠: {previous.as_text()} 与 {current.as_text()}"
            )

    if not typical and not segments and plain_range is None:
        errors.append(f"{where}: 必须至少提供 typical、ranges 或 range")
        return None
    return AxisSpec(
        name=name,
        typical=list(dict.fromkeys(typical)),
        segments=segments,
        sampler=sampler,
        plain_range=plain_range,
    )


def _validate_scene(scene_raw: Any, where: str, errors: List[str]) -> Optional[SceneSpec]:
    if not isinstance(scene_raw, dict):
        errors.append(f"{where}: scene 必须是对象")
        return None
    allowed = {"layout_param", "layout_params", "layout_pick", "axis_pick", "axes",
               "layouts", "asserts", "csv_attr_axes", "attr_axes", "shape_key_params",
               "shape_variants"}
    unknown = set(scene_raw) - allowed
    if unknown:
        errors.append(f"{where}: scene 含未知字段 {sorted(unknown)}")
        return None

    layout_param = scene_raw.get("layout_param")
    if layout_param is not None and (not isinstance(layout_param, str) or not layout_param.strip()):
        errors.append(f"{where}.layout_param 必须是字符串或 null")
        layout_param = None

    layout_params_raw = scene_raw.get("layout_params")
    layout_params: Optional[List[str]] = None
    if layout_params_raw is not None:
        if not isinstance(layout_params_raw, list):
            errors.append(f"{where}.layout_params 必须是字符串列表")
        elif not layout_params_raw:
            errors.append(f"{where}.layout_params 不能为空列表")
        else:
            layout_params = []
            for idx, item in enumerate(layout_params_raw):
                if not isinstance(item, str) or not item.strip():
                    errors.append(f"{where}.layout_params[{idx}] 必须是非空字符串")
                else:
                    layout_params.append(item.strip())
            if not layout_params:
                layout_params = None

    layout_pick = scene_raw.get("layout_pick", "round_robin")
    if layout_pick not in ("round_robin", "row"):
        errors.append(f"{where}.layout_pick 只能是 round_robin/row，当前 {layout_pick!r}")
        layout_pick = "round_robin"

    axis_pick = scene_raw.get("axis_pick", "scheduled")
    if axis_pick not in ("scheduled", "random"):
        errors.append(f"{where}.axis_pick 只能是 scheduled/random，当前 {axis_pick!r}")
        axis_pick = "scheduled"

    axes_raw = scene_raw.get("axes")
    if not isinstance(axes_raw, dict) or not axes_raw:
        errors.append(f"{where}.axes 必须是非空对象")
        return None
    axis_names = set(axes_raw.keys())
    axes: Dict[str, AxisSpec] = {}
    for axis_name, axis_raw in axes_raw.items():
        if not isinstance(axis_name, str) or not axis_name.strip():
            errors.append(f"{where}.axes: 轴名必须是非空字符串")
            continue
        axis = _validate_axis_model(
            axis_name, axis_raw, axis_names, f"{where}.axes[{axis_name}]", errors
        )
        if axis is not None:
            axes[axis_name] = axis

    asserts_raw = scene_raw.get("asserts", [])
    if asserts_raw is None:
        asserts_raw = []
    asserts: List[Tuple[str, ast.AST, List[str]]] = []
    if not isinstance(asserts_raw, list):
        errors.append(f"{where}.asserts 必须是字符串列表")
    else:
        defined_axes = set(axes.keys())
        for idx, assert_raw in enumerate(asserts_raw):
            tree, deps = _validate_assert_expr(
                assert_raw, defined_axes, f"{where}.asserts[{idx}]", errors
            )
            if tree is not None:
                asserts.append((assert_raw.strip(), tree, deps))

    csv_attr_axes_raw = scene_raw.get("csv_attr_axes", [])
    csv_attr_axes: List[str] = []
    if csv_attr_axes_raw:
        if not isinstance(csv_attr_axes_raw, list):
            errors.append(f"{where}.csv_attr_axes 必须是字符串列表")
        else:
            defined_axes = set(axes.keys())
            for idx, item in enumerate(csv_attr_axes_raw):
                if not isinstance(item, str) or not item.strip():
                    errors.append(f"{where}.csv_attr_axes[{idx}] 必须是非空字符串")
                elif item.strip() not in defined_axes:
                    errors.append(
                        f"{where}.csv_attr_axes[{idx}] 引用未定义轴 {item!r}")
                else:
                    csv_attr_axes.append(item.strip())

    attr_axes_raw = scene_raw.get("attr_axes", {})
    attr_axes: Dict[str, str] = {}
    if attr_axes_raw:
        if not isinstance(attr_axes_raw, dict):
            errors.append(f"{where}.attr_axes 必须是对象 {{参数名: 轴名}}")
        else:
            defined_axes = set(axes.keys())
            for param_name, axis_name in attr_axes_raw.items():
                if not isinstance(param_name, str) or not param_name.strip():
                    errors.append(f"{where}.attr_axes: 参数名必须是非空字符串")
                    continue
                if not isinstance(axis_name, str) or not axis_name.strip():
                    errors.append(f"{where}.attr_axes[{param_name}]: 轴名必须是非空字符串")
                    continue
                if axis_name.strip() not in defined_axes:
                    errors.append(
                        f"{where}.attr_axes[{param_name}]: 引用未定义轴 {axis_name!r}")
                    continue
                attr_axes[param_name.strip()] = axis_name.strip()

    shape_key_params_raw = scene_raw.get("shape_key_params", [])
    shape_key_params: List[str] = []
    if shape_key_params_raw:
        if (not isinstance(shape_key_params_raw, list)
                or any(not isinstance(item, str) or not item.strip()
                       for item in shape_key_params_raw)):
            errors.append(f"{where}.shape_key_params 必须是非空字符串列表")
        else:
            shape_key_params = [item.strip() for item in shape_key_params_raw]

    shape_variants_raw = scene_raw.get("shape_variants", [])
    shape_variants: List[ShapeVariant] = []
    if shape_variants_raw:
        if not isinstance(shape_variants_raw, list):
            errors.append(f"{where}.shape_variants 必须是列表")
        else:
            defined_axes = set(axes.keys())
            for idx, variant_raw in enumerate(shape_variants_raw):
                vwhere = f"{where}.shape_variants[{idx}]"
                if not isinstance(variant_raw, dict):
                    errors.append(f"{vwhere}: 变体必须是对象")
                    continue
                unknown = set(variant_raw) - {"when", "tensors"}
                if unknown:
                    errors.append(f"{vwhere}: 含未知字段 {sorted(unknown)}")
                    continue
                when_raw = variant_raw.get("when", {})
                if not isinstance(when_raw, dict):
                    errors.append(f"{vwhere}.when 必须是对象")
                    when_raw = {}
                when: Dict[str, Any] = {}
                for key, expected in when_raw.items():
                    if not isinstance(key, str) or not key.strip():
                        errors.append(f"{vwhere}.when: 参数名必须是非空字符串")
                        continue
                    if isinstance(expected, (dict, set)):
                        errors.append(f"{vwhere}.when[{key}]: 取值只能是标量/列表/'*'")
                        continue
                    when[key.strip()] = expected
                tensors_raw = variant_raw.get("tensors")
                if not isinstance(tensors_raw, dict) or not tensors_raw:
                    errors.append(f"{vwhere}.tensors 必须是非空对象")
                    continue
                tensors: Dict[str, List[Any]] = {}
                for tensor_name, tokens_raw in tensors_raw.items():
                    if not isinstance(tensor_name, str) or not tensor_name.strip():
                        errors.append(f"{vwhere}.tensors: 张量名必须是非空字符串")
                        continue
                    tokens = _as_token_list(
                        tokens_raw, f"{vwhere}.tensors[{tensor_name}]", errors)
                    for token in tokens:
                        if isinstance(token, str) and token not in defined_axes:
                            errors.append(
                                f"{vwhere}.tensors[{tensor_name}]: 引用未定义轴 {token!r}")
                    tensors[tensor_name] = tokens
                if tensors:
                    shape_variants.append(ShapeVariant(when=when, tensors=tensors))

    layouts_raw = scene_raw.get("layouts")
    if not isinstance(layouts_raw, dict) or not layouts_raw:
        errors.append(f"{where}.layouts 必须是非空对象")
        return None
    layouts: Dict[str, Dict[str, List[Any]]] = {}
    tensor_sets: List[Tuple[str, set[str]]] = []
    for layout_name, orders_raw in layouts_raw.items():
        if not isinstance(layout_name, str) or not layout_name.strip():
            errors.append(f"{where}.layouts: 布局名必须是非空字符串")
            continue
        if not isinstance(orders_raw, dict) or not orders_raw:
            errors.append(f"{where}.layouts[{layout_name}] 必须是非空对象")
            continue
        orders: Dict[str, List[Any]] = {}
        for tensor_name, tokens_raw in orders_raw.items():
            if not isinstance(tensor_name, str) or not tensor_name.strip():
                errors.append(f"{where}.layouts[{layout_name}]: 张量名必须是非空字符串")
                continue
            tokens = _as_token_list(
                tokens_raw, f"{where}.layouts[{layout_name}][{tensor_name}]", errors
            )
            for token in tokens:
                if isinstance(token, str) and token not in axes:
                    errors.append(
                        f"{where}.layouts[{layout_name}][{tensor_name}]: 引用未定义轴 {token!r}"
                    )
            orders[tensor_name] = tokens
        layouts[layout_name] = orders
        tensor_sets.append((layout_name, set(orders.keys())))

    if tensor_sets:
        base_layout, base_tensors = tensor_sets[0]
        for layout_name, tensors in tensor_sets[1:]:
            if tensors != base_tensors:
                missing = sorted(base_tensors - tensors)
                extra = sorted(tensors - base_tensors)
                errors.append(
                    f"{where}.layouts 张量集合不一致：{base_layout} 与 {layout_name} "
                    f"缺失={missing} 多出={extra}"
                )

    return SceneSpec(
        name=where,
        layout_param=layout_param,
        layout_pick=layout_pick,
        axis_pick=axis_pick,
        axes=axes,
        layouts=layouts,
        layout_params=layout_params,
        asserts=asserts,
        csv_attr_axes=csv_attr_axes,
        attr_axes=attr_axes,
        shape_key_params=shape_key_params,
        shape_variants=shape_variants,
    )


def validate_config(config: DimAxesConfig) -> List[str]:
    errors: List[str] = list(config.errors)
    if config.version not in (7, 8):
        errors.append(f"version 必须为 7 或 8，当前 {config.version!r}")
    if not config.profiles:
        errors.append("profiles 不能为空")
    seen_ids: set[str] = set()
    for profile in config.profiles:
        if not profile.id:
            errors.append("profiles: id 不能为空")
        elif profile.id in seen_ids:
            errors.append(f"profiles: id 重复 {profile.id!r}")
        else:
            seen_ids.add(profile.id)
        if not profile.operators:
            errors.append(f"profile {profile.id}: match.operators 不能为空")
        if not profile.scenes:
            errors.append(f"profile {profile.id}: scenes 不能为空")
        for scene_name, scene in profile.scenes.items():
            scene.name = scene_name
            if not scene.layout_param:
                continue
            for layout_name, orders in scene.layouts.items():
                for tensor_name, tokens in orders.items():
                    if not isinstance(tokens, list) or not tokens:
                        continue
            try:
                scene.resolve_axis_values(0, 0)
            except DimAxesError as exc:
                errors.append(f"profile {profile.id} scene {scene_name}: {exc}")
    return errors


def _load_profiles(raw_profiles: Any, errors: List[str]) -> List[Profile]:
    if not isinstance(raw_profiles, list):
        errors.append("profiles 必须是列表")
        return []
    profiles: List[Profile] = []
    for index, profile_raw in enumerate(raw_profiles):
        where = f"profiles[{index}]"
        if not isinstance(profile_raw, dict):
            errors.append(f"{where}: profile 必须是对象")
            continue
        unknown = set(profile_raw) - {"id", "match", "scenes"}
        if unknown:
            errors.append(f"{where}: profile 含未知字段 {sorted(unknown)}")
            continue
        profile_id = profile_raw.get("id")
        if not isinstance(profile_id, str) or not profile_id.strip():
            errors.append(f"{where}.id 必须是非空字符串")
            profile_id = ""
        match_raw = profile_raw.get("match")
        if not isinstance(match_raw, dict):
            errors.append(f"{where}.match 必须是对象")
            match_raw = {}
        unknown_match = set(match_raw) - {"operators", "exclude"}
        if unknown_match:
            errors.append(f"{where}.match 含未知字段 {sorted(unknown_match)}")
        operators = match_raw.get("operators", [])
        if not isinstance(operators, list) or any(
            not isinstance(item, str) or not item for item in operators
        ):
            errors.append(f"{where}.match.operators 必须是非空字符串列表")
            operators = []
        exclude = match_raw.get("exclude", [])
        if not isinstance(exclude, list) or any(
            not isinstance(item, str) or not item for item in exclude
        ):
            errors.append(f"{where}.match.exclude 必须是字符串列表")
            exclude = []

        scenes_raw = profile_raw.get("scenes")
        scenes: Dict[str, SceneSpec] = {}
        if not isinstance(scenes_raw, dict) or not scenes_raw:
            errors.append(f"{where}.scenes 必须是非空对象")
        else:
            for scene_name, scene_raw in scenes_raw.items():
                if not isinstance(scene_name, str) or not scene_name.strip():
                    errors.append(f"{where}.scenes: 场景名必须是非空字符串")
                    continue
                scene = _validate_scene(scene_raw, f"{where}.scenes[{scene_name}]", errors)
                if scene is not None:
                    scene.name = scene_name
                    scenes[scene_name] = scene
        profiles.append(
            Profile(id=profile_id, operators=operators, exclude=exclude, scenes=scenes)
        )
    return profiles


def load_dim_axes(path: Optional[str | os.PathLike] = None, *,
                  strict: bool = True) -> Optional[DimAxesConfig]:
    config_path = Path(path) if path else DEFAULT_DIM_AXES_PATH
    if not config_path.is_file():
        return None
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DimAxesError(f"读取 dim_axes 配置失败 {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DimAxesError(f"dim_axes 配置根节点必须是对象: {config_path}")

    errors: List[str] = []
    unknown_root = set(raw) - {"version", "profiles"}
    if unknown_root:
        errors.append(f"根节点含未知字段 {sorted(unknown_root)}")
    version = raw.get("version")
    profiles = _load_profiles(raw.get("profiles"), errors)
    config = DimAxesConfig(
        version=version, profiles=profiles, path=str(config_path), errors=errors
    )
    errors.extend(validate_config(config))
    errors = list(dict.fromkeys(errors))
    config.errors = errors
    if errors and strict:
        raise DimAxesError("dim_axes 配置校验失败:\n- " + "\n- ".join(errors))
    return config


def resolve_scene(config: Optional[DimAxesConfig], operator_name: str,
                  requested_scene: Optional[str] = None
                  ) -> Tuple[Optional[Profile], Optional[SceneSpec], str]:
    if config is None:
        return None, None, "no_config"
    profile = config.resolve_profile(operator_name)
    if profile is None:
        return None, None, "no_profile"
    if requested_scene not in (None, ""):
        scene = profile.scenes.get(requested_scene)
        if scene is None:
            return profile, None, f"scene_not_found:{requested_scene}"
        return profile, scene, "explicit"
    scene = profile.scenes.get("default")
    if scene is not None:
        return profile, scene, "default"
    if len(profile.scenes) == 1:
        return profile, next(iter(profile.scenes.values())), "single_scene"
    return profile, None, "scene_required"


def iter_axis_values(scene: SceneSpec) -> Iterable[Tuple[str, AxisSpec]]:
    for name, axis in scene.axes.items():
        yield name, axis
