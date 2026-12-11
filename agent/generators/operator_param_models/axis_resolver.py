# -*- coding: UTF-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
"""
功能：按 dim_axes 场景把轴值解析为每个张量的 shape。

轴值与布局解耦：先按用例序号算出所有轴值，再按选中布局的"张量 -> 轴序列"
组装 shape；不读取 shape_definitions.json。

支持可选 ``shape_variants``：当 shape 由 layout 之外的额外参数（如 quant_mode）
共同决定时，按本用例参数取值匹配变体，在 layout 基础轴序上按张量覆盖。
"""
from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Tuple

from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.operator_param_models.dim_axes import (
    DimAxesError, SceneSpec, ShapeVariant, _eval_expr,
)

logger = LazyLogger()


class AxisShapeResolver:
    def __init__(self, scene: SceneSpec, seed: int = 42):
        self.scene = scene
        self.seed = int(seed)
        self._case_index = 0
        self._layout: Optional[str] = None
        self._variant: Optional[ShapeVariant] = None
        self._axis_values: Dict[str, int] = {}
        self._layout_by_case: Dict[int, str] = {}
        self._variant_by_case: Dict[int, Optional[ShapeVariant]] = {}
        self._used_by_case: Dict[int, set[str]] = {}

    @property
    def layout(self) -> str:
        if self._layout is None:
            raise DimAxesError(f"场景 {self.scene.name} 尚未 begin_case")
        return self._layout

    @property
    def axis_values(self) -> Dict[str, int]:
        return dict(self._axis_values)

    def managed_tensor(self, param_name: str) -> bool:
        key = self.scene.layout_tensor_key(param_name)
        return any(key in orders for orders in self.scene._all_order_maps())

    def begin_case(self, case_index: int, row_layout: Optional[str] = None,
                   case_params: Optional[Dict[str, Any]] = None) -> None:
        self._case_index = int(case_index)
        self._layout = self.scene.resolve_layout(self._case_index, row_layout)
        self._layout_by_case[self._case_index] = self._layout
        self._variant = self.scene.match_variant(case_params)
        self._variant_by_case[self._case_index] = self._variant
        used = self.scene.used_axes_for(self._layout, self._variant)
        self._used_by_case[self._case_index] = used
        values: Dict[str, int] = {}
        for name in self.scene.topological_axes():
            if name not in used:
                continue
            axis = self.scene.axes[name]
            if axis.is_expr:
                values[name] = int(_eval_expr(axis.expr_ast, values, name))
                continue
            index = sum(
                1
                for earlier_index, earlier_used in self._used_by_case.items()
                if earlier_index < self._case_index and name in earlier_used
            )
            value = axis.value_at(index, self.seed, self.scene.axis_pick)
            # KV sequence length must be >= query length. When the sampled
            # oriKvS <= qS, raise it just above qS (deterministic bump) so the
            # documented ``qS <= oriKvS`` relation always holds. Dependent expr
            # axes (cmpKvS / block counts) are computed after this axis is set.
            if name == "oriKvS" and "qS" in values and int(value) <= int(values["qS"]):
                value = int(values["qS"]) + 1
            values[name] = value
            logger.debug(
                "dim_axes axis value, case=%s layout=%s variant=%s axis=%s index=%s value=%s",
                self._case_index, self._layout,
                self._variant.when if self._variant else None,
                name, index, values[name],
            )
        # TopK widths cannot exceed the per-batch KV capacity. Clamp the sampled
        # TopK axes to ``kvS // b`` so the sparse-index last dim never asks for
        # more keys than a batch actually holds (keeps the documented
        # ``K <= kvS`` relation without changing the axis sampling schedule).
        for _k_name, _kv_name in (("oriKvK", "oriKvS"), ("cmpKvK", "cmpKvS")):
            if (
                _k_name in values
                and _kv_name in values
                and "b" in values
            ):
                _cap = max(1, int(values[_kv_name]) // max(1, int(values["b"])))
                if values[_k_name] > _cap:
                    values[_k_name] = _cap
        # 场景级断言：缺的依赖轴（未出现在当前布局）按本例确定性补算后再校验，
        # 不满足时先尝试在声明集合内重选"除数轴"满足整除类断言，仍不满足才报错。
        assert_values = dict(values)
        missing = self.scene.assert_axis_names() - set(assert_values)
        if missing:
            assert_values.update(
                self.scene.resolve_axes_for_tokens(
                    sorted(missing), self._case_index, self.seed
                )
            )
        try:
            self.scene.evaluate_asserts(assert_values)
        except DimAxesError:
            if not self._repair_divisibility(values, used):
                raise
            assert_values = dict(values)
            missing = self.scene.assert_axis_names() - set(assert_values)
            if missing:
                assert_values.update(
                    self.scene.resolve_axes_for_tokens(
                        sorted(missing), self._case_index, self.seed
                    )
                )
            self.scene.evaluate_asserts(assert_values)
        self._axis_values = values

    def _repair_divisibility(self, values: Dict[str, int], used: set[str]) -> bool:
        """对 `A % B == 0` 类断言：当 B 不整除 A 时，在 B 自身声明的取值集合内
        重选一个能整除 A 的值（优先最大），并重算派生轴。只调整除数轴、不改声明的
        range/typical 集合本身。"""
        changed = False
        for _text, tree, _deps in self.scene.asserts:
            node = getattr(tree, "body", None)
            if not (isinstance(node, ast.Compare) and len(node.ops) == 1
                    and isinstance(node.ops[0], ast.Eq)):
                continue
            left, right = node.left, node.comparators[0]
            if not (isinstance(right, ast.Constant) and right.value == 0):
                continue
            if not (isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod)
                    and isinstance(left.left, ast.Name) and isinstance(left.right, ast.Name)):
                continue
            a_name, b_name = left.left.id, left.right.id
            if a_name not in values or b_name not in values:
                continue
            a_val, b_val = int(values[a_name]), int(values[b_name])
            if b_val != 0 and a_val % b_val == 0:
                continue
            spec = self.scene.axes.get(b_name)
            candidates = [int(c) for c in (spec.coverage_schedule() if spec else []) if int(c) > 0]
            if 1 not in candidates:
                candidates.append(1)
            best = None
            for cand in candidates:
                if cand > 0 and a_val % cand == 0 and (best is None or cand > best):
                    best = cand
            if best is None or best == b_val:
                continue
            values[b_name] = best
            changed = True
            for name in self.scene.topological_axes():
                if name not in used:
                    continue
                axis = self.scene.axes[name]
                if axis.is_expr and all(dep in values for dep in axis.depends_on):
                    values[name] = int(_eval_expr(axis.expr_ast, values, name))
        return changed

    def resolve(self, param_name: str) -> Tuple[List[int], Dict[str, int], str]:
        if not self.managed_tensor(param_name):
            raise DimAxesError(
                f"场景 {self.scene.name} 未在布局中定义张量 {param_name!r}；"
                "命中 dim_axes 后不允许回落旧 shape 逻辑"
            )
        shape, used = self.scene.build_tensor_shape(
            self.layout, param_name, self._axis_values, self._variant
        )
        return shape, used, self.layout

    def resolve_with_axes(self, param_name: str, tokens: List) -> Tuple[List[int], Dict[str, int], str]:
        """用文档识别出的轴序 tokens 解析未在 layouts 声明的张量 shape。

        轴值取自当前场景 axes（dim_axes 的取值范围），派生轴按其依赖重算；不再
        对"布局未覆盖"的张量 fail-closed。
        """
        if not isinstance(tokens, list) or not tokens:
            raise DimAxesError(
                f"张量 {param_name!r} 未在场景 {self.scene.name} 的布局中，且没有可用的 "
                f"shape_axes 轴序列"
            )
        values = self.scene.resolve_axes_for_tokens(tokens, self._case_index, self.seed)
        shape, used = self.scene.build_shape_from_tokens(tokens, values)
        return shape, used, self._layout or ""

    def resolve_axis_expression(self, expr: str) -> int:
        """按当前用例的场景轴取值求值一个轴表达式（如 B、B + 1、2 * B）。

        表达式引用的轴若不在当前布局直接使用的轴集合内，会按需补算；仍无法
        解析时抛 ``DimAxesError``，由调用方决定跳过候选还是回退默认长度。
        """
        try:
            tree = ast.parse(expr.strip(), mode="eval")
        except SyntaxError as exc:
            raise DimAxesError(f"轴表达式语法错误 {expr!r}: {exc}") from exc
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        values = self.scene.resolve_axes_for_tokens(
            sorted(names), self._case_index, self.seed)
        values.update(self._axis_values)
        return int(_eval_expr(tree, values, expr))

    def layout_for_case(self) -> str:
        return self.layout
