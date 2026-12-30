# -*- coding: UTF-8 -*-
"""INVALID 候选生成：E2 轴约束解析与边界/有界搜索，E1/E3/E4/E7 候选，E5/E6 候选。"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from ..common import normalize_dtype
from .config import InvalidSpec
from .verify import dtype_limits, value_representable


# ---------------------------------------------------------------------------
# E2 轴约束解析与候选边界/有界搜索
#
# 只识别下面列出的写法；其它表达式返回空列表。
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AxisConstraint:
    kind: str  # eq/ge/gt/le/lt/chain/in/mod/all
    param: str
    axis: Optional[int] = None
    op: Optional[str] = None
    bound: Any = None
    low: Optional[int] = None
    high: Optional[int] = None
    values: Tuple[int, ...] = ()
    divisor: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "param": self.param,
            "axis": self.axis,
            "op": self.op,
            "bound": self.bound,
            "low": self.low,
            "high": self.high,
            "values": list(self.values),
            "divisor": self.divisor,
        }


@dataclass(frozen=True)
class Boundary:
    value: int
    side: int  # -1 / +1：远离声明值域的方向


def constraint_from_dict(data: Dict[str, Any]) -> AxisConstraint:
    return AxisConstraint(
        kind=str(data.get("kind")),
        param=str(data.get("param")),
        axis=data.get("axis"),
        op=data.get("op"),
        bound=data.get("bound"),
        low=data.get("low"),
        high=data.get("high"),
        values=tuple(data.get("values") or ()),
        divisor=data.get("divisor"),
    )


def _int_const(node: ast.AST) -> Optional[int]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) \
            and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _int_const(node.operand)
        return -inner if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _int_const(node.operand)
    return None


def _shape_axis_ref(node: ast.AST) -> Optional[Tuple[str, int]]:
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) \
            and isinstance(node.value.value, ast.Name) and node.value.attr == "shape":
        index = _int_const(node.slice)
        if index is not None:
            return node.value.value.id, index
    return None


def _const_list(node: ast.AST) -> Optional[Tuple[int, ...]]:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values: List[int] = []
        for element in node.elts:
            value = _int_const(element)
            if value is None:
                return None
            values.append(value)
        if values:
            return tuple(values)
    return None


_NORMAL_OP = {
    ast.Eq: "eq", ast.Gt: "gt", ast.GtE: "ge",
    ast.Lt: "lt", ast.LtE: "le",
}
_FLIP_OP = {"eq": "eq", "gt": "lt", "ge": "le", "lt": "gt", "le": "ge"}


def _parse_single_compare(node: ast.Compare, real_name) -> Optional[AxisConstraint]:
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return None
    op = node.ops[0]
    left, right = node.left, node.comparators[0]

    # p.shape[i] % N == 0
    if isinstance(op, ast.Eq) and isinstance(left, ast.BinOp) \
            and isinstance(left.op, ast.Mod):
        ref = _shape_axis_ref(left.left)
        divisor = _int_const(left.right)
        zero = _int_const(right)
        if ref is not None and divisor is not None and zero == 0:
            return AxisConstraint(kind="mod", param=real_name(ref[0]), axis=ref[1],
                                  op="mod==0", divisor=divisor)
        return None

    ref = _shape_axis_ref(left)
    reversed_side = False
    if ref is None:
        ref = _shape_axis_ref(right)
        reversed_side = ref is not None
    if ref is None:
        return None
    param, axis = ref
    value_node = left if reversed_side else right

    if isinstance(op, ast.In):
        values = _const_list(value_node)
        if values is None:
            return None
        return AxisConstraint(kind="in", param=real_name(param), axis=axis,
                              op="in", values=values)

    value = _int_const(value_node)
    if value is None:
        return None
    op_kind = _NORMAL_OP.get(type(op))
    if op_kind is None:
        return None
    if reversed_side:
        op_kind = _FLIP_OP[op_kind]
    return AxisConstraint(kind=op_kind, param=real_name(param), axis=axis,
                          op=op_kind, bound=value)


def _parse_chain(node: ast.Compare, real_name) -> Optional[AxisConstraint]:
    if len(node.ops) != 2 or len(node.comparators) != 2:
        return None
    left_value = _int_const(node.left)
    middle = _shape_axis_ref(node.comparators[0])
    right_value = _int_const(node.comparators[1])
    if left_value is None or middle is None or right_value is None:
        return None
    op0, op1 = node.ops
    if isinstance(op0, ast.LtE) and isinstance(op1, ast.LtE):
        low, high = left_value, right_value
    elif isinstance(op0, ast.GtE) and isinstance(op1, ast.GtE):
        low, high = right_value, left_value
    else:
        return None
    if low > high:
        return None
    return AxisConstraint(kind="chain", param=real_name(middle[0]), axis=middle[1],
                          op="chain", low=low, high=high)


def _parse_all(node: ast.Call, real_name) -> Optional[AxisConstraint]:
    if not (isinstance(node.func, ast.Name) and node.func.id == "all"):
        return None
    if len(node.args) != 1 or node.keywords:
        return None
    generator = node.args[0]
    if not isinstance(generator, ast.GeneratorExp) or len(generator.generators) != 1:
        return None
    comp = generator.generators[0]
    if comp.ifs or not isinstance(comp.target, ast.Name):
        return None
    iterator = comp.iter
    if not (isinstance(iterator, ast.Attribute) and iterator.attr == "shape"
            and isinstance(iterator.value, ast.Name)):
        return None
    if not isinstance(generator.elt, ast.Compare):
        return None
    compare = generator.elt
    if len(compare.ops) != 1 or len(compare.comparators) != 1:
        return None
    left, right = compare.left, compare.comparators[0]
    op = _NORMAL_OP.get(type(compare.ops[0]))
    if op is None:
        return None
    target = comp.target.id
    if isinstance(left, ast.Name) and left.id == target:
        value = _int_const(right)
    elif isinstance(right, ast.Name) and right.id == target:
        value = _int_const(left)
        op = _FLIP_OP[op]
    else:
        return None
    if value is None:
        return None
    return AxisConstraint(kind="all", param=real_name(iterator.value.id),
                          op=op, bound=value)


def parse_axis_constraints(node: Optional[ast.AST], real_name=None) -> List[AxisConstraint]:
    if node is None:
        return []
    real_name = real_name or (lambda name: name)
    if isinstance(node, ast.Call):
        item = _parse_all(node, real_name)
        return [item] if item is not None else []
    if isinstance(node, ast.Compare):
        if len(node.ops) == 1:
            item = _parse_single_compare(node, real_name)
            if item is not None:
                return [item]
        if len(node.ops) == 2:
            item = _parse_chain(node, real_name)
            if item is not None:
                return [item]
    return []


def expand_all(constraint: AxisConstraint, axis_count: int) -> List[AxisConstraint]:
    if constraint.kind != "all":
        return [constraint]
    op_map = {"eq": "eq", "ge": "ge", "gt": "gt", "le": "le", "lt": "lt"}
    kind = op_map.get(constraint.op or "")
    if kind is None:
        return []
    out: List[AxisConstraint] = []
    for axis in range(max(0, int(axis_count))):
        out.append(AxisConstraint(
            kind=kind, param=constraint.param, axis=axis,
            op=constraint.op, bound=constraint.bound))
    return out


def constraint_violable(constraint: AxisConstraint) -> bool:
    if constraint.kind == "all":
        op = constraint.op
        bound = constraint.bound
        if op == "eq":
            return int(bound) >= 0
        if op == "le":
            return int(bound) >= 0
        if op == "ge":
            return int(bound) > 0
        if op == "gt":
            return int(bound) >= 0
        if op == "lt":
            return int(bound) > 0
        return False
    kind = constraint.kind
    if kind == "ge":
        return int(constraint.bound) > 0
    if kind == "gt":
        return int(constraint.bound) >= 0
    if kind == "lt":
        return int(constraint.bound) > 0
    if kind == "le":
        return int(constraint.bound) >= 0
    if kind == "eq":
        return int(constraint.bound) >= 0
    if kind == "in":
        return any(int(value) >= 0 for value in constraint.values)
    if kind == "chain":
        return constraint.high is not None and int(constraint.high) >= 0
    if kind == "mod":
        return int(constraint.divisor or 0) > 1
    return False


def boundaries(constraint: AxisConstraint) -> List[Boundary]:
    kind = constraint.kind
    if kind == "eq":
        value = int(constraint.bound)
        return [Boundary(value - 1, -1), Boundary(value + 1, 1)]
    if kind == "ge":
        return [Boundary(int(constraint.bound) - 1, -1)]
    if kind == "gt":
        return [Boundary(int(constraint.bound), -1)]
    if kind == "le":
        return [Boundary(int(constraint.bound) + 1, 1)]
    if kind == "lt":
        return [Boundary(int(constraint.bound), 1)]
    if kind == "chain":
        return [Boundary(int(constraint.low) - 1, -1),
                Boundary(int(constraint.high) + 1, 1)]
    if kind == "in":
        values = list(constraint.values)
        if not values:
            return []
        return [Boundary(min(values) - 1, -1), Boundary(max(values) + 1, 1)]
    if kind == "mod":
        divisor = int(constraint.divisor)
        return [Boundary(divisor - 1, -1), Boundary(divisor + 1, 1)]
    if kind == "all":
        return []
    return []


def search_values(constraint: AxisConstraint, boundary: Boundary,
                  window: int) -> Iterator[int]:
    """边界值被淘汰后的备选搜索：朝远离声明值域的方向取整数（步长 1）。"""
    limit = max(0, int(window))
    if limit <= 0:
        return
    kind = constraint.kind
    if kind == "mod":
        divisor = int(constraint.divisor)
        emitted = 0
        seen: set = set()
        side = boundary.side
        k = 2
        while emitted < limit:
            for value in (k * divisor + side, k * divisor - side):
                if value < 0 or value in seen:
                    continue
                seen.add(value)
                yield value
                emitted += 1
                if emitted >= limit:
                    break
            k += 1
        return
    step = boundary.side
    value = boundary.value + step
    emitted = 0
    while emitted < limit:
        if value < 0:
            if step < 0:
                break
            value += step
            continue
        yield value
        emitted += 1
        value += step


def axis_constraint_boundary_values(constraint: AxisConstraint) -> List[int]:
    return [item.value for item in boundaries(constraint)]


def other_axis_boundary_values(ruleset, param: str, axis: int,
                               exclude_rule_id: Optional[str] = None) -> List[int]:
    """同一参数同一轴上其它约束的边界外侧，用作 E6 的轴值候选。"""
    values: List[int] = []
    for rule in ruleset.rules:
        if rule.rule_id == exclude_rule_id or rule.kind != "atom" or rule.atom is None:
            continue
        for item in parse_axis_constraints(rule.atom.conclusion_node,
                                           ruleset.real_param_name):
            if item.param != param:
                continue
            if item.kind == "all":
                expanded = expand_all(item, max(axis + 1, 8))
                concrete = [x for x in expanded if x.axis == axis]
            else:
                concrete = [item] if item.axis == axis else []
            for one in concrete:
                for value in axis_constraint_boundary_values(one):
                    if value not in values:
                        values.append(value)
    return values


# ---------------------------------------------------------------------------
# E1 / E3 / E4 / E7 候选（声明域相关）
# ---------------------------------------------------------------------------
def _canon_enum_value(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    return value


def in_allowed(value: Any, allowed: Sequence[Any]) -> bool:
    target = _canon_enum_value(value)
    for item in allowed:
        if isinstance(item, bool) and isinstance(target, (int, float)):
            if int(item) == target:
                return True
        elif isinstance(target, (int, float)) and isinstance(item, (int, float)) \
                and not isinstance(item, bool):
            if target == item:
                return True
        elif item == value:
            return True
    return False


def dtype_complement(declared: Sequence[str], spec: InvalidSpec) -> List[str]:
    declared_set = {str(value) for value in declared}
    return [value for value in spec.dtype_universe if value not in declared_set]


def format_complement(declared: Sequence[str], spec: InvalidSpec) -> List[str]:
    declared_set = {str(value).upper() for value in declared}
    return [value for value in spec.format_universe if str(value).upper() not in declared_set]


def ndim_candidates(info) -> Tuple[List[Tuple[int, str]], List[int]]:
    """E3 的 (下界-1, 上界+1) 候选；返回 (候选/排除, 声明或默认域)。"""
    dims = list(info.dimension_values) if getattr(info, "dimension_values", None) else []
    dims = [int(v) for v in dims if isinstance(v, int) and not isinstance(v, bool)]
    if not dims:
        dims = list(range(1, 9))
    lower, upper = min(dims), max(dims)
    candidates: List[Tuple[int, str]] = []
    low_candidate = lower - 1
    if low_candidate == 0:
        candidates.append((0, "ZERO_DIM_UNSUPPORTED"))
    elif low_candidate < 0:
        candidates.append((low_candidate, "NEGATIVE_RANK"))
    else:
        candidates.append((low_candidate, ""))
    candidates.append((upper + 1, ""))
    # 上下界候选相同时只留一个
    seen = set()
    deduped: List[Tuple[int, str]] = []
    for item in candidates:
        if item[0] in seen:
            continue
        seen.add(item[0])
        deduped.append(item)
    return deduped, dims


def enum_candidates(info, spec: InvalidSpec) -> Tuple[List[Dict[str, Any]], bool]:
    """E7 候选：返回 (候选列表, 补集为空)。

    synth=True 的候选是自由字符串，运行时按基准当前值加配置后缀合成。
    """
    allowed = list(getattr(info, "allowed_values", ()) or ())
    dtype = info.dtype_values[0] if getattr(info, "dtype_values", None) else None
    dtype_name = str(normalize_dtype(dtype, "attr")) if isinstance(dtype, str) else ""
    numeric_allowed = [
        _canon_enum_value(value) for value in allowed
        if isinstance(value, (int, float, bool))
    ]
    has_string_allowed = any(isinstance(value, str) for value in allowed)

    if dtype_name in spec.small_enum_dtypes:
        if dtype_name == "bool":
            domain = [0, 1]
        else:
            limits = dtype_limits(dtype, "attr")
            domain = [] if limits is None else list(
                range(int(limits[0]), int(limits[1]) + 1))
        values = [
            {"value": value, "synth": False}
            for value in domain if not in_allowed(value, allowed)
        ]
        return values, not values

    if dtype_name == "string" or has_string_allowed:
        return [{"value": None, "synth": True}], False

    if numeric_allowed:
        low, high = min(numeric_allowed), max(numeric_allowed)
        raw_values: List[Any] = [low - 1, high + 1]
        raw_values.extend(spec.enum_fallback_values)
        candidates: List[Dict[str, Any]] = []
        seen: set = set()
        for value in raw_values:
            key = _canon_enum_value(value)
            if key in seen:
                continue
            seen.add(key)
            if in_allowed(value, allowed):
                continue
            candidates.append({"value": value, "synth": False})
            if len(candidates) >= spec.enum_large_max_candidates:
                break
        return candidates, not candidates

    # 没有可枚举的数值域：按配置兜底值给出集合外候选
    candidates = []
    for value in spec.enum_fallback_values:
        if not in_allowed(value, allowed):
            candidates.append({"value": value, "synth": False})
    return candidates, not candidates


def filter_representable(candidates: Sequence[Dict[str, Any]], info) -> List[Tuple[Dict[str, Any], bool]]:
    """返回 (候选, 是否可表示)；synth 字符串（运行期合成）按可表示处理。"""
    dtype = info.dtype_values[0] if getattr(info, "dtype_values", None) else None
    out: List[Tuple[Dict[str, Any], bool]] = []
    for candidate in candidates:
        if candidate.get("synth"):
            out.append((candidate, True))
            continue
        ok = value_representable(candidate.get("value"), dtype, "attr")
        out.append((candidate, ok))
    return out


# ---------------------------------------------------------------------------
# E5 / E6 关系目标的候选（基准相关）
# ---------------------------------------------------------------------------
def e5_candidates(payload: Dict[str, Any], operands: Sequence[str],
                  ruleset, spec: InvalidSpec) -> List[Dict[str, Any]]:
    """E5：每个操作数先取自身声明集合里的其它值，再取 dtype 全集 − 声明集合。"""
    from .mutate import find_entry

    out: List[Dict[str, Any]] = []
    seen: set = set()
    for name in operands:
        entry = find_entry(payload, name)
        if entry is None:
            continue
        current = str(entry.get("dtype"))
        info = ruleset.subjects.by_name(name)
        declared = [str(value) for value in (info.dtype_values if info else ())]
        declared_set = set(declared)
        ordered: List[str] = []
        for value in declared:
            if value != current and value not in ordered:
                ordered.append(value)
        for value in spec.dtype_universe:
            if value != current and value not in declared_set and value not in ordered:
                ordered.append(value)
        for value in ordered:
            key = (name, value)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "param": name,
                "field": "dtype",
                "value": value,
            })
    return out


def e6_candidates(payload: Dict[str, Any], operands: Sequence[str],
                  ruleset, spec: InvalidSpec, *,
                  exclude_rule_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """E6：先改秩（声明范围内 ±1，再越界），再逐轴改值。

    任一操作数是转置态时只改轴值。轴值还会试同一轴上其它约束的边界外侧。
    """
    from .mutate import find_entry, is_transposed
    from .verify import logical_entry

    any_transposed = any(is_transposed(payload, name) for name in operands)
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for name in operands:
        entry = find_entry(payload, name)
        if entry is None:
            continue
        info = ruleset.subjects.by_name(name)
        dims = list(info.dimension_values) if info and info.dimension_values else []
        dims = [int(v) for v in dims if isinstance(v, int) and not isinstance(v, bool)]
        if not dims:
            dims = list(range(1, 9))
        low_rank, high_rank = min(dims), max(dims)
        logical = logical_entry(entry)
        shape = logical.get("shape")
        if not isinstance(shape, list) or (shape and isinstance(shape[0], list)):
            continue
        rank = len(shape)
        if not any_transposed:
            rank_values: List[int] = []
            for value in (rank - 1, rank + 1):
                if low_rank <= value <= high_rank:
                    rank_values.append(value)
            for value in (low_rank - 1, high_rank + 1):
                if value >= 1:
                    rank_values.append(value)
            for value in rank_values:
                if value == rank:
                    continue
                key = (name, "rank", value)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"param": name, "field": "rank", "value": value})
        for axis in range(rank):
            current = shape[axis]
            if not isinstance(current, int) or isinstance(current, bool):
                continue
            values = [current - 1, current + 1, 1, 2, 0]
            values.extend(other_axis_boundary_values(
                ruleset, name, axis, exclude_rule_id=exclude_rule_id))
            for value in values:
                if not isinstance(value, int) or isinstance(value, bool):
                    continue
                if value < 0 or value == current:
                    continue
                key = (name, "shape", axis, value)
                if key in seen:
                    continue
                seen.add(key)
                out.append({
                    "param": name,
                    "field": f"shape[{axis}]",
                    "axis_index": axis,
                    "value": value,
                })
    return out
