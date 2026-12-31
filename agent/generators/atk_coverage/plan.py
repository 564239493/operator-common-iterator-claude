"""配额计划：每个槽位每个参数取什么；跨列联合规划。"""

from __future__ import annotations

import ast
import math
import random
import re

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Iterable
from dataclasses import dataclass, field

from .common import (
    SubjectIndex,
    build_subject_index,
    constraint_exprs,
    detect_derived_params,
    is_float_dtype,
    normalize_dtype,
    output_tensor_names,
    is_bounded_int_domain,
    reachable_domain,
    apportion_largest_remainder,
    derive_seed,
    fair_sequence,
    judgment_band,
    quota_targets,
    weight_for,
)

# ---- 跨列联合规划 ----
_MISSING = object()

Fact = Tuple[str, ...]
Condition = Tuple[Any, ...]


# ---------------------------------------------------------------------------
# AST 小工具
# ---------------------------------------------------------------------------
def _const(node) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub))
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))
            and not isinstance(node.operand.value, bool)):
        value = node.operand.value
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [_const(e) for e in node.elts]
        if all(v is not _MISSING for v in values):
            return tuple(values)
    return _MISSING


def _scalar_ref(node) -> Optional[str]:
    if (isinstance(node, ast.Attribute) and node.attr == "range_value"
            and isinstance(node.value, ast.Name)):
        return node.value.id
    return None


def _dtype_ref(node) -> Optional[str]:
    if (isinstance(node, ast.Attribute) and node.attr == "dtype"
            and isinstance(node.value, ast.Name)):
        return node.value.id
    return None


def _rank_ref(node) -> Optional[str]:
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "len" and len(node.args) == 1 and not node.keywords):
        inner = node.args[0]
        if (isinstance(inner, ast.Attribute) and inner.attr == "shape"
                and isinstance(inner.value, ast.Name)):
            return inner.value.id
    if (isinstance(node, ast.Attribute) and node.attr == "dimension"
            and isinstance(node.value, ast.Name)):
        return node.value.id
    return None


def _shape_slice_ref(node, source: str = "") -> Optional[Tuple[str, int]]:
    """`A.shape[:-k]`（前缀切片，k 为常数）→ (A, -k)。后缀切片 `[-k:]` 不算（它只约束末轴）。"""
    if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape" and isinstance(node.value.value, ast.Name)):
        return None
    sl = node.slice
    if not isinstance(sl, ast.Slice) or sl.step is not None or sl.lower is not None:
        return None  # `[-k:]` 是后缀；两端都有限也不是前缀
    if sl.upper is None:
        return node.value.value.id, 0  # `[:]` 整条
    value = _const(sl.upper)
    if value is _MISSING or not isinstance(value, int) or isinstance(value, bool) or value >= 0:
        return None
    if source:
        segment = ast.get_source_segment(source, sl)
        if segment is None or not segment.lstrip().startswith(":"):
            return None
    return node.value.value.id, value


def _rank_plus_const(node) -> Optional[Tuple[str, int]]:
    """`len(B.shape) + k` / `k + len(B.shape)` / `len(B.shape) - k` → (B, 偏移)。"""
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub)):
        return None
    left, right = node.left, node.right
    base = _rank_ref(left)
    k = _const(right)
    if base is None or k is _MISSING or not isinstance(k, int) or isinstance(k, bool):
        base = _rank_ref(right)
        k = _const(left)
        if base is None or k is _MISSING or not isinstance(k, int) or isinstance(k, bool) \
                or not isinstance(node.op, ast.Add):
            return None
        return base, k
    return base, (k if isinstance(node.op, ast.Add) else -k)


# ---------------------------------------------------------------------------
# 条件（按计划值判定）
# ---------------------------------------------------------------------------
def _condition_of(node) -> Optional[Condition]:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return ("const", node.value)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "not" \
            and len(node.args) == 1:
        inner = _condition_of(node.args[0])
        return ("not", inner) if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _condition_of(node.operand)
        return ("not", inner) if inner is not None else None
    if isinstance(node, ast.BoolOp):
        parts = [_condition_of(v) for v in node.values]
        if any(p is None for p in parts):
            return None
        return ("and" if isinstance(node.op, ast.And) else "or", tuple(parts))
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        return None
    op = node.ops[0]
    left, right = node.left, node.comparators[0]
    scalar = _scalar_ref(left)
    if scalar is not None:
        if isinstance(op, (ast.Eq, ast.NotEq)):
            value = _const(right)
            if value is _MISSING:
                return None
            return ("scalar_eq" if isinstance(op, ast.Eq) else "scalar_ne", scalar, value)
        if isinstance(op, ast.In) and isinstance(right, (ast.List, ast.Tuple, ast.Set)):
            values = [_const(e) for e in right.elts]
            if any(v is _MISSING for v in values):
                return None
            return ("scalar_in", scalar, tuple(values))
        if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            value = _const(right)
            if value is _MISSING or not isinstance(value, (int, float)) or isinstance(value, bool):
                return None
            return ("scalar_cmp", scalar, type(op).__name__, value)
    dtype = _dtype_ref(left)
    if dtype is not None and isinstance(op, (ast.Eq, ast.NotEq)):
        value = _const(right)
        if not isinstance(value, str):
            return None
        return ("dtype_eq" if isinstance(op, ast.Eq) else "dtype_ne", dtype, value.upper())
    rank = _rank_ref(left)
    if rank is not None and isinstance(op, (ast.Eq, ast.NotEq)):
        value = _const(right)
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        return ("rank_eq" if isinstance(op, ast.Eq) else "rank_ne", rank, value)
    if isinstance(op, (ast.Is, ast.IsNot)) and _const(right) is None \
            and isinstance(left, ast.Name):
        return ("is_none" if isinstance(op, ast.Is) else "not_none", left.id)
    return None


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def eval_condition(cond: Condition, values: Dict[str, Dict[str, Any]]) -> Optional[bool]:
    """按一个槽位的计划值判定；判不了返回 None。values: {参数: {列: 值}}。"""
    kind = cond[0]
    if kind == "const":
        return bool(cond[1])
    if kind == "not":
        inner = eval_condition(cond[1], values)
        return None if inner is None else (not inner)
    if kind in ("and", "or"):
        results = [eval_condition(part, values) for part in cond[1]]
        if kind == "and":
            if any(r is False for r in results):
                return False
            return None if any(r is None for r in results) else True
        if any(r is True for r in results):
            return True
        return None if any(r is None for r in results) else False
    if kind in ("scalar_eq", "scalar_ne", "scalar_in", "scalar_cmp"):
        # 计划里没有这个参数的取值（列表、连续域标量、缺席的可选参数）→ 判不了，整条不用
        attrs = values.get(cond[1]) or {}
        actual = attrs.get("range_value")
        if "range_value" not in attrs or actual is None:
            return None
        if kind == "scalar_eq" or kind == "scalar_ne":
            same = _same_value(actual, cond[2])
            return same if kind == "scalar_eq" else (not same)
        if kind == "scalar_in":
            return any(_same_value(actual, v) for v in cond[2])
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return None
        op, bound = cond[2], cond[3]
        if op == "Lt":
            return actual < bound
        if op == "LtE":
            return actual <= bound
        if op == "Gt":
            return actual > bound
        return actual >= bound
    if kind in ("dtype_eq", "dtype_ne"):
        attrs = values.get(cond[1]) or {}
        actual = attrs.get("dtype")
        if "dtype" not in attrs or actual is None:
            return None
        same = str(actual).upper() == str(cond[2]).upper()
        return same if kind == "dtype_eq" else (not same)
    if kind in ("rank_eq", "rank_ne"):
        actual = (values.get(cond[1]) or {}).get("dimension")
        if not isinstance(actual, int):
            return None
        same = actual == cond[2]
        return same if kind == "rank_eq" else (not same)
    if kind in ("is_none", "not_none"):
        present = (values.get(cond[1]) or {}).get("is_present", True) is not False
        return (not present) if kind == "is_none" else present
    return None


# ---------------------------------------------------------------------------
# 事实（受控列的允许集）
# ---------------------------------------------------------------------------
def _fact_of(node, source: str = "") -> Optional[Fact]:
    """比较式 → 事实。认不出来返回 None。"""
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        return None
    op = node.ops[0]
    left, right = node.left, node.comparators[0]

    scalar = _scalar_ref(left)
    if scalar is not None:
        if isinstance(op, ast.Eq):
            value = _const(right)
            if value is not _MISSING:
                return ("pin_scalar", scalar, (value,))
            other = _scalar_ref(right)
            if other is not None and other != scalar:
                return ("scalar_rel", scalar, other)
            return None
        if isinstance(op, ast.In) and isinstance(right, (ast.List, ast.Tuple, ast.Set)):
            values = [_const(e) for e in right.elts]
            if any(v is _MISSING for v in values):
                return None
            return ("pin_scalar", scalar, tuple(values))
        if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.NotEq)):
            value = _const(right)
            if value is _MISSING or not isinstance(value, (int, float)) or isinstance(value, bool):
                return None
            return ("scalar_filter", scalar, type(op).__name__, value)
    # `P.range_value % k == 0`
    if isinstance(op, ast.Eq) and isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod):
        name = _scalar_ref(left.left)
        k = _const(left.right)
        if name is not None and isinstance(k, int) and not isinstance(k, bool) and k > 0 \
                and _const(right) == 0:
            return ("scalar_filter", name, "Mod", k)

    dtype = _dtype_ref(left)
    if dtype is not None and isinstance(op, ast.Eq):
        value = _const(right)
        if isinstance(value, str):
            return ("pin_dtype", dtype, (value.upper(),))

    rank = _rank_ref(left)
    if rank is not None and isinstance(op, ast.Eq):
        value = _const(right)
        if isinstance(value, int) and not isinstance(value, bool):
            return ("pin_rank", rank, (value,))
        rel = _rank_plus_const(right)
        if rel is not None and rel[0] != rank:
            return ("rank_rel", rank, rel[0], (rel[1],))
        other = _rank_ref(right)
        if other is not None and other != rank:
            return ("rank_rel", rank, other, (0,))
        return None
    if (isinstance(op, ast.Eq) and isinstance(left, ast.Subscript)
            and isinstance(left.value, ast.Attribute) and left.value.attr == "shape"
            and isinstance(left.value.value, ast.Name)):
        values = [_const(e) for e in left.slice.elts] if isinstance(left.slice, ast.List) else None
        if values and all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return ("pin_rank", left.value.value.id, (len(values),))
    if isinstance(op, ast.Eq):
        a = _shape_slice_ref(left, source)
        b = _shape_slice_ref(right, source)
        if a is not None and b is not None and a[0] != b[0]:
            # A.shape[:-p] == B.shape[:-q] → len(A) - p == len(B) - q
            return ("rank_rel", a[0], b[0], (b[1] - a[1],))
    return None


def _and(conds: Sequence[Condition]) -> Condition:
    items = tuple(c for c in conds if c is not None)
    if not items:
        return ("const", True)
    if len(items) == 1:
        return items[0]
    return ("and", items)


def _divisor_fact(node) -> Optional[Fact]:
    """`A.range_value == 0 or B.range_value % A.range_value == 0` → ("scalar_divides", A, B)。"""
    if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)
            and len(node.values) == 2):
        return None
    zero_param = None
    mod = None
    for value in node.values:
        if not (isinstance(value, ast.Compare) and len(value.ops) == 1
                and isinstance(value.ops[0], ast.Eq)):
            return None
        left, right = value.left, value.comparators[0]
        constant = _const(right)
        if constant is _MISSING or isinstance(constant, bool) or constant != 0:
            return None
        name = _scalar_ref(left)
        if name is not None:
            zero_param = name
            continue
        if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod):
            multiple = _scalar_ref(left.left)
            divisor = _scalar_ref(left.right)
            if multiple is None or divisor is None:
                return None
            mod = (divisor, multiple)
            continue
        return None
    if zero_param is None or mod is None or mod[0] != zero_param:
        return None
    return ("scalar_divides", mod[0], mod[1])


def _none_or_fact(node) -> Optional[Fact]:
    """`X is None or X.range_value in [..]` / `X is None or X.range_value == v`
    → ("pin_scalar_or_none", X, 值元组)：X 只能是 None 或这几个值。"""
    if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)
            and len(node.values) == 2):
        return None
    none_param = None
    scalar_param = None
    values = None
    for value in node.values:
        if not (isinstance(value, ast.Compare) and len(value.ops) == 1):
            return None
        op, left, right = value.ops[0], value.left, value.comparators[0]
        if isinstance(op, ast.Is) and _const(right) is None and isinstance(left, ast.Name):
            none_param = left.id
            continue
        name = _scalar_ref(left)
        if name is None:
            return None
        if isinstance(op, ast.Eq):
            const = _const(right)
            if const is _MISSING:
                return None
            scalar_param, values = name, (const,)
            continue
        if isinstance(op, ast.In) and isinstance(right, (ast.List, ast.Tuple, ast.Set)):
            consts = [_const(e) for e in right.elts]
            if any(c is _MISSING for c in consts):
                return None
            scalar_param, values = name, tuple(consts)
            continue
        return None
    if none_param is None or scalar_param is None or values is None or none_param != scalar_param:
        return None
    return ("pin_scalar_or_none", scalar_param, values)


def extract(exprs: Sequence[str]) -> Tuple[List[Fact], List[Tuple[Condition, Fact]]]:
    """返回 (无条件事实, [(条件, 事实)])。"""
    facts: List[Fact] = []
    implications: List[Tuple[Condition, Fact]] = []

    def emit(fact: Optional[Fact], conds: List[Condition]) -> None:
        if fact is None:
            return
        if conds:
            implications.append((_and(conds), fact))
        else:
            facts.append(fact)

    def walk(node, conds: List[Condition], source: str) -> None:
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            for value in node.values:
                walk(value, conds, source)
            return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            divisor = _divisor_fact(node)
            if divisor is not None:
                emit(divisor, conds)
                return
            none_or = _none_or_fact(node)
            if none_or is not None:
                emit(none_or, conds)
                return
            # not(C1) or not(C2) or Q  →  (C1 and C2) ⇒ Q；其它形态的 or 不强制
            fact_node = None
            neg_conds: List[Condition] = []
            ok = True
            for value in node.values:
                if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not):
                    inner = _condition_of(value.operand)
                    if inner is None:
                        ok = False
                        break
                    neg_conds.append(inner)
                elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
                        and value.func.id == "not" and len(value.args) == 1:
                    inner = _condition_of(value.args[0])
                    if inner is None:
                        ok = False
                        break
                    neg_conds.append(inner)
                elif fact_node is None:
                    fact_node = value
                else:
                    ok = False
                    break
            if not ok or fact_node is None or not neg_conds:
                return
            fact = _fact_of(fact_node, source)
            if fact is None:
                return
            # ¬C1 ∨ ¬C2 ∨ Q  ≡  (C1 ∧ C2) ⇒ Q
            implications.append((_and(neg_conds), fact))
            return
        if isinstance(node, ast.IfExp):
            test_fact = _fact_of(node.test, source)
            cond = _condition_of(node.test)
            if test_fact is not None and test_fact[0] == "rank_rel" and cond is None:
                # 条件本身就是维度关系（如 len(scale.shape) == len(x.shape) - 1）：
                # 两个分支各给一种关系，取并集
                offsets = set(test_fact[3])
                for branch in (node.body, node.orelse):
                    for sub in _conjuncts(branch):
                        sub_fact = _fact_of(sub, source)
                        if sub_fact is not None and sub_fact[0] == "rank_rel" \
                                and sub_fact[1] == test_fact[1] and sub_fact[2] == test_fact[2]:
                            offsets.update(sub_fact[3])
                facts.append(("rank_rel", test_fact[1], test_fact[2], tuple(sorted(offsets))))
                return
            if cond is None:
                return
            walk(node.body, conds + [cond], source)
            walk(node.orelse, conds + [("not", cond)], source)
            return
        if isinstance(node, ast.Compare):
            emit(_fact_of(node, source), conds)
            return
        if isinstance(node, (ast.Call, ast.UnaryOp)):
            return

    for expr in exprs:
        if not isinstance(expr, str) or not expr.strip():
            continue
        try:
            tree = ast.parse(expr, mode="eval")
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            continue
        walk(tree.body, [], expr)
    return facts, implications



def _conjuncts(node) -> List[Any]:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        out = []
        for value in node.values:
            out.extend(_conjuncts(value))
        return out
    return [node]


def scalar_filter_ok(fact: Fact, value: Any) -> bool:
    """无条件标量范围事实（如 `% 32 == 0`、`!= 0`、`<= 1024`）对某个取值是否成立。"""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return True
    op, bound = fact[2], fact[3]
    if op == "Mod":
        return value % bound == 0
    if op == "Lt":
        return value < bound
    if op == "LtE":
        return value <= bound
    if op == "Gt":
        return value > bound
    if op == "GtE":
        return value >= bound
    if op == "NotEq":
        return not _same_value(value, bound)
    return True


def allowed_sets(n: int, slot_values: Sequence[Dict[str, Dict[str, Any]]],
                 facts: Sequence[Fact],
                 implications: Sequence[Tuple[Condition, Fact]],
                 dtype_norm) -> Dict[Tuple[str, str], Dict[int, Set[Any]]]:
    """按槽位算受控列的允许集：{(参数, 列): {槽位: 允许值集合}}。

    slot_values[slot] 是该槽位的计划值 {参数: {列: 值}}；dtype_norm 把 dtype 写法归一
    （计划里是 FLOAT32，约束里可能写 FLOAT）。
    """
    allowed: Dict[Tuple[str, str], Dict[int, Set[Any]]] = {}
    range_universe: Dict[str, Set[Any]] = {}
    for values in slot_values:
        for param, attrs in values.items():
            if "range_value" in attrs:
                range_universe.setdefault(param, set()).add(attrs["range_value"])

    def restrict(slot: int, param: str, column: str, values: Set[Any]) -> None:
        bucket = allowed.setdefault((param, column), {})
        if slot in bucket:
            bucket[slot] &= values
        else:
            bucket[slot] = set(values)

    def apply(slot: int, fact: Fact) -> None:
        kind = fact[0]
        if kind == "pin_scalar":
            restrict(slot, fact[1], "range_value", set(fact[2]))
        elif kind == "pin_scalar_or_none":
            restrict(slot, fact[1], "range_value", set(fact[2]) | {None})
        elif kind == "scalar_rel":
            other = (slot_values[slot].get(fact[2]) or {}).get("range_value")
            if other is not None:
                restrict(slot, fact[1], "range_value", {other})
        elif kind == "scalar_divides":
            # A == 0 or B % A == 0：A 只能取 0 或 B 的约数
            multiple = (slot_values[slot].get(fact[2]) or {}).get("range_value")
            if isinstance(multiple, (int, float)) and not isinstance(multiple, bool):
                options = {v for v in range_universe.get(fact[1], set())
                           if isinstance(v, int) and not isinstance(v, bool)
                           and (v == 0 or multiple % v == 0)}
                if options:
                    restrict(slot, fact[1], "range_value", options)
        elif kind == "pin_dtype":
            restrict(slot, fact[1], "dtype", {dtype_norm(v) for v in fact[2]})
        elif kind == "pin_rank":
            restrict(slot, fact[1], "dimension", set(fact[2]))
        elif kind == "rank_rel":
            owner = (slot_values[slot].get(fact[2]) or {}).get("dimension")
            if isinstance(owner, int):
                restrict(slot, fact[1], "dimension", {owner + off for off in fact[3]})

    for slot in range(n):
        for fact in facts:
            if fact[0] == "scalar_filter":
                continue
            apply(slot, fact)
        for cond, fact in implications:
            if eval_condition(cond, slot_values[slot]) is True:
                apply(slot, fact)
    return allowed

# ---- 配额计划 ----
# 会互相绑定的四列；range_value / is_present 不参与
_COUPLED_ATTRS = ("dtype", "format", "dimension", "length")
# 解析不了表达式时的兜底正则。尾部加边界：`x.dimension == y.dimension + 1` 不是等式
_COUPLING_RE = re.compile(
    r"\b(\w+)\.(dtype|format|dimension|length)\s*==\s*(\w+)\.(dtype|format|dimension|length)\b"
    r"(?!\s*[-+*/%])")
_SHAPE_EQ_RE = re.compile(r"\b(\w+)\.shape\s*==\s*(\w+)\.shape\b(?!\s*[-+*/%])")


@dataclass
class SubjectTarget:
    rule_id: str
    subject: str
    values: Dict[Any, int] = field(default_factory=dict)
    bands: Dict[Any, Tuple[int, int]] = field(default_factory=dict)
    q: Dict[Any, float] = field(default_factory=dict)
    status: str = "planned"
    reason: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "subject": self.subject,
            "targets": {str(k): int(v) for k, v in self.values.items()},
            "bands": {str(k): [int(v[0]), int(v[1])] for k, v in self.bands.items()},
            "q": {str(k): round(float(v), 4) for k, v in self.q.items()},
            "status": self.status,
            "reason": self.reason,
            "extra": _jsonable(self.extra),
        }


class SlotPlan:
    def __init__(
        self,
        spec,
        effective_rule,
        model: Dict[str, Any],
        subjects: Optional[SubjectIndex] = None,
        n: int = 1,
        seed: int = 42,
        axis_constraints: Optional[Dict[str, Any]] = None,
        feasible: Optional[Dict[Tuple[str, str], set]] = None,
    ):
        self.spec = spec
        self.rule = effective_rule
        self.model = model or {}
        self.n = max(0, int(n))
        self.seed = int(seed)
        self.axis_constraints: Dict[str, Any] = axis_constraints or {}
        self.feasible: Dict[Tuple[str, str], set] = feasible or {}
        self.rng = random.Random(derive_seed(self.seed, "slot_plan"))
        self.subjects = subjects or build_subject_index(effective_rule, self.model)
        # 派生认定：主判据是"是不是输出张量"；
        # 求解器的结构化识别只作补充，有明确方向时才用
        self.output_params = output_tensor_names(self.subjects.params.values())
        self.solver_derived_params = detect_derived_params(effective_rule)
        self.derived_params = set(self.output_params) | set(self.solver_derived_params)
        self._decl_order = {name: idx for idx, name in enumerate(self.subjects.params.keys())}
        # 等式关系三类：无条件等式（成组）、条件等式（带方向）、偏移等式（带方向）
        self._eq_edges, self._cond_edges, self._offset_edges = self._scan_relations(self.model)
        self.coupling: Dict[str, Dict[str, frozenset]] = self._compute_coupling(self._eq_edges)
        # (参数, 列) -> (主参数, 偏移, 是否条件等式)；不在这里的自己排配额
        self.follows: Dict[Tuple[str, str], Tuple[str, int, bool]] = self._compute_follows()

        # slot -> {param: {attr: value}}
        self.assignments: List[Dict[str, Dict[str, Any]]] = [dict() for _ in range(self.n)]
        # slot -> {"distribution": bucket, "float_params": [...], ...}
        self.intents: List[Dict[str, Any]] = [dict() for _ in range(self.n)]
        # rule_id -> {subject: SubjectTarget}
        self.targets: Dict[str, Dict[str, SubjectTarget]] = {}
        self.unreachable: List[Dict[str, Any]] = []
        self.notes: List[Dict[str, Any]] = []
        # 行登记：postcheck 的锚定/意图记录用 case→slot 映射
        self._case_row: Dict[int, int] = {}
        # slot -> 该行承担的规则 id（用例级索引 atk_coverage_case_rules.json 用）
        self.slot_rules: List[set] = [set() for _ in range(self.n)]
        self.used_shapes: Dict[str, set] = {}
        # 可选输入参数 -> 出现的槽位（规则 9 先排；其它配额只在这些槽位上排）
        self._present_slots: Dict[str, List[int]] = {}

        self._build()

    # ------------------------------------------------------------------
    # 等式关系识别
    # ------------------------------------------------------------------
    @staticmethod
    def _names(node) -> frozenset:
        return frozenset(n.id for n in ast.walk(node) if isinstance(n, ast.Name))

    @staticmethod
    def _param_of_attr(node):
        """`x.attr` → (x, attr)；`x.shape` → (x, 'dimension')；`len(x.shape)` → (x, 'dimension')；`len(x)` → (x, 'length')。"""
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            attr = "dimension" if node.attr == "shape" else node.attr
            return node.value.id, attr
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "len" and len(node.args) == 1 and not node.keywords):
            inner = node.args[0]
            if (isinstance(inner, ast.Attribute) and isinstance(inner.value, ast.Name)
                    and inner.attr == "shape"):
                return inner.value.id, "dimension"
            if isinstance(inner, ast.Name):
                return inner.id, "length"
        return None

    @staticmethod
    def _const_int(node):
        if (isinstance(node, ast.Constant) and isinstance(node.value, int)
                and not isinstance(node.value, bool)):
            return int(node.value)
        if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub))
                and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int)
                and not isinstance(node.operand.value, bool)):
            value = int(node.operand.value)
            return -value if isinstance(node.op, ast.USub) else value
        return None

    @classmethod
    def _scan_relations(cls, model):
        """把模型约束里的等式分成三类：无条件等式、条件等式（带方向）、偏移等式（带方向）。"""
        eq_edges: List[Tuple[str, str, str]] = []
        cond_edges: List[Tuple[str, str, str]] = []
        offset_edges: List[Tuple[str, str, str, int]] = []
        for expr in (model or {}).get("constraints") or []:
            if not isinstance(expr, str) or "==" not in expr:
                continue
            try:
                tree = ast.parse(expr, mode="eval")
            except SyntaxError:
                for match in _COUPLING_RE.finditer(expr):
                    param_a, attr_a, param_b, attr_b = match.groups()
                    if attr_a == attr_b:
                        eq_edges.append((param_a, param_b, attr_a))
                for match in _SHAPE_EQ_RE.finditer(expr):
                    eq_edges.append((match.group(1), match.group(2), "dimension"))
                continue
            cls._walk_relations(tree.body, frozenset(), eq_edges, cond_edges, offset_edges)
        return eq_edges, cond_edges, offset_edges

    @classmethod
    def _walk_relations(cls, node, cond_params, eq_edges, cond_edges, offset_edges):
        if isinstance(node, ast.IfExp):
            cond = cond_params | cls._names(node.test)
            cls._walk_relations(node.test, cond_params, eq_edges, cond_edges, offset_edges)
            cls._walk_relations(node.body, cond, eq_edges, cond_edges, offset_edges)
            cls._walk_relations(node.orelse, cond, eq_edges, cond_edges, offset_edges)
            return
        if (isinstance(node, ast.Compare) and len(node.ops) == 1
                and isinstance(node.ops[0], ast.Eq)):
            cls._compare_relation(node.left, node.comparators[0], cond_params,
                                  eq_edges, cond_edges, offset_edges)
        for child in ast.iter_child_nodes(node):
            cls._walk_relations(child, cond_params, eq_edges, cond_edges, offset_edges)

    @classmethod
    def _compare_relation(cls, left, right, cond_params, eq_edges, cond_edges, offset_edges):
        l = cls._param_of_attr(left)
        r = cls._param_of_attr(right)
        if l and r:
            if l[1] != r[1] or l[1] not in _COUPLED_ATTRS or l[0] == r[0]:
                return
            param_a, attr = l
            param_b = r[0]
            if cond_params and (param_a in cond_params) != (param_b in cond_params):
                # 条件等式：条件里出现的参数是主，被约束的是从
                driver, follower = (param_a, param_b) if param_a in cond_params else (param_b, param_a)
                cond_edges.append((driver, follower, attr))
            else:
                eq_edges.append((param_a, param_b, attr))
            return
        # 偏移等式：x.dimension == y.dimension + k / y.dimension - k / k + y.dimension
        if (not l or l[1] != "dimension" or not isinstance(right, ast.BinOp)
                or not isinstance(right.op, (ast.Add, ast.Sub))):
            return
        base = cls._param_of_attr(right.left)
        k = cls._const_int(right.right)
        if base is None or base[1] != "dimension" or k is None:
            base = cls._param_of_attr(right.right)
            k = cls._const_int(right.left)
            if (base is None or base[1] != "dimension" or k is None
                    or not isinstance(right.op, ast.Add)):
                return
        if base[0] == l[0]:
            return
        offset_edges.append((l[0], base[0], "dimension",
                             k if isinstance(right.op, ast.Add) else -k))

    def _compute_coupling(self, eq_edges) -> Dict[str, Dict[str, frozenset]]:
        """无条件等式 `X.attr == Y.attr` 的等价组（dtype/format/dimension/length）。"""
        parent: Dict[Any, Any] = {}

        def find(node):
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for param_a, param_b, attr in eq_edges:
            if param_a == param_b:
                continue
            if self.subjects.by_name(param_a) is None or self.subjects.by_name(param_b) is None:
                continue
            union((param_a, attr), (param_b, attr))

        groups: Dict[Any, set] = {}
        for node in list(parent):
            groups.setdefault(find(node), set()).add(node)
        coupling: Dict[str, Dict[str, frozenset]] = {}
        for members in groups.values():
            if len(members) < 2:
                continue
            by_attr: Dict[str, set] = {}
            for param, attr in members:
                by_attr.setdefault(attr, set()).add(param)
            for attr, params in by_attr.items():
                frozen = frozenset(params)
                for param in params:
                    coupling.setdefault(attr, {})[param] = frozen
        return coupling

    def _compute_follows(self) -> Dict[Tuple[str, str], Tuple[str, int, bool]]:
        """每个（参数, 列）跟谁走：(主参数, 偏移, 是否条件等式)。不在这里的自己排配额。

        方向分层：派生跟非派生；条件等式看条件里的参数；纯对称等式按约束文件 inputs 的声明顺序。
        """
        follows: Dict[Tuple[str, str], Tuple[str, int, bool]] = {}
        derived = set(self.output_params) | set(self.solver_derived_params)
        for follower, driver, attr, offset in self._offset_edges:
            if self.subjects.by_name(follower) is None or self.subjects.by_name(driver) is None:
                continue
            if follower not in derived and driver in derived:
                continue  # 非派生不跟派生走
            if (follower, attr) not in follows:
                follows[(follower, attr)] = (driver, offset, False)
        for driver, follower, attr in self._cond_edges:
            if self.subjects.by_name(follower) is None or self.subjects.by_name(driver) is None:
                continue
            if (follower, attr) not in follows:
                follows[(follower, attr)] = (driver, 0, True)
        seen = set()
        for attr, mapping in self.coupling.items():
            for group in mapping.values():
                if (attr, group) in seen:
                    continue
                seen.add((attr, group))
                members = [m for m in group if self.subjects.by_name(m) is not None]
                if len(members) < 2:
                    continue
                primary = self._choose_primary(attr, members, derived, follows)
                for member in members:
                    if member != primary and (member, attr) not in follows:
                        follows[(member, attr)] = (primary, 0, False)
        return follows

    def _choose_primary(self, attr: str, members: List[str], derived: set, follows) -> str:
        candidates = [m for m in members if m not in derived] or list(members)
        changed = True
        while changed and len(candidates) > 1:
            changed = False
            for member in list(candidates):
                rel = follows.get((member, attr))
                if rel and rel[2] and rel[0] in candidates:
                    candidates.remove(member)
                    changed = True
        return min(candidates, key=lambda name: self._decl_order.get(name, 10 ** 9))

    @staticmethod
    def _rule_for(info, attr: str) -> Optional[str]:
        """某参数的某列归哪条配额规则管。"""
        if info is None:
            return None
        if attr == "length":
            return "tensorlist_length.v1" if info.is_list_tensor else None
        if info.is_tensor:
            return {"dtype": "tensor_dtype.v1", "dimension": "tensor_ndim.v1",
                    "format": "tensor_format.v1"}.get(attr)
        if info.is_list_tensor:
            return {"dtype": "tensorlist_dtype.v1", "dimension": "tensorlist_ndim.v1"}.get(attr)
        return None

    def _in_model_domain(self, name: str, attr: str, value) -> bool:
        domain = ((self.model.get("parameters") or {}).get(name) or {}).get(attr)
        if isinstance(domain, list) and domain:
            return value in domain
        return True

    def group_for(self, attr: str, param_name: str) -> frozenset:
        return self.coupling.get(attr, {}).get(param_name, frozenset({param_name}))

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def _add_target(self, target: SubjectTarget) -> None:
        self.targets.setdefault(target.rule_id, {})[target.subject] = target

    def _mark_unreachable(self, rule_id: str, subject: str, reason: str, extra: Optional[Dict[str, Any]] = None) -> None:
        self.unreachable.append({
            "rule_id": rule_id, "subject": subject, "reason": reason, **(extra or {}),
        })
        self._add_target(SubjectTarget(rule_id, subject, status="unreachable", reason=reason,
                                       extra=dict(extra or {})))

    def _targets_and_bands(self, rule, values: Sequence[Any], n: Optional[int] = None):
        values = [v for v in values]
        total = self.n if n is None else int(n)
        weights = {v: weight_for(rule.weights, v) for v in values}
        q, bands = quota_targets(total, weights, self.spec.tolerance)
        targets = apportion_largest_remainder(total, weights)
        return targets, bands, q

    def _active_slots(self, param) -> Optional[List[int]]:
        """可选输入参数只在“出现”的槽位上排配额；其它参数返回 None（全部槽位）。"""
        if not getattr(param, "is_optional", False) or getattr(param, "origin", "") != "input":
            return None
        return list(self._present_slots.get(param.name, range(self.n)))

    def _plan_share_for_param(self, rule, param, column: str, values: Sequence[Any],
                              group: Optional[Iterable[str]] = None,
                              slot_allowed: Optional[Dict[int, set]] = None,
                              slots: Optional[Sequence[int]] = None) -> None:
        if not values:
            self._mark_unreachable(rule.id, param.name, "no reachable value")
            return
        active = list(range(self.n)) if slots is None else [int(s) for s in slots]
        n_active = len(active)
        if n_active <= 0:
            self._mark_unreachable(rule.id, param.name, "no present slots")
            return
        targets, bands, q = self._targets_and_bands(rule, values, n_active)
        lower_sum = sum(low for low, _ in bands.values())
        if lower_sum > n_active:
            self._mark_unreachable(
                rule.id, param.name,
                f"lower bounds sum {lower_sum} > N={n_active}",
                {"bands": {str(k): list(v) for k, v in bands.items()}},
            )
            return
        require_all = rule.metric == "share" and rule.id == "enum_value_share.v1"
        if require_all and any(int(targets.get(v, 0)) < 1 for v in values):
            if n_active < len(values):
                self._mark_unreachable(
                    rule.id, param.name,
                    f"enum values {len(values)} > N={n_active} (every value must appear)",
                )
                return
            # 把 0 的调到 1（从最大的目标里借），尽量保持在带内
            for v in values:
                if int(targets.get(v, 0)) < 1:
                    donor = max(targets, key=lambda k: targets[k])
                    if targets[donor] > 1:
                        targets[donor] -= 1
                        targets[v] = 1
        # 目标出带检查（理论上最大余数法不会偏离太多）
        for v in values:
            low, high = bands[v]
            if not (low <= targets.get(v, 0) <= high):
                targets[v] = min(max(int(targets.get(v, 0)), low), high)
        sequence = fair_sequence(n_active, targets, self.rng)
        if slot_allowed is not None:
            slot_allowed = {pos: slot_allowed[slot] for pos, slot in enumerate(active)
                            if slot in slot_allowed}
            sequence = self._reorder_sequence_for_slots(sequence, slot_allowed, values)
            sequence = self._repair_sequence_for_slots(sequence, slot_allowed, values, bands)
        attr = column
        # 一列只由一条规则写：这里只写直接 Tensor；组里的列表张量由 _apply_ties 抄
        group_names = sorted(
            name for name in (set(group or []) | {param.name})
            if name == param.name or (self.subjects.by_name(name) is not None
                                      and self.subjects.by_name(name).is_tensor)
        )
        for pos, value in enumerate(sequence):
            slot = active[pos]
            for name in group_names:
                self.assignments[slot].setdefault(name, {})[attr] = value
        # 直接分配值的槽位归到这条配额规则下（跟随者另有 follows 标记）
        self.note_slot_rule(rule.id, active)
        target = SubjectTarget(
            rule.id, param.name,
            values={v: int(targets.get(v, 0)) for v in values},
            bands=bands, q=q, status="planned",
            extra={"column": column},
        )
        self._add_target(target)
        # 相等耦合组的其它成员共用同一目标（度量按参数名查目标时需要）
        for name in group_names:
            if name == param.name:
                continue
            self._add_target(SubjectTarget(
                rule.id, name, values=dict(target.values), bands=dict(target.bands),
                q=dict(target.q), status=target.status,
                extra=dict(target.extra, group_representative=param.name),
            ))

    def _reorder_sequence_for_slots(self, sequence: Sequence[Any],
                                    slot_allowed: Dict[int, set],
                                    values: Sequence[Any]) -> List[Any]:
        """把配额序列按“槽位允许值”重排（保持每个取值的目标数不变）。

        用于 ``-len(X.shape) <= dim.range_value <= len(X.shape)-1`` 这类逐槽位区间依赖：
        例如 Cat 的 dim 必须在 [-D, D-1] 内，收紧的槽位先拿合法值。某个槽位没有允许值
        （计划本身与区间约束冲突）或配额已用完时不让它卡住其它槽位，按剩余配额给。
        """
        if not sequence:
            return list(sequence)
        remaining = {}
        for value in sequence:
            remaining[value] = remaining.get(value, 0) + 1
        value_rank = {value: index for index, value in enumerate(values)}
        all_values = set(values)
        out: List[Any] = [None] * len(sequence)
        # 有允许集的槽位先排（允许值越少越先），没有允许集的槽位最后按剩余配额补齐
        order = sorted(range(len(sequence)),
                       key=lambda slot: (0, len(slot_allowed[slot]), slot)
                       if slot_allowed.get(slot) else (1, 0, slot))
        for slot in order:
            allowed = slot_allowed.get(slot) or all_values
            choices = [v for v in allowed if remaining.get(v, 0) > 0] or list(allowed)
            value = max(choices, key=lambda v: (remaining.get(v, 0), -value_rank.get(v, 0)))
            out[slot] = value
            remaining[value] = remaining.get(value, 0) - 1
        return out

    def _repair_sequence_for_slots(self, sequence: Sequence[Any], slot_allowed: Dict[int, set],
                                   values: Sequence[Any], bands: Dict[Any, tuple],
                                   sizes: Optional[Sequence[int]] = None) -> List[Any]:
        """重排后回查判定带：只在允许集内挪，不把别的取值挪出带。

        先补低于下限的取值（从超上限或富余的槽位挪），再削超上限的取值（挪给还没到上限的取值）。
        sizes 给各槽位占的单位数（list(Tensor) 的元素槽位数），缺省每个槽位算 1；单位大的槽位
        后挪，最不容易把接收方顶出上限。
        """
        from collections import Counter

        out = list(sequence)
        weight = [int(v) for v in sizes] if sizes is not None else [1] * len(out)

        def _allowed(index):
            return slot_allowed.get(index) or set(values)

        def _counts():
            counts = Counter()
            for index, value in enumerate(out):
                counts[value] += weight[index]
            return counts

        for _ in range(len(out) * 2):
            counts = _counts()
            under = sorted((v for v in values if v in bands and counts.get(v, 0) < bands[v][0]),
                           key=lambda v: counts.get(v, 0) - bands[v][0])
            over = sorted((v for v in values if v in bands and counts.get(v, 0) > bands[v][1]),
                          key=lambda v: -(counts.get(v, 0) - bands[v][1]))
            moved = False
            for target_value in under:
                for index in sorted(range(len(out)), key=lambda i: (weight[i], i)):
                    current = out[index]
                    size = weight[index]
                    if current == target_value or target_value not in _allowed(index):
                        continue
                    if counts.get(target_value, 0) + size > bands[target_value][1]:
                        continue
                    if current in bands and counts.get(current, 0) - size < bands[current][0]:
                        continue
                    out[index] = target_value
                    counts[current] -= size
                    counts[target_value] = counts.get(target_value, 0) + size
                    moved = True
                    break
                if moved:
                    break
            if not moved:
                for source in over:
                    for index in sorted(range(len(out)), key=lambda i: (weight[i], i)):
                        if out[index] != source:
                            continue
                        size = weight[index]
                        if counts.get(source, 0) - size < bands[source][0]:
                            continue
                        options = sorted((v for v in _allowed(index)
                                          if v != source and v in bands),
                                         key=lambda v: counts.get(v, 0))
                        for target_value in options:
                            if counts.get(target_value, 0) + size > bands[target_value][1]:
                                continue
                            out[index] = target_value
                            counts[source] -= size
                            counts[target_value] = counts.get(target_value, 0) + size
                            moved = True
                            break
                        if moved:
                            break
                    if moved:
                        break
            if not moved:
                break
        return out

    def _repair_slot_share(self, param, column: str, values: Sequence[Any],
                           lengths: Sequence[int], bands: Dict[Any, tuple],
                           slots: Sequence[int]) -> int:
        """贪心分配后回查判定带：把超出上限的取值挪给低于下限的取值。

        只在现有槽位之间调换（各取值的目标不变）；挑长度最小的槽位挪，最不容易把
        接收方顶出上限。调不动就如实留着，由校验器记 GAP。返回调整的槽位数。
        """
        attr = column
        counts = {v: 0 for v in values}
        slot_value: Dict[int, Any] = {}
        for slot in slots:
            value = (self.assignments[slot].get(param.name) or {}).get(attr)
            if value in counts:
                counts[value] += int(lengths[slot])
                slot_value[slot] = value
        moved = 0
        for _ in range(max(1, len(slots) * 2)):
            over = sorted((v for v in values if counts[v] > bands[v][1]),
                          key=lambda v: -(counts[v] - bands[v][1]))
            under = sorted((v for v in values if counts[v] < bands[v][0]),
                           key=lambda v: counts[v] - bands[v][0])
            if not over or not under:
                break
            done = False
            for src in over:
                candidates = sorted((s for s, v in slot_value.items() if v == src),
                                    key=lambda s: (int(lengths[s]), s))
                for dst in under:
                    for slot in candidates:
                        size = int(lengths[slot])
                        if counts[dst] + size > bands[dst][1]:
                            continue
                        counts[src] -= size
                        counts[dst] += size
                        slot_value[slot] = dst
                        self.assignments[slot].setdefault(param.name, {})[attr] = dst
                        moved += 1
                        done = True
                        break
                    if done:
                        break
                if done:
                    break
            if not done:
                break
        return moved

    def _slot_allowed_by_shape_interval(self, param, values: Sequence[Any]):
        """识别 ``-len(X.shape) <= Y.range_value <= len(X.shape)-1`` 的逐槽位允许值。

        仅当约束原文确实是该形状区间（同一个 X）时生效；其它依赖关系不猜。
        """
        others = self._interval_dependents(param)
        if not others or not values:
            return None
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return None
        allowed: Dict[int, set] = {}
        for slot in range(self.n):
            dims = [(self.assignments[slot].get(other) or {}).get("dimension")
                    for other in others]
            dims = [dim for dim in dims if isinstance(dim, int) and not isinstance(dim, bool)]
            if not dims:
                return None
            allowed[slot] = {v for v in values if all(-dim <= v <= dim - 1 for dim in dims)}
        return allowed

    def _interval_dependents(self, param) -> List[str]:
        """约束 `-len(X.shape) <= param.range_value <= len(X.shape) - 1` 里的 X。"""
        import re

        exprs = constraint_exprs(self.rule)
        pattern = re.compile(
            r"-\s*len\(\s*(\w+)\.shape\s*\)\s*<=\s*"
            + re.escape(param.name)
            + r"\.range_value\s*<=\s*len\(\s*\1\.shape\s*\)\s*-\s*1")
        return sorted({match.group(1) for expr in exprs for match in pattern.finditer(expr)})

    def _prune_ranks_by_scalar_intervals(self) -> None:
        """标量取值域在某些维度数下为空时，这些维度数对 X 不可行，提前从 X 的维度域去掉。

        例：DynamicMxQuant 的 axis 域是 {1,2,4,8,32,128,1024}，x 只有 1 维时
        [-D, D-1] = [-1, 0] 里没有任何可取值 → x 不该排 1 维（排了 Z3 也必然改写）。
        """
        params = self.model.get("parameters") or {}
        for param in self.subjects.params.values():
            if param.atk_type not in ("scalar", "attr"):
                continue
            values = [v for v in ((params.get(param.name) or {}).get("range_value") or [])
                      if isinstance(v, int) and not isinstance(v, bool)]
            if not values:
                continue
            for other in self._interval_dependents(param):
                container = params.get(other)
                if not isinstance(container, dict) \
                        or not isinstance(container.get("dimension"), list):
                    continue
                domain = list(container["dimension"])
                kept = [d for d in domain
                        if isinstance(d, int) and not isinstance(d, bool)
                        and any(-d <= v <= d - 1 for v in values)]
                if kept and len(kept) < len(domain):
                    container["dimension"] = kept
                    self.notes.append({
                        "kind": "rank_pruned_by_scalar_interval", "param": other,
                        "by": param.name, "domain": kept,
                        "removed": [d for d in domain if d not in kept],
                    })

    def _ensure_values_in_domain(self, param, column: str, values: Sequence[Any]) -> List[Any]:
        mparams = self.model.get("parameters") or {}
        domain = (mparams.get(param.name) or {}).get(column)
        if isinstance(domain, list) and domain:
            values = [v for v in values if v in domain]
        else:
            values = list(values)
        allowed = self.feasible.get((param.name, column))
        if allowed is not None:
            values = [v for v in values if v in allowed]
        return values

    # ------------------------------------------------------------------
    # 跨列联合规划
    # ------------------------------------------------------------------
    def _column_rule(self, info, column: str) -> Optional[str]:
        if info is None:
            return None
        if column in ("dtype", "dimension", "format"):
            return self._rule_for(info, column)
        if column == "range_value":
            if any(p.name == info.name for p in self.subjects.enum_params):
                return "enum_value_share.v1"
            if any(p.name == info.name for p in self.subjects.scalar_params):
                return "non_enum_scalar_uniqueness.v2"
        return None

    def _joint_replan(self) -> None:
        """跨列联合规划：按约束里的简单蕴含关系，把受控列改成与驱动列相容。

        - 驱动列（条件里的参数）保持原配额；受控列在允许集内按目标重新分配（可行取值集合变了
          就按剩下的取值重算目标）。
        - 无条件等式、同值且同组的跟随者没有自己的配额：按主参数的目标和单位评；条件等式和
          带偏移的跟随者按自己的 follows 目标评，标记也留在自己的目标上。
        - 驱动列配额固定时排不进判定带的受控列不标不可达：在配额所属参数的目标上留
          ``joint_locked`` 标记和明细，校验器照常按实际值判 GAP。
        - 只处理能按计划值明确判定的关系；判不了的不动，交给 Z3。
        """
        from collections import Counter

        exprs = constraint_exprs(self.rule)
        facts, implications = extract(exprs)
        if not facts and not implications:
            return
        params = self.model.get("parameters") or {}
        rules = {rule.id: rule for rule in self.spec.rules}
        filters = [f for f in facts if f[0] == "scalar_filter"]
        cond_filters = [(c, f) for c, f in implications if f[0] == "scalar_filter"]

        def dtype_norm(value) -> str:
            return str(normalize_dtype(str(value), "tensor")).upper()

        # 两轮：覆盖链式关系（dstType → yOut.dtype → …）
        for _round in range(2):
            allowed = allowed_sets(self.n, self.assignments, facts, implications,
                                              dtype_norm)
            keys = set(allowed) | {(f[1], "range_value") for f in filters} \
                | {(f[1], "range_value") for _, f in cond_filters}
            for (param, column) in sorted(keys, key=str):
                per_slot = allowed.get((param, column)) or {}
                info = self.subjects.by_name(param)
                if info is None or param not in params:
                    continue
                attr = column
                slots = [s for s in range(self.n)
                         if attr in (self.assignments[s].get(param) or {})]
                if not slots:
                    continue
                planned = sorted({self.assignments[s][param][attr] for s in slots}, key=str)
                planned_set = set(planned)
                options: Dict[int, set] = {}
                for s in slots:
                    opts = per_slot.get(s)
                    if opts:
                        if column == "dtype":
                            opts = {v for v in planned if dtype_norm(v) in opts}
                        else:
                            opts = set(planned) & set(opts)
                    else:
                        opts = set(planned)
                    if column == "range_value":
                        active = [f for f in filters if f[1] == param]
                        for cond, fact in cond_filters:
                            if fact[1] == param and eval_condition(
                                    cond, self.assignments[s]) is True:
                                active.append(fact)
                        if active:
                            opts = {v for v in opts
                                    if all(scalar_filter_ok(f, v) for f in active)}
                    if opts:
                        options[s] = opts  # 判不出可行值的槽位不动，交给 Z3
                if not options:
                    continue
                if all(self.assignments[s][param][attr] in opts for s, opts in options.items()):
                    continue  # 计划值本来就满足，不需要改
                feasible = sorted(set().union(*options.values()), key=str)
                if not feasible:
                    continue
                rule_id = self._column_rule(info, column)
                rule = rules.get(rule_id) if rule_id else None
                # 配额所属的参数：只有无条件等式、同值、且主参数在同一耦合组里的跟随者按主参数评
                # （组内拷贝保证两者逐槽位相等）；条件等式和带偏移的跟随者按自己的目标评
                follow = self.follows.get((param, column))
                via_owner = bool(follow) and not follow[1] and not follow[2] \
                    and follow[0] in self.group_for(column, param)
                quota_param = follow[0] if via_owner else param
                target = (self.targets.get(rule_id) or {}).get(quota_param) if rule_id else None
                # list(Tensor) 的配额单位是元素槽位：按配额所属参数各槽位的长度加权
                slot_size: Optional[Dict[int, int]] = None
                if rule_id in ("tensorlist_dtype.v1", "tensorlist_ndim.v1"):
                    slot_size = {s: int(self.assignments[s].get(quota_param, {}).get("length") or 1)
                                 for s in slots}
                if (target is not None and target.status in ("planned", "follows") and target.values
                        and set(feasible) == planned_set):
                    targets = {v: int(target.values.get(v, 0)) for v in feasible}
                    bands = {v: tuple(target.bands[v]) for v in feasible if v in target.bands}
                    q = {v: float(target.q.get(v, 0.0)) for v in feasible}
                else:
                    weights = {v: (weight_for(rule.weights, v)
                                   if rule is not None and column == "dimension" else 1.0)
                               for v in feasible}
                    total = sum(slot_size.values()) if slot_size else len(slots)
                    q, bands = quota_targets(total, weights, self.spec.tolerance)
                    targets = apportion_largest_remainder(total, weights)
                remaining = dict(targets)
                group = self.group_for(column, param)
                changed = 0
                for s in sorted(options, key=lambda i: (len(options[i]), i)):
                    opts = options[s]
                    value = max(opts, key=lambda v: (remaining.get(v, 0), -feasible.index(v)))
                    if self.assignments[s][param][attr] != value:
                        changed += 1
                    for member in group:
                        if attr in (self.assignments[s].get(member) or {}):
                            self.assignments[s][member][attr] = value
                    remaining[value] = remaining.get(value, 0) - (slot_size[s] if slot_size else 1)
                # 驱动列配额固定时排不进判定带：留标记，校验器记 GAP
                locked = False
                missed: List[str] = []
                if bands:
                    # 贪心可能把某个取值排得偏低或偏高：在允许集内挪（不把别的取值挪出带）
                    slot_allowed = {pos: set(options[s]) for pos, s in enumerate(slots)
                                    if s in options}
                    sizes = [slot_size[s] for s in slots] if slot_size else None
                    repaired = self._repair_sequence_for_slots(
                        [self.assignments[s][param][attr] for s in slots],
                        slot_allowed, feasible, bands, sizes)
                    for pos, value in enumerate(repaired):
                        s = slots[pos]
                        if self.assignments[s][param][attr] == value:
                            continue
                        changed += 1
                        for member in group:
                            if attr in (self.assignments[s].get(member) or {}):
                                self.assignments[s][member][attr] = value
                    counts = Counter()
                    for pos, s in enumerate(slots):
                        counts[self.assignments[s][param][attr]] += sizes[pos] if sizes else 1
                    missed = [f"{v}: 实际 {counts.get(v, 0)}，允许范围 [{low}, {high}]"
                              for v, (low, high) in bands.items()
                              if not (low <= counts.get(v, 0) <= high)]
                locked = bool(missed)
                replanned = set(feasible) != planned_set
                if (rule_id and target is not None and target.status in ("planned", "follows")
                        and (locked or replanned)):
                    extra = dict(target.extra or {})
                    if replanned:
                        # 可行取值集合变了：把计划目标更新成实际可行的那套，校验器按新支持集判
                        extra["joint_replanned"] = True
                    if locked:
                        extra["joint_locked"] = True
                        extra["joint_locked_detail"] = missed[:4]
                    self._add_target(SubjectTarget(
                        rule_id, quota_param,
                        values={v: int(targets.get(v, 0)) for v in feasible},
                        bands=dict(bands), q=dict(q), status=target.status, extra=extra))
                self.notes.append({
                    "kind": "joint_replan", "param": param, "column": column,
                    "restricted_slots": len(options), "changed": changed,
                    "locked": locked,
                })

    def _plan_tensor_column(self, rule, column: str, empty_reason: str,
                            not_applicable: bool = False) -> None:
        """直接 Tensor 某一列（dtype / dimension / format）的逐参数配额。

        没有可达取值时：``not_applicable`` 为真记为不适用（format），否则记不可达。
        """
        planned = set()
        for param in self.subjects.tensors:
            if (param.name, column) in self.follows:
                continue  # 跟随主参数，不单列配额
            group = self.group_for(column, param.name)
            if group in planned:
                continue
            planned.add(group)
            # 组内全部成员（含列表张量）取交集：抄过去的值必须在跟随者的值域里
            members = [p for p in self.subjects.params.values() if p.name in group] or [param]
            reachable = reachable_domain(rule, param, self.model)
            values = list(reachable.values)
            for member in members:
                member_values = self._ensure_values_in_domain(member, column, reachable.values)
                values = [v for v in values if v in member_values]
            if not values:
                if not_applicable:
                    # 没有 format 域 → 该参数不评
                    self._add_target(SubjectTarget(rule.id, param.name, status="not_applicable",
                                                   reason=reachable.reason or empty_reason))
                else:
                    self._mark_unreachable(rule.id, param.name, reachable.reason or empty_reason)
                continue
            self._plan_share_for_param(rule, param, column, values, group=group,
                                       slots=self._active_slots(param))

    def _build(self) -> None:
        n = self.n
        if n <= 0:
            return
        rules = {rule.id: rule for rule in self.spec.rules}
        # 标量区间约束（-len(X.shape) <= Y <= len(X.shape)-1）让某些维度数不可行：提前去掉
        self._prune_ranks_by_scalar_intervals()

        # --- 规则 9：可选参数出现 / 缺席均分 ---
        # 先排出现与否：后面的 dtype/ndim/format/length/枚举/标量配额只在“出现”的槽位上排，
        # 分母是出现条数（校验侧同口径）。
        rule = rules.get("optional_presence.v4")
        if rule is not None and rule.implemented:
            ratio = float(rule.threshold_ratio or 0.5)
            presence: Dict[str, List[bool]] = {}
            domains: Dict[str, List[Any]] = {}
            for param in self.subjects.optional_params:
                mparams = self.model.get("parameters") or {}
                if param.name not in mparams:
                    # 模型域里根本没有这个参数（组合阶段已排除）：无法生成，不算配额缺口
                    self._mark_unreachable(
                        rule.id, param.name, "param missing from model parameters")
                    continue
                domain = (mparams.get(param.name) or {}).get("is_present")
                domain = list(domain) if isinstance(domain, list) else [True]
                if True not in domain:
                    self._mark_unreachable(
                        rule.id, param.name, f"is_present domain has no True: {domain}")
                    continue
                domains[param.name] = domain
                if False not in domain:
                    presence[param.name] = [True] * n
                else:
                    targets = apportion_largest_remainder(n, {True: ratio, False: 1.0 - ratio})
                    presence[param.name] = [bool(flag) for flag in fair_sequence(n, targets, self.rng)]
            # 跟随可选主参数的可选参数：出现与否跟着主参数走
            for param in self.subjects.optional_params:
                if param.name not in presence:
                    continue
                owner = next((self.follows[(param.name, attr)][0] for attr in _COUPLED_ATTRS
                              if (param.name, attr) in self.follows), None)
                if owner in presence:
                    presence[param.name] = list(presence[owner])
            for name, sequence in presence.items():
                for slot, flag in enumerate(sequence):
                    self.assignments[slot].setdefault(name, {})["is_present"] = flag
                self.note_slot_rule(rule.id, range(n))
                self._present_slots[name] = [slot for slot, flag in enumerate(sequence) if flag]
                present = sum(1 for flag in sequence if flag)
                q_present = n * ratio
                band = judgment_band(q_present, self.spec.tolerance)
                self._add_target(SubjectTarget(
                    rule.id, name,
                    values={True: present, False: n - present},
                    bands={True: band, False: band},
                    q={True: q_present, False: n - q_present},
                    status="planned",
                    extra={"required_min": math.ceil(n * ratio), "domain": domains.get(name, [])},
                ))

        # --- 规则 4 / 5 / 11：直接 Tensor 的 dtype、ndim、format ---
        for rule_id, column, empty_reason, not_applicable in (
            ("tensor_dtype.v1", "dtype", "dtype empty", False),
            ("tensor_ndim.v1", "dimension", "dimension empty", False),
            ("tensor_format.v1", "format", "format domain empty", True),
        ):
            rule = rules.get(rule_id)
            if rule is not None and rule.implemented:
                self._plan_tensor_column(rule, column, empty_reason, not_applicable)

        # --- 规则 14：list(Tensor) 长度 8 档 ---
        length_done: Dict[str, List[int]] = {}
        rule = rules.get("tensorlist_length.v1")
        if rule is not None and rule.implemented:
            for param in self.subjects.list_tensors:
                if (param.name, "length") in self.follows:
                    continue  # 长度跟主参数走（len(a) == len(b)），不单列配额
                reachable = reachable_domain(rule, param, self.model)
                length_values = list(reachable.values)
                if not length_values:
                    self._mark_unreachable(rule.id, param.name, reachable.reason or "length empty")
                    continue
                bucket_to_lengths: Dict[int, List[int]] = {}
                for value in length_values:
                    for idx, (lo, hi) in enumerate(rule.buckets):
                        if lo <= value <= hi:
                            bucket_to_lengths.setdefault(idx, []).append(value)
                            break
                if not bucket_to_lengths:
                    self._mark_unreachable(rule.id, param.name, "no length falls into buckets")
                    continue
                bucket_keys = sorted(bucket_to_lengths)
                weights = {idx: 1.0 for idx in bucket_keys}
                active = self._active_slots(param) or list(range(n))
                n_active = len(active)
                q, bands = quota_targets(n_active, weights, self.spec.tolerance)
                targets = apportion_largest_remainder(n_active, weights)
                lower_sum = sum(low for low, _ in bands.values())
                if lower_sum > n_active:
                    self._mark_unreachable(
                        rule.id, param.name, f"bucket lower bounds sum {lower_sum} > N={n_active}")
                    continue
                sequence = fair_sequence(n_active, targets, self.rng)
                chosen_lengths: List[int] = [0] * n
                for pos, bucket_idx in enumerate(sequence):
                    slot = active[pos]
                    candidates = sorted(bucket_to_lengths[bucket_idx])
                    length = candidates[len(candidates) // 2]
                    self.assignments[slot].setdefault(param.name, {})["length"] = length
                    chosen_lengths[slot] = length
                length_done[param.name] = chosen_lengths
                self.note_slot_rule(rule.id, active)
                self._add_target(SubjectTarget(
                    rule.id, param.name,
                    values={bucket_idx: int(targets.get(bucket_idx, 0)) for bucket_idx in bucket_keys},
                    bands=bands, q=q, status="planned",
                    extra={"buckets": [list(rule.buckets[i]) for i in bucket_keys],
                           "length_domain": sorted(set(length_values))},
                ))
        # 长度先绑：规则 16/18 要用每个槽位的长度算元素槽位数
        self._apply_ties(only="length")

        # --- 规则 15：每个 list(Tensor) 参数各自的长度档覆盖 ---
        # 生成侧没有专门动作：长度档由规则 14 逐参数排（跟随者抄主参数）。这里把逐参数的
        # 支持桶、已排桶数和要求记进计划，校验器按同一口径逐参数判定。
        ratio_rule = rules.get("tensorlist_length_ratio.v1")
        length_rule = rules.get("tensorlist_length.v1")
        if ratio_rule is not None and ratio_rule.implemented and length_rule is not None:
            from collections import Counter

            threshold = float(ratio_rule.threshold or 0.8)
            buckets = list(length_rule.buckets or ())

            def _bucket(value: Any) -> Optional[int]:
                if not isinstance(value, int) or isinstance(value, bool):
                    return None
                for idx, (lo, hi) in enumerate(buckets):
                    if lo <= value <= hi:
                        return idx
                return None

            for param in self.subjects.list_tensors:
                container = (self.model.get("parameters") or {}).get(param.name) or {}
                supported = sorted({b for b in (_bucket(v) for v in (container.get("length") or []))
                                    if b is not None})
                if not supported:
                    continue
                covered: Counter = Counter()
                for slot in range(n):
                    asg = self.assignments[slot].get(param.name) or {}
                    if asg.get("is_present", True) is False:
                        continue
                    bucket_idx = _bucket(asg.get("length"))
                    if bucket_idx is not None:
                        covered[bucket_idx] += 1
                self._add_target(SubjectTarget(
                    ratio_rule.id, param.name,
                    values={idx: int(covered.get(idx, 0)) for idx in supported},
                    bands={}, q={}, status="planned",
                    extra={"supported_buckets": supported,
                           "required": math.ceil(threshold * len(supported)),
                           "denominator": "per list(Tensor) param"},
                ))

        # --- 规则 16 / 18：list(Tensor) 元素槽位配额 ---
        for rule_id, column, rule_key in (
            ("tensorlist_dtype.v1", "dtype", "tensorlist_dtype.v1"),
            ("tensorlist_ndim.v1", "dimension", "tensorlist_ndim.v1"),
        ):
            rule = rules.get(rule_key)
            if rule is None or not rule.implemented:
                continue
            for param in self.subjects.list_tensors:
                if (param.name, column) in self.follows:
                    continue  # 跟随主参数，不单列配额
                reachable = reachable_domain(rule, param, self.model)
                values = self._ensure_values_in_domain(param, column, reachable.values)
                if not values:
                    self._mark_unreachable(rule.id, param.name, reachable.reason or f"{column} empty")
                    continue
                lengths = (length_done.get(param.name)
                           or [self.assignments[s].get(param.name, {}).get("length") or 1 for s in range(n)])
                total_slots = sum(int(v) for v in lengths)
                if total_slots <= 0:
                    total_slots = n
                weights = {v: weight_for(rule.weights, v) for v in values}
                q, bands = quota_targets(total_slots, weights, self.spec.tolerance)
                targets = apportion_largest_remainder(total_slots, weights)
                lower_sum = sum(low for low, _ in bands.values())
                if lower_sum > total_slots:
                    self._mark_unreachable(
                        rule.id, param.name, f"slot lower bounds sum {lower_sum} > slots={total_slots}")
                    continue
                # 贪心：按长度从大到小把行分给缺口最大的取值
                remaining = {v: int(targets.get(v, 0)) for v in values}
                order = sorted(range(n), key=lambda s: -int(lengths[s]))
                for slot in order:
                    if not remaining:
                        break
                    value = max(remaining, key=lambda k: (remaining[k], str(k)))
                    if remaining[value] <= 0:
                        value = max(values, key=lambda k: remaining.get(k, 0))
                    self.assignments[slot].setdefault(param.name, {})[column] = value
                    remaining[value] = remaining.get(value, 0) - int(lengths[slot])
                self.note_slot_rule(rule.id, order)
                # 贪心只看“剩余缺口”，长行会把某个取值顶出判定带；分配后回查一遍，
                # 超上限的取值挪给低于下限的取值。
                repaired = self._repair_slot_share(param, column, values, lengths, bands, order)
                self._add_target(SubjectTarget(
                    rule.id, param.name,
                    values={v: int(targets.get(v, 0)) for v in values},
                    bands=bands, q=q, status="planned",
                    extra={"slots": int(total_slots), "band_repaired_slots": repaired},
                ))
        # 配额排完再绑：跟随者抄主参数的值（等式两边保持相等）
        self._apply_ties()

        # --- 规则 13：枚举参数逐值均分 ---
        rule = rules.get("enum_value_share.v1")
        if rule is not None and rule.implemented:
            for param in self.subjects.enum_params:
                reachable = reachable_domain(rule, param, self.model)
                values = self._ensure_values_in_domain(param, "range_value", reachable.values)
                if not values:
                    self._mark_unreachable(rule.id, param.name, reachable.reason or "enum domain empty")
                    continue
                self._plan_share_for_param(rule, param, "range_value", values,
                                           slots=self._active_slots(param))

        # --- 规则 10：数值标量的有限小域逐值配额（非枚举标量） ---
        rule = rules.get("non_enum_scalar_uniqueness.v2")
        if rule is not None and rule.implemented:
            threshold = float(rule.threshold or 0.8)
            for param in self.subjects.scalar_params:
                values = is_bounded_int_domain(param, self.model, n, threshold)
                if not values:
                    self._add_target(SubjectTarget(
                        rule.id, param.name, status="planned",
                        extra={"mode": "uniqueness", "needs_continuous_values": True}))
                    continue
                values = self._ensure_values_in_domain(param, "range_value", list(values))
                if not values:
                    self._add_target(SubjectTarget(
                        rule.id, param.name, status="planned",
                        extra={"mode": "uniqueness", "needs_continuous_values": True}))
                    continue
                self._plan_share_for_param(
                    rule, param, "range_value", values,
                    slot_allowed=self._slot_allowed_by_shape_interval(param, values),
                    slots=self._active_slots(param))

        # 跨列联合规划：把受控列改成与驱动列相容（必须在规则 12 之前，规则 12 按 dtype 排档）
        self._joint_replan()

        # --- 规则 12：浮点参数合并组的分布档 ---
        rule = rules.get("range_distribution.v1")
        if rule is not None and rule.implemented and self.subjects.float_tensor_params:
            buckets = [name for name in rule.distributions if name in (rule.weights or {})]
            if buckets:
                float_names = [p.name for p in self.subjects.float_tensor_params]
                # 规则 12 只落在 dtype 实际为浮点的行（int/bool dtype 的行无档位可取）
                eligible = []
                for slot in range(n):
                    assigned = {}
                    for name in float_names:
                        asg = self.assignments[slot].get(name) or {}
                        if asg.get("is_present", True) is False:
                            continue  # 可选参数缺席的槽位不参与规则 12
                        assigned[name] = asg.get("dtype")
                    known = [v for v in assigned.values() if v is not None]
                    if not known or is_float_dtype(known):
                        eligible.append(slot)
                n_eff = len(eligible)
                weights = {name: float(rule.weights[name]) for name in buckets}
                q, bands = quota_targets(n_eff, weights, self.spec.tolerance)
                targets = apportion_largest_remainder(n_eff, weights) if n_eff > 0 else {
                    name: 0 for name in buckets}
                sequence = fair_sequence(n_eff, targets, self.rng)
                for slot, bucket in zip(eligible, sequence):
                    self.intents[slot]["distribution"] = bucket
                    self.intents[slot]["float_params"] = float_names
                self.note_slot_rule(rule.id, eligible)
                self._add_target(SubjectTarget(
                    rule.id, "__float_group__",
                    values={name: int(targets[name]) for name in buckets},
                    bands=bands, q=q, status="planned",
                    extra={"float_params": float_names, "eligible_slots": eligible,
                           "denominator": "float_dtype_cases"},
                ))
        else:
            self._add_target(SubjectTarget(
                "range_distribution.v1", "__float_group__",
                status="not_applicable", reason="no float tensor params"))

        # --- 派生张量说明 ---
        if self.derived_params:
            self.notes.append({
                "kind": "derived_params",
                "params": sorted(self.derived_params),
                "outputs": sorted(self.output_params),
                "solver_detected": sorted(self.solver_derived_params),
                "text": "派生张量跟着主参数走；规则 4/5/11/16/18 的覆盖度照常记录，不阻塞",
            })

    # ------------------------------------------------------------------
    # 绑定：跟随者抄主参数
    # ------------------------------------------------------------------
    def _apply_ties(self, only: Optional[str] = None) -> None:
        """跟随者抄主参数的值。only 给定时只处理这一列（长度要先绑，规则 16/18 要用）。"""
        done = self.__dict__.setdefault("_ties_done", set())
        rules = {rule.id: rule for rule in self.spec.rules}
        for (name, attr), (owner, offset, conditional) in sorted(self.follows.items()):
            if only is not None and attr != only:
                continue
            if (name, attr) in done:
                continue
            done.add((name, attr))
            info = self.subjects.by_name(name)
            owner_info = self.subjects.by_name(owner)
            rule_id = self._rule_for(info, attr)
            if info is None or owner_info is None or rule_id is None:
                continue
            applied = skipped = 0
            for slot in range(self.n):
                value = self.assignments[slot].get(owner, {}).get(attr)
                if value is None:
                    continue
                new_value = value + offset if offset else value
                if not self._in_model_domain(name, attr, new_value):
                    # 条件等式的例外分支（如 x1Ref 为 BFLOAT16 时 alpha 只能是 FLOAT32）：
                    # 这一槽位不绑，交给行级约束去填
                    skipped += 1
                    continue
                self.assignments[slot].setdefault(name, {})[attr] = new_value
                applied += 1
                self.note_slot_rule(rule_id, [slot])
            # 跟随者的目标：支持集沿用主参数已排的值（度量据此过滤），状态标 follows
            rule = rules.get(rule_id)
            owner_target = (self.targets.get(self._rule_for(owner_info, attr)) or {}).get(owner)
            values: List[Any] = []
            if owner_target is not None and owner_target.values:
                values = [(v + offset if offset else v) for v in owner_target.values.keys()
                          if self._in_model_domain(name, attr, (v + offset if offset else v))]
            elif rule is not None:
                values = self._ensure_values_in_domain(
                    info, attr, reachable_domain(rule, info, self.model).values)
            if rule is not None and values:
                # list(Tensor) 的配额单位是元素槽位：按该参数各槽位的长度之和
                total = None
                if rule_id in ("tensorlist_dtype.v1", "tensorlist_ndim.v1"):
                    total = sum(int(self.assignments[s].get(name, {}).get("length") or 1)
                                for s in range(self.n))
                targets, bands, q = self._targets_and_bands(rule, values, total)
            else:
                targets, bands, q = {}, {}, {}
            self._add_target(SubjectTarget(
                rule_id, name, values={v: int(targets.get(v, 0)) for v in values},
                bands=bands, q=q, status="follows",
                extra={"column": attr, "follows": owner, "offset": offset, "conditional": conditional},
            ))
            self.notes.append({
                "kind": "follows", "param": name, "attr": attr, "owner": owner,
                "offset": offset, "conditional": conditional, "slots": applied, "skipped": skipped,
            })

    def note_slot_rule(self, rule_id: Any, slots: Iterable[int]) -> None:
        if not rule_id:
            return
        for slot in slots:
            if isinstance(slot, int) and 0 <= slot < len(self.slot_rules):
                self.slot_rules[slot].add(str(rule_id))

    def intent_for_row(self, row: int) -> Dict[str, Any]:
        if 0 <= row < len(self.intents):
            return self.intents[row]
        return {}

    def note_case_row(self, case_index: int, row: int) -> None:
        self._case_row[int(case_index)] = int(row)

    def case_row(self, case_index: int) -> Optional[int]:
        return self._case_row.get(int(case_index))

    def report_dict(self) -> Dict[str, Any]:
        # 大 N 时 blocked/relax 记数上万条：只留前 200 条样本 + 全量计数（报告 40–55MB → 小）
        note_counts: Dict[str, int] = {}
        for item in self.notes:
            kind = str(item.get("kind"))
            note_counts[kind] = note_counts.get(kind, 0) + 1
        return {
            "n": self.n,
            "targets": {
                rule_id: {subject: target.to_dict() for subject, target in subjects.items()}
                for rule_id, subjects in self.targets.items()
            },
            "unreachable": _jsonable(self.unreachable),
            "notes": _jsonable(self.notes[:200]),
            "notes_counts": note_counts,
            "derived_params": sorted(self.derived_params),
            "output_params": sorted(self.output_params),
            "follows": [
                {"param": name, "attr": attr, "owner": owner, "offset": offset, "conditional": conditional}
                for (name, attr), (owner, offset, conditional) in sorted(self.follows.items())
            ],
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
