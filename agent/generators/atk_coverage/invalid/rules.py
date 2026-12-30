# -*- coding: UTF-8 -*-
"""INVALID 规则清单：把约束表达式拆成守卫/结论原子，再加上参数卡规则。"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor
from agent.generators.negative_case_generator.rules import (
    _dtype_rule,
    _dimensions_rule,
    _format_rule,
    _length_rule,
    _must_be_null,
    _range_rule,
    collect_cards,
)

from ..common import SubjectIndex, build_subject_index, normalize_dtype


# ---------------------------------------------------------------------------
# 约束表达式拆成守卫与结论原子
#
# 顶层 and 拆开；or 里的 not(e) 和 X is None 当守卫，其余支当结论（只剩一个
# 结论就继续拆，剩多个就合成一个析取原子）；C if G else True 拆成守卫 G 加结论 C；
# C if G else D（D 不是 True）整条当一个原子；解析不了也整条当一个无守卫原子。
# ---------------------------------------------------------------------------
@dataclass
class RawAtom:
    """拆分出的一个原子：守卫合取 -> 结论。"""

    guards: Tuple[str, ...]
    guard_nodes: Tuple[Any, ...]
    conclusion: str
    conclusion_node: Optional[ast.expr]
    parsed: bool = True


def _unparse(node: ast.AST) -> str:
    return ast.unparse(node)


def _dedupe_texts(items: Iterable[str]) -> Tuple[str, ...]:
    seen: set = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return tuple(out)


def _is_constant_true(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_is_none(node: ast.AST) -> Optional[ast.expr]:
    """``X is None`` / ``None is X`` -> X；否则 None。"""
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return None
    op = node.ops[0]
    left, right = node.left, node.comparators[0]
    if not isinstance(op, ast.Is):
        return None
    if isinstance(right, ast.Constant) and right.value is None:
        return left
    if isinstance(left, ast.Constant) and left.value is None:
        return right
    return None


def _is_not_branch(node: ast.AST) -> Optional[ast.expr]:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return node.operand
    return None


def _split(node: ast.expr, guards: List[ast.expr], out: List[RawAtom]) -> None:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        for value in node.values:
            _split(value, guards, out)
        return

    if isinstance(node, ast.IfExp):
        if _is_constant_true(node.orelse):
            _split(node.body, guards + [node.test], out)
            return
        out.append(RawAtom(
            guards=_dedupe_texts(_unparse(item) for item in guards),
            guard_nodes=tuple(guards),
            conclusion=_unparse(node),
            conclusion_node=node,
        ))
        return

    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        new_guards = list(guards)
        conclusions: List[ast.expr] = []
        for value in node.values:
            not_operand = _is_not_branch(value)
            if not_operand is not None:
                new_guards.append(not_operand)
                continue
            is_none_operand = _is_is_none(value)
            if is_none_operand is not None:
                guard = ast.Compare(
                    left=is_none_operand,
                    ops=[ast.IsNot()],
                    comparators=[ast.Constant(value=None)],
                )
                new_guards.append(guard)
                continue
            conclusions.append(value)
        if not conclusions:
            out.append(RawAtom(
                guards=_dedupe_texts(_unparse(item) for item in new_guards),
                guard_nodes=tuple(new_guards),
                conclusion="False",
                conclusion_node=ast.Constant(value=False),
            ))
            return
        if len(conclusions) == 1:
            _split(conclusions[0], new_guards, out)
            return
        merged = ast.BoolOp(op=ast.Or(), values=conclusions)
        out.append(RawAtom(
            guards=_dedupe_texts(_unparse(item) for item in new_guards),
            guard_nodes=tuple(new_guards),
            conclusion=_unparse(merged),
            conclusion_node=merged,
        ))
        return

    out.append(RawAtom(
        guards=_dedupe_texts(_unparse(item) for item in guards),
        guard_nodes=tuple(guards),
        conclusion=_unparse(node),
        conclusion_node=node,
    ))


def parse_atoms(expr: str, param_names: Optional[Sequence[str]] = None) -> List[RawAtom]:
    """把一条约束表达式拆成原子；语法错误时返回一个无守卫整条原子。"""
    text = str(expr or "")
    if not text.strip():
        return []
    try:
        normed = ExpressionPreprocessor.normalize_json_null(text)
        tree = ExpressionPreprocessor.parse_expression(normed, param_names)
    except Exception:  # noqa: BLE001
        return [RawAtom(guards=(), guard_nodes=(), conclusion=text,
                        conclusion_node=None, parsed=False)]
    out: List[RawAtom] = []
    _split(tree.body, [], out)
    for atom in out:
        for node in atom.guard_nodes:
            ast.fix_missing_locations(node)
        if atom.conclusion_node is not None:
            ast.fix_missing_locations(atom.conclusion_node)
    return out


def referenced_name_ids(node: Optional[ast.AST]) -> set:
    """表达式里出现的全部 Name（含属性/下标链的基名）。"""
    if node is None:
        return set()
    return {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}


def attribute_refs(node: Optional[ast.AST], attr: str) -> List[str]:
    """引用 ``<name>.<attr>`` 的参数名列表（保持出现顺序、去重）。"""
    if node is None:
        return []
    names: List[str] = []
    for item in ast.walk(node):
        if isinstance(item, ast.Attribute) and item.attr == attr \
                and isinstance(item.value, ast.Name):
            name = item.value.id
            if name not in names:
                names.append(name)
    return names


@dataclass
class Atom:
    rule_id: str
    constraint_id: str
    guards: Tuple[str, ...]
    guard_nodes: Tuple[Any, ...]
    conclusion: str
    conclusion_node: Any
    parsed: bool = True


@dataclass
class Rule:
    rule_id: str
    kind: str  # card / atom
    expr: str
    source: str
    param: Optional[str] = None
    attr: Optional[str] = None
    atom: Optional[Atom] = None
    constraint_id: Optional[str] = None
    must_be_null: bool = False
    # 同事实归一的结果（None = 不是可归一的简单事实）；算过一次后复用
    facts: Optional[frozenset] = None
    facts_ready: bool = False


@dataclass
class RuleSet:
    rules: List[Rule]
    subjects: SubjectIndex
    param_names: List[str]
    alias_to_real: Dict[str, str]
    real_to_alias: Dict[str, str]
    card_rule_ids: Dict[Tuple[str, str], str] = field(default_factory=dict)
    notes: List[Dict[str, Any]] = field(default_factory=list)
    same_fact_cache: Dict[str, frozenset] = field(
        default_factory=dict, repr=False, compare=False)

    def rule(self, rule_id: str) -> Rule:
        for item in self.rules:
            if item.rule_id == rule_id:
                return item
        raise KeyError(rule_id)

    def card_rule(self, param: str, attr: str) -> Optional[Rule]:
        rule_id = self.card_rule_ids.get((param, attr))
        if rule_id is None:
            return None
        return self.rule(rule_id)

    def real_param_name(self, name: str) -> str:
        return self.alias_to_real.get(name, name)

    def same_fact_exclusions(self, source_rule_id: str) -> frozenset:
        """与来源规则归一化后相同的其它规则 id；按规则清单算一次后复用。"""
        cached = self.same_fact_cache.get(source_rule_id)
        if cached is None:
            try:
                source_rule = self.rule(source_rule_id)
            except KeyError:
                cached = frozenset()
            else:
                cached = frozenset(same_fact_exclusions(source_rule, self.rules, self))
            self.same_fact_cache[source_rule_id] = cached
        return cached


def _atk_type_of(card: Dict[str, Any]) -> str:
    return str(card.get("atk_type") or "attr")


def _unique_rule_id(base: str, used: set) -> str:
    rule_id = base
    suffix = 2
    while rule_id in used:
        rule_id = f"{base}_{suffix}"
        suffix += 1
    used.add(rule_id)
    return rule_id


def _iter_constraints(effective) -> List[Tuple[str, str, List[str]]]:
    items = getattr(effective, "constraints_in_parameters", None) or []
    if not isinstance(items, list):
        return []
    out: List[Tuple[str, str, List[str]]] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, dict):
            expr = item.get("expr")
            raw_id = item.get("id")
            relation_params = item.get("relation_params") or []
        else:
            expr = getattr(item, "expr", None)
            raw_id = getattr(item, "id", None)
            relation_params = getattr(item, "relation_params", None) or []
        if not isinstance(expr, str) or not expr.strip():
            continue
        constraint_id = str(raw_id) if raw_id else f"R{index:03d}"
        out.append((constraint_id, expr, [str(name) for name in relation_params]))
    return out


def build_rules(effective, subjects: Optional[SubjectIndex] = None) -> RuleSet:
    """构造复查用的规则清单：参数卡规则加表达式原子。"""
    subjects = subjects or build_subject_index(effective)
    cards = collect_cards(effective)
    param_names = list(subjects.params.keys())
    alias_map = ExpressionPreprocessor.keyword_param_alias_map(param_names)
    alias_to_real = {alias: real for real, alias in alias_map.items()}

    rules: List[Rule] = []
    used_ids: set = set()
    card_rule_ids: Dict[Tuple[str, str], str] = {}

    def add_card(param: str, attr: str, expr: Optional[str], card: Dict[str, Any],
                 *, must_be_null: bool = False) -> None:
        if not expr:
            return
        rule_id = _unique_rule_id(f"card:{param}:{attr}", used_ids)
        card_rule_ids[(param, attr)] = rule_id
        rules.append(Rule(
            rule_id=rule_id,
            kind="card",
            expr=expr,
            source=str(card.get("section") or ""),
            param=param,
            attr=attr,
            must_be_null=must_be_null,
        ))

    for param, card in cards.items():
        is_tensor = _atk_type_of(card) in ("tensor", "tensors")
        dtype_short = list(card.get("dtype_short") or [])
        if dtype_short:
            add_card(param, "dtype", _dtype_rule(param, dtype_short), card)
        if is_tensor:
            if card.get("dimensions") is not None:
                expr = _dimensions_rule(param, card.get("dimensions"))
                add_card(param, "dimensions", expr, card)
            else:
                expr = "len(%s.shape) in %s" % (param, [1, 2, 3, 4, 5, 6, 7, 8])
                add_card(param, "dimensions", expr, card)
            # list(Tensor) 的正常用例条目 format 为空，format 卡规则只给直接
            # Tensor；E1 的 dtype 候选仍含 list(Tensor)。
            if _atk_type_of(card) == "tensor" and card.get("format") is not None:
                add_card(param, "format", _format_rule(param, card.get("format")), card)
        if card.get("array_length") is not None:
            add_card(
                param, "array_length",
                _length_rule(param, card.get("array_length"), card.get("array_length_type")),
                card,
            )
        if card.get("allowed_range_value") is not None:
            add_card(
                param, "allowed_range_value",
                _range_rule(param, card.get("allowed_range_value"),
                            card.get("allowed_range_type")),
                card,
            )
        description = str(card.get("description") or "")
        if _must_be_null(description):
            add_card(param, "presence", f"{param} is None", card, must_be_null=True)
        elif card.get("is_optional") is not True:
            add_card(param, "presence", f"{param} is not None", card)

    # 表达式和 relation_params 都相同的约束只留一条，再各自拆成原子。
    groups: Dict[Tuple[str, Tuple[str, ...]], Tuple[str, str]] = {}
    group_order: List[Tuple[str, Tuple[str, ...]]] = []
    for constraint_id, expr, relation_params in _iter_constraints(effective):
        key = (" ".join(expr.split()), tuple(relation_params))
        if key not in groups:
            groups[key] = (constraint_id, expr)
            group_order.append(key)

    used_constraint_ids: set = set()
    for key in group_order:
        constraint_id, expr = groups[key]
        base_id = constraint_id
        suffix = 2
        while constraint_id in used_constraint_ids:
            constraint_id = f"{base_id}_{suffix}"
            suffix += 1
        used_constraint_ids.add(constraint_id)
        atoms = parse_atoms(expr, param_names)
        if not atoms:
            continue
        for index, raw in enumerate(atoms, start=1):
            rule_id = (f"expr:{constraint_id}" if len(atoms) == 1
                       else f"expr:{constraint_id}#{index}")
            rule_id = _unique_rule_id(rule_id, used_ids)
            atom = Atom(
                rule_id=rule_id,
                constraint_id=constraint_id,
                guards=raw.guards,
                guard_nodes=raw.guard_nodes,
                conclusion=raw.conclusion,
                conclusion_node=raw.conclusion_node,
                parsed=raw.parsed,
            )
            rules.append(Rule(
                rule_id=rule_id,
                kind="atom",
                expr=expr,
                source="constraints_in_parameters",
                param=None,
                attr=None,
                atom=atom,
                constraint_id=constraint_id,
            ))

    notes: List[Dict[str, Any]] = []
    for rule in rules:
        if rule.atom is not None and not rule.atom.parsed:
            notes.append({
                "kind": "atom_parse_failed",
                "rule_id": rule.rule_id,
                "expr": rule.expr,
            })
    return RuleSet(
        rules=rules,
        subjects=subjects,
        param_names=param_names,
        alias_to_real=alias_to_real,
        real_to_alias=dict(alias_map),
        card_rule_ids=card_rule_ids,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 同事实归一：仅单参数、单一属性的简单事实
# ---------------------------------------------------------------------------
_OP_TEXT = {
    ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=",
    ast.Gt: ">", ast.GtE: ">=", ast.In: "in", ast.NotIn: "not in",
    ast.Is: "is", ast.IsNot: "is not",
}


def _canon_scalar(value: Any) -> Tuple[str, Any]:
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", value)
    if isinstance(value, str):
        return ("str", value)
    if value is None:
        return ("none", None)
    return ("repr", repr(value))


def _canon_bound(value: Any, attr: Optional[str], atk_type: str) -> Any:
    if isinstance(value, (list, tuple, set)):
        items = [_canon_bound(item, attr, atk_type) for item in value]
        unique = {}
        for item in items:
            unique.setdefault(repr(item), item)
        return tuple(sorted(unique.values(), key=repr))
    if isinstance(value, str) and attr == "dtype":
        return normalize_dtype(value, atk_type)
    if isinstance(value, str) and attr == "format":
        return value.upper()
    return _canon_scalar(value)


def _simple_ref(node: ast.AST) -> Optional[Tuple[str, str]]:
    if isinstance(node, ast.Name):
        return node.id, "value"
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.attr == "dimension":
            # x.dimension 与 len(x.shape) 是同一个事实
            return node.value.id, "ndim"
        if node.attr in ("dtype", "format", "range_value"):
            return node.value.id, node.attr
        if node.attr == "shape":
            return node.value.id, "shape"
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) \
            and isinstance(node.value.value, ast.Name) and node.value.attr == "shape":
        index = node.slice
        if isinstance(index, ast.Constant) and isinstance(index.value, int) \
                and not isinstance(index.value, bool):
            return node.value.value.id, f"shape[{index.value}]"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id == "len" and len(node.args) == 1 and not node.keywords:
        arg = node.args[0]
        if isinstance(arg, ast.Name):
            return arg.id, "length"
        if isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) \
                and arg.attr == "shape":
            return arg.value.id, "ndim"
    return None


def _compare_facts(node: ast.Compare, atk_type_of) -> List[Tuple[Any, ...]]:
    facts: List[Tuple[Any, ...]] = []
    left = node.left
    for op, right in zip(node.ops, node.comparators):
        # presence: x is None / x is not None
        if isinstance(op, (ast.Is, ast.IsNot)) and isinstance(right, ast.Constant) \
                and right.value is None and isinstance(left, ast.Name):
            facts.append((left.id, "presence", "is None" if isinstance(op, ast.Is)
                          else "is not None", None))
            left = right
            continue
        if isinstance(op, (ast.Is, ast.IsNot)) and isinstance(left, ast.Constant) \
                and left.value is None and isinstance(right, ast.Name):
            facts.append((right.id, "presence", "is None" if isinstance(op, ast.Is)
                          else "is not None", None))
            left = right
            continue

        # (x.shape[i] % N) == 0
        if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod) \
                and isinstance(op, (ast.Eq, ast.NotEq)) \
                and isinstance(right, ast.Constant) and right.value == 0:
            ref = _simple_ref(left.left)
            if ref is not None and isinstance(left.right, ast.Constant) \
                    and isinstance(left.right.value, int) and not isinstance(left.right.value, bool):
                param, attr = ref
                facts.append((param, attr, "mod==0" if isinstance(op, ast.Eq)
                              else "mod!=0", _canon_bound(left.right.value, attr, atk_type_of(param))))
        else:
            ref = _simple_ref(left)
            reversed_op = False
            if ref is None:
                ref = _simple_ref(right)
                reversed_op = ref is not None
            if ref is not None:
                param, attr = ref
                if reversed_op:
                    op_name = {
                        "==": "==", "!=": "!=", "<": ">", "<=": ">=",
                        ">": "<", ">=": "<=", "in": "in", "not in": "not in",
                    }.get(_OP_TEXT.get(type(op), ""), _OP_TEXT.get(type(op), ""))
                    value = left
                else:
                    op_name = _OP_TEXT.get(type(op), "")
                    value = right
                if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                    bound_values = []
                    for element in value.elts:
                        if isinstance(element, ast.Constant):
                            bound_values.append(_canon_bound(
                                element.value, attr, atk_type_of(param)))
                        else:
                            bound_values = []
                            break
                    if bound_values:
                        unique: Dict[str, Any] = {}
                        for item in bound_values:
                            unique.setdefault(repr(item), item)
                        bound = tuple(sorted(unique.values(), key=repr))
                        if len(bound) == 1 and op_name in ("in", "not in"):
                            # 单元素 in/not in 与 ==/!= 是同一事实
                            op_name = "==" if op_name == "in" else "!="
                            bound = bound[0]
                        facts.append((param, attr, op_name, bound))
                elif isinstance(value, ast.Constant):
                    facts.append((param, attr, op_name,
                                  _canon_bound(value.value, attr, atk_type_of(param))))
        left = right
    return facts


def rule_facts(rule: Rule, rule_set: RuleSet) -> Optional[frozenset]:
    """把单参数简单事实归一成四元组集合；不符合范围返回 None。每条规则只算一次。"""
    if rule.facts_ready:
        return rule.facts
    facts = _compute_rule_facts(rule, rule_set)
    rule.facts = facts
    rule.facts_ready = True
    return facts


def _compute_rule_facts(rule: Rule, rule_set: RuleSet) -> Optional[frozenset]:
    node: Optional[ast.expr] = None
    if rule.kind == "atom":
        if rule.atom is None or rule.atom.guards or not rule.atom.parsed:
            return None
        node = rule.atom.conclusion_node
    else:
        try:
            tree = ExpressionPreprocessor.parse_expression(rule.expr, rule_set.param_names)
            node = tree.body
        except Exception:  # noqa: BLE001
            return None
    if node is None:
        return None
    if isinstance(node, ast.BoolOp):
        return None

    def atk_type_of(param: str) -> str:
        info = rule_set.subjects.by_name(param)
        return info.atk_type if info is not None else "tensor"

    facts: List[Tuple[Any, ...]] = []
    if isinstance(node, ast.Compare):
        facts = _compare_facts(node, atk_type_of)
    else:
        return None
    if not facts:
        return None
    return frozenset(facts)


def same_fact_exclusions(source_rule: Rule, rules: Sequence[Rule],
                         rule_set: RuleSet) -> set:
    """返回与来源规则归一化后相同的其它规则 id。"""
    source = rule_facts(source_rule, rule_set)
    if not source:
        return set()
    excluded: set = set()
    for rule in rules:
        if rule.rule_id == source_rule.rule_id:
            continue
        facts = rule_facts(rule, rule_set)
        if facts and facts == source:
            excluded.add(rule.rule_id)
    return excluded
