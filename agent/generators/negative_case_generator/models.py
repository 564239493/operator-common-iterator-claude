# -*- coding: UTF-8 -*-
"""Data structures for the negative (constraint-violating) case generator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Rule:
    """One rule extracted from the constraints file.

    Rules come from two sources:
      * ``expr``  – one entry of ``constraints_in_parameters[platform]``
      * ``card``  – one domain field of a parameter card (dtype / dimensions /
                    format / array_length / allowed_range_value / is_optional)

    ``expr`` is kept in the document spelling (e.g. ``"FLOAT32"``); the
    evaluator normalises dtype literals to the canonical names used by
    ``case_expr_evaluator.Param``.
    """

    rule_id: str
    kind: str  # "expr" | "card"
    source: str
    expr: str
    description: str = ""
    param: Optional[str] = None
    attr: Optional[str] = None
    constraint_ids: List[str] = field(default_factory=list)
    relation_params: List[str] = field(default_factory=list)
    change_target: str = ""
    card_type: str = ""
    status: str = "pending"
    reason: str = ""
    case_ids: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "kind": self.kind,
            "source": self.source,
            "param": self.param,
            "attr": self.attr,
            "change_target": self.change_target,
            "constraint_ids": list(self.constraint_ids),
            "relation_params": list(self.relation_params),
            "expr": self.expr,
            "description": self.description,
            "status": self.status,
            "reason": self.reason,
            "case_ids": list(self.case_ids),
        }


@dataclass
class Mutation:
    """One change applied to a base case to build a negative case."""

    param: Optional[str]
    field: str
    old: Any
    new: Any
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "param": self.param,
            "field": self.field,
            "old": self.old,
            "new": self.new,
            "description": self.description,
        }
