# -*- coding: UTF-8 -*-
"""Rule extraction for the negative case generator.

Two rule sources are collected for one platform:

* ``constraints_in_parameters`` expressions (relations between parameters)
* parameter-card domain fields (dtype / dimensions / format / array_length /
  allowed_range_value / is_optional)

The document-spelling dtype names (e.g. ``"FLOAT32"``) are converted to the
canonical names used by ``case_expr_evaluator.Param`` (e.g. ``"float32"``) when
a card rule is materialised as an expression.  Expression rules keep their
original text; the evaluator rewrites dtype string literals in the AST.
"""
from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

from agent.generators.common_model_definition import OperatorRule
from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.data_definition.constants import DataMatchMap, GlobalConfig

from .models import Rule


# ---------------------------------------------------------------------------
# card / attribute helpers
# ---------------------------------------------------------------------------


def _field(card: Any, name: str) -> Any:
    if isinstance(card, dict):
        return card.get(name)
    return getattr(card, name, None)


def _attr_parts(raw: Any) -> Tuple[Any, str, Optional[str]]:
    """Return ``(value, src_text, type)`` for a card field.

    Accepts ``ValueWithSrcText``, its dict form, or a raw scalar/list.
    ``N/A`` / empty list are treated as "not declared" (``None``).
    """
    if raw is None:
        return None, "", None
    if isinstance(raw, dict):
        value = raw.get("value")
        src_text = raw.get("src_text", "") or ""
        value_type = raw.get("type")
    elif hasattr(raw, "value"):
        value = getattr(raw, "value")
        src_text = getattr(raw, "src_text", "") or ""
        value_type = getattr(raw, "type", None)
    else:
        value = raw
        src_text = ""
        value_type = None
    if isinstance(value, str) and value.strip() in ("N/A", "N\\A", ""):
        return None, src_text, value_type
    if isinstance(value, list) and len(value) == 0:
        return None, src_text, value_type
    return value, src_text, value_type


def _type_name(card: Any) -> str:
    raw = _field(card, "type")
    if isinstance(raw, dict):
        raw = raw.get("value")
    elif hasattr(raw, "value"):
        raw = getattr(raw, "value")
    if not isinstance(raw, str):
        return ""
    return re.sub(r"\b(?:const|struct)\b|[*&]", "", raw).strip()


def _atk_type(card: Any) -> str:
    type_name = _type_name(card)
    return DataMatchMap.ACL_TYPE_TRANSFER_ATK_MAP.get(type_name, "attr")


def _as_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    return None


def _repr_list(values: List[Any]) -> str:
    return "[" + ", ".join(repr(v) for v in values) + "]"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# ---------------------------------------------------------------------------
# platform selection
# ---------------------------------------------------------------------------


def list_platforms(constraints: Dict[str, Any]) -> List[str]:
    """List the platforms the operator can run on.

    Constraint buckets are not guaranteed to exist for every supported
    platform: e.g. an ``aclnnGroupedMatmulV5`` variant has cards for Atlas A2
    but ``constraints_in_parameters`` only contains an Ascend 950 bucket.
    Such a platform still has parameter cards, so it is selectable and the
    effective view simply has no expression constraints.
    """
    buckets = constraints.get("constraints_in_parameters")
    platforms: List[str] = []
    if isinstance(buckets, dict):
        for key in buckets:
            if key != GlobalConfig.COMMON_PLATFORM:
                platforms.append(key)
    for item in constraints.get("product_support") or []:
        if isinstance(item, str) and item and item not in platforms:
            platforms.append(item)
    if not platforms and isinstance(buckets, dict) and GlobalConfig.COMMON_PLATFORM in buckets:
        platforms.append(GlobalConfig.COMMON_PLATFORM)
    return platforms


def select_platform(constraints: Dict[str, Any], requested: Optional[str]) -> str:
    """Resolve the single platform to process."""
    platforms = list_platforms(constraints)
    if requested:
        if platforms and requested not in platforms:
            raise ValueError(
                "requested platform %r not found; available platforms: %s"
                % (requested, platforms)
            )
        return requested
    if len(platforms) == 1:
        return platforms[0]
    if len(platforms) == 0:
        return GlobalConfig.COMMON_PLATFORM
    raise ValueError(
        "constraints contains multiple platforms; pass --platform explicitly. "
        "available platforms: %s" % platforms
    )


def build_platform_view(constraints: Dict[str, Any], platform: str) -> OperatorRule:
    """Validate the constraints and return the effective (per-platform) view."""
    try:
        rule_obj = OperatorRule(**copy.deepcopy(constraints))
    except Exception as exc:
        raise ValueError("constraints validation failed: %s" % exc) from exc
    effective = DataHandleUtil.select_effective_parameters(
        rule_obj, target_platform=platform
    )
    if effective is None:
        raise ValueError(
            "no effective parameters for platform %r (check the platform bucket)"
            % platform
        )
    return effective


# ---------------------------------------------------------------------------
# parameter cards
# ---------------------------------------------------------------------------


def collect_cards(effective: OperatorRule) -> Dict[str, Dict[str, Any]]:
    """Collect the per-parameter card facts of the effective platform view."""
    cards: Dict[str, Dict[str, Any]] = {}
    order = 0
    for section_name in ("inputs", "outputs"):
        section = getattr(effective, section_name, None)
        if not isinstance(section, dict):
            continue
        for param_name, card in section.items():
            atk_type = _atk_type(card)
            dtype_val, dtype_src, _ = _attr_parts(_field(card, "dtype"))
            if isinstance(dtype_val, str):
                dtype_doc = [dtype_val]
            elif isinstance(dtype_val, list):
                dtype_doc = [d for d in dtype_val if isinstance(d, str)]
            else:
                dtype_doc = []
            dtype_short: List[str] = []
            for doc_name in dtype_doc:
                short = DataHandleUtil.data_dtype_map(atk_type, doc_name.strip())
                if short and short not in dtype_short:
                    dtype_short.append(short)

            fmt_val, fmt_src, _ = _attr_parts(_field(card, "format"))
            dims_val, dims_src, _ = _attr_parts(_field(card, "dimensions"))
            length_val, length_src, length_type = _attr_parts(
                _field(card, "array_length")
            )
            range_val, range_src, range_type = _attr_parts(
                _field(card, "allowed_range_value")
            )
            optional_val, _, _ = _attr_parts(_field(card, "is_optional"))
            description = _field(card, "description") or ""
            if not isinstance(description, str):
                description = str(description)

            cards[param_name] = {
                "name": param_name,
                "section": section_name,
                "order": order,
                "atk_type": atk_type,
                "raw_type": _type_name(card),
                "description": description,
                "dtype_doc": dtype_doc,
                "dtype_short": dtype_short,
                "dtype_src": dtype_src,
                "format": fmt_val,
                "format_src": fmt_src,
                "dimensions": dims_val,
                "dimensions_src": dims_src,
                "array_length": length_val,
                "array_length_type": length_type,
                "array_length_src": length_src,
                "allowed_range_value": range_val,
                "allowed_range_type": range_type,
                "allowed_range_src": range_src,
                "is_optional": _as_bool(optional_val),
            }
            order += 1
    return cards


# ---------------------------------------------------------------------------
# card rules
# ---------------------------------------------------------------------------


def _must_be_null(description: str) -> bool:
    """Whether the document says a parameter only accepts nullptr."""
    text = description or ""
    return bool(
        re.search(r"(只|仅)\s*支持.*nullptr|(只能|必须|仅能)[^。]*nullptr", text)
    )


def _dtype_rule(param: str, dtype_short: List[str]) -> Optional[str]:
    values: List[str] = []
    for item in dtype_short:
        if item and item not in values:
            values.append(item)
    if not values:
        return None
    return "%s.dtype in %s" % (param, _repr_list(values))


def _dimensions_rule(param: str, dimensions: Any) -> Optional[str]:
    if dimensions is None:
        return None
    if isinstance(dimensions, int) and not isinstance(dimensions, bool):
        return "len(%s.shape) == %d" % (param, dimensions)
    if isinstance(dimensions, list) and dimensions:
        values = [int(v) for v in dimensions if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not values:
            return None
        return "len(%s.shape) in %s" % (param, _repr_list(values))
    return None


def _format_rule(param: str, fmt: Any) -> Optional[str]:
    if fmt is None:
        return None
    if isinstance(fmt, list) and fmt:
        return "%s.format in %s" % (param, _repr_list([str(v) for v in fmt]))
    if isinstance(fmt, str):
        return "%s.format == %r" % (param, fmt)
    return None


def _length_rule(param: str, raw: Any, value_type: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    if _is_number(raw):
        return "len(%s) == %d" % (param, int(raw))
    if not isinstance(raw, list) or not raw:
        return None
    if all(isinstance(item, (list, tuple)) and len(item) == 2 for item in raw):
        parts = []
        for low, high in raw:
            if _is_number(low) and _is_number(high):
                parts.append("(%s <= len(%s) <= %s)" % (repr(low), param, repr(high)))
        if parts:
            return "(" + " or ".join(parts) + ")"
        return None
    if all(_is_number(item) for item in raw):
        if value_type == "range" and len(raw) == 2:
            return "(%s <= len(%s) <= %s)" % (repr(raw[0]), param, repr(raw[1]))
        if value_type == "range" and len(raw) == 1:
            return "len(%s) == %s" % (param, repr(raw[0]))
        values = [int(item) if float(item).is_integer() else item for item in raw]
        return "len(%s) in %s" % (param, _repr_list(values))
    return None


def _range_rule(param: str, raw: Any, value_type: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    if _is_number(raw):
        return "%s.range_value in [%r]" % (param, raw)
    if not isinstance(raw, list) or not raw:
        return None
    if all(isinstance(item, (list, tuple)) and len(item) == 2 for item in raw):
        parts = []
        for low, high in raw:
            if _is_number(low) and _is_number(high):
                parts.append(
                    "(%s <= %s.range_value <= %s)" % (repr(low), param, repr(high))
                )
        if parts:
            return "(" + " or ".join(parts) + ")"
        return None
    if value_type == "range" and len(raw) == 2 and all(_is_number(item) for item in raw):
        return "(%s <= %s.range_value <= %s)" % (repr(raw[0]), param, repr(raw[1]))
    return "%s.range_value in %s" % (param, _repr_list(raw))


def build_card_rules(cards: Dict[str, Dict[str, Any]]) -> List[Rule]:
    """Materialise parameter-card domain fields as evaluable rules."""
    rules: List[Rule] = []
    for param, card in cards.items():
        atk_type = card["atk_type"]
        source = card["section"]
        if card["dtype_short"]:
            expr = _dtype_rule(param, card["dtype_short"])
            if expr:
                rules.append(Rule(
                    rule_id="card:%s:dtype" % param,
                    kind="card", source=source, expr=expr,
                    description=card["dtype_src"],
                    param=param, attr="dtype",
                    relation_params=[param],
                    change_target="dtype", card_type=atk_type,
                ))
        if atk_type in ("tensor", "tensors") and card["dimensions"] is not None:
            expr = _dimensions_rule(param, card["dimensions"])
            if expr:
                rules.append(Rule(
                    rule_id="card:%s:dimensions" % param,
                    kind="card", source=source, expr=expr,
                    description=card["dimensions_src"],
                    param=param, attr="dimensions",
                    relation_params=[param],
                    change_target="rank", card_type=atk_type,
                ))
        if atk_type in ("tensor", "tensors") and card["format"] is not None:
            expr = _format_rule(param, card["format"])
            if expr:
                rules.append(Rule(
                    rule_id="card:%s:format" % param,
                    kind="card", source=source, expr=expr,
                    description=card["format_src"],
                    param=param, attr="format",
                    relation_params=[param],
                    change_target="format", card_type=atk_type,
                ))
        if card["array_length"] is not None:
            expr = _length_rule(
                param, card["array_length"], card["array_length_type"]
            )
            if expr:
                rules.append(Rule(
                    rule_id="card:%s:array_length" % param,
                    kind="card", source=source, expr=expr,
                    description=card["array_length_src"],
                    param=param, attr="array_length",
                    relation_params=[param],
                    change_target="length", card_type=atk_type,
                ))
        if card["allowed_range_value"] is not None:
            expr = _range_rule(
                param, card["allowed_range_value"], card["allowed_range_type"]
            )
            if expr:
                rules.append(Rule(
                    rule_id="card:%s:allowed_range_value" % param,
                    kind="card", source=source, expr=expr,
                    description=card["allowed_range_src"],
                    param=param, attr="allowed_range_value",
                    relation_params=[param],
                    change_target="value", card_type=atk_type,
                ))
        description = card.get("description", "")
        if _must_be_null(description):
            rules.append(Rule(
                rule_id="card:%s:presence" % param,
                kind="card", source=source, expr="%s is None" % param,
                description="parameter only accepts nullptr: %s" % description[:120],
                param=param, attr="is_optional",
                relation_params=[param],
                change_target="presence", card_type=atk_type,
            ))
        elif card["is_optional"] is False:
            rules.append(Rule(
                rule_id="card:%s:presence" % param,
                kind="card", source=source, expr="%s is not None" % param,
                description="required parameter must be present",
                param=param, attr="is_optional",
                relation_params=[param],
                change_target="presence", card_type=atk_type,
            ))
    return rules


# ---------------------------------------------------------------------------
# expression rules
# ---------------------------------------------------------------------------


def build_expr_rules(effective: OperatorRule) -> List[Rule]:
    """Collect ``constraints_in_parameters`` entries as rules (duplicates merged)."""
    items = getattr(effective, "constraints_in_parameters", None) or []
    if not isinstance(items, list):
        items = []
    groups: Dict[Tuple[str, Tuple[str, ...]], List[Any]] = {}
    order: List[Tuple[str, Tuple[str, ...]]] = []
    for item in items:
        expr = getattr(item, "expr", "")
        if not isinstance(expr, str) or not expr.strip():
            continue
        relation_params = [
            str(name) for name in (getattr(item, "relation_params", None) or [])
        ]
        key = (" ".join(expr.split()), tuple(relation_params))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(item)

    rules: List[Rule] = []
    used_ids = set()
    for index, key in enumerate(order, start=1):
        group = groups[key]
        first = group[0]
        raw_id = getattr(first, "id", None) or "R%03d" % index
        rule_id = "expr:%s" % raw_id
        while rule_id in used_ids:
            rule_id += "_%d" % index
        used_ids.add(rule_id)
        rules.append(Rule(
            rule_id=rule_id,
            kind="expr",
            source="constraints_in_parameters",
            expr=first.expr,
            description=getattr(first, "src_text", "") or "",
            constraint_ids=[
                getattr(item, "id", None) or "" for item in group
            ],
            relation_params=list(key[1]),
            change_target="",
        ))
    return rules


def collect_rules(constraints: Dict[str, Any], platform: str):
    """Return ``(operator_name, cards, rules)`` for the selected platform."""
    effective = build_platform_view(constraints, platform)
    cards = collect_cards(effective)
    rules = build_card_rules(cards) + build_expr_rules(effective)
    # make rule ids unique even if a card and an expr share an id
    used = set()
    for rule in rules:
        base = rule.rule_id
        suffix = 1
        while rule.rule_id in used:
            rule.rule_id = "%s_%d" % (base, suffix)
            suffix += 1
        used.add(rule.rule_id)
    all_params = set(cards)
    for rule in rules:
        all_params.update(rule.relation_params)
    return str(getattr(effective, "operator_name", "")), cards, rules, sorted(all_params)
