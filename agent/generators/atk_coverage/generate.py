"""生成：自建参数域、按规则建 shape、造初值、计划钉、逐槽位求解与补位、编排入口。"""

from __future__ import annotations

import ast
import copy
import functools
import math
import random
import time
from pathlib import Path

from typing import Any, Dict, Iterable, List, Optional, Tuple
from types import SimpleNamespace

from agent.generators.common_model_definition import InterParamConstraint
from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.data_definition.constants import DataMatchMap, ParamModelConfig, GlobalConfig
from agent.generators.operator_param_combine.generate_combination_input.combination_constraint_generate import (
    CombinationConstraintGenerate,
)
from agent.generators.operator_param_models.batch_case_generate import OperatorCaseGenerator
from agent.generators.operator_param_models.case_generate import CaseGenerate
from agent.generators.data_definition.param_models_def import RunPlatform
from agent.generators.operator_handle_main import _build_constraint_data, _resolve_operator_name

from .common import (
    _as_list,
    build_subject_index,
    constraint_exprs,
    load_spec,
    INT_DTYPES,
    is_float_dtype,
    ATK_COVERAGE_SHAPE_DIM_CAP,
    BYTE_LIMIT,
    ELEMENT_LIMIT,
    LIST_ELEMENT_LIMIT,
    axis_constraint_allows,
    clip_range_values,
    declared_bounds,
    derive_seed,
    dtype_bytes,
    BOOL_DTYPES,
    FLOAT_DTYPES,
    UNSIGNED_INT_DTYPES,
    flatten_inputs,
    normalize_dtype,
    byte_limit_bytes,
    case_tensor_bytes,
    extract_static_axis_constraints,
)
from .plan import SlotPlan

# ---- 自建参数域 ----
TENSOR_TYPES = set(ParamModelConfig.TENSOR_ATK_TYPE)
LIST_TENSOR_TYPES = {"tensors"}
LIST_ATK_TYPES = set(ParamModelConfig.LIST_ATK_TYPE)
# 与 z3_expression_solver_utils.MAX_STATIC_UNROLL 对齐：表达式推导出的长度上界不超过 128。
_MAX_EXPR_DERIVED_LENGTH = 128


def _warn(message: str, *args) -> None:
    """写一条 warning；日志未初始化/写失败都不影响主流程。"""
    try:
        from agent.generators.common_utils.logger_util import LazyLogger

        LazyLogger().warning(message, *args)
    except Exception:  # noqa: BLE001
        pass


def _get_attr(name: str, attrs: Any, field: str) -> Any:
    return _get_attr_typed(name, attrs, field)[0]


_ATTR_READ_FAILURES: List[Dict[str, str]] = []


def _get_attr_typed(name: str, attrs: Any, field: str):
    """返回 (value, value_type)；取不到时 (None, None) 并记进 _ATTR_READ_FAILURES。

    读取失败由 build_rule_model 收进 build_warnings，写进生成报告。
    """
    try:
        return DataHandleUtil.get_relevant_attribute_value(name, getattr(attrs, field), field)
    except Exception as exc:  # noqa: BLE001
        _ATTR_READ_FAILURES.append({"stage": "attr_read", "param": name, "field": field,
                                    "error": f"{type(exc).__name__}: {exc}"})
        return None, None


def _drain_attr_failures(warnings: Optional[List[Dict[str, Any]]]) -> None:
    if not _ATTR_READ_FAILURES:
        return
    if warnings is not None:
        seen = {(w.get("param"), w.get("field"), w.get("error")) for w in warnings}
        for item in _ATTR_READ_FAILURES:
            key = (item.get("param"), item.get("field"), item.get("error"))
            if key in seen:
                continue
            seen.add(key)
            warnings.append(item)
    _ATTR_READ_FAILURES.clear()


def _iter_params(effective):
    """inputs 在前、outputs 在后，按声明顺序。"""
    out = []
    for origin, section in (("input", getattr(effective, "inputs", None) or {}),
                            ("output", getattr(effective, "outputs", None) or {})):
        for name, attrs in section.items():
            if attrs is None or not hasattr(attrs, "type"):
                continue
            out.append((name, attrs))
    return out


def _param_type(attrs: Any) -> str:
    try:
        type_ori = attrs.type
        if hasattr(type_ori, "value"):
            type_ori = type_ori.value
    except Exception:  # noqa: BLE001
        type_ori = None
    return DataMatchMap.ACL_TYPE_TRANSFER_ATK_MAP.get(type_ori, "attr") or "attr"


def ensure_support_constraints(effective, warnings: Optional[List[Dict[str, Any]]] = None) -> None:
    """补回 dtype/format 支持关系约束（不经 CombinationInputGenerate 就要自己做）。"""
    constraints = getattr(effective, "constraints_in_parameters", None)
    if constraints is None:
        constraints = []
        effective.constraints_in_parameters = constraints
    existing = {getattr(c, "expr", None) for c in constraints}
    try:
        gen = CombinationConstraintGenerate(effective)
    except Exception as exc:  # noqa: BLE001
        if warnings is not None:
            warnings.append({"stage": "support_constraints_init",
                             "error": f"{type(exc).__name__}: {exc}"})
        return
    for method, expr_type in (
        ("solve_dtype_support_description", "type_dependency"),
        ("solve_format_support_map", "format_equality"),
    ):
        try:
            expr, params = getattr(gen, method)()
        except Exception as exc:  # noqa: BLE001
            if warnings is not None:
                warnings.append({"stage": f"support_constraints_{method}",
                                 "error": f"{type(exc).__name__}: {exc}"})
            continue
        if expr and expr not in existing:
            constraints.append(InterParamConstraint(
                expr_type=expr_type, expr=expr,
                relation_params=list(dict.fromkeys(params or []))))
            existing.add(expr)


def _range_profiles_for_dtype(atk_type: str, dtype: str, low=None, high=None) -> List[Any]:
    """dtype 对应的默认取值模型集合。"""
    if low is None and high is None:
        int_profiles = ParamModelConfig.INT_TENSOR_DATA_PROFILE
        float_profiles = ParamModelConfig.FLOAT_TENSOR_DATA_PROFILE
    elif low > 0:
        int_profiles = ParamModelConfig.INT_POS_DATA_PROFILE
        float_profiles = ParamModelConfig.FLOAT_POS_TENSOR_DATA_PROFILE
    elif high < 0:
        int_profiles = ParamModelConfig.INT_NEG_DATA_PROFILE
        float_profiles = ParamModelConfig.FLOAT_NEG_TENSOR_DATA_PROFILE
    else:
        int_profiles = ParamModelConfig.INT_TENSOR_DATA_PROFILE
        float_profiles = ParamModelConfig.FLOAT_TENSOR_DATA_PROFILE
    dtype_value = DataHandleUtil.data_dtype_map(atk_type, dtype)
    if dtype_value is None:
        return [None]
    if dtype_value in ParamModelConfig.FLOAT_DTYPE:
        return list(float_profiles)
    if dtype_value in ParamModelConfig.INT_DTYPE:
        return list(int_profiles)
    if dtype_value in ParamModelConfig.BOOL_DTYPE:
        return list(ParamModelConfig.BOOL_DATA_PROFILE)
    return [None]


def _range_value_property_by_dtype(name: str, attrs: Any, atk_type: str, dtype: str) -> List[Any]:
    """单 dtype 的 range_value 域：allowed_range_value 枚举/区间 → 默认取值模型。

    不含后面的符号化收敛和去重。
    """
    default = _range_profiles_for_dtype(atk_type, dtype)
    allowed_values, value_type = _get_attr_typed(name, attrs, "allowed_range_value")
    if allowed_values is None or len(allowed_values) == 0:
        dtype_value = DataHandleUtil.data_dtype_map(atk_type, dtype)
        if dtype_value in ParamModelConfig.STRING_DTYPE:
            return ["None"]
        return default
    if value_type == "enum":
        return list(allowed_values)
    from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor

    valid: List[Any] = []
    for item in allowed_values:
        if isinstance(item, list):
            boundary = DataHandleUtil.get_range_data_boundary(dtype, data_type=atk_type, range_data=item)
            if boundary is None:
                continue
            low, high = item[0], item[1]
            # 小跨度整型区间物化为枚举值，保留区间语义
            inner_dtype = DataMatchMap.ACL_DTYPE_TRANSFER_SCALAR_MAP.get(dtype)
            if (inner_dtype in ParamModelConfig.INT_DTYPE and isinstance(low, int)
                    and isinstance(high, int)
                    and 0 <= high - low <= ParamModelConfig._SMALL_RANGE_ENUM_MAX_SPAN):
                valid.extend(range(low, high + 1))
                continue
            valid.extend(_range_profiles_for_dtype(atk_type, dtype, low=low, high=high))
        elif isinstance(item, str) and ExpressionPreprocessor.validate_expression_without_bool(str(item)):
            valid.append(item)
        elif isinstance(item, (int, float, bool)):
            valid.append(item)
    return valid


def _is_non_tensor_int_symbolic(atk_type: str, values: List[Any]) -> bool:
    """非 tensor 的整型标量若拿到的是通用数值模型名，换成 SHAPE_DIM_VALUES。"""
    if atk_type in TENSOR_TYPES:
        return False
    return bool(values) and all(v in ParamModelConfig.INT_TENSOR_DATA_PROFILE for v in values)


def _range_value_property(name: str, attrs: Any, atk_type: str, dtypes: List[str]) -> List[Any]:
    """range_value 域：dtype 并集 → 符号化收敛 → 可哈希去重。"""
    total: List[Any] = []
    for dtype in dtypes:
        total.extend(_range_value_property_by_dtype(name, attrs, atk_type, dtype) or [])
    if total and _is_non_tensor_int_symbolic(atk_type, total):
        return list(ParamModelConfig.SHAPE_DIM_VALUES)
    seen = set()
    deduped: List[Any] = []
    for item in total:
        key = item
        if isinstance(item, list):
            candidate = tuple(item)
            try:
                hash(candidate)
                key = candidate
            except TypeError:
                key = None
        if key is None or key not in seen:
            if key is not None:
                seen.add(key)
            deduped.append(item)
    return deduped


def _declared_length_values(length_raw: Any) -> List[int]:
    """array_length 声明 → 长度域（[lo, hi] 取两端+中点，int 原值）。"""
    values = set()
    for item in _as_list(length_raw):
        if isinstance(item, list):
            if len(item) < 2:
                continue
            values.add(item[0])
            values.add(item[1])
            values.add((item[0] + item[1]) // 2)
        elif isinstance(item, int) and not isinstance(item, bool):
            values.add(item)
    return sorted(v for v in values if isinstance(v, int) and not isinstance(v, bool) and v >= 1)


def _length_values_from_exprs(name: str, exprs) -> List[int]:
    """从约束原文推导列表长度候选：len(x) == N、len(x) in [...]、x.length == N 及范围。"""
    import re

    escaped = re.escape(name)
    values: List[int] = []
    lower, upper = 1, None
    for expr in exprs:
        for match in re.finditer(r"len\s*\(\s*" + escaped + r"\s*\)\s*==\s*(\d+)", expr):
            values.append(int(match.group(1)))
        for match in re.finditer(r"len\s*\(\s*" + escaped + r"\s*\)\s*in\s*\[([^\]]*)\]", expr):
            values.extend(int(v) for v in re.findall(r"\d+", match.group(1)))
        for match in re.finditer(r"\b" + escaped + r"\.length\s*==\s*(\d+)", expr):
            values.append(int(match.group(1)))
        for match in re.finditer(
                r"(?:len\s*\(\s*" + escaped + r"\s*\)|\b" + escaped + r"\.length\s*)"
                r"(<=|<|>=|>)\s*(\d+)", expr):
            op, raw = match.group(1), int(match.group(2))
            if op in ("<=", "<"):
                bound = raw if op == "<=" else raw - 1
                upper = bound if upper is None else min(upper, bound)
            else:
                bound = raw if op == ">=" else raw + 1
                lower = max(lower, bound)
    if values:
        return sorted({v for v in values if v >= 1})
    if upper is not None and upper >= lower:
        hi = min(upper, _MAX_EXPR_DERIVED_LENGTH)
        return list(range(max(1, lower), hi + 1))
    return []


def apply_length_domain_fallback(effective, model, subjects, spec=None) -> List[Dict[str, Any]]:
    """模型 length 域为空时补域：约束提取 → 规则默认（规则 14 的 8 个长度桶）→ 项目默认 1。

    ``build_rule_model`` 里必须在 ``check_constraint_expr`` 之前调用（否则 ``len(x)`` 改写成
    ``x.length`` 后因列不存在而被丢弃）。返回补域记录（供 plan.notes 落盘）。
    """
    params = (model or {}).get("parameters") or {}
    if not params or subjects is None:
        return []
    if spec is None:
        spec = load_spec()
    fallbacks: List[Dict[str, Any]] = []
    try:
        buckets = list(spec.rule("tensorlist_length.v1").buckets or ())
    except Exception:  # noqa: BLE001
        buckets = []
    exprs = constraint_exprs(effective)
    # 覆盖 tensors/scalars/attrs 三类列表参数，否则如 aclnnExpand.size(attrs, len(size)==3)
    # 的长度域仍为空。
    list_params = [p for p in subjects.params.values() if p.atk_type in LIST_ATK_TYPES]
    for param in list_params:
        container = params.get(param.name)
        if not isinstance(container, dict) or container.get("length"):
            continue
        values = _length_values_from_exprs(param.name, exprs)
        source = "constraints"
        if not values and buckets:
            # 未声明长度的 list(Tensor) 按规则 14 的 8 个长度桶取桶中点，不夹到项目候选
            # 上限 length_candidate_max()（默认 8）。
            values = sorted({(int(lo) + int(hi)) // 2 for lo, hi in buckets if int(lo) <= int(hi)})
            source = "rule_default"
            if param.atk_type not in LIST_TENSOR_TYPES:
                # 非张量列表（attrs/scalars）仍夹到项目候选上限
                try:
                    from agent.generators.data_definition.constants import length_candidate_max

                    bound = int(length_candidate_max())
                except Exception:  # noqa: BLE001
                    bound = 0
                if bound > 0 and any(v > bound for v in values):
                    values = list(range(1, bound + 1))
                    source = "rule_default_clamped_to_project_bound"
        if not values:
            values = [1]
            source = "project_default"
        container["length"] = values
        fallbacks.append({"param": param.name, "atk_type": param.atk_type,
                          "source": source, "values": values})
    return fallbacks


def _build_parameter_domains(effective) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """从 effective 组装 model.parameters（dtype/range_value/dimension/format/length/is_present）。"""
    parameters: Dict[str, Dict[str, Any]] = {}
    param_types: Dict[str, str] = {}
    for name, attrs in _iter_params(effective):
        atk_type = _param_type(attrs)
        dtype_raw = _get_attr(name, attrs, "dtype")
        dtypes = [str(d) for d in _as_list(dtype_raw) if d is not None]
        dtypes = [d for d in dtypes if d not in ParamModelConfig.UNSUPPORT_DTYPE]
        if not dtypes:
            dtypes = list(ParamModelConfig.DEFAULT_PARAM_DTYPE_SET)
        range_values = _range_value_property(name, attrs, atk_type, dtypes)
        if range_values and all(v is None for v in range_values):
            # 取值域只有 None 的参数不进 model（也不进用例）
            continue
        entry: Dict[str, Any] = {"dtype": dtypes, "range_value": range_values}
        if atk_type in TENSOR_TYPES:
            dim_raw = _get_attr(name, attrs, "dimensions")
            dims = [int(d) for d in _as_list(dim_raw) if isinstance(d, int)]
            if not dims:
                dims = list(ParamModelConfig.DEFAULT_TENSOR_SHAPE_SET)
            entry["dimension"] = dims
            fmt_raw = _get_attr(name, attrs, "format")
            fmts = [str(f) for f in _as_list(fmt_raw) if isinstance(f, str)]
            if fmts:
                entry["format"] = fmts
            entry["shape_property"] = list(ParamModelConfig.DIM_VALUE_PROFILE_LIST)
        if atk_type in LIST_ATK_TYPES:
            # tensors/scalars/attrs 都读 array_length（如 Resize.scales 的 [[4,4]]）
            length_raw = _get_attr(name, attrs, "array_length")
            lengths = _declared_length_values(length_raw)
            if lengths:
                entry["length"] = lengths
        optional_raw, _ = _get_attr_typed(name, attrs, "is_optional")
        entry["is_present"] = [True, False] if bool(optional_raw) else [True]
        # 缺的列给空域
        for _k in ("range_value", "length", "dimension", "shape_property", "format"):
            entry.setdefault(_k, [])
        parameters[name] = entry
        param_types[name] = atk_type
    return parameters, param_types


def _build_combination_constraints(cgen, parameters, param_types,
                                   warnings: Optional[List[Dict[str, Any]]] = None) -> List[str]:
    """组合阶段约束：先 dtype↔range_value 的 type_dependency，再 check_constraint_expr（含 support 约束）。"""
    constraints: List[str] = []
    try:
        for name, entry in parameters.items():
            rv = entry.get("range_value")
            if not rv:
                continue
            try:
                expr = cgen.get_param_range_value_expr(
                    param_name=name, param_type=param_types[name],
                    dtype_list=entry.get("dtype") or [], range_value_profile=rv)
            except Exception as exc:  # noqa: BLE001
                expr = None
                _warn("route B range expr build failed for %s: %s", name, exc)
                if warnings is not None:
                    warnings.append({"stage": "range_expr", "param": name,
                                     "error": f"{type(exc).__name__}: {exc}"})
            if expr and expr not in constraints:
                constraints.append(expr)
    except Exception as exc:  # noqa: BLE001
        _warn("route B range expr loop failed: %s", exc)
        if warnings is not None:
            warnings.append({"stage": "range_expr_loop",
                             "error": f"{type(exc).__name__}: {exc}"})
    try:
        checked = list(cgen.check_constraint_expr(
            parameters=parameters, param_type_dict=param_types) or [])
    except Exception as exc:  # noqa: BLE001
        checked = []
        _warn("route B check_constraint_expr failed: %s", exc)
        if warnings is not None:
            warnings.append({"stage": "check_constraint_expr",
                             "error": f"{type(exc).__name__}: {exc}"})
    for expr in checked:
        if expr not in constraints:
            constraints.append(expr)
    return constraints


def _rank_pin(left, right):
    """从 `len(X.shape) == k` / `X.shape == [常量, ...]` / `X.dimension == k` 取出 (参数, 维度数)。"""
    def _is_len_shape(node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "len" and len(node.args) == 1
                and isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "shape"
                and isinstance(node.args[0].value, ast.Name))

    def _const_int(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int) \
                and not isinstance(node.value, bool):
            return node.value
        return None

    for a, b in ((left, right), (right, left)):
        if _is_len_shape(a):
            k = _const_int(b)
            if k is not None:
                return a.args[0].value.id, k
        if isinstance(a, ast.Attribute) and isinstance(a.value, ast.Name):
            if a.attr == "dimension":
                k = _const_int(b)
                if k is not None:
                    return a.value.id, k
            elif a.attr == "shape" and isinstance(b, ast.List) and b.elts \
                    and all(_const_int(e) is not None for e in b.elts):
                return a.value.id, len(b.elts)
    return None


def _conj_rank_pins(node) -> Optional[Dict[str, set]]:
    """这一支表达式里"必然成立"的维度数钉死：{参数: 可行维度数集合}。

    只认两种结构：合取（各子句都要成立 → 同一参数取交集）和条件表达式（两个分支都钉死
    同一参数 → 取并集）。只在一个分支里出现的等式不算（另一支可能取别的值），`or`、量词、
    函数调用里的一律不算。返回 None 表示这一支自相矛盾（交集为空）。
    """
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        out: Dict[str, set] = {}
        for value in node.values:
            sub = _conj_rank_pins(value)
            if sub is None:
                return None
            for name, ranks in sub.items():
                if name in out:
                    inter = out[name] & ranks
                    if not inter:
                        return None
                    out[name] = inter
                else:
                    out[name] = set(ranks)
        return out
    if isinstance(node, ast.IfExp):
        a = _conj_rank_pins(node.body)
        b = _conj_rank_pins(node.orelse)
        if a is None:
            return b
        if b is None:
            return a
        return {name: a[name] | b[name] for name in set(a) & set(b)}
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
        pin = _rank_pin(node.left, node.comparators[0])
        return {pin[0]: {pin[1]}} if pin else {}
    return {}


def _forced_rank_pins(expr: str) -> Optional[Dict[str, set]]:
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return {}
    return _conj_rank_pins(tree.body)


def _apply_pinned_dimensions(parameters, effective) -> List[Dict[str, Any]]:
    """把被约束钉死的维度数从模型域里提前收窄。

    只收窄"必然成立"的钉死：多条约束之间取交集，交集为空或与声明域不相交时不收窄，
    留给 Z3 处理并记一笔。
    """
    per_expr: Dict[str, List[set]] = {}
    for expr in constraint_exprs(effective):
        pins = _forced_rank_pins(expr)
        if not pins:
            continue
        for name, ranks in pins.items():
            per_expr.setdefault(name, []).append(ranks)
    notes: List[Dict[str, Any]] = []
    for name, sets in per_expr.items():
        container = parameters.get(name)
        if not isinstance(container, dict) or not isinstance(container.get("dimension"), list):
            continue
        allowed = set(sets[0])
        for ranks in sets[1:]:
            allowed &= ranks
        domain = list(container["dimension"])
        narrowed = [d for d in domain if d in allowed]
        if not narrowed:
            notes.append({"param": name, "pinned": sorted(allowed), "domain": domain,
                          "applied": False, "reason": "钉死集合与声明域不相交"})
            continue
        if len(narrowed) == len(domain):
            continue
        container["dimension"] = narrowed
        notes.append({"param": name, "pinned": sorted(allowed), "domain": narrowed,
                      "applied": True})
    return notes


def build_rule_model(effective, spec=None, fallbacks: Optional[List[Dict[str, Any]]] = None,
                     warnings: Optional[List[Dict[str, Any]]] = None,
                     pins: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """从 effective OperatorRule 自建 model（parameters 域 + constraints）。

    - dtype/dimension/format/length 域取自声明；
    - range_value 域按默认取值模型、枚举、区间重建；
    - 先做等值域传播 + length 回退，再生成组合阶段约束；
    - ``fallbacks`` 非空时追加 length 补域记录。
    """
    parameters, param_types = _build_parameter_domains(effective)
    _drain_attr_failures(warnings)

    try:
        cgen = CombinationConstraintGenerate(effective)
    except Exception as exc:  # noqa: BLE001
        cgen = None
        _warn("route B CombinationConstraintGenerate init failed: %s", exc)
        if warnings is not None:
            warnings.append({"stage": "cgen_init",
                             "error": f"{type(exc).__name__}: {exc}"})

    if cgen is not None:
        try:
            # 等价域传播 + presence 场景屏蔽
            cgen.propagate_constraint_values(parameters, param_types)
        except Exception as exc:  # noqa: BLE001
            _warn("route B propagate_constraint_values failed: %s", exc)
            if warnings is not None:
                warnings.append({"stage": "propagate",
                                 "error": f"{type(exc).__name__}: {exc}"})

    model: Dict[str, Any] = {"parameters": parameters, "constraints": []}
    try:
        subjects = build_subject_index(effective, model)
    except Exception as exc:  # noqa: BLE001
        subjects = None
        _warn("route B build_subject_index failed: %s", exc)
        if warnings is not None:
            warnings.append({"stage": "subject_index",
                             "error": f"{type(exc).__name__}: {exc}"})
    if subjects is not None:
        found = apply_length_domain_fallback(effective, model, subjects, spec=spec)
        if fallbacks is not None:
            fallbacks.extend(found)

    if cgen is not None:
        model["constraints"] = _build_combination_constraints(
            cgen, parameters, param_types, warnings=warnings)
    # 维度数钉死在组合阶段约束生成之后才收窄：组合阶段按声明域判断约束的可行分支，
    # 收窄后的域只给规划器和可行性探测用。放前面会让 check_constraint_expr 把
    # “在收窄域上不可能的分支”整条剔掉，丢掉 equation 与维度数的互斥关系。
    pinned_notes = _apply_pinned_dimensions(parameters, effective)
    if pins is not None:
        pins.extend(pinned_notes)
    return model

# ---- 按规则建 shape ----
def _pick_axis(
    candidates_pref: List[int],
    max_value: int,
    constraint: Dict[str, Any],
    rng: random.Random,
    wide: bool = False,
) -> int:
    def _ok(value: int) -> bool:
        if value < ParamModelConfig.TENSOR_SHAPE_MIN_VALUE:
            return False
        if max_value is not None and value > max_value:
            return False
        return axis_constraint_allows(constraint, value)

    pool = [v for v in candidates_pref if _ok(v)]
    # 优选值范围 [min(优选值), max(优选值)]：唯一率不够时在“优选值范围内”等权取整数，
    # 不超出这个范围（除非轴约束明确要求到范围外）。
    pref_low = min(candidates_pref) if candidates_pref else ParamModelConfig.TENSOR_SHAPE_MIN_VALUE
    pref_high = max(candidates_pref) if candidates_pref else max_value
    if wide:
        high = min(max_value, pref_high)
        low = max(ParamModelConfig.TENSOR_SHAPE_MIN_VALUE, pref_low)
        if high >= low:
            for _ in range(64):
                value = rng.randint(int(low), int(high))
                if axis_constraint_allows(constraint, value):
                    return int(value)
        # 只有约束把可选值逼到优选范围之外时，才退到通用合法范围
        if max_value >= ParamModelConfig.TENSOR_SHAPE_MIN_VALUE:
            for _ in range(16):
                value = rng.randint(ParamModelConfig.TENSOR_SHAPE_MIN_VALUE, int(max_value))
                if axis_constraint_allows(constraint, value):
                    return int(value)
    if pool:
        return int(rng.choice(pool))
    # 没有优选值可用：先在优选值范围内随机找；找不到再退到通用合法范围
    high = min(max_value, pref_high)
    low = max(ParamModelConfig.TENSOR_SHAPE_MIN_VALUE, pref_low)
    if high >= low:
        for _ in range(64):
            value = rng.randint(int(low), int(high))
            if axis_constraint_allows(constraint, value):
                return int(value)
    if max_value >= ParamModelConfig.TENSOR_SHAPE_MIN_VALUE:
        for _ in range(16):
            value = rng.randint(ParamModelConfig.TENSOR_SHAPE_MIN_VALUE, int(max_value))
            if axis_constraint_allows(constraint, value):
                return int(value)
    return int(ParamModelConfig.TENSOR_SHAPE_MIN_VALUE)


def build_shape_by_rule(
    *,
    param_name: str,
    dim_count: Optional[int],
    dtype: Optional[str],
    row_length: Optional[int],
    is_list: bool,
    axis_constraints: Dict[str, Any],
    preferred_values: Iterable[int],
    rng: random.Random,
    wide: bool = False,
) -> List[int]:
    if dim_count is None:
        dim_count = ParamModelConfig.DEFAULT_TENSOR_SHAPE_DIM
    if not isinstance(dim_count, int) or dim_count <= 0:
        return []

    preferred = sorted({
        int(v) for v in preferred_values
        if isinstance(v, (int, float)) and not isinstance(v, bool)
        and int(v) >= ParamModelConfig.TENSOR_SHAPE_MIN_VALUE
    })
    if not preferred:
        preferred = [ParamModelConfig.TENSOR_SHAPE_MIN_VALUE]

    # 元素数 / 列表总元素 / 32 GiB 三道乘积上限
    product_limit = int(ELEMENT_LIMIT)
    if is_list and isinstance(row_length, int) and row_length > 1:
        product_limit = min(product_limit, max(1, int(LIST_ELEMENT_LIMIT) // row_length))
    byte_cap = max(1, int(BYTE_LIMIT) // dtype_bytes(dtype))
    product_limit = min(product_limit, byte_cap)

    shape: List[int] = []
    product = 1
    constraints = axis_constraints.get(param_name) or {}
    for axis in range(dim_count):
        max_value = min(ATK_COVERAGE_SHAPE_DIM_CAP, max(1, product_limit // max(1, product)))
        constraint = constraints.get(axis) or {}
        value = _pick_axis(
            preferred, max_value, constraint, rng, wide=wide)
        shape.append(value)
        product *= value
    return shape

# ---- 取值级子类与生成器入口 ----
class CoverageCaseGenerate(CaseGenerate):
    def __init__(self, *args, slot_plan=None, spec=None, seed: int = 42, **kwargs):
        super().__init__(*args, **kwargs)
        self._slot_plan = slot_plan
        self._spec = spec if spec is not None else getattr(slot_plan, "spec", None)
        self._coverage_rng = random.Random(derive_seed(seed, "coverage_case_generate"))
        self._current_row: Optional[int] = None
        self._current_intent: Dict[str, Any] = {}
        self._current_param_combination: Dict[str, Any] = {}
        # 有限整数标量域的无放回发牌状态：param -> [(low, high), remaining_deck]
        self._unique_int_decks: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    def generate_param_shape(self, param_name, param_shape_dim_count, param_shape_model):
        if self._slot_plan is None or self._current_row is None:
            return super().generate_param_shape(param_name, param_shape_dim_count, param_shape_model)
        info = self._slot_plan.subjects.by_name(param_name)
        if info is None:
            return super().generate_param_shape(param_name, param_shape_dim_count, param_shape_model)
        # 派生张量也按规则建初值，它的最终 shape 由 Z3 按约束改写
        prop = self._current_param_combination.get(param_name)
        dtype = getattr(prop, "dtype", None) if prop is not None else None
        row_length = getattr(prop, "length", None) if prop is not None else None
        if row_length is None:
            row_length = (self._slot_plan.assignments[self._current_row]
                          .get(param_name, {}).get("length"))
        is_list = info.is_list_tensor
        used = self._slot_plan.used_shapes.setdefault(param_name, set())
        shape: List[int] = []
        for _ in range(5):
            shape = build_shape_by_rule(
                param_name=param_name,
                dim_count=param_shape_dim_count,
                dtype=dtype,
                row_length=row_length,
                is_list=is_list,
                axis_constraints=self._slot_plan.axis_constraints,
                preferred_values=self._spec.preferred_axis_values if self._spec else (),
                rng=self._coverage_rng,
            )
            fingerprint = tuple(shape)
            if fingerprint not in used:
                break
        if tuple(shape) in used:
            for _ in range(5):
                shape = build_shape_by_rule(
                    param_name=param_name,
                    dim_count=param_shape_dim_count,
                    dtype=dtype,
                    row_length=row_length,
                    is_list=is_list,
                    axis_constraints=self._slot_plan.axis_constraints,
                    preferred_values=self._spec.preferred_axis_values if self._spec else (),
                    rng=self._coverage_rng,
                    wide=True,
                )
                if tuple(shape) not in used:
                    break
        used.add(tuple(shape))
        return shape

    # ------------------------------------------------------------------
    def _declared_bounds(self, param_name: str):
        """该参数声明区间的并集外沿；没有声明区间返回 None。"""
        if self._slot_plan is None:
            return None
        info = self._slot_plan.subjects.by_name(param_name)
        if info is None:
            return None
        return declared_bounds(info.allowed_type, info.allowed_values)

    def generate_param_range(self, param_name, param_range_model, data_dtype, data_size=None,
                             param_type=None, is_generate_real_data=False):
        intent = self._current_intent or {}
        # ---- 规则 12：分布档 ----
        if (self._spec is not None and intent.get("distribution")
                and param_type in ParamModelConfig.TENSOR_ATK_TYPE
                and param_name in (intent.get("float_params") or ())
                and is_float_dtype(data_dtype)):
            try:
                rule = self._spec.rule("range_distribution.v1")
                definition = (rule.distributions or {}).get(intent["distribution"]) or {}
                data = copy.deepcopy(definition.get("range_values"))
                if data is not None:
                    clipped = clip_range_values(data, self._declared_bounds(param_name))
                    if clipped is not None:
                        return clipped
            except Exception as exc:  # noqa: BLE001
                self.logger_debug_fallback(exc)
        data = super().generate_param_range(param_name, param_range_model, data_dtype, data_size,
                                            param_type=param_type,
                                            is_generate_real_data=is_generate_real_data)
        # ---- 规则 10：连续域标量落值（按 dtype 取整、与声明区间取交） ----
        if self._slot_plan is not None and param_type in ParamModelConfig.SCALAR_ATK_TYPE:
            info = self._slot_plan.subjects.by_name(param_name)
            if info is not None and info.is_numeric_scalar and info.allowed_type != "enum":
                if not self._has_range_anchor(param_name):
                    # 规则 10 的"唯一率"模式：无逐槽锚定时按声明区间随机落值（不再沿用
                    # profile 名给出的 1.0 / 1.23E-40 之类重复常量）
                    sampled = self._sample_unique_scalar(param_name, data_dtype)
                    if sampled is not None:
                        return sampled
                materialized = self._materialize_scalar(param_name, data, data_dtype)
                if materialized is not None:
                    return materialized
        return data

    def _has_range_anchor(self, param_name: str) -> bool:
        row = self._current_row
        if row is None or self._slot_plan is None:
            return False
        return "range_value" in (self._slot_plan.assignments[row].get(param_name) or {})

    def _sample_unique_scalar(self, param_name: str, dtype: Any):
        bounds = self._declared_bounds(param_name)
        is_int = str(dtype or "").lower() in INT_DTYPES
        if not bounds:
            if is_int:
                # 没有声明区间的整数标量按 dtype 全范围取
                dtype_spec = DataMatchMap.DTYPE_SPECS.get(str(dtype or "").lower())
                if not dtype_spec or dtype_spec[0] is None or dtype_spec[1] is None:
                    return None
                low, high = int(dtype_spec[0]), int(dtype_spec[1])
            else:
                # 声明区间缺省（allowed_range_value.value=[]）：float/double 取 (0,1) 连续值，
                # 避免 profile 常量（1.0 / 1.23E-40）让唯一率掉到 0.5
                low, high = 0.0, 1.0
        else:
            low, high = float(bounds[0]), float(bounds[1])
        if low > high:
            return None
        if is_int:
            low_i, high_i = math.ceil(low), math.floor(high)
            if low_i > high_i:
                return None
            total = high_i - low_i + 1
            if total <= 4096:
                state = self._unique_int_decks.get(param_name)
                if state is None or state[0] != (low_i, high_i):
                    remaining = list(range(low_i, high_i + 1))
                    self._coverage_rng.shuffle(remaining)
                    state = [(low_i, high_i), remaining]
                    self._unique_int_decks[param_name] = state
                remaining = state[1]
                if not remaining:
                    # 点数少于 N：只能开启下一轮；规则 10 会按实际唯一点数如实记 GAP。
                    remaining = list(range(low_i, high_i + 1))
                    self._coverage_rng.shuffle(remaining)
                    state[1] = remaining
                return remaining.pop()
            return self._coverage_rng.randint(low_i, high_i)
        if low == high:
            return None
        return round(self._coverage_rng.uniform(low, high), 12)

    def logger_debug_fallback(self, exc: Exception) -> None:
        try:
            from agent.generators.common_utils.logger_util import LazyLogger

            LazyLogger().debug("coverage param range fallback: %s", exc)
        except Exception:  # noqa: BLE001
            pass

    def _materialize_scalar(self, param_name: str, data: Any, dtype: Any):
        bounds = self._declared_bounds(param_name)
        dtype_norm = str(dtype or "").lower()
        is_int = dtype_norm in INT_DTYPES
        try:
            if isinstance(data, dict) and data.get("name") == "nd":
                mean_pair = data.get("mean") or [-1, 1]
                std_pair = data.get("std") or [1, 1]
                lo, hi = self._pair_bounds(mean_pair)
                if bounds:
                    lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
                if lo > hi:
                    return None
                mean = self._coverage_rng.uniform(lo, hi)
                s_lo, s_hi = self._pair_bounds(std_pair)
                std = self._coverage_rng.uniform(min(s_lo, s_hi), max(s_lo, s_hi))
                if std <= 0:
                    return None
                value = self._coverage_rng.gauss(mean, std)
                if bounds:
                    value = min(max(value, bounds[0]), bounds[1])
                return int(round(value)) if is_int else round(value, 6)
            if isinstance(data, (list, tuple)) and len(data) == 2 and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) for v in data):
                lo, hi = sorted((float(data[0]), float(data[1])))
                if bounds:
                    lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
                if lo > hi:
                    return None
                if is_int:
                    low_i, high_i = math.ceil(lo), math.floor(hi)
                    if low_i > high_i:
                        return None
                    return self._coverage_rng.randint(low_i, high_i)
                return round(self._coverage_rng.uniform(lo, hi), 6)
        except Exception as exc:  # noqa: BLE001
            self.logger_debug_fallback(exc)
        return None

    @staticmethod
    def _pair_bounds(pair: Any):
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in pair):
            lo, hi = sorted((float(pair[0]), float(pair[1])))
            return lo, hi
        if isinstance(pair, (int, float)) and not isinstance(pair, bool):
            return float(pair), float(pair)
        return -1.0, 1.0


class CoverageOperatorCaseGenerator(OperatorCaseGenerator):
    def __init__(self, slot_plan, spec=None, seed: int = 42):
        self._slot_plan = slot_plan
        self._spec = spec if spec is not None else getattr(slot_plan, "spec", None)
        self.CASE_GENERATE_CLS = functools.partial(
            CoverageCaseGenerate, slot_plan=slot_plan, spec=self._spec, seed=seed)

    def correct_case(self, case, operator_rule_instance, param_domain_data,
                     param_combinations=None, dump_case=False, dim_axes_scene=None):
        from agent.generators.data_definition.constants import GlobalConfig
        from agent.generators.param_constraint_solve import param_constraint_utils as _pcu

        rule = operator_rule_instance
        # 覆盖规则路径的单维上限是 262145（39 个优选轴值里最大的）；不加 --atk-coverage 时仍是 65535
        previous = GlobalConfig.ATK_COVERAGE_SHAPE_DIM_CAP
        previous_record = GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES
        GlobalConfig.ATK_COVERAGE_SHAPE_DIM_CAP = ATK_COVERAGE_SHAPE_DIM_CAP
        GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES = True
        _pcu.LAST_CONSTRAINT_CONVERSION_FAILURES.clear()
        try:
            result = super().correct_case(case, rule, param_domain_data, param_combinations,
                                          dump_case, dim_axes_scene)
            self._record_conversion_failures(_pcu)
            return result
        finally:
            GlobalConfig.ATK_COVERAGE_SHAPE_DIM_CAP = previous
            GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES = previous_record

    def _record_conversion_failures(self, pcu) -> None:
        """把 Z3 约束转换失败（fail-closed）的原因聚合进 slot_plan → 生成报告。"""
        try:
            failures = getattr(pcu, "LAST_CONSTRAINT_CONVERSION_FAILURES", None) or []
            if not failures or self._slot_plan is None:
                return
            agg = getattr(self._slot_plan, "constraint_conversion_failures", None)
            if agg is None:
                agg = {}
                self._slot_plan.constraint_conversion_failures = agg
            for item in list(failures):
                key = (str(item.get("error") or ""), str(item.get("name") or ""),
                       str(item.get("expr") or "")[:500])
                agg[key] = agg.get(key, 0) + 1
        except Exception:  # noqa: BLE001 - 记录失败不影响生成
            pass


# ---- 逐槽位生成 ----
def _case_dtype(raw: Any, atk_type: str) -> str:
    if isinstance(raw, str):
        return normalize_dtype(raw, atk_type)
    return str(raw)


def _pick_domain_initial(plan, slot: int, name: str, column: str,
                         min_value: Optional[float] = None):
    """无配额锚定的参数（如 aclIntArray repeats）从模型域取一个确定性初值。

    ``correct_case`` 要求初值非 None 才写回 Z3 解出的值（否则 aclIntArray 的 range_values
    保持 null）。按 (seed, column, slot, name) 派生独立 rng，避免扰动 shape 生成用的 cg RNG 序列。
    """
    params = (getattr(plan, "model", None) or {}).get("parameters") or {}
    domain = (params.get(name) or {}).get(column)
    if not isinstance(domain, list) or not domain:
        return None
    if min_value is not None:
        filtered = [v for v in domain
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                    and v >= min_value]
        if filtered:
            domain = filtered
    rng = random.Random(derive_seed(int(getattr(plan, "seed", 42)), "attr_initial", column, slot, name))
    return rng.choice(domain)


def _list_length_lower_bound(plan, slot: int, name: str) -> int:
    """从 ``len(name) >= len(other.shape)`` 这类硬约束给列表长度初值算一个下界。

    例：Repeat 的 ``len(repeats) >= len(self.shape)``。
    """
    import re

    rule = getattr(plan, "rule", None)
    exprs = constraint_exprs(rule)
    pattern = re.compile(
        r"\blen\(\s*" + re.escape(name) + r"\s*\)\s*>=\s*len\(\s*(\w+)\.shape\s*\)")
    bound = 0
    for expr in exprs:
        for match in pattern.finditer(expr):
            other = match.group(1)
            dim = (plan.assignments[slot].get(other) or {}).get("dimension")
            if isinstance(dim, int) and not isinstance(dim, bool) and dim > bound:
                bound = dim
    return bound


def _pick_tensor_range_profile(plan, slot: int, name: str, atk_type: str, dtype: Any):
    """给张量挑一个「dtype 适用 且 在模型 range_value 域内」的取值模型名（独立 RNG）。

    模型域是各 dtype 的并集（混有 Max/Min、True/False、None 和浮点 profile 名），不能直接
    ``choice``；按 ``_range_profiles_for_dtype`` 过滤后再取，既尊重域裁剪（allowed_range_value）
    也避免把 bool/None 当成整数张量的范围。
    """
    params = (getattr(plan, "model", None) or {}).get("parameters") or {}
    domain = list((params.get(name) or {}).get("range_value") or [])
    if not domain:
        return None
    dtype_text = str(dtype or "")
    valid = _range_profiles_for_dtype(atk_type, dtype_text)
    if all(v is None for v in valid):
        # data_dtype_map 对个别小写 dtype（int16/uint16/uint32/fp16）缺映射会给出 [None]，
        # 这里按归一 dtype 的类别兜底回 profile 清单（仍然是“域内交集”优先）。
        norm = dtype_text.lower()
        if norm in INT_DTYPES:
            valid = list(ParamModelConfig.INT_TENSOR_DATA_PROFILE)
        elif norm in FLOAT_DTYPES:
            valid = list(ParamModelConfig.FLOAT_TENSOR_DATA_PROFILE)
        elif norm in BOOL_DTYPES:
            valid = list(ParamModelConfig.BOOL_DATA_PROFILE)
    valid = [v for v in valid if v is not None]
    candidates = [v for v in domain
                  if any(type(v) is type(profile) and v == profile for profile in valid)]
    if not candidates:
        # 域里没有 dtype 可用的 profile（例如张量域只给字面枚举）：按枚举值原样透传——
        # generate_param_range 对非 profile 值不改写，数字/字符串直接作为 range_values。
        candidates = [v for v in domain if v is not None and not isinstance(v, bool)]
    if dtype_text.lower() in UNSIGNED_INT_DTYPES:
        # 无符号整数没有负数语义：Neg/Min 裁回 uint8 都变成 0（一半样本是 0）。
        # 排除 Neg、Min，保留 Zero（仍需要 0 值样本）；其余 Pos/One/Max 不动。
        unsigned_candidates = [v for v in candidates if v not in ("Neg", "Min")]
        if unsigned_candidates:
            candidates = unsigned_candidates
    if not candidates:
        candidates = [v for v in domain if v is not None]
    if not candidates:
        return None
    rng = random.Random(derive_seed(int(getattr(plan, "seed", 42)),
                                    "tensor_range_profile", slot, name))
    return rng.choice(candidates)


def _make_inputs(slot: int, plan, cg, param_order) -> List[Any]:
    from agent.generators.atk_common_utils.case_config import InputCaseConfig

    asg_all = plan.assignments[slot]
    # 先给 generate_param_shape 提供 prop.dtype / prop.length
    props = {}
    for name in param_order:
        asg = asg_all.get(name) or {}
        info = plan.subjects.by_name(name)
        raw_dtype = asg.get("dtype")
        if raw_dtype is None and info is not None and info.dtype_values:
            raw_dtype = info.dtype_values[0]
        atk_type = info.atk_type if info is not None else "attr"
        dtype = _case_dtype(raw_dtype, atk_type)
        length = asg.get("length")
        if length is None and atk_type in LIST_ATK_TYPES and atk_type not in LIST_TENSOR_TYPES:
            # aclIntArray/aclScalarList 等列表型非 tensor 参数：length 域来自模型（如 repeats [1,4,8]）
            length = _pick_domain_initial(
                plan, slot, name, "length",
                min_value=_list_length_lower_bound(plan, slot, name) or None)
        props[name] = SimpleNamespace(dtype=dtype, length=length, param_type=atk_type,
                                      is_optional=getattr(info, "is_optional", False),
                                      dimension_values=getattr(info, "dimension_values", ()),
                                      allowed_values=getattr(info, "allowed_values", ()),
                                      is_numeric_scalar=getattr(info, "is_numeric_scalar", False),
                                      allowed_type=getattr(info, "allowed_type", None))
    cg._current_row = slot
    cg._current_intent = plan.intent_for_row(slot)
    cg._current_param_combination = props

    inputs: List[Any] = []
    for name in param_order:
        asg = asg_all.get(name) or {}
        if asg.get("is_present", True) is False:
            continue
        prop = props[name]
        atk_type = prop.param_type
        dtype = prop.dtype
        shape = None
        if atk_type in TENSOR_TYPES:
            dim_count = asg.get("dimension")
            if dim_count is None and prop.dimension_values:
                dim_count = int(prop.dimension_values[0])
            if dim_count is None:
                dim_count = int(ParamModelConfig.DEFAULT_TENSOR_SHAPE_DIM)
            shape = cg.generate_param_shape(name, int(dim_count), None)
            length = prop.length
            if atk_type in LIST_TENSOR_TYPES and length is None:
                length = 1
            # 取值模型名不能传 None：浮点张量由规则 12 的分布档覆盖，非浮点张量只能靠
            # generate_param_range 按 profile 生成具体范围。profile 从规则模型已建好的
            # range_value 域里按槽位确定性选取（独立 RNG，不扰动 cg 的 shape 序列）。
            range_profile = _pick_tensor_range_profile(plan, slot, name, atk_type, dtype)
            rv = cg.generate_param_range(name, range_profile, dtype, shape, param_type=atk_type)
            entry = InputCaseConfig(name=name, type=atk_type, dtype=dtype, shape=shape,
                                    range_values=rv, format=asg.get("format"),
                                    length=length if atk_type in LIST_ATK_TYPES else None)
        else:
            rv = asg.get("range_value")
            if rv is None and prop.allowed_values:
                rv = prop.allowed_values[0]
            if rv is None:
                # 无 allowed_range_value 的列表初值（如 Repeat.repeats）：取模型域值，保证 Z3 回写
                rv = _pick_domain_initial(plan, slot, name, "range_value")
            if rv is not None and prop.is_numeric_scalar and prop.allowed_type != "enum":
                # 连续域数值标量必须落到具体数值再交给 correct_case：否则 [lo, hi]/profile 名
                # 不是可钉的标量 seed，会被 Z3 的默认模型压成常量（如 lr=0.0、eps=1.0）。
                materialized = cg.generate_param_range(name, rv, dtype, param_type=atk_type)
                if materialized is not None:
                    rv = materialized
            entry = InputCaseConfig(
                name=name, type=atk_type, dtype=dtype, range_values=rv,
                length=(prop.length if atk_type in LIST_ATK_TYPES else None))
        inputs.append(entry)
    # outlier_values（规则 12 的 outlier 档）
    try:
        intent = plan.intent_for_row(slot) or {}
        bucket = intent.get("distribution")
        spec = getattr(plan, "spec", None)
        if bucket and spec is not None:
            definition = (spec.rule("range_distribution.v1").distributions or {}).get(bucket) or {}
            ov = definition.get("outlier_values")
            fp = set(intent.get("float_params") or ())
            if ov:
                for entry in inputs:
                    # 只写给这个槽位里 dtype 是浮点的张量：整数/布尔张量不带浮点离群值
                    if entry.name in fp and is_float_dtype(entry.dtype):
                        entry.outlier_values = [float(v) for v in ov]
    except Exception:  # noqa: BLE001
        pass
    return inputs


def _combinations_from_case(case, effective):
    from agent.generators.data_definition.param_models_def import (
        ParameterPropertyData, ParameterShapeProperty,
    )

    inputs = {}
    for entry in getattr(case, "inputs", None) or []:
        inputs[getattr(entry, "name", None)] = entry
    combos = {}
    for name, attrs in _iter_params(effective):
        ci = inputs.get(name)
        present = ci is not None
        atk_type = _param_type(attrs)
        dtype = getattr(ci, "dtype", None) if present else None
        shape_prop = None
        if present and atk_type in TENSOR_TYPES and isinstance(getattr(ci, "shape", None), list):
            shape_prop = ParameterShapeProperty(
                dim_count=len(ci.shape),
                dim_value_profile=ParamModelConfig.DIM_VALUE_PROFILE_LIST[-1])
        combos[name] = ParameterPropertyData(
            param_name=name, param_type=atk_type, dtype=str(dtype or ParamModelConfig.DEFAULT_PARAM_DTYPE),
            format=getattr(ci, "format", None) if present else None,
            range_value_profile=getattr(ci, "range_values", None) if present else None,
            length=getattr(ci, "length", None) if present else None,
            shape_property=shape_prop, is_present=present)
    return combos



def _pin_constraint(name: str, expr: str) -> Dict[str, Any]:
    return {
        "expr_type": "value_dependency",
        "expr": expr,
        "relation_params": [name],
        "src_text": "atk_coverage plan pin",
        "src_txt_line": [],
        "origin": "atk_coverage",
    }


def _rank_length_linked_tensors(rule) -> set:
    """与列表长度有直接比较关系的张量（`len(X.shape) == len(Y)`、`len(Y) >= len(X.shape)`）。

    这类张量的维度数由列表长度决定，而列表长度的初值不在计划里（按模型域取），钉死维度数
    会与长度初值冲突。这些张量不钉维度，交给 Z3。
    """
    import re

    pattern = re.compile(
        r"len\(\s*(\w+)\.shape\s*\)\s*(?:==|>=|<=|>|<)\s*len\(\s*(\w+)\s*\)"
        r"|len\(\s*(\w+)\s*\)\s*(?:==|>=|<=|>|<)\s*len\(\s*(\w+)\.shape\s*\)")
    names = set()
    for expr in constraint_exprs(rule):
        for match in pattern.finditer(expr):
            names.add(match.group(1) or match.group(4))
    return names


def _rank_implied_tensors(rule, assignments) -> set:
    """维度数由别的参数取值决定的张量，且这个槽位里驱动条件的取值不在计划里。

    形如 `len(X.shape) == 2 if cond else len(X.shape) == 1`（如 positions 由列表 mropeSection
    的取值决定）。驱动值不在计划里时，联合规划判不了允许集，钉死维度数会和求解器自己选的
    驱动值冲突。这类张量不钉维度，交给 Z3；驱动值在计划里的槽位照常钉。
    """
    from . import plan

    names = set()
    try:
        _, implications = plan.extract(constraint_exprs(rule))
    except Exception:  # noqa: BLE001
        return names
    for cond, fact in implications:
        if fact[0] != "pin_rank":
            continue
        if plan.eval_condition(cond, assignments or {}) is None:
            names.add(fact[1])
    return names


def _with_plan_pins(rule, assignments, subjects, warnings: Optional[List[Dict[str, Any]]] = None,
                    dims: bool = True):
    """把计划里已定的维度数和标量取值作为硬约束钉进求解。

    - 每个张量/列表张量的维度数：`len(x.shape) == D`（dims=False 时不钉，用于回退的第二级）。
    - 枚举标量和有限小域标量的取值：`x.range_value == v`（连续域标量没有计划锚定，不钉）。

    钉不上（与文档约束冲突、求解失败）时由调用方逐级回退，文档约束优先。
    """
    pins: List[Dict[str, Any]] = []
    try:
        skip_dims = set()
        if dims:
            skip_dims = _rank_length_linked_tensors(rule) | _rank_implied_tensors(rule, assignments)
        for name, asg in (assignments or {}).items():
            info = subjects.by_name(name)
            if info is None or asg.get("is_present", True) is False:
                continue
            if info.is_tensor or info.is_list_tensor:
                dim = asg.get("dimension")
                if dims and name not in skip_dims \
                        and isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0:
                    pins.append(_pin_constraint(name, f"len({name}.shape) == {dim}"))
            elif info.is_scalar:
                # 字符串枚举（如 mode='rint'）和数值枚举/有限小域标量都钉；连续域标量没有
                # 计划锚定（asg 里没有 range_value），不会进这里
                value = asg.get("range_value")
                if isinstance(value, (int, float, str, bool)):
                    pins.append(_pin_constraint(name, f"{name}.range_value == {value!r}"))
        if not pins:
            return rule
        old = list(getattr(rule, "constraints_in_parameters", []) or [])
        new_constraints = old + [InterParamConstraint(**pin) for pin in pins]
        if hasattr(rule, "model_copy"):
            return rule.model_copy(update={"constraints_in_parameters": new_constraints})
    except Exception as exc:  # noqa: BLE001
        if warnings is not None:
            warnings.append({"stage": "plan_pins", "error": f"{type(exc).__name__}: {exc}"})
    return rule


def validate_solve_inputs(case, operator_rule, param_combinations, param_domain_data) -> None:
    """进入 correct_case 前的不变量校验。失败抛 ValueError。

    0) case.name == operator_rule.operator_name；
    1) case.inputs 与 param_combinations.is_present 双向一致；
    2) 输出占位必须完整进入 case.inputs；
    3) 必选输入不能缺席；
    4) 每个 case 参数必须有 domain dtype 列表；
    5) dtype 非空；张量必须带 shape list。
    """
    errors: List[str] = []
    if case.name != operator_rule.operator_name:
        errors.append(
            f"case.name '{case.name}' != operator_rule.operator_name "
            f"'{operator_rule.operator_name}'")

    case_inputs: Dict[str, Any] = {}
    for entry in flatten_inputs(getattr(case, "inputs", None)):
        name = getattr(entry, "name", None)
        if name is not None:
            case_inputs[name] = entry
    case_names = set(case_inputs)

    # 1. 每个 case 参数都必须有 present=True 的组合条目。
    for param_name in case_names:
        property_data = (param_combinations or {}).get(param_name)
        if property_data is None or not getattr(property_data, "is_present", False):
            errors.append(
                f"present case param '{param_name}' missing or not present in "
                f"param_combinations")

    # 2. 组合条目不能声称存在但 case 中没有该参数。
    for param_name, property_data in (param_combinations or {}).items():
        if getattr(property_data, "is_present", False) and param_name not in case_names:
            errors.append(
                f"param_combinations marks '{param_name}' present but it is not "
                f"in case.inputs")

    # 3. 输出占位必须完整进入 case.inputs（当前求解链路约定）。
    for output_name in (getattr(operator_rule, "outputs", None) or {}):
        if output_name not in case_names:
            errors.append(f"output placeholder '{output_name}' missing from case.inputs")

    # 4. 必选输入不能缺席。
    for param_name, param_attr in (getattr(operator_rule, "inputs", None) or {}).items():
        is_optional, _ = DataHandleUtil.get_relevant_attribute_value(
            param_name, param_attr.is_optional, "is_optional")
        if is_optional is False and param_name not in case_names:
            errors.append(f"required input '{param_name}' missing from case.inputs")

    # 5. 每个 case 参数都必须有 domain dtype 列表。
    domain_parameters = (param_domain_data or {}).get("parameters") or {}
    for param_name in case_names:
        entry = domain_parameters.get(param_name)
        if not isinstance(entry, dict) or not isinstance(entry.get("dtype"), list):
            errors.append(f"domain dtype list missing for case param '{param_name}'")

    # 6. 字段完整性：dtype 必填；张量参数必须有 shape，保证 Z3 有软初值且可回写。
    for param_name, case_input in case_inputs.items():
        if not getattr(case_input, "dtype", None):
            errors.append(f"case param '{param_name}' has empty dtype")
        if getattr(case_input, "type", None) in ParamModelConfig.TENSOR_ATK_TYPE:
            if not isinstance(getattr(case_input, "shape", None), list):
                errors.append(f"tensor param '{param_name}' has no shape list")

    if errors:
        raise ValueError("Invalid rule solve inputs:\n- " + "\n- ".join(errors))


def probe_feasible(model, config, constraint, subjects, seed: int = 42):
    """逐（参数, 列, 取值）探测能否构成合法行；不可行取值从配额分母排除。

    只调用组合阶段候选生成器做只读可行性探测（不产出行、不进入求解）。
    """
    from agent.generators.operator_param_combine.combination_result_generator.generator.candidate_generator import (
        CandidateGenerator,
    )

    tensor_names = {p.name for p in subjects.tensors}
    list_names = {p.name for p in subjects.list_tensors}
    scalar_names = {p.name for p in subjects.scalar_params} | {p.name for p in subjects.enum_params}
    optional_names = {p.name for p in subjects.optional_params}
    model_params = (model or {}).get("parameters") or {}
    feasible = {}
    try:
        probe = CandidateGenerator(
            config=config, constraint=constraint,
            random_seed=derive_seed(seed, "feasibility_probe"),
            universe=None, coverage_tracker=None)
    except Exception:  # noqa: BLE001
        return feasible
    for name, domain_attrs in model_params.items():
        if name not in subjects.params:
            continue
        columns = []
        if name in tensor_names or name in list_names:
            columns += ["dtype", "dimension", "format"]
        if name in list_names:
            columns += ["length"]
        if name in scalar_names:
            columns += ["range_value"]
        if name in optional_names:
            columns += ["is_present"]
        for column in columns:
            domain = domain_attrs.get(column)
            if not isinstance(domain, list) or not domain:
                continue
            allowed = set()
            for value in domain:
                ok = False
                for _ in range(3):
                    try:
                        probe.generate_candidate(fixed_values={name: {column: value}})
                        ok = True
                        break
                    except Exception:  # noqa: BLE001
                        continue
                if ok:
                    allowed.add(value)
            feasible[(name, column)] = allowed
    return feasible


def collect_unenforced(model: Dict[str, Any], constraint) -> Tuple[Tuple[str, str], ...]:
    """组合阶段没能编译/求值的约束（诊断用，写入 generation 报告）。"""
    raw = [expr for expr in (model.get("constraints") or []) if isinstance(expr, str)]
    compiled_exprs = set()
    for item in getattr(constraint, "compiled", ()) or ():
        expression = getattr(item, "expression", None)
        if isinstance(expression, str):
            compiled_exprs.add(expression)
    compiled_fail = [expr for expr in raw if expr not in compiled_exprs]
    skipped = []
    skipped_exprs = getattr(constraint, "skipped_exprs", None) or {}
    if isinstance(skipped_exprs, dict):
        skipped = list(skipped_exprs.keys())
    entries = sorted(set(compiled_fail))
    out = [(expr, "combination_stage_compile_failed") for expr in entries]
    out += [(expr, "combination_stage_eval_skipped") for expr in sorted(set(skipped)) if expr not in entries]
    return tuple(out)


def _probe_feasibility(model, subjects, seed: int):
    """组合阶段约束编译 + 只读可行性探测。失败按“未探测”处理（不裁剪）。"""
    feasible = None
    unenforced: Tuple[Tuple[str, str], ...] = ()
    try:
        from agent.generators.operator_param_combine.combination_generator_main import (
            PairwiseParamCombinationGenerator,
        )
        from agent.generators.operator_param_combine.combination_result_generator.engine import build_constraint
        config = PairwiseParamCombinationGenerator.load_config(model)
        constraint = build_constraint(tuple(model.get("constraints") or []),
                                      list(config.parameters.keys()))
        unenforced = collect_unenforced(model, constraint)
        feasible = probe_feasible(model, config, constraint, subjects, seed=seed)
        # 探针在自建 model 上可能整体不可用（全部空集，如 Einsum 的 list/enum）：
        # 空的 feasible 不能当成“所有值都不可行”，按“未探测”处理（不裁剪）。
        if feasible is not None:
            feasible = {k: v for k, v in feasible.items() if v}
            if not feasible:
                feasible = None
    except Exception as exc:  # noqa: BLE001
        _warn("probe feasibility failed: %s", exc)
        feasible = None
    return feasible, unenforced


def _solve_failure_limit() -> int:
    """连续失败上限（Z3_SOLVE_TIME_LIMIT 的计数语义，不是计时）。"""
    try:
        from agent.generators.data_definition.constants import GlobalConfig

        return int(getattr(GlobalConfig, "Z3_SOLVE_TIME_LIMIT", 30) or 30)
    except Exception:  # noqa: BLE001
        return 30


def _generate_direct_cases_impl(effective, plan, runner, cg, param_order, model, operator_name: str, n: int,
                                byte_limit: Optional[int] = None,
                                pin_warnings: Optional[List[Dict[str, Any]]] = None,
                                on_case=None):
    """逐槽位造 CaseConfig → correct_case；失败用下一个槽位补位。

    返回 (final_cases, errors, substitutions, attempts, pin_fallbacks)。``byte_limit`` 给定时，
    求解后张量合计超限的用例按槽位失败处理（换下一个槽位补位），不在后处理里剔除——
    后处理剔除不补位会让 N 变少。
    """
    from agent.generators.atk_common_utils.case_config import CaseConfig
    from agent.generators.param_constraint_solve.param_constraint_utils import derive_reduce_output_shapes

    final_cases = []
    case_index = 0
    errors = []
    substitutions = []
    pin_fallbacks: List[Dict[str, Any]] = []
    attempts = 0
    consecutive_failures = 0
    solve_limit = _solve_failure_limit()
    # 某槽位 correct_case 失败（典型是 Z3 超时）时不丢用例：用下一个槽位的规则行补上
    # （combination_index 前移，case_index 不动）。
    while case_index < n:
        slot = attempts % n
        attempts += 1
        written = None
        try:
            inputs = _make_inputs(slot, plan, cg, param_order)
            case = CaseConfig(name=operator_name, aclnn_name=operator_name, inputs=inputs)
            combos = _combinations_from_case(case, effective)
            validate_solve_inputs(case, effective, combos, model)
            case_rule = _with_plan_pins(effective, plan.assignments[slot], plan.subjects,
                                        warnings=pin_warnings)
            if case_rule is not effective:
                # 计划钉（维度数、标量取值）与文档约束冲突时逐级回退：全钉 → 只钉标量 → 不钉。
                # 带钉的求解用副本，避免失败的那次改到原 case / 组合 / 模型。
                status, corrected = runner.correct_case(
                    case=case.model_copy(deep=True), operator_rule_instance=case_rule,
                    param_combinations=copy.deepcopy(combos), param_domain_data=copy.deepcopy(model))
                if not status:
                    level = "scalar_pins"
                    scalar_rule = _with_plan_pins(
                        effective, plan.assignments[slot], plan.subjects, dims=False)
                    if scalar_rule is not effective:
                        status, corrected = runner.correct_case(
                            case=case.model_copy(deep=True), operator_rule_instance=scalar_rule,
                            param_combinations=copy.deepcopy(combos),
                            param_domain_data=copy.deepcopy(model))
                    if not status:
                        level = "unpinned"
                        status, corrected = runner.correct_case(
                            case=case, operator_rule_instance=effective,
                            param_combinations=combos, param_domain_data=model)
                    pin_fallbacks.append({"slot": slot, "case": case_index, "level": level})
            else:
                status, corrected = runner.correct_case(
                    case=case, operator_rule_instance=effective,
                    param_combinations=combos, param_domain_data=model)
            if not status:
                errors.append({"slot": slot, "stage": "correct_case"})
                consecutive_failures += 1
                if consecutive_failures >= solve_limit:
                    break
                continue
            runner.apply_storage_shapes(corrected, effective)
            runner.apply_derived_scalar_values(corrected, effective)
            runner.restore_transpose_physical_shape(corrected, effective)
            corrected.outputs = runner.get_output_param(effective)
            if not derive_reduce_output_shapes(corrected, effective):
                errors.append({"slot": slot, "stage": "reduce_shape"})
                consecutive_failures += 1
                if consecutive_failures >= solve_limit:
                    break
                continue
            if byte_limit is not None:
                total_bytes = case_tensor_bytes(flatten_inputs(getattr(corrected, "inputs", None)))
                if total_bytes is not None and total_bytes > byte_limit:
                    errors.append({"slot": slot, "stage": "byte_limit", "bytes": total_bytes})
                    consecutive_failures += 1
                    if consecutive_failures >= solve_limit:
                        break
                    continue
            corrected.id = case_index
            if slot != case_index:
                substitutions.append({"case": case_index, "slot": slot})
            plan.note_case_row(case_index, slot)
            final_cases.append(corrected)
            written = corrected
            case_index += 1
            consecutive_failures = 0
        except Exception as exc:  # noqa: BLE001
            errors.append({"slot": slot, "stage": "exception", "error": f"{type(exc).__name__}: {exc}"})
            consecutive_failures += 1
            if consecutive_failures >= solve_limit:
                break
            if len(errors) <= 3:
                import traceback
                traceback.print_exc()
        if written is not None and on_case is not None:
            on_case(written)
    return final_cases, errors, substitutions, attempts, pin_fallbacks


def _generate_direct_cases(effective, plan, runner, cg, param_order, model, operator_name: str, n: int,
                           byte_limit: Optional[int] = None,
                           pin_warnings: Optional[List[Dict[str, Any]]] = None,
                           jsonl_save_path=None, json_file_name=None):
    """逐槽位生成；指定 ``jsonl_save_path`` 时逐条写 JSONL 供进度观察。

    写入失败或进程收到中断时删除半截文件，保持覆盖路径原先“异常不产出平台文件”的行为
    （旧路径会保留半截成果并转成平台文件）；正常返回时 ``run_postcheck`` 会用最终保留的
    用例原子重写同一个文件。
    """
    jsonl_fh = None
    jsonl_target: Optional[Path] = None

    def _on_case(case) -> None:
        if jsonl_fh is not None:
            jsonl_fh.write(case.model_dump_json(serialize_as_any=True) + "\n")
            jsonl_fh.flush()

    try:
        if jsonl_save_path:
            directory = Path(jsonl_save_path)
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{json_file_name or operator_name}.jsonl"
            jsonl_fh = open(target, "w", encoding="utf-8")
            jsonl_target = target
        return _generate_direct_cases_impl(
            effective, plan, runner, cg, param_order, model, operator_name, n,
            byte_limit=byte_limit, pin_warnings=pin_warnings, on_case=_on_case)
    except BaseException:
        if jsonl_fh is not None:
            try:
                jsonl_fh.close()
            except OSError:
                pass
            jsonl_fh = None
        if jsonl_target is not None:
            try:
                jsonl_target.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        if jsonl_fh is not None:
            jsonl_fh.close()


def _route_b_report(n: int, final_cases, errors, substitutions, attempts,
                    pin_fallbacks=None) -> Dict[str, Any]:
    stage_counts: Dict[str, int] = {}
    for item in errors:
        stage = str(item.get("stage") or "unknown")
        stage_counts[stage] = stage_counts.get(stage, 0) + 1
    fallbacks = list(pin_fallbacks or [])
    return {
        "slot_errors": len(errors),
        "failed_slots": len({item.get("slot") for item in errors}),
        "slot_error_stages": stage_counts,
        "slot_error_samples": errors[:5],
        "attempts": attempts,
        "substitutions": len(substitutions),
        "substitution_samples": substitutions[:5],
        "cases_missing": max(0, n - len(final_cases)),
        "pin_fallbacks": len(fallbacks),
        "pin_fallback_samples": fallbacks[:5],
    }


def _make_post_edit_refresh(effective, runner):
    """规则 3 / 20 改过形状后，重跑求解后的派生步骤（只动幂等的那几步）。

    - storage_shape：只清掉 shape 变了的条目再重算（转置张量在求解后已还原成物理 shape，
      不能拿它重算）；没变的条目保持原值。
    - value_expr 标量、reduce 输出 shape：按新 shape 重算。
    返回 False 表示派生失败（调用方整条撤回改写）。
    """
    from agent.generators.param_constraint_solve.param_constraint_utils import derive_reduce_output_shapes

    def _refresh(case, before) -> bool:
        before_shapes = {getattr(e, "name", None): getattr(e, "shape", None)
                         for e in flatten_inputs(getattr(before, "inputs", None))}
        for entry in flatten_inputs(getattr(case, "inputs", None)):
            name = getattr(entry, "name", None)
            if name in before_shapes and before_shapes[name] != getattr(entry, "shape", None) \
                    and getattr(entry, "storage_shape", None) is not None:
                entry.storage_shape = None
        runner.apply_storage_shapes(case, effective)
        runner.apply_derived_scalar_values(case, effective)
        return bool(derive_reduce_output_shapes(case, effective))

    return _refresh


def run_direct_generation(effective, spec=None, n=200, seed=42,
                          jsonl_save_path=None, json_file_name=None, output_dir=None):
    """主流程。返回 (final_cases, plan, model, postcheck_report)。"""
    import os

    spec = spec or load_spec()
    build_warnings: List[Dict[str, Any]] = []
    ensure_support_constraints(effective, warnings=build_warnings)
    length_fallbacks: List[Dict[str, Any]] = []
    pinned_notes: List[Dict[str, Any]] = []
    model = build_rule_model(effective, spec=spec, fallbacks=length_fallbacks,
                             warnings=build_warnings, pins=pinned_notes)
    # 未声明长度的 list(Tensor) 按规则 14 的 8 个长度桶取桶中点。求解阶段对这类参数的长度
    # 上限要同步放到 128，否则会先按 8 解一次无解再重试。只在确实有 list(Tensor) 落到规则
    # 默认时才放宽；其它算子保持项目上限。
    needs_long_window = any(fb.get("source") == "rule_default"
                            and fb.get("atk_type") in LIST_TENSOR_TYPES
                            for fb in length_fallbacks)
    previous = os.environ.get("LENGTH_CANDIDATE_MAX")
    if needs_long_window and previous is None:
        os.environ["LENGTH_CANDIDATE_MAX"] = str(_MAX_EXPR_DERIVED_LENGTH)
    try:
        return _generate_from_model(effective, spec, model, length_fallbacks, build_warnings,
                                    n, seed, jsonl_save_path, json_file_name, output_dir,
                                    pinned_notes)
    finally:
        if needs_long_window and previous is None:
            os.environ.pop("LENGTH_CANDIDATE_MAX", None)


def _generate_from_model(effective, spec, model, length_fallbacks, build_warnings, n, seed,
                         jsonl_save_path, json_file_name, output_dir, pinned_notes=None):
    operator_name = getattr(effective, "operator_name", "")
    subjects = build_subject_index(effective, model)
    axis_constraints = extract_static_axis_constraints(
        getattr(effective, "constraints_in_parameters", []) or [])
    t0 = time.perf_counter()

    feasible, unenforced = _probe_feasibility(model, subjects, seed=seed)

    plan = SlotPlan(spec, effective, model, subjects, n=n, seed=seed,
                    axis_constraints=axis_constraints,
                    feasible=feasible if feasible is not None else {})
    for item in length_fallbacks:
        plan.notes.append({"kind": "length_domain_fallback", **item})

    runner = CoverageOperatorCaseGenerator(plan, seed=seed)
    params_role = runner.get_params_roles(operator_name)
    cg = runner.CASE_GENERATE_CLS(operator_name=operator_name, params_role=params_role)
    param_order = list((model.get("parameters") or {}).keys())

    byte_limit = byte_limit_bytes(spec)
    pin_warnings: List[Dict[str, Any]] = []
    final_cases, errors, substitutions, attempts, pin_fallbacks = _generate_direct_cases(
        effective, plan, runner, cg, param_order, model, operator_name, n,
        byte_limit=byte_limit, pin_warnings=pin_warnings,
        jsonl_save_path=jsonl_save_path, json_file_name=json_file_name)

    timing = {"total_s": round(time.perf_counter() - t0, 3), "route": "B_direct"}
    route_b = _route_b_report(n, final_cases, errors, substitutions, attempts, pin_fallbacks)
    route_b["build_warnings"] = build_warnings + pin_warnings
    route_b["pinned_dimensions"] = pinned_notes or []
    from .postcheck import run_postcheck
    kept_cases, report = run_postcheck(
        plan=plan, spec=spec, model=model, cases=final_cases,
        operator_name=operator_name, jsonl_save_path=jsonl_save_path,
        json_file_name=json_file_name, output_dir=output_dir,
        timing=timing, unenforced=unenforced, extra_report={"route_b": route_b},
        post_edit=_make_post_edit_refresh(effective, runner))
    return kept_cases, plan, model, report

# ---- 编排入口 ----
def _init_logger_fallback() -> None:
    try:
        from agent.generators.common_utils.logger_util import get_logger, init_logger

        try:
            get_logger()
        except RuntimeError:
            init_logger(log_name="operator_generator", log_dir="./logs/generator")
    except Exception:  # noqa: BLE001 - 日志初始化失败不影响生成
        pass


def coverage_single_operator_handle(
    operator_constraint,
    platform=RunPlatform.ATLAS_A3_TRAIN_AND_INFER_SERIES.value,
    case_num: int = 1,
    jsonl_save_path=None,
    json_file_name=None,
    seed: int = 42,
    spec_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    **ignored,
):
    """与 single_operator_handle 同签名（忽略 PICT/组合策略等参数），返回 (cases, operator_name)。"""
    _init_logger_fallback()
    operator_rule = _build_constraint_data(operator_constraint)
    if operator_rule is None:
        return [], ""
    name = _resolve_operator_name(operator_constraint, operator_rule)
    effective = DataHandleUtil.select_effective_parameters(operator_rule, target_platform=platform)
    if effective is None:
        return [], name
    # ATK 不走 dim_axes，元素上限豁免同为 False
    GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT = False

    final_cases, _plan, _model, _report = run_direct_generation(
        effective, spec=load_spec(spec_path), n=case_num, seed=seed,
        jsonl_save_path=jsonl_save_path, json_file_name=json_file_name,
        output_dir=output_dir)
    return final_cases, name
