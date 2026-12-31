# -*- coding: UTF-8 -*-
"""特殊值用例生成：目标 → 用例。

六类规则：boundary_bottom / tensor_rank0 / empty / boundary_top / 内容模式 / list_length。
目标要求以硬约束（钉子）追加到规则副本求解，基线先单独求解确认可解；求解后做逻辑视图
全量复核。unsat 记 EXEMPT，unknown 记 GAP，转换失败或异常记 ENGINE_ERROR，单用例全部
张量合计超 32 GiB 记 METADATA_ONLY；逐目标异常只影响该目标。
"""
from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent.generators.atk_common_utils.case_config import CaseConfig, InputCaseConfig
from ..common import _as_list
from agent.generators.common_model_definition import InterParamConstraint
from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.data_definition.constants import (
    DataMatchMap,
    GlobalConfig,
    ParamModelConfig,
)
from agent.generators.operator_param_models.batch_case_generate import OperatorCaseGenerator
from agent.generators.param_constraint_solve import param_constraint_utils as _pcu
from agent.generators.param_constraint_solve.case_expr_evaluator import (
    build_namespace,
    eval_constraint,
)
from agent.generators.param_constraint_solve.param_constraint_utils import (
    derive_reduce_output_shapes,
)

from .config import SpecialSpec, load_spec
from .targets import (
    KIND_BOUNDARY_TOP,
    KIND_CONTENT,
    KIND_EMPTY,
    KIND_LIST_LENGTH,
    STATUS_PLANNED,
    SpecialTarget,
    TargetSet,
)

# 目标状态
STATUS_HIT = "HIT"
STATUS_METADATA_ONLY = "METADATA_ONLY"
STATUS_EXEMPT = "EXEMPT"
STATUS_GAP = "GAP"
STATUS_ENGINE_ERROR = "ENGINE_ERROR"
STATUS_NOT_IMPLEMENTED = "NOT_IMPLEMENTED"
STATUS_NOT_CONSTRUCTIBLE = "NOT_CONSTRUCTIBLE"

PIN_ORIGIN = "atk_special_value"
PIN_SRC_TEXT = "special value target pin"

# 非主 Tensor 的单维上限（取项目常规单维 cap）
DIM_CEILING = ParamModelConfig.TENSOR_SHAPE_MAX_VALUE
# 无 shape / 长度关系的自由张量的元素数上限，避免解出过大的 shape
NON_MAIN_ELEMENT_CAP = 65536


def related_params(effective, main_name: str, candidates: Sequence[str]) -> set:
    """与主 Tensor 通过 shape / 长度关系相连的参数（传递闭包）。

    candidates 传全部参数名（含 aclIntArray 等非张量中转参数）；约束须至少有一个
    name.shape / len(name) 引用，再把同约束里以 name.range_value 参与等式的参数入图。
    纯 dtype / format 或纯 range_value 取值关系不算伙伴。
    """
    names = set(candidates)
    edges: Dict[str, set] = {}
    for constraint in (getattr(effective, "constraints_in_parameters", None) or []):
        expr = getattr(constraint, "expr", None) or ""
        if not isinstance(expr, str):
            continue
        shape_refs = {
            name for name in names
            if re.search(rf"\b{re.escape(name)}\.shape\b", expr)
            or re.search(rf"\blen\(\s*{re.escape(name)}\s*\)", expr)
        }
        if not shape_refs:
            continue
        value_refs = {
            name for name in names
            if re.search(rf"\b{re.escape(name)}\.range_value\b", expr)
        }
        mentioned = shape_refs | value_refs
        if len(mentioned) < 2:
            continue
        for left in mentioned:
            edges.setdefault(left, set()).update(mentioned - {left})
    related: set = set()
    stack = [main_name]
    while stack:
        for other in edges.get(stack.pop(), ()):
            if other not in related and other != main_name:
                related.add(other)
                stack.append(other)
    return related

REASON_BASELINE_UNSOLVABLE = "BASELINE_UNSOLVABLE"
REASON_SOLVER_UNKNOWN = "SOLVER_UNKNOWN"
REASON_SOLVER_UNSAT = "SOLVER_UNSAT"
REASON_CONVERSION_FAILED = "CONSTRAINT_CONVERSION_FAILED"
REASON_RECHECK_FAILED = "RECHECK_FAILED"
REASON_REDUCE_SHAPE_FAILED = "REDUCE_SHAPE_FAILED"
REASON_EXCEPTION = "EXCEPTION"
REASON_NO_MAIN_TENSOR = "NO_MAIN_TENSOR"
REASON_DTYPE_NOT_SUPPORTED = "DTYPE_NOT_SUPPORTED_BY_SOLVER"
REASON_ATK_CANNOT_EXPRESS = "ATK_CANNOT_EXPRESS_MIXED_INF"
REASON_CONTENT_CONFLICT = "CONTENT_CONFLICT_WITH_CONSTRAINTS"


# ---- 求解器闸门隔离 ----

@contextlib.contextmanager
def special_value_solver_scope(*, allow_zero_dim: frozenset = frozenset(),
                               exempt_element_limit: bool = False):
    """临时放宽求解器闸门，退出（含异常）时恢复。

    allow_zero_dim：允许取 0 维的参数名集合；exempt_element_limit：打开元素数上限豁免。
    """
    previous_zero = GlobalConfig.SPECIAL_VALUE_ALLOW_ZERO_DIM
    previous_exempt = GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT
    GlobalConfig.SPECIAL_VALUE_ALLOW_ZERO_DIM = frozenset(allow_zero_dim)
    GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT = bool(exempt_element_limit)
    try:
        yield
    finally:
        GlobalConfig.SPECIAL_VALUE_ALLOW_ZERO_DIM = previous_zero
        GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT = previous_exempt


def tensor_param_names(effective) -> List[str]:
    """所有张量类参数名（含输出占位）。"""
    return [name for name, attrs in _iter_params(effective)
            if _atk_type(attrs) in ParamModelConfig.TENSOR_ATK_TYPE]


def _rule_axis_value(target: SpecialTarget) -> int:
    requirement = target.extra.get("rule_requirement") or {}
    value = requirement.get("axis_value")
    return int(value) if isinstance(value, int) else 0


def _initial_shape_for(target: SpecialTarget, axis: Optional[int]) -> List[int]:
    """主 Tensor 的初始 shape（软初值；硬约束由钉子给）。

    内容 / list_length 目标优先取 ``extra.preferred.shape``；``empty`` / ``boundary_top``
    从全 1 起步、把承载轴放到特殊值；其余（全 1 的 bottom、空 shape 的 rank0）直接取目标 shape。
    """
    if target.kind in (KIND_CONTENT, KIND_LIST_LENGTH):
        preferred = target.extra.get("preferred") or {}
        shape = preferred.get("shape")
        if isinstance(shape, list):
            return [int(v) for v in shape]
        ndim = preferred.get("ndim")
        if isinstance(ndim, int):
            return [1] * ndim
    if target.kind in (KIND_EMPTY, KIND_BOUNDARY_TOP):
        shape = [1] * int(target.ndim or 0)
        if axis is not None and 0 <= axis < len(shape):
            shape[axis] = _rule_axis_value(target)
        return shape
    return [int(v) for v in (target.shape or [])]


# ---- 数据结构 ----
@dataclass
class TargetOutcome:
    """单个目标的生成结果。"""

    target_id: str
    rule_id: str
    kind: str
    status: str
    reason: str = ""
    evidence: Optional[Dict[str, Any]] = None
    case: Optional[Dict[str, Any]] = None
    case_id: Optional[int] = None
    axis: Optional[int] = None
    notes: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_id": self.target_id,
            "rule_id": self.rule_id,
            "kind": self.kind,
            "dtype": self.evidence.get("dtype") if self.evidence else None,
            "ndim": self.evidence.get("ndim") if self.evidence else None,
            "axis": self.axis,
            "mode": self.evidence.get("mode") if self.evidence else None,
            "status": self.status,
            "reason": self.reason,
            "evidence": self.evidence,
            "case_id": self.case_id,
            "notes": list(self.notes),
        }


@dataclass
class GenerationResult:
    """一次特殊值生成的全量结果：目标记录 + 用例。"""

    standard: str
    spec_version: str
    spec_sha256: str
    main_tensor: Optional[Dict[str, Any]]
    domains: Dict[str, Any]
    platform: Optional[str] = None
    outcomes: List[TargetOutcome] = field(default_factory=list)
    excluded: List[Dict[str, Any]] = field(default_factory=list)
    not_generated: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[Dict[str, Any]] = field(default_factory=list)

    def cases(self) -> List[Dict[str, Any]]:
        return [o.case for o in self.outcomes if o.case is not None]

    def counts(self) -> Dict[str, int]:
        counts = {key: 0 for key in (
            STATUS_HIT, STATUS_METADATA_ONLY, STATUS_EXEMPT, STATUS_GAP,
            STATUS_ENGINE_ERROR, STATUS_NOT_IMPLEMENTED, STATUS_NOT_CONSTRUCTIBLE)}
        for outcome in self.outcomes:
            counts[outcome.status] = counts.get(outcome.status, 0) + 1
        counts["planned"] = len(self.outcomes)
        return counts

    def plan_dict(self) -> Dict[str, Any]:
        return {
            "standard": self.standard,
            "spec_version": self.spec_version,
            "spec_sha256": self.spec_sha256,
            "platform": self.platform,
            "main_tensor": self.main_tensor,
            "domains": self.domains,
            "targets": [o.to_dict() for o in self.outcomes],
            "excluded_by_matrix": self.excluded,
            "not_generated": self.not_generated,
            "notes": self.notes,
            "counts": self.counts(),
        }


# ---- 声明读取与基线 ----
def _iter_params(effective):
    """inputs 在前、outputs 在后，按声明顺序。"""
    for section in (getattr(effective, "inputs", None) or {},
                    getattr(effective, "outputs", None) or {}):
        for name, attrs in section.items():
            if attrs is None or not hasattr(attrs, "type"):
                continue
            yield name, attrs


def _atk_type(attrs) -> str:
    raw = attrs.type
    if hasattr(raw, "value"):
        raw = raw.value
    return DataMatchMap.ACL_TYPE_TRANSFER_ATK_MAP.get(raw, "attr") or "attr"


def _declared(name: str, attrs, attr: str):
    value, _ = DataHandleUtil.get_relevant_attribute_value(
        name, getattr(attrs, attr, None), attr)
    return value


def _project_dtype(atk_type: str, dtype: str) -> str:
    """声明里的 ACL dtype 名 → 项目内 dtype 名；已经是项目名则原样返回。"""
    return DataHandleUtil.data_dtype_map(atk_type, dtype) or str(dtype)


def dtype_supported_by_solver(dtype: str) -> bool:
    """求解器 TYPE_CONFIG 是否支持该 dtype（complex 等不在其中）。"""
    from agent.generators.param_constraint_solve.param_var_definition import TYPE_CONFIG

    return str(dtype) in TYPE_CONFIG


def solver_supported_dtypes() -> List[str]:
    from agent.generators.param_constraint_solve.param_var_definition import TYPE_CONFIG

    return sorted(TYPE_CONFIG)


def build_param_domain(effective) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
    """求解器所需值域结构；dtype 用声明里的 ACL 名，返回 (domain, dropped)。"""
    params: Dict[str, Any] = {}
    dropped: Dict[str, List[str]] = {}
    for name, attrs in _iter_params(effective):
        atk_type = _atk_type(attrs)
        keep: List[str] = []
        drop: List[str] = []
        for raw in _as_list(_declared(name, attrs, "dtype")):
            if raw is None:
                continue
            mapped = DataHandleUtil.data_dtype_map(atk_type, str(raw))
            if mapped is None or not dtype_supported_by_solver(mapped):
                drop.append(str(raw))
                continue
            keep.append(str(raw))
        if drop:
            dropped[name] = drop
        params[name] = {
            "dtype": keep,
            "format": [str(v) for v in _as_list(_declared(name, attrs, "format")) if v is not None],
        }
    return {"parameters": params}, dropped


def _minimal_rank(dims: Sequence[int]) -> int:
    """基线最小 rank：声明里最小的正维；只声明 0 维取 0；未声明取 1。"""
    positive = [d for d in dims if isinstance(d, int) and d >= 1]
    if positive:
        return min(positive)
    if any(isinstance(d, int) and d == 0 for d in dims):
        return 0
    return 1


def _baseline_length(name: str, attrs):
    """基线列表长度：声明 array_length 的最小合法值；未声明返回 None 交给求解。"""
    raw = _declared(name, attrs, "array_length")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw if raw >= 1 else None
    if isinstance(raw, (list, tuple)):
        ints = [v for v in raw
                if isinstance(v, int) and not isinstance(v, bool) and v >= 1]
        if ints:
            return min(ints)
        pairs = [v for v in raw
                 if isinstance(v, (list, tuple)) and len(v) == 2
                 and all(isinstance(x, int) and not isinstance(x, bool) for x in v)]
        lows = [p[0] for p in pairs if p[0] >= 1]
        if lows:
            return min(lows)
    return None


def baseline_entry(name: str, attrs, *, override: Optional[Dict[str, Any]] = None) -> InputCaseConfig:
    """单个参数的基线取值：声明域的第一个允许值 / 最小值 / 最小 shape。"""
    atk_type = _atk_type(attrs)
    dtypes = [str(v) for v in _as_list(_declared(name, attrs, "dtype")) if v is not None]
    dims = [v for v in _as_list(_declared(name, attrs, "dimensions")) if isinstance(v, int)]
    formats = [str(v) for v in _as_list(_declared(name, attrs, "format")) if v is not None]
    dtype = _project_dtype(atk_type, dtypes[0]) if dtypes else ParamModelConfig.DEFAULT_PARAM_DTYPE

    if atk_type in ParamModelConfig.TENSOR_ATK_TYPE:
        rank = _minimal_rank(dims)
        entry = InputCaseConfig(
            name=name, type=atk_type, dtype=dtype, shape=[1] * rank,
            range_values=0, format=(formats[0] if formats else None),
            length=(_baseline_length(name, attrs)
                    if atk_type in ParamModelConfig.LIST_ATK_TYPE else None),
        )
    else:
        allowed = _as_list(_declared(name, attrs, "allowed_range_value"))
        entry = InputCaseConfig(
            name=name, type=atk_type, dtype=dtype,
            range_values=(allowed[0] if allowed else 0),
            length=(_baseline_length(name, attrs)
                    if atk_type in ParamModelConfig.LIST_ATK_TYPE else None),
        )
    for key, value in (override or {}).items():
        setattr(entry, key, value)
    return entry


def build_baseline_case(effective, operator_name: str,
                        override: Optional[Dict[str, Dict[str, Any]]] = None) -> CaseConfig:
    """基线用例：全部参数（含输出占位）取最小合法值；``override`` 按参数名覆盖。"""
    override = override or {}
    inputs = [
        baseline_entry(name, attrs, override=override.get(name))
        for name, attrs in _iter_params(effective)
    ]
    return CaseConfig(name=operator_name, aclnn_name=operator_name, inputs=inputs)


def combinations_from_case(case: CaseConfig, effective) -> Dict[str, Any]:
    """按 case 反推 ``param_combinations``（与 atk_coverage 的同名逻辑一致）。"""
    from agent.generators.data_definition.param_models_def import (
        ParameterPropertyData,
        ParameterShapeProperty,
    )

    inputs = {entry.name: entry for entry in (case.inputs or [])}
    combos: Dict[str, Any] = {}
    for name, attrs in _iter_params(effective):
        ci = inputs.get(name)
        present = ci is not None
        atk_type = _atk_type(attrs)
        shape_prop = None
        if present and atk_type in ParamModelConfig.TENSOR_ATK_TYPE \
                and isinstance(getattr(ci, "shape", None), list):
            shape_prop = ParameterShapeProperty(
                dim_count=len(ci.shape),
                dim_value_profile=ParamModelConfig.DIM_VALUE_PROFILE_LIST[-1])
        combos[name] = ParameterPropertyData(
            param_name=name, param_type=atk_type,
            dtype=str(getattr(ci, "dtype", None) or ParamModelConfig.DEFAULT_PARAM_DTYPE),
            format=getattr(ci, "format", None) if present else None,
            range_value_profile=getattr(ci, "range_values", None) if present else None,
            length=getattr(ci, "length", None) if present else None,
            shape_property=shape_prop, is_present=present)
    return combos


# ---- 钉子 ----
def _pin(name: str, expr: str) -> InterParamConstraint:
    return InterParamConstraint(
        expr_type="value_dependency",
        expr=expr,
        relation_params=[name],
        src_text=PIN_SRC_TEXT,
        src_txt_line=[],
        origin=PIN_ORIGIN,
    )


def target_pins(target: SpecialTarget, main_name: str, *,
                axis: Optional[int] = None,
                ceiling_params: Sequence[str] = ()) -> List[InterParamConstraint]:
    """目标要求 → 硬约束表达式（规则要求部分，不含"首选尝试"）。

    ``axis`` 是承载特殊值的轴（``empty`` / ``boundary_top`` 需要枚举）；``ceiling_params``
    是要加单维上限的非主 Tensor（只在 ``boundary_top`` 时传）。
    """
    pins: List[InterParamConstraint] = []
    if target.ndim is not None:
        pins.append(_pin(main_name, f"len({main_name}.shape) == {int(target.ndim)}"))
    if target.kind in (KIND_EMPTY, KIND_BOUNDARY_TOP):
        value = _rule_axis_value(target)
        for index in range(int(target.ndim or 0)):
            if index == axis:
                pins.append(_pin(main_name, f"{main_name}.shape[{index}] == {value}"))
            elif target.kind == KIND_BOUNDARY_TOP:
                            pins.append(_pin(main_name, f"{main_name}.shape[{index}] == 1"))
            else:
                # empty 其余轴交给求解，但必须 >= 1
                pins.append(_pin(main_name, f"{main_name}.shape[{index}] >= 1"))
    elif target.shape is not None:
        for index, value in enumerate(target.shape):
            pins.append(_pin(main_name, f"{main_name}.shape[{index}] == {int(value)}"))
    pins.append(_pin(main_name, f'{main_name}.dtype == "{target.dtype}"'))
    # 规则 1–5 作用于 list(Tensor) 时，列表长度不硬钉（由基线 / 求解器决定）：
    # 声明期硬钉长度会和算子约束（如最小长度 2）冲突，把目标误判成 EXEMPT。
    for name in ceiling_params:
        pins.append(_pin(name, f"all(d <= {DIM_CEILING} for d in {name}.shape)"))
    return pins


def rule_with_pins(effective, pins: Sequence[InterParamConstraint]):
    """把钉子追加到规则副本，不修改原规则。"""
    if not pins:
        return effective
    old = list(getattr(effective, "constraints_in_parameters", None) or [])
    return effective.model_copy(update={"constraints_in_parameters": old + list(pins)})


# ---- 求解 ----
class CapturingCaseGenerator(OperatorCaseGenerator):
    """保留求解器实例的 OperatorCaseGenerator，用于读取 _last_solve_status。"""

    last_utils: Any = None

    def correct_case(self, case, operator_rule_instance, param_domain_data,
                     param_combinations=None, dump_case=False, dim_axes_scene=None):
        from agent.generators.operator_param_models.case_generate import CaseGenerate
        from agent.generators.param_constraint_solve.param_constraint_utils import (
            ParamConstraintUtils,
        )

        operator_name = case.name
        params_role = self.get_params_roles(operator_name)
        case_generate_instance = CaseGenerate(operator_name=operator_name, params_role=params_role)
        utils = ParamConstraintUtils(
            case=case,
            case_generate_instance=case_generate_instance,
            inter_param_constraints=operator_rule_instance.constraints_in_parameters,
            param_combinations=param_combinations,
            param_domain_data=param_domain_data,
            operator_rule_data=operator_rule_instance,
            dim_axes_scene=dim_axes_scene,
        )
        type(self).last_utils = utils
        # 记录转换失败，区分 fail-closed 丢约束与 unsat
        previous = GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES
        GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES = True
        try:
            status = utils.correct_operator_param()
        finally:
            GlobalConfig.ATK_COVERAGE_RECORD_CONVERSION_FAILURES = previous
        for input_data in case.inputs:
            input_data.range_values = DataHandleUtil.abnormal_float_transfer(
                input_data.range_values)
        return status, case


@dataclass
class SolveOutcome:
    ok: bool
    case: Optional[CaseConfig]
    solve_status: Any = None
    conversions: List[Dict[str, Any]] = field(default_factory=list)
    error: str = ""


def _solve(generator: CapturingCaseGenerator, case: CaseConfig, rule,
           combos, domain) -> SolveOutcome:
    _pcu.LAST_CONSTRAINT_CONVERSION_FAILURES.clear()
    CapturingCaseGenerator.last_utils = None
    try:
        status, corrected = generator.correct_case(
            case=case, operator_rule_instance=rule,
            param_combinations=combos, param_domain_data=domain)
    except Exception as exc:  # noqa: BLE001 - 求解链路异常一律记 ENGINE_ERROR
        return SolveOutcome(False, None, error=f"{type(exc).__name__}: {exc}")
    conversions = list(getattr(_pcu, "LAST_CONSTRAINT_CONVERSION_FAILURES", []) or [])
    utils = CapturingCaseGenerator.last_utils
    solve_status = getattr(utils, "_last_solve_status", None) if utils is not None else None
    return SolveOutcome(bool(status), corrected, solve_status, conversions)


# ---- 复核 ----
def _case_input_map(case: CaseConfig) -> Dict[str, InputCaseConfig]:
    return {entry.name: entry for entry in (case.inputs or [])}


def recheck(case: CaseConfig, effective, target: SpecialTarget, main_name: str, *,
            partners: Optional[set] = None) -> Tuple[List[str], List[str]]:
    """求解后全量复核。返回 ``(问题列表, 无法求值列表)``。"""
    problems: List[str] = []
    unevaluable: List[str] = []
    mapping = _case_input_map(case)

    # 1) 全部关系约束
    namespace = build_namespace(mapping)
    for constraint in (getattr(effective, "constraints_in_parameters", None) or []):
        expr = getattr(constraint, "expr", None)
        if not isinstance(expr, str) or not expr.strip():
            continue
        ok, err = eval_constraint(expr, namespace)
        if ok is False:
            problems.append(f"constraint violated: {expr} ({err})")
        elif ok is None:
            unevaluable.append(expr)

    # 2) 域声明硬校验（rank / dtype / format）
    attrs = (getattr(effective, "inputs", None) or {}).get(main_name)
    main_entry = mapping.get(main_name)
    if attrs is None or main_entry is None:
        problems.append(f"main tensor '{main_name}' missing from case or rule")
        return problems, unevaluable

    declared_dims = [v for v in _as_list(_declared(main_name, attrs, "dimensions"))
                     if isinstance(v, int)]
    rank = len(main_entry.shape or [])
    if declared_dims and rank not in declared_dims:
        problems.append(f"rank {rank} not in declared dimensions {declared_dims}")

    # dtype / format 对所有参数硬校验：没有声明约束的参数可能被 Z3 任取
    for name, param_attrs in _iter_params(effective):
        entry = mapping.get(name)
        if entry is None:
            continue
        atk_type = _atk_type(param_attrs)
        declared_dtypes = [_project_dtype(atk_type, v)
                           for v in _as_list(_declared(name, param_attrs, "dtype"))
                           if v is not None]
        if declared_dtypes and str(entry.dtype) not in declared_dtypes:
            problems.append(f"dtype {entry.dtype} of '{name}' not in declared {declared_dtypes}")
        declared_formats = [str(v) for v in _as_list(_declared(name, param_attrs, "format"))
                            if v is not None]
        if declared_formats and entry.format is not None \
                and str(entry.format) not in declared_formats:
            problems.append(
                f"format {entry.format} of '{name}' not in declared {declared_formats}")

    # 3) 钉子未被改写
    if target.ndim is not None and rank != int(target.ndim):
        problems.append(f"pin violated: rank {rank} != {target.ndim}")
    if target.shape is not None:
        expected = [int(v) for v in target.shape]
        actual = [int(v) for v in (main_entry.shape or [])]
        if actual != expected:
            problems.append(f"pin violated: shape {actual} != {expected}")
    if str(main_entry.dtype) != str(target.dtype):
        problems.append(f"pin violated: dtype {main_entry.dtype} != {target.dtype}")

    # 4) 无负维
    for name, entry in mapping.items():
        for index, value in enumerate(entry.shape or []):
            if isinstance(value, int) and value < 0:
                problems.append(f"negative dim: {name}.shape[{index}] = {value}")

    # 5) 规则种类相关的硬校验
    main_shape = [int(v) for v in (main_entry.shape or [])]
    if target.kind == KIND_EMPTY:
        zeros = [i for i, v in enumerate(main_shape) if v == 0]
        if len(zeros) != 1:
            problems.append(f"empty target needs exactly one 0 axis, got {main_shape}")
        if any(v < 1 for i, v in enumerate(main_shape) if i not in zeros):
            problems.append(f"empty target other axes must be >= 1, got {main_shape}")
    if target.kind == KIND_BOUNDARY_TOP:
        expected = _rule_axis_value(target)
        hits = [i for i, v in enumerate(main_shape) if v == expected]
        if len(hits) != 1:
            problems.append(
                f"top target needs exactly one axis == {expected}, got {main_shape}")
        if any(v != 1 for i, v in enumerate(main_shape) if i not in hits):
            problems.append(f"top target other axes must be 1, got {main_shape}")

    partner_names = set(partners or ())
    for name, entry in mapping.items():
        if name == main_name or name in partner_names:
            continue
        dims = [int(v) for v in (entry.shape or [])]
        if any(v < 1 for v in dims):
            problems.append(
                f"non-main tensor '{name}' must have all dims >= 1, got {dims}")
        if target.kind == KIND_BOUNDARY_TOP and any(v > DIM_CEILING for v in dims):
            problems.append(
                f"non-main tensor '{name}' exceeds ceiling {DIM_CEILING}: {dims}")

    return problems, unevaluable


# ---- 主流程 ----
def _special_value_block(target: SpecialTarget, *, axis: Optional[int],
                         metadata_only: bool, tensor_bytes: Optional[int],
                         byte_limit: int, reason: str) -> Dict[str, Any]:
    return {
        "target_id": target.target_id,
        "rule_id": target.rule_id,
        "main_tensor": target.main_tensor,
        "dtype": target.dtype,
        "ndim": target.ndim,
        "axis": axis,
        "mode": target.mode,
        "metadata_only": metadata_only,
        "tensor_bytes": tensor_bytes,
        "byte_limit": byte_limit,
        "reason": reason,
    }


def _case_bytes(case: CaseConfig) -> Optional[int]:
    from ..common import case_tensor_bytes, flatten_inputs

    return case_tensor_bytes(flatten_inputs(getattr(case, "inputs", None)))


def _engineering_length_clamps(utils) -> Dict[str, int]:
    """解析求解器为 sum 窗口参数注入的工程上限（参数名 → N），来自 _len_hard_exprs。"""
    clamps: Dict[str, int] = {}
    for expr in (getattr(utils, "_len_hard_exprs", None) or []):
        match = re.match(r"\s*len\(\s*(\w+)\s*\)\s*<=\s*(\d+)\s*$", str(expr))
        if match:
            clamps[match.group(1)] = int(match.group(2))
    return clamps


def generate_special_cases(effective, target_set: TargetSet, *,
                           spec: Optional[SpecialSpec] = None,
                           platform: Optional[str] = None,
                           on_target=None) -> GenerationResult:
    """按目标集生成特殊值用例。

    ``effective`` 是已选平台的规则对象；``target_set`` 来自 :func:`derive_targets`。
    ``platform`` 只写进目标记录（校验器据此复核平台一致性），不参与求解。
    ``on_target(done, total)`` 可选：进入逐目标循环前报一次 ``(0, 计划目标数)``，
    之后每完成一个目标报一次；不传则不回调。
    """
    spec = spec or load_spec()
    byte_limit = spec.byte_limit_bytes()
    operator_name = getattr(effective, "operator_name", "") or ""

    result = GenerationResult(
        standard=target_set.standard,
        spec_version=target_set.spec_version,
        spec_sha256=target_set.spec_sha256,
        main_tensor=(target_set.main_tensor.to_dict() if target_set.main_tensor else None),
        domains={
            "dtype": list(target_set.dtype_domain),
            "ndim": list(target_set.ndim_domain),
            "rank0_declared": target_set.rank0_declared,
        },
        platform=platform,
        excluded=[item.to_dict() for item in target_set.excluded],
        not_generated=[item.to_dict() for item in target_set.not_generated],
        notes=[dict(note) for note in target_set.notes],
    )

    main = target_set.main_tensor
    if main is None:
        result.notes.append({"kind": "generate", "reason": REASON_NO_MAIN_TENSOR})
        return result

    main_name = main.name
    param_attrs = dict(_iter_params(effective))
    domain, dropped_dtypes = build_param_domain(effective)
    if dropped_dtypes:
        result.notes.append({
            "kind": "dtype_domain_narrowed",
            "reason": REASON_DTYPE_NOT_SUPPORTED,
            "dropped": dropped_dtypes,
            "solver_supported": solver_supported_dtypes(),
        })
    generator = CapturingCaseGenerator()
    solver_dtypes = frozenset(solver_supported_dtypes())
    all_param_names = [name for name, _ in _iter_params(effective)]
    tensor_names = tensor_param_names(effective)
    partners = related_params(effective, main_name, all_param_names) & set(tensor_names)
    top_ceiling_params = tuple(
        name for name in tensor_names if name != main_name and name not in partners)

    def _all_targets(status: str, reason: str, extra: Optional[Dict[str, Any]] = None) -> None:
        for target in target_set.targets:
            result.outcomes.append(TargetOutcome(
                target_id=target.target_id, rule_id=target.rule_id, kind=target.kind,
                status=status, reason=reason,
                evidence={"dtype": target.dtype, "ndim": target.ndim, "mode": target.mode,
                          **(extra or {})},
            ))

    # 某个张量参数声明的 dtype 全部映射不到 / 求解器不支持 → 它在求解器里没有 dtype
    # 硬约束、Z3 可任取，产出的用例一定非法：全部目标记 ENGINE_ERROR，不静默放行。
    unusable = {
        name: dropped for name, dropped in dropped_dtypes.items()
        if not domain["parameters"].get(name, {}).get("dtype")
        and name in param_attrs
        and _atk_type(param_attrs[name]) in ParamModelConfig.TENSOR_ATK_TYPE
    }
    if unusable:
        result.notes.append({
            "kind": "dtype_domain_unusable",
            "reason": REASON_DTYPE_NOT_SUPPORTED,
            "params": unusable,
            "solver_supported": solver_supported_dtypes(),
        })
        _all_targets(STATUS_ENGINE_ERROR, REASON_DTYPE_NOT_SUPPORTED,
                     {"unusable_dtype_params": sorted(unusable)})
        return result

    # 基线必须先可解：不带钉子解一次，失败则所有目标都不能算"豁免"。
    try:
        baseline_case = build_baseline_case(effective, operator_name)
        # 非主 Tensor 的“最小值”钉子取基线 shape
        baseline_shapes = {
            entry.name: list(entry.shape) for entry in baseline_case.inputs
            if getattr(entry, "shape", None) is not None
        }
        baseline_combos = combinations_from_case(baseline_case, effective)
        baseline = _solve(generator, baseline_case.model_copy(deep=True), effective,
                          baseline_combos, domain)
        if not baseline.ok and not baseline.conversions and not baseline.error:
            # 声明的最小长度与约束冲突时，放开列表长度重解一次
            reopened_case = build_baseline_case(effective, operator_name, override={
                name: {"length": None} for name, attrs in param_attrs.items()
                if _atk_type(attrs) in ParamModelConfig.LIST_ATK_TYPE
            })
            reopened = _solve(
                generator, reopened_case.model_copy(deep=True), effective,
                combinations_from_case(reopened_case, effective), domain)
            if reopened.ok:
                result.notes.append({
                    "kind": "baseline_length_reopened",
                    "reason": REASON_BASELINE_UNSOLVABLE,
                    "solve_status": str(baseline.solve_status),
                })
                baseline = reopened
    except Exception as exc:  # noqa: BLE001 - 基线构造异常：整轮 ENGINE_ERROR
        result.notes.append({"kind": "baseline", "reason": REASON_EXCEPTION,
                             "error": f"{type(exc).__name__}: {exc}"})
        _all_targets(STATUS_ENGINE_ERROR, REASON_EXCEPTION)
        return result
    if not baseline.ok:
        reason = (REASON_CONVERSION_FAILED if baseline.conversions
                  else REASON_BASELINE_UNSOLVABLE)
        result.notes.append({
            "kind": "baseline",
            "reason": reason,
            "solve_status": str(baseline.solve_status),
            "conversions": baseline.conversions,
            "error": baseline.error,
        })
        _all_targets(STATUS_ENGINE_ERROR if baseline.conversions or baseline.error
                     else STATUS_GAP, reason)
        return result

    def _length_ladder(candidate: int, upper: Optional[int] = None) -> List[int]:
        """退档用的长度探测序列：候选上界向下取常见档位（约束不一定单调，不做二分）。"""
        top = max(1, int(upper if upper is not None else candidate))
        values = {top, 128, 64, 32, 16, 8, 4, 2, 1}
        return sorted((v for v in values if 1 <= v <= top), reverse=True)

    def _axes_for(target) -> List[Optional[int]]:
        """需要枚举承载轴的种类返回 ``0..ndim-1``；其余返回 ``[None]``。"""
        if target.kind in (KIND_EMPTY, KIND_BOUNDARY_TOP):
            return list(range(int(target.ndim or 0)))
        return [None]

    def _minimal_pins(target, axis, level: int, partners) -> List[InterParamConstraint]:
        """把规则未规定的自由度钉到最小。

        level 2：所有非主 Tensor 钉基线 shape；
        level 1：非伙伴张量加元素数上限 prod(shape) <= NON_MAIN_ELEMENT_CAP；
        level 0：只钉规则要求。钉最小不可行时由调用方回退,不产生假 EXEMPT。
        """
        pins: List[InterParamConstraint] = []
        if target.kind in (KIND_EMPTY, KIND_CONTENT, KIND_LIST_LENGTH):
            shape = _initial_shape_for(target, axis)
            if shape is not None:
                pins.append(_pin(main_name, f"{main_name}.shape == {list(shape)}"))
        if level >= 2:
            for name, shape in baseline_shapes.items():
                if name != main_name:
                    pins.append(_pin(name, f"{name}.shape == {list(shape)}"))
        elif level == 1:
            for name in baseline_shapes:
                if name != main_name and name not in partners:
                    pins.append(_pin(
                        name, f"prod({name}.shape) <= {NON_MAIN_ELEMENT_CAP}"))
        return pins

    def _pins_for(target, axis, length, ceiling, *, lower: Optional[int] = None,
                  minimal: int = 0, partners=()):
        if target.kind == KIND_CONTENT:
            # 内容模式只钉 dtype，shape / rank 交给求解
            pins = [_pin(main_name, f'{main_name}.dtype == "{target.dtype}"')]
        elif target.kind == KIND_LIST_LENGTH:
            # 元素 shape 取首选值只作软初值，不硬钉
            pins = [_pin(main_name, f'{main_name}.dtype == "{target.dtype}"')]
            if lower is not None:
                pins.append(_pin(main_name, f"len({main_name}) >= {int(lower)}"))
            elif length is not None:
                pins.append(_pin(main_name, f"len({main_name}) == {int(length)}"))
        else:
            # level 0 才加逐维上限；level >= 1 用元素数上限更严
            pins = target_pins(target, main_name, axis=axis,
                               ceiling_params=(ceiling if minimal == 0 else ()))
        if minimal:
            pins = list(pins) + _minimal_pins(target, axis, minimal, partners)
        return pins

    def _attempt(target, *, axis, length, lower, ceiling, partners, finalize, case_id,
                 evidence, minimal: int = 0) -> Dict[str, Any]:
        """一次求解尝试。失败返回 ``{"status": ...}``；``finalize`` 成功时带 ``outcome``。"""
        pins = _pins_for(target, axis, length, ceiling, lower=lower, minimal=minimal,
                         partners=partners)
        base = {"axis": axis, "length": length, "lower": lower,
                "minimal": minimal,
                "pins": [p.expr for p in pins]}
        override = {main_name: {"dtype": target.dtype,
                                "shape": _initial_shape_for(target, axis)}}
        if length is not None:
            override[main_name]["length"] = length
        elif lower is not None:
            # 只钉下界时行里的长度留空：行长度会被当成声明长度硬钉
            override[main_name]["length"] = None
        try:
            case = build_baseline_case(effective, operator_name, override=override)
            combos = combinations_from_case(case, effective)
            pinned_rule = rule_with_pins(effective, pins)
            # 闸门只在这一次求解内放宽，退出（含异常）即恢复
            with special_value_solver_scope(
                    allow_zero_dim=(frozenset({main_name} | partners)
                                    if target.kind == KIND_EMPTY else frozenset()),
                    exempt_element_limit=(target.kind == KIND_BOUNDARY_TOP)):
                outcome = _solve(generator, case, pinned_rule, combos, domain)
        except Exception as exc:  # noqa: BLE001 - 单次尝试异常只影响这一次
            return {**base, "status": STATUS_ENGINE_ERROR, "reason": REASON_EXCEPTION,
                    "error": f"{type(exc).__name__}: {exc}"}
        if outcome.conversions:
            return {**base, "status": STATUS_ENGINE_ERROR, "reason": REASON_CONVERSION_FAILED,
                    "conversions": outcome.conversions}
        if outcome.error:
            return {**base, "status": STATUS_ENGINE_ERROR, "reason": REASON_EXCEPTION,
                    "error": outcome.error}
        if not outcome.ok:
            unsat = str(outcome.solve_status) == "unsat"
            return {**base,
                    "status": STATUS_EXEMPT if unsat else STATUS_GAP,
                    "reason": REASON_SOLVER_UNSAT if unsat else REASON_SOLVER_UNKNOWN,
                    "solve_status": str(outcome.solve_status)}
        if not finalize:
            return {**base, "status": "SAT"}

        try:
            corrected = outcome.case
            generator.apply_storage_shapes(corrected, effective)
            generator.apply_derived_scalar_values(corrected, effective)
            corrected.outputs = generator.get_output_param(effective)
            if not derive_reduce_output_shapes(corrected, effective):
                return {**base, "status": STATUS_GAP, "reason": REASON_REDUCE_SHAPE_FAILED}

            # 复核在逻辑视图上做，物理 shape 的转置还原放到复核之后
            corrected_map = _case_input_map(corrected)
            main_entry = corrected_map.get(main_name)
            pre_problems: List[str] = []
            if target.kind == KIND_CONTENT and target.content is not None:
                # 写回前先复核一次；写回前已违反约束记 GAP，不记 EXEMPT
                pre_problems, _ = recheck(corrected, effective, target, main_name,
                                          partners=partners)
                # 强制回写内容模式（tensor 的 range_value 是 Z3 数组，会被求解器覆盖）
                if main_entry is not None:
                    main_entry.range_values = target.content
            problems, unevaluable = recheck(corrected, effective, target, main_name,
                                            partners=partners)
            if target.kind == KIND_CONTENT and target.content is not None:
                if main_entry is not None and main_entry.range_values != target.content:
                    problems.append("content write-back lost")
            if target.kind == KIND_LIST_LENGTH and length is not None and main_entry is not None:
                actual_length = getattr(main_entry, "length", None)
                if int(actual_length or 0) != int(length):
                    problems.append(f"list length {actual_length} != {length}")
            attempt_notes: List[Dict[str, Any]] = []
            if unevaluable:
                attempt_notes.append({"kind": "recheck_unevaluable", "exprs": unevaluable})
            if problems:
                # 内容回写后违反算子值约束 → 目标与算子约束冲突，记 EXEMPT（带证据）
                conflict = target.kind == KIND_CONTENT and not pre_problems and any(
                    str(item).startswith("constraint violated") for item in problems)
                record = {**base, "status": STATUS_EXEMPT if conflict else STATUS_GAP,
                          "reason": REASON_CONTENT_CONFLICT if conflict else REASON_RECHECK_FAILED,
                          "problems": problems}
                if pre_problems:
                    record["pre_write_back_problems"] = pre_problems
                return record

            total_bytes = _case_bytes(corrected)
            metadata_only = total_bytes is not None and total_bytes > byte_limit
            generator.restore_transpose_physical_shape(corrected, effective)
            # 记录实际列表长度（非列表参数为 None）：list(Tensor) 主 Tensor 的元素作用域
            # 目标没有单独解长度，长度来自基线 / 求解结果，不能写成 None。
            actual_length = getattr(main_entry, "length", None)
            recorded_length = (actual_length if isinstance(actual_length, int)
                               and not isinstance(actual_length, bool) else length)
            payload = corrected.model_dump()
            payload["id"] = case_id
            payload["special_value"] = _special_value_block(
                target, axis=axis, metadata_only=metadata_only,
                tensor_bytes=total_bytes, byte_limit=byte_limit,
                reason=("INPUT_RESOURCE_LIMIT_EXCEEDED" if metadata_only else ""))
            payload["special_value"]["length"] = recorded_length
        except Exception as exc:  # noqa: BLE001 - 收尾异常只影响这一次尝试
            return {**base, "status": STATUS_ENGINE_ERROR, "reason": REASON_EXCEPTION,
                    "error": f"{type(exc).__name__}: {exc}"}
        return {
            **base, "status": "HIT",
            "outcome": TargetOutcome(
                target_id=target.target_id, rule_id=target.rule_id, kind=target.kind,
                status=(STATUS_METADATA_ONLY if metadata_only else STATUS_HIT),
                reason="", evidence={**evidence, "length": recorded_length},
                case=payload, case_id=case_id, axis=axis, notes=attempt_notes),
        }

    def _attempt_minimal_first(target, **kwargs) -> Dict[str, Any]:
        """按最小阶梯求解：2 → 1 → 0，取第一个可行结果；全部不可行按最后一级归类。"""
        failed: List[Dict[str, Any]] = []
        for level in (2, 1, 0):
            record = _attempt(target, minimal=level, **kwargs)
            if record.get("outcome") is not None or record["status"] == "SAT":
                outcome = record.get("outcome")
                if outcome is not None:
                    note: Dict[str, Any] = {"kind": "minimal_pins", "level": level}
                    if failed:
                        note["failed_levels"] = failed
                    outcome.notes = list(outcome.notes) + [note]
                return record
            failed.append({"level": level, "status": record["status"],
                           "reason": record.get("reason", "")})
        record["relaxed_from"] = failed[:-1]
        return record

    def _search_list_length(target, evidence, case_id, attempts, extra_evidence, partners):
        """求 list 最大可行长度；全部不可行返回 None。

        先精确探候选上界；不可行时对“存在可行长度 >= v”二分，再精确求解；
        二分被打断时退回档位逐个精确求解，并记 complete=False。
        """
        candidate = max(1, int(target.extra.get("length_upper_candidate") or 1))
        search: Dict[str, Any] = {"candidate": candidate, "probes": [], "complete": False}
        clamps: Dict[str, int] = {}

        def _note_clamps() -> None:
            for name, bound in _engineering_length_clamps(
                    CapturingCaseGenerator.last_utils).items():
                if name == main_name and bound < candidate:
                    clamps[name] = min(clamps.get(name, bound), bound)

        def _exact(value: int) -> Dict[str, Any]:
            record = _attempt_minimal_first(
                target, axis=None, length=value, lower=None, ceiling=(),
                partners=partners, finalize=True, case_id=case_id, evidence=evidence)
            _note_clamps()
            return record

        def _lower(value: int) -> Dict[str, Any]:
            record = _attempt_minimal_first(
                target, axis=None, length=None, lower=value, ceiling=(),
                partners=partners, finalize=False, case_id=None, evidence=evidence)
            _note_clamps()
            search["probes"].append({"lower": value, "status": record["status"],
                                     "reason": record.get("reason", "")})
            return record

        chosen: Optional[int] = None
        record = _exact(candidate)
        if "outcome" in record:
            chosen = candidate
            search["complete"] = True
        else:
            attempts.append(record)
            finished = False
            if record["status"] == STATUS_EXEMPT:
                first = _lower(1)
                if first["status"] == "SAT":
                    low, high = 1, candidate
                    interrupted = False
                    while high - low > 1:
                        middle = (low + high) // 2
                        status = _lower(middle)["status"]
                        if status == "SAT":
                            low = middle
                        elif status == STATUS_EXEMPT:
                            high = middle
                        else:
                            interrupted = True
                            break
                    record = _exact(low)
                    if "outcome" in record:
                        chosen = low
                        search["complete"] = not interrupted
                        finished = True
                    else:
                        attempts.append(record)
                        if interrupted:
                            for value in _length_ladder(candidate, upper=high - 1):
                                if not low < value < high:
                                    continue
                                record = _exact(value)
                                if "outcome" in record:
                                    chosen = value
                                    break
                                attempts.append(record)
                        finished = True
                else:
                    attempts.append(first)
                    if first["status"] == STATUS_EXEMPT:
                        # 连“存在长度 >= 1”都 unsat：任何长度都不可行，不必再逐个档位重试
                        finished = True
            if chosen is None and not finished:
                for value in _length_ladder(candidate)[1:]:
                    record = _exact(value)
                    if "outcome" in record:
                        chosen = value
                        break
                    attempts.append(record)

        extra_evidence["length_search"] = {**search, "chosen": chosen}
        if chosen is None:
            return None
        outcome = record["outcome"]
        outcome.notes = list(outcome.notes) + [{"kind": "length_search", **search,
                                                "chosen": chosen}]
        for name, bound in sorted(clamps.items()):
            if chosen is not None and int(chosen) < int(bound):
                # 已证实的最大可行长度小于工程限额：限制来自算子约束，不是被限额挡住
                continue
            outcome.notes.append({
                "kind": "length_upper_blocked",
                "candidate": candidate,
                "blocked_by": "engineering_limit",
                "param": name,
                "limit": bound,
                "expr": f"len({name}) <= {bound}",
                "detail": ("sum 窗口静态展开上限（MAX_STATIC_UNROLL）注入的工程限额；"
                           "工程限额不算豁免理由，最大可行长度未证实"),
            })
        return outcome

    def _run_target(target, evidence, case_id) -> TargetOutcome:
        if target.dtype not in solver_dtypes:
            return TargetOutcome(
                target_id=target.target_id, rule_id=target.rule_id, kind=target.kind,
                status=STATUS_ENGINE_ERROR, reason=REASON_DTYPE_NOT_SUPPORTED,
                evidence={**evidence, "solver_supported": sorted(solver_dtypes)})
        if target.kind == KIND_CONTENT and target.mode == "random_inf_range":
            # ATK 的 range_values 数组是区间不是取值集合，无法表达有限值与 ±Inf 混合
            return TargetOutcome(
                target_id=target.target_id, rule_id=target.rule_id, kind=target.kind,
                status=STATUS_NOT_CONSTRUCTIBLE, reason=REASON_ATK_CANNOT_EXPRESS,
                evidence={**evidence, "probe": "P2c/P2d/P2e",
                          "detail": "range_values 数组=区间（非取值集合）；≥3 元素含 ±inf → "
                                    "全非有限值；outlier_values 含 inf → 建数据集失败"})

        ceiling_params = top_ceiling_params if target.kind == KIND_BOUNDARY_TOP else ()

        attempts: List[Dict[str, Any]] = []
        extra_evidence: Dict[str, Any] = {}
        if target.kind == KIND_LIST_LENGTH:
            outcome = _search_list_length(target, evidence, case_id, attempts, extra_evidence,
                                          partners)
            if outcome is not None:
                return outcome
        else:
            for axis in _axes_for(target):
                record = _attempt_minimal_first(
                    target, axis=axis, length=None, lower=None,
                    ceiling=ceiling_params, partners=partners,
                    finalize=True, case_id=case_id, evidence=evidence)
                outcome = record.pop("outcome", None)
                if outcome is not None:
                    return outcome
                attempts.append(record)

        # 全部变体都失败时，只有所有尝试都 unsat 才算 EXEMPT；有任意 unknown / 失败记 GAP / ENGINE_ERROR
        statuses = {item["status"] for item in attempts}
        if STATUS_ENGINE_ERROR in statuses:
            status = STATUS_ENGINE_ERROR
            reason = next(item["reason"] for item in attempts
                          if item["status"] == STATUS_ENGINE_ERROR)
        elif STATUS_GAP in statuses:
            status = STATUS_GAP
            reason = next(item["reason"] for item in attempts
                          if item["status"] == STATUS_GAP)
        elif STATUS_EXEMPT in statuses:
            status, reason = STATUS_EXEMPT, REASON_SOLVER_UNSAT
        else:
            status = STATUS_GAP
            reason = attempts[0]["reason"] if attempts else REASON_SOLVER_UNKNOWN
        return TargetOutcome(
            target_id=target.target_id, rule_id=target.rule_id, kind=target.kind,
            status=status, reason=reason,
            evidence={
                **evidence,
                **extra_evidence,
                "kind": ("z3_unsat" if status == STATUS_EXEMPT
                         else "engine_error" if status == STATUS_ENGINE_ERROR
                         else "z3_unknown"),
                "attempts": attempts,
                "constraints": [
                    {"id": getattr(c, "id", None), "expr": getattr(c, "expr", None),
                     "src_txt_line": list(getattr(c, "src_txt_line", []) or [])}
                    for c in (getattr(effective, "constraints_in_parameters", None) or [])
                ],
            })

    case_index = 0
    planned_total = sum(1 for t in target_set.targets if t.status == STATUS_PLANNED)
    if on_target is not None:
        on_target(0, planned_total)
    for target in target_set.targets:
        if target.status != STATUS_PLANNED:
            continue
        evidence = {"dtype": target.dtype, "ndim": target.ndim, "mode": target.mode}
        try:
            outcome = _run_target(target, evidence, case_index)
        except Exception as exc:  # noqa: BLE001 - 单目标异常不拖垮整轮生成
            outcome = TargetOutcome(
                target_id=target.target_id, rule_id=target.rule_id, kind=target.kind,
                status=STATUS_ENGINE_ERROR, reason=REASON_EXCEPTION,
                evidence={**evidence, "error": f"{type(exc).__name__}: {exc}"})
        if outcome.case is not None:
            outcome.case_id = case_index
            outcome.case["id"] = case_index
            case_index += 1
        result.outcomes.append(outcome)
        if on_target is not None:
            on_target(len(result.outcomes), planned_total)

    return result
