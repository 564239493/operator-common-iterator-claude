"""规则配置、参数声明解析、配额算法、上限与可行性判定。"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List, Mapping, Iterable

import yaml

from agent.generators.atk_common_utils.case_config import InputCaseConfig
from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.data_definition.constants import DataMatchMap, ParamModelConfig

# ---- 规则配置 ----
DEFAULT_SPEC_PATH = Path(__file__).resolve().parents[1] / "configs" / "atk_coverage_v2.json"

_QUOTA_METRICS = {"share"}
_RATIO_METRICS = {"uniqueness", "ratio", "coverage"}


class SpecError(RuntimeError):
    """规范文件结构错误。"""


@dataclass(frozen=True)
class RuleSpec:
    id: str
    index: int
    implemented: bool
    metric: str
    weights: Any = None
    threshold: Optional[float] = None
    threshold_ratio: Optional[float] = None
    buckets: Tuple[Tuple[int, int], ...] = ()
    distributions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    limit_gib: Optional[float] = None
    reason: str = ""


@dataclass(frozen=True)
class Spec:
    version: str
    tolerance: float
    preferred_axis_values: Tuple[int, ...]
    rules: Tuple[RuleSpec, ...]
    sha256: str

    def rule(self, rule_id: str) -> RuleSpec:
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        raise SpecError(f"unknown rule id: {rule_id}")

    def rule_by_index(self, index: int) -> RuleSpec:
        for rule in self.rules:
            if rule.index == index:
                return rule
        raise SpecError(f"unknown rule index: {index}")


def _check_rule(raw: Any, seen_ids: set, seen_index: set) -> RuleSpec:
    if not isinstance(raw, dict):
        raise SpecError(f"rule must be a mapping, got {type(raw).__name__}")
    rule_id = raw.get("id")
    index = raw.get("index")
    metric = raw.get("metric")
    if not isinstance(rule_id, str) or not rule_id:
        raise SpecError("rule.id must be a non-empty string")
    if not isinstance(index, int) or isinstance(index, bool):
        raise SpecError(f"rule {rule_id}: index must be an int")
    if rule_id in seen_ids:
        raise SpecError(f"duplicate rule id: {rule_id}")
    if index in seen_index:
        raise SpecError(f"duplicate rule index: {index}")
    if not isinstance(metric, str) or not metric:
        raise SpecError(f"rule {rule_id}: metric must be a non-empty string")

    implemented = bool(raw.get("implemented", True))
    weights = raw.get("weights")
    threshold = raw.get("threshold")
    threshold_ratio = raw.get("threshold_ratio")
    buckets = raw.get("buckets") or []
    distributions = raw.get("distributions") or {}
    limit_gib = raw.get("limit_gib")

    if implemented:
        if metric in _QUOTA_METRICS:
            if weights != "equal":
                if not isinstance(weights, dict) or not weights:
                    raise SpecError(f"rule {rule_id}: weights must be 'equal' or a non-empty mapping")
                for key, value in weights.items():
                    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                        raise SpecError(f"rule {rule_id}: weight for {key} must be a positive number")
        elif metric in _RATIO_METRICS:
            if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) \
                    or not (0 < float(threshold) <= 1):
                raise SpecError(f"rule {rule_id}: threshold must be in (0, 1]")
        elif metric == "presence_min":
            if not isinstance(threshold_ratio, (int, float)) or not (0 < float(threshold_ratio) <= 1):
                raise SpecError(f"rule {rule_id}: threshold_ratio must be in (0, 1]")
        elif metric == "byte_limit":
            if not isinstance(limit_gib, (int, float)) or limit_gib <= 0:
                raise SpecError(f"rule {rule_id}: limit_gib must be positive")
        elif metric == "count":
            pass
        else:
            raise SpecError(f"rule {rule_id}: unknown metric {metric}")

    if buckets:
        buckets_norm = []
        for bucket in buckets:
            if not (isinstance(bucket, (list, tuple)) and len(bucket) == 2):
                raise SpecError(f"rule {rule_id}: each bucket must be [lo, hi]")
            lo, hi = bucket
            if not isinstance(lo, int) or not isinstance(hi, int) or lo > hi or lo < 1:
                raise SpecError(f"rule {rule_id}: bucket invalid: {bucket}")
            buckets_norm.append((lo, hi))
        buckets = tuple(buckets_norm)

    if not isinstance(distributions, dict):
        raise SpecError(f"rule {rule_id}: distributions must be a mapping")

    return RuleSpec(
        id=rule_id,
        index=index,
        implemented=implemented,
        metric=metric,
        weights=weights,
        threshold=float(threshold) if threshold is not None else None,
        threshold_ratio=float(threshold_ratio) if threshold_ratio is not None else None,
        buckets=buckets,
        distributions=distributions,
        limit_gib=float(limit_gib) if limit_gib is not None else None,
        reason=str(raw.get("reason", "")),
    )


def load_spec(path: Optional[str] = None) -> Spec:
    """加载并校验规范文件。任何结构错误都抛 SpecError。"""
    spec_path = Path(path) if path else DEFAULT_SPEC_PATH
    try:
        data_bytes = spec_path.read_bytes()
    except OSError as exc:
        raise SpecError(f"cannot read spec file {spec_path}: {exc}") from exc
    try:
        text = data_bytes.decode("utf-8")
        if spec_path.suffix.lower() in (".yaml", ".yml"):
            # 自定 --spec 时可读 YAML
            raw = yaml.safe_load(text)
        else:
            # 规则配置以 JSON 存放；JSON 的 weights 键是字符串，weight_for
            # 同时接受 int 与 str 键
            raw = json.loads(text)
    except Exception as exc:  # noqa: BLE001 - 解析失败一律 fail-closed
        raise SpecError(f"invalid spec JSON in {spec_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise SpecError("spec root must be a mapping")

    version = raw.get("version")
    if not isinstance(version, str) or not version:
        raise SpecError("spec.version must be a non-empty string")

    params = raw.get("parameters") or {}
    tolerance = params.get("tolerance") if isinstance(params, dict) else None
    if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool) \
            or not (0 < float(tolerance) < 1):
        raise SpecError("parameters.tolerance must be in (0, 1)")

    preferred = raw.get("preferred_axis_values")
    if not isinstance(preferred, list) or not preferred:
        raise SpecError("preferred_axis_values must be a non-empty list")
    preferred_norm = []
    for value in preferred:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise SpecError(f"preferred_axis_values contains invalid value: {value!r}")
        preferred_norm.append(value)

    rules_raw = raw.get("rules")
    if not isinstance(rules_raw, list) or not rules_raw:
        raise SpecError("rules must be a non-empty list")
    seen_ids: set = set()
    seen_index: set = set()
    rules = []
    for raw_rule in rules_raw:
        rule = _check_rule(raw_rule, seen_ids, seen_index)
        seen_ids.add(rule.id)
        seen_index.add(rule.index)
        rules.append(rule)

    digest = hashlib.sha256(data_bytes).hexdigest()
    return Spec(
        version=version,
        tolerance=float(tolerance),
        preferred_axis_values=tuple(preferred_norm),
        rules=tuple(rules),
        sha256=digest,
    )

# ---- 配额算法 ----
def judgment_band(q: float, tau: float) -> tuple[int, int]:
    """规范判定带 [floor(q(1-τ)), ceil(q(1+τ))]。"""
    return math.floor(q * (1.0 - tau)), math.ceil(q * (1.0 + tau))


def quota_targets(n: int, weights: Mapping[Any, float], tau: float):
    """按权重把 n 分给各取值的期望条数 q 与判定带，返回 (q, bands)。"""
    total = sum(weights.values())
    q = {k: (n * w / total if total > 0 else 0.0) for k, w in weights.items()}
    bands = {k: judgment_band(v, tau) for k, v in q.items()}
    return q, bands


def weight_for(weights: Any, value: Any) -> float:
    """取值在权重表里的权重；查不到（等权、非映射、缺键）按 1.0。"""
    if weights == "equal" or not isinstance(weights, dict):
        return 1.0
    if value in weights:
        return float(weights[value])
    text = str(value)
    if text in weights:
        return float(weights[text])
    if text.upper() in weights:
        return float(weights[text.upper()])
    try:
        number = int(text)
        if number in weights:
            return float(weights[number])
    except ValueError:
        pass
    return 1.0


def apportion_largest_remainder(n: int, weights: Mapping[Any, float]) -> Dict[Any, int]:
    """最大余数法：按权重把 n 分成整数，和恰为 n；权重为 0 的跳过。"""
    items = [(key, float(w)) for key, w in weights.items() if float(w) > 0]
    total = sum(w for _, w in items)
    if n <= 0 or not items or total <= 0:
        return {key: 0 for key in weights}
    exact = {key: n * w / total for key, w in items}
    base = {key: math.floor(value) for key, value in exact.items()}
    remainder = n - sum(base.values())
    order = sorted(items, key=lambda kv: (-(exact[kv[0]] - base[kv[0]]), str(kv[0])))
    for key, _ in order[:remainder]:
        base[key] += 1
    return base


def fair_sequence(n: int, counts: Mapping[Any, int], rng: Optional[random.Random] = None) -> List[Any]:
    """把各类别计数排成长度 n 的序列，尽量交错（均衡的部分执行）。

    每一步取“剩余最多”的类别；并列时取“已用最少”的类别。最后用 rng 打散
    以降低不同维度之间的相关性（各类别的边缘计数保持不变）。
    """
    if n <= 0:
        return []
    remaining = {key: int(count) for key, count in counts.items() if int(count) > 0}
    if sum(remaining.values()) != n:
        # 容错：不匹配时按剩余量补齐
        diff = n - sum(remaining.values())
        if diff > 0:
            first = next(iter(remaining), None)
            if first is not None:
                remaining[first] += diff
    used = {key: 0 for key in remaining}
    order = {key: idx for idx, key in enumerate(remaining)}
    sequence: List[Any] = []
    while remaining:
        key = max(
            remaining,
            key=lambda k: (remaining[k], -used[k], -order[k]),
        )
        sequence.append(key)
        remaining[key] -= 1
        used[key] += 1
        if remaining[key] <= 0:
            del remaining[key]
    if rng is not None:
        rng.shuffle(sequence)
    return sequence


def derive_seed(seed: int, *parts: Any) -> int:
    """由种子与标签派生子种子（稳定、跨进程可复现）。"""
    text = "|".join([str(seed)] + [str(part) for part in parts])
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)

# ---- 参数声明解析 ----
def _as_list(value: Any) -> List[Any]:
    """声明里的取值字段（dtype、dimensions、array_length 等）统一成列表；None 视为空。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


FLOAT_DTYPES = {
    "fp16", "fp32", "fp64", "bf16", "float", "double", "hifloat8",
    "float8_e5m2", "float8_e4m3fn", "float8_e8m0", "float6_e3m2",
    "float6_e2m3", "float4_e2m1", "float4_e1m2",
}
INT_DTYPES = {
    "int", "int4", "int8", "int16", "int32", "int64",
    "uint4", "uint8", "uint16", "uint32", "uint64",
}
UNSIGNED_INT_DTYPES = {"uint", "uint4", "uint8", "uint16", "uint32", "uint64"}
NUMERIC_DTYPES = FLOAT_DTYPES | INT_DTYPES
STRING_DTYPES = {"string"}
BOOL_DTYPES = {"bool"}


def normalize_dtype(raw: Any, atk_type: str) -> Any:
    """把约束里的原始 dtype 归一成模型里的取值（fp16/fp32/int64/string/...）。"""
    if not isinstance(raw, str):
        return raw
    table = (DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP
             if atk_type in ParamModelConfig.TENSOR_ATK_TYPE
             else DataMatchMap.ACL_DTYPE_TRANSFER_SCALAR_MAP)
    return table.get(raw, table.get(raw.upper(), raw.lower()))


def enum_value_key(value: Any) -> Any:
    """枚举取值按含义比较的键：声明里的 FLOAT16 和用例里的 fp16 归成同一个取值。

    只归一 dtype 名字（标量 dtype 映射表里有的写法）；其它字符串按原样区分大小写。
    """
    if not isinstance(value, str):
        return value
    table = DataMatchMap.ACL_DTYPE_TRANSFER_SCALAR_MAP
    if value in table:
        return str(table[value])
    if value.upper() in table:
        return str(table[value.upper()])
    return value


_NORMALIZED_FLOAT_DTYPES = frozenset(str(normalize_dtype(v, "tensor")) for v in FLOAT_DTYPES)


def is_float_dtype(dtypes: Any) -> bool:
    """dtype（单个或集合）里有没有浮点；写法先按模型取值归一再判断。"""
    if isinstance(dtypes, str) or not isinstance(dtypes, (list, tuple, set, frozenset)):
        dtypes = (dtypes,)
    return any(isinstance(d, str) and str(normalize_dtype(d, "tensor")) in _NORMALIZED_FLOAT_DTYPES
               for d in dtypes)


def is_numeric_dtype(dtypes: Any) -> bool:
    """dtype 集合是不是纯数值：含 string/bool 时不算（即使同时含数值 dtype）。"""
    values = list(dtypes)
    if not values:
        return False
    if any(str(d) in STRING_DTYPES or str(d) in BOOL_DTYPES for d in values):
        return False
    return any(str(d) in NUMERIC_DTYPES for d in values)


def _unwrap(param_name: str, attrs: Any, field_name: str) -> Tuple[Any, Optional[str]]:
    attr = getattr(attrs, field_name, None)
    if attr is None:
        return None, None
    try:
        value, value_type = DataHandleUtil.get_relevant_attribute_value(param_name, attr, field_name)
    except Exception:  # noqa: BLE001 - 属性形状异常按缺失处理
        return None, None
    return value, value_type


@dataclass(frozen=True)
class ParamInfo:
    name: str
    origin: str  # input / output
    atk_type: str  # tensor / tensors / scalar / scalars / attr / attrs
    is_optional: bool
    dtype_values: Tuple[Any, ...]
    dimension_values: Tuple[int, ...]
    format_values: Tuple[str, ...]
    allowed_values: Tuple[Any, ...]
    allowed_type: Optional[str]

    @property
    def is_tensor(self) -> bool:
        return self.atk_type == "tensor"

    @property
    def is_list_tensor(self) -> bool:
        return self.atk_type == "tensors"

    @property
    def is_scalar(self) -> bool:
        return self.atk_type in ParamModelConfig.SCALAR_ATK_TYPE

    @property
    def is_numeric_scalar(self) -> bool:
        if not self.is_scalar:
            return False
        if not self.dtype_values:
            return False
        return is_numeric_dtype(self.dtype_values)

    @property
    def is_float_tensor(self) -> bool:
        return (self.is_tensor or self.is_list_tensor) and is_float_dtype(self.dtype_values)


@dataclass(frozen=True)
class SubjectIndex:
    params: Dict[str, ParamInfo]
    tensors: Tuple[ParamInfo, ...]
    list_tensors: Tuple[ParamInfo, ...]
    optional_params: Tuple[ParamInfo, ...]
    scalar_params: Tuple[ParamInfo, ...]
    enum_params: Tuple[ParamInfo, ...]
    float_tensor_params: Tuple[ParamInfo, ...]

    def by_name(self, name: str) -> Optional[ParamInfo]:
        return self.params.get(name)


def build_subject_index(effective_rule: Any, model: Optional[Dict[str, Any]] = None) -> SubjectIndex:
    """从（已选平台、已展开的）约束对象与模型构建主体索引。

    model 为 ``CombinationInputGenerate.generate_combination_input_data()`` 的返回值，
    若提供则 dtype / dimension / format / range_value 域以模型（已过 dtype/format 支持度
    约束与派生长度处理）为准；否则使用约束声明本身。
    """
    model_params = (model or {}).get("parameters") or {}
    params: Dict[str, ParamInfo] = {}

    for origin, section in (("input", getattr(effective_rule, "inputs", None) or {}),
                            ("output", getattr(effective_rule, "outputs", None) or {})):
        for name, attrs in section.items():
            if attrs is None or not hasattr(attrs, "type"):
                continue
            orig_type, _ = _unwrap(name, attrs, "type")
            platform_attrs = attrs
            atk_type = DataMatchMap.ACL_TYPE_TRANSFER_ATK_MAP.get(orig_type, "attr")
            dtype_raw, _ = _unwrap(name, attrs, "dtype")
            if not isinstance(dtype_raw, list):
                dtype_raw = [dtype_raw] if dtype_raw is not None else []
            dtype_values = tuple(
                normalize_dtype(value, atk_type) for value in dtype_raw if value is not None
            )
            model_domain = model_params.get(name) or {}
            if isinstance(model_domain.get("dtype"), list) and model_domain["dtype"]:
                # 模型域优先（已按平台支持度收敛）；与声明域取交集，模型域为空时退回声明域
                declared = set(dtype_values)
                model_dtype = tuple(normalize_dtype(value, atk_type) for value in model_domain["dtype"])
                if declared:
                    intersection = tuple(v for v in model_dtype if v in declared)
                    dtype_values = intersection or model_dtype
                else:
                    dtype_values = model_dtype

            dim_raw, _ = _unwrap(name, attrs, "dimensions")
            dim_values: Tuple[int, ...] = ()
            if isinstance(dim_raw, list):
                dim_values = tuple(int(v) for v in dim_raw if isinstance(v, int))
            elif isinstance(dim_raw, int):
                dim_values = (dim_raw,)
            if isinstance(model_domain.get("dimension"), list) and model_domain["dimension"]:
                model_dim = tuple(int(v) for v in model_domain["dimension"] if isinstance(v, int))
                if dim_values:
                    dim_values = tuple(v for v in model_dim if v in set(dim_values)) or model_dim
                else:
                    dim_values = model_dim

            format_raw, _ = _unwrap(name, attrs, "format")
            format_values: Tuple[str, ...] = ()
            if isinstance(format_raw, list):
                format_values = tuple(str(v) for v in format_raw if isinstance(v, str))
            elif isinstance(format_raw, str):
                format_values = (format_raw,)
            if isinstance(model_domain.get("format"), list) and model_domain["format"]:
                format_values = tuple(str(v) for v in model_domain["format"])

            allowed, allowed_type = _unwrap(name, attrs, "allowed_range_value")
            allowed_values: Tuple[Any, ...] = ()
            if isinstance(allowed, list):
                allowed_values = tuple(allowed)
            elif allowed is not None:
                allowed_values = (allowed,)

            optional_raw, _ = _unwrap(name, attrs, "is_optional")
            is_optional = bool(optional_raw) if isinstance(optional_raw, bool) else False

            params[name] = ParamInfo(
                name=name,
                origin=origin,
                atk_type=atk_type,
                is_optional=is_optional,
                dtype_values=dtype_values,
                dimension_values=dim_values,
                format_values=format_values,
                allowed_values=allowed_values,
                allowed_type=allowed_type,
            )

    tensor_params = tuple(p for p in params.values() if p.is_tensor)
    list_tensors = tuple(p for p in params.values() if p.is_list_tensor)
    optional_params = tuple(
        p for p in params.values() if p.origin == "input" and p.is_optional
    )
    scalar_params = tuple(
        p for p in params.values()
        if p.is_numeric_scalar and p.allowed_type != "enum"
    )
    enum_params = tuple(
        p for p in params.values()
        if p.allowed_type == "enum" and p.allowed_values and p.is_scalar
    )
    float_tensor_params = tuple(
        p for p in params.values() if p.is_float_tensor
    )
    return SubjectIndex(
        params=params,
        tensors=tensor_params,
        list_tensors=list_tensors,
        optional_params=optional_params,
        scalar_params=scalar_params,
        enum_params=enum_params,
        float_tensor_params=float_tensor_params,
    )


def constraint_exprs(rule: Any) -> List[str]:
    """约束表达式原文列表（空白表达式不算）。

    ``rule`` 可以是带 ``constraints_in_parameters`` 的规则对象，也可以直接是约束条目列表；
    约束条目可以是对象（``.expr``）或字典（``["expr"]``）。
    """
    items = rule if isinstance(rule, (list, tuple)) else (
        getattr(rule, "constraints_in_parameters", None) or [])
    exprs: List[str] = []
    for item in items:
        expr = getattr(item, "expr", None)
        if expr is None and isinstance(item, dict):
            expr = item.get("expr")
        if isinstance(expr, str) and expr.strip():
            exprs.append(expr)
    return exprs


def flatten_inputs(inputs: Any) -> List[Any]:
    """把 case.inputs（可能是嵌套 list）摊平成一维输入列表。"""
    result: List[Any] = []
    if inputs is None:
        return result
    for entry in inputs:
        if isinstance(entry, (list, tuple)):
            result.extend(flatten_inputs(entry))
        else:
            result.append(entry)
    return result


def output_tensor_names(params: Iterable[Any]) -> set:
    """输出张量参数名集合（origin=output 且是张量或列表张量）。"""
    return {p.name for p in params
            if p.origin == "output" and (p.is_tensor or p.is_list_tensor)}


# ---------------------------------------------------------------------------
# 派生参数识别（复用求解器的保守识别）
# ---------------------------------------------------------------------------
def detect_derived_params(effective_rule: Any) -> set:
    try:
        from agent.generators.param_constraint_solve.param_constraint_utils import ParamConstraintUtils

        constraints = getattr(effective_rule, "constraints_in_parameters", None) or []
        universe = set((getattr(effective_rule, "inputs", None) or {}).keys()) | set(
            (getattr(effective_rule, "outputs", None) or {}).keys())
        derived = ParamConstraintUtils._detect_derived_params(constraints, universe)
        return set(derived or set())
    except Exception:  # noqa: BLE001 - 识别失败不阻断主流程
        return set()


class CoverageInputCaseConfig(InputCaseConfig):
    """ATK 覆盖规则 v2 自己的 InputCaseConfig 子类。

    规则 20 的 `element_shapes` 字段只加在这个子类上：不带 --atk-coverage 的用例用基类
    `InputCaseConfig`，model_dump_json 不会多出 `"element_shapes": null`。
    """

    # 规则 20：list(Tensor) 逐元素 shape（None = 各元素共用公共 shape）
    element_shapes: Optional[List[Optional[List[int]]]] = None


# ---- 上限与可行性 ----
# dtype → 单元素字节数（保守取整，用于 32 GiB 上限）
DTYPE_BYTES = {
    "int4": 1, "uint4": 1, "int8": 1, "uint8": 1, "bool": 1, "string": 1,
    "int16": 2, "uint16": 2, "fp16": 2, "bf16": 2, "half": 2,
    "int32": 4, "uint32": 4, "fp32": 4, "float": 4,
    "int64": 8, "uint64": 8, "fp64": 8, "double": 8, "complex64": 8,
    "hifloat8": 1, "float8_e5m2": 1, "float8_e4m3fn": 1, "float8_e8m0": 1,
    "float6_e3m2": 1, "float6_e2m3": 1, "float4_e2m1": 1, "float4_e1m2": 1,
    "complex128": 16,
}
DEFAULT_DTYPE_BYTES = 8

# 元素数 / 字节上限（与求解器一致）
ELEMENT_LIMIT = ParamModelConfig.TENSOR_TENSOR_ELEMENT_LIMIT  # 2^31
LIST_ELEMENT_LIMIT = ParamModelConfig.TENSOR_LIST_TOTAL_ELEMENT_LIMIT  # 2.5e9
BYTE_LIMIT = 32 * 1024 ** 3
# 覆盖规则路径（--atk-coverage）的单维上限：39 个优选轴值里最大的；不加参数时求解器仍按 65535
ATK_COVERAGE_SHAPE_DIM_CAP = 262145


def dtype_bytes(dtype: Any) -> int:
    if not isinstance(dtype, str):
        return DEFAULT_DTYPE_BYTES
    return DTYPE_BYTES.get(dtype.lower(), DTYPE_BYTES.get(dtype, DEFAULT_DTYPE_BYTES))


def _entry_field(entry: Any, name: str) -> Any:
    """条目字段：对象按属性取，字典按键取。"""
    if isinstance(entry, dict):
        return entry.get(name)
    return getattr(entry, name, None)


def tensor_entry_bytes(entry: Any, *, element_shapes: bool = True,
                       positive_dims: bool = True) -> Optional[int]:
    """一个张量条目的字节数；非张量条目为 0；判不了返回 None。

    ``element_shapes`` 为真时，有逐元素 shape（规则 20）就按逐元素求和；``positive_dims``
    为真时要求每一维都是正整数，否则判不了。
    """
    ptype = _entry_field(entry, "type")
    if ptype not in ("tensor", "tensors"):
        return 0
    dtype_size = dtype_bytes(_entry_field(entry, "dtype"))
    if element_shapes:
        shapes = _entry_field(entry, "element_shapes")
        if isinstance(shapes, list) and shapes:
            total = 0
            for shape in shapes:
                if not isinstance(shape, list):
                    return None
                product = 1
                for dim in shape:
                    if positive_dims and (not isinstance(dim, int) or dim <= 0):
                        return None
                    product *= dim
                total += product * dtype_size
            return total
    shape = _entry_field(entry, "shape")
    if not isinstance(shape, list):
        return None
    product = 1
    for dim in shape:
        if positive_dims and (not isinstance(dim, int) or dim <= 0):
            return None
        product *= dim
    length = _entry_field(entry, "length")
    if ptype == "tensors" and isinstance(length, int) and length > 1:
        product *= length
    return product * dtype_size


def case_tensor_bytes(entries: Iterable[Any], *, element_shapes: bool = True,
                      positive_dims: bool = True) -> Optional[int]:
    """一条用例的张量字节数合计；任何一个条目判不了就返回 None。"""
    total = 0
    for entry in entries:
        value = tensor_entry_bytes(entry, element_shapes=element_shapes,
                                   positive_dims=positive_dims)
        if value is None:
            return None
        total += value
    return total


def byte_limit_bytes(spec: Any) -> int:
    """规范里的张量字节上限（字节）；规范没有这条规则时按 32 GiB。"""
    try:
        limit_gib = spec.rule("tensorlist_byte_limit.v1").limit_gib or 32
    except Exception:  # noqa: BLE001 - 规范缺这条规则时按 32 GiB
        limit_gib = 32
    return int(float(limit_gib) * 1024 ** 3)


def declared_bounds(allowed_type: Any, allowed_values: Any) -> Optional[Tuple[float, float]]:
    """声明区间（allowed_range_value type=range）的并集外沿；没有声明区间返回 None。"""
    if allowed_type != "range":
        return None
    lows, highs = [], []
    for item in allowed_values or ():
        if isinstance(item, (list, tuple)) and len(item) >= 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in item[:2]):
            low, high = sorted((float(item[0]), float(item[1])))
            lows.append(low)
            highs.append(high)
    if not lows:
        return None
    return min(lows), max(highs)


def clip_range_values(data: Any, bounds) -> Any:
    """把档位区间裁剪到声明区间内；裁剪后为空返回 None。"""
    if bounds is None:
        return data
    low, high = bounds
    if isinstance(data, (list, tuple)) and len(data) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in data):
        lo, hi = sorted((float(data[0]), float(data[1])))
        lo, hi = max(lo, low), min(hi, high)
        if lo > hi:
            return None
        return [lo, hi]
    if isinstance(data, dict) and data.get("name") == "nd":
        mean_pair = data.get("mean")
        if isinstance(mean_pair, (list, tuple)) and len(mean_pair) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in mean_pair):
            lo, hi = sorted((float(mean_pair[0]), float(mean_pair[1])))
            lo, hi = max(lo, low), min(hi, high)
            if lo > hi:
                return None
            data = dict(data)
            data["mean"] = [lo, hi]
        return data
    return data


# ---------------------------------------------------------------------------
# 静态轴约束（4 种单参数整条表达式；跨参数/复合表达式交给 Z3）
# ---------------------------------------------------------------------------
_PATTERN_DIV = re.compile(r"^\(?\s*(\w+)\.shape\[(-?\d+)\]\s*%\s*(\d+)\s*==\s*0\s*\)?$")
_PATTERN_EQ = re.compile(r"^\(?\s*(\w+)\.shape\[(-?\d+)\]\s*==\s*(\d+)\s*\)?$")
_PATTERN_CMP = re.compile(r"^\(?\s*(\w+)\.shape\[(-?\d+)\]\s*(>=|<=|>|<)\s*(\d+)\s*\)?$")
_PATTERN_IN = re.compile(r"^\(?\s*(\w+)\.shape\[(-?\d+)\]\s*in\s*\[([^\]]+)\]\s*\)?$")


def extract_static_axis_constraints(inter_param_constraints) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """从 constraints_in_parameters 提取静态单参数轴约束。

    只识别 4 种模式（整条表达式匹配，可带一层括号）：
      x.shape[i] % N == 0、x.shape[i] == V、x.shape[i] (>=|<=|>|<) V、x.shape[i] in [..]。
    跨参数、符号运算、复合 and/or 表达式一律不提取（交 Z3）。
    """
    result: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for expr in constraint_exprs(inter_param_constraints):
        text = expr.strip()
        match = _PATTERN_DIV.match(text)
        if match:
            param, axis, div = match.group(1), int(match.group(2)), int(match.group(3))
            if div > 0:
                result.setdefault(param, {})[axis] = {"div": div}
                continue
        match = _PATTERN_EQ.match(text)
        if match:
            param, axis, value = match.group(1), int(match.group(2)), int(match.group(3))
            result.setdefault(param, {})[axis] = {"eq": value}
            continue
        match = _PATTERN_CMP.match(text)
        if match:
            param, axis, op, value = match.group(1), int(match.group(2)), match.group(3), int(match.group(4))
            key = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge"}[op]
            result.setdefault(param, {})[axis] = {key: value}
            continue
        match = _PATTERN_IN.match(text)
        if match:
            param, axis = match.group(1), int(match.group(2))
            try:
                values = [int(v.strip()) for v in match.group(3).split(",") if v.strip()]
            except ValueError:
                continue
            if values:
                result.setdefault(param, {})[axis] = {"in": values}
                continue
    return result


def axis_constraint_allows(spec: Optional[Dict[str, Any]], value: int) -> bool:
    if not spec:
        return True
    if "div" in spec and value % spec["div"] != 0:
        return False
    if "eq" in spec and value != spec["eq"]:
        return False
    if "lt" in spec and not value < spec["lt"]:
        return False
    if "le" in spec and not value <= spec["le"]:
        return False
    if "gt" in spec and not value > spec["gt"]:
        return False
    if "ge" in spec and not value >= spec["ge"]:
        return False
    if "in" in spec and value not in spec["in"]:
        return False
    return True


# ---------------------------------------------------------------------------
# 可达取值集合
# ---------------------------------------------------------------------------
@dataclass
class ReachableValues:
    values: Tuple[Any, ...] = ()
    reason: str = ""


def _dedupe(values: Iterable[Any]) -> Tuple[Any, ...]:
    seen = set()
    out = []
    for value in values:
        try:
            key = value if not isinstance(value, (list, dict)) else repr(value)
            if key in seen:
                continue
            seen.add(key)
        except TypeError:
            continue
        out.append(value)
    return tuple(out)


def reachable_domain(rule: Any, param: Any, model: Dict[str, Any]) -> ReachableValues:
    """某参数在某规则列上的可达取值（来自模型域，必要时与声明域取交）。"""
    mparams = (model or {}).get("parameters") or {}
    mdomain = mparams.get(param.name) or {}
    if rule.id == "tensor_ndim.v1" or rule.id == "tensorlist_ndim.v1":
        values = mdomain.get("dimension")
        if not isinstance(values, list) or not values:
            values = list(param.dimension_values)
        values = [v for v in values if isinstance(v, int) and 1 <= v <= 8]
        return ReachableValues(tuple(values), "" if values else "dimension domain empty")
    if rule.id == "tensor_dtype.v1" or rule.id == "tensorlist_dtype.v1":
        # 锚定值必须取自模型域（原始写法，如 FLOAT16）；没有模型域时退回归一后的声明域
        values = mdomain.get("dtype") if isinstance(mdomain.get("dtype"), list) and mdomain.get("dtype") else list(param.dtype_values)
        values = [v for v in values if isinstance(v, str)]
        return ReachableValues(_dedupe(values), "" if values else "dtype domain empty")
    if rule.id == "tensor_format.v1":
        values = mdomain.get("format") if isinstance(mdomain.get("format"), list) and mdomain.get("format") else list(param.format_values)
        values = [v for v in values if isinstance(v, str)]
        return ReachableValues(_dedupe(values), "" if values else "format domain empty")
    if rule.id == "enum_value_share.v1":
        values = mdomain.get("range_value") if isinstance(mdomain.get("range_value"), list) and mdomain.get("range_value") else list(param.allowed_values)
        declared = set(v for v in param.allowed_values if not isinstance(v, (list, dict)))
        if declared:
            values = [v for v in values if not isinstance(v, (list, dict)) and v in declared]
        return ReachableValues(_dedupe(values), "" if values else "enum domain empty")
    if rule.id == "tensorlist_length.v1":
        values = mdomain.get("length") if isinstance(mdomain.get("length"), list) and mdomain.get("length") else []
        values = [v for v in values if isinstance(v, int) and v >= 1]
        return ReachableValues(tuple(values), "" if values else "length domain empty")
    if rule.id == "non_enum_scalar_uniqueness.v2":
        values = mdomain.get("range_value") if isinstance(mdomain.get("range_value"), list) else []
        values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return ReachableValues(_dedupe(values), "" if values else "scalar domain empty")
    return ReachableValues((), "unsupported rule")


def small_domain_values(allowed_type, allowed_values, dtype_values, model_domain, n, threshold):
    """规则 10 的有限小域判定，规划器和校验器共用。

    返回 (取值元组或 None, 原因)：
    - "enum" / "range" / "model_domain"：命中有限小域，取值元组供逐值配额；
    - "too_few"：点数 ≤ 2，不发配额也不判唯一率；
    - "too_many"：取值个数 ≥ N × 唯一率，回到唯一率口径；
    - "continuous" / "empty"：证明不了有限可枚举，走唯一率口径。
    """
    values: List[Any] = []
    reason = "empty"
    if allowed_type == "enum":
        values = [v for v in (allowed_values or ())
                  if isinstance(v, (int, float)) and not isinstance(v, bool)]
        reason = "enum"
    elif allowed_type == "range":
        # 两端闭合且为 int：展开为离散点
        if not all(str(d).startswith("int") or str(d) in ("int", "uint")
                   for d in (dtype_values or ())):
            return None, "continuous"
        for item in allowed_values or ():
            if isinstance(item, (list, tuple)) and len(item) >= 2 \
                    and all(isinstance(v, int) for v in item[:2]):
                lo, hi = int(item[0]), int(item[1])
                if hi - lo > 4096:
                    return None, "continuous"
                values.extend(range(lo, hi + 1))
        reason = "range"
    else:
        # 其它：模型域本身如果是小整数集也接受
        domain = model_domain or []
        if isinstance(domain, (list, tuple)) \
                and all(isinstance(v, int) and not isinstance(v, bool) for v in domain):
            values = list(domain)
            reason = "model_domain"
    values = sorted(set(values))
    if not values:
        return None, ("empty" if reason == "empty" else "continuous")
    if len(values) <= 2:
        return None, "too_few"
    if len(values) >= n * threshold:
        return None, "too_many"
    return tuple(values), reason


def is_bounded_int_domain(param: Any, model: Dict[str, Any], n: int, threshold: float) -> Optional[Tuple[Any, ...]]:
    """规则 10 的有限小域判定（§1.1），规划器入口；判定本身在 small_domain_values。"""
    if not getattr(param, "is_numeric_scalar", False):
        return None
    mparams = (model or {}).get("parameters") or {}
    domain = (mparams.get(param.name) or {}).get("range_value") or []
    values, _reason = small_domain_values(
        param.allowed_type, param.allowed_values, param.dtype_values, domain, n, threshold)
    return values
