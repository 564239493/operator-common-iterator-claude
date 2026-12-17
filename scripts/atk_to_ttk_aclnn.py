#!/usr/bin/env python3
"""Convert ATK compact JSON cases to TTK ACLNN-mode CSV.

TTK ACLNN mode uses ``python3 -m ttk aclnn -i <csv>`` (executed from within
the ops-test-kit directory).  Unlike E2E mode, ACLNN mode:
- calls the native aclnn* C API directly → no custom golden plugin needed
- uses ``ApiTestcaseStructure``: tensor_view_shapes / tensor_dtypes / attributes / …
- TensorList params are nested tuples: ((sub0, sub1),) vs regular (d0, d1)

The converter accepts ``constraints.json`` so tensor/attribute order is derived
from the documented ``*GetWorkspaceSize`` signature.  A legacy
``aclnnGroupedMatmulV5`` fallback is retained for direct callers that do not
provide constraints, but the unified pipeline always supplies them.
"""
from __future__ import annotations

import argparse
import ast
import csv
from copy import deepcopy
import json
import re
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# dtype mapping (ATK JSON → TTK ACLNN)
# ---------------------------------------------------------------------------
DTYPE_MAP = {
    "fp16": "float16",
    "float16": "float16",
    "fp32": "float32",
    "float32": "float32",
    "float": "float32",
    "bf16": "bfloat16",
    "int8": "int8",
    # TTK ACLNN supports native INT4 and packs its backing bytes itself.
    "int4": "int4",
    "int32": "int32",
    "int64": "int64",
    "uint8": "uint8",
    "uint64": "uint64",
    "bool": "bool",
    # CANN 新量化 dtype（原样小写名透传，与本地校验器白名单一致）
    "hifloat8": "hifloat8",
    "float8_e4m3fn": "float8_e4m3fn",
    "float8_e5m2": "float8_e5m2",
    "float8_e8m0": "float8_e8m0",
    "float4_e2m1": "float4_e2m1",
    "float4_e1m2": "float4_e1m2",
    "float6_e3m2": "float6_e3m2",
    "float6_e2m3": "float6_e2m3",
}

# ---------------------------------------------------------------------------
# full tensor-parameter signature (ordered)
# ---------------------------------------------------------------------------
# Each entry: (name, is_tensor_list, is_output)
# Order MUST match the aclnnGroupedMatmulV5GetWorkspaceSize C signature.
_SIGNATURE: list[dict[str, Any]] = [
    {"name": "x",                             "tensor_list": True,  "output": False},
    {"name": "weight",                        "tensor_list": True,  "output": False},
    {"name": "biasOptional",                  "tensor_list": True,  "output": False},
    {"name": "scaleOptional",                 "tensor_list": True,  "output": False},
    {"name": "offsetOptional",                "tensor_list": True,  "output": False},
    {"name": "antiquantScaleOptional",        "tensor_list": True,  "output": False},
    {"name": "antiquantOffsetOptional",       "tensor_list": True,  "output": False},
    {"name": "perTokenScaleOptional",         "tensor_list": True,  "output": False},
    {"name": "groupListOptional",             "tensor_list": False, "output": False},
    {"name": "activationInputOptional",       "tensor_list": True,  "output": False},
    {"name": "activationQuantScaleOptional",  "tensor_list": True,  "output": False},
    {"name": "activationQuantOffsetOptional", "tensor_list": True,  "output": False},
    {"name": "out",                           "tensor_list": True,  "output": True},
    {"name": "activationFeatureOutOptional",  "tensor_list": True,  "output": True},
    {"name": "dynQuantScaleOutOptional",      "tensor_list": True,  "output": True},
]

# attr names (non-tensor params that go into the ``attributes`` CSV column)
_ATTR_NAMES = {
    "splitItem", "groupType", "groupListType", "actType", "tuningConfigOptional",
}

_OUTPUT_NAMES = {e["name"] for e in _SIGNATURE if e["output"]}


def _split_c_parameters(raw: str) -> list[str]:
    """Split a C parameter list without breaking nested declarators."""
    parts: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(raw):
        if char in "([<":
            depth += 1
        elif char in ")]>":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            parts.append(raw[start:index].strip())
            start = index + 1
    tail = raw[start:].strip()
    if tail:
        parts.append(tail)
    return parts


# Parameters computed by a prerequisite operator (e.g. a Metadata companion)
# must be declared with the ``(-1,)`` sentinel in TTK ACLNN CSV so TTK reserves
# a slot and lets the ``--plugin`` fill the real tensor.  Without the sentinel
# TTK builds the documented fixed shape itself and the plugin result is
# discarded.  Detection is deterministic: the input card description names the
# prerequisite operator, or the parameter is a known Metadata output.
_PREREQ_FILLED_DESC_RE = re.compile(
    r"(前置算子|[A-Za-z0-9_]*[Mm]etadata[A-Za-z0-9_]*\s*算子(?:传入|计算|生成))"
)
_PREREQ_FILLED_NAMES = frozenset({"metadataoptional"})
_TTK_PLUGIN_SENTINEL_SHAPE = "(-1,)"


def _plugin_filled_tensor_names(constraints: dict[str, Any] | None) -> set[str]:
    """Return tensor param names filled by a prerequisite operator + plugin."""
    names = set(_PREREQ_FILLED_NAMES)
    if not isinstance(constraints, dict):
        return names
    product_support = constraints.get("product_support") or []
    inputs = constraints.get("inputs") or {}
    if not isinstance(inputs, dict):
        return names
    for name, section in inputs.items():
        description = ""
        if isinstance(section, dict):
            if "description" in section:
                description = str(section.get("description") or "")
            else:
                for platform in product_support:
                    card = section.get(platform)
                    if isinstance(card, dict):
                        description = str(card.get("description") or "")
                        break
        if description and _PREREQ_FILLED_DESC_RE.search(description):
            names.add(str(name).casefold())
    return names


def _plugin_filled_cards(
    constraints: dict[str, Any] | None, names: set[str]
) -> dict[str, tuple[str, str]]:
    """Return ``{name_casefold: (ttk_dtype, ttk_format)}`` for plugin-filled params."""
    defaults: dict[str, tuple[str, str]] = {}
    if not isinstance(constraints, dict):
        return defaults
    product_support = constraints.get("product_support") or []
    inputs = constraints.get("inputs") or {}
    if not isinstance(inputs, dict):
        return defaults
    for name, section in inputs.items():
        key = str(name).casefold()
        if key not in names or not isinstance(section, dict):
            continue
        card = section
        if "dtype" not in card:
            for platform in product_support:
                candidate = section.get(platform)
                if isinstance(candidate, dict):
                    card = candidate
                    break
        dtype = card.get("dtype")
        fmt = card.get("format")
        dtype_value = dtype.get("value") if isinstance(dtype, dict) else dtype
        format_value = fmt.get("value") if isinstance(fmt, dict) else fmt
        if isinstance(dtype_value, list):
            dtype_value = dtype_value[0] if dtype_value else None
        if isinstance(format_value, list):
            format_value = format_value[0] if format_value else None
        defaults[key] = (
            _format_dtype(dtype_value or "int32"),
            _format_tensor_format(format_value or "ND"),
        )
    return defaults


def _signature_from_constraints(
    constraints: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Return ordered tensor metadata and ordered non-tensor attributes with type info."""
    if not constraints:
        legacy = [
            {
                **entry,
                "optional": entry["name"] not in {"x", "weight"},
            }
            for entry in _SIGNATURE
        ]
        # Legacy path: no type info available, use empty string
        return legacy, [{"name": n, "type": ""} for n in sorted(_ATTR_NAMES)]

    function_signature = str(constraints.get("function_signature") or "")
    match = re.search(r"GetWorkspaceSize\s*\((.*?)\)\s*;?", function_signature, re.S)
    if not match:
        # One-stage ACLNN APIs are valid project inputs as well.  Prefer the
        # first documented ACLNN callable and ignore runtime-only parameters.
        match = re.search(r"\baclnn\w+\s*\((.*?)\)\s*;?", function_signature, re.S)
    if not match:
        raise ValueError(
            "TTK_ACLNN_SIGNATURE_REQUIRED: constraints.function_signature must "
            "contain an aclnn callable declaration"
        )

    output_names = set((constraints.get("outputs") or {}).keys())
    product_support = constraints.get("product_support") or []

    def is_optional(name: str) -> bool:
        section = (
            (constraints.get("outputs") or {}).get(name)
            if name in output_names
            else (constraints.get("inputs") or {}).get(name)
        )
        if not isinstance(section, dict):
            return False
        card = section
        if "is_optional" not in card:
            for platform in product_support:
                candidate = section.get(platform)
                if isinstance(candidate, dict):
                    card = candidate
                    break
        optional = card.get("is_optional") if isinstance(card, dict) else None
        if isinstance(optional, dict):
            optional = optional.get("value")
        return optional is True

    tensors: list[dict[str, Any]] = []
    attrs: list[dict[str, str]] = []
    ignored = {"workspace", "workspaceSize", "executor", "stream"}
    for declaration in _split_c_parameters(match.group(1)):
        declaration = declaration.split("=", 1)[0].strip()
        name_match = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^]]*\])?\s*$", declaration)
        if not name_match:
            raise ValueError(f"Cannot parse ACLNN parameter declaration: {declaration!r}")
        name = name_match.group(1)
        if name in ignored:
            continue
        type_text = declaration[: name_match.start(1)]
        if "aclTensorList" in type_text:
            tensors.append({
                "name": name, "tensor_list": True, "output": name in output_names,
                "optional": is_optional(name),
            })
        elif re.search(r"\baclTensor\b", type_text):
            tensors.append({
                "name": name, "tensor_list": False, "output": name in output_names,
                "optional": is_optional(name),
            })
        else:
            attrs.append({"name": name, "type": type_text.strip()})

    if not tensors:
        raise ValueError("TTK_ACLNN_SIGNATURE_EMPTY: no aclTensor/aclTensorList parameters")
    return tensors, attrs


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _get_attr_default(c_type: str) -> Any:
    """根据 C 签名的类型文本返回 attr 参数的默认值。

    当 cases.json 缺少某个参数时，根据类型设置合适的默认值：
    - 数组类型 (aclIntArray*/aclFloatArray*/aclBoolArray*) → []
    - 布尔类型 (bool/attr_bool/_Bool) → False
    - 浮点类型 (double/float) → 0.0
    - 整数类型 (int8_t/int32_t/int64_t/uint8_t/...) → 0
    - 字符串类型 (const char*/aclString*/...) → None
    - 其他类型 → None
    """
    rt = c_type.strip()
    # 数组类型 → 空列表
    if "aclIntArray" in rt or "aclFloatArray" in rt or "aclBoolArray" in rt:
        return []
    # 布尔类型
    if rt in ("bool", "attr_bool", "_Bool"):
        return False
    # 浮点类型
    if rt in ("double", "float", "float32", "float64"):
        return 0.0
    # 整数类型
    if rt in ("int", "int8_t", "int16_t", "int32_t", "int64_t",
              "uint8_t", "uint16_t", "uint32_t", "uint64_t", "long", "size_t"):
        return 0
    # 字符串类型
    if rt in ("str", "string", "const char*", "char*", "aclString*", "const aclString*"):
        return None
    # 其他类型（如 aclDataType, aclFormat 等）→ None
    return None


def _clamp_to_dtype(dtype: str, value: Any) -> Any:
    """Clamp integer values to dtype bounds (defence in depth)."""
    bounds = {
        "int8": (-128, 127), "uint8": (0, 255),
        "int4": (-8, 7),
        "int32": (-2_147_483_648, 2_147_483_647),
        "uint32": (0, 4_294_967_295),
        "int64": (-9_223_372_036_854_775_808, 9_223_372_036_854_775_807),
        "uint64": (0, 18_446_744_073_709_551_615),
    }.get(dtype)
    if bounds is None or not isinstance(value, (int, float)):
        return value
    lo, hi = bounds
    if isinstance(value, list):
        return [max(lo, min(hi, v)) if isinstance(v, (int, float)) else v for v in value]
    return max(lo, min(hi, value))


def _resolve_range_value(item: dict[str, Any]) -> Any:
    """Resolve a concrete scalar from an ATK range_values field."""
    value = item.get("range_values")
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], (int, float)):
        return value[0]  # deterministic: take lower bound
    return value


def _expand_range_values_for_length(
    range_values: Any, length: int, param_name: str, param_type: str,
) -> list[Any]:
    """按 length 展开 range_values，返回每个展开条目的 range_values 列表。

    规则与 ATK generator.py 展开 cases.json 的语义一致（仅用于数组类型参数）：
    - 单个非 list 值（数字/布尔/字符串/正态分布对象 dict）：复制 length 份
    - 一维数组且 len == length：逐项展开成 ``[值]``
    - 二维数组且 len == length：逐项取对应一维范围
    - 一维/二维数组长度不等于 length：取数组第一个元素复制 length 遍
    - dict 视为原子取值，不参与数组层数判定；对象数组按一维数组处理
    """
    if length <= 0:
        return []
    if not isinstance(range_values, list):
        return [deepcopy(range_values) for _ in range(length)]
    if not range_values:
        raise ValueError(
            f"INVALID_RANGE_VALUES: param '{param_name}' type={param_type} "
            f"empty range_values list"
        )
    has_nested = any(isinstance(el, list) for el in range_values)
    if has_nested:
        if not all(isinstance(el, list) for el in range_values):
            raise ValueError(
                f"INVALID_RANGE_VALUES: param '{param_name}' type={param_type} "
                f"range_values mixes atomic values and lists: {range_values!r}"
            )
        if any(len(el) != 2 for el in range_values):
            raise ValueError(
                f"INVALID_RANGE_VALUES_SHAPE: param '{param_name}' type={param_type} "
                f"2D range_values inner entries must have length 2: {range_values!r}"
            )
        if len(range_values) == length:
            return [deepcopy(el) for el in range_values]
        first = deepcopy(range_values[0])
        return [deepcopy(first) for _ in range(length)]
    if len(range_values) == length:
        return [[deepcopy(el)] for el in range_values]
    first = deepcopy(range_values[0])
    return [[deepcopy(first)] for _ in range(length)]


def _concrete_attr_element(value: Any) -> Any:
    """把单个 range 规格收窄为 TTK attributes 可接受的具体标量。"""
    if isinstance(value, list):
        if len(value) == 2 and all(
            isinstance(bound, (int, float)) and not isinstance(bound, bool)
            for bound in value
        ):
            return value[0]  # deterministic: take lower bound
        if len(value) == 1:
            return _concrete_attr_element(value[0])
        if value:
            return _concrete_attr_element(value[0])
    return value


def _expand_attr_range_values(item: dict[str, Any]) -> Any:
    """复刻 generator.py 对带 ``length`` 的 ``attrs`` 输入的展开语义。

    generator.py 把 ``type=="attrs"`` 且带 ``length`` 的输入展开为 ``length``
    个条目。对 TTK 的 ``attributes`` dict（一个参数名对应一个值），展开结果
    折叠为一个 ``length`` 元素数组，每个元素按确定性规则收窄为具体标量。
    """
    rv = item.get("range_values")
    length = item.get("length")
    if length is None or int(length) == 0:
        return []
    length = int(length)
    specs = _expand_range_values_for_length(
        rv, length, item.get("name", ""), "attrs",
    )
    return [_concrete_attr_element(spec) for spec in specs]


def _concretize_tensor_range(value: Any, dtype: str) -> tuple[Any, Any]:
    """Convert one tensor range spec into a clamped ``(lo, hi)`` tuple."""
    if isinstance(value, list):
        if len(value) == 2 and all(
            isinstance(bound, (int, float)) and not isinstance(bound, bool)
            for bound in value
        ):
            lo = _clamp_to_dtype(dtype, value[0])
            hi = _clamp_to_dtype(dtype, value[1])
            return (min(lo, hi), max(lo, hi))
        if len(value) == 1:
            return _concretize_tensor_range(value[0], dtype)
        return (None, None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fixed = _clamp_to_dtype(dtype, value)
        return (fixed, fixed)
    return (None, None)


def _tensor_data_range(item: dict[str, Any] | None) -> tuple[Any, Any]:
    """Preserve a safe scalar/range domain in the TTK ACLNN CSV."""
    if not item or item.get("shape") is None:
        return (None, None)
    dtype = _format_dtype(item.get("dtype"))
    return _concretize_tensor_range(item.get("range_values"), dtype)


def _tensor_list_data_ranges(item: dict[str, Any], count: int) -> Any:
    """Build per-sub-tensor data ranges for a compact TensorList item."""
    dtype = _format_dtype(item.get("dtype"))
    specs = _expand_range_values_for_length(
        item.get("range_values"), count,
        item.get("name", ""), item.get("type", "tensors"),
    )
    ranges = tuple(_concretize_tensor_range(spec, dtype) for spec in specs)
    if count == 1 and ranges:
        return ranges[0]
    if not ranges:
        return (None, None)
    return ranges


def _logical_view_shape(item: dict[str, Any]) -> Any:
    """cases.json tensor 条目的 shape 为转置前物理 shape S；is_transpose=true 时按
    transpose_id 正向置换回约束体系的逻辑视图 L（L[i] = S[perm[i]]），否则原样返回。
    TTK 按视图 shape 直接构造输入，必须使用受约束的逻辑视图。"""
    shape = deepcopy(item.get("shape"))
    if not item.get("is_transpose") or not isinstance(shape, list):
        return shape
    perm = item.get("transpose_id")
    if (
        not isinstance(perm, list)
        or any(isinstance(axis, bool) or not isinstance(axis, int) for axis in perm)
        or sorted(perm) != list(range(len(perm)))
    ):
        return shape

    def _forward(sub_shape):
        if sub_shape and isinstance(sub_shape[0], list):
            return [_forward(sub) for sub in sub_shape]
        if not isinstance(sub_shape, list) or len(sub_shape) != len(perm):
            return sub_shape
        return [sub_shape[axis] for axis in perm]

    return _forward(shape)


def _merge_sub_ranges(group: list[dict[str, Any]]) -> Any:
    """Build per-sub-tensor data ranges for an expanded TensorList group."""
    ranges = tuple(_tensor_data_range(sub) for sub in group)
    if len(ranges) == 1:
        return ranges[0]
    return ranges or (None, None)


def materialize_scatter_pa_kv_cache_cases(
    cases: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Project generated ScatterPaKvCache cases to a runnable A2 smoke set.

    This operator's seven documented scenarios are correlated tuples of rank,
    shape, dtype, format, presence and string attributes.  The generic random
    generator currently samples those axes independently.  Until literal
    scenario generation is available, use the already verified scenario 2
    (Norm + None + ND) as a non-blocking functional baseline.
    """
    fixed = deepcopy(cases)
    audit: list[dict[str, Any]] = []

    def tensor(name: str, dtype: str, shape: list[int], values: Any) -> dict[str, Any]:
        return {
            "name": name, "type": "tensor", "required": True,
            "dtype": dtype, "shape": shape, "range_values": values,
            "length": None, "format": "ND", "backward": False,
            "align_32B": None, "outlier_values": None,
        }

    def attr(
        name: str, dtype: str, value: Any, *, kind: str = "attr",
        length: int | None = None,
    ) -> dict[str, Any]:
        return {
            "name": name, "type": kind, "required": True, "dtype": dtype,
            "shape": None, "range_values": value, "length": length,
            "format": None, "backward": False, "align_32B": None,
            "outlier_values": None,
        }

    for index, case in enumerate(fixed):
        api_name = case.get("name") or case.get("aclnn_name")
        if api_name != "aclnnScatterPaKvCache":
            audit.append({"id": case.get("id", index), "changes": []})
            continue
        blocks = 2 + index % 3
        block_size = 16 if index < 8 else 32
        heads = 1 if index % 3 else 2
        head_size = 16 if index % 2 == 0 else 32
        case["id"] = index
        case["name"] = "aclnnScatterPaKvCache"
        case["aclnn_name"] = "aclnnScatterPaKvCache"
        case["outputs"] = "keyCacheRef,valueCacheRef"
        case["inputs"] = [
            tensor("key", "bf16", [1, heads, head_size], [-0.25, 0.25]),
            tensor(
                "keyCacheRef", "bf16",
                [blocks, block_size, heads, head_size], [0, 0],
            ),
            tensor("slotMapping", "int64", [1], 0),
            tensor("value", "bf16", [1, heads, head_size], [-0.25, 0.25]),
            tensor(
                "valueCacheRef", "bf16",
                [blocks, block_size, heads, head_size], [0, 0],
            ),
            attr("cacheModeOptional", "string", "Norm"),
            attr("scatterModeOptional", "string", "None"),
            # TTK ACLNN L2 counts all four attributes even when these arrays
            # are semantically inactive outside Nct.
            attr("stridesOptional", "int64", [1, 1], kind="attrs", length=2),
            attr("offsetsOptional", "int64", [1, 1], kind="attrs", length=2),
        ]
        audit.append({
            "id": index,
            "changes": [
                "projected to documented A2 scenario 2",
                "materialized cacheModeOptional=Norm",
                "materialized scatterModeOptional=None",
                "single-token slotMapping fixed to unique value 0",
                "key/value/cache dtype=bf16 and format=ND",
            ],
        })
    return fixed, {
        "operator": "aclnnScatterPaKvCache",
        "mode": "documented_scenario_2_functional_smoke",
        "changed_case_count": sum(bool(item["changes"]) for item in audit),
        "audit": audit,
    }


def _format_tensor_list_shape(shape: list[int] | None) -> str | None:
    """Format a single TensorList element shape for CSV."""
    if shape is None:
        return None
    return repr(tuple(shape))


def _format_tensor_list_shapes(shapes: list[list[int] | None]) -> str:
    """Build nested tuple string for a TensorList param.

    Single sub-tensor:   ``((M, K),)``
    Multiple sub-tensors: ``((M1,K), (M2,K))``
    Absent (None):        ``None``
    """
    filtered = [s for s in shapes if s is not None]
    if not filtered:
        return "None"
    subs = [repr(tuple(s)) for s in filtered]
    if len(subs) == 1:
        # 1-tuple needs the trailing comma
        return f"({subs[0]},)"
    return "(" + ", ".join(subs) + ")"


def _format_single_tensor_shape(shape: list[int] | None) -> str:
    """Format a single (non-TensorList) tensor shape."""
    if shape is None:
        return "None"
    return repr(tuple(shape))


def _outer_tuple(parts: list[str]) -> str:
    """Join pre-formatted slot fragments into the outer per-case tuple.

    Parts are source-code fragments (``'float16'``, ``(1,2,3)``, ``None``…).
    A lone part must keep 1-tuple semantics — ``('float16')`` literal-evals
    to a bare string and ``((1,2,3))`` drops the outer level; only ``(x,)``
    round-trips as a 1-tuple. Same rule as ``_format_tensor_list_shapes``.
    """
    if len(parts) == 1:
        return f"({parts[0]},)"
    return "(" + ",".join(parts) + ")"


def _storage_shape_spec(item: dict[str, Any], view_shape: Any) -> str:
    """Per-slot spec for the ``tensor_storage_shapes`` column.

    cases.json 张量条目带 ``storage_shape``（物理分块布局，如 NZ 的
    (batch,k1,n1,n0,k0)）且与逻辑视图 shape 不同（view/storage 分离）时输出
    物理元组片段；未分离（无字段 / 与视图相等 / 非法值）输出 ``None`` ——
    TTK 侧 ``None`` 槽位走缺省 view==storage 路径，与不写该列语义一致，
    避免触发远端 ``_build_non_contiguous_tensor`` 的随机非连续推断。
    """
    storage = item.get("storage_shape") if isinstance(item, dict) else None
    if not isinstance(storage, list) or not storage or any(
        isinstance(dim, bool) or not isinstance(dim, int) for dim in storage
    ):
        return "None"
    view = view_shape if isinstance(view_shape, list) else None
    if view == storage:
        return "None"
    return repr(tuple(storage))


def _format_dtype(dtype_str: str | None) -> str:
    """Map ATK dtype string to TTK dtype string."""
    if dtype_str is None:
        return "None"
    return DTYPE_MAP.get(dtype_str.lower(), dtype_str.lower())


def _format_tensor_format(format_str: str | None) -> str:
    """Return the TTK storage-format token for one tensor."""
    if format_str is None or not str(format_str).strip():
        return "ND"
    return str(format_str).strip().upper()


def _tensor_list_element_count(item: dict[str, Any]) -> int:
    """Return the number of TensorList elements represented by one ATK item."""
    length = item.get("length")
    if isinstance(length, int) and not isinstance(length, bool) and length > 0:
        return length
    shape = item.get("shape")
    if isinstance(shape, list) and shape and isinstance(shape[0], list):
        return len(shape)
    return 1


def _format_attrs(case: dict[str, Any], attr_specs: list[dict[str, str]]) -> dict[str, Any]:
    """Extract non-tensor attributes from ATK case inputs.

    attr_specs: list of {"name": str, "type": str} from signature parsing.
    Missing attrs get type-appropriate defaults via _get_attr_default.
    """
    attrs: dict[str, Any] = {}
    # Build lookup: name -> c_type
    attr_type_map = {spec["name"]: spec.get("type", "") for spec in attr_specs}
    attr_name_set = set(attr_type_map.keys())
    aux_attr_names = {
        item.get("name")
        for item in case.get("inputs", [])
        if isinstance(item, dict)
        and (item.get("aux") is True or item.get("type") == "aux_attr")
    }

    for item in case.get("inputs", []):
        if isinstance(item, list):
            # Expanded attr-array group: [{name, range_values, ...}, ...]
            if not item:
                continue
            name = item[0].get("name", "")
            if name not in attr_name_set:
                continue
            attrs[name] = [
                _concrete_attr_element(sub.get("range_values"))
                for sub in item
            ]
            continue
        if not isinstance(item, dict):
            continue
        name = item.get("name", "")
        if not name:
            continue
        if item.get("aux") is True or item.get("type") == "aux_attr":
            value = item.get("range_values")
            if str(name).endswith("_values"):
                # Per-element value channel consumed by a TTK plugin as
                # ``kwargs["<name>_values"]``.  Keep a native Python list in the
                # CSV attributes so the plugin receives an iterable, not a
                # JSON string (the original plugin does ``for item in value``).
                if isinstance(value, str):
                    try:
                        parsed = json.loads(value)
                    except json.JSONDecodeError:
                        parsed = None
                    if isinstance(parsed, list):
                        value = parsed
                attrs[name] = value
                continue
            if not isinstance(value, str):
                value = json.dumps(
                    value, ensure_ascii=False, separators=(",", ":"),
                )
            attrs[name] = value
            continue
        if name not in attr_name_set and name not in aux_attr_names:
            continue
        value = item.get("range_values")
        length = item.get("length") or 0
        if value is None:
            if (case.get("name") or case.get("aclnn_name")) == "aclnnScatterPaKvCache":
                value = {
                    "cacheModeOptional": "Norm",
                    "scatterModeOptional": "None",
                    "stridesOptional": [1, 1],
                    "offsetsOptional": [1, 1],
                }.get(name)
            if value is None:
                continue
        # attrs 类型参数 (aclIntArray*/aclFloatArray*/aclBoolArray* 等)
        # 必须传数组，不能是单独数值。带 length 的 attrs 按 generator.py 的
        # 展开语义生成 length 元素数组（_expand_attr_range_values）。
        if item.get("type") == "attrs":
            # tuningConfigOptional 保留既有特殊处理：
            # range pair [lo, hi] + length=3 → [lo, hi, -1]
            if name == "tuningConfigOptional":
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], (int, float)):
                    # Range pair [lo, hi] with explicit length
                    if length == 3:
                        value = [value[0], value[1], -1]
                    else:
                        value = list(value)
                elif not isinstance(value, list):
                    value = [value]
            else:
                value = _expand_attr_range_values(item)
        else:
            # 标量 attr（int/double/bool 等）：range_values 为 [lo, hi] 时解析为
            # 具体单值（确定性取下界），避免把取值范围当数组序列化进 CSV，导致
            # TTK phase1 参数构造器 c_type(val) 因 list 报 "must be real number,
            # not list"。数组型 attr 已在上方 "attrs" 分支处理，不受影响。
            value = _resolve_range_value(item)
        attrs[name] = value

    # 签名声明但 case 缺失的参数，根据 C 类型设置合适的默认值
    # (int→0, float→0.0, bool→False, array→[], string→None, etc.)
    for name, c_type in attr_type_map.items():
        if name not in attrs:
            attrs[name] = _get_attr_default(c_type)
    return attrs


# ---------------------------------------------------------------------------
# per-case conversion
# ---------------------------------------------------------------------------
def convert_case(
    case: dict[str, Any],
    case_index: int,
    signature: list[dict[str, Any]] | None = None,
    attr_specs: list[dict[str, str]] | None = None,
    plugin_filled: set[str] | None = None,
    plugin_defaults: dict[str, tuple[str, str]] | None = None,
    plugin_always: set[str] | None = None,
    attr_axes: list[str] | None = None,
) -> dict[str, str]:
    """Convert one ATK compact case to a TTK ACLNN CSV row dict."""
    api_name = case.get("name") or case.get(
        "aclnn_name", "aclnnGroupedMatmulV5",
    )
    # index ATK inputs by name; expanded (executor) cases wrap tensors/attrs
    # slots in list-groups ``[{sub0}, {sub1}, ...]`` instead of flat dicts.
    by_name: dict[str, Any] = {}
    for item in case.get("inputs", []):
        if isinstance(item, dict):
            name = item.get("name", "")
        elif isinstance(item, list) and item:
            name = item[0].get("name", "")
        else:
            name = ""
        if name:
            by_name[name] = item

    def _block_index_upper(kv_name: str) -> int | None:
        """Valid upper bound for block-table indices = the KV block count."""
        kv = by_name.get(kv_name)
        if isinstance(kv, dict):
            axis_values = kv.get("axis_values") or {}
            if isinstance(axis_values, dict):
                bound = axis_values.get("oriKvBlockNums") or axis_values.get(
                    "cmpKvBlockNums"
                )
                if isinstance(bound, int) and bound > 0:
                    return bound
        return None

    # Block tables hold block indices, so their data range must be positive and
    # bounded by the KV block count (the generator otherwise emits a raw dtype
    # range such as int32 min..max / negatives).
    block_index_upper = {
        "oriblocktableoptional": _block_index_upper("oriKvOptional"),
        "cmpblocktableoptional": _block_index_upper("cmpKvOptional"),
    }

    shapes_parts: list[str] = []
    dtypes_parts: list[str] = []
    formats_parts: list[str] = []
    storage_parts: list[str] = []
    data_ranges: list[tuple[Any, Any]] = []
    output_indexes: list[int] = []
    plugin_filled = plugin_filled or set()
    plugin_always = (
        (plugin_filled or _PREREQ_FILLED_NAMES)
        if plugin_always is None
        else plugin_always
    )

    signature = signature or _SIGNATURE
    # Convert attr_specs to the format expected by _format_attrs
    if attr_specs is None:
        attr_specs = [{"name": n, "type": ""} for n in sorted(_ATTR_NAMES)]
    for idx, sig in enumerate(signature):
        name = sig["name"]
        is_tensor_list = sig["tensor_list"]
        is_output = sig["output"]
        item = by_name.get(name)

        # Expanded (executor) form: a list-group of sub-tensor dicts for a
        # TensorList slot that generator.py already unfolded from ``length``.
        if isinstance(item, list):
            if not is_tensor_list:
                # 非 TensorList 槽位不应出现 list 组；防御性渲染为缺席槽
                shapes_parts.append("None")
                dtypes_parts.append("None")
                formats_parts.append("None")
                storage_parts.append("None")
                data_ranges.append((None, None))
                continue
            sub_shapes = [_logical_view_shape(sub) for sub in item]
            shapes_parts.append(_format_tensor_list_shapes(sub_shapes))
            dtypes_parts.append(
                repr(tuple(_format_dtype(sub.get("dtype")) for sub in item))
            )
            formats_parts.append(
                repr(tuple(_format_tensor_format(sub.get("format")) for sub in item))
            )
            # TensorList 的 storage 仅在全部在场子张量都 view/storage 分离时
            # 输出嵌套元组（与 _format_tensor_list_shapes 同样过滤缺席槽）；
            # 任一子张量未分离则整槽 None，避免槽位错位。
            sub_storages = []
            for sub, sub_view in zip(item, sub_shapes):
                spec = _storage_shape_spec(sub, sub_view)
                sub_storages.append(
                    list(sub.get("storage_shape")) if spec != "None" else None
                )
            if sub_storages and all(s is None for s in sub_storages):
                storage_parts.append("None")
            else:
                storage_parts.append(_format_tensor_list_shapes(sub_storages))
            # Outputs must not carry an input_data_range: TTK compares outputs
            # against the reference result, so a stray range only gets flagged
            # as an inconsistent write. Keep it None for output slots.
            data_ranges.append(
                (None, None) if is_output else _merge_sub_ranges(item)
            )
            if is_output:
                output_indexes.append(idx)
            continue

        if item is None or item.get("type") not in ("tensor", "tensors"):
            # The plugin carrier slot (metadataOptional) must keep its (-1,)
            # sentinel even when the generated case omitted the tensor;
            # otherwise TTK rejects the plugin result with "not declared as a
            # supported -1 slot".  Other optional plugin-filled tensors are
            # only promoted when the case actually carries them, so unused
            # optionals stay ``None`` instead of demanding values.  dtype/
            # format come from the constraint card.
            key = str(name).casefold()
            if (
                key in plugin_always
                and plugin_defaults
                and key in plugin_defaults
            ):
                dtype_ttk, format_ttk = plugin_defaults[key]
                shapes_parts.append(_TTK_PLUGIN_SENTINEL_SHAPE)
                dtypes_parts.append(f"'{dtype_ttk}'")
                formats_parts.append(f"'{format_ttk}'")
                storage_parts.append("None")
                data_ranges.append((None, None))
                if is_output:
                    output_indexes.append(idx)
                continue
            # absent optional tensor
            shapes_parts.append("None")
            dtypes_parts.append("None")
            formats_parts.append("None")
            storage_parts.append("None")
            data_ranges.append((None, None))
            continue

        shape = _logical_view_shape(item)
        dtype_ttk = _format_dtype(item.get("dtype"))
        format_ttk = _format_tensor_format(item.get("format"))
        storage_spec = _storage_shape_spec(item, shape)

        if str(name).casefold() in plugin_always and not is_tensor_list:
            # Plugin carrier / non-value prerequisite output (e.g.
            # metadataOptional): declare the ``(-1,)`` sentinel so TTK reserves
            # the slot for the --plugin to fill.  Value-carrying params
            # (cuSeqlens/seqused/...) keep their concrete documented shape so
            # the plugin's input adapter can copy generated values into them.
            shapes_parts.append(_TTK_PLUGIN_SENTINEL_SHAPE)
            dtypes_parts.append(f"'{dtype_ttk}'")
            formats_parts.append(f"'{format_ttk}'")
            storage_parts.append("None")
            data_ranges.append((None, None))
            if is_output:
                output_indexes.append(idx)
            continue

        if is_tensor_list:
            count = _tensor_list_element_count(item)
            # For TensorList, wrap in nested tuple
            if shape and isinstance(shape, list) and shape and isinstance(shape[0], list):
                # multiple sub-tensors (heterogeneous shapes given verbatim)
                shapes_parts.append(_format_tensor_list_shapes(shape))
            elif shape:
                # ``length`` is the number of sub-tensors in the TensorList
                # (per the ATK expansion semantics in
                # executer/resources/generator.py: a ``tensors`` input with
                # ``length=N`` unfolds into N sub-tensors that each carry the
                # same per-sub-tensor ``shape``). Replicate the single shape
                # ``length`` times so the CSV carries N sub-tensors instead of
                # just one.
                shapes_parts.append(_format_tensor_list_shapes([shape] * count))
            else:
                shapes_parts.append("None")
            dtypes_parts.append(repr(tuple(dtype_ttk for _ in range(count))))
            formats_parts.append(repr(tuple(format_ttk for _ in range(count))))
            # 紧凑 TensorList（length 展开语义）：子张量共享同一卡面，storage
            # 分离时按同样倍数复制；未分离输出 None。
            if storage_spec != "None":
                storage_list = list(item.get("storage_shape"))
                storage_parts.append(
                    _format_tensor_list_shapes([storage_list] * count)
                )
            else:
                storage_parts.append("None")
            # TTK ACLNN 对 None 槽无差别填 (-2,2),不按 dtype/role 挑默认,
            # 会退化 int 权重并丢弃 ATK 写死的 range_values;按顶层参数解析
            # 真实范围(标量→(v,v)、[lo,hi]→(lo,hi)、clamp 到 dtype 界)。
            # range_values 按 length 展开：逐元素/二维逐项或整体复制，
            # 形成与 TensorList 等长的 input_data_ranges 数组。
            data_ranges.append(_tensor_list_data_ranges(item, count))
        else:
            shapes_parts.append(_format_single_tensor_shape(shape))
            dtypes_parts.append(f"'{dtype_ttk}'")
            formats_parts.append(f"'{format_ttk}'")
            storage_parts.append(storage_spec)
            if is_output:
                # Outputs carry no input_data_range (see TensorList branch).
                data_ranges.append((None, None))
            else:
                key = str(name).casefold()
                if key in block_index_upper and block_index_upper[key]:
                    # Block-table entries are block indices: keep them positive
                    # and bounded by the KV block count.
                    data_ranges.append((1, int(block_index_upper[key])))
                else:
                    data_ranges.append(_tensor_data_range(item))

        if is_output:
            output_indexes.append(idx)

    # Build the outer tuples (single-slot rows need the trailing comma so
    # ast.literal_eval yields a 1-tuple instead of a bare value).
    tensor_view_shapes = _outer_tuple(shapes_parts)
    tensor_dtypes = _outer_tuple(dtypes_parts)
    tensor_formats = _outer_tuple(formats_parts)
    tensor_storage_shapes = _outer_tuple(storage_parts)

    attrs = _format_attrs(case, attr_specs)
    # dim_axes 场景声明的 ``csv_attr_axes``：把场景派生轴（如 qSmax/oriKvSmax/
    # cmpKvSmax）从 tensor 的 axis_values 提升为 CSV attributes，供 csv-plugin
    # 生成非等分 cu_seqlens / seqused 时消费。已有签名属性不覆盖。
    if attr_axes:
        for tensor_item in by_name.values():
            if not isinstance(tensor_item, dict):
                continue
            axis_values = tensor_item.get("axis_values")
            if not isinstance(axis_values, dict):
                continue
            for axis_name in attr_axes:
                if axis_name in attrs:
                    continue
                value = axis_values.get(axis_name)
                if isinstance(value, bool) or isinstance(value, (int, float)):
                    attrs[axis_name] = value
    # A8W4 with offset=null is interpreted by CANN as count mode regardless
    # of the incoming attribute.  Keep this compatibility rule narrowly bound
    # to the logical INT8 x + INT4 weight signature: A8W8 must preserve an
    # explicit groupListType=2 so its [groupIdx, groupSize] pairs reach the
    # companion input plugin unchanged.
    attr_name_set = {spec["name"] for spec in attr_specs}
    if (
        api_name == "aclnnGroupedMatmulV5"
        and str((by_name.get("x") or {}).get("dtype") or "").lower() == "int8"
        and str((by_name.get("weight") or {}).get("dtype") or "").lower()
        == "int4"
        and (
            by_name.get("offsetOptional") is None
            or by_name["offsetOptional"].get("type") not in ("tensor", "tensors")
            or by_name["offsetOptional"].get("shape") is None
        )
        and "groupListType" in attr_name_set
    ):
        attrs["groupListType"] = 1
    case_id = int(case.get("id", case_index))

    output_tensor_indexes = repr(tuple(output_indexes)) if output_indexes else "()"

    return {
        "testcase_name": f"{api_name}_{case_id:03d}",
        "api_name": api_name,
        "tensor_view_shapes": tensor_view_shapes,
        "tensor_dtypes": tensor_dtypes,
        "tensor_formats": tensor_formats,
        "tensor_storage_shapes": tensor_storage_shapes,
        "attributes": repr(attrs),
        "input_data_ranges": repr(tuple(data_ranges)),
        "output_tensor_indexes": output_tensor_indexes,
        "is_enabled": "True",
        "remark": "converted from ATK compact JSON; TTK ACLNN mode",
    }


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------
def audit_case(
    case: dict[str, Any], signature: list[dict[str, Any]] | None = None,
    converted_row: dict[str, str] | None = None,
    attr_specs: list[dict[str, str]] | None = None,
) -> list[str]:
    """Basic sanity checks."""
    issues: list[str] = []
    by_name = {}
    for item in case.get("inputs", []):
        if isinstance(item, dict):
            name = item.get("name")
        elif isinstance(item, list) and item:
            name = item[0].get("name")
        else:
            name = None
        if name:
            by_name[name] = item
    signature = signature or _SIGNATURE
    # Every non-optional entry is checked more precisely by upstream constraint
    # validation.  Here ensure every signature tensor has a generated slot; an
    # optional None tensor is still represented by an item or a CSV None slot.
    for name in (
        entry["name"] for entry in signature
        if not entry["output"] and not entry.get("optional", False)
    ):
        if name not in by_name:
            issues.append(f"missing signature tensor: {name}")
    api_name = case.get("name") or case.get("aclnn_name") or ""
    if not str(api_name).startswith("aclnn"):
        issues.append(f"api_name is not ACLNN: {api_name!r}")
    if converted_row is not None:
        if api_name == "aclnnScatterPaKvCache":
            try:
                converted_attrs = ast.literal_eval(converted_row.get("attributes", ""))
            except (SyntaxError, TypeError, ValueError):
                issues.append("converted attributes is not a valid dict")
            else:
                attr_names = [spec["name"] for spec in (attr_specs or [])]
                missing_attrs = [
                    name for name in attr_names
                    if name not in converted_attrs
                ]
                if missing_attrs:
                    issues.append(
                        "TTK ACLNN L2 requires all ScatterPaKvCache attributes; "
                        f"missing={missing_attrs}"
                    )
        try:
            converted_formats = ast.literal_eval(
                converted_row.get("tensor_formats", "")
            )
        except (SyntaxError, TypeError, ValueError):
            issues.append("converted tensor_formats is not a valid tuple")
        else:
            expected_formats: list[Any] = []
            for entry in signature:
                item = by_name.get(entry["name"])
                if isinstance(item, list):
                    if entry["tensor_list"]:
                        expected_formats.append(
                            tuple(_format_tensor_format(sub.get("format")) for sub in item)
                        )
                    else:
                        expected_formats.append(None)
                    continue
                if item is None or item.get("type") not in ("tensor", "tensors"):
                    expected_formats.append(None)
                    continue
                token = _format_tensor_format(item.get("format"))
                expected_formats.append(
                    tuple(token for _ in range(_tensor_list_element_count(item)))
                    if entry["tensor_list"] else token
                )
            if tuple(expected_formats) != tuple(converted_formats):
                issues.append(
                    "tensor format loss during conversion: "
                    f"expected={tuple(expected_formats)!r}, got={converted_formats!r}"
                )
    return issues


# ---------------------------------------------------------------------------
# CSV headers (TTK ACLNN ApiTestcaseStructure)
# ---------------------------------------------------------------------------
HEADERS = (
    "testcase_name",
    "api_name",
    "tensor_view_shapes",
    "tensor_dtypes",
    "tensor_formats",
    "tensor_storage_shapes",
    "attributes",
    "input_data_ranges",
    "precision_tolerances",
    "absolute_precision",
    "output_tensor_indexes",
    "is_enabled",
    "remark",
    "soc_series",
    "priority",
)


# ---------------------------------------------------------------------------
# file-level convert
# ---------------------------------------------------------------------------
def convert_file(
    source: Path,
    destination: Path,
    constraints: dict[str, Any] | None = None,
    plugin_filled: set[str] | None = None,
    plugin_value_params: set[str] | None = None,
    attr_axes: list[str] | None = None,
) -> dict[str, Any]:
    cases = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("TTK_ACLNN_CASES_REQUIRED: source must be a non-empty JSON array")
    signature, attr_specs = _signature_from_constraints(constraints)
    filled = _plugin_filled_tensor_names(constraints)
    if plugin_filled:
        filled |= {str(name).casefold() for name in plugin_filled}
    value_params = {
        str(name).casefold() for name in (plugin_value_params or set())
    }
    plugin_always = filled - value_params
    plugin_filled = filled
    plugin_defaults = _plugin_filled_cards(constraints, plugin_always)
    for key in plugin_always:
        plugin_defaults.setdefault(key, ("int32", "ND"))
    destination.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        convert_case(
            case, i,
            signature=signature,
            attr_specs=attr_specs,
            plugin_filled=plugin_filled,
            plugin_defaults=plugin_defaults,
            plugin_always=plugin_always,
            attr_axes=attr_axes,
        )
        for i, case in enumerate(cases)
    ]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADERS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    attr_names = [spec["name"] for spec in attr_specs]
    audit = []
    for i, (case, row) in enumerate(zip(cases, rows)):
        null_attrs = []
        for item in case.get("inputs", []):
            if isinstance(item, dict):
                if item.get("name") in attr_names and item.get("range_values") is None:
                    null_attrs.append(item.get("name"))
            elif isinstance(item, list) and item:
                name = item[0].get("name")
                if name in attr_names and all(
                    sub.get("range_values") is None for sub in item
                ):
                    null_attrs.append(name)
        audit.append({
            "id": case.get("id", i),
            "issues": audit_case(case, signature, row, attr_specs),
            "materialized_default_attributes": null_attrs,
        })
    return {
        "mode": "ttk_aclnn",
        "operator_name": rows[0]["api_name"],
        "source": str(source),
        "destination": str(destination),
        "case_count": len(cases),
        "semantically_clean_count": sum(not entry["issues"] for entry in audit),
        "tensor_signature": signature,
        "attribute_names": attr_names,
        "audit": audit,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert ATK compact JSON to TTK ACLNN CSV"
    )
    parser.add_argument("source", type=Path, help="ATK compact JSON (e.g. aclnnGroupedMatmulV5.json)")
    parser.add_argument("destination", type=Path, help="Output TTK ACLNN CSV")
    parser.add_argument("--constraints", type=Path, help="constraints.json for generic ACLNN signature order")
    parser.add_argument(
        "--attr-axes", default="",
        help="Comma-separated dim_axes axis names to promote from axis_values into CSV attributes",
    )
    parser.add_argument("--audit-output", type=Path, help="Optional JSON audit report")
    args = parser.parse_args()

    constraints = (
        json.loads(args.constraints.read_text(encoding="utf-8"))
        if args.constraints else None
    )
    attr_axes = [item.strip() for item in args.attr_axes.split(",") if item.strip()]
    result = convert_file(
        args.source, args.destination, constraints=constraints,
        attr_axes=attr_axes or None,
    )
    if args.audit_output:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()