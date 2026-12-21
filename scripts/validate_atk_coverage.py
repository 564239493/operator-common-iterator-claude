# -*- coding: UTF-8 -*-
"""
功能：ATK 用例覆盖规则 Validator（B 组：读 cases.json 评 GAP，纯标准库，不调 LLM）

当前实现：
  规则 2  shape_axis_diversity.v1
      每个 Tensor 主体：Shape 指纹唯一率 ≥ 0.80（硬门槛，无容差）
  规则 3  shape_axis_ratio.v1
      每个 Tensor 主体：39 个优选轴值占全部轴槽位 ≥ 80%（硬门槛，无容差）
  规则 9  optional_presence.v4
      每个可选参数：出现条数 ≥ N/2（硬门槛）
  规则 15 tensorlist_length_ratio.v1
      全部 list(Tensor) 参数合并，长度档覆盖 ≥ 80% 支持档

后续 B 组规则（10/17/19/21 等）按同一 evaluate 接口扩展。

用法：
  python scripts/validate_atk_coverage.py --cases <cases.json> \
      [--constraints <constraints.json>] [--output <report.json>] [--strict]

退出码：0 = 全 PASS / 无主体（advisory 默认）；--strict 时 GAP 返回 1
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

# 规则 15 的 8 个长度等价类（与 atk_coverage_distribution.json 的 buckets 同源）
LENGTH_BUCKETS = [
    (1, 16), (17, 32), (33, 48), (49, 64),
    (65, 80), (81, 96), (97, 112), (113, 128),
]
BUCKET_NAMES = [f"{lo}-{hi}" for lo, hi in LENGTH_BUCKETS]

# constraints.json 里 list(Tensor) 的类型标识（原始声明形态与 ATK 形态都接受）
TENSORS_TYPE_NAMES = {"aclTensorList", "tensors"}

# 规则 2/3 的 Tensor 主体类型（cases.json 里的 ATK type）
TENSOR_TYPE_NAMES = {"tensor", "tensors", "tensor_tuple"}

# 规则 3 的优选轴值兜底（优先从 atk_coverage_distribution.json 读取，与生成侧同源）
PREFERRED_AXIS_VALUES_FALLBACK = [
    1, 2, 4, 7, 8, 9, 15, 17, 31, 33, 40, 48, 56, 63, 64, 65, 72, 127, 129,
    192, 255, 257, 320, 448, 511, 513, 576, 1023, 1024, 1025, 3072, 5120,
    7168, 9216, 16385, 32769, 65537, 131073, 262145,
]


def bucket_index(length):
    """长度值归入 8 档之一；域外（<1 或 >128）返回 None。"""
    if not isinstance(length, int):
        return None
    for i, (lo, hi) in enumerate(LENGTH_BUCKETS):
        if lo <= length <= hi:
            return i
    return None


def unwrap_field(field):
    """constraints.json 字段可能是 {value: X, src_text: ...} 包装或裸值，统一解包。"""
    if isinstance(field, dict):
        return field.get("value")
    return field


# constraints.json 参数体的已知字段名（用于区分扁平结构与平台嵌套结构）
KNOWN_PARAM_FIELDS = {
    "type", "format", "dtype", "dimensions", "array_length", "array_length_expr",
    "allowed_range_value", "is_optional", "description",
    "is_support_discontinuous", "is_operator_param",
}


def resolve_param_attrs(attr):
    """兼容 constraints.json 两种参数结构，返回属性 dict 列表。

    扁平结构：{param: {"type": {...}, "is_optional": {...}, ...}}
    平台嵌套结构：{param: {"Atlas A2系列产品": {"type": {...}, ...}, ...}}
    平台嵌套时返回全部平台的子 dict（调用方取并集视角：任一平台声明即算）。
    """
    if not isinstance(attr, dict) or not attr:
        return []
    if any(k in KNOWN_PARAM_FIELDS for k in attr.keys()):
        return [attr]
    # 平台嵌套：每个平台一个子 dict
    return [sub for sub in attr.values() if isinstance(sub, dict)]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_cases(cases_data):
    """cases.json 兼容两种形态：裸 list 或 {"cases": [...]}。"""
    if isinstance(cases_data, list):
        return cases_data
    if isinstance(cases_data, dict):
        inner = cases_data.get("cases")
        if isinstance(inner, list):
            return inner
    raise ValueError("cases.json 既不是 list 也不含 cases 字段")


def collect_tensors_params(constraints):
    """从 constraints.json 收集 list(Tensor) 参数及其 array_length 声明。

    返回 {param_name: array_length_items}（items 为 [lo,hi] 区间或离散 int 的列表）。
    兼容扁平/平台嵌套两种结构；多平台时取并集（任一平台声明即算）。
    constraints 缺失时返回空 dict（支持档按全 8 档兜底由调用方处理）。
    """
    params = {}
    if not isinstance(constraints, dict):
        return params
    for section in ("inputs", "outputs"):
        section_data = constraints.get(section)
        if not isinstance(section_data, dict):
            continue
        for param_name, attr in section_data.items():
            for sub_attr in resolve_param_attrs(attr):
                ptype = unwrap_field(sub_attr.get("type"))
                if ptype not in TENSORS_TYPE_NAMES:
                    continue
                array_length = unwrap_field(sub_attr.get("array_length"))
                if array_length is None:
                    array_length = []
                if not isinstance(array_length, list):
                    array_length = [array_length]
                existing = params.setdefault(param_name, [])
                existing.extend(array_length)
    return params


def reachable_buckets(array_length_items):
    """单参数 array_length 声明可达的档集合。

    无声明（空）→ 全 8 档；区间 [lo,hi] → 与之相交的档；离散 int → 所在档。
    """
    if not array_length_items:
        return set(range(len(LENGTH_BUCKETS)))
    reachable = set()
    for item in array_length_items:
        if isinstance(item, list) and len(item) >= 2:
            lo, hi = item[0], item[1]
            if not (isinstance(lo, int) and isinstance(hi, int)):
                continue
            for i, (blo, bhi) in enumerate(LENGTH_BUCKETS):
                if lo <= bhi and hi >= blo:  # 区间相交
                    reachable.add(i)
        elif isinstance(item, int):
            idx = bucket_index(item)
            if idx is not None:
                reachable.add(idx)
    return reachable


def load_preferred_axis_values():
    """规则 3 的优选轴值：优先读 atk_coverage_distribution.json（与生成侧同源），
    读不到用文档硬编码兜底。"""
    config_path = (Path(__file__).resolve().parent.parent
                   / "agent" / "generators" / "configs" / "atk_coverage_distribution.json")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        values = cfg.get("preferred_axis_values", {}).get("values")
        if values:
            return set(values)
    except Exception:
        pass
    return set(PREFERRED_AXIS_VALUES_FALLBACK)


# ===== 规则 2：shape_axis_diversity.v1 =====

def collect_tensor_shapes(cases):
    """收集每个 Tensor 主体的 shape 序列：{param_name: [shape, ...]}（逐用例）。"""
    shapes = {}
    for case in cases:
        for inp in case.get("inputs", []) or []:
            if inp.get("type") not in TENSOR_TYPE_NAMES:
                continue
            name = inp.get("name")
            if name is None:
                continue
            shapes.setdefault(name, []).append(inp.get("shape"))
    return shapes


def evaluate_rule2(cases, constraints):
    """规则 2：每个 Tensor 主体，Shape 指纹唯一率 ≥ 0.80（硬门槛）。"""
    shapes = collect_tensor_shapes(cases)
    if not shapes:
        return {
            "rule_id": "shape_axis_diversity.v1",
            "status": "NOT_APPLICABLE",
            "description": "每个 Tensor 主体：Shape 指纹唯一率 ≥ 0.80",
            "details": {"reason": "cases.json 中没有 Tensor 主体参数"},
            "gap_detail": [],
        }

    preferred = None  # 规则 2 不用优选值
    per_param = {}
    gap_detail = []
    for name, shape_list in shapes.items():
        fingerprints = [tuple(s) for s in shape_list if s is not None]
        if not fingerprints:
            continue
        total = len(fingerprints)
        unique = len(set(fingerprints))
        uniqueness = round(unique / total, 4)
        passed = uniqueness >= 0.80
        repeat_counter = Counter(fingerprints)
        top_repeats = [
            {"shape": list(fp), "count": cnt}
            for fp, cnt in repeat_counter.most_common(5) if cnt > 1
        ]
        per_param[name] = {
            "total_cases": total,
            "unique_fingerprints": unique,
            "uniqueness": uniqueness,
            "threshold": 0.80,
            "passed": passed,
            "top_repeated_shapes": top_repeats,
        }
        if not passed:
            gap_detail.append(
                f"参数 '{name}' 指纹唯一率 {uniqueness:.2f} < 0.80"
                f"（{unique}/{total} 唯一）；重复最多："
                + "; ".join(f"{r['shape']}×{r['count']}" for r in top_repeats[:3])
            )

    status = "PASS" if all(p["passed"] for p in per_param.values()) else "GAP"
    return {
        "rule_id": "shape_axis_diversity.v1",
        "status": status,
        "description": "每个 Tensor 主体：Shape 指纹唯一率 ≥ 0.80",
        "details": {"per_param": per_param},
        "gap_detail": gap_detail,
    }


# ===== 规则 3：shape_axis_ratio.v1 =====

def evaluate_rule3(cases, constraints):
    """规则 3：每个 Tensor 主体，39 优选轴值占全部轴槽位 ≥ 80%（硬门槛）。"""
    shapes = collect_tensor_shapes(cases)
    if not shapes:
        return {
            "rule_id": "shape_axis_ratio.v1",
            "status": "NOT_APPLICABLE",
            "description": "每个 Tensor 主体：39 优选轴值占全部轴槽位 ≥ 80%",
            "details": {"reason": "cases.json 中没有 Tensor 主体参数"},
            "gap_detail": [],
        }

    preferred = load_preferred_axis_values()
    per_param = {}
    gap_detail = []
    for name, shape_list in shapes.items():
        slots = []
        for s in shape_list:
            if isinstance(s, list):
                slots.extend(v for v in s if isinstance(v, int))
        if not slots:
            continue
        total = len(slots)
        hit = sum(1 for v in slots if v in preferred)
        ratio = round(hit / total, 4)
        passed = ratio >= 0.80
        non_preferred_counter = Counter(v for v in slots if v not in preferred)
        top_non_preferred = [
            {"value": v, "count": cnt}
            for v, cnt in non_preferred_counter.most_common(5)
        ]
        per_param[name] = {
            "total_slots": total,
            "preferred_slots": hit,
            "ratio": ratio,
            "threshold": 0.80,
            "passed": passed,
            "top_non_preferred_values": top_non_preferred,
        }
        if not passed:
            gap_detail.append(
                f"参数 '{name}' 优选轴值占比 {ratio:.2f} < 0.80"
                f"（{hit}/{total} 槽位）；非优选值 top："
                + "; ".join(f"{r['value']}×{r['count']}" for r in top_non_preferred[:3])
            )

    status = "PASS" if all(p["passed"] for p in per_param.values()) else "GAP"
    return {
        "rule_id": "shape_axis_ratio.v1",
        "status": status,
        "description": "每个 Tensor 主体：39 优选轴值占全部轴槽位 ≥ 80%",
        "details": {"per_param": per_param},
        "gap_detail": gap_detail,
    }


# ===== 规则 9：optional_presence.v4 =====

def evaluate_rule9(cases, constraints):
    """规则 9：每个可选参数出现条数 ≥ N/2（硬门槛）。"""
    if not isinstance(constraints, dict):
        return {
            "rule_id": "optional_presence.v4",
            "status": "NOT_APPLICABLE",
            "description": "每个可选参数：出现条数 ≥ N/2",
            "details": {"reason": "未提供 constraints.json，无法判定可选参数"},
            "gap_detail": [],
        }

    optional_params = []
    for section in ("inputs", "outputs"):
        section_data = constraints.get(section)
        if not isinstance(section_data, dict):
            continue
        for param_name, attr in section_data.items():
            # 兼容平台嵌套：任一平台声明 is_optional=true 即算可选参数
            for sub_attr in resolve_param_attrs(attr):
                if unwrap_field(sub_attr.get("is_optional")) is True:
                    optional_params.append(param_name)
                    break

    if not optional_params:
        return {
            "rule_id": "optional_presence.v4",
            "status": "NOT_APPLICABLE",
            "description": "每个可选参数：出现条数 ≥ N/2",
            "details": {"reason": "constraints.json 中没有可选参数"},
            "gap_detail": [],
        }

    total = len(cases)
    per_param = {}
    gap_detail = []
    for name in optional_params:
        present = sum(
            1 for case in cases
            if any(inp.get("name") == name for inp in case.get("inputs", []) or [])
        )
        passed = present * 2 >= total  # ≥ N/2
        per_param[name] = {
            "present_cases": present,
            "total_cases": total,
            "required_min": math.ceil(total / 2),
            "passed": passed,
        }
        if not passed:
            gap_detail.append(
                f"可选参数 '{name}' 出现 {present}/{total} 条，"
                f"要求 ≥ {math.ceil(total / 2)} 条"
            )

    status = "PASS" if all(p["passed"] for p in per_param.values()) else "GAP"
    return {
        "rule_id": "optional_presence.v4",
        "status": status,
        "description": "每个可选参数：出现条数 ≥ N/2",
        "details": {"per_param": per_param},
        "gap_detail": gap_detail,
    }


def evaluate_rule15(cases, constraints):
    """规则 15 tensorlist_length_ratio.v1：合并长度档覆盖 ≥ 80% 支持档。"""
    # 1. 支持档（分母）：全部 tensors 参数可达档的并集
    tensors_params = collect_tensors_params(constraints)
    if not tensors_params:
        # constraints 缺失或没有声明 list(Tensor) 参数：
        # 仍可从 cases.json 侧判定主体是否存在
        tensors_params = {}
    supported = set()
    for items in tensors_params.values():
        supported |= reachable_buckets(items)

    # 2. 命中档：扫 cases.json 里全部 tensors 输入的 length
    hit_counter = Counter()
    observed_params = set()
    outside_domain = 0
    for case in cases:
        for inp in case.get("inputs", []) or []:
            if inp.get("type") != "tensors":
                continue
            observed_params.add(inp.get("name"))
            length = inp.get("length")
            idx = bucket_index(length)
            if idx is None:
                if length is not None:
                    outside_domain += 1
                continue
            hit_counter[idx] += 1

    # 主体判定：cases.json 里没有 tensors 输入 → 无主体，不评
    if not observed_params:
        return {
            "rule_id": "tensorlist_length_ratio.v1",
            "status": "NOT_APPLICABLE",
            "description": "全部 list(Tensor) 参数合并，长度档覆盖 ≥ 80% 支持档",
            "details": {"reason": "cases.json 中没有 type=tensors 的输入参数"},
            "gap_detail": [],
        }

    # constraints 缺失时支持档兜底为全 8 档
    if not supported:
        supported = set(range(len(LENGTH_BUCKETS)))

    hit = set(hit_counter.keys())
    required = math.ceil(0.8 * len(supported))
    hit_count = len(hit)
    status = "PASS" if hit_count >= required else "GAP"

    details = {
        "tensors_params_observed": sorted(p for p in observed_params if p),
        "tensors_params_declared": sorted(tensors_params.keys()),
        "supported_buckets": [BUCKET_NAMES[i] for i in sorted(supported)],
        "hit_buckets": [BUCKET_NAMES[i] for i in sorted(hit)],
        "missed_buckets": [BUCKET_NAMES[i] for i in sorted(supported - hit)],
        "supported_classes": len(supported),
        "hit_classes": hit_count,
        "required_classes": required,
        "coverage": round(hit_count / len(supported), 4) if supported else 0.0,
        "length_distribution": {BUCKET_NAMES[i]: hit_counter[i] for i in sorted(hit_counter)},
        "outside_domain_lengths": outside_domain,
    }
    gap_detail = []
    if status == "GAP":
        gap_detail.append(
            f"长度档覆盖 {hit_count}/{len(supported)} = "
            f"{details['coverage']:.0%}，要求 ≥ {required} 档（80%）；"
            f"未命中档：{details['missed_buckets']}"
        )
    return {
        "rule_id": "tensorlist_length_ratio.v1",
        "status": status,
        "description": "全部 list(Tensor) 参数合并，长度档覆盖 ≥ 80% 支持档",
        "details": details,
        "gap_detail": gap_detail,
    }


# ===== 规则 17：tensorlist_dtype_ratio.v1 =====

# constraints 侧大写 dtype → cases 侧小写形态的归一映射（够用即可，未尽项原样小写）
_DTYPE_NORMALIZE = {
    "BFLOAT16": "bf16", "FLOAT16": "fp16", "FLOAT32": "fp32", "FLOAT64": "fp64",
    "FLOAT": "fp32", "DOUBLE": "fp64", "HFLOAT32": "hf32",
    "INT8": "int8", "UINT8": "uint8", "INT16": "int16", "UINT16": "uint16",
    "INT32": "int32", "UINT32": "uint32", "INT64": "int64", "UINT64": "uint64",
    "BOOL": "bool", "COMPLEX64": "complex64", "COMPLEX128": "complex128",
}


def normalize_dtype(value):
    """constraints 大写 dtype 名 → cases.json 的小写形态归一。"""
    if not isinstance(value, str):
        return value
    return _DTYPE_NORMALIZE.get(value.upper(), value.lower())


def collect_tensors_dtype_domains(constraints):
    """从 constraints.json 收集全部 list(Tensor) 参数 dtype 声明域的并集（归一化后）。

    兼容平台嵌套；多平台取并集。返回 set；无声明参数或 constraints 缺失返回空 set。
    """
    domains = set()
    if not isinstance(constraints, dict):
        return domains
    for section in ("inputs", "outputs"):
        section_data = constraints.get(section)
        if not isinstance(section_data, dict):
            continue
        for param_name, attr in section_data.items():
            for sub_attr in resolve_param_attrs(attr):
                ptype = unwrap_field(sub_attr.get("type"))
                if ptype not in TENSORS_TYPE_NAMES:
                    continue
                dtype_value = unwrap_field(sub_attr.get("dtype"))
                if not isinstance(dtype_value, list):
                    dtype_value = [dtype_value] if dtype_value else []
                for d in dtype_value:
                    if d is not None:
                        domains.add(normalize_dtype(d))
    return domains


def evaluate_rule17(cases, constraints):
    """规则 17：全部参数合并的元素槽位流，dtype 覆盖 ≥ 80% 支持域。

    - 槽位流：每个 tensors 输入按 length 展开（元素同 dtype，槽位 = length 个）
    - 分母：constraints 里全部 tensors 参数 dtype 声明域的并集（非 16 全量）；
      constraints 缺失时以 cases 侧出现过的 dtype 集合兜底（此时覆盖恒 100%）
    - 命中：该 dtype 在槽位流中出现过 ≥1 槽
    - PASS ⇔ 命中种数 ≥ ceil(0.8 × 支持种数)
    """
    slot_counter = Counter()
    observed_params = set()
    zero_length_cases = 0
    for case in cases:
        for inp in case.get("inputs", []) or []:
            if inp.get("type") != "tensors":
                continue
            observed_params.add(inp.get("name"))
            dtype = inp.get("dtype")
            length = inp.get("length")
            if not isinstance(dtype, str):
                continue
            if not isinstance(length, int) or length <= 0:
                if length == 0:
                    zero_length_cases += 1
                continue  # 无 length 的 tensors 视为 1 槽也计 dtype 覆盖
            slot_counter[dtype] += length

    if not observed_params:
        return {
            "rule_id": "tensorlist_dtype_ratio.v1",
            "status": "NOT_APPLICABLE",
            "description": "全部参数合并的元素槽位流，dtype 覆盖 ≥ 80% 支持域",
            "details": {"reason": "cases.json 中没有 type=tensors 的输入参数"},
            "gap_detail": [],
        }

    # cases 侧出现过的 dtype（含无 length 的输入，按 1 槽计）
    for case in cases:
        for inp in case.get("inputs", []) or []:
            if inp.get("type") == "tensors" and isinstance(inp.get("dtype"), str):
                slot_counter.setdefault(inp["dtype"], 0)

    supported = collect_tensors_dtype_domains(constraints)
    if not supported:
        # constraints 缺失 → 以 cases 侧出现集兜底（覆盖恒 100%，advisory 注明）
        supported = set(slot_counter.keys())

    hit = set(slot_counter.keys())
    required = math.ceil(0.8 * len(supported))
    hit_count = len(hit)
    status = "PASS" if hit_count >= required else "GAP"

    details = {
        "tensors_params_observed": sorted(p for p in observed_params if p),
        "supported_dtypes": sorted(supported),
        "hit_dtypes": sorted(hit),
        "missed_dtypes": sorted(supported - hit),
        "supported_classes": len(supported),
        "hit_classes": hit_count,
        "required_classes": required,
        "coverage": round(hit_count / len(supported), 4) if supported else 0.0,
        "slot_distribution": dict(slot_counter),
        "total_slots": sum(slot_counter.values()),
        "zero_length_cases": zero_length_cases,
    }
    gap_detail = []
    if status == "GAP":
        gap_detail.append(
            f"元素 dtype 覆盖 {hit_count}/{len(supported)} = "
            f"{details['coverage']:.0%}，要求 ≥ {required} 种（80%）；"
            f"未出现：{details['missed_dtypes']}"
        )
    return {
        "rule_id": "tensorlist_dtype_ratio.v1",
        "status": status,
        "description": "全部参数合并的元素槽位流，dtype 覆盖 ≥ 80% 支持域",
        "details": details,
        "gap_detail": gap_detail,
    }


# ===== 规则 19：tensorlist_ndim_ratio.v1 =====

def collect_tensors_ndim_domains(constraints):
    """从 constraints.json 收集全部 list(Tensor) 参数 ndim 声明域的并集。

    兼容平台嵌套；多平台取并集。无声明的参数按本仓库默认域 [1..8] 计入。
    ndim=0（rank-0）不进入支持域（规则 18 口径：shape=[] 的元素不进入该分母）。
    constraints 缺失返回空 set（由调用方以 cases 侧出现集兜底）。
    """
    domains = set()
    has_tensors_param = False
    if not isinstance(constraints, dict):
        return domains
    for section in ("inputs", "outputs"):
        section_data = constraints.get(section)
        if not isinstance(section_data, dict):
            continue
        for param_name, attr in section_data.items():
            for sub_attr in resolve_param_attrs(attr):
                ptype = unwrap_field(sub_attr.get("type"))
                if ptype not in TENSORS_TYPE_NAMES:
                    continue
                has_tensors_param = True
                dim_value = unwrap_field(sub_attr.get("dimensions"))
                if isinstance(dim_value, list) and dim_value:
                    domains.update(
                        d for d in dim_value if isinstance(d, int) and d > 0)
                else:
                    # 无声明 → 本仓库默认域 [1..8]
                    domains.update(range(1, 9))
    if not has_tensors_param:
        return set()
    return domains


def evaluate_rule19(cases, constraints):
    """规则 19：全部 list(Tensor) 参数合并的元素槽位流，ndim 覆盖 ≥ 80% 支持域。

    - 槽位流：每个 tensors 输入按 length 展开（元素同 shape → 槽位 ndim = len(shape)）
    - shape=[]（rank-0）的元素不进入统计（规则 18 同口径）
    - 分母：constraints 里全部 tensors 参数 dimensions 声明域的并集；
      无声明的参数按默认 [1..8] 计入；constraints 缺失时以 cases 侧出现集兜底
    - 命中：该 ndim 在槽位流中出现过 ≥1 槽
    - PASS ⇔ 命中种数 ≥ ceil(0.8 × 支持种数)
    """
    slot_counter = Counter()
    observed_params = set()
    rank0_slots = 0
    for case in cases:
        for inp in case.get("inputs", []) or []:
            if inp.get("type") != "tensors":
                continue
            observed_params.add(inp.get("name"))
            shape = inp.get("shape")
            if not isinstance(shape, list):
                continue
            if len(shape) == 0:
                # rank-0 元素：不进入该规则统计（规则 18 同口径）
                rank0_slots += 1
                continue
            ndim = len(shape)
            length = inp.get("length") if isinstance(inp.get("length"), int) else 1
            slot_counter[ndim] += max(length, 1)

    if not observed_params:
        return {
            "rule_id": "tensorlist_ndim_ratio.v1",
            "status": "NOT_APPLICABLE",
            "description": "全部参数合并的元素槽位流，ndim 覆盖 ≥ 80% 支持域",
            "details": {"reason": "cases.json 中没有 type=tensors 的输入参数"},
            "gap_detail": [],
        }

    supported = collect_tensors_ndim_domains(constraints)
    if not supported:
        # constraints 缺失 → 以 cases 侧出现集兜底（覆盖恒 100%）
        supported = set(slot_counter.keys())

    hit = set(slot_counter.keys())
    required = math.ceil(0.8 * len(supported))
    hit_count = len(hit)
    status = "PASS" if hit_count >= required else "GAP"

    details = {
        "tensors_params_observed": sorted(p for p in observed_params if p),
        "supported_ndims": sorted(supported),
        "hit_ndims": sorted(hit),
        "missed_ndims": sorted(supported - hit),
        "supported_classes": len(supported),
        "hit_classes": hit_count,
        "required_classes": required,
        "coverage": round(hit_count / len(supported), 4) if supported else 0.0,
        "slot_distribution": {str(k): v for k, v in sorted(slot_counter.items())},
        "total_slots": sum(slot_counter.values()),
        "rank0_slots_excluded": rank0_slots,
    }
    gap_detail = []
    if status == "GAP":
        gap_detail.append(
            f"元素 ndim 覆盖 {hit_count}/{len(supported)} = "
            f"{details['coverage']:.0%}，要求 ≥ {required} 种（80%）；"
            f"未出现：{details['missed_ndims']}"
        )
    return {
        "rule_id": "tensorlist_ndim_ratio.v1",
        "status": status,
        "description": "全部参数合并的元素槽位流，ndim 覆盖 ≥ 80% 支持域",
        "details": details,
        "gap_detail": gap_detail,
    }


# ===== 规则 21：tensorlist_byte_limit.v1 =====

# dtype → 单元素字节数（cases.json 小写形态；未知 dtype 按保守 8 字节估）
DTYPE_BYTES = {
    "fp64": 8, "double": 8, "int64": 8, "uint64": 8,
    "complex64": 8,
    "fp32": 4, "float": 4, "hf32": 4, "int32": 4, "uint32": 4,
    "complex128": 16,
    "fp16": 2, "bf16": 2, "int16": 2, "uint16": 2,
    "int8": 1, "uint8": 1, "bool": 1,
    "hifloat8": 1, "float8_e5m2": 1, "float8_e4m3fn": 1, "float8_e8m0": 1,
    "float6_e3m2": 1, "float6_e2m3": 1, "float4_e2m1": 1, "float4_e1m2": 1,
    "int4": 1, "uint4": 1,
}
_DEFAULT_DTYPE_BYTES = 8   # 未知 dtype 保守估

DEFAULT_BYTE_LIMIT_GIB = 32


def _dtype_bytes(dtype):
    if not isinstance(dtype, str):
        return _DEFAULT_DTYPE_BYTES
    return DTYPE_BYTES.get(dtype, DTYPE_BYTES.get(dtype.lower(), _DEFAULT_DTYPE_BYTES))


def evaluate_rule21(cases, constraints):
    """规则 21：单个用例张量合计 ≤ 32 GiB（Validator 侧合计字节检查）。

    - 逐用例聚合全部 tensor/tensors/tensor_tuple 输入：
        tensor:   prod(shape) × dtype字节数
        tensors:  length × prod(shape) × dtype字节数
    - 超限用例记 INPUT_RESOURCE_LIMIT_EXCEEDED（id + 明细 + 字节数）
    - PASS ⇔ 超限用例数 = 0
    - 与生成侧元素数限制互补：生成侧管单参数不爆，本规则管用例级合计
    """
    limit_bytes = DEFAULT_BYTE_LIMIT_GIB * (1024 ** 3)

    def _shape_of(case, param_name):
        for inp in case.get("inputs", []) or []:
            if inp.get("name") == param_name:
                return inp.get("shape")
        return None

    per_case = []
    exceeded = []
    for case in cases:
        case_id = case.get("id")
        total = 0
        breakdown = []
        for inp in case.get("inputs", []) or []:
            if inp.get("type") not in TENSOR_TYPE_NAMES:
                continue
            shape = inp.get("shape")
            if not isinstance(shape, list):
                continue
            numel = 1
            for v in shape:
                if not isinstance(v, int) or v <= 0:
                    break
                numel *= v
            else:
                bytes_per = _dtype_bytes(inp.get("dtype"))
                length = inp.get("length") if isinstance(inp.get("length"), int) else 1
                entry_bytes = numel * bytes_per * max(length, 1)
                total += entry_bytes
                breakdown.append({
                    "param": inp.get("name"),
                    "shape": shape,
                    "dtype": inp.get("dtype"),
                    "bytes_per_element": bytes_per,
                    "length": max(length, 1),
                    "bytes": entry_bytes,
                })
        per_case.append({"case_id": case_id, "total_bytes": total})
        if total > limit_bytes:
            # 大头参数排序，方便回溯是哪个输入爆的
            top = sorted(breakdown, key=lambda b: b["bytes"], reverse=True)[:3]
            exceeded.append({
                "case_id": case_id,
                "total_gib": round(total / (1024 ** 3), 2),
                "top_inputs": [
                    f"{b['param']}(shape={b['shape']}, dtype={b['dtype']}, "
                    f"len={b['length']}, {b['bytes'] / (1024 ** 3):.2f} GiB)"
                    for b in top
                ],
            })
    if not cases:
        return {
            "rule_id": "tensorlist_byte_limit.v1",
            "status": "NOT_APPLICABLE",
            "description": "单个用例张量合计 ≤ 32 GiB",
            "details": {"reason": "cases.json 为空"},
            "gap_detail": [],
        }

    status = "PASS" if not exceeded else "GAP"
    max_case = max(per_case, key=lambda c: c["total_bytes"]) if per_case else None
    details = {
        "byte_limit_gib": DEFAULT_BYTE_LIMIT_GIB,
        "checked_cases": len(cases),
        "tensor_cases": sum(1 for c in per_case if c["total_bytes"] > 0),
        "exceeded_cases": len(exceeded),
        "max_case_bytes_gib": round(max_case["total_bytes"] / (1024 ** 3), 3)
        if max_case else 0.0,
        "exceeded": exceeded,
    }
    gap_detail = []
    if exceeded:
        gap_detail.append(
            f"{len(exceeded)} 条用例张量合计超 {DEFAULT_BYTE_LIMIT_GIB} GiB"
            f"（INPUT_RESOURCE_LIMIT_EXCEEDED）；"
            + "; ".join(
                f"case {e['case_id']}={e['total_gib']} GiB "
                f"[{' | '.join(e['top_inputs'])}]" for e in exceeded[:3]
            )
        )
    return {
        "rule_id": "tensorlist_byte_limit.v1",
        "status": status,
        "description": "单个用例张量合计 ≤ 32 GiB",
        "details": details,
        "gap_detail": gap_detail,
    }


# ===== 规则 10：non_enum_scalar_uniqueness.v2 =====

# cases.json 侧标量类型（ATK type）
SCALAR_TYPE_NAMES = {"scalar", "attr"}
# 规则 10 唯一率门槛（硬门槛，无容差）
UNIQUENESS_THRESHOLD = 0.80
# int 数值 dtype（用于小域整数点枚举判定）
INT_DTYPE_NAMES = {"int", "int8", "int16", "int32", "int64",
                   "uint8", "uint16", "uint32", "uint64", "int4", "uint4"}


def collect_scalar_decl(constraints):
    """从 constraints.json 收集非枚举数值标量参数的声明信息。

    返回 {param_name: {"is_enum": bool, "range": (lo,hi) 或 None, "int_dtype": bool}}。
    - is_enum=True（allowed_range_value type=enum）→ 归规则 13，规则 10 跳过；
    - range=(lo,hi) 且 int_dtype → 闭区间整数点可枚举（小域判定材料）；
    兼容平台嵌套（任一平台声明即算）。
    """
    decls = {}
    if not isinstance(constraints, dict):
        return decls
    for section in ("inputs", "outputs"):
        section_data = constraints.get(section)
        if not isinstance(section_data, dict):
            continue
        for param_name, attr in section_data.items():
            for sub_attr in resolve_param_attrs(attr):
                ptype = unwrap_field(sub_attr.get("type"))
                if ptype not in ("aclScalar", "scalar", "attr"):
                    continue
                info = decls.setdefault(param_name, {
                    "is_enum": False, "range": None, "int_dtype": False})
                allowed = sub_attr.get("allowed_range_value")
                allowed_value = unwrap_field(allowed) if isinstance(allowed, dict) else allowed
                allowed_type = (allowed.get("type") if isinstance(allowed, dict) else None) or \
                               (sub_attr.get("allowed_range_value", {}).get("type")
                                if isinstance(sub_attr.get("allowed_range_value"), dict) else None)
                if allowed_type == "enum" or (
                        isinstance(allowed_value, list) and allowed_value
                        and not any(isinstance(v, list) for v in allowed_value)):
                    info["is_enum"] = True
                if isinstance(allowed_value, list):
                    for item in allowed_value:
                        if isinstance(item, list) and len(item) >= 2 \
                                and isinstance(item[0], int) and isinstance(item[1], int):
                            lo, hi = item[0], item[1]
                            prev = info["range"]
                            if prev is None:
                                info["range"] = (lo, hi)
                            else:
                                info["range"] = (min(prev[0], lo), max(prev[1], hi))
                dtypes = unwrap_field(sub_attr.get("dtype"))
                if isinstance(dtypes, list):
                    info["int_dtype"] = info["int_dtype"] or any(
                        isinstance(d, str) and d.upper() in INT_DTYPE_NAMES for d in dtypes)
                elif isinstance(dtypes, str):
                    info["int_dtype"] = dtypes.upper() in INT_DTYPE_NAMES
    return decls


def _norm_scalar_value(value):
    """标量取值归一化：数值统一为 float（2 与 2.0 同值；0.5 与 0.50 同值）。"""
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", float(value))
    if isinstance(value, str):
        try:
            return ("num", float(value))
        except ValueError:
            return ("str", value)
    return ("other", str(value))


def evaluate_rule10(cases, constraints):
    """规则 10：非枚举标量参数 —— 唯一率 ≥ 0.80；命中有限小域改逐值均分（§1.1）。

    分流（§1.1 三条件）：
    - enum 声明参数 → 归规则 13，跳过；
    - int 闭区间小域（1 ≤ 点数 < N×0.8）→ 逐值配额（q=出现数/点数，20% 容差，
      每值 ≥1 条；点数 ≤2 → 只记覆盖事实不判）；
    - 其余 → 唯一率：归一化去重 / 出现数 ≥ 0.80（硬门槛）；
    - 区间/dict 形态取值（未落值）→ 唯一率不可评（执行侧才采样）→ 单参数记
      materialize_pending，状态 N/A_PENDING（不改整体 PASS/GAP，报告可见）。
    """
    decls = collect_scalar_decl(constraints)
    if not decls:
        return {
            "rule_id": "non_enum_scalar_uniqueness.v2",
            "status": "NOT_APPLICABLE",
            "description": "非枚举标量参数：唯一率 ≥ 0.80；有限小域改逐值均分（§1.1）",
            "details": {"reason": "constraints.json 中没有标量参数（或未提供 constraints）"},
            "gap_detail": [],
        }

    # cases 侧取值收集（按参数）
    values_by_param = {}
    pending_by_param = {}
    for case in cases:
        for inp in case.get("inputs", []) or []:
            if inp.get("type") not in SCALAR_TYPE_NAMES:
                continue
            name = inp.get("name")
            if name not in decls:
                continue
            rv = inp.get("range_values")
            if isinstance(rv, (int, float)) and not isinstance(rv, bool):
                values_by_param.setdefault(name, []).append(rv)
            elif isinstance(rv, str):
                values_by_param.setdefault(name, []).append(rv)
            else:
                # 区间/dict/未落值形态 → 唯一率不可评，记 pending
                pending_by_param.setdefault(name, []).append(rv)

    per_param = {}
    gap_detail = []
    n_cases = len(cases)
    for name, decl in decls.items():
        if decl["is_enum"]:
            per_param[name] = {"mode": "skipped_enum", "note": "enum 声明归规则 13"}
            continue
        values = values_by_param.get(name, [])
        pending = pending_by_param.get(name, [])
        total_seen = len(values) + len(pending)

        if values:
            # §1.1 有限小域判定：int 闭区间声明 + 整数点数可枚举
            domain_points = None
            if decl["range"] and decl["int_dtype"]:
                lo, hi = decl["range"]
                if hi >= lo:
                    domain_points = hi - lo + 1
            if domain_points is not None and 1 <= domain_points < n_cases * UNIQUENESS_THRESHOLD:
                if domain_points <= 2:
                    per_param[name] = {
                        "mode": "small_domain_le2", "domain": [decl["range"][0], decl["range"][1]],
                        "note": "≤2 点特例：只记区间覆盖事实，不发配额（§1.1）",
                        "covered": len(values) > 0,
                    }
                    continue
                # 逐值配额模式
                counter = Counter(_norm_scalar_value(v) for v in values)
                q = total_seen / domain_points
                low, high = math.floor(q * 0.8), math.ceil(q * 1.2)
                missing = []
                out_of_range = []
                for i in range(decl["range"][0], decl["range"][1] + 1):
                    cnt = counter.get(("num", float(i)), 0)
                    if cnt == 0:
                        missing.append(i)
                    elif cnt < low or cnt > high:
                        out_of_range.append({"value": i, "count": cnt,
                                             "quota_interval": [low, high]})
                passed = not missing and not out_of_range
                per_param[name] = {
                    "mode": "per_value_quota", "domain": [decl["range"][0], decl["range"][1]],
                    "domain_points": domain_points, "quota": round(q, 2),
                    "quota_interval": [low, high], "observed": total_seen,
                    "missing_values": missing, "out_of_range": out_of_range,
                    "passed": passed,
                }
                if not passed:
                    if missing:
                        gap_detail.append(
                            f"参数 '{name}' 小域 [{decl['range'][0]},{decl['range'][1]}] "
                            f"有 {len(missing)} 个值未出现：{missing[:10]}"
                            + ("..." if len(missing) > 10 else ""))
                    if out_of_range:
                        worst = out_of_range[:3]
                        gap_detail.append(
                            f"参数 '{name}' 逐值配额 [{low},{high}] 超界："
                            + "; ".join(f"{w['value']}×{w['count']}" for w in worst))
                continue

            # 唯一率模式（数值形态）
            normalized = [_norm_scalar_value(v) for v in values]
            unique = len(set(normalized))
            uniqueness = round(unique / len(values), 4) if values else 0.0
            passed = uniqueness >= UNIQUENESS_THRESHOLD
            entry = {
                "mode": "uniqueness", "observed": len(values),
                "unique": unique, "uniqueness": uniqueness,
                "threshold": UNIQUENESS_THRESHOLD, "passed": passed,
            }
            if pending:
                entry["materialize_pending"] = len(pending)
                entry["note"] = (f"{len(pending)} 条区间/dict 形态未落值，"
                                 f"未计入唯一率（生成加 --atk-coverage 可落值）")
            per_param[name] = entry
            if not passed:
                top_dup = Counter(normalized).most_common(3)
                gap_detail.append(
                    f"参数 '{name}' 唯一率 {uniqueness:.2f} < {UNIQUENESS_THRESHOLD}"
                    f"（{unique}/{len(values)} 唯一）；高频值："
                    + "; ".join(f"{str(k[1])}×{c}" for k, c in top_dup))
        elif pending:
            # 全部未落值 → 该参数 N/A
            per_param[name] = {
                "mode": "materialize_pending_all",
                "observed": len(pending),
                "note": "取值未落定（区间/dict 声明，执行侧才采样），唯一率无法评估",
            }
        else:
            per_param[name] = {"mode": "absent", "note": "cases.json 中未出现该参数"}

    judged = [p for p in per_param.values() if p.get("passed") is not None]
    any_fail = any(not p["passed"] for p in judged)
    if judged:
        status = "GAP" if any_fail else "PASS"
    else:
        # 没有任何可判参数（全 pending/enum/absent）
        status = "NOT_APPLICABLE"

    return {
        "rule_id": "non_enum_scalar_uniqueness.v2",
        "status": status,
        "description": "非枚举标量参数：唯一率 ≥ 0.80；有限小域改逐值均分（§1.1）",
        "details": {"per_param": per_param, "judged_params": len(judged)},
        "gap_detail": gap_detail,
    }


RULES = [
    evaluate_rule2,
    evaluate_rule3,
    evaluate_rule9,
    evaluate_rule10,
    evaluate_rule15,
    evaluate_rule17,
    evaluate_rule19,
    evaluate_rule21,
]


def main():
    parser = argparse.ArgumentParser(
        description="ATK 用例覆盖规则 Validator（B 组：读 cases.json 评 GAP）")
    parser.add_argument("--cases", required=True, help="cases.json 路径")
    parser.add_argument("--constraints", default=None,
                        help="constraints.json 路径（推支持档用；缺省按全 8 档兜底）")
    parser.add_argument("--output", default=None,
                        help="报告输出路径；缺省写到 cases.json 同目录 atk_coverage_report.json")
    parser.add_argument("--strict", action="store_true",
                        help="有 GAP 时退出码 1（默认 advisory 退出码 0）")
    args = parser.parse_args()

    cases_path = Path(args.cases)
    cases = extract_cases(load_json(cases_path))
    constraints = load_json(args.constraints) if args.constraints else {}

    results = [rule(cases, constraints) for rule in RULES]
    summary = {
        "total_rules": len(results),
        "pass": sum(1 for r in results if r["status"] == "PASS"),
        "gap": sum(1 for r in results if r["status"] == "GAP"),
        "not_applicable": sum(1 for r in results if r["status"] == "NOT_APPLICABLE"),
    }
    report = {
        "cases_path": str(cases_path),
        "constraints_path": args.constraints or "(not provided)",
        "total_cases": len(cases),
        "rules": results,
        "summary": summary,
    }

    output_path = Path(args.output) if args.output else cases_path.parent / "atk_coverage_report.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 控制台摘要
    print(f"ATK coverage report -> {output_path}")
    for r in results:
        marker = {"PASS": "[PASS]", "GAP": "[GAP ]", "NOT_APPLICABLE": "[N/A  ]"}[r["status"]]
        print(f"  {marker} {r['rule_id']}")
        for line in r["gap_detail"]:
            print(f"         {line}")
    print(f"summary: {summary['pass']} PASS / {summary['gap']} GAP / "
          f"{summary['not_applicable']} N/A (total {summary['total_rules']} rules, "
          f"{len(cases)} cases)")

    if args.strict and summary["gap"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())