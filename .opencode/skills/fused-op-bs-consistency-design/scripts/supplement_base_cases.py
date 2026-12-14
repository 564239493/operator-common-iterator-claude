#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
基础用例自动补充脚本

分析基础用例 CSV 的 level0 signature 分布，为孤立 signature（仅1条用例、无法配对）
自动生成配对变体：克隆原用例并调整 tensor[0] 的 batch 轴维度，使新用例与原用例
共享 signature，从而实现 level0 跨用例配对。

补充原则：
  - **不修改 range**：保持原始 range 不变，不做 range 泛化
  - **不修改 dtype**：每个 dtype 只覆盖原始用例的一种正常 range
  - **只调整维度**：仅改变 batch 轴维度大小，使 slice_shape 匹配实现配对
  - 可选更新 attributes 中的 cu_seqlens_values/seqused_values 以保持一致性

策略：
  1. 读取基础用例，按 level0 signature 分组（与 generate_level0_cases 相同逻辑）
  2. 对孤立 signature（组大小=1），克隆用例并调整 tensor[0] 的 batch 轴（axis 0）维度
     - 改变 axis 0 维度大小不影响 slice_shape（因为 slice_shape 将 axis 0 替换为 slice_length）
     - 因此新用例与原用例 signature 相同，可共享 seed 实现配对
  3. 可选 --update-attrs：自动更新 attributes 中的 cu_seqlens_values/seqused_values
  4. 输出补充后的基础用例 CSV（原用例 + 补充用例）

用法：
  python supplement_base_cases.py --input-csv base.csv --output-csv supplemented.csv
  python supplement_base_cases.py --input-csv base.csv --output-csv supplemented.csv \\
      --op-type elementwise --standard-slice 0,3,1
  python supplement_base_cases.py --input-csv base.csv --output-csv supplemented.csv \\
      --update-attrs --max-supplements 200
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 复用 generate 脚本中的工具函数
sys.path.insert(0, str(Path(__file__).parent))
from generate_batch_consistency_cases import (
    parse_tuple_string,
    format_tuple_value,
    get_num_tensors,
    get_tensor_shape,
    get_tensor_dtype,
    get_tensor_range,
    infer_batch_axes,
    compute_slice_shape,
    make_signature,
    slice_length,
    is_valid_range,
    generate_standard_slice,
    DEFAULT_STANDARD_SLICE,
)

# ============================================================================
# 常量
# ============================================================================

BASE_CSV_HEADERS = [
    "testcase_name", "api_name", "tensor_view_shapes", "tensor_dtypes",
    "attributes", "input_data_ranges", "precision_tolerances",
    "absolute_precision", "inplace_input_indexes",
]

# 补充用例的维度调整候选倍率
SCALE_CANDIDATES = [2, 3, 0.5]


# ============================================================================
# CSV 读写
# ============================================================================

def read_base_csv(csv_path: str) -> List[Dict[str, Any]]:
    """读取基础用例 CSV，返回用例字典列表。"""
    cases = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case = {
                "testcase_name": row.get("testcase_name", ""),
                "api_name": row.get("api_name", ""),
                "tensor_view_shapes": parse_tuple_string(row.get("tensor_view_shapes", "")),
                "tensor_dtypes": parse_tuple_string(row.get("tensor_dtypes", "")),
                "attributes": row.get("attributes", "{}"),
                "input_data_ranges": parse_tuple_string(row.get("input_data_ranges", "")),
                "precision_tolerances": parse_tuple_string(row.get("precision_tolerances", "")),
                "absolute_precision": row.get("absolute_precision", ""),
                "inplace_input_indexes": parse_tuple_string(row.get("inplace_input_indexes", "")),
            }
            cases.append(case)
    return cases


def save_base_csv(cases: List[Dict[str, Any]], output_path: str):
    """保存用例列表为基础 CSV 格式（不含 batch 列）。"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BASE_CSV_HEADERS)
        writer.writeheader()
        for case in cases:
            row = {}
            for h in BASE_CSV_HEADERS:
                val = case.get(h)
                if val is None:
                    row[h] = "None"
                elif isinstance(val, str):
                    row[h] = val
                else:
                    row[h] = format_tuple_value(val)
            writer.writerow(row)


# ============================================================================
# Signature 分析
# ============================================================================

def compute_case_signature(
    case: Dict[str, Any],
    op_type: str,
    standard_slice: Tuple[int, int, int],
    reduce_axes: Optional[List[int]] = None,
    manual_axes: Optional[List[int]] = None,
) -> Optional[str]:
    """
    计算用例的 level0 signature（基于第一个 tensor）。
    与 generate_level0_cases 中的分组逻辑完全一致。
    """
    shapes = case["tensor_view_shapes"]
    dtypes = case["tensor_dtypes"]
    ranges = case["input_data_ranges"]

    if shapes is None or dtypes is None or ranges is None:
        return None

    num_tensors = get_num_tensors(shapes)
    if num_tensors == 0:
        return None

    batch_axes = infer_batch_axes(shapes, op_type, reduce_axes, manual_axes)

    shape = get_tensor_shape(shapes, 0)
    dtype = get_tensor_dtype(dtypes, 0)
    range_val = get_tensor_range(ranges, 0)

    if shape is None or dtype is None or not is_valid_range(range_val):
        return None

    available_axes = [a for a in batch_axes if a < len(shape) and shape[a] >= 2]
    if not available_axes:
        return None

    chosen_axis = available_axes[0]
    slc = generate_standard_slice(standard_slice)
    axis_size = shape[chosen_axis]
    if slice_length(slc) > axis_size:
        slc = (0, min(slc[1], axis_size), slc[2])

    if slice_length(slc) == 0:
        return None

    slice_shape = compute_slice_shape(shape, chosen_axis, slc)
    sig = make_signature(dtype, range_val, slice_shape)
    return sig


def analyze_signatures(
    base_cases: List[Dict[str, Any]],
    op_type: str,
    standard_slice: Tuple[int, int, int],
    reduce_axes: Optional[List[int]] = None,
    manual_axes: Optional[List[int]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    按 signature 分组基础用例，返回 {signature: [case, ...]}。
    """
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for case in base_cases:
        sig = compute_case_signature(
            case, op_type, standard_slice, reduce_axes, manual_axes
        )
        if sig is not None:
            groups[sig].append(case)

    return dict(groups)


# ============================================================================
# 维度调整策略
# ============================================================================

def choose_new_dim(old_dim: int, min_required: int = 2) -> Optional[Tuple[int, float]]:
    """
    为 batch 轴维度选择一个新的大小。

    返回 (new_dim, scale_factor) 或 None（无法调整）。
    策略：
      - 优先尝试 ÷2（减小维度，降低资源消耗）
      - 其次尝试 ×2（增大维度）
      - 确保新维度 ≥ min_required 且 ≠ 原维度
    """
    candidates = []

    # 尝试 ÷2
    if old_dim >= 4 and old_dim % 2 == 0:
        new_dim = old_dim // 2
        if new_dim >= min_required and new_dim != old_dim:
            candidates.append((new_dim, 0.5))

    # 尝试 ×2
    new_dim = old_dim * 2
    if new_dim >= min_required and new_dim != old_dim:
        candidates.append((new_dim, 2.0))

    # 尝试 ×3
    new_dim = old_dim * 3
    if new_dim >= min_required and new_dim != old_dim:
        candidates.append((new_dim, 3.0))

    if not candidates:
        return None

    # 优先选择 ÷2（减小），其次 ×2
    return candidates[0]


def adjust_tensor_shape(
    shape: Tuple[int, ...],
    axis: int,
    new_dim: int,
) -> Tuple[int, ...]:
    """调整 shape 中指定轴的维度大小。"""
    new_shape = list(shape)
    new_shape[axis] = new_dim
    return tuple(new_shape)


def format_attrs(attrs: dict) -> str:
    """
    将 Python dict 格式化为 CSV 中的 attributes 字符串。
    保持与原始 CSV 一致的 Python dict 格式（单引号）。
    """
    # 使用 repr 保持 Python dict 格式（单引号），与原始 CSV 一致
    return repr(attrs)


def update_attributes(
    attrs_str: str,
    old_dim0: int,
    new_dim0: int,
) -> str:
    """
    更新 attributes 中的 cu_seqlens_values / seqused_values 以匹配新的维度。

    策略：
      - 如果 cu_seqlens_values 的最后一个值 == old_dim0：说明 axis 0 是 total_tokens
        → 等比例缩放所有值，最后一值设为 new_dim0
      - 如果 cu_seqlens_values 长度-1 == old_dim0：说明 axis 0 是 batch_size
        → 调整条目数量（截断或补充）
      - 同理处理 seqused_values
    """
    if not attrs_str or attrs_str == "{}":
        return attrs_str

    # CSV 中 attributes 使用 Python dict 格式（单引号），需用 ast.literal_eval 解析
    try:
        import ast
        attrs = ast.literal_eval(attrs_str)
    except (ValueError, SyntaxError, TypeError):
        return attrs_str

    if not isinstance(attrs, dict):
        return attrs_str

    scale = new_dim0 / old_dim0 if old_dim0 > 0 else 1.0

    # 处理 cu_seqlens_values
    if "cu_seqlens_values" in attrs:
        cu_seqlens = attrs["cu_seqlens_values"]
        if isinstance(cu_seqlens, list) and len(cu_seqlens) > 1:
            if cu_seqlens[-1] == old_dim0:
                # axis 0 = total_tokens → 等比例缩放
                new_cu = [int(v * scale) for v in cu_seqlens[:-1]] + [new_dim0]
                attrs["cu_seqlens_values"] = new_cu
            elif len(cu_seqlens) - 1 == old_dim0:
                # axis 0 = batch_size → 调整条目数量
                new_batch = new_dim0
                if new_batch < len(cu_seqlens) - 1:
                    # 截断：取前 new_batch 个 + 最后一个值
                    new_cu = cu_seqlens[:new_batch] + [cu_seqlens[-1]]
                    attrs["cu_seqlens_values"] = new_cu
                elif new_batch > len(cu_seqlens) - 1:
                    # 扩展：重复最后一个区间
                    last_diff = cu_seqlens[-1] - cu_seqlens[-2] if len(cu_seqlens) >= 2 else 1
                    new_cu = list(cu_seqlens[:-1])
                    current = cu_seqlens[-2] if len(cu_seqlens) >= 2 else 0
                    for _ in range(new_batch - len(cu_seqlens) + 1):
                        current += last_diff
                        new_cu.append(current)
                    attrs["cu_seqlens_values"] = new_cu

    # 处理 seqused_values
    if "seqused_values" in attrs:
        seqused = attrs["seqused_values"]
        if isinstance(seqused, list) and len(seqused) > 0:
            if sum(seqused) == old_dim0:
                # axis 0 = total_tokens → 等比例缩放
                new_seq = [max(1, int(v * scale)) for v in seqused]
                attrs["seqused_values"] = new_seq
            elif len(seqused) == old_dim0:
                # axis 0 = batch_size → 调整条目数量
                new_batch = new_dim0
                if new_batch < len(seqused):
                    attrs["seqused_values"] = seqused[:new_batch]
                elif new_batch > len(seqused):
                    # 扩展：用平均值填充
                    avg_val = max(1, sum(seqused) // len(seqused)) if seqused else 1
                    new_seq = list(seqused) + [avg_val] * (new_batch - len(seqused))
                    attrs["seqused_values"] = new_seq

    return format_attrs(attrs)


def update_other_tensors(
    shapes: Tuple,
    old_dim0: int,
    new_dim0: int,
) -> Tuple:
    """
    更新其他 tensor 的 axis 0 维度（如果与 old_dim0 相同）。
    这样可以保持 shape 间的一致性。
    """
    if shapes is None:
        return shapes

    new_shapes = list(shapes)
    scale = new_dim0 / old_dim0 if old_dim0 > 0 else 1.0

    for i in range(1, len(new_shapes)):
        shape = new_shapes[i]
        if shape is None:
            continue
        if not isinstance(shape, (tuple, list)):
            continue
        if len(shape) == 0:
            continue

        # 如果该 tensor 的 axis 0 == old_dim0，按相同比例缩放
        if shape[0] == old_dim0:
            new_s = list(shape)
            new_s[0] = new_dim0
            new_shapes[i] = tuple(new_s)
        # 如果 axis 0 是 old_dim0 的函数（如 old_dim0 + 1）
        elif shape[0] == old_dim0 + 1:
            new_s = list(shape)
            new_s[0] = new_dim0 + 1
            new_shapes[i] = tuple(new_s)

    return tuple(new_shapes)


# ============================================================================
# 补充用例生成
# ============================================================================

def supplement_case(
    case: Dict[str, Any],
    scale_factor: float,
    new_dim: int,
    update_attrs: bool,
) -> Optional[Dict[str, Any]]:
    """
    克隆用例并调整 tensor[0] 的 batch 轴维度，生成配对变体。

    补充原则：
      - **不修改 range**：保持原始 range 不变，不做 range 泛化
      - **不修改 dtype**：每个 dtype 只覆盖原始用例的一种正常 range
      - **只调整维度**：仅改变 batch 轴维度大小，使 slice_shape 匹配实现配对
      - 可选更新 attributes 以保持 shape 间一致性

    Args:
        case: 原始用例
        scale_factor: 缩放倍率
        new_dim: tensor[0] axis 0 的新维度
        update_attrs: 是否更新 attributes

    Returns:
        补充的新用例，或 None（无法补充）
    """
    new_case = dict(case)

    shapes = case["tensor_view_shapes"]
    if shapes is None or len(shapes) == 0:
        return None

    shape0 = get_tensor_shape(shapes, 0)
    if shape0 is None or len(shape0) == 0:
        return None

    old_dim0 = shape0[0]

    # 调整 tensor[0] 的 axis 0
    new_shape0 = adjust_tensor_shape(shape0, 0, new_dim)

    # 构建新 shapes
    new_shapes = list(shapes)
    new_shapes[0] = new_shape0

    # 更新其他 tensor（如果 axis 0 与 old_dim0 相关）
    if update_attrs:
        new_shapes_list = update_other_tensors(tuple(new_shapes), old_dim0, new_dim)
        new_shapes = list(new_shapes_list)

    new_case["tensor_view_shapes"] = tuple(new_shapes)

    # 更新 attributes
    if update_attrs:
        attrs_str = case.get("attributes", "{}")
        new_attrs = update_attributes(attrs_str, old_dim0, new_dim)
        new_case["attributes"] = new_attrs

    # 生成新用例名
    base_name = case["testcase_name"]
    if scale_factor == 0.5:
        tag = "h"  # half
    elif scale_factor == 2.0:
        tag = "d"  # double
    elif scale_factor == 3.0:
        tag = "t"  # triple
    else:
        tag = f"s{scale_factor}"
    new_case["testcase_name"] = f"{base_name}_supp_{tag}"

    return new_case


def supplement_base_cases(
    base_cases: List[Dict[str, Any]],
    op_type: str,
    standard_slice: Tuple[int, int, int],
    reduce_axes: Optional[List[int]] = None,
    manual_axes: Optional[List[int]] = None,
    update_attrs: bool = False,
    max_supplements: int = 500,
    target_group_size: int = 2,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    分析基础用例 signature 分布，为孤立 signature 自动生成配对变体。

    Args:
        base_cases: 原始基础用例列表
        op_type: 算子类型
        standard_slice: level0 标准化 slice
        update_attrs: 是否更新 attributes
        max_supplements: 最多补充的用例数量
        target_group_size: 目标组大小（补充后每组至少这么多用例）

    Returns:
        (supplemented_cases, report)
        - supplemented_cases: 原始用例 + 补充用例
        - report: 补充报告统计
    """
    # 1. 按 signature 分组
    sig_groups = analyze_signatures(
        base_cases, op_type, standard_slice, reduce_axes, manual_axes
    )

    # 2. 统计
    total_sigs = len(sig_groups)
    isolated_sigs = [s for s, g in sig_groups.items() if len(g) == 1]
    pairable_sigs = [s for s, g in sig_groups.items() if len(g) >= 2]

    report = {
        "total_signatures": total_sigs,
        "isolated_signatures": len(isolated_sigs),
        "pairable_signatures": len(pairable_sigs),
        "supplemented_count": 0,
        "supplemented_details": [],
        "skipped_count": 0,
        "skipped_reasons": Counter(),
    }

    # 3. 为孤立 signature 生成补充用例
    supplements = []
    supplement_count = 0

    for sig in isolated_sigs:
        if supplement_count >= max_supplements:
            break

        case = sig_groups[sig][0]

        # 获取 tensor[0] 的 shape 和 batch axis
        shapes = case["tensor_view_shapes"]
        shape0 = get_tensor_shape(shapes, 0)

        if shape0 is None or len(shape0) == 0:
            report["skipped_count"] += 1
            report["skipped_reasons"]["no_shape"] += 1
            continue

        old_dim0 = shape0[0]

        # 确保最小维度要求（≥ slice_length）
        slc = generate_standard_slice(standard_slice)
        min_required = max(2, slice_length(slc))

        # 选择新维度
        result = choose_new_dim(old_dim0, min_required)
        if result is None:
            report["skipped_count"] += 1
            report["skipped_reasons"]["cannot_adjust"] += 1
            continue

        new_dim, scale_factor = result

        # 生成补充用例
        new_case = supplement_case(case, scale_factor, new_dim, update_attrs)
        if new_case is None:
            report["skipped_count"] += 1
            report["skipped_reasons"]["supplement_failed"] += 1
            continue

        supplements.append(new_case)
        supplement_count += 1

        report["supplemented_details"].append({
            "original_name": case["testcase_name"],
            "supplement_name": new_case["testcase_name"],
            "signature": sig,
            "old_dim": old_dim0,
            "new_dim": new_dim,
            "scale_factor": scale_factor,
        })

    # 4. 也为小规模组（组大小 < target_group_size）补充
    small_sigs = [
        (s, g) for s, g in sig_groups.items()
        if 2 <= len(g) < target_group_size
    ]
    for sig, group in small_sigs:
        if supplement_count >= max_supplements:
            break

        # 取组中第一个用例作为模板
        case = group[0]
        shapes = case["tensor_view_shapes"]
        shape0 = get_tensor_shape(shapes, 0)

        if shape0 is None or len(shape0) == 0:
            continue

        old_dim0 = shape0[0]
        slc = generate_standard_slice(standard_slice)
        min_required = max(2, slice_length(slc))

        result = choose_new_dim(old_dim0, min_required)
        if result is None:
            continue

        new_dim, scale_factor = result
        new_case = supplement_case(case, scale_factor, new_dim, update_attrs)
        if new_case is None:
            continue

        supplements.append(new_case)
        supplement_count += 1

        report["supplemented_details"].append({
            "original_name": case["testcase_name"],
            "supplement_name": new_case["testcase_name"],
            "signature": sig,
            "old_dim": old_dim0,
            "new_dim": new_dim,
            "scale_factor": scale_factor,
            "note": "small_group_boost",
        })

    report["supplemented_count"] = supplement_count

    # 5. 合并原始用例和补充用例
    all_cases = list(base_cases) + supplements

    return all_cases, report


# ============================================================================
# 报告输出
# ============================================================================

def print_report(report: Dict, input_path: str, output_path: str):
    """打印补充报告。"""
    print("=" * 70)
    print("基础用例自动补充报告")
    print("=" * 70)
    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print()

    print(f"Signature 总数:      {report['total_signatures']}")
    print(f"可配对 signature:    {report['pairable_signatures']} (≥2条用例)")
    print(f"孤立 signature:      {report['isolated_signatures']} (仅1条用例)")
    print()

    print(f"补充用例数:          {report['supplemented_count']}")
    print(f"跳过用例数:          {report['skipped_count']}")
    if report["skipped_reasons"]:
        print("  跳过原因:")
        for reason, count in report["skipped_reasons"].most_common():
            print(f"    {reason}: {count}")
    print()

    # 补充后预估
    new_pairable = report["pairable_signatures"] + report["supplemented_count"]
    new_total_sigs = report["total_signatures"]  # 不变，因为补充用例共享已有 signature
    new_isolated = report["isolated_signatures"] - report["supplemented_count"]
    print(f"补充后预估:")
    print(f"  可配对 signature:  {new_pairable} / {new_total_sigs} "
          f"({new_pairable / max(1, new_total_sigs) * 100:.1f}%)")
    print(f"  孤立 signature:    {max(0, new_isolated)}")
    print()

    # 详细列表（前20条）
    if report["supplemented_details"]:
        print("补充用例详情 (前20条):")
        print("-" * 70)
        print(f"{'原用例名':<55} {'旧维度':>8} {'新维度':>8} {'倍率':>6}")
        print("-" * 70)
        for d in report["supplemented_details"][:20]:
            name = d["original_name"]
            if len(name) > 53:
                name = name[:50] + "..."
            print(f"{name:<55} {d['old_dim']:>8} {d['new_dim']:>8} {d['scale_factor']:>6.1f}")
        if len(report["supplemented_details"]) > 20:
            print(f"  ... 共 {len(report['supplemented_details'])} 条")
        print()

    print("⚠ 注意事项:")
    print("  - 补充用例通过调整 tensor[0] 的 batch 轴维度来匹配 signature")
    print("  - 使用 --update-attrs 可自动更新 cu_seqlens_values/seqused_values")
    print("  - 补充用例标记为 *_supp_h / *_supp_d / *_supp_t (减半/翻倍/三倍)")
    print("  - 建议人工审核补充用例的 shape 和 attributes 是否合理")
    print("=" * 70)


# ============================================================================
# 主入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="基础用例自动补充：为孤立 signature 生成配对变体"
    )
    parser.add_argument("--input-csv", required=True, help="基础用例 CSV 文件路径")
    parser.add_argument("--output-csv", required=True, help="输出补充后 CSV 文件路径")
    parser.add_argument("--op-type", default="elementwise",
                        choices=["elementwise", "reduce", "matmul", "softmax", "multi_input"],
                        help="算子类型（影响 batch/seq 轴推断）")
    parser.add_argument("--standard-slice", default="0,3,1",
                        help="level0 标准化 slice，格式 start,stop,step")
    parser.add_argument("--batch-axes", default=None,
                        help="手动指定 batch/seq 轴列表（逗号分隔）")
    parser.add_argument("--reduce-axes", default=None,
                        help="reduce 算子的 reduce 轴列表（逗号分隔）")
    parser.add_argument("--update-attrs", action="store_true",
                        help="自动更新 attributes 中的 cu_seqlens/seqused 值")
    parser.add_argument("--max-supplements", type=int, default=500,
                        help="最多补充的用例数量（默认 500）")
    parser.add_argument("--target-group-size", type=int, default=2,
                        help="目标组大小，每组至少补充到这么多用例（默认 2）")

    args = parser.parse_args()

    # 解析参数
    standard_slice = tuple(int(x) for x in args.standard_slice.split(","))
    if len(standard_slice) != 3:
        print("[ERROR] --standard-slice 格式应为 start,stop,step")
        sys.exit(1)

    manual_axes = None
    if args.batch_axes:
        manual_axes = [int(x) for x in args.batch_axes.split(",")]

    reduce_axes = None
    if args.reduce_axes:
        reduce_axes = [int(x) for x in args.reduce_axes.split(",")]

    # 读取基础用例
    base_cases = read_base_csv(args.input_csv)
    print(f"[INFO] 读取基础用例 {len(base_cases)} 条")

    if not base_cases:
        print("[ERROR] 基础用例为空")
        sys.exit(1)

    # 执行补充
    all_cases, report = supplement_base_cases(
        base_cases,
        op_type=args.op_type,
        standard_slice=standard_slice,
        reduce_axes=reduce_axes,
        manual_axes=manual_axes,
        update_attrs=args.update_attrs,
        max_supplements=args.max_supplements,
        target_group_size=args.target_group_size,
    )

    # 保存
    save_base_csv(all_cases, args.output_csv)
    print(f"[INFO] 补充后总计 {len(all_cases)} 条用例（原始 {len(base_cases)} + 补充 {report['supplemented_count']}）")
    print(f"[INFO] 保存到 {args.output_csv}")
    print()

    # 打印报告
    print_report(report, args.input_csv, args.output_csv)


if __name__ == "__main__":
    main()
