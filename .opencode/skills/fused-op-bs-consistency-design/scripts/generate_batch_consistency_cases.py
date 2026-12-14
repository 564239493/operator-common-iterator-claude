#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Batch/Seq 一致性测试用例生成脚本

基于基础用例 CSV，自动为每个 tensor 计算 batch_axis、batch_slice_info、batch_seed 三列，
生成可直接被 TTK 框架以 --deterministic-level 3 执行的 CSV 用例。

设计参考: batch_consistency_design.md
输出格式: TTK 标准 CSV + batch_axis/batch_slice_info/batch_seed 三列
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

# ============================================================================
# 常量定义
# ============================================================================

CSV_HEADERS = [
    "testcase_name", "api_name", "tensor_view_shapes", "tensor_dtypes",
    "attributes", "input_data_ranges", "precision_tolerances",
    "absolute_precision", "inplace_input_indexes",
    "batch_axis", "batch_slice_info", "batch_seed",
]

# slice 长度选项
SLICE_LENGTHS = [1, 2, 4, 6]
# slice 步长选项
SLICE_STEPS = [1, 2, 3]
# 默认标准化 slice（level0 跨 case 配对）
DEFAULT_STANDARD_SLICE = (0, 3, 1)  # start, stop, step → 长度4
# seed 组间间隔
SEED_GAP = 10
# 默认 seed 起始值
DEFAULT_SEED_BASE = 1000

# 算子类型 → 可选 batch/seq 轴策略
OP_TYPE_STRATEGIES = {
    "elementwise": "所有轴都可作为 batch/seq 轴",
    "reduce": "非 reduce 轴可作为 batch/seq 轴",
    "matmul": "M 轴或 N 轴可作为 batch/seq 轴，K 轴不可",
    "softmax": "softmax 轴之前的轴可作为 batch/seq 轴",
    "multi_input": "各输入的对应轴可作为 batch/seq 轴",
}


# ============================================================================
# CSV 解析与格式化
# ============================================================================

def parse_tuple_string(s: str) -> Any:
    """安全解析 Python tuple/None 字符串为 Python 对象。"""
    if s is None or s == "" or s == "None":
        return None
    s = s.strip()
    try:
        return eval(s)
    except Exception:
        return s


def format_tuple_value(val: Any) -> str:
    """将 Python 对象格式化为 CSV 中的 tuple 字符串。
    
    保留字符串值的引号，确保 eval() 可重新解析。
    去除逗号后的空格以匹配参考 CSV 的紧凑格式。
    """
    if val is None:
        return "None"
    return repr(val).replace(", ", ",")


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


def save_csv(cases: List[Dict[str, Any]], output_path: str):
    """保存用例列表为 TTK 格式 CSV。"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writeheader()
        for case in cases:
            row = {}
            for h in CSV_HEADERS:
                val = case.get(h)
                if val is None:
                    row[h] = "None"
                elif isinstance(val, str):
                    row[h] = val
                else:
                    row[h] = format_tuple_value(val)
            writer.writerow(row)


# ============================================================================
# Shape 与轴分析
# ============================================================================

def get_num_tensors(shapes: Any) -> int:
    """获取 tensor 数量。"""
    if shapes is None:
        return 0
    if isinstance(shapes, (tuple, list)):
        return len(shapes)
    return 0


def get_tensor_shape(shapes: Any, idx: int) -> Optional[Tuple[int, ...]]:
    """获取第 idx 个 tensor 的 shape。"""
    if shapes is None or idx >= len(shapes):
        return None
    s = shapes[idx]
    if s is None:
        return None
    return tuple(s)


def get_tensor_dtype(dtypes: Any, idx: int) -> Optional[str]:
    """获取第 idx 个 tensor 的 dtype。"""
    if dtypes is None or idx >= len(dtypes):
        return None
    return dtypes[idx]


def get_tensor_range(ranges: Any, idx: int) -> Optional[Tuple]:
    """获取第 idx 个 tensor 的 data range。"""
    if ranges is None or idx >= len(ranges):
        return None
    return ranges[idx]


def get_tensor_ndim(shape: Optional[Tuple[int, ...]]) -> int:
    """获取 tensor 维度数。"""
    if shape is None:
        return 0
    return len(shape)


def is_valid_range(r: Optional[Tuple]) -> bool:
    """检查 range 是否有效（非 inf/nan，非单点）。"""
    if r is None:
        return False
    try:
        min_val, max_val = r[0], r[1]
        if min_val in ("inf", "-inf", "nan", None) or max_val in ("inf", "-inf", "nan", None):
            return False
        if isinstance(min_val, (int, float)) and isinstance(max_val, (int, float)):
            if min_val == max_val:
                return False
            if min_val > max_val:
                return False
            return True
        return False
    except (IndexError, TypeError):
        return False


def infer_batch_axes(
    shapes: Any,
    op_type: str = "elementwise",
    reduce_axes: Optional[List[int]] = None,
    manual_axes: Optional[List[int]] = None,
) -> List[int]:
    """
    根据算子类型推断可用的 batch/seq 轴。

    返回所有 tensor 可共用的 batch/seq 轴列表。
    """
    if manual_axes is not None:
        return manual_axes

    if shapes is None or len(shapes) == 0:
        return [0]

    # 取第一个非 None tensor 的 shape 作为参考
    ref_shape = None
    for s in shapes:
        if s is not None:
            ref_shape = tuple(s)
            break

    if ref_shape is None:
        return [0]

    ndim = len(ref_shape)
    all_axes = list(range(ndim))

    if op_type == "elementwise":
        # 所有轴可用，默认取 0~min(ndim,8) 轴
        return all_axes[:min(ndim, 8)]

    elif op_type == "reduce":
        reduce_set = set(reduce_axes or [])
        # 排除 reduce 轴
        return [a for a in all_axes if a not in reduce_set]

    elif op_type == "matmul":
        # K 轴不能作为 batch/seq 轴
        # 2D: [M, K] x [K, N] → M=0, N=1 可用, K 不可
        # 3D+: batch 在轴 0，M 在轴 -2，N 在轴 -1，K 在轴 -2（对第一个输入）
        if ndim <= 1:
            return []
        if ndim == 2:
            return [0, 1]  # M 轴和 N 轴
        else:
            return [0] + list(range(1, ndim - 2)) + [ndim - 1]  # batch 轴 + M 轴(不含) + N 轴

    elif op_type == "softmax":
        # softmax 轴及之后的轴不可用
        # 默认 softmax 轴为最后一个轴
        softmax_axis = ndim - 1
        return [a for a in all_axes if a < softmax_axis]

    elif op_type == "multi_input":
        return all_axes[:min(ndim, 8)]

    return all_axes[:min(ndim, 8)]


# ============================================================================
# Slice 生成
# ============================================================================

def generate_standard_slice(standard_slice: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """返回标准化 slice（level0 跨 case 配对用）。"""
    return standard_slice


def generate_random_slice(
    axis_size: int,
    min_len: int = 1,
    max_len: int = 6,
) -> Tuple[int, int, int]:
    """
    根据轴大小生成随机 slice。
    返回 (start, stop, step)。
    """
    if axis_size <= 0:
        return (0, 0, 1)

    # 随机选择 slice 长度
    target_len = random.choice(SLICE_LENGTHS)
    target_len = min(target_len, axis_size)

    # 随机选择 step
    step = random.choice(SLICE_STEPS)

    # 计算实际需要的范围
    needed = (target_len - 1) * step + 1
    if needed > axis_size:
        needed = axis_size
        target_len = (needed - 1) // step + 1

    # 随机选择起始位置
    max_start = axis_size - needed
    start = random.randint(0, max(0, max_start))
    stop = start + needed

    return (start, stop, step)


def slice_length(slice_info: Tuple[int, int, int]) -> int:
    """计算 slice 选取的元素个数。"""
    start, stop, step = slice_info
    if step <= 0:
        return 0
    return max(0, (stop - start + step - 1) // step)


# ============================================================================
# Batch 一致性参数生成
# ============================================================================

class SeedAllocator:
    """全局 seed 分配器，确保组间不重叠。"""

    def __init__(self, base: int = DEFAULT_SEED_BASE, gap: int = SEED_GAP):
        self._counter = base
        self._gap = gap
        self._allocated: Dict[int, str] = {}  # seed → signature

    def allocate(self, signature: str) -> int:
        """为给定签名分配一个 seed。相同签名返回相同 seed。

        用于 level0 跨用例配对：相同签名（dtype+range+slice_shape）的用例共享 seed。
        """
        # 检查是否已有相同签名的 seed
        for seed, sig in self._allocated.items():
            if sig == signature:
                return seed
        # 分配新 seed
        seed = self._counter
        self._allocated[seed] = signature
        self._counter += self._gap
        return seed

    def allocate_unique(self, signature: str) -> int:
        """每次调用都分配一个全新的 seed，即使签名相同。

        用于 level1/level2：每个 slice 都应有唯一 seed，
        避免不同用例间意外共享 seed 导致验证脚本报错。
        """
        seed = self._counter
        self._allocated[seed] = signature
        self._counter += self._gap
        return seed

    def allocate_group(self, count: int, signature: str) -> List[int]:
        """为一组相同签名的 case 分配相同的 seed。"""
        seed = self.allocate(signature)
        return [seed] * count


def make_signature(
    dtype: str,
    range_val: Tuple,
    slice_shape: Tuple[int, ...],
) -> str:
    """生成配对签名。"""
    return f"{dtype}|{range_val}|{slice_shape}"


def compute_slice_shape(
    full_shape: Tuple[int, ...],
    batch_axis: int,
    slice_info: Tuple[int, int, int],
    pre_axis_slices: Optional[List[Tuple[int, int, int]]] = None,
) -> Tuple[int, ...]:
    """
    计算 slice 后的 shape。
    batch_axis 上的维度替换为 slice 长度，前轴按 pre_axis_slices 切片。
    """
    result = list(full_shape)
    # 前轴切片
    if pre_axis_slices:
        for i, slc in enumerate(pre_axis_slices):
            if i < batch_axis and slc is not None:
                result[i] = slice_length(slc)
    # batch 轴切片
    result[batch_axis] = slice_length(slice_info)
    return tuple(result)


def generate_batch_params_for_tensor(
    tensor_idx: int,
    shape: Optional[Tuple[int, ...]],
    dtype: Optional[str],
    range_val: Optional[Tuple],
    batch_axes: List[int],
    level: int,
    standard_slice: Tuple[int, int, int],
    seed_allocator: SeedAllocator,
    reduce_axes: Optional[List[int]] = None,
    op_type: str = "elementwise",
) -> Tuple[Any, Any, Any]:
    """
    为单个 tensor 生成 batch_axis、batch_slice_info、batch_seed。

    返回 (batch_axis_entry, batch_slice_info_entry, batch_seed_entry)。
    如果 tensor 不参与，返回 (None, None, None)。
    """
    if shape is None or dtype is None or range_val is None:
        return (None, None, None)

    if not is_valid_range(range_val):
        return (None, None, None)

    ndim = len(shape)
    if ndim == 0:
        return (None, None, None)

    # 确定该 tensor 的 batch/seq 轴
    # batch 轴至少要有2个元素，否则无法比较"不同位置"的一致性
    available_axes = [a for a in batch_axes if a < ndim and shape[a] >= 2]

    # reduce 算子：排除 reduce 轴
    if op_type == "reduce" and reduce_axes:
        available_axes = [a for a in available_axes if a not in reduce_axes]

    if not available_axes:
        return (None, None, None)

    if level == 0:
        # level0: 跨用例比较，使用标准化 slice
        chosen_axis = available_axes[0]  # 贪心选第一个可用轴
        slc = generate_standard_slice(standard_slice)

        # 如果轴太小，调整 slice
        axis_size = shape[chosen_axis]
        if slice_length(slc) > axis_size:
            slc = (0, min(slc[1], axis_size), slc[2])

        slc_len = slice_length(slc)
        if slc_len == 0:
            return (None, None, None)

        # 生成签名
        slice_shape = compute_slice_shape(shape, chosen_axis, slc)
        sig = make_signature(dtype, range_val, slice_shape)
        seed = seed_allocator.allocate(sig)

        batch_axis_entry = (chosen_axis,)
        batch_slice_entry = ((slc,),)
        batch_seed_entry = ((seed,),)

    elif level == 1:
        # level1: 用例内比较，同一 tensor 多组不同位置不同 seed
        num_groups = min(len(available_axes), 3)  # 最多3组
        batch_axes_entry = []
        batch_slices_entry = []
        batch_seeds_entry = []

        for i in range(num_groups):
            chosen_axis = available_axes[i]
            axis_size = shape[chosen_axis]

            # 每组使用不同的随机 slice
            slc = generate_random_slice(axis_size)
            slc_len = slice_length(slc)
            if slc_len == 0:
                continue

            slice_shape = compute_slice_shape(shape, chosen_axis, slc)
            sig = make_signature(dtype, range_val, slice_shape)
            seed = seed_allocator.allocate_unique(sig)

            batch_axes_entry.append(chosen_axis)
            batch_slices_entry.append(slc)
            batch_seeds_entry.append(seed)

        if not batch_axes_entry:
            return (None, None, None)

        # 每组轴独立成一个条目，与 batch_axis 一一对应
        # TTK 用 zip(axis_pos, slices, seed) 遍历，三者长度必须一致
        batch_axis_entry = tuple(batch_axes_entry)
        batch_slice_entry = tuple((slc,) for slc in batch_slices_entry)
        batch_seed_entry = tuple((seed,) for seed in batch_seeds_entry)

    elif level == 2:
        # level2: 边界场景，高维度、非标准轴
        # 选择最后一个可用轴（通常是高维度轴）
        chosen_axis = available_axes[-1] if len(available_axes) > 2 else available_axes[0]
        axis_size = shape[chosen_axis]

        # 使用较大步长
        slc = generate_random_slice(axis_size, min_len=2, max_len=6)
        slc_len = slice_length(slc)
        if slc_len == 0:
            return (None, None, None)

        slice_shape = compute_slice_shape(shape, chosen_axis, slc)
        sig = make_signature(dtype, range_val, slice_shape)
        seed = seed_allocator.allocate_unique(sig)

        batch_axis_entry = (chosen_axis,)
        batch_slice_entry = ((slc,),)
        batch_seed_entry = ((seed,),)

    else:
        return (None, None, None)

    return (batch_axis_entry, batch_slice_entry, batch_seed_entry)


def generate_batch_consistency_case(
    base_case: Dict[str, Any],
    level: int,
    op_type: str,
    standard_slice: Tuple[int, int, int],
    seed_allocator: SeedAllocator,
    reduce_axes: Optional[List[int]] = None,
    manual_axes: Optional[List[int]] = None,
    case_seq: int = 0,
) -> Dict[str, Any]:
    """
    为一条基础用例生成 batch 一致性参数。

    返回包含全部 CSV 列的新用例字典。
    """
    shapes = base_case["tensor_view_shapes"]
    dtypes = base_case["tensor_dtypes"]
    ranges = base_case["input_data_ranges"]

    num_tensors = get_num_tensors(shapes)

    # 推断 batch/seq 轴
    batch_axes = infer_batch_axes(shapes, op_type, reduce_axes, manual_axes)

    # 为每个 tensor 生成 batch 参数
    batch_axis_list = []
    batch_slice_list = []
    batch_seed_list = []

    for idx in range(num_tensors):
        shape = get_tensor_shape(shapes, idx)
        dtype = get_tensor_dtype(dtypes, idx)
        range_val = get_tensor_range(ranges, idx)

        ba, bs, bseed = generate_batch_params_for_tensor(
            idx, shape, dtype, range_val,
            batch_axes, level, standard_slice,
            seed_allocator, reduce_axes, op_type,
        )
        batch_axis_list.append(ba)
        batch_slice_list.append(bs)
        batch_seed_list.append(bseed)

    # 组装为 tuple 格式
    batch_axis = tuple(batch_axis_list)
    batch_slice_info = tuple(batch_slice_list)
    batch_seed = tuple(batch_seed_list)

    # 生成用例名
    level_tag = f"L{level}"
    base_name = base_case["testcase_name"]
    new_name = f"{base_name}_batch{level_tag}_{case_seq:04d}"

    result = dict(base_case)
    result["testcase_name"] = new_name
    result["batch_axis"] = batch_axis
    result["batch_slice_info"] = batch_slice_info
    result["batch_seed"] = batch_seed

    return result


# ============================================================================
# 主生成逻辑
# ============================================================================

def generate_level0_cases(
    base_cases: List[Dict[str, Any]],
    num_cases: int,
    op_type: str,
    standard_slice: Tuple[int, int, int],
    seed_allocator: SeedAllocator,
    reduce_axes: Optional[List[int]] = None,
    manual_axes: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    生成 level0 跨用例一致性用例。

    策略：从基础用例中选择能配对的 case，使用标准化 slice，
    相同签名组共享 seed，验证跨 case 输出一致性。
    """
    results = []

    # 按签名分组基础用例
    signature_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for case in base_cases:
        shapes = case["tensor_view_shapes"]
        dtypes = case["tensor_dtypes"]
        ranges = case["input_data_ranges"]

        if shapes is None or dtypes is None or ranges is None:
            continue

        num_tensors = get_num_tensors(shapes)
        if num_tensors == 0:
            continue

        batch_axes = infer_batch_axes(shapes, op_type, reduce_axes, manual_axes)

        # 取第一个 tensor 的签名
        shape = get_tensor_shape(shapes, 0)
        dtype = get_tensor_dtype(dtypes, 0)
        range_val = get_tensor_range(ranges, 0)

        if shape is None or dtype is None or not is_valid_range(range_val):
            continue

        available_axes = [a for a in batch_axes if a < len(shape) and shape[a] >= 2]
        if not available_axes:
            continue

        chosen_axis = available_axes[0]
        slc = generate_standard_slice(standard_slice)
        axis_size = shape[chosen_axis]
        if slice_length(slc) > axis_size:
            slc = (0, min(slc[1], axis_size), slc[2])

        slice_shape = compute_slice_shape(shape, chosen_axis, slc)
        sig = make_signature(dtype, range_val, slice_shape)
        signature_groups[sig].append(case)

    # 按组大小降序排列
    sorted_groups = sorted(signature_groups.items(), key=lambda x: -len(x[1]))

    case_seq = 0
    for sig, group_cases in sorted_groups:
        if case_seq >= num_cases:
            break

        # 为该组分配 seed
        seed = seed_allocator.allocate(sig)

        for case in group_cases:
            if case_seq >= num_cases:
                break

            shapes = case["tensor_view_shapes"]
            dtypes = case["tensor_dtypes"]
            ranges = case["input_data_ranges"]
            num_tensors = get_num_tensors(shapes)
            batch_axes = infer_batch_axes(shapes, op_type, reduce_axes, manual_axes)

            batch_axis_list = []
            batch_slice_list = []
            batch_seed_list = []

            for idx in range(num_tensors):
                shape = get_tensor_shape(shapes, idx)
                dtype = get_tensor_dtype(dtypes, idx)
                range_val = get_tensor_range(ranges, idx)

                if shape is None or dtype is None or not is_valid_range(range_val):
                    batch_axis_list.append(None)
                    batch_slice_list.append(None)
                    batch_seed_list.append(None)
                    continue

                available_axes = [a for a in batch_axes if a < len(shape) and shape[a] >= 2]
                if not available_axes:
                    batch_axis_list.append(None)
                    batch_slice_list.append(None)
                    batch_seed_list.append(None)
                    continue

                chosen_axis = available_axes[0]
                slc = generate_standard_slice(standard_slice)
                axis_size = shape[chosen_axis]
                if slice_length(slc) > axis_size:
                    slc = (0, min(slc[1], axis_size), slc[2])

                if slice_length(slc) == 0:
                    batch_axis_list.append(None)
                    batch_slice_list.append(None)
                    batch_seed_list.append(None)
                    continue

                # 检查签名匹配
                slice_shape = compute_slice_shape(shape, chosen_axis, slc)
                tensor_sig = make_signature(dtype, range_val, slice_shape)

                if tensor_sig == sig:
                    # 使用组 seed
                    batch_axis_list.append((chosen_axis,))
                    batch_slice_list.append(((slc,),))
                    batch_seed_list.append(((seed,),))
                else:
                    # 签名不匹配，单独分配
                    tensor_seed = seed_allocator.allocate(tensor_sig)
                    batch_axis_list.append((chosen_axis,))
                    batch_slice_list.append(((slc,),))
                    batch_seed_list.append(((tensor_seed,),))

            level_tag = "L0"
            base_name = case["testcase_name"]
            new_name = f"{base_name}_batch{level_tag}_{case_seq:04d}"

            result = dict(case)
            result["testcase_name"] = new_name
            result["batch_axis"] = tuple(batch_axis_list)
            result["batch_slice_info"] = tuple(batch_slice_list)
            result["batch_seed"] = tuple(batch_seed_list)
            results.append(result)
            case_seq += 1

    return results


def generate_level1_cases(
    base_cases: List[Dict[str, Any]],
    num_cases: int,
    op_type: str,
    seed_allocator: SeedAllocator,
    reduce_axes: Optional[List[int]] = None,
    manual_axes: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    生成 level1 用例内一致性用例。

    策略：同一 case 内设置多组不同位置的 batch/seq slice，每组不同 seed，
    验证同一 case 内不同 batch/seq 位置输出标识正确。
    """
    results = []
    case_seq = 0

    for case in base_cases:
        if case_seq >= num_cases:
            break

        result = generate_batch_consistency_case(
            case, 1, op_type, DEFAULT_STANDARD_SLICE,
            seed_allocator, reduce_axes, manual_axes, case_seq,
        )
        results.append(result)
        case_seq += 1

    return results


def generate_level2_cases(
    base_cases: List[Dict[str, Any]],
    num_cases: int,
    op_type: str,
    seed_allocator: SeedAllocator,
    reduce_axes: Optional[List[int]] = None,
    manual_axes: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    生成 level2 边界场景用例。

    策略：高维度 shape、非标准 batch/seq 轴（axis>2）、大步长 slice。
    """
    results = []
    case_seq = 0

    for case in base_cases:
        if case_seq >= num_cases:
            break

        result = generate_batch_consistency_case(
            case, 2, op_type, DEFAULT_STANDARD_SLICE,
            seed_allocator, reduce_axes, manual_axes, case_seq,
        )
        results.append(result)
        case_seq += 1

    return results


# ============================================================================
# 主入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="生成 TTK 框架 Batch/Seq 一致性测试用例"
    )
    parser.add_argument("--input-csv", required=True, help="基础用例 CSV 文件路径")
    parser.add_argument("--output-csv", required=True, help="输出 CSV 文件路径")
    parser.add_argument("--level", required=True, help="生成级别：0=跨用例, 1=用例内, 2=边界，可逗号组合")
    parser.add_argument("--num-cases", required=True, help="各级别用例数量，逗号分隔")
    parser.add_argument("--op-type", default="elementwise",
                        choices=["elementwise", "reduce", "matmul", "softmax", "multi_input"],
                        help="算子类型")
    parser.add_argument("--standard-slice", default="0,3,1",
                        help="level0 标准化 slice，格式 start,stop,step")
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE,
                        help="seed 起始值")
    parser.add_argument("--batch-axes", default=None,
                        help="手动指定 batch/seq 轴列表（逗号分隔）")
    parser.add_argument("--reduce-axes", default=None,
                        help="reduce 算子的 reduce 轴列表（逗号分隔）")

    args = parser.parse_args()

    # 解析参数
    levels = [int(x.strip()) for x in args.level.split(",")]
    num_cases_list = [int(x.strip()) for x in args.num_cases.split(",")]
    if len(levels) != len(num_cases_list):
        print("[ERROR] --level 和 --num-cases 数量不匹配")
        sys.exit(1)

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

    # 初始化 seed 分配器
    seed_allocator = SeedAllocator(base=args.seed_base)

    # 生成各级别用例
    all_results = []

    for level, num_cases in zip(levels, num_cases_list):
        print(f"[INFO] 生成 level{level} 用例，目标 {num_cases} 条...")

        if level == 0:
            results = generate_level0_cases(
                base_cases, num_cases, args.op_type,
                standard_slice, seed_allocator, reduce_axes, manual_axes,
            )
        elif level == 1:
            results = generate_level1_cases(
                base_cases, num_cases, args.op_type,
                seed_allocator, reduce_axes, manual_axes,
            )
        elif level == 2:
            results = generate_level2_cases(
                base_cases, num_cases, args.op_type,
                seed_allocator, reduce_axes, manual_axes,
            )
        else:
            print(f"[WARN] 未知 level: {level}，跳过")
            continue

        print(f"[INFO] level{level} 生成 {len(results)} 条")
        all_results.extend(results)

    # 保存
    save_csv(all_results, args.output_csv)
    print(f"[INFO] 总计生成 {len(all_results)} 条用例，保存到 {args.output_csv}")

    # 统计 seed 分配情况
    print(f"[INFO] Seed 分配统计: {len(seed_allocator._allocated)} 个唯一签名")


if __name__ == "__main__":
    main()
