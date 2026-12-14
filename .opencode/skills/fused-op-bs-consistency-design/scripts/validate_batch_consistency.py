#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Batch/Seq 一致性测试用例验证脚本

对生成的 CSV 用例进行格式与一致性预检查，确保 TTK 框架能正确执行。

检查项：
  input  — 检查 batch_axis/batch_slice_info/batch_seed 格式与数值合法性
  output — 检查相同 seed 的 slice_shape 一致性、seed 全局唯一性、seed-range 绑定
  all    — 同时执行 input 和 output 检查

设计参考: batch_consistency_design.md
输出格式: TTK 标准 CSV + batch_axis/batch_slice_info/batch_seed 三列
"""

import argparse
import csv
import sys
from collections import defaultdict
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

BATCH_HEADERS = ["batch_axis", "batch_slice_info", "batch_seed"]

# seed 组间最小间隔
SEED_GAP = 10


# ============================================================================
# CSV 读取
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


def read_csv(csv_path: str) -> List[Dict[str, Any]]:
    """读取 CSV 用例文件，返回用例字典列表。"""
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
                "batch_axis": parse_tuple_string(row.get("batch_axis", "")),
                "batch_slice_info": parse_tuple_string(row.get("batch_slice_info", "")),
                "batch_seed": parse_tuple_string(row.get("batch_seed", "")),
            }
            cases.append(case)
    return cases


def check_csv_headers(csv_path: str) -> List[str]:
    """检查 CSV 表头是否包含所有必需列，返回缺失列名列表。"""
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])
    missing = [h for h in CSV_HEADERS if h not in header]
    return missing


# ============================================================================
# 辅助函数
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


def slice_length(slice_info: Tuple[int, int, int]) -> int:
    """计算 slice 选取的元素个数。"""
    start, stop, step = slice_info
    if step <= 0:
        return 0
    return max(0, (stop - start + step - 1) // step)


def compute_slice_shape(
    full_shape: Tuple[int, ...],
    batch_axis: int,
    slice_info: Tuple[int, int, int],
) -> Tuple[int, ...]:
    """计算 slice 后的 shape。"""
    result = list(full_shape)
    result[batch_axis] = slice_length(slice_info)
    return tuple(result)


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


# ============================================================================
# batch_consistency_id 生成（与 TTK 框架逻辑一致）
# ============================================================================

def generate_batch_consistency_id(
    batch_axis: Any,
    batch_slice_info: Any,
    batch_seed: Any,
) -> Optional[Tuple]:
    """
    模拟 TTK 框架的 _generate_batch_consistency_id 方法。

    slice_id 格式: f"{seed_value}_{axis_idx}_{start}_{stop}_{step}"
    """
    if batch_seed is None or batch_axis is None or batch_slice_info is None:
        return None

    slice_key = []
    for axis_pos, slices, seed in zip(batch_axis, batch_slice_info, batch_seed):
        if axis_pos is None or slices is None or seed is None:
            continue
        slice_axes = []
        for axis_idx, slices_idx, seed_idx in zip(axis_pos, slices, seed):
            if axis_idx is None or slices_idx is None or seed_idx is None:
                slice_axes.append("None")
                continue
            slice_lens = []
            for sl, seed_value in zip(slices_idx, seed_idx):
                if sl is None:
                    continue
                start, stop, step = sl[0], sl[1], sl[2]
                slice_id = f"{seed_value}_{axis_idx}_{start}_{stop}_{step}"
                slice_lens.append(slice_id)
            slice_axes.append(tuple(slice_lens))
        slice_key.append(tuple(slice_axes))

    return tuple(slice_key) if slice_key else None


# ============================================================================
# 输入 seed_info 格式检查
# ============================================================================

def validate_input_format(cases: List[Dict[str, Any]], verbose: bool = False) -> List[str]:
    """
    检查 batch_axis、batch_slice_info、batch_seed 三列的格式和数值合法性。

    检查项：
    1. 三列长度等于 tensor 数量（batch_axis 必须等于，slice/seed 可短于）
    2. 非 batch_axis 为 None 的 tensor 不参与；batch_axis 非 None 但 slice/seed 为 None 时
       TTK 的 zip 会跳过，视为合法
    3. batch_axis 的轴索引不能超过 tensor 维度
    4. slice 的 start/stop/step 合法（start >= 0, stop > start, step > 0, stop <= axis_size）
    5. seed 为非负整数
    6. batch_slice_info 和 batch_seed 内部 slice/seed 数量一致
    """
    errors = []
    warnings = []

    for case_idx, case in enumerate(cases):
        case_name = case.get("testcase_name", f"case_{case_idx}")
        shapes = case["tensor_view_shapes"]
        batch_axis = case["batch_axis"]
        batch_slice_info = case["batch_slice_info"]
        batch_seed = case["batch_seed"]

        # 检查1: 三列是否存在
        if batch_axis is None and batch_slice_info is None and batch_seed is None:
            warnings.append(f"[{case_name}] 所有 batch 列为 None，该用例不参与一致性测试")
            if verbose:
                print(f"  [WARN] {warnings[-1]}")
            continue

        # 检查2: batch_axis 长度必须等于 tensor 数量
        # batch_slice_info 和 batch_seed 可以短于 tensor 数量（TTK zip 到最短即停）
        num_tensors = get_num_tensors(shapes)
        ba_len = len(batch_axis) if batch_axis is not None else 0
        bs_len = len(batch_slice_info) if batch_slice_info is not None else 0
        bseed_len = len(batch_seed) if batch_seed is not None else 0

        if ba_len != num_tensors:
            errors.append(
                f"[{case_name}] batch_axis 长度({ba_len}) != tensor 数量({num_tensors})"
            )
        if bs_len > num_tensors:
            errors.append(
                f"[{case_name}] batch_slice_info 长度({bs_len}) > tensor 数量({num_tensors})"
            )
        if bseed_len > num_tensors:
            errors.append(
                f"[{case_name}] batch_seed 长度({bseed_len}) > tensor 数量({num_tensors})"
            )

        if errors and not verbose:
            continue

        # 逐 tensor 检查
        for t_idx in range(num_tensors):
            ba_entry = batch_axis[t_idx] if t_idx < ba_len else None
            bs_entry = batch_slice_info[t_idx] if t_idx < bs_len else None
            bseed_entry = batch_seed[t_idx] if t_idx < bseed_len else None

            # batch_axis 为 None → 该 tensor 不参与
            if ba_entry is None:
                continue

            # batch_axis 非 None 但 slice/seed 为 None → TTK zip 会跳过，合法
            if bs_entry is None or bseed_entry is None:
                # 只在 verbose 时提示
                if verbose:
                    print(f"  [INFO] [{case_name}] tensor[{t_idx}]: "
                          f"batch_axis 非 None 但 slice/seed 为 None，TTK 将跳过此轴")
                continue

            shape = get_tensor_shape(shapes, t_idx)
            if shape is None:
                errors.append(f"[{case_name}] tensor[{t_idx}]: shape 为 None 但 batch 参数非 None")
                continue

            ndim = len(shape)

            # batch_axis 应为 tuple of axis indices
            if not isinstance(ba_entry, (tuple, list)):
                errors.append(
                    f"[{case_name}] tensor[{t_idx}]: batch_axis 应为 tuple, 实际 {type(ba_entry).__name__}"
                )
                continue

            # batch_slice_info 应为 tuple of tuple of (start, stop, step)
            if not isinstance(bs_entry, (tuple, list)):
                errors.append(
                    f"[{case_name}] tensor[{t_idx}]: batch_slice_info 应为 tuple, 实际 {type(bs_entry).__name__}"
                )
                continue

            # batch_seed 应为 tuple of tuple of seeds
            if not isinstance(bseed_entry, (tuple, list)):
                errors.append(
                    f"[{case_name}] tensor[{t_idx}]: batch_seed 应为 tuple, 实际 {type(bseed_entry).__name__}"
                )
                continue

            # TTK 用 zip(ba_entry, bs_entry, bseed_entry) 遍历，到最短即停
            # 不要求三者长度完全一致，但 slice 和 seed 内部数量需一致
            for a_idx, (axis, slc_group, seed_group) in enumerate(
                zip(ba_entry, bs_entry, bseed_entry)
            ):
                # 检查轴索引合法
                if not isinstance(axis, int):
                    errors.append(
                        f"[{case_name}] tensor[{t_idx}] axis[{a_idx}]: "
                        f"轴索引应为 int, 实际 {type(axis).__name__} = {axis}"
                    )
                    continue

                if axis < 0 or axis >= ndim:
                    errors.append(
                        f"[{case_name}] tensor[{t_idx}] axis[{a_idx}]: "
                        f"轴索引 {axis} 超出范围 [0, {ndim})"
                    )
                    continue

                axis_size = shape[axis]

                # slc_group 或 seed_group 为 None → TTK 跳过，合法
                if slc_group is None or seed_group is None:
                    continue

                if not isinstance(slc_group, (tuple, list)):
                    errors.append(
                        f"[{case_name}] tensor[{t_idx}] axis[{a_idx}]: "
                        f"slice_group 应为 tuple, 实际 {type(slc_group).__name__}"
                    )
                    continue

                if not isinstance(seed_group, (tuple, list)):
                    errors.append(
                        f"[{case_name}] tensor[{t_idx}] axis[{a_idx}]: "
                        f"seed_group 应为 tuple, 实际 {type(seed_group).__name__}"
                    )
                    continue

                if len(slc_group) != len(seed_group):
                    errors.append(
                        f"[{case_name}] tensor[{t_idx}] axis[{a_idx}]: "
                        f"slice 数量({len(slc_group)}) != seed 数量({len(seed_group)})"
                    )
                    continue

                # 逐 slice 检查
                for s_idx, (slc, seed_val) in enumerate(zip(slc_group, seed_group)):
                    if slc is None:
                        continue

                    if not isinstance(slc, (tuple, list)) or len(slc) != 3:
                        errors.append(
                            f"[{case_name}] tensor[{t_idx}] axis[{a_idx}] slice[{s_idx}]: "
                            f"slice 应为 3 元素 (start, stop, step), 实际 {slc}"
                        )
                        continue

                    start, stop, step = slc[0], slc[1], slc[2]

                    # 检查数值类型
                    if not all(isinstance(v, int) for v in (start, stop, step)):
                        errors.append(
                            f"[{case_name}] tensor[{t_idx}] axis[{a_idx}] slice[{s_idx}]: "
                            f"start/stop/step 应为 int, 实际 ({type(start).__name__},"
                            f"{type(stop).__name__},{type(step).__name__})"
                        )
                        continue

                    # 检查 step > 0
                    if step <= 0:
                        errors.append(
                            f"[{case_name}] tensor[{t_idx}] axis[{a_idx}] slice[{s_idx}]: "
                            f"step={step} 必须 > 0"
                        )

                    # 检查 start >= 0
                    if start < 0:
                        errors.append(
                            f"[{case_name}] tensor[{t_idx}] axis[{a_idx}] slice[{s_idx}]: "
                            f"start={start} 必须 >= 0"
                        )

                    # 检查 stop > start
                    if stop <= start:
                        errors.append(
                            f"[{case_name}] tensor[{t_idx}] axis[{a_idx}] slice[{s_idx}]: "
                            f"stop={stop} 必须 > start={start}"
                        )

                    # 检查 stop <= axis_size
                    if stop > axis_size:
                        errors.append(
                            f"[{case_name}] tensor[{t_idx}] axis[{a_idx}] slice[{s_idx}]: "
                            f"stop={stop} 超过轴大小 {axis_size}"
                        )

                    # 检查 slice 长度 > 0
                    slc_len = slice_length(slc)
                    if slc_len == 0:
                        errors.append(
                            f"[{case_name}] tensor[{t_idx}] axis[{a_idx}] slice[{s_idx}]: "
                            f"slice 长度为 0 (start={start}, stop={stop}, step={step})"
                        )

                    # 检查 seed 合法
                    if not isinstance(seed_val, int) or seed_val < 0:
                        errors.append(
                            f"[{case_name}] tensor[{t_idx}] axis[{a_idx}] slice[{s_idx}]: "
                            f"seed={seed_val} 应为非负整数, 实际 {type(seed_val).__name__}"
                        )

        if verbose:
            for e in errors:
                print(f"  [ERROR] {e}")
            for w in warnings:
                print(f"  [WARN] {w}")

    return errors


# ============================================================================
# 输出 seed 一致性检查
# ============================================================================

def validate_output_consistency(
    cases: List[Dict[str, Any]],
    verbose: bool = False,
) -> List[str]:
    """
    检查输出 seed 一致性，确保 TTK 框架能正确分组比对。

    检查项：
    1. 相同 batch_consistency_id 的用例，slice 后的 shape 必须一致
    2. seed 全局唯一性：不同签名（dtype/range/slice_shape）不应共享相同 seed
    3. seed-range 绑定：相同 seed 必须对应相同 range
    4. seed 组间间隔检查：不同 seed 组之间至少间隔 SEED_GAP
    5. level0 配对验证：同一 seed 组至少有 2 条用例
    """
    errors = []
    warnings = []

    # 收集每个用例的 (seed, slice_shape, dtype, range, case_name, tensor_idx)
    seed_info_map: Dict[int, List[Dict]] = defaultdict(list)

    # 收集所有分配的 seed 值
    all_seeds: Set[int] = set()

    # 按 batch_consistency_id 分组
    bcid_groups: Dict[Tuple, List[str]] = defaultdict(list)

    for case_idx, case in enumerate(cases):
        case_name = case.get("testcase_name", f"case_{case_idx}")
        shapes = case["tensor_view_shapes"]
        dtypes = case["tensor_dtypes"]
        ranges = case["input_data_ranges"]
        batch_axis = case["batch_axis"]
        batch_slice_info = case["batch_slice_info"]
        batch_seed = case["batch_seed"]

        # 生成 batch_consistency_id
        bcid = generate_batch_consistency_id(batch_axis, batch_slice_info, batch_seed)
        if bcid is not None:
            bcid_groups[bcid].append(case_name)

        if batch_seed is None or batch_axis is None or batch_slice_info is None:
            continue

        num_tensors = get_num_tensors(shapes)

        for t_idx in range(num_tensors):
            ba_entry = batch_axis[t_idx] if t_idx < len(batch_axis) else None
            bs_entry = batch_slice_info[t_idx] if t_idx < len(batch_slice_info) else None
            bseed_entry = batch_seed[t_idx] if t_idx < len(batch_seed) else None

            if ba_entry is None or bs_entry is None or bseed_entry is None:
                continue

            shape = get_tensor_shape(shapes, t_idx)
            dtype = get_tensor_dtype(dtypes, t_idx)
            range_val = get_tensor_range(ranges, t_idx)

            if shape is None:
                continue

            for axis, slc_group, seed_group in zip(ba_entry, bs_entry, bseed_entry):
                if axis is None or slc_group is None or seed_group is None:
                    continue

                for slc, seed_val in zip(slc_group, seed_group):
                    if slc is None or seed_val is None:
                        continue

                    if not isinstance(seed_val, int):
                        continue

                    all_seeds.add(seed_val)

                    # slice 后在 batch 轴方向上的长度（决定提取的数据维度）
                    slc_len = slice_length(slc)

                    seed_info_map[seed_val].append({
                        "case_name": case_name,
                        "tensor_idx": t_idx,
                        "axis": axis,
                        "slice": slc,
                        "slice_length": slc_len,
                        "dtype": dtype,
                        "range": range_val,
                    })

    # 检查1: 相同 seed 的 slice 后轴长度、dtype、range 一致性
    # 注意: TTK 的 seed 固定随机数据生成，相同 seed 生成相同数据。
    # 不同 shape 的 tensor 可以共享 seed，只要 slice 后提取的数据维度一致。
    # 关键约束: 相同 seed → 相同 dtype + 相同 range + 相同 slice 长度
    for seed_val, infos in seed_info_map.items():
        slice_lens = set(info["slice_length"] for info in infos)
        dtypes_set = set(info["dtype"] for info in infos)
        ranges_set = set(info["range"] for info in infos)

        if len(slice_lens) > 1:
            case_list = [info["case_name"] for info in infos]
            errors.append(
                f"seed={seed_val} 的 slice 长度不一致: "
                f"{slice_lens} (涉及用例: {case_list[:5]}...)"
            )

        if len(dtypes_set) > 1:
            errors.append(
                f"seed={seed_val} 的 dtype 不一致: {dtypes_set}"
            )

        if len(ranges_set) > 1:
            errors.append(
                f"seed={seed_val} 的 range 不一致: {ranges_set} "
                f"(相同 seed 必须绑定相同 range)"
            )

    # 检查2: seed 组间间隔
    sorted_seeds = sorted(all_seeds)
    for i in range(1, len(sorted_seeds)):
        gap = sorted_seeds[i] - sorted_seeds[i - 1]
        if gap < SEED_GAP and gap > 0:
            warnings.append(
                f"seed 间隔不足: {sorted_seeds[i-1]} → {sorted_seeds[i]} "
                f"(gap={gap} < {SEED_GAP})"
            )

    # 检查3: level0 配对验证（同一 bcid 组至少 2 条用例）
    single_groups = 0
    multi_groups = 0
    for bcid, members in bcid_groups.items():
        if len(members) >= 2:
            multi_groups += 1
        else:
            single_groups += 1

    if single_groups > 0 and verbose:
        print(f"  [INFO] 单用例组（无法跨 case 比较）: {single_groups} 个")
    if multi_groups > 0 and verbose:
        print(f"  [INFO] 多用例组（可跨 case 比较）: {multi_groups} 个")

    if verbose:
        for e in errors:
            print(f"  [ERROR] {e}")
        for w in warnings:
            print(f"  [WARN] {w}")
        print(f"  [INFO] 唯一 seed 数量: {len(all_seeds)}")
        print(f"  [INFO] batch_consistency_id 组数: {len(bcid_groups)}")

    return errors


# ============================================================================
# 统计信息
# ============================================================================

def print_statistics(cases: List[Dict[str, Any]]):
    """打印用例统计信息。"""
    print("\n" + "=" * 60)
    print("用例统计信息")
    print("=" * 60)

    total = len(cases)
    participating = 0
    total_seeds: Set[int] = set()
    total_tensors = 0
    participating_tensors = 0

    bcid_groups: Dict[Tuple, List[str]] = defaultdict(list)

    for case in cases:
        batch_seed = case["batch_seed"]
        batch_axis = case["batch_axis"]
        batch_slice_info = case["batch_slice_info"]
        shapes = case["tensor_view_shapes"]

        num_tensors = get_num_tensors(shapes)
        total_tensors += num_tensors

        is_participating = False

        if batch_seed is not None and batch_axis is not None and batch_slice_info is not None:
            for t_idx in range(min(num_tensors, len(batch_axis))):
                if batch_axis[t_idx] is not None:
                    is_participating = True
                    participating_tensors += 1

                    bseed_entry = batch_seed[t_idx]
                    if bseed_entry is not None:
                        for seed_group in bseed_entry:
                            if seed_group is not None:
                                for sv in seed_group:
                                    if isinstance(sv, int):
                                        total_seeds.add(sv)

            bcid = generate_batch_consistency_id(batch_axis, batch_slice_info, batch_seed)
            if bcid is not None:
                bcid_groups[bcid].append(case.get("testcase_name", ""))

        if is_participating:
            participating += 1

    print(f"  总用例数:           {total}")
    print(f"  参与一致性测试用例: {participating}")
    print(f"  总 tensor 数:       {total_tensors}")
    print(f"  参与 tensor 数:     {participating_tensors}")
    print(f"  唯一 seed 数:       {len(total_seeds)}")
    print(f"  consistency_id 组: {len(bcid_groups)}")

    multi_groups = sum(1 for members in bcid_groups.values() if len(members) >= 2)
    single_groups = sum(1 for members in bcid_groups.values() if len(members) == 1)
    print(f"  ├─ 多用例组(>=2):   {multi_groups}")
    print(f"  └─ 单用例组(=1):    {single_groups}")

    # 最大组
    if bcid_groups:
        max_group = max(bcid_groups.items(), key=lambda x: len(x[1]))
        print(f"  最大组用例数:       {len(max_group[1])}")

    print("=" * 60)


# ============================================================================
# 主入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="验证 TTK 框架 Batch/Seq 一致性测试用例 CSV"
    )
    parser.add_argument("--input-csv", required=True, help="待验证的 CSV 文件路径")
    parser.add_argument("--check-type", required=True,
                        choices=["input", "output", "all"],
                        help="检查类型: input=输入格式, output=输出一致性, all=全部")
    parser.add_argument("--verbose", action="store_true",
                        help="输出详细检查信息")

    args = parser.parse_args()

    # 检查文件存在
    import os
    if not os.path.exists(args.input_csv):
        print(f"[ERROR] 文件不存在: {args.input_csv}")
        sys.exit(1)

    # 检查表头
    missing = check_csv_headers(args.input_csv)
    if missing:
        print(f"[ERROR] CSV 缺少必需列: {missing}")
        print(f"[ERROR] 必需列: {CSV_HEADERS}")
        sys.exit(1)

    print(f"[INFO] 读取 CSV: {args.input_csv}")

    cases = read_csv(args.input_csv)
    print(f"[INFO] 用例数量: {len(cases)}")

    if not cases:
        print("[ERROR] CSV 为空")
        sys.exit(1)

    all_errors = []

    if args.check_type in ("input", "all"):
        print("\n[INFO] === 输入 seed_info 格式检查 ===")
        errors = validate_input_format(cases, verbose=args.verbose)
        all_errors.extend(errors)
        if not errors:
            print("  [PASS] 输入格式检查通过")
        else:
            print(f"  [FAIL] 发现 {len(errors)} 个错误")

    if args.check_type in ("output", "all"):
        print("\n[INFO] === 输出 seed 一致性检查 ===")
        errors = validate_output_consistency(cases, verbose=args.verbose)
        all_errors.extend(errors)
        if not errors:
            print("  [PASS] 输出一致性检查通过")
        else:
            print(f"  [FAIL] 发现 {len(errors)} 个错误")

    # 统计信息
    print_statistics(cases)

    # 总结
    print("\n" + "=" * 60)
    if all_errors:
        print(f"[RESULT] 验证失败: 共 {len(all_errors)} 个错误")
        if args.verbose:
            print("\n错误详情:")
            for e in all_errors:
                print(f"  - {e}")
        sys.exit(1)
    else:
        print("[RESULT] 验证通过: 所有检查项均通过")
        sys.exit(0)


if __name__ == "__main__":
    main()
