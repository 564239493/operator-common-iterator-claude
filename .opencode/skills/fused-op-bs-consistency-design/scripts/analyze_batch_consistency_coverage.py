#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Batch/Seq 一致性测试用例覆盖度分析脚本

对生成的 CSV 用例进行多维度覆盖度分析，包括：
  1. 用例数量与层级分布 (level0/level1/level2)
  2. seed 分组与跨用例配对率 (level0 核心指标)
  3. 用例内多 slice 一致性覆盖 (level1 核心指标)
  4. batch_axis 轴覆盖分布
  5. slice 长度多样化覆盖
  6. slice 步长多样化覆盖
  7. dtype 覆盖分布
  8. 参与一致性测试的 tensor 覆盖率
  9. seed 全局唯一性与 range 绑定检查

设计参考: batch_consistency_design.md / SKILL.md
"""

import csv
import sys
import os
from collections import defaultdict, Counter
from typing import Any, Dict, List, Optional, Tuple, Set


# ============================================================================
# CSV 读取（复用 validate_batch_consistency 的逻辑）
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


def read_base_csv(csv_path: str) -> List[Dict[str, Any]]:
    """读取基础 CSV（不含 batch 列）。"""
    cases = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case = {
                "testcase_name": row.get("testcase_name", ""),
                "api_name": row.get("api_name", ""),
                "tensor_view_shapes": parse_tuple_string(row.get("tensor_view_shapes", "")),
                "tensor_dtypes": parse_tuple_string(row.get("tensor_dtypes", "")),
            }
            cases.append(case)
    return cases


# ============================================================================
# 辅助函数
# ============================================================================

def slice_length(slice_info: Tuple[int, int, int]) -> int:
    """计算 slice 选取的元素个数。"""
    start, stop, step = slice_info
    if step <= 0:
        return 0
    return max(0, (stop - start + step - 1) // step)


def get_num_tensors(shapes: Any) -> int:
    if shapes is None:
        return 0
    if isinstance(shapes, (tuple, list)):
        return len(shapes)
    return 0


def get_tensor_shape(shapes: Any, idx: int) -> Optional[Tuple[int, ...]]:
    if shapes is None or idx >= len(shapes):
        return None
    s = shapes[idx]
    if s is None:
        return None
    return tuple(s)


def generate_batch_consistency_id(
    batch_axis: Any,
    batch_slice_info: Any,
    batch_seed: Any,
) -> Optional[Tuple]:
    """模拟 TTK 框架的 _generate_batch_consistency_id 方法。"""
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


def infer_level(testcase_name: str) -> str:
    """从用例名推断 level。"""
    name = testcase_name.lower()
    if "batchl0" in name:
        return "level0"
    elif "batchl1" in name:
        return "level1"
    elif "batchl2" in name:
        return "level2"
    return "unknown"


# ============================================================================
# 覆盖度分析
# ============================================================================

def analyze_coverage(cases: List[Dict[str, Any]], base_cases: Optional[List[Dict[str, Any]]] = None) -> Dict:
    """执行全面的覆盖度分析，返回分析结果字典。"""
    report = {}

    # ----------------------------------------------------------------------
    # 1. 用例数量与层级分布
    # ----------------------------------------------------------------------
    total = len(cases)
    level_dist = Counter()
    for case in cases:
        level_dist[infer_level(case.get("testcase_name", ""))] += 1

    report["total_cases"] = total
    report["level_distribution"] = dict(level_dist)

    # ----------------------------------------------------------------------
    # 2. 参与一致性测试的 tensor 覆盖率
    # ----------------------------------------------------------------------
    total_tensors = 0
    participating_tensors = 0
    participating_cases = 0

    # tensor 参与情况：每个 tensor 是否设置了 batch_axis
    tensor_participation = Counter()  # tensor_idx -> 参与次数

    for case in cases:
        shapes = case["tensor_view_shapes"]
        batch_axis = case["batch_axis"]
        num_tensors = get_num_tensors(shapes)
        total_tensors += num_tensors
        is_participating = False

        if batch_axis is not None:
            for t_idx in range(min(num_tensors, len(batch_axis))):
                if batch_axis[t_idx] is not None:
                    is_participating = True
                    participating_tensors += 1
                    tensor_participation[t_idx] += 1

        if is_participating:
            participating_cases += 1

    report["total_tensors"] = total_tensors
    report["participating_tensors"] = participating_tensors
    report["participating_cases"] = participating_cases
    report["tensor_participation_by_idx"] = dict(tensor_participation)
    report["tensor_participation_rate"] = (
        participating_tensors / total_tensors * 100 if total_tensors > 0 else 0
    )
    report["case_participation_rate"] = (
        participating_cases / total * 100 if total > 0 else 0
    )

    # ----------------------------------------------------------------------
    # 3. batch_axis 轴覆盖分布
    # ----------------------------------------------------------------------
    axis_usage = Counter()  # axis_idx -> 使用次数
    axis_by_tensor = defaultdict(Counter)  # tensor_idx -> {axis: count}

    for case in cases:
        shapes = case["tensor_view_shapes"]
        batch_axis = case["batch_axis"]
        num_tensors = get_num_tensors(shapes)

        if batch_axis is not None:
            for t_idx in range(min(num_tensors, len(batch_axis))):
                ba_entry = batch_axis[t_idx]
                if ba_entry is None:
                    continue
                if isinstance(ba_entry, (tuple, list)):
                    for axis in ba_entry:
                        if isinstance(axis, int):
                            axis_usage[axis] += 1
                            axis_by_tensor[t_idx][axis] += 1

    report["axis_usage"] = dict(sorted(axis_usage.items()))
    report["axis_by_tensor"] = {
        k: dict(sorted(v.items())) for k, v in axis_by_tensor.items()
    }

    # ----------------------------------------------------------------------
    # 4. slice 长度多样化覆盖
    # ----------------------------------------------------------------------
    slice_lengths = Counter()
    slice_steps = Counter()
    total_slices = 0

    for case in cases:
        batch_slice_info = case["batch_slice_info"]
        if batch_slice_info is None:
            continue

        for bs_entry in batch_slice_info:
            if bs_entry is None:
                continue
            if not isinstance(bs_entry, (tuple, list)):
                continue
            for slc_group in bs_entry:
                if slc_group is None or not isinstance(slc_group, (tuple, list)):
                    continue
                for slc in slc_group:
                    if slc is None or not isinstance(slc, (tuple, list)) or len(slc) != 3:
                        continue
                    slc_len = slice_length(slc)
                    slice_lengths[slc_len] += 1
                    slice_steps[slc[2]] += 1
                    total_slices += 1

    report["total_slices"] = total_slices
    report["slice_length_distribution"] = dict(sorted(slice_lengths.items()))
    report["slice_step_distribution"] = dict(sorted(slice_steps.items()))

    # slice 长度多样化评估
    recommended_lengths = {1, 2, 4, 6}
    covered_lengths = set(slice_lengths.keys())
    report["slice_length_diversity"] = {
        "recommended": sorted(recommended_lengths),
        "covered": sorted(covered_lengths),
        "missing": sorted(recommended_lengths - covered_lengths),
        "coverage_rate": len(covered_lengths & recommended_lengths) / len(recommended_lengths) * 100,
    }

    # slice 步长多样化评估
    recommended_steps = {1, 2, 3}
    covered_steps = set(slice_steps.keys())
    report["slice_step_diversity"] = {
        "recommended": sorted(recommended_steps),
        "covered": sorted(covered_steps),
        "missing": sorted(recommended_steps - covered_steps),
        "coverage_rate": len(covered_steps & recommended_steps) / len(recommended_steps) * 100,
    }

    # ----------------------------------------------------------------------
    # 5. seed 分组与跨用例配对率 (level0 核心指标)
    # ----------------------------------------------------------------------
    # 按 batch_consistency_id 分组
    bcid_groups: Dict[Tuple, List[str]] = defaultdict(list)
    bcid_by_level: Dict[str, Dict[Tuple, List[str]]] = defaultdict(lambda: defaultdict(list))

    for case in cases:
        bcid = generate_batch_consistency_id(
            case["batch_axis"], case["batch_slice_info"], case["batch_seed"]
        )
        if bcid is not None:
            bcid_groups[bcid].append(case.get("testcase_name", ""))
            level = infer_level(case.get("testcase_name", ""))
            bcid_by_level[level][bcid].append(case.get("testcase_name", ""))

    multi_groups = sum(1 for members in bcid_groups.values() if len(members) >= 2)
    single_groups = sum(1 for members in bcid_groups.values() if len(members) == 1)
    paired_cases = sum(len(m) for m in bcid_groups.values() if len(m) >= 2)
    unpaired_cases = sum(len(m) for m in bcid_groups.values() if len(m) == 1)

    report["bcid_total_groups"] = len(bcid_groups)
    report["bcid_multi_groups"] = multi_groups
    report["bcid_single_groups"] = single_groups
    report["paired_cases"] = paired_cases
    report["unpaired_cases"] = unpaired_cases
    report["pairing_rate"] = (
        paired_cases / (paired_cases + unpaired_cases) * 100
        if (paired_cases + unpaired_cases) > 0 else 0
    )

    # 最大组
    if bcid_groups:
        max_group = max(bcid_groups.items(), key=lambda x: len(x[1]))
        report["max_group_size"] = len(max_group[1])

    # 按 level 统计配对
    level_pairing = {}
    for level in ["level0", "level1", "level2"]:
        groups = bcid_by_level.get(level, {})
        lvl_multi = sum(1 for m in groups.values() if len(m) >= 2)
        lvl_single = sum(1 for m in groups.values() if len(m) == 1)
        lvl_paired = sum(len(m) for m in groups.values() if len(m) >= 2)
        lvl_total = sum(len(m) for m in groups.values())
        level_pairing[level] = {
            "total_groups": len(groups),
            "multi_groups": lvl_multi,
            "single_groups": lvl_single,
            "paired_cases": lvl_paired,
            "total_cases": lvl_total,
            "pairing_rate": lvl_paired / lvl_total * 100 if lvl_total > 0 else 0,
        }
    report["level_pairing"] = level_pairing

    # ----------------------------------------------------------------------
    # 6. seed 唯一性与 range 绑定检查
    # ----------------------------------------------------------------------
    all_seeds: Set[int] = set()
    seed_to_ranges: Dict[int, Set] = defaultdict(set)
    seed_to_dtypes: Dict[int, Set] = defaultdict(set)
    seed_to_slice_lens: Dict[int, Set] = defaultdict(set)
    seed_to_cases: Dict[int, List[str]] = defaultdict(list)

    for case in cases:
        batch_seed = case["batch_seed"]
        batch_axis = case["batch_axis"]
        batch_slice_info = case["batch_slice_info"]
        shapes = case["tensor_view_shapes"]
        dtypes = case["tensor_dtypes"]
        ranges = case["input_data_ranges"]
        num_tensors = get_num_tensors(shapes)

        if batch_seed is None or batch_axis is None or batch_slice_info is None:
            continue

        for t_idx in range(min(num_tensors, len(batch_axis))):
            ba_entry = batch_axis[t_idx]
            bs_entry = batch_slice_info[t_idx] if t_idx < len(batch_slice_info) else None
            bseed_entry = batch_seed[t_idx] if t_idx < len(batch_seed) else None

            if ba_entry is None or bs_entry is None or bseed_entry is None:
                continue

            dtype = dtypes[t_idx] if t_idx < len(dtypes) else None
            range_val = ranges[t_idx] if t_idx < len(ranges) else None

            for axis, slc_group, seed_group in zip(ba_entry, bs_entry, bseed_entry):
                if axis is None or slc_group is None or seed_group is None:
                    continue
                for slc, seed_val in zip(slc_group, seed_group):
                    if slc is None or seed_val is None or not isinstance(seed_val, int):
                        continue
                    all_seeds.add(seed_val)
                    seed_to_ranges[seed_val].add(str(range_val))
                    seed_to_dtypes[seed_val].add(str(dtype))
                    seed_to_slice_lens[seed_val].add(slice_length(slc))
                    seed_to_cases[seed_val].append(case.get("testcase_name", ""))

    report["total_unique_seeds"] = len(all_seeds)

    # seed-range 绑定冲突
    seed_range_conflicts = {
        s: list(r) for s, r in seed_to_ranges.items() if len(r) > 1
    }
    report["seed_range_conflicts"] = seed_range_conflicts

    # seed-dtype 冲突
    seed_dtype_conflicts = {
        s: list(d) for s, d in seed_to_dtypes.items() if len(d) > 1
    }
    report["seed_dtype_conflicts"] = seed_dtype_conflicts

    # seed-slice_len 冲突
    seed_slice_len_conflicts = {
        s: list(l) for s, l in seed_to_slice_lens.items() if len(l) > 1
    }
    report["seed_slice_len_conflicts"] = seed_slice_len_conflicts

    # seed 组间间隔
    sorted_seeds = sorted(all_seeds)
    seed_gaps = []
    SEED_GAP = 10
    for i in range(1, len(sorted_seeds)):
        gap = sorted_seeds[i] - sorted_seeds[i - 1]
        if gap < SEED_GAP and gap > 0:
            seed_gaps.append((sorted_seeds[i - 1], sorted_seeds[i], gap))
    report["seed_gap_violations"] = seed_gaps

    # seed 跨用例共享情况（单seed粒度配对）
    seed_shared_cases = {
        s: len(set(cases_list)) for s, cases_list in seed_to_cases.items()
    }
    shared_seed_count = sum(1 for cnt in seed_shared_cases.values() if cnt >= 2)
    report["shared_seeds"] = shared_seed_count
    report["seed_max_sharing"] = max(seed_shared_cases.values()) if seed_shared_cases else 0

    # 单seed粒度配对率：有多少 slice 被多用例共享（可实现跨用例一致性比较）
    total_seed_assignments = sum(len(cases_list) for cases_list in seed_to_cases.values())
    shared_seed_assignments = sum(
        len(cases_list) for s, cases_list in seed_to_cases.items()
        if len(set(cases_list)) >= 2
    )
    report["seed_level_pairing_rate"] = (
        shared_seed_assignments / total_seed_assignments * 100
        if total_seed_assignments > 0 else 0
    )

    # 按 level 统计单seed粒度配对
    seed_to_cases_by_level: Dict[int, Set[str]] = defaultdict(set)
    for case in cases:
        level = infer_level(case.get("testcase_name", ""))
        bs = case["batch_seed"]
        if bs is None: continue
        for t_entry in bs:
            if t_entry is None: continue
            if not isinstance(t_entry, (tuple, list)): continue
            for sg in t_entry:
                if sg is None or not isinstance(sg, (tuple, list)): continue
                for sv in sg:
                    if isinstance(sv, int):
                        seed_to_cases_by_level[sv].add(level)

    level0_shared = sum(1 for s, levels in seed_to_cases_by_level.items()
                         if len(levels) == 1 and "level0" in levels
                         and seed_shared_cases.get(s, 0) >= 2)
    report["level0_seed_shared"] = level0_shared

    # ----------------------------------------------------------------------
    # 6.5 测试场景描述提取（用例间配对场景表 + 用例内一致性场景表）
    # ----------------------------------------------------------------------
    # 场景类型：
    #   - 用例间配对(level0): 相同 seed 的多个用例 → 验证不同 case 输出 batch/seq 一致
    #   - 用例内多slice(level1): 同一用例内多组不同位置不同 seed → 验证同 case 内输出标识
    #   - 边界场景(level2): 高维/非标准轴/大步长 → 验证边界条件
    cross_case_scenarios = []  # 用例间配对场景
    intra_case_scenarios = []  # 用例内一致性场景
    boundary_scenarios = []    # 边界场景

    # 提取用例间配对场景：按 (seed, tensor_idx, axis, slice) 组合键分组
    # 配对粒度：同一个 seed 在同一个 tensor 位置（相同 axis 和 slice）被多个用例共享时，
    #           这些用例在该 tensor 位置上构成配对（输入数据相同 → 验证输出一致）
    # 注意：同一 seed 可能在不同 tensor 上出现（因 signature 相同的 tensor 共享 seed），
    #       但不同 tensor 位置的配对是独立的，不应混在一起统计
    pair_group_map: Dict[Tuple, List[Dict]] = defaultdict(list)
    for case in cases:
        ba = case["batch_axis"]
        bsi = case["batch_slice_info"]
        bs = case["batch_seed"]
        shapes = case["tensor_view_shapes"]
        dtypes = case["tensor_dtypes"]
        ranges = case["input_data_ranges"]
        num_t = get_num_tensors(shapes)
        level = infer_level(case.get("testcase_name", ""))

        if bs is None or ba is None or bsi is None:
            continue

        for t_idx in range(min(num_t, len(ba))):
            ba_entry = ba[t_idx]
            bsi_entry = bsi[t_idx] if t_idx < len(bsi) else None
            bseed_entry = bs[t_idx] if t_idx < len(bs) else None
            if ba_entry is None or bsi_entry is None or bseed_entry is None:
                continue

            shape = get_tensor_shape(shapes, t_idx)
            dtype = dtypes[t_idx] if t_idx < len(dtypes) else None
            range_val = ranges[t_idx] if t_idx < len(ranges) else None

            for axis, slc_group, seed_group in zip(ba_entry, bsi_entry, bseed_entry):
                if axis is None or slc_group is None or seed_group is None:
                    continue
                for slc, sv in zip(slc_group, seed_group):
                    if slc is None or not isinstance(sv, int):
                        continue
                    info = {
                        "seed": sv,
                        "case_name": case.get("testcase_name", ""),
                        "level": level,
                        "tensor_idx": t_idx,
                        "axis": axis,
                        "slice": slc,
                        "slice_len": slice_length(slc),
                        "dtype": dtype,
                        "range": str(range_val),
                        "shape": str(shape),
                        "axis_size": shape[axis] if shape and axis < len(shape) else 0,
                    }
                    # 组合键：(seed, tensor_idx, axis, slice)
                    # 同一用例在同一 tensor 位置可能出现多次（多组 slice），slice 也纳入键
                    pair_key = (sv, t_idx, axis, slc)
                    pair_group_map[pair_key].append(info)

    # 构建用例间配对场景表：仅保留被>=2个不同用例共享的 (seed, tensor_idx, axis, slice) 组合
    for pair_key, infos in pair_group_map.items():
        unique_cases = set(i["case_name"] for i in infos)
        if len(unique_cases) >= 2:
            seed, t_idx, axis, slc = pair_key
            ref = infos[0]

            # 按 case_name 分组（同一用例在同一 tensor 位置理论上只出现一次）
            case_details: Dict[str, List[Dict]] = defaultdict(list)
            for info in infos:
                case_details[info["case_name"]].append(info)

            cross_case_scenarios.append({
                "seed": seed,
                "level": ref["level"],
                "tensor_idx": t_idx,
                "axis": axis,
                "slice": slc,
                "slice_len": ref["slice_len"],
                "dtype": ref["dtype"],
                "range": ref["range"],
                "num_paired_cases": len(unique_cases),
                "paired_cases": sorted(unique_cases),
                "paired_details": {
                    cname: sorted(d, key=lambda x: x["tensor_idx"])
                    for cname, d in sorted(case_details.items())
                },
            })

    # 按配对用例数降序排列
    cross_case_scenarios.sort(key=lambda x: -x["num_paired_cases"])

    # 提取用例内一致性场景：level1 用例，每个用例的多组 slice
    for case in cases:
        level = infer_level(case.get("testcase_name", ""))
        if level not in ("level1",):
            continue
        ba = case["batch_axis"]
        bsi = case["batch_slice_info"]
        bs = case["batch_seed"]
        shapes = case["tensor_view_shapes"]
        dtypes = case["tensor_dtypes"]
        ranges = case["input_data_ranges"]
        num_t = get_num_tensors(shapes)

        case_groups = []
        if bs is None or ba is None or bsi is None:
            continue

        for t_idx in range(min(num_t, len(ba))):
            ba_entry = ba[t_idx]
            bsi_entry = bsi[t_idx] if t_idx < len(bsi) else None
            bseed_entry = bs[t_idx] if t_idx < len(bs) else None
            if ba_entry is None or bsi_entry is None or bseed_entry is None:
                continue

            shape = get_tensor_shape(shapes, t_idx)
            dtype = dtypes[t_idx] if t_idx < len(dtypes) else None
            range_val = ranges[t_idx] if t_idx < len(ranges) else None

            for axis, slc_group, seed_group in zip(ba_entry, bsi_entry, bseed_entry):
                if axis is None or slc_group is None or seed_group is None:
                    continue
                for slc, sv in zip(slc_group, seed_group):
                    if slc is None or not isinstance(sv, int):
                        continue
                    case_groups.append({
                        "tensor_idx": t_idx,
                        "axis": axis,
                        "slice": slc,
                        "slice_len": slice_length(slc),
                        "seed": sv,
                        "dtype": dtype,
                        "range": str(range_val),
                        "shape": str(shape),
                    })

        if len(case_groups) >= 2:
            # 描述用例内的多组比较
            axes_used = sorted(set(g["axis"] for g in case_groups))
            tensors_used = sorted(set(g["tensor_idx"] for g in case_groups))
            slice_lens = sorted(set(g["slice_len"] for g in case_groups))
            intra_case_scenarios.append({
                "case_name": case.get("testcase_name", ""),
                "num_groups": len(case_groups),
                "axes_used": axes_used,
                "tensors_used": tensors_used,
                "slice_lens": slice_lens,
                "seeds": [g["seed"] for g in case_groups],
                "groups": case_groups,
            })

    # 提取边界场景：level2 用例
    for case in cases:
        level = infer_level(case.get("testcase_name", ""))
        if level != "level2":
            continue
        ba = case["batch_axis"]
        bsi = case["batch_slice_info"]
        bs = case["batch_seed"]
        shapes = case["tensor_view_shapes"]
        num_t = get_num_tensors(shapes)

        case_groups = []
        if bs is None or ba is None or bsi is None:
            continue

        for t_idx in range(min(num_t, len(ba))):
            ba_entry = ba[t_idx]
            bsi_entry = bsi[t_idx] if t_idx < len(bsi) else None
            bseed_entry = bs[t_idx] if t_idx < len(bs) else None
            if ba_entry is None or bsi_entry is None or bseed_entry is None:
                continue
            shape = get_tensor_shape(shapes, t_idx)
            for axis, slc_group, seed_group in zip(ba_entry, bsi_entry, bseed_entry):
                if axis is None or slc_group is None or seed_group is None:
                    continue
                for slc, sv in zip(slc_group, seed_group):
                    if slc is None or not isinstance(sv, int):
                        continue
                    case_groups.append({
                        "tensor_idx": t_idx,
                        "axis": axis,
                        "slice": slc,
                        "slice_len": slice_length(slc),
                        "ndim": len(shape) if shape else 0,
                    })

        if case_groups:
            axes_used = sorted(set(g["axis"] for g in case_groups))
            max_ndim = max((g["ndim"] for g in case_groups), default=0)
            max_axis = max(axes_used) if axes_used else 0
            slice_steps = sorted(set(g["slice"][2] for g in case_groups))
            boundary_scenarios.append({
                "case_name": case.get("testcase_name", ""),
                "num_groups": len(case_groups),
                "axes_used": axes_used,
                "max_axis": max_axis,
                "max_ndim": max_ndim,
                "slice_steps": slice_steps,
            })

    report["cross_case_scenarios"] = cross_case_scenarios
    report["intra_case_scenarios"] = intra_case_scenarios
    report["boundary_scenarios"] = boundary_scenarios

    # ----------------------------------------------------------------------
    # 7. dtype 覆盖分布
    # ----------------------------------------------------------------------
    dtype_dist = Counter()
    for case in cases:
        dtypes = case["tensor_dtypes"]
        if dtypes is None:
            continue
        for d in dtypes:
            dtype_dist[d] += 1

    report["dtype_distribution"] = dict(dtype_dist)

    # ----------------------------------------------------------------------
    # 8. 用例内多 slice 一致性覆盖 (level1 核心指标)
    # ----------------------------------------------------------------------
    # level1 用例内每个 tensor 的 slice 数量
    level1_slice_counts = []
    level1_multi_slice_cases = 0
    level1_single_slice_cases = 0

    for case in cases:
        level = infer_level(case.get("testcase_name", ""))
        if level != "level1":
            continue
        batch_slice_info = case["batch_slice_info"]
        if batch_slice_info is None:
            continue

        case_slice_count = 0
        for bs_entry in batch_slice_info:
            if bs_entry is None or not isinstance(bs_entry, (tuple, list)):
                continue
            for slc_group in bs_entry:
                if slc_group is None or not isinstance(slc_group, (tuple, list)):
                    continue
                case_slice_count += len(slc_group)
        level1_slice_counts.append(case_slice_count)
        if case_slice_count >= 2:
            level1_multi_slice_cases += 1
        else:
            level1_single_slice_cases += 1

    report["level1_multi_slice_cases"] = level1_multi_slice_cases
    report["level1_single_slice_cases"] = level1_single_slice_cases
    report["level1_avg_slices_per_case"] = (
        sum(level1_slice_counts) / len(level1_slice_counts) if level1_slice_counts else 0
    )

    # ----------------------------------------------------------------------
    # 9. 基础用例对比覆盖（如果有基础 CSV）
    # ----------------------------------------------------------------------
    if base_cases:
        report["base_cases_count"] = len(base_cases)
        # 检查基础用例是否都被覆盖
        base_names = set()
        for bc in base_cases:
            name = bc.get("testcase_name", "")
            # 基础用例名去掉 _batchLx_xxxx 后缀可与 batch 用例匹配
            # 简单提取前缀
            base_names.add(name)

        # batch 用例的基础名（去掉 _batchLx_xxxx）
        batch_base_names = set()
        for case in cases:
            name = case.get("testcase_name", "")
            # 去掉 _batchL0_xxxx 等后缀
            import re
            base_name = re.sub(r"_batchL\d+_\d+$", "", name)
            batch_base_names.add(base_name)

        covered_base = base_names & batch_base_names
        report["base_covered"] = len(covered_base)
        report["base_coverage_rate"] = (
            len(covered_base) / len(base_names) * 100 if base_names else 0
        )

    return report


# ============================================================================
# 报告输出
# ============================================================================

def print_report(report: Dict, csv_path: str):
    """以格式化方式输出覆盖度分析报告。"""
    print()
    print("=" * 70)
    print("  Batch/Seq 一致性测试用例覆盖度分析报告")
    print(f"  文件: {csv_path}")
    print("=" * 70)

    # 1. 用例数量与层级分布
    print("\n【1. 用例数量与层级分布】")
    print(f"  总用例数:              {report['total_cases']}")
    level_dist = report["level_distribution"]
    for level in ["level0", "level1", "level2", "unknown"]:
        if level in level_dist:
            pct = level_dist[level] / report["total_cases"] * 100
            print(f"    {level:8s}: {level_dist[level]:4d} 条 ({pct:.1f}%)")

    # 占比要求对比
    print(f"\n  占比要求对比:")
    ratio_requirements = {"level0": 50, "level1": 30, "level2": 20}
    for level, req_pct in ratio_requirements.items():
        actual = level_dist.get(level, 0)
        actual_pct = actual / report["total_cases"] * 100 if report["total_cases"] else 0
        status = "✓ 达标" if actual_pct >= req_pct else "✗ 不足"
        print(f"    {level}: 要求占比 {req_pct}%, 实际 {actual} 条 ({actual_pct:.1f}%) → {status}")

    # 2. 参与一致性测试的 tensor 覆盖率
    print("\n【2. 参与一致性测试的 tensor 覆盖率】")
    print(f"  总用例数:              {report['total_cases']}")
    print(f"  参与一致性测试用例:    {report['participating_cases']} ({report['case_participation_rate']:.1f}%)")
    print(f"  总 tensor 数:          {report['total_tensors']}")
    print(f"  参与 tensor 数:        {report['participating_tensors']} ({report['tensor_participation_rate']:.1f}%)")
    print(f"  tensor 参与分布(按 idx):")
    for idx, cnt in sorted(report["tensor_participation_by_idx"].items()):
        print(f"    tensor[{idx}]: 参与 {cnt} 次")

    # 3. batch_axis 轴覆盖分布
    print("\n【3. batch_axis 轴覆盖分布】")
    print(f"  全局轴使用分布:")
    for axis, cnt in report["axis_usage"].items():
        print(f"    axis {axis}: 使用 {cnt} 次")
    print(f"  按 tensor 分组的轴使用:")
    for t_idx, axes in report["axis_by_tensor"].items():
        print(f"    tensor[{t_idx}]: {axes}")

    # 4. slice 长度与步长多样化
    print("\n【4. slice 长度多样化覆盖】")
    print(f"  总 slice 数: {report['total_slices']}")
    print(f"  slice 长度分布:")
    for length, cnt in report["slice_length_distribution"].items():
        bar = "█" * min(cnt // 5, 40)
        print(f"    长度={length:3d}: {cnt:4d} 次  {bar}")
    div = report["slice_length_diversity"]
    print(f"  推荐长度覆盖: {div['covered']} (推荐 {div['recommended']})")
    print(f"  缺失长度: {div['missing'] if div['missing'] else '无'}")
    print(f"  长度覆盖度: {div['coverage_rate']:.1f}%")

    print("\n【5. slice 步长多样化覆盖】")
    print(f"  slice 步长分布:")
    for step, cnt in report["slice_step_distribution"].items():
        bar = "█" * min(cnt // 5, 40)
        print(f"    step={step}: {cnt:4d} 次  {bar}")
    div = report["slice_step_diversity"]
    print(f"  推荐步长覆盖: {div['covered']} (推荐 {div['recommended']})")
    print(f"  缺失步长: {div['missing'] if div['missing'] else '无'}")
    print(f"  步长覆盖度: {div['coverage_rate']:.1f}%")

    # 6. seed 分组与跨用例配对率
    print("\n【6. seed 分组与跨用例配对率 (level0 核心指标)】")
    print(f"  --- 用例级配对 (consistency_id 完全一致) ---")
    print(f"  consistency_id 总组数:  {report['bcid_total_groups']}")
    print(f"  ├─ 多用例组 (>=2):      {report['bcid_multi_groups']}")
    print(f"  └─ 单用例组 (=1):       {report['bcid_single_groups']}")
    print(f"  已配对用例数:            {report['paired_cases']}")
    print(f"  未配对用例数:            {report['unpaired_cases']}")
    print(f"  用例级配对率:            {report['pairing_rate']:.1f}%")
    if "max_group_size" in report:
        print(f"  最大组用例数:            {report['max_group_size']}")

    print(f"\n  --- 单seed粒度配对 (单tensor单slice的seed共享) ---")
    print(f"  被多(>=2)用例共享的seed数: {report['shared_seeds']}")
    print(f"  seed 最大共享用例数:       {report['seed_max_sharing']}")
    print(f"  level0 内共享 seed 数:     {report.get('level0_seed_shared', 0)}")
    print(f"  单seed粒度配对率:          {report.get('seed_level_pairing_rate', 0):.1f}%")
    print(f"  (注: 用例级配对要求整个用例所有tensor的seed完全一致;)")
    print(f"  (    单seed粒度配对只需单个tensor的slice的seed被多case共享)")

    print(f"\n  按 level 用例级配对情况:")
    for level in ["level0", "level1", "level2"]:
        lp = report["level_pairing"].get(level)
        if lp and lp["total_cases"] > 0:
            print(f"    {level}: {lp['paired_cases']}/{lp['total_cases']} 用例已配对 ({lp['pairing_rate']:.1f}%), "
                  f"组数={lp['total_groups']}(多{lp['multi_groups']}/单{lp['single_groups']})")

    # 7. seed 唯一性与 range 绑定
    print("\n【7. seed 唯一性与 range 绑定检查】")
    print(f"  唯一 seed 数:           {report['total_unique_seeds']}")
    print(f"  被多用例共享的 seed 数: {report['shared_seeds']}")
    print(f"  seed 最大共享用例数:    {report['seed_max_sharing']}")

    # 冲突检查
    range_conflicts = report["seed_range_conflicts"]
    dtype_conflicts = report["seed_dtype_conflicts"]
    len_conflicts = report["seed_slice_len_conflicts"]
    print(f"  seed-range 绑定冲突:    {len(range_conflicts)} 个")
    print(f"  seed-dtype 冲突:        {len(dtype_conflicts)} 个")
    print(f"  seed-slice_len 冲突:    {len(len_conflicts)} 个")
    print(f"  seed 组间间隔违规:      {len(report['seed_gap_violations'])} 个")
    if report["seed_gap_violations"] and len(report["seed_gap_violations"]) <= 5:
        for s1, s2, gap in report["seed_gap_violations"]:
            print(f"    seed {s1} → {s2} (gap={gap})")

    if range_conflicts:
        print(f"  ⚠ seed-range 冲突详情 (最多5个):")
        for seed, ranges in list(range_conflicts.items())[:5]:
            print(f"    seed={seed}: {ranges}")

    # 8. dtype 覆盖
    print("\n【8. dtype 覆盖分布】")
    for dtype, cnt in report["dtype_distribution"].items():
        print(f"    {dtype}: {cnt} 次")

    # 9. level1 用例内多 slice 覆盖
    print("\n【9. 用例内多 slice 一致性覆盖 (level1 核心指标)】")
    print(f"  level1 多 slice 用例 (>=2 slices): {report['level1_multi_slice_cases']}")
    print(f"  level1 单 slice 用例:              {report['level1_single_slice_cases']}")
    print(f"  level1 平均每用例 slice 数:         {report['level1_avg_slices_per_case']:.1f}")

    # 10. 基础用例对比
    if "base_cases_count" in report:
        print("\n【10. 基础用例对比覆盖】")
        print(f"  基础用例数:       {report['base_cases_count']}")
        print(f"  已覆盖基础用例:   {report['base_covered']}")
        print(f"  基础用例覆盖率:   {report['base_coverage_rate']:.1f}%")

    # 11. 测试场景描述表
    print("\n【11. 测试场景描述表】")

    cross_scenarios = report.get("cross_case_scenarios", [])
    intra_scenarios = report.get("intra_case_scenarios", [])
    boundary_scenarios = report.get("boundary_scenarios", [])

    # --- 用例间配对场景（level0 跨用例一致性比较）---
    print(f"\n  === 用例间配对场景 (level0 跨用例 batch/seq 一致性比较) ===")
    print(f"  场景说明: 相同 (seed, tensor_idx, axis, slice) 的多个用例 → 该 tensor 位置输入数据相同 → 验证输出一致")
    print(f"  配对场景总数: {len(cross_scenarios)}")
    if cross_scenarios:
        print(f"  {'seed':>6} | {'level':>5} | {'t_idx':>5} | {'axis':>4} | {'slice(s,e,step)':>16} | {'len':>3} | {'dtype':>10} | {'配对数':>5} | 参与用例(前3)")
        print(f"  {'-'*6}-+-{'-'*5}-+-{'-'*5}-+-{'-'*4}-+-{'-'*16}-+-{'-'*3}-+-{'-'*10}-+-{'-'*5}-+-{'-'*40}")
        for sc in cross_scenarios[:15]:
            slc = sc["slice"]
            slice_str = f"({slc[0]},{slc[1]},{slc[2]})"
            cases_str = ", ".join(c.split("_batch")[0][-30:] for c in sc["paired_cases"][:3])
            print(f"  {sc['seed']:>6} | {sc['level']:>5} | {sc['tensor_idx']:>5} | {sc['axis']:>4} | {slice_str:>16} | {sc['slice_len']:>3} | {sc['dtype']:>10} | {sc['num_paired_cases']:>5} | {cases_str}")
        if len(cross_scenarios) > 15:
            print(f"  ... 还有 {len(cross_scenarios) - 15} 个配对场景未显示 (使用 --show-pairs 查看全部配对详情)")
        else:
            print(f"  (提示: 使用 --show-pairs 参数可查看每个配对场景的完整用例列表)")

    if cross_scenarios:
        cross_axes = Counter(sc["axis"] for sc in cross_scenarios)
        cross_dtypes = Counter(sc["dtype"] for sc in cross_scenarios)
        cross_tensors = Counter(sc["tensor_idx"] for sc in cross_scenarios)
        print(f"\n  用例间配对场景覆盖统计:")
        print(f"    覆盖轴: {dict(sorted(cross_axes.items()))}")
        print(f"    覆盖tensor: {dict(sorted(cross_tensors.items()))}")
        print(f"    覆盖dtype: {dict(cross_dtypes)}")
        total_paired = sum(sc["num_paired_cases"] for sc in cross_scenarios)
        print(f"    配对总人次: {total_paired} (每个seed关联的用例数之和)")

    # --- 用例内一致性场景（level1 同用例内多位置比较）---
    print(f"\n  === 用例内一致性场景 (level1 同用例内多 batch/seq 位置比较) ===")
    print(f"  场景说明: 同一用例内设置多组不同 batch/seq 位置，每组不同 seed → 验证各位置输出标识正确")
    print(f"  用例内场景总数: {len(intra_scenarios)}")
    if intra_scenarios:
        print(f"  {'用例名(截断)':>45} | {'组数':>4} | {'轴覆盖':>10} | {'tensor':>8} | {'slice长度集':>14} | {'seed集(前5)':>24}")
        print(f"  {'-'*45}-+-{'-'*4}-+-{'-'*10}-+-{'-'*8}-+-{'-'*14}-+-{'-'*24}")
        for sc in intra_scenarios[:10]:
            name_short = sc["case_name"][:45]
            axes_str = str(sc["axes_used"])
            tensors_str = str(sc["tensors_used"])
            lens_str = str(sc["slice_lens"])
            seeds_str = str(sc["seeds"][:5])
            print(f"  {name_short:>45} | {sc['num_groups']:>4} | {axes_str:>10} | {tensors_str:>8} | {lens_str:>14} | {seeds_str:>24}")
        if len(intra_scenarios) > 10:
            print(f"  ... 还有 {len(intra_scenarios) - 10} 个用例内场景未显示")

    # --- 边界场景（level2）---
    print(f"\n  === 边界场景 (level2 高维/非标准轴/大步长) ===")
    print(f"  场景说明: 选择高维度 tensor 的非标准轴(axis>2)或大步长 slice → 验证边界条件一致性")
    print(f"  边界场景总数: {len(boundary_scenarios)}")
    if boundary_scenarios:
        print(f"  {'用例名(截断)':>45} | {'组数':>4} | {'轴覆盖':>10} | {'最大轴':>6} | {'最大维度':>8} | {'步长集':>10}")
        print(f"  {'-'*45}-+-{'-'*4}-+-{'-'*10}-+-{'-'*6}-+-{'-'*8}-+-{'-'*10}")
        for sc in boundary_scenarios[:10]:
            name_short = sc["case_name"][:45]
            axes_str = str(sc["axes_used"])
            steps_str = str(sc["slice_steps"])
            print(f"  {name_short:>45} | {sc['num_groups']:>4} | {axes_str:>10} | {sc['max_axis']:>6} | {sc['max_ndim']:>8} | {steps_str:>10}")
        if len(boundary_scenarios) > 10:
            print(f"  ... 还有 {len(boundary_scenarios) - 10} 个边界场景未显示")

    # 场景覆盖总结
    print(f"\n  === 场景覆盖总结 ===")
    print(f"  用例间配对场景: {len(cross_scenarios)} 个 (涉及 {len(set(sc['seed'] for sc in cross_scenarios))} 个共享seed)")
    print(f"  用例内一致性场景: {len(intra_scenarios)} 个")
    print(f"  边界场景: {len(boundary_scenarios)} 个")

    # 总结
    print("\n" + "=" * 70)
    print("  覆盖度总结")
    print("=" * 70)

    # 评分
    scores = []

    # 占比达标评分
    ratio_requirements = {"level0": 50, "level1": 30, "level2": 20}
    for level, req_pct in ratio_requirements.items():
        actual = level_dist.get(level, 0)
        actual_pct = actual / report["total_cases"] * 100 if report["total_cases"] else 0
        ok = actual_pct >= req_pct
        scores.append(("占比达标", level, ok, f"{actual_pct:.1f}%/{req_pct}%"))

    # 配对率评分（用例级）
    pairing_ok = report["pairing_rate"] >= 50
    scores.append(("用例级配对率", "overall", pairing_ok, f"{report['pairing_rate']:.1f}%"))

    # 单seed粒度配对率评分
    seed_pairing_ok = report.get("seed_level_pairing_rate", 0) >= 30
    scores.append(("单seed粒度配对率", "overall", seed_pairing_ok,
                   f"{report.get('seed_level_pairing_rate', 0):.1f}%"))

    # slice 长度多样化
    len_ok = report["slice_length_diversity"]["coverage_rate"] >= 100
    scores.append(("slice长度多样化", "overall", len_ok,
                   f"{report['slice_length_diversity']['coverage_rate']:.1f}%"))

    # slice 步长多样化
    step_ok = report["slice_step_diversity"]["coverage_rate"] >= 100
    scores.append(("slice步长多样化", "overall", step_ok,
                   f"{report['slice_step_diversity']['coverage_rate']:.1f}%"))

    # tensor 参与率
    tensor_ok = report["tensor_participation_rate"] > 0
    scores.append(("tensor参与率", "overall", tensor_ok,
                   f"{report['tensor_participation_rate']:.1f}%"))

    # seed 冲突
    seed_ok = (len(range_conflicts) == 0 and len(dtype_conflicts) == 0
               and len(len_conflicts) == 0)
    scores.append(("seed无冲突", "overall", seed_ok,
                   f"range:{len(range_conflicts)} dtype:{len(dtype_conflicts)} len:{len(len_conflicts)}"))

    for cat, scope, ok, detail in scores:
        status = "✓" if ok else "✗"
        print(f"  {status} [{cat}] {scope}: {detail}")

    print("=" * 70)


# ============================================================================
# 配对详情输出（--show-pairs / --export-pairs）
# ============================================================================

def print_pairing_details(report: Dict, csv_path: str):
    """打印用例间配对的完整详情：每个共享 seed 关联的全部用例全名。"""

    cross_scenarios = report.get("cross_case_scenarios", [])

    print()
    print("=" * 90)
    print("  用例间配对详情 (每个共享 (seed, tensor_idx, axis, slice) 关联的全部用例)")
    print(f"  文件: {csv_path}")
    print("=" * 90)

    if not cross_scenarios:
        print("\n  ⚠ 没有检测到用例间配对场景（无被>=2个用例共享的 seed）")
        print("=" * 90)
        return

    # ---- 方式1: 按 seed 逐条列出全部配对用例（含该用例的具体 tensor_idx）----
    print(f"\n  【方式1: 按共享 seed 列出配对用例】")
    print(f"  共 {len(cross_scenarios)} 个配对场景（被>=2个用例共享的 seed）\n")

    for idx, sc in enumerate(cross_scenarios, 1):
        slc = sc["slice"]
        slice_str = f"({slc[0]},{slc[1]},{slc[2]})"
        paired_details = sc.get("paired_details", {})

        print(f"  [{idx:>3}/{len(cross_scenarios)}] seed={sc['seed']}  "
              f"level={sc['level']}  tensor[{sc['tensor_idx']}]  "
              f"axis={sc['axis']}  slice={slice_str}  "
              f"len={sc['slice_len']}  dtype={sc['dtype']}")
        print(f"           配对用例数: {sc['num_paired_cases']}")
        for ci, (cname, details) in enumerate(sorted(paired_details.items()), 1):
            print(f"             ({ci}) {cname}")
        print()

    # ---- 方式2: 按用例反查它参与的所有配对 seed ----
    print(f"  【方式2: 按用例反查参与的所有配对 seed】")

    case_to_seeds: Dict[str, List[Dict]] = defaultdict(list)
    for sc in cross_scenarios:
        paired_details = sc.get("paired_details", {})
        for cname, details in paired_details.items():
            for d in details:
                case_to_seeds[cname].append({
                    "seed": sc["seed"],
                    "tensor_idx": d["tensor_idx"],
                    "axis": d["axis"],
                    "slice": d["slice"],
                    "dtype": d["dtype"],
                    "num_paired_cases": sc["num_paired_cases"],
                })

    # 按参与配对数降序排列
    sorted_cases = sorted(case_to_seeds.items(), key=lambda x: -len(x[1]))

    print(f"  共 {len(sorted_cases)} 个用例参与了用例间配对\n")
    for cname, seed_list in sorted_cases:
        print(f"  {cname}")
        print(f"    参与配对 seed 数: {len(seed_list)}")
        for s in seed_list[:10]:
            slc = s["slice"]
            print(f"      seed={s['seed']:>6}  tensor[{s['tensor_idx']}]  "
                  f"axis={s['axis']}  dtype={s['dtype']}  "
                  f"slice=({slc[0]},{slc[1]},{slc[2]})  "
                  f"配对{s['num_paired_cases']}用例")
        if len(seed_list) > 10:
            print(f"      ... 还有 {len(seed_list) - 10} 个配对 seed 未显示")
        print()

    print("=" * 90)


def export_pairing_details(report: Dict, output_path: str):
    """将用例间配对详情导出为 CSV 文件。"""

    cross_scenarios = report.get("cross_case_scenarios", [])

    import csv as csv_mod
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv_mod.writer(f)
        writer.writerow([
            "seed", "level",
            "tensor_idx", "axis",
            "slice_start", "slice_stop", "slice_step",
            "slice_len", "dtype", "range",
            "num_paired_cases", "paired_case_name", "paired_case_index",
        ])

        for sc in cross_scenarios:
            slc = sc["slice"]
            paired_details = sc.get("paired_details", {})
            for ci, (cname, details) in enumerate(sorted(paired_details.items()), 1):
                for d in details:
                    writer.writerow([
                        sc["seed"], sc["level"],
                        d["tensor_idx"], d["axis"],
                        slc[0], slc[1], slc[2],
                        sc["slice_len"], d["dtype"], sc.get("range", ""),
                        sc["num_paired_cases"], cname, ci,
                    ])

    total_records = sum(
        len(details) for sc in cross_scenarios
        for details in sc.get("paired_details", {}).values()
    )
    print(f"\n  [导出完成] 配对详情已导出至: {output_path}")
    print(f"  共 {len(cross_scenarios)} 个配对场景，{total_records} 条配对记录")


# ============================================================================
# 主入口
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="分析 TTK 框架 Batch/Seq 一致性测试用例 CSV 的覆盖度"
    )
    parser.add_argument("--input-csv", required=True, help="待分析的 batch 一致性 CSV 文件路径")
    parser.add_argument("--base-csv", default=None, help="基础用例 CSV（可选，用于对比覆盖）")
    parser.add_argument(
        "--show-pairs", action="store_true",
        help="打印用例间配对的完整详情（每个共享 seed 关联的全部用例全名 + 按用例反查配对 seed）"
    )
    parser.add_argument(
        "--export-pairs", default=None, metavar="OUTPUT_CSV",
        help="将用例间配对详情导出为 CSV 文件（每个配对用例一行）"
    )
    args = parser.parse_args()

    if not os.path.exists(args.input_csv):
        print(f"[ERROR] 文件不存在: {args.input_csv}")
        sys.exit(1)

    cases = read_csv(args.input_csv)
    base_cases = None
    if args.base_csv and os.path.exists(args.base_csv):
        base_cases = read_base_csv(args.base_csv)

    report = analyze_coverage(cases, base_cases)
    print_report(report, args.input_csv)

    if args.show_pairs:
        print_pairing_details(report, args.input_csv)

    if args.export_pairs:
        export_pairing_details(report, args.export_pairs)


if __name__ == "__main__":
    main()
