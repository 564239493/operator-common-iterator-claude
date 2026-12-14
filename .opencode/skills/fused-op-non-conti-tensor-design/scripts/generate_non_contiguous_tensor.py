#!/usr/bin/env python3
"""
非连续 Tensor 用例生成脚本

从基础用例CSV文件读取tensor_view_shapes，生成包含非连续Tensor参数的CSV用例文件。
支持transpose、broadcast、slice、asstrided四种场景。

支持两种模式：
1. input_output：输入和输出都使用非连续Tensor
2. input_only：仅输入使用非连续Tensor，输出保持连续

CSV输出格式参考：aclnnAdd_l0_test_cases.csv
"""

import argparse
import ast
import csv
import json
import random
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Set, Optional
from datetime import datetime


CSV_HEADERS = [
    "testcase_name",
    "api_name",
    "tensor_view_shapes",
    "tensor_dtypes",
    "scalar_dtypes",
    "tensor_stroage_shapes",
    "tensor_view_offsets",
    "tensor_view_strides",
    "attributes",
    "output_tensor_indexes",
    "precision_tolerances",
    "absolute_precision",
    "input_data_ranges",
    "scalar_data_ranges",
    "tensor_list_distribution"
]


def load_tensor_config_file(config_file: str) -> List[Dict[str, Any]]:
    """
    加载tensor场景配置文件（JSON格式）
    
    Args:
        config_file: JSON配置文件路径
    
    Returns:
        List of tensor configs:
        [
            {
                "tensor_index": 0,
                "scene": "transpose",
                "transpose_axes": [0, 2],
                "storage_shape": [10, 20, 30]
            },
            {
                "tensor_index": 1,
                "scene": "slice",
                "slice_axis": 0,
                "slice_start": 2,
                "slice_step": 3,
                "storage_shape": [100]
            },
            ...
        ]
    
    JSON配置文件格式示例：
    {
        "tensor_configs": [
            {
                "tensor_index": 0,
                "scene": "transpose",
                "transpose_axes": [0, 2],  // 可选，指定转置的轴
                "storage_shape": [10, 20, 30]  // 可选，自定义storage_shape
            },
            {
                "tensor_index": 1,
                "scene": "slice",
                "slice_axis": 0,  // 可选，切分的轴（默认0）
                "slice_start": 2,  // 可选，起始点（默认随机）
                "slice_step": 3,  // 可选，步长（默认随机）
                "storage_shape": [100]  // 可选
            },
            {
                "tensor_index": 2,
                "scene": "asstrided",
                "storage_shape": [50, 60],  // 可选
                "strides": [5, 2]  // 可选
            }
        ]
    }
    """
    if not config_file or not Path(config_file).exists():
        return []
    
    try:
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        return config.get('tensor_configs', [])
    
    except Exception as e:
        print(f"加载配置文件失败: {e}")
        return []


def check_tensor_non_contiguous_support(md_file_path: str, operator_name: str) -> Dict[int, bool]:
    """
    从aclnn接口文档MD文件中检查每个tensor是否支持非连续Tensor
    
    Args:
        md_file_path: aclnn接口文档路径（如 inputs/aclnnAdd/docs/aclnnAdd.md）
        operator_name: 算子名称
    
    Returns:
        Dict[int, bool]: tensor索引 -> 是否支持非连续Tensor
        例如：{0: True, 1: True, 2: True} 表示所有tensor都支持非连续
    
    MD文件中参数表格的"非连续Tensor"列：
    - √ 表示支持
    - × 表示不支持
    - - 表示不适用（如scalar参数）
    """
    support_map = {}
    
    if not md_file_path or not Path(md_file_path).exists():
        return support_map
    
    try:
        with open(md_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        rows = re.findall(r'<tr>.*?</tr>', content, re.DOTALL)
        tensor_index = 0
        
        for row in rows:
            cells = re.findall(r'<td>(.*?)</td>', row)
            
            if len(cells) >= 7:
                non_contiguous_cell = cells[-1].strip()
                
                if non_contiguous_cell in ['√', '×', '-']:
                    if non_contiguous_cell == '√':
                        support_map[tensor_index] = True
                    elif non_contiguous_cell == '×':
                        support_map[tensor_index] = False
                    elif non_contiguous_cell == '-':
                        continue
                    
                    tensor_index += 1
    
    except Exception as e:
        print(f"解析接口文档失败: {e}")
    
    return support_map


def get_default_non_contiguous_support(num_tensors: int, operator_name: str, skip_check: bool = False) -> Dict[int, bool]:
    """
    获取默认的非连续Tensor支持情况
    
    Args:
        num_tensors: tensor数量
        operator_name: 算子名称
        skip_check: 是否跳过预查
            - False（默认）: 保守策略，默认不支持
            - True（跳过检查）: 激进策略，默认支持
    
    Returns:
        Dict[int, bool]: tensor索引 -> 是否支持非连续
    """
    support_map = {}
    for i in range(num_tensors):
        # 保守策略（默认）：不支持
        # 激进策略（skip_check）：支持
        support_map[i] = skip_check
    return support_map


def parse_view_shape(view_shape_str: str) -> List[int]:
    """解析 view_shape 字符串"""
    return [int(x) for x in view_shape_str.split(',')]


def parse_output_tensor_indexes(indexes_str: str) -> Set[int]:
    """
    解析output_tensor_indexes字符串，返回输出tensor的索引集合
    
    例如：
    - "(2,)" -> {2}
    - "(0,)" -> {0}
    - "(1,2,)" -> {1, 2}
    - "()" -> {}
    """
    indexes_str = indexes_str.strip()
    if not indexes_str or indexes_str == "()":
        return set()
    
    indexes_str = indexes_str.replace('(', '').replace(')', '').replace(',', '')
    if not indexes_str:
        return set()
    
    indexes = [int(x.strip()) for x in indexes_str.split(',') if x.strip()]
    return set(indexes)


def format_tuple_shape(shape_list: List[int]) -> str:
    """将shape列表格式化为tuple字符串，如 (2,3,) 或 (1,)"""
    if len(shape_list) == 0:
        return "()"
    return "(" + ",".join(str(x) for x in shape_list) + ",)"


def format_shapes_tuple(shapes: List[List[int]]) -> str:
    """将多个shape格式化为嵌套tuple字符串，如 ((2,3,),(4,5,),)"""
    inner = "(" + ",".join(format_tuple_shape(s) for s in shapes) + ",)"
    return inner


def find_non_contiguous_axes(view_shape: List[int], strides: List[int]) -> Set[int]:
    """
    找出破坏连续性的轴集合
    
    连续条件：
    - 所有轴：stride != 0（stride=0 表示广播，属于非连续）
    - 最后一轴：strides[-1] == 1
    - 其他轴 i：strides[i] == strides[i+1] * view_shape[i+1]
    
    返回不满足条件的轴索引集合
    """
    n = len(view_shape)
    non_contig = set()
    for i in range(n):
        if strides[i] == 0:
            non_contig.add(i)  # 广播轴 stride=0 属于非连续
        elif i == n - 1:
            if strides[i] != 1:
                non_contig.add(i)
        else:
            if strides[i] != strides[i + 1] * view_shape[i + 1]:
                non_contig.add(i)
    return non_contig


def generate_continuous_params(view_shape: List[int]) -> Dict[str, Any]:
    """
    生成连续 Tensor 参数（默认值）
    
    用于基础用例，storage_shape = view_shape，strides为连续
    """
    strides = []
    stride = 1
    for dim in reversed(view_shape):
        strides.insert(0, stride)
        stride *= dim
    
    return {
        "tensor_storage_shape": view_shape,
        "tensor_view_offsets": 0,
        "tensor_view_strides": strides,
    }


def generate_transpose_params(view_shape: List[int], target_axes: Set[int] = None) -> Dict[str, Any]:
    """
    生成 Transpose 场景参数
    
    原理：构造 storage_shape 为 view_shape 转置的 Tensor
    
    注意：
    - transpose场景要求tensor维度必须>=2
    - 如果维度<2，返回None（表示不满足条件）
    - 如果指定了target_axes，优先转置target_axes中的轴，并验证非连续轴⊆target_axes，
      不满足则返回None（触发调用方fallback到asstrided）
    """
    # 检查维度是否满足transpose要求
    if len(view_shape) < 2:
        return None  # 维度<2，不满足transpose条件
    
    if target_axes:
        target_list = sorted([a for a in target_axes if a < len(view_shape)])
        if len(target_list) < 2:
            return None  # 不足2个目标轴，无法转置，返回None触发fallback
        
        # 优先找相邻的目标轴对进行交换
        swap_pair = None
        for k in range(len(target_list) - 1):
            if target_list[k + 1] == target_list[k] + 1:
                swap_pair = (target_list[k], target_list[k + 1])
                break
        
        if swap_pair is None:
            # 没有相邻对，用前两个目标轴
            swap_pair = (target_list[0], target_list[1])
        
        axis1, axis2 = swap_pair
        storage_shape = list(view_shape)
        storage_shape[axis1], storage_shape[axis2] = storage_shape[axis2], storage_shape[axis1]
        perm = list(range(len(view_shape)))
        perm[axis1], perm[axis2] = perm[axis2], perm[axis1]
    else:
        storage_shape = view_shape[::-1]
        perm = list(range(len(view_shape)))[::-1]
    
    storage_strides = []
    stride = 1
    for dim in reversed(storage_shape):
        storage_strides.insert(0, stride)
        stride *= dim
    
    view_strides = [storage_strides[p] for p in perm]
    
    # 如果指定了target_axes，验证非连续轴⊆target_axes
    if target_axes:
        non_contig = find_non_contiguous_axes(view_shape, view_strides)
        if not non_contig.issubset(target_axes):
            return None  # 不满足约束，返回None触发fallback到asstrided
    
    return {
        "tensor_storage_shape": storage_shape,
        "tensor_view_offsets": 0,
        "tensor_view_strides": view_strides,
    }


def generate_transpose_params_with_config(view_shape: List[int], config: Dict[str, Any]) -> Dict[str, Any]:
    """
    生成带配置的 Transpose 场景参数
    
    config参数：
    - transpose_axes: 指定转置的轴，支持以下格式：
      - [0, 2]: 表示转置第0和第2轴（互换位置）
      - "last_two": 自动转置最后两根轴（适用于多维tensor）
      - [0, 1, 2, 3]: 全反转（所有轴互换）
    - storage_shape: 自定义storage_shape（可选）
    
    示例：
    - view_shape=[2,3,4,5], transpose_axes=[0,2] -> storage_shape=[4,3,2,5]
    - view_shape=[2,3,4,5], transpose_axes="last_two" -> storage_shape=[2,3,5,4]
    - view_shape=[2,3,4,5], transpose_axes=[0,1,2,3] -> storage_shape=[5,4,3,2]（全反转）
    
    注意：
    - transpose场景要求tensor维度必须>=2
    - transpose_axes中的轴索引必须在view_shape维度范围内
    - 如果维度<2，返回None（跳过该用例）
    """
    # 检查维度是否满足transpose要求
    if len(view_shape) < 2:
        return None  # 维度<2，不满足transpose条件，跳过用例
    
    transpose_axes = config.get('transpose_axes')
    custom_storage_shape = config.get('storage_shape')
    
    # 处理"last_two"特殊字符串
    if transpose_axes == "last_two":
        transpose_axes = [len(view_shape) - 2, len(view_shape) - 1]
    
    # 验证transpose_axes有效性
    if transpose_axes:
        if isinstance(transpose_axes, str):
            print(f"警告: transpose_axes='{transpose_axes}'不是有效格式，fallback到全转置")
            transpose_axes = None
        else:
            max_axis = max(transpose_axes)
            if max_axis >= len(view_shape):
                print(f"警告: transpose_axes={transpose_axes}超出view_shape维度范围{len(view_shape)}，fallback到全转置")
                transpose_axes = None
    
    if custom_storage_shape:
        storage_shape = list(custom_storage_shape)
    elif transpose_axes:
        storage_shape = list(view_shape)
        axes_to_swap = list(transpose_axes)
        for i in range(len(axes_to_swap) // 2):
            axis1 = axes_to_swap[i]
            axis2 = axes_to_swap[-(i+1)]
            storage_shape[axis1] = view_shape[axis2]
            storage_shape[axis2] = view_shape[axis1]
    else:
        storage_shape = view_shape[::-1]
    
    storage_strides = []
    stride = 1
    for dim in reversed(storage_shape):
        storage_strides.insert(0, stride)
        stride *= dim
    
    perm = []
    if transpose_axes:
        axes_to_swap = list(transpose_axes)
        perm = list(range(len(view_shape)))
        for i in range(len(axes_to_swap) // 2):
            axis1 = axes_to_swap[i]
            axis2 = axes_to_swap[-(i+1)]
            perm[axis1] = axis2
            perm[axis2] = axis1
    else:
        perm = list(range(len(view_shape)))[::-1]
    
    view_strides = [storage_strides[p] for p in perm]
    
    return {
        "tensor_storage_shape": storage_shape,
        "tensor_view_offsets": 0,
        "tensor_view_strides": view_strides,
    }


def generate_broadcast_params(view_shape: List[int], target_axes: Set[int] = None) -> Dict[str, Any]:
    """
    生成 Broadcast 场景参数
    
    原理：strides 全为 0，storage_shape 为 [1]
    
    如果指定了target_axes，只把target_axes中的轴stride设为0，
    其余轴保持正常连续stride，实现"指定轴上的广播非连续"。
    storage_shape中广播轴对应维度为1，非广播轴保持view_shape对应维度。
    """
    if target_axes:
        # 只在target_axes上设stride=0，其余轴保持连续
        strides = []
        stride = 1
        for i in range(len(view_shape) - 1, -1, -1):
            if i in target_axes:
                strides.insert(0, 0)
            else:
                strides.insert(0, stride)
            stride *= view_shape[i]
        
        # storage_shape：广播轴为1，非广播轴保持原维度
        storage_shape = []
        for i in range(len(view_shape)):
            if i in target_axes:
                storage_shape.append(1)
            else:
                storage_shape.append(view_shape[i])
        
        # 如果所有轴都广播，简化为[1]
        if all(s == 1 for s in storage_shape):
            storage_shape = [1]
        
        return {
            "tensor_storage_shape": storage_shape,
            "tensor_view_offsets": 0,
            "tensor_view_strides": strides,
        }
    else:
        return {
            "tensor_storage_shape": [1],
            "tensor_view_offsets": 0,
            "tensor_view_strides": [0] * len(view_shape),
        }


def generate_broadcast_params_with_config(view_shape: List[int], config: Dict[str, Any]) -> Dict[str, Any]:
    """
    生成带配置的 Broadcast 场景参数
    
    config参数：
    - storage_shape: 自定义storage_shape（默认[1]）
    
    注意：
    - broadcast场景所有元素指向同一存储位置
    - strides必须全为0
    - storage_shape通常为[1]，但用户可自定义（如多个元素但strides仍为0）
    """
    custom_storage_shape = config.get('storage_shape')
    
    if custom_storage_shape:
        storage_shape = list(custom_storage_shape)
    else:
        storage_shape = [1]
    
    return {
        "tensor_storage_shape": storage_shape,
        "tensor_view_offsets": 0,
        "tensor_view_strides": [0] * len(view_shape),
    }


def generate_slice_params(view_shape: List[int]) -> List[Dict[str, Any]]:
    """
    生成 Slice 场景参数列表
    
    覆盖场景：
    - 起始点：0 和非0（如 2）
    - 步长：1 和非1（如 2）
    
    返回多个slice场景参数
    """
    if len(view_shape) != 1:
        return []
    
    target_size = view_shape[0]
    max_start = 2
    max_step = 2
    storage_size = max_start + target_size * max_step + 10
    
    scenarios = []
    
    scenarios.append({
        "tensor_storage_shape": [storage_size],
        "tensor_view_offsets": 0,
        "tensor_view_strides": [1],
        "suffix": "slice_s0_step1"
    })
    
    scenarios.append({
        "tensor_storage_shape": [storage_size],
        "tensor_view_offsets": 0,
        "tensor_view_strides": [2],
        "suffix": "slice_s0_step2"
    })
    
    scenarios.append({
        "tensor_storage_shape": [storage_size],
        "tensor_view_offsets": 2,
        "tensor_view_strides": [1],
        "suffix": "slice_s2_step1"
    })
    
    scenarios.append({
        "tensor_storage_shape": [storage_size],
        "tensor_view_offsets": 2,
        "tensor_view_strides": [2],
        "suffix": "slice_s2_step2"
    })
    
    return scenarios


def generate_slice_params_with_config(view_shape: List[int], config: Dict[str, Any]) -> Dict[str, Any]:
    """
    生成带配置的 Slice 场景参数
    
    config参数：
    - slice_axis: 切分的轴（默认0）
    - slice_start: 起始点（默认随机）
    - slice_step: 步长（默认随机）
    - storage_shape: 自定义storage_shape（可选）
    
    注意：
    - slice场景现在支持多维tensor，可以在指定轴进行切分
    - 例如：view_shape=[2,3,4,5], slice_axis=2, slice_start=2, slice_step=2
      表示在第2轴上切片，其他轴保持连续
    - 如果slice_axis超出view_shape维度范围，返回None（表示该用例不满足条件，应舍弃）
    """
    slice_axis = config.get('slice_axis', 0)
    slice_start = config.get('slice_start')
    slice_step = config.get('slice_step')
    custom_storage_shape = config.get('storage_shape')
    
    # 检查slice_axis是否在有效范围内
    if slice_axis >= len(view_shape):
        return None  # 不满足条件，返回None
    
    if slice_start is None:
        slice_start = random.choice([0, 2, 5])
    
    if slice_step is None:
        slice_step = random.choice([1, 2, 3])
    
    storage_shape = list(view_shape)
    
    required_size = slice_start + view_shape[slice_axis] * slice_step
    storage_shape[slice_axis] = required_size + random.randint(5, 20)
    
    if custom_storage_shape:
        custom_storage = list(custom_storage_shape)
        
        if len(custom_storage) == 1 and len(view_shape) > 1:
            storage_shape = [1] * len(view_shape)
            storage_shape[-1] = custom_storage[0]
            
            total_elements = custom_storage[0]
            for i in range(len(view_shape) - 2, -1, -1):
                if total_elements >= view_shape[i] * storage_shape[i + 1]:
                    storage_shape[i] = view_shape[i]
                    total_elements = total_elements // view_shape[i]
                else:
                    storage_shape[i] = total_elements
                    total_elements = 1
            
            required_size_axis = slice_start + view_shape[slice_axis] * slice_step
            if storage_shape[slice_axis] < required_size_axis:
                print(f"警告：storage_shape在第{slice_axis}轴太小，需要至少{required_size_axis}")
                storage_shape[slice_axis] = required_size_axis + 10
        else:
            if len(custom_storage) != len(view_shape):
                print(f"警告：custom_storage_shape维度{len(custom_storage)}与view_shape维度{len(view_shape)}不匹配，使用自动生成")
            else:
                storage_shape = custom_storage
                required_size_axis = slice_start + view_shape[slice_axis] * slice_step
                if storage_shape[slice_axis] < required_size_axis:
                    print(f"警告：storage_shape在第{slice_axis}轴太小，需要至少{required_size_axis}")
                    storage_shape[slice_axis] = required_size_axis + 10
    
    strides = []
    stride = 1
    for i in range(len(storage_shape) - 1, -1, -1):
        strides.insert(0, stride)
        stride *= storage_shape[i]
    
    strides[slice_axis] = strides[slice_axis] * slice_step
    
    offset = 0
    offset += slice_start * strides[slice_axis] // slice_step
    
    return {
        "tensor_storage_shape": storage_shape,
        "tensor_view_offsets": offset,
        "tensor_view_strides": strides,
    }


def generate_asstrided_params(view_shape: List[int], target_axes: Set[int] = None) -> Dict[str, Any]:
    """
    生成 AsStrided 场景参数
    
    原理：随机生成合理的 strides
    
    如果指定了target_axes，只破坏target_axes中的轴的连续性，
    其余轴保持连续stride。生成后验证非连续轴⊆target_axes，不满足则重试。
    """
    max_retries = 20
    strides = []
    
    for attempt in range(max_retries):
        if target_axes:
            # 只在target_axes上破坏连续性，其余轴保持连续
            strides = []
            stride = 1
            for i in range(len(view_shape) - 1, -1, -1):
                if i in target_axes:
                    if i == len(view_shape) - 1:
                        # 最后一轴：连续值=1，用≠1的值使其非连续
                        actual_stride = random.choice([2, 3])
                    else:
                        # 非最后一轴：连续值=stride，用更大的值使其非连续
                        actual_stride = random.randint(stride + 1, stride * 2 + 1)
                    strides.insert(0, actual_stride)
                    stride = actual_stride * view_shape[i]
                else:
                    strides.insert(0, stride)
                    stride *= view_shape[i]
            
            non_contig = find_non_contiguous_axes(view_shape, strides)
            if non_contig.issubset(target_axes):
                break  # 满足约束
            # 不满足则重试
        else:
            strides = []
            stride = 1
            for i in range(len(view_shape) - 1, -1, -1):
                if i == len(view_shape) - 1:
                    strides.insert(0, random.choice([1, 2]))
                else:
                    min_stride = view_shape[i + 1] * strides[0]
                    strides.insert(0, random.randint(min_stride, min_stride * 2))
            break
    
    max_index = sum((dim - 1) * stride for dim, stride in zip(view_shape, strides))
    storage_size = max_index + random.randint(5, 20)
    
    storage_shape = [storage_size]
    if len(view_shape) > 1:
        total_elements = storage_size
        storage_shape = []
        for i in range(len(view_shape)):
            if i == len(view_shape) - 1:
                storage_shape.append(total_elements)
            else:
                max_dim = min(10, total_elements // 2)
                if max_dim >= 2:
                    dim = random.randint(2, max_dim)
                else:
                    dim = total_elements
                storage_shape.append(dim)
                total_elements = total_elements // dim if dim > 0 else total_elements
        
        # 修复OOB bug：整数除法截断可能导致 prod(storage_shape) < storage_size
        actual_prod = 1
        for d in storage_shape:
            actual_prod *= d
        if actual_prod < storage_size:
            storage_shape[-1] += (storage_size - actual_prod)
    
    return {
        "tensor_storage_shape": storage_shape,
        "tensor_view_offsets": 0,
        "tensor_view_strides": strides,
    }


def generate_asstrided_params_with_config(view_shape: List[int], config: Dict[str, Any]) -> Dict[str, Any]:
    """
    生成带配置的 AsStrided 场景参数
    
    config参数：
    - storage_shape: 自定义storage_shape（可选）
    - strides: 自定义strides（可选）
    
    注意：
    - 如果只指定storage_shape，strides会自动生成
    - 如果同时指定storage_shape和strides，需要确保兼容性
    """
    custom_storage_shape = config.get('storage_shape')
    custom_strides = config.get('strides')
    
    if custom_strides:
        strides = list(custom_strides)
    else:
        strides = []
        stride = 1
        for i in range(len(view_shape) - 1, -1, -1):
            if i == len(view_shape) - 1:
                strides.insert(0, random.choice([1, 2]))
            else:
                min_stride = view_shape[i + 1] * strides[0]
                strides.insert(0, random.randint(min_stride, min_stride * 2))
    
    if custom_storage_shape:
        storage_shape = list(custom_storage_shape)
        
        if custom_strides:
            max_index = sum((dim - 1) * stride for dim, stride in zip(view_shape, strides))
            storage_size = 1
            for dim in storage_shape:
                storage_size *= dim
            
            if storage_size < max_index + 1:
                print(f"警告：storage_shape元素数({storage_size})不足以支持strides配置，需要至少{max_index + 1}")
        else:
            pass
    else:
        max_index = sum((dim - 1) * stride for dim, stride in zip(view_shape, strides))
        storage_size = max_index + random.randint(5, 20)
        
        storage_shape = [storage_size]
        if len(view_shape) > 1:
            total_elements = storage_size
            storage_shape = []
            for i in range(len(view_shape)):
                if i == len(view_shape) - 1:
                    storage_shape.append(total_elements)
                else:
                    max_dim = min(10, total_elements // 2)
                    if max_dim >= 2:
                        dim = random.randint(2, max_dim)
                    else:
                        dim = total_elements
                    storage_shape.append(dim)
                    total_elements = total_elements // dim if dim > 0 else total_elements
    
    return {
        "tensor_storage_shape": storage_shape,
        "tensor_view_offsets": 0,
        "tensor_view_strides": strides,
    }


def read_base_cases_from_csv(csv_path: str) -> List[Dict[str, Any]]:
    """从基础用例CSV文件读取完整用例信息"""
    cases = []
    
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cases.append(row)
    
    return cases


def read_base_cases_from_xlsx(xlsx_path: str) -> List[Dict[str, Any]]:
    """从基础用例xlsx文件读取完整用例信息"""
    try:
        import openpyxl
    except ImportError:
        print("错误: 读取xlsx文件需要openpyxl库，请运行 pip install openpyxl")
        return []
    
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active
    
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        wb.close()
        return []
    
    headers = [str(h).strip() if h else '' for h in rows[0]]
    cases = []
    for row in rows[1:]:
        if not row or not row[0]:
            continue
        case = {}
        for i, h in enumerate(headers):
            if i < len(row):
                val = row[i]
                if val is None:
                    val = ''
                case[h] = str(val) if not isinstance(val, str) else val
            else:
                case[h] = ''
        cases.append(case)
    
    wb.close()
    return cases


def read_base_cases(file_path: str) -> List[Dict[str, Any]]:
    """根据文件扩展名自动选择CSV或xlsx读取方式"""
    path = Path(file_path)
    if path.suffix.lower() == '.xlsx':
        return read_base_cases_from_xlsx(file_path)
    else:
        return read_base_cases_from_csv(file_path)


def extract_tensor_shapes_from_row(row: Dict[str, Any]) -> List[List[int]]:
    """从CSV/xlsx行中提取tensor_view_shapes，解析复杂嵌套格式

    支持多种格式：
    - CSV格式：(((),),(1,1,1,2,6,),(1,1,1,2,6,),)
    - xlsx格式：((4, 32, 256), (64, 2, 8, 512, 32), (1,), (1, 64))
    注意：() 代表scalar tensor，解析为 [1]
    """
    shapes_str = row.get('tensor_view_shapes', '')

    if not shapes_str:
        return []

    shapes = []

    # 优先尝试用 ast.literal_eval 解析（最健壮，兼容CSV和xlsx格式）
    try:
        parsed = ast.literal_eval(shapes_str)
        if isinstance(parsed, (tuple, list)):
            for item in parsed:
                if isinstance(item, (tuple, list)):
                    if len(item) == 0:
                        # () → scalar tensor
                        shapes.append([1])
                    elif all(isinstance(x, int) for x in item):
                        # (4, 32, 256) → normal shape
                        shapes.append([int(x) for x in item])
                    else:
                        # ((),) → old CSV scalar format (nested empty tuple)
                        shapes.append([1])
                elif isinstance(item, int):
                    shapes.append([item])
                else:
                    shapes.append([1])
            return shapes
    except (ValueError, SyntaxError):
        pass

    # fallback: 正则解析（兼容旧格式，处理空格和trailing comma）
    # 标准化字符串：去掉所有空格
    normalized = shapes_str.replace(' ', '')

    if normalized.startswith('((') and normalized.endswith(',)'):
        inner_str = normalized[1:-1]
        tensor_patterns = re.findall(r'\(([\d,]*),?\)', inner_str)

        for tensor_str in tensor_patterns:
            tensor_str = tensor_str.strip()
            if tensor_str == '':
                shapes.append([1])
            else:
                parts = tensor_str.split(',')
                dims = []
                for part in parts:
                    part = part.strip()
                    if part:
                        dims.append(int(part))
                shapes.append(dims)
    else:
        pattern = r'\((\d+(?:,\d+)*),?\)'
        matches = re.findall(pattern, normalized)
        for match in matches:
            if match:
                dims = [int(x) for x in match.split(',')]
                shapes.append(dims)

        if '()' in normalized:
            shapes.append([1])

    return shapes


def generate_continuous_params(view_shape: List[int]) -> Dict[str, Any]:
    """
    生成连续 Tensor 参数（默认值）
    
    用于输出tensor保持连续的场景
    storage_shape = view_shape，strides为连续
    """
    strides = []
    stride = 1
    for dim in reversed(view_shape):
        strides.insert(0, stride)
        stride *= dim
    
    return {
        "tensor_storage_shape": view_shape,
        "tensor_view_offsets": 0,
        "tensor_view_strides": strides,
    }


def generate_testcase_name(base_name: str, scene: str, case_number: int) -> str:
    """
    生成非连续用例的testcase_name
    
    格式：{base_name}_non_contiguous_{simple_scene}
    
    例如：
    - aclnnAdds_L0_001 -> aclnnAdds_L0_001_non_contiguous_slice
    - 多tensor不同场景 -> aclnnAdds_L0_001_non_contiguous_asstrided_slice_transpose
      （直接拼接具体场景名，不再加mixed_前缀）
    
    注意：保留原始用例名（包括编号），只在后面加非连续标识和场景名
    """
    # 直接使用场景名，仅对_configured等内部后缀做清理
    if '_' in scene and not scene.startswith('slice_'):
        simple_scene = scene.split('_')[0]  # 去掉_configured等后缀，只保留场景名
    else:
        simple_scene = scene  # slice_s0_step1等保留完整名
    
    return f"{base_name}_non_contiguous_{simple_scene}"


def format_offsets_tuple(offsets: List[int]) -> str:
    """
    格式化offsets为tuple字符串
    
    例如：
    - 一个输入：(0,)
    - 两个输入：(2,2,)
    - 三个输入：(0,2,1,)
    """
    if len(offsets) == 0:
        return "()"
    return "(" + ",".join(str(x) for x in offsets) + ",)"


def generate_non_contiguous_cases(base_case: Dict[str, Any], operator_name: str, case_number: int,
                                    mode: str = 'input_output',
                                    specified_tensor_index: int = None,
                                    specified_scene: str = None,
                                    non_contiguous_support: Dict[int, bool] = None,
                                    tensor_configs: List[Dict[str, Any]] = None,
                                    target_axes: Set[int] = None,
                                    exclude_broadcast: bool = False,
                                    non_contiguous_tensors: Set[int] = None) -> Dict[str, Any]:
    """基于基础用例生成一条非连续Tensor用例
    
    Args:
        base_case: 基础用例CSV行数据
        operator_name: 算子名称
        case_number: 用例编号
        mode: 生成模式
            - 'input_output': 输入和输出都使用非连续Tensor
            - 'input_only': 仅输入使用非连续Tensor，输出保持连续
        specified_tensor_index: 指定tensor索引（例如：1表示第2个tensor使用指定场景）
        specified_scene: 指定场景（例如：slice_s0_step2）
        non_contiguous_support: tensor非连续支持情况（从接口文档预查）
            - {0: True, 1: False, 2: True} 表示tensor0和tensor2支持，tensor1不支持
        tensor_configs: tensor场景配置列表（从JSON文件加载）
            - 优先级最高，如果配置了某个tensor，则使用配置的参数
        target_axes: 指定非连续只发生在哪些轴（如 {0, 1}），None表示不约束
        exclude_broadcast: 是否排除broadcast场景
        non_contiguous_tensors: 指定哪些tensor索引做非连续（如 {1, 2}），其余保持连续。
            None表示不约束（所有支持的tensor都做非连续）
    
    如果指定了tensor_configs，优先使用配置文件中的参数
    如果指定了tensor_index和scene，该tensor使用指定场景，其他tensor根据mode决定
    
    如果tensor不支持非连续（support=False），则强制使用连续参数
    
    支持两种基础用例CSV格式：
    1. 包含tensor_stroage_shapes等字段的CSV（已填充连续参数）
    2. 不包含这些字段的CSV（纯基础用例）
    """
    tensor_view_shapes_str = base_case.get('tensor_view_shapes', '')
    tensor_dtypes = base_case.get('tensor_dtypes', '')
    scalar_dtypes = base_case.get('scalar_dtypes', '')
    attributes = base_case.get('attributes', '')
    output_tensor_indexes_str = base_case.get('output_tensor_indexes', '')
    precision_tolerances = base_case.get('precision_tolerances', '')
    absolute_precision = base_case.get('absolute_precision', '')
    input_data_ranges = base_case.get('input_data_ranges', '')
    scalar_data_ranges = base_case.get('scalar_data_ranges', '')
    tensor_list_distribution = base_case.get('tensor_list_distribution', '')
    
    shapes = extract_tensor_shapes_from_row(base_case)
    
    if not shapes:
        return None
    
    output_indexes = parse_output_tensor_indexes(output_tensor_indexes_str)
    
    if non_contiguous_support is None:
        # 默认保守策略（不支持）
        non_contiguous_support = get_default_non_contiguous_support(len(shapes), operator_name, skip_check=False)
    
    base_testcase_name = base_case.get('testcase_name', f'{operator_name}_L0')
    
    scenes = ['transpose', 'broadcast', 'asstrided']
    if exclude_broadcast:
        scenes.remove('broadcast')
    slice_1d_shapes = [s for s in shapes if len(s) == 1]
    if slice_1d_shapes:
        # 如果指定了target_axes且0不在target_axes中，不使用slice（1D tensor只有axis0）
        if target_axes and 0 not in target_axes:
            pass
        else:
            scenes.extend(['slice_s0_step1', 'slice_s0_step2', 'slice_s2_step1', 'slice_s2_step2'])
    
    storage_shapes = []
    strides_shapes = []
    offsets_list = []
    selected_scenes = []
    
    for idx, shape in enumerate(shapes):
        is_output = idx in output_indexes
        is_specified = specified_tensor_index is not None and idx == specified_tensor_index
        supports_non_contiguous = non_contiguous_support.get(idx, False)
        
        if not supports_non_contiguous:
            params = generate_continuous_params(shape)
            storage_shapes.append(params["tensor_storage_shape"])
            strides_shapes.append(params["tensor_view_strides"])
            offsets_list.append(params["tensor_view_offsets"])
            selected_scenes.append('continuous_forced')
            continue
        
        # 如果指定了non_contiguous_tensors，不在列表中的tensor强制连续
        if non_contiguous_tensors is not None and idx not in non_contiguous_tensors:
            params = generate_continuous_params(shape)
            storage_shapes.append(params["tensor_storage_shape"])
            strides_shapes.append(params["tensor_view_strides"])
            offsets_list.append(params["tensor_view_offsets"])
            selected_scenes.append('continuous_excluded')
            continue
        
        # 检查tensor_configs配置（优先级最高）
        tensor_config = None
        if tensor_configs:
            for config in tensor_configs:
                if config.get('tensor_index') == idx:
                    tensor_config = config
                    break
        
        # 如果有配置文件，优先使用配置
        if tensor_config:
            scene = tensor_config.get('scene', 'asstrided')
            selected_scenes.append(f'{scene}_configured')
            
            if scene == 'transpose':
                params = generate_transpose_params_with_config(shape, tensor_config)
                # transpose场景可能返回None（维度<2），直接跳过该用例
                if params is None:
                    return None
            elif scene == 'slice':
                params = generate_slice_params_with_config(shape, tensor_config)
                # slice场景可能返回None（不满足条件），直接跳过该用例
                if params is None:
                    return None
            elif scene == 'broadcast':
                params = generate_broadcast_params_with_config(shape, tensor_config)
            else:  # asstrided or other
                params = generate_asstrided_params_with_config(shape, tensor_config)
            
            storage_shapes.append(params["tensor_storage_shape"])
            strides_shapes.append(params["tensor_view_strides"])
            offsets_list.append(params["tensor_view_offsets"])
            continue
        
        if is_specified and specified_scene:
            tensor_scene = specified_scene
            selected_scenes.append(tensor_scene)
            
            if tensor_scene == 'transpose':
                params = generate_transpose_params(shape, target_axes)
                # transpose场景可能返回None（维度<2或target_axes约束不满足），跳过该用例
                if params is None:
                    return None
                storage_shapes.append(params["tensor_storage_shape"])
                strides_shapes.append(params["tensor_view_strides"])
                offsets_list.append(0)
            
            elif tensor_scene == 'broadcast':
                params = generate_broadcast_params(shape, target_axes)
                storage_shapes.append(params["tensor_storage_shape"])
                strides_shapes.append(params["tensor_view_strides"])
                offsets_list.append(0)
            
            elif tensor_scene.startswith('slice'):
                if len(shape) == 1:
                    slice_params_list = generate_slice_params(shape)
                    slice_params = None
                    for sp in slice_params_list:
                        if sp['suffix'] == tensor_scene:
                            slice_params = sp
                            break
                    
                    if slice_params:
                        storage_shapes.append(slice_params["tensor_storage_shape"])
                        strides_shapes.append(slice_params["tensor_view_strides"])
                        offsets_list.append(slice_params["tensor_view_offsets"])
                    else:
                        params = generate_asstrided_params(shape, target_axes)
                        storage_shapes.append(params["tensor_storage_shape"])
                        strides_shapes.append(params["tensor_view_strides"])
                        offsets_list.append(0)
                else:
                    # slice仅支持1D tensor，多维tensor fallback到asstrided
                    params = generate_asstrided_params(shape, target_axes)
                    storage_shapes.append(params["tensor_storage_shape"])
                    strides_shapes.append(params["tensor_view_strides"])
                    offsets_list.append(0)
                    selected_scenes[-1] = 'asstrided'  # 更新场景为asstrided
            
            else:  # asstrided
                params = generate_asstrided_params(shape, target_axes)
                storage_shapes.append(params["tensor_storage_shape"])
                strides_shapes.append(params["tensor_view_strides"])
                offsets_list.append(0)
        
        elif is_output and mode == 'input_only':
            params = generate_continuous_params(shape)
            storage_shapes.append(params["tensor_storage_shape"])
            strides_shapes.append(params["tensor_view_strides"])
            offsets_list.append(params["tensor_view_offsets"])
            selected_scenes.append('continuous')
        
        else:
            tensor_scene = random.choice(scenes)
            selected_scenes.append(tensor_scene)
            
            if tensor_scene == 'transpose':
                params = generate_transpose_params(shape, target_axes)
                # transpose场景可能返回None（维度<2或target_axes约束不满足），自动fallback到asstrided
                if params is None:
                    params = generate_asstrided_params(shape, target_axes)
                    selected_scenes[-1] = 'asstrided'  # 更新场景为asstrided
                storage_shapes.append(params["tensor_storage_shape"])
                strides_shapes.append(params["tensor_view_strides"])
                offsets_list.append(0)
            
            elif tensor_scene == 'broadcast':
                params = generate_broadcast_params(shape, target_axes)
                storage_shapes.append(params["tensor_storage_shape"])
                strides_shapes.append(params["tensor_view_strides"])
                offsets_list.append(0)
            
            elif tensor_scene.startswith('slice'):
                if len(shape) == 1:
                    slice_params_list = generate_slice_params(shape)
                    slice_params = None
                    for sp in slice_params_list:
                        if sp['suffix'] == tensor_scene:
                            slice_params = sp
                            break
                    
                    if slice_params:
                        storage_shapes.append(slice_params["tensor_storage_shape"])
                        strides_shapes.append(slice_params["tensor_view_strides"])
                        offsets_list.append(slice_params["tensor_view_offsets"])
                    else:
                        params = generate_asstrided_params(shape, target_axes)
                        storage_shapes.append(params["tensor_storage_shape"])
                        strides_shapes.append(params["tensor_view_strides"])
                        offsets_list.append(0)
                else:
                    params = generate_asstrided_params(shape, target_axes)
                    storage_shapes.append(params["tensor_storage_shape"])
                    strides_shapes.append(params["tensor_view_strides"])
                    offsets_list.append(0)
            
            else:  # asstrided
                params = generate_asstrided_params(shape, target_axes)
                storage_shapes.append(params["tensor_storage_shape"])
                strides_shapes.append(params["tensor_view_strides"])
                offsets_list.append(0)
    
    non_output_scenes = [s for s in selected_scenes if s not in ['continuous', 'continuous_forced', 'continuous_excluded']]
    unique_scenes = set(non_output_scenes)
    
    # scene_suffix生成：直接拼接具体非连续场景名（多tensor不同场景时按字母序拼接）
    if specified_tensor_index is not None and specified_scene:
        scene_suffix = specified_scene  # 直接使用场景名
    elif len(unique_scenes) == 1:
        scene_suffix = non_output_scenes[0].split('_')[0]  # 去掉_configured等后缀，只保留场景名
    elif len(unique_scenes) > 1:
        # 多tensor不同场景：按字母序拼接实际场景名，如 asstrided_broadcast
        scene_names = sorted(set(s.split('_')[0] for s in non_output_scenes))
        scene_suffix = '_'.join(scene_names)
    else:
        scene_suffix = 'continuous'
    
    # 不再添加input_only/tensor{index}等额外后缀，保持简洁
    
    testcase_name = generate_testcase_name(base_testcase_name, scene_suffix, case_number)
    
    return {
        "testcase_name": testcase_name,
        "api_name": operator_name,
        "tensor_view_shapes": tensor_view_shapes_str,
        "tensor_dtypes": tensor_dtypes,
        "scalar_dtypes": scalar_dtypes,
        "tensor_stroage_shapes": format_shapes_tuple(storage_shapes),
        "tensor_view_offsets": format_offsets_tuple(offsets_list),
        "tensor_view_strides": format_shapes_tuple(strides_shapes),
        "attributes": attributes,
        "output_tensor_indexes": output_tensor_indexes_str,
        "precision_tolerances": precision_tolerances,
        "absolute_precision": absolute_precision,
        "input_data_ranges": input_data_ranges,
        "scalar_data_ranges": scalar_data_ranges,
        "tensor_list_distribution": tensor_list_distribution,
    }


def save_csv(cases: List[Dict[str, Any]], output_path: Path):
    """保存CSV文件"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        writer.writeheader()
        writer.writerows(cases)


def main():
    parser = argparse.ArgumentParser(description='生成非连续 Tensor 用例CSV文件')
    
    parser.add_argument('--csv', required=True, help='基础用例文件路径（CSV或xlsx格式，来自ascendc-st-design生成）')
    parser.add_argument('--operator-name', required=True, help='算子名称')
    parser.add_argument('--output', required=False, help='输出CSV文件路径')
    parser.add_argument('--output-dir', default='result', help='输出目录')
    parser.add_argument('--mode', default='input_output',
                        choices=['input_output', 'input_only'],
                        help='生成模式：input_output（输入输出都非连续），input_only（仅输入非连续）')
    parser.add_argument('--tensor-index', type=int, default=None,
                        help='指定tensor索引（例如：1表示第2个tensor使用指定场景）')
    parser.add_argument('--specified-scene', default=None,
                        choices=['transpose', 'broadcast', 'slice_s0_step1', 'slice_s0_step2', 
                                 'slice_s2_step1', 'slice_s2_step2', 'asstrided'],
                        help='指定场景（需配合--tensor-index使用）')
    parser.add_argument('--tensor-config-file', default=None,
                        help='Tensor场景配置文件（JSON格式），支持细粒度配置每个tensor的场景参数')
    parser.add_argument('--md-file', default=None,
                        help='aclnn接口文档路径（如 inputs/aclnnAdd/docs/aclnnAdd.md）')
    parser.add_argument('--skip-support-check', action='store_true',
                        help='跳过非连续支持预查（默认会检查接口文档）')
    parser.add_argument('--target-axes', default=None,
                        help='指定非连续只发生在哪些轴，如 "0,1"。设置后：'
                             'broadcast把目标轴stride设为0其余轴保持连续；'
                             'asstrided保证非连续轴∈target_axes；'
                             'transpose优先转目标轴；slice_axis∈target_axes。'
                             '未指定时保持原行为（随机从transpose/broadcast/asstrided/slice中选）')
    parser.add_argument('--exclude-broadcast', action='store_true',
                        help='排除broadcast场景（场景池不含broadcast）。'
                             '与--target-axes搭配时确保只生成指定轴的间隔式非连续')
    parser.add_argument('--non-contiguous-tensors', default=None,
                        help='指定哪些tensor索引做非连续，如 "1,2"。未指定的tensor保持连续。'
                             '适用于只需部分tensor（如KV cache）做非连续的场景。'
                             '未指定时所有支持的tensor都做非连续')
    
    args = parser.parse_args()
    
    # 解析target_axes参数
    target_axes = None
    if args.target_axes:
        try:
            target_axes = set(int(x.strip()) for x in args.target_axes.split(','))
            print(f"目标非连续轴: {sorted(target_axes)}")
        except ValueError:
            print("错误: --target-axes 格式不正确，应为逗号分隔的整数，如 '0,1'")
            return
    
    if args.exclude_broadcast:
        print("已排除broadcast场景")
    
    # 解析non_contiguous_tensors参数
    non_contiguous_tensors = None
    if args.non_contiguous_tensors:
        try:
            non_contiguous_tensors = set(int(x.strip()) for x in args.non_contiguous_tensors.split(','))
            print(f"指定非连续tensor索引: {sorted(non_contiguous_tensors)}")
        except ValueError:
            print("错误: --non-contiguous-tensors 格式不正确，应为逗号分隔的整数，如 '1,2'")
            return
    
    if args.tensor_index is not None and args.specified_scene is None:
        print("错误: 指定了--tensor-index但未指定--specified-scene")
        return
    
    if args.tensor_index is None and args.specified_scene is not None:
        print("错误: 指定了--specified-scene但未指定--tensor-index")
        return
    
    if args.tensor_config_file and (args.tensor_index is not None or args.specified_scene is not None):
        print("警告: --tensor-config-file和--tensor-index/--specified-scene同时使用，优先使用配置文件")
    
    tensor_configs = []
    if args.tensor_config_file:
        tensor_configs = load_tensor_config_file(args.tensor_config_file)
        if tensor_configs:
            print(f"加载Tensor配置文件: {args.tensor_config_file}")
            print(f"配置数量: {len(tensor_configs)}")
            for config in tensor_configs:
                tensor_idx = config.get('tensor_index')
                scene = config.get('scene')
                print(f"  - tensor{tensor_idx}: {scene}")
        else:
            print(f"警告: 配置文件为空或加载失败，将使用默认生成逻辑")
    
    base_cases = read_base_cases(args.csv)
    
    if not base_cases:
        print("错误: 基础用例CSV文件为空")
        return
    
    non_contiguous_support = {}
    
    if not args.skip_support_check:
        if args.md_file:
            md_path = args.md_file
        else:
            csv_path = Path(args.csv)
            possible_md_paths = [
                csv_path.parent.parent / 'docs' / f'{args.operator_name}.md',
                csv_path.parent.parent.parent / 'docs' / f'{args.operator_name}.md',
            ]
            
            md_path = None
            for path in possible_md_paths:
                if path.exists():
                    md_path = str(path)
                    break
        
        if md_path:
            non_contiguous_support = check_tensor_non_contiguous_support(md_path, args.operator_name)
            print(f"预查接口文档: {md_path}")
            
            if non_contiguous_support:
                print(f"非连续Tensor支持情况:")
                for idx, support in non_contiguous_support.items():
                    status = "[Y] 支持" if support else "[N] 不支持"
                    print(f"  - tensor{idx}: {status}")
            else:
                print("警告: 未能从接口文档解析非连续支持情况（文档中未明确描述）")
                print("默认策略: 所有tensor不支持非连续")
                print("建议: 检查接口文档是否有'非连续Tensor'列，或使用 --skip-support-check 跳过检查")
        else:
            print(f"警告: 未找到接口文档")
            print(f"默认策略: 所有tensor不支持非连续")
            print(f"建议: 使用 --md-file 参数指定接口文档路径，或使用 --skip-support-check 跳过检查")
    
    first_case = base_cases[0]
    shapes = extract_tensor_shapes_from_row(first_case)
    
    if not non_contiguous_support and not args.skip_support_check:
        # 不跳过预查：使用保守策略（默认不支持）
        non_contiguous_support = get_default_non_contiguous_support(len(shapes), args.operator_name, skip_check=False)
    elif args.skip_support_check:
        # 跳过预查：使用激进策略（默认支持）
        non_contiguous_support = get_default_non_contiguous_support(len(shapes), args.operator_name, skip_check=True)
    
    output_indexes_str = first_case.get('output_tensor_indexes', '')
    output_indexes = parse_output_tensor_indexes(output_indexes_str)
    
    input_tensors = [idx for idx in range(len(shapes)) if idx not in output_indexes]
    unsupported_inputs = [idx for idx in input_tensors if not non_contiguous_support.get(idx, False)]
    
    if unsupported_inputs:
        print(f"以下输入tensor不支持非连续:")
        for idx in unsupported_inputs:
            print(f"  - tensor{idx} (第{idx+1}个参数)")
        print(f"这些tensor将使用连续参数（不生成非连续场景）")
    
    all_inputs_unsupported = all(not non_contiguous_support.get(idx, False) for idx in input_tensors)
    
    if all_inputs_unsupported and input_tensors:
        print("\n" + "="*60)
        print("错误: 该接口的所有输入tensor都不支持非连续Tensor")
        print("="*60)
        print(f"接口名称: {args.operator_name}")
        print(f"不支持非连续的输入tensor: {[f'tensor{idx}' for idx in input_tensors]}")
        print(f"建议: 该接口无需生成非连续用例，或检查接口文档是否有误")
        print("="*60)
        return
    
    if args.tensor_index is not None:
        if not non_contiguous_support.get(args.tensor_index, False):
            print(f"\n错误: tensor{args.tensor_index} 不支持非连续Tensor")
            print(f"无法为该tensor生成指定的非连续场景: {args.specified_scene}")
            print(f"建议: 选择其他支持非连续的tensor，或使用连续参数")
            return
    
    for config in tensor_configs:
        tensor_idx = config.get('tensor_index')
        if tensor_idx is not None:
            if not non_contiguous_support.get(tensor_idx, False):
                print(f"\n错误: tensor{tensor_idx} 不支持非连续Tensor")
                print(f"配置场景: {config.get('scene')}")
                print(f"建议: 选择其他支持非连续的tensor，或修改配置文件")
                return
    
    all_non_contiguous_cases = []
    case_number = 1
    skipped_cases = 0
    
    for base_case in base_cases:
        non_contiguous_case = generate_non_contiguous_cases(
            base_case, args.operator_name, case_number,
            args.mode, args.tensor_index, args.specified_scene,
            non_contiguous_support, tensor_configs,
            target_axes, args.exclude_broadcast, non_contiguous_tensors
        )
        
        if non_contiguous_case:
            all_non_contiguous_cases.append(non_contiguous_case)
            case_number += 1
        else:
            skipped_cases += 1
    
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = Path(args.output_dir) / f"{args.operator_name}_non_contiguous_test_cases.csv"
    
    save_csv(all_non_contiguous_cases, output_path)
    
    mode_desc = f"生成模式: {args.mode}"
    if args.tensor_index is not None:
        mode_desc += f", 指定tensor{args.tensor_index}使用{args.specified_scene}场景"
    elif args.tensor_config_file:
        mode_desc += f", 使用配置文件"
    
    if target_axes:
        mode_desc += f", 目标非连续轴: {sorted(target_axes)}"
    if args.exclude_broadcast:
        mode_desc += f", 已排除broadcast"
    if non_contiguous_tensors:
        mode_desc += f", 指定非连续tensor: {sorted(non_contiguous_tensors)}"
    
    num_non_contiguous = sum(1 for idx in input_tensors if non_contiguous_support.get(idx, False))
    print(f"\n生成 {len(all_non_contiguous_cases)} 条非连续Tensor用例")
    if skipped_cases > 0:
        print(f"跳过 {skipped_cases} 条不满足条件的用例")
    print(mode_desc)
    print(f"支持非连续的输入tensor数量: {num_non_contiguous}/{len(input_tensors)}")
    print(f"输出文件: {output_path}")


if __name__ == "__main__":
    main()