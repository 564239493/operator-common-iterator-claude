#!/usr/bin/env python3
"""
非连续 Tensor 用例生成结果通用校验脚本

校验项：
1. 维度一致性：len(view_shape) == len(storage_shape) == len(strides)
2. 无OOB：max_access_index(offset, strides, view_shape) < prod(storage_shape)
3. 指定tensor（--non-contiguous-tensors）必须非连续且非连续轴 ⊆ --target-axes
4. 未指定tensor 必须保持完全连续
5. 统计覆盖的非连续场景类型

用法：
    python scripts/verify_non_contiguous.py <生成的CSV路径> \
        --non-contiguous-tensors 1,2,4,5 --target-axes 0,1

    # 不指定约束时，仅做维度一致性和OOB检查
    python scripts/verify_non_contiguous.py result/xxx_non_contiguous.csv
"""

import argparse
import csv
import ast
import io
import sys
from collections import Counter

# 重定向stdout到UTF-8 buffer，解决Windows GBK编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def parse_nested_tuple(s):
    """解析嵌套tuple字符串，返回 list of list of int"""
    parsed = ast.literal_eval(s)
    result = []
    for item in parsed:
        result.append([int(x) for x in item])
    return result


def find_non_contiguous_axes(view_shape, strides):
    """找出破坏连续性的轴集合（与生成脚本中逻辑一致）

    连续条件：
    - 所有轴：stride != 0（stride=0 表示广播，属于非连续）
    - 最后一轴：strides[-1] == 1
    - 其他轴 i：strides[i] == strides[i+1] * view_shape[i+1]
    """
    n = len(view_shape)
    non_contig = set()
    for i in range(n):
        if strides[i] == 0:
            non_contig.add(i)
        elif i == n - 1:
            if strides[i] != 1:
                non_contig.add(i)
        else:
            if strides[i] != strides[i + 1] * view_shape[i + 1]:
                non_contig.add(i)
    return non_contig


def is_continuous(view_shape, strides, offset):
    """判断tensor是否完全连续"""
    if offset != 0:
        return False
    return len(find_non_contiguous_axes(view_shape, strides)) == 0


def max_access_index(view_shape, strides, offset):
    """计算最大访问索引"""
    return offset + sum((dim - 1) * stride for dim, stride in zip(view_shape, strides))


def prod(lst):
    r = 1
    for x in lst:
        r *= x
    return r


def main():
    parser = argparse.ArgumentParser(description='非连续Tensor用例生成结果通用校验')
    parser.add_argument('csv', help='生成的非连续用例CSV文件路径')
    parser.add_argument('--non-contiguous-tensors', default=None,
                        help='指定哪些tensor索引应做非连续（如 "1,2,4,5"）。'
                             '未指定时跳过连续性约束检查，仅做维度+OOB校验')
    parser.add_argument('--target-axes', default=None,
                        help='指定非连续轴约束（如 "0,1"）。需配合--non-contiguous-tensors使用')
    args = parser.parse_args()

    nc_tensors = None
    if args.non_contiguous_tensors:
        nc_tensors = set(int(x.strip()) for x in args.non_contiguous_tensors.split(','))

    target_axes = None
    if args.target_axes:
        target_axes = set(int(x.strip()) for x in args.target_axes.split(','))

    if nc_tensors is not None and target_axes is None:
        # 不指定target-axes时，仅检查非连续tensor确实非连续，不约束具体轴
        target_axes = None

    cases = []
    with open(args.csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cases.append(row)

    print(f"共读取 {len(cases)} 条用例")
    if nc_tensors is not None:
        print(f"应非连续tensor索引: {sorted(nc_tensors)}")
    if target_axes is not None:
        print(f"目标非连续轴: {sorted(target_axes)}")
    print("=" * 80)

    total_checks = 0
    pass_checks = 0
    fail_details = []
    scene_counter = Counter()
    per_tensor_nc_counter = {} if nc_tensors is not None else None
    if nc_tensors is not None:
        per_tensor_nc_counter = {i: Counter() for i in sorted(nc_tensors)}

    for case in cases:
        view_shapes = parse_nested_tuple(case['tensor_view_shapes'])
        storage_shapes = parse_nested_tuple(case['tensor_stroage_shapes'])
        strides_list = parse_nested_tuple(case['tensor_view_strides'])
        offsets_str = case['tensor_view_offsets'].strip()
        if offsets_str == '()':
            offsets = []
        else:
            offsets = [int(x) for x in
                       offsets_str.strip('()').split(',') if x.strip()]

        name = case['testcase_name']

        for idx in range(len(view_shapes)):
            vs = view_shapes[idx]
            ss = storage_shapes[idx]
            st = strides_list[idx]
            off = offsets[idx] if idx < len(offsets) else 0

            # 维度一致性
            total_checks += 1
            if len(vs) == len(ss) == len(st):
                pass_checks += 1
            else:
                fail_details.append(f"[{name}] tensor{idx} 维度不一致 "
                                    f"view={len(vs)} storage={len(ss)} strides={len(st)}")

            # OOB检查
            total_checks += 1
            max_idx = max_access_index(vs, st, off)
            if max_idx < prod(ss):
                pass_checks += 1
            else:
                fail_details.append(f"[{name}] tensor{idx} OOB: max_idx={max_idx} "
                                    f">= prod(storage)={prod(ss)}")

            if nc_tensors is not None:
                if idx in nc_tensors:
                    # 应非连续tensor：必须非连续且非连续轴 ⊆ target_axes
                    total_checks += 1
                    nc = find_non_contiguous_axes(vs, st)
                    ok_non_contig = len(nc) > 0
                    ok_axes = True
                    if target_axes is not None:
                        ok_axes = nc.issubset(target_axes)
                    if ok_non_contig and ok_axes:
                        pass_checks += 1
                        per_tensor_nc_counter[idx][f"非连续轴={sorted(nc)}"] += 1
                    else:
                        reason = []
                        if not ok_non_contig:
                            reason.append("实际为连续")
                        if not ok_axes:
                            reason.append(f"非连续轴={sorted(nc)} 不满足⊆{sorted(target_axes)}")
                        fail_details.append(f"[{name}] tensor{idx}(应非连续) 约束失败: " +
                                            ", ".join(reason))
                else:
                    # 应连续tensor：必须保持完全连续
                    total_checks += 1
                    if is_continuous(vs, st, off):
                        pass_checks += 1
                    else:
                        fail_details.append(f"[{name}] tensor{idx}(应连续) 实际非连续: "
                                            f"非连续轴={sorted(find_non_contiguous_axes(vs, st))} offset={off}")

        # 统计场景（从testcase_name提取_non_contiguous_后的部分）
        if '_non_contiguous_' in name:
            scene = name.split('_non_contiguous_')[1]
        else:
            scene = 'unknown'
        scene_counter[scene] += 1

    print(f"\n验证结果: {pass_checks}/{total_checks} 通过")
    accuracy = pass_checks / total_checks * 100 if total_checks else 0
    print(f"准确度: {accuracy:.2f}%")

    if fail_details:
        print(f"\n失败明细 ({len(fail_details)} 项):")
        for d in fail_details[:30]:
            print(f"  - {d}")
        if len(fail_details) > 30:
            print(f"  ... 还有 {len(fail_details) - 30} 项")
    else:
        print("[PASS] 所有约束验证通过，无失败项")

    print("\n" + "=" * 80)
    print("覆盖的场景（按testcase_name后缀统计）:")
    for scene, cnt in sorted(scene_counter.items()):
        print(f"  {scene}: {cnt} 条")

    if per_tensor_nc_counter is not None:
        print("\n各应非连续tensor实际非连续轴分布:")
        for idx in sorted(per_tensor_nc_counter.keys()):
            print(f"  tensor{idx}:")
            for axis_set, cnt in sorted(per_tensor_nc_counter[idx].items()):
                print(f"    {axis_set}: {cnt} 次")

    # 返回退出码：全部通过返回0，有失败返回1
    return 0 if not fail_details else 1


if __name__ == "__main__":
    sys.exit(main())
