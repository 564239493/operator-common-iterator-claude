#!/usr/bin/env python3
"""
FA算子 raw_cases 生成脚本
从 pairwise_result.csv + factor_definition.csv 生成 raw_cases.csv

用法:
    python3 generate_raw_cases.py <operator_name> <pict_file> [base_dir] [max_memory_gb]

参数:
    operator_name: 算子名称 (如 npu_flash_attn)
    pict_file: PICT结果文件名 (如 22_pairwise_result.csv 或 33_pairwise_result.csv)
    base_dir: 测试设计根目录 (默认: ./inputs)
    max_memory_gb: 可选，总tensor内存上限(GB)，超限时自动降B/Q_N/KV_N (如 102.4)

输出:
    testcases/{op}_{suffix}_raw_cases.csv (suffix从pict_file自动提取，如22或33)
    testcases/{op}_l0_functional.csv (当suffix=22时复制)
    testcases/{op}_l1_functional.csv (当suffix=33时复制)
"""

import csv
import random
import re
import os
import sys
import math
import ast
import copy
import shutil

random.seed(42)

DTYPE_BYTES_MAP = {
    "FLOAT16": 2, "BFLOAT16": 2, "FLOAT32": 4, "FLOAT64": 8,
    "INT32": 4, "INT64": 8, "INT8": 1, "UINT8": 1, "BOOL": 1,
}

# ⚠️ 通用强制约束：任一 tensor 的 shape 元素数乘积不得超过 2^31
MAX_TENSOR_ELEMENTS = 2_147_483_648  # 2^31

DATARANGE_MAP = {
    "FLOAT16": "[-1, 1]", "BFLOAT16": "[-1, 1]", "FLOAT32": "[-1, 1]",
    "INT32": "[0, 100]", "INT64": "[0, 100]", "INT8": "[0, 1]",
    "UINT8": "[0, 255]", "BOOL": "[0, 1]",
}

# ⚠️ testcase_name 新格式（2026-11，与《用例testcasename规范.txt》统一）：
# {算子名简写}+(Prefill/Decode)+{KV_Dtype}+{quantmode}+{用例级别}+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号
# 用例级别：L0 → network_fuzz，L1 → L1_fuzz
# 示例：QFMLA_Decode_FP8e4m3_Qm1_network_fuzz_256_8_1_2_16384_128_128_BNSD_PABBND_000142
OP_ACRONYMS = {'mla': 'MLA', 'dsa': 'DSA', 'qbsa': 'QBSA', 'kda': 'KDA'}
KV_DTYPE_SHORT = {
    'BFLOAT16': 'BF16', 'FLOAT16': 'FP16', 'FLOAT8_E4M3FN': 'FP8e4m3',
    'HIFLOAT8': 'hifloat8', 'FLOAT4_E2M1': 'FP4e2m1', 'FLOAT32': 'FP32',
}


def op_short_name(op_name):
    """算子名简写：取接口名每个单词首字母大写（npu_ 前缀不计）"""
    name = re.sub(r'^npu_', '', op_name.lower())
    return ''.join(OP_ACRONYMS.get(w, w[:1].upper()) for w in name.split('_') if w)


def build_testcase_name(op_name, level, kv_dtype, quant_mode,
                        B, Q_N, KV_N, Q_S, KV_S, QK_d, V_d,
                        layout_q, layout_kv, mask_mode, index):
    """按统一新格式生成 testcase_name（含 0 格补充用例：高阶特性段记 sup）"""
    parts = [op_short_name(op_name)]
    parts.append('Prefill' if Q_S > 16 else 'Decode')                      # 场景模式
    parts.append(KV_DTYPE_SHORT.get(str(kv_dtype).upper(), str(kv_dtype)))  # KV dtype（简写）
    qm = str(quant_mode).strip()
    parts.append(f'Qm{qm}' if qm and qm != 'N/A' else 'NoQuant')           # quantmode
    parts.append('network_fuzz' if level == 'L0' else 'L1_fuzz')           # 用例级别
    parts.extend([str(B), str(Q_N), str(KV_N), str(Q_S), str(KV_S), str(QK_d), str(V_d)])
    parts.append(layout_q)
    parts.append(str(layout_kv).replace('_', ''))                           # PA_BBND → PABBND
    if str(mask_mode).strip() not in ('', '0'):
        parts.append(f'Mm{mask_mode}')                                      # 高阶特性（Maskmode）
    parts.append(f'{index:06d}')                                            # 6位编号
    return '_'.join(parts)


def parse_special_guide(special_guide_path):
    config = {'typical_prob': 0.4, 'generalization_prob': 0.6, 'dimensions': {}}
    if not os.path.exists(special_guide_path):
        return config
    with open(special_guide_path, 'r', encoding='utf-8') as f:
        content = f.read()
    prob_match = re.search(r'\|\s*默认\s*\|\s*(\d+)%\s*\|\s*(\d+)%\s*\|', content)
    if prob_match:
        config['typical_prob'] = int(prob_match.group(1)) / 100
        config['generalization_prob'] = int(prob_match.group(2)) / 100
    table_pattern = re.findall(r'\|\s*(\w+)\s*\|\s*([^|]+)\s*\|\s*([^|]*)\s*\|', content)
    for dim_name, typical_str, range_str in table_pattern:
        dim_name = dim_name.strip()
        if dim_name in ['规则', '典型值', '泛化范围', '默认']:
            continue
        typical_values = [int(v.strip()) for v in typical_str.split(',') if v.strip().isdigit()]
        range_tuple = None
        if range_str.strip():
            range_matches = re.findall(r'\[\s*(\d+)\s*[,\，]\s*(\d+)\s*[\)\]\）]', range_str.strip())
            if range_matches:
                range_tuple = (int(range_matches[0][0]), int(range_matches[0][1]))
        config['dimensions'][dim_name] = {'typical': typical_values, 'range': range_tuple}
    return config


def parse_factor_definition(csv_path):
    factors = []
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            factors.append({
                'category': row['因子类别'].strip(),
                'name': row['因子名称'].strip(),
                'values': row['因子取值'].strip(),
                'typical': row['典型值'].strip(),
                'range': row['泛化范围'].strip(),
                'constraint': row['约束说明'].strip(),
                'interaction': row['是否参与因子交互'].strip(),
                'dtype': row.get('dtype', 'N/A').strip() if 'dtype' in row else 'N/A',
                'shape': row.get('shape', 'N/A').strip() if 'shape' in row else 'N/A',
            })
    return factors


def parse_interval_typical(typical_str):
    result = {}
    entries = typical_str.split(',')
    current_key = None
    for entry in entries:
        entry = entry.strip()
        if ':' in entry:
            key, val = entry.split(':', 1)
            current_key = key.strip()
            result[current_key] = [int(v.strip()) for v in val.split(',') if v.strip().isdigit()]
        elif current_key and entry.isdigit():
            result[current_key].append(int(entry))
    return result


def parse_interval_range(range_str, interval_names):
    result = {}
    matches = re.findall(r'\[\s*(\d+)\s*[,\，]\s*(\d+)\s*[\)\]\）]', range_str)
    for i, (min_val, max_val) in enumerate(matches):
        if i < len(interval_names):
            result[interval_names[i]] = (int(min_val), int(max_val))
    return result


# 序列长度区间标准取值（来自 FA_special_guide.md 关键因子，7 个区间）
SEQ_INTERVAL_NAMES = ['less16', 'less1024', 'less4096', 'less8192', 'less16K', 'less64K', 'less128K']
# B轴长度区间标准取值
B_INTERVAL_NAMES = ['Bless16', 'Bless32', 'Bless128', 'Bless256']
# GQA区间标准取值
GQA_INTERVAL_NAMES = ['Gless16', 'Gmore16']


def get_dimension_value(typical_values, range_tuple, typical_prob=0.4):
    if random.random() >= typical_prob and range_tuple:
        min_val, max_val = range_tuple
        return random.randint(min_val, max_val - 1)
    elif typical_values:
        return random.choice(typical_values)
    elif range_tuple:
        min_val, max_val = range_tuple
        return random.randint(min_val, max_val - 1)
    return 1


def get_seq_length_from_interval(interval_name, interval_typical_map, interval_range_map, typical_prob=0.4):
    typical_values = interval_typical_map.get(interval_name, [])
    range_tuple = interval_range_map.get(interval_name)
    return get_dimension_value(typical_values, range_tuple, typical_prob)


def get_q_n_from_kv_n(kv_n, max_n=128):
    # 头数倍数关系：Q_N = M × KV_N（M≥2），由 GQA 区间已确定 KV_N
    max_m = max(2, max_n // kv_n)
    m = random.randint(2, max_m)
    return m * kv_n


def get_kv_s(q_s, q_s_kv_s_relation, kv_s_interval, kv_s_typical_map, kv_s_range_map, typical_prob):
    if 'equal' in q_s_kv_s_relation:
        return q_s
    elif 'not_equal' in q_s_kv_s_relation:
        kv_s_base = get_seq_length_from_interval(kv_s_interval, kv_s_typical_map, kv_s_range_map, typical_prob)
        if kv_s_base < q_s:
            kv_s_base = q_s  # ⚠️ Q_S ≤ KV_S：不允许 Q_S > KV_S
        if kv_s_base == q_s:
            kv_s_base = q_s + random.randint(1, max(1, q_s // 10 + 1))  # 仅允许 KV_S 大于 Q_S
        return kv_s_base
    return q_s


def build_shape_str(dim_values_list):
    return "[" + ",".join(str(v) for v in dim_values_list) + "]"


def calc_q_shape(B, Q_N, Q_S, D, layout_q, Q_T=None):
    if Q_T is None:
        Q_T = B * Q_S
    if layout_q == "BNSD":
        return [B, Q_N, Q_S, D]
    elif layout_q == "BSND":
        return [B, Q_S, Q_N, D]
    elif layout_q == "TND":
        return [Q_T, Q_N, D]
    return [B, Q_S, Q_N, D]


def calc_kv_shape(B, KV_N, KV_S, D, layout_kv, block_size, batch_kv_lengths=None, KV_T=None):
    if KV_T is None:
        KV_T = B * KV_S
    if layout_kv == "BNSD":
        return [B, KV_N, KV_S, D]
    elif layout_kv == "BSND":
        return [B, KV_S, KV_N, D]
    elif layout_kv == "TND":
        return [KV_T, KV_N, D]
    elif layout_kv == "PA_BBND":
        if batch_kv_lengths:
            num_blocks = sum(math.ceil(s / block_size) for s in batch_kv_lengths)
        else:
            num_blocks = B * math.ceil(KV_S / block_size)
        return [num_blocks, block_size, KV_N, D]
    elif layout_kv == "PA_BNBD":
        if batch_kv_lengths:
            num_blocks = sum(math.ceil(s / block_size) for s in batch_kv_lengths)
        else:
            num_blocks = B * math.ceil(KV_S / block_size)
        return [num_blocks, KV_N, block_size, D]
    return [B, KV_S, KV_N, D]


def calc_attn_out_shape(B, Q_N, Q_S, D, layout_out, Q_T=None):
    if Q_T is None:
        Q_T = B * Q_S
    if layout_out == "BNSD":
        return [B, Q_N, Q_S, D]
    elif layout_out == "BSND":
        return [B, Q_S, Q_N, D]
    elif layout_out == "TND":
        return [Q_T, Q_N, D]
    return [B, Q_S, Q_N, D]


def calc_softmax_lse_shape(B, Q_N, Q_S, layout_q, return_softmax_lse, Q_T=None):
    if Q_T is None:
        Q_T = B * Q_S
    if return_softmax_lse == "0":
        return [1]
    elif return_softmax_lse == "1":
        if layout_q == "TND":
            return [Q_N, Q_T]
        else:
            return [B, Q_N, Q_S]
    return [1]


def build_seqused_value(B, max_s, equal_len):
    if equal_len == '等长':
        return [max_s] * B
    else:
        values = [random.randint(0, max_s) for _ in range(B)]
        values[random.randint(0, B - 1)] = max_s
        return values


def build_cu_seqlens_value(B, per_batch_lengths):
    values = [0]
    cumsum = 0
    for l in per_batch_lengths:
        cumsum += l
        values.append(cumsum)
    return values


def format_value_list(values):
    if not values:
        return ""
    return "[" + ",".join(str(v) for v in values) + "]"


def get_tensor_dtype(tensor_dtype_factor):
    parts = tensor_dtype_factor.split('_')
    return parts[0].replace('BF16', 'BFLOAT16').replace('FP16', 'FLOAT16')


def calc_max_num_blocks_per_seq(KV_S, block_size):
    return math.ceil(KV_S / block_size) + random.randint(1, max(1, block_size // 16))


def get_block_size_value(layout_kv, typical_values, range_tuple, typical_prob):
    if layout_kv.startswith('PA_'):
        return get_dimension_value(typical_values, range_tuple, typical_prob)
    return 0


def ensure_divisible_by_16(val):
    return ((val + 15) // 16) * 16


def is_tensor_present(row_dict, tensor_name, mandatory_tensors):
    if tensor_name in mandatory_tensors:
        return True
    val = row_dict.get(tensor_name, 'False')
    return str(val) in ('True', '1')


def calc_total_tensor_memory_gb(dim_dict, tensor_configs, layout_q, layout_kv, layout_out,
                                 return_softmax_lse, tensor_dtype, B, Q_N, KV_N, D,
                                 Q_S, KV_S, block_size, batch_q_lengths, batch_kv_lengths):
    dtype_str = get_tensor_dtype(tensor_dtype)
    bpe = DTYPE_BYTES_MAP.get(dtype_str, 2)
    Q_T = sum(batch_q_lengths) if batch_q_lengths else B * Q_S
    KV_T = sum(batch_kv_lengths) if batch_kv_lengths else B * KV_S

    total_bytes = 0
    for tname, tcfg in tensor_configs.items():
        if tcfg['category'] == '必选Tensor' or (tcfg['category'] == '可选Tensor' and tcfg['present']):
            shape = tcfg.get('computed_shape')
            dtype = tcfg.get('computed_dtype', '')
            if shape and dtype:
                bpe_t = DTYPE_BYTES_MAP.get(dtype, 0)
                num_elem = 1
                for d in shape:
                    num_elem *= d
                total_bytes += num_elem * bpe_t
        elif tcfg['category'] == '输出Tensor' or (tcfg['category'] == '可选输出Tensor' and tcfg['present']):
            shape = tcfg.get('computed_shape')
            dtype = tcfg.get('computed_dtype', '')
            if shape and dtype:
                bpe_t = DTYPE_BYTES_MAP.get(dtype, 0)
                num_elem = 1
                for d in shape:
                    num_elem *= d
                total_bytes += num_elem * bpe_t

    return total_bytes / (1024 ** 3)


def adjust_dims_for_memory(B, Q_N, KV_N, D, Q_S, KV_S, block_size, layout_q, layout_kv, layout_out,
                            return_softmax_lse, tensor_dtype, q_equal_len, kv_equal_len,
                            mandatory_tensors, optional_tensor_names, max_gb,
                            B_typical, N_typical, B_range, N_range, typical_prob):
    dtype_str = get_tensor_dtype(tensor_dtype)
    bpe = DTYPE_BYTES_MAP.get(dtype_str, 2)

    def estimate_memory_gb(test_B, test_Q_N, test_KV_N):
        q_bytes = test_B * test_Q_N * Q_S * D * bpe
        k_bytes = test_B * test_KV_N * KV_S * D * bpe
        v_bytes = k_bytes
        attn_bytes = q_bytes
        lse_bytes = 0
        if return_softmax_lse == "1":
            lse_bytes = test_B * test_Q_N * Q_S * 4
        return (q_bytes + k_bytes + v_bytes + attn_bytes + lse_bytes) / (1024 ** 3)

    mem = estimate_memory_gb(B, Q_N, KV_N)
    if mem <= max_gb:
        return B, Q_N, KV_N

    target_ratio = max_gb / mem
    est_B = max(1, int(B * target_ratio * 0.95))

    for new_B in range(min(B, est_B + 3), 0, -1):
        if estimate_memory_gb(new_B, Q_N, KV_N) <= max_gb:
            return new_B, Q_N, KV_N

    valid_kv_n = [v for v in N_typical if v <= KV_N and v >= 1]
    valid_kv_n.sort(reverse=True)
    if not valid_kv_n:
        valid_kv_n = [1]

    for new_kv_n in valid_kv_n:
        valid_q_n = [v for v in N_typical if v % new_kv_n == 0 and v >= new_kv_n and v <= Q_N]
        if not valid_q_n:
            continue
        valid_q_n.sort(reverse=True)
        for new_q_n in valid_q_n:
            if estimate_memory_gb(1, new_q_n, new_kv_n) <= max_gb:
                best_B = 1
                for test_B in range(2, B + 1):
                    if estimate_memory_gb(test_B, new_q_n, new_kv_n) <= max_gb:
                        best_B = test_B
                    else:
                        break
                return best_B, new_q_n, new_kv_n

    min_q_n = max(1, min(N_typical))
    min_kv_n = min_q_n
    for test_B in range(1, B + 1):
        if estimate_memory_gb(test_B, min_q_n, min_kv_n) <= max_gb:
            return test_B, min_q_n, min_kv_n

    return 1, 1, 1


# === 2^31 张量元素数约束（⚠️ 通用强制规则，所有算子必须包含） ===
# 任一 tensor 的 shape 元素数乘积不得超过 2^31（见 raw_cases_rules.md 规则9.5）

def calc_num_blocks_for_limit(batch_seq_lengths, block_size):
    """计算 PA 场景 block 总数：num_blocks = Σ ceil(batch_len / block_size)"""
    if block_size <= 0:
        return 0
    return sum((s + block_size - 1) // block_size for s in batch_seq_lengths)


def max_tensor_elements(B, Q_N, KV_N, D, Q_S, KV_S, block_size, layout_q, layout_kv,
                        batch_q_lengths, batch_kv_lengths, tensor_dtype,
                        return_softmax_lse, output_tensor_names, descale_shape_fn=None):
    """返回 (最大tensor元素数, 超限tensor名称)。
    覆盖必选/可选/输出 Tensor；descale_shape_fn 为算子特有 descale 形状回调（可选）。"""
    Q_T = sum(batch_q_lengths) if batch_q_lengths else B * Q_S
    KV_T = sum(batch_kv_lengths) if batch_kv_lengths else B * KV_S
    max_e, which = 0, ''

    def upd(e, name):
        nonlocal max_e, which
        if e > max_e:
            max_e, which = e, name

    # q / attn_out（同形）
    if layout_q == 'TND':
        q_elems = Q_T * Q_N * D
    elif layout_q == 'BSND':
        q_elems = B * Q_S * Q_N * D
    else:  # BNSD
        q_elems = B * Q_N * Q_S * D
    upd(q_elems, 'q')
    if 'attn_out' in output_tensor_names:
        upd(q_elems, 'attn_out')

    # k / v
    if layout_kv == 'TND':
        kv_elems = KV_T * KV_N * D
    elif layout_kv == 'PA_BNBD':
        nblocks = calc_num_blocks_for_limit(batch_kv_lengths, block_size)
        kv_elems = nblocks * KV_N * block_size * D
    elif layout_kv == 'PA_BBND':
        nblocks = calc_num_blocks_for_limit(batch_kv_lengths, block_size)
        kv_elems = nblocks * block_size * KV_N * D
    elif layout_kv == 'PA_NZ':
        nblocks = calc_num_blocks_for_limit(batch_kv_lengths, block_size)
        kv_elems = nblocks * KV_N * (D // 32) * block_size * 32
    elif layout_kv == 'BSND':
        kv_elems = B * KV_S * KV_N * D
    else:  # BNSD
        kv_elems = B * KV_N * KV_S * D
    upd(kv_elems, 'k')
    upd(kv_elems, 'v')

    # softmax_lse
    if return_softmax_lse == "1" and Q_T > 0:
        upd(Q_N * Q_T, 'softmax_lse')

    # 算子特有 descale 等 tensor
    if descale_shape_fn is not None:
        for name, shape in descale_shape_fn(B, Q_N, KV_N, D, Q_S, KV_S, KV_T).items():
            elems = 1
            for d in shape:
                elems *= d
            upd(elems, name)

    return max_e, which


def adjust_dims_for_tensor_limit(B, Q_N, KV_N, D, Q_S, KV_S, block_size, layout_q,
                                 layout_kv, tensor_dtype, return_softmax_lse,
                                 output_tensor_names, descale_shape_fn=None,
                                 q_eq='等长', kv_eq='等长'):
    """任一 tensor 元素数不得超过 2^31。
    降维优先级：B → Q_N/KV_N → Q_S/KV_S（见 raw_cases_rules.md 规则9.5）。
    使用最坏情况 Q_T=B×Q_S, KV_T=B×KV_S 做确定性检查（避免随机性导致校验不一致）。"""
    rel_equal = (Q_S == KV_S)

    def worst_check(B, Q_N, KV_N, Q_S, KV_S):
        bq = [Q_S] * B
        bk = [KV_S] * B
        return max_tensor_elements(B, Q_N, KV_N, D, Q_S, KV_S, block_size,
                                   layout_q, layout_kv, bq, bk, tensor_dtype,
                                   return_softmax_lse, output_tensor_names,
                                   descale_shape_fn)

    max_e, which = worst_check(B, Q_N, KV_N, Q_S, KV_S)
    if max_e <= MAX_TENSOR_ELEMENTS:
        return B, Q_N, KV_N, Q_S, KV_S

    # 优先级1：降 B
    if B > 1:
        ratio = MAX_TENSOR_ELEMENTS / max_e
        est_B = max(1, int(B * ratio * 0.95))
        for new_B in range(est_B, 0, -1):
            if worst_check(new_B, Q_N, KV_N, Q_S, KV_S)[0] <= MAX_TENSOR_ELEMENTS:
                B = new_B
                max_e, _ = worst_check(B, Q_N, KV_N, Q_S, KV_S)
                break
    if max_e <= MAX_TENSOR_ELEMENTS:
        return B, Q_N, KV_N, Q_S, KV_S

    # 优先级2：降 Q_N/KV_N（保持 GQA 倍数关系 Q_N % KV_N == 0）
    if Q_N > 1:
        best_B = 1
        for new_q_n in range(max(1, Q_N // 2), 0, -1):
            if new_q_n % KV_N != 0:
                continue
            if worst_check(1, new_q_n, KV_N, Q_S, KV_S)[0] <= MAX_TENSOR_ELEMENTS:
                Q_N = new_q_n
                # Q_N 降维后重新搜索最大可行 B
                for try_B in range(2, B + 1):
                    if worst_check(try_B, Q_N, KV_N, Q_S, KV_S)[0] <= MAX_TENSOR_ELEMENTS:
                        best_B = try_B
                    else:
                        break
                B = best_B
                max_e, _ = worst_check(B, Q_N, KV_N, Q_S, KV_S)
                break
    if max_e <= MAX_TENSOR_ELEMENTS:
        return B, Q_N, KV_N, Q_S, KV_S

    # 优先级3：降 Q_S/KV_S（保持 equal 关系）
    if Q_S > 1:
        for new_q_s in range(max(1, Q_S // 2), 0, -1):
            new_kv_s = new_q_s if rel_equal else KV_S
            if worst_check(1, Q_N, KV_N, new_q_s, new_kv_s)[0] <= MAX_TENSOR_ELEMENTS:
                return 1, Q_N, KV_N, new_q_s, new_kv_s

    # 兜底：极度缩小
    Q_S, KV_S = 1, (1 if rel_equal else 1)
    return 1, 1, 1, Q_S, KV_S


def generate_raw_cases(op_name, pict_file, base_dir, max_memory_gb=None):
    design_dir = os.path.join(base_dir, op_name, "tests", "st", "design")
    testcases_dir = os.path.join(base_dir, op_name, "tests", "st", "testcases")

    os.makedirs(testcases_dir, exist_ok=True)

    factor_csv = os.path.join(design_dir, "factor_definition.csv")
    if not os.path.exists(factor_csv):
        print(f"ERROR: factor_definition.csv not found: {factor_csv}")
        sys.exit(1)

    special_guide_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(base_dir)))),
        '.opencode', 'skills', 'fused-op-test-design', 'references', 'FA_special_guide.md'
    )
    guide_config = parse_special_guide(special_guide_path)
    typical_prob = guide_config['typical_prob']

    factors = parse_factor_definition(factor_csv)

    dim_factors = [f for f in factors if f['category'] == '维度' and f['interaction'] == 'no']
    attr_factors_yes = [f for f in factors if f['category'] == '属性' and f['interaction'] == 'yes']
    attr_factors_no = [f for f in factors if f['category'] == '属性' and f['interaction'] == 'no']
    helper_factors = [f for f in factors if f['category'] in ('维度关系', '序列长度区间', 'B轴长度区间', 'GQA区间', '实际序列等长')]

    tensor_factors = [f for f in factors if f['category'] in ('必选Tensor', '可选Tensor', '输出Tensor', '可选输出Tensor')]
    output_tensors = [f for f in tensor_factors if f['category'] in ('输出Tensor', '可选输出Tensor')]
    input_tensors_mandatory = [f for f in tensor_factors if f['category'] == '必选Tensor']
    input_tensors_optional = [f for f in tensor_factors if f['category'] == '可选Tensor']
    input_tensors = input_tensors_mandatory + input_tensors_optional

    mandatory_tensor_names = [f['name'] for f in input_tensors_mandatory]

    seq_value_tensor_keywords = ['前缀和', 'prefix sum', 'cu_seqlens', '累积序列长度', 'seqused',
                                  '实际使用序列长度', 'seqlens', 'actualseqlen', 'actual_seqlen',
                                  '首元素为0', '长度为 B+1', '长度为 B']
    seq_value_tensor_names = ['seqused', 'seqlens', 'cu_seqlens', 'actualseqlen', 'actual_seqlen']

    q_s_interval_factor = next((f for f in factors if f['name'] == 'Q_S_interval'), None)
    kv_s_interval_factor = next((f for f in factors if f['name'] == 'KV_S_interval'), None)
    b_interval_factor = next((f for f in factors if f['name'] == 'B_interval'), None)
    gqa_interval_factor = next((f for f in factors if f['name'] == 'GQA_interval'), None)

    q_s_typical_map = parse_interval_typical(q_s_interval_factor['typical']) if q_s_interval_factor else {}
    kv_s_typical_map = parse_interval_typical(kv_s_interval_factor['typical']) if kv_s_interval_factor else {}
    q_s_range_map = parse_interval_range(q_s_interval_factor['range'], SEQ_INTERVAL_NAMES) if q_s_interval_factor else {}
    kv_s_range_map = parse_interval_range(kv_s_interval_factor['range'], SEQ_INTERVAL_NAMES) if kv_s_interval_factor else {}

    b_typical_map = parse_interval_typical(b_interval_factor['typical']) if b_interval_factor else {}
    b_range_map = parse_interval_range(b_interval_factor['range'], B_INTERVAL_NAMES) if b_interval_factor else {}
    gqa_typical_map = parse_interval_typical(gqa_interval_factor['typical']) if gqa_interval_factor else {}
    gqa_range_map = parse_interval_range(gqa_interval_factor['range'], GQA_INTERVAL_NAMES) if gqa_interval_factor else {}

    # GQA 区间所有典型值的合并列表（内存降维回溯时作为 KV_N 候选）
    gqa_typical_all = sorted({v for vals in gqa_typical_map.values() for v in vals})

    # B/Q_N/KV_N 的典型值/泛化范围（降维回溯用）
    B_factor = next((f for f in factors if f['name'] == 'B'), None)
    N_factor = next((f for f in factors if f['name'] == 'Q_N'), None)
    block_size_factor = next((f for f in factors if f['name'] == 'block_size'), None)

    B_typical = [int(v.strip()) for v in B_factor['typical'].split(',') if v.strip().isdigit()] if B_factor and B_factor['typical'] not in ('参考区间因子', 'N/A') else []
    B_range_match = re.findall(r'\[\s*(\d+)\s*[,\，]\s*(\d+)\s*[\)\]\）]', B_factor['range']) if B_factor and B_factor['range'] not in ('N/A',) else []
    B_range = (int(B_range_match[0][0]), int(B_range_match[0][1])) if B_range_match and len(B_range_match) else None

    N_typical = [int(v.strip()) for v in N_factor['typical'].split(',') if v.strip().isdigit()] if N_factor and N_factor['typical'] not in ('参考区间因子', 'N/A') else []
    N_range_match = re.findall(r'\[\s*(\d+)\s*[,\，]\s*(\d+)\s*[\)\]\）]', N_factor['range']) if N_factor and N_factor['range'] not in ('N/A',) else []
    N_range = (int(N_range_match[0][0]), int(N_range_match[0][1])) if N_range_match and len(N_range_match) else None

    bs_typical = [int(v.strip()) for v in block_size_factor['typical'].split(',') if v.strip().isdigit()] if block_size_factor else [128]
    bs_range = (16, 1024) if block_size_factor else None

    dim_col_names = [f['name'] for f in dim_factors]
    attr_col_names_yes = [f['name'] for f in attr_factors_yes]
    attr_col_names_no = [f['name'] for f in attr_factors_no]
    helper_col_names = [f['name'] for f in helper_factors]

    def build_fieldnames():
        cols = ['testcase_name']
        cols.extend(dim_col_names)
        cols.extend(attr_col_names_yes)
        cols.extend(attr_col_names_no)
        for t in output_tensors:
            # ⚠️ 输出Tensor仅 _shape/_dtype 两列，无 _datarange（冗余）
            cols.extend([f"{t['name']}_shape", f"{t['name']}_dtype"])
        for t in input_tensors:
            cols.extend([f"{t['name']}_shape", f"{t['name']}_dtype", f"{t['name']}_datarange"])
            constraint_lower = t['constraint'].lower()
            needs_value = any(kw.lower() in constraint_lower for kw in seq_value_tensor_keywords) or \
                          any(sn in t['name'] for sn in seq_value_tensor_names)
            if needs_value:
                cols.append(f"{t['name']}_value")
        return cols

    fieldnames = build_fieldnames()

    # 支持 L0_/L1_ 前缀的 PICT 文件名（L0_22_pairwise_result.csv）
    suffix_match = re.match(r'(?:L[01]_)?(\d+)_pairwise_result\.csv', pict_file)
    if not suffix_match:
        print(f"ERROR: cannot extract suffix from pict_file '{pict_file}', expected pattern like 'L1_22_pairwise_result.csv'")
        sys.exit(1)
    suffix = suffix_match.group(1)
    # 用例级别：L0 → L0，L1 → L1_fuzz（testcase_name 新格式）
    level = 'L0' if pict_file.startswith('L0') else 'L1'

    pict_path = os.path.join(design_dir, pict_file)
    if not os.path.exists(pict_path):
        print(f"ERROR: {pict_file} not found: {pict_path}")
        sys.exit(1)

    with open(pict_path, 'r', encoding='utf-8-sig') as f:
        first_line = f.readline().strip()
        delimiter = '\t' if '\t' in first_line else ','
        f.seek(0)
        reader = csv.DictReader(f, delimiter=delimiter)
        pict_rows = list(reader)

    raw_cases_rows = []
    adjusted_count = 0
    tensor_limit_count = 0

    for i, pict_row in enumerate(pict_rows, 1):
        row = {}

        tensor_dtype = pict_row.get('tensor_dtype', 'FP16_FP16_FP16')
        base_dtype = get_tensor_dtype(tensor_dtype)

        layout_q = pict_row.get('layout_q', 'BSND')
        layout_kv = pict_row.get('layout_kv', 'BSND')
        layout_out = pict_row.get('layout_out', 'BSND')
        mask_mode = pict_row.get('mask_mode', '0')
        return_softmax_lse = pict_row.get('return_softmax_lse', '0')
        q_equal_len = pict_row.get('q_seq_equal_len', '等长')
        kv_equal_len = pict_row.get('kv_seq_equal_len', '等长')

        b_interval = pict_row.get('B_interval', 'Bless16')
        gqa_interval = pict_row.get('GQA_interval', 'Gless16')
        q_s_interval = pict_row.get('Q_S_interval', 'less1024')
        kv_s_interval = pict_row.get('KV_S_interval', 'less1024')
        q_s_kv_s_relation = pict_row.get('Q_S_KV_S_relation', 'Q_S_equal_KV_S')

        B = get_seq_length_from_interval(b_interval, b_typical_map, b_range_map, typical_prob)
        KV_N = get_seq_length_from_interval(gqa_interval, gqa_typical_map, gqa_range_map, typical_prob)
        Q_N = get_q_n_from_kv_n(KV_N)
        D = 128
        block_size_val = get_block_size_value(layout_kv, bs_typical, bs_range, typical_prob)
        if block_size_val > 0:
            block_size_val = ensure_divisible_by_16(block_size_val)

        Q_S = get_seq_length_from_interval(q_s_interval, q_s_typical_map, q_s_range_map, typical_prob)
        if 'equal' in q_s_kv_s_relation:
            KV_S = Q_S
        elif 'not_equal' in q_s_kv_s_relation:
            KV_S = get_seq_length_from_interval(kv_s_interval, kv_s_typical_map, kv_s_range_map, typical_prob)
            if KV_S < Q_S:
                KV_S = Q_S  # ⚠️ Q_S ≤ KV_S：不允许 Q_S > KV_S
            if KV_S == Q_S:
                KV_S = Q_S + random.randint(1, max(1, Q_S // 10 + 1))

        if max_memory_gb is not None:
            orig_B, orig_Q_N, orig_KV_N = B, Q_N, KV_N
            B, Q_N, KV_N = adjust_dims_for_memory(
                B, Q_N, KV_N, D, Q_S, KV_S, block_size_val, layout_q, layout_kv, layout_out,
                return_softmax_lse, tensor_dtype, q_equal_len, kv_equal_len,
                mandatory_tensor_names, [f['name'] for f in input_tensors_optional],
                max_memory_gb, B_typical, gqa_typical_all, B_range, N_range, typical_prob
            )
            if (B, Q_N, KV_N) != (orig_B, orig_Q_N, orig_KV_N):
                adjusted_count += 1
                if Q_N != orig_Q_N or KV_N != orig_KV_N:
                    Q_N = get_q_n_from_kv_n(KV_N)

        # ⚠️ 2^31 张量元素数约束（通用强制）：任一 tensor 元素数 ≤ 2^31
        # 见 raw_cases_rules.md 规则9.5；算子适配时可注入 descale_shape_fn 回调
        orig_dims = (B, Q_N, KV_N, Q_S, KV_S)
        B, Q_N, KV_N, Q_S, KV_S = adjust_dims_for_tensor_limit(
            B, Q_N, KV_N, D, Q_S, KV_S, block_size_val, layout_q, layout_kv,
            tensor_dtype, return_softmax_lse,
            output_tensor_names=[t['name'] for t in output_tensors]
        )
        if (B, Q_N, KV_N, Q_S, KV_S) != orig_dims:
            tensor_limit_count += 1

        # ⚠️ testcase_name 统一新格式（2026-11）
        row['testcase_name'] = build_testcase_name(
            op_name, level, base_dtype, pict_row.get('quant_mode', ''),
            B, Q_N, KV_N, Q_S, KV_S, D, D, layout_q, layout_kv, mask_mode, i)
        row['B'] = str(B)
        row['Q_N'] = str(Q_N)
        row['KV_N'] = str(KV_N)
        row['D'] = str(D)
        row['block_size'] = str(block_size_val)
        row['Q_S'] = str(Q_S)
        row['KV_S'] = str(KV_S)

        for af in attr_factors_yes:
            row[af['name']] = pict_row.get(af['name'], '')

        for af in attr_factors_no:
            typical_val = af['typical']
            if af['name'] == 'softmax_scale':
                row[af['name']] = '1.0'
            else:
                row[af['name']] = typical_val

        batch_q_lengths = build_seqused_value(B, Q_S, q_equal_len)
        Q_T = sum(batch_q_lengths)

        batch_kv_lengths = build_seqused_value(B, KV_S, kv_equal_len)
        KV_T = sum(batch_kv_lengths)

        for t in output_tensors:
            tname = t['name']
            constraint = t['constraint']

            if tname == 'attn_out':
                shape = calc_attn_out_shape(B, Q_N, Q_S, D, layout_out, Q_T)
                dtype = base_dtype
            elif tname == 'softmax_lse':
                shape = calc_softmax_lse_shape(B, Q_N, Q_S, layout_q, return_softmax_lse, Q_T)
                dtype = 'FLOAT32'
            else:
                if 'dtype推导：同tensor_dtype' in constraint:
                    dtype = base_dtype
                elif 'dtype推导：固定' in constraint:
                    dtype_match = re.search(r'dtype推导：固定(\w+)', constraint)
                    dtype = dtype_match.group(1) if dtype_match else 'FLOAT32'
                else:
                    dtype = base_dtype
                if 'layout_out=' in constraint or 'layout_q=' in constraint:
                    shape = calc_attn_out_shape(B, Q_N, Q_S, D, layout_out, Q_T)
                else:
                    shape = [1]

            row[f"{tname}_shape"] = build_shape_str(shape) if shape else ""
            row[f"{tname}_dtype"] = dtype
            # ⚠️ 输出Tensor无 _datarange 列（冗余）

        for t in input_tensors:
            tname = t['name']
            constraint = t['constraint']
            shape_template_str = t['shape']
            present = is_tensor_present(pict_row, tname, mandatory_tensor_names)
            constraint_lower = constraint.lower()
            needs_value = any(kw.lower() in constraint_lower for kw in seq_value_tensor_keywords)

            if not present:
                row[f"{tname}_shape"] = ""
                row[f"{tname}_dtype"] = ""
                row[f"{tname}_datarange"] = ""
                if needs_value:
                    row[f"{tname}_value"] = ""
                continue

            if tname in ('q', 'k', 'v'):
                dtype = base_dtype
                if tname == 'q':
                    shape = calc_q_shape(B, Q_N, Q_S, D, layout_q, Q_T)
                else:
                    shape = calc_kv_shape(B, KV_N, KV_S, D, layout_kv, block_size_val,
                                          batch_kv_lengths, KV_T)
            elif tname == 'block_table':
                dtype = 'INT32'
                max_num_blocks = calc_max_num_blocks_per_seq(KV_S, block_size_val)
                shape = [B, max_num_blocks]
            elif tname == 'cu_seqlens_q':
                dtype = 'INT32'
                cu_values = build_cu_seqlens_value(B, batch_q_lengths)
                shape = [B + 1]
                row[f"{tname}_value"] = format_value_list(cu_values)
            elif tname == 'cu_seqlens_kv':
                dtype = 'INT32'
                cu_values = build_cu_seqlens_value(B, batch_kv_lengths)
                shape = [B + 1]
                row[f"{tname}_value"] = format_value_list(cu_values)
            elif tname == 'seqused_q':
                dtype = 'INT32'
                shape = [B]
                row[f"{tname}_value"] = format_value_list(batch_q_lengths)
            elif tname == 'seqused_kv':
                dtype = 'INT32'
                shape = [B]
                row[f"{tname}_value"] = format_value_list(batch_kv_lengths)
            elif tname == 'attn_mask':
                dtype = 'INT8'
                shape = [2048, 2048]
            elif tname == 'sinks':
                dtype = 'FLOAT32'
                row[f"{tname}_shape"] = ""
                row[f"{tname}_dtype"] = ""
                row[f"{tname}_datarange"] = ""
                continue
            elif tname == 'metadata':
                dtype = 'INT32'
                shape = [1024]
            else:
                dtype_from_factor = t['dtype']
                if dtype_from_factor and dtype_from_factor != 'N/A':
                    dtype = dtype_from_factor.split(',')[0]
                else:
                    dtype = 'INT32'
                shape_from_factor = t['shape']
                if shape_from_factor and shape_from_factor != 'N/A':
                    shape = [1024]
                else:
                    shape = [1]

            row[f"{tname}_shape"] = build_shape_str(shape) if shape else ""
            row[f"{tname}_dtype"] = dtype
            row[f"{tname}_datarange"] = DATARANGE_MAP.get(dtype, "[0, 100]")

        raw_cases_rows.append(row)

    output_file = os.path.join(testcases_dir, f"{op_name}_{suffix}_raw_cases.csv")
    with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_cases_rows)

    print(f"Generated {len(raw_cases_rows)} raw cases -> {output_file}")
    if adjusted_count > 0:
        print(f"  (adjusted {adjusted_count} cases for memory constraint <= {max_memory_gb}GB)")
    if tensor_limit_count > 0:
        print(f"  (adjusted {tensor_limit_count} cases for tensor element limit <= 2^31)")

    if suffix == "22":
        shutil.copy2(output_file, os.path.join(testcases_dir, f"{op_name}_l0_functional.csv"))
        print(f"Copied to {op_name}_l0_functional.csv")
    elif suffix == "33":
        shutil.copy2(output_file, os.path.join(testcases_dir, f"{op_name}_l1_functional.csv"))
        print(f"Copied to {op_name}_l1_functional.csv")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    op_name = sys.argv[1]
    pict_file = sys.argv[2]
    base_dir = sys.argv[3] if len(sys.argv) > 3 else "./inputs"
    max_memory_gb = float(sys.argv[4]) if len(sys.argv) > 4 else None

    generate_raw_cases(op_name, pict_file, base_dir, max_memory_gb)
    print("Done!")