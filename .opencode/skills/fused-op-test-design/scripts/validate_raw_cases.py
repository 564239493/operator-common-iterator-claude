#!/usr/bin/env python3
"""
raw_cases 语义准确度校验工具（FA 算子通用）
校验 GQA 倍数关系、B-S 约束、max_seqlen 取值、量化模式约束、PA 完整性等。

用法:
    python3 validate_raw_cases.py <raw_cases.csv> <pairwise_result.csv> [--strict]

参数:
    raw_cases.csv: 生成的 raw_cases 文件路径
    pairwise_result.csv: PICT 输出的 pairwise 结果文件路径（用于读取 GQA_interval 等因子）
    --strict: 启用严格模式（D与quant_mode匹配、HIF8布局检查等算子级约束），默认开启

返回码: 0=通过, 1=有错误
"""
import csv
import sys
import os
import re
import ast


def validate(raw_path, pict_path, strict=True):
    with open(raw_path, encoding='utf-8-sig') as f:
        raw_rows = list(csv.DictReader(f))
    with open(pict_path, encoding='utf-8') as f:
        first_line = f.readline().strip()
        delimiter = '\t' if '\t' in first_line else ','
        f.seek(0)
        pict_rows = list(csv.DictReader(f, delimiter=delimiter))

    if len(raw_rows) != len(pict_rows):
        print(f"WARNING: raw_rows({len(raw_rows)}) != pict_rows({len(pict_rows)})")

    errors = []
    for i, (rr, pr) in enumerate(zip(raw_rows, pict_rows), 1):
        name = rr.get('testcase_name', f'row{i}')

        # ====== 校验项6: 维度列无列表字符串 ======
        for col in ('B', 'Q_N', 'KV_N', 'D', 'Q_S', 'KV_S'):
            if ',' in rr.get(col, ''):
                errors.append(f'[{name}] {col} 列表字符串残留: "{rr[col]}"')

        # ====== 校验项3: max_seqlen 取值语义 ======
        for col in ('max_seqlen_q', 'max_seqlen_kv'):
            v = rr.get(col, '')
            if ',' in v:
                errors.append(f'[{name}] {col} 列表字符串残留: "{v}"')

        # 尝试获取数值
        try:
            q_s = int(rr.get('Q_S', '0'))
            kv_s = int(rr.get('KV_S', '0'))
            b = int(rr.get('B', '0'))
            q_n = int(rr.get('Q_N', '0'))
            kv_n = int(rr.get('KV_N', '0'))
            d = int(rr.get('D', '0'))
            quant_mode = rr.get('quant_mode', '')
            layout_q = rr.get('layout_q', '')
            layout_kv = rr.get('layout_kv', '')
            layout_out = rr.get('layout_out', '')
            block_table_shape = rr.get('block_table_shape', '')
            seqused_kv_shape = rr.get('seqused_kv_shape', '')
            max_seqlen_q = rr.get('max_seqlen_q', '-1')
            max_seqlen_kv = rr.get('max_seqlen_kv', '-1')
        except (ValueError, KeyError) as e:
            errors.append(f'[{name}] 数值解析失败: {e}')
            continue

        # ====== 校验项1: GQA 头数倍数关系 ======
        if kv_n > 0:
            g = q_n / kv_n
            if q_n % kv_n != 0:
                errors.append(f'[{name}] GQA: Q_N({q_n}) % KV_N({kv_n}) != 0')
            if not (0 < g <= 64):
                errors.append(f'[{name}] GQA: Q_N/KV_N={g} 超出 [1,64]')
            if q_n > 256:
                errors.append(f'[{name}] GQA: Q_N({q_n}) > 256')
            if kv_n > 256:
                errors.append(f'[{name}] GQA: KV_N({kv_n}) > 256')

        # ====== 校验项2: B-S 约束 ======
        if q_s >= 65536 or kv_s >= 65536:
            if b > 2:
                errors.append(f'[{name}] B-S(S≥64K): B={b} > 2')
        elif q_s >= 8192 or kv_s >= 8192:
            if b > 16:
                errors.append(f'[{name}] B-S(S≥8K): B={b} > 16')

        # ====== 校验项3: max_seqlen 语义 ======
        if quant_mode == '1' and max_seqlen_q != '-1':
            try:
                if int(max_seqlen_q) < 0:
                    errors.append(f'[{name}] MxFP8: max_seqlen_q({max_seqlen_q}) < 0')
            except ValueError:
                errors.append(f'[{name}] max_seqlen_q 非数字: {max_seqlen_q}')
        elif quant_mode == '0' and max_seqlen_q != '-1':
            errors.append(f'[{name}] HIF8: max_seqlen_q 应为-1，实际={max_seqlen_q}')

        # ====== 校验项4: 量化模式约束 ======
        if strict:
            if quant_mode == '1':
                if d not in (64, 72, 128, 256):
                    errors.append(f'[{name}] MxFP8: D={d} 不在 {64,72,128,256}')
                # D=72 不支持 PA_NZ
                if d == 72 and layout_kv == 'PA_NZ':
                    errors.append(f'[{name}] D=72 + PA_NZ 非法')
                # MxFP8 layout_q/layout_out 必须 TND
                if layout_q != 'TND':
                    errors.append(f'[{name}] MxFP8: layout_q={layout_q} 应为 TND')
                if layout_out != 'TND':
                    errors.append(f'[{name}] MxFP8: layout_out={layout_out} 应为 TND')
            elif quant_mode == '0':
                if d != 128:
                    errors.append(f'[{name}] HIF8: D={d} 应为 128')
                # HIF8 layout 三者相同
                if not (layout_q == layout_kv == layout_out):
                    errors.append(f'[{name}] HIF8: layout不一致 q={layout_q} kv={layout_kv} out={layout_out}')
                # HIF8 不支持 PA
                if layout_kv.startswith('PA_'):
                    errors.append(f'[{name}] HIF8 不支持PA: layout_kv={layout_kv}')

        # ====== 校验项5: PA 模式完整性 ======
        if layout_kv.startswith('PA_'):
            if not block_table_shape:
                errors.append(f'[{name}] PA: block_table 缺失')
            if not seqused_kv_shape:
                errors.append(f'[{name}] PA: seqused_kv 缺失')
        else:
            if block_table_shape:
                errors.append(f'[{name}] 非PA: block_table 不应存在')

        # ====== 校验项8: Q_S ≤ KV_S 约束（通用强制） ======
        try:
            qs_val = int(rr.get('Q_S', '0'))
            kvs_val = int(rr.get('KV_S', '0'))
            if qs_val > kvs_val:
                errors.append(f'[{name}] Q_S({qs_val}) > KV_S({kvs_val})，违反 Q_S ≤ KV_S 约束')
        except (ValueError, KeyError):
            pass  # 不包含 Q_S/KV_S 列的算子跳过此校验

        # ====== 校验项7: 2^31 张量元素数约束（通用强制） ======
        for tensor_name, shape_str in [
            ('q', rr.get('q_shape', '')), ('k', rr.get('k_shape', '')),
            ('v', rr.get('v_shape', '')), ('attn_out', rr.get('attn_out_shape', '')),
            ('softmax_lse', rr.get('softmax_lse_shape', '')),
            ('block_table', rr.get('block_table_shape', '')),
            ('attn_mask', rr.get('attn_mask_shape', '')),
        ]:
            if shape_str:
                try:
                    shape = ast.literal_eval(shape_str)
                    elems = 1
                    for d in shape:
                        elems *= d
                    if elems > 2_147_483_648:
                        errors.append(f'[{name}] {tensor_name} 元素数 {elems} > 2^31')
                except Exception:
                    pass  # 部分 tensor 可能为空字符串，跳过

    if errors:
        print(f'FAIL: {len(errors)} 个语义错误 (共 {len(raw_rows)} 行)')
        for e in errors[:50]:
            print(f'  - {e}')
        if len(errors) > 50:
            print(f'  ... 还有 {len(errors)-50} 个错误')
        return False
    else:
        print(f'PASS: 语义校验通过 ({len(raw_rows)} 行)')
        return True


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    raw_path = sys.argv[1]
    pict_path = sys.argv[2]
    strict = '--strict' in sys.argv or True
    if not os.path.exists(raw_path):
        print(f"ERROR: raw_cases file not found: {raw_path}")
        sys.exit(1)
    if not os.path.exists(pict_path):
        print(f"ERROR: pairwise result file not found: {pict_path}")
        sys.exit(1)
    ok = validate(raw_path, pict_path, strict)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()