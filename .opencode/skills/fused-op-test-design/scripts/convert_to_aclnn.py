#!/usr/bin/env python3
"""
通用 raw_cases 转 ACLNN CSV 脚本
从 factor_definition.csv 读取 Tensor 顺序，将 raw_cases 转换为 ACLNN 模式 CSV

用法:
    python3 convert_to_aclnn.py <operator_name> [base_dir]

参数:
    operator_name: 算子名称 (如 npu_sparse_flash_attention)
    base_dir: 测试设计根目录 (默认: ./inputs/{operator_name}/tests/st)

输出:
    testcases/{op}_l0_functional_aclnn.csv
    testcases/{op}_l1_feature_aclnn.csv
"""
import csv
import os
import sys
import re

DTYPE_MAP = {
    "BFLOAT16": "bfloat16", "FLOAT16": "float16", "FLOAT32": "float32",
    "FLOAT64": "float64", "INT32": "int32", "INT64": "int64",
    "INT8": "int8", "UINT8": "uint8", "BOOL": "bool",
}

def parse_shape(s):
    """解析 "[B,S,N,D]" 为 "(B,S,N,D)"，空值返回 None"""
    s = s.strip().strip('"').strip("'")
    if not s or s == '""':
        return None
    return "(" + s.strip("[]") + ")"

def parse_datarange(s):
    """解析 "[-1, 1]" 为 "(-1, 1)"，空值返回 None"""
    s = s.strip().strip('"').strip("'")
    if not s or s == '""':
        return None
    inner = s.strip("[]")
    parts = [x.strip() for x in inner.split(",")]
    if len(parts) == 2:
        return f"({parts[0]}, {parts[1]})"
    return None

def parse_tensor_order(factor_csv):
    """从 factor_definition.csv 解析 Tensor 顺序 (必选→可选→输出)"""
    tensors = []
    with open(factor_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cat = row['因子类别'].strip()
            if cat in ('必选Tensor', '可选Tensor', '输出Tensor', '可选输出Tensor'):
                tensors.append({
                    'name': row['因子名称'].strip(),
                    'category': cat,
                    'shape': row.get('shape', '').strip(),
                    'dtype': row.get('dtype', '').strip(),
                })
    
    # 按 必选Tensor → 可选Tensor → 输出Tensor/可选输出Tensor 排序
    cat_order = {'必选Tensor': 0, '可选Tensor': 1, '输出Tensor': 2, '可选输出Tensor': 2}
    tensors.sort(key=lambda t: cat_order.get(t['category'], 99))
    return tensors

def convert_raw_to_aclnn(op_name, base_dir):
    """转换 raw_cases 为 ACLNN CSV"""
    design_dir = os.path.join(base_dir, op_name, "tests", "st")
    factor_csv_l1 = os.path.join(design_dir, "design", "L1_factor_definition.csv")
    factor_csv_l0 = os.path.join(design_dir, "design", "L0_factor_definition.csv")
    factor_csv = factor_csv_l1 if os.path.exists(factor_csv_l1) else factor_csv_l0
    testcases_dir = os.path.join(design_dir, "testcases")
    
    if not os.path.exists(factor_csv):
        print(f"ERROR: factor definition CSV not found: {factor_csv}")
        sys.exit(1)
    
    # 解析 Tensor 顺序
    tensors = parse_tensor_order(factor_csv)
    if not tensors:
        print("ERROR: No tensors found in factor_definition.csv")
        sys.exit(1)
    
    print(f"Tensor order ({len(tensors)}):")
    for t in tensors:
        print(f"  {t['category']}: {t['name']}")
    
    api_name = op_name
    
    for suffix, level, raw_file in [("22", "L0", f"L0_{op_name}_22_raw_cases.csv"), 
                             ("22", "L1", f"L1_{op_name}_22_raw_cases.csv"),
                             ("33", "L1", f"L1_{op_name}_33_raw_cases.csv")]:
        raw_path = os.path.join(testcases_dir, raw_file)
        if not os.path.exists(raw_path):
            print(f"SKIP: {raw_file} not found")
            continue
        
        with open(raw_path, 'r', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        
        aclnn_rows = []
        for i, row in enumerate(rows, 1):
            tc_name = f"aclnn_{op_name}_{level}_{i}"
            
            # 提取所有 Tensor 的 shape/dtype/datarange
            shapes = []
            dtypes = []
            ranges = []
            
            for t in tensors:
                tname = t['name']
                s_raw = row.get(f"{tname}_shape", "").strip()
                d_raw = row.get(f"{tname}_dtype", "").strip()
                r_raw = row.get(f"{tname}_datarange", "").strip()
                
                s = parse_shape(s_raw)
                d = DTYPE_MAP.get(d_raw, d_raw.lower()) if d_raw else None
                r = parse_datarange(r_raw)
                
                # 如果 shape 为空，全部置为 None
                if not s:
                    shapes.append("None")
                    dtypes.append("None")
                    ranges.append("None")
                else:
                    shapes.append(s)
                    dtypes.append(f"'{d}'" if d else "None")
                    ranges.append(r if r else "None")
            
            # 区分输入和输出 Tensor
            input_tensors = [t for t in tensors if t['category'] in ('必选Tensor', '可选Tensor')]
            output_tensors = [t for t in tensors if t['category'] in ('输出Tensor', '可选输出Tensor')]
            
            num_inputs = len(input_tensors)
            num_outputs = len(output_tensors)
            
            # 构建 shapes/dtypes 字符串 (所有 Tensor 按顺序)
            shapes_str = "(" + ",".join(shapes) + ",)"
            dtypes_str = "(" + ",".join(dtypes) + ",)"
            ranges_str = "(" + ",".join(ranges[:num_inputs]) + ",)"
            
            # 输出 Tensor 索引
            out_indexes = tuple(range(num_inputs, num_inputs + num_outputs))
            
            # 提取 attributes (排除 testcase_name 和所有 Tensor 相关列)
            attrs = {}
            tensor_cols = set()
            for t in tensors:
                tname = t['name']
                tensor_cols |= {f"{tname}_shape", f"{tname}_dtype", f"{tname}_datarange"}
            
            for k, v in row.items():
                k = k.strip()
                if k == 'testcase_name' or k in tensor_cols:
                    continue
                val = v.strip()
                if not val or val == '""':
                    continue
                # 类型转换
                try:
                    if val.lower() == 'true':
                        val = True
                    elif val.lower() == 'false':
                        val = False
                    elif '.' in val:
                        val = float(val)
                    else:
                        val = int(val)
                except (ValueError, TypeError):
                    pass
                attrs[k] = val
            
            aclnn_rows.append({
                'testcase_name': tc_name,
                'api_name': api_name,
                'tensor_view_shapes': shapes_str,
                'tensor_dtypes': dtypes_str,
                'output_tensor_indexes': str(out_indexes),
                'attributes': str(attrs),
                'input_data_ranges': ranges_str,
            })
        
        # 写入 ACLNN CSV
        output_file = os.path.join(testcases_dir, f"{level}_{op_name}_{suffix}_ttk.csv")
        fieldnames = ['testcase_name', 'api_name', 'tensor_view_shapes', 'tensor_dtypes', 
                      'output_tensor_indexes', 'attributes', 'input_data_ranges']
        
        with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(aclnn_rows)
        
        print(f"Generated {len(aclnn_rows)} ACLNN cases -> {output_file}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    op_name = sys.argv[1]
    base_dir = sys.argv[2] if len(sys.argv) > 2 else "."
    
    convert_raw_to_aclnn(op_name, base_dir)
    print("Done!")
