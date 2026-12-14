# 准确度校验规则（非异常点正确性检查）

> 本文档定义 Step 6 准确度校验的完整规则。供 SKILL.md Step 6 引用。  
> 异常用例的核心：只有**明确作为异常目标**的字段可以为非法值，其余所有字段（非异常点）必须满足约束条件。

## 核心原则

**"矫枉不过正"原则**：
- 异常点（测试目标的字段）：保持为非法值，这是用例的测试目的，**不可修复**
- 非异常点（其余所有字段）：必须满足 `01_parameter_description.md` 中的约束条件，不满足则修复

## 步骤 1：确定每条用例的异常点

根据 `testcase_name` 中的异常类别标记，确定测试目标字段：

| 异常类别 | 主要异常点字段 | 示例异常值 |
|---------|--------------|-----------|
| 1.1 必选未输入 | 缺失的必选参数 | q=None |
| 1.2/1.3 可选条件 | 可选参数的存在性 | cu_seqlens_q 缺失/存在 |
| 2.1~2.3 Dtype | dtype 字段 | q_dtype=FP32（非法） |
| 3.1 维度 | Tensor ndim | q_shape ndim=5（多1维） |
| 3.2 轴越界 | 关键轴值 | q.shape[D]=129 |
| 3.3 计算关系 | 计算关系字段 | Q_N=3,KV_N=2（不整除） |
| 3.4 Shape关联 | Tensor间关系字段 | k_shape≠v_shape |
| 3.4-轴一致 | 轴一致性约束的目标 Tensor 轴字段 | 被异常 Tensor 的目标轴值 ≠ 其余涉及 Tensor（如 q 的 Q_T +1） |
| 3.5 Attr-Tensor关联 | layout与shape | layout_q=BSND但q为3D |
| 3.6 空 Tensor | 指定维度轴值 | B=0 |
| 4.1 Attr值 | Attr取值 | mask_mode=1（非法） |
| 4.2 Attr关联 | 关联Attr值 | mask_mode=0,win_left=5 |

## 步骤 2：逐行检查非异常点字段

对每条用例，按以下 11 个规则检查非异常点是否正确：

### 2.1 Shape ndim vs Layout 一致性

- **规则**：每个 Tensor 的 shape 维度数必须与其 layout 匹配
- **跳过条件**：当前用例正在测试该 Tensor 的 ndim 异常（3.1 类）
- **验证标准**：

| Layout | 期望维度数 | Shape 示例（B=2, S=16, N=2, D=128） |
|--------|-----------|--------------------------------------|
| BSND | 4D | (2, 16, 2, 128) |
| BNSD | 4D | (2, 2, 16, 128) |
| TND | 3D | (32, 2, 128) |
| PA_BBND | 4D | (4, 16, 2, 128)（第一维=num_blocks） |
| PA_BNBD | 4D | (4, 2, 16, 128)（block_size 在 axis=2） |

### 2.2 Layout-aware Shape 值正确性

- **验证标准**（Shape 由维度值 + layout 推导得出，以下为各 layout 期望的推导结果）：
- **BSND**：推导结果必须是 (B, Q_S, Q_N, D)
- **BNSD**：推导结果必须是 (B, Q_N, Q_S, D)
- **TND**：推导结果必须是 (Q_T, Q_N, D)，其中 Q_T = B × Q_S（等长）或 cu_seqlens_q_value[-1]（不等长）
- **PA_BBND**：推导结果必须是 (num_blocks, block_size, KV_N, D)，k/v shape 均从同一组维度值推导，必须一致
- **PA_BNBD**：推导结果必须是 (num_blocks, KV_N, block_size, D)，k/v 必须一致

### 2.3 TND layout 下 cu_seqlens 完整性

- **规则**：layout_q=TND 时 cu_seqlens_q_value 必须存在；layout_kv=TND 时同理
- **跳过条件**：当前用例测试 cu_seqlens_q/kv 的条件存在性（1.2/1.3 类）
- **验证标准**：
  1. 首元素 = 0
  2. 元素非递减（cu_seqlens[i] ≥ cu_seqlens[i-1]）
  3. 末元素 = B × Q_S/KV_S（等长）或各 batch 的累加和（不等长）
  4. 列表长度 = B + 1
  5. 所有元素 ≥ 0

### 2.4 PA 模式完整性

- **规则**：layout_kv=PA_BBND 或 PA_BNBD 时必须同时满足：
  1. block_table_shape 存在
  2. seqused_kv_value 存在
  3. block_table_dtype = INT32
- **跳过条件**：当前用例测试这些字段的可选存在性（1.2/1.3 类）

### 2.5 k/v Shape 一致性约束

- **规则**：k_shape 必须等于 v_shape（所有维度值和维度数均相同）
- **跳过条件**：当前用例测试 k/v Shape 不一致（3.4 类）

### 2.6 q 和 attn_out Shape 匹配

- **规则**：当 layout_q == layout_out 时，q_shape 必须等于 attn_out_shape
- **跳过条件**：当前用例测试 q/attn_out Shape 不匹配（3.4 类）

### 2.7 mask_mode 与 attn_mask 一致性

- **规则**：
  - mask_mode=0 时，attn_mask_shape 必须为空（字符串 ""）
  - mask_mode=3 时，attn_mask_shape 必须存在，且 attn_mask_dtype = INT8
- **跳过条件**：当前用例测试 mask_mode/attn_mask 的相关异常（1.2/1.3/4.1/4.2 类）

### 2.8 dtype 缩写字段正确性（非 dtype 异常测试）

- **规则**：非 dtype 异常测试时，所有 `_dtype` 字段必须使用合法缩写
- **缩写规范**：FP16、BF16、FP32、FP64（禁止 FLOAT16/FLOAT32/BFLOAT16 等全称）；INT 类型保持全称（INT8/INT32 等）
- **验证标准**（以 flash_attn 为例）：
  - q/k/v/attn_out dtype ∈ {FP16, BF16}
  - softmax_lse dtype = FP32
  - block_table / cu_seqlens_q/kv / seqused_q/kv / metadata dtype = INT32
  - attn_mask dtype = INT8

### 2.9 维度轴字段与 Shape 一致性

- **规则**：xlsx 中 Tensor Shape 必须由维度轴字段值 + layout 推导得出，因此 Shape 各轴数值必须与对应维度轴字段值一致（**维度值是主、Shape 是从**）
- **位置对应规则**（维度值 → shape 位置）：
  - BSND：(B, S, N, D) = (shape[0], shape[1], shape[2], shape[3])
  - BNSD：(B, N, S, D) = (shape[0], shape[1], shape[2], shape[3])
  - TND：(T, N, D) = (shape[0], shape[1], shape[2])，其中 T=B×S（等长）或 cu_seqlens_q[-1]
  - PA_BBND：(num_blocks, block_size, N, D) = (shape[0], shape[1], shape[2], shape[3])
- **跳过条件**：当前用例测试对应维度轴的越界/空Tensor异常（3.2/3.6 类）

### 2.9b 轴一致性约束检查（3.4-轴一致用例）

- **规则**：对于测试轴一致性（3.4-轴一致）的用例，仅**被异常 Tensor 的目标轴**可取异常值，其余涉及该轴的所有 Tensor 必须保持一致（满足 `R{n}: {维度}轴一致性`）
- **跳过条件**：当前行的目标异常 Tensor 无跳过项（其目标轴即异常点）
- **验证标准**：
  - 解析 `custom_info` 中异常因子标识的目标 Tensor 与轴
  - 该目标 Tensor 的目标轴值 ≠ 其余涉及该轴的 Tensor 对应轴值
  - 其余涉及该轴的 Tensor 之间，对应轴值必须两两相等

### 2.10 字符串 "None" 污染检查

- **规则**：任何字段值必须是空字符串 `""`，不可为字符串 `"None"`
- **修复**：将所有 `"None"` 字符串替换为 `""`

### 2.11 return_softmax_lse 与 softmax_lse_shape 一致性

- **规则**：
  - return_softmax_lse=0 时：softmax_lse_shape 为 (1,) 或 ""（由算子文档决定）
  - return_softmax_lse=1 时：softmax_lse_shape 必须符合文档规范
    - BSND/BNSD：(B, Q_N, Q_S)
    - TND：(Q_N, Q_T)

### 2.12 条件场景维度联动正确性

- **规则**：条件场景维度轴列不可为空/None，必须按场景填入正确值；Tensor Shape 中对应位置必须与填入的维度值一致
- **检查项**：
  1. 所有条件维度列值 ≠ None 且 ≠ ""（必须为 0 或有效数字）
  2. 场景未启用时值 = 0
  3. 场景启用时，条件维度值独立填入（如 block_size=64），对应 Tensor Shape 中该位置值必须与维度值一致
  4. 可选 Tensor 存在时，关联模式属性（cmp_ratio/mask_mode/residual）与模式匹配
- **跳过条件**：当前用例正在测试该维度或该模式属性的异常（3.2/4.1/4.2 类）
- **验证标准**：

| 条件维度 | 启用判断 | 维度值来源（主） | Tensor Shape 校验位置（从） | 未启用时 |
|---------|---------|:---------------:|:--------------------------:|:--------:|
| block_size | layout_kv 以 "PA" 开头 | 独立填入合法值（如 64） | ori_kv shape 的 PA 轴位置必须 = block_size | 0 |
| K | cmp_sparse_indices_shape 非空 | 独立填入 512 或 1024 | cmp_sparse_indices shape[-1] 必须 = K | 0 |
| cmp_kv_S | cmp_kv_shape 非空 | cmp_len 推导 | cmp_kv shape[1]（BSND）必须 = cmp_kv_S | 0 |

| 模式属性联动 | 判断条件 | 正确联动 |
|-------------|---------|---------|
| HCA 模式 | cmp_kv 存在且无 cmp_sparse_indices | cmp_ratio=128, cmp_mask_mode=3, cmp_residual 存在 |
| CSA 模式 | cmp_kv 存在且有 cmp_sparse_indices | cmp_ratio=4, cmp_mask_mode=3, cmp_residual 存在 |
| SWA 模式 | cmp_kv 不存在 | cmp_ratio=1, cmp_mask_mode=0, cmp_residual 不填 |

## 步骤 3：修复策略与验证

对步骤 2 发现的错误，立即按以下规则修复：

| 错误类型 | 修复方法 |
|---------|---------|
| Shape 维度数错误 | 按维度轴值 + layout 重新推导 Shape（使维度数与 layout 期望一致） |
| Shape 语义顺序错误 | 按维度轴值 + layout 模板重新推导 Shape（BSND=(B,Q_S,Q_N,D)） |
| TND shape 的 T 值不一致 | T 先于 shape 确定：T = B × S（等长）或 cu_seqlens[-1]（不等长），再填入 shape[0] |
| TND cu_seqlens 缺失 | 根据已确定的 B、Q_S 推断：cu_seqlens = [0, S, 2S, ..., B×S]（B+1 个元素） |
| PA block_table 缺失 | 根据已确定的 num_blocks（由维度推导）生成 block_table_shape，dtype 固定 INT32 |
| PA seqused_kv 缺失 | 根据已确定的 KV_S/B 生成合法值列表（每 batch 的 KV_S 值，长度 B） |
| k/v shape 不一致 | 统一 k_shape 和 v_shape 的值（除 constraint_except 测试），两者均从同一组维度值推导 |
| mask_mode + attn_mask 不一致 | 按 mask_mode 值生成或删除 attn_mask 字段 |
| dtype 不合法或全称 | 替换为正确的缩写版本 |
| 维度轴与 shape 不一致 | **以维度轴字段值为准**，由维度值 + layout 重新推导 Tensor Shape（**维度值是主、Shape 是从**） |
| "None" 字符串 | 替换为空字符串 "" |
| `custom_info` 格式错误 | 重写为 `{异常类别序号}_{异常类别}_{异常因子}` 三段式格式 |
| 高亮错标/漏标 | 解析 `custom_info` 异常因子指向的字段，对对应单元格红色高亮，移除非异常点的误高亮 |

## 步骤 4：`custom_info` 格式与高亮一致性校验

对每条用例校验 `custom_info` 与红色高亮的一致性：

1. **格式校验**：`custom_info` 必须匹配 `^[0-9]\.[0-9]_[^\s_]+_.+` 正则，异常类别序号与类别名称须与异常因子类别定义一致（如 `3.2_轴越界`、`4.1_值越界`）
2. **高亮一致性校验**：
   - 解析 `custom_info` 中异常因子指向的字段（如 `q_shape`、`mask_mode`、维度轴 `B`）
   - 核对该字段在用例行对应的单元格是否已红色高亮（`PatternFill` 前景/背景色为 `FFFF0000`）
   - 核对非异常点字段单元格是否误高亮
3. **数量一致性**：每条用例异常因子个数 = 红色高亮单元格个数，一一对应
4. **修复并重新验证**：发现错误立即修复，重新运行校验脚本直至通过

## 验证方式：Python 脚本

**强制要求**：Step 6 必须编写并执行 Python 验证脚本，使用 `openpyxl` 库逐行扫描 xlsx，按上述 11 个规则检查每条非异常点字段。

```python
import openpyxl
from openpyxl.styles import PatternFill

RED_HEX = 'FFFF0000'

def check_exception_xlsx(xlsx_path: str) -> dict:
    """
    检查异常用例 xlsx 的非异常点正确性，以及 custom_info 格式与红色高亮一致性。
    返回：{'total_cases': int, 'errors': list, 'passed': bool}
    """
    wb = openpyxl.load_workbook(xlsx_path)
    ws = wb.active
    headers = [c.value for c in ws[1]]
    errors = []

    for r in range(2, ws.max_row + 1):
        row = {h: ws.cell(row=r, column=i + 1).value for i, h in enumerate(headers)}
        # 1. custom_info 三段式格式校验
        ci = row.get('custom_info', '')
        if ci and not re.match(r'^[0-9]\.[0-9]_[^\s_]+_.+', str(ci)):
            errors.append({'row': r, 'testcase': row.get('testcase_name'),
                           'issue': f'custom_info 格式错误: {ci}', 'suggestion': '...'})
        # 2. 高亮一致性校验：异常点单元格必须红色高亮，非异常点不得高亮
        #    （通过 cell.fill 判断是否为红色实心填充）
        # 3. 其余 11 个非异常点检查规则 ...
    wb.close()
    return {'total_cases': ws.max_row - 1, 'errors': errors,
            'passed': len(errors) == 0}

xlsx_path = '{xlsx_path}'
result = check_exception_xlsx(xlsx_path)

if result['passed']:
    print(f"✓ 所有非异常点字段检查通过 ({result['total_cases']} 条用例)")
else:
    print(f"✗ 发现 {len(result['errors'])} 个非异常点错误：")
    for err in result['errors'][:10]:
        print(f"  Row {err['row']}: {err['testcase']} - {err['issue']}")
        print(f"    修复建议: {err['suggestion']}")
```

修复后必须重新运行验证脚本，直至输出 `✓ 所有非异常点字段检查通过` 为止，才保存最终 xlsx。

## 常见问题排查清单

**Shape 相关**
- [ ] Tensor Shape 是否由维度轴值 + layout 正确推导得出（维度值是主，Shape 是从）？
- [ ] TND layout 的 shape 是否为 3D，shape[0] 是否等于 B×S 或 cu_seqlens[-1]（由维度值推导）？
- [ ] BSND/BNSD layout 的 shape 是否为 4D，轴顺序与维度值对应是否正确？
- [ ] PA layout 的第一维（num_blocks）是否按维度推导公式计算正确？

**cu_seqlens 相关（TND）**
- [ ] layout_q=TND 时是否提供了 cu_seqlens_q_value？
- [ ] cu_seqlens 首=0、末=B×S、非递减、长度=B+1？

**PA 相关**
- [ ] layout_kv=PA_* 时是否提供了 block_table 和 seqused_kv？
- [ ] block_table dtype 是否为 INT32？

**k/v 一致性**
- [ ] k_shape 是否等于 v_shape（除 constraint_except 测试）？

**dtype 缩写**
- [ ] FLOAT16/BFLOAT16 是否已缩写为 FP16/BF16？INT 类型是否保持全称？
- [ ] 所有 dtype 是否在合法值域内？

**维度轴字段**
- [ ] B, Q_N, KV_N 等字段的值是否已正确填入，且 Tensor Shape 中对应位置值与维度值一致？
- [ ] 是否存在字符串 "None"（应为空字符串 ""）？

**条件维度联动**
- [ ] block_size 在非 PA 行是否为 0？PA 行时 ori_kv shape 的 PA 轴是否与 block_size 值一致？
- [ ] K 在无 cmp_sparse_indices 行是否为 0？有 cmp_sparse_indices 时 shape 最后一维是否与 K 值一致？
- [ ] cmp_kv_S 在所有行是否为 0 或正确推导值（不可为空），且 cmp_kv shape 对应位置与之一致？
- [ ] HCA 行（cmp_kv 存在无 cmp_si）是否为 cmp_ratio=128 + cmp_mask=3 + cmp_residual 存在？
- [ ] CSA 行（cmp_kv 存在有 cmp_si）是否为 cmp_ratio=4 + cmp_mask=3 + cmp_residual 存在？
- [ ] 异常测试行的异常点值（如 block_size=15）是否保留未被覆盖？
