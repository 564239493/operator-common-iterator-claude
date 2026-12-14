# 原始用例表生成规则（通用版）

本文档定义将 PICT 生成的抽象因子组合实例化为具体算子测试用例的通用规则，适用于任意算子。

## 核心原则

1. **规则透明**：所有规则直接写在代码中，不依赖黑盒脚本
2. **数据驱动**：从 `L1_factor_definition.csv` 或 `L0_factor_definition.csv` 自动提取配置，不硬编码
3. **逐行对应**：PICT 输出的每一行因子组合严格对应一条原始用例
4. **⚠️ 禁止修改 factor_definition.csv**：在生成原始用例的步骤中，**绝对不可以修改 L0/L1_factor_definition.csv 文件**。生成脚本必须适配现有的因子定义文件，而不是反过来修改因子定义来适配脚本。
5. **⚠️ L0/L1统一命名规则**：所有产物文件（design目录和testcases目录）必须以 `L0_` 或 `L1_` 前缀命名，禁止使用无前缀的旧命名。
6. **⚠️ testcase_name命名规则**：统一采用《用例testcasename规范.txt》新格式 `{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号`（用例级别：L0用例为 `network_fuzz`，L1用例为 `L1_fuzz`），详见下方"⚠️ testcase_name 命名规则"章节。

---

## ⚠️ L0/L1统一命名规则（强制，适用于所有算子）

**核心原则**：所有原始用例文件必须以 `L0_` 或 `L1_` 前缀命名，区分基础功能（L0）和泛化覆盖（L1）。

| 文件类型 | L0命名 | L1命名 |
|---------|--------|--------|
| raw_cases | `L0_{op}_22_raw_cases.csv` | `L1_{op}_22_raw_cases.csv`、`L1_{op}_33_raw_cases.csv` |
| ttk | `L0_{op}_22_ttk.csv` | `L1_{op}_22_ttk.csv`、`L1_{op}_33_ttk.csv` |
| aclnn_fuzz | `L0_{op}_22_aclnn_fuzz.xlsx` | `L1_{op}_22_aclnn_fuzz.xlsx`、`L1_{op}_33_aclnn_fuzz.xlsx` |
| functional | `L0_{op}_l0_functional.csv` | `L1_{op}_l1_functional.csv` |

**⚠️ testcase_name命名规则（强制，统一新格式，2026-11）**：

格式：`{算子名简写}+(Prefill/Decode)+{KV_Dtype}+{quantmode}+{用例级别}+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号`

- 算子名简写：取算子接口名每个单词首字母大写（`npu_` 前缀不计，如 quant_flash_attn→`QFA`）
- Prefill/Decode：Q_S>16 为 Prefill，Q_S≤16 为 Decode
- KV_Dtype：KV 的 Dtype 简写（`BF16`/`FP16`/`FP8e4m3`/`FP4e2m1`/`hifloat8`），结合 quantmode 判定功能大类
- quantmode：`Qm`+接口 `quant_mode` 字段值；无 quant_mode 字段的算子固定 `NoQuant`
- 用例级别：L0用例为 `network_fuzz`，L1用例为 `L1_fuzz`
- 7个维度值：B+QN+kvN+QS+KVS+QKd+Vd（batch、Q_N、KV_N、Q_S、KV_S、QK头维、V头维）
- layoutQ/layoutKv：Query/KV 布局（layoutKv 值内下划线去除，如 `PA_BBND`→`PABBND`）
- 高阶特性：Maskmode（mask_mode≠0 时写 `Mm`+值）等，多个下划线连接，无则为空；异常/特征用例另在 custom_info 表达，覆盖度 0 格补充用例此段记 `sup`
- 编号：6位数字，全局唯一递增

示例：`QFMLA_Decode_FP8e4m3_Qm1_network_fuzz_256_8_1_2_16384_128_128_BNSD_PABBND_000142`

**禁止使用无前缀的旧命名**（如 `22_raw_cases.csv`、`33_raw_cases.csv`）。

**无L0因子表规则时**：L0用例使用L1因子定义和L1 PICT结果，仍以 `L0_` 前缀命名。

---

## 规则1：标准列顺序

所有算子的原始用例表必须严格遵循以下列顺序：

```
testcase_name → custom_info → 维度轴 → 输出Tensor → Attr属性 → 输入Tensor
```

### 1.0 测试设计辅助因子过滤规则（⚠️ 强制规则）

**核心原则**：原始用例表（raw_cases）**仅包含接口文档定义的参数**，严禁包含测试设计阶段引入的辅助因子。

**定义**：
*   **测试设计辅助因子**：为了控制用例生成逻辑（如控制 `_value` 列填充格式、特殊约束分支等）而在 `factor_definition.csv` 中定义的因子，但在接口文档中**不存在对应参数**。
*   **典型示例**：`q_seq_equal_len`（控制序列长度生成逻辑）、`kv_seq_equal_len` 等。

**处理规则**：
1.  **识别**：对比 `factor_definition.csv` 与接口文档参数列表。凡是不在接口文档参数列表中的因子，均视为辅助因子。
2.  **使用**：在生成脚本中，**必须读取**这些辅助因子用于计算其他列的值（如推导 `actual_seq_lengths_value`）。
3.  **过滤**：计算完成后，**必须剔除**这些辅助因子，**严禁**将其作为独立列输出到 raw_cases CSV 文件中。

### 1.1 详细列顺序

| 序号 | 列类别 | 列名 | 说明 |
|------|--------|------|------|
| 1 | 标识 | `testcase_name` | 用例唯一标识，格式 `{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号` |
| 2 | 场景 | `custom_info` | 用例关键信息描述，如异常验证场景 |
| 3 | 维度轴值 | `B`, `Q_N`, `KV_N`, `Q_S`, `KV_S`, `D`, `block_size` 等 | 从 factor_definition.csv 的"维度"类别提取，按文档顺序排列，`block_size`不要遗漏（重要）|
| 4 | 输出Tensor | `{param}_shape`, `{param}_dtype` | 每个输出Tensor拆分为**2列**，**shape/dtype连续排列**，**无 `_datarange` 列**（输出Tensor的datarange冗余），按接口文档输出参数顺序依次定义，列名与接口参数名字必须一致 |
| 5 | Attr属性 | `mask_mode`, `layout_q`, `layout_kv` 等 | 所有非Tensor参数，按接口文档参数顺序排列 |
| 6 | 输入Tensor | `{param}_shape`, `{param}_dtype`, `{param}_datarange` | 每个输入Tensor拆分为3列，**shape/dtype/datarange连续排列**，按接口文档输出参数顺序依次定义，列名与接口参数名字必须一致 |

### 1.2 核心原则

1. **输入Tensor参数拆分为3列**：`{param}_shape`、`{param}_dtype`、`{param}_datarange`；**输出Tensor参数拆分为2列**：`{param}_shape`、`{param}_dtype`（**无 `_datarange` 列**）
2. **连续排列**：输入Tensor的shape/dtype/datarange连续，输出Tensor的shape/dtype连续，**禁止**按shape/dtype/datarange分组排列
3. **序列类Tensor特殊处理**：名称包含 `seqused`/`seqlens`/`cu_seqlens`/`actualseqlen` 的 Tensor（如 cu_seqlens_q/kv、seqused_q/kv 等），**按正常 Tensor 排列**，生成 `{param}_shape`、`{param}_value`、`{param}_dtype`、`{param}_datarange` 四列连续排列，**不再做特殊限制**
4. **输出Tensor在前**：输出Tensor列排在Attr属性列之前
5. **Attr属性在输出Tensor之后**：所有非Tensor参数排在输出Tensor列之后，输入Tensor列之前
6. **无tensor_dtype列**：不依赖单独的tensor_dtype列，q/k/v的dtype直接填写具体值（如FLOAT16/BFLOAT16）
7. **dtype填写规则**：以业界公认的缩写方式填写dtype，如FP32(FLOAT32)、FP16(FLOAT16)、BF16(BFLOAT16)等，INT类型不做缩写，保留INT8、INT32等

### 1.2.1 `custom_info` 列填写规范（⚠️ 强制规则）

`custom_info` 列（规则1.0的表序号2"场景"列）必须严格使用 **`{异常类别序号}_{异常类别}_{异常因子}`** 三段式格式填写：

| 段位 | 取值 | 示例 |
|------|------|------|
| 异常类别序号 | 4 大类别 13 子类的序号（如 1.1、2.3、3.2、4.1） | `3.2` |
| 异常类别 | 该序号对应的类别名称 | `轴越界` |
| 异常因子 | 该用例测试的具体异常场景描述（与 `02_exception_factors.md` 中异常因子一致） | `q_shape D=129` |

**完整格式**：`{异常类别序号}_{异常类别}_{异常因子}`
**示例**：`3.2_轴越界_q_shape D=129`、`2.1_单Tensor_q_dtype=FP32`、`1.1_必选未输入_q 未输入`、`4.1_值越界_mask_mode=1`

- 异常类别序号与名称必须与 `exception-category-definition.md` 中的定义**完全一致**（如 `3.1_维度`、`3.2_轴越界`、`3.3_轴计算关系`、`3.4_Tensor间关联`、`3.5_Attr-Tensor关联`、`3.6_空Tensor`、`4.1_值越界`、`4.2_Attr关联` 等）
- 异常因子描述必须能从该用例行中唯一定位到异常点字段

### 1.2.2 异常因子单元格红色高亮（⚠️ 强制规则）

生成 xlsx 时，必须将该用例的**异常点字段所在的单元格**以红色填充高亮，与 `custom_info` 中标识的异常因子一一对应：

- **高亮对象**：`custom_info` 中异常因子所指向的字段单元格（如异常因子为 `q_shape D=129`，则高亮该行的 `q_shape` 单元格；异常因子为 `mask_mode=1`，则高亮该行的 `mask_mode` 单元格；异常因子为 `B=0`，则高亮维度轴 `B` 单元格）
- **高亮方式**：使用 `openpyxl` 的 `PatternFill(start_color='FFFF0000', end_color='FFFF0000', fill_type='solid')` 红色实心填充
- **高亮范围**：仅高亮**异常点**单元格（即该用例测试目标所对应的非法值单元格），非异常点单元格不得高亮
- **一致性**：每条用例中异常因子的个数 = 高亮单元格的个数，必须一一对应，不可多标、漏标

**openpyxl 高亮示例**：
```python
from openpyxl.styles import PatternFill
red_fill = PatternFill(start_color='FFFF0000', end_color='FFFF0000', fill_type='solid')

# 对异常点字段所在单元格应用红色填充
ws.cell(row=row_idx, column=col_idx).fill = red_fill
```

### 1.3 错误示例对比

**错误做法（旧规则）**：
```
testcase_name, custom_info, B, Q_N, KV_N, Q_S, KV_S, D, block_size,
q_shape, k_shape, v_shape, block_table_shape, ...,      ← 所有shape集中排列
q_dtype, k_dtype, v_dtype, block_table_dtype, ...,      ← 所有dtype集中排列
q_datarange, k_datarange, v_datarange, ...,             ← 所有datarange集中排列
tensor_dtype, mask_mode, layout_q, ...                  ← Attr属性在最后，且有tensor_dtype列
```

**正确做法（新规则）**：
```
testcase_name, custom_info, B, Q_N, KV_N, Q_S, KV_S, D, block_size,
attn_out_shape, attn_out_dtype,                         ← 输出Tensor在前（仅shape/dtype两列），按文档接口参数顺序排列
softmax_lse_shape, softmax_lse_dtype,
mask_mode, layout_q, layout_kv, ...,                    ← Attr属性在输出Tensor之后，按文档接口参数顺序排列
q_shape, q_dtype, q_datarange,                          ← 输入Tensor在Attr属性后，三列连续，按文档接口参数顺序排列
k_shape, k_dtype, k_datarange,
v_shape, v_dtype, v_datarange,
block_table_shape, block_table_dtype, block_table_datarange,
cu_seqlens_q_shape, cu_seqlens_q_value, cu_seqlens_q_dtype, cu_seqlens_q_datarange,  ← 序列类Tensor按正常Tensor排列，shape/value/dtype/datarange 四列连续
cu_seqlens_kv_shape, cu_seqlens_kv_value, cu_seqlens_kv_dtype, cu_seqlens_kv_datarange,
seqused_q_shape, seqused_q_value, seqused_q_dtype, seqused_q_datarange,
seqused_kv_shape, seqused_kv_value, seqused_kv_dtype, seqused_kv_datarange,
...
```

---

## 规则2：维度值选取

### 2.1 维度因子识别与提取（通用规则）

**核心原则**：`factor_definition.csv` 中所有**因子类别="维度"**且**是否参与因子交互=no**的因子，都必须作为维度轴值列输出到 raw_cases 中。

```
识别条件：因子类别=维度 AND 是否参与因子交互=no → 输出为维度轴值列
```

**维度因子分类**：

| 维度类型 | 说明 | 典型示例 |
|---------|------|---------|
| **基础维度** | Tensor Shape 中各轴的具体维度值 | B, S, N, D, Q_N, KV_N, Q_S, KV_S |
| **特定模式维度** | 特定计算模式下的维度参数 | block_size（PA模式）, num_blocks（PA模式）, max_num_blocks_per_seq |
| **固定值维度** | 所有场景下都固定的维度 | D=128（固定值场景） |
| **派生维度** | 由其他维度计算得出的维度 | （在用例生成时计算，不单独作为因子） |

**提取规则**：

| 字段 | 提取来源 | 说明 |
|------|---------|------|
| 维度轴值列名 | factor_definition.csv 的"因子名称"列 | 直接使用因子名称作为列名，如 `B`, `block_size`, `num_blocks` |
| 维度取值 | factor_definition.csv 的"典型值"列 | 从典型值列表中随机选取；若"典型值"列填"参考区间因子"，则从"因子取值"列选取 |
| 固定值维度 | factor_definition.csv 的"典型值"列 | 若只有一个值，直接取该固定值 |

**维度轴值列顺序**：按 `factor_definition.csv` 中"维度"类别因子出现的顺序排列。

**示例**（npu_flash_attn）：
```
factor_definition.csv 中维度因子顺序：
1. B
2. Q_N
3. KV_N
4. D
5. block_size      ← 特定模式维度（PA模式）
6. Q_S             ← 序列长度维度值
7. KV_S            ← 序列长度维度值

→ raw_cases 维度轴值列顺序：B, Q_N, KV_N, D, block_size, Q_S, KV_S
```

### 2.1.1 维度轴完整性校验（⚠️ 强制规则）

维度轴列必须体现**所有用户显式控制的独立维度**，排除推导维度。仅适用于异常用例或无 factor_definition.csv 的场景。

**⚠️ 核心原则：维度优先（Dimension-First）**

> 维度值是**独立变量**，用户在调用时显式传入；Tensor Shape 是**因变量**，由维度值 + layout 共同推导得出。  
> 维度轴列的提取必须**从参数文档的属性描述出发**，列出所有用户可配置的独立维度语义，而非从已有 Tensor Shape 中提取或反推。

**提取流程**：

```
Step 1  从参数文档的属性（Attr）描述中，直接提取所有用户显式传入的维度语义名称
        ├─ 例：num_heads_q 属性 → 语义维度 "Q_N"
        ├─ 例：num_heads_kv 属性 → 语义维度 "KV_N"
        ├─ 例：head_dim 属性 → 语义维度 "D"
        ├─ 例：batch_size 属性 / Tensor 的 B 轴 → 语义维度 "B"
        ├─ 例：max_seqlen_q 属性 / seqused_q → 语义维度 "Q_S"
        ├─ 例：block_size（PA模式属性）→ 语义维度 "block_size"
        └─ 例：cmp_topk → 语义维度 "K"

Step 2  分类判定，仅保留"可配置维度"，排除"推导维度"：
        ├─ 独立配置维度（用户直接传值）→ ✅ 纳入
        ├─ 枚举配置维度（用户从有限集合选择）→ ✅ 纳入
        ├─ 固定配置维度（只支持一个值，但用户仍显式传入）→ ✅ 纳入
        └─ 推导维度（由其他维度计算得出）→ ❌ 排除

Step 3  按文档首次出现顺序排列 → 输出维度轴列

Step 4  验证：对每个语义维度，确认至少有一个 Tensor 在相应 layout 下包含该语义
        （反向验证维度语义与 Tensor 的一致性，而非从 Shape 提取维度）
```

**判断核心问题**：
> 该维度值，用户在调用时是**显式指定**的，还是需要**从其他参数计算**得到的？
>
> **固定值 ≠ 推导值**：即使 D(head_dim) 只支持 512，只要文档中该值由用户作为参数传入，就必须作为独立的维度轴列保留。

**维度分类参考表**：

| 类型 | 判断标准 | 示例 |
|------|---------|------|
| ✅ 独立配置 | 用户在调用时需要显式指定，取多种值 | B, Q_N, Q_S, KV_S |
| ✅ 枚举配置 | 用户从有限枚举中选择传入 | K/cmp_topk∈{512,1024}，block_size∈{16倍数≤1024} |
| ✅ 固定配置 | 仅支持一个值，但文档中是用户显式传入的参数 | D(head_dim)固定512，KV_N固定1 |
| ❌ 推导维度 | 由其他参数通过公式计算得到，用户不直接指定 | T=Q_T（cu_seqlens最后一个值），num_blocks=Σ⌈seq_len/block_size⌉ |

**自检清单**（生成维度轴列后必须逐项核对）：

- [ ] 已从参数文档属性描述中识别所有用户显式传入的维度语义（B, Q_S, Q_N, D, KV_N, block_size, K 等）
- [ ] 固定值维度（如 head_dim、num_heads_kv）已纳入（固定≠推导）
- [ ] 枚举值维度（如 cmp_topk、block_size）已纳入
- [ ] 特定模式维度（如 PA 的 block_size）已纳入
- [ ] 推导维度（如 T、num_blocks）已排除，并能说出"由哪些维度推导"
- [ ] **每个纳入的维度都能回答"用户在调用时如何传入此值"**，每个排除的维度都能回答"该维度由哪些维度推导得出"

### 2.1.3 条件场景维度联动填值规则（⚠️ 强制规则）

**核心原则（维度优先）**：条件维度轴的值**首先独立确定**（用户显式传入），然后通过条件维度值 + layout 推导出 Tensor 的 Shape。当场景未启用时，对应的维度轴列必须填入 `0`；当场景启用时，填入该维度在此场景下的合法值（如 cmp_topk=512、block_size=64），Tensor Shape 随之由维度值构造。

**条件场景维度分类**：

| 维度轴 | 启用场景 | 未启用时填值 | 启用时填值 | 维度值来源 |
|--------|---------|:-----------:|-----------|---------|
| `block_size` | layout_kv=PA_BBND/PA_BNBD | `0` | 用户显式传入合法值（如 64） | 用户参数；后续构造 ori_kv shape 时填入 PA 轴 |
| `K` (cmp_topk) | cmp_sparse_indices 存在（CSA模式） | `0` | 用户显式传入 512 或 1024 | 用户参数 cmp_topk；后续构造 cmp_sparse_indices shape 最后一维 |
| `cmp_kv_S` | cmp_kv 存在且 BSND 模式 | `0` | 由 ori_kv 长度和 cmp_ratio 推导 | 推导自 cmp_len 公式；后续构造 cmp_kv shape[1] |
| `num_blocks` | layout_kv=PA_BBND/PA_BNBD | `0` | 由 seqused 长度和 block_size 推导 | 推导自 Σ⌈seq_len/block_size⌉；后续构造 ori_kv shape[0] |

**联动填值流程（维度优先）**：

```
对每条用例：
  1. 确定全部独立维度值（B, Q_N, KV_N, Q_S, KV_S, D, block_size, K 等）
     ├─ 正常维度取合法小值
     └─ 异常维度（3.2类）取该维度的异常值

  2. 识别当前场景（layout_q, layout_kv, 是否存在各可选Tensor）

  3. 对每个条件维度轴：
     ├─ 场景未启用 → 填入 0
     ├─ 场景启用且当前行非该维度异常 → 填入合法值（如 block_size=64）
     └─ 当前行正在测试该维度的异常（3.2类）→ 保留异常值，不覆盖

  4. 由所有维度值 + layout 模板构造每个 Tensor 的 Shape
     ├─ 例：block_size 已确定 + PA_BBND → ori_kv shape = (num_blocks, block_size, KV_N, D)
     └─ 例：K 已确定 + CSA → cmp_sparse_indices shape = (Q_T_total, KV_N, K)
```

**Tensor存在性与模式属性联动**：

当某个可选 Tensor 存在时，其关联的模式属性必须一致：

| 可选 Tensor | 存在的模式 | 关联属性必须满足 |
|-------------|-----------|----------------|
| cmp_kv 存在 + 无 cmp_sparse_indices | HCA | cmp_ratio=128, cmp_mask_mode=3, cmp_residual_kv 必须存在 |
| cmp_kv 存在 + 有 cmp_sparse_indices | CSA | cmp_ratio=4, cmp_mask_mode=3, cmp_residual_kv 必须存在 |
| cmp_kv 不存在 | SWA | cmp_ratio=1, cmp_mask_mode=0, cmp_residual_kv 不填 |
| cmp_kv 异常传入（1.3类测试） | SWA+违规 | 保持 SWA 模式属性，cmp_kv 存在本身即为异常点 |

**自检清单**（生成后必须逐项核对）：

- [ ] 所有条件维度列无 None/null 值（必须为 0 或有效数字）
- [ ] 场景未启用的行，条件维度值为 0
- [ ] 场景启用的行，Tensor shape 中对应位置的值与条件维度值一致（shape由维度推导，而非维度从shape推导）
- [ ] 可选 Tensor 存在时，关联模式属性（cmp_ratio/mask_mode/residual）正确
- [ ] 异常测试行的异常点值未被覆盖（矫枉不过正）

### 2.1.2 区间因子命名规范（强制规则）

**核心原则**：所有表示区间范围的因子，名称必须遵循 `{维度值}_interval` 格式，与对应的维度值因子保持明确的映射关系。
- **⚠️ 维度名称必须严格依据算子文档定义**，严禁预设 `Q_S`、`KV_S` 等特定算子符号。
- 示例：若文档定义序列长度为 `S1`，则区间因子为 `S1_interval`；若为 `Seq`，则为 `Seq_interval`。

| 维度值因子（no） | 区间因子（yes） | 说明 |
|-----------------|----------------|------|
| Q_S | Q_S_interval | Q_S 的序列长度区间 |
| KV_S | KV_S_interval | KV_S 的序列长度区间 |
| S1 | S1_interval | 文档定义的 Query 序列长度区间 |
| S2 | S2_interval | 文档定义的 Key 序列长度区间 |
| S | S_interval | 通用序列长度区间 |
| T | T_interval | 总序列长度区间 |

**命名规则**：
1. 区间因子名称 = 对应维度值因子名称 + `_interval` 后缀
2. 区间因子类别固定为 `序列长度区间`，`是否参与因子交互=yes`
3. 维度值因子类别固定为 `维度`，`是否参与因子交互=no`
4. 两者在 `factor_definition.csv` 中各占一行，职责分离：
   - **维度值因子行**：输出到 raw_cases 维度轴值列
   - **区间因子行**：参与 PICT 组合，驱动区间选取

**factor_definition.csv 示例**：
```csv
因子类别,因子名称,因子取值,典型值,泛化范围,约束说明,是否参与因子交互,dtype,shape
维度,Q_S,"1,2,3,256,512,1024,2048,4096","1,2,3,256,512,1024,2048,4096",N/A,Q_S维度值,no,N/A,N/A
序列长度区间,Q_S_interval,"equal1,less16,less2048,less4096","equal1:1,less16:2,3,less2048:256,512,less4096:1024,2048","[2,16),[16,2048),[2048,4096)",Q_S长度区间,yes,N/A,N/A
```

**pairwise.txt 示例**：
```text
# 区间因子参与 PICT 组合
Q_S_interval: equal1, less16, less2048, less4096

# 约束中使用区间因子名称
IF [Q_S_KV_S_relation] = "Q_S_equal_KV_S" THEN [Q_S_interval] = [KV_S_interval];
```

**用例生成脚本处理逻辑**：
```python
# 从 PICT 结果读取区间因子
q_seq_level = row['Q_S_interval']  # 如 'less2048'

# 从 interval_map 中解析典型值/泛化范围，计算具体维度值
Q_S = get_seq_length_from_interval(q_seq_level, interval_map['Q_S_interval'])

# 输出到 raw_cases 的维度轴值列
result['Q_S'] = Q_S  # 如 256
```

### 2.2 维度值泛化规则（⚠️ 强制规则）

**核心原则**：所有维度因子（no）的取值必须遵循 **FA_special_guide.md 中的用例生成典型值和泛化概率参考规则**，不可仅从典型值中随机选取。**泛化范围统一使用 FA_special_guide.md 给定的值**（如 B 的 `[1,1000]`），不在 factor_definition.csv 中根据算子特性缩小范围——内存超限问题由 `adjust_dims_for_memory` 函数在 raw_cases 生成时自动处理。

#### 2.2.1 泛化概率读取

**固定从 `FA_special_guide.md` 读取泛化概率**：

| 文件路径 | 说明 |
|---------|------|
| `.opencode/skills/fused-op-test-design/references/FA_special_guide.md` | 固定路径 |

**special guide 格式示例**：
```markdown
## 用例生成典型值和泛化概率参考规则
| 规则   | 典型值概率 | 泛化概率  | 
|---------------|---------------|---------------|
|默认  | 40% | 60% | 
```

**若文件中未定义泛化概率**：使用默认概率 **典型值 40%，泛化 60%**。

#### 2.2.2 泛化范围读取（优先级顺序）

每个维度因子的泛化范围按以下优先级获取：

| 优先级 | 来源 | 提取方式 | 示例 |
|--------|------|---------|------|
| **1** | special guide "典型值"表的"泛化范围"列 | 解析 `[min, max)` 或 `[min，max）` 格式 | B: `[1,1000]` → `(1, 1000)` |
| **2** | factor_definition.csv "泛化范围"列 | 解析 `[min, max)` 格式 | Q_S_interval: `[2,16),[16,2048)` |
| **3** | factor_definition.csv "约束说明"列 | 解析 `max >= name >= min` 格式 | block_size: `1024 >= block_size >= 16` → `(16, 1024)` |
| **4** | 无泛化范围 | 仅从典型值中选取 | D: 无泛化范围 → 只取典型值 |

**配置解析流程**：
```
对于每个维度因子：
  1. 读取 special guide 的"典型值"表
     ├── 获取该因子的"典型值"列 → 典型值列表
     └── 获取该因子的"泛化范围"列 → 泛化范围 (min, max)
  
  2. 若 special guide 中无泛化范围：
     ├── 读取 factor_definition.csv 的"泛化范围"列
     └── 若仍为空，解析"约束说明"列中的范围约束
  
  3. 构建维度配置：{'typical': [...], 'range': (min, max)}
```

#### 2.2.3 维度值选取逻辑

```python
def get_dimension_value(typical_values, range_tuple, typical_prob=0.4):
    """获取维度值：按配置概率取典型值或泛化范围随机"""
    # 按概率决定是否使用泛化
    if random.random() >= typical_prob and range_tuple:
        # 60% 概率：在泛化范围内随机
        min_val, max_val = range_tuple
        return random.randint(min_val, max_val - 1)
    elif typical_values:
        # 40% 概率：从典型值中选取
        return random.choice(typical_values)
    elif range_tuple:
        # 无典型值时，直接泛化
        min_val, max_val = range_tuple
        return random.randint(min_val, max_val - 1)
    else:
        return 1  # fallback

# === 内存约束检查函数（⚠️ 所有算子必须包含） ===
DTYPE_BYTES_MAP = {
    "FLOAT16": 2, "BFLOAT16": 2, "FLOAT32": 4, "FLOAT64": 8,
    "INT32": 4, "INT64": 8, "INT8": 1, "UINT8": 1, "BOOL": 1,
}

def estimate_memory_gb(test_B, test_Q_N, test_KV_N, Q_S, KV_S, D,
                       bpe, **kwargs):
    """估算当前用例的总 Tensor 内存（GB）
    
    ⚠️ 必须根据当前算子的 Tensor 列表适配此函数：
    - 必选 Tensor 始终计入
    - 可选 Tensor 根据属性值判断是否计入
    - 输出 Tensor 始终计入
    - 可选输出 Tensor 根据条件判断是否计入
    """
    query_bytes = test_B * test_Q_N * Q_S * D * bpe
    key_bytes = test_B * test_KV_N * KV_S * D * bpe
    value_bytes = key_bytes
    attn_out_bytes = query_bytes
    # 根据算子特性添加其他 Tensor（如 sparse_indices, rope 等）
    total = (query_bytes + key_bytes + value_bytes + attn_out_bytes)
    return total / (1024 ** 3)

def adjust_dims_for_memory(B, Q_N, KV_N, D, Q_S, KV_S,
                           layout_q, layout_kv, layout_out,
                           return_softmax_lse, tensor_dtype, max_gb,
                           B_typical, N_typical, B_range, N_range, typical_prob):
    """内存超限时自动降维度：优先降B → 再降Q_N/KV_N → 兜底"""
    dtype_str = get_tensor_dtype(tensor_dtype)
    bpe = DTYPE_BYTES_MAP.get(dtype_str, 2)
    
    mem = estimate_memory_gb(B, Q_N, KV_N, Q_S, KV_S, D, bpe)
    if mem <= max_gb:
        return B, Q_N, KV_N
    
    # 优先降 B
    target_ratio = max_gb / mem
    est_B = max(1, int(B * target_ratio * 0.95))
    for new_B in range(min(B, est_B + 3), 0, -1):
        if estimate_memory_gb(new_B, Q_N, KV_N, Q_S, KV_S, D, bpe) <= max_gb:
            return new_B, Q_N, KV_N
    
    # B=1仍超限 → 降 Q_N/KV_N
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
            if estimate_memory_gb(1, new_q_n, new_kv_n, Q_S, KV_S, D, bpe) <= max_gb:
                best_B = 1
                for test_B in range(2, B + 1):
                    if estimate_memory_gb(test_B, new_q_n, new_kv_n, Q_S, KV_S, D, bpe) <= max_gb:
                        best_B = test_B
                    else:
                        break
                return best_B, new_q_n, new_kv_n
    
    # 兜底
    return 1, 1, 1

# === 加载配置 ===
# special_guide 固定路径
special_guide_path = os.path.join(os.path.dirname(design_dir), '..', '..', '..', '.opencode', 'skills', 'fused-op-test-design', 'references', 'FA_special_guide.md')
guide_config = parse_special_guide(special_guide_path)
factor_ranges = parse_factor_definition_csv(os.path.join(design_dir, 'factor_definition.csv'))

# 构建各维度配置
B_CONFIG = get_dim_config('B', guide_config, factor_ranges)
N_CONFIG = get_dim_config('N', guide_config, factor_ranges)  # Q_N/KV_N 共用

# === 维度计算函数 ===
def get_qn(rel, kv_n, max_n=1000):
    if 'equal' in rel:
        return kv_n
    elif 'multiple' in rel:
        max_m = max(2, max_n // kv_n)
        m = random.randint(2, max_m)
        return m * kv_n
    return kv_n

# === Shape 推导函数（⚠️ 维度优先：Shape 由 dim_values + layout 推导得出） ===
# 先构造 dim_values 字典（所有独立维度值），再通过 layout 模板拼接为 Shape 字符串
# 禁止反向操作（先构造 shape 字符串再提取维度值）
def build_shape(layout, dim_values, template_map):
    """
    根据 layout 模板和已确定的维度值推导 Tensor Shape。
    dim_values: 已构建好的全部维度值字典，如 {'B':1, 'Q_S':16, 'Q_N':64, 'D':512, 'block_size':64, ...}
    template_map: layout → shape 模板映射，如 {'BSND': 'B,Q_S,Q_N,D', 'PA_BBND': 'num_blocks,block_size,KV_N,D'}
    返回: shape 字符串，如 '[1,16,64,512]'
    """
    template = template_map.get(layout, template_map.values()[0])
    for var in sorted(dim_values.keys(), key=len, reverse=True):
        template = template.replace(var, str(dim_values[var]))
    return '[' + template + ']'

# === 列顺序定义 ===
FIELDNAMES = [
    'testcase_name',
    # 维度轴
    'B', 'Q_N', 'KV_N', 'D', 'block_size', 'Q_S', 'KV_S',
    # Attr属性
    'mask_mode', 'layout_q', 'layout_kv', 'layout_out',
    'return_softmax_lse', 'deterministic',
    'win_left', 'win_right', 'max_seqlen_q', 'max_seqlen_kv', 'softmax_scale',
    # 输出Tensor（两列连续，无 _datarange）
    'attn_out_shape', 'attn_out_dtype',
    'softmax_lse_shape', 'softmax_lse_dtype',
    # 输入Tensor（三列连续，必选在前，可选在后）
    'q_shape', 'q_dtype', 'q_datarange',
    'k_shape', 'k_dtype', 'k_datarange',
    'v_shape', 'v_dtype', 'v_datarange',
    'block_table_shape', 'block_table_dtype', 'block_table_datarange',
    'cu_seqlens_q_shape', 'cu_seqlens_q_value', 'cu_seqlens_q_dtype', 'cu_seqlens_q_datarange',
    ...
]

# === 主处理流程 ===
with open('22_pairwise_result.csv') as f:
    rows = list(csv.DictReader(f, delimiter='\t'))

with open('22_raw_cases.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=FIELDNAMES)
    w.writeheader()
    for i, r in enumerate(rows, 1):
        # 使用配置驱动的维度值选取
        B = get_dimension_value(B_CONFIG['typical'], B_CONFIG['range'], guide_config['typical_prob'])
        KV_N = get_dimension_value(N_CONFIG['typical'], N_CONFIG['range'], guide_config['typical_prob'])
        Q_N = get_qn(r['Q_N_KV_N_relation'], KV_N)
        # ... 其他维度计算
        w.writerow(gen_row(i, r))
```

---

## 规则9：内存约束检查（⚠️ 强制规则，所有算子必须遵守）

### 9.1 核心原则

**所有算子的 raw_cases 生成脚本必须包含内存约束检查功能**，防止生成超出硬件内存限制的用例。

### 9.2 内存估算公式

总 Tensor 内存 ≈ Σ（所有传入 Tensor 的元素数量 × 该 Tensor dtype 的字节数）

**估算范围**：
- 必选输入 Tensor（始终计入）
- 可选输入 Tensor（当 PICT 存在性因子为 True 时计入）
- 输出 Tensor（始终计入）
- 可选输出 Tensor（当输出条件满足时计入）

**每个 Tensor 的内存**：
```
tensor_memory = product(shape_dimensions) × dtype_bytes_per_element
```

**dtype 字节数对照表**：

| dtype | 字节数 |
|-------|--------|
| FLOAT16 | 2 |
| BFLOAT16 | 2 |
| FLOAT32 | 4 |
| FLOAT64 | 8 |
| INT32 | 4 |
| INT64 | 8 |
| INT8 | 1 |
| UINT8 | 1 |

### 9.3 内存超限降维策略

当估算内存 > `max_memory_gb` 时，按以下优先级降维度：

| 优先级 | 降维策略 | 说明 |
|--------|---------|------|
| **1** | 降 B | 内存线性于 B，从估算比例附近搜索最大可行 B |
| **2** | 降 Q_N/KV_N（或其他头数维度） | 从典型值中选最大满足约束的组合 |
| **3** | 兜底 | B=1, 最小头数 |

**降 B 流程**：
```python
target_ratio = max_memory_gb / current_memory_gb
est_B = max(1, int(B * target_ratio * 0.95))

for new_B in range(min(B, est_B + 3), 0, -1):
    if estimate_memory(new_B, Q_N, KV_N) <= max_memory_gb:
        return new_B, Q_N, KV_N
```

**降头数流程**（B=1仍超限时）：
```python
for new_kv_n in valid_kv_n_values:
    for new_q_n in valid_q_n_values:
        if estimate_memory(1, new_q_n, new_kv_n) <= max_memory_gb:
            best_B = find_max_B(new_q_n, new_kv_n)
            return best_B, new_q_n, new_kv_n
```

**兜底**：`return 1, min_q_n, min_kv_n`

### 9.4 脚本接口要求

**脚本必须支持第4个可选参数 `max_memory_gb`**：

```bash
python3 gen_{op}_raw_cases.py <operator_name> <pict_file> [base_dir] [max_memory_gb]
```

| 参数 | 说明 | 示例 |
|------|------|------|
| operator_name | 算子名称 | `npu_sparse_flash_attention` |
| pict_file | PICT结果文件名 | `22_pairwise_result.csv` |
| base_dir | 测试设计根目录 | `./inputs` |
| max_memory_gb | 可选，总tensor内存上限(GB) | `102.4` |

**不传入 max_memory_gb 时**：跳过内存检查，直接生成用例（适用于 22 用例，组合数较少）。

**传入 max_memory_gb 时**：对每条用例执行内存估算，超限时自动降维，并打印调整统计。

### 9.5 不同算子的内存估算适配

不同算子的 Tensor 列表不同，`estimate_memory_gb` 函数必须适配当前算子的所有 Tensor：

| 算子 | 主要大 Tensor | 特殊考虑 |
|------|-------------|---------|
| npu_flash_attn | q, k, v, attn_out | softmax_lse（条件输出） |
| npu_sparse_flash_attention | query, key, value, attention_out, sparse_indices | attention_mode=2时含query_rope/key_rope；sparse_indices固定INT32 |
| 其他算子 | 根据接口文档确定 | 可选Tensor需判断存在性 |

**通用原则**：
- `estimate_memory_gb` 函数的参数应包含当前算子所有影响内存的维度值和属性值
- 对于条件性 Tensor（如 MLA-absorb 模式的 rope Tensor），需根据属性值判断是否计入内存
- INT32 Tensor（如 sparse_indices、block_table）虽单个元素较小，但总元素数可能很大，**不可忽略**

### 9.6 生成后内存验证（必须执行）

生成 raw_cases 后，必须验证所有用例的估算内存 ≤ `max_memory_gb`（允许 5% 误差，因 sparse_size 等维度可能随机）：

```python
for row in raw_cases:
    total_gb = estimate_all_tensor_memory(row)
    if total_gb > max_memory_gb * 1.05:
        print(f'WARNING: Row {row["testcase_name"]} memory {total_gb:.1f}GB exceeds limit')
```

### 9.7 执行建议

| 用例集 | 建议 |
|--------|------|
| 22（L0） | 通常组合数少，可不传 `max_memory_gb`，或传入较大值（如 102.4） |
| 33（L1） | **必须传入 `max_memory_gb`**，建议值 102.4GB |

---

## 规则10：序列等长因子处理（通用规则）

### 10.1 序列等长因子定义

对于涉及序列长度的算子，需提取**序列等长因子**，表示每个batch的序列长度S是否相等：

| 因子名称 | 因子取值 | 说明 |
|---------|---------|------|
| `q_seq_equal_len` | 等长, 不等长 | Q序列各batch长度是否相等 |
| `kv_seq_equal_len` | 等长, 不等长 | KV序列各batch长度是否相等 |

**语义**：
- **等长**：每个batch的S值相同，如 B=4，每个batch都是 S=256
- **不等长**：每个batch的S值不同，随机生成即可，自然大部分不同

### 10.2 cu_seqlens value 生成规则

`cu_seqlens` 表示累积序列长度，长度为 B+1，首元素为0，末元素为各batch序列长度的累加和。

> **⚠️ 值列表输出禁止缩写（强制规则）**：生成的 `cu_seqlens_value` **必须完整展开每个元素**，严禁使用省略号 `...`（如 `[0, 256, ..., 1024]`）或乘法表达式（如 `[256]*4`）等缩写格式。算子接口无法识别这些缩写，必须输出完整值列表。所有 `_value` 列统一通过 `format_value_list()` 函数格式化输出。

| 等长因子 | 生成方式 | 示例（B=4, 各batch S值） |
|---------|---------|------------------------|
| **等长** | 等差数列，每步增加相同的 S 值 | `[0, 256, 512, 768, 1024]` |
| **不等长** | 随机分配各batch的S值，累加得到cu_seqlens | `[0, 200, 500, 756, 1024]` |

**生成逻辑**：
```python
def build_cu_seqlens_value(B, per_seq_len, equal_len='等长'):
    if equal_len == '等长':
        # 等差数列
        values = [i * per_seq_len for i in range(B + 1)]
    else:
        # 随机分配各batch的S值
        batch_s = [random.randint(1, per_seq_len * 2) for _ in range(B)]
        total = sum(batch_s)
        # 归一化到目标总和
        target = B * per_seq_len
        batch_s = [max(1, int(s / sum(batch_s) * target)) for s in batch_s]
        # 调整最后一个值使总和正确
        batch_s[-1] = target - sum(batch_s[:-1])
        # 计算累积和
        values = [0]
        for s in batch_s:
            values.append(values[-1] + s)
    return '[' + ','.join(str(v) for v in values) + ']'
```

### 10.3 seqused value 生成规则

`seqused` 表示每个batch实际使用的序列长度，长度为 B，每个值 ≤ Q_S/KV_S。

> **⚠️ 值列表输出禁止缩写（强制规则）**：生成的 `seqused_value` **必须完整展开每个元素**，严禁使用省略号 `...`（如 `[256, ..., 256]`）或乘法表达式（如 `[256]*4`）等缩写格式。算子接口无法识别这些缩写，必须输出完整值列表。所有 `_value` 列统一通过 `format_value_list()` 函数格式化输出。

| 等长因子 | 生成方式 | 示例（B=4, Q_S=256） |
|---------|---------|---------------------|
| **等长** | 所有batch的S值相同 | `[256, 256, 256, 256]` |
| **不等长** | 随机生成 [0, Q_S] 范围内的值，但必须有一个batch的值等于max_s | `[0, 245, 256, 200]`（至少一个值为256） |

**生成逻辑**：
```python
def build_seqused_value(B, max_s, equal_len='等长'):
    if equal_len == '等长':
        values = [max_s] * B
    else:
        values = [random.randint(0, max_s) for _ in range(B)]
        values[random.randint(0, B - 1)] = max_s  # 确保至少一个batch等于max_s
    return format_value_list(values)
```

### 10.4 序列值列表格式化规则（⚠️ 强制规则，适用所有 `_value` 列）

**核心原则**：所有序列类 Tensor 的 `_value` 列（`cu_seqlens_q_value`、`cu_seqlens_kv_value`、`seqused_q_value`、`seqused_kv_value`、`cache_seqlens_value` 等）**必须输出完整展开的值列表**，**严禁**使用任何缩写格式。算子接口无法识别缩写，会导致用例执行失败。

**禁止的缩写格式**：
| 缩写类型 | 错误示例 | 说明 |
|---------|---------|------|
| 省略号 | `[0, 256, 512, ..., 1024]` | 接口无法推断省略部分 |
| 乘法表达式 | `[256]*4` 或 `[256*4]` | 接口不解析 Python 表达式 |
| 范围表达式 | `[0:1024:256]` | 接口不解析切片语法 |

**正确写法**：每个元素显式列出，如 `[0, 256, 512, 768, 1024]`。

**统一格式化函数**（所有生成脚本必须实现并调用）：
```python
def format_value_list(values):
    """格式化值列表, 输出完整明确的值, 符合接口传参要求
    注意: 不使用省略号(...)和乘法表达式(v*count)等缩写格式,
    接口无法识别这些缩写, 必须输出完整值列表。
    """
    return '[' + ','.join(str(v) for v in values) + ']'
```

所有 `build_cu_seqlens_value()`、`build_seqused_value()` 等序列值生成函数的返回值**必须经过** `format_value_list()` 格式化后写入 CSV。

> **⚠️ CSV 分隔符规则（强制）**：所有生成的 CSV 文件**必须使用逗号 `,` 作为字段分隔符**，严禁使用 Tab（`\t`）。读取 PICT 工具的 Tab 分隔输出时指定 `delimiter='\t'`，但写出所有 CSV 时使用默认逗号分隔并指定 `encoding='utf-8-sig'`。

---

## 规则11：Q_T/KV_T 从 cu_seqlens 推导（通用规则）

### 11.1 推导原则

**Q_T/KV_T 必须从 `cu_seqlens` 的最后一个值推导**，而不是直接用 `B × S` 计算。

| 场景 | 推导方式 |
|------|---------|
| cu_seqlens 传入 | Q_T = cu_seqlens_q_value[-1]（累加和） |
| cu_seqlens 不传入 | Q_T = B × Q_S（降级处理） |

### 11.2 生成顺序

在用例生成脚本中，必须按以下顺序处理：

```
1. 先生成 cu_seqlens_q_value 和 cu_seqlens_kv_value
2. 从 cu_seqlens 最后一个值提取 Q_T 和 KV_T
3. 用 Q_T/KV_T 构建 TND 模式的 Tensor shape
```

**示例**：
```python
# 步骤1：生成 cu_seqlens value
cu_q_val = build_cu_seqlens_value(B, Q_S, q_seq_equal_len)

# 步骤2：推导 Q_T
Q_T = eval(cu_q_val)[-1]  # 取最后一个元素

# 步骤3：构建 TND 模式的 shape
if layout_q == 'TND':
    q_shape = f'[{Q_T},{Q_N},{D}]'
```

### 11.3 一致性约束

| 约束项 | 判定标准 |
|--------|---------|
| cu_seqlens 最后值 = Q_T | `cu_seqlens_q_value[-1] == B个batch的S值累加和` |
| cu_seqlens 最后值 = KV_T | `cu_seqlens_kv_value[-1] == B个batch的KV_S值累加和` |
| seqused 每个值 ≤ Q_S | `all(v <= Q_S for v in seqused_q_value)` |
| seqused 每个值 ≤ KV_S | `all(v <= KV_S for v in seqused_kv_value)` |

---

## 规则12：维度关系因子约束体现（通用规则）

### 12.1 约束体现原则

PICT 输出的维度关系因子（如 `Q_S_KV_S_relation`）必须在最终用例的维度值中严格体现。

| 关系因子 | 取值 | 维度值约束 |
|---------|------|-----------|
| `Q_S_KV_S_relation` | `Q_S_equal_KV_S` | Q_S = KV_S |
| `Q_S_KV_S_relation` | `Q_S_not_equal_KV_S` | Q_S ≠ KV_S（随机决定Q_S>KV_S或Q_S<KV_S） |
| `Q_N_KV_N_relation` | `Q_N_equal_KV_N` | Q_N = KV_N |
| `Q_N_KV_N_relation` | `Q_N_multiple_KV_N` | Q_N = M × KV_N（M≥2，Q_N≤泛化上限） |

**⚠️ 序列长度关系因子强制规则**：涉及序列长度（S/Seq/Q_S/KV_S等）的关系因子，取值仅包含 `equal` 和 `not_equal`，禁止使用 `greater`/`less`。详见 FA_special_guide.md 统一规则。

### 12.2 实现要求

在用例生成脚本中，必须根据关系因子计算关联维度值：

```python
def get_kvs(qs, relation, kv_s_interval, kv_s_typical_map, kv_s_range_map, typical_prob):
    if 'equal' in relation:
        return qs
    elif 'not_equal' in relation:
        kv_s_base = get_seq_length_from_interval(kv_s_interval, kv_s_typical_map, kv_s_range_map, typical_prob)
        if kv_s_base == qs:
            if random.random() < 0.5:
                kv_s_base = qs + random.randint(1, max(1, qs // 10 + 1))
            else:
                kv_s_base = max(1, qs - random.randint(1, max(1, qs // 10 + 1)))
        return kv_s_base
    return qs
```

**边界处理**：当 Q_S=1 且关系为 `not_equal` 时，KV_S只能大于Q_S，即 KV_S = Q_S + offset。

---

## 规则13：PagedAttention 模式 num_blocks 计算

**核心原则**：`num_blocks = 所有 batch 的 block 数之和`

每个 batch 需要的 block 数 = `ceil(batch_seq_len / block_size)`

```
num_blocks = Σ ceil(batch_i_seq_len / block_size)   for i in 1..B
```

### 13.1 数据来源优先级

| 优先级 | 数据来源 | 获取方式 | 适用场景 |
|--------|---------|---------|---------|
| **1** | `seqused` / `actual_seq_lengths` | 直接使用，每个元素即一个 batch 的序列长度 | TND 模式或变长序列 |
| **2** | `cu_seqlens` | 差分计算：`batch_i_len = cu_seqlens[i] - cu_seqlens[i-1]` | TND 模式或变长序列 |
| **3** | 默认等长 | `batch_i_len = S`（所有 batch 长度相同） | BSND 模式或无变长信息 |

### 13.2 计算流程

```
1. 获取每 batch 序列长度列表 [s1, s2, ..., sB]
   ├── 优先使用 seqused/actual_seq_lengths 的值
   ├── 其次使用 cu_seqlens 差分：s_i = cu_seqlens[i] - cu_seqlens[i-1]
   └── 最后默认等长：s_i = S

2. 计算 num_blocks
   num_blocks = sum(ceil(s_i / block_size) for s_i in batch_seq_lengths)
```

### 13.3 代码模板

```python
def calc_num_blocks(batch_seq_lengths, block_size):
    """计算 PagedAttention 场景下的 block 总数"""
    return sum((s + block_size - 1) // block_size for s in batch_seq_lengths)

def get_batch_seq_lengths_from_cu_seqlens(cu_seqlens):
    """从累积序列长度差分得到每 batch 序列长度"""
    return [cu_seqlens[i] - cu_seqlens[i-1] for i in range(1, len(cu_seqlens))]
```

### 13.4 实例化示例

| 场景 | B | block_size | 数据来源 | batch_seq_lengths | num_blocks 计算 |
|------|---|-----------|---------|-------------------|----------------|
| 等长 | 4 | 16 | 默认 S=256 | [256, 256, 256, 256] | 16+16+16+16 = **64** |
| 不等长 (seqused) | 4 | 16 | seqused=[200,300,256,280] | [200, 300, 256, 280] | 13+19+16+18 = **66** |
| 不等长 (cu_seqlens) | 4 | 16 | cu=[0,200,500,756,1036] | [200, 300, 256, 280] | 13+19+16+18 = **66** |

### 13.5 常见错误

| 错误做法 | 根因 | 正确做法 |
|---------|------|---------|
| `num_blocks = ceil(B*S / block_size)` | 用总 token 数除以 block_size | 先分 batch 计算再累加 |
| `num_blocks = B * ceil(S / block_size)` | 假设所有 batch 等长 | 使用实际每 batch 长度 |
| `num_blocks = ceil(KV_T / block_size)` | KV_T 是累加和，不能直接除 | 差分后分别计算 |

### 13.6 验证清单

生成用例后必须验证：

```python
# 1. 从 k_shape 提取实际 num_blocks
actual_blocks = eval(k_shape)[0]  # PA_BBND/PA_BNBD 的第一维

# 2. 根据 seqused/cu_seqlens 计算期望值
if seqused_kv_value:
    seq_lengths = eval(seqused_kv_value)
elif cu_seqlens_kv_value:
    cu = eval(cu_seqlens_kv_value)
    seq_lengths = [cu[i] - cu[i-1] for i in range(1, len(cu))]
else:
    seq_lengths = [KV_S] * B

expected_blocks = sum((s + block_size - 1) // block_size for s in seq_lengths)

# 3. 验证
assert actual_blocks == expected_blocks, f"num_blocks mismatch: {actual_blocks} != {expected_blocks}"
```

---

## ⚠️ 生成后验证清单（必须执行）

生成 raw_cases 后，必须逐项核对以下清单：

### 文件输出验证

| 检查项 | 判定标准 | 验证命令 |
|--------|---------|---------|
| L0 22_raw_cases.csv 存在 | `testcases/` 目录下存在 `L0_{op}_22_raw_cases.csv` | `ls testcases/L0_{op}_22_raw_cases.csv` |
| L1 22_raw_cases.csv 存在 | `testcases/` 目录下存在 `L1_{op}_22_raw_cases.csv` | `ls testcases/L1_{op}_22_raw_cases.csv` |
| L1 33_raw_cases.csv 存在 | `testcases/` 目录下存在 `L1_{op}_33_raw_cases.csv` | `ls testcases/L1_{op}_33_raw_cases.csv` |
| L0 l0_functional.csv 存在 | `testcases/` 目录下存在 `L0_{op}_l0_functional.csv` | `ls testcases/L0_{op}_l0_functional.csv` |
| L1 l1_functional.csv 存在 | `testcases/` 目录下存在 `L1_{op}_l1_functional.csv` | `ls testcases/L1_{op}_l1_functional.csv` |
| 文件命名符合L0/L1规则 | 所有文件以 `L0_` 或 `L1_` 前缀命名 | 检查testcases目录下无无前缀文件 |
| testcase_name格式正确 | 统一新格式：`{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别(network_fuzz/L1_fuzz)+7个维度值+layoutQ+layoutKv+编号`（如 `QFMLA_Decode_FP8e4m3_Qm1_network_fuzz_256_8_1_2_16384_128_128_BNSD_PABBND_000142`） | 检查CSV中testcase_name列 |

### ⚠️ CSV 编码验证（必须执行）

**核心原则**：所有生成的 CSV 文件**必须使用 `utf-8-sig` 编码**（带 BOM 的 UTF-8），确保 Excel 打开时中文不乱码。

| 检查项 | 判定标准 | 验证/修复命令 |
|--------|---------|--------------|
| 编码为 UTF-8 with BOM | 文件开头有 BOM 标记 (`EF BB BF`) | 见下方批量转换脚本 |

**批量编码转换脚本**（生成所有 CSV 后必须执行）：
```bash
python3 -c "
import os, glob

# 转换 testcases/ 目录下所有 CSV
for csv_file in glob.glob('testcases/*.csv'):
    with open(csv_file, 'r', encoding='utf-8') as f:
        content = f.read()
    with open(csv_file, 'w', encoding='utf-8-sig', newline='') as f:
        f.write(content)
    print(f'Converted: {csv_file}')

# 转换 design/ 目录下所有 CSV
for csv_file in glob.glob('design/*.csv'):
    with open(csv_file, 'r', encoding='utf-8') as f:
        content = f.read()
    with open(csv_file, 'w', encoding='utf-8-sig', newline='') as f:
        f.write(content)
    print(f'Converted: {csv_file}')
"
```

**Python 生成脚本中直接指定编码**（推荐做法）：
```python
# raw_cases 生成时直接指定 utf-8-sig
with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
```

### Tensor 列格式验证

| 检查项 | 判定标准 | 验证方法 |
|--------|---------|---------|
| 无 True/False 列 | CSV 中不存在单独的 `{param}` 列（如 `block_table`）；输入Tensor仅 shape/dtype/datarange 三列，输出Tensor仅 shape/dtype 两列 | 检查列名 |
| Tensor列连续 | 输入Tensor的shape/dtype/datarange连续，输出Tensor的shape/dtype连续 | 检查列名顺序，如 `q_shape,q_dtype,q_datarange` 连续 |
| 序列类Tensor四列连续 | cu_seqlens_q/cu_seqlens_kv/seqused_q/seqused_kv 等 Tensor 按正常 Tensor 排列，生成 shape/value/dtype/datarange 四列连续（输入Tensor） | 检查列名顺序，如 `cu_seqlens_q_shape,cu_seqlens_q_value,cu_seqlens_q_dtype,cu_seqlens_q_datarange` 连续 |
| _value列填充正确 | 序列类Tensor传入时，_value列填入符合约束的具体值 | 检查值格式：cu_seqlens为累积列表，seqused为每batch长度列表 |
| _value列不传入时为空 | 序列类Tensor不传入时，_value列为空字符串 `""` | 抽样检查 False 行，_value列为空 |
| 输出Tensor在前 | 输出Tensor列排在输入Tensor列之前 | 检查列名顺序，如 `attn_out_shape` 在 `q_shape` 之前 |
| 必选 Tensor 始终有值 | q/k/v/attn_out 的 shape/dtype/datarange 列在所有行都非空 | 抽样检查，三列均非空 |
| 可选 Tensor False 时为空 | 当 PICT 存在性因子为 False 时，对应 shape/dtype/datarange 均为空字符串 `""` | 抽样检查 False 行，三列均为空 |
| 可选 Tensor True 时有值 | 当 PICT 存在性因子为 True 时，对应 shape/dtype/datarange 均有具体值 | 抽样检查 True 行，三列均非空 |
| 输出Tensor dtype推导正确 | attn_out_dtype跟随tensor_dtype，softmax_lse_dtype固定FLOAT32 | 检查输出Tensor dtype列是否与推导规则一致 |
| 输出Tensor shape推导正确 | 根据layout_out/return_softmax_lse等属性推导正确shape | 检查输出Tensor shape列是否与推导规则一致 |
| dtype为具体值 | q_dtype/k_dtype/v_dtype等为FLOAT16/BFLOAT16等具体值 | 检查列值，非引用tensor_dtype |
| datarange 匹配 dtype | FLOAT16/BFLOAT16 → `[-1, 1]`；INT32 → `[0, 100]`；INT8 → `[0, 1]`；输出Tensor无 datarange 列 | 检查输入Tensor datarange 列是否与 dtype 匹配 |

### ⚠️ 维度因子完整性验证（最高频错误，必须执行）

**核心原则**：raw_cases 中的维度轴值列必须与对应的 `L0/L1_factor_definition.csv` 中"维度"类别且"是否参与因子交互=no"的因子**完全一致**，不可遗漏、不可多余。

| 检查项 | 判定标准 | 验证方法 |
|--------|---------|---------|
| 维度因子无遗漏 | raw_cases 列名包含 factor_definition.csv 中所有"维度"类别且"是否参与因子交互=no"的因子 | 执行下方校验脚本 |
| 维度因子无多余 | raw_cases 中不存在 factor_definition.csv 未定义的维度列 | 执行下方校验脚本 |
| 维度列顺序正确 | raw_cases 中维度轴值列的顺序与 factor_definition.csv 中"维度"因子出现的顺序一致 | 检查列名顺序 |

**自动校验脚本**（生成 raw_cases 后必须执行）：
```bash
python3 -c "
import csv, sys

# 从 factor_definition.csv 提取维度轴值列
# 包含两类：1) 维度类别且no的因子  2) 序列长度区间类别的因子（需实例化为具体值列）
expected_dims = []
with open('design/L1_factor_definition.csv') as f:
    for row in csv.DictReader(f):
        cat = row['因子类别'].strip()
        interact = row['是否参与因子交互'].strip()
        name = row['因子名称'].strip()
        if cat == '维度' and interact == 'no':
            expected_dims.append(name)
        elif cat == '序列长度区间':
            expected_dims.append(name)

# 从 raw_cases 提取维度列（排除标识、Attr、Tensor列）
with open('testcases/L1_{op}_22_raw_cases.csv') as f:
    actual_cols = list(csv.DictReader(f).fieldnames)
tensor_suffixes = ['_shape','_dtype','_datarange','_value']  # 输出Tensor仅 _shape/_dtype（无 _datarange）
attr_names = {'mask_mode','layout_q','layout_kv','layout_out','return_softmax_lse','deterministic','win_left','win_right','max_seqlen_q','max_seqlen_kv','softmax_scale'}
actual_dims = [c for c in actual_cols if c != 'testcase_name' and c not in attr_names and not any(c.endswith(s) for s in tensor_suffixes)]

# 校验
missing = set(expected_dims) - set(actual_dims)
extra = set(actual_dims) - set(expected_dims)
if missing:
    print(f'FAIL: 缺失维度轴值列 {missing}'); sys.exit(1)
if extra:
    print(f'FAIL: 多余维度列 {extra}'); sys.exit(1)
if actual_dims != expected_dims:
    print(f'FAIL: 维度列顺序不一致，期望{expected_dims}，实际{actual_dims}'); sys.exit(1)
print(f'PASS: 维度轴值列完整且顺序正确: {expected_dims}')
"
```

### 列顺序验证

| 检查项 | 判定标准 |
|--------|---------|
| 列顺序正确 | testcase_name → 维度轴 → Attr属性 → 输出Tensor → 输入Tensor |
| Tensor列连续 | 输入Tensor的shape/dtype/datarange连续排列、输出Tensor的shape/dtype连续排列，非分组排列 |
| 输出Tensor在前 | 输出Tensor列排在输入Tensor列之前 |
| 无tensor_dtype列 | 不依赖单独的tensor_dtype列 |
| dtype为具体值 | q_dtype/k_dtype/v_dtype等为FLOAT16/BFLOAT16等具体值，非引用 |
| 列数正确 | 1(标识) + 维度轴数量 + Attr数量 + 3×Tensor数量 = 总列数 |

### 序列长度约束验证（新增）

| 检查项 | 判定标准 | 验证方法 |
|--------|---------|---------|
| Q_T 从 cu_seqlens 推导 | Q_T = cu_seqlens_q_value[-1]，而非 B×Q_S | 检查 TND 模式用例的 q_shape 中 Q_T 值 |
| KV_T 从 cu_seqlens 推导 | KV_T = cu_seqlens_kv_value[-1]，而非 B×KV_S | 检查 TND 模式用例的 k/v_shape 中 KV_T 值 |
| cu_seqlens 累加和正确 | cu_seqlens 最后值 = 各batch S值累加和 | `sum(相邻差值) == cu_seqlens[-1]` |
| seqused 值约束 | seqused 每个值 ≤ Q_S/KV_S | `all(v <= Q_S for v in seqused_q_value)` |
| 维度关系因子体现 | Q_S/KV_S 关系与 PICT 输出的关系因子一致 | 检查 `Q_S_KV_S_relation` 对应的维度值 |

---

## 规则14：FA_special_guide.md 算子特殊规则（⚠️ 强制规则）

### 14.1 核心原则

维度取值范围**优先从 factor_definition.csv 读取**。仅当 FA_special_guide.md 的"算子特殊规则"章节存在当前算子的特殊规则时，才在 raw_cases 生成脚本中实现该约束逻辑作为覆盖。

### 14.2 处理方式

脚本构建时由编写者阅读 FA_special_guide.md 的算子特殊规则，将规则翻译为代码逻辑直接写入脚本。**禁止运行时正则解析 FA_special_guide.md 的特殊规则**（用户写规则格式可能不规范，正则解析容易出错）。

### 14.3 L0因子定义CSV

生成 factor_definition.csv 后，必须检查 FA_special_guide.md 中当前算子是否有"L0因子表规则"子章节：
- **有** → 复制 factor_definition.csv 为 L0_factor_definition.csv，根据 L0 规则修改对应因子行的"因子取值"、"典型值"、"泛化范围"列
- **无** → 不生成 L0_factor_definition.csv

### 14.4 算子特殊规则示例

FA_special_guide.md 中格式：
```markdown
## 算子特殊规则
### sparse_flash_attention

#### 生成原始用例
1.当KVS>=64K或者QS>=64K,则B在1~2范围内
2.当KVS或者QS>=8K,B的范围在1~16范围内

#### L0因子表规则
| 字段   | 约束范围 |
| B      | 1~256    |
```

脚本中对应的代码逻辑（由编写者手动翻译，非正则解析）：
```python
if Q_S >= 65536 or KV_S >= 65536:
    b_effective_range = (1, 2)
elif Q_S >= 8192 or KV_S >= 8192:
    b_effective_range = (1, 16)
else:
    b_effective_range = B_range
```
