# 原始用例表生成规则（通用版）

本文档定义将 PICT 生成的抽象因子组合实例化为具体算子测试用例的通用规则，适用于任意算子。

## 核心原则

1. **规则透明**：所有规则直接写在代码中，不依赖黑盒脚本
2. **数据驱动**：从 `L1_factor_definition.csv` 或 `L0_factor_definition.csv` 自动提取配置，不硬编码
3. **逐行对应**：PICT 输出的每一行因子组合严格对应一条原始用例
4. **⚠️ 禁止修改 factor_definition.csv**：在生成原始用例的步骤中，**绝对不可以修改 L0/L1_factor_definition.csv 文件**。生成脚本必须适配现有的因子定义文件，而不是反过来修改因子定义来适配脚本。
5. **⚠️ L0/L1统一命名规则**：所有产物文件（design目录和testcases目录）必须以 `L0_` 或 `L1_` 前缀命名，禁止使用无前缀的旧命名。
6. **⚠️ testcase_name命名规则**：按《用例testcasename规范.txt》执行，格式为 `{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号`（如 `QFMLA_Decode_FP8e4m3_Qm1_network_fuzz_256_8_1_2_16384_128_128_BNSD_PABBND_000142`），详见下方"⚠️ testcase_name 命名规范"章节。

---

## ⚠️ L0/L1统一命名规则（强制，适用于所有算子）

**核心原则**：所有原始用例文件必须以 `L0_` 或 `L1_` 前缀命名，区分基础功能（L0）和泛化覆盖（L1）。

| 文件类型 | L0命名 | L1命名 |
|---------|--------|--------|
| raw_cases | `L0_{op}_22_raw_cases.xlsx` | `L1_{op}_22_raw_cases.xlsx`、`L1_{op}_33_raw_cases.xlsx` |
| ttk | `L0_{op}_22_ttk.csv` | `L1_{op}_22_ttk.csv`、`L1_{op}_33_ttk.csv` |
| aclnn_fuzz | `L0_{op}_22_aclnn_fuzz.xlsx` | `L1_{op}_22_aclnn_fuzz.xlsx`、`L1_{op}_33_aclnn_fuzz.xlsx` |
| functional | `L0_{op}_l0_functional.csv` | `L1_{op}_l1_functional.csv` |

**⚠️ testcase_name 命名规范（强制，适用于所有算子，遵循《用例testcasename规范.txt》，2026-11 统一版）**：

格式：`{算子名简写}+(Prefill/Decode)+{KV_Dtype}+{quantmode}+{用例级别}+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号`

示例：`QFMLA_Decode_FP8e4m3_Qm1_network_fuzz_256_8_1_2_16384_128_128_BNSD_PABBND_000142`

**各段说明**：

| 段 | 说明 | 取值示例 |
|----|------|---------|
| 算子名简写 | 取算子接口名每个单词首字母大写（`npu_` 前缀不计），与 operator_specs.json 第1层算子简写一致 | `QFA`(quant_flash_attn)、`QFMLA`(quant_flash_mla)、`FA`(flash_attn) |
| Prefill/Decode | 场景模式（Q_S>16 为 Prefill，Q_S≤16 为 Decode） | `Prefill`、`Decode` |
| KV_Dtype | KV 的 Dtype（简写），结合 quantmode 判定功能大类（简写表见下） | `BF16`、`FP8e4m3`、`FP4e2m1`、`hifloat8` |
| quantmode | 量化方式：`Qm`+接口 `quant_mode` 字段值；无 quant_mode 字段的算子固定 `NoQuant` | `Qm1`、`NoQuant` |
| 用例级别 | L0 用例为 `network_fuzz`，L1 用例为 `L1_fuzz` | `network_fuzz`、`L1_fuzz` |
| B / QN / kvN / QS / KVS / QKd / Vd | 7个维度值（B=batch, QN=Q_N, kvN=KV_N, QS=Q_S, KVS=KV_S, QKd=QK头维, Vd=V头维） | `256_8_1_2_16384_128_128` |
| layoutQ | Query 布局 | `BNSD`、`BSND`、`TND` |
| layoutKv | KV 布局（写入名称时去除值内下划线，如 `PA_BBND`→`PABBND`） | `BNSD`、`PABBND`、`PANZ` |
| 高阶特性 | 高阶特性标记（Maskmode：mask_mode≠0 时写 `Mm`+mask_mode 值），多个以下划线连接，无则为空（省略此段） | `Mm3`、空 |
| 编号 | 6位数字编号，全局唯一递增 | `000142` |

**KV_Dtype 命名要求**（⚠️ 简写**仅允许**用于 testcase_name 的 KV_Dtype 段；`{param}_dtype` 列一律写全称，见"表格格式强制规则"规则3）：

| 原始dtype | testcase_name中的命名 |
|-----------|---------------------|
| bf16 | `BF16` |
| fp16 | `FP16` |
| fp8 | `FP8e4m3` |
| hifp8 | `hifloat8` |
| fp4 | `FP4e2m1` |

**功能大类判定**：KV_Dtype 段与 quantmode 段组合判定功能大类（如 `FP8e4m3`+`Qm1` = FP8e4m3量化全量化，`FP4e2m1`+`Qm1` = FP4e2m1伪量化，`BF16`+`NoQuant` = 普通网络场景），不再单列"场景大类"段。

**生成脚本要求**：
```python
# testcase_name 生成示例（统一格式）
OP_ACRONYMS = {'mla': 'MLA', 'dsa': 'DSA', 'qbsa': 'QBSA', 'kda': 'KDA'}

def op_short_name(op_name):
    """算子名简写：取接口名每个单词首字母大写（npu_ 前缀不计）"""
    name = re.sub(r'^npu_', '', op_name.lower())
    return ''.join(OP_ACRONYMS.get(w, w[:1].upper()) for w in name.split('_') if w)

def build_testcase_name(op_name, level, kv_dtype, quant_mode,
                        B, Q_N, KV_N, Q_S, KV_S, QK_d, V_d,
                        layout_q, layout_kv, mask_mode, index):
    parts = [op_short_name(op_name)]                          # 算子名简写
    parts.append('Prefill' if Q_S > 16 else 'Decode')          # 场景模式
    parts.append(kv_dtype_short)                               # KV dtype 简写（如 FP8e4m3）
    parts.append(f'Qm{quant_mode}' if quant_mode is not None else 'NoQuant')  # quantmode
    parts.append('network_fuzz' if level == 'L0' else 'L1_fuzz')  # 用例级别
    parts.extend([str(B), str(Q_N), str(KV_N), str(Q_S), str(KV_S), str(QK_d), str(V_d)])
    parts.append(layout_q)
    parts.append(layout_kv.replace('_', ''))                   # PA_BBND → PABBND
    if mask_mode not in (None, '', '0'):
        parts.append(f'Mm{mask_mode}')                          # 高阶特性（Maskmode）
    parts.append(f'{index:06d}')                               # 6位编号
    return '_'.join(parts)
```

> **⚠️ 注意**：testcase_name 必须包含级别标记（用例级别段 `network_fuzz`/`L1_fuzz`），覆盖度评估脚本依赖此标记识别 L0/L1 功能用例。
>
> **覆盖度 0 格补充用例（统一并入本体系）**：补充用例同样按本格式逐段填写实际属性，仅**高阶特性段记 `sup`** 标识 0 格补充；级别段随缺口级别（L0 缺口→`network_fuzz`，L1 缺口→`L1_fuzz`）。示例：`FA_Prefill_BF16_NoQuant_L1_fuzz_4_8_1_1024_2048_128_128_BNSD_BNSD_sup_000201`。

**禁止使用无前缀的旧命名**（如 `22_raw_cases.xlsx`、`33_raw_cases.xlsx`）。

**无L0因子定义时**：L0用例使用L1因子定义和L1 PICT结果，仍以 `L0_` 前缀命名。

---

## 规则1：标准列顺序

所有算子的原始用例表必须严格遵循以下列顺序：

```
testcase_name → 维度轴 → Attr属性 → 输出Tensor → 输入Tensor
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
| 1 | 标识 | `testcase_name` | 用例唯一标识，按《用例testcasename规范.txt》格式 `{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号` |
| 2 | 维度轴值 | `B`, `Q_N`, `KV_N`, `Q_S`, `KV_S`, `D` 等 | 从 factor_definition.csv 的"维度"类别提取，按文档顺序排列 |
| 3 | Attr属性 | `mask_mode`, `layout_q`, `layout_kv` 等 | 所有非Tensor参数，按接口文档参数顺序排列 |
| 4 | 输出Tensor | `{param}_shape`, `{param}_dtype` | 每个输出Tensor拆分为**2列**，**shape/dtype连续排列**，**无 `_datarange` 列**（输出Tensor的datarange冗余） |
| 5 | 输入Tensor | `{param}_shape`, `{param}_dtype`, `{param}_datarange` | 每个输入Tensor拆分为3列，**shape/dtype/datarange连续排列**，必选在前、可选在后 |

### 1.2 核心原则

1. **输入Tensor参数拆分为3列**：`{param}_shape`、`{param}_dtype`、`{param}_datarange`；**输出Tensor参数拆分为2列**：`{param}_shape`、`{param}_dtype`（**无 `_datarange` 列**）
2. **连续排列**：输入Tensor的shape/dtype/datarange连续，输出Tensor的shape/dtype连续，**禁止**按shape/dtype/datarange分组排列
3. **序列长度Tensor额外列**：名称包含 `seqused`/`seqlens`/`cu_seqlens`/`actualseqlen` 的 Tensor，需额外生成 `{param}_value` 列，紧跟在 datarange 列之后
4. **输出Tensor在前**：输出Tensor列排在输入Tensor列之前
5. **输入Tensor在后**：必选输入Tensor在前，可选输入Tensor在后
6. **Attr属性在维度轴之后**：所有非Tensor参数排在维度轴之后、Tensor之前
7. **无tensor_dtype列**：不依赖单独的tensor_dtype列，q/k/v的dtype直接填写具体值（如FLOAT16/BFLOAT16）

### 1.3 错误示例对比

**错误做法（旧规则）**：
```
testcase_name, B, Q_N, KV_N, Q_S, KV_S, D,
q_shape, k_shape, v_shape, block_table_shape, ...,      ← 所有shape集中排列
q_dtype, k_dtype, v_dtype, block_table_dtype, ...,      ← 所有dtype集中排列
q_datarange, k_datarange, v_datarange, ...,             ← 所有datarange集中排列
tensor_dtype, mask_mode, layout_q, ...                  ← Attr属性在最后，且有tensor_dtype列
```

**正确做法（新规则）**：
```
testcase_name, B, Q_N, KV_N, Q_S, KV_S, D,
mask_mode, layout_q, layout_kv, ...,                    ← Attr属性在维度轴之后
attn_out_shape, attn_out_dtype,                         ← 输出Tensor在前，仅shape/dtype两列
softmax_lse_shape, softmax_lse_dtype,
q_shape, q_dtype, q_datarange,                          ← 输入Tensor在后，三列连续
k_shape, k_dtype, k_datarange,
v_shape, v_dtype, v_datarange,
block_table_shape, block_table_dtype, block_table_datarange,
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

### 2.1.1 区间因子命名规范（强制规则）

**核心原则**：所有表示区间范围的因子，名称必须遵循 `{维度值}_interval` 格式，与对应的维度值因子保持明确的映射关系。
- **⚠️ 维度名称必须严格依据算子文档定义**，严禁预设 `Q_S`、`KV_S` 等特定算子符号。
- 示例：若文档定义序列长度为 `S1`，则区间因子为 `S1_interval`；若为 `Seq`，则为 `Seq_interval`。

**三类区间因子**（来自 FA_special_guide.md "关键因子"章节）：

| 维度值因子（no） | 区间因子（yes） | 因子类别 | 取值 | 说明 |
|-----------------|----------------|---------|------|------|
| Q_S | Q_S_interval | 序列长度区间 | less16,less1024,less4096,less8192,less16K,less64K,less128K | Q_S 的序列长度区间 |
| KV_S | KV_S_interval | 序列长度区间 | less16,less1024,less4096,less8192,less16K,less64K,less128K | KV_S 的序列长度区间 |
| S1 | S1_interval | 序列长度区间 | 同上 | 文档定义的 Query 序列长度区间 |
| S2 | S2_interval | 序列长度区间 | 同上 | 文档定义的 Key 序列长度区间 |
| S | S_interval | 序列长度区间 | 同上 | 通用序列长度区间 |
| T | T_interval | 序列长度区间 | 同上 | 总序列长度区间 |
| B | B_interval | B轴长度区间 | Bless16,Bless32,Bless128,Bless256 | B 轴（batch）的长度区间 |
| Q_N/KV_N | GQA_interval | GQA区间 | Gless16,Gmore16 | 头数倍数（GQA/MQA）区间 |

**命名规则**：
1. **序列长度区间因子**：名称 = 对应维度值因子名称 + `_interval` 后缀，类别固定为 `序列长度区间`
2. **B轴长度区间因子**：名称固定为 `B_interval`，类别固定为 `B轴长度区间`
3. **GQA区间因子**：名称固定为 `GQA_interval`，类别固定为 `GQA区间`，**体现头数倍数关系（Q_N/KV_N），不单独定义 Q_N_KV_N_relation**
4. `是否参与因子交互` 均为 `yes`
5. 维度值因子类别固定为 `维度`，`是否参与因子交互=no`
6. 维度值因子与区间因子在 `factor_definition.csv` 中各占一行，职责分离：
   - **维度值因子行**：输出到 raw_cases 维度轴值列
   - **区间因子行**：参与 PICT 组合，驱动区间选取

**factor_definition.csv 示例**：
```csv
因子类别,因子名称,因子取值,典型值,泛化范围,约束说明,是否参与因子交互,dtype,shape
维度,Q_S,N/A,参考区间因子,N/A,Q_S维度值,no,N/A,N/A
序列长度区间,Q_S_interval,"less16,less1024,less4096,less8192,less16K,less64K,less128K","less16:2,3,less1024:256,512,less4096:1024,2048,less8192:4104,6144,less16K:9216,12288,less64K:32768,65536,less128K:75348,118811","[2,16),[17,1024),[1025,4096),[4097,8192),[8193,16384),[16385,65536),[65537,131072)",Q_S长度区间,yes,N/A,N/A
B轴长度区间,B_interval,"Bless16,Bless32,Bless128,Bless256","Bless16:1,2,3,4,5,6,7,8,9,10,11,12,16,Bless32:19,20,22,23,24,26,27,28,32,Bless128:35,36,37,40,43,44,46,48,63,64,72,96,120,128,Bless256:136,141,144,160,192,256","[1,16],[17,32],[33,128],[129,256]",B轴长度区间,yes,N/A,N/A
GQA区间,GQA_interval,"Gless16,Gmore16","Gless16:8,10,Gmore16:32,84,128","[1,16],[17,128]",GQA头数倍数区间,yes,N/A,N/A
```

**pairwise.txt 示例**：
```text
# 区间因子参与 PICT 组合
B_interval: Bless16, Bless32, Bless128, Bless256
GQA_interval: Gless16, Gmore16
Q_S_interval: less16, less1024, less4096, less8192, less16K, less64K, less128K

# 约束中使用区间因子名称
IF [Q_S_KV_S_relation] = "Q_S_equal_KV_S" THEN [Q_S_interval] = [KV_S_interval];
```

**用例生成脚本处理逻辑**：
```python
# 从 PICT 结果读取区间因子
q_seq_level = row['Q_S_interval']  # 如 'less1024'
b_level = row['B_interval']        # 如 'Bless16'
gqa_level = row['GQA_interval']    # 如 'Gless16'

# 从 interval_map 中解析典型值/泛化范围，计算具体维度值
Q_S = get_seq_length_from_interval(q_seq_level, interval_map['Q_S_interval'])
B = get_seq_length_from_interval(b_level, interval_map['B_interval'])
KV_N = get_seq_length_from_interval(gqa_level, interval_map['GQA_interval'])

# 输出到 raw_cases 的维度轴值列
result['Q_S'] = Q_S  # 如 256
result['B'] = B      # 如 8
result['KV_N'] = KV_N  # 如 10
```

### 2.2 维度值泛化规则（⚠️ 强制规则）

**核心原则**：所有维度因子（no）的取值必须遵循 **FA_special_guide.md 中的用例生成典型值和泛化概率参考规则**，不可仅从典型值中随机选取。**泛化范围统一使用 FA_special_guide.md 给定的值**（如 B 轴长度区间 Bless256 的 `[129,256]`），不在 factor_definition.csv 中根据算子特性缩小范围——内存超限问题由 `adjust_dims_for_memory` 函数在 raw_cases 生成时自动处理。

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
| L1 默认  | 40% | 60% |
| L0 默认  | 60% | 40% |
```

**若文件中未定义泛化概率**：使用默认概率。
- **L1 用例**：典型值 40%，泛化 60%（侧重泛化覆盖，发现边界问题）
- **L0 用例**：典型值 60%，泛化 40%（⚠️ 当 FA_special_guide 给定了 L0 典型值时，L0 用例**60% 取典型值，40% 取泛化范围的值**，确保典型场景充分覆盖）

> **L0/L1 典型值概率差异说明**：L0 是关键场景用例集，应优先覆盖算子文档指定的典型值组合；L1 是泛化覆盖用例集，应优先泛化以发现边界问题。生成脚本需根据用例级别（L0/L1）读取不同的典型值概率配置。

#### 2.2.2 泛化范围读取（优先级顺序）

每个维度因子的泛化范围按以下优先级获取：

| 优先级 | 来源 | 提取方式 | 示例 |
|--------|------|---------|------|
| **1** | special guide "典型值"表的"泛化范围"列 | 解析 `[min, max)` 或 `[min，max）` 格式 | B_interval: Bless16 `[1,16]` → `(1, 16)` |
| **2** | factor_definition.csv "泛化范围"列 | 解析 `[min, max)` 格式 | Q_S_interval: `[2,16),[17,1024)` |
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

# 构建各维度配置（B/Q_N/KV_N 均通过区间因子驱动）
B_CONFIG = get_dim_config('B_interval', guide_config, factor_ranges)   # B轴长度区间
GQA_CONFIG = get_dim_config('GQA_interval', guide_config, factor_ranges)  # GQA头数倍数区间
N_CONFIG = get_dim_config('N', guide_config, factor_ranges)  # 头数通用典型值

# === 维度计算函数 ===
def get_qn(kv_n, max_n=128):
    # 头数倍数关系：Q_N = M × KV_N（M≥2），由 GQA 区间已确定 KV_N
    max_m = max(2, max_n // kv_n)
    m = random.randint(2, max_m)
    return m * kv_n

# === Shape 构建函数 ===
def build_shape(layout, dim_values, template_map):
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
    'cu_seqlens_q_shape', 'cu_seqlens_q_dtype', 'cu_seqlens_q_datarange', 'cu_seqlens_q_value',
    ...
]

# === 主处理流程 ===
with open('22_pairwise_result.csv') as f:
    rows = list(csv.DictReader(f, delimiter='\t'))

with open('22_raw_cases.xlsx', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=FIELDNAMES)
    w.writeheader()
    for i, r in enumerate(rows, 1):
        # 使用配置驱动的维度值选取（B/KV_N 由区间因子驱动）
        B = get_dimension_value(B_CONFIG['typical'], B_CONFIG['range'], guide_config['typical_prob'])
        KV_N = get_dimension_value(GQA_CONFIG['typical'], GQA_CONFIG['range'], guide_config['typical_prob'])
        Q_N = get_qn(KV_N)  # Q_N = M × KV_N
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

## 规则9.5：张量元素数约束（⚠️ 通用强制规则，所有算子必须遵守）

### 9.5.1 核心原则

**所有算子的 raw_cases 生成脚本必须包含张量元素数检查功能**，防止任一 tensor 的 shape 元素数乘积超过 `2^31`（2,147,483,648），避免运行时 32 位有符号整数溢出。

### 9.5.2 检查范围

所有必选/可选输入 Tensor、输出 Tensor 的 shape 元素数乘积均需检查。常见算子中最大的 tensor 通常为 q/k/v 和 attn_out。

### 9.5.3 元素数估算函数

```python
MAX_TENSOR_ELEMENTS = 2_147_483_648  # 2^31

def max_tensor_elements(B, Q_N, KV_N, D, Q_S, KV_S, block_size, layout_q, layout_kv,
                        quant_mode, batch_q_lengths, batch_kv_lengths,
                        return_softmax_lse, block_table_present):
    """返回 (最大tensor元素数, 超限tensor名称)。"""
    Q_T = sum(batch_q_lengths)
    KV_T = sum(batch_kv_lengths)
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
    upd(q_elems, 'attn_out')

    # k / v
    if layout_kv == 'TND':
        kv_elems = KV_T * KV_N * D
    elif layout_kv == 'PA_BNBD':
        nblocks = sum((s + block_size - 1) // block_size for s in batch_kv_lengths)
        kv_elems = nblocks * KV_N * block_size * D
    elif layout_kv == 'PA_BBND':
        nblocks = sum((s + block_size - 1) // block_size for s in batch_kv_lengths)
        kv_elems = nblocks * block_size * KV_N * D
    elif layout_kv == 'PA_NZ':
        nblocks = sum((s + block_size - 1) // block_size for s in batch_kv_lengths)
        kv_elems = nblocks * KV_N * (D // 32) * block_size * 32
    elif layout_kv == 'BSND':
        kv_elems = B * KV_S * KV_N * D
    else:  # BNSD
        kv_elems = B * KV_N * KV_S * D
    upd(kv_elems, 'k')
    upd(kv_elems, 'v')
    return max_e, which
```

### 9.5.4 超限降维策略（优先级）

当任一 tensor 元素数 > 2^31 时，按以下优先级降维：

| 优先级 | 策略 | 说明 |
|--------|------|------|
| **1** | 降 B | 内存线性于 B，从估算比例附近搜索最大可行 B |
| **2** | 降 Q_N/KV_N（或其他头数维度） | 保持 GQA 倍数关系（Q_N % KV_N == 0），B 回退到 1 后重新搜索最大可行 B |
| **3** | 降 Q_S/KV_S（或其他序列长度维度） | 保持 Q_S 与 KV_S 的等长关系 |
| **4** | 兜底 | B=1, Q_N=最小头数, Q_S=1 |

**⚠️ 使用最坏情况 Q_T = B×Q_S, KV_T = B×KV_S 做确定性检查**：

```python
def adjust_dims_for_tensor_limit(B, Q_N, KV_N, D, Q_S, KV_S, block_size, layout_q,
                                 layout_kv, quant_mode, return_softmax_lse):
    """任一 tensor 元素数不得超过 2^31。使用最坏情况 Q_T=B×Q_S 做确定性检查。"""
    rel_equal = (Q_S == KV_S)

    def worst_check(B, Q_N, KV_N, Q_S, KV_S):
        bq = [Q_S] * B
        bk = [KV_S] * B
        return max_tensor_elements(B, Q_N, KV_N, D, Q_S, KV_S, block_size,
                                   layout_q, layout_kv, quant_mode,
                                   bq, bk, return_softmax_lse, True)

    max_e, which = worst_check(B, Q_N, KV_N, Q_S, KV_S)
    if max_e <= MAX_TENSOR_ELEMENTS:
        return B, Q_N, KV_N, Q_S, KV_S

    # 优先级1：降 B
    if B > 1:
        ratio = MAX_TENSOR_ELEMENTS / max_e
        for new_B in range(max(1, int(B * ratio * 0.95)), 0, -1):
            if worst_check(new_B, Q_N, KV_N, Q_S, KV_S)[0] <= MAX_TENSOR_ELEMENTS:
                B = new_B
                max_e, _ = worst_check(B, Q_N, KV_N, Q_S, KV_S)
                break
    if max_e <= MAX_TENSOR_ELEMENTS:
        return B, Q_N, KV_N, Q_S, KV_S

    # 优先级2：降 Q_N/KV_N（保持 GQA 倍数关系）
    if Q_N > 1:
        for new_q_n in range(max(1, Q_N // 2), 0, -1):
            if new_q_n % KV_N != 0:
                continue
            if worst_check(1, new_q_n, KV_N, Q_S, KV_S)[0] <= MAX_TENSOR_ELEMENTS:
                Q_N = new_q_n
                # 重新搜索最大可行 B
                for try_B in range(2, B + 1):
                    if worst_check(try_B, Q_N, KV_N, Q_S, KV_S)[0] > MAX_TENSOR_ELEMENTS:
                        break
                    B = try_B
                max_e, _ = worst_check(B, Q_N, KV_N, Q_S, KV_S)
                break
    if max_e <= MAX_TENSOR_ELEMENTS:
        return B, Q_N, KV_N, Q_S, KV_S

    # 优先级3：降 Q_S/KV_S
    if Q_S > 1:
        for new_q_s in range(max(1, Q_S // 2), 0, -1):
            new_kv_s = new_q_s if rel_equal else KV_S
            if worst_check(1, Q_N, KV_N, new_q_s, new_kv_s)[0] <= MAX_TENSOR_ELEMENTS:
                return 1, Q_N, KV_N, new_q_s, new_kv_s

    # 兜底
    return 1, 1, 1, 1, 1
```

### 9.5.5 实现位置

在 raw_cases 生成脚本中，必须在 **Q_S/KV_S 生成之后、内存约束调整之后、序列长度 value 生成之前** 调用：

```python
# ⚠️ B-S 约束（通用）
...

# ⚠️ 内存约束调整
...

# ⚠️ 2^31 张量元素数约束（通用强制）
B, Q_N, KV_N, Q_S, KV_S = adjust_dims_for_tensor_limit(
    B, Q_N, KV_N, D, Q_S, KV_S, block_size, layout_q, layout_kv,
    quant_mode, return_softmax_lse
)

# 序列长度 value 生成
batch_q_lengths = build_seqused_value(B, Q_S, q_eq)
...
```

### 9.5.6 验证要求

生成 raw_cases 后，必须对每个用例的所有 tensor 执行元素数校验：

```python
# 2^31 校验
for tensor_name in ['q', 'k', 'v', 'attn_out', 'softmax_lse', 'block_table', 'attn_mask']:
    shape_str = rr.get(f'{tensor_name}_shape', '')
    if shape_str:
        shape = ast.literal_eval(shape_str)
        elems = 1
        for d in shape:
            elems *= d
        if elems > MAX_TENSOR_ELEMENTS:
            errors.append(f'[{name}] {tensor_name} 元素数 {elems} > 2^31')
```

---

## 规则10：每 batch 序列长度生成（变长 + 多分布覆盖，通用规则）

### 10.1 序列等长因子定义

对于涉及序列长度的算子，需提取**序列等长因子**，表示每个batch的序列长度S是否相等：

| 因子名称 | 因子取值 | 说明 |
|---------|---------|------|
| `q_seq_equal_len` | 等长, 不等长 | Q序列各batch长度是否相等 |
| `kv_seq_equal_len` | 等长, 不等长 | KV序列各batch长度是否相等 |

**语义**：
- **等长**：每个batch的S值相同，如 B=4，每个batch都是 S=256
- **不等长**：每个batch的S值不同，按分布模式生成（见 10.1.1）

**⚠️ 核心语义（S 与 Q_S/KV_S 列的关系）**：
- `Q_S`/`KV_S` 维度列 = 每 batch 长度的**上限**（`max(batch_lens) ≤ Q_S/KV_S 列值`）
- 每 batch 实际长度写入 `_value` 列（seqused_kv_value 逐元素 / cu_seqlens_q_value 差分）
- **每个 Batch 的 S 可以不相同**，只需保证每个 batch 的 S ≤ 对应 Q_S/KV_S 列值

### 10.1.1 batch 长度分布模式（⚠️ 强制规则，覆盖多种数据分布特点）

不等长场景下，batch 长度**必须覆盖多种数据分布**，禁止只使用单一均匀随机。按以下权重随机选取分布模式：

| 分布模式 | 权重 | 生成方式 | 特点 |
|---------|------|---------|------|
| `equal`（等长） | 30% | 所有 batch 取上限 S_max | 保留传统等长形态覆盖 |
| `uniform`（随机值/均匀分布） | 25% | [s_lo, S_max] 区间均匀随机 randint | 随机值覆盖 |
| `normal`（正态分布） | 20% | gauss(μ=(s_lo+S_max)/2, σ=(S_max-s_lo)/6)，截断到 [s_lo, S_max] | 中心聚集 + 两端稀疏 |
| `robust`（鲁棒性分布） | 15% | 边界值池 {S_max, S_max-1, S_max-2, s_lo, s_lo+1, 块对齐值} 混排，**必含 S_max 与 s_lo** | 边界聚焦，鲁棒性测试 |
| `discrete`（离散分布） | 10% | 典型离散点集 {2^k, sbs 倍数, S_max} 采样，必含 S_max | 离散点覆盖（块对齐/幂次） |

**强制约束**：
1. **所有值 ∈ [s_lo, S_max]**：任何分布模式生成的每个 batch 长度必须落在值域内（clamp 保证）
2. **必含上界**：robust/discrete 模式必须至少有一个 batch 值 = S_max（保证上限覆盖）
3. **变长行占比 ≥ 40%**：生成后断言"非全等行"（`len(set(batch_lens)) > 1`）占比不低于 40%
4. **分布模式种类 ≥ 3**：生成后断言实际出现的分布模式种类不低于 3（覆盖多样性）
5. **s_lo 下限语义**：Decode 场景 Q 下限=1；Prefill 场景 Q 下限=17（>16）；KV 下限可取 S_max//4 或 1
6. **Q/KV 覆盖约束**（attention 类算子）：每 batch KV 长度 ≥ 该 batch Q 长度（S2 覆盖 S1），同时 ≤ KV_S 硬上限；若 Q_S 列上限 > KV_S 列上限，Q 实际上限钳制到 kv_s

**生成逻辑**：
```python
def gen_batch_lengths(b, s_max, s_lo, rng, mode, sbs=None):
    """生成 B 个 batch 序列长度, 全部 ∈ [s_lo, s_max], 分布模式驱动。"""
    b = max(1, int(b))
    s_max = max(int(s_max), 1)
    s_lo = max(1, min(int(s_lo), s_max))
    if mode == 'equal' or s_max <= 1 or b == 1:
        return [s_max] * b
    if mode == 'uniform':
        vals = [rng.randint(s_lo, s_max) for _ in range(b)]
    elif mode == 'normal':
        mu = (s_lo + s_max) / 2.0
        sigma = max((s_max - s_lo) / 6.0, 0.5)
        vals = [int(min(max(round(rng.gauss(mu, sigma)), s_lo), s_max)) for _ in range(b)]
    elif mode == 'robust':
        pool = {s_max, max(s_lo, s_max - 1), max(s_lo, s_max - 2), s_lo, min(s_max, s_lo + 1)}
        if sbs and s_lo < sbs < s_max:
            pool.add(sbs); pool.add(min(s_max, 2 * sbs))
        vals = [rng.choice(sorted(pool)) for _ in range(b)]
        vals[rng.randrange(b)] = s_max          # 必含上界
        # 必含下界(替换第一个非上界元素)
    elif mode == 'discrete':
        cand = {s_max}
        v = 1
        while v < s_max:
            cand.add(v); v *= 2                 # 2 的幂
        if sbs:
            for k in range(1, s_max // sbs + 1):
                if s_lo <= k * sbs <= s_max:
                    cand.add(k * sbs)           # 块对齐值
        vals = [rng.choice(sorted(cand)) for _ in range(b)]
        vals[rng.randrange(b)] = s_max          # 必含上界
    return [int(min(max(v, s_lo), s_max)) for v in vals]

# 分布模式加权随机(禁止单一均匀随机)
SEQ_DIST_MODES = ('equal', 'uniform', 'normal', 'robust', 'discrete')
SEQ_DIST_WEIGHTS = (0.30, 0.25, 0.20, 0.15, 0.10)
```

**分布标注（可追溯性）**：当前行的分布模式写入 `custorm_info`（如 `dist=normal/robust`，q/kv 两段），便于生成后统计与覆盖度评估。

### 10.2 cu_seqlens value 生成规则

`cu_seqlens` 表示累积序列长度，长度为 B+1，首元素为0，末元素为各batch序列长度的累加和。

> **⚠️ 值列表输出禁止缩写（强制规则）**：生成的 `cu_seqlens_value` **必须完整展开每个元素**，严禁使用省略号 `...`（如 `[0, 256, ..., 1024]`）或乘法表达式（如 `[256]*4`）等缩写格式。算子接口无法识别这些缩写，必须输出完整值列表。所有 `_value` 列统一通过 `format_value_list()` 函数格式化输出。

| 等长因子 | 生成方式 | 示例（B=4, 各batch S值） |
|---------|---------|------------------------|
| **等长** | 等差数列，每步增加相同的 S 值 | `[0, 256, 512, 768, 1024]` |
| **不等长** | 先按 10.1.1 分布模式生成各batch的S值，再累加得到cu_seqlens | batch=[200,300,256,268] → `[0, 200, 500, 756, 1024]` |

**生成逻辑**：
```python
def build_cu_seqlens_value(batch_s):
    """batch_s: 10.1.1 生成的每 batch 长度列表(长度 B) → 累积长度(B+1, 首0)。"""
    values = [0]
    for s in batch_s:
        values.append(values[-1] + s)
    return format_value_list(values)
```

### 10.3 seqused value 生成规则

`seqused` 表示每个batch实际使用的序列长度，长度为 B，每个值 ≤ Q_S/KV_S。

> **⚠️ 值列表输出禁止缩写（强制规则）**：生成的 `seqused_value` **必须完整展开每个元素**，严禁使用省略号 `...`（如 `[256, ..., 256]`）或乘法表达式（如 `[256]*4`）等缩写格式。算子接口无法识别这些缩写，必须输出完整值列表。所有 `_value` 列统一通过 `format_value_list()` 函数格式化输出。

| 等长因子 | 生成方式 | 示例（B=4, Q_S=256） |
|---------|---------|---------------------|
| **等长** | 所有batch的S值相同 | `[256, 256, 256, 256]` |
| **不等长** | 按 10.1.1 分布模式生成 [s_lo, Q_S] 范围内的值，robust/discrete 必含上界 | `[128, 245, 256, 200]`（至少一个值为256） |

**生成逻辑**：
```python
def build_seqused_value(B, max_s, s_lo, rng, mode, sbs=None):
    return format_value_list(gen_batch_lengths(B, max_s, s_lo, rng, mode, sbs))
```

### 10.3.1 B 轴对齐强制校验（⚠️ 强制规则，2026-10新增）

**背景**：历史版本曾出现两个缺陷——① `seqused_kv_value` 在 B>64 时被截断为 64 个元素；② B 轴列值与 `_value` 列元素数不对应。以下校验**必须内置在生成脚本中**，任一违例 FAIL 终止：

| # | 校验项 | 规则 | 违例示例 |
|---|--------|------|---------|
| 1 | seqused 元素数 = B | `len(seqused_kv_value.split(',')) == B` | B=128 但 value 只有 64 个元素（截断残留） |
| 2 | cu_seqlens 元素数 = B+1 | `len(cu_seqlens_q_value.split(',')) == B + 1` | B=8 但 cu 只有 8 个元素（缺末值） |
| 3 | cu_seqlens 首元素 = 0 | `cu[0] == 0` | `cu = [1, 256, ...]` |
| 4 | cu_seqlens 非递减 | `all(cu[i] <= cu[i+1])` | `cu = [0, 500, 300, ...]` |
| 5 | cu_seqlens 末值 = T1 | `cu[-1] == q_shape[0]`（TND，规则11） | `cu[-1] != B×Q_S` 且 != Σ batch_lens |
| 6 | cu_seqlens 差分 ∈ [1, Q_S] | 每 batch 长度 = cu[i+1]-cu[i] ∈ [1, Q_S 列值] | 差分 0（空 batch）或 > Q_S |
| 7 | seqused 值域 | 每 batch 值 ∈ [1, KV_S 列值]（Q: [s_lo, Q_S]） | `seqused_kv_value` 含 0 或 > KV_S |
| 8 | 每 batch KV ≥ Q | attention 语义：`seqused_kv[i] >= cu_q_diff[i]`（S2 覆盖 S1） | 某 batch KV=64 但 Q=128 |
| 9 | 布局存在性 | TND → cu_seqlens_q 必传非空；BSND/BNSD → cu_seqlens_q 必须空 | BSND 行填了 cu_seqlens_q_value |
| 10 | xlsx 单元格上限 | `len(value_str) ≤ 32000`（xlsx 单元格 32767 字符硬限） | B=65536 时 seqused_kv_value 溢出 |

**xlsx 单元格上限收敛**：B 轴极大（如 1024/65536）导致 `_value` 列超 32767 字符时，**必须降 batch 数并同源重算全部 B 相关量**（batch_lens/cu_seqlens/T1/block_num/max_Qb/max_Kb/所有 shape），禁止只截断 value 字符串（会破坏 B 轴对齐）。

**校验逻辑**：
```python
def validate_batch_axis_align(rr, errors):
    b_v = int(rr['B'])
    kv_s_v = int(rr['KV_S'])
    qs_v = int(rr['Q_S'])
    skv_str = rr.get('seqused_kv_value') or ''
    cu_str = rr.get('cu_seqlens_q_value') or ''
    # (a) seqused_kv: B 元素, 值 ∈ [1, KV_S]
    if skv_str:
        skv_vals = [int(x) for x in skv_str.split(',')]
        if len(skv_vals) != b_v:
            errors.append('seqused_kv 元素数 %d != B %d' % (len(skv_vals), b_v))
        if any(v < 1 or v > kv_s_v for v in skv_vals):
            errors.append('seqused_kv 值域越界 [1, %d]' % kv_s_v)
    else:
        errors.append('seqused_kv_value 缺失(必传)')
    # (b) cu_seqlens_q: TND 时 B+1/首0/非递减/末值=T1; 非 TND 必须空
    if rr['layout_q'] == 'TND':
        cu_vals = [int(x) for x in cu_str.split(',')] if cu_str else []
        if len(cu_vals) != b_v + 1 or not cu_vals or cu_vals[0] != 0:
            errors.append('cu_seqlens_q 元素数/首元素错误')
        if any(cu_vals[i] > cu_vals[i+1] for i in range(len(cu_vals)-1)):
            errors.append('cu_seqlens_q 非递减违反')
        t1 = int(rr['q_shape'].split(',')[0])
        if cu_vals[-1] != t1:
            errors.append('cu_seqlens_q 末值 != T1')
        diffs = [cu_vals[i+1]-cu_vals[i] for i in range(len(cu_vals)-1)]
        if any(v < 1 or v > qs_v for v in diffs):
            errors.append('cu_seqlens_q 差分越界 [1, Q_S]')
        if len(skv_str.split(',')) == len(diffs):
            if any(k < q for k, q in zip([int(x) for x in skv_str.split(',')], diffs)):
                errors.append('存在 batch KV < Q')
    elif cu_str:
        errors.append('非 TND 不支持 cu_seqlens_q')
    # (c) xlsx 单元格上限
    for s in (skv_str, cu_str):
        if len(s) > 32000:
            errors.append('_value 列超 xlsx 单元格 32767 字符上限')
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

PICT 输出的维度关系因子（如 `Q_S_KV_S_relation`）和 GQA 区间因子（`GQA_interval`）必须在最终用例的维度值中严格体现。

| 因子 | 取值 | 维度值约束 |
|------|------|-----------|
| `Q_S_KV_S_relation` | `Q_S_equal_KV_S` | Q_S = KV_S |
| `Q_S_KV_S_relation` | `Q_S_not_equal_KV_S` | Q_S < KV_S（⚠️ 通用约束：存在 Q_S 和 KV_S 的算子必须满足 Q_S ≤ KV_S，不允许 Q_S > KV_S） |
| `GQA_interval` | `Gless16` | G = Q_N/KV_N ≤ 16，Q_N = G × KV_N |
| `GQA_interval` | `Gmore16` | G = Q_N/KV_N > 16，Q_N = G × KV_N |

**⚠️ 序列长度关系因子强制规则**：涉及序列长度（S/Seq/Q_S/KV_S等）的关系因子，取值仅包含 `equal` 和 `not_equal`，禁止使用 `greater`/`less`。详见 FA_special_guide.md 统一规则。

**⚠️ 头数倍数关系用 GQA 区间因子体现**：头数倍数关系（Q_N/KV_N）不再单独定义 `Q_N_KV_N_relation`，改用 `GQA_interval`（Gless16/Gmore16）体现。**GQA_interval 生成的值为 G = Q_N/KV_N 倍数，非 KV_N 本身**；KV_N 从 N 因子（FA_special_guide.md N 行）生成，Q_N = G × KV_N（受算子约束 Q_N ≤ 256、Q_N/KV_N ≤ 64、Q_N % KV_N == 0）。详见 FA_special_guide.md 关键因子。

### 12.2 实现要求

在用例生成脚本中，必须根据关系因子计算关联维度值：

```python
def get_kvs(qs, relation, kv_s_interval, kv_s_typical_map, kv_s_range_map, typical_prob):
    if 'equal' in relation:
        return qs
    elif 'not_equal' in relation:
        kv_s_base = get_seq_length_from_interval(kv_s_interval, kv_s_typical_map, kv_s_range_map, typical_prob)
        if kv_s_base < qs:
            kv_s_base = qs  # ⚠️ Q_S ≤ KV_S：不允许 Q_S > KV_S
        if kv_s_base == qs:
            kv_s_base = qs + random.randint(1, max(1, qs // 10 + 1))  # 仅允许 KV_S 大于 Q_S
        return kv_s_base
    return qs
```

**边界处理**：当 Q_S=1 且关系为 `not_equal` 时，KV_S 必定大于 Q_S，即 KV_S = Q_S + offset。

**⚠️ 通用约束（2026-09新增）**：所有存在 Q_S 和 KV_S 维度的算子，在用例生成时必须保证 **Q_S ≤ KV_S**。equal 场景自然满足（Q_S = KV_S），not_equal 场景必须确保 Q_S < KV_S（仅允许 KV_S 大于 Q_S，不允许 Q_S 大于 KV_S）。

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
| L0 22_raw_cases.xlsx 存在 | `testcases/` 目录下存在 `L0_{op}_22_raw_cases.xlsx` | `ls testcases/L0_{op}_22_raw_cases.xlsx` |
| L1 22_raw_cases.xlsx 存在 | `testcases/` 目录下存在 `L1_{op}_22_raw_cases.xlsx` | `ls testcases/L1_{op}_22_raw_cases.xlsx` |
| L1 33_raw_cases.xlsx 存在 | `testcases/` 目录下存在 `L1_{op}_33_raw_cases.xlsx` | `ls testcases/L1_{op}_33_raw_cases.xlsx` |
| L0 l0_functional.csv 存在 | `testcases/` 目录下存在 `L0_{op}_l0_functional.csv` | `ls testcases/L0_{op}_l0_functional.csv` |
| L1 l1_functional.csv 存在 | `testcases/` 目录下存在 `L1_{op}_l1_functional.csv` | `ls testcases/L1_{op}_l1_functional.csv` |
| 文件命名符合L0/L1规则 | 所有文件以 `L0_` 或 `L1_` 前缀命名 | 检查testcases目录下无无前缀文件 |
| testcase_name格式正确 | 按《用例testcasename规范.txt》格式，含 算子名简写+Prefill/Decode+KV_Dtype+quantmode+用例级别(network_fuzz/L1_fuzz)+7个维度值+layoutQ+layoutKv+编号 | 检查CSV中testcase_name列 |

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
| 无 True/False 列 | CSV 中不存在单独的 `{param}` 列（如 `block_table`）；输入Tensor仅 `{param}_shape/dtype/datarange` 三列，输出Tensor仅 `{param}_shape/dtype` 两列 | 检查列名，确认所有 Tensor 参数都已拆列 |
| Tensor列连续 | 输入Tensor的shape/dtype/datarange连续，输出Tensor的shape/dtype连续 | 检查列名顺序，如 `q_shape,q_dtype,q_datarange` 连续 |
| 序列长度Tensor含_value列 | cu_seqlens_q/cu_seqlens_kv/seqused_q/seqused_kv 等 Tensor 有对应的 `_value` 列 | 检查列名，确认存在 `cu_seqlens_q_value` 等列 |
| _value列位置正确 | `{param}_value` 列紧跟在 `{param}_datarange` 列之后 | 检查列名顺序 |
| _value列填充正确 | 序列长度Tensor传入时，_value列填入符合约束的具体值 | 检查值格式：cu_seqlens为累积列表，seqused为每batch长度列表 |
| _value列不传入时为空 | 序列长度Tensor不传入时，_value列为空字符串 `""` | 抽样检查 False 行，_value列为空 |
| 输出Tensor在前 | 输出Tensor列排在输入Tensor列之前 | 检查列名顺序，如 `attn_out_shape` 在 `q_shape` 之前 |
| 必选 Tensor 始终有值 | q/k/v/attn_out 的 shape/dtype/datarange 列在所有行都非空 | 抽样检查，三列均非空 |
| 可选 Tensor False 时为空 | 当 PICT 存在性因子为 False 时，对应 shape/dtype/datarange 均为空字符串 `""` | 抽样检查 False 行，三列均为空 |
| 可选 Tensor True 时有值 | 当 PICT 存在性因子为 True 时，对应 shape/dtype/datarange 均有具体值 | 抽样检查 True 行，三列均非空 |
| 输出Tensor dtype推导正确 | attn_out_dtype跟随tensor_dtype，softmax_lse_dtype固定FLOAT32 | 检查输出Tensor dtype列是否与推导规则一致 |
| 输出Tensor shape推导正确 | 根据layout_out/return_softmax_lse等属性推导正确shape | 检查输出Tensor shape列是否与推导规则一致 |
| dtype为具体值 | q_dtype/k_dtype/v_dtype等为 FLOAT8_E4M3FN/BFLOAT16/FLOAT32 等实际支持的全称具体值（见"表格格式强制规则"规则3） | 检查列值，非引用tensor_dtype，且为全称白名单值 |
| datarange 匹配 dtype | 按 [data_range_rules.md](data_range_rules.md) `GetDataRange` 频率加权选取（BF16/FP16→`-1,1` 等多种区间；INT32 索引类→`0,1` 高频），禁止全表单值 | 检查 datarange 列是否与 dtype 匹配且非单值 |

### ⚠️ Batch 轴对齐与变长分布验证（2026-10新增，必须执行）

**核心原则**：`cu_seqlens_q_value`/`seqused_kv_value` 等 `_value` 列的元素数必须与 Batch 轴精确对齐，且每 batch 长度满足值域约束并覆盖多种数据分布（详见规则 10.1.1/10.3.1）。

| 检查项 | 判定标准 | 验证方法 |
|--------|---------|---------|
| seqused 元素数 = B | `seqused_kv_value` 逗号分隔元素数 == B 列值 | 全表逐行校验（历史缺陷：B>64 截断为 64 个元素） |
| cu_seqlens 元素数 = B+1 | `cu_seqlens_q_value` 逗号分隔元素数 == B+1 | 全表逐行校验（TND 行） |
| cu_seqlens 结构合法 | 首元素=0、非递减、末元素=T1（=Σ batch_lens，非 B×S） | 全表逐行校验 |
| cu_seqlens 差分值域 | 每 batch 长度 = 差分 ∈ [1, Q_S 列值] | 全表逐行校验 |
| seqused 值域 | 每 batch 值 ∈ [1, KV_S 列值]（每 batch S ≤ 对应 KV_S） | 全表逐行校验 |
| 每 batch KV ≥ Q | `seqused_kv[i] >= cu_q_diff[i]`（attention 语义 S2 覆盖 S1） | 全表逐行校验 |
| 布局存在性 | TND→cu_seqlens_q 非空；BSND/BNSD→必须空 | 全表逐行校验 |
| 变长行占比 ≥ 40% | `len(set(batch_lens)) > 1` 的行数 / 总行数 ≥ 40% | 生成后统计断言 |
| 分布模式种类 ≥ 3 | 出现的分布模式（equal/uniform/normal/robust/discrete）≥ 3 种 | 从 `custorm_info` 的 `dist=` 标注统计 |
| xlsx 单元格上限 | 所有 `_value` 列字符串长度 ≤ 32000 | 全表逐行校验（B 轴极大时收敛） |
| block_num 从变长推导 | `block_num = Σ ceil(batch_kv_len / pa_block_size)`（规则13），非 `ceil(B×KV_S/bs)` | 抽查 blocknum 列与 seqused_kv_value 的一致性 |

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
# raw_cases 的维度轴值列 = "维度"类别且 no 的因子（B/Q_N/KV_N/Q_S/KV_S/D 等）
# 区间因子（序列长度区间/B轴长度区间/GQA区间）为辅助因子，不输出到 raw_cases
expected_dims = []
with open('design/L1_factor_definition.csv') as f:
    for row in csv.DictReader(f):
        cat = row['因子类别'].strip()
        interact = row['是否参与因子交互'].strip()
        name = row['因子名称'].strip()
        if cat == '维度' and interact == 'no':
            expected_dims.append(name)

# 从 raw_cases 提取维度列（排除标识、Attr、Tensor列）
with open('testcases/L1_{op}_22_raw_cases.xlsx') as f:
    actual_cols = list(csv.DictReader(f).fieldnames)
tensor_suffixes = ['_shape','_dtype','_datarange','_value']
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
| Tensor三列连续 | 每个Tensor的shape/dtype/datarange连续排列，非分组排列 |
| 输出Tensor在前 | 输出Tensor列排在输入Tensor列之前 |
| 无tensor_dtype列 | 不依赖单独的tensor_dtype列 |
| dtype为具体值 | q_dtype/k_dtype/v_dtype等为实际支持的全称类型具体值（FLOAT8_E4M3FN/BFLOAT16/FLOAT32 等），非引用 |
| 列数正确 | 1(标识) + 维度轴数量 + Attr数量 + 3×Tensor数量 = 总列数 |

### ⚠️ 表格格式强制规则（八项，违者生成 FAIL）

以下 8 项为 raw_cases 表格格式的硬性规则，生成脚本必须内置 `validate_table_format()` 校验，任一违例直接终止生成：

| # | 规则 | 错误示例 | 正确示例 | 校验方法 |
|---|------|---------|---------|---------|
| 1 | **不传参列必须空白**：可选 Tensor/属性不传入时，shape/dtype/datarange/value 四类列一律填空字符串 `""`，**禁止填 `None`/`none`/`NULL`/`null` 字面量** | `cu_seqlens_q_dtype= None` | `cu_seqlens_q_dtype= (空)` | 全表扫描 `_dtype/_datarange/_shape/_value` 列，值 ∈ {None,none,NULL,null,nan} 即 FAIL |
| 2 | **value 禁止简写**：`{param}_value` 列必须展开为逐元素逗号串，**禁止 `[x]*n` 重复简写与方括号** | `seqused_kv_value=[15138]*8` | `seqused_kv_value=15138,15138,15138,...`（B 维逐个） | 全表扫描 `_value` 列，含 `*` 或以 `[` 开头即 FAIL |
| 3 | **dtype 全称规范**（2026-10 更新，反转旧简写规则）：`{param}_dtype` 列必须写**实际支持的全称类型**——**FLOAT8_E4M3FN/FLOAT8_E8M0/BFLOAT16/FLOAT16/FLOAT32/INT32/INT64/UINT8**（与资料 01_parameter_description.md 一致），**禁止任何缩写/简写**（BF16/FP32/FP8_E4M3FN 等）；简写仅允许出现在 testcase_name 场景段（如 `Qm2_Mxfp8`、`BF16`，见命名规范） | `q_dtype=BF16`、`attn_out_dtype=FP32` | `q_dtype=FLOAT8_E4M3FN`、`attn_out_dtype=BFLOAT16` | 正则白名单 `^(FLOAT8_E4M3FN\|FLOAT8_E8M0\|BFLOAT16\|FLOAT16\|FLOAT32\|INT32\|INT64\|UINT8)$`（算子特有 dtype 可扩展白名单） |
| 4 | **shape 逗号分隔**：`{param}_shape` 列为逗号分隔整数（如 `2048,2048`），允许 `-1` 动态维占位（见下方"动态 shape 占位写法"），**禁止无逗号粘连与括号标识** | `attn_mask_shape=20482048`、`metadata_shape=(metadata_size)` | `attn_mask_shape=2048,2048`、`metadata_shape=-1,1` | 正则 `^-?\d+(,-?\d+)*$`；`(metadata_size)` 括号标识即 FAIL（提示改写 `-1,1`），无逗号的多位数即 FAIL |

**动态 shape 占位写法**（2026-10 更新，反转旧括号标识规则；运行时生成的 Tensor，用例层不可静态展开）：
某些输入 Tensor 的实际长度由配套元数据生成算子在**设备运行时**决定，用例层无法给出具体数值。
此类列填写 **`-1` 动态维占位**——动态维度写 `-1`，固定维写具体值。**所有算子的 `metadata_shape` 一律填 `-1,1`**（第 1 维动态长度，第 2 维=1），下游 data-driven 框架在运行时由元数据算子生成后回填实际长度：

| 参数 | shape 写法 | 语义 | 典型算子 |
|------|------|------|---------|
| `metadata_shape` | `-1,1` | 1D INT32 元数据，实际长度 = `8 + section_num×AIC_NUM×8 + AIV_NUM×8`，由 npu_quant_block_sparse_attn_metadata 运行时生成（section_num 记录在 metadata[0]） | QuantBlockSparseAttnMx 等带负载均衡元数据的算子（**所有算子统一此写法**） |

⚠️ 禁止把动态 shape 写成 `(metadata_size)` 等括号标识（下游无法解析，旧规则已废除）；也禁止虚构具体数值（运行时长度不固定，写死任何数值都与实际不符）。dtype/datarange 列照常填写（如 INT32 / `0,100`）。
| 5 | **datarange 数值对（输入Tensor）**：`{param}_datarange` 列为 `lo,hi` 数值对（无方括号，如 `0,100`），**禁止无逗号粘连**；输出Tensor无 `_datarange` 列；inf/nan 特殊值行（infnan 边界用例）除外 | `q_datarange=101000`、`sparse_seq_len_datarange=[0,64]` | `q_datarange=10,1000`、`sparse_seq_len_datarange=0,64` | 正则数值对 + inf/nan 分支；含 `[`/`]` 即 FAIL（与全表格式统一） |
| 6 | **CSV 引号保护 round-trip**：含逗号字段（shape/datarange/展开 value）写入时必须带 CSV 引号（`csv.QUOTE_MINIMAL` 自动加），生成后**重读文件逐行逐列比对**，任何失配即 FAIL（防止 Excel/工具解析时 `2048,2048` 错位粘连成 `20482048`） | 原始值 `2048,2048` 重读变 `2048`+`2048` 两列 | 写后重读 100% 一致 | `csv.DictReader` 重读，`orig[c] != back[c]` 即 FAIL |

| 7 | **仅 xlsx 交付（单一格式）**：raw_cases **只输出 `.xlsx`，不输出 CSV**（用户裁决）。openpyxl 写出，每格原子字符串值（含逗号字段天然不粘连，Excel 打开即正确），写后重读逐行逐列比对（xlsx round-trip）。脚本读回逻辑（L0 去重签名/汇总统计）也必须读 xlsx | 输出 CSV | `L0_{op}_22_raw_cases.xlsx`（仅此一个文件） | `openpyxl.load_workbook` 重读，单元格≠内存值即 FAIL |
| 8 | **B 轴对齐与变长分布**（2026-10新增）：`_value` 列元素数必须与 Batch 轴对齐（seqused=B 元素、cu_seqlens=B+1 元素），每 batch 值 ∈ 值域（Q: [s_lo,Q_S]，KV: [1,KV_S]），cu 首元素=0/非递减/末值=T1；变长行占比 ≥40%、分布模式 ≥3 种（equal/uniform/normal/robust/discrete）；xlsx 单元格 ≤32767 字符（超限降 B 同源重算，禁截断字符串）。详见规则 10.1.1/10.3.1 | B=128 但 seqused_kv_value 仅 64 元素（截断）；全表 batch 恒等长无变长 | seqused_kv_value 128 元素且值域合法；变长行 55%+ | `validate_batch_axis_align()` 逐行校验 + 生成后占比断言 |

> **规则 3 补充**：p_scale 等多 dtype 支持的参数，其 `_dtype` 列（全称写法）必须覆盖全部合法值（如 `FLOAT8_E8M0` 与 `FLOAT32` 双值，参考 QBSA 资料明确支持两种），禁止只取单一 dtype。

> **实现参考**：QuantBlockSparseAttnMx 生成器 `validate_table_format()`（规则1/2/3/5 正则白名单）+ 写后 round-trip 比对（规则6），位于 `output/QuantBlockSparseAttnMx/scripts/gen_qbsa_mx_raw_cases.py`。

### 序列长度约束验证（新增）

| 检查项 | 判定标准 | 验证方法 |
|--------|---------|---------|
| Q_T 从 cu_seqlens 推导 | Q_T = cu_seqlens_q_value[-1] = Σ batch_q_lens（变长），而非 B×Q_S | 检查 TND 模式用例的 q_shape 中 Q_T 值 |
| KV_T 从 cu_seqlens 推导 | KV_T = cu_seqlens_kv_value[-1]，而非 B×KV_S | 检查 TND 模式用例的 k/v_shape 中 KV_T 值 |
| cu_seqlens 累加和正确 | cu_seqlens 最后值 = 各batch S值累加和 | `sum(相邻差值) == cu_seqlens[-1]` |
| seqused 值约束 | seqused 每个值 ≤ Q_S/KV_S 列上限（每 batch S 可不同，仅约束 ≤ 上限） | `all(v <= Q_S for v in seqused_q_value)` |
| 每 batch 变长合法 | 每 batch 长度可不同（分布驱动），但均在 [s_lo, 上限] 值域内 | 见规则 10.3.1 B 轴对齐校验 |
| 维度关系因子体现 | Q_S/KV_S 关系与 PICT 输出的关系因子一致 | 检查 `Q_S_KV_S_relation` 对应的维度值 |
| **⚠️ Q_S ≤ KV_S 约束（通用强制）** | 存在 Q_S 和 KV_S 的算子必须满足 **Q_S ≤ KV_S**（not_equal 时 Q_S < KV_S，不允许 Q_S > KV_S）；Q_S 列上限 > KV_S 列时，batch Q 实际上限钳到 kv_s | `int(Q_S) <= int(KV_S)`，校验所有行 |

### ⚠️ 维度语义准确度校验（必须执行，最高频错误来源）

生成 raw_cases 后，必须对维度值及关键属性的**语义正确性**做校验，而非仅检查格式。以下为常见的语义错误及其校验方法：

#### 校验项1：GQA 头数倍数关系

**判定标准**：`Q_N == G × KV_N`，其中 G = Q_N/KV_N 由 `GQA_interval` 决定（`Gless16`→G≤16，`Gmore16`→G>16）。

| 检查项 | 判定标准 | 验证方法 |
|--------|---------|---------|
| Q_N 与 KV_N 整除 | `Q_N % KV_N == 0` | `int(Q_N) % int(KV_N) == 0` |
| 倍数范围 | G = Q_N/KV_N，G≥1，Q_N/KV_N ≤ 64 | `0 < int(Q_N)/int(KV_N) <= 64` |
| Q_N 上限 | Q_N ≤ 256 | `int(Q_N) <= 256` |
| KV_N 上限 | KV_N ≤ 256 | `int(KV_N) <= 256` |
| GQA 区间语义 | Gless16 用例 G≤16；Gmore16 用例 G>16 | 按 PICT 输出的 GQA_interval 分组校验 |

**常见错误**：把 GQA_interval 生成的值直接当作 KV_N，导致 Q_N/KV_N 关系错误。**GQA_interval 的值是 Q_N/KV_N 倍数 G，非 KV_N 本身**；KV_N 应从 N 因子生成，Q_N = G × KV_N。

#### 校验项2：B-S 约束

**判定标准**：序列长度较大时必须限制 B（见规则14.0）。

| 条件 | 判定标准 |
|------|---------|
| Q_S ≥ 64K 或 KV_S ≥ 64K | B ≤ 2 |
| Q_S ≥ 8K 或 KV_S ≥ 8K | B ≤ 16 |

#### 校验项3：max_seqlen 取值语义

**判定标准**：max_seqlen 类属性必须为**具体数值**（-1 或正整数字符串），**严禁出现逗号分隔的典型值列表字符串**（如 `-1,128,1024,4096`）。

| 参数 | 判定标准 |
|------|---------|
| max_seqlen_q | MxFP8（quant_mode=1）：≥0 的正整数（通常取 Q_S）；HIF8（quant_mode=0）：必须为 -1 |
| max_seqlen_kv | 非 PA 场景：-1；PA 场景：可取值（通常取 KV_S） |

**校验方法**：`',' in str(max_seqlen_q)` 即为列表字符串残留（错误）；`max_seqlen_q` 不含逗号且为数字或 -1（正确）。

#### 校验项4：量化模式相关约束

| 检查项 | 判定标准 |
|--------|---------|
| D 与 quant_mode | MxFP8：D∈{64,72,128,256}；HIF8：仅 D=128 |
| D=72 布局限制 | D=72 时不支持 layout_kv=PA_NZ |
| HIF8 布局 | HIF8 下 layout_q/layout_kv/layout_out 三者必须相同 |
| MxFP8 布局 | MxFP8 下 layout_q 和 layout_out 必须为 TND |
| HIF8 与 PA | HIF8 不支持 Paged Attention，block_table 必须为 False |

#### 校验项5：PA 模式完整性

| 检查项 | 判定标准 |
|--------|---------|
| PA 时 block_table | layout_kv 为 PA_* 时，block_table 必须存在（block_table_shape 非空） |
| 非 PA 时 block_table | layout_kv 非 PA_* 时，block_table 必须为空 |
| PA 时 seqused_kv | layout_kv 为 PA_* 时，seqused_kv 必须存在 |

#### 校验项6：维度值无列表字符串残留

**判定标准**：所有维度轴值列（B/Q_N/KV_N/D/Q_S/KV_S）和属性列必须为**单个具体值**，**严禁出现逗号分隔的典型值列表字符串**（如 B 列为 `1,2,3,4`）。

**校验方法**：对每行每个维度列执行 `',' in str(value)` 检查，命中即为列表字符串残留（错误）。

#### 校验项7：序列值列无缩写格式残留（⚠️ 强制规则）

**判定标准**：所有序列类 Tensor 的 `_value` 列（`cu_seqlens_q_value`、`cu_seqlens_kv_value`、`seqused_q_value`、`seqused_kv_value`、`cache_seqlens_value` 等）**必须完整展开每个元素**，**严禁出现省略号 `...` 或乘法表达式 `*` 缩写**。

**校验方法**：对每行的每个 `_value` 列，执行 `'...' in str(value) or ('*' in str(value) and '[' in str(value))` 检查，命中即为缩写残留（错误）。

| 检查项 | 判定标准 |
|--------|---------|
| 省略号残留 | `_value` 列包含 `...`（如 `[0, 256, 512, ..., 1024]`） |
| 乘法缩写残留 | `_value` 列包含 `*` 且含 `[`（如 `[256]*4` 或 `[256*4]`） |

#### 通用校验脚本

```python
# validate_raw_cases_semantics.py
# 用法: python validate_raw_cases_semantics.py <raw_cases.csv> <pairwise_result.csv> [quant_mode列名]
import csv, sys

def validate(raw_path, pict_path):
    with open(raw_path, encoding='utf-8-sig') as f:
        raw_rows = list(csv.DictReader(f))
    with open(pict_path, encoding='utf-8') as f:
        pict_rows = list(csv.DictReader(f, delimiter='\t'))

    errors = []
    for i, (rr, pr) in enumerate(zip(raw_rows, pict_rows), 1):
        name = rr.get('testcase_name', f'row{i}')
        # 校验项1: GQA 倍数关系（Q_N = G × KV_N）
        q_n, kv_n = int(rr['Q_N']), int(rr['KV_N'])
        g = q_n / kv_n if kv_n else 0
        if q_n % kv_n != 0 or not (0 < g <= 64) or q_n > 256 or kv_n > 256:
            errors.append(f'{name}: GQA关系错误 Q_N={q_n} KV_N={kv_n} G={g}')
        # 校验项2: B-S 约束
        qs, kvs, b = int(rr['Q_S']), int(rr['KV_S']), int(rr['B'])
        if qs >= 65536 or kvs >= 65536:
            if b > 2: errors.append(f'{name}: B-S约束(S≥64K) B={b}>2')
        elif qs >= 8192 or kvs >= 8192:
            if b > 16: errors.append(f'{name}: B-S约束(S≥8K) B={b}>16')
        # 校验项3: max_seqlen 取值语义
        for col in ('max_seqlen_q', 'max_seqlen_kv'):
            v = rr.get(col, '')
            if ',' in v:
                errors.append(f'{name}: {col} 列表字符串残留: {v}')
        # 校验项6: 维度列无列表字符串
        for col in ('B','Q_N','KV_N','D','Q_S','KV_S'):
            if ',' in rr.get(col, ''):
                errors.append(f'{name}: {col} 列表字符串残留: {rr[col]}')
        # 校验项7: 序列值列无缩写格式残留(省略号/乘法表达式)
        for col in rr:
            if col.endswith('_value'):
                v = str(rr.get(col, ''))
                if v and ('...' in v or ('*' in v and '[' in v)):
                    errors.append(f'{name}: {col} 缩写格式残留(禁止省略号...和乘法*): {v}')
    return errors

if __name__ == '__main__':
    errors = validate(sys.argv[1], sys.argv[2])
    if errors:
        print(f'FAIL: {len(errors)} 个语义错误')
        for e in errors[:30]:
            print(f'  - {e}')
        sys.exit(1)
    print('PASS: 语义校验通过')
```

---

## 规则14：FA_special_guide.md 算子特殊规则（⚠️ 强制规则）

### 14.0 B-S 约束（⚠️ 所有 FA 算子通用，强制遵守）

**核心原则**：当序列长度（Q_S/KV_S）较大时，必须限制 B（batch）的取值范围，防止 Tensor 内存超限。该约束对所有 FA 类算子（flash_attn、sparse_flash_attention、quant_flash_attn、flash_attn_mla 等）**均适用**，无论算子是否定义专属特殊规则。

| 条件 | B 约束范围 |
|------|-----------|
| KV_S ≥ 64K **或** Q_S ≥ 64K | B ∈ [1, 2] |
| KV_S ≥ 8K **或** Q_S ≥ 8K | B ∈ [1, 16] |
| 其他 | 不限制（B_interval 正常范围） |

**实现位置**：raw_cases 生成脚本中，必须在 **Q_S/KV_S 生成之后、内存约束调整（adjust_dims_for_memory）之前** 应用：

```python
# ⚠️ B-S 约束（所有 FA 算子通用）
if Q_S >= 65536 or KV_S >= 65536:
    B = max(1, min(B, 2))    # B ∈ [1, 2]
elif Q_S >= 8192 or KV_S >= 8192:
    B = max(1, min(B, 16))   # B ∈ [1, 16]
```

> **⚠️ decode 场景不限制 B（强制规则）**：FA_special_guide 的 B-S 约束**仅针对 prefill 场景**（Q_S > 16）。**decode 场景（Q_S ≤ 16）不应用 B-S 约束**，因为 decode 阶段 Q_S 很小，Tensor 内存远低于限制，B 可取全范围（1~65535）。生成脚本必须根据场景区分应用 B-S 约束：
> ```python
> # decode 场景不限制 B, 仅 prefill 场景应用 B-S 约束
> is_decode = (Q_S <= 16)
> if not is_decode:
>     if Q_S >= 65536 or KV_S >= 65536:
>         B = max(1, min(B, 2))    # prefill: B ∈ [1, 2]
>     elif Q_S >= 8192 or KV_S >= 8192:
>         B = max(1, min(B, 16))   # prefill: B ∈ [1, 16]
> # decode: B 不限制, 保持 B_interval 正常范围
> ```

> **注意**：该约束为通用兜底规则。若算子文档定义更严格的特有规则，以更严格者为准。

#### 14.0.1 B 维度分布均匀性规则（⚠️ 强制规则，防止 B 坍塌到小值）

**核心原则**：B-S 约束（§14.0）和内存降维会自然将 B 压向小值，导致大量用例集中在 B∈[1,16] 而高 B 档位（如 Bless64/Bless128）覆盖不足。为保障 B 在各档位间**分布均匀**，生成脚本必须采用以下机制：

1. **B 区间等权重**：在 PICT 因子定义中，各 B 区间（`Bless16`/`Bless32`/`Bless64`/`Bless128`/`Bless256`/`Bless65536`）设置**等权重**，避免某档位因权重过低而几乎不出现在组合表中。
2. **KV_S 区间权重偏向小值**：小 KV_S 区间（`less16`/`less1024`/`less4096`/`less8192`）权重设为 2，大 KV_S 区间（`less16K`~`less128K`）权重设为 1。因为小 KV_S 时 B 可达 100+（各 B 档位都能落地），大 KV_S 时 B 被 B-S 约束限制为小值。
3. **区间内 B 泛化采样**：对每个 B 区间，85%~95% 概率在区间 `[lo, hi]` 内**随机均匀采样**（泛化），仅 5%~15% 取区间典型值，避免 B 永远取区间上界导致分布偏斜。
4. **生成后校验**：统计 raw_cases 中 B 落入各档位的用例数，若某档位用例数 < 总数/档位数 × 50%，则判定 B 分布不均匀，需调整 KV_S 权重后重新生成。

```python
# B 区间等权重 + KV_S 区间权重偏向小值示例
B_INTERVAL_WEIGHTS = {'Bless16': 1, 'Bless32': 1, 'Bless64': 1, 'Bless128': 1, 'Bless256': 1, 'Bless65536': 1}
KV_S_INTERVAL_WEIGHTS = {'less16': 2, 'less1024': 2, 'less4096': 2, 'less8192': 2,
                         'less16K': 1, 'less32K': 1, 'less64K': 1, 'less128K': 1}
# 区间内 B 泛化采样: 典型值概率低(0.15), 85%走泛化区间随机采样 → 各档位内分布均匀
B_TYPICAL_PROB = 0.15
```

> **注意**：B 分布均匀性是**生成质量指标**，不强制具体占比目标（各算子主场景不同，B 分布需求可能不同）。本规则要求脚本**提供可配置的区间权重与泛化概率机制**，由算子配置决定是否启用及参数取值。

### 14.1 核心原则

维度取值范围**优先从 factor_definition.csv 读取**。仅当 FA_special_guide.md 的"算子特殊规则"章节存在当前算子的特殊规则时，才在 raw_cases 生成脚本中实现该约束逻辑作为覆盖。**B-S 约束（§14.0）为通用规则，所有算子必须实现，不受此条限制**。

### 14.2 处理方式

脚本构建时由编写者阅读 FA_special_guide.md 的算子特殊规则，将规则翻译为代码逻辑直接写入脚本。**禁止运行时正则解析 FA_special_guide.md 的特殊规则**（用户写规则格式可能不规范，正则解析容易出错）。

### 14.3 L0因子定义CSV

生成 factor_definition.csv 后，按 SKILL.md 步骤3.5 的触发条件与优先级处理 L0 因子定义：
- **优先（步骤0已完成算子类别选择）** → 复制 factor_definition.csv 为 L0_factor_definition.csv，基于 operator_specs.json 所选场景的**推荐值**（典型网络/网络shape列，DSA/QBSA/KDA为场景直值）修改对应因子行的"因子取值"、"典型值"、"泛化范围"列，解析与映射规则见 [operator_specs_guide.md](operator_specs_guide.md)
- **回退（FA_special_guide.md 中当前算子有"L0因子表规则"子章节）** → 复制 factor_definition.csv 为 L0_factor_definition.csv，根据 L0 规则修改对应因子行的"因子取值"、"典型值"、"泛化范围"列
- **都不满足** → 不生成 L0_factor_definition.csv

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

## 规则15：跨层级与跨 skill 去重规则（⚠️ 强制规则）

### 15.1 L0/L1 用例去重（问题2）

**核心原则**：L0 和 L1 存在因子组合重叠，若 L0 已覆盖的因子组合，L1 不应重复生成相同组合，避免用例冗余。

**去重策略**：
1. **L0 先行生成**：先生成 L0 raw_cases，提取每条用例的**因子组合签名**。
2. **因子组合签名**：将维度因子（B/Q_N/KV_N/Q_S/KV_S/QKd/Vd/layout 等）的关键取值拼接为签名字符串，例如 `B=1|QN=8|KVN=1|QS=128|KVS=128|QKd=128|Vd=128|layout=BNSD`。
3. **L1 去重过滤**：生成 L1 raw_cases 时，逐条计算因子组合签名，若签名与 L0 某条用例**完全相同**，则跳过该 L1 用例（或替换为泛化范围内的其他值重新生成）。
4. **允许近似重叠**：仅去重**完全相同**的因子组合签名；若仅个别维度值相近但不完全相同，视为不同用例，保留。

```python
# L0/L1 去重示例
def factor_signature(row, dim_cols):
    """生成因子组合签名: 关键维度列取值拼接"""
    return '|'.join(f'{c}={row.get(c, "")}' for c in dim_cols)

# Step 1: 收集 L0 签名集合
l0_sigs = set()
for row in l0_raw_cases:
    l0_sigs.add(factor_signature(row, DIM_COLS))

# Step 2: L1 去重
l1_deduped = []
for row in l1_raw_cases:
    sig = factor_signature(row, DIM_COLS)
    if sig not in l0_sigs:
        l1_deduped.append(row)
    # else: 跳过, 该因子组合已被 L0 覆盖
```

### 15.2 fa-test-design 不生成特殊值/异常用例（问题6）

**核心原则**：`fused-op-test-design` 是**正常功能测试**skill，仅生成 L0/L1 正常功能用例。**特殊值用例、异常用例、key-feature 用例**由 `fused-op-exception-keyfeature-design` skill 专门负责，两者职责不重叠。

**职责边界**：

| Skill | 用例类型 | 职责范围 |
|-------|---------|---------|
| fused-op-test-design | L0/L1 正常功能 | 正常输入、合法参数、典型场景与泛化覆盖 |
| fused-op-exception-keyfeature-design | 异常/key-feature/特殊值 | 非法输入、边界异常、特殊值、约束违反、key-feature |

**禁止行为**（fa-test-design 不得生成）：
- ❌ 特殊值用例（如 Q_N=0、KV_N=0、D=0 等边界零值）
- ❌ 异常用例（如 dtype 不支持、shape 不合法、缺少必选输入）
- ❌ key-feature 用例（如特定高阶特性的异常组合）
- ❌ 约束违反用例（如 cu_seqlens 非递减、长度不匹配等）

**生成后校验**：fa-test-design 生成 raw_cases 后，必须扫描用例是否包含特殊值/异常场景标记。若发现，需移除并交由 exception-keyfeature skill 覆盖。

### 15.3 跨 skill 覆盖度协调（问题8）

**核心原则**：所有测试设计 skill 在生成用例前，必须**考虑其他 skill 的已有覆盖**，避免跨 skill 重复覆盖同一因子组合。

**协调机制**：
1. **生成前盘点**：fa-test-design 生成 L0/L1 用例前，检查下游 skill（exception-keyfeature、non-conti-tensor、bs-consistency）是否已覆盖某些因子组合。
2. **非连续/一致性 skill**：`fused-op-non-conti-tensor-design` 和 `fused-op-bs-consistency-design` 基于 fa-test-design 的 raw_cases/TTK CSV 生成衍生用例，**不独立设计维度组合**，因此不与 fa-test-design 重复。
3. **异常 skill**：`fused-op-exception-keyfeature-design` 独立设计异常/特殊值组合，与 fa-test-design 的正常功能组合**天然不重叠**（见 15.2）。
4. **覆盖度报告参考**：生成前可参考 `fused-op-coverage-evaluation` 的覆盖度报告，识别已覆盖的因子组合，仅补充未覆盖的组合。

```python
# 跨 skill 覆盖度协调示例
# Step 1: 读取已有覆盖度报告(若存在)
existing_coverage = load_coverage_report()  # {因子组合签名: 覆盖来源skill}

# Step 2: 生成新用例时, 跳过已被其他 skill 覆盖的组合
new_cases = []
for row in candidate_cases:
    sig = factor_signature(row, DIM_COLS)
    if sig not in existing_coverage or existing_coverage[sig] == 'fa-test-design':
        new_cases.append(row)
    # else: 该组合已被 exception-keyfeature 等 skill 覆盖, 跳过
```

### 15.4 datarange 边界覆盖（问题9）

**核心原则**：SKILL 必须考虑各 Tensor 的 datarange（数据取值范围），包括 datarange 的**边界值**。datarange 边界覆盖分配如下：

| 边界类型 | 覆盖 skill | 覆盖位置 | 说明 |
|---------|-----------|---------|------|
| **正常边界**（合法范围内的边界值） | exception-keyfeature | datarange 边界值用例 | 覆盖 datarange 的最小值/最大值等合法边界（dtype 极限值/最小精度值，来自 `GetDataRangeBoundary`） |
| **异常边界**（超出合法范围的值） | exception-keyfeature | 异常用例 | 覆盖 datarange 溢出、NaN、Inf、负值等异常边界 |

**实现要求**：
1. **fa-test-design L1 不生成 datarange 边界值用例**：L1 泛化用例生成时，仅从 `GetDataRange(dtype)` 常用范围列表中按频率随机选取，**禁止**选取 `GetDataRangeBoundary` 的边界值（正常边界与异常边界统一由 exception-keyfeature 覆盖）。
2. **exception-keyfeature datarange 边界值用例**：新增"datarange 边界值"类别，遍历参与矩阵乘的 Tensor，将 `_datarange` 列替换为 `GetDataRangeBoundary(dtype)` 的合法边界值（如 FP16 的 `[65504,65504]`、`[-6.103515625e-05,-6.103515625e-05]`），验证算子在数据取值边界下的正确性/鲁棒性。
3. **exception-keyfeature 异常 datarange**：覆盖 datarange 超上限/超下限、特殊浮点值（NaN/Inf/-Inf）、类型不匹配等异常场景。
4. **不重复覆盖**：正常边界与异常边界均在 exception-keyfeature 中生成，fa-test-design 的 L1/L0 用例仅使用常用范围/典型值，两者不重叠。

```python
# ⚠️ fa-test-design L1 用例: 不选取边界值（边界值用例已移交 exception-keyfeature）
for row in l1_cases:
    for tensor in tensors:
        # 仅从常用范围列表按频率随机选取
        row[f'{tensor}_datarange'] = random.choice(GetDataRange(dtype))

# exception-keyfeature datarange 边界值用例: 边界值选取示例
def get_datarange_boundary_values(dtype):
    """返回 dtype 的合法边界值列表（来自 GetDataRangeBoundary）"""
    # 如 "fp16" → [[65504.0,65504.0], [-65504.0,-65504.0],
    #             [-6.103515625e-05,-6.103515625e-05], [6.103515625e-05,6.103515625e-05]]
    return GetDataRangeBoundary(dtype)
```

> **详细 datarange 规范**：各 dtype 的完整 datarange 列表和边界值定义见 [data_range_rules.md](data_range_rules.md)，包含 `GetDataRange(dtype)` 和 `GetDataRangeBoundary(dtype)` 函数规范及各 dtype 的常用范围/边界值表。
