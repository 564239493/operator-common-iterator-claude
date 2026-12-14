# 因子定义 CSV 规范

本文档定义 `factor_definition.csv` 的标准格式和填写规则，适用于所有算子的测试设计。

## ⚠️ L0/L1统一命名规则

**核心原则**：所有因子定义文件必须以层级前缀命名，区分L0（基础功能）和L1（泛化覆盖）。

| 文件 | 命名 | 说明 |
|------|------|------|
| **L1因子定义** | `L1_factor_definition.csv` | 泛化因子定义，用于L1（33组合）用例生成 |
| **L0因子定义** | `L0_factor_definition.csv` | 仅当L0触发条件满足时生成（优先：步骤0算子类别选择结果——operator_specs.json推荐值；回退：FA_special_guide.md L0因子表规则），基于L1_factor_definition.csv修改 |

**无L0因子定义时**（步骤0未完成选择且无L0因子表规则）：不生成L0_factor_definition.csv，L0用例直接使用L1_factor_definition.csv。

## 文件路径

`{DESIGN_DIR}/L1_factor_definition.csv`（L1泛化）
`{DESIGN_DIR}/L0_factor_definition.csv`（L0基础，可选）

## 表头定义

| 列名 | 说明 | 示例值 | 提取来源 |
|------|------|--------|---------|
| **因子类别** | 因子所属的分类 | 数据类型、维度、维度关系、序列长度区间、属性、可选Tensor | - |
| **因子名称** | 因子的唯一标识符 | tensor_dtype, B, B_interval, GQA_interval, Q_S_KV_S_relation, layout_q, mask_mode | 函数原型、参数说明表格 |
| **因子取值** | 因子所有可能的取值（逗号分隔） | "BFLOAT16, FLOAT16", "0, 3" | 参数说明"取值范围"列 |
| **典型值** | 最常用或默认的典型取值 | BFLOAT16, 1, BNSD | **yes 普通枚举/属性填 `N/A`；yes 维度区间以 `区间名:值列表` 格式填写；no 维度因子填具体数值或 `参考区间因子`**。详见"典型值列填写规则"章节 |
| **泛化范围** | 因子取值的实际约束范围 | `[2,16)`, `N/A`, 固定值128 | **优先从算子 special guide 的"泛化范围"列提取**；若无则从接口文档"约束说明"提取 |
| **约束说明** | 从文档"约束说明"章节提取的参数间约束规则 | mask_mode=0时win_left必须为-1 | **必须仔细阅读文档"约束说明"章节**，提取单参数校验、存在性校验、一致性校验、特性交叉校验 |
| **是否参与因子交互** | 控制该因子是否写入 pairwise.txt 参与后续 PICT 配对 | **yes** 或 **no** | 根据因子类型判定 |
| **dtype** | 参数的数据类型 | BFLOAT16, INT32, STRING | **仅属性和Tensor因子填写**，维度/关系/区间因子填 `N/A` |
| **shape** | 参数的数据格式/Shape | (2048, 2048), (B,) | **仅Tensor因子填写**，属性/维度/其他因子填 `N/A` |

### dtype 和 shape 列填写规则（⚠️ 必须遵守）

**核心原则**：`dtype` 和 `shape` 两列**仅对接口文档中的属性参数（Attr）和 Tensor 参数填写值**，其他因子类别（维度、维度关系、序列长度区间、B轴长度区间、GQA区间、数据类型）统一填 `N/A`。

| 因子类别 | dtype 列填写规则 | shape 列填写规则 | 示例 |
|---------|-----------------|-----------------|------|
| **数据类型** | `N/A` | `N/A` | tensor_dtype: dtype=N/A, shape=N/A |
| **维度** | `N/A` | `N/A` | B, Q_N, KV_N, D: dtype=N/A, shape=N/A |
| **维度关系** | `N/A` | `N/A` | Q_S_KV_S_relation: dtype=N/A, shape=N/A |
| **序列长度区间** | `N/A` | `N/A` | Q_S_interval: dtype=N/A, shape=N/A |
| **B轴长度区间** | `N/A` | `N/A` | B_interval: dtype=N/A, shape=N/A |
| **GQA区间** | `N/A` | `N/A` | GQA_interval: dtype=N/A, shape=N/A |
| **属性（Attr参数）** | 接口文档"数据类型"列的值 | `N/A` | mask_mode: dtype=INT, shape=N/A |
| **可选Tensor** | 接口文档"数据类型"列的值 | 接口文档"维度(shape)"列的值 | attn_mask: dtype=INT8, shape=(2048, 2048) |
| **必选Tensor** | 接口文档"数据类型"列的值 | 接口文档"维度(shape)"列的值（多布局用 `/` 分隔） | q: dtype=BFLOAT16,FLOAT16, shape=(B,Q_S,Q_N,D)/(B,Q_N,Q_S,D)/(Q_T,Q_N,D) |

**⚠️ 填写注意事项**：
1. **属性参数**：dtype 从接口文档参数说明表格的"数据类型"列提取，shape 填 `N/A`
2. **Tensor参数**：dtype 从"数据类型"列提取，shape 从"维度(shape)"列提取
3. **多布局Shape**：若 Tensor 支持多种布局格式（如 q 支持 BNSD/BSND/TND），shape 列用 `/` 分隔各布局对应的 shape
4. **固定Shape**：某些 Tensor 的 shape 是固定的（如 attn_mask 固定为 `(2048, 2048)`），必须如实填写，不可用维度因子推导
5. **含逗号字段**：dtype 列若包含多个数据类型（如 `BFLOAT16,FLOAT16`），必须用双引号包裹

**示例**（npu_flash_attn 的 dtype/shape 填写）：

| 因子类别 | 因子名称 | dtype | shape |
|---------|---------|-------|-------|
| 属性 | mask_mode | INT | N/A |
| 属性 | layout_q | STRING | N/A |
| 属性 | return_softmax_lse | INT | N/A |
| 属性 | softmax_scale | FLOAT32 | N/A |
| 可选Tensor | block_table | INT32 | (B, max_num_blocks_per_seq) |
| 可选Tensor | cu_seqlens_q | INT32 | (B+1,) |
| 可选Tensor | sinks | FLOAT32 | (Q_N,) |
| 可选Tensor | attn_mask | INT8 | (2048, 2048) |
| 必选Tensor | q | BFLOAT16,FLOAT16 | (B,Q_S,Q_N,D)/(B,Q_N,Q_S,D)/(Q_T,Q_N,D) |
| 必选Tensor | k | BFLOAT16,FLOAT16 | (B,KV_S,KV_N,D)/(B,KV_N,KV_S,D)/(KV_T,KV_N,D)/(num_blocks,block_size,KV_N,D)/(num_blocks,KV_N,block_size,D) |

## 因子类别定义

| 因子类别 | 说明 | 包含内容 | 交互标记 |
|---------|------|---------|---------|
| **数据类型** | Tensor 的数据类型 | tensor_dtype | yes |
| **维度** | Tensor 各轴的具体维度值 | B, Q_N, KV_N, D, block_size, topK | no |
| **维度关系** | 维度间的约束关系（序列长度关系、D 轴等长关系；头数倍数关系用 GQA区间 体现） | Q_S_KV_S_relation, D_equal_len | yes |
| **序列长度区间** | Tensor shape中序列长度维度的区间范围，因子名称遵循 `{维度值}_interval` 格式 | Q_S_interval, KV_S_interval | yes |
| **B轴长度区间** | B 轴（batch 维度）的长度区间 | B_interval | yes |
| **GQA区间** | 头数倍数（Q_N/KV_N）区间，体现 GQA/MQA 场景 ⚠️ **值 = Q_N/KV_N 倍数 G，非 KV_N**；KV_N 从 N 因子生成，Q_N = G × KV_N | GQA_interval | yes |
| **实际序列等长** | 表示每个batch实际序列长度是否相等，仅当Tensor名称包含seqlens/seqused/actseqlen时提取 | q_seq_equal_len, kv_seq_equal_len | yes |
| **属性** | 所有枚举类参数 | layout_q, layout_kv, layout_out, mask_mode, return_softmax_lse, deterministic, win_left, softmax_scale | 枚举=yes，固定/随机=no |
| **可选Tensor** | 可选 Tensor 的存在性 | block_table, cu_seqlens_q, attn_mask, sinks | yes |
| **输出Tensor** | 必选输出 Tensor 的记录（始终存在） | attn_out | no |
| **可选输出Tensor** | 可选输出 Tensor 的记录（条件输出） | softmax_lse | no |
| **必选Tensor** | 必选输入 Tensor 的记录 | q, k, v | no |

## 新增全局填写规则（2026-12，适用于所有算子）

> 以下 4 条为全局规则，与本文件其余章节冲突时以本节为准。

### R1 operator_specs 显式值只回填「典型值」，不改写「因子取值」写法

- operator_specs 给出的**显式值**（如 `3`、`128\n256`、`tnd`）**只能回填 `典型值` 列**。
- `因子取值` 列必须保持 L1 的**规范写法与规范 token**（枚举名/区间名/布局名原样），**不得**因 operator_specs 改写写法（如把 `TND,BNSD` 改成 `tnd,bnsd`、把 `less1024` 改成 `17~1024`、把 `Gless16` 改成 `8`）。
- L0 的允许域仍由 `operator_scope.json.factors` + `new_feature_allowlist` 约束；不通过改写 `因子取值` 实现收敛。
- 示例：operator_specs `headdim = 128\n256` → `QK_D`/`V_D` 的 `典型值` 填 `128,256`；`因子取值` 仍为 L1 规范写法（如 `64,72,128,192,256,512`）。

### R2 D 轴等长关系因子 `D_equal_len`

- 新增**维度关系**因子 `D_equal_len`，取值固定为 **`等长,不等长`**，表示 **Q/K 的 D（QK_D）与 V 的 D（V_D）是否相等**。
- 交互标记：`yes`；典型值/泛化范围：`N/A`。
- 约束说明固定写：`等长：V_D = QK_D；不等长：V_D ≠ QK_D（仅取文档允许的非对称组合，如 QK_D=192、V_D=128）`。
- 仅当算子同时存在 QK_D 与 V_D 时生成该因子；只有单一 D 时填 `N/A` 或不生成。

### R3 `block_size` / `topK` 的「因子取值」用参数名本身回填

- `block_size`（PA 块大小）与 `topK`（稀疏/检索 topK）的 `因子取值` **直接填写字面量 `block_size` / `topK`**（单 token，不枚举具体值）。
- 具体取值写在 `典型值` 与 `泛化范围`：
  - 典型值：`64,128,256,512,1024`（示例）
  - 泛化范围：`[64,1024]`（范围为闭区间时写 `[lo,hi]`；离散全集写 `固定值64/128/...`）
- 交互标记：`no`（不参与 PICT 值枚举；生成器按典型值循环/按范围采样）。
- 示例行：`维度,block_size,block_size,"64,128,256,512,1024","[64,1024]",PA 块大小,no,N/A,N/A`

### R4 operator_specs 取值形态与 L0 回填/采样策略

> 仅作用于 **L0_factor_definition.csv**；L1 仍按文档全域。

| operator_specs 形态 | L0 `典型值` | L0 `泛化范围` | L0 采样策略 |
|---|---|---|---|
| **只有显式值**（如 `128,256`） | = 显式值 | = 与典型值一致（或空） | **100% 取典型值** |
| **只有范围**（如 `1~256`） | 范围内代表值（优先 skill 原生典型值落入范围者；否则取 lo/中值/hi） | = 该范围 | **70% 取典型值 + 30% 取泛化范围** |
| **既有显式值又有范围**（如 `128,256` + `64~512`） | = 显式值 | = 该范围 | **70% 取典型值 + 30% 取泛化范围** |

- 显式值回填 `典型值`（见 R1），范围回填 `泛化范围`；两者不得互换。
- 范围型时，`典型值` 必须落在 `泛化范围` 内。
- 若同时存在 operator_specs「网络泛化」列，30% 池 = 网络泛化域 − 典型域（§4.1）；若只有典型范围，则 30% 池 = 该范围内、典型代表值之外的取值。
- 显式值/范围之外的新特性值，只有写入 `new_feature_allowlist` 才允许进入 L0。
- 示例：
  - `headdim` 只有显式值 `128,256` → L0 典型值 `128,256`，100% 典型；
  - `batchsize` 只有范围 `1~256` → L0 泛化范围 `[1,256]`，典型值取 `1,64,256`（范围内代表值），70/30；
  - `query seqlen` 既有 `128,256` 又有 `128~1M` → 典型值 `128,256`，泛化范围 `[128,1048576]`，70/30。

### 输出Tensor类别填写规则

**核心原则**：根据接口文档"返回值说明"判断输出 Tensor 是必选还是可选，分别使用 `输出Tensor` 或 `可选输出Tensor` 类别。

| 判定标准 | 因子类别 | 约束说明格式 | 示例 |
|---------|---------|-------------|------|
| **必选输出**：接口文档标注为"固定输出"或无条件始终返回 | `输出Tensor` | `dtype推导：XXX；shape推导：XXX` | attn_out |
| **可选输出**：接口文档标注为"可选输出"或依赖特定条件 | `可选输出Tensor` | `可选输出；当{条件}时输出；dtype推导：XXX；shape推导：XXX` | softmax_lse |

#### 必选输出Tensor填写规则

| 列名 | 填写规则 | 示例 |
|------|---------|------|
| 因子类别 | 固定填 `输出Tensor` | 输出Tensor |
| 因子名称 | 填输出参数名（从接口文档"返回值说明"提取） | attn_out |
| 因子取值 | 填 `N/A` | N/A |
| 典型值 | 填 `N/A` | N/A |
| 泛化范围 | 填 `N/A` | N/A |
| 约束说明 | **必须包含dtype推导规则和shape推导规则**，格式：`dtype推导：XXX；shape推导：XXX` | "dtype推导：同tensor_dtype；shape推导：layout_out=BNSD时为(B,Q_N,Q_S,D)..." |
| 是否参与因子交互 | 固定填 `no` | no |
| dtype | 从接口文档"返回值说明"提取支持的数据类型 | BFLOAT16,FLOAT16 |
| shape | 从接口文档"返回值说明"提取支持的shape模板，多布局用`/`分隔 | (B,Q_S,Q_N,D)/(B,Q_N,Q_S,D)/(Q_T,Q_N,D) |

#### 可选输出Tensor填写规则

| 列名 | 填写规则 | 示例 |
|------|---------|------|
| 因子类别 | 固定填 `可选输出Tensor` | 可选输出Tensor |
| 因子名称 | 填输出参数名（从接口文档"返回值说明"提取） | softmax_lse |
| 因子取值 | 填 `N/A` | N/A |
| 典型值 | 填 `N/A` | N/A |
| 泛化范围 | 填 `N/A` | N/A |
| 约束说明 | **必须以"可选输出"开头，明确输出条件**，格式：`可选输出；当{条件表达式}时输出；dtype推导：XXX；shape推导：XXX` | "可选输出；当return_softmax_lse=1时输出；dtype推导：固定FLOAT32；shape推导：..." |
| 是否参与因子交互 | 固定填 `no` | no |
| dtype | 从接口文档"返回值说明"提取支持的数据类型 | FLOAT32 |
| shape | 从接口文档"返回值说明"提取支持的shape模板（仅输出时的shape） | (B,Q_N,Q_S)/(Q_N,Q_T) |

**约束说明标准格式**（可选输出Tensor）：
```
可选输出；当{条件表达式}时输出；dtype推导：XXX；shape推导：XXX
```

**条件表达式常见模式**：
| 模式 | 示例 | 判定逻辑 |
|------|------|---------|
| 单属性等于 | `当return_softmax_lse=1时输出` | `case.return_softmax_lse == 1` |
| 单属性不等于 | `当mode!=0时输出` | `case.mode != 0` |
| 多条件AND | `当A=1且B='X'时输出` | `case.A == 1 and case.B == 'X'` |
| 多条件OR | `当A=1或A=2时输出` | `case.A in [1, 2]` |

### 实际序列等长类别填写规则

**适用场景**：当算子包含序列长度相关 Tensor（如 `cu_seqlens`, `seqused`, `actual_seq_lengths` 等）时，需提取"实际序列等长"因子（如 `q_seq_equal_len`, `kv_seq_equal_len`）。

| 列名 | 填写规则 | 示例 |
|------|---------|------|
| 因子类别 | 固定填 `实际序列等长` | 实际序列等长 |
| 因子名称 | 格式 `{tensor前缀}_seq_equal_len` | `q_seq_equal_len`, `kv_seq_equal_len` |
| 因子取值 | 固定填 `等长,不等长` | 等长,不等长 |
| 典型值 | 填 `N/A` | N/A |
| 泛化范围 | 填 `N/A` | N/A |
| 约束说明 | **必须填写"参考 {对应Tensor参数名} 约束"**。生成脚本将据此读取对应 Tensor 的约束说明来生成 `_value` 列。 | `q_seq_equal_len` → "参考 actual_seq_lengths_query 约束"<br>`kv_seq_equal_len` → "参考 actual_seq_lengths_kv 约束" |
| 是否参与因子交互 | 固定填 `yes` | yes |
| dtype | 填 `N/A` | N/A |
| shape | 填 `N/A` | N/A |

## ⚠️ 约束说明提取规则（必须遵守）

### 1. 必须逐表逐单元格扫描文档"约束说明"章节

**⚠️ 禁止凭记忆或直觉提取约束**。必须按 [constraint_extraction_checklist.md](constraint_extraction_checklist.md) 定义的标准化流程执行：逐表扫描、逐行提取、逐列映射。

**提取来源**：
- **单参数校验**：参数的数据类型、Shape、取值范围等独立约束
- **存在性校验**：参数是否必传、可选、默认值
- **一致性校验**：参数间的依赖关系、互斥关系、数学关系
- **特性交叉校验**：特定场景下的参数组合约束
- **匹配关系表**：独立的 layout/format 匹配表（**必须逐行提取，不可遗漏**）

### 2. 约束判定矩阵

| 约束类型 | 判定规则 | 处理方式 |
|---------|---------|---------|
| **固定值约束** | 文档明确说明"必须为X"、"固定为X" | 标记为 no，典型值填固定值，不参与交互 |
| **条件固定值** | "当A=X时，B必须为Y" | B标记为 no（若所有场景都固定）或 yes（若部分场景可变） |
| **存在性约束** | "必须传入"、"不支持传入" | 通过 PICT 约束或存在性因子控制 |
| **互斥约束** | "不能同时"、"不支持同时" | 写入 pairwise.txt 约束规则 |
| **依赖约束** | "当A=X时，必须传入B" | 写入 pairwise.txt 约束规则 |
| **匹配关系约束** | 独立的匹配关系表（如 layout 匹配表） | **逐行提取，每行生成一条 IF-THEN 约束** |

### 3. 典型错误案例

**案例 0：典型值未从 special_guide 提取（最高频错误）**

**错误**：B 的典型值填写为 `1, 2, 4, 8, 16, 32, 64`，Q_N 填写为 `8, 16, 32, 64, 128`
**原因**：直接从本文档示例中复制典型值，未读取 `FA_special_guide.md`
**正确做法**：
1. 读取 `FA_special_guide.md` 的"典型值"表格
2. B 的典型值应为 `1, 2, 3, 4, 6, 7, 8, 9, 12, 16, 24, 32, 45, 48, 64, 128`
3. N 的典型值应为 `1, 2, 4, 8, 16, 28, 32, 64, 80, 96, 128`
4. D 的典型值应为 `40, 64, 80, 96, 64, 120, 127, 128, 192, 256`
5. 区间因子典型值必须完整包含 special_guide 中列出的所有值

**案例 1：固定值因子误提取为可变因子**

**错误**：win_left/win_right 提取为可变因子，取值 "-1, 10"
**原因**：未仔细阅读 Mask 参数组约束说明：
- "当mask_mode为0时，win_left和win_right必须为-1"
- "当mask_mode为3时，win_left和win_right必须为-1"
**结论**：win_left/win_right 在所有合法场景下都固定为 -1，应标记为 no

**案例 2：匹配关系表约束遗漏（最高频错误）**

**错误**：layout_q 的约束说明只写了"定义输入q张量的布局格式"，未提取 layout 匹配关系表的完整约束
**原因**：未识别出独立的"layout匹配关系表"，或识别后未逐行提取
**正确做法**：
1. 搜索文档中的"匹配关系表"关键词，定位所有匹配表
2. 对匹配表的每一行，生成一条 IF-THEN 约束
3. 将完整约束写入 factor_definition.csv 的"约束说明"列

**示例**（npu_flash_attn 的 layout 匹配关系表）：
```
| layout_q | layout_kv                    | layout_out    |
|----------|------------------------------|---------------|
| BNSD     | BNSD, PA_BBND, PA_BNBD      | BNSD, BSND   |
| BSND     | BSND, PA_BBND, PA_BNBD      | BSND          |
| TND      | TND, PA_BBND, PA_BNBD       | TND           |
```

factor_definition.csv 约束说明列必须填写：
- layout_q: "layout_q与layout_kv/layout_out的匹配关系：layout_q=BNSD时layout_kv∈{BNSD,PA_BBND,PA_BNBD}且layout_out∈{BNSD,BSND}；layout_q=BSND时layout_kv∈{BSND,PA_BBND,PA_BNBD}且layout_out=BSND；layout_q=TND时layout_kv∈{TND,PA_BBND,PA_BNBD}且layout_out=TND"
- layout_kv: "layout_kv受layout_q约束：layout_q=BNSD时layout_kv∈{BNSD,PA_BBND,PA_BNBD}；layout_q=BSND时layout_kv∈{BSND,PA_BBND,PA_BNBD}；layout_q=TND时layout_kv∈{TND,PA_BBND,PA_BNBD}"
- layout_out: "layout_out受layout_q约束：layout_q=BNSD时layout_out∈{BNSD,BSND}；layout_q=BSND时layout_out=BSND；layout_q=TND时layout_out=TND"

pairwise.txt 必须写入：
```
IF [layout_q] = "BNSD" THEN [layout_kv] IN {"BNSD", "PA_BBND", "PA_BNBD"} AND [layout_out] IN {"BNSD", "BSND"};
IF [layout_q] = "BSND" THEN [layout_kv] IN {"BSND", "PA_BBND", "PA_BNBD"} AND [layout_out] = "BSND";
IF [layout_q] = "TND" THEN [layout_kv] IN {"TND", "PA_BBND", "PA_BNBD"} AND [layout_out] = "TND";
```

**案例 3：一致性校验/特性交叉校验单元格未提取**

**错误**：只提取了单参数校验，忽略了一致性校验列的内容
**原因**：未执行逐单元格扫描流程
**正确做法**：对每个参数组表格，按"单参数→存在性→一致性→特性交叉"顺序逐列提取，确保每个单元格的内容都映射到 CSV 约束说明列

### 4. 约束说明填写示例

| 因子类别 | 因子名称 | 约束说明 |
|---------|---------|---------|
| 数据类型 | tensor_dtype | q、k、v、attn_out的数据类型需相同 |
| GQA区间 | GQA_interval | GQA头数倍数区间：Gless16（G=Q_N/KV_N≤16）/Gmore16（G=Q_N/KV_N>16），Q_N % KV_N == 0 且 Q_N / KV_N > 0 |
| 维度关系 | Q_S_KV_S_relation | Q_S与KV_S的大小关系，影响精度和性能 |
| 属性 | mask_mode | mask_mode=0时win_left必须为-1且不支持attn_mask；mask_mode=3时必须传入attn_mask |
| 属性 | win_left | mask_mode=0或3时，必须为-1 |
| 属性 | softmax_scale | 可显式设置缩放因子覆盖默认计算（随机值） |
| 属性 | layout_q | layout_q与layout_kv/layout_out的匹配关系：layout_q=BNSD时layout_kv∈{BNSD,PA_BBND,PA_BNBD}且layout_out∈{BNSD,BSND}；... |
| 可选Tensor | attn_mask | mask_mode=0时不支持传入；mask_mode=3时必须传入 |
| 可选Tensor | cu_seqlens_q | layout_q=TND时必须传入；layout_q≠TND时不支持传入 |
| 可选Tensor | block_table | PagedAttention使能时（layout_kv=PA_BBND/PA_BNBD）必须不为空 |

## "是否参与因子交互"字段说明

| 取值 | 含义 | 后续处理 |
|------|------|---------|
| **yes** | 该因子需要参与 PICT 配对测试的因子交互 | 将该因子名称和因子取值写入 `pairwise.txt` 的参数定义部分 |
| **no** | 该因子不需要参与后续的因子交互（如维度因子、固定值、参考因子等） | 不写入 `pairwise.txt`，仅在 CSV 中保留记录 |

**注意**：典型值列按因子类型分类填写，详见"典型值列填写规则"章节：
- yes 普通枚举/属性因子（如 `mask_mode`, `layout_q`, `tensor_dtype`）：填 `N/A`
- yes 维度区间因子（如 `Q_S_interval`, `KV_S_interval`）：以 `区间名:值列表` 格式填写
- no 维度因子：填具体数值或 `参考区间因子`

## 因子提取规则

### 数据类型因子（tensor_dtype）提取规则

**核心原则**：`tensor_dtype` 因子表示**所有必选输入 Tensor 的 dtype 组合**，而非单一 dtype 值。

**通用提取流程**：

```
1. 识别所有必选输入 Tensor
   └── 从接口文档"参数说明"章节提取所有必选 Tensor 参数
   └── 按参数在函数原型中的顺序排列：tensor1, tensor2, tensor3, ...

2. 提取每个必选 Tensor 支持的 dtype
   └── 从接口文档"参数说明"章节提取每个 Tensor 支持的数据类型
   └── 示例：query 支持 [BFLOAT16, FLOAT16]，key 支持 [BFLOAT16, FLOAT16]，weights 支持 [BFLOAT16, FLOAT16, FLOAT32]

3. 分析 dtype 约束关系
   └── 从接口文档"约束说明"章节提取 Tensor 间的 dtype 约束
   └── 常见约束类型：
       ├── 全部一致：所有 Tensor dtype 必须相同 → 组合数 = 共同支持的 dtype 数量
       ├── 部分一致：部分 Tensor 需一致，其他可独立 → 组合数 = 一致组 dtype 数量 × 独立 Tensor dtype 数量
       └── 完全独立：所有 Tensor dtype 可任意组合 → 组合数 = 各 Tensor dtype 数量的乘积

4. 生成合法 dtype 组合列表
   └── 格式：tensor1_dtype_tensor2_dtype_tensor3_dtype_...
   └── dtype 缩写：BFLOAT16→BF16, FLOAT16→FP16, FLOAT32→FP32, FLOAT64→FP64, INT32→I32, INT64→I64
   └── 示例：FP16_FP16_FP16, BF16_BF16_BF16, FP16_FP16_FP32, BF16_BF16_FP32

5. 写入 factor_definition.csv
   └── 因子类别：数据类型
   └── 因子名称：tensor_dtype
   └── 因子取值：逗号分隔的组合列表（含逗号需用双引号包裹）
   └── 典型值：N/A
   └── 泛化范围：N/A
   └── 约束说明：描述组合规则和约束关系
   └── 是否参与因子交互：yes
```

**示例 1：npu_lightning_indexer（部分一致约束）**
```
必选 Tensor：query, key, weights
约束：query 与 key dtype 需一致；weights 可为 FP32 或与 query/key 一致
query/key 支持：BFLOAT16, FLOAT16
weights 支持：BFLOAT16, FLOAT16, FLOAT32

合法组合：
- query=FP16, key=FP16, weights=FP16 → FP16_FP16_FP16
- query=BF16, key=BF16, weights=BF16 → BF16_BF16_BF16
- query=FP16, key=FP16, weights=FP32 → FP16_FP16_FP32
- query=BF16, key=BF16, weights=FP32 → BF16_BF16_FP32

factor_definition.csv 行：
数据类型,tensor_dtype,"FP16_FP16_FP16,BF16_BF16_BF16,FP16_FP16_FP32,BF16_BF16_FP32",N/A,N/A,"必选输入Tensor的dtype组合，格式为query_dtype_key_dtype_weights_dtype；query与key的dtype需保持一致；weights可为FP32或与query/key一致",yes,N/A,N/A
```

**示例 2：npu_flash_attn（全部一致约束）**
```
必选 Tensor：q, k, v
约束：q、k、v 的数据类型需保持一致
共同支持：BFLOAT16, FLOAT16

合法组合：
- q=BF16, k=BF16, v=BF16 → BF16_BF16_BF16
- q=FP16, k=FP16, v=FP16 → FP16_FP16_FP16

factor_definition.csv 行：
数据类型,tensor_dtype,"BF16_BF16_BF16,FP16_FP16_FP16",N/A,N/A,"必选输入Tensor的dtype组合，格式为q_dtype_k_dtype_v_dtype；q、k、v的数据类型需保持一致",yes,N/A,N/A
```

**⚠️ 必选Tensor记录行强制要求**：
- 对接口文档中每个必选 Tensor 参数，必须在 `factor_definition.csv` 中单独添加一行
- **因子类别**填`必选Tensor`，**因子名称**填参数名（如 `q`, `k`, `v`）
- **因子取值**、**典型值**、**泛化范围**均填 `N/A`
- **是否参与因子交互**填 `no`（不参与 PICT 组合）
- **约束说明**列填写该 Tensor 的关键信息：是否必选、支持的布局属性、数据类型约束等
- **目的**：便于后续用例生成脚本从 `factor_definition.csv` 中直接识别必选 Tensor 列表，无需硬编码

### 必选Tensor记录行示例

**示例**（npu_flash_attn）：
```
因子类别,因子名称,因子取值,典型值,泛化范围,约束说明,是否参与因子交互,dtype,shape
必选Tensor,q,N/A,N/A,N/A,"必选输入，公式中的q；支持layout_q布局；数据类型同tensor_dtype",no,"BFLOAT16,FLOAT16","(B,Q_S,Q_N,D)/(B,Q_N,Q_S,D)/(Q_T,Q_N,D)"
必选Tensor,k,N/A,N/A,N/A,"必选输入，公式中的k；支持layout_kv布局；数据类型同tensor_dtype",no,"BFLOAT16,FLOAT16","(B,KV_S,KV_N,D)/(B,KV_N,KV_S,D)/(KV_T,KV_N,D)/(num_blocks,block_size,KV_N,D)/(num_blocks,KV_N,block_size,D)"
必选Tensor,v,N/A,N/A,N/A,"必选输入，公式中的v；支持layout_kv布局；数据类型同tensor_dtype",no,"BFLOAT16,FLOAT16","(B,KV_S,KV_N,D)/(B,KV_N,KV_S,D)/(KV_T,KV_N,D)/(num_blocks,block_size,KV_N,D)/(num_blocks,KV_N,block_size,D)"
```

### 可选参数提取规则

**核心原则**：分析可选参数的填入要求，判断是否与某些 attr 存在关联约束。

| 提取项 | 因子类别 | 交互标记 | 示例 |
|-------|---------|---------|------|
| **存在性** | 可选Tensor | yes | `block_table: True, False` |
| **与 Attr 关联** | - | - | `mask_mode=3 时必须传入 attn_mask` |

### Attr 参数提取规则

**核心原则**：枚举值参与因子交互，固定值/随机值不参与交互。

| 取值类型 | 交互标记 | 处理方式 | 示例 |
|---------|---------|---------|------|
| **枚举值** | yes | 写入 pairwise.txt | `mask_mode: 0, 3` |
| **布尔值** | yes | 写入 pairwise.txt | `return_softmax_lse: 0, 1` |
| **固定值** | no | 用例生成时赋值 | `win_left: -1` |
| **随机值** | no | 用例生成时随机选取 | `softmax_scale: 随机值` |

## 维度因子处理规则

### 维度拆分规则

当算子文档中存在多个同类型维度参数时（如 Q_S 和 KV_S），按以下规则处理：

| 规则 | 说明 | 示例 |
|------|------|------|
| **独立区间因子** | 每个维度参数独立定义区间因子，标记为 `yes`，名称遵循 `{维度值}_interval` 格式 | Q_S_interval, KV_S_interval |
| **关系因子** | 定义序列长度维度间的关系因子，标记为 `yes`（头数倍数关系用 GQA区间 体现，不单独定义关系因子） | Q_S_KV_S_relation |
| **具体值不参与** | 维度的具体典型值标记为 `no` | B, Q_S, KV_S, Q_N, KV_N, D |
| **约束关联** | 区间因子与关系因子需满足逻辑一致性 | IF [Q_S_KV_S_relation] = "Q_S_equal_KV_S" THEN [Q_S_interval] = [KV_S_interval] |

### 维度关系因子示例

| 关系因子名称 | 因子取值 | 说明 | 对应场景 |
|-------------|---------|------|---------|
| `Q_S_KV_S_relation` | Q_S_equal_KV_S, Q_S_not_equal_KV_S | Q_S 与 KV_S 的大小关系 | Self-Attention、Cross-Attention |
| `D_equal_len` | 等长, 不等长 | Q/K 的 D（QK_D）与 V 的 D（V_D）是否相等；等长→V_D=QK_D，不等长→V_D≠QK_D | 存在 QK_D/V_D 双 D 的算子 |

**头数倍数关系用 GQA 区间因子体现**：
| 区间因子名称 | 取值 | 计算规则 | 对应场景 |
|-------------|------|---------|---------|
| `GQA_interval` | Gless16 | G = Q_N/KV_N ≤ 16，Q_N = G × KV_N | GQA/MQA（小倍数） |
| `GQA_interval` | Gmore16 | G = Q_N/KV_N > 16，Q_N = G × KV_N | GQA/MQA（大倍数） |

> **⚠️ 语义提醒**：GQA_interval 的值为 **G = Q_N/KV_N 倍数**，非 KV_N 本身。KV_N 从 N 因子生成，Q_N = G × KV_N。

### 维度区间因子示例

| 区间因子名称 | 因子取值 | 说明 |
|-------------|---------|------|
| `Q_S_interval` | less16, less1024, less4096, less8192, less16K, less64K, less128K | Q_S 的长度区间 |
| `KV_S_interval` | less16, less1024, less4096, less8192, less16K, less64K, less128K | KV_S 的长度区间 |
| `B_interval` | Bless16, Bless32, Bless128, Bless256 | B 轴的长度区间 |
| `GQA_interval` | Gless16, Gmore16 | GQA 头数倍数区间 |

**block_size / topK 特殊写法（R3）**：这两个因子的 `因子取值` 直接写字面量 `block_size` / `topK`（不枚举具体值）；具体典型值与范围写在 `典型值` / `泛化范围`。示例：`维度,block_size,block_size,"64,128,256,512,1024","[64,1024]",PA块大小,no,N/A,N/A`。

**⚠️ 命名强制规则**：区间因子名称必须为 `{对应维度值因子名称}_interval` 格式。
- **维度名称必须严格依据算子文档定义**，严禁预设 `Q_S`、`KV_S` 等特定算子符号。
- 示例：若文档定义序列长度为 `S1`，则区间因子为 `S1_interval`；若为 `Seq`，则为 `Seq_interval`。

### 典型值列填写规则（⚠️ 最高频错误来源，必须遵守）

**⚠️ 核心原则（强制）**：

**典型值与泛化范围提取必须严格遵守以下优先级顺序，不可跳过、不可颠倒：**

```
优先级1（最高）: FA_special_guide.md 或算子专属 special guide
      ↓ 若不存在或无对应因子
优先级2: 算子接口文档"约束说明"章节
      ↓ 若仍无
优先级3（兜底）: 经验默认值（见下方默认值表）
```

**强制执行流程**：

**步骤0：读取序列长度/B轴长度/GQA区间完整取值集合（强制第一步）**
- 读取 `FA_special_guide.md` 的"关键因子"章节下的"序列长度区间"表格
- **序列长度区间因子的取值必须完整使用**：`less16,less1024,less4096,less8192,less16K,less64K,less128K`
- **禁止**只取部分区间（如只取 less1024/less4096/less8192）
- 所有序列长度区间因子（如 S1_interval, S2_interval, Q_S_interval, KV_S_interval 等）的"因子取值"列必须完整包含这 7 个区间
- **B轴长度区间因子取值**：`Bless16,Bless32,Bless128,Bless256`
- **GQA区间因子取值**：`Gless16,Gmore16`

**步骤1：读取 FA_special_guide.md（强制第二步，不可跳过）**
- 路径：`.opencode/skills/fused-op-test-design/references/FA_special_guide.md`
- 从"典型值"表格提取：B（含 Bless16/Bless32/Bless128/Bless256）、N、D、blocksize、Gless16/Gmore16、less16/less1024/less4096/less8192/less16K/less64K/less128K 等所有维度因子的典型值和泛化范围
- 直接写入 factor_definition.csv 对应因子的"典型值"列和"泛化范围"列
- 在约束说明列标注来源：如"典型值来源：FA_special_guide.md"

**步骤2：若 FA_special_guide.md 中无对应因子 → 从接口文档"约束说明"提取**
- 在约束说明列标注："典型值来源：接口文档"

**步骤3：若接口文档也无 → 使用经验默认值表（见下方）**
- 在约束说明列标注："典型值来源：经验默认值"

**⚠️ 禁止行为**：
- **禁止**凭记忆或直觉填写典型值
- **禁止**从本文档示例中复制典型值（示例仅用于说明格式）
- **禁止**跳过 FA_special_guide.md 直接使用接口文档或经验值
- **禁止**只取部分序列长度区间（必须完整使用 8 个区间）
- **禁止**遗漏 B轴长度区间和 GQA区间因子

**典型值提取流程**：
```
0. 读取序列长度/B轴长度/GQA区间完整取值集合（强制第一步）
   ├── 读取 FA_special_guide.md 的"关键因子"→"序列长度区间"表格
   │   └── 序列长度区间因子取值固定为：less16,less1024,less4096,less8192,less16K,less64K,less128K
   ├── 读取 FA_special_guide.md 的"关键因子"→"B轴长度区间类别"表格
   │   └── B轴长度区间因子取值固定为：Bless16,Bless32,Bless128,Bless256
   ├── 读取 FA_special_guide.md 的"关键因子"→"GQA区间类别"表格
   │   └── GQA区间因子取值固定为：Gless16,Gmore16
   └── 所有序列长度区间因子必须完整使用这7个区间

1. 读取 FA_special_guide.md 的"典型值"表格（强制第二步，不可跳过）
   ├── 提取 B 的典型值和泛化范围（含 Bless16/Bless32/Bless128/Bless256）→ 写入 factor_definition.csv
   ├── 提取 GQA 的典型值和泛化范围（Gless16/Gmore16）→ 用于 Q_N/KV_N 头数因子
   ├── 提取 N 的典型值和泛化范围 → 用于 N1/N2 等 head 数因子
   ├── 提取 D 的典型值 → 写入 factor_definition.csv
   ├── 提取 blocksize 的典型值 → 用于 block_size 因子
   └── 提取 less16/less1024/less4096/less8192/less16K/less64K/less128K 的典型值和泛化范围
       → 写入对应区间因子的"典型值"列和"泛化范围"列

2. 若 FA_special_guide.md 中无对应因子 → 从接口文档"约束说明"提取
   └── 在约束说明列标注："典型值来源：接口文档"

3. 若接口文档也无 → 使用经验默认值表（见下方）
   └── 在约束说明列标注："典型值来源：经验默认值"

4. 写入 factor_definition.csv 典型值列
   ├── no 维度因子 → 直接写入逗号分隔列表
   ├── yes 维度区间 → 以 "区间名:值列表" 格式写入
   └── yes 普通因子 → 填 N/A
```

**经验默认值表（仅当 FA_special_guide.md 和接口文档都无对应因子时使用）**：

| 因子名称 | 典型值 | 泛化范围 | 说明 |
|---------|--------|---------|------|
| B | 1,2,4,8,16 | [1,1000] | Batch Size（**优先使用 B_interval 区间因子**） |
| Bless16 | 1,2,3,4,6,7,8,9,12,16 | [1,16] | B轴长度≤16 |
| Bless32 | 19,20,22,23,24,26,27,28,32 | [17,32] | B轴长度≤32 |
| Bless128 | 35,36,37,40,43,44,46,48,63,64,72,96,120,128 | [33,128] | B轴长度≤128 |
| Bless256 | 136,141,144,160,192,256 | [129,256] | B轴长度≤256 |
| N | 1,2,4,8,16,32,64 | [1,1000] | Head Num |
| D | 64,128,256 | N/A | Head Dim |
| blocksize | 16,32,64,128,256,512,1024 | N/A | PA模式block大小 |
| Gless16 | 8,10 | [1,16] | GQA头数≤16 |
| Gmore16 | 32,84,128 | [17,128] | GQA头数>16 |
| less16 | 2,3,8 | [2,16) | 序列长度<16 |
| less1024 | 256,512,768 | [17,1024] | 序列长度<1024 |
| less4096 | 2048,3072 | [1025,4096) | 序列长度<4096 |
| less8192 | 4096,6144 | [4097,8192) | 序列长度<8192 |
| less16K | 8192,12288 | [8193,16384) | 序列长度<16K |
| less64K | 16384,32768 | [16385,65536) | 序列长度<64K |
| less128K | 65536,98304 | [65537,131072) | 序列长度<128K |

| 因子类型 | 典型值列填写方式 | 示例 |
|---------|----------------|------|
| **yes 因子（普通枚举/属性）** | `N/A` | `N/A` |
| **yes 因子（维度区间）** | 以 `区间名:值列表` 格式写入所有区间的典型值 | `"less16:2,3,256...,less1024:256,320..."` |
| **no 维度因子（普通维度）** | 直接写入逗号分隔的典型值列表 | `1,2,3,4,6,7,8,9,12,16,24,32` |
| **no 维度因子（有区间因子）** | `参考区间因子` | `参考区间因子` |

**区间因子典型值格式说明**：
- 格式：`区间名1:值1,值2,区间名2:值1,值2`（用逗号分隔各区间条目）
- 示例：`"less16:2,3,256,less1024:256,320,384"`
- **注意**：整个字段必须用双引号包裹，因为内部包含逗号

**示例**（从 FA_special_guide.md 提取典型值和泛化范围）：
```
因子类别,因子名称,因子取值,典型值,泛化范围,约束说明,是否参与因子交互,dtype,shape
数据类型,tensor_dtype,"BFLOAT16,FLOAT16",N/A,N/A,q、k、v、attn_out的数据类型需相同,yes,N/A,N/A
B轴长度区间,B_interval,"Bless16,Bless32,Bless128,Bless256","Bless16:1,2,3,4,5,6,7,8,9,10,11,12,16,Bless32:19,20,22,23,24,26,27,28,32,Bless128:35,36,37,40,43,44,46,48,63,64,72,96,120,128,Bless256:136,141,144,160,192,256","[1,16],[17,32],[33,128],[129,256]",B轴长度区间,yes,N/A,N/A
GQA区间,GQA_interval,"Gless16,Gmore16","Gless16:8,10,Gmore16:32,84,128","[1,16],[17,128]",GQA头数倍数区间,yes,N/A,N/A
维度,B,N/A,参考区间因子,N/A,B轴长度值,no,N/A,N/A
维度,Q_N,N/A,参考区间因子,N/A,Q_N头数值,no,N/A,N/A
维度,KV_N,N/A,参考区间因子,N/A,KV_N头数值,no,N/A,N/A
 序列长度区间,Q_S_interval,"less16,less1024,less4096,less8192,less16K,less64K,less128K","less16:2,3,less1024:256,320,384,less4096:2122,2176,less8192:4104,6144,less16K:9216,12288,less64K:32768,65536,less128K:75348,118811","[2,16),[17,1024),[1025,4096),[4097,8192),[8193,16384),[16385,65536),[65537,131072)",Q_S长度区间,yes,N/A,N/A
属性,mask_mode,"0,3",N/A,N/A,mask_mode=0时win_left必须为-1,yes,INT,N/A
属性,win_left,-1,-1,N/A,所有场景固定为-1,no,INT,N/A
可选Tensor,block_table,"True,False",N/A,N/A,PagedAttention使能时必须传入,yes,INT32,"(B, max_num_blocks_per_seq)"
```

**⚠️ 注意**：示例中的典型值和泛化范围是从 FA_special_guide.md 提取的真实值，实际使用时必须从对应算子的 special guide 提取。

raw_cases 实例化时的逻辑：
1. 读取 PICT 输出的 `Q_S_interval=less1024`
2. 从典型值列解析 `less1024:256,320,384...`
3. 从中取一个值填入 Q_S 列

## ⚠️ CSV 格式强制规则（最高频错误，必须遵守）

### 规则0：CSV 文件编码必须为 UTF-8 with BOM（最高频错误）

**核心原则**：所有生成的 CSV 文件**必须使用 `utf-8-sig` 编码写入**（带 BOM 的 UTF-8），确保 Excel 打开时中文不乱码。

**Python 写入示例**：
```python
# 正确写法：指定 encoding='utf-8-sig'
with open('factor_definition.csv', 'w', encoding='utf-8-sig', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['因子类别', '因子名称', ...])
```

**编码转换命令**（生成后验证编码，若不是 UTF-8 with BOM 则转换）：
```bash
python3 -c "
import os
csv_file = 'factor_definition.csv'
with open(csv_file, 'r', encoding='utf-8') as f:
    content = f.read()
with open(csv_file, 'w', encoding='utf-8-sig', newline='') as f:
    f.write(content)
print('Converted to UTF-8 with BOM')
"
```

**验证方法**：
```bash
# 检查文件开头是否有 BOM 标记 (EF BB BF)
xxd factor_definition.csv | head -1
# 正确输出应以 efbb bf 开头
```

| 错误做法 | 正确做法 |
|---------|---------|
| `encoding='utf-8'` | `encoding='utf-8-sig'` |
| 生成后不检查编码 | 生成后执行编码转换/验证 |
| Excel 打开中文乱码才处理 | 写入时直接指定 utf-8-sig |

**适用范围**：本规则适用于所有生成的 CSV 文件，包括：
- `factor_definition.csv`
- `pairwise_result.csv`
- `raw_cases.csv`
- `ttk.csv` / `aclnn.csv` 等所有用例 CSV

> **⚠️ 分隔符子规则（强制）**：所有生成的 CSV 文件**必须使用逗号 `,` 作为字段分隔符**，严禁使用 Tab（`\t`）或其他分隔符。
> - 写入时必须显式指定 `delimiter=','`（Python `csv.writer` 默认即为逗号，但不可被 PICT 工具默认输出的 Tab 覆盖）。
> - **PICT 工具输出**：PICT 生成的 `pairwise_result.csv` 默认使用 Tab 分隔，**生成后必须转换为逗号分隔**再供下游使用。
> - 读取 PICT 输出时必须指定 `delimiter='\t'`，但写出所有下游 CSV 时必须使用逗号。

```python
# PICT 输出读取(Tab分隔) → 转换写出(逗号分隔)示例
import csv
with open('pict_output.txt', encoding='utf-8') as f:
    pict_rows = list(csv.DictReader(f, delimiter='\t'))  # 读取Tab分隔的PICT输出
with open('pairwise_result.csv', 'w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=pict_rows[0].keys())  # 默认delimiter=','
    writer.writeheader()
    writer.writerows(pict_rows)
```

### 规则1：每行严格 9 列

**每行必须有且仅有 9 列**（7列基础列 + dtype + shape），生成后必须用脚本或工具校验列数。

| 常见错误 | 根因 |
|---------|------|
| 列数 > 9 | 字段内含逗号但未加双引号，CSV 解析时分裂成多列 |
| 列数 < 9 | 遗漏了某一列（最常见：dtype/shape列留空或缺失） |

### 规则2：含逗号字段必须双引号包裹

**任何字段值内部包含逗号时，必须用双引号包裹整个字段值。**

| 字段 | 错误写法 | 正确写法 |
|------|---------|---------|
| 因子取值 | `BF16, FP16` | `"BF16, FP16"` |
| 因子取值 | `equal, not_equal` | `"equal, not_equal"` |
| 泛化范围 | `[2,131072)` | `"[2,131072)"` |
| 约束说明 | `KV_N > 0, Q_N % KV_N == 0` | `"KV_N > 0, Q_N % KV_N == 0"` |
| 约束说明 | `1开启softmax_lse输出,0关闭` | `"1开启softmax_lse输出,0关闭"` |
| dtype | `BFLOAT16, FLOAT16` | `"BFLOAT16, FLOAT16"` |
| shape | `(B, Q_S, Q_N, D)/(B, Q_N, Q_S, D)` | `"(B, Q_S, Q_N, D)/(B, Q_N, Q_S, D)"` |

### 规则3：泛化范围列提取规则（必须遵守）

**⚠️ 核心原则**：泛化范围列的填写需根据**是否参与因子交互**区分处理。

**提取流程**（严格按顺序执行）：
```
1. 判断因子是否参与因子交互（查看"是否参与因子交互"列）：
   ├── 若为 yes（枚举/属性/关系/区间等）：
   │   └── 泛化范围列填 N/A（无需提取）
   │
   └── 若为 no（维度因子/固定值）：
       ├── 第一步：优先读取 FA_special_guide.md 的"典型值"表格
       │   ├── 查找对应因子行的"泛化范围"列
       │   └── 若存在 → 直接复制到 factor_definition.csv 的"泛化范围"列
       │
       ├── 第二步：若 FA_special_guide.md 中无泛化范围 → 必须扫描接口文档"约束说明"章节
       │   ├── 搜索该因子的数值范围描述（如 "1000 >= B >= 1", "block_size 为 16 的倍数，最大支持 1024"）
       │   ├── 提取最小值和最大值
       │   └── 转换为标准格式 [min, max] 或 [min, max) 写入"泛化范围"列
       │       示例：
       │       - "1000 >= B >= 1" → [1, 1000]
       │       - "block_size 为 16 的倍数，最大支持 1024" → [16, 1024]
       │
       └── 第三步：若接口文档也无明确范围 → 填写 N/A（并在约束说明列注明"无泛化范围"）
```

| 场景 | 写法 | 来源 |
|------|------|------|
| **yes 因子（枚举/属性/关系等）** | `N/A` | - |
| **维度区间因子（special_guide有泛化范围）** | `[2,16)`, `[17,1024]` 等 | special guide "泛化范围"列 |
| **B轴长度区间因子（special_guide有泛化范围）** | `[1,16]`, `[17,32]`, `[33,128]`, `[129,256]` | special guide "泛化范围"列 |
| **GQA区间因子（special_guide有泛化范围）** | `[1,16]`, `[17,128]` | special guide "泛化范围"列 |
| **no 维度因子（special_guide无，接口文档有）** | `[1, 1000]`, `[16, 1024]` | **接口文档"约束说明"（必须解析数值范围）** |
| **固定值因子（所有场景固定）** | `固定值1`, `固定值512` | 接口文档（明确标注为固定值） |

**示例**（从 FA_special_guide.md 提取）：
| 因子名称 | special_guide泛化范围 | factor_definition.csv泛化范围 |
|---------|---------------------|---------------------------|
| less16 | `[2，16）` | `[2,16)` |
| less1024 | `[17，1024]` | `[17,1024]` |
| less4096 | `[1025，4096）` | `[1025,4096)` |
| Bless16 | `[1,16]` | `[1,16]` |
| Bless32 | `[17,32]` | `[17,32]` |
| Bless128 | `[33,128]` | `[33,128]` |
| Bless256 | `[129,256]` | `[129,256]` |
| Gless16 | `[1,16]` | `[1,16]` |
| Gmore16 | `[17,128]` | `[17,128]` |

### 规则4：生成后必做校验

```bash
python3 -c "
import csv, sys
with open('factor_definition.csv') as f:
    for i, row in enumerate(csv.reader(f), 1):
        if len(row) != 9:
            print(f'Row {i}: {len(row)} cols -> {row}'); sys.exit(1)
print('PASS: all rows have 9 columns')
"
```

## 生成规则

1. **逐因子提取**：从算子接口文档中提取的每个因子都需要在 CSV 中占一行。
2. **明确标记**：对于固定值（如 D=128）、参考因子（如 seq_length、seq_aligned）等不参与 PICT 配对的因子，必须标记为 `no`。
3. **取值完整**：因子取值列需包含所有可能的取值，使用逗号分隔，如包含逗号需用双引号包裹。
4. **典型值规则**（详见"典型值列填写规则"章节）：
   - yes 普通枚举/属性因子填 `N/A`
   - yes 维度区间因子以 `区间名:值列表` 格式填写
   - no 维度因子若有对应区间因子，填 `参考区间因子`
   - no 维度因子若无区间因子，填具体数值
5. **CSV 格式自检**：每行必须严格 9 列（8 个逗号分隔）。含逗号的字段值必须用双引号包裹。

## ⚠️ 典型值来源校验清单（生成 factor_definition.csv 后必须执行）

生成 `factor_definition.csv` 后，必须逐项核对以下清单，确保典型值提取优先级被严格遵守：

| 检查项 | 判定标准 | 验证方法 |
|--------|---------|---------|
| **序列长度区间取值完整** | 所有序列长度区间因子的"因子取值"列必须完整包含：`less16,less1024,less4096,less8192,less16K,less64K,less128K`（7个区间） | 检查每个区间因子的因子取值列 |
| **B轴长度区间取值完整** | B_interval 的"因子取值"列必须完整包含：`Bless16,Bless32,Bless128,Bless256` | 检查 B_interval 因子取值列 |
| **GQA区间取值完整** | GQA_interval 的"因子取值"列必须完整包含：`Gless16,Gmore16` | 检查 GQA_interval 因子取值列 |
| **FA_special_guide.md 已读取** | 执行生成前必须先读取 FA_special_guide.md | 检查生成日志或手动确认 |
| **B 的典型值来源正确** | B 的典型值必须与 FA_special_guide.md 的 Bless16/Bless32/Bless128/Bless256 行一致（B 作为区间因子，典型值填"参考区间因子"） | 对比 FA_special_guide.md 的 B 行 |
| **N 的典型值来源正确** | N 的典型值必须与 FA_special_guide.md 一致：`1,2,4,8,16,28,32,64,80,96,128` | 对比 FA_special_guide.md 的 N 行 |
| **D 的典型值来源正确** | D 的典型值必须与 FA_special_guide.md 一致：`40,64,80,96,120,127,128,192,256` | 对比 FA_special_guide.md 的 D 行 |
| **blocksize 的典型值来源正确** | block_size 的典型值必须与 FA_special_guide.md 一致：`16,32,64,128,512,1024` | 对比 FA_special_guide.md 的 blocksize 行 |
| **GQA 的典型值来源正确** | Gless16/Gmore16 的典型值必须与 FA_special_guide.md 一致：`Gless16:8,10; Gmore16:32,84,128` | 对比 FA_special_guide.md 的 GQA 行 |
| **区间因子典型值来源正确** | less16/less1024/less4096 等的典型值必须与 FA_special_guide.md 一致 | 逐一对比 FA_special_guide.md 的区间行 |
| **区间因子泛化范围来源正确** | 泛化范围必须与 FA_special_guide.md 一致（注意将中文逗号/括号转换为英文） | 逐一对比 FA_special_guide.md 的泛化范围列 |
| **约束说明列标注来源** | 每个维度因子的约束说明列必须包含"典型值来源：FA_special_guide.md"或"典型值来源：接口文档"或"典型值来源：经验默认值" | 检查约束说明列文本 |
| **未从示例复制典型值** | 典型值不是从本文档示例中复制的 | 人工核对 |

**快速校验脚本**（生成 factor_definition.csv 后必须执行）：
```bash
python3 -c "
import csv, sys

# 读取 FA_special_guide.md 的典型值（硬编码标准值）
FA_STANDARD = {
    'B': '1,2,3,4,5,6,7,8,9,10,11,12,16,19,20,22,23,24,26,27,28,32,35,36,37,40,43,44,46,48,63,64,72,96,120,128,136,141,144,160,192,256',
    'N': '1,2,4,8,16,28,32,64,80,96,128',
    'D': '40,64,80,96,120,127,128,192,256',
    'blocksize': '16,32,64,128,512,1024',
    'Gless16': '8,10',
    'Gmore16': '32,84,128',
}

# 序列长度区间完整取值集合（因子取值列必须完整包含）
SEQ_INTERVAL_FULL = {'less16','less1024','less4096','less8192','less16K','less64K','less128K'}

# B轴长度区间完整取值集合
B_INTERVAL_FULL = {'Bless16','Bless32','Bless128','Bless256'}

# GQA区间完整取值集合
GQA_INTERVAL_FULL = {'Gless16','Gmore16'}

errors = []
with open('factor_definition.csv') as f:
    for row in csv.DictReader(f):
        name = row['因子名称'].strip()
        typical = row['典型值'].strip()
        values = row['因子取值'].strip()
        constraint = row['约束说明'].strip()
        cat = row['因子类别'].strip()
        
        # 检查序列长度区间因子的"因子取值"列是否完整
        if cat == '序列长度区间':
            interval_vals = set(v.strip() for v in values.split(','))
            if interval_vals != SEQ_INTERVAL_FULL:
                missing = SEQ_INTERVAL_FULL - interval_vals
                extra = interval_vals - SEQ_INTERVAL_FULL
                if missing:
                    errors.append(f'{name}[因子取值]: 缺少区间 {missing}')
                if extra:
                    errors.append(f'{name}[因子取值]: 多余区间 {extra}')
            
            # 检查典型值列是否包含所有7个区间的映射
            for interval in SEQ_INTERVAL_FULL:
                if interval + ':' not in typical:
                    errors.append(f'{name}[典型值]: 缺少{interval}的典型值映射')
        
        # 检查 B轴长度区间因子的"因子取值"列是否完整
        if cat == 'B轴长度区间':
            interval_vals = set(v.strip() for v in values.split(','))
            if interval_vals != B_INTERVAL_FULL:
                missing = B_INTERVAL_FULL - interval_vals
                extra = interval_vals - B_INTERVAL_FULL
                if missing:
                    errors.append(f'{name}[因子取值]: 缺少区间 {missing}')
                if extra:
                    errors.append(f'{name}[因子取值]: 多余区间 {extra}')
            
            # 检查典型值列是否包含所有4个区间的映射
            for interval in B_INTERVAL_FULL:
                if interval + ':' not in typical:
                    errors.append(f'{name}[典型值]: 缺少{interval}的典型值映射')
        
        # 检查 GQA区间因子的"因子取值"列是否完整
        if cat == 'GQA区间':
            interval_vals = set(v.strip() for v in values.split(','))
            if interval_vals != GQA_INTERVAL_FULL:
                missing = GQA_INTERVAL_FULL - interval_vals
                extra = interval_vals - GQA_INTERVAL_FULL
                if missing:
                    errors.append(f'{name}[因子取值]: 缺少区间 {missing}')
                if extra:
                    errors.append(f'{name}[因子取值]: 多余区间 {extra}')
            
            # 检查典型值列是否包含所有2个区间的映射
            for interval in GQA_INTERVAL_FULL:
                if interval + ':' not in typical:
                    errors.append(f'{name}[典型值]: 缺少{interval}的典型值映射')
        
        # 检查 B/N/D/blocksize/GQA 的典型值是否与 FA_special_guide 一致
        if name in FA_STANDARD:
            fa_vals = set(FA_STANDARD[name].split(','))
            csv_vals = set(typical.split(','))
            if fa_vals != csv_vals and typical != '参考区间因子' and typical != 'N/A':
                if not csv_vals.issubset(fa_vals):
                    errors.append(f'{name}[典型值]: 与FA_special_guide.md不一致')
        
        # 检查约束说明是否标注来源
        if cat == '维度' and row['是否参与因子交互'].strip() == 'no':
            if '典型值来源' not in constraint:
                errors.append(f'{name}: 约束说明列未标注典型值来源')

if errors:
    print('FAIL: 典型值来源校验失败')
    for e in errors:
        print(f'  - {e}')
    sys.exit(1)
print('PASS: 典型值来源校验通过')
"
```
