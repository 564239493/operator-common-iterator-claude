# 算子测试因子提取完整指南

本文档提供从算子接口文档中提取测试因子的完整指南，适用于所有算子。

## ⚠️ 前置必读

**约束提取是最高频错误来源**。在开始因子提取前，**必须先阅读** [constraint_extraction_checklist.md](constraint_extraction_checklist.md)，掌握逐表逐单元格扫描的标准化流程。

---

## 一、提取流程

### 步骤 0：读取 special guide（⚠️ 典型值与泛化范围提取强制步骤）

**在开始因子提取前，必须先读取算子的 special guide 文件**：
- **路径**：`.opencode/skills/fused-op-test-design/references/FA_special_guide.md`
- **若不存在**：从接口文档的"约束说明"章节提取典型值和泛化范围

**提取内容**：
- 维度因子典型值（B, N, D 等）→ 写入 factor_definition.csv "典型值"列
- 序列长度区间因子典型值（less16, less1024, less4096 等）→ 写入 factor_definition.csv "典型值"列
- **B轴长度区间因子典型值**（Bless16, Bless32, Bless128, Bless256 等）→ 写入 factor_definition.csv "典型值"列
- **GQA区间因子典型值**（Gless16, Gmore16 等）→ 写入 factor_definition.csv "典型值"列
- **泛化范围**（如 `[1,16)`, `[17,1024)`, `[1025,4096)` 等）→ **直接写入 factor_definition.csv "泛化范围"列**
- 用例生成规则（如 40%典型值，60%泛化）

**⚠️ 泛化范围提取强制规则（最高优先级）**：
1.  **优先**：从 FA_special_guide.md 的"泛化范围"列直接提取。
2.  **次优**：若 special guide 中无泛化范围，**必须**扫描接口文档"约束说明"章节，提取数值范围描述（如 `1000 >= B >= 1`），并转换为 `[min, max]` 格式。
3.  **禁止**：随意填写 `N/A`。除非文档中确实没有任何范围描述，否则必须提取。

**⚠️ 禁止**：
- 直接从参考文档示例中复制典型值，示例仅用于说明格式

### 步骤 1：识别参数来源

阅读算子文档的以下章节：
1. **函数原型**：获取所有参数名称及顺序
2. **参数说明**：获取数据类型、Shape、默认值、取值范围
3. **约束说明**：获取参数间的依赖、互斥、维度限制（**必须逐表逐单元格完整阅读**）

### 步骤 2：约束优先级判定（关键）

**约束优先级**（从高到低）：
```
特性交叉校验 > 一致性校验 > 存在性校验 > 单参数校验
```

**判定规则**：
- 若**低优先级**约束说"取值范围 >= -1"，但**高优先级**约束说"必须为 -1" → **以高优先级为准**
- 若**所有合法场景**下参数值都固定 → 标记为 `no`，不参与交互
- 若**部分场景**下参数值可变 → 标记为 `yes`，参与交互

### 步骤 3：因子分类与交互判定

| 因子类别 | 因子类型 | 判定标准 | 交互标记 | 典型值填写 | dtype填写 | shape填写 |
|---------|---------|---------|---------|-----------|----------|----------|
| **数据类型** | Tensor dtype | 不同 dtype 触发不同计算内核 | **yes** | N/A | N/A | N/A |
| **维度** | 具体维度值 | B, S, N, D, block_size 等出现在 Shape 定义中 | **no** | 填写典型值 | N/A | N/A |
| **维度关系** | 维度间关联 | 定义维度间的约束关系（如 Q_N 与 KV_N 倍数关系、Q_S 与 KV_S 大小关系） | **yes** | N/A | N/A | N/A |
| **序列长度区间** | 区间因子 | less16, less1024 等区间范围 | **yes** | N/A | N/A | N/A |
| **B轴长度区间** | 区间因子 | Bless16, Bless32, Bless128, Bless256 等区间范围 | **yes** | N/A | N/A | N/A |
| **GQA区间** | 区间因子 | Gless16, Gmore16 等区间范围 | **yes** | N/A | N/A | N/A |
| **属性** | 枚举属性 | 离散取值，直接影响功能分支（如 mask_mode: 0,3） | **yes** | N/A | 接口文档数据类型 | N/A |
| **属性** | 布局属性 | layout_q, layout_kv, layout_out 等枚举布局 | **yes** | N/A | STRING | N/A |
| **属性** | 特性开关 | 控制可选功能是否使能（如 return_softmax_lse: 0,1） | **yes** | N/A | INT | N/A |
| **属性** | 固定值属性 | 所有场景下都固定的参数（如 win_left=-1, max_seqlen_q=-1） | **no** | 填写固定值 | 接口文档数据类型 | N/A |
| **属性** | 随机值属性 | 可取任意合法值的参数（如 softmax_scale 可随机取值） | **no** | 填写典型值 | 接口文档数据类型 | N/A |
| **可选Tensor** | 存在性 | 参数是否传入（True/False） | **yes** | N/A | 接口文档数据类型 | 接口文档shape |
| **必选Tensor** | Tensor记录 | 每个必选Tensor单独一行 | **no** | N/A | 接口文档数据类型 | 接口文档shape |
| **输出Tensor** | 必选输出Tensor记录 | 接口文档标注"固定输出"或无条件始终返回 | **no** | N/A | 接口文档数据类型 | 接口文档shape |
| **可选输出Tensor** | 可选输出Tensor记录 | 接口文档标注"可选输出"或依赖特定条件（如return_softmax_lse=1） | **no** | N/A | 接口文档数据类型 | 接口文档shape |

---

### ⚠️ 步骤 3.1：序列长度与维度关系因子强制提取规则（最高频遗漏）

**核心原则**：
1. **只要存在序列长度维度，必须提取区间因子**
2. **只要存在多个同类型维度，必须提取关系因子**

**统一提取决策树**：
```
扫描算子文档 Shape 定义
    │
    ├── 发现 B 轴（batch 维度）？
    │   ├── 是 → 添加 B 轴长度区间因子：
    │   │   - 类别=B轴长度区间，名称=B_interval，交互=yes
    │   │   - 取值=Bless16, Bless32, Bless128, Bless256（从 FA_special_guide.md 复用标准区间定义）
    │   │   - 维度因子 B 交互=no，典型值=参考区间因子
    │   └── 否 → 跳过
    │
    ├── 发现 Q_N/KV_N 头数对（GQA/MQA 场景）？
    │   ├── 是 → 添加 GQA 区间因子（体现头数倍数关系）：
    │   │   - 类别=GQA区间，名称=GQA_interval，交互=yes
    │   │   - 取值=Gless16, Gmore16（从 FA_special_guide.md 复用标准区间定义）
    │   │   - 维度因子 Q_N/KV_N 交互=no，典型值=参考区间因子
    │   └── 否 → 跳过
    │
    ├── 发现序列长度符号？（文档中定义的序列维度，如 S/Seq/T/S1/S2/Q_S/KV_S 等）
    │   ├── 是 → 对每个序列长度符号执行：
    │   │   1. 添加维度因子行：类别=维度，名称={SeqDim}，交互=no，典型值=参考区间因子
    │   │   2. 添加区间因子行：类别=序列长度区间，名称={SeqDim}_interval，交互=yes
    │   │   3. 从 FA_special_guide.md 复用标准区间定义（less16, less1024, less4096, less8192, less16K, less64K, less128K）
    │   │
    │   └── 存在多个序列长度符号？（如文档定义了 S1 和 S2）
    │       ├── 是 → 必须额外添加关系因子：
    │       │   - 类别=维度关系，名称={SeqDim1}_{SeqDim2}_relation，交互=yes
    │       │   - 取值={SeqDim1}_equal_{SeqDim2}, {SeqDim1}_not_equal_{SeqDim2}
    │       └── 否 → 跳过关系因子
    │
    └── 发现其他同类型维度对？（如 N1/N2, H1/H2 等，非 Q_N/KV_N 头数对）
        ├── 是 → 添加关系因子：
        │   - 名称={DimA}_{DimB}_relation，交互=yes
        │   - 取值={DimA}_equal_{DimB}, {DimA}_double_{DimB}, ...
        └── 否 → 跳过
```

**命名与规则对照表**（`{}` 中为文档实际定义的符号）：
| 场景 | 维度因子（no） | 区间因子（yes） | 关系因子（yes） |
|------|---------------|----------------|----------------|
| B轴 | `B` | `B_interval`（取值：Bless16,Bless32,Bless128,Bless256） | - |
| 头数倍数GQA | `Q_N`, `KV_N` | `GQA_interval`（取值：Gless16,Gmore16） | - |
| 单个序列长度 `{S}` | `{S}` | `{S}_interval`（取值：less16,less1024,less4096,less8192,less16K,less64K,less128K） | - |
| 两个序列长度 `{S1}`, `{S2}` | `{S1}`, `{S2}` | `{S1}_interval`, `{S2}_interval` | `{S1}_{S2}_relation` |
| 通用维度对 `{A}`, `{B}` | `{A}`, `{B}` | - | `{A}_{B}_relation` |

**实际算子示例**：
| 算子 | 文档序列符号 | 提取结果 |
|------|-------------|---------|
| npu_flash_attn | Q_S, KV_S | B, B_interval, Q_N, KV_N, GQA_interval, Q_S, Q_S_interval, KV_S, KV_S_interval, Q_S_KV_S_relation |
| npu_lightning_index | S1, S2 | B, B_interval, S1, S1_interval, S2, S2_interval, S1_S2_relation |
| 通用单序列算子 | S | B, B_interval, S, S_interval |

**强制要求**：
| 规则 | 要求 |
|------|------|
| 维度因子 | 必须标记 `no`，典型值填 `参考区间因子` |
| 区间因子 | 必须标记 `yes`，名称以 `_interval` 结尾 |
| 关系因子 | 必须标记 `yes`，名称含 `_relation` 后缀，至少 2 种关系 |
| **序列长度关系因子取值** | **仅包含 `equal` 和 `not_equal`，禁止使用 `greater`/`less`**（详见 FA_special_guide.md 统一规则） |
| **头数倍数关系体现方式** | **用 GQA 区间因子（GQA_interval: Gless16, Gmore16）体现，不再单独定义 Q_N_KV_N_relation**（详见 FA_special_guide.md 关键因子） |
| **B轴长度体现方式** | **用 B轴长度区间因子（B_interval: Bless16, Bless32, Bless128, Bless256）体现**（详见 FA_special_guide.md 关键因子） |
| 典型值来源 | FA_special_guide.md 标准库 > 算子专属 special guide > 接口文档 |

**⚠️ 常见错误**：
| 错误 | 正确做法 |
|------|---------|
| 只提取维度因子，漏掉区间因子 | 必须同时提取维度（no）和区间（yes） |
| 维度因子标记为 yes | 维度因子必须标记 no |
| 多个序列长度但无关系因子 | 必须提取 `{SeqDim1}_{SeqDim2}_relation` |
| 关系因子标记 no | 维度关系因子必须标记 yes |
| 直接套用 S1/S2 到其他算子 | 必须从文档提取实际的序列长度符号 |
| 序列长度关系使用greater/less | **序列长度关系仅使用equal/not_equal**，不区分大于小于 |
| 单独定义 Q_N_KV_N_relation | **头数倍数关系用 GQA_interval（Gless16/Gmore16）体现，不单独定义关系因子** |
| B 仅作为普通维度 no 因子 | **B 需定义 B_interval 区间因子（Bless16/Bless32/Bless128/Bless256）参与交互** |

---

## 二、因子提取策略

### 2.1 必选 Tensor 提取规则

**核心原则**：必选 Tensor 需提取数据类型、维度值、维度间关联关系，**并为每个必选 Tensor 单独添加一行记录到 factor_definition.csv**。

| 提取项 | 说明 | 示例 |
|-------|------|------|
| **数据类型** | 提取 Tensor 支持的 dtype，作为参与交互的因子 | `tensor_dtype: BFLOAT16, FLOAT16` |
| **维度值** | 提取 Shape 中各轴的具体维度值（B, S, N, D 等），标记为 `no` | `B: 1,2,4,8,16`，`D: 128` |
| **维度间关联** | 提取不同 Tensor 维度间的约束关系，作为参与交互的因子 | 序列长度关系 `Q_S_KV_S_relation`；头数倍数关系用 `GQA_interval: Gless16, Gmore16` |
| **必选Tensor记录** | 为每个必选 Tensor 单独添加一行，标记为 `no`，不参与交互 | `q`, `k`, `v`（各占一行） |

**⚠️ 必选Tensor记录行强制要求**：
- 对接口文档中每个必选 Tensor 参数，必须在 `factor_definition.csv` 中单独添加一行
- **因子类别**填`必选Tensor`，**因子名称**填参数名（如 `q`, `k`, `v`）
- **因子取值**、**典型值**、**泛化范围**均填 `N/A`
- **是否参与因子交互**填 `no`
- **约束说明**列填写该 Tensor 的关键信息：是否必选、支持的布局属性、数据类型约束等
- **目的**：便于后续用例生成脚本从 `factor_definition.csv` 中直接识别必选 Tensor 列表，无需硬编码

**维度间关联因子示例**（Flash Attention）：
- `GQA_interval`：Q 与 KV 的头数倍数关系（影响 GQA/MQA 场景），取值 Gless16/Gmore16
- `Q_S_KV_S_relation`：Q 与 KV 的序列长度大小关系（影响精度和性能）

### 2.2 可选参数提取规则

**核心原则**：分析可选参数的填入要求，判断是否与某些 attr 存在关联约束。

| 检查项 | 说明 | 示例 |
|-------|------|------|
| **存在性约束** | 什么条件下必须传入/不支持传入 | `layout_q=TND 时必须传入 cu_seqlens_q` |
| **与 Attr 关联** | 可选参数是否受某个 attr 控制 | `mask_mode=3 时必须传入 attn_mask` |
| **Shape/Dtype 约束** | 可选 Tensor 自身的 Shape 和 Dtype | `sinks: shape=(Q_N,), dtype=FLOAT32` |

### 2.2.1 输出Tensor提取规则（必选输出 vs 可选输出）

**核心原则**：从接口文档"返回值说明"章节判断输出 Tensor 是必选还是可选。

| 判定标准 | 因子类别 | 约束说明格式 | 示例 |
|---------|---------|-------------|------|
| **必选输出**：文档标注"固定输出"或无条件始终返回 | `输出Tensor` | `dtype推导：XXX；shape推导：XXX` | attn_out |
| **可选输出**：文档标注"可选输出"或依赖特定条件 | `可选输出Tensor` | `可选输出；当{条件}时输出；dtype推导：XXX；shape推导：XXX` | softmax_lse |

**⚠️ 输出Tensor记录行强制要求**：
- 对接口文档中每个输出 Tensor 参数，必须在 `factor_definition.csv` 中单独添加一行
- **因子类别**：必选输出填 `输出Tensor`，可选输出填 `可选输出Tensor`
- **因子名称**：填输出参数名（如 `attn_out`, `softmax_lse`）
- **因子取值**、**典型值**、**泛化范围**均填 `N/A`
- **是否参与因子交互**填 `no`
- **约束说明**列必须包含：
  - 可选输出：以"可选输出"开头，明确输出条件（如 `可选输出；当return_softmax_lse=1时输出`）
  - dtype推导规则（如 `dtype推导：同tensor_dtype` 或 `dtype推导：固定FLOAT32`）
  - shape推导规则（如 `shape推导：layout_out=BNSD时为(B,Q_N,Q_S,D)...`）
- **dtype/shape列**：从接口文档"返回值说明"提取

**示例**（npu_flash_attn）：
```csv
输出Tensor,attn_out,N/A,N/A,N/A,"dtype推导：同tensor_dtype；shape推导：layout_out=BNSD时为(B,Q_N,Q_S,D)...",no,"BFLOAT16,FLOAT16","(B,Q_S,Q_N,D)/(B,Q_N,Q_S,D)/(Q_T,Q_N,D)"
可选输出Tensor,softmax_lse,N/A,N/A,N/A,"可选输出；当return_softmax_lse=1时输出；dtype推导：固定FLOAT32；shape推导：...",no,FLOAT32,"(B,Q_N,Q_S)/(Q_N,Q_T)"
```

### 2.3 Attr 参数提取规则

**核心原则**：枚举值参与因子交互，固定值/随机值不参与交互（在用例生成时处理）。

| 取值类型 | 判定标准 | 交互标记 | 处理方式 | 示例 |
|---------|---------|---------|---------|------|
| **枚举值** | 有明确的离散取值集合 | **yes** | 写入 pairwise.txt 参与组合 | `mask_mode: 0, 3` |
| **布尔值** | 只有 0/1 或 True/False | **yes** | 写入 pairwise.txt 参与组合 | `return_softmax_lse: 0, 1` |
| **固定值** | 所有场景下都固定为同一值 | **no** | 用例生成时直接赋值 | `win_left: -1` |
| **随机值** | 可取范围内任意值，无特殊约束 | **no** | 用例生成时随机选取 | `softmax_scale: 随机值` |

**判定流程**：
```
读取参数约束说明
    │
    ├── 是否有明确枚举值？（如 "支持输入为 0、3"）
    │   ├── 是 → 标记 yes，枚举值写入 pairwise.txt
    │   └── 否 → 继续
    │
    ├── 是否所有场景都固定？（检查一致性校验+特性交叉校验）
    │   ├── 是 → 标记 no，典型值填固定值
    │   └── 否 → 继续
    │
    └── 是否为可取任意值的参数？
        ├── 是 → 标记 no，典型值填默认值，用例生成时随机选取
        └── 否 → 标记 no，填写典型值
```

**典型案例**：
| 参数 | 约束描述 | 判定结果 | 原因 |
|------|---------|---------|------|
| `mask_mode` | "支持输入范围仅为 0、3" | yes，枚举 | 明确枚举值 |
| `win_left` | "mask_mode=0或3时都必须为-1" | no，固定值 | 所有场景固定 |
| `softmax_scale` | "可显式设置缩放因子" | no，随机值 | 无特殊约束，用例生成时随机选 |
| `deterministic` | "1代表开启，0代表关闭" | yes，布尔 | 明确 0/1 枚举 |

### 2.3.1 ⚠️ 属性因子交互判定通用规则（最高频错误）

**核心原则**：**控制别人 → yes，只管自己 → no**

**判定决策树**（必须按顺序执行）：
```
读取属性参数 P
    │
    ├── P 是否控制其他参数的存在性？（如 return_value 控制某 Tensor 是否输出）
    │   ├── 是 → yes
    │   └── 否 → 继续
    │
    ├── P 是否决定其他参数的形态/模板？（如 layout 决定 shape 模板）
    │   ├── 是 → yes
    │   └── 否 → 继续
    │
    ├── P 是否与其他参数有约束关系？（依赖/互斥/匹配表）
    │   ├── 是 → yes
    │   └── 否 → 继续
    │
    ├── P 是否触发不同的功能分支/计算内核？（如 mode=0 vs mode=3 走不同逻辑）
    │   ├── 是 → yes
    │   └── 否 → 继续
    │
    └── 以上都不是 → no（仅影响自身维度值，用例生成时随机/循环选取）
```

**规则对照表**：
| 判定条件 | 标记 | 示例 |
|---------|------|------|
| 控制 Tensor 存在性 | **yes** | `return_value` 控制 sparse_values 输出 |
| 决定 shape/dtype 模板 | **yes** | `layout_query` 决定 query shape 模板 |
| 存在依赖/互斥约束 | **yes** | `layout_key=TND` → `actual_seq_lengths_key` 必传 |
| 有匹配关系表 | **yes** | layout_q/layout_kv 匹配表 |
| 触发不同计算分支 | **yes** | `sparse_mode` 0=defaultMask, 3=causal |
| 仅影响某维度大小 | **no** | `sparse_count` 只影响输出最后一维 |
| 所有场景固定 | **no** | `pre_tokens` 固定 2^63-1 |
| 可取任意值无约束 | **no** | `softmax_scale` 随机选取 |

**典型错误案例**：
| 错误 | 根因 | 正确做法 |
|------|------|---------|
| `sparse_count` 标记为 yes | 看到取值多，以为要参与组合 | 仅影响输出维度大小，不控制其他参数 → no |
| `block_size` 标记为 yes | 看到取值范围，以为要参与交互 | 属于维度轴值，决定 tensor shape → no |
| `layout_q` 标记为 no | 只看到它是枚举，没识别出匹配关系表 | 决定 shape 模板 + 有匹配关系表 → yes |

**标记为 no 的处理方式**：
- 典型值列：填写 2~3 个代表性值（如 `1,2048,8192`）
- 用例生成时：从典型值中随机/循环选取，不写入 pairwise.txt

---

## 三、固定值判定规则

### 判定矩阵

| 约束描述 | 判定结果 | 处理方式 |
|---------|---------|---------|
| "必须为X" | 全局固定 | 标记 no，典型值填 X |
| "固定为X" | 全局固定 | 标记 no，典型值填 X |
| "当A=X时，B必须为Y" + "当A=Z时，B必须为Y" | 所有场景都固定 | 标记 no，典型值填 Y |
| "当A=X时，B必须为Y" + "当A=Z时，B可变" | 部分场景可变 | 标记 yes，通过约束控制 |
| "取值范围 >= X" | 仅单参数校验 | **必须检查高优先级约束** |

### 典型错误案例

**案例 1：win_left/win_right 误判**
```
单参数校验：值需要 >= -1
一致性校验：mask_mode=0时，win_left和win_right必须为-1
           mask_mode=3时，win_left和win_right必须为-1
```
**错误判定**：看到 `>= -1`，以为可以取多个值，标记为 yes
**正确判定**：一致性校验覆盖所有合法场景，都固定为 -1 → 标记 no

**案例 2：block_size 误判**
```
单参数校验：1024 >= block_size >= 16，block_size % 16 == 0
```
**错误判定**：看到取值范围，以为要参与交互，标记为 yes
**正确判定**：block_size 是 k/v tensor 在 PA 模式下的维度轴 → 属于具体维度值 → 标记 no

---

## 五、维度因子判定规则

### 维度因子定义

**维度因子**：描述 Tensor 各轴大小的参数，用于构建 Shape 字符串。

### 判定标准

| 参数特征 | 判定结果 | 交互标记 | 示例 |
|---------|---------|---------|------|
| 出现在 Tensor Shape 定义中 | 具体维度值 | **no** | B, S, N, D |
| 特定模式下的维度参数 | 具体维度值 | **no** | block_size（PA模式）、topK（稀疏/检索） |
| 序列长度区间 | 区间因子 | **yes** | Q_S_interval |
| B轴长度区间 | 区间因子 | **yes** | B_interval |
| GQA区间 | 区间因子 | **yes** | GQA_interval |
| 维度间关系 | 关系因子 | **yes** | Q_S_KV_S_relation |

### 处理规则

1. **具体维度值**（B, S, N, D, block_size, topK 等）→ 标记 `no`，填写典型值；其中 **block_size / topK 的因子取值直接写字面量 `block_size` / `topK`**，具体典型值与范围写 `典型值` / `泛化范围`（R3）
2. **维度区间**（less16, less1024 等）→ 标记 `yes`，参与组合
3. **维度关系**（equal, not_equal 等）→ 标记 `yes`，参与组合
4. **B轴长度区间**（Bless16, Bless32, Bless128, Bless256）→ 标记 `yes`，参与组合
5. **GQA区间**（Gless16, Gmore16）→ 标记 `yes`，参与组合

### 5.1 序列长度区间因子提取通用规则（⚠️ 强制遵守）

**核心原则**：维度名称必须严格依据算子文档定义，**严禁预设** `Q_S`、`KV_S` 等特定算子符号。不同算子的维度命名可能完全不同（如 `S1`, `S2`, `Seq`, `L`, `T` 等）。

**提取步骤**：
1.  **识别维度符号**：
    -   查看 Input/Output Tensor 的 Shape 定义（如 `[B, S, N, D]`）。
    -   查找文档中的"基准信息说明"或"参数说明"表格，确认 Shape 中代表序列长度的符号（如 `S1`, `S2`）。
    -   将文档中定义的符号直接作为维度因子名称（例如文档用 `S1`，则因子名为 `S1`）。

2.  **定义区间因子**：
    -   对于识别出的每个序列长度维度（假设文档符号为 `DimName`），必须在 `factor_definition.csv` 中定义对应的区间因子。
    -   **因子名称**：格式为 `{DimName}_interval`（如 `S1_interval`）。
    -   **因子取值**：复用标准区间集合 `less16, less1024, less4096, less8192, less16K, less64K, less128K`。
    -   **典型值/泛化范围**：复用 `FA_special_guide.md` 中的标准库数据。
    -   **是否参与交互**：固定填 `yes`。

3.  **关联维度因子**：
    -   对应的维度因子（`DimName`）典型值列**必须填 `参考区间因子`**。这告诉生成脚本：该维度的值由对应的 `{DimName}_interval` 决定。

**示例**（npu_lightning_index）：
```
文档定义：Query 序列长度为 S1，Key 序列长度为 S2。
提取结果：
- 区间因子：S1_interval, S2_interval（参与交互）
- 维度因子：S1, S2（不参与交互，典型值填"参考区间因子"）
```

**B轴长度区间因子提取规则（⚠️ 强制遵守）**：
```
1. 识别 B 轴（batch 维度）：
   - 查看 Shape 定义中代表 batch 的维度符号（如 B, batch 等）
2. 定义 B_interval 因子：
   - 因子类别：B轴长度区间
   - 因子取值：Bless16, Bless32, Bless128, Bless256
   - 典型值/泛化范围：复用 FA_special_guide.md 标准库数据
   - 是否参与交互：固定填 yes
3. 维度因子 B 典型值填"参考区间因子"
```

**GQA区间因子提取规则（⚠️ 强制遵守）**：
```
1. 识别 Q_N/KV_N 头数对（GQA/MQA 场景）：
   - 文档存在 Query 头数 Q_N 和 Key/Value 头数 KV_N
2. 定义 GQA_interval 因子：
   - 因子类别：GQA区间
   - 因子取值：Gless16, Gmore16
   - 典型值/泛化范围：复用 FA_special_guide.md 标准库数据
   - 是否参与交互：固定填 yes
3. 维度因子 Q_N/KV_N 典型值填"参考区间因子"
4. 头数倍数关系通过 GQA_interval 体现，不单独定义 Q_N_KV_N_relation
```

**⚠️⚠️ 关键易错提醒（最高频误判，务必遵守）**：

> **GQA_interval 生成的值为 G = Q_N/KV_N（头数倍数），并非 KV_N 本身！**

| 错误理解（❌） | 正确理解（✅） |
|--------------|--------------|
| 把 GQA_interval 随机值直接当作 KV_N 头数 | GQA_interval 随机值为 G = Q_N/KV_N 倍数 |
| `Gless16` = KV_N≤16 | `Gless16` = **G**≤16（Q_N/KV_N≤16） |
| `Gmore16` = KV_N>16 | `Gmore16` = **G**>16（Q_N/KV_N>16） |
| Q_N = M × KV_N（M 另随机） | **Q_N = G × KV_N**（G 由 GQA_interval 决定） |

**正确生成顺序**：
1. `G = GQA_interval` 随机值（Gless16→G∈[1,16]，Gmore16→G∈[17,128]）
2. **KV_N 从头数 N 因子**（FA_special_guide.md `N` 行典型值/泛化范围）生成
3. `Q_N = G × KV_N`，受算子约束 Q_N ≤ 256、KV_N ≤ 256、Q_N/KV_N ≤ 64、Q_N % KV_N == 0

### 维度间关系因子提取指南

**何时需要提取维度关系因子**：
- 文档明确描述两个维度间存在约束关系（如 `Q_S % KV_S == 0`）
- 不同维度关系可能影响算子精度或性能（如 Q_S=KV_S vs Q_S≠KV_S）

**提取步骤**：
1. 从"轴校验"或"一致性校验"中识别维度间数学关系
2. 将关系抽象为枚举因子，根据关系类型选择取值集合：
   - **头数倍数关系**（如 Q_N/KV_N）：**用 GQA 区间因子体现（GQA_interval: Gless16, Gmore16），不单独定义 Q_N_KV_N_relation**（详见 FA_special_guide.md 关键因子）
   - **序列长度关系**（如 Q_S/KV_S, S1/S2）：`{A}_equal_{B}`, `{A}_not_equal_{B}`（⚠️ 强制规则：仅equal/not_equal，禁止greater/less）
   - **D 轴等长关系**（如 QK_D 与 V_D）：`D_equal_len`，取值固定 `等长,不等长`（等长→V_D=QK_D；不等长→V_D≠QK_D，取文档允许的非对称组合）
3. 标记为 `yes`，参与 PICT 组合
4. 在用例生成脚本中，根据关系因子/区间因子计算具体维度值

**GQA区间因子取值定义**（头数倍数关系体现方式）：

| 因子取值 | 含义 | 计算规则 |
|---------|------|---------|
| `Gless16` | KV_N 头数 ≤ 16 | Q_N = M × KV_N（M≥2，且 Q_N 在泛化范围内） |
| `Gmore16` | KV_N 头数 > 16 | Q_N = M × KV_N（M≥2，且 Q_N 在泛化范围内） |

**示例**（Flash Attention）：
```
文档约束：Q_N % KV_N == 0 且 Q_N / KV_N > 0，Q_N/KV_N 典型值见 FA_special_guide.md GQA区间行
提取因子：GQA_interval: Gless16, Gmore16
用例生成：
  - 若 GQA_interval=Gless16，则 KV_N 从 Gless16 典型值（8,10）选取，Q_N = M × KV_N
  - 若 GQA_interval=Gmore16，则 KV_N 从 Gmore16 典型值（32,84,128）选取，Q_N = M × KV_N
```

---

## 六、通用约束规则提取

### 属性因子类别说明

**所有枚举类参数统一归为"属性"类别**，包括：
- 功能模式属性（如 `mask_mode`）
- 布局属性（如 `layout_q`, `layout_kv`, `layout_out`）
- 特性开关属性（如 `return_softmax_lse`, `deterministic`）

**不归类为"布局"类别**：避免类别过多，统一使用"属性"类别，通过因子名称区分具体含义。

在生成用例前，必须识别参数间的约束，以便在 Pairwise 工具中配置过滤规则。

### 常见约束类型

| 约束类型 | 描述 | 提取关键词 | 示例 |
| :--- | :--- | :--- | :--- |
| **依赖 (Dependency)** | 参数 A 的特定值要求参数 B 必须存在或为特定值 | "当...时，必须..." | `layout=TND` → `cu_seqlens` 必传 |
| **互斥 (Exclusion)** | 参数 A 的特定值禁止参数 B 存在 | "不支持传入...", "不能同时..." | `mask_mode=0` → `attn_mask` 禁传 |
| **关联 (Correlation)** | 参数 A 与参数 B 的数值或维度存在数学关系 | "需相同", "需整除", "需大于" | `Q_N % KV_N == 0` |
| **推导 (Inference)** | 参数 B 的值由参数 A 推导得出 | "与...保持一致", "广播后 shape" | `out_dtype == in_dtype` |
| **匹配关系 (Matching)** | 多个枚举参数的合法组合表 | 独立的"匹配关系表" | `layout_q=BNSD` → `layout_kv∈{BNSD,PA_BBND,PA_BNBD}` |

### 约束提取模板
*   **IF** `[Param A]` **IS** `[Value X]` **THEN** `[Param B]` **MUST BE** `[Value Y / Present / Absent]`
*   **IF** `[Param A]` **IS** `[Value X]` **THEN** `[Param B]` **CANNOT BE** `[Value Z]`
*   **IF** `[Param A]` **IS** `[Value X]` **THEN** `[Param B]` **IN** `{Val1, Val2, ...}`（匹配关系表）

### 约束说明提取规则

从文档"约束说明"章节提取以下四类约束：

| 约束类型 | 提取内容 | 填写位置 |
|---------|---------|---------|
| **单参数校验** | 数据类型、Shape、取值范围 | 约束说明列 |
| **存在性校验** | 必传/可选/默认值 | 约束说明列 |
| **一致性校验** | 参数间依赖、互斥、数学关系 | 约束说明列 + pairwise.txt |
| **特性交叉校验** | 特定场景下的参数组合约束 | 约束说明列 + pairwise.txt |

### ⚠️ 特殊约束类型：参数映射关系表（必须检查）

**定义**：文档中以**表格**形式定义的两个或多个参数取值之间的对应关系。

**处理规则**：
1. **识别**：扫描文档中是否存在"XX 匹配关系表"、"XX 兼容性表"。
2. **记录**：在 `factor_definition.csv` 的**约束说明**列中，明确记录映射关系。
3. **PICT 处理**：逐行生成 IF-THEN 约束，若 PICT 报错则在用例生成脚本中做后处理修正。

---

## 七、Pairwise 因子文件模板 (`pairwise.txt`)

通用格式如下，每行一个因子，冒号后接取值列表（逗号分隔）。

```text
# 数据类型因子
tensor_dtype: BFLOAT16, FLOAT16

# B轴长度区间因子（参与交互）
B_interval: Bless16, Bless32, Bless128, Bless256

# GQA区间因子（参与交互，体现头数倍数关系）
GQA_interval: Gless16, Gmore16

# 维度关系因子（参与交互）
Q_S_KV_S_relation: Q_S_equal_KV_S, Q_S_not_equal_KV_S

# 序列长度区间因子（参与交互）
Q_S_interval: less16, less1024, less4096, less8192, less16K, less64K, less128K
KV_S_interval: less16, less1024, less4096, less8192, less16K, less64K, less128K

# 属性因子 - 枚举值（参与交互）
mask_mode: 0, 3
layout_q: BNSD, BSND, TND
layout_kv: BNSD, BSND, TND, PA_BBND, PA_BNBD
return_softmax_lse: 0, 1
deterministic: 0, 1

# 可选Tensor存在性因子（参与交互）
block_table: True, False
cu_seqlens_q: True, False
attn_mask: True, False

# ⚠️ 以下因子标记为 no，不写入 pairwise.txt：
# - 具体维度值（B, Q_N, KV_N, D 等）
# - 固定值属性（win_left=-1, win_right=-1, max_seqlen_q=-1 等）
# - 随机值属性（softmax_scale 等，在用例生成脚本中随机选取）

# 约束说明（数值无引号，字符串/布尔有双引号）
IF [layout_q] = "BNSD" THEN [layout_kv] IN {"BNSD", "PA_BBND", "PA_BNBD"};
IF [mask_mode] = 0 THEN [attn_mask] = "False";
IF [mask_mode] = 3 THEN [attn_mask] = "True";
IF [Q_S_KV_S_relation] = "Q_S_equal_KV_S" THEN [Q_S_interval] = [KV_S_interval];
```

### 注意事项

1.  **Tensor 作为因子**：在 Pairwise 中，通常将 Tensor 的存在性 (`True/False`) 或其关键维度 (`Shape`, `Dtype`) 作为因子，而不是将整个 Tensor 作为因子。
2.  **默认值处理**：如果文档明确给出了默认值，建议将其包含在取值列表中，以覆盖默认路径。
3.  **非法组合过滤**：Pairwise 生成的用例可能包含非法组合，需根据约束规则进行过滤。
4.  **固定值因子**：如果某参数在所有合法场景下都固定为同一值，**不应作为可变因子写入 pairwise.txt**，应标记为 `no`。
5.  **随机值因子**：如果某参数可取任意合法值且无特殊约束，**不应写入 pairwise.txt**，标记为 `no`，在用例生成脚本中随机选取。
6.  **匹配关系表必须逐行提取**：文档中的 layout/format 匹配关系表，每一行都必须对应一条 IF-THEN 约束，不可遗漏任何行。
7.  **维度关系因子处理**：维度关系因子（如 `Q_S_KV_S_relation`）参与 PICT 组合，但具体维度值（B, Q_N, KV_N 等）在用例生成脚本中根据区间因子计算得出。
8.  **⚠️ 头数倍数关系（Q_N/KV_N）不再单独定义 Q_N_KV_N_relation，改用 GQA_interval（Gless16/Gmore16）体现**
9.  **⚠️ B 轴不再作为普通 no 维度因子单独取值，需定义 B_interval（Bless16/Bless32/Bless128/Bless256）参与交互**

---

## 八、检查清单

生成 `factor_definition.csv` 后，必须逐项检查：

### 8.1 基础因子检查

- [ ] **已读取算子 special guide 文件**（如 `FA_special_guide.md`）
- [ ] **典型值已从 special_guide 提取**，未从参考文档示例复制
- [ ] **泛化范围已从 special_guide "泛化范围"列提取**，未随意填写
- [ ] **已完整阅读文档"约束说明"章节**（所有参数组）
- [ ] **已按优先级判定约束**（特性交叉 > 一致性 > 存在性 > 单参数）
- [ ] **必选 Tensor 已提取 dtype 因子**，标记为 yes
- [ ] **头数倍数关系已通过 GQA_interval（Gless16/Gmore16）体现，未单独定义 Q_N_KV_N_relation**
- [ ] **B 轴已定义 B_interval（Bless16/Bless32/Bless128/Bless256）区间因子**
- [ ] **具体维度值标记为 no**（B/S/N/D/block_size 等）
- [ ] **枚举属性标记为 yes**（mask_mode, layout_q, return_softmax_lse 等）
- [ ] **固定值属性标记为 no**（win_left, win_right, max_seqlen_q 等）
- [ ] **随机值属性标记为 no**（softmax_scale 等）
- [ ] **可选 Tensor 存在性因子标记为 yes**
- [ ] **layout 相关因子归为"属性"类别**
- [ ] **每行因子都填写了"约束说明"列**
- [ ] **约束规则与文档描述一致**
- [ ] **pairwise.txt 中的约束与"约束说明"章节一致**
- [ ] **pairwise.txt 中不包含固定值/随机值因子**

### 8.2 ⚠️ 序列长度区间因子强制检查（最高频遗漏）

- [ ] **已识别文档中所有序列长度符号**（S/Seq/T/S1/S2/Q_S/KV_S 等）
- [ ] **每个序列长度维度都有对应区间因子**（如 S1 → S1_interval）
- [ ] **区间因子名称以 _interval 结尾**
- [ ] **区间因子标记为 yes**
- [ ] **对应维度因子标记为 no**
- [ ] **对应维度因子典型值填"参考区间因子"**
- [ ] **区间因子取值来自 FA_special_guide.md 标准库（less16, less1024, less4096, less8192, less16K, less64K, less128K）**

### 8.3 ⚠️ B轴长度区间因子强制检查（新增）

- [ ] **已识别 B 轴（batch 维度）**
- [ ] **已定义 B_interval 区间因子（Bless16, Bless32, Bless128, Bless256）**
- [ ] **B_interval 因子类别为 B轴长度区间，标记为 yes**
- [ ] **维度因子 B 标记为 no，典型值填"参考区间因子"**

### 8.4 ⚠️ GQA区间因子强制检查（新增，替代原头数倍数关系因子）

- [ ] **已识别 Q_N/KV_N 头数对**
- [ ] **已定义 GQA_interval 区间因子（Gless16, Gmore16）体现头数倍数关系**
- [ ] **GQA_interval 因子类别为 GQA区间，标记为 yes**
- [ ] **未单独定义 Q_N_KV_N_relation 关系因子**
- [ ] **维度因子 Q_N/KV_N 标记为 no，典型值填"参考区间因子"**

### 8.5 ⚠️ 维度关系因子强制检查

- [ ] **已识别所有同类型维度对**（如 S1/S2，非 Q_N/KV_N 头数对）
- [ ] **每个维度对都有对应关系因子**（如 S1_S2_relation）
- [ ] **关系因子名称包含 _relation 后缀**
- [ ] **关系因子标记为 yes**
- [ ] **关系因子至少定义 2 种关系**（如 equal/not_equal）
- [ ] **pairwise.txt 中包含关系因子**
- [ ] **序列长度关系因子仅含 equal/not_equal，禁止使用 greater/less**

### 8.6 ⚠️ 输出Tensor类别强制检查（最高频错误）

- [ ] **已完整阅读"返回值说明"章节**，识别所有输出 Tensor
- [ ] **固定输出（无条件返回）标记为 `输出Tensor`**（如 sparse_indices）
- [ ] **条件输出（依赖特定参数）标记为 `可选输出Tensor`**（如 sparse_values 依赖 return_value=True）
- [ ] **可选输出Tensor的约束说明以"可选输出"开头**，明确输出条件（格式：`可选输出；当{条件}时输出；dtype推导：XXX；shape推导：XXX`）
- [ ] **输出Tensor的dtype/shape从"返回值说明"提取**，不可从输入 Tensor 推导
- [ ] **禁止将所有输出Tensor统一标记为 `输出Tensor`**，必须逐行判断是否条件输出

---

## 九、常见问题 FAQ

### Q1：如何判断参数是否固定？
**A**：检查"一致性校验"和"特性交叉校验"，若所有合法场景下参数值都相同 → 固定。

### Q2：block_size 这类参数如何处理？
**A**：属于特定模式下的维度参数 → 标记 no → 填写典型值 → 用例生成时按索引循环选取。

### Q3：单参数校验说"取值范围 >= X"，但一致性校验说"必须为 X"，以哪个为准？
**A**：以高优先级约束（一致性校验）为准。

### Q4：何时需要写入 pairwise.txt 约束？
**A**：当参数间存在依赖/互斥关系，且影响因子组合时。

### Q5：典型值应该从哪里提取？
**A**：
1. **优先**：从算子 special guide（如 `FA_special_guide.md`）的"典型值"表格提取
2. **备用**：若 special guide 不存在，从接口文档"约束说明"章节提取
3. **禁止**：从参考文档示例中复制典型值，示例仅用于说明格式

### Q6：如何确认 special guide 文件是否存在？
**A**：
1. 检查 `.opencode/skills/fused-op-test-design/references/FA_special_guide.md`
2. 若都不存在，从接口文档提取并注明"典型值来源：接口文档"

### Q7：必选 Tensor 需要提取哪些因子？
**A**：
1. **数据类型因子**（tensor_dtype）：标记 yes，参与交互
2. **具体维度值**（B, S, N, D 等）：标记 no，填写典型值
3. **头数倍数关系**：用 GQA_interval（Gless16/Gmore16）体现，标记 yes，参与交互

### Q8：可选参数如何判定是否参与交互？
**A**：
1. 检查存在性约束：什么条件下必须传入/不支持传入 → 提取为存在性因子（True/False），标记 yes
2. 检查与 Attr 的关联：是否受某个 attr 控制 → 在 pairwise.txt 中写入 IF-THEN 约束

### Q9：Attr 参数什么情况下标记为 no？
**A**：
1. **固定值**：所有场景下都固定为同一值（如 win_left=-1）
2. **随机值**：可取任意合法值，无特殊约束（如 softmax_scale）
这两种情况都在用例生成脚本中处理，不参与 PICT 组合。

### Q10：layout_q/layout_kv/layout_out 应该归为哪个类别？
**A**：统一归为"属性"类别，不单独创建"布局"类别。通过因子名称区分具体含义。

### Q11：如何确保不遗漏序列长度区间因子？
**A**：
1. 扫描文档 Shape 定义，识别所有序列长度符号（S/Seq/T/S1/S2/Q_S/KV_S）
2. 对每个序列长度符号，必须提取两行：
   - 维度因子行：因子类别=维度，因子名称=S1，是否参与因子交互=no，典型值=参考区间因子
   - 区间因子行：因子类别=序列长度区间，因子名称=S1_interval，是否参与因子交互=yes
3. 区间因子取值从 FA_special_guide.md 标准库复用

### Q12：何时需要提取维度关系因子？
**A**：
1. 存在两个或多个同类型维度时（如 S1 和 S2）
2. 必须提取关系因子，名称格式 `{A}_{B}_relation`
3. 序列长度关系：`S1_S2_relation`，取值 `S1_equal_S2, S1_not_equal_S2`
4. ⚠️ **头数倍数关系（Q_N/KV_N）用 GQA 区间因子体现**：`GQA_interval`，取值 `Gless16, Gmore16`，**不单独定义 Q_N_KV_N_relation**
5. 关系因子/区间因子必须标记 yes，参与 PICT 组合

### Q13：维度因子和区间因子的区别？
**A**：
| 对比项 | 维度因子 | 区间因子 |
|-------|---------|---------|
| 因子类别 | 维度 | 序列长度区间 / B轴长度区间 / GQA区间 |
| 示例名称 | S1, S2, B, N | S1_interval, B_interval, GQA_interval |
| 交互标记 | no | yes |
| 典型值 | 参考区间因子 | less16:2,3,less1024:256,320,... |
| 用途 | 输出到 raw_cases 维度轴列 | 参与 PICT 组合，驱动区间选取 |
