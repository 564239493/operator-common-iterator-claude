---
name: fused-op-coverage-evaluation
description: |
  Transformer 类算子用例覆盖度评估。输入算子接口文档 .md 与全量用例集 .xlsx，提取用户独立配置维度（非 Attr 属性）与算子场景，按场景拆分用例并统计各评估维度的用例数，输出覆盖度评估 xlsx 报告。触发关键词：(1)"用例覆盖度评估" (2)"用例覆盖评估" (3)"coverage evaluation" (4)"统计用例覆盖"。
---

# Transformer 算子用例覆盖度评估

面向 Transformer 类算子（FA/GQA/Indexer/稀疏/量化等），基于**算子接口文档**与**全量用例集 xlsx**，评估各场景下关键维度（用户独立配置维度 + G/PA/sparsemode 等派生统计维度）的用例覆盖情况，输出结构化 xlsx 覆盖度报告。

---

## 触发条件

当用户输入包含以下关键词之一时触发本 skill：

| 触发关键词 | 说明 |
|-----------|------|
| 用例覆盖度评估 / 用例覆盖评估 | 主流程 |
| coverage evaluation / coverage analysis | 主流程 |
| 统计用例覆盖 | 主流程 |

---

## 输入要求

用户必须提供以下两项输入（**绝对路径**）。若缺少任何一项，必须通过 `question` 工具主动询问，不自动猜测路径：

1. **算子接口文档路径**（`.md`，如 `quant_flash_attn.md`）
2. **全量用例集 xlsx 路径**（含所有已设计用例的表格）

可选（缺失时由 Step 1 自动识别）：`quant_mode` 枚举说明、`mask_mode`/`sparse_mode` 说明、GQA(KV_N) 相关说明、**`operator_scope.json`（L0 硬约束范围 + 新特性放行值）**。

---

## 工作流程总览

```
Step 1: 提取评估维度 与 算子场景
    ├─ 1.0 前置确认: 询问用户是否需要"自定义统计维度"与"自定义区间档位"(见 §Step1-1.0)
    ├─ 1.1 读取算子接口文档，提取输入 Tensor 中"用户独立配置的维度"(非 Attr 属性)
    ├─ 1.2 追加派生统计维度: G(=Q_N/KV_N)、PA(PagedAttention)、sparsemode(稀疏模式)
    ├─ 1.3 读取算子场景: 量化模式(quant_mode, 以资料名称为准)等
    └─ 1.4 输出 {文档目录}/coverage_dimensions.md

Step 2: 统计用例数
    ├─ 2.1 读取全量用例集 xlsx, 定位 维度列 / 场景列 / 用例标记列
    ├─ 2.2 按 Step1 提取的场景 拆分用例(每条用例归属一个场景, 场景可组合)
    └─ 2.3 对每种场景 × 每个评估维度值, 统计用例数 → 中间矩阵数据

Step 3: 输出报告
    ├─ 3.1 生成 xlsx: A列=评估维度值, 第1行=算子场景, 中间=统计用例数
    ├─ 3.2 追加"总计"行列、覆盖率行、维度取值明细页签
    └─ 3.3 校验报告与统计结果, 向用户汇总
```

---

## Step 1：提取评估维度与算子场景

### 1.0 前置确认（必做）

**在提取任何统计维度/区间之前，必须先向用户确认是否需要自定义统计维度和区间档位。** 不得默认直接按模板提取后就统计。

使用 `question` 工具，向用户提出一次确认，覆盖两项：

1. **是否自定义统计维度？**
   - 默认方案：按接口文档提取"用户独立配置维度"（B/Q_S/KV_S/Q_N/KV_N/D/topk/block_size 等）+ 派生统计维度（G/PA/sparsemode/layout组合）。
   - 询问用户：是否需要**增、删、改**统计维度（例如只统计某些维度、追加某个算子特有维度、不使用某个派生维度）。
2. **是否自定义区间档位？**
   - 默认方案：**B/QS/KVS 强制套用 `report-format-template.md` §3.1 规范区间**；其余维度（QN/KVN/D/G/PA/sparsemode/topk/block_size 等）按默认分档。
   - 询问用户：是采用默认档位，还是**自定义某维度的区间档位**（可给出具体档位划分）。

**确认后的处理：**
- 若用户选择"采用默认"，按默认继续（仍须向用户明示默认维度集合与区间档位）。
- 若用户自定义，按用户指定覆盖默认（自定义**不能**改动 B/QS/KVS 的强制规范区间，除非用户明确要求且说明原因）。
- 将确认结果写入 `coverage_dimensions.md`（记录"默认/自定义"与具体档位）。

> 目的：让报告维度与区间档位符合用户预期，避免做完后返工。本确认应**每次执行 skill 时都进行**，即使本次与上次相同。

### 1.1 用户独立配置维度（核心评估维度）

**定义**：算子接口中输入 Tensor 的 shape 中，由**用户在调用时显式传入**、非推导、且**不等于 Attr 属性**的维度语义。

**判断规则**（沿用"维度优先原则"）：

| 类型 | 是否纳入评估维度 | 示例 |
|------|:---:|------|
| 独立配置维度（用户显式传多值） | ✅ | B、Q_N、KV_N、Q_S、KV_S、topk、block_size |
| 枚举配置维度（用户从有限集合选） | ✅ | block_size、量化粒度 |
| 固定配置维度（仅支持一个值但用户显式传入） | ✅ | head_dim(D)、num_heads_k |
| 推导维度（由其他维度算出，用户不直接指定） | ❌ | Q_T、KV_T、Bn/block_num、G（G 单独作统计维度） |
| **Attr 属性参数**（int/float/bool/string，非 Tensor shape 轴） | ❌ | quant_mode、mask_mode、cmp_ratio、softmax_scale、win_left、layout_q 等 |

**识别来源**（从接口文档参数表读取）：
- `num_heads_q` → Q_N
- `num_heads_k`/`num_heads_kv` → KV_N
- `head_dim` → D
- `batch_size` / Tensor 的 B 轴 → B
- `max_seqlen_q`/`seqused_q`/`cu_seqlens_q` → Q_S
- `max_seqlen_k`/`seqused_k`/`cu_seqlens_k` → KV_S
- `topk` → TopK
- PA 场景 block_size / k 的 PA 轴 → block_size（及 block_num）

### 1.2 派生统计维度（追加）

在 1.1 的基础上，固定追加以下统计维度（不随算子变化，但"是否适用"随算子判断）：

| 统计维度 | 含义 | 取值示例 | 适用判断 |
|---------|------|---------|---------|
| **G** | GQA 组数 = Q_N / KV_N | 1、2、4、8… | 算子含多头且 KV_N 可分时适用 |
| **PA** | PagedAttention 场景 | PA 是 / PA 否（非 PA 行=0） | 算子 layout 支持 PA_* 时适用 |
| **sparsemode** | 稀疏/掩码模式 | NoMask/Causal/SlidingWindow、SWA/HCA/CSA、cutlass 等 | 算子含 mask_mode/cmp_ratio/稀疏相关时适用 |
| **layout组合** | `{layout_q}_{layout_kv}` 布局组合 | 如 `BSND_PA_BBND`、`TND_PA_BBND`、`BSND_BSND`、`TND_TND`… | 算子文档列出 layout 参数支持组合时适用 |

> 说明：
> - G、PA、sparsemode 的取值从用例行的**维度值 / Attr 值**读取（G 由 Q_N/KV_N 计算，PA 由 layout_kv 判断，sparsemode 由 mask_mode/cmp_ratio 判断），不直接作为 shape 轴，故单独列为"统计维度"而不与 1.1 的 shape 轴混列。
> - **layout组合**：从算子接口文档读取 `layout_q` 与 `layout_kv`（或 layout_k）各自支持的取值，求笛卡尔积得到支持组合 `{layout_q}_{layout_kv}`（如 `BSND_PA_BBND`）；实际统计时以用例行的 layout_q、layout_kv 拼接判定。作为评估维度行纳入报告（若同列其它维度一样按组合取值统计）。

### 1.3 算子场景（报告第 1 行列）

**依据算子是否区分 QS 与 KV_S，采用单级或多级场景结构：**

#### A). 单级场景（算子的 QS 与 KV_S 语义相同/合一，如 Q_S == KV_S）

以**量化/主模式**为场景列（报告第 1 行，以量化模式资料名称为准）：

- **量化/主模式**：`quant_mode`（非量化、1、2、3、4、6…，优先用资料量化模式名称，如 1=FLOAT8_e4m3fn、3=MXFP8、4=HIFLOAT8、5=MXFP4）——若文档无 quant_mode，则该层场景为"默认/非量化"。

> Attention计算场景（SWA/HCA/CSA）、稀疏/掩码模式（Causal/NoMask 等）**均不作为场景列**，仅保留为 `sparsemode` 统计维度行。

#### B). 多级场景（算子区分 QS 与 KV_S，即 Q_S ≠ KV_S 或分别建模）

**按二级场景组织**：

- **一级场景：Decode / Prefill**——按 **QS 大小** 划分：
  - `QS ≤ 16` → **Decode**（解码，单 token 步进）
  - `QS > 16` → **Prefill**（预填充，整段序列）
- **二级场景：** 从每个一级场景（Decode、Prefill）下，**仅按量化模式**做二级区分（以算子资料提取为准）：
  - 读取算子接口文档中 `quantMode`/量化模式的**资料定义**（如 1=FLOAT8_e4m3fn、2=INT8、3=MXFP8、4=HIFLOAT8、5=MXFP4…），**优先用资料名称**作为二级场景名，而非仅用数字编号。
  - **稀疏/掩码模式不作为场景维度**——它不作为二级场景列，保留为 `sparsemode` 统计维度行（观测维度）。
  - 无量化模式的算子 → 二级为"非量化/默认"。

**用例数统计按二级场景统计**（报告第 1 行以二级场景为列）。

**场景列组织原则**（单级/多级通用）：
- 一种（二级）场景作为报告的一列。
- 一条用例可同时命中多个场景层（如 `Prefill` + `HIFLOAT8` + `PA`）——报告采用"场景组合"作为列（如 `Prefill_HIFLOAT8`、`Decode_MXFP8`），或"主场景列为主 + 派生统计维度列观测"，由主代理按算子复杂度选择。
- 多级场景下：一级（Decode/Prefill）以列名前缀体现；二级（量化模式资料名）为实际统计列。
- 报告列建议命名：`Prefill_HIFLOAT8`、`Decode_FLOAT8_e4m3fn`、`Decode_MXFP4` 等（二级用资料量化模式名称）。
- **量化模式**：`quant_mode` 数字映射到资料名称（如 `1→FLOAT8_e4m3fn`、`3→MXFP8`、`4→HIFLOAT8`、`5→MXFP4`）；非数字/无量化 → `非量化`。

### 1.4 输出 `coverage_dimensions.md`

```
# {算子名} 覆盖度评估维度与场景

## 评估维度(用户独立配置)
| 维度 | 语义 | 取值/范围 | 来源参数 |
|------|------|----------|---------|
| Q_N | ... | ... | num_heads_q |

## 派生统计维度
| 统计维度 | 取值 | 判定规则 |
|---------|------|---------|
| G | Q_N/KV_N | 计算所得 |
| PA | 是/否 | layout_kv 是否 PA_* |
| sparsemode | ... | mask_mode/cmp_ratio 判定 |
| layout组合 | {layout_q}_{layout_kv} | layout_q、layout_kv 拼接 |

## 算子场景(报告列)
| 结构 | 场景层 | 场景取值 | 判定列/规则 |
|------|--------|---------|------------|
| 单级 | 量化模式(资料名) | FLOAT8_e4m3fn/HIFLOAT8…/非量化 | xlsx quant_mode 列 |
| 多级 | 一级 Decode/Prefill × 二级 量化模式(资料名) | Decode_HIFLOAT8、Prefill_MXFP8… | QS≤16=Decode; quant_mode 列 |
```

---

## Step 2：统计用例数

### 2.1 读取全量用例集 xlsx

> ⚠️ 前置：须已完成 Step 1.0 的用户确认（统计维度集合与区间档位已确定）。若尚未确认，应立即回退执行 1.0，不得直接按默认统计。

使用 Python + openpyxl 读取，识别关键列：

- **维度列**：与 Step 1 评估维度对应的列（如 `B`、`Q_N`、`KV_N`、`Q_S`、`KV_S`、`D`、`block_size`、`topk` 等；可能以裸列名或 `{tensor}_shape` 形式存在）。若 xlsx 有独立"维度轴列"（B/Q_N/...），直接使用；否则从对应 Tensor 的 shape 列解析。
- **场景列**：含 `quant_mode`、`mask_mode`、`cmp_ratio`、`layout_q`、`layout_kv`、`return_value` 等 Attr 列。
- **用例标记列**：`testcase_name` 或 `custom_info`（用于去重/计数，非 None 才算有效行）。

### 2.2 按场景拆分

对每条有效用例行：
1. 读取场景列值 → 归属到对应场景（若为主场景的"其他/未标注"值，归入"默认/其他"场景列）。
2. 读取各评估维度值：
   - 维度轴列直接取值；
   - 派生统计维度：G=Q_N/KV_N（除法），PA 由 layout_kv 判定，sparsemode 由 mask_mode/cmp_ratio 判定。
3. 对每一种（场景 × 评估维度值）组合，计数器 +1。

**计数语义**：报告矩阵单元格 = 该场景下、该评估维度取该值的**用例条数**。一个用例在同一维度可能只计其实际取值；不同维度之间独立计数（即同一行用例可为多个维度各贡献 1 次）。

### 2.3 数据矩阵

构造 `matrix[评估维度值][场景] = 用例数`，同时统计：
- 每个场景的总用例数（对应"总计"行）
- 每个维度值的全场景总计（"总计"列）
- 覆盖率：`该维度值在场景中被覆盖的用例数占比` 或 `该维度所有取值中被覆盖的取值数/总取值数`（见 Step 3）

---

## Step 3：输出报告（xlsx）

### 3.0 报告格式标准（区间统计）

报告采用**区间统计**格式，请严格参照技能自带参考模板 `references/report_template.xlsx` 及其说明 `references/report-format-template.md`：

- **A 列**：评估维度，每个维度下按**区间/取值**分行（如 `B范围`→`0<B<=8`、`8<B<=20`…）。
- **第 1 行**：算子场景（quant_mode 等）。
- **中间**：回填各 `(维度区间 × 场景)` 的用例数。
- **各评估维度均按区间统计**。

> ⚠️ **强制区间约束**：评估维度中的 **B、QS、KVS 三个维度必须严格套用 `report-format-template.md` §3.1 的规范区间**（B: 0<B≤8…B>1000；QS: 0<QS≤4…QS>65536；KVS: 0<KVS≤1024…KVS>65536），**禁止合并/拆分/改界**，即使数据值域超出也不调整边界。其余维度（QN/KVN/D/G/PA/sparsemode/layout组合/topk/block_size 等）可按算子文档约束调整。
> 🎨 **美化标准**：报告按 `report-format-template.md` §5 统一美化（表头蓝底白字、维度名浅灰底纹、总计浅绿底纹加粗、细边框、居中/列宽、**全表微软雅黑字体**、**统计为 0 的单元格红色底纹突出**等），由 `generate_coverage_report.py` 内置实现。

### 3.1 报告文件

输出：`{全量用例集同目录}/coverage_report_{算子名}.xlsx`（可直接以 `report_template.xlsx` 为基底填充，或用 `generate_coverage_report.py` 生成）。

### 3.2 Sheet1「覆盖度矩阵」（核心，区间统计）

```
        | 场景1(quant_mode=0) | 场景2(quant_mode=1) | ... | 总计
--------|---------------------|---------------------|-----|------
B范围   |                     |                     |     |
 0<B<=8 |  n11                |  n12                | ... | row1
 8<B<=20|  n21                |  n22                | ... | row2
...
QN范围  |                     |                     |     |
 0<QN<=32| ...                | ...                | ... |
G范围   | ...                 | ...                | ... |
PA     | noPA / enablePA      | ...                | ... |
sparsemode| 0/1/2/3           | ...                | ... |
总计    |  col1               |  col2               | ... | Grand
```

- **A 列**：评估维度名 + 该维度下的各区间/取值行。
- **第 1 行**：算子场景（A1="评估维度"，B1.. 各场景，末列"总计"）。
- **中间**：回填区间用例数。
- 末行"总计"=各场景总用例数；末列"总计"=各维度区间全场景合计；两者相等。

### 3.3 Sheet2「按维度汇总」

| 评估维度 | 区间/取值 | 用例数合计 | 覆盖场景数 | 覆盖率 |
|---------|---------|-----------|-----------|--------|
| QN范围 | 0<QN<=32 | x | 3 | 60% |
| QN范围 | 32<QN<=64 | y | 4 | 80% |

- `用例数合计` = 该区间在所有场景的用例数之和。
- `覆盖场景数` = 该区间在这些场景中**有用例**的场景个数（非零单元格数）。
- `覆盖率` = 覆盖场景数 / 总场景数 × 100%。

### 3.4 Sheet3「说明」（可选）

- 记录：算子名、接口文档、用例集路径、提取的评估维度/区间、场景、未归类用例说明、区间裁剪说明。

### 3.5 L0 operator_scope 覆盖统计（提供 `operator_scope.json` 时强制）

当输入包含 `operator_scope.json`（L0 硬约束范围 + `new_feature_allowlist`）时，报告必须额外包含页签 **`L0_scope_覆盖统计`**，统计 **L0 用例在 operator_spec + 新特性值上的覆盖用例数**：

| 区块 | 内容 |
|------|------|
| 汇总 | `L0 总用例数`、`operator_scope 内用例数`、`新特性放行用例数`、`允许域合计(operator_scope+新特性)`、`允许域覆盖率`、`operator_scope 外用例数` |
| 逐因子 | `因子 | 取值/区间 | 取值来源(operator_spec/新特性) | L0 用例数 | 占 L0 比例`（range 因子按 `operator_scope.interval_bounds` 聚合） |

「说明」页追加字段：`L0_operator_scope_覆盖用例数`、`L0_新特性放行用例数`、`L0_允许域覆盖用例数`、`L0_越界用例数`。

计算/写入方式：`scripts/l0_scope_coverage.py --scope operator_scope.json --l0-raw L0_*.xlsx --report coverage_report_{op}.xlsx --write`；`L0_越界用例数>0` 表示存在越出 operator_spec 且未被新特性放行的 L0 用例，须在报告中如实标注（退出码 1）。

### 3.6 自检门禁

- [ ] ✅ 已完成 Step 1.0 前置确认（用户确认/自定义统计维度与区间档位，结果已记入 coverage_dimensions.md）
- [ ] 所有评估维度（含 G/PA/sparsemode，若适用）已按区间纳入报告
- [ ] 区间划分与算子文档约束一致（无越界/遗漏区间）；B/QS/KVS 严格按强制规范区间
- [ ] 所有算子场景已纳入第 1 行
- [ ] 矩阵单元格计数与 xlsx 实际用例数一致（可抽样核对 3 组）
- [ ] 总计行/列与各单元格累加一致
- [ ] 报告 xlsx 已生成于指定目录
- [ ] 提供 `operator_scope.json` 时：`L0_scope_覆盖统计` 页签与说明字段齐全，`L0_总用例数` 与 L0_cases 行数一致

---

## 参考文件索引

| 文件 | 说明 | 适用 Step |
|------|------|---------|
| [dimension-and-scene-guide.md](references/dimension-and-scene-guide.md) | 维度/派生统计维度/场景提取细则，含 quant_flash_attn 与 quant_lightning_indexer 示例 | Step 1 |
| [count-and-report-rules.md](references/count-and-report-rules.md) | 统计口径、场景拆分、报告矩阵/覆盖率定义、区间统计规则 | Step 2 / Step 3 |
| [report-format-template.md](references/report-format-template.md) | 区间统计报告格式标准（依据 report_template.xlsx 归纳） | Step 3 |
| [report_template.xlsx](references/report_template.xlsx) | 技能自带报告参考模板（区间统计矩阵） | Step 3 |
| [generate_coverage_report.py](references/generate_coverage_report.py) | 可复用的 Python 生成脚本模板（openpyxl，区间统计） | Step 2 / Step 3 |
