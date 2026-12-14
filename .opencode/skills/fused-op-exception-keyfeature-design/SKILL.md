---
name: fused-op-exception-keyfeature-design
description: 融合算子（FA）用例设计一体化技能。覆盖两类用例：(A) 异常因子设计（基于算子参数说明文档系统化提取 Tensor/Attr 存在性、Dtype、Shape、Attr 值四大类异常因子并生成异常用例 xlsx）；(B) key-feature 功能用例设计（特殊值/边界值/空Tensor/INFNAN/默认值/datarange边界值用例，不依赖基准用例 xlsx，直接从参数文档自动生成合法基准后派生）。触发关键词：(1)"为 xxx 算子生成异常用例" (2)"xxx 异常因子提取" (3)"generate exception factors" (4)"生成特殊值用例" (5)"生成空tensor用例" (6)"生成INFNAN用例" (7)"生成边界值用例" (8)"生成默认值用例" (9)"生成datarange边界值用例"。
---

# 融合算子异常 + key-feature 用例设计

从用户提供的算子参数说明文档路径出发，经过前置检查、文档清洗、结构解析，产出两类用例：**异常因子用例**（+ 可选）**key-feature 功能用例**。key-feature 分支**不依赖基准用例 xlsx**，直接从清洗后的参数文档自动生成合法基准配置再派生各类型用例（EmptyTensor/INF_NAN/Boundary/DefaultValue/DataRangeBoundary）。

---

## 触发条件与输入要求

**触发关键词**：

| 触发关键词 | 分支 |
|-----------|------|
| `为 xxx 算子生成异常用例` / `xxx 异常因子提取` / `generate exception factors` | A（异常） |
| `生成特殊值用例` | 全部 B 类型 |
| `生成空tensor用例` / `生成空张量用例` | B（EmptyTensor） |
| `生成INFNAN用例` | B（INF/NAN） |
| `生成边界值用例` | B（Boundary） |
| `生成默认值用例` | B（DefaultValue） |
| `生成datarange边界值用例` / `生成数据边界值用例` | B（DataRangeBoundary） |

**输入要求**：用户必须提供算子参数说明文档的绝对路径。若未提供，必须通过 `question` 工具主动询问，不自动猜测路径。

> key-feature 分支（B）无需另外提供基准用例 xlsx —— 由本技能自动从参数描述文档生成合法基准。

**路径类型判断**：

| 路径特征 | 后续流程 |
|---------|---------|
| 包含 `01_parameter_description.md` | **跳过 Step 2**，直接进入 Step 3 |
| 包含 `aclnn{Op}.md` / `torch_npu-npu_{Op}.md` 等原始文档 | 进入 Step 2 执行清洗 |

---

## 工作流程总览

```
前置检查（Step 1）
    ├─ 路径存在性校验 / 文档类型判断 / 已有产物处理
    └─ 判断触发分支（A 异常 / B key-feature）

Step 2: 文档清洗（原始文档时执行）
    └─ 输出 {文档目录}/01_parameter_description.md

Step 3: 结构解析（A、B 共用）
    ├─ 异常分支 A：按 4 大类别 13 子类提取异常因子 → 02_exception_factors.md（Step 3-A）
    └─ key-feature 分支 B：（见 Step 3-B 结构解析）
        ├─ 提取关键轴 / 序列类 Tensor / layout 与 Shape 维度映射
        └─ 提取联动规则 → linkage-rules.md（Step 3.5）

分支 A（异常用例）
    Step 3-A: 异常因子提取 → 02_exception_factors.md
    Step 4-A: 异常用例生成（维度优先）→ 03_exception_cases.xlsx
    Step 5-A: 用例覆盖度校验（必须 100%）
    Step 6-A: 用例准确度校验

分支 B（key-feature 用例，不依赖基准 xlsx）
    Step 3-B: 结构解析（关键轴/序列Tensor/layout/联动）
    Step 4-B: 自动生成合法基准用例集（base cases）
    Step 5-B: 基于基准派生各类型 key-feature 用例（EmptyTensor/INF_NAN/Boundary/DefaultValue/DataRangeBoundary）
              → {文档目录}/{Op}_keyfeature.xlsx（每种类型一个页签）
    Step 6-B: 用例准确性校验（约束 R{n} + 联动规则）→ ValidationSummary + CoverageSummary（P1~P4 覆盖度）
```

> 分支 A 和 B 可独立触发，也可同时触发（如"生成特殊值用例"或"生成异常用例+特殊值用例"）。同时触发时各自输出独立 xlsx 文件。

---

## INF_NAN 用例覆盖度四条强制原则（仅适用于 INF_NAN 用例）

> 以下四条原则**仅对 key-feature 分支 B 的 `INF_NAN` 用例类型强制生效**（Boundary / DefaultValue / DataRangeBoundary / EmptyTensor 等其他类型不适用），"合法基准用例集"必须自身先满足，派生用例只在本基准集上派生，**禁止通过"一条用例叠加多个异常点"来凑覆盖度**。

| # | 原则 | 判定标准（必须可程序化统计） |
|:-:|:---|:---|
| **P1** | **所有输入 Tensor 至少遍历一遍** | 以 `01_parameter_description.md` 参数表中全部**输入 Tensor**为清单，每个 Tensor 在**本次生成的目标用例类型**中至少出现 1 次。**统计口径是派生用例本身，不能只看基准用例**——生成 INFNAN 时，指该 Tensor 的 `_datarange` 至少被置为 inf/nan 一次（非序列类要求 `_shape`/`_dtype`/`_datarange` 齐备；序列类要求 `_value` 非空）。**仅以下五类可排除且必须逐项登记理由（白名单；不在白名单内的输入 Tensor 一律不得排除）**：① 算子明确不支持（如 `sinks` 必须传 None）；② `metadata` 等由前置接口动态生成、用户无法构造的 Tensor；③ 块索引类整型 Tensor（`block_table`、`block_table_tail` 等 int32 块表）；④ 掩码类 Tensor（`attn_mask` 等 int8/uint8 二值掩码）；⑤ 序列类 Tensor（`cu_seqlens_*`、`seqused_*`、`actual_seq_lens` 等仅有 `_value` 列的整型长度）。 |
| **P2** | **所有输入 Tensor 的所有合法 layout 至少遍历一遍，PA 与非 PA 都要有** | 对每个受 layout 影响的输入 Tensor，遍历文档给出的**全部合法 layout 取值**（如 q: TND/BSND/BNSD/NTD；k/v/descale: TND/BSND/BNSD/PA_BBND/PA_BNBD/PA_NZ；v_tail: PA_BNBD/PA_BBND/PA_NZ），要求**存在 ≥1 条派生用例同时满足两个条件**：① 该 Tensor 在该行**本身就是被置为 inf/nan 的目标**；② 该行该 Tensor 的 layout 等于该取值。即"该 Tensor 在该 layout 下自己被注入 inf/nan"才算命中；**行内其他 Tensor 命中、本 Tensor 只是被携带（`_datarange` 仍为正常范围）不计**。且**同一 Tensor 的 PA layout 与非 PA layout 必须同时出现**（同样按严格口径判定）。**采用最小覆盖集：每个 (Tensor, layout) 对严格命中 1 次即可，不做 layout 组合的笛卡尔全展开**（如 MxFP8 的 layout_q_descale × layout_kv 只按"每个取值至少出现一次"分配，不生成 2×4=8 条）。 |
| **P3** | **所有输入 Tensor 的每种合法 dtype 至少覆盖一遍** | **对每个白名单外输入 Tensor 的每种合法 dtype**，同样要求**存在 ≥1 条派生用例同时满足**：① 该 Tensor 在该行**本身是被置为 inf/nan 的目标**；② 该行该 Tensor 的 dtype 等于该取值（如 q/k/v 的 hifloat8 与 float8_e4m3fn、descale 的 float32 与 float8_e8m0、v_tail 的 bfloat16、p_scale 的 float32）。"dtype 出现在某派生用例里但该 Tensor 未被置 inf/nan"**不计**。白名单内 Tensor（int8 掩码、int32 块索引、int32 metadata）的 dtype 只做**场景级登记**，不参与达标判定。 |
| **P4** | **INF/NAN 四种场景至少各覆盖一遍** | 对每个参与矩阵乘的 Tensor（q、k、v，以及启用时的 `v_tail`——它提供 Attn@V 的 V 值），`inf,inf`、`-inf,-inf`、`nan,nan`、`-inf,inf` 四种取值**各至少生成 1 条**，分散到不同基准用例上即可（不要求每条基准都派生 4 条）；禁止遗漏取值。**允许一条用例同时把多个 Tensor 的 datarange 置为 inf/nan**（随机选 2 个及以上），不要求一条用例只改一个 Tensor；但**单条用例选取的 Tensor 数不得超过 ⌊1/3 × P1 白名单外（可置 inf/nan）的输入 Tensor 数⌋**——基数只算白名单外的 Tensor，白名单内的 Tensor 不计入；当该上限 < 2 时，单条用例目标数取该上限（至少 1 个）。 |

### 命中口径定义（严格交叉口径，⚠️ 强制）

> P1/P2/P3 的"命中"统一为**严格交叉口径**：命中必须以"**该 Tensor 自身**在派生用例中被改写"为准，不能以"该 Tensor 所在的派生行里有别的 Tensor 被改写"为准。四个原则的判定对象如下：

| 原则 | 命中判定对象 | 判据 | 白名单内 Tensor |
|:-:|:---|:---|:---|
| **P1** | Tensor 自身 | 该 Tensor 的 `_datarange` 被置为 inf/nan ≥1 次 | 不参与，登记排除理由 |
| **P2** | (Tensor, layout) 对 | 存在 1 条派生用例：**该 Tensor 是该行目标** 且 **该行该 Tensor 的 layout = 该取值** | 不参与（掩码/块索引/metadata 无 layout 语义），仅场景级登记 |
| **P3** | (Tensor, dtype) 对 | 存在 1 条派生用例：**该 Tensor 是该行目标** 且 **该行该 Tensor 的 dtype = 该取值** | 不参与（白名单 Tensor 永不持有 inf/nan），仅场景级登记 |
| **P4** | (Tensor, 取值) 对 | 同 P1 | 不参与 |

**反例（判定为"未命中"）**：某派生行使用 `PA_NZ` layout、把 `v_tail`/`p_scale` 置为 inf，但 `k` 的 `_datarange` 仍为 `[-1,1]` —— 此时 `(k, PA_NZ)` **不算命中**，必须再补一条把 `k` 本身置为 inf/nan 的 `PA_NZ` 派生行。

**达标判定只认严格命中数**：`场景出现数` 仅作参考写进 `CoverageSummary`，不得用于判定 P2/P3 是否达标。

**执行要求（强制）**

1. **生成前建覆盖矩阵**：先建立 `输入 Tensor × layout × dtype` 覆盖矩阵，逐格标注"由哪条基准用例覆盖"，再从矩阵反推需要补建哪些基准。
2. **生成后程序化统计（派生用例口径 + 严格交叉口径）**：脚本必须基于**本次生成的派生用例**（而非基准用例）输出覆盖度统计，且 P2/P3 必须按**严格交叉口径**分别统计"**严格命中数**"与"场景出现数"两个数（仅严格命中可用于达标判定），逐 (Tensor, layout) / (Tensor, dtype) 对列出严格命中所在用例名，写入输出 xlsx 的 `CoverageSummary` 页签；基准用例行不计入 P1~P4 的命中数。
3. **缺项处理**：任一原则未满足 → 若无可用基准需先**补建基准用例**（如某 Tensor 的某 layout/dtype 在基准集中缺失，无法派生），再在其上派生；补齐后重新统计。仍无法满足的项（如 P1 的排除项）必须在 `CoverageSummary` 中登记"排除 + 理由"。
4. **基准集承载 + 派生行自身命中**：基准集只负责"**承载**"（提供该 Tensor × layout × dtype 组合的行），**严格命中必须在派生阶段显式把该 Tensor 置为 inf/nan 才成立**；因此基准集构造阶段必须保证每个 (Tensor, layout)、(Tensor, dtype) 对都有承载行，派生阶段再逐对落位"该 Tensor 为本行目标"，**不得用同一行里其他 Tensor 的命中冒充本 Tensor 的命中**。P4 由 INF_NAN 派生保证。
5. **最小覆盖集优先（禁止为组合而组合）**：基准集只求"每个 Tensor、每个 layout 取值、每个 dtype 取值至少各命中一次"，**不做多维笛卡尔全展开**；一个基准用例可以同时承担多个覆盖职责（如"PA_BNBD + 高精尾块 + N2TGD descale"合并为 1 条）。目标是覆盖到位的最小用例数，而非组合全集。派生用例同样按"每个目标 Tensor 的每种取值至少 1 条"分摊生成，**不要求每条基准都派生全部取值**。

---

## Step 1：前置检查

### 执行逻辑

**1.A 路径存在性检查**

使用 `glob` 或文件系统检查路径：
- **不存在** → 输出错误信息，提示用户重新输入，**不自动猜测**
- **存在** → 进入路径类型判断

**1.B 路径类型判断**

| 路径文件名特征 | 后续流程 |
|--------------|---------|
| `01_parameter_description.md` | 跳过 Step 2，直接进入 Step 3 |
| `aclnn{Op}.md` | 进入 Step 2（aclnn 清洗） |
| `torch_npu-npu_{Op}.md` | 进入 Step 2（torchapi 清洗） |
| 其他 | 提示用户确认文档类型 |

**1.C 检查已有产物文件**

搜索目录是否已存在 `02_exception_factors.md` 或 `*_keyfeature.xlsx`：
- **已存在** → 使用 `question` 工具询问：补充生成 / 重新生成 / 仅查看
- **不存在** → 直接进入下一步

**1.D 分支判定**

根据触发关键词判断分支（A / B / 两者），并在汇总输出时明确告知用户将执行哪些分支。

### Step 1 自检门禁

1. ✅ 路径已验证存在
2. ✅ 文档类型已判断
3. ✅ 已有产物文件已处理
4. ✅ 触发分支已判定

---

## Step 2：文档清洗

> **前提**：Step 1 判断为原始文档时执行；若已是 `01_parameter_description.md` 则跳过。如果不是，则**必须强制**执行

### 执行流程

**2.A 必须完整读取** [parameter-cleaning-guide.md](references/parameter-cleaning-guide.md)

**2.B 按接口类型执行清洗**

| 接口类型 | 文档特征 | 参考章节 |
|---------|---------|--------|
| aclnn | `aclnn{Op}.md` | §2.1.2（A1-A3）+ §2.1.1（S1-S3） |
| REG_OP | `*_def.cpp` + `*_proto.h` | §2.1.3（R1-R6）+ §2.1.1（S1-S3） |
| torchapi | `torch_npu-npu_{Op}.md` | §2.1.4（T1-T5）+ §2.1.1（S1-S3） |

**2.C 输出文件**

保存至：`{算子文档所在目录}/01_parameter_description.md`，格式遵循 parameter-cleaning-guide.md §3。文件必须含：基本信息节 + 参数列表表格（含"空tensor"列、各 Tensor 的 shape 公式、各非 Tensor 的"取值范围"列）+ 约束关系章节（R{n}）。

### Step 2 自检门禁

- [ ] `01_parameter_description.md` 已生成，含基本信息节 + 参数列表表格 + 约束关系章节
- [ ] 参数完整性校验（§3.5）已执行：清洗后参数数量在原始数 80%~120% 范围内
- [ ] 各 Tensor 的 shape 公式、各非 Tensor 的取值范围、空 tensor 支持声明均已在参数表体现

---

## Step 3-A：异常因子提取（分支 A）

### 执行流程

**3-A.1 读取参数清单**

完整读取 `01_parameter_description.md`，建立所有参数及其属性清单（详见 [extraction-rules.md §1](references/extraction-rules.md)）。

**3-A.2 按 4 大类别提取异常因子**

执行前**必须读取** [exception-category-definition.md](references/exception-category-definition.md) 获取类别定义，**必须读取** [extraction-rules.md](references/extraction-rules.md) 获取各子类详细提取方法。

| 类别 | 子类 | 核心提取逻辑 |
|------|------|-------------|
| 1. 存在性异常 | 1.1/1.2/1.3 | 遍历必选/条件必选/可选参数存在性 |
| 2. Dtype 异常 | 2.1/2.2/2.3 | 单 Tensor + 多 Tensor 关联 |
| 3. Shape 异常 | 3.1~3.6 | 维度/轴越界/计算关系/关联/layout-Tensor/空 Tensor |
| 4. Attr 值异常 | 4.1/4.2 | 值越界 + Attr 间关联 |

**3-A.3 生成 `02_exception_factors.md`**

保存路径：`{算子文档所在目录}/02_exception_factors.md`

**必须读取** [output-format-template.md](references/output-format-template.md) 生成符合规范的 md 文件，含完整的异常因子表格和自检校验章节。

**3-A.4 执行覆盖完整性自检**

**必须读取** [coverage-validation-checklist.md](references/coverage-validation-checklist.md) 执行强制自检，并追加自检表格至文件末尾：

1. Tensor 遍历完整性自检
2. Attr 遍历完整性自检
3. 约束关系 R{n} 覆盖完整性自检
4. 异常因子统计校验
5. 常见遗漏项逐项核对

**3-A.5 异常因子提取完整度核查（⚠️ 强制步骤）**

> 本步骤对**每个子类的内部覆盖完整度**做系统性核查，防止提取方向/边界缺失。

**必须读取** [exception-category-definition.md](references/exception-category-definition.md) 获取各子类的精确覆盖规则，逐一对照核查：

| 子类 | 核查要点 | 判定标准 |
|------|---------|---------|
| **1.1/1.2/1.3** | 必选/条件必选/可选存在性 | 每个必选参数 1 条；每个条件分支正反两向各 1 条 |
| **2.1** | 单 Tensor dtype | 每个 Tensor 选 1 个不支持 dtype（不穷举） |
| **2.2** | 多 Tensor dtype 关联 | 每个等值约束组 1 条（整组设异常） |
| **2.3** | dtype 关联遍历 | **遍历组内每个成员**单独不一致（成员数 = 因子数） |
| **3.1** | Tensor 维度异常 | **每个 Tensor × 每种 layout × 多1维/少1维各 1 条**（两个方向） |
| **3.2** | Tensor 轴越界 | **每个关键轴覆盖上界+1、下界-1 或不支持值**（所有越界方向） |
| **3.3** | 轴计算关系 | 每个计算关系各 1 条 |
| **3.4** | 轴一致性 | 每条轴一致性 R{n} 遍历其**所有涉及 Tensor** |
| **3.5** | Attr-Tensor 关联 | layout 匹配关系表**穷举所有违反组合** |
| **3.6** | 空 Tensor | **按维度语义遍历**每个语义 1 条 |
| **4.1** | Attr 值越界 | **每个 Attr × 越界方向** |
| **4.2** | Attr 关联 | 每组关联生成正交违反组合 |

**典型高频遗漏（必须重点核查）**：
- 异常类别 3.1 只覆盖多1维或缺少1维（需两个方向）
- 异常类别 3.2 只覆盖上界或缺下界（需所有越界方向）
- 异常类别 2.3 未遍历约束组全部成员
- 异常类别 3.6 未按全部维度语义遍历
- 异常类别 3.5 未穷举 layout 匹配表全部违反组合
- 异常类别 4.1 未覆盖空字符串/非法枚举/反向越界

### Step 3-A 自检门禁

- [ ] `02_exception_factors.md` 已生成
- [ ] 4 大类别（13 个子类）均有表格内容
- [ ] 所有 Tensor/Attr 在自检表中均有覆盖标记
- [ ] 所有约束关系 R{n} 有对应异常类别
- [ ] 异常因子提取完整度核查已执行，方向/边界覆盖完整

---

## Step 4-A：异常用例生成（分支 A）

### 执行流程

**⚠️ 核心原则：维度优先（Dimension-First）**

> 异常用例的构建流程必须遵循：**先确定所有维度值 → 再通过维度值 + layout 推导 Tensor Shape**。

**4-A.1 维度值设计原则**

生成前**必须读取** [exception-shape-guidelines.md](references/exception-shape-guidelines.md) 确认维度值设计原则。

**4-A.2 xlsx 列格式规范**

生成前**必须读取** [raw-cases-rules.md](references/raw-cases-rules.md)，按规范生成 xlsx 列格式。核心规则：
- 列顺序：`testcase_name` → 维度轴 → 输出 Tensor → Attr 属性 → 输入 Tensor
- 维度轴从 `01_parameter_description.md` 提取用户可配置的维度轴；**固定≠推导**（固定值维度必须纳入，推导维度必须排除）
- **Tensor Shape 由维度值 + layout 推导**
- 每个 Tensor 拆分为 `_shape` / `_dtype` / `_datarange` 三列连续排列
- 序列类 Tensor 按正常 Tensor 排列，生成 `_shape` / `_value` / `_dtype` / `_datarange` 四列连续排列
- dtype 必须使用缩写（FP16/BF16/FP32/FP64），INT 类型保持全称

**4-A.3 testcase_name 命名规范**

格式：`{api_name}_exception_{type}_{num}`

**4-A.4 生成执行（维度优先构建流程）**

编写 Python 脚本（使用 `openpyxl` 库）将 `02_exception_factors.md` 中的每条异常因子实例化为 xlsx 用例行。构建流程**必须按维度优先顺序**（确定维度值 → 确定 Attr → 由维度值+layout 推导 Shape → 填入 xlsx 行）。

1. **为每条异常因子生成 1 行用例**（一一对应，禁止合并、禁止遗漏）
2. 输出：`{文档所在目录}/03_exception_cases.xlsx`

**4-A.5 `custom_info` 列填写规范（⚠️ 强制规则）**

`custom_info` 列必须严格使用 `{异常类别序号}_{异常类别}_{异常因子}` 三段式格式填写，类别序号与名称必须与 exception-category-definition.md 完全一致。

**4-A.6 异常因子单元格红色高亮（⚠️ 强制规则）**

生成 xlsx 时，必须将该用例的**异常点字段所在的单元格**以红色填充高亮（`PatternFill(start_color='FFFF0000', end_color='FFFF0000', fill_type='solid')`），与 `custom_info` 中标识的异常因子一一对应。每条用例中异常因子个数 = 高亮单元格个数。

### Step 4-A 自检门禁

- [ ] `03_exception_cases.xlsx` 已生成
- [ ] 所有 `custom_info` 列均符合三段式格式
- [ ] 每条用例的异常点单元格已红色高亮，且与 `custom_info` 一一对应
- [ ] 非异常点单元格未误高亮
- [ ] 列顺序符合 raw-cases-rules.md 规范
- [ ] 所有 dtype 字段使用缩写形式
- [ ] 维度轴列完整性已通过自检；所有 Tensor Shape 均由维度值 + layout 推导

---

## Step 5-A：用例覆盖度校验（分支 A）

### 执行流程

**5-A.1 读取校验规则**

**必须读取** [coverage-verification-rules.md](references/coverage-verification-rules.md)。

**5-A.2 覆盖度统计与报告（⚠️ 强制：异常因子级一一对应）**

核心原则：最终生成的用例必须与 `02_exception_factors.md` 中的异常因子**一一对应**，以**异常因子**为最小单元，而非仅按子类统计：
1. 建立异常因子清单（每条表格行 = 1 个异常因子）
2. 建立用例清单（每行 = 1 条用例，通过 `custom_info` 定位对应异常因子）
3. 双向一一对应校验（每个异常因子恰好 1 条对应用例；无多余、无缺失）
4. 按 13 个子类分别统计覆盖率，生成报告

**5-A.3 缺失补充与循环重试（⚠️ 必须补齐至 100%，禁止半途结束）**

覆盖度未达 100% 时：定位缺失异常因子 → 补充定义 → 追加 xlsx 行 → 重新校验。**循环次数限制**：最多循环 3 次。第 3 次仍未达标时不得以警告结束——必须继续追加直至 100%，才允许进入 Step 6。若循环超过 3 次仍无法补齐，中断流程汇总告知用户，**不得输出"覆盖度为 90% 的最终 xlsx"作为交付物**。

### Step 5-A 自检门禁

- [ ] 覆盖度 = 100%（异常因子总数 = 已覆盖因子数）
- [ ] 一一对应：每个异常因子恰好有 1 条对应用例，无缺失、无多余
- [ ] 所有 R{n} 约束均有对应异常用例覆盖其违反场景

---

## Step 6-A：用例准确度校验（分支 A）

### 执行流程

**6-A.1 核心原则**

异常用例中，**只有明确作为异常目标**的字段可以为非法值（异常点），其余所有字段（非异常点）必须**完全满足** `01_parameter_description.md` 中的约束条件。

**6-A.2 读取校验规则**

**必须读取** [accuracy-verification-rules.md](references/accuracy-verification-rules.md)。

**6-A.3 逐行扫描验证**

编写 Python 脚本（使用 `openpyxl`），对 xlsx 中每条用例的非异常点字段执行检查规则。

**6-A.4 `custom_info` 与高亮一致性校验（⚠️ 强制规则）**

校验 `custom_info` 三段式格式 + 红色高亮与 `custom_info` 一致。

**6-A.5 修复与重新验证**

对所有非异常点错误立即修复并重新验证，直至输出 `✓ 所有非异常点字段检查通过`。**不要矫枉过正**：异常点字段的非法值必须保留。

### Step 6-A 自检门禁

- [ ] 验证脚本输出 `✓ 所有非异常点字段检查通过`
- [ ] `03_exception_cases.xlsx` 已更新并保存为最终版本
- [ ] 异常点（非法值）均保留，未被误修复

---

## Step 3-B：key-feature 结构解析（分支 B）

> **核心原则**：所有关键轴、序列类 Tensor、layout 及其 Shape 维度映射关系，均从清洗后的 `01_parameter_description.md` 中**动态提取**，不依赖硬编码表。
>
> **执行顺序**：§3-B.1（Layout 识别 + Shape 公式收集）→ §3-B.2（关键轴提取）→ §3-B.3（序列类 Tensor 识别）→ §3-B.4（xlsx 列分类映射）。

### 3-B.1 Layout 识别与 Shape 公式全量收集

从 `01_parameter_description.md` 中识别所有 layout 参数（参数名含 `layout` 或类型为 char* 且取值范围为枚举布局值 BNSD/BSND/TND 等），并收集每个 Tensor 在每种 layout 下的 shape 维度公式：

```
Tensor: {参数名}
  layout 参数: {layout_X}（或"固定布局"）
  公式:
    {layout_值_1}: shape = (变量1, 变量2, ...)
    ...
```

### 3-B.2 关键轴（Key Axes）提取

**核心方法**：遍历 §3-B.1 收集的**所有 Tensor 在所有 layout 下的 shape 公式**，提取公式中出现的所有轴变量，去重合并后得到完整关键轴集合。

1. **提取轴变量全集**：遍历每条 shape 公式，提取所有维度变量名
2. **语义合并**：将不同 Tensor/不同 layout 下语义相同但命名不同的变量合并为同一轴（依据 Attr 参数名与公式符号的关联、同一物理含义别名）
3. **与 Attr 参数关联**：将每个轴变量关联到 `01_parameter_description.md` 参数列表中的具体 Attr 参数，作为该轴的值来源
4. **xlsx 列匹配**：将每个轴匹配到生成基底时使用的列名

**关键轴边界提取**：扫描每个关键轴对应 Attr 参数的"取值范围"列与相关 R{n}，确定每个关键轴的**下边界**和**上边界**：

| 文档信息 | 提取方式 | 示例 |
|---------|---------|------|
| 显式下界存在（如 `≥ 1`、`[1, +∞)`） | 使用文档下界 | `≥ 1` → 下界=1 |
| 显式下界不存在 | 使用默认下界 **1** | — |
| 显式上界存在（如 `[0, 2048]`、`≤ 4096`） | 使用文档上界 | `[0, 2048]` → 上界=2048 |
| 显式上界不存在 | 使用默认上界 **2^31+1（2147483649）** | — |

### 3-B.3 序列类 Tensor 识别

从 `01_parameter_description.md` 中识别所有**序列类 Tensor**（参数描述含"前缀和"/"cumulative"/"prefix sum"，参数名含 `cu_seqlens`/`seqused`/`offsets`/`start_loc`，或类型 aclIntArray 且"维度/长度"列含 B 的引用）。记录每个序列 Tensor 的参数名、对应列名、长度约束（与关键轴 B 的关系）。

### 3-B.4 联动修改规则提取（Step 3.5）

**必须阅读** [flash-attn-linkage-rules.md](references/flash-attn-linkage-rules.md)（模板）与 [linkage-common-pitfalls.md](references/linkage-common-pitfalls.md)（陷阱参考）。

从 `01_parameter_description.md` 中提取**联动依赖关系**，输出 `{算子文档目录}/linkage-rules.md`：

| 联动类型 | 识别方式 | 处理方式 |
|:---|:---|:---|
| **序列 Tensor 长度联动** | 参数维度/长度列标注 `(B)`、`(B+1)` 等与某关键轴的关联 | 关联轴变化时，序列 Tensor 长度和值同步更新；轴为 0 时清空 |
| **推导维度联动** | Tensor shape 公式包含由序列值推导的维度（如 `num_blocks`、`Q_T`） | 序列值变化时重新计算推导维度，重建 Shape |
| **条件 Tensor 联动** | 参数的存在性由另一参数控制（如 PA 模式需 seqused_kv） | 条件参数变化时联动修改关联 Tensor 的存在性和值 |
| **轴间约束联动** | `## 约束关系` 中的 R{n}（如 `Q_N % KV_N == 0`） | 修改一个轴时检查关联轴，不满足时标记违规 |

输出 `{文档目录}/linkage-rules.md`，联动依赖表**必须按关键轴分组**，格式参考 flash-attn-linkage-rules.md，含：联动依赖表 + 特殊模式计算规则（如 PA 的 num_blocks）+ 联动修改执行顺序。

### Step 3-B 自检门禁

- [ ] §3-B.1 已遍历所有 Tensor × 所有 layout，shape 公式全量收集无遗漏
- [ ] 关键轴全集已建立，每个轴均有对应边界（下界/上界）
- [ ] 序列类 Tensor 清单已建立，每个均有对应的列映射
- [ ] `linkage-rules.md` 已生成，联动依赖表覆盖所有序列 Tensor 与关键轴的依赖，特殊模式计算规则与执行顺序已明确

---

## Step 4-B：自动生成合法基准用例（分支 B）

> **与旧版 keyfeature 差异**：本分支**不依赖用户提供的基准用例 xlsx**，而是从清洗后的 `01_parameter_description.md` 自动生成一套**合法基准用例**作为派生根基。

### 4-B.1 合法基准生成规则

**必须读取** [raw-cases-rules-keyfeature.md](references/raw-cases-rules-keyfeature.md) 获取 xlsx 列格式规范（列顺序、Tensor 三列连续、序列 Tensor 仅 `_value` 列、dtype 缩写）。

从 `01_parameter_description.md` 自动生成一套合法基准用例（base cases）：

1. **合法值选取**：每个关键轴取**推荐小范围合法值**（参考 [exception-shape-guidelines.md](references/exception-shape-guidelines.md)：B 1~4、Q_N/KV_N 1~4、Q_S/KV_S 1~128、D 64~128、block_size 16~64）；Attr 取文档合法值；Tensor dtype 取文档支持列表首项；datarange 按 dtype 匹配（FP16/BF16 → `[-1,1]` 等）
2. **基底覆盖 layout 组合**：对 `01_parameter_description.md` 中所有合法 layout 枚举组合（layout_q × layout_kv × layout_out）各生成 1 条合法基准行；无 layout 参数的算子生成 1 条
3. **序列类 Tensor value**：按 §3-B.3 识别结果填充（cu_seqlens 长度 B+1 首值 0 累加；seqused 长度 B 每值 ≤ Q_S/KV_S）
4. **推导维度**：按 shape 公式与联动规则计算（TND → Q_T=cu_seqlens[-1]；PA → num_blocks=Σ⌈seq_len/block_size⌉）
5. **命名**：`base_{6位序号}`，序号从 000001 起
6. 输出 `{文档目录}/base_cases.xlsx`（可选中间产物，供派生引用）

**base_cases 列顺序**（遵循 raw-cases-rules-keyfeature.md）：`testcase_name → 维度轴 → 输出Tensor → Attr属性 → 输入Tensor`；输入非序列 Tensor 三列连续（`_shape`/`_dtype`/`_datarange`），输出 Tensor 仅两列（`_shape`/`_dtype`，无 `_datarange`），序列类 Tensor 仅 `_value` 列。testcase_name 按《用例testcasename规范.txt》统一新格式（算子名简写+Prefill/Decode+KV_Dtype+quantmode+用例级别+7个维度值+layoutQ+layoutKv+高阶特性+编号，详见 raw-cases-rules-keyfeature.md）。

> **基准集必须为 INF_NAN 派生先行具备 P1/P2/P3 的承载能力**（P1~P4 仅适用于 INF_NAN，见「INF_NAN 用例覆盖度四条强制原则」）：按"输入 Tensor × layout × dtype"覆盖矩阵反推构造基准，确保每个输入 Tensor、每种合法 layout（含 PA 与非 PA）、每种合法 dtype 在基准集中**都有承载行**（用于派生）；**按最小覆盖集构造，不做笛卡尔全展开**；无法构造的 Tensor 登记排除理由。注意：**判定是否达标看派生用例**，基准集有承载行 ≠ 覆盖达标（见 4-B.2 口径提醒）。

### 4-B.2 合法基准自检门禁

- [ ] `base_cases.xlsx` 已生成，覆盖所有合法 layout 组合（按最小覆盖集，不做笛卡尔展开）
- [ ] **P1 承载能力（供 INF_NAN 派生）**：每个白名单外的输入 Tensor 都至少有一条基准可承载其 inf/nan 派生（白名单内 Tensor 登记排除+理由）
- [ ] **P2 承载能力（供 INF_NAN 派生）**：每个受 layout 影响的 Tensor 的每种合法 layout 都至少有一条基准，PA 与非 PA 场景均存在
- [ ] **P3 承载能力（供 INF_NAN 派生）**：每个白名单外输入 Tensor 的每种合法 dtype 都至少有一条基准
- [ ] 每条基准行满足 `01_parameter_description.md` 的**所有约束关系 R{n}**
- [ ] 序列 Tensor 长度/值域满足关键轴约束（cu_seqlens 长度 B+1、seqused 每值 ≤ Q_S/KV_S）
- [ ] 推导维度（Q_T/KV_T/num_blocks）与计算公式一致
- [ ] dtype/datarange 匹配，dtype 使用缩写

> **口径提醒**：P1~P4 的达标判定看**派生用例**（如 INFNAN 页签），基准集只负责"提供承载"；基准集里出现过某 Tensor/layout/dtype 不等于覆盖达标。

---

## Step 5-B：key-feature 用例生成（分支 B）

### 5-B.1 联动修改核心原则（强制，所有涉及关键轴修改的用例类型必须执行）

> **核心原则**：关键轴（B, Q_S, KV_S, Q_N, KV_N, D 等）是独立变量，序列 Tensor、推导维度、block_table 等是因变量。修改关键轴后，**所有因变量必须联动更新**，不允许只修改关键轴而遗漏因变量。

**加载** `{文档目录}/linkage-rules.md` 获取联动规则。通用陷阱预防见 [linkage-common-pitfalls.md](references/linkage-common-pitfalls.md)。

**联动修改执行顺序（不可颠倒）**：
```
1. set_axis_in_row      — 更新关键轴标量列值
2. handle_all_linkages  — 更新序列 Tensor、推导维度、条件 Tensor
3. update_all_shapes    — 基于最新 axis_vals 和 layout 重建所有 Tensor Shape
```

**联动修改精确性规则（必须遵守）**：
1. **按轴选择联动**：每个序列 Tensor 只响应影响它的轴，不无差别更新
2. **识别无关行**：原始值为 None 的序列 Tensor 不填充
3. **Empty/Boundary 区分**：Empty 简化填充，Boundary 等比缩放
4. **推导维度用新值**：recalc 函数必须使用更新后的轴值而非旧值

**用例记录要求**：每条派生用例的 `custom_info` 列必须记录修改详情，格式：
```
{用例类型}: {修改描述} | linkage: {轴1}:{旧值}->{新值}; {推导维度}:{旧值}->{新值} | base: {基准用例名}
```

### 5-B.2 空 Tensor 用例（EmptyTensor）

**前置判断**：从 `01_parameter_description.md` 判断算子是否支持空 Tensor 场景（扫描参数表"空tensor"列）。若所有 Tensor 均"不支持"或文档明确声明不支持，则**跳过本类型**并在汇总中说明；否则继续。

**维度优先**：Tensor Shape 由 `layout + 维度值` 推导，禁止在基准 Shape 上修改变量。

对每条合法基准用例，生成以下三类：

**a) 逐关键轴置零**：依次将每个关键轴设置为 0
- 轴来源：基于 §3-B.2 从所有**输入 Tensor** 的所有 layout 下提取的关键轴全集
- **联动修改**：按联动规则修正所有依赖该轴的序列 Tensor 值和推导维度
- Shape：从 layout + 当前维度值按文档 shape 公式重建
- 每个语义轴生成 1 条

**b) 全关键轴置零**：所有关键轴同时设为 0（每种 layout 组合生成 1 条）

**c) 逐序列类 Tensor 全零**：将 §3-B.3 识别的序列类 Tensor 的列表所有元素设为 0（仅处理有值列，None 跳过；列表长度保持不变。联动修改：PA num_blocks 重新计算，Q_T/KV_T 重新计算。每个序列类 Tensor 生成 1 条）

**命名**：`emptytensor_{6位序号}`

### 5-B.3 INF/NAN 用例

**前置识别**：从 `01_parameter_description.md` 的"功能说明"章节识别**参与矩阵乘的 Tensor**（包含 `Q @ K^T`、`QK^T`、`Attn @ V`、`matmul`、`bmm` 等运算的 Tensor，如 Q、K、V；启用高精尾块时 `v_tail` 提供尾块的 V 值，同样计入矩阵乘 Tensor）。

**生成规则（覆盖优先，允许多 Tensor 同置）**：

0. **严格交叉落位（P2/P3 前置约束）**：分配目标 Tensor 前，先列出"待闭合的 (Tensor, layout) 与 (Tensor, dtype) 对"清单；每个对必须落到一条**把该 Tensor 本身置为 inf/nan**的派生行上。若某基准行的目标 Tensor 数已达上限（⌊1/3 × 白名单外 Tensor 数⌋），**不得把该对寄希望于行内其他 Tensor 的命中**，而应复制该基准另开一行专门承载。落位完成后须反向核对：每个 (Tensor, layout) / (Tensor, dtype) 对都存在"本 Tensor 为目标"的行。
1. **一条用例可同时置多个 Tensor（有上限）**：每条 INFNAN 用例选取 2 个目标 Tensor（上限 ≥2 时即取 2 个）同时把 `_datarange` 改为 inf/nan（取值按四场景轮流分配，随机种子固定以便复现），其余列与基准完全一致；**单条用例选取的 Tensor 数上限 = ⌊1/3 × P1 白名单外（可置 inf/nan）的输入 Tensor 数⌋**（白名单内的 Tensor 不计入基数；上限 <2 时取上限），超出上限时必须拆到其他用例或新建行。不要求"一条用例只改一个 Tensor"。
2. **基准序列构造**：先取"覆盖每个目标 Tensor 每种 layout/dtype 所需的最小基准集合"；**稀缺优先**——可用基准少、layout 少的目标 Tensor（如 `p_scale` 仅 1 条、`v_tail` 3 条）先占位，避免被行容量上限挤掉。
3. **取值分配**：对每个目标 Tensor，在其可用行上轮流分配 4 种取值（随机偏移），缺失取值逐条补齐；可用行不足时复制该 Tensor 的基准，使其可用行数 ≥ 4。
4. **layout 兜底**：若某 Tensor 的某 layout 因单行容量上限（1/3 规则）无法落位，**复制一条同 layout 的基准单独承载**，保证 P2 不被上限截断。
5. **行数扩展**：上限收紧后同一基准可能需要派生多行；每行在不超过容量上限的前提下补足目标 Tensor 个数（上限 ≥2 时每行 2 个），补位只增加冗余、不得破坏 P1~P4。
6. **不做全量展开**：不为"每条基准 × 每个 Tensor × 4 取值"生成，也不要求每条用例覆盖全部 4 种取值。
7. `_datarange` 为 None 的 Tensor 跳过；`custom_info` 记录本行所有被修改的 Tensor、原值与新取值，以及本行同置的 Tensor 个数与上限。

**命名**：`infnan_{6位序号}`

### 5-B.4 边界值用例（Boundary — 关键轴联动）

**尺寸优先**：所有 Tensor Shape 由 `layout + 当前维度值` 按文档 shape 公式重建。联动规则同 §5-B.1。

对每条合法基准用例：

**a) 下边界（1条）**：所有关键轴同时设为各自的**下边界**（§3-B.2 提取），按联动规则修正序列 Tensor 和推导维度，按 shape 公式重建。

**b) 上边界**：逐轴，将目标轴设为其**上边界**（§3-B.2 提取），其余关键轴设为各自下边界，按联动规则修正并重建。每个关键轴生成 1 条。

每条基准用例生成 1 + N_axes 条。

**命名**：`lower_boundary_{6位序号}`、`upper_boundary_{6位序号}`

### 5-B.5 默认值用例（DefaultValue）

> **核心原则**：算子所有 Attr 入参取 `01_parameter_description.md` 中提取的**默认值**，shape 各维度取**合法小值**。

#### 前置：默认值提取

从 `01_parameter_description.md` 参数列表表格中，为每个**非 Tensor 的 Attr 参数**（int、float、bool、char*/枚举等）提取默认值：

- **默认值来源**（按优先级）：
  1. `01_parameter_description.md`"取值范围"列中标注的默认值（如 `默认值-1`、`（默认值 mask_mode=0）`）
  2. 若文档未标注，从"补充说明"列或"必选/可选"列的默认值注明信息提取
  3. 若仍无法确定，标注"默认值未知（文档未说明）"，该参数不参与 DefaultValue 用例，并在汇总中说明

#### 生成规则

对每条合法基准用例，生成 **1 条默认值用例**：

1. **Attr 取默认值**：将所有存在默认值的 Attr 参数设为其**默认值**（如 `mask_mode=0`、`deterministic=false`、`win_left=0` 等），覆盖基准用例中该 Attr 的取值
2. **shape 维度取合法小值**：各关键轴保留合法小值（B 1~4、Q_N/KV_N 1~4、Q_S/KV_S 1~128、D 64~128、block_size 16~64），Tensor Shape 由维度值 + layout 按 shape 公式重建
3. **联动修改**：若某 Attr 默认值触发特殊模式（有条件 Tensor 联动、layout 变化或推导维度变化），按 `linkage-rules.md` 联动规则同步修正相关 Tensor 的存在性、值与 Shape

**命名**：`defaultvalue_{6位序号}`

> **无默认值场景**：若 `01_parameter_description.md` 中所有 Attr 均无法提取默认值，则跳过本类型生成，并在汇总中说明原因。

### 5-B.6 Datarange 边界值用例（DataRangeBoundary — 数据取值边界）

> **背景**：fa-test-design 的 L1 泛化用例仅从 `GetDataRange(dtype)` 常用范围列表中按频率随机选取，**不生成** datarange 边界值用例（规则15.4）。datarange 边界值（合法边界与异常边界）统一由本 skill 生成，两者职责不重叠。

**前置识别**：遍历基准用例中所有**传入状态**（`_datarange` 列非空）的输入 Tensor。若基准用例中无任何有值的 datarange 列，则跳过本类型并在汇总中说明。

**边界值来源**：按 Tensor 的 `_dtype` 列匹配 `GetDataRangeBoundary(dtype)`（定义见 fa-test-design 的 [data_range_rules.md](../fused-op-test-design/references/data_range_rules.md)）取合法边界值列表：

| dtype（小写） | 边界值列表 |
|---------------|-----------|
| fp16 | `[65504,65504]`, `[-65504,-65504]`, `[-6.103515625e-05,-6.103515625e-05]`, `[6.103515625e-05,6.103515625e-05]` |
| bf16 | `[3.3895313892515355e+38,...]`, `[-3.3895313892515355e+38,...]`, `[-1.1754943508e-38,...]`, `[1.1754943508e-38,...]` |
| fp32 | `[3.4028235e+38,...]`, `[-3.4028235e+38,...]`, `[-1.1754943508e-38,...]`, `[1.1754943508e-38,...]` |
| int32 | `[-2147483648,-2147483648]`, `[2147483647,2147483647]` |
| int64 | `[-9223372036854775808,-9223372036854775808]`, `[9223372036854775807,9223372036854775807]` |
| int8 | `[-128,-128]`, `[127,127]` |
| fp8_e4m3fn / fp8_e5m2 / fp4_* / hifp8 / hifp4 / fp8_e8m0 等 | 见 data_range_rules.md 的 `GetDataRangeBoundary` 完整定义 |

**生成规则**（对每条合法基准用例）：

1. **遍历所有传入状态的输入 Tensor**（`_datarange` 列非空、`_dtype` 列非空；序列类 Tensor 无 `_datarange` 列时跳过）
2. **对每个 Tensor 的 `_datarange` 列**，依次替换为该 dtype 的**全部边界值**（`GetDataRangeBoundary` 返回的每个 `[lo, hi]` 对各生成 1 条，通常为最大值/负最大值/最小精度值/负最小精度值 4 条）
3. **dtype 大小写归一化**：dtype 列值统一转小写并归一化（如 `FLOAT16`→`fp16`、`BFLOAT16`→`bf16`、`INT32`→`int32`）后查边界值表；未匹配的 dtype 跳过并在汇总中说明
4. **不联动修改其他列**：仅修改目标 `_datarange` 列，shape/dtype/维度轴/序列值均保持基准值（datarange 修改不影响 shape 推导）
5. **共生成 Σb 条**（b = 各 Tensor 边界值数量之和，如 3 个 FP16 Tensor → 3 × 4 = 12 条）
6. **custom_info 记录**：`DataRangeBoundary: {tensor名} datarange {旧值}->{新边界值} | base: {基准用例名}`，xlsx 中该 `_datarange` 单元格红色高亮

**命名**：`drboundary_{6位序号}`

### Step 5-B 自检门禁

- [ ] 每种触发类型均生成了用例
- [ ] **P2/P3 严格交叉口径已闭合**：每个 (Tensor, layout) / (Tensor, dtype) 对都存在"该 Tensor 本身为目标"的派生行；不存在"仅靠行内其他 Tensor 命中"的对
- [ ] 每条派生用例的 `custom_info` 记录了修改详情（含 linkage 变更）
- [ ] 联动修改遵守执行顺序，按轴选择联动，未无差别联动
- [ ] Empty/Boundary 填充模式区分正确，推导维度使用更新后的轴值
- [ ] DataRangeBoundary 用例的边界值与 dtype 匹配（对照 `GetDataRangeBoundary` 边界值表），仅 `_datarange` 列被修改

---

## Step 6-B：输出与校验（分支 B）

### 6-B.1 输出文件

所有类型用例合并输出到**一个 xlsx 文件**，保存于 `01_parameter_description.md` 同目录，文件名：`{Op}_keyfeature.xlsx`。

- **页签（Sheet）划分**：每种类型对应一个独立页签（`EmptyTensor` / `INF_NAN` / `Boundary` / `DefaultValue` / `DataRangeBoundary`），未触发的类型不生成对应页签
- **覆盖度页签（强制，仅统计 INF_NAN）**：额外输出 `CoverageSummary` 页签，逐项列出 INF_NAN 的 P1~P4 达标情况（**P2/P3 一律按严格交叉口径统计**）：① 每个输入 Tensor 的"目标命中"派生用例数与"是否覆盖/排除理由（须标注 P1 白名单编号）"；② 逐 (Tensor, layout) 对列出"**严格命中数 / 场景出现数**"与严格命中所在用例名、缺失项（含 PA / 非 PA）；③ 逐 (Tensor, dtype) 对同样列出"严格命中数 / 场景出现数"与缺失项；④ 每个 INFNAN 目标 Tensor 的四取值命中数（各 ≥1）；⑤ **单条用例选取的 Tensor 数上限（= ⌊1/3 × 白名单外 Tensor 数⌋）与实际最大值/最小值**；⑥ 白名单内 Tensor 的 dtype/layout 仅作"场景级登记"行（不参与达标判定）；⑦ 结论（`✅ P1~P4 全部达标` / `❌ 缺项明细`）。**统计口径一律为派生用例，且严格命中要求该 Tensor 本身是该行目标；基准行不计入。**
- **页签内容规则**：
  - 每个页签均包含合法基准用例行（绿色底）+ 该类型的生成用例行（黄色底）
  - 新用例 `custom_info` 列记录：基准用例名、生成类型、修改详情
  - 表头行蓝色底白字加粗，冻结首行，列宽自适应

### 6-B.2 用例准确性校验

逐条验证生成用例是否满足 `01_parameter_description.md` 中**所有约束关系（R{n}）**，以及 `linkage-rules.md` 中的**联动规则**。

**维度一：约束校验（R{n}）**：取值范围 / shape 约束 / dtype 约束 / 空 tensor / 序列约束 / 跨参数约束。

**维度二：联动规则校验**：序列 Tensor 长度一致性 / 值域一致性 / 推导维度一致性 / 条件参数联动 / 轴间约束一致性。

**校验流程**：
1. 提取约束清单（所有 R{n}）
2. 逐用例校验（遍历每个页签每条生成用例）
3. 记录违规项（用例名 / 页签 / 违规 R{n} / 约束描述 / 违规字段 / 实际值 / 预期值）
4. **违规标记**：xlsx 中违规行标记为红色底，`custom_info` 列尾部追加 `[违规: R{n} 约束描述]`
5. **校验汇总表**：在 xlsx 末尾追加 `ValidationSummary` 页签（总用例数/通过数/违规数 + 违规明细 + 各 R{n} 通过率）

**校验结果处理**：
- 全通过 → 输出 `✅ 所有用例均满足文档约束（共 N 条通过 / 0 条违规）`
- 有违规 → 输出违规汇总表，违规行标红底 + `custom_info` 追加违规标记，提示用户详见 ValidationSummary；对可自动修正的违规尝试自动修正后重新校验，无法自动修正的保留并标记由用户人工确认

### Step 6-B 自检门禁

- [ ] 输出 xlsx 已生成，所有触发的类型均已写入独立页签
- [ ] 每个页签包含合法基准用例行（绿底）+ 生成用例行（黄底）
- [ ] 每条生成用例均已逐 R{n} 校验、逐联动规则校验
- [ ] 违规用例已标红底 + `custom_info` 列表追加违规标记
- [ ] `ValidationSummary` 页签已生成
- [ ] **`CoverageSummary` 页签已生成（仅统计 INF_NAN），INF_NAN 的 P1~P4 四项均为达标状态**（或已登记排除项及理由）
- [ ] 用户汇总已输出生成结果、校验结果与四条原则达标情况

---

## 执行方式

**不内置固定 Python 脚本**。每次触发时，根据用户输入和清洗后文档动态生成 Python 脚本（openpyxl）并执行。

执行流程：
1. 获取用户提供的算子文档路径（若未提供则询问）
2. 执行 Step 1 前置检查
3. 若为原始文档，执行 Step 2 文档清洗
4. 根据触发分支：
   - **异常分支 A**：完成 Step 3-A ~ Step 6-A
   - **key-feature 分支 B**：完成 Step 3-B（含 linkage 提取）→ Step 4-B（合法基准生成）→ Step 5-B（派生各类型）→ Step 6-B（输出+校验）
5. 向用户汇总各分支生成结果与校验结果

---

## 参考文件索引

| 文件 | 说明 | 适用 Step |
|------|------|---------|
| [parameter-cleaning-guide.md](references/parameter-cleaning-guide.md) | 参数说明内容清洗指南（aclnn/REG_OP/torchapi 三类接口清洗步骤） | Step 2 |
| [exception-category-definition.md](references/exception-category-definition.md) | 4 大类别 13 个子类的完整定义与设计原则 | Step 3-A |
| [extraction-rules.md](references/extraction-rules.md) | 各子类详细提取方法、特殊处理规则与常见遗漏项 | Step 3-A |
| [output-format-template.md](references/output-format-template.md) | `02_exception_factors.md` 完整输出格式模板与表头规范 | Step 3-A |
| [coverage-validation-checklist.md](references/coverage-validation-checklist.md) | 覆盖完整性校验清单（Tensor/Attr/R{n} 三维校验） | Step 3-A |
| [exception-shape-guidelines.md](references/exception-shape-guidelines.md) | Shape 设计原则（推荐小范围、边界值策略），供异常用例与 key-feature 合法基准共用 | Step 4-A / Step 4-B |
| [raw-cases-rules.md](references/raw-cases-rules.md) | 异常用例 xlsx 列格式规范（异常点 custom_info、红色高亮等） | Step 4-A |
| [coverage-verification-rules.md](references/coverage-verification-rules.md) | 异常用例覆盖度校验规则、报告格式、补充生成流程 | Step 5-A |
| [accuracy-verification-rules.md](references/accuracy-verification-rules.md) | 非异常点正确性检查清单、修复策略、Python 验证脚本模板 | Step 6-A |
| [raw-cases-rules-keyfeature.md](references/raw-cases-rules-keyfeature.md) | key-feature 用例 xlsx 列格式规范（列顺序、序列 Tensor 仅 value、dtype 缩写） | Step 4-B |
| [flash-attn-linkage-rules.md](references/flash-attn-linkage-rules.md) | flash_attn 算子联动修改规则参考模板，各算子据此编写 linkage-rules.md | Step 3-B.4 |
| [linkage-common-pitfalls.md](references/linkage-common-pitfalls.md) | 联动修改常见陷阱及预防方案（7个真实案例），所有算子通用参考 | Step 5-B |

---

## 异常类别总览（速查）

> 详细定义见 [exception-category-definition.md](references/exception-category-definition.md)

| 类别 | 子类 | 简要说明 |
|------|------|---------|
| **1. 存在性异常** | 1.1 必选未输入 | 每个必选参数未输入各 1 条 |
| | 1.2 可选条件必选未输入 | 条件满足时可选参数未输入 |
| | 1.3 可选异常输入 | 条件不满足时可选参数错误输入 |
| **2. Dtype 异常** | 2.1 单 Tensor | 每个 Tensor 选一个不支持的 dtype |
| | 2.2 多 Tensor 关联 | 约束组整组设为不支持的 dtype |
| | 2.3 Tensor 关联遍历 | 约束组内每个成员单独不一致 |
| **3. Shape 异常** | 3.1 维度 | layout 下维度±1 |
| | 3.2 轴越界 | 关键轴上界+1/下界-1/不支持值 |
| | 3.3 轴计算关系 | 整除/对齐/单调性等关系不满足 |
| | 3.4 Tensor 间关联 | 按 Tensor × 轴遍历不满足场景 |
| | 3.5 Attr-Tensor 关联 | layout 与 shape 对应异常 + layout 匹配穷举 |
| | 3.6 空 Tensor | 按维度语义置 0，Tensor 联动 |
| **4. Attr 值异常** | 4.1 值越界 | 上界+1/下界-1/不支持值/非法枚举 |
| | 4.2 Attr 关联 | Attr 间关联关系正交违反 |
