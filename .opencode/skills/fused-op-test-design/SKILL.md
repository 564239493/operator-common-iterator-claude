---
name: fused-op-test-design
description: fa算子测试设计技能。从接口文档提取测试因子与约束关系，生成测试用例。适用于Flash Attention系列算子的测试设计场景。
---

# FA算子测试设计

本技能提供FA（Flash Attention）算子的测试设计工作流程，从算子接口文档中提取测试因子与约束关系，生成测试用例。

**⚠️ 重要提示**：
1. **算子类别选择先行（步骤0）**：生成算子用例前，先逐层选择算子类别信息——**第1层算子唯一（单选）；大类/算子组/场景推荐全选、支持单选或多选；值集（典型网络/网络泛化）不参与交互**。所选场景的**双值集**（典型网络 + 网络泛化）按 **70/30** 规则作为 L0 因子来源。选择流程、双值集采样与推荐值提取规则**必须阅读 [operator_specs_guide.md](references/operator_specs_guide.md)**，不可跳过。
2. 执行因子提取任务前，**必须完整阅读 [factor_extraction_guide.md](references/factor_extraction_guide.md)**，不可跳过。
3. **约束提取是最高频错误来源**。在提取约束前，**必须阅读 [constraint_extraction_checklist.md](references/constraint_extraction_checklist.md)**，掌握逐表逐单元格扫描的标准化流程。
4. **CSV规范必读**：[factor_csv_spec.md](references/factor_csv_spec.md) —— 生成 L1_factor_definition.csv 前必须完整阅读
5. **典型值与泛化范围提取强制要求**：
   - 必须先读取算子的 special guide 文件（如 `FA_special_guide.md`）
   - 从"典型值"表格提取所有维度因子的典型值 → 写入 L1_factor_definition.csv "典型值"列
   - 从"泛化范围"列提取各区间因子的泛化范围 → **直接写入 L1_factor_definition.csv "泛化范围"列**
   - **禁止从参考文档示例中复制典型值或随意填写泛化范围**
6. 序列长度特殊因子参考 [FA_special_guide.md](references/FA_special_guide.md)。
7. 详细规范请参考：[factor_csv_spec.md](references/factor_csv_spec.md)、[pict_guide.md](references/pict_guide.md)、[raw_cases_rules.md](references/raw_cases_rules.md)。

## 目录

- [目录结构与路径规范](#目录结构与路径规范)
- [步骤0：算子类别信息逐层选择（第1层唯一 / 后续多选 / 值集不交互）](#步骤0算子类别信息逐层选择交互式执行起点)
- [步骤1：文档清洗（资料清洗）](#步骤1文档清洗资料清洗)
- [步骤2：提取测试因子与约束](#步骤2提取测试因子与约束)
- [步骤3：生成因子定义CSV文件](#步骤3生成因子定义csv文件)
- [步骤3.5：生成L0因子定义CSV文件（可选）](#步骤35生成l0因子定义csv文件可选)
- [步骤4：生成 pairwise.txt](#步骤4生成-pairwisetxt)
- [参考文档](#参考文档)

---

## 目录结构与路径规范

**⚠️ L0/L1统一命名规则（强制遵守，适用于所有算子）**：
- 所有设计产物和用例文件**必须以 `L0_` 或 `L1_` 前缀区分层级**
- `factor_definition.csv` 重命名为 `L1_factor_definition.csv`，L0版本为 `L0_factor_definition.csv`
- `pairwise.txt` 分别生成 `L0_pairwise.txt` 和 `L1_pairwise.txt`
- PICT结果分别命名 `L0_22_pairwise_result.csv`、`L0_33_pairwise_result.csv`、`L1_22_pairwise_result.csv`、`L1_33_pairwise_result.csv`
- raw_cases 文件以 `{L0/L1}_{op}_{suffix}` 格式命名
- testcase_name格式：按《用例testcasename规范.txt》执行，格式为 `{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号`（如 `QFMLA_Decode_FP8e4m3_Qm1_network_fuzz_256_8_1_2_16384_128_128_BNSD_PABBND_000142`）

```
inputs/{operator_name}/tests/st/
├── design/                            # 测试设计产物
│   ├── operator_selection.json        # 步骤0算子类别选择结果（仅当完成选择时生成）
│   ├── L1_factor_definition.csv       # L1因子定义文件（泛化用）
│   ├── L0_factor_definition.csv       # L0因子定义文件（仅当L0触发时生成：优先步骤0选择结果推荐值，回退FA_special_guide L0因子表规则）
│   ├── L1_pairwise.txt                # L1 PICT输入文件
│   ├── L0_pairwise.txt                # L0 PICT输入文件（仅当L0_factor_definition.csv已生成时）
│   ├── L1_22_pairwise_result.csv      # L1 2-way因子组合表
│   ├── L1_33_pairwise_result.csv      # L1 3-way因子组合表
│   ├── L0_22_pairwise_result.csv      # L0 2-way因子组合表（仅当L0_factor_definition.csv已生成时）
│   ├── L0_33_pairwise_result.csv      # L0 3-way泛化组合表（仅当L0_factor_definition.csv已生成时）
│   ├── L1_22_pict_warnings.log        # L1 2-way PICT警告日志
│   ├── L1_33_pict_warnings.log        # L1 3-way PICT警告日志
│   ├── L0_22_pict_warnings.log        # L0 2-way PICT警告日志
│   └── L0_33_pict_warnings.log        # L0 3-way PICT警告日志
└── testcases/                         # 最终测试用例（必须输出到此目录）
    ├── L0_{op}_22_raw_cases.xlsx       # ⚠️ L0 2-way原始用例
    ├── L0_{op}_33_raw_cases.xlsx       # ⚠️ L0 3-way泛化原始用例
    ├── L1_{op}_22_raw_cases.xlsx       # ⚠️ L1 2-way原始用例
    └── L1_{op}_33_raw_cases.xlsx       # ⚠️ L1 3-way原始用例
```

**⚠️ 输出路径强制规则**：
1. 所有 raw_cases 文件**必须输出到 `testcases/` 目录**，不可只放在 `design/` 目录
2. 所有文件**必须以 `L0_` 或 `L1_` 前缀命名**，禁止使用无前缀的旧命名（如 `22_raw_cases.csv`）
3. L0相关文件触发条件（详见步骤3.5）：**优先**——步骤0已完成算子类别选择（operator_specs.json 中存在该算子且用户已选定场景，推荐值可用）；**回退**——FA_special_guide.md 有当前算子的"L0因子表规则"；两者皆无则不生成L0因子文件，L0_22 用 L1_22、L0_33 用 L1_33，共用 L1 因子定义
4. 生成完成后必须验证 `testcases/` 目录下**4 个** raw_cases 文件全部存在（L0_22/L0_33/L1_22/L1_33）
5. **禁止生成与测试框架绑定的转换产物**（ttk csv / aclnn_fuzz xlsx / *_functional.csv 副本等）——本 skill 只产出原始用例 raw_cases.xlsx（仅 xlsx 交付，规则14.2），框架适配由下游使用者自行完成

**⚠️ testcase_name命名规范（强制，遵循《用例testcasename规范.txt》，2026-11 统一版）**：

格式：`{算子名简写}+(Prefill/Decode)+{KV_Dtype}+{quantmode}+{用例级别}+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号`

示例：`QFMLA_Decode_FP8e4m3_Qm1_network_fuzz_256_8_1_2_16384_128_128_BNSD_PABBND_000142`

- **算子名简写**：取算子接口名每个单词首字母大写（`npu_` 前缀不计），与 operator_specs.json 第1层简写一致（quant_flash_attn→`QFA`、quant_flash_mla→`QFMLA`、flash_attn→`FA`）
- **Prefill/Decode**：Q_S>16 为 Prefill，Q_S≤16 为 Decode
- **KV_Dtype**：KV 的 Dtype（简写），结合 quantmode 判定功能大类（`BF16`/`FP16`/`FP8e4m3`/`FP4e2m1`/`hifloat8`）
- **quantmode**：量化方式，`Qm`+接口 `quant_mode` 字段值（如 `Qm1`）；无 quant_mode 字段的算子固定 `NoQuant`
- **用例级别**：L0 用例为 `network_fuzz`，L1 用例为 `L1_fuzz`
- **B/QN/kvN/QS/KVS/QKd/Vd**：7个维度值（B=batch, QN=Q_N, kvN=KV_N, QS=Q_S, KVS=KV_S, QKd=QK头维, Vd=V头维）
- **layoutQ / layoutKv**：Query / KV 布局（layoutKv 值内下划线写入名称时去除，如 `PA_BBND`→`PABBND`）
- **高阶特性**：高阶特性标记（Maskmode：mask_mode≠0 时写 `Mm`+mask_mode 值），多个下划线连接，无则为空（省略此段）；覆盖度 0 格补充用例此段记 `sup`
- **编号**：6位数字，全局唯一递增

**Dtype命名**：简写仅允许在 testcase_name 的 KV_Dtype 段（`BF16`/`FP16`/`FP8e4m3`/`FP4e2m1`/`hifloat8`）；`{param}_dtype` 列一律写全称（见规则3）

> ⚠️ testcase_name 必须包含级别标记（用例级别段 `network_fuzz`/`L1_fuzz`），覆盖度评估脚本依赖此标记识别 L0/L1 功能用例。详细规则见 [raw_cases_rules.md](references/raw_cases_rules.md) "⚠️ testcase_name 命名规范"章节。

**⚠️ CSV编码强制规则**：
- 所有 CSV 文件**必须使用 `utf-8-sig` 编码写入**（带 BOM 的 UTF-8）
- Python 写入时指定 `encoding='utf-8-sig'`
- 确保 Excel 打开时中文不乱码

---

## 步骤0：算子类别信息逐层选择（交互式，执行起点）

> **定位**：用户使用本 skill 生成算子用例时，**先**逐层输入算子类别信息；选择结果决定 L0 因子来源。**L1 全流程不受本步骤影响**。
>
> **交互裁剪（强制）**：**典型网络 / 网络泛化不参与交互**——值集层不提问，两套值集都参与 L0 取值计算（70/30 采样，见 guide §4.1）。

**⚠️ 必读**：[operator_specs_guide.md](references/operator_specs_guide.md) —— JSON 层级结构、逐层选择流程、推荐值解析规则、**双值集 70/30 采样规则（§4.1）**、JSON键→因子映射、L0 生成流程。

**输入源**：`references/operator_specs.json`（与 `operator_specs_pretty.json` 内容完全相同，任选其一）

**输入优先（强制）**：若调用方提示词/任务描述**已给出算子类别**（如「该算子属于 QFA」「DSA / LI算子」「只做 decode」），**直接采用，不再逐层提问**；未给出时才执行下述逐层选择。**decode 与 prefill 不区分**：算子同时支持时默认都设计用例，不向用户确认。

**执行流程**：
1. 读取 operator_specs.json，获取算子清单：`FIA / FA / QFA / MQFA / FMLA / QFMLA / DSA / MlaProlog / Mlaprolog_dsl / QBSA / KDA`
2. **逐层交互提问**（每层列出 JSON 实际存在的选项并允许自定义输入，根据 operator_name 给出建议项但不强制）：
   - **第1层 算子：唯一值，单选**（11 选 1）
   - **第2层起（大类 / 算子组 / 场景）：默认全选，支持用户显式收窄**。多层多选按树展开：每个选中父节点下取全部子项（用户显式限定子集时按子集）。**decode/prefill 都支持时默认两者都设计，不单独确认**
   - **值集层（典型网络 / 网络泛化）不提问**：MlaProlog / Mlaprolog_dsl 原有的"值集"层取消交互，两套值集都提取
3. 用户可在任一层补充输入（自定义因子值、修正 JSON 缺失值、额外约束），统一记录到 `user_inputs`；**用户输入优先级高于 JSON 推荐值**
4. **双值集提取**：对每个选中场景同时提取 `典型网络` 与 `网络泛化` 两列（缺列则按单值集处理）；按 operator_specs_guide.md 第4节值语法解析
5. **L0 取值与 70/30 采样**（按 guide §4.1，逐因子）：
   - 两者都是离散推荐值 → 值域 = 典型 ∪ 泛化；**70% 取典型集合（含交集），30% 取泛化中不属于典型的集合**
   - 典型为离散值、泛化为范围 → 70% 取典型值，30% 从泛化范围采样（排除典型值）
   - 两者都是范围（典型 ⊆ 泛化）→ 按原生区间体系分档：70% 取完全落入典型范围的档位，30% 取"典型范围之外、泛化范围之内"的档位
   - 典型为范围、泛化为离散 → 70% 典型档位，30% 泛化中不属于典型的离散值
   - 混合"范围+离散" → 先规范化为「离散值 + 范围档位/可枚举值」，**30% 池 = 泛化侧 − 典型侧（值级/档位级差集，禁止只取范围边界值）**
   - **严格展开（强制）**：范围+步长必须**按步长全枚举**（如 `512~2048(128步长)` → 13 值），禁止只取端点/中点
   - **单值集（DSA/QBSA/KDA 直值）** → **100% 取 JSON 推荐值**（严格展开），不引入文档域补集；30% 池仅来自「网络泛化」列（网络泛化域 − 典型网络域）
   - **多场景合并** → 每因子先按场景计算"值→权重"分布（70/30），跨场景**算术平均**并归一；同一值权重累加
6. 选择结果与推荐值落盘：`{DESIGN_DIR}/operator_selection.json`（`selected_operator` / `selected_scenarios[]` / `value_sets` / `parsed_l0` / `sampling` / `user_inputs` / `l0_source`，格式见 guide §3.3）
6.5 **生成 `{DESIGN_DIR}/operator_scope.json`（L0 硬约束，强制；仅 `l0_source=operator_specs` 时）**：把所选场景在 operator_specs 中的因子范围落盘为机器可读 scope，供 L0 生成器逐行校验：
   - `factors`：逐因子 `{type: enum|range, allowed: [...] | ranges: [[lo,hi],...], intervals: [...]}`（= 典型网络 ∪ 网络泛化解析后的具体值/区间档位）
   - `new_feature_allowlist`：来自 `user_inputs.feature_requirements` 的**新增特性放行值**（如 `{"mask_mode":["4"],"QK_D":[512]}`）；只对该「因子→值」放行
   - `l1_domain`：仅记录，不参与 L0 约束
   生成器必须以 `factors` 为 L0 每行硬约束；`new_feature_allowlist` 中的值即使不在 `factors` 内也放行；其余越界值必须重采样/修复，禁止输出
7. 向用户展示 **L0/L1 差异对照表 + 70/30 权重表**并确认

**选择结果用途**：
- L0 因子取值（步骤3.5）：**典型网络 70% + 网络泛化独有 30%**（多场景按权重合并）
- 场景信息（decode/prefill、重点/非重点）→ 步骤5.1 场景拆分参考
- **L1 不变**：步骤1~4 的 L1 因子定义流程与数据来源完全不变

**回退规则**：算子不在 JSON 中或用户明确跳过 → 记录 fallback，L0 按步骤3.5回退路径处理（FA_special_guide.md L0因子表规则；若也无则 L0 用 L1 的 22 组合）

### 步骤0 自检门禁

- [ ] **提示词已给分类则直接采用（未逐层提问）**；否则第1层算子唯一、后续层默认全选（含 decode+prefill）
- [ ] **值集层未参与交互**（未就"典型网络/网络泛化"向用户提问）
- [ ] `operator_selection.json` 已落盘（utf-8），`l0_source` 判定正确
- [ ] `operator_scope.json` 已落盘（`l0_source=operator_specs` 时）：`factors` 覆盖所选场景，`new_feature_allowlist` 记录新增特性放行值
- [ ] 双值集均已解析，**70/30 权重表**已生成并展示给用户确认
- [ ] 已向用户声明：选择结果仅影响 L0，L1 流程不变

---

## 步骤1：文档清洗（资料清洗）

> **前提**：输入为原始文档（如 `aclnn{Op}.md`、`torch_npu-npu_{Op}.md` 等）时执行；若输入已是清洗后的 `01_parameter_description.md` 则跳过本步骤，直接进入步骤2。

### 1.1 读取清洗指南

**⚠️ 必读**：[parameter-cleaning-guide.md](references/parameter-cleaning-guide.md) —— 必须完整阅读，不可跳过。

### 1.2 按接口类型执行清洗

| 接口类型 | 文档特征 | 参考章节 |
|---------|---------|--------|
| aclnn | `aclnn{Op}.md` | §2.1.2（A1-A3）+ §2.1.1（S1-S3） |
| REG_OP | `*_def.cpp` + `*_proto.h` | §2.1.3（R1-R6）+ §2.1.1（S1-S3） |
| torchapi | `torch_npu-npu_{Op}.md` | §2.1.4（T1-T5）+ §2.1.1（S1-S3） |

### 1.3 输出文件

保存至：`{算子文档所在目录}/01_parameter_description.md`（默认 `inputs/{operator_name}/01_parameter_description.md`），格式遵循 parameter-cleaning-guide.md §3。

### 步骤1 自检门禁

- [ ] `01_parameter_description.md` 已生成，含基本信息节 + 参数列表表格 + 约束关系章节
- [ ] 反向校验表（§3.4）无 MISMATCH 项
- [ ] 跨章节约束提取（§2.9.4）已执行：NOTE/示例代码/CP 切分章节已扫描，公式已提取为 R{n}
- [ ] 反向校验表含"来源章节"列，CROSS_SECTION 标记数量与文档中非结构化约束位置数量一致
- [ ] 参数完整性校验（§3.5）已执行：原始参数全集与清洗后参数已交叉比对，参数完整性校验表已生成
- [ ] 无 MISSING（无说明）或 MISMATCH（参数缺失），清洗后参数数量在原始数 80%~120% 范围内

---

## 步骤2：提取测试因子与约束

### 2.1 获取输入文档

- 输入文档：步骤1清洗产出的 `01_parameter_description.md`（默认路径：`inputs/{operator_name}/01_parameter_description.md`）
- 若步骤1已跳过（用户提供的即为清洗后文档），则直接使用该文档
- **强制检查**：必须先确认文档存在。

### 2.2 文档分析与因子提取

**⚠️ 必读**：[factor_extraction_guide.md](references/factor_extraction_guide.md)

**分析目标**：
- 参数列表识别（Tensor、Scalar、枚举等）
- 数据类型、数据格式、维度因子
- 取值范围、特殊场景因子
- 参数间约束关系

## 步骤3：生成因子定义CSV文件

**产出**：`{DESIGN_DIR}/L1_factor_definition.csv`

**⚠️ 强制命名规则**：原 `factor_definition.csv` 必须命名为 `L1_factor_definition.csv`，所有文件名带层级前缀。

**⚠️ 强制前置步骤**：生成 factor_definition.csv 前，**必须先完整阅读 [factor_csv_spec.md](references/factor_csv_spec.md)**，不可跳过、不可凭记忆填写。该规范定义了 CSV 表头、因子类别、典型值提取规则、泛化范围提取规则、CSV 格式强制规则等核心内容。

**规范核心要点**（摘自 factor_csv_spec.md，执行时以规范原文为准）：

| 规则项 | 要求 | 规范章节 |
|--------|------|---------|
| **表头** | `因子类别,因子名称,因子取值,典型值,泛化范围,约束说明,是否参与因子交互,dtype,shape`（**9列 = 7 基础列 + dtype + shape**；权威定义见 factor_csv_spec.md「表头定义」，下列"7列"等摘要与原文冲突时**以原文为准**） | 表头定义 |
| **典型值-yes普通因子** | yes 普通枚举/属性因子，典型值列填 `N/A` | 典型值列填写规则 |
| **典型值-yes区间因子** | yes 维度区间因子，典型值以 `区间名:值列表` 格式写入，如 `"less16:2,3,less1024:256,320..."` | 典型值列填写规则 |
| **典型值-no维度因子** | 有对应区间因子填 `参考区间因子`，无区间因子填从 special_guide 提取的具体数值 | 典型值列填写规则 |
| **泛化范围-区间因子** | 从 special guide 的"泛化范围"列直接提取，如 `[2,16)`, `[17,1024)` | 泛化范围列提取规则 |
| **泛化范围-yes因子** | 普通枚举/属性因子泛化范围填 `N/A` | 泛化范围列提取规则 |
| **CSV格式** | 每行严格 **9 列**（7 基础列 + dtype + shape，8 个逗号分隔）；含逗号的字段值必须用双引号包裹 | CSV格式强制规则 |
| **生成后校验** | 必须执行列数校验脚本确认每行 **9 列**，并运行 `validate_factor_definition.py`（见步骤3.6） | 规则4：生成后必做校验 |

**核心规则**：
- **参与交互（yes）**：因子取值写入 `pairwise.txt`；普通枚举/属性因子典型值填 `N/A`，维度区间因子典型值按 `区间名:值列表` 格式填写
- **不参与交互（no）**：仅保留记录，需填写典型值供后续用例实例化使用；若该维度有对应区间因子，典型值填 `参考区间因子`
- **CSV格式**：含逗号的字段值必须用双引号包裹，每行严格 **9 列**（7 基础列 + dtype + shape）

**⚠️ 约束说明列提取强制要求**：
- 必须按 [constraint_extraction_checklist.md](references/constraint_extraction_checklist.md) 的流程逐表逐单元格扫描
- 匹配关系表（如 layout 匹配表）必须逐行提取，不可遗漏任何行
- 每个参数的一致性校验、特性交叉校验单元格内容必须映射到约束说明列

## 步骤3.5：生成L0因子定义CSV文件（基于算子类别选择结果）

**产出**：`{DESIGN_DIR}/L0_factor_definition.csv`

**⚠️ 必读**：[operator_specs_guide.md](references/operator_specs_guide.md) —— 推荐值解析规则与 JSON键→因子映射表

**触发条件与优先级**：
1. **优先（主路径）**：步骤0已完成算子类别选择（`operator_selection.json` 已落盘且 `l0_source=operator_specs`）→ 基于所选场景的**推荐值**生成 L0 因子定义
2. **回退（旧路径）**：未完成选择或算子不在 operator_specs.json 中，但 `FA_special_guide.md` 的"算子特殊规则"章节存在当前算子的"#### L0因子表规则"子章节 → 按 L0 因子表规则生成
3. **都不满足**：不生成 `L0_factor_definition.csv`，L0 用例使用 L1 的 22 组合和因子定义

**路径A：基于推荐值生成（operator_specs.json，主路径）**：
1. 复制 `L1_factor_definition.csv` 为 `L0_factor_definition.csv`
2. 读取 `operator_selection.json` 中所选场景的推荐值，按 operator_specs_guide.md 第5节映射表逐因子覆盖：
   - 仅修改被推荐值覆盖的因子行的"因子取值"、"典型值"、"泛化范围"三列
   - 推荐值解析遵循 guide 第4节值语法（枚举/范围/支持不支持/主推非主推/全泛化/跟随/空值/约束类/与文档冲突）
   - **⚠️ 场景不适用 vs 强冲突（强制）**：JSON"不支持的X"为**场景级排除声明（非冲突）**——L0 不取X（即使文档支持X），L1 仍按文档全域，该声明不得反向推断算子支持性；仅当 JSON**推荐值不在文档支持域内**（如主推mxfp8而文档仅支持{0,1}）构成**强冲突** → **以文档为准**：L0 取文档支持域（文档域内选取可参考JSON推荐语义就近原则，必要时向用户确认）
   - **⚠️ JSON范围拆分（强制）**：范围型推荐值按 **skill原生区间体系完整拆分**——标准区间不足以覆盖JSON上限时，按同一命名与边界倍增规律扩展区间（如 kv seqlen 1~1M → less16~less128K + less256K/less512K/less1M 共10区间），其他参数同理；扩展区间典型值按 lo/中值/hi 构造并标注来源
   - "约束说明"列追加约束类值（性能规格要求、禁止值、跟随说明、复合参数条件等）
3. 应用 `user_inputs` 覆盖（**用户输入 > JSON推荐值**，但不得违反文档约束）
4. 未被推荐值覆盖的因子行分类处理：**属性/枚举因子**保持 L1 原值不变；**维度/区间因子不做泛化**（固定为 L1 典型值，区间因子收敛为典型值所在的单一区间）
5. 输出 L0/L1 差异对照表（因子名 | L1值 | L0值 | 来源场景键）供用户确认；执行 **9 列**格式校验并运行 `validate_factor_definition.py`（见步骤3.6）

**路径B：基于 L0 因子表规则生成（回退，FA_special_guide.md）**：
1. 复制 `L1_factor_definition.csv` 为 `L0_factor_definition.csv`
2. 读取 FA_special_guide.md 中当前算子的 L0因子表规则
3. 对 L0_factor_definition.csv 中对应的因子行，根据 L0 规则修改"因子取值"、"典型值"、"泛化范围"列
4. L0 因子表规则中的每行格式为 `|字段|约束范围|`，字段名与 factor_definition.csv 的因子名称对应
5. **约束范围修改规则**：
   - 范围格式如 `1~256` → 修改泛化范围为 `[1,256]`，同时修改因子取值为范围内符合原约束的值，典型值同步调整
   - 固定值如 `512` → 修改因子取值、典型值、泛化范围均为该固定值
   - 枚举值如 `128,256,512` → 修改因子取值和典型值为该枚举列表
   - 含条件如 `1~128;G:1~16` → `G` 表示 GQA（Grouped Query Attention）场景下的额外约束，需在约束说明列补充说明
6. **只修改 L0 规则中出现的因子行**，未出现的因子行保持原值不变

**⚠️ L0 泛化封闭性（路径A强制）**：L0 用例的泛化采样**仅限 JSON 指定范围**——生成脚本执行 L0 时（第5参数传 `L0_factor_definition.csv`），泛化范围与典型值必须从该文件读取，**禁止回读 FA_special_guide.md 的 L1 泛化范围**；被推荐值覆盖的维度因子泛化范围=JSON指定范围，未被覆盖的维度因子固定典型值、不做泛化。

**⚠️ operator_scope 硬约束（路径A强制，2026-12新增）**：L0 因子取值必须来自步骤0产出的 `operator_scope.json.factors`（枚举∈allowed、区间∈ranges/intervals）；生成器逐行校验，越界行必须重采样/修复，最终 `scope_violations=0`。**唯一例外**是 `operator_scope.json.new_feature_allowlist` 中的「因子→值」——新增特性不在 operator_specs 范围时放行；放行项必须逐条登记来源（`user_inputs.feature_requirements`），且不得扩散到同因子其他值或其他因子。**禁止**用文档全域或 L1 全域替代 operator_scope 作为 L0 范围。`l0_source != operator_specs`（回退路径）时不施加该硬约束。校验脚本：`{SKILL_DIR}/scripts/operator_scope_guard.py`（或等价逻辑）。

**⚠️ 因子表填写全局规则（R1~R4，2026-12新增，强制）**：① operator_specs 显式值只回填 `典型值`，不得改写 `因子取值` 写法；② 存在 QK_D/V_D 时新增 `D_equal_len=等长/不等长`；③ `block_size`/`topK` 的 `因子取值` 直接填字面量，典型值/泛化范围填具体值；④ 只有显式值→100% 典型；只有范围→70% 典型（范围内代表值）+30% 范围；两者都有→70% 典型+30% 范围。详见 `factor_csv_spec.md`「新增全局填写规则」与 `operator_specs_guide.md` §4.1.1。

**⚠️ 无论路径A/B**：L0 因子取值必须是具体可实例化的值或区间名，**禁止将 JSON/规则原文整串写入**（列表字符串残留防范，见 [raw_cases_rules.md](references/raw_cases_rules.md)）。B-S约束、Q_S≤KV_S、2^31元素数上限、内存降维等生成期强制规则对 L0 同样生效。

## 步骤3.6：因子表格式校验（强制）

> **背景**：`factor_csv_spec.md` 定义 `factor_definition.csv` 为标准 **9 列**（`因子类别,因子名称,因子取值,典型值,泛化范围,约束说明,是否参与因子交互,dtype,shape`）；本 SKILL 前文"7列"为概述，冲突以原文为准。为避免因子取值/格式不规范导致下游实例化错误，生成 `L1_factor_definition.csv` / `L0_factor_definition.csv` 后**必须**执行格式校验。

**执行**（L1/L0 均需 PASS，退出码 0）：
```bash
python {SKILL_DIR}/scripts/validate_factor_definition.py --input {DESIGN_DIR} --profile {qfa_mxfp8|generic}
```

**校验内容**（严格对齐 factor_csv_spec 规则0~4 + R1~R4）：
- **ENC** UTF-8 with BOM；**HDR** 9 列表头严格匹配；**COL** 每行严格 9 列（含逗号字段双引号包裹）
- **CAT/INT** 因子类别∈规范集合、是否参与因子交互∈{yes,no}；**BAD** 禁止合成/复合因子名（branch/seq/heads）
- **IVAL/ITYP/TOK** 区间因子（序列长度/B轴/GQA）因子取值完整性 + `区间名:值列表` 典型值覆盖 + 规范 token
- **R2** `D_equal_len`（存在 QK_D/V_D 时）/ **R3** `block_size` 字面量 / **SRC** 维度(no)标注典型值来源
- **CATR** dtype/shape 类别规则（非 Tensor→N/A；属性→dtype；Tensor→dtype+shape）
- **NEW**（`--profile qfa_mxfp8`）新特性取值存在（`mask_mode` 含 4；`QK_D/V_D` 含 512）

**门禁**：退出码≠0 不得进入步骤4（pairwise），须修复因子表后重跑。

## 步骤4：生成 pairwise.txt

**产出**：`{DESIGN_DIR}/L1_pairwise.txt` 和 `{DESIGN_DIR}/L0_pairwise.txt`（仅当L0_factor_definition.csv已生成时）

**规则**：
- 仅包含对应 `factor_definition.csv` 中标记为 `yes` 的因子
- `L1_pairwise.txt` 从 `L1_factor_definition.csv` 提取 yes 因子
- `L0_pairwise.txt` 从 `L0_factor_definition.csv` 提取 yes 因子（仅当L0_factor_definition.csv已生成时）
- 若未生成L0_factor_definition.csv，则 L0_22 复用 `L1_22_pairwise_result.csv`、L0_33 复用 `L1_33_pairwise_result.csv`，不单独生成 L0_pairwise.txt
- 格式参考 [pict_guide.md](references/pict_guide.md)
- **必须遵守**：参数定义部分所有值**不要带引号**；约束说明中**数值不带引号**，**字符串/布尔值带双引号**（详见 [pict_guide.md](references/pict_guide.md)）

**⚠️ 约束写入强制要求**：
- 文档中每个"一致性校验"和"特性交叉校验"单元格，必须至少对应一条 `IF...THEN...` 约束
- 匹配关系表的每一行，必须对应一条 `IF...THEN...` 约束
- 生成后必须执行 [constraint_extraction_checklist.md](references/constraint_extraction_checklist.md) 的自检清单

## 步骤5：使用PICT工具生成因子组合表

**工具路径**：`/home/pict/pict`

**执行命令**：
```bash
# L1组合（始终执行）
/home/pict/pict {DESIGN_DIR}/L1_pairwise.txt /o:2 > {DESIGN_DIR}/L1_22_pairwise_result.csv 2>{DESIGN_DIR}/L1_22_pict_warnings.log
/home/pict/pict {DESIGN_DIR}/L1_pairwise.txt /o:3 > {DESIGN_DIR}/L1_33_pairwise_result.csv 2>{DESIGN_DIR}/L1_33_pict_warnings.log

# L0组合（仅当L0_factor_definition.csv已生成时执行；2-way + 3-way 两套）
/home/pict/pict {DESIGN_DIR}/L0_pairwise.txt /o:2 > {DESIGN_DIR}/L0_22_pairwise_result.csv 2>{DESIGN_DIR}/L0_22_pict_warnings.log
/home/pict/pict {DESIGN_DIR}/L0_pairwise.txt /o:3 > {DESIGN_DIR}/L0_33_pairwise_result.csv 2>{DESIGN_DIR}/L0_33_pict_warnings.log
```

### 步骤5.1：可选的 L1 场景拆分（decode / prefill）（由算子配置决定是否启用）

**核心原则**：部分 FA 算子需要将 L1 用例按**场景**拆分为 decode（Q_S ≤ 16）和 prefill（Q_S > 16）两套独立用例集，以分别覆盖两种典型业务场景。该拆分为**可选能力**，由算子配置决定是否启用，**不强制 decode 占比目标**（各算子主场景不同）。

**启用条件**：当算子 FA_special_guide.md 或接口文档明确区分 decode/prefill 两种主场景时启用；否则不拆分，统一使用 L1_22/L1_33。**decode 与 prefill 都支持时默认都设计（不询问用户）**；仅当用户提示词显式限定单一场景时才只做其一。

**启用时生成方式**（拆分为独立的 pairwise 文件和 raw_cases 文件）：

```bash
# L1 decode 组合（Q_S 因子限制为 ≤16 的取值）
/home/pict/pict {DESIGN_DIR}/L1_decode_pairwise.txt /o:2 > {DESIGN_DIR}/L1_22_decode_pairwise_result.csv 2>{DESIGN_DIR}/L1_22_decode_pict_warnings.log
# L1 prefill 组合（Q_S 因子限制为 >16 的取值）
/home/pict/pict {DESIGN_DIR}/L1_prefill_pairwise.txt /o:2 > {DESIGN_DIR}/L1_22_pairwise_result.csv 2>{DESIGN_DIR}/L1_22_pict_warnings.log
# L1 33 全泛化组合（不区分场景，作为补充覆盖）
/home/pict/pict {DESIGN_DIR}/L1_pairwise.txt /o:3 > {DESIGN_DIR}/L1_33_pairwise_result.csv 2>{DESIGN_DIR}/L1_33_pict_warnings.log
```

**因子表差异**：
| 场景 | Q_S 因子取值 | 说明 |
|------|-------------|------|
| decode | `less4`, `less8`, `less16`（Q_S ≤ 16） | 模拟推理 decode 阶段，每步 Query 长度小 |
| prefill | `less1024`, `less4096`, `less8192`, ...（Q_S > 16） | 模拟预填充阶段，Query 长度大 |
| 33全泛化 | Q_S 全区间 | 不区分场景，3-way 组合补充覆盖 |

**产出文件**（启用拆分时）：
- `L1_{op}_22_decode_raw_cases.xlsx`（decode 场景用例）
- `L1_{op}_22_raw_cases.xlsx`（prefill 场景用例）
- `L1_{op}_33_raw_cases.xlsx`（全泛化补充用例）

> **注意**：decode/prefill 拆分仅影响 L1 用例生成。L0 用例不拆分场景。testcase_name 命名按《用例testcasename规范.txt》执行（以 Prefill/Decode 段标识场景），不因场景不同而改变命名前缀规则。

**无L0因子定义时**：L0_22 使用 `L1_22_pairwise_result.csv`、L0_33 使用 `L1_33_pairwise_result.csv`，共用 `L1_factor_definition.csv`

**警告处理**：详见 [pict_guide.md](references/pict_guide.md)

## 步骤6：生成原始用例表（构建脚本并执行）

**产出**：`L0_{op}_22_raw_cases.xlsx`、`L0_{op}_33_raw_cases.xlsx`、`L1_{op}_22_raw_cases.xlsx`、`L1_{op}_33_raw_cases.xlsx`（四份）

**⚠️ 强制要求**：必须分别读取对应的PICT结果文件，**分别生成L0和L1的raw_cases文件**。

**⚠️ testcase_name命名规则**（按《用例testcasename规范.txt》统一新格式，2026-11）：

`{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号`

- 用例级别段：L0用例为 `network_fuzz`，L1用例为 `L1_fuzz`
- 各段取值、Dtype简写表、生成示例代码见 [raw_cases_rules.md](references/raw_cases_rules.md) "⚠️ testcase_name 命名规范"章节
- 示例：`QFMLA_Decode_FP8e4m3_Qm1_network_fuzz_256_8_1_2_16384_128_128_BNSD_PABBND_000142`

### 6.1 生成方式

以 `{SKILL_DIR}/scripts/generate_raw_cases.py` 为样例，根据当前算子的 `factor_definition.csv` 和接口文档，**构建一份适配当前算子的 raw_cases 生成脚本**，然后执行该脚本生成原始用例。

**⚠️ 强制规则**：
- 必须以 `generate_raw_cases.py` 为样例参考，**禁止手动逐行实例化**，**禁止不写脚本直接生成CSV**
- 构建的脚本必须严格遵循 [raw_cases_rules.md](references/raw_cases_rules.md) 的所有规则
- 脚本逻辑必须覆盖以下6个阶段（详见6.2），不可省略任何阶段
- 当前算子的因子名称、因子取值、约束关系、Tensor列表可能与样例算子不同，脚本必须适配这些差异
- 脚本必须从 `FA_special_guide.md` 和 `factor_definition.csv` 动态读取配置，**禁止硬编码维度值**
- **L0 必须执行 operator_scope 硬约束**：当 `{DESIGN_DIR}/operator_scope.json` 存在时，生成脚本必须加载并逐行校验 `factors`（枚举∈allowed / 区间∈ranges），`new_feature_allowlist` 中的「因子→值」放行；输出前必须运行 `operator_scope_guard.py`（或等价逻辑），`scope_violations>0` 禁止产出 L0 用例

**脚本构建流程**：
1. 阅读 `generate_raw_cases.py` 样例脚本，理解6个阶段的完整逻辑
2. 阅读 [raw_cases_rules.md](references/raw_cases_rules.md)，掌握列顺序、维度选取、Tensor列格式、_value列、辅助因子过滤等强制规则
3. 读取当前算子的 `factor_definition.csv`，识别维度因子、属性因子、辅助因子、Tensor列表
4. 读取当前算子的接口文档，确认参数名、shape模板、dtype推导规则、可选Tensor存在性条件
5. 读取 `FA_special_guide.md`，获取泛化概率和各维度的典型值/泛化范围
6. 基于样例脚本，**适配当前算子的因子名称、关系因子、区间因子、Tensor列表、shape模板、dtype推导规则**，构建生成脚本
7. 执行脚本，生成 raw_cases CSV 文件

#### 阶段1：配置加载

从3个配置源读取数据，驱动后续所有逻辑：

| 配置源 | 解析函数 | 作用 |
|--------|---------|------|
| `FA_special_guide.md` | `parse_special_guide` | 解析典型值概率（40%/60%）和各维度的典型值列表+泛化范围 |
| `factor_definition.csv` | `parse_factor_definition` | 解析所有因子的类别、名称、取值、约束、shape模板、dtype |
| 区间典型值/泛化范围 | `parse_interval_typical` / `parse_interval_range` | 解析 `Q_S_interval` 等区间因子的典型值映射和泛化范围映射 |

**⚠️ 强制要求**：
- 必须先读取 `FA_special_guide.md` 获取泛化概率，不可硬编码
- 典型值和泛化范围必须从配置源动态提取，**禁止硬编码维度值**

#### 阶段2：因子分类与列顺序构建

从 `factor_definition.csv` 将因子按类别分组，并构建 raw_cases 的列顺序：

| 分组 | 来源 | 输出到raw_cases? |
|------|------|-----------------|
| 维度(no) | B,Q_N,KV_N,D,block_size,Q_S,KV_S | **维度轴值列** |
| 属性(yes) | mask_mode,layout_q等 | **从PICT直接读** |
| 属性(no) | win_left=-1等 | **填固定值** |
| 辅助因子 | Q_S_interval,seq_equal_len等 | **❌不输出**（规则1.0） |
| 输出Tensor | attn_out,softmax_lse | **shape/dtype/datarange三列** |
| 输入Tensor(必选+可选) | q,k,v,block_table等 | **三列+_value列(如有)** |

**列顺序**（必须严格遵循 `raw_cases_rules.md` 规则1）：
```
testcase_name → 维度轴 → Attr属性 → 输出Tensor → 输入Tensor
```

**⚠️ 强制规则**：
- 测试设计辅助因子（如 `q_seq_equal_len`、`kv_seq_equal_len`）**必须用于计算但不输出**（详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则1.0）
- 序列长度Tensor（含 `seqused`/`seqlens`/`cu_seqlens`）**必须额外生成 `{param}_value` 列**（详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则5.4）
- 每个Tensor的 `shape/dtype/datarange` 三列**必须连续排列**（详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则1.2）
- 输出Tensor列**排在输入Tensor列之前**

#### 阶段3：逐行实例化维度值

对PICT每一行，将抽象因子组合转为具体数值：

| 维度 | 选取逻辑 | 参考规则 |
|------|---------|---------|
| B | 由 `B_interval`（Bless16/Bless32/Bless128/Bless256）区间因子驱动：40%典型值 / 60%泛化范围 | `FA_special_guide.md` + 规则2.2 |
| KV_N | 由 `GQA_interval`（Gless16/Gmore16）区间因子驱动 | 规则2.2 |
| Q_N | 由 GQA 区间确定 KV_N 后，Q_N = M×KV_N（M≥2） | 规则2.5 |
| Q_S/KV_S | 由区间因子映射具体值，再由关系因子调整 | 规则2.4 + 规则12 |
| block_size | 仅PA模式时从典型值选取且保证 `%16==0`；非PA时填0 | 规则2.5 |
| D | 固定128 | 规则2.1 |

**维度关系因子约束体现**（规则12）：
- `Q_S_equal_KV_S` → KV_S = Q_S
- `Q_S_not_equal_KV_S` → 确保 Q_S ≠ KV_S（随机决定 Q_S>KV_S 或 Q_S<KV_S）
- `GQA_interval=Gless16` → G = Q_N/KV_N ≤ 16，Q_N = G×KV_N（保证 Q_N%KV_N==0）
- `GQA_interval=Gmore16` → G = Q_N/KV_N > 16，Q_N = G×KV_N（保证 Q_N%KV_N==0）

**⚠️ B-S 约束（所有 FA 算子通用，强制遵守）**：

当序列长度较大时，必须在 Q_S/KV_S 生成后、内存约束调整前限制 B 的取值：

```python
# 必须有严格顺序：先生成 Q_S/KV_S → 再约束 B → 再内存调整
if Q_S >= 65536 or KV_S >= 65536:
    B = max(1, min(B, 2))      # B ∈ [1, 2]
elif Q_S >= 8192 or KV_S >= 8192:
    B = max(1, min(B, 16))     # B ∈ [1, 16]
```

**⚠️ B 维度分布均匀性规则（强制规则，防止 B 坍塌到小值）**：

B-S 约束和内存降维会自然将 B 压向小值，导致大量用例集中在 B∈[1,16] 而高 B 档位（如 Bless64/Bless128）覆盖不足。为保障 B 在各档位间**分布均匀**，生成脚本必须采用以下机制：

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

**⚠️ 内存约束调整（强制规则，所有算子必须遵守）**：

脚本必须支持第4个可选参数 `max_memory_gb`，当传入时对每条用例执行内存估算，超限自动降维度：
- 估算范围：所有必选/可选（True时）/输出/可选输出（条件满足时）Tensor 的总内存
- 降维策略：优先降B → 再降Q_N/KV_N → 兜底B=1,最小头数
- 33用例（L1）**必须传入 `max_memory_gb`**，建议值 102.4GB
- 22用例（L0）通常可不传，或传入较大值
- 详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则9

#### 阶段4：序列长度值生成（每 batch 变长 + 多分布覆盖）

每个 Batch 的 S **可以不相同**，只需保证每 batch S ≤ 对应 Q_S/KV_S 列上限。按分布模式（equal/uniform/normal/robust/discrete，权重 30/25/20/15/10）加权随机生成每 batch 长度：

| Tensor | 等长（equal, 30%） | 不等长（uniform/normal/robust/discrete, 70%） | 参考规则 |
|--------|------|--------|---------|
| `seqused_q/kv` | `[Q_S]*B` 全等 | 按分布模式生成 B 个值，全部 ∈ [s_lo, Q_S/KV_S]，robust/discrete 必含上界 | 规则10.1.1/10.3 |
| `cu_seqlens_q/kv` | `[0, Q_S, 2×Q_S, ...]` (B+1长) | 累积和 `[0, s1, s1+s2, ...]` (B+1长) | 规则10.2 |
| `Q_T/KV_T` | `sum(seqused_q)` / `sum(seqused_kv)` | 同上 | 规则11 |

**分布模式说明**（规则10.1.1，覆盖随机值/正态/鲁棒性/离散等数据分布特点）：
- `equal` 等长 30%：全 batch 取上限（保留传统形态）
- `uniform` 随机值/均匀分布 25%：`[s_lo, S_max]` 区间 randint
- `normal` 正态分布 20%：gauss 截断到 `[s_lo, S_max]`（中心聚集）
- `robust` 鲁棒性分布 15%：边界值池混排（上界/上界±1/下界/块对齐值），必含上下界
- `discrete` 离散分布 10%：{2^k, sbs 倍数, S_max} 离散点采样，必含上界

**⚠️ 强制规则**：
- `Q_T/KV_T` **必须从 `cu_seqlens` 的最后一个值推导**（= Σ batch_lens），而非直接用 `B×S`（规则11）
- 生成顺序：先生成 `seqused/cu_seqlens` → 再推导 `Q_T/KV_T` → 再构建TND模式shape
- **B 轴对齐**：seqused_kv_value 必须 B 个元素、cu_seqlens_q_value 必须 B+1 个元素（禁止截断）；cu 首元素=0/非递减/末值=T1（规则10.3.1）
- **每 batch KV ≥ Q**（attention 语义 S2 覆盖 S1），且 ≤ KV_S 硬上限；Q_S 列上限 > KV_S 列时 Q 实际上限钳到 kv_s
- **变长行占比 ≥ 40% 且分布模式 ≥ 3 种**：生成后断言；分布模式写入 `custorm_info`（`dist=<q>/<kv>`）便于追溯
- **xlsx 单元格上限**：B 轴极大导致 `_value` 超 32767 字符时降 batch 数同源重算全部 B 相关量，禁止只截断字符串

#### 阶段5：Tensor Shape/Dtype/Datarange 计算

**输出Tensor**（规则7）：
- `attn_out`：根据 `layout_out` 选shape模板，dtype跟随 `tensor_dtype`
- `softmax_lse`：根据 `return_softmax_lse` 和 `layout_q` 推导shape，dtype 固定 FLOAT32（表格全称，见规则14.1）
- 可选输出Tensor：根据约束说明列的条件表达式判断是否填充

**输入Tensor**：
- `q`：根据 `layout_q` 计算shape（BNSD→`[B,Q_N,Q_S,D]`，TND→`[Q_T,Q_N,D]`）
- `k/v`：根据 `layout_kv` 计算（PA模式用 `num_blocks = Σceil(s/block_size)`，规则13）
- `block_table`：`[B, max_num_blocks_per_seq]`，dtype=INT32
- `cu_seqlens_q/kv`：`[B+1]`，额外生成 `_value` 列
- `seqused_q/kv`：`[B]`，额外生成 `_value` 列
- `attn_mask`：固定 `[2048,2048]`，dtype=INT8
- `metadata`（运行时动态 Tensor，所有算子统一）：`metadata_shape` 一律填 `-1,1`（第 1 维动态长度占位、第 2 维=1，实际长度由 npu_quant_block_sparse_attn_metadata 在设备运行时生成），**禁止 `(metadata_size)` 括号标识**；dtype/datarange 照常填（INT32 / `0,100` 等）
- 不传入的可选Tensor：三列均填空字符串 `""`

**Dtype推导**（规则4.1）：
- 必选Tensor（q/k/v）：跟随 `tensor_dtype` 因子值
- 可选Tensor：从 `factor_definition.csv` dtype列或约束说明推导
- 可选Tensor不传入时：填空字符串 `""`

**Datarange推导**（规则4.2）：
- **禁止固定单值映射**（如 FLOAT16 全表 `[-1,1]`、INT32 全表 `[0,100]`）——这会使 datarange 维度覆盖度退化为 1
- 必须按 [data_range_rules.md](references/data_range_rules.md) 的 `GetDataRange(dtype)` 频率加权列表选取：
  - **L0/L1 均从常用范围列表按频率随机选取**（L0 用例少，单值会浪费冒烟覆盖；高频范围会被自然多选，无需强制单值）
  - 长度/计数语义 Tensor（cu_seqlens/seqused/sparse_seq_len）按语义动态上界（如 `[0, max_Kb]`/`[0, KV_S]`）
  - 索引类 INT Tensor（sparse_indices/block_table）用 int32_idx 条目（`[0,1]` 高频）
  - dtype 归一化：FLOAT8_E4M3FN→fp8_e4m3fn、FLOAT8_E8M0→fp8_e8m0 等，查表失败必须报错，禁止回退常量
- 典型参考（高频范围，非固定值）：FP16/BF16/FP32→`[-1,1]`/`[0.01,1]`/`[-0.01,0.01]`；FP8_E4M3FN→`[-1,1]` 等 35 种区间；E8M0(UE8M0 无符号纯指数，256 编码全正 2 的幂，无 0/Inf/NaN/负值)→`[0.5,2]`/`[0.25,4]`，边界 2^128/2^-127；INT32索引→`[0,1]`；UINT8 mask→`[0,1]`

**PA模式 num_blocks 计算**（规则13）：
- `num_blocks = Σ ceil(batch_i_seq_len / block_size)`，先分batch计算再累加
- 数据来源优先级：seqused > cu_seqlens差分 > 默认等长

#### 阶段6：输出与复制

- 写入 `L0_{op}_22_raw_cases.xlsx` 或 `L1_{op}_{suffix}_raw_cases.xlsx`（openpyxl, 仅 xlsx 单一交付, 见规则14.2）
- testcase_name格式：按《用例testcasename规范.txt》生成 `{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号`
（无副本：raw_cases 即最终交付，不再复制为 *_functional.csv）

### 6.2 生成流程（6个阶段）

构建的脚本必须覆盖以下6个阶段：

**样例脚本路径**：`{SKILL_DIR}/scripts/generate_raw_cases.py`

构建完成后，执行生成的脚本：

```bash
# 生成L0 22 raw_cases（使用L0因子定义和L0 22 PICT结果）
python3 {脚本} {op} L0_22_pairwise_result.csv {BASE_DIR} 99999 L0_factor_definition.csv

# 生成L0 33 raw_cases（L0 3-way 泛化，带内存约束）
python3 {脚本} {op} L0_33_pairwise_result.csv {BASE_DIR} 102.4 L0_factor_definition.csv

# 生成L1 22 raw_cases（使用L1因子定义和L1 PICT结果）
python3 {脚本} {op} L1_22_pairwise_result.csv {BASE_DIR} 99999 L1_factor_definition.csv

# 生成L1 33 raw_cases（带内存约束）
python3 {脚本} {op} L1_33_pairwise_result.csv {BASE_DIR} 102.4 L1_factor_definition.csv
```

**无L0因子定义时**：L0用例使用L1因子定义和L1 PICT结果：
```bash
python3 {脚本} {op} L1_22_pairwise_result.csv {BASE_DIR} 99999 L1_factor_definition.csv
python3 {脚本} {op} L1_33_pairwise_result.csv {BASE_DIR} 102.4 L1_factor_definition.csv
```

**参数说明**：

| 参数 | 说明 | 示例 |
|------|------|------|
| operator_name | 算子名称 | `npu_flash_attn` |
| pict_file | PICT结果文件名（含L0/L1前缀） | `L0_22_pairwise_result.csv` |
| base_dir | 测试设计根目录 | `./inputs` |
| max_memory_gb | 可选，总tensor内存上限(GB) | `102.4` |
| factor_csv_file | 可选，因子定义文件名 | `L0_factor_definition.csv` |

**⚠️ 重要说明**：
- `tensor_dtype` 因子用于推导各 Tensor 的 dtype，但**不输出到 raw_cases 列中**
- 各 Tensor 的 dtype 直接填充具体值（如 `q_dtype=FLOAT16`），不引用 `tensor_dtype` 列
- 详细规则见 [raw_cases_rules.md](references/raw_cases_rules.md)

### 6.3 生成后验证清单（必须执行）

生成 raw_cases 后，必须逐项核对 [raw_cases_rules.md](references/raw_cases_rules.md) 末尾的验证清单，确认：

| 验证项 | 判定标准 |
|--------|---------|
| 文件存在 | `testcases/` 下**4 个** raw_cases 文件（L0_22/L0_33/L1_22/L1_33）全部存在；`design/` 文件与步骤3.5触发条件一致（L0触发时含 **L0 五件套**：L0_factor_definition/L0_pairwise/L0_22_pairwise_result/L0_33_pairwise_result/L0_22·L0_33 pict_warnings；完成步骤0选择时含operator_selection.json） |
| 文件命名 | 所有文件以 `L0_` 或 `L1_` 前缀命名，无无前缀的旧命名文件 |
| testcase_name格式 | 按《用例testcasename规范.txt》格式 `{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别(network_fuzz/L1_fuzz)+7个维度值+layoutQ+layoutKv+高阶特性+编号` |
| CSV编码 | 所有 CSV 文件使用 `utf-8-sig` 编码 |
| 无True/False列 | 输入Tensor参数都拆分为 shape/dtype/datarange 三列，输出Tensor仅 shape/dtype 两列 |
| Tensor列连续 | 输入Tensor的shape/dtype/datarange连续，输出Tensor的shape/dtype连续 |
| _value列正确 | 序列长度Tensor有 `_value` 列，紧跟在 datarange 列之后 |
| 辅助因子过滤 | raw_cases 中不存在辅助因子列（如 `q_seq_equal_len`） |
| 维度因子完整 | 维度轴值列与 factor_definition.csv 中"维度"类别no因子完全一致 |
| dtype为具体值 | q_dtype/k_dtype等为实际支持的全称类型具体值 FLOAT8_E4M3FN/BFLOAT16/FLOAT32 等（规则14.1） |
| 输出Tensor在前 | 输出Tensor列排在输入Tensor列之前 |
| 内存约束生效 | 33用例传入max_memory_gb后，调整统计被打印；调整后用例的估算内存≤阈值（5%误差） |

**⚠️ 维度语义准确度校验（必须执行，最高频错误来源）**：

除格式校验外，必须对维度值和关键属性的**语义正确性**做校验。核心检查项（详见 [raw_cases_rules.md](references/raw_cases_rules.md) 生成后验证清单"维度语义准确度校验"小节）：

| 校验项 | 判定标准 |
|--------|---------|
| GQA头数倍数 | `Q_N == G × KV_N`（G 由 GQA_interval 决定）；`Q_N % KV_N == 0`；Q_N≤256；Q_N/KV_N≤64 |
| B-S约束 | Q_S或KV_S≥64K → B≤2；≥8K → B≤16 |
| max_seqlen取值 | 必须为**具体数值**（-1或正整数），**严禁列表字符串**（如`-1,128,1024,4096`）；MxFP8下max_seqlen_q≥0 |
| 维度列无列表字符串 | 所有维度轴值列（B/Q_N/KV_N/D/Q_S/KV_S）为单个具体值，**严禁逗号分隔列表** |
| 量化模式约束 | D与quant_mode匹配；D=72不支持PA_NZ；HIF8 layout三者相同且不支持PA |
| PA完整性 | PA时block_table/seqused_kv必须存在，非PA时block_table必须为空 |
| **Batch轴对齐（2026-10新增）** | `seqused_kv_value` 元素数==B、值∈[1,KV_S]；`cu_seqlens_q_value` 元素数==B+1、首元素0、非递减、末值==T1==Σbatch_lens；差分∈[1,Q_S]；每batch KV≥Q；TND→cu必传/BSND/BNSD→cu必空；`_value`列≤32000字符；blocknum==Σceil(batch_kv/pa_bs) |
| **变长分布覆盖（2026-10新增）** | 变长行占比≥40%；分布模式≥3种（equal/uniform/normal/robust/discrete，`custorm_info` 的 `dist=` 标注统计） |

**⚠️ 列表字符串残留是最常见错误**：生成脚本对属性因子（如 `max_seqlen_q`）直接取 `typical` 列时，若 typical 为逗号分隔列表（如 `-1,128,1024,4096`），整串会被误写入 raw_cases。必须确保：
1. 属性因子 typical 填**单个值**或脚本内**按语义计算**（如 max_seqlen_q 按 quant_mode 取 Q_S 或 -1）
2. 生成后校验每列 `',' in value` 是否命中

（步骤7/8 已删除：本 skill 不做 TTK/ACLNN Fuzz 框架格式转换，产物止步于 raw_cases.xlsx，与测试框架解耦。若需框架格式，由下游使用者基于 raw_cases 自行转换。）

---

## 使用方式

```bash
skill fused-op-test-design operator_name=faxxx input_doc=inputs/faxxx/npu_flash_attn.md
```

**执行流程**：
0. **步骤0：逐层选择算子类别信息**（算子→大类/算子组→场景[→值集]），推荐值与用户输入落盘 `design/operator_selection.json`（详见 [operator_specs_guide.md](references/operator_specs_guide.md)）
1. 读取算子接口文档，执行文档清洗生成 `01_parameter_description.md`（若已是清洗后文档则跳过）
2. 提取参数因子与约束
3. 生成 `L1_factor_definition.csv`
4. 按步骤3.5触发条件生成 `L0_factor_definition.csv`（优先步骤0选择结果推荐值；回退 FA_special_guide.md L0因子表规则；皆无则不生成）
5. 生成 `L1_pairwise.txt` 和 `L0_pairwise.txt`（仅当L0因子定义已生成时）
6. 使用 PICT 生成 `L1_22/L1_33/L0_22/L0_33_pairwise_result.csv`
7. 构建适配当前算子的生成脚本，分别执行生成 **四份** raw_cases：`L0_{op}_22_raw_cases.xlsx`、`L0_{op}_33_raw_cases.xlsx`、`L1_{op}_22_raw_cases.xlsx`、`L1_{op}_33_raw_cases.xlsx`（最终产物，无后续转换步骤）

---

## 注意事项

1. **必须先阅读指南**：[factor_extraction_guide.md](references/factor_extraction_guide.md)
2. **约束提取前必读**：[constraint_extraction_checklist.md](references/constraint_extraction_checklist.md)
3. **CSV规范必读**：[factor_csv_spec.md](references/factor_csv_spec.md) —— 生成 factor_definition.csv 前必须完整阅读，掌握典型值提取规则、泛化范围提取规则、CSV格式强制规则。
4. **典型值与泛化范围提取强制要求**：
   - 必须先读取算子 special guide（如 `FA_special_guide.md`）
   - 从"典型值"表格提取 B（含 B轴长度区间 Bless16/Bless32/Bless128/Bless256）、N、D、GQA区间（Gless16/Gmore16）、区间因子等所有典型值 → 写入"典型值"列
   - 从"泛化范围"列提取各区间因子的泛化范围（如 `[2,16)`, `[17,1024)`）→ **直接写入"泛化范围"列**
   - **禁止从参考文档示例中复制典型值或随意填写泛化范围**
   - 若算子无 special guide，从接口文档提取并注明来源
5. **先生成CSV再生成pairwise.txt**：先生成 `L1_factor_definition.csv`，再生成 `L1_pairwise.txt`
6. **PICT格式规范**：参数定义无引号；约束中数值无引号，字符串/布尔值有双引号（见 [pict_guide.md](references/pict_guide.md)）
7. **典型值规则**：
   - yes 因子（普通枚举/属性）：典型值填 `N/A`
   - yes 因子（维度区间）：典型值以 `区间名:值列表` 格式写入，如 `"less16:2,3,less1024:256,320..."`
   - no 维度因子若有对应区间因子：填 `参考区间因子`
   - no 维度因子若无区间因子：填从 special_guide 提取的具体数值
8. **CSV 格式**：含逗号的字段必须用双引号包裹，每行严格 9 列（7 基础列 + dtype + shape）
9. **生成后必做校验**：执行列数校验脚本确认每行 9 列，并运行 `validate_factor_definition.py` 且退出码 0（见步骤3.6；以 factor_csv_spec.md 规则4 为准）
10. **原始用例表**：L0 与 L1 各 2 份共 **4 份** raw_cases 文件**必须都生成并输出到 testcases/ 目录**，不可遗漏，命名格式为 `L0_{op}_22_raw_cases.xlsx`、`L0_{op}_33_raw_cases.xlsx`、`L1_{op}_22_raw_cases.xlsx`、`L1_{op}_33_raw_cases.xlsx`
11. **约束完整性自检**：生成 pairwise.txt 后，必须执行 constraint_extraction_checklist.md 的自检清单，确认所有约束已提取
12. **⚠️ 原始用例表生成方式**：步骤6必须以 `generate_raw_cases.py` 为样例，构建适配当前算子的生成脚本并执行，**禁止手动逐行实例化**，**禁止不写脚本直接生成CSV**。不同算子的因子名称、Tensor列表、shape模板等可能不同，脚本必须适配这些差异
13. **⚠️ 维度轴值列提取强制规则**：`factor_definition.csv` 中所有**因子类别="维度"**且**是否参与因子交互=no**的因子，都必须作为维度轴值列输出到 raw_cases，包括基础维度（B/S/N/D）和特定模式维度（block_size/num_blocks 等）（详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则2）
14. **⚠️ Tensor 列格式强制规则**：raw_cases 中**输入** Tensor 参数必须拆分为 `{param}_shape`、`{param}_dtype`、`{param}_datarange` 三列，**输出** Tensor 参数拆分为 `{param}_shape`、`{param}_dtype` 两列（**输出Tensor无 `_datarange` 列**，冗余），**禁止直接使用 True/False 填充**。可选 Tensor 不传入时其各列均填空字符串 `""`，**禁止填 None/null 字面量**（详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则1.1）
14.1. **⚠️ 表格格式六项强制规则**：①不传参列空白（禁 None/null）②`_value` 列展开（禁 `[x]*n` 简写）③dtype 全称（实际支持类型 FLOAT8_E4M3FN/FLOAT8_E8M0/BFLOAT16/FLOAT16/FLOAT32/INT32/UINT8，禁止缩写简写，简写仅允许在 testcase_name）④shape 逗号分隔整数、允许 `-1` 动态维占位（**所有算子 `metadata_shape` 一律填 `-1,1`**，禁 `(metadata_size)` 括号标识；防 `20482048` 粘连）⑤datarange（输入Tensor）`lo,hi` 数值对无方括号（防 `101000` 粘连），**输出Tensor无 datarange 列**⑥CSV 写后 round-trip 引号校验。生成脚本必须内置 `validate_table_format()` 六项校验，任一违例 FAIL 终止（详见 [raw_cases_rules.md](references/raw_cases_rules.md) "表格格式强制规则"章节）
14.2. **⚠️ raw_cases 仅 xlsx 交付（单一格式）**：raw_cases **只输出 `.xlsx`，不再输出 CSV**（如 `L0_{op}_22_raw_cases.xlsx`）。用 openpyxl 写出，每个单元格为原子字符串值（含逗号的 shape/datarange/展开 value 在 xlsx 中天然不粘连，Excel 打开即正确）。xlsx 写后必须重读逐行逐列比对（xlsx round-trip），失配即 FAIL。脚本对 raw_cases 的读回逻辑（如 L0 去重签名）也必须读 xlsx
15. **⚠️ 序列长度 Tensor 的 _value 列**：名称包含 `seqused`/`seqlens`/`cu_seqlens`/`actualseqlen` 的 Tensor，必须额外生成 `{param}_value` 列，填入符合约束的具体序列长度值（详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则5.4）
15.1. **⚠️ Batch 轴变长与对齐（2026-10新增）**：每个 Batch 的 S 可不相同（仅约束每 batch S ≤ 对应 Q_S/KV_S 列上限），按 5 种分布模式（equal/uniform/normal/robust/discrete，权重 30/25/20/15/10）加权生成；`_value` 列元素数必须与 Batch 轴精确对齐（seqused=B、cu_seqlens=B+1，禁止 B>64 截断），cu 首元素=0/非递减/末值=T1=Σbatch_lens；每 batch KV≥Q 且≤KV_S 硬上限；变长行占比≥40%、分布模式≥3 种（生成后断言，`dist=` 标注写入 custorm_info）；xlsx 单元格 32767 字符超限时降 batch 数同源重算（详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则10.1.1/10.3.1）
16. **⚠️ 辅助因子过滤规则**：测试设计辅助因子（如 `q_seq_equal_len`、`kv_seq_equal_len`）必须用于计算但不输出到 raw_cases（详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则1.0）
17. **⚠️ 输出路径强制规则**：raw_cases 文件**必须输出到 `testcases/` 目录**，不可只放在 `design/` 目录。所有文件必须以 `L0_` 或 `L1_` 前缀命名。生成完成后必须验证 testcases 目录下 **4 个** raw_cases 文件（L0_22/L0_33/L1_22/L1_33）全部存在
18. **⚠️ 生成后验证清单**：生成 raw_cases 后必须执行 [raw_cases_rules.md](references/raw_cases_rules.md) 末尾的验证清单，确认文件输出、Tensor 列格式、列顺序全部正确
19. **⚠️ 禁止框架绑定转换**：raw_cases 是本 skill 的最终产物，**禁止**调用 `convert_to_aclnn.py`/`format_conversionpy_ttktoaclnn.py` 等脚本生成 TTK CSV / ACLNN Fuzz Excel / *_functional.csv 副本——与测试框架解耦，框架适配由下游使用者自行完成
20. **⚠️ 副本文件禁止**：raw_cases 文件不做任何复制副本（如 `L0_{op}_l0_functional.csv` 是历史冗余约定，已废除），`testcases/` 目录只保留 4 个 raw_cases 文件（L0_22/L0_33/L1_22/L1_33）
21. **⚠️ 内存约束检查强制规则（所有算子必须遵守）**：raw_cases 生成脚本必须包含 `estimate_memory_gb` 和 `adjust_dims_for_memory` 函数，支持第4个可选参数 `max_memory_gb`。33用例（L1）执行时**必须传入 `max_memory_gb`**（建议102.4GB），22用例可不传或传入较大值。超限自动降维：优先降B → 再降Q_N/KV_N → 兜底B=1,最小头数。详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则9
22. **⚠️ FA_special_guide.md 算子特殊规则处理原则**：维度取值范围**优先从 factor_definition.csv 读取**。仅当 FA_special_guide.md 的"算子特殊规则"章节存在当前算子的"生成原始用例"子规则时，才在脚本中实现该约束逻辑作为覆盖。脚本构建时由编写者阅读规则并直接写成代码逻辑，**禁止运行时正则解析 FA_special_guide.md 的特殊规则**
23. **⚠️ L0因子定义CSV规则（L0来源优先级 + 双值集 70/30）**：生成 L1_factor_definition.csv 后，按以下优先级生成 `L0_factor_definition.csv`：
    - **优先**：步骤0已完成算子类别选择（**第1层算子唯一；后续层支持单选/多选**）→ 基于所选场景的**双值集**（`典型网络` + `网络泛化`；MlaProlog/Mlaprolog_dsl 为"网络shape"/"网络泛化"；DSA/QBSA/KDA 为场景直值）生成，按 guide §4.1 的 **70/30** 规则：`因子取值` = 典型 ∪ 泛化独有（范围型为典型档位 ∪ 泛化独有档位），`典型值` 列 = **70% 池**，`泛化范围` 列 = **30% 池**（泛化独有为空时与典型一致，即 100% 典型）；多场景按 `selected_scenarios` 算术平均合并权重
    - **回退**：未完成选择或算子不在JSON中，但 FA_special_guide.md 中当前算子有"L0因子表规则"子章节 → 按L0因子表规则生成
    - **都不满足**：不生成，L0用例使用L1因子定义和L1的22组合
    
    L0_factor_definition.csv 与 L1_factor_definition.csv 格式相同，仅修改被覆盖因子行的"因子取值"、"典型值"、"泛化范围"三列（约束说明列可追加约束类值）；未被覆盖的**属性因子保持 L1 原值**，**维度因子固定 L1 典型值不泛化**

    **L0 双产出（强制）**：同一份 `L0_factor_definition.csv` 必须同时驱动 **L0_22（PICT /o:2）** 与 **L0_33（PICT /o:3 泛化）** 两套用例；回退 `l1_shared` 时 L0_22 复用 L1_22、L0_33 复用 L1_33
24. **⚠️ L0/L1统一命名规则（强制，适用于所有算子）**：
    - 所有设计产物（design目录）和用例文件（testcases目录）必须以 `L0_` 或 `L1_` 前缀命名
    - `factor_definition.csv` → `L1_factor_definition.csv`；L0版本为 `L0_factor_definition.csv`
    - `pairwise.txt` → `L0_pairwise.txt` 和 `L1_pairwise.txt`
    - PICT结果 → `L0_22/L0_33/L1_22/L1_33_pairwise_result.csv`
    - raw_cases → `L0_{op}_22/L0_{op}_33/L1_{op}_22/L1_{op}_33_raw_cases.xlsx`
    - raw_cases → 上述**四份**为唯一最终产物，无 ttk/aclnn_fuzz/functional 转换副本
    - testcase_name → 按《用例testcasename规范.txt》格式 `{算子名简写}+(Prefill/Decode)+KV_Dtype+quantmode+用例级别+B+QN+kvN+QS+KVS+QKd+Vd+layoutQ+layoutKv+高阶特性+编号`
    - 禁止使用无前缀的旧命名（如 `factor_definition.csv`、`22_raw_cases.xlsx`）
25. **⚠️ 2^31 张量元素数约束强制规则（所有算子必须遵守，2026-09新增）**：raw_cases 生成脚本**必须包含 `max_tensor_elements` 和 `adjust_dims_for_tensor_limit` 函数**，确保任一 tensor 的 shape 元素数乘积不超过 2^31（2,147,483,648），防止运行时 32 位有符号整数溢出。必须在 B-S 约束和内存约束调整之后、序列长度值生成之前调用。`generate_raw_cases.py` 示例脚本已包含该约束，算子适配脚本只需保留调用点。详见 [raw_cases_rules.md](references/raw_cases_rules.md) 规则9.5。
26. **⚠️ Q_S ≤ KV_S 约束强制规则（所有算子必须遵守，2026-09新增）**：算子若同时存在 Q_S 和 KV_S 维度，则用例生成时必须保证 **Q_S ≤ KV_S**。equal 场景自然满足（Q_S = KV_S）；not_equal 场景强制 Q_S < KV_S（仅允许 KV_S 大于 Q_S，不允许 Q_S 大于 KV_S）。生成脚本的 `get_kv_s` 函数与校验脚本的校验项8已实现该约束，算子适配脚本必须保留。
27. **⚠️ 算子类别选择仅影响L0（2026-10新增）**：步骤0选择结果与 operator_specs.json 推荐值**只用于 L0 因子定义**（及步骤5.1场景拆分参考）；L1 因子定义、L1 pairwise、L1 raw_cases 的生成流程与数据来源**完全不变**（仍按步骤1~6与 FA_special_guide.md 执行）。推荐值解析、值语法、双值集采样、JSON键→因子映射必须遵循 [operator_specs_guide.md](references/operator_specs_guide.md)，禁止将 JSON 原文整串写入因子取值列。
28. **⚠️ L0多场景合并与双值集采样（2026-11更新，强制）**：步骤0**第1层算子唯一；后续层支持单选/多选**；**值集（典型网络/网络泛化）不参与交互**，两套值集都参与 L0——**典型网络 70% + 网络泛化独有 30%**（guide §4.1）；多场景按 `selected_scenarios` 算术平均合并权重；L0 泛化采样**仅限网络泛化范围**（泛化封闭性），raw_cases 生成 `typical_prob=0.7` 且必须从 `L0_factor_definition.csv` 读取，禁止回读 FA_special_guide.md 的 L1 泛化范围。**L0 同时产出 L0_22（2-way）与 L0_33（3-way 泛化）两套用例**。
29. **⚠️ 场景不适用与强冲突处理（2026-10新增，强制）**：① **场景不适用**——JSON场景中"不支持的X"是**场景级排除声明，不是冲突**：L0用例不取X（即使算子文档支持X），L1仍按文档全域覆盖；该声明不得反向推断算子支持性（如JSON"sparse mode不支持0"仅表示该L0场景不使用0，不代表算子不支持0）。② **强冲突**——JSON**推荐值不在算子文档支持域内**（文档不支持的值被推荐）时，**以文档为准**：L0取文档支持域（文档域内选取可参考JSON推荐语义就近原则，必要时向用户确认）。JSON推荐值为文档域子集（推荐收窄）非冲突，按推荐值处理。详见 [operator_specs_guide.md](references/operator_specs_guide.md) 第0/4节。
30. **⚠️ JSON范围拆分（2026-10新增，强制）**：范围型推荐值按skill原生区间体系**完整拆分覆盖**：标准区间不足时按同一命名与边界倍增规律扩展区间（序列长度 less256K `[131073,262144]`/less512K/less1M…，B轴 Bless512/Bless1024…），直至覆盖JSON范围；其他参数同理按各自skill原生取值体系拆分；扩展区间典型值按 lo/中值/hi 构造并标注来源。详见 [operator_specs_guide.md](references/operator_specs_guide.md) 第0/4节。
31. **⚠️ 双值集 70/30 采样（2026-11新增，强制）**：场景同时存在典型网络与网络泛化时，按 guide §4.1 的四种形态（离散/离散+范围/范围+范围/混合）执行；**禁止只取典型网络、也禁止 100% 泛化**；泛化独有为空时 100% 取典型；多场景合并按算术平均归一。典型范围必须是网络泛化范围的子集（不满足时按并集处理并记录）。
32. **⚠️ 严格 JSON 取值与单值集规则（2026-11 修订，强制）**：① 范围+步长推荐值**必须按步长全枚举**（如 `512~2048(128步长)` → 13 值），**禁止只取端点/中点代表值**；② **单值集（DSA/QBSA/KDA 场景直值）→ 100% 取 JSON 推荐值**，**不引入文档域补集**；③ 30% 池**仅**来自 JSON「网络泛化」列：`30% = 网络泛化域 − (网络泛化域 ∩ 典型网络域)`；无网络泛化列 → 30% 池为空（100% 典型）。详见 guide §4.1/§4.2。
33. **⚠️ 提示词分类优先 / decode-prefill 不区分（2026-11 新增，强制）**：① 调用方提示词已给出算子类别（如「该算子属于 QFA」「DSA/LI算子」「只做 prefill」）→ **直接采用，禁止再逐层提问**；② 大类/算子组/场景层**默认全选**该算子支持的场景；**decode 与 prefill 不单独确认**，算子同时支持时默认都设计；③ 仅当提示词未给分类且无法从算子名唯一映射时才交互，或提示词显式限定子集时收窄。
34. **⚠️ operator_scope 硬约束与新增特性放行（2026-12 新增，强制）**：`l0_source=operator_specs` 时必须由步骤0产出 `operator_scope.json`，并将该算子所选场景的 operator_specs 范围作为 **L0 生成器逐行硬约束**（枚举∈allowed / 区间∈ranges）；越界行必须重采样/修复，最终 `scope_violations=0`。**新增特性放行**：`user_inputs.feature_requirements` 中显式指定、且不在 operator_specs 范围内的因子值写入 `new_feature_allowlist`，生成器仅对该「因子→值」放行；禁止扩散到同因子其他值或其他因子。`l0_source != operator_specs` 时不施加该硬约束；L1 仍按文档全域，不受约束。校验脚本 `scripts/operator_scope_guard.py`，详见 operator_specs_guide.md §6.1。
35. **⚠️ 因子表填写全局规则（2026-12 新增，适用于所有算子）**：
    - **R1 operator_specs 显式值只回填典型值**：operator_specs 给出的显式值（如 `3`、`128\n256`、`tnd`）只写入 `典型值` 列；**不得改写 `因子取值` 的规范写法/token**（不得把 `TND,BNSD` 改成 `tnd,bnsd`、把区间名改成数值、把 `Gless16` 改成具体 G 等）。L0 允许域由 `operator_scope.json` + `new_feature_allowlist` 约束，不靠改写因子取值实现。
    - **R2 D 轴等长关系因子**：存在 QK_D 与 V_D 时新增 `D_equal_len`（维度关系，yes），取值固定 `等长,不等长`，表示 Q/K 的 D 与 V 的 D 是否相等；等长→V_D=QK_D，不等长→V_D≠QK_D（仅文档允许的非对称组合，如 192/128）。
    - **R3 block_size/topK 占位写法**：`block_size` / `topK` 因子的 `因子取值` 直接填字面量 `block_size` / `topK`；具体典型值与范围写 `典型值` / `泛化范围`；交互标记 no，生成器按典型值循环/按范围采样。
    - **R4 operator_specs 取值形态与 L0 采样**：只有显式值 → 典型值=显式值、**100% 取典型**；只有范围 → 泛化范围=该范围、典型值取范围内代表值、**70% 典型 + 30% 范围**；既有显式值又有范围 → 分别回填典型值/泛化范围、**70% 典型 + 30% 范围**。显式值与范围不得互换；典型值必须在泛化范围内。详见 `factor_csv_spec.md`「新增全局填写规则」与 `operator_specs_guide.md` §4.1.1。

---

## 参考文档

| 文档 | 说明 |
|------|------|
| [parameter-cleaning-guide.md](references/parameter-cleaning-guide.md) | 参数说明内容清洗指南（aclnn/REG_OP/torchapi 三类接口清洗步骤）（⚠️ 步骤1必读） |
| [factor_extraction_guide.md](references/factor_extraction_guide.md) | 通用算子测试因子提取完整指南（⚠️ 必读） |
| [constraint_extraction_checklist.md](references/constraint_extraction_checklist.md) | **约束说明提取强制流程**（⚠️ 必读，最高频错误来源） |
| [FA_special_guide.md](references/FA_special_guide.md) | FA算子关键因子参考（序列长度/B轴长度/GQA区间） |
| [operator_specs_guide.md](references/operator_specs_guide.md) | 算子类别规格使用指南（operator_specs.json 结构、步骤0逐层选择流程、推荐值解析与L0因子映射）（⚠️ 步骤0/3.5必读） |
| [factor_csv_spec.md](references/factor_csv_spec.md) | 因子定义CSV规范 |
| [pict_guide.md](references/pict_guide.md) | PICT工具完整指南 |
| [raw_cases_rules.md](references/raw_cases_rules.md) | 原始用例表生成规则 |
| [用例生成.md](references/用例生成.md) | TTK CSV用例格式规范（ACLNN/Kernel/E2E） |
| [data_range_rules.md](references/data_range_rules.md) | Datarange数据取值范围规范（各dtype的datarange列表与边界值） |
