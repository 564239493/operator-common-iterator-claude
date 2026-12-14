# 算子类别规格（operator_specs.json）使用指南

> **用途**：本指南定义 `operator_specs.json` 的层级结构、**步骤0算子类别信息逐层选择流程**、**推荐值解析规则**、**JSON键→因子映射表**，以及 **L0_factor_definition.csv 的生成规则**。
>
> **核心原则**：算子类别选择结果**仅驱动 L0 因子定义**（步骤3.5）；**L1 因子定义、L1 pairwise、L1 raw_cases 的生成流程与数据来源完全不变**（仍按步骤1~4与 FA_special_guide.md 执行）。

## 0. 核心规则速览

| 规则项 | 内容 |
|--------|------|
| **推荐值定义（FIA/FA/QFA/MQFA/FMLA/QFMLA）** | 所选场景下各因子的 **"典型网络"（70% 权重）** 与 **"网络泛化"（30% 权重，取泛化独有部分）** 双值集 |
| **推荐值定义（MlaProlog/Mlaprolog_dsl）** | 所选场景下各因子的 **"网络shape"（70%）** 与 **"网络泛化"（30%，泛化独有）** |
| **推荐值定义（DSA/QBSA/KDA）** | 无双值集时**场景直值**即推荐值；KDA 的 Decode 场景含典型网络/网络泛化双值集，按 70/30 |
| **选择层数与多选** | **提示词已给分类 → 直接采用，不逐层提问**；否则第1层算子**唯一（单选）**、第2层起（大类/算子组/场景）**默认全选**（按树展开）；**decode/prefill 不区分**，同时支持则默认都设计；**值集（典型网络/网络泛化）不参与交互** |
| **双值集 70/30 采样** | 两套值集都参与 L0：**70% 取典型网络、30% 取网络泛化独有部分**（离散取差集、范围取典型范围之外的档位）；典型==泛化或无泛化独有 → 100% 典型；多场景按算术平均合并（详见 §4.1） |
| **文档优先（强冲突处理）** | 仅当 JSON**推荐值不在算子文档支持域内**（文档不支持的值被推荐，如主推 mxfp8 而文档仅支持{0,1}、文档仅支持0而推荐3）构成**强冲突** → **以文档为准**：L0 取文档支持域（文档域内选取可参考 JSON 推荐语义就近原则，必要时向用户确认）。⚠️ 区分：JSON"不支持的X"（**场景不适用声明**）**不是冲突**——无论文档是否支持X，L0 场景均排除X（场景收窄）；该声明不得反向推断算子支持性，L1 仍按文档全域 |
| **JSON范围拆分** | JSON**范围型**推荐值（如 kv seqlen 1~1M）按 **skill原生区间体系对该范围完整拆分**：标准区间（less16~less128K等）不足以覆盖JSON上限时，按同一命名与边界倍增规律**扩展区间**（如 less256K `[131073,262144]`、less512K `[262145,524288]`、less1M `[524289,1048576]`），直至覆盖整个JSON范围；**其他参数同理**（B轴按 Bless512/Bless1024… 延伸，block_size 等按skill原生典型值体系覆盖）。扩展区间的典型值按 lo/中值/hi 构造代表值并在约束说明标注来源 |
| **L0泛化封闭性** | L0 泛化采样**仅限网络泛化范围**：70% 池=典型网络，30% 池=网络泛化独有（典型范围之外、泛化范围之内）；未被覆盖的维度因子**不做泛化**（固定典型值）；生成脚本从 L0_factor_definition.csv 读取（`典型值`=70% 池、`泛化范围`=30% 池），`typical_prob=0.7` |
| **L0生成优先级** | ① 步骤0选择结果（双值集 70/30）→ ② FA_special_guide.md"L0因子表规则"（回退）→ ③ 都无：L0用L1的22组合 |
| **用户输入优先级** | 用户在步骤0的补充输入 **>** JSON推荐值（但不得违反文档约束） |
| **L1隔离** | 步骤0选择结果不影响 L1 任何环节 |
| **生成期强制规则** | B-S约束、Q_S≤KV_S、2^31元素数上限、内存降维对 L0 用例同样生效（见 raw_cases_rules.md） |

## 1. 文件说明

- `operator_specs.json`（压缩）与 `operator_specs_pretty.json`（缩进）**内容完全相同**，任选其一读取；人工核对时建议使用 pretty 版
- 来源：`网络与网络泛化用例支持规格_1102.xlsx`（JSON `meta` 节点声明）
- 顶层结构：`FIA` / `FA` / `QFA` / `MQFA` / `FMLA` / `QFMLA` / `DSA` / `MlaProlog` / `Mlaprolog_dsl` / `QBSA` / `KDA` 共 11 个算子 + `meta` 节点
- **双值集语义**（FIA/FA/QFA/MQFA/FMLA/QFMLA/MlaProlog/Mlaprolog_dsl 有）：
  - "典型网络"列（FIA/FA/QFA/MQFA/FMLA/QFMLA）/"网络shape"列（MlaProlog/Mlaprolog_dsl）→ **L0 主值集（70% 权重）**
  - "网络泛化"列 → **L0 补充值集（30% 权重，取泛化独有部分）**；L1 不直接消费

## 2. JSON层级结构（逐层选择路径）

### 2.1 FIA：算子 → 大类 → 场景 → 因子 → {网络泛化, 典型网络}

| 大类 | 场景 |
|------|------|
| GQA非量化 | GQA decode(大语言)（非重点）、推荐(prefill)、GQA prefill(大语言)（重点）、多模生成（重点） |
| MLA非量化 | MLA perfill（非重点）、MLA decode（非重点） |
| MLA全量化 | MLA decode |
| GQA全量化 | GQA decode(大语言)（重点）、GQA perfill(大语言)（重点）、多模(perfill) |
| GQA伪量化 | GQA decode(大语言) |

因子键（18个）：`sparse mode`、`不支持的sparse mode`、`tensorlist`、`kv seqlen`、`PSE`、`query seqlen`、`layout`、`batchsize`、`G`、`PA blocksize`、`lse`、`headdim`、`PA layout`、`sink`、`perfix`、`量化模式`、`后量化`、`左padding`

### 2.2 FA：算子 → 大类 → 场景 → 因子 → {网络泛化, 典型网络}

大类仅 `GQA非量化`，场景：GQA prefill(大语言)（重点）、GQA decode(大语言)（非重点）、多模生成（重点）、推荐(prefill)、**Perfill(D不等长）**（新增）。

因子键（15个）：`有效token`、`next_win_left&win_right`、`sparse mode`、`max_seqlen_kv`、`kv seqlen`、`query seqlen`、`max_seqlen_q`、`layout`、`batchsize`、`lse`、`PA blocksize`、`G`、`headdim`、`PA layout`、`sink`

### 2.2B QFA：算子 → 大类 → 场景 → 因子 → {网络泛化, 典型网络}

QFA = **GQA全量化** 独立算子。大类仅 `GQA全量化`，场景：GQA prefill(大语言)、GQA decode(大语言)、多模（prefill）。

因子键（16个）：`batchsize`、`G`、`query seqlen`、`kv seqlen`、`headdim`、`layout`、`PA layout`、`PA blocksize`、`sparse mode`、`next_win_left&win_right`、`sink`、`lse`、`有效token`、`max_seqlen_q`、`max_seqlen_kv`、`量化模板`

### 2.2C MQFA：算子 → 大类 → 场景 → 因子 → {网络泛化, 典型网络}

MQFA = **GQA伪量化** 独立算子。大类仅 `GQA伪量化`，场景：GQA decode(大语言)。

因子键（17个）：`batchsize`、`G`、`query seqlen`、`kv seqlen`、`headdim`、`layout`、`PA layout`、`PA blocksize`、`mask mode`、`sink`、`lse`、`量化模式`、`PSE`、`左padding`、`perfix`、`后量化`、`tensorlist`

> 注意：MQFA 因子键用 **`mask mode`**（非 sparse mode），量化模式为 `V121主推A16C4 mxfp4/hifp4`，PA blocksize 泛化为 `64~2048，64对齐`——与 FIA 的 GQA伪量化 数据不同，二者为独立算子。

### 2.2D FMLA：算子 → 场景 → 因子 → {网络泛化, 典型网络}

FMLA = **flash_mla** 独立算子。单场景 `Decode场景`（无大类层）。

因子键（15个）：`batchsize`、`G`、`query seqlen`、`kv seqlen`、`headdim`、`q_out_layout`、`PA layout`、`PA blocksize`、`sparse mode`、`next_win_left&win_right`、`sink`、`lse`、`有效token`、`max_seqlen_q`、`max_seqlen_kv`

> 注意：FMLA 用 **`q_out_layout`**（tnd/tnd_ntd）而非 layout；`有效token` 行无数据（null）。

### 2.2E QFMLA：算子 → 场景 → 因子 → {网络泛化, 典型网络}

QFMLA = **MLA全量化** 独立算子。单场景 `MLA decode`（无大类层）。

因子键（15个）：`batchsize`、`G`、`query seqlen`、`kv seqlen`、`headdim`、`layout`、`PA layout`、`PA blocksize`、`sparse mode`、`next_win_left&win_right`、`sink`、`lse`、`有效token`、`max_seqlen_q`、`max_seqlen_kv`

> 注意：QFMLA 的 `有效token` 行无数据（null），`next_win_left&win_right` 与 `sink` 均为 "不支持"。

### 2.3 DSA：算子 → 算子组 → 场景 → 因子直值（无双值集）

| 算子组 | 场景 |
|--------|------|
| LI算子 | 推理（全量化QLI）- prefill、推理（全量化QLI）- decode、训练正向（非量化LI）- 预训练、训练正向（非量化LI）- RL（后训练） |
| SMLA算子 | 推理（伪量化，全量化）- prefill、推理（非量化）- prefill、推理（伪量化，全量化）- decode、推理（非量化）- decode、训练正向（非量化）- 预训练、训练正向（非量化）- RL（后训练） |
| Compressor算子 | 推理（全量化）- prefill、推理（全量化）- decode、训练正向（非量化）- RL（后训练）、训练正向（非量化）- 预训练 |

**⚠️ DSA `_meta` 节点必查**（位于 DSA 下与算子组平级）：

`量化方式明细`（编号→dtype 映射主表）：

| 编号 | 类型 | q | k | q_scale | k_scale |
|------|------|---|---|---------|---------|
| （LI） | 量化方式(LI) | q | k | q_scale | k_scale |
| 1 | fp8 per-token-head | e4m3 | e4m3 | fp32 | fp32 |
| 2 | int8 per-token-head | int8 | int8 | fp16 | fp16 |
| 3 | mxfp8 | e4m3 | e4m3 | e8m0 | e8m0 |
| 4 | hif8 per-tensor | hif8 | hif8 | fp32 | fp32 |
| 5 | mxfp4 | e2m1 | e2m1 | e8m0 | e8m0 |
| 6 | hif4 | hif4 | hif4 | fp32 | fp32 |

`_meta` 其余字段（SMLA稀疏/非稀疏场景范围公式、摸底限制范围、路径支持等）均为**约束类信息**，转 L0 约束说明，不生成因子。

### 2.4 MlaProlog：算子 → 场景 → 值集 → 因子

场景：`prefill（DSA3.2/DSV4/GM）`、`decode（DSV3/DSV3.2/DSV4/美团/GM）`；每场景再分 `网络泛化` / `网络shape` 两套值。**L0 取 网络shape(70%) + 网络泛化独有(30%)**。

因子键（12个）：`Nkv固定1`、`量化类型`、`D(qk 不含位置编码维度)`、`Seqlen`、`Dr固定64`、`Kvcache量化类型`、`He（隐藏层数)`、`Hcq(kv 低秩矩阵维度)`、`PA blocksize`、`cachhe mode`、`batchsize`、`N(多头数）`

### 2.4B Mlaprolog_dsl：算子 → 场景 → 值集 → 因子（DSL 变体）

Mlaprolog_dsl 独立算子，结构同 MlaProlog（operator → scenario → 值集 → 因子）。

场景：`prefill（GLM5.3-flash/HY4-next)`、`decode(GLM5.3-flash/Kimi-k3/HY4-next）`；每场景再分 `网络泛化` / `网络shape` 两套值。**L0 取 网络shape(70%) + 网络泛化独有(30%)**。

因子键（11个）：`batchsize`、`Seqlen`、`dim（隐藏层数)`、`N(多头数）`、`PA blocksize`、`q_lora(kv 低秩矩阵维度)`、`(Dn, Dr)(qk 不含位置编码维度)`、`Nkv固定1`、`Kvcache量化类型`、`cache mode`、`量化类型`

> 注意：Mlaprolog_dsl 因子键与 MlaProlog 不同——`dim（隐藏层数)`（非 He）、`q_lora(kv 低秩矩阵维度)`（非 Hcq）、`(Dn, Dr)(qk 不含位置编码维度)`（非 D(qk...)）、`cache mode`（非 cachhe mode）。

### 2.5 QBSA / KDA：算子 → 场景 → 因子直值（无双值集）

- QBSA 场景：`fp8_perfill网络泛化`、`mxfp8_perfill网络泛化`
- KDA（已重构）：顶层分两个**大类** `flash_KDA` / `mega_recurrent_KDA`，各自含场景：
  - `flash_KDA`：`_perfill场景`（**场景直值**）、`Decode场景`（**典型网络/网络泛化** 双值集）
  - `mega_recurrent_KDA`：`Decode场景`（**典型网络/网络泛化** 双值集）
  - `_label` = `"KDA"`
- 因子键 QBSA（12个）：`lse`、`layout`、`headdim`、`量化模式`、`n_q`、`sparse block size`、`sparse mode`、`PA blocksize`、`query seqlen`、`kv seqlen`、`batchsize`、`n_kv`
- 因子键 KDA `flash_KDA._perfill场景`（7个）：`batchsize`、`G`、`query seqlen`、`kv seqlen`、`headdim`、`q_out_layout`、`lowerbound`
- 因子键 KDA `Decode场景`（flash_KDA / mega_recurrent_KDA 共）：`batchsize`、`G`、`query seqlen`、`kv seqlen`、`headdim`、`q_out_layout`、`scale`；flash_KDA 另含 `lse`、`有效token(cu_seqlens)`、`有效token(seqused)`

## 3. 步骤0：逐层选择流程

### 3.1 层级路径

| 算子 | 第1层 | 第2层 | 第3层 |
|------|-------|-------|-------|
| FIA | 大类 | 场景 | — |
| FA | 大类（仅GQA非量化） | 场景 | — |
| QFA / MQFA | 大类（仅GQA全量化 / 仅GQA伪量化） | 场景 | — |
| FMLA / QFMLA | 场景（单场景，无大类层） | — | — |
| DSA | 算子组 | 场景 | — |
| MlaProlog / Mlaprolog_dsl | 场景 | —（值集层不参与交互，两套都取） | — |
| QBSA | 场景 | — | — |
| KDA | 大类（flash_KDA / mega_recurrent_KDA） | 场景 | — |

（第0层为算子本身：`FIA / FA / QFA / MQFA / FMLA / QFMLA / DSA / MlaProlog / Mlaprolog_dsl / QBSA / KDA` 十一选一）

### 3.2 交互要求

0. **提示词优先（强制）**：调用方已给出算子类别（如「该算子属于 QFA」「DSA/LI算子」「只做 prefill」）→ **直接采用，禁止逐层提问**；仅当未给出且无法从算子名唯一映射时才交互
1. **第1层算子：唯一值，单选**（`FIA / FA / QFA / MQFA / FMLA / QFMLA / DSA / MlaProlog / Mlaprolog_dsl / QBSA / KDA`）；根据 `operator_name` 给出建议项，不强制
2. **第2层起（大类 / 算子组 / 场景）：默认全选，支持用户显式收窄**；每层列出 JSON 中实际存在的选项并允许自定义输入。多层多选按树展开：每个选中父节点下取全部子项。**decode 与 prefill 不区分**：算子同时支持时默认都设计用例，不向用户确认
3. **值集层不提问**：`典型网络 / 网络泛化`（MlaProlog 为 `网络shape / 网络泛化`）**不参与交互**，两套值集都提取并用于 L0（70/30，见 §4.1）
4. 每层记录用户补充输入（自定义因子值、修正 JSON 缺失值、额外约束），统一存入 `user_inputs`；**用户输入优先于 JSON 推荐值**
5. 算子不在 JSON 中，或用户明确选择跳过 → 记录 fallback，L0 走回退路径（见第0节优先级）
6. 场景名中的"重点/非重点"标注与 decode/prefill 属性仅作选择建议与步骤5.1拆分参考，不改变生成规则
7. 多场景组合时重复场景去重；同一因子在多个场景中的权重按 §4.1 合并

### 3.3 选择结果落盘

路径：`{DESIGN_DIR}/operator_selection.json`（utf-8 编码）。格式（**第1层算子唯一 + 多场景列表 + 双值集**）：

```json
{
  "operator_name": "quant_flash_mla",
  "selected_operator": "QFMLA",
  "selected_scenarios": [
    {"family": "QFMLA", "category": "—", "scenario": "MLA decode"}
  ],
  "value_sets": {
    "MLA decode": {
      "典型网络": {"batchsize": "1~256", "layout": "tnd"},
      "网络泛化": {"batchsize": "1~512", "layout": "bnsd\nbsnd\ntnd"}
    }
  },
  "parsed_l0": {
    "batchsize": {"typical_70": "[1,256] 四个 Bless 档位", "general_only_30": "[257,512] Bless512 档位"},
    "layout": {"typical_70": ["TND"], "general_only_30": ["BSND", "BNSD"]}
  },
  "sampling": {"typical_prob": 0.7, "general_prob": 0.3, "merge": "scenario_average"},
  "user_inputs": {},
  "l0_source": "operator_specs"
}
```

`l0_source` 取值：`operator_specs`（选择完成）/ `special_guide_l0`（回退FA_special_guide L0因子表规则）/ `l1_shared`（两者皆无，L0用L1的22组合）。

## 4. 推荐值解析规则（值语法）

> JSON 值多为多行文本，解析顺序：**先按行拆分 → 再逐行按本表规则解析**。

| 值形态 | 示例 | 解析规则 |
|--------|------|---------|
| **多值枚举** | `128\n256\n512`、`bnsd\nbsnd\ntnd`、`2K/4K/8K/16K`、`64,128` | 按换行/顿号/逗号/斜杠拆分为值列表，直接作为 L0 因子取值 |
| **混合"范围+离散"** | `1~4、8` | 离散值直接入列；范围部分按范围规则处理 |
| **范围** | `1~256`、`1~1M`、`1k~128k`、`1-32` | `~`/`-` 均为范围分隔；K=1024、M=1048576；→ 泛化范围 `[lo,hi]`；**L0 因子取值 = 按 skill 原生区间体系对该范围完整拆分**：① 完全落入范围内的标准区间全取（如 `1~1M` 取 less16~less128K）；② 范围上限超出标准区间覆盖（如 1M > less128K 上限 131072）时，按同一命名与边界倍增规律**扩展区间**（less256K `[131073,262144]`、less512K `[262145,524288]`、less1M `[524289,1048576]`…），直至完整覆盖 JSON 范围；③ 各区间典型值优先取 FA_special_guide 典型值表，扩展区间按 lo/中值/hi 构造代表值并在约束说明标注来源；④ **若无完全落入的区间**（如 decode 小范围 `1~4`）→ 该维度按**离散枚举**处理（取范围内代表值，并叠加 JSON 离散值），不映射区间；⑤ 其他参数同理（B轴 Bless512/Bless1024… 延伸，block_size 按 skill 原生典型值体系覆盖） |
| **带建议后缀** | `1~1M\n建议>128` | 范围照常解析；建议文本追加到约束说明，L0 采样偏向满足建议（如 Q_S 取 >128 的代表值） |
| **带说明括号** | `128~1M\n(大部分场景QS=KVS,少量QS<KVS)` | 括号说明转约束说明（如"QS=KVS为主，少量QS<KVS"→ Q_S_KV_S_relation 以 equal 为主） |
| **支持/不支持** | `支持`、`不支持` | 布尔特性因子：支持 → 因子保留（取值含 true）；不支持 → 因子剔除或固定 false，约束说明记录"该场景不支持X" |
| **主推/非主推** | `主推：mxfp8\n非主推：hif8 pertensor、mxfp4` | **L0 因子取值 = 主推值**；非主推值记入约束说明（属 L1 泛化范围） |
| **全泛化** | `全泛化` | 该因子 L0 **保持 L1 定义不变** |
| **跟随引用** | `跟随DSA S1(1K~8K)`、`跟随DSA N1(64,128)` | 取括号内具体值；无括号时取被跟随对象（如同批选择的 DSA 场景）的推荐值；仍无法解析 → 向用户提问 |
| **空值/占位** | `null`、`？`、`""`、`/`、`不涉及`、`NA` | 无推荐值：该因子 L0 保持 L1 原值；若为关键维度（headdim/layout/量化模式等）→ **必须向用户提问补充** |
| **约束类值** | `性能规格要求：必传且保证正确`、`不支持以下情况：0 1 2`、摸底限制范围、SMLA范围公式、`路径支持` | 非因子：转 L0 约束说明；"不支持的X" → 对应因子取值**剔除禁止值** |
| **量化编号** | `quant_mode: "1/3/4/5"`（DSA） | 每个编号查 `_meta.量化方式明细` 得 q/k/scale dtype 组合；`/` → 非量化 |
| **场景不适用 vs 强冲突** | JSON"不支持的sparse mode：0 1 2"（场景级排除）；JSON主推mxfp8而文档仅支持{0,1}（推荐值超域） | 两类处理**不同**：① **场景不适用**（JSON"不支持X"）→ **非冲突**：L0 排除X（即使文档支持X；该声明是场景收窄，不反向推断算子能力，L1 仍按文档全域）；② **强冲突**（JSON推荐值Y不在文档支持域）→ **以文档为准**：L0 取文档支持域（文档域内选取可参考Y的语义就近原则，必要时向用户确认）。JSON推荐值为文档域**子集**（推荐收窄，如 layout 取文档4值中的3值）亦非冲突，按推荐值处理 |

**复合值拆解**：

| 复合值 | 示例 | 拆解规则 |
|--------|------|---------|
| headdim 复合 | `qk:192 v:128` | 分别映射：QK_D=192、V_D=128 |
| headdim 含 rope | `qk:512  v:512 rope_d:64` | QK_D=512、V_D=512、rope_d（位置编码维度）=64 |
| G 复合 | `G=1~16(建议1 4 5 8  16)\nn1和n2: 1~128` | 第一行 → G 区间（Gless16）；第二行 → Q_N/KV_N 头数范围 |
| G 枚举+约束 | `G=8 16 32 64 96 128\nn2: 1` | G 枚举值列表；n2=1 → KV_N 固定 1 |
| layout 组合（DSA） | `bsnd_PAbbnd`、`TND_TND` | 下划线前 = 数据 layout（BSND/TND），下划线后 = PA 布局（PABBND/TND）；`TND_TND` → TND 模式非 PA |
| 窗口组合（FA） | `win_left=127&win_right=0（窗口大小128）` | win_left=127、win_right=0 两档枚举（127/511 档） |
| Topk 范围步长 | `512~2048(128步长)` | **按步长全枚举**：512,640,768,896,1024,1152,1280,1408,1536,1664,1792,1920,2048（**禁止只取端点/中点代表值**）；单值集 → **100% 取值，不引入文档域补集**（§4.2） |

### 4.1 双值集（典型网络 / 网络泛化）L0 采样规则（2026-11 新增，强制）

> 前提：场景同时存在 `典型网络`（MlaProlog/Mlaprolog_dsl 为 `网络shape`）与 `网络泛化` 两列。**两列都解析**，按下列形态确定 L0 取值域与 70/30 权重；只有单列时按单值集 100% 取值。

| 形态 | 判定 | L0 取值域 | 70% 池（典型） | 30% 池（泛化独有） |
|------|------|-----------|---------------|-------------------|
| A 离散 + 离散 | 两列均为枚举/多值 | `T ∪ G` | `T`（含交集 `T∩G`） | `G − (T∩G)`；为空 → 30% 并入典型（100% 典型） |
| B 离散 + 范围 | 典型为枚举、泛化为范围 | `T ∪ G` | `T` | `G` 范围内排除 `T` 后的采样域；为空 → 100% 典型 |
| C 范围 + 范围 | 两列均为范围（要求 `T ⊆ G`） | `B_T ∪ B_G`（档位集合） | 完全落入 `T` 的档位 `B_T` | `B_G − B_T`（典型范围之外、泛化范围之内）；为空 → 100% 典型 |
| D 范围 + 离散 | 少见 | `B_T ∪ G` | `B_T` | `G` 中不在典型范围内的离散值 |
| E 混合（范围+离散） | 任一列同时含范围与离散（如 `1~4、8`） | 离散部分按 A、范围部分按 C 合并 | 离散 `Td` + 范围 `B_Tr` | `Gd − Td` + `B_Gr − B_Tr` |

**规范化与差集定义（强制，避免"只取范围边界值"）**：

1. 先把两侧都规范化为「离散值集合 D + 范围档位集合 B」：范围按 §4 规则展开为档位（标准区间全取 + 扩展区间）；可枚举的小范围（如 `1~16`）可展开为值集合。
2. **70% 池** = 典型侧全部元素；**30% 池** = 泛化侧元素 **减去** 典型侧元素（值级差集；范围重叠时按档位差集）。**禁止只取泛化范围的上界/下界作为 30% 池**。
3. 30% 池若为离散/可枚举 → `泛化范围` 列写**显式值列表**；若为不可枚举范围 → 写 `[lo,hi]` 并注明排除项。
4. 差集完成后再做文档域复核（强冲突剔除）。

**权重与合并规则**：

1. 单场景：70% 采样落在 70% 池（池内均匀），30% 落在 30% 池（池内均匀），总权重归一为 1。
2. 多场景：每因子先按场景计算 `值 → 权重` 分布 `P_s`，再取 `P = (1/|S|) Σ P_s` 并归一；同一值权重累加。
3. 典型 == 泛化（或泛化独有为空）→ **100% 取典型**，仍记录 70/30 标记。
4. 落盘 `L0_recommended_values.md` 必须输出「因子 | 典型 70% | 泛化独有 30% | 合并权重 | 来源场景」表。

**示例（QFMLA / MLA decode）**：

| JSON 键 | 典型网络 | 网络泛化 | 形态 | L0 70% 池 | L0 30% 池 |
|---|---|---|---|---|---|
| layout | `tnd` | `bnsd/bsnd/tnd` | A | TND | BSND, BNSD |
| batchsize | `1~256` | `1~512` | C | Bless16/32/128/256 | Bless512 `[257,512]` |
| query seqlen | `1~4、8` | `1~16、32` | E | {1,2,3,4,8} | {5,6,7,9,10,11,12,13,14,15,16}（32 超文档 S≤16 剔除） |
| kv seqlen | `1~1M` | `1~1M` | C | less16~less1M | 空 → 100% 典型 |
| G | 枚举 | 同枚举 | A | 全枚举 | 空 → 100% 典型 |

### 4.1.1 operator_specs 取值形态与 L0 回填/采样（2026-12 新增，全局，优先级高于 §4.1 冲突处）

> 适用于所有算子。此处只规定 L0 factor 表的 `典型值`/`泛化范围` 回填与采样权重；L1 仍按文档全域。

| operator_specs 形态 | L0 `典型值` | L0 `泛化范围` | L0 采样 |
|---|---|---|---|
| **只有显式值**（如 `128,256`） | = 显式值 | = 与典型值一致（或空） | **100% 取典型值** |
| **只有范围**（如 `1~256`） | 范围内代表值（优先 skill 原生典型值落入范围者；否则取 lo/中值/hi） | = 该范围 | **70% 取典型值 + 30% 取泛化范围** |
| **既有显式值又有范围**（如 `128,256` + `64~512`） | = 显式值 | = 该范围 | **70% 取典型值 + 30% 取泛化范围** |

**强制约束**：
1. operator_specs 显式值**只能回填 `典型值`**，不得改写 `因子取值` 的规范写法（见 factor_csv_spec R1）。
2. 只有范围时，`典型值` 必须落在 `泛化范围` 内；30% 池 = 范围内、典型代表值之外的取值。
3. 同时存在「网络泛化」列时，30% 池 = 网络泛化域 − 典型域（§4.1）；无「网络泛化」列时，30% 池 = 典型范围内除代表值外的取值。
4. 新特性值不在上述形态内时，只有写入 `new_feature_allowlist` 才进入 L0；`operator_scope.json.factors` 仍是硬约束。
5. 落盘 `L0_recommended_values.md` 时按本表标注「显式值/范围/两者」与 100% 或 70/30。

### 4.2 单值集（DSA/QBSA/KDA 场景直值）的取值规则

单值集场景**没有「网络泛化」列** → **100% 取 JSON 推荐值（场景直值/典型网络）**，不引入任何额外泛化：

- 范围 → 按 skill 原生区间体系完整拆分
- 范围+步长 → **按步长全枚举**（禁止只取端点/中点代表值）
- 离散 → 全枚举
- L0 泛化范围 = JSON 推荐域（封闭）；30% 池为空

> **30% 池的唯一来源**是 JSON「网络泛化」列：`30% = 网络泛化域 − (网络泛化域 ∩ 典型网络域)`。**禁止**用「文档合法域 − 推荐域」充当 30% 池。

**示例（QLI / topk）**：

- JSON：`Topk(DSA) = "512~2048(128步长)"`（单值集）
- L0（100%）：`512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048`（13 值全枚举）
- **禁止**只取 `{512, 1024, 2048}` 三个代表值
- 文档域 `[1,8192]` 仅用于约束校验，**不进入 L0**

## 5. JSON键 → 因子映射表

> 目标因子为**通用语义名**；实际以当前算子 `factor_definition.csv` 的因子名称为准，按语义对应适配（不同算子因子命名可能不同）。
>
> **双值集（强制）**：本节映射表给出「典型网络」的映射；「网络泛化」按同一键映射解析后作为 §4.1 的 **30% 池**，**不得丢弃**。

### 5.1 FIA/FA 通用键

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| query seqlen | Q_S_interval（yes区间）/ Q_S（no维度） | 推荐值 → Q_S 典型值与区间筛选；decode 场景值域小（如 `1~4、8`） |
| kv seqlen | KV_S_interval / KV_S | 同上；**Q_S ≤ KV_S 约束仍强制生效** |
| batchsize | B_interval / B | 范围 → B 区间筛选（如 `1~256`） |
| G | GQA_interval / Q_N、KV_N | `G=1~16` → Gless16；`G=8 16 32 64 96 128` → Gmore16 或枚举；n1/n2 → Q_N/KV_N 头数范围；`n2: 1` → KV_N=1 |
| headdim | QK_D、V_D（或 D）+ `D_equal_len` | `{128,256}` → 枚举写入典型值；`qk:192 v:128` → QK_D=192、V_D=128，并置 `D_equal_len=不等长`；对称则 `D_equal_len=等长`；显式值只回填典型值（R1） |
| layout | layout_q / layout_kv / layout_out | `{bnsd,bsnd,tnd}`；tnd → TND 模式（shape 模板切换） |
| PA blocksize | block_size | `{128,256,512}`；"不支持/不涉及" → block_size=0（非 PA） |
| PA layout | PA布局因子 | BBH / PA_NZ / PA-BBND / PA-BNBD / 非PA |
| sparse mode | mask_mode | 枚举 `{3,4}`；`4：next_token=0&pre_token≥128` → 参数条件追加到约束说明 |
| 不支持的sparse mode | mask_mode 约束 | 因子取值剔除禁止值（如 0/1/2） |
| lse | return_softmax_lse | 支持 → 因子保留 |
| sink | sink 特性因子 | 支持 → 保留；不支持 → 剔除 |
| 量化模式 | quant_mode / tensor_dtype | **主推值**（如 mxfp8）；NA → 非量化场景，量化因子剔除 |
| tensorlist / PSE / perfix / 后量化 / 左padding | 对应可选特性因子 | 不支持 → 剔除或固定 false |

### 5.2 FA 专有键

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| 有效token | 约束说明（seqused 生成约束） | "所有batch有效token数量均大于128" → L0 序列长度生成约束 |
| max_seqlen_q / max_seqlen_kv | 属性因子 max_seqlen_q / max_seqlen_kv | "性能规格要求：必传且保证正确" → L0 **必须填具体数值**（=Q_S/KV_S），禁止 -1 或列表字符串 |
| next_win_left&win_right | win_left、win_right | 两档枚举：(127,0) / (511,0) |

### 5.2B QFA 专有键（GQA全量化，多/全量化模板）

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| 量化模板 | quant_mode/tensor_dtype | 枚举（如 `1、MXFP8-SOFTMAX_FP32...`）→ 按模板逐项映射 dtype/量化组合；`null` → 无泛化模板，用典型网络模板 |
| 有效token / max_seqlen_q / max_seqlen_kv / next_win_left&win_right | 同 FA §5.2 | 见 §5.2 与 §5.2 |
| layout / PA layout / PA blocksize / sparse mode / G / headdim / query·kv seqlen / batchsize / sink / lse | 同 FIA/FA 通用键 | 见 §5.1；decode 场景的 有效token 为 null（不适用），多模（prefill）场景 headdim 含 `72\n64\n128` |

### 5.2C MQFA 专有键（GQA伪量化）

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| mask mode | mask_mode | 枚举 `{3,4}`；泛化值含窗口说明（win_right=0&win_left=127/255/511）→ 转约束说明 |
| 量化模式 | quant_mode | `V121主推：A16C4 mxfp4/hifp4` → L0 取主推 A16C4 mxfp4/hifp4；PSE/左padding/perfix/后量化/tensorlist 均不支持 → 剔除 |
| PA blocksize | block_size | 典型 `{128,256,512}`；泛化 `64~2048，64对齐` |
| G / headdim / query·kv seqlen / layout / PA layout / sink / lse / batchsize | 同通用键 | 见 §5.1；G 建议值 `4 6 8 10 12 16`、n1/n2 `1~64` |

### 5.2D FMLA 专有键（flash_mla）

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| q_out_layout | q_out_layout | `tnd\ntnd_ntd` → 输出布局枚举（TND 相关） |
| G | G / Q_N / KV_N | 典型 `G=96\nn2:1`；泛化 `G=8 16 32 64 96 128\nn2:1` |
| kv seqlen | KV_S | 典型 `100-128k`（K kimi k3）、泛化 `1~1M` |
| headdim | QK_D / V_D | `qk:576 v:512` |
| sparse mode | mask_mode | 典型 `3,4`；泛化 `0,3,4`（仅 Q_S=1 存在 0） |
| sink | sink | 典型 `sparse mode 4时开启`、泛化 `支持` |
| PA layout / PA blocksize / batchsize / query seqlen / next_win_left&win_right / lse / 有效token / max_seqlen_q / max_seqlen_kv | 同通用键 | 见 §5.1/§5.2 |

### 5.2E QFMLA 专有键（MLA全量化）

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| headdim | QK_D / V_D | `QKD:576 VD:512` |
| G | G / Q_N / KV_N | `G=1 2 3 4 6 8 12 16 24 32 48 64 96 128\nn2:1` → 枚举，KV_N=1 |
| layout / PA layout / PA blocksize / sparse mode / next_win_left&win_right(不支持) / sink(不支持) / batchsize / query·kv seqlen / lse / 有效token(null) / max_seqlen_q / max_seqlen_kv | 同通用键 | 见 §5.1/§5.2 |

### 5.3 DSA 专有键

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| layout | layout + PA布局组合 | `bsnd_PAbbnd` → layout=BSND、PA布局=PABBND；`TND_TND` → layout=TND（非PA） |
| query seqlen / kv seqlen | Q_S / KV_S 区间 | prefill `1k~128k`、decode `1~16`；kv `1k~1M` / `1~64，重点1~16`（重点值入典型值） |
| batchsize | B 区间 | prefill `1~16`、decode `1~512` |
| G | G | `64` / `64,128` 枚举；`G=64 k=512` → 性能组合要求记约束说明 |
| headdim | D | LI=128、SMLA=512、Compressor=`128，512` |
| PA blocksize | block_size | `{64,128,256,512}`；`/` → 非PA（TND_TND） |
| quant_mode | quant_mode | 编号（如 `1/3/4/5`）逐个查 `_meta.量化方式明细`；`/` → 非量化 |
| "1"~"6" 数字键 | dtype/scale 明细 | 场景内数字键为该编号在本场景的 dtype/scale 说明；**与 _meta 冲突时以场景值为准**并记入约束说明；歧义时向用户确认 |
| Topk(DSA) | top_k | `512~2048(128步长)` → {512,1024,2048} |
| cmp_ratio | cmp_ratio | `{4}` / `{1,4,128}` |
| (cmp_ratio，coff） | 组合约束 | `（4,1）（4,2）（128,1）` → cmp_ratio 与 coff 合法组合约束 |
| mask_mode / cmp_mask_mode / ori_mask_mode | mask 类因子 | 取值枚举；"不支持" → 剔除 |
| ori_win_left / ori_win_right | ori_win_left / ori_win_right | 127 / 0 |
| lse / return_value | lse / return_value | `true(少量)/false` → L0 以 false 为主、少量 true |
| sink / grad_enable / cache mode / topkValueMode / TND_padding / HidenSize | 对应特性因子 | 按值处理；"不支持/`/`" → 剔除；HidenSize={4096,7168}（Compressor） |
| 摸底限制范围 / SMLA范围公式 / 路径支持 / 性能用例需要G和k组合 | 约束说明 | 非因子：转 L0 约束说明与生成限制（32核时长上限、元素数上限公式、eager/aclgraph 路径） |

### 5.4 MlaProlog 专有键（L0 主值集 = "网络shape"，30% 取网络泛化独有）

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| Nkv固定1 | KV_N | 固定 1 |
| N(多头数） | Q_N | `跟随DSA N1(64,128)` → {64,128} |
| 量化类型 | quant_mode | MXFP8全量化 / FP8全量化 / 非量化 |
| Kvcache量化类型 | kvcache量化因子 | 非量化 / pertensor / pertile 枚举 |
| D(qk 不含位置编码维度) | QK_D | {128,192}；"Hcq和D不交叉覆盖" → 约束说明 |
| Dr固定64 | 位置编码维度（rope_d） | 固定 64 |
| Seqlen | Q_S / KV_S | `跟随DSA S1(1K~8K)` / `（1~16）` → 取括号值 |
| He（隐藏层数) | He | {7168,7680,6144,3072} |
| Hcq(kv 低秩矩阵维度) | Hcq | {1536,2048} |
| PA blocksize | block_size | {32,64,128,256,512} |
| cachhe mode | cache mode | PA_NZ / PA_BSND |
| batchsize | B | `跟随DSA(1~16)` / `（1~128）` → 取括号值 |

### 5.4B Mlaprolog_dsl 专有键（DSL 变体，L0 主值集 = "网络shape"，30% 取网络泛化独有）

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| dim（隐藏层数) | He | {7168,7680,6144,3072,2816,2304,4096} |
| q_lora(kv 低秩矩阵维度) | Hcq | {1536,2048,1024,640} |
| (Dn, Dr)(qk 不含位置编码维度) | QK_D / rope_d | `(128, 64)/(192, 64)/(256, 0)` → (QK_D, Dr) 枚举 |
| cache mode | cache mode | PA_NZ / PA_BSND |
| Kvcache量化类型 | qkv_quant_mode | `0,1,2`（网络shape）/ `0,1,2,3`（网络泛化） |
| 量化类型 | quant_mode | 网络shape：MXFP8全量化/非量化（decode 另含 HIFP8全量化） |
| batchsize / Seqlen / N(多头数） / PA blocksize / Nkv固定1 | 同 MlaProlog §5.4 | `跟随DSA(1~16)` / `跟随DSA S1(1K~8K)` / `跟随DSA N1(...)` → 取括号值 |

### 5.5 QBSA / KDA 键（场景直值即推荐值）

| JSON键 | 目标因子 | L0填写规则 |
|--------|---------|-----------|
| QBSA: n_q / n_kv | Q_N / KV_N | {32,64} / {4,8} |
| QBSA: 量化模式 | quant_mode | fp8_perfill 场景=1、mxfp8_perfill 场景=2，按算子接口定义映射 dtype |
| QBSA: sparse mode / sparse block size / PA blocksize | mask_mode / sparse_block_size / block_size | {3} / {128} / {128} |
| QBSA: query seqlen / kv seqlen | Q_S / KV_S | {2K,4K,8K,16K,32K,64K,128K} |
| QBSA: batchsize / layout / headdim / lse | B / layout / D / lse | `1-32`→[1,32] / {NTD,TND} / {128} / null → 不涉及 |
| KDA: flash_KDA._perfill场景 直值 | G / Q_S / KV_S / D / layout / lowerbound / B | G=`QKn:3/6/12/32,G=1`；query/kv={2K...256K}；layout=TND；lowerbound=-5；B=1~16 |
| KDA: flash_KDA.Decode场景（双值集） | 同上 + scale/lse/有效token | 典型：B=1、G=`QKn:6/12/24/96`、query/kv={8k,16k,128k,256k}、layout=TND；泛化：B=1~256、query/kv=`BS<1M`、layout=`bnsd/bsnd/TND` |
| KDA: mega_recurrent_KDA.Decode场景（双值集） | 同上 | 典型：B={1,2,4,8,16,32}、G=`G固定1，Qn:6、12、24`、query/kv=8、layout=BSH；泛化多为 null（仅看护典型网络） |

## 6. L0_factor_definition.csv 生成流程（步骤3.5路径A）

1. 复制 `L1_factor_definition.csv` 为基底
2. 读取 `operator_selection.json`（`selected_scenarios[]` + `value_sets` + `parsed_l0` + `sampling`），按 **§4.1 + 第5节映射表逐因子覆盖**：
   - **因子取值** = 70% 池 ∪ 30% 池（离散取并集；范围取档位并集，30% 档位按倍增规律扩展），必须是**具体可实例化值或区间名**
   - **典型值列** = 70% 池（典型网络；多场景合并权重写入约束说明）
   - **泛化范围列** = 30% 池（网络泛化独有）；为空时 = 典型（100% 典型）
   - **约束说明**列追加：70/30 权重、来源场景、冲突修正、性能规格要求、禁止值、特性剔除说明
   - **未覆盖因子**：属性/枚举因子保持 L1 原值；维度/区间因子固定 L1 典型值、**不做泛化**
3. 应用 `user_inputs` 覆盖（**用户输入 > JSON推荐值**）
4. 执行7列校验（同 factor_csv_spec.md 规则4）
5. 输出 **L0/L1 差异对照表 + 70/30 权重表**（因子 | L1值 | 典型70% | 泛化独有30% | 合并权重 | 来源场景 | 取值形态(显式值/范围/两者) | 采样策略(100%/70-30)）供用户确认
6. **L0 双产出**：同一份 `L0_factor_definition.csv` 同时驱动 **L0_22（PICT `/o:2`）** 与 **L0_33（PICT `/o:3` 泛化）**，分别生成 `L0_{op}_22_raw_cases.xlsx` 与 `L0_{op}_33_raw_cases.xlsx`；回退 `l1_shared` 时 L0_22 复用 L1_22、L0_33 复用 L1_33

**关键原则**：

- L0 因子取值必须是**具体可实例化的值或区间名**，**禁止把 JSON 原文整串写入**（列表字符串残留防范，见 raw_cases_rules.md）
- **⚠️ operator_specs 取值形态（R4，优先于泛化封闭性冲突处）**：只有显式值 → **100% 取典型值**；只有范围 → **70% 取典型值（范围内代表值）+ 30% 取泛化范围**；既有显式值又有范围 → **70% 典型 + 30% 泛化范围**。显式值只回填 `典型值`，不得改写 `因子取值` 规范写法（R1）。
- **⚠️ block_size / topK（R3）**：`因子取值` 直接填字面量 `block_size` / `topK`；具体典型值与范围写 `典型值` / `泛化范围`（交互 no）。
- **⚠️ D 轴等长关系（R2）**：存在 QK_D 与 V_D 时生成 `D_equal_len`（`等长,不等长`，交互 yes）；等长→V_D=QK_D，不等长→V_D≠QK_D（文档允许的非对称组合）。
- **⚠️ L0 泛化封闭性（强制）**：L0 泛化采样**仅限网络泛化范围**——30% 池 = 网络泛化独有（典型范围之外、泛化范围之内）；未被推荐值覆盖的维度因子固定典型值、不做泛化。raw_cases 生成脚本执行 L0 时（第5参数传 `L0_factor_definition.csv`）必须从该文件读取 70% 池（典型值）与 30% 池（泛化范围），**禁止回读 FA_special_guide.md 的 L1 泛化范围**。R4 的「只有范围」形态下，30% 池取该典型范围（无网络泛化列时）。
- 范围型推荐值落地后，L0 raw_cases 生成使用 **`typical_prob=0.7`**（固定 70/30）；30% 采样只发生在 L0_factor_definition.csv 的泛化范围（网络泛化独有）内
- B-S约束、Q_S≤KV_S、2^31元素数上限、内存降维等生成期强制规则**对 L0 同样生效**
- 路径B（回退 FA_special_guide.md L0因子表规则）的生成规则见 SKILL.md 步骤3.5

### 6.1 operator_scope.json（L0 硬约束，2026-12 新增）

> 目的：把 operator_specs 中该算子所选场景的范围固化为**机器可读的 L0 硬约束**，生成器逐行校验，避免 L0 用例越出 operator_specs 范围（尤其禁止用文档全域/L1 全域替代 L0 范围）。新特性不在 operator_specs 范围内时，通过 allowlist 放行。

**生成时机**：步骤0，与 `operator_selection.json` 同时落盘（仅 `l0_source=operator_specs`）。

**结构**：

```json
{
  "operator": "quant_flash_attn",
  "l0_source": "operator_specs",
  "factors": {
    "mask_mode": {"type": "enum", "allowed": ["0", "3"]},
    "QK_D":      {"type": "enum", "allowed": [64, 72, 128, 192, 256]},
    "layout_q":  {"type": "enum", "allowed": ["TND", "BNSD", "BSND"]},
    "B":         {"type": "range", "ranges": [[1, 256]],
                  "interval_bounds": {"Bless16": [1, 16], "Bless32": [17, 32], "Bless128": [33, 128], "Bless256": [129, 256]}},
    "Q_S":       {"type": "range", "ranges": [[1, 1048576]],
                  "intervals": ["less16", "less1024", "less4096", "less8192", "less16K", "less64K", "less128K", "less256K", "less512K", "less1M"],
                  "interval_bounds": {"less16": [1, 16], "less1024": [17, 1024], "less4096": [1025, 4096], "less8192": [4097, 8192], "less16K": [8193, 16384], "less64K": [16385, 65536], "less128K": [65537, 131072], "less256K": [131073, 262144], "less512K": [262145, 524288], "less1M": [524289, 1048576]}},
    "G":         {"type": "range", "ranges": [[1, 16]]}
  },
  "new_feature_allowlist": {"mask_mode": ["4"], "QK_D": [512]},
  "l1_domain": {"QK_D": [64, 72, 128, 192, 256, 512]}
}
```

**字段规则**：

| 字段 | 规则 |
|------|------|
| `factors.<因子>.type=enum` | `allowed` = 该因子在所选场景「典型网络 ∪ 网络泛化」解析后的**具体值**（离散/枚举/布局/布尔） |
| `factors.<因子>.type=range` | `ranges` = 泛化范围（含典型）的 `[lo,hi]`；`intervals` = 允许的区间名（若 raw 使用区间名）；`interval_bounds` = 区间名→`[lo,hi]`（B/QS/KVS 等强制规范区间必须给出，用于覆盖统计按区间聚合） |
| `new_feature_allowlist` | 仅来自 `user_inputs.feature_requirements` 的「因子→值」；**只放行列出的值**，不放行同因子其他值 |
| `l1_domain` | 文档全域，仅记录，不参与 L0 校验 |

**生成器强制要求**：

1. L0 生成时加载 `operator_scope.json`，对每行每个因子执行：
   - enum：`row[factor] ∈ allowed ∪ new_feature_allowlist[factor]`
   - range：数值 ∈ 任一 `ranges`，或区间名 ∈ `intervals`
2. 越界行必须重采样/修复；最终 `scope_violations=0` 才允许产出 L0 raw_cases。
3. 输出前运行 `scripts/operator_scope_guard.py --scope operator_scope.json --raw L0_22.xlsx --raw L0_33.xlsx`，退出码 0 方可交付。
4. **禁止**用 `l1_domain` 或文档全域替代 `factors` 作为 L0 范围。
5. `l0_source != operator_specs`（回退路径）时无需该文件与校验。

**新特性放行示例**：operator_specs 的 `mask_mode` 仅 [0,3]、`headdim` 仅 [64,72,128,256]，而用户新增 REQ1 `mask_mode=4`、REQ2 `QK_D=512` → `new_feature_allowlist={"mask_mode":["4"],"QK_D":[512]}`；L0 可生成 mask=4 或 D=512 的用例，但不得因此放行 mask=1/2/5 或 D=192（除非 192 也在 allowed 内）。

**L0 覆盖统计（覆盖度报告必须包含，2026-12）**：当 `operator_scope.json` 存在时，`coverage_report_{op}.xlsx` 必须包含页签 `L0_scope_覆盖统计`，内容：
- 汇总：`L0 总用例数`、`operator_scope 内用例数`、`新特性放行用例数`、`允许域合计(operator_scope+新特性)`、`允许域覆盖率`、`operator_scope 外用例数`
- 逐因子：`因子 | 取值/区间 | 取值来源(operator_spec/新特性) | L0 用例数 | 占 L0 比例`（range 因子按 `interval_bounds` 聚合）
并在「说明」页追加 `L0_operator_scope_覆盖用例数` / `L0_新特性放行用例数` / `L0_允许域覆盖用例数` / `L0_越界用例数`。生成/校验脚本：`scripts/l0_scope_coverage.py`（`--scope --l0-raw --report --write`，越界时退出码 1）。

## 7. 数据质量注意事项

1. **拼写不一致**：JSON 存在 `perfill`/`prefill` 混用、`cachhe mode`、`perfix` 等拼写问题——**按语义容错匹配，禁止因拼写差异漏配**
2. **空值占位**：`null`/`？`/空串较常见（如 FIA"推荐(prefill)"场景 headdim 典型网络=null、QFA/MQFA/FMLA 的 有效token=null、KDA decode 泛化列 null）→ 按第4节空值规则处理；关键维度缺失时**必须向用户提问**
3. **多行复合值**：先按行拆分再逐行解析；行内可能同时含范围、枚举、括号说明
4. **场景值与 _meta 冲突**：DSA 数字键在不同场景含义不同（推理场景=量化dtype、训练场景=scale dtype），以场景 `quant_mode` 字段为准 + `_meta.量化方式明细` 主表解析，歧义时向用户确认
5. **JSON场景值与算子接口文档的关系判定（⚠️ 强制规则）**：区分**场景不适用**与**强冲突**——① JSON"不支持的X"是**场景级排除声明**（L0不取X，即使文档支持X；不反向推断算子支持性，L1仍按文档全域）；② 仅当JSON**推荐值不在文档支持域**时构成**强冲突**，以文档为准（L0取文档域）。详见第0节"文档优先"与第4节"场景不适用 vs 强冲突"行
6. **中文标点归一化**：`（4,1）`全角括号、`，`全角逗号、`；`分号在解析前归一化为半角
7. **前后空格**：部分值含首尾空格（如 `" BBH"`），解析时 trim
8. **新算子结构差异（⚠️ 2026-11 调整）**：顶层新增 `QFA/MQFA/FMLA/QFMLA/Mlaprolog_dsl` 五个独立算子（每 Excel 工作表=一算子），并将 `KDA` 重构为 `flash_KDA`/`mega_recurrent_KDA` 两个大类。各算子的因子键不同（如 QFA 有 `量化模板`、MQFA 用 `mask mode`、FMLA 用 `q_out_layout`、MlaProlog 与 DSL 变体因子键不同）——**必须按第2节各算子的因子键清单与第5节映射表逐算子处理，禁止跨算子套用因子键**。FIA 的 GQA 全量化/伪量化/MLA全量化 分类与 QFA/MQFA/QFMLA 是**不同性质**（FIA 为该算子合并视图，独立算子数据不同），二者并存、不可互相替代

## 8. 步骤0自检清单

- [ ] 已读取 operator_specs.json 并按第2节层级逐层提问
- [ ] **第1层算子为唯一值（单选）**；第2层起支持单选/多选，多选已按树展开（或记录 fallback）
- [ ] **值集层未参与交互**（未就"典型网络/网络泛化"向用户提问）
- [ ] 用户补充输入已全部记录到 `user_inputs`
- [ ] **双值集均已解析**（典型网络 + 网络泛化），按 §4.1 生成 70/30 权重表并展示给用户确认
- [ ] `operator_selection.json` 已落盘（utf-8）：`selected_operator` / `selected_scenarios[]` / `value_sets` / `parsed_l0` / `sampling`，`l0_source` 判定正确
- [ ] L0 泛化范围均来自**网络泛化独有部分**（30% 池）；未被覆盖的维度因子已固定典型值（不泛化）
- [ ] **JSON"不支持"项已按场景不适用处理**（L0排除该值，即使文档支持；不误判为冲突，不反向推断算子支持性）；JSON推荐值超出文档支持域的**强冲突**项已按"以文档为准"处理（L0取文档域）
- [ ] **范围型推荐值已按 skill 原生区间体系完整拆分**（标准区间全取 + 上限超出时按同一规律扩展区间直至覆盖 JSON 范围，如 kv seqlen 1~1M → less16~less1M 共10区间）；扩展区间典型值已构造并标注来源
- [ ] 算子不在 JSON / 用户跳过 → fallback 已记录，L0 走回退路径（FA_special_guide.md L0因子表规则）
- [ ] 已向用户声明：选择结果仅影响 L0，L1 流程不变
