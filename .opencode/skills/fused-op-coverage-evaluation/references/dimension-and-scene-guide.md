# 维度/派生统计维度/场景提取细则

> 本文档定义 Step 1 从算子接口文档提取"评估维度、派生统计维度、算子场景"的详细方法。供 SKILL.md Step 1 引用。

## 0. 前置确认（提取前必做）

**在提取任何统计维度/区间之前，必须先通过 `question` 工具向用户确认是否自定义统计维度和区间档位**（即 SKILL.md Step 1.0）：

1. **统计维度**——询问是否自定义（增/删/改）统计维度集合；默认 = 用户独立配置维度 + G/PA/sparsemode/layout组合 派生维度。
2. **区间档位**——询问采用默认档位还是自定义；默认 = B/QS/KVS 强制规范区间 + 其余维度默认分档。

确认结果（默认/自定义 + 具体档位）须记录到 `coverage_dimensions.md`。未确认前不得进入统计。

## 1. 用户独立配置维度提取

### 1.1 维度识别（以接口文档参数表为准）

遍历文档 `参数说明` 表中所有 **Tensor 类输入参数**，从其 `维度(shape)` 列提取 shape 中的**维度符号**，再结合该维度的配置来源判断是否为"用户独立配置维度"：

| 维度符号 | 常见配置来源参数 | 提取方法 |
|---------|-----------------|---------|
| B / b (batch) | `batch_size`，或 Tensor B 轴 | 参数表维度列含 `b` |
| Q_N / q_n | `num_heads_q` | 参数表维度列含 `q_n` / `q_n` 轴 |
| KV_N / k_n | `num_heads_kv` / `num_heads_k` | 参数表维度列含 `k_n` / `kv_n` 轴 |
| D / d (head_dim) | `head_dim` | 参数表维度列含 `d` |
| Q_S / q_s / S | `max_seqlen_q` / `seqused_q` / `cu_seqlens_q` | 参数表维度列含 `q_s` / `s` |
| KV_S / k_s | `max_seqlen_k` / `seqused_k` / `cu_seqlens_k` | 参数表维度列含 `k_s` |
| TopK | `topk` | 算子含 topk（如 Indexer 类）时 |
| block_size | PA 场景 k 的第 1 轴 | PA 布局维度列含 `block_size` |
| block_num / Bn | PA 场景第 0 轴 | PA 布局维度列含 `block_num` |
| q_t / k_t / KV_T | 由 cu_seqlens 推导 | **推导维度，不纳入** |
| G (group) | Q_N/KV_N | **派生统计维度，见 §2** |

### 1.2 排除 Attr 属性

凡是**非 Tensor shape 轴**、作为独立 `int/float/bool/string` 参数传入的，均**不纳入评估维度**，仅可能作为"场景"或"统计维度"来源：

- `quant_mode`、`mask_mode`、`sparse_mode`、`cmp_ratio`、`softmax_scale`、`win_left`、`win_right`、`layout_q`、`layout_k`、`layout_kv`、`return_value`、`max_seqlen_*`、`padding`、`causal` 等。

> 判定口诀：**Tensor 的 shape 轴语义 = 维度；独立标量参数 = Attr（场景来源）**。

### 1.3 固定/枚举维度处理

- **固定配置维度**（如 `num_heads_k=1`、`head_dim=128`）：用户仍显式传入，**纳入评估维度**（取值单一，用于确认用例是否覆盖该唯一取值）。
- **枚举配置维度**（如 block_size ∈ {64,128,256}）：**纳入评估维度**，逐取值统计。

---

## 2. 派生统计维度（固定追加）

无论算子如何，均评估以下三个统计维度（"是否适用"按算子判断，不适用则不在报告中列出）：

| 统计维度 | 判定规则 | 取值 |
|---------|---------|------|
| **G** | G = Q_N / KV_N（整数除法，Q_N≥KV_N 且整除） | 期望值 1,2,4,8…；不可整除时记"异常值" |
| **PA** | 是否 PagedAttention：layout_k（或 layout_kv）含 `PA_*`，或存在 block_table/seqused_k | 是 / 否 |
| **sparsemode** | 稀疏/掩码模式：由 `mask_mode`/`sparse_mode`/`cmp_ratio` 判定 | 如 NoMask/Causal、SWA/HCA/CSA、以及 cmp_ratio>1 的压缩稀疏场景 |
| **layout组合** | `{layout_q}_{layout_kv}`：从文档读取 layout_q、layout_kv 支持取值做笛卡尔积 | 如 `BSND_PA_BBND`、`TND_PA_BBND`、`BSND_BSND`、`TND_TND`… |

> G 的来源：若 xlsx 有独立 Q_N/KV_N 列，直接计算；sparsemode 的来源：mask_mode 列（0=NoMask, 3=Causal 等）与 cmp_ratio 列（>1 表示压缩稀疏）。layout组合的来源：用例行的 `layout_q`、`layout_kv` 两列拼接为 `{layout_q}_{layout_kv}`。

---

## 3. 算子场景提取

**依据算子是否区分 QS 与 KV_S，采用单级或多级场景：**

### 3.1 判断 QS 与 KV_S

- 若接口文档中 Q_S 与 KV_S 为**同一维度语义**（如 Q_S == KV_S，或仅定义一个序列长度）→ **单级场景**。
- 若算子**区分 QS 与 KV_S**（Q_S ≠ KV_S，query 与 key 序列长度分别建模）→ **多级场景**。

### 3.2 单级场景（QS/KV_S 合一）

按以下优先级确定报告第 1 行的场景列（与 SKILL.md §1.3-A 一致）：

1. **量化/主模式层**：`quant_mode` 列（取值如 None/非量化、0、1、2、3、4、5、6…），**以算子资料提取量化模式名称为准**。文档中量化模式描述若含"HIF8/MxFP8/FP8/INT8"等，作为量化模式场景子标签。若文档无 quant_mode → 场景为"默认/非量化"。

> ⚠️ **Attention计算场景（SWA/HCA/CSA）与稀疏/掩码模式（Causal/NoMask 等）均不作为场景列**，仅保留为 `sparsemode` 统计维度行（除非用户明确要求作为场景列）。

### 3.3 多级场景（区分 QS 与 KV_S）——二级场景设计

- **一级场景：Decode / Prefill**，按 **QS** 大小划分：
  - `QS ≤ 16` → **Decode**
  - `QS > 16` → **Prefill**
- **二级场景**：从每个一级场景下，**仅按量化模式**做二级区分（**以算子资料提取为准**）：
  - 从接口文档读取 `quantMode`/量化模式定义，**优先用资料名称**（如 1=FLOAT8_e4m3fn、2=INT8、3=MXFP8、4=HIFLOAT8、5=MXFP4）；无量化 → `非量化`。
  - ⚠️ **稀疏/掩码模式不作为场景维度**——不加入二级场景列，仅保留为 `sparsemode` 统计维度行。
- **用例数统计按二级场景统计**（报告第 1 行以二级场景为列）。

**场景组织规则**（单级/多级通用）：
- 默认以量化模式为"主场景列"；若算子无量化模式（如非量化 attention），主场景列 = "非量化/默认"。
- 多级场景下，报告列 = 二级场景组合，建议命名 `Prefill_HIFLOAT8` / `Decode_FLOAT8_e4m3fn` / `Decode_MXFP4` 等（量化模式用资料名称，含下划线如 FLOAT8_e4m3fn 时排序/解析须按前缀 Decode_/Prefill_ 处理）。
- 稀疏/PA 等以其对应的派生统计维度行呈现（如 sparsemode），而非挤占主场景列。

---

## 4. 输出 `coverage_dimensions.md` 模板

```markdown
# {算子名} 覆盖度评估维度与场景

> 确认状态: 统计维度=默认/自定义(说明); 区间档位=默认(或列出自定义档位); 场景结构=单级/多级(说明); 确认时间

## 一、评估维度（用户独立配置）
| 维度 | 语义 | 取值/范围 | 来源参数 | 是否用户显式传入 |
|------|------|----------|---------|:---:|
| Q_N | query 头数 | 1~64 | num_heads_q | ✅ |

## 二、派生统计维度
| 统计维度 | 取值 | 判定规则 | 适用性 |
|---------|------|---------|:---:|
| G | 1,2,4,8 | Q_N/KV_N | ✅ |
| PA | 是/否 | layout_kv 是否 PA_* | ✅ |
| sparsemode | ... | mask_mode/cmp_ratio | ✅ |
| layout组合 | {layout_q}_{layout_kv} | layout_q、layout_kv 拼接 | ✅ |

## 三、算子场景（报告列）
| 结构 | 场景层 | 场景取值 | 判定列 | 规则 |
|------|--------|---------|--------|------|
| 单级 | 量化模式(资料名) | FLOAT8_e4m3fn…/非量化 | quant_mode 列 | 资料量化名称 |
| 多级 | 一级 Decode/Prefill × 二级 量化模式(资料名) | Decode_HIFLOAT8、Prefill_MXFP8… | QS 列 + quant_mode 列 | QS≤16=Decode |
```

> 顶部 `确认状态` 字段为 Step 1.0 前置确认结果，必须填写。

---

## 5. 示例

### 5.1 quant_flash_attn（FP8 全量化）

- **评估维度**：B、Q_N、KV_N、Q_S、KV_S、D（用户显式传入 num_heads_q/kv、head_dim、batch_size、序列参数）。
- **派生统计维度**：G=Q_N/KV_N；PA（layout_kv=PA_BNBD，FP8 强制 PA，PA=是）；sparsemode（mask_mode 0/3）。
- **场景**：quant_mode（文档支持 1/6）→ 主场景列 {1,6}；PA 场景为统计维度行。
- **排除**：Q_T/KV_T/Bn（推导维度）；quant_mode/softmax_scale/win_*（Attr，Q_T 作场景来源）。

### 5.2 quant_lightning_indexer

- **评估维度**：B、q_n、q_s、k_s、topk、d（固定128）、k_n（固定1）、block_size、block_num（PA 场景独立配置，受 seqused_k 约束）。
- **派生统计维度**：G=q_n/k_n；PA（layout_k 含 PA_BBND 时=是）；sparsemode（mask_mode 0/3、cmp_ratio>1 压缩稀疏：HCA/SWA）。
- **场景**：quant_mode（文档支持 1/2/3/4/5）→ 主场景列；稀疏/PA 为统计维度行。
- **排除**：q_t/k_t（推导维度）；cmp_ratio（**Attr，不是维度**，作为 sparsemode 判定来源）。
