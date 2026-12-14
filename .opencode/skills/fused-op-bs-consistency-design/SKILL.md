---
name: fused-op-bs-consistency-design
description: 生成TTK框架支持的Batch/Seq一致性测试用例。基于基础用例CSV，自动为每个tensor计算batch_axis、batch_slice_info、batch_seed三列，生成可直接被TTK框架以--deterministic-level 3执行的CSV用例。支持任意算子类型，自动推断batch/seq轴，并提供覆盖度分析和基础用例自动补充能力。
---

## ★ 归一化补充：基于功能 raw_case 生成（优先，非TTK）

> 本 skill 支持两种输入：① TTK 基础用例（旧）；② **功能设计 raw_case（推荐，与功能 subagent 归一）**。上游为功能设计时采用本模式。

- **输入**：功能 raw_case（`L0_{op}_22 / L1_{op}_22 / L1_{op}_33_raw_cases.csv`），逐 Tensor 列 `_shape/_dtype/_datarange/_value`（输入Tensor含 `_datarange`，**输出Tensor仅 `_shape/_dtype` 两列，无 `_datarange`**）。
- **基准选择（强制：因子最小覆盖）**：从功能 raw_case 贪心挑选**最少**用例，覆盖全部因子取值：`layout_q / layout_kv / layout_out / dtype(quant_mode) / mask_mode / return_softmax_lse / Q_S==KV_S 关系 / GQA(=Q_N/KV_N)`；每个因子值至少命中一次，不做全量展开。挑选手册：`functional/design/base_selection_mincover.md`。
- **输出（raw_case 格式，非TTK）**：保留功能 raw_case 原有逐 Tensor 列，追加 `batch_level` 与逐 Tensor `{t}_batch_axis / {t}_batch_slice_info / {t}_batch_seed`；**不输出** `tensor_view_shapes/tensor_dtypes/attributes` 等 TTK 列。
- **层级**：对最小基准按 index 轮流 `level0/level1/level2`，保证三档均出现。


# Batch/Seq 一致性测试用例生成

本技能为 TTK 框架生成支持 Batch/Seq 一致性测试的 CSV 用例，适用于任意算子。

## 核心概念

### Batch/Seq 一致性验证原理

算子的 batch/seq 轴数据一致性：只要轴的相关输入数据一样，输出的对应数据也保持不变，输出不会因为 batch/seq 轴的大小而变化。包含两个层级：

1. **跨用例（level0）**：不同 case 的 shape 不同，但 batch/seq 轴对应位置的输入数据相同 → 输出对应位置数据也相同
2. **用例内（level1）**：同一 case 内 batch/seq 轴不同位置的数据相同 → 输出对应位置数据也相同
3. **边界（level2）**：高维度、非标准轴、大步长 slice 的边界场景

### TTK 框架的 Batch 一致性机制

TTK 框架通过 CSV 三列 + `--deterministic-level 3` 实现 Batch 一致性测试：

| CSV 列 | 作用 | 示例 |
|--------|------|------|
| `batch_axis` | 指定每个 tensor 的 batch/seq 轴位置 | `((0,1,),None,None,(0,),...)` |
| `batch_slice_info` | 指定 batch/seq 轴的切片范围 `[start, stop, step]` | `((((0,3,1),),None),...)` |
| `batch_seed` | 指定每个切片的随机种子（相同 seed → 相同数据） | `(((3240,),),None,...)` |

**执行流程**：
1. TTK 读取 CSV → 解析 `batch_axis`/`batch_slice_info`/`batch_seed`
2. 根据 seed+axis+slice 生成分组 ID（consistency_id）
3. `batch_seed is not None` 时：`numpy.random.seed(base_seed + idx)` 固定输入数据
4. `--deterministic-level 3` 触发按 ID 分组 → 提取输出 slice → MD5 比对

## 使用流程

### 步骤1：准备基础用例 CSV【必须】

基础用例 CSV 是 TTK 标准格式的普通用例（不含 batch 列），需包含以下必要列：

> **⚠️ CSV 格式要求（强制）**：基础用例 CSV **必须使用逗号 `,` 分隔、UTF-8 with BOM 编码**（`encoding='utf-8-sig'`），严禁使用 Tab 分隔。若上游传入的 CSV 为 PICT 原始输出（Tab 分隔），需先转换为逗号分隔再使用。

| 列名 | 说明 | 示例 |
|------|------|------|
| `testcase_name` | 用例名称 | `aclnnAdd_case001` |
| `api_name` | TTK API 名称 | `aclnnAdd` |
| `tensor_view_shapes` | 各 tensor 的 shape（嵌套 tuple） | `((4,1,3584),(4,1,3584))` |
| `tensor_dtypes` | 各 tensor 的 dtype | `('bfloat16','bfloat16')` |
| `input_data_ranges` | 各输入 tensor 的值域 | `((-1,1),(-1,1))` |
| `attributes` | 算子属性 | `{'alpha': 1.0}` |

#### 基础用例提供原则

基础用例的质量直接决定 batch 一致性用例的覆盖度和配对率：

**原则1：shape 多样化——跨用例共享部分轴维度**
- 提供**多组不同 shape** 的用例，但**刻意让部分用例在某些轴上维度相同**
- 例：case_A shape=`(128, 512)`, case_B shape=`(256, 512)` — 二者 axis=1 维度相同(512)，可在 axis=1 上配对
- ❌ 避免：所有用例 shape 完全不同 → 配对率 0%
- ❌ 避免：所有用例 shape 完全相同 → 无法验证不同 batch/seq 大小下的一致性

**原则2：batch 轴维度 ≥ 标准化 slice 长度**
- 作为 batch/seq 轴的维度**必须 ≥ 2**，维度 = 1 的轴会被自动跳过
- level0 跨用例配对：batch 轴维度 ≥ 标准化 slice 长度（默认 3），否则 slice 被截断导致 slice_shape 不一致
- level1 用例内比较：batch 轴维度需 ≥ 6 以容纳多段不同 slice

**原则3：dtype 覆盖完整**
- 基础用例应覆盖算子支持的**所有 dtype**
- 同一 dtype 需有多组不同 shape 的用例，以增加配对机会

**原则4：range 有效且多样化**
- range 必须有效：`min < max`，非 `inf`/`nan`/单点
- 相同 `(dtype, range, slice_shape)` 的用例才能配对

**原则5：非 batch 轴维度跨用例一致**
- 若两个用例非 batch 轴维度不同，即使 batch 轴维度相同也无法配对
- 建议：同一配对组的用例**仅变化 batch 轴维度，保持其余轴一致**

**原则6：属性一致性**
- 同一配对组内的用例，算子属性需一致，否则输出 shape 不同导致无法比较

**原则7：场景内配对（当上游启用 decode/prefill 拆分时）**
- 当上游 fa-test-design 启用了 L1 场景拆分（decode/prefill）时，基础用例会包含多个场景的 TTK CSV
- **decode 用例只能与 decode 用例配对，prefill 用例只能与 prefill 用例配对**，禁止跨场景配对
- 因为 decode（Q_S≤16）与 prefill（Q_S>16）的序列长度量级差异巨大，跨场景配对无业务意义
- 建议对每个场景的 TTK CSV 分别执行 batch 一致性生成，保持场景隔离

### 步骤2：生成 Batch 一致性用例【必须】

```bash
# 生成 level0 + level1 + level2（占比 L0:50% L1:30% L2:20%）
python3 scripts/generate_batch_consistency_cases.py \
    --input-csv base_cases.csv \
    --output-csv batch_consistency_cases.csv \
    --level 0,1,2 \
    --num-cases 100,60,40 \
    --op-type elementwise

# 仅生成 level0 跨用例配对
python3 scripts/generate_batch_consistency_cases.py \
    --input-csv base_cases.csv \
    --output-csv batch_cases.csv \
    --level 0 --num-cases 500
```

**参数说明**：

| 参数 | 必选 | 说明 |
|------|------|------|
| `--input-csv` | 是 | 基础用例 CSV 文件路径 |
| `--output-csv` | 是 | 输出 CSV 文件路径 |
| `--level` | 是 | 生成级别：`0`=跨用例，`1`=用例内，`2`=边界，可逗号组合 |
| `--num-cases` | 是 | 各级别用例数量，逗号分隔 |
| `--op-type` | 否 | 算子类型：`elementwise`/`reduce`/`matmul`/`softmax`/`multi_input`，默认 `elementwise` |
| `--standard-slice` | 否 | level0 标准化 slice，格式 `start,stop,step`，默认 `0,3,1` |
| `--seed-base` | 否 | seed 起始值，默认 1000 |
| `--batch-axes` | 否 | 手动指定 batch/seq 轴列表（逗号分隔），覆盖自动推断 |
| `--reduce-axes` | 否 | reduce 算子的 reduce 轴列表（逗号分隔） |

**算子类型与 batch/seq 轴规则**：

| 算子类型 | 可选 batch/seq 轴 | 限制条件 |
|---------|------------------|---------|
| `elementwise`（逐元素） | 所有轴 | 输入输出 shape 一致 |
| `reduce` | 非 reduce 轴 | `keepdims=False` 时输出 axis 需重新映射 |
| `matmul` | M 轴或 N 轴 | K 轴不可用；跨 case 需 K 轴 shape 一致 |
| `softmax` | softmax 轴之前的轴 | softmax 轴及之后不可用 |
| `multi_input` | 各输入的对应轴 | broadcast 轴（维度=1）不可用 |

### 步骤3：验证用例格式【必须】

```bash
python3 scripts/validate_batch_consistency.py \
    --input-csv batch_consistency_cases.csv \
    --check-type all
```

### 步骤4：覆盖度分析与配对观测【必须】

```bash
# 覆盖度分析 + 基础用例对比（推荐）
python3 scripts/analyze_batch_consistency_coverage.py \
    --input-csv batch_consistency_cases.csv \
    --base-csv base_cases.csv

# 查看哪些用例间配对成功了
python3 scripts/analyze_batch_consistency_coverage.py \
    --input-csv batch_consistency_cases.csv \
    --show-pairs

# 导出配对详情为 CSV
python3 scripts/analyze_batch_consistency_coverage.py \
    --input-csv batch_consistency_cases.csv \
    --export-pairs Level0_pairing_details.csv
```

**配对粒度**：按 **(seed, tensor_idx, axis, slice)** 组合键分组。同一 seed 在不同 tensor 位置是独立配对。`--export-pairs` 每行代表一个用例参与的一个配对场景。

**覆盖度分析维度（11项）**：

| 维度 | 说明 |
|------|------|
| 1. 层级分布 | level0/1/2 用例数 vs 占比要求(L0:50%/L1:30%/L2:20%) |
| 2. tensor 参与率 | 参与 batch 一致性测试的 tensor 比例 |
| 3. batch_axis 轴覆盖 | 各轴被选为 batch 轴的频次 |
| 4. slice 长度多样化 | 覆盖长度 1/2/4/6 等 |
| 5. slice 步长多样化 | 覆盖 step 1/2/3 等 |
| 6. seed 分组与配对率 | 用例级配对率 + 单seed粒度配对率 |
| 7. seed 唯一性检查 | seed-range/dtype/slice_len 冲突检测 |
| 8. dtype 覆盖分布 | 各数据类型使用频次 |
| 9. 用例内多 slice 覆盖 | level1 用例内多组比较覆盖率 |
| 10. 基础用例覆盖 | 基础用例被扩展为 batch 用例的比例 |
| **11. 测试场景描述表** | **列出每个配对场景的具体信息** |

### 步骤5：自动补充基础用例（可选，推荐）

当覆盖度分析显示 level0 配对率不足（孤立 signature 过多），可自动补充基础用例变体：

```bash
# 自动补充基础用例
python3 scripts/supplement_base_cases.py \
    --input-csv base_cases.csv \
    --output-csv base_cases_supplemented.csv \
    --op-type elementwise \
    --update-attrs \
    --max-supplements 300

# 用补充后的基础用例重新生成 batch 用例
python3 scripts/generate_batch_consistency_cases.py \
    --input-csv base_cases_supplemented.csv \
    --output-csv batch_consistency_cases.csv \
    --level 0,1,2 --num-cases 100,60,40 \
    --op-type elementwise
```

**原理**：对孤立 signature（仅 1 条用例），克隆该用例并调整 batch 轴维度大小（÷2 或 ×2），使新用例与原用例共享 signature，实现配对。

**补充原则**：
- **不修改 range**：保持原始 range 不变，不做 range 泛化
- **不修改 dtype**：每个 dtype 只覆盖原始用例的一种正常 range
- **只调整维度**：仅改变 batch 轴维度大小，使 slice_shape 匹配实现配对

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input-csv` | 原始基础用例 CSV | 必填 |
| `--output-csv` | 输出补充后基础用例 CSV | 必填 |
| `--op-type` | 算子类型 | `elementwise` |
| `--standard-slice` | level0 标准化 slice | `0,3,1` |
| `--update-attrs` | 自动更新 attributes 中的序列长度参数 | 关闭 |
| `--max-supplements` | 最多补充的用例数量 | `500` |
| `--target-group-size` | 目标组大小 | `2` |

> ⚠ 建议人工审核补充用例的 shape 和 attributes 是否合理。`--update-attrs` 会尝试等比例缩放序列长度参数，复杂场景可能需要人工微调。

### 步骤6：TTK 执行验证【必须】

```bash
# --seed 必须传非零正整数，用于固定输入数据
ttk --input-csv batch_consistency_cases.csv \
    --deterministic-level 3 \
    --seed 1234 \
    --soc-version Ascend910B
```

**`--seed` 说明**：必须传**非零正整数**（传 0 会导致固定种子模式不触发）。`--seed` 决定输入数据内容，与 CSV `batch_seed` 列独立。推荐固定一个值以保证可复现。

多 seed 轮跑可补充数值边界覆盖：
```bash
for seed in 1234 5678 9012 3456; do
    ttk --input-csv batch_consistency_cases.csv \
        --deterministic-level 3 \
        --seed $seed \
        --soc-version Ascend910B
done
```

## 输出 CSV 格式

生成的 CSV 包含 TTK 标准列 + batch 一致性三列：

```csv
testcase_name,api_name,tensor_view_shapes,tensor_dtypes,attributes,input_data_ranges,precision_tolerances,absolute_precision,inplace_input_indexes,batch_axis,batch_slice_info,batch_seed
```

每个 tensor 对应一个条目，`None` 表示该 tensor 不参与：

| 列 | 格式 | 示例 |
|----|------|------|
| `batch_axis` | 每 tensor 一个轴 tuple | `((0,),None,(0,))` → tensor 0 轴0, tensor 2 轴0 |
| `batch_slice_info` | 每 tensor 一个 slice tuple | `((((0,3,1),),None,((0,3,1),))` → 对应切片 |
| `batch_seed` | 每 tensor 一个 seed tuple | `(((3240,),),None,((3240,),))` → 相同 seed 共享数据 |

## 设计规则

### seed 分配规则

1. **相同 seed → 相同数据**：相同 seed + 相同 range + 相同 dtype + 相同 slice_shape → 生成完全相同的输入数据
2. **seed 全局唯一**：不同签名组（dtype/range/shape 不同）的 seed 不重叠，组间间隔 10
3. **seed 与 range 绑定**：相同 seed 必须设置相同 range

### level0 跨用例配对规则

1. 配对签名 = `(dtype, range, slice_shape)`，三者完全一致才能共享 seed
2. 使用固定标准化 slice（默认 `[0,3,1]` 长度3），最大化跨 case 配对率
3. 贪心选轴：选取使配对组最大的轴
4. 配对组按大小降序输出，孤立 case 排在最后

## 文件结构

```
batch_consistency_tc_design/
├── SKILL.md                                    # 本文件
├── reference/
│   └── batch_consistency_design.md             # 原始设计文档
├── scripts/
│   ├── generate_batch_consistency_cases.py     # 用例生成脚本
│   ├── validate_batch_consistency.py           # 验证脚本
│   ├── analyze_batch_consistency_coverage.py   # 覆盖度分析脚本
│   └── supplement_base_cases.py                # 基础用例自动补充脚本
└── sample/
    ├── aclnnAdd_base.csv                       # 示例基础用例
    ├── aclnnAdd_batch_consistency.csv          # 示例输出
    └── README.md                               # 示例说明
```

## 技能文档

- [batch_consistency_design.md](reference/batch_consistency_design.md) — Batch/Seq 一致性设计文档
