---
name: fused-op-non-conti-tensor-design
description: 非连续Tensor用例生成技能。从基础用例（CSV或xlsx）中提取view_shape，生成transpose/broadcast/slice/asstrided四种非连续场景的测试用例，输出storage_shape、offsets、strides参数。支持--target-axes约束非连续轴、--non-contiguous-tensors指定部分tensor做非连续。当需要以下任务时使用：(1) 生成非连续Tensor测试用例；(2) 构造transpose/broadcast/slice/asstrided场景；(3) 获取Tensor的storage_shape、offsets、strides参数；(4) 生成指定轴或指定tensor的非连续用例；(5) 校验生成结果的非连续约束与准确度。
---

## ★ 归一化补充：基于功能 raw_case 生成（优先，非TTK）

> 本 skill 支持两种输入：① TTK 基础用例（旧）；② **功能设计 raw_case（推荐，与功能 subagent 归一）**。上游为功能设计时采用本模式。

- **输入**：功能 raw_case（`L0_{op}_22 / L1_{op}_22 / L1_{op}_33_raw_cases.csv`）。
- **基准选择（强制：因子最小覆盖）**：贪心挑选**最少**用例覆盖 `layout_q / layout_kv / layout_out / dtype(quant_mode) / mask_mode / return_softmax_lse / Q_S==KV_S 关系 / GQA`，每值至少一次；挑选手册 `functional/design/base_selection_mincover.md`。
- **输出（raw_case 格式，非TTK）**：保留功能 raw_case 原有逐 Tensor 列，追加 `noncontig_scene` 与 `k_cache_storage_shape / k_cache_offsets / k_cache_strides`（**仅 k_cache 支持非连续**，非连续轴限 axis0，兼容 PA_BBND/PA_BNBD/PA_NZ）；scene 覆盖 `slice/slice_step2/broadcast/asstrided`。不输出 TTK 列。


# 非连续 Tensor 用例生成

本技能用于生成各种非连续 Tensor 场景的测试用例，配合 aclnn 接口用例生成非连续 Tensor 测试场景。

## ⚠️ 重要前提

**本技能依赖 ascendc-st-design 技能生成的基础用例，不能独立使用。必须先使用 ascendc-st-design 技能生成基础用例后，才能使用本技能。**

## 输出目录约定

**所有生成结果统一输出到 `result/` 目录**，不在技能根目录散落文件。使用 `--output` 指定路径或依赖默认 `--output-dir result`。

## 核心工作流程

### 步骤1：确认基础用例【必须】

确保已有 ascendc-st-design 生成的基础用例文件（CSV 或 xlsx 格式），其中包含 `tensor_view_shapes` 字段。

> **⚠️ CSV 格式要求（强制）**：当基础用例为 CSV 格式时，**必须使用逗号 `,` 分隔、UTF-8 with BOM 编码**（`encoding='utf-8-sig'`）。严禁使用 Tab 分隔。若上游 fa-test-design 生成的 raw_cases/ttk 为逗号分隔 CSV，直接传入即可；若为 PICT 原始输出（Tab 分隔），需先转换为逗号分隔。

> **⚠️ TTK 用例自动发现（强制）**：当上游 fa-test-design 启用了 L1 场景拆分（decode/prefill）时，会生成多个 TTK CSV 文件（如 `{op}_L1_decode_ttk.csv`、`{op}_L1_ttk.csv`、`{op}_L1_33_ttk.csv`）。本技能**必须对所有 TTK CSV 逐一执行非连续生成**，不能遗漏 decode 场景的 TTK。建议用通配符批量处理：
> ```bash
> for ttk in {op}_tests/st/testcases/*_ttk.csv; do
>   python scripts/generate_non_contiguous_tensor.py \
>     --csv "$ttk" --operator-name {op} --skip-support-check \
>     --output result/$(basename "$ttk" .csv)_non_contiguous.csv
> done
> ```

### 步骤2：运行生成脚本

使用 [`generate_non_contiguous_tensor.py`](scripts/generate_non_contiguous_tensor.py:1) 从基础用例文件读取 view_shape，生成非连续 Tensor 参数并输出新 CSV。

```bash
python scripts/generate_non_contiguous_tensor.py \
    --csv <基础用例文件路径.csv或.xlsx> \
    --operator-name <算子名称> \
    --skip-support-check \
    --output result/<算子名称>_non_contiguous.csv
```

脚本自动：
- 从基础用例的 `tensor_view_shapes` 字段提取每个 tensor 的形状
- 为每个支持的 tensor 随机选择非连续场景（transpose/broadcast/slice/asstrided）
- 生成 `tensor_stroage_shapes`、`tensor_view_offsets`、`tensor_view_strides`
- 继承基础用例的其他字段（dtypes、attributes 等）

### 步骤3：验证生成结果【推荐】

使用归档的通用校验脚本 [`verify_non_contiguous.py`](scripts/verify_non_contiguous.py:1) 检查生成用例的非连续参数正确性与约束满足度：

```bash
# 基础验证（仅维度一致性 + 无OOB）
python scripts/verify_non_contiguous.py result/<生成的CSV路径>

# 完整验证（额外检查非连续tensor确实非连续、连续tensor确实连续、非连续轴⊆target-axes）
python scripts/verify_non_contiguous.py result/<生成的CSV路径> \
    --non-contiguous-tensors 1,2,4,5 --target-axes 0,1
```

校验脚本输出：通过率（如 408/408）、准确度（如 100.00%）、覆盖的场景分布、各tensor实际非连续轴分布。退出码 0 表示全部通过，1 表示有失败项。

## 非连续 Tensor 场景说明

| 场景 | 原理 | 特点 |
|------|------|------|
| **transpose** | 转置storage_shape后转置得到view_shape | storage_shape维度顺序与view_shape相反，strides不连续 |
| **broadcast** | storage=1元素，stride全设0 | 所有元素指向同一存储位置，strides全为0 |
| **slice** | 从大storage切片得到view_shape | stride=步长，offset=起始点（仅支持1D tensor） |
| **asstrided** | 用as_strided随机构造 | strides随机但满足容量约束，可生成各种非连续模式 |

## CLI 参数详解

### 必填参数

| 参数 | 说明 |
|------|------|
| `--csv` | 基础用例文件路径（**支持 CSV 和 xlsx 格式**），来自 ascendc-st-design |
| `--operator-name` | 算子名称 |

### 输出控制

| 参数 | 说明 |
|------|------|
| `--output` | 输出CSV文件路径（可选，默认输出到 output-dir） |
| `--output-dir` | 输出目录（默认 `result`） |

### 生成模式

| 参数 | 说明 |
|------|------|
| `--mode` | `input_output`（默认）：输入输出都非连续；`input_only`：仅输入非连续，输出保持连续 |

### 场景控制

| 参数 | 说明 |
|------|------|
| `--target-axes` | 指定非连续只发生在哪些轴，如 `0,1`。broadcast把目标轴stride设0其余连续；asstrided保证非连续轴∈target_axes（不满足重试）；transpose优先转目标轴；slice_axis∈target_axes |
| `--exclude-broadcast` | 排除broadcast场景。与`--target-axes`搭配时确保只生成指定轴的间隔式非连续 |
| `--non-contiguous-tensors` | 指定哪些tensor索引做非连续，如 `1,2,4,5`。**未指定的tensor保持连续**。适用于只需部分tensor（如KV cache）做非连续的场景 |
| `--tensor-index` | 指定单个tensor索引使用特定场景（需配合`--specified-scene`） |
| `--specified-scene` | 指定场景：`transpose`/`broadcast`/`asstrided`/`slice_s0_step1`/`slice_s0_step2`/`slice_s2_step1`/`slice_s2_step2` |
| `--tensor-config-file` | JSON配置文件，细粒度配置每个tensor的场景参数（优先级最高，覆盖--tensor-index/--specified-scene） |

### 非连续支持预查

| 参数 | 说明 |
|------|------|
| `--md-file` | aclnn接口文档路径，用于预查tensor是否支持非连续。不指定时自动查找 `inputs/{operator_name}/docs/{operator_name}.md` |
| `--skip-support-check` | 跳过预查，默认所有tensor支持非连续（推荐测试阶段使用） |

**预查策略**：默认保守策略（无文档=不支持），`--skip-support-check` 启用激进策略（全部支持）。推荐使用 `--skip-support-check` 除非有明确的接口文档。

## 典型用法示例

### 基础用法：全部tensor随机非连续

```bash
python scripts/generate_non_contiguous_tensor.py \
    --csv inputs/{op}/tests/st/testcases/{op}_L0_test_cases.csv \
    --operator-name {op} --skip-support-check
```

### 指定轴非连续（如仅axis0/axis1）

```bash
python scripts/generate_non_contiguous_tensor.py \
    --csv <基础文件> --operator-name {op} \
    --target-axes 0,1 --skip-support-check
```

### 指定轴 + 排除广播（仅间隔式非连续）

```bash
python scripts/generate_non_contiguous_tensor.py \
    --csv <基础文件> --operator-name {op} \
    --target-axes 0,1 --exclude-broadcast --skip-support-check
```

### 指定部分tensor做非连续（如KV cache场景）

```bash
python scripts/generate_non_contiguous_tensor.py \
    --csv <基础文件.xlsx> --operator-name {op} \
    --non-contiguous-tensors 1,2,4,5 \
    --target-axes 0,1 --exclude-broadcast --skip-support-check
```

### 指定单个tensor使用特定场景

```bash
python scripts/generate_non_contiguous_tensor.py \
    --csv <基础文件> --operator-name {op} \
    --tensor-index 1 --specified-scene transpose --skip-support-check
```

### 使用配置文件细粒度控制

```bash
python scripts/generate_non_contiguous_tensor.py \
    --csv <基础文件> --operator-name {op} \
    --tensor-config-file /tmp/tensor_config.json --skip-support-check
```

配置文件格式见 [`references/tensor_config_example.json`](references/tensor_config_example.json:1)。

## 输出格式

生成的 CSV 与基础用例格式兼容，新增/修改以下字段：

| 字段 | 说明 |
|------|------|
| `testcase_name` | `{原始用例名}_non_contiguous_{场景名}`（场景名：slice/transpose/broadcast/asstrided；多tensor不同场景时直接按字母序拼接实际场景名，如 `asstrided_slice_transpose`；全连续为 `continuous`） |
| `tensor_stroage_shapes` | 非连续参数：存储形状 |
| `tensor_view_offsets` | 非连续参数：偏移量 |
| `tensor_view_strides` | 非连续参数：步长 |

其他字段（`tensor_view_shapes`、`tensor_dtypes`、`attributes`、`output_tensor_indexes` 等）从基础用例继承。

**生成规则**：
- 每个基础用例生成 1 条非连续用例
- 每个支持的 tensor 独立随机选择场景（可不同）
- 不支持非连续的 tensor（或不在 `--non-contiguous-tensors` 列表中的）使用连续参数

## 校验脚本

| 文件 | 用途 |
|------|------|
| [`scripts/verify_non_contiguous.py`](scripts/verify_non_contiguous.py:1) | 通用校验：维度一致性、无OOB、非连续tensor约束（非连续轴⊆target-axes）、连续tensor保持连续、场景分布统计。支持 `--non-contiguous-tensors` 和 `--target-axes` 参数，适用于任意算子的生成结果校验 |

## 参考文件

| 文件 | 说明 |
|------|------|
| [`references/tensor_config_example.json`](references/tensor_config_example.json:1) | Tensor场景配置文件示例（JSON格式） |
| [`references/aclnnAdd_l0_test_cases.csv`](references/aclnnAdd_l0_test_cases.csv:1) | 基础用例CSV格式示例 |
