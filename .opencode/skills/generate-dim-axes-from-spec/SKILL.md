---
name: generate-dim-axes-from-spec
description: 从算子文档+网络规格xlsx表格生成dim_axes.json配置，适用于有"网络与网络泛化用例支持规格"表格的attention/flash类算子（QFA/SMLA/QBSA/MlaProlog等）。触发关键词：生成dim_axes配置、dim_axes.json、网络泛化用例规格、xlsx表格配置、场景轴配置。
---

# 从算子文档+xlsx规格表生成 dim_axes.json 配置

## 适用场景

算子有配套的"网络与网络泛化用例支持规格"xlsx表格，需要根据表格列划分场景，生成 `dim_axes.json` 的 profile 配置。

## 输入

1. **算子文档** `.md`（含产品支持情况、参数说明、约束说明、layout匹配关系表）
2. **规格xlsx**（含对应算子的sheet，如 QFA/MlaProlog/SMLA/QBSA等）

## 输出

`agent/generators/configs/dim_axes.json` 中新增或补全 profile 的 scenes 配置。

## 步骤

### 1. 读取xlsx表格

```bash
.venv/Scripts/python.exe scripts/parse_xlsx_sheet.py --xlsx "<xlsx路径>" --sheet <sheet名>
```

表格结构：3行表头（大类/网络场景/粒度）+ N行维度行 × M列数据列。

**场景划分严格按表格的网络场景列**：
- 每个网络场景列（如"GQA prefill(大语言训练)"/"GQA prefill(大语言推理)"/"GQA decode(大语言)"/"多模生成"/"推荐(prefill推理)"等）对应**一个** dim_axes scene
- **不要自行合并或概括**（如不要把"训练"和"推理"合并成"prefill"）
- 场景名直接用表格里的网络场景名（去掉"重点"/"非重点"等标注）

**轴取值按网络泛化列的最大范围填**：
- 每个网络场景列下有"典型网络"和"网络泛化"两列
- **取"网络泛化"列的值**（典型网络的值通常在网络泛化范围内，无需单独考虑）
- 泛化列如果是区间（如 `1~256`），填 `range: [1, 256]` + `typical` 取区间内的代表性值
- 泛化列如果是枚举（如 `128/256`），填 `typical: [128, 256]`

### 2. 读取算子文档，提取轴命名和约束

从 `.md` 提取：
- **产品支持情况**：确定支持设备
- **参数说明表**：每个 tensor 的 shape 定义（如 `(Q_T, Q_N, D)`），**轴名严格按文档命名**
- **约束说明**：轴的范围约束（如 `65536 > B > 0`、`Q_N % KV_N == 0`、`D仅支持64/72/128/256`）
- **layout匹配关系表**：合法的 layout 组合
- **descale shape匹配关系表**：不同 quant_mode 下 descale 的具体 shape

### 3. 参考已有正常工作的场景模板

读取已验证通过的场景配置（如 `QFA GQA prefill` / `SMLA DSV4 prefill`）作为结构模板，保留：
- `layout_params`（组合布局用 `["layout_q", "layout_kv"]`，单布局用 `"layout_param": "layout_q"`）
- 轴的派生链：`Smax → S → T = B * S`
- `attr_axes`、`shape_key_params`、`shape_variants`、`csv_attr_axes` 等高级字段
- layouts 的组合命名规则（`TND_TND`/`TND_PA_BBND` 等）

### 4. 逐场景生成配置

对每个网络场景列：

#### 4.1 轴建模（Smax-first，参考SMLA）

**轴名严格按算子文档命名**，不自行改名。

```json
"axes": {
  "B": {<从xlsx batchsize行取典型值和range>},
  "B1": {"expr": "B + 1"},
  "Q_Smax": {<从xlsx query seqlen行取典型值>},
  "Q_S_slack": {"expr": "Q_Smax // 8"},
  "Q_S": {"expr": "Q_Smax - Q_S_slack"},
  "KV_S_gap": {"typical": [<大部分场景gap小，少量gap大>]},
  "KV_Smax": {"expr": "Q_Smax + KV_S_gap"},
  "KV_S": {"expr": "Q_S + KV_S_gap"},
  "Q_T": {"expr": "B * Q_S"},
  "KV_T": {"expr": "B * KV_S"},
  "Q_N": {<从xlsx n_q行>},
  "G": {<从xlsx G行>},
  "KV_N": {"expr": "Q_N // G"},
  "D": {<从xlsx headdim行>},
  "D_g": {"expr": "(D + 63) // 64"},
  "D_g16": {"expr": "D // 16"},
  "D_g32": {"expr": "D // 32"},
  "Bs": {<从xlsx PA blocksize行>},
  "Bs_g16": {"expr": "Bs // 16"},
  "Bs_g64": {"expr": "Bs // 64"},
  "Bn": {"expr": "((KV_Smax + Bs - 1) // Bs) * B"},
  "Bn_b": {"expr": "(KV_Smax + Bs - 1) // Bs"},
  "KV_T64": {"expr": "B * ((KV_S + 63) // 64)"}
}
```

**关键原则**：
- **Smax-first**：采样 `Smax`，派生 `S = Smax - slack`，再 `T = B * S`
- **T = B * S**（等长均分假设）
- **Bn = ceil(Smax/Bs) * B**（block_nums 从 Smax 派生，不从 T 派生）
- **G 独立采样，KV_N = Q_N // G 派生**（保证 Q_N%G==0 且 G<=16）
- **KV_S_gap 表达"大部分QS=KVS"**：typical 列表里放大量小值+少量大值

#### 4.2 asserts

```json
"asserts": [
  "Q_N % G == 0",
  "G > 0",
  "G <= 16",
  "Q_N <= 128",
  "B <= 256",
  "Q_S > 0",
  "KV_S > 0",
  "Q_S < Q_Smax",
  "Bn >= 1"
]
```

**注意**：`D == 64 or D == 128` 这种 `or` 链会被校验器拒绝（BoolOp），改用 typical 列表限定值域。

#### 4.3 layouts（按文档 layout 匹配关系表）

组合布局命名：`layout_q_value + "_" + layout_kv_value`（如 `TND_TND`、`TND_PA_BBND`）。
- 每个 layout 的 tensor→轴序列严格按文档参数说明表的 shape 定义
- PA 布局（PA_BBND/PA_BNBD/PA_NZ）的 k/v shape 用 `Bn`/`Bs`
- descale shape 按 quant_mode 和 layout 的匹配关系表取
- 所有 layout 必须包含相同的 tensor 集合（校验器强制）

#### 4.4 高级字段（参考已有正常工作场景）

```json
"attr_axes": {"max_seqlen_q": "Q_Smax", "max_seqlen_kv": "KV_Smax"},
"shape_key_params": ["quant_mode"],
"shape_variants": [
  {"when": {"quant_mode": 0}, "tensors": {"q_descale": [1], "k_descale": [1], "v_descale": [1]}}
],
"csv_attr_axes": ["Q_Smax", "Q_S", "KV_Smax", "KV_S"]
```

### 5. match.operators

```json
"operators": ["<文档stem>", "<torch算子名>", "<通配符>"]
```

**必填文档stem**（PLAN阶段用 `Path(doc).stem` 发现profile）。

### 6. 验证

```bash
.venv/Scripts/python.exe scripts/validate_dim_axes.py --operator <算子名> --list-scenes
.venv/Scripts/python.exe scripts/validate_dim_axes.py --operator <算子名> --scene "<场景名>"
```

每个场景必须 exit 0。常见错误：
- `assert 含不允许的语法节点 BoolOp`：删掉 `or` 链断言，改用 typical 限定值域
- `引用未定义轴`：layouts 里引用了 axes 里没定义的轴
- `typical 必须是 >=1 的整数`：typical 列表里不能有 0
- `轴模型含未知字段`：`typical_perc` 只对 part1/part2 分块轴有效，简单轴不能用

## 各场景差异点（从xlsx列读取）

每个 sheet 的网络场景列不同，必须逐列读取，不能预设。以下是 QFA sheet 的示例（FA sheet 有 6 列，FIA sheet 有 11 列，以此类推）：

| 维度行 | GQA prefill(大语言训练) | GQA prefill(大语言推理) | GQA decode(大语言) | 多模生成 | 推荐(prefill推理) | Perfill推理(D不等长) |
|--------|------|------|------|------|------|------|
| batchsize | 1~256 | 1~256 | 1~256 | 1~256 | 29~32 | 1~256 |
| query seqlen | ... | ... | ... | ... | ... | ... |
| ... | ... | ... | ... | ... | ... | ... |

**每个网络场景列对应一个 scene，轴取值取该列"网络泛化"子列的值。**

## 关键约束

1. **场景划分严格按表格网络场景列**：表格有几列网络场景就建几个 scene，不自行合并/概括。
2. **轴名严格按文档命名**：文档里叫 `B` 就叫 `B`，叫 `Q_T` 就叫 `Q_T`，不自行改名。
3. **轴取值按网络泛化列的最大范围填**：典型网络列仅作参考（其值通常在网络泛化范围内）。
4. **Smax-first**：采样 `Smax`，派生 `S`，再 `T = B * S`，不能用 T-first 反推 S。
5. **T = B * S**（等长均分假设），**Bn = ceil(Smax/Bs) * B**（block_nums 从 Smax 派生）。
6. **组合布局命名**：`layout_q_value + "_" + layout_kv_value`。
7. **文档stem必须列入operators**：否则PLAN阶段发现不了profile。
8. **assert 不允许 BoolOp 链**：`D == 64 or D == 128` 会被拒，改用 typical 限定值域。
9. **内存约束**：typical/range 取值要考虑单张量 2^31 元素上限，大 Q_Smax × 大 B × 大 Q_N × 大 D 组合可能超限。