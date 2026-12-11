---
module: dim_axes
scope: feature
description: dim_axes 场景轴取值模型、未覆盖张量 shape_axes 与「dim_axes 优先且只收窄」派生规则
default_load: false
triggers:
  - kind: doc_contains
    value: "dim_axes|axis_pick|layout_pick"
depends_on: [expression_language]
---

# dim_axes 场景模型（派生规则）

> 本模块只给派生规则；dim_axes.json 的字段定义以 `agent/generators/configs/dim_axes.json`
> 与 `agent/generators/operator_param_models/dim_axes.py` 为准，不在此复制 schema。

## 1. 模型定位

- **axes**：每个场景一套轴的取值模型（`typical` 典型值 / `ranges` 区间（可多段）/
  `expr` 派生轴 / 分区轴）。它只描述「每个轴可以取什么值」，与具体参数名弱相关。
- **分区轴**：轴的取值对象不再写 `typical`/`range`，而是写成
  `{part1: {typical, range, typical_perc}, part2: ..., ...}`——把整体取值范围拆成多个
  不重叠的小区间。生成时用例在子区间之间**均分轮转**（`scheduled` 下
  `part = 序号 % 子区间数`），命中子区间后再按 `typical_perc`（默认 0.6）取该子区间
  `typical` 中的值，否则在 `range` 内随机取值；`typical` 必须落在本子区间内。
- **layouts**：只描述**部分**算子张量在该布局下的轴排列顺序（张量名 → 轴 token 序列）。
  不是所有张量都必须在 layouts 中。
- **axis_pick / layout_pick**：`scheduled` 时按典型值→区间代表值→段内随机推进；
  `round_robin` 布局按用例序号轮转。

## 2. 未在 layouts 声明的张量

- dim_axes `layouts` 之外、但文档给出 shape 轴的张量（如 `learnableSink=(Q_N)`、
  `pseShift`、左/右 padding、公共前缀），由**约束提取**产出参数卡 `shape_axes`
  （token 用场景轴名或整数常量，如 `["N"]`、`["B","N","S","S_k"]`、`[1]`）。
- 生成阶段用 `shape_axes` + 当前场景轴取值组装 shape；无 `shape_axes` 才回退文档/角色
  shape。**不得**因张量不在 layouts 就 fail-closed，也**不得**为了覆盖它去改 dim_axes
  布局或把它一律置空。
- 已由 layouts 覆盖的张量不再写 `shape_axes`。

## 3. dim_axes 优先且只收窄

- 命中 dim_axes 时，**以 dim_axes 场景定义的张量形状为权威**。
- 文档提取的约束与之冲突时：
  1. **禁止删除/放宽**文档约束；
  2. **禁止新增**文档不存在的约束；
  3. 只允许把相关**离散参数取值域**收窄为与 dim_axes 固定形状可满足的子集
     （例：场景 `attenMask` 固定 2048×2048 时，`sparseMode` 去掉需要完整 S×S mask 的
     0/1 模式）。
- 若文档约束比 dim_axes 更严（如需某张量维度为常量），应从 **dim_axes 侧收窄**轴值/
  布局，不得放宽文档；收窄后仍不可满足则报告冲突，禁止臆造或扩大。

## 4. 单布局单形状局限

一个布局只能给张量一种形状，无法表达按参数分支的多形状张量（典型：`attenMask` 在
`sparseMode` 0/1 需完整 `S×S`、2/3/4 需固定 2048×2048）。此时必须：

- 在 dim_axes 场景里选定一个 regime（如把 `attenMask` 固定为 `[2048,2048]`），并让
  参数取值域与之相容；或
- 在场景参数取值阶段用 `param_modes` 把冲突参数收窄到该 regime；必要时拆分不同
  scene 分别覆盖不同 regime。

不要指望在生成/检查阶段靠放宽文档约束兜底。

## 5. 覆盖与用例数

- `required_cases = max(布局数, 各轴 coverage_schedule 长度)`，其中 coverage_schedule =
  典型值 + 每个区间段代表值（段下界）；分区轴的 coverage_schedule 为「每个子区间一个
  代表值」，因此需要至少「子区间数」条用例才能均分覆盖每个小区间。
- `--case-count` 是每平台总数；多场景时按场景数均分。低于 `required_cases` 时生成会
  fail-closed 报错（`ZERO_CASES_GENERATED`），不得静默少覆盖。

## 6. 场景派生值提升为 CSV attributes（`csv_attr_axes`）

当算子需要把**场景派生的边界值**（典型是 `qSmax`/`oriKvSmax`/`cmpKvSmax`）交给
TTK `--csv-plugin` 使用时，不要靠模型在生成阶段"记得填"，也不要把它们复制成新的
input 参数。走确定性声明 + 转换器注入：

1. 在 dim_axes 场景对象上声明要提升的轴名（必须已在 `axes` 中定义）：
   ```json
   "csv_attr_axes": ["qSmax", "oriKvSmax", "cmpKvSmax"]
   ```
2. 生成阶段（`scripts/generate_cases.py`）从选中的场景并集收集这些轴名，透传给
   `scripts/atk_to_ttk_aclnn.convert_file(..., attr_axes=...)`。
3. 转换阶段从每个 case 的 tensor `axis_values` 取出同名轴值，**合并进 TTK CSV
   `attributes`**（不覆盖签名已有属性）。`axis_values` 本就在 `cases.json` 里，
   无需重复建模。
4. csv-plugin 从 `kwargs`/attributes 读到这些 Smax 后即可生成非等分
   `cu_seqlens`/`seqused`（每段 `<= Smax`、至少一段 `== Smax`、末值 `== 总长`）；
   若担心 ttk 对未知属性敏感，插件消费后可自行 pop。

校验：`scripts/validate_dim_axes.py` 会拒绝引用未定义轴的 `csv_attr_axes`；
需要覆盖该约定时改 dim_axes 场景声明，不要在转换器里硬编码算子名。
这是**确定性**通道，不依赖提示词/知识命中，避免"命中未应用"式遗漏。
