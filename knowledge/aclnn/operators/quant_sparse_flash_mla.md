---
module: quant_sparse_flash_mla
description: aclnnQuantSparseFlashMla 的 softmaxScale=1/√(q 的 head-dim，即 D 轴) 等取值语义性质
triggers:
  - kind: operator_name_eq
    value: "aclnnQuantSparseFlashMla"
depends_on: []
---

# 模块 quant_sparse_flash_mla（按需加载）

> 仅按 `operator_name=="aclnnQuantSparseFlashMla"` 触发，不扩散到其它算子。

## softmaxScale（double 标量）

- 文档定义：`softmaxScale = 1 / sqrt(D)`（"建议值为 1/√D，其中 D 为每个注意力头的维度"；
  示例代码 `1.0 / sqrt(static_cast<double>(D))`）。
- **张量名与轴命名（关键）**：
  - 该算子的 query 张量参数名是 **`q`**（不是 `query`）；文档把 head-dim 记作 `qD`。
  - dim_axes `smla_family` 场景里 head-dim 使用的**轴名是 `D`**（`q` 的布局为
    `[B, Q_S, N, D]` / TND `[T, N, D]`）。文档 `qD` 对应 dim_axes 的 `D`。
- 因此取值用通用字段 `value_expr` 表达，引用 **`q.D`**：

  ```json
  "softmaxScale": {
    "...": "...",
    "value_expr": {
      "value": "1/sqrt(q.D)",
      "src_text": "建议值为1/√D，其中D为每个注意力头的维度",
      "type": null
    }
  }
  ```

- 该值随 D 逐用例变化，**禁止**用 `allowed_range_value` 枚举/区间（会退化成随机区间或固定值）。
- 前提：`q` 由 dim_axes `smla_family` 布局直接管理（布局张量键为 `q`，轴
  `[B, Q_S, N, D]` / TND `[T, N, D]`），因此 `q.D` 可直接求值；不要按文档 `qD` 字面
  写进 `value_expr`（求值器只认 dim_axes 轴名 `D`）。
- `value_expr` 支持：`+ - * / **`、`sqrt()/abs()`、`tensor.axis`、`tensor.shape[i]`、已解标量名。

## 经验约束：qS <= oriKvS（原始 KV）

- 经验/大模型常见场景：query 序列长度 `qS` 不应超过原始 KV 序列长度 `oriKvS`，即
  **`qS <= oriKvS`**（`qS`、`oriKvS` 是 dim_axes `smla_family` 场景的轴）。
- **该关系是 dim_axes 轴级关系，不要写进 `constraints_in_parameters` 的 shape 表达式**：
  DSV4 prefill 的 KV 布局恒为 `PA_BBND`，`q`（TND）形状为 `[qT, qN, kvD]`，
  `oriKvOptional`（PA_BBND）形状为 `[oriKvBlockNums, oriKvBlockSize, kvN, kvD]`，
  `qS`/`oriKvS` 都不是张量维度，Z3 无法从 shape 稳定表达该关系。提取时只做识别/记录与
  提示，**禁止臆造不可执行的 expr**；实际应由 dim_axes 场景轴保证（例如
  `asserts: ["qS <= oriKvS"]` 配合派生轴/范围，或断言失败重采样）。
- `cmpKvS = oriKvS // cmpRatio` 是压缩 KV 长度，可能小于 `qS`；本条经验约束只针对原始 KV
  `oriKvS`，不要求 `qS <= cmpKvS`。
