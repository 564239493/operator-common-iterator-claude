---
module: fused_infer_attention_score_v5
description: aclnnFusedInferAttentionScoreV5 的 scaleValue=1/√(query 的 D 轴) 等取值语义性质
triggers:
  - kind: operator_name_eq
    value: "aclnnFusedInferAttentionScoreV5"
depends_on: []
---

# 模块 fused_infer_attention_score_v5（按需加载）

> 仅按 `operator_name=="aclnnFusedInferAttentionScoreV5"` 触发，不扩散到其它算子。

## scaleValue（双精度标量）

- 文档定义：`scaleValue = 1 / sqrt(d)`（"公式中 d 开根号的倒数"，文档示例 `1 / sqrt(headDims)`）。
- `d` 是 **query 的 head-dim**，即 dim_axes 的 **D 轴**（`D = H / numHeads`）。
- 该值随 D 逐用例变化，**不能**用 `allowed_range_value` 枚举/区间（会退化成随机区间或固定值），
  必须用通用字段 `value_expr` 表达，由生成器在 shape 解析后求值：

  ```json
  "scaleValue": {
    "...": "...",
    "value_expr": {
      "value": "1/sqrt(query.D)",
      "src_text": "公式中d开根号的倒数（d=query的head-dim即D轴）",
      "type": null
    }
  }
  ```

- 布局无关：`D` 用 dim_axes 命名轴 `query.D`（BNSD/BSND/TND/BSH 都可用），**不要**按
  inputLayout 写 shape 下标，也不要落成固定枚举/随机区间。
- `value_expr` 支持语法：`+ - * / **`、`sqrt()/abs()`、`tensor.axis`、`tensor.shape[i]`、
  已解标量名（白名单求值）。其它"某轴的根号倒数/1/√(d)"类标量同样适用本机制。
