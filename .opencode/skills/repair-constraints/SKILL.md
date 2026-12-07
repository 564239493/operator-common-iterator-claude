---
name: repair-constraints
description: 根据 constraint_check.json 对当前 constraints.json 做最小范围修复，供 constraint-repairer 使用。
---

# 约束精准修复

## 输入与边界

读取调度消息指定的当前轮 `constraints.json`、`constraint_check.json`、算子文档及存在的
场景/补充/冲突证据。只修复报告中状态为 `open` 或 `unfixed` 的问题。

强制边界：

- 不从文档重新完整提取 constraints；
- 不复制上一轮或其他 run 的 constraints；
- 不修改报告未指出的约束；
- 不修改 `constraint_check.json`，尤其不能把问题标为 fixed；
- 对同一问题采用满足文档与补充证据的最小改动；
- 修复一个数组元素时避免改写、重排无关数组元素；
- 修复条目必须保留原 `id`；修复中新增的约束条目必须分配新 `id`
  （当前最大编号 +1，全局唯一）。
- `src_txt_line`（文档快照行号数组）为溯源字段：修复保留原条目时原样保留，新增条目
  必须带该字段（从 `inputs/` 快照核实），来源条款不变时保持原值。
- `allowed_range_value.src_text` 以 `fallback_range:` 开头的条目，不是文档摘录，是知识模块 `non_tensor_fallback_range` 给的建议取值范围（提取器写进来的）。
  怎么处理：
  - issue 没提到这个参数 → 不要动它；
  - issue 说这个范围把文档允许的取值挡住了 → 先 skill 加载 `aclnn-non-tensor-fallback-range`，按它 §何时用 的规则处理：
    优先把上下限放宽，让那个取值落在范围内；实在放不进去（说明这个参数本来就不该套建议范围）就把这条建议范围删掉；
  - 不管怎么改，`src_text` 都保持 `fallback_range:` 开头，不要改得像文档摘录。
- 关键字参数名（`keyword.iskeyword`，如 `from`）相关修复：表达式层使用 `<参数名>_`
  别名（如 `from_.range_value <= to.range_value`），`relation_params`、参数卡 key、`id`
  与执行层参数名仍用真实名 `from`；不得因参数名是关键字而继续降级 `description`。

**知识 skill 按需加载**：待修复问题涉及量化、NZ/格式、广播、dtype 推导等主题时，
先 skill 加载对应 `aclnn-*` / `torch-npu-*` 知识 skill（description 按信号匹配）再
修复，修复表达必须符合 skill 中的规则。

**dim_axes 相关修复边界**（报告问题涉及 dim_axes / shape_axes 时）：
- `shape_axes` 错误按文档 shape 语义改（token 只用场景可用轴名或整数）；不得改
  dim_axes 布局，也不得给已覆盖张量补 `shape_axes`。
- 文档约束与 dim_axes 固定形状冲突时，**只收窄离散参数取值域**；禁止删除/放宽文档
  约束，禁止新增文档不存在的约束。若只能靠放宽文档才能满足，保留 issue 并注明需从
  dim_axes 侧收窄，不得擅自放宽。

## 修复和校验

1. 按 issue id 逐项定位当前文件行和约束。
2. 用 edit 直接修改当前 `constraints.json`。
3. 运行 `python scripts/validate_operator_rule.py <constraints>`。
4. 运行 `python scripts/normalize_constraints.py <constraints>`。
5. 运行 `python scripts/validate_artifacts.py constraints <constraints>`。
6. 运行 `python scripts/diff_constraints_by_id.py <baseline> <constraints>`：exit 2
   （同一份约束内容换 id / 重新编号）= 违反原位修改约定，必须改回按 id 原位修复。
   `<baseline>` 用本迭代 `constraints.json.pre_update`（反馈轮）或上一轮
   constraints.json（首轮 CHECK/REPAIR）。`modified` 条目应限于本次修复的 issue 对应
   id，新增条目必须为新分配 id。
7. 结构失败只修正本次改动，最多三次；无法安全修复时停止并保留 issue 未关闭。
7. 返回尝试的 issue id；随后必须由新的 constraint-checker 上下文执行下一轮完整复检。
