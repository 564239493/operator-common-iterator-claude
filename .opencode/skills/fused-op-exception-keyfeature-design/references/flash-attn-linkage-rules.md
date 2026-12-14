# flash_attn 算子联动修改规则（算子特定参考）

本文档记录 flash_attn 算子的完整联动依赖关系，供 keyfeature 用例生成时参考。

## 联动依赖表

| 关键轴变化 | 联动参数 | 联动规则 |
|:---|:---|:---|
| **B** (batch_size) | `cu_seqlens_q` | 长度重设为 B+1，值重算为 `0,1,2,...,B` |
| | `cu_seqlens_kv` | 同上 |
| | `seqused_q` | 长度重设为 B，值重算为 `min(Q_S, i+1)` |
| | `seqused_kv` | 同上，上限为 KV_S |
| | `block_table` shape[0] | shape[0] = B |
| | `Q_T` (推导) | 若 cu_seqlens_q 存在则 Q_T=cu_seqlens_q[-1]，否则 Q_T=B×Q_S |
| | `KV_T` (推导) | 同上 |
| | `num_blocks` (推导) | 基于 B 个 batch 的 seq 长度重新计算 |
| **Q_S** (max_seqlen_q) | `seqused_q` 各元素值 | 每个元素 ≤ Q_S |
| | `Q_T` (推导) | Q_T = B×Q_S（或 cu_seqlens_q[-1]） |
| **KV_S** (max_seqlen_kv) | `seqused_kv` 各元素值 | 每个元素 ≤ KV_S |
| | `KV_T` (推导) | KV_T = B×KV_S（或 cu_seqlens_kv[-1]） |
| | `num_blocks` (推导) | 基于 KV_S 重新计算 |
| **cu_seqlens_q 全零** | `Q_T` (推导) | cu_seqlens 全零 → Q_T = 0 |
| **cu_seqlens_kv 全零** | `KV_T` (推导) | cu_seqlens 全零 → KV_T = 0 |
| **seqused_kv 全零** | `num_blocks` (推导) | 所有 batch seq_len=0 → num_blocks=0 |
| **Q_N** (num_heads_q) | q/attn_out shape | 对应 Q_N 的维度更新（BNSD→shape[1], BSND→shape[2]） |
| **KV_N** (num_heads_kv) | k/v shape | 对应 KV_N 的维度更新（BNSD→shape[1], BSND→shape[2]） |
| **D** (head_dim) | q/k/v/attn_out shape | shape 最后一维 = D |

## PA 模式 num_blocks 计算（优先级从高到低）

```
1. seqused_kv 存在 → num_blocks = Σ⌈seqused_kv[i] / block_size⌉
2. cu_seqlens_kv 存在 → 差分得各 batch 长度，num_blocks = Σ⌈len_i / block_size⌉
3. 默认 → num_blocks = B × ⌈KV_S / block_size⌉
```

## block_table shape 更新规则

```
block_table_shape = (B, max_num_blocks_per_seq)
max_num_blocks_per_seq = max(1, ceil(num_blocks / B))
```

## 联动修改执行顺序（不可颠倒）

```
1. set_axis_in_row      — 更新关键轴标量列值
2. handle_all_linkages  — 更新序列 Tensor、推导维度、block_table
3. update_all_shapes    — 基于最新 axis_vals 和 layout 重建所有 Tensor Shape
```

## 常见陷阱（生成脚本时注意）

| # | 陷阱 | 说明 | 正确做法 |
|:---|:---|:---|:---|
| 1 | **无差别联动** | 修改 Q_N/KV_N/D 时，不应联动序列 Tensor（cu_seqlens/seqused） | 联动函数需接收 `changed_axes` 参数，各序列 Tensor 独立判断自身依赖的轴是否变化 |
| 2 | **填充不存在参数** | 基准用例中 `seqused_kv=None` 表示该行未使用 seqused_kv，不应在联动时填充值 | 联动前检查原值是否为 None，None 则跳过 |
| 3 | **Q_S/KV_S 置零时 cu_seqlens 残留** | Q_S=0 时 cu_seqlens_q 应重置为 `0`，而非保持 `0,1,...,B` | cu_seqlens 重置条件为 `B==0 or Q_S==0`（或 KV_S==0） |
| 4 | **默认值污染** | xlsx 中 `max_seqlen_kv=-1` 表示未设置，不应推导出负数序列值 | 读取轴值时 clamp 无效值为 1 |
| 5 | **Empty/Boundary 填充混淆** | Empty 和 Boundary 对序列 Tensor 的填充方式不同，用同一逻辑会导致 Boundary 场景 seqused 全为 1 | 联动函数增加 `mode` 参数：`empty` 模式用 `min(KV_S, i+1)` 简化填充；`boundary` 模式按原始值比例缩放 |
| 6 | **PA 模式 KV_S 丢失** | PA 布局下 k/v shape 不直接含 KV_S 维度，KV_S 变化仅通过 num_blocks 间接体现 | recalc_num_blocks 必须使用更新后的 KV_S（`B * ceil(KV_S / block_size)`），而非从原始 seqused 推导 |
| 7 | **cu_seqlens 边界缩放不当** | Boundary 中 B 变化时 cu_seqlens 等比缩放，而非用 `0,1,...,B` 覆盖 | 计算缩放比 `ratio = new_QT / old_QT`，各元素 `new[i] = round(old[i] * ratio)`，首元素保持 0，末元素保持 new_QT |
