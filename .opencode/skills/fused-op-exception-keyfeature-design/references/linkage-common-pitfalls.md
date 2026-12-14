# 联动修改常见陷阱（通用参考）

本文档记录 keyfeature 用例生成中联动修改环节的常见问题，供所有算子参考。每个陷阱附带 flash_attn 的真实案例。

## 陷阱 1：无差别联动

**问题**：联动函数无差别更新所有序列 Tensor，导致与修改轴无关的序列 Tensor 被错误覆盖。

**案例**（flash_attn）：
- 修改 `Q_N`(num_heads_q) 时，`seqused_kv` 被错误地全部置零
- 修改 `D`(head_dim) 时，`cu_seqlens_q` 被重新填充

**根因**：联动函数使用统一的 `needs_seq` 布尔值，只要任意轴变化就更新所有序列 Tensor。

**修复**：每个序列 Tensor 独立判断自身依赖的轴：
```
cu_seqlens_q / seqused_q  ← 仅当 B 或 Q_S 变化时更新
cu_seqlens_kv / seqused_kv ← 仅当 B 或 KV_S 变化时更新
```

**预防**：联动函数接收 `changed_axes` 参数（被修改的轴集合），各序列 Tensor 各自判断。

---

## 陷阱 2：填充不存在的参数

**问题**：基准用例中某序列 Tensor 为 None（该行未使用该参数），联动时被填充了值。

**案例**（flash_attn）：
- 第二行基准 `seqused_kv=None`，联动时被填充为 `1,1,1,...`

**根因**：联动函数仅检查列名是否存在，未检查原始值是否为 None。

**修复**：联动前检查 `row.get(col) is not None and str(row.get(col, "")).strip()`，None 则跳过。

**预防**：联动函数对所有序列 Tensor 先检查原始值，有值才更新。

---

## 陷阱 3：轴置零时序列 Tensor 残留

**问题**：关键轴置零后，依赖该轴的序列 Tensor 未同步清空，导致推导维度（Q_T/KV_T）被残留值覆盖。

**案例**（flash_attn）：
- `Q_S=0, B=28`，`cu_seqlens_q` 保持为 `0,1,...,28` 而非 `0`
- `Q_T` 被 cu_seqlens 覆盖为 28 而非 0
- `q_shape` 应为 `0,128,64`（Q_T=0）却保持 `28,128,64`

**根因**：cu_seqlens 的更新条件只检查 B，未检查 Q_S/KV_S。当 Q_S=0 时 cu_seqlens_q 应重置为 `0`。

**修复**：cu_seqlens 重置条件为 `B==0 or Q_S==0`（或 `KV_S==0`）。

**预防**：联动函数中所有序列 Tensor 的更新条件需覆盖所有依赖轴的置零场景。

---

## 陷阱 4：默认值污染

**问题**：xlsx 中未设置的轴值（如 -1）被当做有效值使用，推导出负数序列值。

**案例**（flash_attn）：
- `max_seqlen_kv=-1`（表示未设置）
- `seqused_kv` 被推导为 `-1,-1,-1,...`

**根因**：`get_axis_values` 中 `int(row.get("max_seqlen_kv", 1))` 对 -1 未做 clamp。

**修复**：读取轴值时用 `max(1, int(...))` clamp 到最小合法值。

**预防**：所有轴值读取函数必须对无效值做 clamp，默认值/占位值（如 -1）不应参与推导。

---

## 陷阱 5：Empty/Boundary 填充模式混淆

**问题**：Empty 场景和 Boundary 场景使用同一套序列 Tensor 填充逻辑，导致 Boundary 场景中序列值不合理。

**案例**（flash_attn）：
- Boundary 中 `KV_S=2147483648`，`seqused_kv` 被填充为 `1,1,1,...`（`min(KV_S, i+1)` 的结果）
- 期望：seqused_kv 应基于原始值按比例缩放（如 `592,14,...` → `1655351979,39146885,...`）

**根因**：Empty 场景用 `min(KV_S, i+1)` 简化填充（目标：快速生成全小值），Boundary 场景用相同逻辑导致所有 batch 的 seq_len 被 clamp 到 1。

**修复**：联动函数增加 `mode` 参数：
- `mode="empty"`：`min(KV_S, i+1)` 简化填充
- `mode="boundary"`：按原始值比例缩放 `round(old_val * new_max / old_max)`

**预防**：区分两种填充模式，Empty 追求简单正确，Boundary 追求保留原始数据分布特征。

---

## 陷阱 6：PA 模式下 KV_S 丢失

**问题**：PA 布局下 k/v shape 不直接包含 KV_S 维度（shape 为 `num_blocks, block_size, KV_N, D`），KV_S 的变化未传递到 num_blocks。

**案例**（flash_attn）：
- `KV_S=2147483648, B=1, block_size=128, layout_kv=PA_BNBD`
- `k_shape` 应为 `16777216,128,1,64`（num_blocks=16777216）
- 实际为 `1,128,1,64`（num_blocks 未更新）

**根因**：`recalc_num_blocks` 依赖 seqused_kv 计算 num_blocks，但 seqused_kv 被陷阱 5 填充为全 1，导致 `ceil(1/128)*1=1`。

**修复**：`recalc_num_blocks` 在 seqused_kv/cu_seqlens_kv 均不可用时，使用 `B * ceil(KV_S / block_size)` 作为兜底计算。

**预防**：对每个 Tensor 的 shape 公式，识别所有非关键轴的推导维度（如 num_blocks），确保其推导公式使用**更新后的**轴值。

---

## 陷阱 7：cu_seqlens 边界缩放不当

**问题**：Boundary 场景中 B 变化时，cu_seqlens 被简化为 `0,1,...,B`，丢失了原始 batch 序列长度的分布特征。

**案例**（flash_attn）：
- 原始 `cu_seqlens_q = 0,1,2,...,28`（均匀分布），`Q_T=28`
- Boundary 中 `B=65535`，cu_seqlens 被设为 `0,1,2,...,65535`
- 期望：等比缩放为 `0, 2340, 4681, ..., 65535`

**根因**：cu_seqlens 的 empty 模式用 `range(B+1)` 填充，在 boundary 场景中也被使用。

**修复**：boundary 模式中 cu_seqlens 按 `new[i] = round(old[i] * new_QT / old_QT)` 等比缩放，首元素保持 0，末元素保持 new_QT。

**预防**：Boundary 场景中所有序列 Tensor 应基于原始值等比缩放，而非重新生成均匀分布。

---

## 检查清单

生成脚本后，逐项核对：

- [ ] 联动函数接收 `changed_axes`，各序列 Tensor 独立判断
- [ ] 原始值为 None 的序列 Tensor 跳过联动
- [ ] 轴置零时依赖该轴的序列 Tensor 同步清空
- [ ] 轴值读取时 clamp 无效值
- [ ] Empty/Boundary 使用不同的填充模式
- [ ] PA 等特殊布局下推导维度使用更新后的轴值
- [ ] Boundary 场景序列 Tensor 等比缩放而非重新生成
- [ ] 每条生成用例的 `custorm_info` 记录 linkage 变更详情
