# 示例用例

本目录包含 aclnnAdd 算子的 Batch 一致性测试用例示例。

## 文件说明

| 文件 | 说明 |
|------|------|
| `aclnnAdd_base.csv` | 基础用例 CSV（不含 batch 列，10 条用例） |
| `aclnnAdd_batch_consistency.csv` | 生成的 Batch 一致性用例（含 batch_axis/batch_slice_info/batch_seed 三列，14 条用例） |

## 生成方式

```bash
# 从基础用例生成 level0 + level1 + level2 Batch 一致性用例
python3 ../scripts/generate_batch_consistency_cases.py \
    --input-csv aclnnAdd_base.csv \
    --output-csv aclnnAdd_batch_consistency.csv \
    --level 0,1,2 \
    --num-cases 6,4,4 \
    --op-type elementwise \
    --seed-base 1000
```

## 验证方式

```bash
# 验证生成的 CSV 格式和一致性
python3 ../scripts/validate_batch_consistency.py \
    --input-csv aclnnAdd_batch_consistency.csv \
    --check-type all \
    --verbose
```

## 用例结构说明

### level0 跨用例一致性（6 条）

相同签名（dtype + range + slice_shape）的用例共享相同 seed，验证不同 shape 的 case 在 batch/seq 轴对应位置输入相同时，输出也相同。

- `case003` (shape=[4,1,3584]) 和 `case004` (shape=[8,1,3584]) 共享 seed=1000/1010
- `case007` (shape=[4,128,128]) 和 `case008` (shape=[8,128,128]) 共享 seed=1020
- `case009` (shape=[16,32,64]) 和 `case010` (shape=[32,32,64]) 共享 seed=1030

### level1 用例内一致性（4 条）

同一 case 内设置多组不同轴的 batch/seq slice，每组不同 seed，验证同一 case 内不同 batch/seq 位置输出标识正确。

### level2 边界场景（4 条）

高维度轴（axis=2）、大步长 slice（step=2/3）的边界测试。
