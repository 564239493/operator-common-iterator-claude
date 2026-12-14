# PICT 工具完整指南

## 1. 简介

**PICT** (Pairwise Independent Combinatorial Testing tool) - 成对独立组合测试工具

- **作用**：生成测试用例和测试配置
- **优势**：比手工生成的测试更有效，时间更短
- **原理**：测试所有参数值对的组合，而非全组合（更高效）

## 2. 使用方法

### 基本命令
```bash
pict model [options]
```

### 常用选项
| 选项 | 说明 | 默认值 |
|------|------|--------|
| `/o:N` | 组合顺序（2=成对，3=三元组） | 2 |
| `/d:C` | 值分隔符 | `,` |
| `/a:C` | 别名分隔符 | `|` |
| `/n:C` | 负值前缀 | `~` |
| `/e:file` | 种子文件 | - |
| `/r[:N]` | 随机生成（可指定种子） | - |
| `/c` | 区分大小写 | - |
| `/s` | 显示模型统计 | - |

### 执行命令示例
```bash
# L1组合（始终执行）
/home/pict/pict {DESIGN_DIR}/L1_pairwise.txt /o:2 > {DESIGN_DIR}/L1_22_pairwise_result.csv 2>{DESIGN_DIR}/L1_22_pict_warnings.log
/home/pict/pict {DESIGN_DIR}/L1_pairwise.txt /o:3 > {DESIGN_DIR}/L1_33_pairwise_result.csv 2>{DESIGN_DIR}/L1_33_pict_warnings.log

# L0组合（仅当L0_factor_definition.csv已生成时执行）
/home/pict/pict {DESIGN_DIR}/L0_pairwise.txt /o:2 > {DESIGN_DIR}/L0_22_pairwise_result.csv 2>{DESIGN_DIR}/L0_22_pict_warnings.log
```

**⚠️ L0/L1命名规则**：
- pairwise.txt、PICT结果文件、pict_warnings.log 均必须以 `L0_` 或 `L1_` 前缀命名
- L1_pairwise.txt 基于 L1_factor_definition.csv 生成
- L0_pairwise.txt 基于 L0_factor_definition.csv 生成（仅当L0_factor_definition.csv已生成时）
- 无L0因子定义时，L0用例使用L1的22组合结果

## 3. Model File 格式

### 结构（按顺序）
```
参数定义
[子模型定义]
[约束定义]
```

### 参数定义格式
```
<ParamName> : <Value1>, <Value2>, <Value3>, ...
```

### 示例
```
Type:          Primary, Logical, Single, Span, Stripe, Mirror, RAID-5
Size:          10, 100, 500, 1000, 5000, 10000, 40000
Format method: quick, slow
File system:   FAT, FAT32, NTFS
Cluster size:  512, 1024, 2048, 4096, 8192, 16384, 32768, 65536
Compression:   on, off
```

## 4. 输出格式

- **第一行**：参数名（Tab分隔）
- **后续行**：测试用例（Tab分隔）
- **稳定性**：相同模型和选项每次运行结果相同
- **随机化**：`/r` 选项可随机生成，输出种子供重现

## 5. 参数值格式规范（必须遵守）

**规则**：参数定义部分的所有值**不要带引号**，保持纯文本格式。

| 错误写法 | 正确写法 | 原因 |
|---------|---------|------|
| `mask_mode: "0", "3"` | `mask_mode: 0, 3` | 参数定义无需引号 |
| `layout_q: "BSND", "BNSD"` | `layout_q: BSND, BNSD` | 字符串型参数定义也无需引号 |
| `attn_mask: "False", "True"` | `attn_mask: False, True` | 布尔型参数定义也无需引号 |

## 6. 约束语法规范

### 标准格式
```
IF [参数名] = 值 THEN [参数名] = 值;
IF [参数名] IN {值1, 值2} THEN [参数名] = 值;
IF [参数名] <> 值 THEN [参数名] <> 值;
```

### 约束中值的引号规则（必须遵守）
- **数值型值**（0, 1, -1, 128, 1.0 等）：**不要带引号**
- **字符串型值**（"TND", "BSND", "PA_BBND" 等）：**必须带双引号**
- **布尔型值**（"False", "True" 等）：**必须带双引号**

| 错误写法 | 正确写法 | 原因 |
|---------|---------|------|
| `IF [mask_mode] = 0 THEN [attn_mask] = False;` | `IF [mask_mode] = 0 THEN [attn_mask] = "False";` | 布尔值需双引号 |
| `IF [layout_q] = TND THEN [cu_seqlens_q] = 1;` | `IF [layout_q] = "TND" THEN [cu_seqlens_q] = 1;` | 字符串需双引号 |
| `IF [layout_q] = "TND" THEN [cu_seqlens_q] = "1";` | `IF [layout_q] = "TND" THEN [cu_seqlens_q] = 1;` | 数值无需引号 |

### 完整示例
```
# 参数定义（无引号）
mask_mode: 0, 3
attn_mask: False, True
layout_q: BSND, BNSD, TND
cu_seqlens_q: False, True
max_seqlen_q: -1, 128

# 约束说明（数值无引号，字符串/布尔有双引号）
IF [mask_mode] = 0 THEN [attn_mask] = "False";
IF [mask_mode] = 3 THEN [attn_mask] = "True";
IF [layout_q] = "TND" THEN [cu_seqlens_q] = "True";
IF [layout_kv] IN {"PA_BBND", "PA_BNBD"} THEN [block_table] = "True" AND [seqused_kv] = "True";
IF [layout_out] = "BSND" THEN [layout_q] IN {"BNSD", "BSND"};
```

### 要点
- 参数名使用方括号 `[param_name]`
- 数值型值直接使用（0, 1, -1, 128）
- 字符串/布尔型值使用双引号 `"value"`
- 集合使用花括号 `{"val1", "val2"}`（字符串/布尔加引号，数值不加）
- 每条约束以分号 `;` 结尾

### 支持的关系运算符
- `=` 等于
- `<>` 不等于
- `>` 大于
- `>=` 大于等于
- `<` 小于
- `<=` 小于等于
- `LIKE` 通配符匹配（`*`任意字符，`?`单个字符）
- `IN` 集合包含

### 逻辑运算符
- `NOT`
- `AND`
- `OR`

## 7. 约束去重与简化

**避免冗余约束**：同一条件触发多个相同结论的约束会产生警告。

```
# 冗余写法（会产生警告）
IF [mask_mode] = 0 THEN [attn_mask] = "False";
IF [mask_mode] = 0 THEN [win_left] = -1;

# 简化写法（推荐）
IF [mask_mode] = 0 THEN [attn_mask] = "False" AND [win_left] = -1;
```

## 8. 常见错误排查

| 错误信息 | 原因 | 解决方法 |
|---------|------|---------|
| `Incorrect numeric value` | 约束中布尔值/字符串未加双引号 | 字符串/布尔值添加双引号 |
| `Parameter/value type mismatch` | 参数定义与约束中的值类型不一致 | 参数定义无引号，约束中数值无引号、字符串/布尔有双引号 |
| `All or no values satisfy relation` | 约束条件冗余或矛盾 | 合并相同条件的约束，检查逻辑冲突 |
| `Invalid model file` | 文件格式错误 | 检查参数→约束顺序，确保分号结尾 |
| `Missing or incorrect relation` | 使用了不支持的运算符（如 `!=`） | 使用 `<>` 代替 `!=`，或使用 `IN` 集合 |

## 9. 最佳实践

1. **参数定义顺序**：参数 → 子模型 → 约束
2. **避免空名/Tab字符**：影响种子功能
3. **先生成CSV再生成pairwise.txt**：确保因子定义完整
4. **约束完整性自检**：生成 pairwise.txt 后，确认所有文档约束都已映射为 IF-THEN 约束
5. **使用 pict_to_testcase.py 脚本**：PICT 结果到 raw_cases 的转换使用通用脚本一步完成
