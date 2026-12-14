# 异常类别定义

> 本文档定义融合算子异常因子提取的完整分类体系，供 SKILL.md Step 3 引用。

## 设计原则

> **目标**：验证异常分支是否被触发，**不穷举所有异常值**。  
> **原则**：关键 Tensor 和 Attr 逐一遍历；同一 Tensor/Attr 同类项异常因子满足 1 条即可。

## 类别 1：Tensor 和 Attr 存在性异常

### 1.1 必选 Tensor 和 Attr 未输入

- **覆盖规则**：每个必选 Tensor 和 Attr 的未输入场景各 1 条
- **用例数原则**：必选参数数
- **识别方法**：参数表中"必选/可选"列为"必选"的所有参数（含必选输入和必选输出）
- **示例**：q/k/v/attn_out 各 1 条未输入用例

### 1.2 可选 Tensor 和 Attr 条件必选场景下未输入

- **覆盖规则**：某些可选 Tensor/Attr 在特定条件下必须输入，所有满足特定条件下未输入各 1 条
- **用例数原则**：按条件组合遍历
- **识别方法**：从约束关系 R{n} 中识别条件因子驱动的存在性约束（如"当 X=Y 时，Z 必须传入"）
- **示例**：
  - layout_q=TND 时 cu_seqlens_q 未输入
  - mask_mode=3 时 attn_mask 未输入
  - PA layout 时 block_table/seqused_kv 未输入

### 1.3 可选 Tensor 和 Attr 异常输入

- **覆盖规则**：某些可选 Tensor/Attr 在特定条件下不能输入，所有满足特定条件下错误输入各 1 条
- **用例数原则**：按反向条件遍历
- **识别方法**：从 R{n} 识别"不得存在"/"不支持传入"约束；另覆盖"暂不支持但传入"的场景
- **示例**：
  - layout_q≠TND 时 cu_seqlens_q 异常输入
  - mask_mode=0 时 attn_mask 异常输入
  - 暂不支持的 sinks 参数异常输入

## 类别 2：Tensor Dtype 异常

### 2.1 单个 Tensor Dtype 异常

- **覆盖规则**：每个必选和可选 Tensor 不支持的 Dtype 类型各 1 条
- **用例数原则**：关键 Tensor 数
- **识别方法**：从"数据类型"列读取支持列表，选一个不在列表中的 dtype（如 float16/bfloat16 支持，选 int32 或 float32）
- **说明**：每个 Tensor 选一个最具代表性的不支持 dtype 即可，不穷举

### 2.2 多个 Tensor Dtype 关联异常

- **覆盖规则**：如果多个 Tensor Dtype 存在关联关系，在满足关联关系的前提下，整组设为异常的 Dtype
- **用例数原则**：按关联组遍历
- **识别方法**：从 R{n} 识别 dtype 等值约束组（如 q/k/v/attn_out dtype 需一致），整组设为同一个不支持的 dtype
- **示例**：q/k/v/attn_out 均设为 int32（支持列表之外，但内部一致）

### 2.3 Tensor Dtype 关联关系异常

- **覆盖规则**：Tensor 间 Dtype 关联关系异常，每条关联关系都生成异常用例，**数量依约束条件而定**
- **用例数原则**：按关联 Tensor 遍历（遍历组内每个成员单独不一致）
- **识别方法**：对 dtype 等值约束组，遍历组内每个成员，**仅该成员 dtype 与组内其他成员不一致**
- **示例**：R1 要求 q/k/v/attn_out dtype 一致 → 4 条异常因子：
  - q 为 float16，k/v/attn_out 为 bfloat16（仅 q 不一致）
  - k 为 float16，q/v/attn_out 为 bfloat16（仅 k 不一致）
  - v 为 float16，q/k/attn_out 为 bfloat16（仅 v 不一致）
  - attn_out 为 float16，q/k/v 为 bfloat16（仅 attn_out 不一致）

## 类别 3：Tensor Shape 异常

### 3.1 Tensor 维度异常

- **覆盖规则**：每个必选/可选 Tensor，在不同 layout 下多 1 维、少 1 维各 1 条
- **用例数原则**：每个 Tensor × 支持的 layout 数 × 2
- **识别方法**：
  - 从参数表"维度/长度"列和维度详细说明章获取不同 layout 下期望维度数
  - 对每种支持的 layout，分别生成 ndim+1 和 ndim-1 的异常
- **示例**：BSND 下 q 应为 4D → 生成 3D（少）和 5D（多）；TND 下 q 应为 3D → 生成 2D（少）和 4D（多）

### 3.2 Tensor 轴越界异常

- **覆盖规则**：每个必选/可选 Tensor，不同 layout 下关键轴超出约束范围，覆盖上界+1、下界-1 或不支持的值
- **用例数原则**：按关键轴遍历；关键轴涉及的 Tensor 需联动修改
- **识别方法**：从 R{n} 中提取对轴大小的明确约束（如 0<B<65536，D=128 等）
- **示例**：
  - D=128 约束 → q 的 D=129（上界+1）
  - 0<B<65536 约束 → q 的 B=65536（上界越界）
  - Q_T>0 → q 的 Q_T=0（下界越界）
  - block_size∈[16,1024] → k 的 block_size=15（下界-1）或 1025（上界+1）

### 3.3 Tensor 轴计算关系异常

- **覆盖规则**：遍历每个关键轴或关键轴间的计算关系（整除、对齐、单调性、首末值等），不满足计算关系各 1 条
- **用例数原则**：按计算关系遍历
- **识别方法**：从 R{n} 提取计算关系（如 Q_N%KV_N==0、block_size%16==0、cu_seqlens 单调非递减+首=0+末=Q_T）
- **示例**：
  - Q_N=3, KV_N=2（不整除）
  - block_size=17（不满足 16 对齐）
  - cu_seqlens 的首元素不为 0 / 末元素不等于 Q_T / 元素不单调非递减 / 包含负数
  - cu_seqlens 的 shape 不等于 (B+1,)

### 3.4 Tensor 间 Shape 关联关系异常

- **覆盖规则**：不同 layout 下 Tensor 间 Shape 需一致或某些轴需一致，**按 Tensor 和轴遍历**生成不满足场景
- **用例数原则**：按 Tensor × 轴遍历
- **识别方法**：从 R{n} 提取 Tensor 间 Shape 等值/部分轴等值约束，遍历每个 Tensor 的每个关键轴
- **关键规则**：关键轴涉及的所有 Tensor 必须联动修改，只有被"异常"的 Tensor 设置异常值
- **示例**（R1 q/k/v/attn_out 的 B/D 轴需一致）：
  - q 的 B 与其他 Tensor 不一致
  - k 的 B 与其他 Tensor 不一致
  - v 的 D 与其他 Tensor 不一致
  - attn_out 的 N 与 q 不一致
  - （在 BSND/BNSD/TND 各 layout 下分别遍历）

### 3.5 Attr 和 Tensor 关联关系异常

- **覆盖规则**：Attr 与 Tensor 关联关系不满足的异常
- **用例数原则**：按 Attr-Tensor 关联关系遍历；layout 匹配关系违反需穷举所有非法组合
- **识别方法**：
  - 从约束关系识别 layout 与 shape 语义的对应关系（如 layout_q=TND 但 q shape 为 BSND 顺序的 4D）
  - 从 layout 匹配关系表提取所有违反组合（**不可漏掉 TND/PA 行**）
  - layout_q/layout_kv/layout_out 之间的非法组合

### 3.6 空 Tensor 异常

- **覆盖规则**：资料明确不支持空 Tensor 场景时，对关键轴置 0，关键轴涉及的所有 Tensor 联动修改
- **用例数原则**：按维度语义遍历（每个语义 1 条，所有涉及 Tensor 联动）
- **识别方法**：
  - 从参数表"空 tensor"列识别不支持空 Tensor 的 Tensor 参数
  - 按**维度语义**（B/Q_S/KV_S/Q_N/KV_N/D/T 等）而非 Tensor 实例遍历
- **关键规则**：**以维度语义为遍历单位**，每个语义 1 条用例，所有含该语义的 Tensor 同时将对应维度置 0
- **示例**：
  - B=0 → q/k/v/attn_out 的 B 维度同时置 0（1 条）
  - D=0 → q/k/v/attn_out 的 D 维度同时置 0（1 条）
  - Q_T=0（TND）→ q/attn_out 的 Q_T 维度同时置 0（1 条，仅 TND 下）

## 类别 4：Attr 值异常

### 4.1 Attr 值越界

- **覆盖规则**：每个必选/可选 Attr 超出约束范围，同时覆盖上界+1、下界-1 或不支持的值
- **用例数原则**：每个 Attr × 越界方向
- **识别方法**：
  - int 类型：超出范围值（上界+1/下界-1）+ 不支持的非枚举值（如 mask_mode=1/2/4 时仅支持{0,3}）
  - string 类型：空字符串 + 不在枚举列表中的非法字符串
  - bool 类型：传入非 bool 类型的值
  - float 类型：超出推断范围（如 softmax_scale≤0）
- **示例**：
  - mask_mode ∈ {0,3} → 生成 1/2/-1/4 共 4 条
  - layout_q ∈ {BNSD,BSND,TND} → 生成非法值 + 空字符串
  - win_left ≥ -1 → 生成 -2（下界-1）
  - return_softmax_lse ∈ {0,1} → 生成 -1/2

### 4.2 Attr 关联关系异常

- **覆盖规则**：多个 Attr 存在关联关系，正交生成不满足的用例
- **用例数原则**：按关联 Attr 组合遍历
- **识别方法**：从约束关系 R{n} 提取 Attr 间关联关系（如 mask_mode 与 win_left/win_right/attn_mask 的联动约束）
- **示例**：
  - mask_mode=0 但 win_left≠-1
  - mask_mode=3 但 win_right≠-1
  - layout_q=BSND 但 layout_kv=TND（违反 layout 匹配关系）
  - layout_q=BNSD 但 layout_out=BSND（违反 layout 匹配关系）
