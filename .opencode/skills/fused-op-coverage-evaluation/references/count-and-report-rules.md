# 统计口径、场景拆分与报告规则

> 本文档定义 Step 2 / Step 3 的统计口径、场景拆分方法、报告 xlsx 矩阵结构及覆盖率定义。供 SKILL.md Step 2 / Step 3 引用。

## 1. 全量用例集 xlsx 读取与列识别

### 1.1 关键列识别

| 类别 | 识别方式 | 示例 |
|------|---------|------|
| 维度列 | 与评估维度同名的裸列（`B`、`Q_N`、`KV_N`…）；若无裸列，从 `{tensor}_shape` 解析对应轴 | `Q_N`, `K_S`, `topk`, `block_size` |
| 场景列 | Attr 列名（`quant_mode`、`mask_mode`、`cmp_ratio`、`layout_*`） | `quant_mode`=6 |
| 用例标记 | `testcase_name` / `custom_info`（非 None 即有效行） | `test_xxx_L0_1` |

> 若 xlsx 同时有"维度轴列"和 `{tensor}_shape` 列，优先用维度轴列（独立值）；shape 列用于校验一致性。

### 1.2 有效性判定

- 有效行：`testcase_name` 非空。
- 空单元格：按"未配置/默认"处理（如 PA 非 PA 行 block_size 列可能为 0 或空）。

## 2. 统计口径

### 2.1 用例归属场景（支持单级/多级）

- 每条用例读取其**场景列值**，归属到对应场景列。
- **单级场景**：按**量化模式（资料名称）**场景列归属。每条用例只归属到一个主场景列。
- **多级场景（区分 QS 与 KV_S）**：
  - **一级**：按 QS 分 Decode（QS≤16）/Prefill（QS>16）。
  - **二级**：在一级下**仅按量化模式（以资料提取的名称）**形成二级场景列（如 `Prefill_HIFLOAT8`、`Decode_FLOAT8_e4m3fn`）。
  - ⚠️ **Attention计算场景（SWA/HCA/CSA）与稀疏/掩码模式（Causal/NoMask 等）均不作为场景列**，仅保留为 `sparsemode` 统计维度行。
  - **用例数统计按二级场景**：每条用例先判一级（QS 值）→ 再判二级（quant_mode 映射资料量化名称），归属到唯一二级场景列。
- 场景值为空/未识别 → 归入"默认/其他"场景列（报告最后一列）。
- 一条用例同一时间只出现在一个主场景列（不重复计入同一场景的"总计"）。派生统计维度（G/PA/sparsemode/layout组合）是**独立于主场景的观测维度**，不代表用例重复。

### 2.2 评估维度取值

- 对每条用例、每个评估维度，取其在该用例中的实际取值（维度轴列直接读值）。
- **派生统计维度**：
  - `G`：若 Q_N、KV_N 均非空且 Q_N%KV_N==0 → G=Q_N//KV_N；否则 G=异常/NA。
  - `PA`：layout_k/layout_kv 含 `PA_`，或 block_table/seqused_k 非空 → 是；否则否。
  - `sparsemode`：mask_mode 值映射（0→NoMask、3→Causal…）；cmp_ratio>1 → 压缩稀疏（如 HCA/SWA）。
  - `layout组合`：`{layout_q}_{layout_kv}`（如 q_layout 列 + k_layout 列拼接：`BSND`+`PA_BBND` → `BSND_PA_BBND`）。

### 2.3 计数（区间统计）

对每条有效用例，先将每个评估维度的实际取值**映射到唯一区间**（数值维度按区间、枚举/开关维度按取值），再累加计数。

- **数值维度**（B/QS/KVS/QN/KVN/G/D）：按取值落入唯一区间（左开右闭 `a<x<=b`），区间定义见 `report-format-template.md` §3。
- **枚举关系**（QS/KVS 关系）：按 `==`/`<`/`>` 判定归属。
- **开关**（PA）：layout 含 PA_* 或 block_table/seqused_k 存在 → `enablePA`；否则 → `noPA`。
- **稀疏**（sparsemode）：按 mask_mode/cmp_ratio 取值映射（0/1/2/3）。
- **layout组合**（{layout_q}_{layout_kv}）：按用例行两列拼接值匹配。
- **空值处理**：数值维度落入最小下界区间（视为 0）；PA 无块表→noPA；sparsemode 无值→0；layout 缺失归"默认"。

`matrix[评估维度][区间] [场景][用例数]` 的值为：该场景下，取该维度该区间的**用例条数**。

- 不同评估维度之间**独立计数**（同一用例可为不同维度各自贡献）。
- 同一评估维度内，一条用例只计入其实际取值对应的唯一区间。

## 3. 报告 xlsx 结构

### 3.1 Sheet1「覆盖度矩阵」（核心，区间统计）

报告格式**严格遵循 `report_template.xlsx` / `report-format-template.md`**：

```
        | 场景1                | 场景2                | ... | 总计
        | (如 Prefill_HIFLOAT8)| (如 Decode_MXFP8)    |     |
--------|----------------------|----------------------|-----|------
B范围   |                      |                      |     |
 0<B<=8 |  n11                 |  n12                 | ... | row1
 8<B<=20|  n21                 |  n22                 | ... | row2
...
G范围   | ...                  | ...                  | ... |
PA     | noPA / enablePA      | ...                  | ... |
sparsemode| 0/1/2/3           | ...                  | ... |
layout组合| BSND_PA_BBND      | ...                  | ... |
总计    |  col1                |  col2                | ... | Grand
```

- **A 列**：评估维度名（如 `B范围`、`QN范围`、`G范围`、`PA`、`sparsemode`、`layout组合`），其下每个**区间/取值**各占一行（首行填维度名，后续行留空，或按模板样式）。有 layout 组合维度时单独成行组。
- **第 1 行**：算子场景（多级场景时为**二级场景**）。A1 放"评估维度"。
- **中部**：回填该场景下该维度区间的用例数。
- **末行**"总计(行)=各场景总用例数"；**末列**"总计(列)=各维度区间全场景合计"。
- 单元格计数须一致：`Σ列总计 = Σ行总计 = GrandTotal`。
- **0 值突出**：统计数量为 0 的单元格填充**红色底纹（FF0000）**突出。

### 3.2 Sheet2「按维度汇总」

| 评估维度 | 区间/取值 | 用例数合计 | 覆盖场景数 | 覆盖率 |
|---------|---------|-----------|-----------|--------|
| QN范围 | 0<QN<=32 | x | 3 | 60% |
| QN范围 | 32<QN<=64 | y | 4 | 80% |

- `用例数合计` = 该区间在所有场景的用例数之和（矩阵行合计）。
- `覆盖场景数` = 该区间在这些场景中**有用例**的场景个数（非零单元格数）。
- `覆盖率` = 覆盖场景数 / 总场景数 × 100%。

### 3.3 Sheet3「说明」（可选）

- 记录：算子名、接口文档、用例集路径、提取的评估维度/场景、未归类用例说明、异常/NA 说明。

## 4. 覆盖度解读

- **行覆盖率**（按维度取值）：某取值是否被各场景覆盖 → 反映该值在哪些场景缺用例。
- **场景覆盖率**（按场景）：某场景下各维度取值是否齐全 → 反映该场景的维度覆盖完整度。
- **空单元格（0）** 是覆盖度评估的重点：表示该场景下该维度取值无用例，需人工确认是"应补用例"还是"取值不适用"。

## 5. xlsx 生成代码骨架（openpyxl，区间统计）

```python
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

# 维度区间定义（示例，按算子裁剪）
DIM_INTERVALS = {
    'B':   ['0<B<=8', '8<B<=20', '20<B<=128', '128<B<=256', '256<B<=1000', 'B>1000'],
    'QS':  ['0<QS<=4', '4<QS<=16', '16<QS<=1024', '1024<QS<=8192', '8192<QS<=16384', '16384<QS<=65536', 'QS>65536'],
    'QN':  ['0<QN<=32', '32<QN<=64', '64<QN<=128', '128<QN<=256', 'QN>256'],
    'D':   ['0<D<=64', '64<D<=128', '128<D<=256', '256<D<=512', 'D>512'],
    'G':   ['G=1', '1<G<=16', '16<G<=32', '32<G<=64'],
    'PA':  ['noPA', 'enablePA'],
    'sparsemode': ['0', '1', '2', '3'],
}

def map_to_interval(dim, value):
    """将维度取值映射到唯一区间标签"""
    # 依据 DIM_INTERVALS[dim] 的边界判定; 空值落入最小区间下界
    ...

wb = Workbook()
ws = wb.active
ws.title = '覆盖度矩阵'
ws.cell(row=1, column=1, value='评估维度')
for j, scene in enumerate(scenes, start=2):
    ws.cell(row=1, column=j, value=scene)
# 逐维度: A列写维度名, 每个区间一行; B..填入该区间在各场景的用例数
r = 2
for dim, intervals in DIM_INTERVALS.items():
    ws.cell(row=r, column=1, value=f'{dim}范围' if dim in ('B','QS','KVS','QN','KVN','G','D') else dim)
    for iv in intervals:
        ws.cell(row=r, column=1, value=iv if r > 2 else iv)  # 或区间行放 A 列
        for j, scene in enumerate(scenes, start=2):
            ws.cell(row=r, column=j, value=matrix[dim][iv].get(scene, 0))
        r += 1
# 总计行/列
# ...
wb.save(out_path)
```

> 完整可运行脚本见 `generate_coverage_report.py`（已内置区间统计）。主代理应根据具体算子/xlsx 列结构动态调整（列名、场景判定、G/PA/sparsemode 计算、区间边界）。报告格式以 `report_template.xlsx` / `report-format-template.md` 为准。
