# fused-op-testdesign-agent

融合算子（FA 类）**测试设计主 Agent**（opencode agent 定义），编排全量/增量测试设计全流程，将 4 类用例设计 skill 的产物合并为一个多页签 Excel。

## 架构

```
用户输入
  ├─ 算子接口文档 .md（全量/增量统一输入）
  └─ 增量脑图文件 .emmx/.xmind（仅增量模式：标注本次增量点）
        │
        ▼
┌─────────────────────────────────────────────────────┐
│ 主 Agent（fused-op-testdesign-agent）              │
│                                                     │
│  Phase 0  输入收集 / 模式判定 / 场景选择（多选）      │
│           / 算子类别：第1层唯一/后续多选/值集不交互 │
│           / 覆盖度维度档位确认 / 已有产物策略        │
│  Phase 1  资料清洗 → 01_parameter_description.md    │
│           （参考 fused-op-exception-keyfeature-    │
│             design 的 Step 2 / parameter-cleaning-  │
│             guide.md）                              │
│  Phase 2  提取完整性校验（资料/接口/约束三类，门禁）  │
│  Phase 3  [增量] 脑图解析 → 增量点清单               │
│  Phase 4  subagent 并行调度（波次依赖编排）          │
│  Phase 5  产物回收 + 覆盖度核验 + 多页签 Excel 合并  │
│  Phase 6  汇总报告                                   │
└─────────────────────────────────────────────────────┘
        │ Wave 1（并行）                │ Wave 2（依赖 T_A 的 raw_cases 基础用例，并行）
        ▼                               ▼
  ┌──────────────────┐          ┌──────────────────┐
  │ T_A 功能设计      │─────────▶│ T_C Batch一致性   │
  │  fused-op-       │          │  fused-op-bs-    │
  │  test-design     │          │  consistency-    │
  │  + 生成后调用     │          │  design          │
  │  fused-op-       │          └──────────────────┘
  │  coverage-       │          ┌──────────────────┐
  │  evaluation      │─────────▶│ T_D 非连续Tensor  │
  │  做覆盖度评估与   │          │  fused-op-       │
  │  0用例补充        │          │  non-conti-      │
  └──────────────────┘          │  tensor-design   │
  ┌──────────────────┐          └──────────────────┘
  │ T_B 异常+特殊值   │（与 T_A 并行，独立）
  │  fused-op-       │
  │  exception-      │
  │  keyfeature-     │
  │  design          │
  └──────────────────┘
```

**覆盖度补充豁免规则**（T_A 强制执行）：decode 场景列中 QS>16 的区间行、prefill 场景列中 QS≤16 的区间行为结构性不可能组合；L0 矩阵中"L0 推荐值域之外、L1 已覆盖"的取值同样豁免；**其余红色 0 格必须补充**（最多 3 轮，禁止伪造）。

**覆盖度矩阵"最新统计"门禁（L0 / L1 分开）**：覆盖度矩阵按 **L0 / L1 分别统计**，用 `覆盖度矩阵_L0`、`覆盖度矩阵_L1` 两个页签承载（各配 `按维度汇总_L0/L1`），评估输入 xlsx 需含 `L0_cases` / `L1_cases` 两页签；T_A 补充用例后必须重跑评估生成新报告；0 格底纹约定红色=应补未补、黄色=豁免/结构性不可达；「说明」页必含 L0/L1/合计用例数与两套 0 格统计。主 Agent 在 Phase 4 以 `scripts/verify_coverage_matrix.py` 核验（exit 0/2 放行、1 退回 T_A 重评）。

**交付物职责互斥**：`{op}_test_design_all.xlsx` **只装用例**（合并固定 `--no-summary`，不允许任何汇总/统计/说明页签）；所有元信息、`用例清单`、覆盖度矩阵与说明一律进 `{op}_coverage.xlsx`。

## 目录结构

```
fused-op-testdesign-agent/
├── agent.md         # Agent 定义（frontmatter + 完整编排 prompt）——安装到 agents/
├── install.ps1      # 安装脚本
├── README.md        # 本文件
└── scripts/
    ├── parse_mindmap.py           # 脑图解析：xmind(新/旧)/emmx/opml/md → markdown 主题树
    ├── merge_case_excel.py        # 多源用例合并：CSV/XLSX → 多页签 Excel（保留高亮样式）
    └── verify_coverage_matrix.py  # 覆盖度矩阵核验：报告-用例集一致性 + 0格底纹契约（exit 0/1/2；--raw 支持 xlsx/csv）
```

## 安装

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

安装内容：
- `agent.md` → `~/.config/opencode/agents/fused-op-testdesign-agent.md`
- `scripts/*.py` → `~/.config/opencode/agents/fused-op-testdesign-agent-scripts/`

验证：`opencode agent list` 输出应包含 `fused-op-testdesign-agent`。

依赖：Python 3.10+、`openpyxl`（`pip install openpyxl`）；4 个设计 skill 与 fused-op-coverage-evaluation skill 已安装于 `~/.config/opencode/skills/`。

## 使用

### 方式一：作为主会话 agent（交互式，推荐）

在 opencode 中切换到 `fused-op-testdesign-agent`（primary 模式），直接对话：

```
为算子 npu_flash_attn 做全量测试设计，文档路径：D:\xxx\npu_flash_attn.md
```

增量模式（提供脑图即自动判定，或显式说明）：

```
为算子 npu_flash_attn_v3 做增量测试设计，
文档：D:\xxx\npu_flash_attn_v3.md
增量脑图：D:\xxx\增量设计点.xmind
只做功能 + 异常特殊值两个场景
```

仅覆盖度评估模式（基于已有用例集统计，不生成用例）：

```
为算子 npu_flash_attn 做覆盖度评估，
文档：D:\xxx\npu_flash_attn.md
已有用例集：D:\xxx\npu_flash_attn_functional_all_cases.xlsx
```

场景 A 跳过覆盖度（只要功能用例、不做覆盖度评估）：

```
为算子 npu_flash_attn 做全量测试设计，文档路径：D:\xxx\npu_flash_attn.md，只要功能用例
```

Agent 会通过 question 工具确认：任务类型（设计 / 仅覆盖度评估）、模式、场景多选（功能/异常特殊值/Batch一致性/非连续Tensor）、**算子类别选择（提示词已给分类则直接采用、跳过逐层询问；否则第1层算子唯一、大类/算子组/场景默认全选；decode/prefill 不区分、都支持则都设计；值集不参与交互）**、覆盖度评估维度与区间档位（默认/自定义）、**历史产物处理策略（重新生成/补充生成/仅复用）**。

### 方式二：被其他 agent 调度（subagent 模式）

```
task(subagent_type="fused-op-testdesign-agent", prompt="
为算子 {op} 做{全量/增量}测试设计。
文档: <绝对路径>
脑图: <绝对路径，增量必须>
场景: <功能/异常特殊值/Batch一致性/非连续Tensor 子集，缺省=全部>
")
```

非交互模式下 Agent 从任务描述提取全部输入，缺失必需输入时终止并输出缺失清单；覆盖度评估按默认维度/档位执行。

## 输入说明

| 输入 | 要求 |
|------|------|
| 算子文档 | `aclnn{Op}.md` / `torch_npu-npu_{Op}.md` 原始文档，或已清洗的 `01_parameter_description.md`（跳过清洗，仍做完整性校验） |
| 算子类别信息 | 场景 A 选中时由 Agent 在 Phase 0 逐层询问（**第1层算子唯一**；大类/算子组/场景推荐全选、支持单选/多选；**值集不参与交互**），结论落盘 `result/temp/functional/design/operator_selection.json` 和 `L0_recommended_values.md`，决定 L0 因子来源（**典型网络 70% + 网络泛化独有 30%**） |
| 增量脑图 | **标注本次增量点**的脑图：节点 label/图标/关键词（新增/修改/变更）/备注标记增量；全图无标记则视为整树为增量范围；明确标注"存量/非增量"的分支剔除。支持 `.xmind`（XMind 2020+/XMind 8）、`.emmx`（MindMaster，启发式解析）、`.opml`、`.md` 大纲 |

## 输出

所有产物统一输出到 `{DOC_DIR}/result/`：**中间产物（清洗/校验/脑图/增量分析 + 各场景 design/testcases/coverage 等）全部放在 `result/temp/`**；`result/` 根只放两个交付 Excel（与 `temp/` 同级）：

```
{DOC_DIR}/
├── <原始接口文档>.md                # 原始输入
└── result/                          # ★ 场景产物根目录
    ├── temp/                        # ★ 所有中间产物（不对外交付）
    │   ├── 01_parameter_description.md / 00_cleaning_validation.md / mindmap_tree.md / increment_points.md
    │   ├── functional/              # 功能（T_A）：design/ + testcases/（**L0_22/L0_33/L1_22/L1_33** raw_cases xlsx，无 ttk/fuzz 副本 + functional_all_cases）
    │   ├── exception/               # 异常（T_B 分支A）
    │   ├── keyfeature/              # 特殊值（T_B 分支B）
    │   ├── coverage/                # 覆盖度报告源 coverage_report_{op}.xlsx
    │   ├── batch_consistency/       # Batch一致性（T_C）
    │   └── non_contiguous/          # 非连续Tensor（T_D）
    ├── {op}_test_design_all.xlsx    # ★ 交付1：**仅用例页签**（无汇总/统计/说明页签）
    └── {op}_coverage.xlsx           # ★ 交付2：汇总 + 用例清单 + 覆盖度矩阵_L0/L1 + 按维度汇总_L0/L1 + 说明
```

| 产物 | 路径 |
|------|------|
| 清洗后参数文档 | `{DOC_DIR}/result/temp/01_parameter_description.md` |
| 算子类别/L0 推荐值 | `{DOC_DIR}/result/temp/functional/design/operator_selection.json`、`L0_recommended_values.md` |
| 校验报告 | `{DOC_DIR}/result/temp/00_cleaning_validation.md` |
| 脑图/增量 | `{DOC_DIR}/result/temp/mindmap_tree.md`、`{DOC_DIR}/result/temp/increment_points.md` |
| 功能用例全套 | `{DOC_DIR}/result/temp/functional/`（design/ + testcases/，L0_/L1_ 前缀） |
| 覆盖度报告 | `{DOC_DIR}/result/temp/coverage/coverage_report_{op}.xlsx`（L0/L1 双矩阵） |
| 异常/特殊值用例 | `{DOC_DIR}/result/temp/exception/`、`{DOC_DIR}/result/temp/keyfeature/` |
| Batch/非连续用例 | `{DOC_DIR}/result/temp/batch_consistency/`、`{DOC_DIR}/result/temp/non_contiguous/` |
| **交付1 设计用例** | `{DOC_DIR}/result/{op}_test_design_all.xlsx`（**仅用例页签**，禁止汇总/统计/说明页签，合并固定 `--no-summary`） |
| **交付2 覆盖度与汇总** | `{DOC_DIR}/result/{op}_coverage.xlsx`（汇总 + `用例清单` + `覆盖度矩阵_L0/L1` + `覆盖度_按维度汇总_L0/L1` + `覆盖度_说明`） |
| 仅覆盖度评估模式产物 | 中间产物 `{DOC_DIR}/result/temp/coverage/`；交付 `{DOC_DIR}/result/{op}_coverage.xlsx`；不生成 `{op}_test_design_all.xlsx`，不生成/不补充用例 |

交付 Excel：`{op}_test_design_all.xlsx` **只含用例页签**（功能_L0_22/功能_L0_33/功能_L1_22/功能_L1_33[/功能_L1_22_decode]、异常用例、特殊值_<类型>、Batch一致性、非连续Tensor），不含任何汇总/统计页签；`{op}_coverage.xlsx` = `汇总` + `用例清单` + `覆盖度矩阵_L0`/`覆盖度矩阵_L1` + `覆盖度_按维度汇总_L0/L1` + `覆盖度_说明`。功能 raw_cases 以 **xlsx 直接合并**（不生成 ttk/fuzz/functional 副本，故无对应变体可合并）。

## 脚本 CLI

```powershell
# 脑图解析
python scripts/parse_mindmap.py --input 增量.xmind --output mindmap_tree.md

# Excel 合并（详见 python scripts/merge_case_excel.py --help）
python scripts/merge_case_excel.py --output 合并.xlsx `
    --meta "mode=全量" --meta "operator=npu_flash_attn" `
    --xlsx-tab "功能_L0_22" L0_npu_flash_attn_22_raw_cases.xlsx cases `
    --xlsx-tab "功能_L0_33" L0_npu_flash_attn_33_raw_cases.xlsx cases `
    --xlsx-tab "异常用例" 03_exception_cases.xlsx exception `
    --xlsx-tab "特殊值" npu_flash_attn_keyfeature.xlsx

# 覆盖度矩阵核验（Phase 4/10 门禁；--raw 支持 xlsx/csv；exit 0=通过，1=与用例集不一致退回重评，2=存在已记录剩余缺口）
python scripts/verify_coverage_matrix.py `
    --report coverage_report_npu_flash_attn.xlsx `
    --raw L0_npu_flash_attn_22_raw_cases.xlsx `
    --raw L1_npu_flash_attn_22_raw_cases.xlsx `
    --raw L1_npu_flash_attn_33_raw_cases.xlsx `
    --eval-input npu_flash_attn_functional_all_cases.xlsx

# 仅覆盖度评估模式（无 raw_cases，--raw 省略，自动跳过 C3/C4）
python scripts/verify_coverage_matrix.py `
    --report coverage_report_npu_flash_attn.xlsx `
    --eval-input npu_flash_attn_functional_all_cases.xlsx
```

## 维护说明

- 修改 `agent.md` 或 `scripts/` 后重跑 `install.ps1` 同步到 opencode 配置目录
- Agent 定义中的脚本目录探测顺序：`~/.config/opencode/agents/fused-op-testdesign-agent-scripts` → 本仓库 `scripts/`；仓库迁移路径时仅需更新 `agent.md` 第 0 节的探测路径
- 4 个设计 skill 与覆盖度评估 skill 的流程变更不需要改本 Agent（subagent 动态加载），但若产物路径/文件名约定变化，需同步更新 `agent.md` 第 1 节目录约定与 Phase 5 合并命令
