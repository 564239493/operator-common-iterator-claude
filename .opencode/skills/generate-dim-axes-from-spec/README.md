# generate-dim-axes-from-spec

从算子文档 + 网络规格 xlsx 表格生成 `dim_axes.json` 配置。

## 目录结构

.opencode/skills/generate-dim-axes-from-spec/
├── SKILL.md              # Skill 定义：输入/输出/步骤/约束
├── README.md             # 本文件
├── parse_xlsx_sheet.py   # xlsx sheet 解析器（从 scripts/ 复制）
└── validate_dim_axes.py  # dim_axes 配置校验器（从 scripts/ 复制）

> **注意**：`parse_xlsx_sheet.py` 和 `validate_dim_axes.py` 是 `scripts/` 下同名脚本的副本，
> 放在这里是为了让 skill 自包含。实际运行时建议用 `scripts/` 下的原始脚本（保持同步），
> `validate_dim_axes.py` 依赖 `agent/generators/operator_param_models/dim_axes.py`。

## 输入

| 输入 | 说明 | 示例 |
|------|------|------|
| 算子文档 `.md` | 含产品支持情况、参数说明、约束说明、layout匹配关系表 | `D:\chromDownloads\torchapi_quant_flash_attn.md` |
| 网络规格 xlsx | 含对应算子的 sheet，每个网络场景一列 | `D:\chromDownloads\网络与网络泛化用例支持规格（含性能）.xlsx` sheet `QFA` |

## 输出

`agent/generators/configs/dim_axes.json` 中新增或补全 profile 的 scenes 配置。

## 使用方式

### 1. 解析 xlsx 表格

# 列出所有 sheet
.venv/Scripts/python.exe scripts/parse_xlsx_sheet.py --xlsx "<xlsx路径>" --sheets

# 读取指定 sheet
.venv/Scripts/python.exe scripts/parse_xlsx_sheet.py --xlsx "<xlsx路径>" --sheet <sheet名>

### 2. 读取算子文档

用 Read 工具读取算子 `.md` 文档，提取：
- 参数说明表（tensor shape 定义，轴命名）
- 约束说明（轴范围约束）
- layout 匹配关系表

### 3. 生成 dim_axes.json 配置

参考 `SKILL.md` 的步骤 4，按 Smax-first 模式生成轴配置，写入 `agent/generators/configs/dim_axes.json`。

### 4. 验证

# 列出场景
.venv/Scripts/python.exe scripts/validate_dim_axes.py --operator <算子名> --list-scenes

# 逐场景校验
.venv/Scripts/python.exe scripts/validate_dim_axes.py --operator <算子名> --scene "<场景名>"

每个场景必须 exit 0。

## 核心规则

1. **场景划分严格按表格网络场景列**：表格有几列网络场景就建几个 scene，不自行合并/概括（如 FA 有 6 列就建 6 个 scene）
2. **轴名严格按文档命名**：文档叫 `Q_T` 就叫 `Q_T`，不自行改名
3. **轴取值按网络泛化列的最大范围填**：典型网络列仅作参考（其值通常在网络泛化范围内）
4. **Smax-first**：采样 `Smax` → 派生 `S = Smax - slack` → `T = B * S`
5. **Bn = ceil(Smax/Bs) * B**：block_nums 从 Smax 派生
6. **G 独立采样，KV_N = Q_N // G 派生**：保证 Q_N%G==0 且 G<=16
7. **文档 stem 必须列入 match.operators**：PLAN 阶段用文档 stem 发现 profile
8. **assert 不允许 or 链**：`D == 64 or D == 128` 会被拒，改用 typical 限定值域

## 推荐提示词

请使用 generate-dim-axes-from-spec skill，根据算子文档 <文档路径> 和网络规格表格 <xlsx路径> 的 <sheet名> sheet，帮我在 dim_axes.json 中生成配置。要求：
1. 场景严格按表格的网络场景列划分，不自行合并（每列一个 scene）
2. 轴命名严格按照文档参数说明表
3. 轴取值按网络泛化列的最大范围填
4. 参考已有正常工作的 <已有场景名> 场景的结构模板
5. 生成后用 validate_dim_axes.py 逐场景校验

### 示例

请使用 generate-dim-axes-from-spec skill，根据算子文档 D:\chromDownloads\torchapi_quant_flash_attn.md 
和网络规格表格 D:\chromDownloads\网络与网络泛化用例支持规格（含性能）.xlsx 的 QFA sheet，
帮我在 dim_axes.json 中补全 QFA 的所有场景配置。要求：
1. 场景严格按表格的网络场景列划分（GQA prefill(大语言训练)/GQA prefill(大语言推理)/GQA decode(大语言)/多模生成/推荐(prefill推理)/Perfill推理(D不等长)），不自行合并
2. 轴命名严格按照文档参数说明表
3. 轴取值按网络泛化列的最大范围填
4. 参考已有正常工作的 QFA GQA prefill 场景的结构模板
5. 生成后用 validate_dim_axes.py 逐场景校验