# negative_case_generator

从 `constraints.json` 生成“违反约束”的异常用例。

## 思路

1. **选一个平台**：`constraints_in_parameters` 按平台分组；一次只处理选定平台那一组。
2. **整理规则清单**，来源有三处：
   - 参数卡片字段：`dtype` / `dimensions` / `format` / `array_length` / `allowed_range_value` / `is_optional`
   - `constraints_in_parameters` 里的关系表达式
   - （文档独有事实暂未接入，如空 Tensor 支持、layout 匹配表）
3. **生成合法基准用例**：复用现有正向生成器（``single_operator_handle``，PICT + Z3）。
4. **逐条规则改用例**：在基准用例上只改一个属性（dtype / format / 维度数 / 轴值 / 列表长度 / 标量取值 / 存在性），用现成的 Python 约束求值器复查：
   - 目标规则必须为假；
   - 其余规则为真（或记录“算不出来”）；
   - 优先挑选没有连带违反的候选。
5. **输出**：反例数组、说明表、覆盖率表、xlsx。

## 用法

```bash
# 查看约束文件里的平台
python -m agent.generators.negative_case_generator \
  --constraints test_data/aclnnSmoothL1Loss.json --list-platforms

# 只看规则清单（不生成用例）
python -m agent.generators.negative_case_generator \
  --constraints test_data/aclnnSmoothL1Loss.json \
  --platform "Atlas A2 训练系列产品/Atlas A2 推理系列产品" \
  --dry-run --out-dir output/negative/smoke

# 生成异常用例
python -m agent.generators.negative_case_generator \
  --constraints test_data/aclnnSmoothL1Loss.json \
  --platform "Atlas A2 训练系列产品/Atlas A2 推理系列产品" \
  --out-dir output/negative/smoothl1 \
  --base-count 5 --per-rule 1 --max-candidates 300 --seed 42

# 复用同一任务里已经生成的正常用例（推荐）
python -m agent.generators.negative_case_generator \
  --constraints test_data/aclnnSmoothL1Loss.json \
  --platform "Atlas A2 训练系列产品/Atlas A2 推理系列产品" \
  --base-cases runs/<run-id>/iter_001/cases.json \
  --out-dir runs/<run-id>/iter_001/negative

# 正常用例是 jsonl（每行一条用例）时，直接给文件或目录都可以
python -m agent.generators.negative_case_generator \
  --constraints test_data/aclnnGroupedMatmulV5.json \
  --platform "Ascend 950PR&950DT系列产品" \
  --base-cases output_test/aclnnGroupedMatmulV5/aclnnGroupedMatmulV5.jsonl \
  --out-dir output_test_negative/aclnnGroupedMatmulV5
```

正常用例和异常用例一般是同一个任务的两个输出：任务开始时先定平台，先产正常用例，再把正常用例文件通过 `--base-cases` 传给本工具生成异常用例。
传入 `--base-cases` 时不会再调用正向生成器；正常用例会逐条用当前平台的规则复查，不符合的被过滤掉并记在 `meta.json` 的 `base_rejections` 里。

主要参数：

| 参数 | 说明 |
|---|---|
| `--constraints` | 约束文件路径 |
| `--platform` | 平台分组名；文件只有一个平台时可省略，多个平台时必须指定 |
| `--out-dir` | 输出目录（默认 `output/negative/<算子>_<平台>`） |
| `--base-count` | 先生成多少条合法基准用例（默认 5；未传 `--base-cases` 时生效） |
| `--base-cases` | 已有正常用例路径：可以是 `.json` 数组、`.jsonl`（每行一条用例），或只含一个 `.jsonl` 的目录；传入后直接基于它变异，不再现场生成 |
| `--per-rule` | 每条规则生成多少条反例（默认 1） |
| `--max-candidates` | 每条规则最多尝试多少个变异候选（默认 300） |
| `--limit-rules` | 只处理前 N 条规则（调试用） |
| `--dry-run` | 只写规则清单，不生成用例 |
| `--list-platforms` | 列出约束文件中的平台 |

退出码：0 成功；2 输入非法；3 生成失败（无可用基准用例）；4 没有生成任何反例。

## 输出

```text
<out-dir>/
  rules.json                      # 规则清单
  cases_negative.json             # 反例数组（与正向用例同结构）
  cases_negative_manifest.json    # 说明表：用例 → 目标规则 / 变异 / 连带违反 / 复查结果
  coverage.json                   # 覆盖率（规则状态）
  coverage.xlsx                   # 覆盖率（Summary / Rules / Cases 三张表）
  base_cases.json                 # 合法基准用例（可复现）
  meta.json                       # 算子、平台、种子、约束哈希、耗时
  logs/                           # 生成日志
  _work/                          # 正向生成器中间产物（PICT 模型、组合数据等）
```

规则状态（`coverage.json` 的 `by_status`）：

| 状态 | 含义 |
|---|---|
| `violated` | 已生成至少一条违反该规则的反例 |
| `not_violated` | 试过变异候选，但没有候选能把该规则变成假（例如“维度 1–8”，改一维仍落在范围内；改到 9 维又超出可构造上限） |
| `unconvertible` | 规则表达式无法解析/编译 |
| `skipped_limit` | 被 `--limit-rules` 跳过 |

## 当前范围与后续

已实现：
- 平台选择、规则清单（参数卡片 + 关系表达式）
- 基于合法基准用例的单属性变异 + Python 约束复查
- 反例数组、说明表、覆盖率 JSON/xlsx、日志

尚未实现（见 `docs/反向用例生成与判卷方案.md`）：
- 对表达式取反后用 Z3 反着求解（用于复杂跨参数联动）
- TTK CSV 转换（可复用 `scripts/atk_to_ttk_aclnn.py`）
- 执行与判卷（`scripts/judge_negative_results.py` 一类的独立判卷）
- 文档独有规则（空 Tensor 支持、layout 匹配表、序列内容语义）
- 空指针 / 空 Tensor 的执行表达（待实测）
