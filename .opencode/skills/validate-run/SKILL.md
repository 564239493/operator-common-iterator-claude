---
name: validate-run
description: 对单轮 constraints、constraint_check、cases、execution 和 analysis 产物执行独立质量门禁。
---

# 质量门禁

调用 `scripts/validate_artifacts.py` 分别校验已存在的阶段产物，再核对：

- 当前 `<iter>/constraint_check.json` 存在并通过
  `python scripts/validate_artifacts.py constraint_check <report>`；其 `iteration` 必须等于
  `run_state.current_iteration`、`max_rounds` 必须等于
  `run_state.constraint_check.max_rounds`、`status` 必须为 `passed`。缺失、失配或未通过
  都是 blocking issue，不能用后续用例执行成功绕过；
- constraints 中所有非空 expr 通过规范化后的 Python AST 校验；
- `allowed_range_value.type=range` 不含 `null` 边界，`type=enum` 可包含 `null`；
- 数值范围 expr 使用不等式而不是 `.range_value in [[min, max]]`；
- cases 数量与 generation_summary 一致；
- **用例逐条回代约束（新增，阻断）**：存在 `cases.json` 时必须运行
  `python scripts/validate_cases_against_constraints.py --constraints <iter>/constraints.json --cases <iter>/cases.json --output <iter>/case_constraint_check.json`：
  exit 1（存在违规用例）或 exit 2（输入/格式错误）→ blocking issue（列出违规
  case id 与 constraint id 摘要）；报告 `unevaluable` 计入 checks[].warnings，
  不得当作“用例满足约束”的证据；TTK 路径与 mock 模式同样执行，mock 全 PASS 不能
  豁免本项；
- **Optional 存在性绑定核对（新增）**：运行
  `python scripts/check_presence_binding.py <iter>/constraints.json --output <iter>/presence_binding.json`；
  对 `uncoupled_optional_params` 中每个参数，核对 `constraint_check.json` 的
  `evidence.presence_audit` / `evidence.clause_coverage` 是否已逐参数对照文档给出
  落库约束或豁免理由；checker 报告未覆盖（缺失对应约束且无豁免理由）→ blocking
  issue（典型：`block_table` 存在性与 PA 布局无关联约束）；
- passed + failed = total；
- execution records 中 case id 可回溯到 cases；
- analysis 的根因属于固定枚举；
- 下一状态与根因/通过统计一致。
- 一段式算子（`function_signature` 不含 `GetWorkspaceSize`）合法；其 `outputs` 可含标量指针输出（`type` 为 `uint64_t`/`int64_t` 等、`format=N/A`、`dimensions=[]`），不得判为"缺失 GetWorkspaceSize"或误标框架参数。`is_single_function_mode` 字段已废弃，命中即阻断。

### ATK 覆盖规则 v2 检查（仅 `run_state.atk_coverage == true` 且 `test_framework == atk`）

读 `run_state.atk_coverage_mode`（缺省 `strict`）与
`generation_summary.json.atk_coverage`。必须对**带执行结果的最终 cases** 运行：

```text
python scripts/validate_atk_coverage.py --cases <iter>/cases.json --constraints <iter>/constraints.json --execution <iter>/execution_result.json --output <iter>/atk_coverage/atk_coverage_gate_report.json --n <run_state.case_count> --strict
```

（生成期的 `<iter>/atk_coverage/generation/atk_coverage_report.json` 不能替代这份 GATE 报告；规则 1 以有效用例数终判。
门禁报告写出后，脚本会把它删掉。）

**2026-12-24 用户决定：覆盖规则不达标不阻断流程。** 用例生成后必须能继续执行，不达标靠
后面的执行修复来完善，所以本项的任何结果都**不写 `blocking_issues`**：

- 退出码 0（无 GAP）→ 记录 `checks[].atk_coverage = passed`，摘要写入其 `summary`。
- 退出码 1（有 GAP）→ 把报告中 `status == GAP` 的 `rule_id` 与 `gap_detail` 写入
  `checks[].warnings`（不阻断）；`UNREACHABLE` / `NOT_APPLICABLE` / `UNVERIFIABLE` /
  `NOT_IMPLEMENTED` 不拦，把它们的条数写进摘要。
- 带了 `--atk-coverage` 但报告缺失，或校验器退出码 2/3 → 同样写 `checks[].warnings`
  （校验器崩溃要看得见，但不阻断）。
- 未带该开关 → 跳过本项，不产生任何 atk_coverage 检查。
- `--n`（`run_state.case_count`）小于规范目标 200 时在摘要记 `n_below_spec: true` 并提示。
- `--strict` 只影响退出码；模式由本检查决定不拦。

**汇总与总结论（仅 `run_state.atk_coverage == true` 且 `test_framework == atk`）**：完成上面的
覆盖规则检查后（此时执行结果已在），运行：

```text
python scripts/atk_coverage_summary.py --iter-dir <iter> [--prev-iter-dir <run>/iter_<上一轮补零三位>]
```

汇总三类（正常 / 特殊值 / 异常值）报告状态计数、GAP / 豁免明细、执行统计与总结论
（通过 / 未通过 / 未完成），写 `<iter>/atk_coverage/atk_coverage_summary.json` 与 `atk_coverage_summary.md`。
把 `overall.conclusion`、三类结论与待人工核对清单（异常类执行通过 / 无法判读用例**记为异常、待人工核查**、
执行失败原因含 `failure_detail` 摘要；特殊值 `execution.not_green` 与未执行目标清单如实记录，
未执行目标不会算通过）写入 `checks[].atk_coverage_summary` 及其 `warnings`；**同样不写入 `blocking_issues`**。
总结论只写报告，不改 `flow_control.py` 状态迁移。未带 `--atk-coverage` 时跳过本项。

real 模式额外追加 executor 门禁：对 `iter_dir/cases_executor.py` 运行
`python scripts/validate_artifacts.py executor <iter>/cases_executor.py`，命中
`_dummy_output` / `# [FALLBACK]` / `# TODO: CPU_GOLDEN` 任一标记或语法错误 →
`blocking_issues` 非空。CPU golden 已改为生成时 mock（形状感知 zeros），正常产物
不含这些标记；dummy 残留说明生成模板回归或产物被手工破坏，real 上传的会是假参考，
passed/failed 无业务语义，必须阻断。另注意 mock 化后精度比对本身无业务语义
（NPU 结果对比的是 mock zeros），passed/failed 反映的是执行成败而非精度。

分批模式（`run_state.atk_coverage == true` 且 `<iter>/atk_coverage/execution/batches/<class>/batch_plan.json`
存在；迁移前建的旧计划在 `<iter>/execution_batches/<class>/batch_plan.json`）没有迭代目录级
`cases_executor.py`：改为对计划里每个非 skipped 批次的
`<批次目录>/<dir>/cases_executor.py` 运行同一校验，任一命中标记、语法错误
或文件不存在都使 `blocking_issues` 非空。

用 **write 工具**将完整 JSON 一次写入 `<iter-dir>/quality_gate.json`，
写完 read 回读确认 JSON 完整可解析；
任何 blocking_issues 非空时 status 必须为 blocked。

`quality_gate.json` 的 `status` 字段取值必须规范：通过写 `passed`，阻断写
`blocked`，跳过写 `skip`（可视化侧按词表归一化，兼容 ok/success 等同义词；
写词表外的值会被归为 unknown 并显示「待确认」，不默认通过）。
质量门禁只确认阻断事实，不得跳过 failure-analyst 直接把表达式解析失败判成
`generator_bug`。约束语义或表达式有误时，next_state 应进入 DIAGNOSE，由
failure-analyst 判定是否为 `constraint_extraction`。

## TTK 例外（`test_framework == "ttk"`）

TTK 路径下，以下检查降级为非阻断诊断（写入 `checks[].warnings`，不使 status=blocked、
不删除已生成用例、不阻止进入执行）：

- Golden 覆盖率与准确度：TTK E2E 可使用现有自主推导或源码 Golden，`golden_manifest.json`
  不作为门禁，精度失败只记录；
- ACLNN 经 TTK 原生 runner 执行时同样不要求 E2E Golden plugin/manifest。

但下列仍为 TTK 路径的**阻断**项（基础可运行性）：

- 必需产物（`cases_ttk.csv` / `constraints.json` / `constraint_check.json`）不存在或不可读；
- 没有任何可执行用例；
- CSV/JSON 缺少执行器定位 API 所需的基础字段；
- 执行器自身报错，导致用例没有实际运行。

TTK 仅完成 command preparation、尚无 NPU 执行结果时，next_state 为 EXECUTE（等待真实
运行），不记为质量失败。读取 `run_state.json.test_framework` 区分 ATK/TTK：ATK 校验
`cases.json` 与标准执行统计；TTK 校验 `cases_ttk.csv`。
