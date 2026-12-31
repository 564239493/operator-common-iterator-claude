---
name: execute-cases
description: 以 ATK 或 TTK 模式准备/执行用例，并输出 execution_result.json。
---

# 用例执行规范

real 模式已拆为 **generate → real-run** 两步：生成与上传执行分离，避免 real 重生成
覆盖 generate 产物。CPU golden 已在生成时直接 mock（形状感知 zeros，不经文档推导，
无生成后改写环节）。

平台选择：生成阶段可能已有多个 `cases_<platform>.json`，但执行阶段只跑一个平台。
默认不要传 `--platform`，执行器会按 `servers.json` 里服务器 `platforms` 数组顺序，
选择第一个已有 per-platform 用例且被服务器覆盖的平台。若旧的 `cases_ttk.csv` 由其他
平台生成，执行器自动复用匹配平台的 `cases_<platform>.json`，重组 `cases.json` 和
`cases_ttk.csv`，不重跑 EXTRACT 或正式用例生成。`--platform` 只作为人工覆盖项。

## real 模式两步

### 1. generate（生成 executor + expanded）

```text
python scripts/execute_cases.py --generate \
  --cases <iter>/<any-generated-cases-json> \
  --output <iter>/generate_result.json \
  --doc <run>/inputs/<doc>.md --operator <op> \
  --server-config servers.json --run-id <run-id>
```

产出 `<iter>/cases_executor.py` 与 `<iter>/cases_expanded.json`。通用模板直接内联
mock CPU golden（`# CPU golden: MOCKED at generation` 块，无占位标记）；
`generator.py::_SPECIAL_TEMPLATES` 中其余算子直接生成完整实现
（aclnnGroupedMatmulV5 专属模板的 CPU 标杆段同样为 mock，NPU 侧为专属实现）。
不连 SSH。

### 2. 自检 + real-run（上传 + 跑 atk，不再重生成）

先自检：

```text
python scripts/validate_artifacts.py executor <iter>/cases_executor.py
```

`validate_artifacts.py executor` 执行 Python AST 语法检查并拦截 dummy 标记回归；
不要再用会触发权限询问的 `python -c` 做重复检查。

`valid:true` 才进 real-run；否则重新 generate 最多 1 次后再检；
仍不过则写 `execution_result.json`（status=error,
engine_error="executor 校验未通过"）并停止。通过后执行：

```text
python scripts/execute_cases.py --mode real \
  --cases <iter>/<any-generated-cases-json> \
  --output <iter>/execution_result.json \
  --doc <run>/inputs/<doc>.md --operator <op> \
  --server-config servers.json --run-id <run-id>
```

real 不再自动生成 executor；iter_dir 缺 generate 产物时会短路报错。执行后：

```text
python scripts/validate_artifacts.py execution <iter>/execution_result.json
```

真实 ATK 执行结束后 runner 自动同步本次 PLOG（`servers.json` 的
`atk.collect_plog`/`atk.plog_dir`，缺省回落 `ttk.*` / `/root/ascend/log/debug`）：
`<artifact>/plog/raw/` 保存原始日志、`plog/error_summary.log` 保存远端
`grep -rn ERROR` 结果、`plog/manifest.json` 保存收集状态，路径与状态写入
`execution_result.plog`（与 TTK 链一致）。执行前必须在服务器 `env_init` /
`env_init_script` 中清理 plog 目录（与 TTK 相同写法），否则 error_summary.log 会混入
该机历史 run 噪声、无法与本轮 case 对齐：

```text
source /usr/local/Ascend/ascend-toolkit/set_env.sh && { test ! -d /root/ascend/log/debug || find /root/ascend/log/debug -mindepth 1 -delete; }
```

真实执行是默认行为。配置缺失时停止并提示用户补充，禁止回退 Mock。只有用户明确传入
`--mode mock` 时，才运行 Mock 用例：

```text
python scripts/execute_cases.py --mode mock --cases <cases.json> --output <execution_result.json>
```

执行结束后运行 `python scripts/validate_artifacts.py execution <execution_result.json>`。
网络、认证、环境和框架故障写入 `engine_error`，不要伪装成普通 case fail。

## 特殊值批次（`<iter>/cases_special.json`，正常执行完成后再跑；仅当 `run_state.atk_case_types` 含 `special`）

必须用显式模式，输出与日志都要隔离（不覆盖 `cases.json` / `execution_result.json` /
`execution_logs/`）：

```text
python scripts/execute_cases.py --generate --cases-scope explicit \
  --cases <iter>/cases_special.json --output <iter>/atk_coverage/execution/execution_result_special_generate.json \
  --artifact-dir <iter>/atk_coverage/execution/execution_logs_special --doc <run>/inputs/<doc>.md --operator <op>
python scripts/execute_cases.py --cases-scope explicit \
  --cases <iter>/cases_special.json --output <iter>/atk_coverage/execution/execution_result_special.json \
  --artifact-dir <iter>/atk_coverage/execution/execution_logs_special --doc <run>/inputs/<doc>.md --operator <op> --run-timeout <T>
```

- `--run-timeout` 已接到 ATK 的 `RunRequest.atk_timeout`（仅 `--cases-scope explicit` 生效，默认 auto
  路径不读它）：单批缺省 1800 秒；分批执行时 `<T>` 取批次计划里该批的 `timeout_seconds`。
- `--generate` 与 real 用**不同的 `--output`**：过滤发生在 generate 的展开产物上，统计
  （`metadata_only_filter` / `special_rule_filter`）只随 generate 的结果文件返回；real 覆盖写会
  把它们冲掉。`--include-metadata-only` / `--exclude-special-rules` 要**传给 generate**（real 再传
  不会把已被 generate 剔掉的用例找回来）。分批执行时这些过滤改成 `execute_case_batches.py plan`
  的批次计划参数，generate 与 real 用同一份计划，不再分别传（见下文「多用例 / 大占用用例分批执行」）。
- METADATA_ONLY（单用例字节超限）默认不随批；要一起跑才加 `--include-metadata-only`。
- 大内存用例（如 `boundary_top.v2` 的 4～8 GB top）先白盒核对用例正确性，再执行其余规则时
  加 `--exclude-special-rules boundary_top.v2`（逗号分隔多个 rule_id；未知规则名报错）。
- `cases_special.json` 为空（无 Tensor 输入算子）时跳过本批次。
- 跑完把执行结果回写目标记录（真机运行失败的目标降级 `NOT_EXECUTABLE`）并复核三态：

```text
python scripts/apply_special_value_execution.py --plan <iter>/atk_coverage/special_value_plan.json \
  --cases <iter>/cases_special.json --execution <iter>/atk_coverage/execution/execution_result_special.json
python scripts/validate_atk_special_value.py --constraints <constraints.json> \
  --plan <iter>/atk_coverage/special_value_plan.json --cases <iter>/cases_special.json \
  --execution <iter>/atk_coverage/execution/execution_result_special.json
```

- 特殊值执行失败不阻塞门禁（`flow_control.py` 只读 `execution_result.json`），但必须如实记录。
- 校验器写 `atk_special_value_report.json` 与同名 `.md`（缺省 `<iter>/atk_coverage/` 下，可 `--output` /
  `--md-output` 改路径）：逐规则给 `PASS / GAP / NOT_APPLICABLE / UNREACHABLE` 状态、目标状态
  分布与缺口/豁免明细；控制台打印规则一览与 `summary` 计数。`--execution` 会把真机失败的
  `NOT_EXECUTABLE` 目标计入对应规则的 GAP。

## 异常值批次（`<iter>/cases_invalid.json`，仅当 `run_state.atk_coverage == true` 且 `run_state.atk_case_types` 含 `invalid`）

必须用显式模式，输出与日志和正常 / 特殊值隔离；`cases_invalid.json` 不存在或为空数组时跳过本批次：

```text
python scripts/execute_cases.py --generate --cases-scope explicit \
  --cases <iter>/cases_invalid.json --output <iter>/atk_coverage/execution/execution_result_invalid_generate.json \
  --artifact-dir <iter>/atk_coverage/execution/execution_logs_invalid --doc <run>/inputs/<doc>.md --operator <op>
python scripts/execute_cases.py --cases-scope explicit \
  --cases <iter>/cases_invalid.json --output <iter>/atk_coverage/execution/execution_result_invalid.json \
  --artifact-dir <iter>/atk_coverage/execution/execution_logs_invalid --doc <run>/inputs/<doc>.md --operator <op> --run-timeout <T>
python scripts/apply_invalid_execution.py --plan <iter>/atk_coverage/invalid_plan.json \
  --cases <iter>/cases_invalid.json --execution <iter>/atk_coverage/execution/execution_result_invalid.json \
  --output <iter>/atk_coverage/invalid_plan.executed.json
```

- 回写用 `--output` 写新目标记录 `<iter>/atk_coverage/invalid_plan.executed.json`，生成侧
  `<iter>/atk_coverage/invalid_plan.json` 保持原样；
  执行通过 / 失败 / 未执行与原报错记在目标记录 `execution_summary` 与各槽位 `execution` 块里。
- `validate_atk_invalid.py` 没有 `--execution`；执行信息从回写后的目标记录读。生成侧仍用
  `validate_atk_invalid.py` 校验 `<iter>/atk_coverage/invalid_plan.json`（报告 `<iter>/atk_coverage/atk_invalid_report.json`）。
- **异常用例执行失败即成功**：失败原因（`failure_reason` / `failure_detail`）由人工核对，汇总报告
  列出待人工核对清单；执行通过或无法判读的用例**记为异常，交人工核查**（汇总里 `anomaly=true`、
  `review=记为异常，人工核查`），并算未通过。
- 特殊值批次：正式交付时必须执行全部目标，不能屏蔽；临时测试用 `--exclude-special-rules` 或
  metadata_only 屏蔽的目标也要如实记录未执行——汇总报告列出 `execution.not_green`
  （如 `EXECUTION_NOT_RUN`）与未执行目标清单，不会算作通过。
- 异常值执行失败不阻塞门禁、暂不进 DIAGNOSE（`flow_control.py` 只读 `execution_result.json`），
  但必须如实记录。
- 分批执行见下一节（`--class invalid`）；分批后回写与复核用合并后的
  `<iter>/atk_coverage/execution/execution_result_invalid.json`。

## 多用例 / 大占用用例分批执行（仅 `run_state.atk_coverage == true`）

正常 / 特殊值 / 异常值三类用例各自用 `scripts/execute_case_batches.py`（显式模式）分批，
批次目录 `<iter>/atk_coverage/execution/batches/<class>/`（`<class>` = `normal` / `special` / `invalid`），
每批一个 `batch_NNN/` 目录，远端文件名带 `--remote-suffix _bNNN` 隔离；批次必须**串行**。

1. 切批（三类各一次）：

```text
python scripts/execute_case_batches.py plan --iter-dir <iter> --class normal
```

- 默认参数：`max_cases=500`、`max_bytes=8 GiB`、`large_bytes=2 GiB`、`smoke_cases=3`、
  `run_timeout=1800`、`large_run_timeout=3600`、`retry_on_timeout=1`；可用 `--max-cases` /
  `--max-bytes` / `--large-bytes` / `--smoke-cases` / `--run-timeout` / `--large-run-timeout` /
  `--retry-on-timeout` 覆盖，参数写进 `batch_plan.json`。
- `metadata_only`（单用例字节超 32 GiB）缺省不进任何批、记入 `excluded.metadata_only`；要随批才加
  `--include-metadata-only`。`--exclude-special-rules` / `--exclude-invalid-rules` 也在 plan 时
  一次传入（记入 `excluded.special_rules` / `excluded.invalid_rules`），generate 与 real 用同一份计划。
- 估算字节 > `large_bytes` 的用例一条一批（`kind=large`，超时用 `large_run_timeout`），排在普通批
  之后；冒烟批取最前 `smoke_cases` 条普通用例先跑；不洗牌，保持源文件顺序。
- 白盒核对后整批屏蔽：`--skip-batch <batch_id>`（可重复），该批记 `skipped`，不执行也不进合并结果。
- 输出里的 `runnable_batches` 是非 skipped 的批次数；为 0（全部 skipped）时跳过 run 与 merge。
- 重新 plan 时沿用上一版里用例完全相同且仍有效的 `done` / `skipped` 批次（`carried_over` 计数；
  批次 `cases.json` 指纹对不上或结果不再判 done 的不沿用）；`--fresh` 不沿用。plan 之后用例文件
  变了，`run` / `merge` 会拒绝（退出码 2），需重新 plan。

2. 执行、查看进度与续跑：

```text
python scripts/execute_case_batches.py launch --iter-dir <iter> --class normal
python scripts/execute_case_batches.py status --iter-dir <iter> --class normal
python scripts/execute_case_batches.py watch --iter-dir <iter> --class normal --interval 60
```

- 批次执行可能远超前台上限：用 `launch` 把 `run` 作为**脱离会话**的子进程启动后立即返回
  （输出落 `<iter>/atk_coverage/execution/batches/<class>/run_console.log`，进度落 `run_progress.json`），
  再用 `status` / `watch` 查看；不要把 `run` 挂成长寿命后台任务。`watch` 写成一条裸命令前台
  阻塞执行，超时原样重跑。短任务可直接前台 `run`。
- `status` / `watch` 默认每个采样输出一行文本进度：

  ```text
  elapsed=512.3s | normal 247/1000 (25%) 19/76批 running b020(13条) 95s/1800s eta≈42m | special 0/182 (0%) 0/14批 pending | invalid 0/10 (0%) 0/10批 pending
  ```

  每段依次是：已完成用例 / 应执行用例（百分比）、已完成批 / 总批、状态、当前批次（条数、
  已用时 / 超时）、按已完成批次估的剩余时间。状态取值：`running` 在跑、`pending` 没启动、
  `done` 全部完成、`stopped` 停在某批（带批次号、状态和原因）、`ended` 进程已不在、
  `crashed` 进程异常退出。
  采样行原样转述给用户即可，不复述命令行、不贴 JSON、不写等待或超时的过程说明。
  `--json` 输出完整字段（未完成批次列表、日志尾部、`exit_code`）。
- 逐批 generate → `validate_artifacts.py executor` 自检 → real。完成判定同时满足：`status` 为
  `success`/`failed`、报告记录数 == 本批上传条数、`engine_error` 为空。超时或记录数不符记
  `incomplete` 并按 `retry_on_timeout` 重试（超时每次加倍）；SSH / 上传 / executor 自检 / 报告缺失等
  硬故障记 `failed` 不重试。任一未完成即停、**不写合并结果**，流程停在 EXECUTE；再次运行 `run`
  （或 `launch`）就是续跑，跳过 `done` 的批，只做 `pending` / `incomplete` / `failed`
  （`running` 按 `pending` 重做）。没有 `--resume` 参数。
  客户端超时后远端是否残留 atk 进程尚未真机确认，续跑前先人工确认。
- 同一轮同一时刻只允许一个 `plan` / `run` / `merge`（锁 `<iter>/atk_coverage/execution/batches/.lock`，不分类别）；
  被占用时退出码 2，等它结束再跑。迁移前建的旧计划留在 `<iter>/execution_batches/<class>/`，本类后续命令跟着
  旧位置走，不搬历史目录。锁文件里只留当前持有者一条记录，命令结束时清空。
- `run_progress.json` 记 `running` 但进程已不在时，下一个 `plan` / `run` / `merge` / `launch`
  会补记 `crashed`；`status` / `watch` 不改文件，耗时按最后一次写入时间冻结。
- 本地过期产物清理：每次 real 前清掉本批 `execution_logs/` 里上一次运行留下的旧 xlsx / atk.log /
  PLOG 原始日志（只清本批本地产物，不动远端，也不动本轮新产物）；用例内容变了或合并前也会清掉
  对应旧产物。合并时先清空合并 plog 的 `raw/`，只保留本轮各批的原始日志。
- 多余产物清理：批次 done 后删掉本批 `execution_logs/result.json`（执行器留的同一次结果副本，
  与本批 `execution_result.json` 重复）；合并成功后删掉被屏蔽批次在中断运行里留下的目录
  （没有执行结果，重新启用该批次时会重新生成）。合并结果 `input_artifacts` 引用的每批
  `cases.json` / `cases_executor.py` / `cases_expanded.json` / `constraints.json` 不动。

3. 合并（全部非 skipped 批次 done 后）：

```text
python scripts/execute_case_batches.py merge --iter-dir <iter> --class normal
```

写 `<iter>/execution_result.json`（normal）/ `<iter>/atk_coverage/execution/execution_result_special.json`（special）/
`<iter>/atk_coverage/execution/execution_result_invalid.json`（invalid）：`passed/failed/total` 求和、`records` 拼接、
`task_report_data` 重算、PLOG 合并到 `<iter>/execution_logs/plog/`（normal）或
`<iter>/atk_coverage/execution/execution_logs_*/plog/`（special / invalid；串接 `error_summary.log`、
汇总 `manifest.json`、按批 `raw/batch_NNN/`）、新增 `batches` 字段；合并结果自动过
`validate_artifacts.py execution`。未完成时不写目标文件。

4. 三类后续：normal 直接作为最终 `execution_result.json`；special 用合并后的
   `<iter>/atk_coverage/execution/execution_result_special.json` 执行 `apply_special_value_execution.py` 回写目标记录 +
   `validate_atk_special_value.py --execution` 复核；invalid 用合并后的
   `<iter>/atk_coverage/execution/execution_result_invalid.json` 执行 `apply_invalid_execution.py --output
   <iter>/atk_coverage/invalid_plan.executed.json` 回写。
   正常用例的 `cases.json` 规则校验读完整文件（不是批次文件），分批不改变规则口径。

## TTK 分支

当 `run_state.json.test_framework == "ttk"` 时，不执行上面的 ATK generate/real-run 流程：

先确认 `cases_ttk.csv` 存在且可读。当前 HS/E2E 默认只做 NPU 功能运行，
不要求 `golden_manifest.json`，不调用 `derive-ttk-golden`，不做精度/覆盖率
门禁。ACLNN 同样直接使用 TTK 原生 ACLNN runner。若生成阶段使用了
`--csv-plugin`，当前 `cases_ttk.csv` 已是插件输出（基础文件保留为
`cases_ttk.pre_plugin.csv`，证据见 `csv_plugin_report.json`）；执行阶段仍读取
`cases_ttk.csv`，不得改用基础文件或重新运行插件。

结果判定（ACLNN 链 `scripts/execute_ttk_aclnn.py`，2026-10-13 裁决）：
**results.csv 有结果行 = TTK 执行正常**——成败只看用例行（全过 `success` / 有败
`partial`|`failed`），`engine_error` 恒空，失败用例按 `failed` 计数正常推进
GATE→DIAGNOSE 继续迭代（exit code 非零但结果齐全时经 `command_warning` 留痕）；
**无 results.csv = TTK 本身执行异常**（`status=failed` 且 `engine_error` 非空，
推进器在 EXECUTE 态直接 BLOCKED，需检查执行环境）。精度结果
（`precision_passed/failed`）只记录、不入成败。E2E 链（`executer/ttk_runner.py`）
同语义：仅缺 results.csv 时报 `TTK 未生成 results.csv` 引擎错误。

HS/E2E 在 command preparation 和 real 执行前都会重新核对服务器平台。如果
`generation_summary.selected_platform` 不被服务器覆盖，但其他
`per_platform_files` 有匹配桶，则自动 retarget；结果记录在
`execution_result.platform_retarget`。

```text
python scripts/execute_cases.py --test-framework ttk --generate \
  --cases <iter>/cases_ttk.csv --output <iter>/execution_result.json \
  --hs-scenario-mode <run_state.hs_scenario_mode>
```

真实执行使用：

```text
python scripts/execute_cases.py --test-framework ttk --mode real \
  --cases <iter>/cases_ttk.csv --output <iter>/execution_result.json \
  --server-config servers.json \
  --hs-scenario-mode <run_state.hs_scenario_mode>
```

**前置算子 plugin 检查（仅 TTK）**：`execute_cases.py` 会从 `constraints.json`
识别 `metadataOptional` 等由前置算子填充的输入。若 `run_state.ttk_plugin` 非空
（由 `/iterate-operator --ttk-plugin` 写入），会自动作为 ttk 的 `--plugin` 使用；
命令行 `--plugin` 优先。路径可为本地文件、本地目录（TTK ACLNN 会连同其父目录
上下文——即同级目录——一起打包上传，解压后按目录传入）或 `/` 开头且本地不存在的
远端绝对路径。需要自定义打包根时加 `--plugin-root <目录>`。
若两者都没有，真实执行会以 `TTK_PLUGIN_REQUIRED`
（`requires_user_action=true`）exit 2，并在 `detected_params` 列出参数名。
此时必须向用户索取插件路径后重试：

```text
python scripts/execute_cases.py --test-framework ttk --mode real \
  --cases <iter>/cases_ttk.csv --output <iter>/execution_result.json \
  --plugin <用户给定路径> --server-config servers.json ...
```

用户给出路径后先持久化，避免恢复/重试重复询问：

```text
python scripts/run_state.py set-fields --run-dir <run-dir> --set ttk_plugin=<用户给定路径>
```

随后重试执行时 `execute_cases.py` 会自动读取 `run_state.ttk_plugin`，无需再次询问。
不得自行猜测 plugin 路径。未检测到前置算子参数时不要主动追加 `--plugin`。

默认不加载算子 Golden（与 case-executor 契约一致：仅用户明确要求精度对比时
才用）。用户明确要求时在命令中追加 `--with-golden`；精度失败只记录、不阻塞
功能执行。`--no-golden` 为默认行为，两者都不得关闭 TTK worker 的内部格式
运行时初始化。

远端目录由 `servers.json.ttk.remote_root` 控制，单次目录名为算子名_时间点；结果与日志
HS/E2E 结果下载到 `<iter>/ttk_artifacts/`；ACLNN 结果下载到
`<iter>/ttk_aclnn_artifacts/`。两者执行后都自动将 `ttk.plog_dir`（默认
`/root/ascend/log/debug`）打包同步到各自 artifact 目录的 `plog/raw/`，同时产出
`plog/error_summary.log`（远端 `grep -rn ERROR`）和 `plog/manifest.json`，路径与状态写入
`execution_result.plog`。执行前必须在 `ttk.env_init_script` 中完成 plog 目录清理
（与 ATK 链同一要求），否则 error_summary.log 会混入该机历史 run 噪声、无法与本轮
case 对齐：

```text
source /usr/local/Ascend/ascend-toolkit/set_env.sh && { test ! -d /root/ascend/log/debug || find /root/ascend/log/debug -mindepth 1 -delete; }
```

该写法固定目标目录、覆盖隐藏文件且目录不存在时不失败。不得自动回退 ATK 或 mock；只有 run_state 明确为
`mode=mock` 时才执行 TTK mock。
## fusion 模式（通算融合算子，`run_state.execution_strategy=="fusion"`）

仅当 `run_state.execution_strategy=="fusion"` 时启用；否则走上面 real 两步。fusion 走
4 步执行流程（fusion 走 `_SPECIAL_TEMPLATES` 专属 `.tpl`，已是真实实现而非 mock）。

### 1. generate（与 default 相同）

```text
python scripts/execute_cases.py --generate \
  --cases <iter>/<cases>.json --output <iter>/generate_result.json \
  --doc <run>/inputs/<doc>.md --operator <op> \
  --server-config servers.json --run-id <run-id>
```

fusion 的 `cases_executor.py` 走专属 `.tpl`，为完整实现。

### 2. 自检

仍执行 `validate_artifacts.py executor`。runner 会在连接和上传前重复执行
该门禁，失败时直接终止。

### 3. real-run（4 步流程）

```text
python scripts/execute_cases.py --mode real --strategy fusion --num <case_count> \
  --cases <iter>/<cases>.json --output <iter>/execution_result.json \
  --doc <run>/inputs/<doc>.md --operator <op> \
  --server-config servers.json --run-id <run-id>
```

runner 内部按 4 步执行：① CPU 标杆(dist/gloo) ② NPU 级联标杆(dist/hccl/is_bm)
③ dist_cpu→cpu_benchmark 改名 ④ 精度对比(accuracy_load)。每步远程命令完整落
`execution.log`。路径门禁（`rank_0`/`rank_1` 非空）失败写 `engine_error` 终止。
精度对比结果记入 `comparison_result`，**不入成败**；`passed/failed` 只反映执行成败。

### 4. 校验

```text
python scripts/validate_artifacts.py execution <iter>/execution_result.json
```

fusion 时校验 `fusion_phases` + `dir_check_passed` 全真，`comparison_result` 可选
（记录性，不校验阈值）。
