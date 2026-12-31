---
name: generate-cases
description: 从 constraints.json 生成 ATK JSON、TTK ACLNN CSV 或 torch_npu TTK E2E CSV。
---

# 用例生成规范

先校验约束，再执行：

```text
python scripts/generate_cases.py --constraints <constraints.json> --output <cases.json> --count <N> --test-framework atk
```

**ATK 覆盖规则 v2（仅 ATK）**：`run_state.atk_coverage == true` 时追加
`--atk-coverage`；类型含 `normal` 时 `--count` 必须显式给出（N = `run_state.case_count`）。
`--atk-coverage-mode`（strict/advisory）只是把一个值记进 `run_state.atk_coverage_mode`
和 `generation_summary.json.atk_coverage.mode`，没有任何逻辑读它，门禁也不按覆盖 GAP
阻断，所以可以不传。生成后自动跑 21 条规则的
`scripts/validate_atk_coverage.py`（显式 UTF-8），摘要写入
`generation_summary.json.atk_coverage`，报告落 `<iter>/atk_coverage/generation/atk_coverage_report.json`；
逐规则报告（含 GAP 明细）不要手工修改。这份是生成期报告，门禁报告
`<iter>/atk_coverage/atk_coverage_gate_report.json` 写出后会被取代并删除。

**用例类型（`--atk-case-types`）与特殊值（SPECIAL_VALUE）**：仅 ATK + `--atk-coverage`。
`--atk-standard commercial|ecosystem`（缺省 commercial）决定缺省生成哪几类；
`--atk-case-types` 逗号分隔 `normal,special,invalid`，**显式整体替换、缺省按标准解析**
（缺省：商业标准三类都生成，生态标准不生成异常用例）。两者从
`run_state.atk_standard` / `run_state.atk_case_types` 透传；未知值 / 重复值 / 空项
在生成前 fail-closed。类型不含 `normal`（只生成特殊值）时
不要求 `--count`、不产出 `cases.json`，但**仅支持独立调用本脚本**；`init_run.py` 会拒绝
这种组合，因为编排流程的 `flow_control` 门禁要求 `cases.json`。

类型含 `special` 时额外产出 `<iter>/cases_special.json` + `<iter>/atk_coverage/special_value_plan.json`，并自动跑
独立校验器 `scripts/validate_atk_special_value.py`（报告 `<iter>/atk_coverage/atk_special_value_report.json` +
`atk_special_value_report.md`：逐规则 PASS / GAP / NOT_APPLICABLE / UNREACHABLE 统计与缺口明细，
与 NORMAL 的 `atk_coverage_report.*` 同风格），摘要写入
`generation_summary.json.special_value`（含 `rule_summary` / `gap_rules` / `gap_details`）；
条数完全由规则 + 标准算出，**不吃 `--count`**。
特殊值生成失败只记成 `generation_summary.json.special_value.status=error`，不阻断正常用例。
类型含 `invalid` 时产出 `<iter>/cases_invalid.json` + `<iter>/atk_coverage/invalid_plan.json`，报告
`<iter>/atk_coverage/atk_invalid_report.json` + `atk_invalid_report.md`。

**dim_axes 场景（命中时）**：场景由 `run_state.scene` 解析，无需额外 scene 参数。
- 未在场景 `layouts` 声明的张量（如 `learnableSink`/`pseShift`/左padding/公共前缀）按
  参数卡 `shape_axes` + 场景轴取值范围组装 shape；无 `shape_axes` 才回退文档/角色 shape
  （**不再对未列张量 fail-closed**）。
- 需要 run 内覆盖 dim_axes 配置时追加 `--dim-axes-config <run>/inputs/dim_axes.local.json`。
- `--case-count` 是每平台总数；必须 ≥ 场景 `required_cases`（典型值+区间代表+布局数），
  否则 `ZERO_CASES_GENERATED`。

上面是 `generate_cases.py` 的参数形式（仅参考参数）。**实际运行一律经
`scripts/generation_progress.py launch` 启动，无论任务长短**：直接前台/后台调
`generate_cases.py` 会让 `read` 把生成器逐条 verbose stderr
（`logger_util.ThreadSafeLogger` 默认 `console_output=True` → `StreamHandler` → stderr）拉进 agent
上下文撑爆窗口；更致命的是把 `generate_cases.py` 挂成**长寿命后台 bash 任务**——后台 bash 任务绑定
所属会话生命周期，会话被中断/重启/上下文压缩时整棵进程树被杀（无 60 分钟上限，是会话生命周期杀，
不是固定时长杀），留下冻结的 `generation_progress.json`（`state=running/pid_alive=true` 从不写终态）。
故本项目用**脱离会话的子进程**：launcher 用前台 `bash`（~1 秒、exit 0）把 `generate_cases.py` 以
`CREATE_BREAKAWAY_FROM_JOB|CREATE_NEW_PROCESS_GROUP`（Windows）/ `start_new_session=True`（POSIX）
拉成脱离 job/session 的子进程，verbose 重定向到 `<iter>/generation_console.log`（只落盘、不进任何捕获流），
写一行 `generation_progress.json` 标记后**自身立即退出**——从此无长寿命 bg 任务可杀，唯一长寿命进程
是脱离会话的 `generate_cases.py`，`scripts/probe_breakaway.py` 已证其在 launcher 退出后存活到完成。
本项目守卫插件与 permission 规则对 shell 命令动态分类——未自动放行的命令会弹权限询问；
`generation_progress.py` 由守卫插件自动放行项目内 `.py` 入口、不弹询问。

launcher 命令（`--` 后是 `generate_cases.py` 的参数，不要带 `python`/脚本名）：

```text
python scripts/generation_progress.py launch --output-dir <iter> \
  -- --constraints <constraints.json> --output <iter>/cases.json \
  --count <N> --test-framework atk
```

launcher 在 ~1 秒内 stdout 打印**一行** JSON 标记（`pid`/`started_epoch`/`requested`/
`breakaway`/`state=running`）并写同名 `generation_progress.json`，然后 exit 0。
**launch 的 JSON 输出保持不变**（仓库外有驱动在解析）；`status`/`watch` 默认输出文本行，
`--json` 取原来的机器格式。
逐条 flush 的 JSONL 断点行数由后续 `status` 轮询读出，作为真实进度写入极小的
`generation_progress.json`（含 `state`/`per_platform.done`/`pid_alive`/`elapsed_seconds`）。
ATK coverage 生成时，进度行按本次 `--atk-case-types` 涉及的类型显示，不涉及的类型不出现：
running 期间每类一段（`正常值 done/requested`、`特殊值 已完成目标/计划目标`、`异常值 …`，
未开始的写"未开始"）并附预计剩余时间（后面的阶段还没开始时带 `≥`，表示下限）；
完成行从 `generation_summary.json` 读取各类的条数与状态（未启用/生成失败/无），不新增 summary 字段。
不带覆盖规则的运行只有平台进度。

### 监控纪律（关键，违反即前功尽弃或弹非业务询问）

**角色分工**：生成一律由 case-generator 子 Agent 用**前台** `bash` 跑 `generation_progress.py launch`
（~1 秒、exit 0）后**报告 pid/`<iter>` 路径、结束本轮**——子 Agent 寿命只有 ~1-2 分钟，无法等待
（同步执行，结束本轮即结束，收不到异步通知）。故**无论长短，一律脱离启动 + 交棒，等待与校验
由主协调器负责**。

据此（主协调器适用）：

- **等待完成（无业务询问）**：用 `bash` 工具**前台阻塞**执行一条无 shell 包装的绝对路径命令：
  `<python-absolute> <repo-absolute>/scripts/generation_progress.py watch --output-dir <iter-absolute> --interval 60`
  （给足 timeout）。`watch` 立即采样，随后每约 60 秒默认输出一行紧凑文本进度
  （`elapsed=… state=… pid=… pid_alive=… | <平台> done=x/y`），`complete`/`failed` 自动退出；
  ATK coverage 生成时 `|` 后改为本次涉及的三类用例进度与预计剩余时间
  （`正常值 67/100 | 特殊值 目标 37/270 | 异常值 未开始 | 预计剩余 ≥1m20s`），
  完成时同一行输出各类条数（`正常值 100 条 特殊值 267 条 异常值 71 条`）。
  超时未出事件就原样重跑同一条命令，不轮询、不 kill。**禁止**在该命令里
  使用变量、`cd`、管道、命令替换、`while`/`case`/`sleep`/`grep`/`head`/`ps`；否则守卫插件
  无法静态分析，向用户弹出非业务询问。
- **进度展示（无询问，主协调器适用）**：每次 `watch`/`status` 采样返回后，**只**把进度行
  原样转述给用户（含 `elapsed`/`state`/`pid`/`pid_alive`；running 时各平台
  `done/requested` 递增即活跃，ATK coverage 生成时为三类用例进度与预计剩余时间，
  complete 时为完成计数）；需要单次复核时用
  `python scripts/generation_progress.py status --output-dir <iter-absolute>`。
  **不要**在回复里复述执行的命令行、贴 JSON 原文或写等待/超时的过程说明——超时就直接重新发起
  同一条 `watch` 命令。不循环 read。
- **轮询回合排他（强制，防进度丢失）**：`state=running` 期间主协调器每回合**只**做"跑 status → 报进度
  → 决定下回合"；禁止在轮询回合发起探查性 read/grep/平台选择调查/记忆回溯/长思考——旁支疑虑推迟到
  complete/failed 之后，**绝不用调查取代一次轮询**。进度一旦从某回合起长时间空白，根因几乎都是
  "本该轮询的回合被旁支调查/长考占用"——这正是"有时有进度、有时没进度"的唯一可控根因。
- **`per_platform` 语义（防误判调查）**：running 期间 `per_platform` 列的是**正在生成的目标平台**
  （`generate_platform_outputs` 按 `product_support` 逐平台全部生成），**不是执行平台**；
  执行平台在全部生成完后由 `_select_execution_platform` 选定（优先场景阶段单选设备，
  多选/未选回退 `servers.json` 服务器及 `platforms` 顺序）。故 `per_platform` 出现
  `servers.json` 未覆盖的平台（如 A3）属**正常**、不是选错平台，**禁止**据此调查或 kill 重启；
  仅在 `state=complete` 后 `generation_summary.json.selected_platform` 不符 `servers.json` 时才处理。
  详见 `iterate-operator` skill 等待段。
- **progress.json 只是 advisory**：是否完成**只**以 `status` 的 `state=complete`（`generation_summary.json`
  存在）或 `failed` 为准。`state=running` 期间 `per_platform` 可能短暂空或残缺（多平台任务里已完成平台
  的 JSONL 被 convert 删掉、转成 `cases_<plat>.json` 而从进度里"消失"，属正常平台间过渡），**绝不**据此
  停掉生成进程。**绝不在已有 `cases_<plat>.json` 时重跑 `generate_cases.py`**——
  `generate_platform_outputs:192` 每平台先 `target.unlink` 删 `cases_<plat>.json` 再生成，重跑=丢弃已完成
  平台数小时成果；脱离进程被异常中止时（部分平台有 cases、部分没有、缺 `generation_summary.json`）
  **报告现状**让用户定夺，不自行重跑。
- **禁止**：用 `bash` 跑 `until`/`grep`/`tail -f`/`while`/`sleep`/`ps` 循环监视任何日志
  （弹非业务询问且是 verbose 源）；`python -c`/shell 查活；`read` `generation_console.log` 或
  `logs/generate_case_*.log` 全文；重复启动仍在运行的同任务（`status` 的 `pid_alive=true` 即仍在跑）。
- 失败时：`status` 默认文本在 `|` 后给出错误首行（截 200 字符）；需要**有界**错误摘录（≤20 行）时
  用 `status --json` 的 `error` 字段，据此报告 `generator_bug`，不自行解析日志。

生成过程中默认把每个成功用例立即写入
`<output-dir>/jsonl_checkpoints/<platform>/<operator>.jsonl` 并 flush；各平台目录隔离，
不会互相覆盖。可用 `--jsonl-save-path <dir>` 覆盖 checkpoint 根目录。

**重要：`--count` 是每个产品（platform）独立生成的数量，不是总数量。**
例如 `--count 100` 对 3 个产品会生成约 300 条用例（每个产品 100 条），
**禁止**将 count 除以产品数后再传入。脚本和 facade 内部已按 per-platform 处理，
调用方传入原始期望值即可。

`<iter-dir>/cases.json` 由生成器收尾**确定性写出**（执行平台 = `--platform` 显式指定
> 场景阶段单选设备 > `servers.json` 顺序首个覆盖平台），ATK 与 TTK 一致；校验目标固定为该
文件，**不**自选 `cases_<plat>.json`、**不**手工复制。随后执行
`python scripts/validate_artifacts.py cases <iter-dir>/cases.json`。禁止手工补造生成失败
的 case。保留 `<iter-dir>/generation_summary.json` 作为数量和平台摘要。ATK 路径下 cases
校验不通过即中断 GENERATE，不得因告警删除已生成用例或绕过校验继续。

若 `run_state.json.test_framework == "ttk"`，改为：

```text
python scripts/generate_cases.py --constraints <constraints.json> --output <iter>/cases_ttk.csv --count <N> --test-framework ttk --hs-scenario-mode <run_state.hs_scenario_mode> --server-config servers.json
```

`run_state.csv_plugin` 非空时必须追加 `--csv-plugin <run_state.csv_plugin>`。生成器在基础
`cases_ttk.csv` 完成后调用该本地脚本：

```text
python <csv_plugin> --input_case_csv <iter>/cases_ttk.pre_plugin.csv \
  --output_case_csv <iter>/cases_ttk.csv
```

基础 CSV 保留为 `cases_ttk.pre_plugin.csv`，最终 `cases_ttk.csv` 继续供 EXECUTE 使用；
调用日志与结果写入 `csv_plugin.log`/`csv_plugin_report.json`。启用 `--csv-plugin` 时
生成器跳过**全部内置序列化 tensor 流程**：插件值契约分析（`plugin_requirements` /
`value_constraints`）、`*_values` 生成与注入、`apply_plugin_case_contract`、
`inputs/aux_params.json`、groupListData materialize、aux `golden.py` 以及算子专属
materialize 都不跑；只产出结构 CSV（shapes/dtypes/formats/attributes 骨架），
序列化 tensor 由 `csv-plugin` 脚本写入最终 CSV。`ttk_plugin` 仍只用于 EXECUTE 的
前置 metadata。脚本非 0 退出、输出缺失、表头/行数变化或 ACLNN CSV 校验由通过变为失败时，
GENERATE 直接失败，不得回退使用基础 CSV。

所有产品的 `cases_<platform>.json` 仍分别生成并保留；执行平台选择与 ATK 同一逻辑
（`_select_execution_platform`：`--platform` 显式指定 → 场景阶段单选设备 → 按
`servers.json` 中服务器顺序及各服务器 `platforms` 顺序选择第一个已有用例桶的平台）。
`cases.json` 与 `cases_ttk.csv` 均由该选择派生。选择结果和原因写入
`generation_summary.json.selected_platform/platform_selection_reason`。
`cases_ttk.csv` 文件名固定、不取 `--output` 的文件名（`--output` 仅定位输出目录）。

torch_npu TTK 默认使用 `--hs-scenario-mode original`，完全使用原有
`agent/generators` 逻辑，不做 `tnd` / `bsnd` / `paged_attention`
场景拆分。只有用户显式选择场景拆分时才使用：

```text
--hs-scenario-mode planned
```

`planned` 才做场景拆分和投影。实际值必须从 `run_state.hs_scenario_mode`
透传；兼容旧 run，该字段缺失时使用 `original`，不得在 GENERATE 阶段重新决定。

TTK 与 ATK 一样，`count` 表示每个平台请求生成的统一中间用例数；实际数量以
`generation_summary.json` 为准，禁止复制相同 baseline 凑数。TTK 必须先由正式约束生成器产生 `<iter>/cases.json`；
CSV 只是该统一中间模型的框架 adapter 产物。同时检查 `ttk_conversion_audit.json`，
禁止手写 CSV 绕过 Z3 生成结果。`operator_family=hs` 默认不要求
`golden_manifest.json`；`operator_family=aclnn` 使用 TTK 原生 ACLNN runner，
同样不生成也不要求 E2E Golden plugin/manifest。

当 `run_state.ttk_plugin` 非空且存在插件值规格（`value_constraints.json`）时，生成器
会在写出 `<iter>/cases.json` 后自动调用 `apply_plugin_case_contract`：
注入 `template_run_mode`/`ori_kv_topk_mode`/`cmp_kv_topk_mode`，并按
seqused/cu_seqlens 规范化 KV/block table 物理 shape，产出
`<iter>/plugin_case_contract_report.json`。这是生成器内部行为，case-generator
不得手工重复注入或修改 CSV attributes；发现报告缺失/异常时按 generator_bug 报告。

## 生成后诊断

`post_check_report.json` 不是必需产物，默认不创建。Z3 约束、Python 复检、
场景覆盖与 domain coverage 的问题可保留在 `generation.log`、
`generation_summary.json` 或转换 audit 中。

- **ATK**：`validate_artifacts.py cases` 不通过即阻断 GENERATE，不得降为 warning 继续。
- **TTK**：Golden 覆盖率、准确度、场景覆盖率只记 warning，不删除用例、不阻断功能流程；
  但所选执行平台 `semantically_clean_count=0` 时必须由生成器以
  `HS_SEMANTIC_GATE_FAILED` 阻断，禁止进入 TTK 转换/EXECUTE。`planned` 模式缺失其
  计划内必需场景时同样阻断。

当前正式工作流没有独立 post-check CLI，`post_check_report.json` 也不属于产物契约。
生成阶段只调用上述生成入口和 `validate_artifacts.py cases`。如以后正式增加复检，
应先实现项目入口、产物契约与测试，再更新本技能。

正式生成器调试日志按算子和平台分别写入
`logs/generate_case_<operator>_<platform>.log`。同一平台的分场景生成共用该平台日志，
不同平台不得混写到同一个 `generate_case_*.log`。
