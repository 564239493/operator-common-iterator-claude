# AGENTS.md

opencode 在本仓库工作时的项目指令。本项目是 CANN 算子迭代测试的 **opencode 原生编排器**；
opencode 是顶层运行时；Python 只承担确定性业务（校验、用例生成、执行适配），不调用 LLM。

## 核心流程

状态机：`PLAN → EXTRACT → GENERATE → EXECUTE → GATE → DIAGNOSE`

- 初始化 EXTRACT 固定执行：完整提取 → 可选 SUPPLEMENT/冲突合并 → 独立
  `constraint-checker` / `constraint-repairer` 语义检查修复循环（aclnn 时
  checker 每轮先自跑 `verify_relation_exprs.py` 做 Z3 正反例取证）；默认
  `--constraint-check-rounds 3`，通过可提前结束；达到上限仍有问题（报告 `failed`， 语义为预算耗尽）先征询用户：
   继续修复 → `scripts/extend_constraint_check.py` 扩容（+3 轮，`failed`→`needs_repair`）后继续 repair→check；
   选择停止才 → `BLOCKED`
- 全部通过 → `SUCCESS`
- 有失败 → `DIAGNOSE` 分析全部失败簇；所有簇均为约束问题且 findings 完整时，复制上一版
  constraints 到新 iteration，由独立 `constraint-updater` 最小修改，再 CHECK/REPAIR → GENERATE，
  不重新完整提取、不重跑 supplementer
- 全部为 `generator_bug` / `executor_bug` → 立即止损；混合根因 → `MIXED_FAILURE_REVIEW`
- 达到 max-iterations → `MAX_ITERATIONS`
- 约束簇证据不足时进入 `NEEDS_HUMAN_EVIDENCE`；人工补充后重新运行 failure analysis，
  形成可校验 findings 后再更新约束
- `--human-constraints-upload` 启用「人工约束上传通道」：
  前 `human-checkpoint-round` 轮纯自动迭代；
  到达检查点（`current_iteration >= human_checkpoint_round` 且以 constraint_extraction 失败）后弹**四选一**
  ——人工修复（状态 `AWAITING_HUMAN_CONSTRAINTS`，挂 `watch_constraints_copy.py`， 用户把修改后的约束上传到
  `<run>/iter_<N>/constraints_copy.json`，监听器检测到文件出现 + 稳定后唤醒会话，
  `apply_human_constraints.py` 接入下一轮；监听命令写成一条裸命令 `python 脚本.py 参数`
  （不加 shell 包装），用 bash 工具前台阻塞执行，见 WORKFLOW.md「长时间监听脚本必须写成一条裸命令」纪律）
  ——人工补充（append 到 `supplement_constraints.md` 重新诊断） 
  ——自动修复（原 UPDATE_CONSTRAINTS）/ 
  ——立即停止。
  此后每个失败轮都重新弹该四选一， 可逐轮切换。默认关闭（缺省 false，检查点退化为三选一，人工修复不可选）。
  详见`docs/WORKFLOW.md` §4「人工约束上传通道」

每轮产物只通过 `runs/<run-id>/` 下的文件交接，禁止跨 Agent 的隐式上下文污染。

> EXTRACT 前强制场景收集（**设备优先三段式，唯一路径**）：场景信息来自
> `--scenes "<场景描述>"` 预填文本或交互输入。固定顺序：① 先从文档"产品支持情况"
> **支持（√）的设备中让用户选择设备类型**（硬性必要项；`--scenes` 也只先做设备
> 对齐）；② 设备确定后确定**该设备下**的量化场景并让用户选择——**dim_axes 为 TTK
> 专属流程**：仅当 `test_framework=ttk` 时，**算子命中 `dim_axes.json` 就直接取其
> profile 的 `scenes` 让用户选择（可多选）**（生成阶段据此解析，不引入额外场景参数；
> 多选时 case-count 每平台总数按场景数均分；命中但所选不在 profile 场景内会
> fail-closed）；渲染 directive 时自动把场景 `layout_param`（如 inputLayout）收窄为
> 场景 `layouts` 清单，约束格式取值只来自 dim_axes 场景、不再取文档更大枚举
> （组合格式 `A_B`=输入 A/输出 B，见 `platform_dtype` §format）。**ATK 不走 dim_axes
> 逻辑**（不运行 `validate_dim_axes --list-scenes`、不按 dim_axes 生成 shape/场景、
> 不执行 dim_axes 的 FA 用例体检），直接按下文读文档识别——场景=具体
> 量化模板（非量化/伪量化/全量化-A8W8/K-C量化（A4W4）…，分类词不算场景；其它设备
> 专属场景不得出现；该设备无任何量化场景→无场景维度，落盘 `null`，不得用"非量化"
> 代替）；③ 可选参数取值（等值→fix、枚举→expand、大白话闭区间→展开整数序列）。
> AskUserQuestion 回显确认一次后写 `inputs/selection.json`
> （`{device_types, selection:{设备: null|{场景: null|{参数:[值...]}}}}`），
> 再由 `scripts/render_scene_directive.py --scope subset` 做结构校验并渲染
> `inputs/scene_directive.md`（机读块 `device_types`/`selection`/`param_modes`/
> `no_scene_devices`/
> `selection_policy`）回写 `run_state.scene`。**设备类型是硬性必要项**：未选出至少
> 一个文档"产品支持情况"设备全称，禁止读取/展示场景、禁止落盘/渲染/进 EXTRACT
> （`DEVICE_REQUIRED`/`EMPTY_SCENE` exit 2 硬拦截）。批处理（`iterate-directory`）
> 同样强制：认领前先在批次级确认**设备**（`servers.json` 与批次文档设备并集 + 逐文档
> 支持矩阵），再由 `scripts/batch_scene.py resolve` 校验并提示不支持/未列出的文档；
> 明确不支持/未列出的文档提示用户后跳过或继续。确认后的设备随 claim 以 `--scenes`
> 传入每个单算子 run，**每个 run 再确定该设备下的量化场景（TTK 命中 `dim_axes.json`
> 取其 `scenes` 多选；ATK 及未命中一律按文档识别）并征询用户**
> （批次原文已含唯一匹配场景时只回显确认）。legacy 全量场景扫描管线（scene-scanner
> Agent + `scan-scenes` Skill + `check_scene_conflicts.py`）**已下线删除，禁止调用**
> （原实现仅存 git 历史）。
> constraint-extractor 读 directive 按 `param_modes` 收窄（`{"fix": X}` 单值、
> `{"expand": [取值清单]}` 按清单收窄、缺键参数按文档和已选场景适配，已选场景
> 明确禁止的 Optional 参数显式生成 `param is None`；`no_scene_devices` 设备无
> 场景维度，不做场景屏蔽、不虚构量化/非量化区分）、按 `device_types` 收窄
> `product_support`——设备类型为"产品支持情况"具体设备名，直接与 √ 行取交集
> （无"通用"展开）；`product_support` 随后驱动用例生成（`generate_cases.py` 按
> `product_support` 逐平台生成，不读场景；唯一例外是收尾的执行平台选择——
> `_select_execution_platform` 优先 `run_state.scene` 单选设备，多选/未选回退
> `servers.json` 顺序，并据此确定性写出 `<iter>/cases.json`）。

## 常用命令

### 算子迭代

```text
/iterate-operator operator_docs/aclnnFoo.md --max-iterations 3 --case-count 10
/iterate-operator operator_docs/aclnnFoo.md --constraint-check-rounds 3  # 每个新约束版本最多 3 次语义 check
/iterate-operator operator_docs/aclnnFoo.md --max-iterations 5 --human-checkpoint-round 3  # 第3轮仍失败弹人工补充检查点（0=禁用）
/iterate-operator D:\operator_docs\aclnnFoo.md  # 支持项目外路径
/iterate-operator operator_docs/aclnnFoo.md --scenes "A2非量化groupListType等于2"  # 场景预填文本（仍先确认设备，再按设备识别场景）；未传则交互征询
/iterate-operator operator_docs/aclnnFoo.md --human-constraints-upload --max-iterations 5  # 人工约束上传通道：检查点选人工修复后挂起等用户上传 constraints_copy.json，监听触发下一轮
/iterate-operator operator_docs/aclnnFoo.md --web  # 默认不自动打开工作台页面；加 --web 才在首轮 CHECK 通过后自动拉起浏览器
/iterate-operator operator_docs/aclnnFoo.md --test-framework ttk --ttk-plugin /path/to/plugin.py  # TTK 前置算子插件，执行时自动作为 ttk --plugin 传入
/iterate-operator operator_docs/aclnnFoo.md --test-framework ttk --ttk-plugin /path/to/tests/assets  # 目录连同父目录/同级内容打包上传，解压后以目录传给 ttk --plugin
/iterate-operator operator_docs/aclnnFoo.md --test-framework ttk --csv-plugin /path/to/fill_group_list_data.py  # 生成 cases_ttk.csv 后调用脚本填序列化 tensor，输出新的最终 CSV
/iterate-directory operator_docs --max-iterations 3  # 串行执行目录中全部算子；未传 --scenes 时先列出设备并征询
/iterate-directory operator_docs --scenes "A2非量化"  # 批次确认设备后逐文档透传；量化场景每个 run 内确定（命中 dim_axes 取其 scenes 多选）
/iterate-directory --batch-dir runs/batches/<batch-id>  # 恢复中断的批次
/show-workforce  # 查看可用技能、子智能体和调度拓扑
```

### 确定性 Python 工具（scripts/）

所有脚本从项目根目录执行，Python 需先准备 `.venv`：

> Agent 使用 bash 工具时禁止执行 `source`、`activate` 或 `Activate.ps1`。
> 直接调用虚拟环境解释器：Windows 使用
> `.venv/Scripts/python.exe`，Linux/macOS/WSL2 使用 `.venv/bin/python`。
> 下面的激活命令仅供用户在交互终端准备环境。
>
> Agent 禁止使用 `python -c`、`python -` 或临时内联代码；应直接运行项目内已有
> `.py` 入口（不限于 `scripts/`，受保护目录中的脚本也允许执行）。文件内容与路径检查
> 优先使用 read/glob/grep 工具；bash 工具已返回 exit code，无需追加状态探针。
> Agent 也不得在 `runs/<current-run>/` 中生成一次性辅助 `.py`（例如
> `gen_constraints.py`、`check_*.py`）再执行或删除；结构化产物直接通过 write/edit 落盘，
> 确定性处理只调用项目已有正式入口。确实缺少通用能力时，应作为独立开发任务新增并
> 审查正式项目脚本，而不是在运行任务中临时造脚本。
> Agent 在迭代任务中禁止执行 `pip install`、`python -m pip`、`uv add` 或其他依赖
> 安装/升级命令。出现 `ModuleNotFoundError` 时停止当前阶段，报告缺失模块和失败命令；
> 依赖变更只能由用户在环境准备或显式维护任务中决定。不得根据猜测安装依赖。
>
> `init_run.py` 已创建首轮目录。后续轮次只在当前 run 中创建目录，路径由守卫插件校验。
>
> 迭代用 Python CLI 的短任务优先 bash 前台运行并给足 timeout。已知可能超过
> 前台上限的长任务一律走「脱离会话的子进程 + `generation_progress.py` 监听」模式
> （见 `generate-cases` 技能）；监听/等待命令写成一条裸命令（无变量/管道/循环），
> 用 bash 前台阻塞执行，超时原样重跑；禁止用 `while`/`ps`/`sleep`/`grep` 轮询，
> 禁止重复启动仍在运行的同一任务。

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cp servers.example.json servers.json   # 编辑 servers.json 填写真实执行机连接信息
python scripts/init_run.py --doc operator_docs/aclnnFoo.md --max-iterations 3
# 源码分析约束知识默认关闭；仅 ACLNN 且按算子名精准命中后加载
python scripts/init_run.py --doc operator_docs/aclnnGroupedMatmulV5.md --source-analysis-knowledge
python scripts/validate_artifacts.py constraints runs/.../iter_001/constraints.json
python scripts/validate_artifacts.py constraint_check runs/.../iter_001/constraint_check.json
python scripts/validate_artifacts.py cases runs/.../iter_001/cases.json
python scripts/validate_artifacts.py execution runs/.../iter_001/execution_result.json
python scripts/validate_artifacts.py analysis runs/.../iter_001/analysis.json
python scripts/validate_artifacts.py constraints_patch runs/.../iter_001/constraints_patch.json
python scripts/validate_artifacts.py source_evidence runs/.../iter_001/source_evidence.json
python scripts/validate_artifacts.py executor runs/.../iter_001/cases_executor.py
# 前台直接运行：命令中包含 python 和 generate_cases.py
python scripts/generate_cases.py --constraints .../constraints.json --output .../cases.json --count 10
# 后台 launch：`--` 后只放 generate_cases.py 的参数，不能重复放上面两个命令项
python scripts/generation_progress.py launch --output-dir runs/.../iter_001 -- --constraints .../constraints.json --output .../cases.json --count 10
python scripts/normalize_constraints.py .../constraints.json  # 原地规范化
```

### 环境配置

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp servers.example.json servers.json
# 编辑 servers.json 填写真实执行机连接信息
opencode  # 启动 opencode
```

## 子智能体调度表

所有流水线子智能体在主会话当前工作树中运行，共享同一个 `runs/<run-id>`。并行仅用于
写入互不重叠产物的阶段，不以文件系统隔离实现。每个子智能体的定义文件首行都要求
「开工第一步用 skill 工具加载下表技能」——opencode 没有自动预加载机制，该指令即预载等价物。

| 阶段 | 子智能体 | 开工首载技能 | 主要产物 |
|---|---|---|---|
| 约束提取 | `constraint-extractor` | `extract-constraints` | `constraints.json` + `extraction_provenance.json` |
| 插件契约分析（`--ttk-plugin` 条件） | `plugin-contract-analyst` | `analyze-ttk-plugin-contract` | `inputs/plugin_contract_review.json` |
| 源码分析（条件） | `source-analyst` | `analyze-source` | `source_raw.json` + `supplementary/uncertain/conflict-doc.md` + `conflict_candidates.json` |
| 约束补充（条件） | `constraint-supplementer` | `supplement-constraints` | `constraints_patch.json` |
| 失败后约束增量更新 | `constraint-updater` | `update-constraints` | 新版 `constraints.json` + `constraint_update.json` |
| 约束语义检查（每个新版本） | `constraint-checker` | `check-constraints` | `constraint_check.json` + `relation_examples.json`（脚本产，仅 aclnn） |
| 约束精准修复（检查发现问题） | `constraint-repairer` | `repair-constraints` | 修改当前 `constraints.json` |
| 用例生成 | `case-generator` | `generate-cases` | `cases.json` + `generation_summary.json` |
| FA 用例体检结论判读（GENERATE 后、EXECUTE 前；仅 TTK 且 dim_axes 命中 FA 融合算子） | `fa-case-reviewer` | `review-fa-case-coverage` | `fa_case_review/fa_case_review_decision.json` |
| 用例执行 | `case-executor` | `execute-cases` | `execution_result.json` + `cases_executor.py` + `cases_expanded.json` |
| 根因诊断 | `failure-analyst` | `diagnose-failure` | `analysis.json` |
| FA 融合算子测试设计（按需主/子代理，独立 `/design` 场景） | `fused-op-testdesign-agent` | 动态加载 `fused-op-*` | 多页签用例 xlsx + 覆盖度报告 |
| 提示词优化（仅离线沉淀） | `prompt-optimizer` | `optimize-prompt` | `prompt_update_proposal.json` |
| 质量门禁 | `quality-reviewer` | `validate-run` | `quality_gate.json` |

## 架构分层

### opencode 编排层（.opencode/）

- `.opencode/agents/*.md` — 专职子智能体定义（WHO：角色身份、权限白名单、
  返回契约；流程细节一律在各阶段技能，不重复抄写）。除迭代主链子智能体外，另含
  `fa-case-reviewer`（FA 用例体检判读）与 `fused-op-testdesign-agent`（FA 测试设计）
- `.opencode/skills/<name>/SKILL.md` — 流程与知识技能（HOW：可执行规则、输入清单、
  校验命令）。手写流程技能含 `iterate-operator`、`iterate-directory`、各阶段技能、
  `review-fa-case-coverage`，以及上游并入的 5 个 `fused-op-*`（测试设计/异常/一致/
  非连续/覆盖度；其中 `atc-cpu-golden-derivation` 已废弃留档——CPU golden 已在生成时
  mock 化，见 WORKFLOW.md）
  + `build_knowledge_skills.py` 生成的知识技能 43 个（`aclnn-*` / `torch-npu-*`，生成物禁止手改）
- `.opencode/commands/*.md` — 斜杠命令（`/iterate-operator`、`/iterate-directory`、
  `/show-workforce`；前两个是薄壳，正文引导加载同名技能）
- `.opencode/plugins/guard.js` — 写入守卫插件：受保护路径只读 + 活动 run 写隔离 +
  跨 run 访问禁止 + 高风险 shell 转 ask；deny → throw 阻断工具，ask → 以
  「需要用户确认」错误反馈（模型用 question 工具征询用户）；插件自身异常一律
  fail-closed 转 ask，绝不静默放行
- `.opencode/opencode.json` — 静态 permission 规则（受保护路径 edit deny、`.env` read
  deny、`python -c*` bash deny、依赖/Git/系统命令 bash ask）与动态插件配合
- `.opencode/runtime/task_scopes/` — 会话与 run 的绑定状态（不入库）

### Python 确定性层

**agent/generators/** — 保留的正式用例生成器（Z3 约束求解 + pairwise 组合）：

- `facade.py` → `TestCaseGenerator` 是公共入口，委托 `single_operator_handle` 按 platform 生成
- `common_model_definition.py` → `OperatorRule` Pydantic 模型，constraints.json 必须满足此校验
- `operator_handle_main.py` → `single_operator_handle` 正式生成逻辑
- `param_constraint_solve/z3_expression_solver_utils.py` → Z3 solver
- `param_constraint_solve/` 的量词展开：长度可静态确定且 ≤128 时，
  `all()/any()` 展开为逐元素 `And`/`Or`；
  `range()` 的上界能由 `len(p.shape) in dimensions`这类维度个数断言与常数推出时，改写成带 guard 的 `Implies` 合取。
  推不出或超限则回退 `ForAll`/`Exists`，求解失败仍 fail-closed；
  日志 `[Unroll]` / `[Unroll-Range]` 只表示发生展开，不是报错。
- `param_constraint_solve/static_prefilter.py` → 确定性预检（默认开启）：进 Z3 冲突消解（`choice_no_conflicts_expr_core`）之前， 
  用 Python 把文档约束在采样值上逐条求值，按固定顺序处理必然冲突的软静态；能就地修复的先修复（回代 / 就近重采样，值写回采样值），修不好才摘。
  整 shape 修成不同维度数时，该参数原来的维度数意图（`len(x.shape) == N`）一并摘掉，撤销时恢复。
  只动软静态、不改文档约束；dtype/format 不摘；Python 判不了的一律不碰，仍由 Z3 兜底；预检自身出错原样放行（fail-open）。
  摘谁不再取决于 Z3 每轮返回的冲突核。
  开关 `GlobalConfig.STATIC_PREFILTER_ENABLED` / `STATIC_PREFILTER_REPAIR`，
  环境变量`STATIC_PREFILTER=0`、`STATIC_PREFILTER_REPAIR=0` 可临时关闭；
  摘过东西时每次求解打一行 `[prefilter] operator '…': … dropped N (…), repaired M | kept K`。

**executer/** — 执行适配层（SSH + ATK 上传运行）：

- `runner.py` → `RunRequest` + `run_cases(mock|real|generate)` 三种模式
- `ssh.py` → asyncssh 连接、SFTP 上传、远程 ATK 执行
- `resources/generator.py` → 生成 `cases_executor.py`（CPU golden 生成时直接 mock：
  按用例 JSON 声明的 output 占位张量返回同 shape/dtype 全零张量，不经文档推导）
- `report_parser.py` → ATK xlsx 结果解析

**scripts/** — 确定性 CLI 工具，不调用 LLM：

- `init_run.py` — 创建 run 目录 + `run_state.json`；校验文档和 servers.json
- `run_state.py` — `run_state.json` 唯一写入器：主协调器 CLI 子命令（set-state / set-fields / set-constraint-check）+ 供脚本 import 的落盘库函数；其中 set-state 仅限人工调试——流程内的阶段迁移一律走 `flow_control.py advance`
- `init_batch.py` — 初始化批次目录
- `batch_state.py` — 批次状态迁移；场景未确认时 claim 返回 `needs_scene`
- `batch_scene.py` — 批次设备清单（并集 + 逐文档支持矩阵）与场景确认；`resolve` 写入 `batch_state.scene`，可 `--skip-unsupported` 跳过不支持该设备的文档
- `flow_control.py` — **阶段迁移唯一通道**：迭代流程的阶段推进（EXTRACT→GENERATE→EXECUTE→GATE→…）必须用 `python scripts/flow_control.py advance`，由其按状态机条件表裁决去向与迭代轮次递增；`run_state.py set-state` 仅限人工调试场景，流程中禁止用它做阶段迁移（iterate-operator 技能同款硬守卫）
- `generate_cases.py` — 调 facade 生成用例；TTK 时自动扫描算子知识目录的 `aux_params.json`，向 cases.json 注入辅助参数（如 `groupListData`），并在 CSV 转换后调用 `materialize_group_list_data.py`；传入 `--csv-plugin` 时跳过**全部内置序列化 tensor 流程**（插件值契约分析、`*_values` 生成与注入、`apply_plugin_case_contract`、groupListData materialize、算子专属 materialize），只产出结构 CSV（shapes/dtypes/formats/attributes 骨架），再用外部脚本对基础 CSV 做后处理（基础文件保留为 `cases_ttk.pre_plugin.csv`，插件输出写最终 `cases_ttk.csv`）；`ttk_plugin` 仍只用于 EXECUTE 的前置 metadata
- `execute_cases.py` — 调 executer 执行用例；TTK ACLNN 检测到 `group_list_data_report.json` 时自动加载算子 `__input__` 插件（`golden_resolution=input_plugin`）
- `operator_aux_params.py` — 从算子文档/知识目录识别值语义辅助参数，写 **run-local** `<run>/inputs/aux_params.json`（不写项目知识目录），供 generate_cases 注入 cases.json；`detect` 子命令可单独重跑识别
- `materialize_group_list_data.py` — 从 CSV 指定辅助属性（`--attr-name`，默认 groupListData）取显式序列（支持 JSON 字符串），按 `--validator`（group_list_data / non_negative_monotonic）校验并写回 list，可选清空目标 tensor 的 `input_data_ranges`；供 generation 自动调用
- `aux_input_plugin_template.py` — 通用 TTK `__input__` 插件模板；`generate_cases.py` 用 run-local spec 填入 `算子名 -> apply_aux_params` 和 `辅助参数 -> signature 位置` 映射，写到 `<iter>/golden.py`（不再绑定具体算子/参数名）
- `normalize_constraints.py` — 原地规范化 constraints.json（Tensor format、dtype 等）
- `bitfield_pack.py` — 位拼接参数（`groupSize` / `blockSize`）的确定性 `pack` / `unpack` / `lookup` / `verify` / `table` / `self-test`；`check-doc` 校验 `knowledge/aclnn/reference/bitfield_pack.md` 的打包值表与脚本 `TABLE` 逐行一致（`validate_aclnn_knowledge` 自动调用）。提取阶段只查表/调脚本，禁止手算位运算
- `verify_relation_exprs.py` — Z3 正反例验证：`constraints_in_parameters` 逐条采 satisfy/violate 实例 + 整桶矛盾检测，产 `relation_examples.json`（CHECK 阶段 checker 步骤 0 自跑，仅 aclnn；语法错误 exit 2，其余 advisory）
- `probe_param_pins.py` — 列表参数长度探测（CHECK 前 advisory，纯标准库）：
  `probe` 找出「`array_length` 未固定 + 被跨参数 `len(p)` 引用 + 无传递上界」的列表参数，产出 `param_probe.json`；
  `patch` 把 `inputs/param_pins.json` 的决策渲染成标准 `constraints_patch`，
  形如 `len(x) == N`、`len(x) in [2, 3]`、`2 <= len(x) <= 4`，
  交 `apply_supplement_constraints.py --origin param_pin` 合并；
  `parse` 把用户在问询中自由输入的文本按闭集语法解析成 `decisions`，
  语法为 `a=2`、`a=[2,3]`、`a=2~4`、`a,b=2`（同 `a=b=2`）、`全部=2`（同 `统一=2`），
  全角符号与中文标点先归一；
  全有或全无：任一片段失败即整句拒绝并回显格式清单；
  `--decisions-output` 在解析成功时合并落盘，决策与已有 `inputs/param_pins.json` 按组对齐，
  同 `group_id`/`leader` 原位替换、其余组保留，协调器无需抄写 JSON。
- `validate_artifacts.py` — 全阶段产物结构校验 + constraints 语义校验（含 `scene_scan` 校验）
- `validate_project.py` — 项目级校验
- `runtime_config.py` — 路径解析、prompt 版本发现、servers.json 校验
- `render_scene_directive.py` — 校验文本直输场景选择（`device_types` 空 → `DEVICE_REQUIRED` exit 2）、解析显式参数的 `param_modes`、渲染 `inputs/scene_directive.md`、回写 `run_state.scene`（legacy `--scan`/`--scope all` 已移除）
- `select_prompt.py` — ACLNN 提示词装配入口：manifest 路由 → 冻结 `prompt_v1.md`（base 核心层 + **必载知识清单**，模块正文不进快照）+`prompt_preanalysis.json`+`prompt_assembly.json`
- `select_torch_npu_prompt.py` — torch_npu 装配入口，镜像 `select_prompt.py`（manifest 路由 + 冻结三产物 + 平台契约校验）
- `build_knowledge_skills.py` — 把两 family manifest 知识模块生成 `.opencode/skills/{aclnn-,torch-npu-}<id>/SKILL.md` 注册技能（生成物禁止手改；canonical 变更后必须重跑，`--check` 只校验同步）
- `route_aclnn_knowledge.py` / `route_torch_npu_knowledge.py` — manifest 驱动知识路由（正向 trigger + `reject_on` 负向否决 + `depends_on` 依赖闭包）
- `validate_aclnn_knowledge.py` / `validate_torch_npu_knowledge.py` — 知识完整性预校验（manifest 字段、默认集、依赖闭包、跨 family 隔离、`reject_on` 合法性）
- `validate_prompt_assembly.py` — 校验冻结装配记录的全部 sha256 与模块顺序标记
- `validate_prompt_update_proposal.py` — 校验运行内沉淀的 `prompt_update_proposal.json`、目标边界（base_prompt / knowledge_* / torch_npu / no_update / run_only）与证据门禁
- `record_prompt_update_decision.py` — 仅在用户显式确认（`--confirmed-by-user`）后记录 approve/reject/defer，不改 canonical
- `record_prompt_update_application.py` — 记录已批准提案的 canonical 应用结果（`sha256_after`）与重跑校验，proposal 状态 approved→applied
- `classify_operator.py` — 算子分类（含融合/通算等执行路径判定）
- `collect_operator_source.py` — 算子源码闭包收集（include 不动点 + manifest + 报告）
- `extract_source_constraints.py` — 从源码快照提取确定性约束事实
- `locate_operator_source.py` — 在 operators-src 树定位算子源码
- `apply_supplement_constraints.py` — 补充约束 patch 确定性合并（重跑 normalize + validate）
- `merge_supplement_additions.py` — 旧 schema 2.0 run 的增量迁移兼容；2.1 在线更新不再调用
- `update_supplement_state.py` — 持久化补充事实 revision/hash 与已消费 hash，支持会话恢复
- `validate_supplement_effect.py` — 校验 findings 被 patch 覆盖且诊断 patch 不是全量 noop
- `constraint_update_state.py` — 从上一轮冻结约束准备新版本，并校验增量更新覆盖全部 findings 且不是 noop
- `watch_constraints_copy.py` — 人工约束上传通道的监听器：单次触发后退出，检测 `iter_<N>/constraints_copy.json` 从无到有 +
  稳定性校验（agent 不创建该文件，等用户上传），唤醒空闲会话（用 bash 前台阻塞执行；命令写成一条裸 `python 脚本.py 参数`，见 WORKFLOW.md）
- `apply_human_constraints.py` — 人工约束上传通道的确定性接入：校验链 + 建 iter_N+1 产物四件套 + 原子 run_state 更新 + 消费mv
- `apply_conflict_resolution.py` — 人工冲突裁决的机读合并层（不替用户决定胜负）
- `diag_fusion_step1.py` — 融合执行诊断第一步（step1 产物检查）
- `show_registry.py` — 展示技能/子智能体注册表

### 提示词与知识演进

ACLNN 与 torch_npu 现同构：`prompts/<family>_constraints/base.md` 为 **canonical
直接编辑**的提示词（只保留流程与未迁移规则，不复制 Pydantic schema）；`v4`/`v3`
为历史来源（provenance only），一次性机械拆分已完成、不再作为生成源（原迁移工具
`build_*_prompt_base.py` 已退场归档于 `archive/builders/`，仅留审计、不再 gate）。
再由 manifest 驱动的知识路由在 run
初始化（PLAN）阶段装配 `base 核心层 + 必载知识清单`，并冻结为 `prompt_v1.md` +
`prompt_preanalysis.json` + `prompt_assembly.json`（含模块 sha256 全集）。知识模块
正文不进快照，由 `build_knowledge_skills.py` 生成为 `.opencode/skills/` 下注册技能
（`aclnn-*` / `torch-npu-*`，生成物禁止手改）：extractor 按必载清单逐一 skill 加载
并写 `extraction_provenance.json`，checker 对照路由命中集审计"命中未应用"；其余
Agent（failure-analyst / constraint-updater / repairer / supplementer）按 description
信号自然触发加载。两 family 知识根
相互隔离（`knowledge/aclnn` / `knowledge/torch_npu`，由各自 validator 禁跨 family
引用；validator 同时做技能同步校验，canonical 漂移即拦截）；
extractor 只读冻结快照，不重走路由。v1-v4（torch v1-v3）仅作历史来源。
迭代优化只在 run 内写候选、变更说明和 `prompt_update_proposal.json`，按
base/common/feature/exact-operator/torch_npu/no-update 选择最小目的地。任务终态由
主协调器展示证据、适用范围和试验结果并逐条询问用户；只有明确批准后才能修改
canonical 文件（提升后须重跑 `validate_*_knowledge` + 路由 + 组装冻结校验，即
`init_run` + `validate_prompt_assembly.py --record`）。
详细契约见 `docs/PROMPT_ASSEMBLY.md` 与 `docs/PROMPT_EVOLUTION.md`。

### 产物目录结构

```text
runs/<operator>-<timestamp>/
  run_state.json           # 唯一真相源：状态、轮次、参数
  inputs/                  # 只读快照（算子文档 + prompt）
  iter_001/                # 第一轮产物
    constraints.json       # 必须满足 OperatorRule
    relation_examples.json # Z3 正反例取证（仅 aclnn，checker 步骤 0 产，每轮覆盖）
    generation_summary.json
    cases.json             # 紧凑表示；执行阶段展开为 cases_expanded.json
    cases_executor.py      # ATK 执行脚本（CPU golden 生成时 mock，无推导环节）
    execution_result.json  # passed+failed=total；真实 TTK/ATK 执行含 plog 采集元信息
    execution_logs/        # ATK 执行产物（atk.log、report/ 与 plog/{error_summary.log, raw/}）
    quality_gate.json      # next_state 决定流程走向
    analysis.json          # 全部 failure_clusters + root_cause_summary + overall_action
                           # + plog_error_info / atk_or_ttk_error_info 报错日志原文
  iter_002/
    constraints.json       # 从上一轮实际用例所用版本复制后最小修改
    constraints.json.pre_update
    constraint_update.json # finding → change → expected_effect 审计
```

批次目录：`runs/batches/<batch-id>/batch_state.json`

## 安全边界

- 禁止读取 `.env`（静态 permission 强制）；允许执行流程读取 `servers.json`，但禁止修改或输出其中的秘密
- 默认 `mode=real`；`servers.json` 缺失或不完整时停止并提示，禁止静默回退 Mock
- 算子文档可来自项目外路径；先只读复制到 `runs/<run-id>/inputs/`，后续 Agent 只用项目内快照
- `executer/` 与 `agent/generators/` 只读、可导入执行，禁止新增、修改或删除任何文件和子目录（文件工具由静态 permission 与守卫插件强制；`sed -i`、`git apply` 等命令行改文件方式由守卫插件按启发式拦截，非内核级强制）
- 活动任务中 edit/write/删除/移动/重定向写入只能作用于当前
  `runs/<run-id>/`（guard.js 插件强制）
- 活动任务不得读取其他 `runs/<other-run-id>/`；批次仅在前一 run 终态后切换
- Agent 业务产物只能写当前 `runs/<run-id>/`；canonical 文件（`prompts/**/base.md`、
  `knowledge/**`）修改只在任务终态后经用户**显式逐条批准**（question 工具），按
  `prompt_update_proposal.json` 的 `change.content` 由主协调器应用、
  `record_prompt_update_decision.py` 记裁决、`record_prompt_update_application.py` 记应用
  与重跑校验，随后重跑 `validate_*_knowledge` + `init_run` +
  `validate_prompt_assembly.py --record`。用户沉默、运行成功或批处理模式均不构成批准
  （详见 `docs/PROMPT_EVOLUTION.md` 与 `.opencode/skills/iterate-operator/SKILL.md` 第 10 步）
- 不自动提交、推送或删除文件
- 约束、用例、执行结果和分析结果必须先过 `scripts/validate_artifacts.py`

## 调度可见性

每次委派前输出：`调度 -> <agent> | 输入: ... | 预期产物: ...`
每次委派后输出：`完成 <- <agent> | 结论: ... | 产物: ...`

运行时观测：`/show-workforce` — 查看可用技能、子智能体和调度拓扑。

## 重要约定

- TTK 检测到 `metadataOptional` 等前置参数但 `run_state.ttk_plugin` 为空时，
  `execute_cases.py` 以 `TTK_PLUGIN_REQUIRED` 阻断；主协调器向用户索取路径后必须
  用 `run_state.py set-fields --set ttk_plugin=<路径>` 持久化再重试，避免重复询问。
- `constraints.json` 的 `allowed_range_value.type=range` 不允许 null 端点；开区间写 `constraints_in_parameters` 不等式
- `constraints_in_parameters` 每条约束必须带 `src_txt_line`（1-based 升序行号数组，指向
  算子文档快照中 `src_text` 引用条款的具体行；补充来源对应补充文档）；extractor 落盘前
  逐条核对、checker 复核、updater/repairer 保留或补全
- 反馈轮约束必须在上一轮 constraints.json 基础上按 id 原位修改：同 id 条目可直接修正，
  新增约束分配新 id，禁止重新提取/整份重写；每轮 UPDATE/REPAIR 后必须跑
  `scripts/diff_constraints_by_id.py` 门禁（exit 2 = 换 id 违规）
- `type=enum` 允许 null 作为离散候选；`expr` 中裸 null 规范化为 Python `None`
- `cases.json` 是紧凑表示；带 `length` 的列表类输入在执行阶段展开为 `cases_expanded.json`
- 诊断用例格式问题必须同时检查 `cases.json` 和 `cases_expanded.json`
- `execution_result.json` 的 `engine_error` 非空时不能宣称业务成功
- 真实 TTK/ATK 执行必须产出 `execution_result.plog`；failure analysis 同时读取 TTK/ATK
  日志、`plog/error_summary.log` 和必要原始 PLOG，不得仅靠 TTK/ATK stdout/stderr 下根因
- `analysis.json` 的 `param_failure_locations` 每条错误原因必须同时摘录
  `atk_or_ttk_error_info`（执行层报错原文，必填）与 `plog_error_info`（PLOG 对齐报错
  原文），标注来源并保留原文，禁止改写；无可对齐 PLOG 日志时后者才允许置空或省略
- `analysis.json` 的顶层 `root_cause` 只用于兼容；调度必须使用全部 `failure_clusters` 聚合并经
  校验的 `overall_action`，禁止把混合失败压缩成单一根因后自动修改约束
- `quality_gate.json` 的 `blocking_issues` 非空时 status 必须为 blocked，主协调器不得越过门禁
- 质量门禁 Agent 不修复其他 Agent 的产物，避免职责串味

完整设计见 docs/WORKFLOW.md，产物字段见 docs/ARTIFACT_CONTRACTS.md，可观测性见 docs/OBSERVABILITY.md，权限见 docs/PERMISSIONS.md。
