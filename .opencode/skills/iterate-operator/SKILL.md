---
name: iterate-operator
description: 编排算子约束提取、用例生成、执行、诊断和提示词优化闭环。用户要求运行或迭代算子测试流程时使用。
argument-hint: <项目内或外部算子文档路径> [--scenes "<场景描述>"] [--src path] [--prompt path] [--supplement-constraints path] [--source-analysis-knowledge] [--max-iterations N] [--constraint-check-rounds N] [--case-count N] [--atk-coverage] [--atk-coverage-mode strict|advisory] [--atk-standard commercial|ecosystem] [--atk-case-types normal,special,invalid] [--mode real|mock] [--server-config path] [--operator-family auto|aclnn|hs|torch_npu] [--test-framework auto|atk|ttk|constraints] [--ttk-plugin path] [--csv-plugin path] [--hs-scenario-mode original|planned] [--human-checkpoint-round N] [--human-constraints-upload] [--resume-run <run-dir>] [--batch-dir path] [--web]
---

# 算子闭环迭代

参数：`$ARGUMENTS`

先读 `docs/WORKFLOW.md` 与 `docs/ARTIFACT_CONTRACTS.md`，然后严格执行：

> **阶段迁移硬守卫（强制）**：所有阶段状态迁移一律运行
> `python scripts/flow_control.py advance --run-dir <run-dir>`，由代码读取落盘产物、
> 按内置规则表裁决去向并落盘（TRANSIT=迁移 / HOLD=条件未满原地等待 / NOOP=终态 /
> NO_ROUTE=需人工，决策证据见 stdout 与 `<iter>/transition_decision.json`）。
> **禁止直调 `run_state.py set-state` 做阶段迁移**（其兜底边校验会对非法边 exit 2，
> `--force` 仅限人工恢复逃生口）。`set-constraint-check` 子状态回写与 `set-fields`
> 字段回写不受影响。等待态的用户决定只能经 `--user-decision approve|stop` 转达，
> 模型不得代替用户决定。

1. 解析参数。算子文档支持绝对路径、项目相对路径和包含 `..` 的外部相对路径。
   `operator-family=auto`、`test-framework=auto`；未传 `--prompt` 时由
   `init_run.py` 按文档类型选择并装配最新 ACLNN prompt 或隔离的 torch_npu prompt；
   `torch_npu` 是内部 family 名 `hs` 的显式 CLI 别名。
   auto 仅对已有 TTK adapter 的六个重点算子选择 `ttk`；其余 torch_npu API 选择
   `constraints`，只运行约束提取/补充/校验，不误入必然失败的用例生成。
   max-iterations=5，constraint-check-rounds=3，case-count=10，mode=real，
   server-config=`servers.json`。`constraint-check-rounds` 是**每个新约束版本**的语义
   check 最大轮数：首轮完整 EXTRACT 后执行，后续仅在 UPDATE_CONSTRAINTS 产生新版本后执行；
   与 `max-iterations` 相互独立，check 通过提前结束。
   human-checkpoint-round=3（0=禁用）；迭代到该轮仍以 constraint_extraction 失败时，
   在下一轮开始前弹人工补充检查点（AskUserQuestion 四选一）。需 `max-iterations > 该值` 才有意义。

   `--atk-coverage` 默认关闭（仅 `test_framework=atk` 生效）；打开 ATK 用例覆盖规则 v2
   且用例类型含 `normal` 时**必须显式传 `--case-count N`**，不再吃默认 10。
   `--atk-coverage-mode`（strict/advisory）可选；它只把一个值记进
   `run_state.atk_coverage_mode` 和 `generation_summary.json.atk_coverage.mode`，
   没有任何逻辑读它；覆盖规则 GAP 在 GATE 只记 warnings、不阻断
   （生成后必须继续执行，靠执行修复完善用例）。
   `--atk-standard commercial|ecosystem`（缺省 commercial）与 `--atk-case-types
   normal,special,invalid`（逗号分隔、显式整体替换、缺省按标准解析）可选：决定生成
   正常 / 特殊 / 异常三类用例中的哪些；解析结果写入 `run_state.atk_standard` /
   `run_state.atk_case_types`（及 `atk_case_types_source`）。

   `--human-constraints-upload` 默认关闭；开启时检查点为**四选一**（人工修复 / 人工补充 / 自动修复 / 立即停止），
   前 `human_checkpoint_round` 轮仍纯自动迭代，检查点之后每个失败轮都重新弹该四选一 （可逐轮切换）。 
   未开启`human-constraints-upload`时检查点退化为三选一（人工修复不可选）。详见下方「挂起、监听与唤醒」节。

   `--scenes "<场景描述>"` 可选；提供时原文存 `run_state.scenes`，作为场景预填文本。
   场景收集强制分三段且**设备优先**：先让用户从文档"产品支持情况"支持的设备中选择
   设备类型（硬性必要项），设备确定后再确定量化场景：**算子命中 `dim_axes.json` 时
   直接取该 profile 的 `scenes` 让用户选择（**可多选**）**，未命中才读文档识别**该设备下**的量化
   场景并让用户选择，最后可选填写参数取值。未提供 `--scenes` 时同样先选设备。场景收集是
   强制步骤，至少选择出设备类型才允许进入 EXTRACT。详见 SCENE_SCAN 子步骤。

   `hs-scenario-mode=original`；只有用户显式传入
   `--hs-scenario-mode planned` 时，torch_npu + TTK 才启用 TND/BSND/
   paged-attention 场景拆分和投影。该参数对 ACLNN/ATK 不生效。
   `--ttk-plugin <路径>` 可选，仅 TTK：建 run 时写入 `run_state.ttk_plugin`，
   EXECUTE 阶段由 `execute_cases.py` 自动读取并作为 ttk 的 `--plugin` 传入
   （本地文件、本地目录或 `/` 开头的远端绝对路径；本地目录会连同父目录上下文
   ——同级目录——一起打包上传，远端解压后按目录传入）。非 TTK 传入即报错，
   不要与 ATK 混用。
   `--csv-plugin <本地脚本路径>` 可选，仅 TTK：建 run 时写入 `run_state.csv_plugin`。
   GENERATE 完成 `cases.json → cases_ttk.csv` 后，生成器以
   `--input_case_csv <基础CSV> --output_case_csv <最终CSV>` 调用该脚本；基础 CSV 保留为
   `cases_ttk.pre_plugin.csv`，最终 `cases_ttk.csv` 继续供 EXECUTE 使用。启用时跳过
   文档驱动的辅助参数构造、groupListData materialize 和 aux `golden.py`；`ttk_plugin`
   的值契约保留。脚本必须本地存在且为 `.py`；失败（非 0/输出缺失/表头或行数变化）
   以 `CSV_PLUGIN_FAILED`/`CSV_PLUGIN_OUTPUT_INVALID` 阻断 GENERATE。非 TTK 传入即报错。
   `--src` 可选，指定算子源码目录（项目内或外部）；未提供时可用
   `python scripts/locate_operator_source.py --aclnn-name <算子名>` 定位后再传。
   省略 `--src` 则跳过源码分析，退回纯文档驱动流程。
   `--source-analysis-knowledge` 默认关闭；显式传入时，仅对 ACLNN 自动提示词装配
   启用 `source_analysis` 类知识，并继续要求 `operator_name_eq` 精准命中。不得与
   `--prompt` 同用，也不得用于 torch_npu。

    `--web` 默认关闭；开启时在「首轮 CHECK 通过后 DASHBOARD 拉起」步骤把 `--web`
    透传给 `raise_dashboard.py` 打开浏览器；不传则仅确保 server 就绪并返回 URL、
    **不自动打开浏览器**。该旗标只影响是否自动开浏览器，不影响 server 与工作台可用性。
2. 调用 `python scripts/init_run.py` 创建 run（透传 `--src`、`--ttk-plugin`、`--csv-plugin`、
   `--supplement-constraints`、`--source-analysis-knowledge`、`--operator-family`、`--test-framework`、
   `--hs-scenario-mode`、`--constraint-check-rounds`、`--scenes "<场景描述>"`、`--atk-coverage`、
   `--atk-coverage-mode`（可选；只把值写入 `run_state.atk_coverage_mode`，
   没有任何逻辑读它，可以不传）、`--atk-standard`、`--atk-case-types`（可选）等参数，
   `--scenes` 原文存 `run_state.scenes`（场景直输模式标记），
   `--batch-dir` 是目录批次内部参数不传）。该命令把外部文档只读复制到 run 的 `inputs/` 目录，
   后续 Agent 必须使用返回的 `operator_doc_snapshot`。若传入 `--src`，把算子
   源码关键文件浅快照到 `inputs/src_snapshot/`，写入 `run_state.operator_src_snapshot`
   （为空则第 5 步跳过 source-analyst，退回纯文档驱动）。若传入
   `--supplement-constraints`，只读复制到 `inputs/supplement_constraints.md`，
   写入 `run_state.supplement_constraints`。
   `--human-constraints-upload` 透传给 `init_run.py`，置 `run_state.human_constraints_upload=true`
   （默认缺省 false，现有路由行为不变；详见下方「挂起、监听与唤醒」节）。
   `--resume-run <run-dir>` 不创建新 run，而是从已有 run 目录的 `run_state.json` 恢复：
   纯文件驱动，不依赖聊天历史——读 `state` + `current_iteration` + iter 目录产物
   判定从何处续跑（见下方「挂起、监听与唤醒」节恢复路径）。
   如果提供了 `--batch-dir`，创建成功后必须立刻调用
   `python scripts/batch_state.py --batch-dir <batch-dir> attach-run --run-dir <run-dir>`，
   再进入 EXTRACT；这样会话中断时目录批次可以定位并恢复该 run。
3. full scope 若默认真实模式缺少服务器配置或配置字段不完整，立即停止并把命令返回的
   `message`、`server_config` 和 `errors` 提示给用户。不得自动切换到 mock。
   只有用户显式传入 `--mode mock` 才能执行 Mock。constraints-only 不执行远端，
   不要求服务器配置。
4. 在主会话展示完整计划、可用 Agents、每阶段输入/输出和终止条件。
5. `init_run.py` 成功后 state 为 `PLAN`；主协调器必须继续推进到 EXTRACT，不能仅创建 run 后结束。
   **委派 constraint-extractor 之前**，主协调器必须先运行
   `python scripts/flow_control.py advance --run-dir <run-dir>`
   （推进器裁决 PLAN→EXTRACT 并落盘；run_state.json 一律经 `scripts/run_state.py` /
   `scripts/flow_control.py` 写入，禁止手动 edit）。
   extract-constraints 在写 `constraints.json` 前会校验 state 已是 `EXTRACT`，未推进会被拦截并
   空跑一轮。该完整提取只发生在初始化首轮；执行反馈轮推进为 `UPDATE_CONSTRAINTS`，复用并
   最小修改上一轮约束，不再委派 constraint-extractor。

**SCENE_SCAN 子步骤（设备优先的三段场景收集，唯一路径）**：场景信息来自
`--scenes "<场景描述>"` 预填文本或交互输入。legacy 全量场景扫描管线（scene-scanner
Agent 扫 `scene_scan.json` + `check_scene_conflicts.py` 冲突预判 + `--scan`/
`--scope all`）已下线删除，禁止调用（原实现仅存 git 历史）。现行流程固定按
**设备类型 → 量化场景 → 参数取值** 三段收集，且**后两段只能在设备确定之后进行**。

**第 1 段（强制）：选择设备类型**
- 读 `<run-dir>/inputs/<doc>.md` 的"产品支持情况"章节，列出该算子**支持（√）**的
  设备全称；文档未列出或明确不支持的设备不得作为候选。
- `--scenes` 非空时先**只做设备对齐**：文本含设备关键字（"A2"/"A3"/"910B" 或设备名
  子串）→ 对齐到支持设备全称；对不上或命中多个 → 列出候选让用户重选，不得放行。
- 未传 `--scenes`、或文本中没有可用设备 → 用 AskUserQuestion 让用户从支持设备中
  选择（可多选；文档仅 1 个支持设备时回显该设备并确认一次）。**设备未选定前，禁止
  读取/展示量化场景清单、禁止写 selection.json、禁止渲染 directive、禁止推进
  EXTRACT。**
- 对齐后与 `servers.json` 各服务器 `platforms` 并集比对：无执行机 → 警示"该设备无
  执行机，real 执行无法进行"（**不阻断**，约束提取仍可进行）。
- 用户拒绝提供设备时，向用户确认是否停止任务（不得静默跳过场景步骤继续提取）。

**第 2 段（设备确定后）：识别并选择该设备下的量化场景**
- **dim_axes 为 TTK 专属流程**：**仅当 `test_framework=ttk` 时**才判断是否命中 dim_axes；
  **ATK 不走 dim_axes 逻辑**（不运行 `validate_dim_axes --list-scenes`、不按 dim_axes 产出
  shape/场景、不执行 dim_axes 的 FA 用例体检），直接跳到下方「文档量化模板识别」。
- **优先 dim_axes 命中（单一场景来源，禁止再引入 `--dim-axes-scene`，仅 TTK）**：设备确定后先运行
  `python scripts/validate_dim_axes.py --operator <算子名> --list-scenes` 判断是否命中：
  - 若输出 `profile` 非空（算子命中 dim_axes 的某个 profile）→ **候选场景直接取该输出的
    `scenes` 列表**，不再做文档量化模板推演、不得臆造；用 AskUserQuestion 让用户从中选择
    （**支持多选**）。选中的场景名（1..N 个）写入
    `selection.json` → `run_state.scene.selection`，生成阶段据此解析，**不传任何额外场景参数**。
    多场景时 `--case-count` 是**每平台总数**，会按所选场景数均分（每个场景至少 1 条；若某场景
    分到的条数低于其覆盖所需，生成会报错，请增大 case-count）。
    若用户所选不属于该 profile 的场景、或只选设备无场景 → 生成会以
    `DIM_AXES_SCENE_UNRESOLVED` 硬失败（fail-closed，不再静默回退 legacy），因此这里必须让
    用户从 `scenes` 清单中选择。
  - **格式取值严格来自 dim_axes 场景**：渲染 directive 时 `render_scene_directive.py` 会自动把
    所选场景的 `layout_param`（如 `inputLayout`）取值收窄为「该场景 `layouts` 的键清单」写入机读块
    `param_modes`，并在正文加 dim_axes 格式约束提示。EXTRACT 必须据此产出 `allowed_range_value`
    （`expand` 清单），**格式取值只能来自 dim_axes.json 当前场景，禁止再从文档取更大的格式枚举**。
    组合格式名 `A_B` 表示**输入为 A、输出为 B**（如 `BSH_BNSD` = 输入 BSH、输出 BNSD；
    `NTD_TND` = 输入 NTD、输出 TND），详见 `platform_dtype` 知识模块 §format。
  - **dim_axes 场景形状需与文档硬 shape 自洽**：dim_axes 的 `layouts` 只描述轴顺序，
    一个布局只能表达一种形状。若文档对同一张量的形状按参数分支（典型：`attenMask`
    在 `sparseMode` 0/1 需完整 S×S、2/3/4 需固定 2048×2048），必须先在 dim_axes 选定
    一个 regime（如把该张量固定为某一合法形状），或在该场景的参数取值阶段用
    `param_modes` 把冲突参数收窄到该 regime；**不要指望后续靠放宽文档约束兜底**。
    未在 `layouts` 声明的可选张量，由提取阶段产出 `shape_axes`、生成器复用场景轴取值，
    不必强行补进 dim_axes 布局。
  - 未命中 profile（`profile` 为空 / 提示"未命中任何 profile"）→ 才走下面的文档量化模板识别。
- （未命中 dim_axes 时）主协调器重新读文档快照（产品支持情况、参数说明、约束说明、量化相关小节），
  **只针对已选设备**识别量化场景。提取规则（沿用历史三段式的量化模板规则）：
  - 场景 = 具体量化模板，名称直接编码量化方式/位宽（如 `非量化`/`伪量化`/
    `全量化-A8W8`/`全量化-A4W4`/`K-C量化（A4W4）`/`全量化-GQA`），按文档实际用词；
    "量化模式"等上级分类词不是场景，其下说明/约束拆入各真实模板；
  - 无设备标注的通用场景合并到已选设备；文档标注"与 X 相同"时按 X 的场景集；
  - 只保留**文档不仅提到、而且给出了该场景下参数取值约束**的场景；
    ACLNN_ERR_*/参数校验失败场景一律跳过；
  - 不得凭算子名/参数名臆造；**其它设备专属场景不得出现在本设备候选里**。
- 若 `--scenes` 文本已包含场景关键词 → 先与上述该设备场景清单匹配：唯一命中则
  预填；匹配不上或命中多个 → 列出候选让用户选择，不得静默接受。
- 用 AskUserQuestion 让用户选择该设备下的量化场景（可多选；可提供"全部"并展开为
  实际场景名）。多设备时逐设备识别、逐设备征询。
- 若该设备在文档中**没有任何量化场景** → 该设备无场景维度：不选场景，selection
  该设备值写 `null`，明确告知"仅按设备收窄"；不得用"非量化"等模板名代替
  （"文档没有该维度"不等于"在该维度上选了非量化"）。文档含量化参数信号但识别不到
  具体场景 → 只作 advisory 提示（可能遗漏剪枝），仍按无场景维度处理，不补造场景。

**第 3 段（可选）：参数取值**
- 收集所选场景下的显式参数取值（`--scenes` 中已给出的先解析）；用户可跳过（保持
  "按文档和已选场景自适应"）。多场景时同一参数取值应用到全部已选场景；用户明确
  指定只作用于某场景时按场景分别落盘。
- 解析细则：
  - 等值："等于2" / "=2" / "取2" → 单值 → `fix [2]`；
  - 枚举："取0和3" / "=0,3" / "0,1,2" → 多值 → `expand [0,3]`；
  - **闭区间大白话**："x的shape为2-6维" / "grouplist取值为4-6之间" / "2~6" /
    "2到6" / "2-6之间" / "介于2和6之间" → **展开为整数序列**（expand，步进 1，
    仅支持整数区间）：`2-6` → `[2,3,4,5,6]`；"维"/"之间"等是语义标注，不进值清单；
  - **跨度上限**：展开超过 32 个值时不静默处理——向用户提示区间过大，请收窄范围，
    或经用户明确确认后改为只取区间边界值 `[lo, hi]`；
  - **开区间话术**（"以上"/"以内"/"不超过"/"大于"）：param_modes 仅支持有限取值
    集合，必须向用户说明并请其给出确定上下界（或列出具体候选），不得自行截断；
  - 参数名对不上文档参数表 → 回报用户修正。

**回显确认（强制一次）**：把三段结果以表格（设备全称 / 量化场景 / 参数取值列表）
展示，无场景维度设备的量化场景列显示"（无场景维度）"；凡区间解析出的 expand 清单
必须显示**完整展开结果**（如 `x: [2,3,4,5,6]（维度数）`、`groupList: [4,5,6]`）。
AskUserQuestion 让用户【确认/修改】；确认后才允许落盘。**批处理已完成批次级确认、
且透传文本唯一命中场景时，只回显结果、不再追问**（避免每个算子重复确认）。

> **批处理场景来源**：`iterate-directory` 在批次级只确认**设备**，并把设备别名 +
> 用户场景原文作为 `--scenes` 透传。本 run 第 1 段先对齐设备；若透传文本不含可匹配
> 的量化场景，**继续执行第 2 段**读本文档识别该设备下量化场景并征询用户，批处理
> 不得因此跳过场景步骤；若批次文本已含场景且唯一匹配，只回显确认、不重复询问。

**设备必选硬门槛（强制）**：未选出至少一个可对齐文档"产品支持情况"的设备全称之前，
禁止写 `selection.json`、禁止渲染 `scene_directive.md`、禁止推进 EXTRACT；用户明确
拒绝提供设备时，向用户确认是否停止任务（不得静默跳过场景步骤继续提取）。
`render_scene_directive.py` 以 `DEVICE_REQUIRED`（device_types 为空）/
`EMPTY_SCENE`（selection 无任何有效设备条目——设备值 `null` 是合法条目，
全"仅设备"选择不触发）exit 2 硬拦截——收到该返回时回到设备/场景征询重新选择，
不得伪造 selection 绕过。

**落盘**：确认后写 `<run-dir>/inputs/selection.json`（**值级形态**）：
`{"device_types": [<设备全称>], "selection": {<设备全称>: null | {<量化场景>: null | {参数: [值...]}}}}`
（设备值 `null` = 该设备**无场景维度**（该设备在文档中无任何量化场景），仅按设备
收窄；模板值 `null` = "保持自动"；显式参数 → `{param: [values]}`；"全部"须展开为
实际场景名，不得把"全部"写成模板键；文本模式**不支持** `fix_all_default`——无场景
参数枚举，需要固定全部默认值时请显式列出各参数）。

**渲染**：
`python scripts/render_scene_directive.py --selection <run-dir>/inputs/selection.json --run-dir <run-dir> --scope subset`
（文本直输模式唯一调用形态：无 `--scan`，`--scope` 仅 `subset|off`——脚本已移除
legacy 参数；仅做结构校验、无枚举交叉校验；exit 2 阻断并按 `code`/`errors` 提示修正。
设备支撑：无执行机的设备仅警示不阻断——约束仍可提取，real 执行阶段自然失败。）
渲染产出 `inputs/scene_directive.md`（机读块
`<!-- scene: {device_types, selection, param_modes, no_scene_devices, selection_policy} -->`，
`no_scene_devices` 为无场景维度设备清单）并回写
`run_state.scene`（`scene.source` = scenes_param / interactive_input）。

**EXTRACT 消费**：EXTRACT 调度消息须把 `inputs/scene_directive.md` 路径一并传入
constraint-extractor；extractor 读 directive 的 `device_types` 收窄 `product_support`
（与文档 √ 行取交集，无"通用"展开）；按 `param_modes` 产 `allowed_range_value`
（`expand` 用取值清单、`fix` 单值、缺键按文档和已选场景适配）；已选场景禁止的
Optional 参数必须产出 `param is None`；**仅提取所选设备/所选场景的约束**——未选
设备、未选场景专属条目不产出（与所选场景共用的基础约束保留）；`no_scene_devices`
设备（无场景维度）不做场景屏蔽，仅按设备收窄，不得虚构量化/非量化区分。该
`product_support`
随后驱动 `generate_cases.py` 逐平台生成——**设备选择经约束提取驱动生成，不直接改
生成逻辑**。执行反馈轮不重写 prompt 或 directive，constraint-updater 继续读取同一
场景指令，保持跨轮稳定。

6. 初始化首轮按顺序委派：
   - **EXTRACT（fork-join，仅初始化首轮）**：当 `run_state.operator_src_snapshot` 非空时，
     **并行**委派 `constraint-extractor`（产 `constraints.json` +
     `extraction_provenance.json`——必载知识清单逐条 skill 加载的 applied/
     not_applicable 记录，首轮 CHECK 用它审计"命中未应用"）与 `source-analyst`
     （extract 域：产 `<iter>/source_raw.json` + `inputs/supplementary-doc.md` +
     `inputs/uncertain-doc.md` + `inputs/conflict-doc.md` +
     `inputs/conflict_candidates.json`）；两者只读文档快照、互不写对方产物，可并行。
     barrier（两者都完成）后进补充。`operator_src_snapshot` 为空时只委派
     `constraint-extractor`，退回纯文档驱动。
   - **PLUGIN VALUE CONTRACT（EXTRACT barrier 后；Metadata/TTK 条件触发）**：
     当 `run_state.test_framework="ttk"` 且 `run_state.ttk_plugin` 非空**且
     `run_state.csv_plugin` 为空**时才运行
     `python scripts/prepare_plugin_values.py --run-dir <run-dir>`。
     **`--csv-plugin` 非空时整段跳过**：`csv-plugin` 脚本接管全部序列化 tensor 内容
     （它在 CSV 里写 `*_values`），因此不分析插件值契约、不产
     `plugin_requirements.json`/`value_constraints.candidates.json`/`value_constraints.json`、
     不委派 `plugin-contract-analyst`、CHECK 不做步骤 M；`ttk_plugin` 仍只用于 EXECUTE
     的 `ttk --plugin`。GENERATE 只产出结构 CSV（shapes/dtypes/formats/attributes 骨架），
     序列化值由 `csv-plugin` 写入最终 CSV。分析器**静态**解析
     插件源码（不执行），从真实 kwargs/attribute 读取（含非 `*_values` 名称、f-string
     模板+调用点实参、常量元组循环、`AUX_TARGETS`）产出
     `inputs/plugin_requirements.json`（schema 1.1，含 `resolution`/`confidence`/
     `required_attributes`）与 `inputs/value_constraints.candidates.json`；候选由
     「文档序列语义 + 插件参数名/值语义」自动推导（`prefix_sum_prefix0` /
     `within_prefix` / `lt_scalar`），默认 `review_required=true`，生成侧自动跳过。
     CHECK/REPAIR 阶段由 constraint-checker 按步骤 M 复核；确认后主协调器运行
     `python scripts/prepare_plugin_values.py --run-dir <run-dir> --confirm` 落盘
     `inputs/value_constraints.json`（必要时以 reviewed 候选经
     `finalize_value_constraints.py`），并用 `validate_artifacts.py value_constraints` 校验。
     `--ttk-plugin` 存在时还必须委派 `plugin-contract-analyst` 读插件快照产出
     `inputs/plugin_contract_review.json`（属性确认/场景属性/约束建议/缺口）；发现缺失
     约束时追加到 `inputs/supplement_constraints.md` 并重跑 SUPPLEMENT 后再 CHECK。
     生成阶段（TTK 且存在插件值规格）由生成器自动调用
     `apply_plugin_case_contract` 注入 `template_run_mode`/`*_kv_topk_mode` 并按
     seqused/cu_seqlens 规范化 KV/block table shape，产出
     `plugin_case_contract_report.json`；case-generator 不得重复注入。
     该步失败 → `BLOCKED`，不进入 GENERATE。
   - **CLASSIFY（EXTRACT barrier 后）**：主协调器跑
     `python scripts/classify_operator.py --doc <run>/inputs/<doc>.md`，读
     stdout JSON（`operator_category` + `evidence`），运行
     `python scripts/run_state.py set-fields --run-dir <run-dir> --set execution_strategy=<fusion|default> --set operator_category=<operator_category> --set operator_category_evidence=<evidence JSON>`
     回写 `execution_strategy`（`fusion_comm_compute` → `fusion`，否则 `default`）、
     `operator_category`、`operator_category_evidence`。分类不进 constraints.json、
     不依赖 constraint-extractor 自由文本。此步仅在初始化 EXTRACT 后执行一次，后续约束更新
     沿用已确定的分类与执行策略。
   - **SUPPLEMENT**：当 `supplementary-doc.md` 或 `supplement_constraints.md`
     任一非空时，先运行
     `python scripts/update_supplement_state.py <run>/run_state.json --supplementary <inputs>/supplementary-doc.md --human <inputs>/supplement_constraints.md --iteration <N>`
     刷新 revision/hash（旧 run 自动补字段），再委派 `constraint-supplementer`（读两者 + `constraints.json`，产
     `constraints_patch.json`），先运行
     `python scripts/validate_artifacts.py constraints_patch <iter>/constraints_patch.json`；
     若该 patch 对应当前/上一轮 diagnosis 的结构化 findings，再运行
     `python scripts/validate_supplement_effect.py <analysis.json> <iter>/constraints.json <iter>/constraints_patch.json`
     确认 findings 全覆盖且 patch 非全量 noop。通过后运行
     `python scripts/apply_supplement_constraints.py <iter>/constraints.json <iter>/constraints_patch.json`
     （内部做规范化等价去重，add/replace 无实际变化时返回 `noop`，再重跑 normalize +
     validate；失败则阻断，不得进 `case-generator`）。空 patch/noop 合法，但不得作为
     本轮“补充已扩充”或问题已修复的证据。合并和检查成功后再次运行上述状态脚本并加
     `--consume`，使 `last_consumed_supplement_hash` 与当前 hash 对齐。两者都
     空则跳过本步。该 SUPPLEMENT 属于初始化提取装配；执行反馈轮由 constraint-updater
     直接消费 analysis findings，不再重跑 source-analyst extract 域或 supplementer。
   - **conflict 异步提示**：若 `inputs/conflict-doc.md` 非空，主协调器输出结构化
     `requires_user_action` 提示（`code=CONFLICT_REQUIRES_REVIEW`，列出冲突条目），
     **不阻塞**；记录提示后继续进入本轮 CONSTRAINT CHECK/REPAIR，检查通过后 full
     scope 才进 `case-generator`，constraints-only 才按后文终止。用户在任意时刻回
     `inputs/conflict_resolution.json`（`[{conflict_id, winner: "source"|"doc"}]`），
     下一次约束更新前运行
     `python scripts/apply_conflict_resolution.py <iter>/constraints.json --candidates <inputs>/conflict_candidates.json --resolution <inputs>/conflict_resolution.json`
     把 source-wins 并入（replace patch + revalidate）。
   - **PARAM PIN PROBE（CHECK 前，非阻塞，交互模式只问一次）**：运行
     `python scripts/probe_param_pins.py probe <iter>/constraints.json --decisions <inputs>/param_pins.json --output <iter>/param_probe.json`
     （`param_pins.json` 不存在时脚本按空决策处理，路径可直接传），
     检测「`array_length` 未固定 + 被跨参数 `len(p)` 引用 + 无传递上界」的列表参数。
     这类长度在生成侧只剩 `z3.Length >= 1`，是已知的求解变慢来源。
     本步 exit 2 只表示 constraints 缺失或非法，属上游产物问题：报告 stdout 的 `code` 并阻断，
     不得继续 CHECK。读 `param_probe.json`：
     - `warnings` 非空时逐条转述（如 `zero_length_conflict`：`len(p)==0` 与生成侧的
       `Length>=1` 冲突；`mapping_anomaly`：该类型的长度约束不生效），只提示、不改约束；
     - `candidates` 为空或没有 `askable=true` 的组 → 直接进 CHECK；
     - 有 askable 组 → **只发起一次 AskUserQuestion**（不论几组、几参数，绝不逐参数轮询）；
       仅当 Other 输入整句解析失败时，允许带格式清单重问一次（全程最多两次，仍不逐参数轮询）。
       题面列出每组参数、耦合证据（`evidence`），并说明“当前无上界、Z3 只取 len>=1；可跳过，不影响继续”。
       选项给常规预设 `全部固定为 len == {v0}（推荐）` / `全部固定为 len == {v1}` / `全部保持自动（跳过）`。
       `{v0}`/`{v1}` 取该组 `param_probe.json` 的 `suggested_values`（脚本按约束下界 + 文档原文里的 batch 数确定性推导，
       见 `suggestion_basis`，不需要额外问询或模型判断）；
       多组建议不一致时题面逐组列出建议值，预设用第一组的值。
       用户可用 Other 自由输入，受支持格式是闭集，题面同时列出（不只出现在拒绝消息里）：
       `a=2`；`a=[2,3]` 或 `a=2,3`；`a=2~4` 或 `a=2-4`（闭区间展开为 2、3、4 三个候选）；
       `a,b=2` 或 `a=b=2`（多参数同值）；`全部=2` 或 `统一=2`（所有 askable 组）。
       逗号规则：`a=2,3` 的逗号属于取值列表，`a=2, b=3` 的逗号分隔两个赋值，
       区别是逗号后的片段是否带 `<参数名>=`；全角符号、中文逗号/顿号由脚本归一。
       解析一律交给脚本，模型不判断“大概是什么意思”：
       `python scripts/probe_param_pins.py parse --text "<用户原文>" --probe <iter>/param_probe.json --output <iter>/param_pins_parse.json --decisions <inputs>/param_pins.json --decisions-output <inputs>/param_pins.json`
       exit 0 且 `ok=true` 时，脚本已把本轮决策并入 `inputs/param_pins.json`，
       同 `group_id`/`leader` 原位替换、其它组保留，模型不得手工抄写或改写该文件；
       exit 2 表示**整句未被完整解析**（全有或全无），此时脚本不写 `param_pins.json`、不产 patch，
       下一轮仍会问；同一条消息回显 `errors[].message` 与 `suggestions`（格式清单），请用户按格式重填一次；
       第二次仍失败则本轮保持自动、直接进 CHECK，不阻断、不继续追问。
       只有用户显式选择「全部保持自动（跳过）」才记 `mode=auto` 抑制后续提问；
       用户未作答或关闭问询则本轮照常保持自动、不记 `auto`（下一轮仍会问）。
       同一参数出现两个不同值、等长组内取值不一致时整句拒绝，不再“取第一个”。
       组内 `quantifier_constraints` 非空时题面注明：所选长度 ≤ 128 时，生成期会把 `all()/any()` 定长展开成逐元素 And/Or（求解快）；
       > 128 仍走量词、明显变慢，因此默认推荐 2/3。
     - 答案统一落 `<run>/inputs/param_pins.json`。预设「全部固定为 len == {v}」等价于文本
       `全部={v}`，同样交给上面的 `parse` 命令合并落盘，模型不手写该文件；
       只有「全部保持自动（跳过）」需要协调器直接写条目（每个 askable 组一条
       `{group_id, params, leader, mode:"auto", platform:"all", decided_by:"user"}`）。
       字段约定：`fix` 用 `length`、`set` 用 `lengths`、`range` 用 `min_length`/`max_length`，
       `source` 记用户原始片段便于审计；`auto` 只留档抑制重复提问、不产 patch。
       该文件是 run 内审计与跨迭代抑制重复提问的唯一依据。
     - 存在非 `auto` 决策时依次运行
       `python scripts/probe_param_pins.py patch <iter>/constraints.json --decisions <inputs>/param_pins.json --output <iter>/param_pins_patch.json`、
       `python scripts/validate_artifacts.py constraints_patch <iter>/param_pins_patch.json`、
       `python scripts/apply_supplement_constraints.py <iter>/constraints.json <iter>/param_pins_patch.json --origin param_pin`，
       再重跑 `probe` 后进 CHECK：期望不再有 `askable=true` 的组——已固定的组变为
       `has_upper_bound`，选了「保持自动」的组显示为 `reason=already_decided`。
       合并出的条目带 `origin=param_pin`、`src_text` 取 patch 的 `basis`、不带 `src_txt_line`
       （用户裁决没有文档条款），这是预期的，不要手工补行号。
       patch 为空（`n_patch=0`）或校验不通过时跳过并如实记录，不阻断流程。
     - 批处理（`iterate-directory`）或无头场景：只写 `param_probe.json` 作 advisory，不问询、不产 patch。
     - 本步在 CHECK 前落盘，不触发 `set-constraint-check` 重置规则；
       若 pin 是 CHECK `passed` 之后才补的，按 CONSTRAINT CHECK/REPAIR 第 5 条的重置规则重检。
     - 只固定长度，不得写 `x[0] < x[1]` 这类逐元素展开式；
       量词展开由生成器在长度静态确定（≤128）时自动完成，约束文本保持文档原样。
   - **CONSTRAINT CHECK/REPAIR（每个新约束版本的内部子循环，强制）**：初始化首轮在
     SUPPLEMENT 和已有 conflict resolution 合并完成、最终 `constraints.json` 已通过
     normalize/validate 后执行；执行反馈轮在 constraint-updater 完成版本化最小更新后执行。
     它不是顶层状态，且不会触发完整重提取。
     每轮只维护 `<iter>/constraint_check.json`：
     1. 旧 run 若缺少 `run_state.constraint_check`，先按 `max_rounds=3` 补齐。若
        `run_state.constraint_check.iteration != current_iteration`，运行
        `python scripts/run_state.py set-constraint-check --run-dir <run-dir> --reset`
        初始化该子状态为 `{iteration: current_iteration, current_round: 0, status: pending,
        report: <iter>/constraint_check.json}`，保留配置的 `max_rounds`。同 iteration 恢复时
        不重置；若 report 已校验通过且状态为 passed，直接越过，防中断后重复检查。
        每次子状态回写同时更新 `run_state.updated_at`。
     2. 将 check 轮次设为 `current_round + 1`，委派一个**全新上下文**的
        `constraint-checker`。消息必须给绝对路径：run_state、算子文档快照、本轮最终
        constraints、report，以及存在的 scene directive、supplementary-doc、
        supplement_constraints、conflict_candidates、conflict_resolution；
         Metadata/TTK 运行且 `run_state.csv_plugin` 为空时还必须给
         `inputs/plugin_requirements.json` 与
         `inputs/value_constraints.candidates.json`（checker 逐条核对候选规则与文档，
         确认后才允许 `--confirm` 落盘）；`run_state.csv_plugin` 非空时这两项不存在，
         跳过步骤 M（值由 csv-plugin 接管）。**首轮 check
         还必须给** `<iter>/extraction_provenance.json` 与 `inputs/prompt_preanalysis.json`
        路径（checker 据此做必载知识审计：命中未应用 = open issue）。
        checker 只写 report、不改约束；
        每轮完整扫描并复核旧 open/unfixed，只有 checker 可标 fixed。
     3. 运行
        `python scripts/validate_artifacts.py constraint_check <iter>/constraint_check.json`。
        通过后运行
        `python scripts/run_state.py set-constraint-check --run-dir <run-dir> --current-round <N> --status <status>`
        把 report 的 `current_round/status` 回写子状态。报告 `passed` → 结束子循环，随后运行
        `python scripts/flow_control.py advance --run-dir <run-dir>` 推进到 GENERATE
        （constraints-only 范围由推进器按 `run_scope` 自动改道 SUCCESS，见下）；
        报告 `failed` 只表示**本 iteration 的检查轮次预算用尽**（`current_round ==max_rounds` 且仍有 open/unfixed），
        不代表问题不可修复，不得直接终止。先弹一次`AskUserQuestion`（固定顺序）：
        1. **继续修复（推荐）**：运行
           `python scripts/extend_constraint_check.py --run-dir <run-dir> --extra-rounds 3`
           （report 的 `max_rounds` 提升 3 轮、`status` 由 `failed` 改回 `needs_repair`， 同步 `run_state.constraint_check`；
           可先加 `--dry-run` 预览），然后**直接回第 4 步**
           按原 open/unfixed 委派 constraint-repairer，复检回到第 2 步。每次轮次用尽都重新询问，不得自动扩容或连续扩容。
        2. **立即停止**：运行
           `python scripts/flow_control.py advance --run-dir <run-dir>`
           （推进器将裁决至 `BLOCKED`，history 附 `code=CONSTRAINT_CHECK_FAILED`），
           列出未修复问题并终止。
        两种情况都禁止进入 constraints-only SUCCESS 或 GENERATE。
     4. 报告 `needs_repair` → 委派一个与 checker **隔离的新上下文**
        `constraint-repairer`，输入同一证据集 + constraints + report。repairer 只能 edit
        report 中 open/unfixed 对应约束，不得完整重提、不改 report 状态；修改后必须跑
        validate_operator_rule → normalize → validate_artifacts constraints。成功后运行
        `python scripts/run_state.py set-constraint-check --run-dir <run-dir> --status recheck_pending`，
        回到第 2 步由新的 checker 上下文做下一轮完整复检。
     5. `max_rounds=3`（`--constraint-check-rounds` 配置）的语义是 check1 → repair →
        check2 → repair → check3；最后一次 repair 后必有 check，不接受未复检约束。
        用户在第 3 步选择继续修复后，`scripts/extend_constraint_check.py` 会扩容本 iteration 的预算（每次 +3），
        扩容轮同样是 repair→check 并计入 budget；新预算随 `run_state.constraint_check.max_rounds` 保留（`--reset` 继承），
        本次 run 内后续 iteration 同样生效。任何下游阶段开始前都必须确认当前
        iteration 的 report 有效且 `status=passed`。若 passed 后又因迟到的 conflict
        resolution 或人工操作修改了 constraints，旧 passed 立即失效；运行
        `python scripts/run_state.py set-constraint-check --run-dir <run-dir> --current-round 0 --status pending`，
        并针对新版本重新执行完整 check 预算。
   - **DASHBOARD 拉起（首轮 CHECK 通过后、进 GENERATE/终止前）**：首轮 CONSTRAINT
      CHECK/REPAIR `passed` 后，运行
      `python scripts/raise_dashboard.py --run-dir <run-dir> --iter iter_001`（默认 `--page run`；
      探测 8420 未监听则后台拉起 `src/serve.py` 托管的工作台 `src/web/dist`；
      仅当用户命令含 `--web` 时追加 `--web` 参数，`run_state.dashboard_raised=false` 时打开浏览器一次并置 true；
      未传 `--web` 时不自动打开浏览器、仅确保 server 就绪并返回 URL；已拉起则仅返回 URL）。把返回的 URL 提示给用户「可在工作台 `#/run` 监控本轮约束/执行/诊断；人工修复时
      到 `#/constraints` 编辑提交」（未传 `--web` 时用户可自行打开该 URL）。页面轮询会自动跟随 EXECUTE/DIAGNOSE 到终态，无需手动刷新。仅首轮拉起一次；
      后续轮次 `dashboard_raised=true`，人工修复检查点再调该脚本（`--page constraints --web`）时仅返回 URL。
      工作台需 `src/web/dist` 已构建（新机器首次 `cd src/web && npm install && npm run build`）。
   - **constraints-only 终止**：若 `run_state.test_framework="constraints"`，在 EXTRACT
     和可能的 SUPPLEMENT、CONSTRAINT CHECK/REPAIR 完成后运行 constraints
     normalize/validate；只有当前 iteration 的 `constraint_check.json.status=passed` 才运行
     `python scripts/flow_control.py advance --run-dir <run-dir>`（推进器按 `run_scope`
     自动裁决至 `SUCCESS` 并附 event=`CONSTRAINTS_ONLY_SUCCESS`），并明确
     报告成功范围仅为约束提取。跳过 case-generator、executor、Golden 和执行质量门禁。
   - `case-generator`：读取 `run_state.hs_scenario_mode`，调用
     `generate_cases.py` 时原样透传 `--hs-scenario-mode`；旧 run 缺少该字段时使用
     `original`，不得自行改成 `planned`。同时读取 `run_state.csv_plugin`，非空时原样
     透传 `--csv-plugin <路径>`；不得在 GENERATE 阶段临时更换或猜测该脚本。
   - **生成的等待由主协调器负责，不由 case-generator 子 Agent 负责**（关键）：case-generator
     是子 Agent，寿命只有 ~1-2 分钟，只能用**前台** `bash` 跑 `scripts/generation_progress.py launch`
     （~1 秒、exit 0）后报告生成子进程 `pid`/`<iter>` 路径/cases 路径/count/platforms 后**结束本轮**
     （不等待、不"等通知"、不 read-poll；详见 case-generator 与 generate-cases skill）。该 launcher 用
     `CREATE_BREAKAWAY_FROM_JOB|CREATE_NEW_PROCESS_GROUP`（Windows）/ `start_new_session=True`（POSIX）
     把 `generate_cases.py` 拉成**脱离会话 job/session 的子进程**后自身立即退出——从此无长寿命 bg 任务
     可被会话生命周期（中断/重启/上下文压缩，无 60 分钟上限）杀死；唯一长寿命进程是脱离的
     `generate_cases.py`，`scripts/probe_breakaway.py` 已证其在 launcher 退出后存活到完成。
     当 case-generator 报告"生成在脱离会话的进程里跑（pid=…）"时，主协调器**接管等待**：
        1. 优先启动一个 `Monitor`，其 command 必须是无 shell 包装的单条绝对路径命令：
           `<venv-python-absolute> <repo-absolute>/scripts/generation_progress.py watch --output-dir <iter-absolute> --interval 60`。
           `watch` 立即采样、每约 60 秒默认输出一行 compact 文本进度（`--json` 保留机器格式），
           并在 `complete`/`failed` 时自动退出；Monitor
           中断不影响已经脱离会话的生成子进程。不能使用 Monitor 时，才每 ~60 秒**前台**运行一次同样
           使用绝对路径的 `generation_progress.py status --output-dir <iter-absolute>`。
           **Monitor command 禁止包含**变量赋值/展开、`cd`、管道、命令替换、shell
           `while`/`case`/`sleep`/`grep`/`head`/`ps`；这些结构会触发非业务安全审批询问。
        2. **每次 `watch`/`status` 采样返回后，只把进度行原样转述给用户**（该行含
           `elapsed`/`state`/`pid`/`pid_alive`；running 时各平台 `done/requested`
           （ATK coverage 生成时为三类用例进度与预计剩余时间），complete 时三类计数；
           `done` 递增、`pid_alive=true` 即活跃）。**不要**复述执行的命令行、贴 JSON 原文或写等待/超时的过程说明；
           超时就直接重新发起同一条命令。不得用"平台名看起来不对"之类的旁支判断替换进度数字。
       2a. **轮询回合排他（强制，防进度丢失）**：`state=running` 期间，主协调器每回合的**唯一**动作
          是——跑一次 `status` → 报告进度 → 决定下一回合。**禁止**在轮询回合发起探查性
          `read`/`grep`/源码或平台选择调查/记忆回溯/长思考；任何旁支疑虑推迟到 `state=complete`/`failed`
          之后，或先发完本次进度、下一回合再处理，**绝不可**用调查取代一次轮询。进度展示一旦从某回合起
          长时间空白，根因几乎都是"本该轮询的回合被旁支调查/长考占用"——这是"有时有进度、有时没进度"
          的唯一可控根因，必须在本层杜绝。轮询节奏由本回合主动发起 `status` 保证，不依赖模型"想起来才轮询"。
       3. `state=running` 期间即使 `per_platform` 暂时空或残缺也是平台间过渡的正常现象
          （某平台一完成其 JSONL 即被 convert 删掉转成 `cases_<plat>.json`、从进度里"消失"），
          **绝不**据此停掉生成进程。**`per_platform` 语义（关键，防误判调查）**：running 期间 `per_platform`
          列出的是**当前正在被生成的目标平台**（`generate_platform_outputs` 按 `product_support` 顺序逐平台
          生成全部平台，每个产 `cases_<plat>.json`），**不是执行平台**；执行平台（`cases.json`/CSV
          指向的那个）是在生成**全部完成后**由 `_select_execution_platform` 选定的（`--platform` →
          场景阶段单选设备 → `servers.json` 服务器顺序及各 `platforms` 顺序；无服务器配置时才退回
          首个生成平台），与 running 期间 `per_platform` 出现哪个平台无关。
          故 `per_platform` 里出现 `servers.json` 未覆盖的平台（如 A3 训练/推理）属**正常**、
          不是选错平台，**禁止**据此调查 `generate_cases.py` 平台选择逻辑
          或 kill 重启——平台是否选对只在 `state=complete` 后、`generation_summary.json.selected_platform`
          与预期执行平台（场景单选设备，或 `servers.json` 首个可执行平台）不符时才处理（EXECUTE 前的事）。
       4. `state=complete`（`generation_summary.json` 已产出）后跑
           `python scripts/validate_artifacts.py cases <cases 路径>`，通过后运行
           `python scripts/flow_control.py advance --run-dir <run-dir>` 进入 EXECUTE；
           `state=failed` 读 `status` 默认文本 `|` 后的错误首行；需要完整的有界摘录（≤20 行）时
           用 `status --json` 的 `error` 字段，据此报告 `generator_bug`，不自行解析日志。
       4a. **FA 融合算子用例体检（仅 TTK + dim_axes，EXECUTE 前）**：`validate_artifacts.py cases` 通过后、
           `flow_control.py advance` 之前，运行
           `python scripts/fa_case_review.py --run-dir <run-dir>`（**ATK/dim_axes 未启用时该脚本
           直接输出 applies=false 并跳过**）：
           - 输出 `applies=false`（非 TTK、算子未命中 dim_axes 或非 FA 家族）→ 直接继续 advance；
           - `applies=true` → 调度子代理 `fa-case-reviewer`（prompt 指明 iter 目录与
             `fa_case_review/`，其加载 `review-fa-case-coverage` 技能），由它逐条判读
             `summary.md` 的「主要缺口/风险」并写 `fa_case_review/fa_case_review_decision.json`；
           - 随后运行 `python scripts/apply_fa_case_fix.py --run-dir <run-dir>` 落地决策：
             `cases` → 写 `case_supplement_request.json`；`dim_axes` → 写
             `fa_dim_axes_patch.json`。**默认不自动改全局 `dim_axes.json`**；若用户要求自动落地，
             先 `python scripts/run_state.py set-fields --run-dir <run-dir> --set allow_fa_dim_axes_patch=true`
             再追加 `--apply-dim-axes`（落盘前自动备份）；未开启时用 question 向用户确认后再执行
             `--apply-dim-axes`。
           - 全部完成后 `flow_control.py advance` 才会放行（`decide_GENERATE` 已内置
             `fa_case_review` 门禁：FA 算子缺 decision/apply_result 时 HOLD）。
           - 判读结论**不合理**（`reasonable=false`）时整条 finding 按 skip 处理，不改 dim_axes/用例。
       4b. **ATK 覆盖规则体检与汇总（生成完成后自动执行一次）**：`state=complete` 且
          `validate_artifacts.py cases` 通过后，若 `run_state.atk_coverage == true` 且
          `run_state.test_framework == atk`：加载 `atk-coverage-check` 技能并执行
          `python scripts/atk_coverage_summary.py --iter-dir <iter>`（`current_iteration > 1`
          时追加 `--prev-iter-dir <run>/iter_<上一轮补零三位>`，用于输出「与上一轮相比」）。
          生成 `<iter>/atk_coverage/atk_coverage_summary.json` + `atk_coverage_summary.md`，汇总三类（正常 /
          特殊值 / 异常值）各自报告的状态计数、GAP 明细、豁免明细、执行统计与总结论；把控制台
          输出的总结论、三类计数、GAP 明细和两个报告路径转述给用户（某类报告缺失记「缺报告」，
          不抛错）。
          这是生成后的覆盖检查，**不是门禁**：GAP 如实记录、不阻断 advance；
          GATE 阶段的检查由 validate-run 的「ATK 覆盖规则 v2 检查」负责，只记 warnings、不阻断。
          未开启 atk_coverage 时跳过本步。
       5. **绝不在已有 `cases_<plat>.json` 时重跑 `generate_cases.py`**（`generate_platform_outputs:192`
          先 `target.unlink` 删 `cases_<plat>.json` 再生成，重跑=丢弃已完成平台数小时成果）；
          脱离进程被异常中止（部分平台有 cases、部分没有、缺 `generation_summary.json`）时
          **报告现状**让用户定夺，不自行重跑。
     （无论长短，case-generator 都只脱离启动+交棒，不前台跑长任务、不等待；主协调器统一 `status`
     轮询 + `validate_artifacts.py cases` 校验。）
   - `case-executor`：
     - **default**（`run_state.execution_strategy != "fusion"`）：real 模式内部完成
       generate→自检→real-run 两子步骤；CPU golden 已在生成时直接 mock（形状感知
       zeros，不经文档推导），无推导环节；`validate_artifacts.py executor` 须通过，
       否则不得进 real-run。
     - **fusion**（`run_state.execution_strategy == "fusion"`）：先读 `run_state.json`
       取 `execution_strategy` 确认策略；generate 与自检子步骤不变（fusion 走
       `_SPECIAL_TEMPLATES` 专属 `.tpl`，已是真实实现而非 mock）；real-run 替换为
       4 步流程（CPU 标杆→NPU 级联标杆→改名→精度对比），拼
       `execute_cases.py --mode real --strategy fusion --num <case_count>`
       透传策略与用例数。精度对比结果记录性、不入成败；路径门禁失败写
      `engine_error` 终止流程。
     - **TTK 前置 plugin 提示**：`run_state.ttk_plugin` 非空时，
       `execute_cases.py` 会自动读取并作为 ttk 的 `--plugin` 传入，不重复询问。
       若为空且 `case-executor` 返回 `TTK_PLUGIN_REQUIRED` /
       `requires_user_action=true`（检测到 `metadataOptional` 等前置算子产物），
       主协调器用 question 工具向用户索取插件路径；路径可为本地文件、本地目录
       （TTK ACLNN 会连同父目录上下文/同级目录一起打包上传，远端解压）或 `/` 开头
       且本地不存在的远端绝对路径。
       用户给出后先校验（本地相对路径必须存在且为文件/目录），再运行：
       `python scripts/run_state.py set-fields --run-dir <run-dir> --set ttk_plugin=<路径>`
       持久化到 `run_state.ttk_plugin`，然后重试真实执行（`execute_cases.py` 会自动
       读取该字段；也可显式追加 `--plugin <路径>`）。不得自行猜测路径。
       未检测到前置参数时不要主动追加 `--plugin`。
     - **ATK 覆盖三类执行（仅 `run_state.atk_coverage == true`）**：三类用例按
       `execute-cases` 技能分别用 `scripts/execute_case_batches.py plan/launch/status/merge`
       （`--class normal|special|invalid`，仅当 `run_state.atk_case_types` 含该类）分批执行，
       异常值批次由 `apply_invalid_execution.py --output <iter>/atk_coverage/invalid_plan.executed.json` 回写；
       未完成/硬故障时停在 EXECUTE，再次 `run` / `launch` 即续跑（没有 `--resume`），
       不写合并结果，不进入 advance。
   - 执行完成后运行 `python scripts/flow_control.py advance --run-dir <run-dir>`
     （裁决 EXECUTE → GATE），随后再委派 `quality-reviewer`；gate 产出后由第 7 步的
     `advance` 决定去向。若 `run_state.atk_coverage == true` 且 `test_framework == atk`，
     在 `quality_gate.json` 产出后、第 7 步 `advance` 之前再运行一次
     `python scripts/atk_coverage_summary.py --iter-dir <iter>`（`current_iteration > 1`
     时带 `--prev-iter-dir`）：此时三类执行结果已在，重算的总结论写进汇总报告并转述给用户
     （只写报告，不改 `flow_control.py` 状态迁移）。
   - `quality-reviewer`
7. 若基础产物可读、至少生成一条用例且执行器已完成运行，运行
   `python scripts/flow_control.py advance --run-dir <run-dir>`（推进器按 `quality_gate.json`
   的 blocking 与 `execution_result.failed` 裁决至 SUCCESS / DIAGNOSE / BLOCKED），
   按其决策结束或继续。Golden 覆盖率和准确度 warning 当前不作为门禁。HS+TTK 所选执行平台
   `semantically_clean_count=0`，或 `planned` 模式缺失计划内必需场景时，生成器必须
   以 `HS_SEMANTIC_GATE_FAILED` 停在 GENERATE，不得进入 EXECUTE；其他部分语义
   warning 仍按非阻断处理。
8. 若有用例失败：当 `operator_src_snapshot` 非空时，先委派 `source-analyst`
   diagnose 域（读 execution_result + 其 plog manifest/ERROR 摘要/必要原始 PLOG +
   uncertain-doc + source_raw，error_string
   匹配后逐条确认，只有确认成功的 uncertain 追加到 `inputs/supplementary-doc.md`，产
   `<iter>/source_evidence.json`），再委派 `failure-analyst`（读 source_evidence 与同一
   PLOG 证据下根因）。`operator_src_snapshot` 为空时直接委派 `failure-analyst`，但真实
   TTK 执行仍必须传入 `execution_result.plog` 指向的全部诊断产物。
   failure-analyst 完成后先运行
   `python scripts/validate_artifacts.py analysis <iter>/analysis.json`；失败时阻断路由并让
   Agent 修正。schema 2.1 的 `constraint_findings` 是执行反馈轮唯一问题清单，直接交给
   constraint-updater；不再生成或合并 `supplement_additions.md`。
   主协调器禁止只看顶层 `root_cause`，必须按已校验的 `overall_action` 路由：
   - **UPDATE_CONSTRAINTS**：所有失败簇均为 constraint_extraction 且 findings 覆盖完整。
     **（human-checkpoint 检查点）** 若 `human_checkpoint_round > 0` 且
     `current_iteration >= human_checkpoint_round` 且 `current_iteration < max_iterations`
     且 `current_iteration > human_checkpoint_resolved_iteration`（本轮尚未弹过），在进入下方
     自动更新前先弹 AskUserQuestion 检查点（**四选一**，固定顺序），
     并把`human_checkpoint_resolved_iteration` 置为 `current_iteration`（防上下文压缩后对同一轮 重复询问）：
     1. **人工修复**（仅 `human_constraints_upload == true` 时可选；false 时该选项标注"需带
        `--human-constraints-upload` 启用"）：先运行
        `python scripts/raise_dashboard.py --run-dir <run-dir> --iter iter_<N> --page constraints --web`（页面已拉起则仅返回 URL、
        未拉起则拉起浏览器一次），把返回的 URL 提示给用户「请到工作台 `#/constraints` 编辑约束并提交，网页提交会自动生成
        `<run>/iter_<N>/constraints_copy.json`」；随后挂起 `AWAITING_HUMAN_CONSTRAINTS` + 挂监听器，
        监听器仍检测 `iter_<N>/constraints_copy.json` 出现+稳定后唤醒（文件来源由手动上传改为网页提交，
        监听机制不变），走「挂起、监听与唤醒」节。
     2. **人工补充**（原检查点选项）：用户补充事实/证据，append 到
        `inputs/supplement_constraints.md`，重新运行 failure-analyst 形成可校验 findings 后再进
        下方自动更新。
     3. **自动修复（自主迭代）**：走下方版本化自动更新。
     4. **立即停止**：`STOPPED_BY_USER`。
     **检查点之后每个 `>= human_checkpoint_round` 的失败轮都重新弹该四选一**（resolved 仅防同一轮重复，不阻断后续新轮再问），
     用户可逐轮在四种方式间切换。
     `human_constraints_upload == false`时检查点退化为"人工修复不可选"，其余三项不变（向后兼容）。
     以下自动更新分支在「未触发检查点」或「检查点选择人工补充/自动修复」时执行：
     1. 运行 `python scripts/flow_control.py advance --run-dir <run-dir>`：推进器按重算的
        `overall_action` 与轮次裁决——`< max_iterations` 时迁移至 UPDATE_CONSTRAINTS 并
        `current_iteration += 1`；轮次已满时自动改道 MAX_ITERATIONS 终止。不得进入
        EXTRACT/SUPPLEMENT，不调用 prompt-optimizer。
     2. 用上一轮 `execution_result.input_artifacts.constraints` 的 path/sha256 核对实际生成
        用例所用约束；缺少或哈希不一致时阻断，不能复制一个已被修改的文件。
     3. 运行
        `python scripts/constraint_update_state.py prepare --source <prev>/constraints.json --target <next>/constraints.json --analysis <prev>/analysis.json --execution-result <prev>/execution_result.json`
        创建新轮版本和 `.pre_update`，禁止原地修改上一轮。
     4. 委派 `constraint-updater`，读取上一轮全部失败簇/findings/用例/执行证据，对新轮
        constraints 做最小 edit，并完成 finalize 与 `constraint_update` 校验。
        **Metadata/TTK 运行额外规则**：若 findings 属于值级问题（plugin value 缺失/长度错/
        首0/非递减/末值/`<=`/`<cmpRatio` 等），只更新新 iteration 的
        `value_constraints.json`（从上一轮复制后最小修改），不得塞回 `constraints.json`。
        版本化改用
        `python scripts/value_constraints_update_state.py prepare --source <prev>/value_constraints.json --target <next>/value_constraints.json --analysis <prev>/analysis.json`
        与 `finalize --report <next>/value_constraints_update.json`；更新后运行
        `python scripts/validate_artifacts.py value_constraints <next>/value_constraints.json`。
        约束类与值类 findings 同时存在时，两套 prepare/finalize 都要执行。
     4a. **回归校验**：constraint-updater 完成回归校验后，若返回 exit code 3，主协调器读取 `<next>/regression_check.json`。
         - 若 `limit_reached=true`（updater 自修正 3 次后仍有回归）：主协调器必须暂停流程，
           用 `AskUserQuestion` 弹框让用户选择：
           - **选项 1**：接受当前回归，先运行 finalize
             （`python scripts/constraint_update_state.py finalize --report <next>/constraint_update.json`
             + `python scripts/validate_artifacts.py constraint_update <next>/constraint_update.json`），
             然后继续进入 CHECK/REPAIR（用户确认回归可接受）
           - **选项 2**：回滚到 `<next>/constraints.json.pre_update` 版本，终止本轮更新
             （执行 `cp <next>/constraints.json.pre_update <next>/constraints.json`，再运行
             `python scripts/flow_control.py advance --run-dir <run-dir> --user-decision stop`，
             推进器将裁决至 `BLOCKED` 并附 `code=CONSTRAINT_REGRESSION_USER_ABORT`）
           - **选项 3**：用户手动修改约束后继续（主协调器等待用户提供修改后的 constraints.json，
             收到后重新运行 `validate_constraint_regression.py --attempt 1`，通过后运行 finalize，再进入 CHECK/REPAIR）
         - 若 `limit_reached=false` 且 `ok=true`：无回归，继续。
     4b. 对新版本重跑一次 **PARAM PIN PROBE**（同上文规则：最多一次问询、`inputs/param_pins.json` 已裁决的组不再问、`--origin param_pin` 合并），再重置 CHECK。
     5. 运行 `python scripts/run_state.py set-constraint-check --run-dir <run-dir> --reset`
        重置 `run_state.constraint_check` 到新 iteration，复用上文 CHECK/REPAIR 子循环；
        checker 必须验证所有 finding 的 expected_effect。passed 后直接 GENERATE → EXECUTE，
        不重新完整提取。
   - **MIXED_FAILURE_REVIEW**：运行
     `python scripts/flow_control.py advance --run-dir <run-dir>`（推进器裁决至
     MIXED_FAILURE_REVIEW），展示每个 cluster、case、根因、建议动作和可用 findings；
     默认阻断自动更新/生成。用户可先处理 generator/executor 问题，或明确批准只应用约束
     findings（用户批准 → `advance --user-decision approve`，推进器迁移至
     UPDATE_CONSTRAINTS 并 bump；用户停止 → `--user-decision stop`；沉默 → 保持等待）。
     批准后仍须走上述版本化 UPDATE_CONSTRAINTS 和 CHECK/REPAIR，不能跳过。
   - **NEEDS_HUMAN_EVIDENCE**：运行 `flow_control.py advance`（推进器无条件迁入
     HUMAN_CHECKPOINT），请用户补充事实/停止；收到补充后 append 到
     `supplement_constraints.md` 并经 `update_supplement_state.py` 刷新，随后 `advance`
     （推进器检测补充 hash 变化后迁回 DIAGNOSE）重新运行 failure-analyst 形成可校验
     findings，再决定 UPDATE_CONSTRAINTS，仍不 re-EXTRACT；用户停止 →
     `advance --user-decision stop`。
   - **STOP_GENERATOR_BUG** / **STOP_EXECUTOR_BUG**：运行
     `python scripts/flow_control.py advance --run-dir <run-dir>`，推进器按重算的
     `overall_action` 直接裁决至同名终态，停止。
   `prompt_optimization` 只允许在任务成功后形成知识沉淀提案，不参与当前任务在线路由。

## 挂起、监听与唤醒（`human_constraints_upload == true` 时，由 human-checkpoint 检查点「人工修复」触发）

当 `run_state.human_constraints_upload == true` 且到达 `human_checkpoint_round` 检查点
（`current_iteration >= human_checkpoint_round` 且本轮以 constraint_extraction 失败、本轮未弹过、
`< max_iterations`）时，检查点弹**四选一**；用户选「人工修复」即进入本节流程，把下一轮约束的修改权交给用户。
**前 `human_checkpoint_round` 轮纯自动迭代**（走上方 UPDATE_CONSTRAINTS 自动更新分支，不挂起）。
检查点之后每个 `>= human_checkpoint_round` 的失败轮都重新弹四选一，用户可逐轮在人工修复 / 人工补充 / 自动修复 / 停止间切换。

1. **挂起**：把 `run_state.state` 置为 `AWAITING_HUMAN_CONSTRAINTS`，history append
   `{"state":"AWAITING_HUMAN_CONSTRAINTS","code":"HUMAN_CONSTRAINTS_PENDING","iteration":<N>,"at":<ISO8601>}`。
2. **诊断摘要**：向用户输出本轮诊断摘要（`failure_clusters`、每簇 `root_cause` +
   `recommended_action`、`overall_action`、`constraint_findings`、`root_cause_summary`），
   明确告诉用户「这些是发现的问题，请在约束文件里据此修改」。
3. **提示用户到网页修改（agent 不创建文件）**：**不复制**任何文件。运行
   `python scripts/raise_dashboard.py --run-dir <run-dir> --iter iter_<N> --page constraints --web`（页面已拉起则仅返回 URL、
   未拉起则拉起浏览器一次），把返回的 URL 提示给用户：「请到工作台 `#/constraints` 编辑约束并提交，网页提交会自动生成
   `<run>/iter_<N>/constraints_copy.json`」；当前轮约束只读基线是 `<run>/iter_<N>/constraints.json`。
   文件出现即代表用户已在网页提交、准备开启下一轮；文件尚未出现即代表用户仍在修改，继续等待。
4. **挂监听器**：用 `Monitor` 工具（`persistent: true`，命令为单条绝对路径、无变量/管道/
   shell 循环——遵守 WORKFLOW.md Monitor 用法纪律）挂起监听器：
   `<venv-python-absolute> <repo-absolute>/scripts/watch_constraints_copy.py --run-dir <run-dir-absolute>`
   监听器轮询 `iter_<N>/constraints_copy.json` 的**出现 + 稳定性**：启动时文件应缺席（agent
   不创建）——缺席时**继续等待、不退出**；文件出现后连续两次轮询 mtime/size 不变（≈ interval×2，
   默认 10 秒，防部分写入竞态）即判定「上传完成」，输出一行 JSON 后**退出**（单次触发后退出：只报告一个事件即结束），
   Monitor 把该事件送回空闲会话。向用户提示：「请把修改后的约束上传到
   `<abs>/iter_<N>/constraints_copy.json`；上传完成后自动开启下一轮。若怀疑监听失效，重新
   运行上述 Monitor 命令即可重新挂起。」
5. **空闲等待**：会话进入空闲，等待监听器事件唤醒。窗口须保持开启（单窗口方案固有代价）。

**唤醒与接入**：
6. 监听器事件唤醒会话后，提示「已检测到用户上传的约束文件，开启第 N+1 轮迭代」。
7. 运行确定性接入脚本：
   `python scripts/apply_human_constraints.py --run-dir <run-dir-absolute>`
   （可选 `--max-iterations N` 提升上限，须 > 当前轮次）。该脚本三阶段（预检→校验→落盘，前两阶段不写盘）
   把用户约束接入为 `iter_<N+1>/constraints.json`：operator_name 一致性 → OperatorRule →
   `validate_constraints` → 归一化 → 复验 → noop 检查 → 建 iter 目录 + `.pre_update` 备份 +
   `.submitted` 原样存档 + 归一化 `constraints.json` + 原子更新 `run_state`（`state=UPDATE_CONSTRAINTS`、
   `current_iteration=N+1`、history `HUMAN_CONSTRAINTS_APPLIED` `origin=human`）→ 消费
   `mv iter_<N>/constraints_copy.json → iter_<N>/constraints_copy.consumed-<ts>.json`。读 stdout JSON：
   - `ok=true, mode=applied` → 接入成功，进第 8 步 CHECK/REPAIR；
   - `ok=true, mode=already_applied` → 幂等恢复（接入已完成但轮次未跑），直接进第 8 步；
   - `ok=false` → 校验失败（错误码如 `OPERATOR_NAME_MISMATCH` / `NO_CHANGE` /
     `CONSTRAINTS_VALIDATION_FAILED` / `MAX_ITERATIONS_REACHED` 等）。**文件未被消费**，
     向用户转述错误，用户改完 `iter_<N>/constraints_copy.json` 重新上传/保存即可再次触发（监听器
     下一轮重新挂起后会再检测）。`MAX_ITERATIONS_REACHED` 时可用 `--max-iterations N` 提升上限
     后重跑该脚本（或让用户重新发起）。
8. **CHECK/REPAIR 子循环**：人工提交的是新约束版本，进 CHECK 前先按第 6 步规则跑一次
   PARAM PIN PROBE（`inputs/param_pins.json` 已裁决的组不再问，`--origin param_pin` 合并）。
   人工来源无 findings 清单，checker 做**首轮式完整语义检查**
   （文档快照 + prompt + 场景指令 + 补充证据）；轮次用尽 `failed` 时与第 6 步
   CHECK/REPAIR 同一套处理——先弹「继续修复 / 立即停止」，继续修复走
   `scripts/extend_constraint_check.py` 扩容，选择停止才 `BLOCKED`。
   `passed` → GENERATE → EXECUTE → GATE → DIAGNOSE。若再次以 constraint_extraction 失败且
   `current_iteration >= human_checkpoint_round` → **回到 human-checkpoint 检查点重新弹四选一**
   （用户可再选人工修复 / 人工补充 / 自动修复 / 停止，逐轮切换）。终态（`SUCCESS` / `BLOCKED` /
   `MAX_ITERATIONS` / `STOP_*` / `STOPPED_BY_USER`）不变，问环自然结束。

**断开恢复**：
- **同对话恢复**：`claude --continue`——模型记得挂起上下文，重新执行第 4 步（挂监听器）
  后空闲等待（第 3 步不创建文件，agent 始终不复制）。
- **全新会话恢复**：`/iterate-operator --resume-run <run-dir>`——主协调器读 `run_state.json`：
  - `state=AWAITING_HUMAN_CONSTRAINTS` → 执行第 4 步挂监听器挂起等待上传；
  - `state=UPDATE_CONSTRAINTS` 且 `iter_<current>` 无生成/执行产物 → 接入已完成但轮次未跑，
    直接从 CHECK/REPAIR 续跑；
  - `state=UPDATE_CONSTRAINTS` 且已有生成/执行产物 → 本轮已跑，按正常状态机续跑；
  - 其他终态 → 报告状态结束。
  会话挂掉期间用户已上传的 `iter_<N>/constraints_copy.json` 不丢失——新会话恢复时按 run_state 归位。
- 监听器随会话死亡即失效（其生命期与会话绑定）；恢复时重新挂起即可。

9. 轮次上限由推进器强制：DIAGNOSE 路由时 `current_iteration >= max_iterations` 会被
   `python scripts/flow_control.py advance --run-dir <run-dir>` 直接裁决至
   `MAX_ITERATIONS`（无需模型判断轮次）。
10. **（终态前）分层沉淀询问**：若存在 `prompt_update_proposal.json`，先按
   `docs/PROMPT_EVOLUTION.md` 核验试验结果，再逐条展示目标 canonical 文件、摘要、
   失败/文档证据、适用范围与候选 diff，向用户询问“应用 / 暂缓 / 拒绝”。
   - 未验证或验证失败的提案默认只允许暂缓/拒绝；
   - ACLNN 提案必须归入 base/common/feature/exact operator 之一，torch_npu 只能进入
     自己的 prompt/knowledge 根；
   - 只有用户明确选择应用后，主协调器才能修改 canonical 文件；用户沉默、运行成功
     或批处理模式均不构成批准；
   - 应用后重跑 `validate_aclnn_knowledge`、路由测试（`init_run`）和
     `validate_prompt_assembly.py --record`（`build_*_prompt_base.py` 已退场归档于
     `archive/builders/`，base 直接编辑后不再 `--check`），并把决定与验证结果落入当前 run。
11. 每次委派前后都按 `AGENTS.md`「调度可见性」的格式在主会话报告。所有交接必须落盘，
   不把一个 Agent 的未验证推理作为另一个 Agent 的事实。
12. 如果提供了 `--batch-dir`，本算子进入 `SUCCESS`、`BLOCKED`、`MAX_ITERATIONS`、
    `STOP_GENERATOR_BUG`、`STOP_EXECUTOR_BUG` 或 `STOPPED_BY_USER` 后，调用
    `python scripts/batch_state.py --batch-dir <batch-dir> complete`。如果 run 创建前即因
    文档消失等算子级问题阻断，则调用 `complete --terminal-state BLOCKED --message <原因>`。
    不得把真实执行配置缺失静默记为算子失败；目录批次初始化时应先统一校验该配置。

## 框架分流（强制）

- 每个 Agent 委派前读取 `run_state.json` 的 `operator_family` 与 `test_framework`。
- `atk`：产物为每平台 compact JSON，沿用原 ACLNN 生成和 ATK executor。
- `ttk`：先产出统一 `cases.json`，再适配为 `cases_ttk.csv`；generator 命令必须带
  `--test-framework ttk`。`operator_family=hs` 默认加载可用的自主推导或源码 Golden，
  但不以 Golden manifest 或精度结果阻塞流程；只有用户明确要求完全跳过 Golden 时
  才使用 `--no-golden`。`operator_family=aclnn` 直接走原生 `ttk aclnn`。两者均不得进入
  ATK 链。
- `constraints`：只产出并校验 `constraints.json`，不调用任何 case/executor 命令；
  SUCCESS 必须注明 `run_scope=constraints_only`，不能表述成用例或精度闭环成功。
- EXTRACT 阶段与测试框架无关，任何 framework 都必须先产生非空且校验通过的
  `constraints.json`，并在每个 outer iteration 通过 `constraint_check.json` 语义门禁。
  如果 state 仍为 PLAN 或文件不存在，说明未委派提取器，不能报告“约束为空”；如果
  check 未 passed，不能进入 GENERATE/SUCCESS。

不要在主协调器中亲自完成专职 Agent 的工作，不要并行运行存在数据依赖的阶段。
