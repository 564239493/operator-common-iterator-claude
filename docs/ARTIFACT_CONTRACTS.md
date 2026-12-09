# 运行产物契约

## 目录

```text
runs/<operator>-<timestamp>/
  run_state.json
  inputs/
    <原算子文档文件名>.md
    prompt_v1.md
    src_snapshot/                      # 可选：--src 浅快照（op_host/op_api/docs/config）
    supplementary-doc.md               # 可选：source-analyst 产，constraint-supplementer 主输入
    uncertain-doc.md                   # 可选：source-analyst 产，候选关系待第 2 轮提升
    conflict-doc.md                    # 可选：source-analyst 产，人工裁决候选（人读）
    conflict_candidates.json           # 可选：source-analyst 产，结构化冲突候选（机读）
    conflict_resolution.json           # 可选：用户裁决 [{conflict_id, winner}]
    supplement_constraints.md          # 可选：--supplement-constraints 手写快照
    scene_directive.md                 # 可选：render_scene_directive.py 渲染（含 device_types/selection/param_modes/selection_policy 机读块），extractor 据此适配
    selection.json                     # 可选：主协调器场景文本直输匹配汇总（值级），render_scene_directive.py 据此渲染 directive
    param_pins.json                    # 可选：用户对「无上界列表长度」的问询裁决（probe_param_pins.py patch 的输入，也是抑制重复提问的唯一依据）
    # legacy：scene_scan.json / scene_conflicts.json 仅存在于历史 run（三级场景扫描流程已下线删除）
  iter_001/
    constraints.json
    extraction_provenance.json         # 必载知识清单逐模块 applied/not_applicable 记录（首轮 EXTRACT 产，checker 审计用）
    constraint_check.json              # 本轮最终约束的语义检查/修复累计报告
    relation_examples.json             # Z3 正反例取证（仅 aclnn；checker 步骤 0 自跑脚本产，每轮覆盖）
    constraints.json.pre_supplement   # 可选：合并补充前的 EXTRACT 原始备份（每轮覆盖）
    constraints.json.pre_conflict      # 可选：冲突合并前备份
    constraints_patch.json             # 可选：约束补充阶段产出的 add/replace patch
    param_probe.json                   # 可选：probe_param_pins.py probe 的 advisory 报告（CHECK 前产，每轮覆盖）
    param_pins_patch.json              # 可选：probe_param_pins.py patch 由用户裁决渲染出的 constraints_patch（origin=param_pin）
    source_raw.json                    # 可选：source-analyst 确定性提取的源码事实
    source_evidence.json               # 可选：source-analyst diagnose 域产（match 与 confirmed 分离）
    supplement_additions.md            # 仅旧 schema 2.0 run 兼容；2.1 不再生成
    generation_summary.json
    cases.json
    cases_ttk.csv
    cases_ttk.pre_plugin.csv         # 可选：--csv-plugin 前的基础 CSV 保留副本
    csv_plugin_report.json            # 可选：--csv-plugin 调用与输出校验报告
    csv_plugin.log                    # 可选：--csv-plugin stdout/stderr
    execution_result.json
    ttk_artifacts/plog/                 # TTK E2E：本次执行 PLOG
      manifest.json
      error_summary.log                 # 远端 grep -rn ERROR 完整输出
      raw/                              # 解包后的原始 PLOG
    ttk_aclnn_artifacts/plog/           # TTK ACLNN：结构同上
    execution_logs/plog/                # ATK：本次执行 PLOG（结构同上）
    quality_gate.json
    analysis.json
  iter_002/                           # 执行反馈轮示例
    constraints.json                  # 从上一轮实际用例所用版本复制后最小修改
    constraints.json.pre_update       # updater 修改前的不可变基线
    constraint_update.json            # finding/change/hash 审计
    constraint_check.json
    relation_examples.json            # Z3 正反例取证（仅 aclnn，每轮覆盖）
```

## run_state.json

必须包含 `run_id`、`operator_doc_source`、`operator_doc`、`operator_src_source`、`operator_src_snapshot`、
`current_prompt_source`、`current_prompt`、
`current_prompt_modules`、`source_analysis_knowledge`、`supplement_constraints_source`、`supplement_constraints`、`mode`、
`server_config`、`max_iterations`、`constraint_check`、`case_count`、`human_checkpoint_round`、
`human_checkpoint_resolved_iteration`、
`supplement_revision`、`supplement_hash`、`last_consumed_supplement_hash`、`supplement_updated_iteration`、
`operator_family`、`test_framework`、
`hs_scenario_mode`、`run_scope`、`scene`、`current_iteration`、`state`、`history` 和时间戳。

`run_state.json` 由 `scripts/run_state.py` 统一写入：主协调器在状态迁移、分类回写与
constraint_check 子状态维护节点分别调用其 `set-state` / `set-fields` /
`set-constraint-check` 子命令；`init_run.py`、`render_scene_directive.py`、
`update_supplement_state.py` 的落盘委托其库函数。任何角色不得手动 Edit 该文件。
`history` 条目格式为 `{"state": <状态名>, "at": <ISO8601 开始时刻>, "ended_at"?:
<ISO8601 结束时刻>}`：`at` 是进入该状态的时刻，`ended_at` 由下一次迁移回填（与
新条目 `at` 同值），最后一条（当前状态 / 终态）不带 `ended_at` 表示尚未结束。
终态失败可附 `"code"`
（如 `CONSTRAINT_CHECK_FAILED`），constraints-only 成功附
`"event": "CONSTRAINTS_ONLY_SUCCESS"`。`updated_at` 刷新点：
`set-constraint-check` 与 scene/supplement 脚本落盘时刷新，`set-state` /
`set-fields` 不刷新。

`operator_doc_source` 可以指向项目外部，只允许读取；`operator_doc` 必须指向 run
目录内的快照，后续 Agent 只使用快照。

`supplement_constraints_source` 可指向项目外部的补充约束 Markdown（可选，未提供时为空串）；
`supplement_constraints` 指向 run 内 `inputs/supplement_constraints.md` 快照。为空串时跳过 约束补充阶段，回退纯文档驱动流程。
`supplement_revision/hash` 对 `supplementary-doc.md` 与 `supplement_constraints.md` 的 非空内容做持久化版本记录；
`last_consumed_supplement_hash` 只在 SUPPLEMENT 合并及检查 成功后更新。
人工或诊断追加后必须运行 `update_supplement_state.py`，不能依赖会话记忆 判断“刚刚 append”。

`current_prompt_source` 指向项目内当前 family 的基线：
ACLNN 默认基础提示词为`prompts/operator_constraints/base.md`，
运行时结合 `knowledge/aclnn/manifest.json` 路由装配。
torch_npu 为`prompts/torch_npu_constraints/base.md`；
`current_prompt` 指向 run 内 `inputs/prompt_v1.md` 完整快照。

ACLNN selector 先生成 `prompt_preanalysis.json` 与适用性判断，再追加 当前文档命中的知识模块并写 `prompt_assembly.json`；

默认（未传 `--prompt`）时，
ACLNN 由 `scripts/select_prompt.py` 装配 `knowledge/aclnn/manifest.json` 中的模块；
torch_npu 由 `scripts/select_torch_npu_prompt.py` 装配`knowledge/torch_npu/**/*.md`。
两个选择器不扫描对方的根目录。
`current_prompt_modules` 记录命中的模块名清单（torch_npu 始终含`common/documentation_conventions`）；

显式 `--prompt` 时，原样复制指定文件、`current_prompt_modules=[]`。
constraint-extractor 始终只读 `current_prompt` 快照， 不感知装配过程。

`source_analysis_knowledge` 默认为 `false`。仅在 ACLNN 初始化显式传入`--source-analysis-knowledge` 时为 `true`；
此时仍须通过模块自身的 `operator_name_eq` 精准命中才会进入 `current_prompt_modules`。
开关状态与命中/拒绝证据同时冻结在 `prompt_assembly.json`。执行反馈轮不重新提取，也不得动态改变该装配记录。

`constraint_check={max_rounds, iteration, current_round, status, report}` 保存当前约束版本的内部检查进度。
`max_rounds` 默认 3；首轮 EXTRACT 或 UPDATE_CONSTRAINTS 创建新 iteration 时重置其他字段并保留上限。
同 iteration 恢复时不得重置已通过结果。
轮次用尽后用户选择继续修复时，`scripts/extend_constraint_check.py` 把 `max_rounds` 提升
（默认 +3）并同步 `status=needs_repair`；新上限随重置保留到本 run 的后续 iteration。

`hs_scenario_mode` 为 `original` 或 `planned`，默认 `original`。它只影响 torch_npu + TTK 的 GENERATE：
`original` 使用原生生成器，`planned` 才启用 TND/BSND/paged-attention 场景拆分和投影。
case-generator 必须从 run_state 透传该值。

state 状态合法值见 WORKFLOW.md §3 状态机。状态迁移操作见 iterate-operator/SKILL.md。

## constraints.json

必须满足 `agent.generators.common_model_definition.OperatorRule`。关键字段包括
operator_name、product_support、parameters 和 constraints_in_parameters。每个约束
应来自已冻结的有效事实源，不用聊天内容补充。每条约束带 `origin` 字段：`doc`（文档提取）、
`source_analysis`（显式启用且精准命中的锁定源码分析知识）、
`supplement`（约束补充阶段合并）或 `param_pin`（用户在 PARAM PIN PROBE 中裁决的长度）。
每条 `constraints_in_parameters` 约束条目带全局唯一
`id`（格式 `C-<NNN>`，按文件出现顺序连续编号：extractor 产出；supplement 合并时
`apply_supplement_constraints.py` 给新增条目分配新 id、replace 保留原 id），供
analysis.json 的 `param_failure_locations.target_id` 关联。每条约束条目还必须带
`src_txt_line`（整数数组，1-based、升序）：该约束 `src_text` 引用条款在算子文档快照
（`inputs/` 下快照）中的具体行号，多条款列全部行；补充来源条目（`origin != "doc"`）
对应补充文档行号，经 patch 的 `proposed.src_txt_line` 透传。
例外是 `origin=param_pin`：用户裁决没有文档条款可引，条目不带 `src_txt_line`，
`src_text` 记的是确认依据（patch 的 `basis`），checker 只核对它与文档/其它约束是否冲突。
extractor 落盘前逐条核对
行号与原文一致；checker 复核行号与 `src_text` 的对应关系；updater/repairer 保留原值、
新增条目必填、来源条款变化时更新。旧产物允许缺省（空数组），新提取必填。
约束补充阶段产出的
`constraints_patch.json` 经
`scripts/apply_supplement_constraints.py` 确定性合并后追加/替换条目并标 `origin="supplement"`。

`allowed_range_value.value` 非空时：
`type` 必须显式标注为 `enum`（离散枚举，如 格式码/bool/字符串候选）或 `range`（数值区间）；
缺失或非法值由 `scripts/validate_artifacts.py` 的 `validate_constraints` 兜底报错并阻断流程。
`value=[]`（空）时：
不强制 `type`（tensor 参数无值域约束常留空）。

`ParamAttributes.transpose_id`（inputs 张量卡可选，缺省/空/`"N/A"` = 无转置语义）：
声明该张量存在转置形态及其物理↔逻辑 perm 映射。`value` 为 full-form perm **候选集**
`List[List[int]]`（rank 多态张量每 rank 一个候选，如 2D/3D 权重 `[[1,0],[0,2,1]]`），
满足 `permute(物理shape S, perm) == 逻辑视图 L`，其中 L 取该张量非转置模式的规范布局
（转置与非转置两种模式的 L 相同，跨参数约束因此无分支）。声明 `transpose_id` 的张量
必须同平台配套隐式 bool 卡 `<name>_transposed`（`type=bool`、`is_operator_param=false`、
`allowed_range_value` 按场景取 `[false]`/`[true]`/`[false,true]`）；仅 outputs 声明为错误。
**约束表达式统一按逻辑视图 L 书写（branch-free）**，不写按转置 bool 换轴位的
`shape_value_dependency` if/else 门控（该写法已废止）；bool 只用于场景
`value_dependency` 门控与逐用例形态选择。stride 编码类转置（shape 不变）不走本字段。

被 validate_artifacts.py constraints 校验（构造 OperatorRule Pydantic 模型）。
由 constraint-extractor 产出、 constraint-repairer/updater 修改。

## extraction_provenance.json

首轮 EXTRACT 与 `constraints.json` 同时产出，记录必载知识清单（确定性路由命中集）
的逐模块执行情况，供 constraint-checker 审计"命中未应用"（check-constraints skill
第 9 条）。最小结构：

```json
{
  "schema_version": "1.0",
  "operator_family": "aclnn",
  "required_modules": ["official_basics", "..."],
  "modules_applied": [
    {"module_id": "official_basics", "skill": "aclnn-official-basics", "status": "applied", "reason": ""},
    {"module_id": "nz_matmul", "skill": "aclnn-nz-matmul", "status": "not_applicable", "reason": "文档无 NZ/FRACTAL_NZ 信号"}
  ],
  "extra_modules_loaded": []
}
```

`required_modules` 必须与 `prompt_v1.md` 必载清单一一对应；`not_applicable` 必须给理由。
反馈轮（UPDATE_CONSTRAINTS）不重新提取、不重写本文件。

## constraint_check.json

每个新约束版本生成一个累计报告：
首轮在 SUPPLEMENT/已裁决 conflict 合并后生成，
后续在 constraint-updater 完成最小更新后生成。
只保留当前轮单文件，不创建逐 check 轮目录。

最小结构如下：

```json
{
  "schema_version": "1.0",
  "iteration": 1,
  "max_rounds": 3,
  "current_round": 1,
  "status": "needs_repair",
  "constraints_file": "<constraints.json 绝对路径>",
  "issues": [
    {
      "id": "CR-001",
      "found_round": 1,
      "last_checked_round": 1,
      "line": 86,
      "constraint": "groupType.allowed_range_value",
      "problem": "当前连续范围与文档有限枚举冲突。",
      "suggestion": "改为 enum [0,1]。",
      "status": "open"
    }
  ],
  "summary": {
    "total": 1,
    "open": 1,
    "fixed": 0,
    "unfixed": 0
  }
}
```

`status` 只能为 `passed|needs_repair|failed`，
issue status 只能为`open|fixed|unfixed`。
只有 constraint-checker 能确认 fixed；
constraint-repairer 不修改报告。
`passed` 不得含 active issue；
`needs_repair` 要求尚未到上限；
`failed` 要求已到 上限且仍有 active issue——`failed` 只表示**本 iteration 的检查轮次预算耗尽**，不代表问题不可修复。
用户确认继续修复后，协调器运行 `scripts/extend_constraint_check.py` 把本文件 `max_rounds` 提升、
`status` 改回 `needs_repair`（本轮唯一允许的非 checker 改写，只动这两个字段）。

被 validate_artifacts.py constraint_check 校验，使用：
`python scripts/validate_artifacts.py constraint_check <iter>/constraint_check.json`
由 constraint-checker 产出，constraint-repairer 不修改此文件。
状态推进操作见 iterate-operator/SKILL.md 步骤 6。
// TODO 待skill优化后调整这里

## relation_examples.json

仅 `operator_family=aclnn`：每个 check 轮开始时由 constraint-checker 执行
`python scripts/verify_relation_exprs.py <iter>/constraints.json` 产出（默认写
constraints.json 同目录，每轮覆盖写，只反映最近一轮检查时的 constraints.json；
repairer 修改后的下一轮自动重新取证，无过期问题）。历史正反例证据经 checker 在
issue 文本中引用实例值沉淀进 `constraint_check.json`（fixed 项不删除）。

脚本与生成管线共用同一套转换栈（`Z3ConstraintBuilder`/`ASTtoZ3Converter`/
`ExpressionPreprocessor`，自 `agent/generators` 只读导入），对
`constraints_in_parameters` 逐平台桶处理：每条 expr 先 `push/add expr/check` 取
`satisfy_example`（正例），再 `push/add Not(expr)/check` 取 `violate_example`
（反例）；参数卡 `allowed_range_value` 同时编译为域约束，保证实例落在文档声明
域内；整桶联合 assert unsat → `bucket_status=contradiction`（附 `unsat_core`）。

顶层字段：`schema_version`、`operator`、`constraints_file`、`generated_at`、
`timeout_ms`、`counts`（各状态计数 + `bucket_contradictions` + `constraints`
总数）、`syntax_errors`、`platforms`。每平台桶含 `bucket_status`、`unsat_core`、
`constraints[]`（`constraint_index`/`expr_type`/`expr`/`relation_params`/
`src_text`/`status`/`satisfy_example`/`violate_example`/`declared_params`，可选
`undeclared_params`/`error`）。每条 `status ∈ {ok_with_witnesses, tautology,
unsatisfiable, skipped_todo, syntax_error, unconvertible, unknown}`。

exit code 仅 `syntax_error` → 2，其余 advisory → 0。checker 按检查规则第 10 条
消费（正反例核对）；failure-analyst 在文件存在时读取辅助 generator_bug 判定。
机器确定性产物，不经 `validate_artifacts.py` 校验。torch_npu（hs）不产出——Z3
类型映射未适配，扩展前置核查：`ACL_TYPE_TRANSFER_ATK_MAP` 对 torch 类型名的
回退行为 + 真实 torch_npu constraints 的 unconvertible 误报率统计。

已知限制：`allowed_range_value=[null]`（"仅支持传 nullptr"编码）的 presence
参数无法声明，其 `param is None` 类 expr 报 `unconvertible`（error 为
`'NoneType' object has no attribute 'get_z3_expr'`）；该类由 checker 按规则 10
豁免，不计 issue。

## constraint_update.json

仅用于执行用例结束，执行结果分析后根据分析结果进行约束修改。
`constraint_update_state.py prepare` 先验证上一轮 analysis 的`overall_action=UPDATE_CONSTRAINTS`，
把上一轮实际生成用例所用的 constraints 复制到新 iteration，同时写 `.pre_update` 与 pending 报告；
`constraint-updater` 修改目标文件并填写 changes，最后由 `finalize` 校验。

核心结构如下：

```json
{
  "schema_version": "1.0",
  "status": "updated",
  "source_constraints": "<上一轮 constraints 绝对路径>",
  "target_constraints": "<新一轮 constraints 绝对路径>",
  "pre_update_constraints": "<新一轮 constraints.json.pre_update>",
  "analysis_file": "<上一轮 analysis.json>",
  "execution_result": "<上一轮 execution_result.json>",
  "base_sha256": "...",
  "result_sha256": "...",
  "finding_ids": ["CF-001"],
  "changes": [{
    "id": "CU-001",
    "finding_ids": ["CF-001"],
    "op": "set_parameter_field",
    "target": "parameters.axis.allowed_range_value",
    "before": {"type": "range", "value": [0, 7]},
    "after": {"type": "enum", "value": [0, 1]},
    "basis": "失败证据与算子文档共同表明 axis 仅支持 0/1",
    "expected_effect": "case_007 在生成阶段被拒绝"
  }]
}
```

允许的 op 为 `set_parameter_field|add_relation|replace_relation|remove_relation|update_product_support`。
所有 findings 必须至少被一项 change 覆盖，不得引用未知 finding；
`before` 与 `after` 必须不同，结果 hash 必须区别于基线。
该报告只证明“发生了可追踪修改”，不能替代后续独立 constraint-checker 的语义结论。

被 `validate_artifacts.py constraint_update` 校验，使用：
`python scripts/validate_artifacts.py constraint_update <iter>/constraint_update.json`
由 `constraint-updater` 产出（`constraint_update_state.py prepare/finalize` 管理生命周期），
`constraint-checker` 消费（验证 findings 覆盖与 expected_effect）。

## constraints_patch.json

约束补充阶段（条件触发，`inputs/supplementary-doc.md` 或`inputs/supplement_constraints.md` 任一非空时执行，两者都空则跳过）的产物。
`constraint-supplementer` 读补充输入与已提取的 `constraints.json`，产出 JSON 数组，每项数据结构如下：

```json
{
  "op": "add_constraint | replace_constraint",
  "target_platform": "<平台名 | all>",
  "match_expr": "<仅 replace 必填：被替换条目原 expr 精确文本>",
  "proposed": {"expr_type": "...", "expr": "...", "relation_params": ["..."]},
  "basis": "<来自补充文件的可追溯依据>",
  "finding_ids": ["CF-001"],
  "expected_effect": "case_001 应被该约束拒绝"
}
```

`proposed` 只含 `expr_type`/`expr`/`relation_params` 三字段；
`src_text`/`origin` 由 `scripts/apply_supplement_constraints.py` 合并时填（`src_text=basis`、`origin="supplement"`），
patch 层字段（`op`/`match_expr`/`proposed`/`basis`/`finding_ids`/`expected_effect`）不进 `constraints.json`
（`InterParamConstraint` 为 `extra:forbid`）。
合并后重跑 `normalize_constraints` + `validate_artifacts constraints`，失败则阻断、不进 GENERATE。
`target_platform="all"` 的条目由合并器**展开写入 `constraints_in_parameters` 中每个平台桶**（不产生 `common`桶；`"common"`
已废弃，合并器拒绝并引导改用 `"all"`）。
`add_constraint` 按规范化后的 `expr_type+expr+relation_params` 幂等去重；
等价项返回`noop-add`。
replace 先精确匹配 `match_expr`，再按表达式 AST 规范化匹配；等价替换返回`noop-replace`。
空 patch/noop 合法，但不得作为约束已经提升的证据。
patch 先通过`validate_artifacts.py constraints_patch`；
诊断 finding 还须通过`validate_supplement_effect.py` 的覆盖和非全量 noop 门禁。

被 `validate_artifacts.py constraints_patch` 校验（诊断 patch 还须过 `validate_supplement_effect.py`）；
由 `constraint-supplementer` 产出，
`apply_supplement_constraints.py` 消费（合并写入 constraints.json），
`constraint-checker` 消费（验证 finding 覆盖与 expected_effect）。

## param_probe.json / param_pins.json / param_pins_parse.json / param_pins_patch.json

CHECK 前的**参数长度探针**（advisory，不阻断流程）。它针对这样的列表参数：
`array_length.value` 未固定（`[]`/缺失/`"N/A"`）、被跨参数 `len(p)` 表达式引用，
且约束桶内不存在可传递上界。生成侧对这种参数只加 `z3.Length >= 1`，
长度被完全释放，是已知的求解变慢来源。
`scripts/probe_param_pins.py` 纯标准库实现，只读 constraints、不调用 LLM。

`probe` → `<iter>/param_probe.json`（每个约束版本覆盖一次）：

```json
{
  "schema_version": "1.0",
  "generated_at": "<ISO8601>",
  "constraints_file": "<绝对路径>",
  "candidates": [{
    "group_id": "G-9b997af5",
    "params": ["actualSeqQLenOptional", "actualCmpSeqLenOptional"],
    "leader": "actualSeqQLenOptional",
    "platforms": ["Atlas A2 训练系列产品/Atlas 800I A2 推理产品"],
    "type": "aclIntArray",
    "array_length": [],
    "evidence": ["C-021: len(a) == len(b) and len(b) == len(c)"],
    "quantifier_constraints": ["C-012: all(... for c in a.range_value)"],
    "suggested_values": [2, 3],
    "suggestion_basis": ["无额外上下文线索，默认多 batch 常规值 2/3"],
    "upper_bound": null,
    "reason": "free_length_coupled",
    "askable": true
  }],
  "skipped": [{"param": "cuSeqlens", "platform": "...", "reason": "not_len_referenced"}],
  "warnings": [{"code": "mapping_anomaly", "param": "...", "platform": "...", "detail": "..."}],
  "summary": {"n_candidates": 2, "n_groups": 1, "n_skip": 3, "n_warnings": 0}
}
```

`skipped.reason` 取值：`array_length_pinned`（已有长度/区间）、`array_length_expr_pinned`
（已有条件长度候选 `array_length_expr`，生成侧按场景轴/参数锚点轮转求值、无需再提问）、
`has_upper_bound`（桶内已有
`len(p)==N`/`<=N`/`in [...]`/区间，或经 `len(p)==len(q)` 等长链传递到上界）、`invalid_length_entry`、
`optional`、`unknown_optional`、`not_operator_param`、`mapping_anomaly`、`zero_length_conflict`、
`not_len_referenced`（未被跨参数 `len()` 引用，不提问）。`warnings.code` 另有
`legacy_cip_form`（旧 list 形态 `constraints_in_parameters`，只报告不产 patch）。
同一等长连通分量的参数合并为**一组**，`leader` 是文档顺序最前者；只需固定 leader，
其余成员由原有 `len(a)==len(b)` 链传递（实测三数组等长约束下，生成用例逐例长度一致）。

`suggested_values` 是问询预设的建议长度（推荐值在前，最多 3 个），由脚本从已有事实确定性推导：
桶内 `len(p) >= k` 下界优先，其次约束 `expr`/`src_text` 里出现的 batch 数量
（`batchSize = 8` / `B=4` / `x 个 batch`），都没有则回落 `[2, 3]`；
文档示例为单 batch（`B=1`）时不给 1，而是回落 2/3 以覆盖多 batch。
`suggestion_basis` 逐条写明依据，由协调器原样带到题面。
该推导不新增问询、不调用模型、不新增产物文件。

`<run>/inputs/param_pins.json` 是用户裁决，由协调器写入，或由 `parse --decisions-output`
在解析成功时直接落盘（跨迭代用于抑制重复提问）；按 `mode` 只填对应字段，下列示例并列展示各字段：

```json
{"schema_version": "1.0", "decisions": [{
  "group_id": "G-9b997af5",
  "params": ["actualSeqQLenOptional"],
  "leader": "actualSeqQLenOptional",
  "mode": "fix",
  "length": 2,
  "lengths": [2, 3],
  "min_length": 2,
  "max_length": 4,
  "platform": "all",
  "decided_by": "user"
}]}
```

`mode` 取值：`fix` → `len(x) == N`；`set` → `len(x) in [2, 3]`（单值退化为 `fix`）；
`range` → `2 <= len(x) <= 4`（**不写** `in [[2,3]]`，嵌套区间 membership 会被校验器拒绝）；
`auto`/`skip` 不产条目，仅留档。`set` 语义是“每例长度取自集合”，不保证逐例轮换。

`parse` → `<iter>/param_pins_parse.json`（每次解析覆盖一次，可选留存）：
把用户在问询中自由输入的文本按闭集语法解析成决策，**全有或全无**。
受支持格式：`a=2`、`a=[2,3]`/`a=2,3`、`a=2~4`/`a=2-4`、`a,b=2`/`a=b=2`、`全部=2`/`统一=2`；
全角数字与中文标点（`，`、`、`、`～`）先归一。
逗号后紧跟 `<参数名>=` 才算新赋值，否则并入上一个参数的取值列表
（`a=2,3` 是集合，`a=2, b=3` 是两个赋值）。
输出 `ok`/`normalized`/`decisions`/`warnings`/`errors`/`suggestions`：
`ok=true` 时 `decisions` 与 `param_pins.json` 同构（多一个 `source` 记原始片段）；
任一片段失败则 `ok=false`、`decisions=[]`（exit 2），`errors[].code` 取其一：
`unrecognized`、`invalid_value`、`invalid_length`、`invalid_range`、`range_too_wide`、
`bracket_mismatch`、`empty_fragment`、`missing_value`、`invalid_param_name`、`unknown_param`、
`group_conflict`、`mixed_scope`、`no_askable_group`；`suggestions` 即格式清单，由协调器原样回显。
`--decisions-output <path>` 在 `ok=true` 时直接把决策写成 `param_pins.json`
（`{schema_version, decisions}`）；配合 `--decisions <旧文件>` 做合并，
同 `group_id`/`leader` 原位替换、其余组保留，避免本轮覆盖历史决策导致已裁决组重复提问；
`ok=false` 时不写文件，因此协调器不需要手工抄写 JSON。

`patch` → `<iter>/param_pins_patch.json`，文件本身即标准 `constraints_patch` 数组（list，
`op=add_constraint`、`proposed.expr_type="self_shape_dim_range"`、`relation_params=[leader]`、
`basis` 记录组与证据），可以直接交给 `validate_artifacts.py constraints_patch`；
`applied`/`warnings`/`summary` 只出现在命令行摘要输出，不写进文件。合并链路：
`validate_artifacts.py constraints_patch` → `apply_supplement_constraints.py ... --origin param_pin`
（`src_text=basis`）。冲突/重复由 patch 阶段先行拦截（`conflict_existing_exact`、
`conflict_existing_set`、`unknown_group`、`no_platform`），已存在等价表达式则静默跳过。
`apply_supplement_constraints.py` 每次覆盖 `constraints.json.pre_supplement`，
因此固定值合并后该备份是 **pre-pin** 而非 EXTRACT 原始版；回滚按 `origin="param_pin"` 过滤，
不依赖该备份。
探针**只固定长度**，不写 `x[0] < x[1]` 之类逐元素展开。以下均为**生成器内部行为**，
约束文本保持文档原样（量词/聚合照常书写，不需逐下标展开）：列表参数的 `all()/any()`
量词在**长度可静态确定**时定长展开为逐元素 `And`/`Or`；`range(...)` 量词在循环界可由
常量 / `len(p.shape)` 维度数范围 / `len(p)` 长度上界推出时展开为逐下标 `Implies` 合取；
`sum(表达式 for i in ...)`（含 `sum([...])`）按同一套静态窗口展开为逐项连加，窗口外的
下标由 guard 短路
（上限 `MAX_STATIC_UNROLL = 128`，见 `agent/generators/param_constraint_solve/`）。
选择长度超过 `UNROLL_LIMIT`（同 128）、且组内存在量词时，patch 带
`large_length_quantifier` 警告，此时仍按量词求解，可能明显变慢。

# conflict 段拆分后完整替换内容

> 替换范围：ARTIFACT_CONTRACTS.md 中从
> `## conflict_candidates.json / conflict_resolution.json`
> 到
> `## scene_scan.json / scene_directive.md / run_state.scene`
> 之前的全部内容。
> 即删除旧的合并段，粘贴下面的两个独立段。

---

## conflict_candidates.json

source-analyst extract 产出 `inputs/conflict_candidates.json`（结构化冲突候选）。
JSON 数组，每项：

```json
{
  "conflict_id": "CF1",
  "target_platform": "<平台名|all>",
  "doc_expr": "<constraints.json 中文档提取的原 expr 精确文本>",
  "proposed_source": {"expr_type": "...", "expr": "...", "relation_params": ["..."]},
  "source_location": "...",
  "error_string": "..."
}
```

`doc_expr` 必须从 `constraints.json` 精确复制（不得改写），否则合并器精确匹配失败阻断。
`proposed_source` 含 `expr_type`/`expr`/`relation_params` 三字段，语义同 `constraints_patch.json` 的 `proposed`。

被 `apply_conflict_resolution.py` 消费
（与 `conflict_resolution.json` join：source-wins 转 `replace_constraint` patch，`origin="conflict_resolution"`，
复用 `apply_supplement_constraints.apply_patch` 合并 + revalidate；doc-wins 丢弃）；
由 `source-analyst`（extract 域）产出。
无独立结构校验命令——合并器对 `doc_expr` 精确匹配失败时阻断（exit 非 0），是唯一的结构门禁。

## conflict_resolution.json

用户人工裁决写 `inputs/conflict_resolution.json`。
JSON 数组，每项：
`{"conflict_id": "CF1", "winner": "source|doc", "note": ""}`。
`conflict_id` 须与 `conflict_candidates.json` 中的条目对应。

冲突永远走人工通道，不由 checker 或其他 Agent 自动选边。
用户在任意时刻写入此文件后，下一轮 re-supplement 前由`apply_conflict_resolution.py` 合并；
source-wins 的条目转为 `replace_constraint` patch 并入 `constraints.json`（`origin="conflict_resolution"`），doc-wins
的条目丢弃。

被 `apply_conflict_resolution.py` 消费（与 `conflict_candidates.json` join）；
由用户人工产出。无独立结构校验命令——合并器对`conflict_id` 匹配和 `winner` 取值处理是唯一门禁。

## scene_scan.json（legacy，已下线）

三级场景扫描流程（scene-scanner Agent + Q1→Q2→Q3 征询 + `check_scene_conflicts.py`）
**已整体下线删除**，新 run 不再产生本文件；保留说明仅为历史 run 兼容。
`validate_artifacts.py scene_scan` 校验模式保留，仅用于校验历史 run 产物。
当前唯一场景路径为**设备优先三段式**（见 `selection.json` / `scene_directive.md`）。

## plugin_requirements.json / value_constraints.json

Metadata 前置算子 + TTK `--plugin` 时，EXTRACT 阶段由
`scripts/prepare_plugin_values.py` 产出：

- `inputs/plugin_requirements.json`：插件静态契约（schema 1.1）。`required_value_attrs`
  每条含 `name`/`base_name`/`target_param`/`channel`/`resolution`（`kind`/`file`/`line`/
  `template`/`arg`）/`evidence`/`confidence`（`declared|derived|unresolved`）；
  `required_attributes` 列出插件直接读取的标量属性（如 `template_run_mode`）；
  `metadata_slot`、`aux_targets`、`plugin_sha256` 保留。分析器从真实
  kwargs/attribute 读取推导（f-string 模板+调用点实参、常量元组循环、`AUX_TARGETS`），
  不再假设属性名以 `*_values` 结尾。
- `inputs/plugin_contract_review.json`：`plugin-contract-analyst` 读插件源码后的核对
  结果（`confirmed_value_attrs` / `scenario_attributes` / `constraint_suggestions` /
  `gaps`，每条带 `plugin: file:line` 证据）。
- `inputs/value_constraints.candidates.json`：每个 `*_values` 的**文档证据脚手架**
  （`rules`/`rule_evidence`/`src_txt_line`；`generator` 留空、`review_required=true`）。
  名字与 `resolution` 来自插件源码静态分析（不按算子/参数名写死），但**值语义不在脚本里
  判定**。
- `<iter>/plugin_case_contract_report.json`：生成器 `apply_plugin_case_contract` 的审计
  （注入的 `template_run_mode`/`*_kv_topk_mode` 与 canonical shape 修改明细）。
- `iter_<N>/value_constraints.json`：由 `plugin-contract-analyst`（模型）读插件源码 +
  算子文档 + 候选证据后**判断值语义**并产出的正式契约（`review_required=false`，生成/更新
  只读这一份；`--confirm` 已退化为兼容 no-op）。`required_value_attrs` 里无法确定语义的项
  不得臆造 generator，留待 waiver/csv-plugin。反馈轮的值级更新由
  `scripts/value_constraints_update_state.py` 版本化，产出
  `iter_<N>/value_constraints_update.json` + `value_constraints.json.pre_update`。
  结构为列表（或 `{"value_constraints":[...]}`），每条：

```json
{
  "param": "<目标 tensor，如 cuSeqlensQOptional>",
  "value_attr": "<CSV attributes 键，如 cu_seqlens_q_values>",
  "rules": ["first_zero", "non_decreasing", "length_b_plus_1"],
  "generator": "prefix_sum_prefix0 | within_prefix | lt_scalar | non_negative_monotonic",
  "generator_options": {"length_from": "...", "total_from": "q"},
  "src_txt_line": [140, 141, 427],
  "origin": "doc | supplement | doc_candidate",
  "review_required": false
}
```

约束：`value_attr` 唯一；`src_txt_line` 非空升序；`generator` 必须在白名单内。
由 `python scripts/validate_artifacts.py value_constraints <path>` 校验。

**覆盖硬门禁（fail-closed）**：生成阶段对 `plugin_requirements.json.required_value_attrs`
中“目标张量在本轮 cases 出现”的每一项，必须被 `value_constraints.json` 覆盖，或被
`inputs/plugin_value_waivers.json` 显式豁免（列表 / `{"waivers":[...]}`，每项为
`value_attr`/`param` 字符串或 `{"value_attr"|"param","reason"}`）；否则生成以
`PLUGIN_VALUE_CONTRACT_UNRESOLVED` 阻断，并在 `<iter>/plugin_value_coverage.json` 记录
`{ok, checked_specs, unresolved:[{value_attr,target_param}]}`。传 `--csv-plugin` 时该脚本
接管这些取值，内置覆盖门禁跳过。该门禁保证“插件识别到 `*_values` 但因未生成而静默缺失”
不再发生——缺失会显式阻断，而不是产出缺参用例。

## selection.json

主协调器场景收集结果落地到 `<run-dir>/inputs/selection.json`（设备优先三段式：
来源为 `--scenes "<场景描述>"` 预填文本或用户交互输入；先选设备，设备确定后再识别
该设备下的量化场景并征询，最后可选参数取值）。
形态 `{device_types, selection}`，
`device_types` 为文档"产品支持情况"**支持（√）设备全称非空清单（硬性必要项）**，
`selection` 为 `{device: null | {template: <tpl_value>}}`，
设备值 `null`（或空 dict）= 该设备**无场景维度**（该设备在文档中没有任何量化场景
模板——无场景即**不选场景**，无需也不虚构"非量化"等模板名；仅按设备收窄
`product_support`，不做场景屏蔽）；
`<tpl_value>` ∈ `null`（保持自动）| `{param:[values]}`（文本匹配的显式取值；
`"fix_all_default"` 文本模式不支持——无场景参数枚举）。

供 `render_scene_directive.py` 解析 `param_modes` 与 `no_scene_devices`。
无独立结构校验命令——`render_scene_directive.py` 对其内容的解析是唯一门禁
（`device_types` 空 → `DEVICE_REQUIRED` exit 2；selection 无任何有效设备条目 →
`EMPTY_SCENE` exit 2，设备值 `null` 是合法条目）。由主协调器产出。

## scene_directive.md

`render_scene_directive.py` 渲染，落 `<run-dir>/inputs/scene_directive.md`（仅 `scope=subset`时存在）。
逐设备列出选定设备/量化场景/参数取值，末尾附机读块
`<!-- scene: {device_types, selection, param_modes, no_scene_devices, selection_policy, known_conflicts} -->`
（文本直输模式 `known_conflicts` 恒为 `[]`；`no_scene_devices` 为未选出任何模板的
无场景维度设备清单——这些设备不做场景屏蔽，仅按设备收窄）。
`param_modes[device][param]` ∈ `{"expand": [取值清单]}` | `{"fix": X}`；
缺键 = 按文档和已选场景自动适配，已选场景禁止的 Optional 参数显式生成 `param is None`
（无场景维度设备不存在"未选场景专属参数"，不虚构量化/非量化区分）。

`constraint-extractor` 消费（按 `param_modes` 收窄 `allowed_range_value`，按 `device_types` 收窄 `product_support`，消费规则见
`extract-constraints` skill 场景屏蔽规则段）；
执行反馈轮不改本文件，`constraint-updater` 必须遵守同一 directive 保持跨轮稳定。

被 `render_scene_directive.py` 渲染时校验（结构合法性、`device_types` 非空、解析 `param_modes`、非法选择 exit 2 阻断）；
由 `render_scene_directive.py` 产出（从 `selection.json` 渲染，无 `scene_scan.json` 依赖），
`constraint-extractor`消费。无独立结构校验命令——渲染器的校验是唯一门禁。

## run_state.scene

`init_run` 写 `null`，SCENE_SCAN 子步骤由 `render_scene_directive.py` 回写。
形态`{enabled, scope, device_types, selection, param_modes, no_scene_devices, selection_policy, known_conflicts, directive, scan, source}`。
`scope=subset` 时 `directive` 指向 `inputs/scene_directive.md`；
`scope=off` 时 `enabled=false`、`directive=""` 且不写 directive 文件（extractor 见无 directive 即按全场景提取，行为不变）。
`source` ∈ `scenes_param`（`--scenes` 直输）/ `interactive_input`（交互文本输入）。
批处理（`iterate-directory`）在认领首个算术前写批次级 `batch_state.scene`（批次级
只确认**设备**），并把“设备别名 + 场景原文”作为 `--scenes` 透传给每个单算子 run；
每个单算子 run 再按自己的文档识别该设备下的量化场景并征询用户，`run_state.scene`
仍由 `render_scene_directive.py` 正常回写（`source` 由该次 run 的入口决定）。

无独立结构校验命令——`render_scene_directive.py` 写入时校验合法性，`init_run` 读取时校验初始 `null`。由
`render_scene_directive.py` 回写。

## source_raw.json / source_evidence.json

`source_raw.json`（source-analyst 确定性提取，落 `<iter>/`）：`aclnn_interfaces`/
`platform_matrix`（`soc_versions`/`is_reg_base_used`/`dtypes`/`by_file`）/`raw_checks`
（每项 `macro`/`condition`/`error_string`/`source_location`）。浅快照，canndev legacy
漏提标 `missing_evidence`。
`source_evidence.json`（diagnose 域产，落 `<iter>/`）：含 `log_match`（失败日志↔
error_string 模糊匹配命中）、`confirmed_additions`、`confirmed_additions_count`、
`missing_evidence`、`conflict_pending`。`log_match` 只是线索；只有经过确认并已追加到
`supplementary-doc.md` 的事实才能进入 `confirmed_additions`。两者允许一方非空、另一方为空。

## cases.json

JSON 数组，每项为生成器 CaseConfig 的 model_dump 结果。禁止 Agent 手工伪造。

`cases.json` 是 ATK/TTK 共用的统一具体场景中间模型，也是执行前的紧凑表示。TTK
必须先生成该文件，再由 adapter 产生 `cases_ttk.csv`；禁止直接跳过中间模型硬编码 CSV。
adapter 按 case id 将标量属性的 `range_values` 确定性选择为具体值；Tensor 的
`range_values` 映射为 `input_data_ranges`，具体 Tensor 数据由 TTK 执行期生成。
对于带 `length` 的列表类输入，只保留一个输入
描述，由执行阶段生成 `cases_expanded.json`：

- `range_values` 为标量时，表示列表中每个元素共用该取值规格；
- `range_values` 为列表且长度等于 `length` 时，表示逐元素取值规格；
- 生成阶段不得为了匹配 `length`，在 `ListVar.resolve_model()` 中把标量复制成列表。

tensor 条目的转置字段（生成器按解出的 `<name>_transposed` bool 写入，禁止手工修改）：

- `shape` 一律为**转置前物理 shape S**。Z3 求解全程使用逻辑视图 L（= 非转置规范
  布局），仅在最终序列化前由生成器对转置用例做一次性还原 `S[j] = L[p_inv[j]]`；
- `is_transpose=true` 的条目：`transpose_id` 为该张量约束卡候选集中按 rank 匹配的
  唯一正向 perm，执行侧必须先 `permute(*transpose_id)` 得到逻辑视图 L 再参与计算；
- `is_transpose=false`（或缺省）的条目：`shape` 即 L，`transpose_id` 必须为 `null`；
- 执行阶段 `cases_expanded.json` 原样透传这两个字段。

诊断用例格式问题时必须同时检查 `cases.json` 和 `cases_expanded.json`。如果紧凑
表示已被正确展开，不能把标量 `range_values` 判为 generator_bug；如果展开过程
本身有误，应归入执行适配层的 executor_bug。

## cases_ttk.csv

仅当 `run_state.test_framework == "ttk"` 时使用。必须具有 `testcase_name`、
`api_name`、`tensor_view_shapes`、`tensor_dtypes`。`api_name=aclnn*` 时使用 TTK
ACLNN 模式；`api_name=torch_npu.*` 时使用 TTK E2E 模式。cases.json 中
`is_transpose=true` 的 tensor，adapter 必须按 `transpose_id` 把物理 shape 正向置换回
逻辑视图 L 再写入 `tensor_view_shapes`（TTK 按视图 shape 直接构造输入并调用 API）。
使用：

`python scripts/validate_artifacts.py ttk_cases <iter>/cases_ttk.csv`

### `--csv-plugin` 后处理

当 `run_state.csv_plugin` 非空时，生成器在基础 `cases_ttk.csv` 完成后调用该本地
Python 脚本：

```text
python <csv_plugin> --input_case_csv <iter>/cases_ttk.pre_plugin.csv \
  --output_case_csv <iter>/cases_ttk.csv
```

- 基础 CSV 保留为 `cases_ttk.pre_plugin.csv`；最终 `cases_ttk.csv` 是插件输出，
  EXECUTE 继续读取该固定路径。
- `csv_plugin_report.json` 记录 `script`/`input_csv`/`output_csv`/`returncode`/
  `row_count`/`validation`/`artifact_hashes`；`csv_plugin.log` 保留 stdout/stderr。
- 插件输出必须保持表头与行数不变；ACLNN 还必须通过
  `scripts.validate_ttk_aclnn_csv.validate_csv`（基础 CSV 原本 valid 时）。
- 插件非 0 退出、输出缺失/非法或校验失败即阻断 GENERATE，不写出可执行的
  `cases_ttk.csv`，不得回退使用基础 CSV。
- 启用 `--csv-plugin` 时跳过**全部内置序列化 tensor 流程**：
  - 插件值契约分析：不产 `plugin_requirements.json` /
    `value_constraints.candidates.json` / `value_constraints.json`、不委派
    `plugin-contract-analyst`、CHECK 不做步骤 M、内置覆盖门禁跳过；
  - `*_values` 生成与注入（`detect_plugin_value_specs` / `inject_aux_params_into_file`）；
  - `apply_plugin_case_contract`、`inputs/aux_params.json`、groupListData materialize、
    aux `golden.py`，以及算子专属 `materialize_*_cases`。
  生成器只产出结构 CSV（shapes/dtypes/formats/attributes 骨架，`pre_plugin.csv` 不含
  `*_values`），序列化 tensor 由 `csv-plugin` 写入最终 `cases_ttk.csv`；值承载张量
  （`required_value_attrs[].target_param`）的 `tensor_view_shapes` 仍保持具体 shape，
  供插件反推长度/总量。`ttk_plugin` 仍仅用于 EXECUTE 的前置 metadata
  （`metadataOptional` 的 `(-1,)` 哨兵由 constraints 描述驱动，不受影响）。
  `generation_summary.json.serialized_tensor_generation` 记录
  `mode=external_csv_plugin` / `builtin_skipped=true` / `value_params`。
- `generation_summary.json.csv_plugin` 记录摘要（脚本、输入/输出路径、报告路径、
  row_count、hashes）；未启用时为 `null`。

TTK 路径消费统一 `cases.json`，但不得生成或消费 ATK `cases_executor.py/cases_expanded.json`。
所有 TTK 模式都生成 `ttk_conversion_audit.json`。只有 torch_npu/E2E 生成
`golden_manifest.json` 和算子独立 Golden plugin；manifest 未标记 `verified` 时不得进入
远程精度执行。ACLNN 调用原生 `ttk aclnn`，不要求 E2E Golden plugin/manifest。

torch_npu/TTK 在转换前必须按所选平台逐条执行 `constraints_in_parameters`；HS 手写专项
检查只能作为 schema 无法表达内容的补充，不能代替完整关系复核。任一硬关系为 false、
无法求值、TTK positional self-check 失败或转换审计存在 case issue 时，生成阶段必须
fail-closed，不得产出可执行成功结论。

当前 TTK CSV 只支持 `input_data_ranges`，不能无损表达动态前缀和、单调序列和有效/无效
索引排序。适配器必须在 `ttk_conversion_audit.json` 与 `generation_summary.json` 记录
`content_generation_mode`/`content_generation_limitations`。对需要这些内容语义的算子，
只能生成适配器能够证明正确的受限场景（当前 kv quant sparse attention 为精确 B=1），
不能把随机范围伪装成多元素前缀和支持。

## execution_result.json

至少包含：

```json
{
  "status": "success | failed | error | timeout",
  "mode": "mock | real",
  "passed": 0,
  "failed": 0,
  "total": 0,
  "records": [],
  "engine_error": "",
  "input_artifacts": {
    "constraints": {"path": "<绝对路径>", "sha256": "...", "size": 0, "mtime_ns": 0}
  }
}
```

必须满足 passed + failed = total。engine_error 非空时不能宣称业务成功。所有实际执行模式
都必须在 `input_artifacts` 冻结 constraints/cases/generation_summary 的路径与 sha256；后续
UPDATE_CONSTRAINTS 只允许复制这里记录且哈希仍一致的 constraints，防止基于错误版本修改。

真实 TTK E2E/ACLNN NPU 与 ATK（mode=real）执行还必须包含 `plog`：

```json
{
  "status": "collected | missing | error | disabled | not_attempted",
  "remote_plog_dir": "/root/ascend/log/debug",
  "local_dir": "<artifact>/plog",
  "raw_dir": "<artifact>/plog/raw",
  "error_summary": "<artifact>/plog/error_summary.log",
  "manifest": "<artifact>/plog/manifest.json",
  "file_count": 12,
  "error_count": 3,
  "collection_error": ""
}
```

`collected` 时四个本地路径必须存在。`missing|error` 必须给出 collection_error，但不能把
收集失败伪装成算子 case fail。PLOG 在远端打包前执行 `grep -rn ERROR`，完整摘要与原始
日志一起同步；failure-analyst 必须同时使用 TTK/ATK 日志和 PLOG，不能只看其一。
ATK 链的 PLOG 采集配置与 TTK 链一致：`servers.json` 的 `atk.collect_plog`（默认 true）/
`atk.plog_dir`（缺省回落 `ttk.*` / `/root/ascend/log/debug`）。

## analysis.json

failure-analyst 保持三大类根因：`constraint_extraction`、`generator_bug`、
`executor_bug`。每项 specific_issues 应关联 case id、日志或文档证据。

新产物使用 `schema_version="2.1"`，并包含按错误签名聚合的全部 `failure_clusters`、
每簇 `recommended_action`、有明确证据且包含 `suggested_change` 的 `constraint_findings`、
`root_cause_summary` 与唯一 `overall_action`。finding 必须用 `cluster_ids` 关联其覆盖的约束簇。
顶层 `root_cause` 只保留给旧消费者，不参与自动路由。

`overall_action` 聚合规则固定：全部约束簇且 findings 覆盖完整 → `UPDATE_CONSTRAINTS`；
全部 generator/executor → `STOP_GENERATOR_BUG`/`STOP_EXECUTOR_BUG`；两类及以上根因 →
`MIXED_FAILURE_REVIEW`；全部约束簇但 findings 不完整 → `NEEDS_HUMAN_EVIDENCE`。
validator 必须从 clusters 重算 summary 和 action，禁止 Agent 自报 action 绕过混合根因门禁。
旧 run 的 schema 2.0 和无 schema 产物保持只读兼容，但不能获得 2.1 的自动更新路由资格。

schema 2.1 不再生成 `supplement_additions.md`；问题、修复建议在 analysis findings 中记录，
实际修改与状态在下一轮 `constraint_update.json` 中记录。`merge_supplement_additions.py`
仅保留用于读取/迁移旧 schema 2.0 run。
`param_failure_locations`（schema 2.0 起 failure-analyst 必产）为参数级失败定位，
说明"哪个输入/输出参数的参数定义提取错"或"哪条参数内约束没提取对"。每项含 `id`、
`param_name`、`io`（input/output）、`scope`（param_definition /
constraints_in_parameters）、`target`（param_definition 时写 constraints.json 中该参数
属性名；constraints_in_parameters 时写约束表达式索引和/或 `src_text` 摘录）、
`issue_kind`（与 findings 的 kind 同枚举）、可选 `finding_id`（关联同 id 的
constraint_findings）、可选 `target_id`（`C-<NNN>` 字符串数组，存放与本条定位关联的
constraints_in_parameters 条目 id，`target` 描述内不嵌 id；非 missing 且
`scope=constraints_in_parameters` 时必填（问题约束自身 id、可为多条）；missing 可填
缺口参考的相邻现有约束 id；param_definition 省略）、`case_ids`、`evidence`。
root_cause=constraint_extraction 时
必须定位到参数级（证据不足允许空数组并在 specific_issues 说明）；generator_bug/
executor_bug 时必须为空数组。校验器对旧产物兼容：字段缺省不报错，存在时校验结构。

`param_failure_locations` 每条还必须**同时**携带两个报错来源原文字段（schema 2.1 校验
强制，旧产物兼容缺省）：`atk_or_ttk_error_info` 必填非空，摘执行层报错原文（ATK：
`records[].failure_reason` 与 `engine_error`；TTK：`engine_error` 与 remote_stdout/stderr、
results.csv 报错列）；`plog_error_info` 摘 `plog/error_summary.log`（及需要上下文时
`plog/raw/` 原始文件）中与该 case 对齐的原文行。两者都是原文，禁止改写、翻译或归纳，
每段前标注来源（case id + 字段/文件名:行号）；有可对齐 PLOG 时两字段必须并存，仅当
无可对齐 PLOG 日志（未采集、status=missing|error、case 未触达 NPU 无设备侧报错）时
`plog_error_info` 允许置空或省略，不得以历史噪声充数；超长截断须带
`... [truncated N chars]` 标记。

failure-analyst 推断的 `supplement_additions.md` 不是正式补充源；必须运行
`scripts/merge_supplement_additions.py <analysis> <additions> <supplementary-doc>`，只有返回
`merged=true` 才完成本轮增量落库。脚本按内容 sha256 幂等，空文件、finding 不匹配或
重复合入不计为新增补充。

## quality_gate.json

至少包含 status、checks、blocking_issues、next_state。blocking_issues 非空时
status 必须为 blocked，主协调器不得越过门禁。门禁必须重新校验当前 iteration 的
`constraint_check.json`，并确认 `status=passed` 且轮次与 run_state 一致。

## 目录批次产物

```text
runs/batches/<batch-id>/
  batch_state.json
  batch_summary.json
```

`batch_state.json` 必须冻结 source_directory、glob、recursive、prompt、
`prompt_explicit`、`prompt_sources`、operator_family、test_framework、max_iterations、
case_count、constraint_check_rounds、mode、server_config、supplement_constraints（可选，整批共享）、
continue_on_error、`scenes`、`scenes_from_cli`、`scene` 和有序 operators。`prompt` 只在用户显式指定原样 prompt 时非空；
自动模式通过 `prompt_sources` 记录初始化时可用的各 family baseline，并让每个单算子
`init_run` 自行选择/装配，防止混合目录把一个 family 的 prompt 传给另一个 family。
`scene` 在批次场景确认前为 `null`；确认后形如
`{source, raw, device, resolved_at, skip_unsupported, support:{supported,partial,unsupported,not_listed,unparsed}, inventory}`，
其中 `inventory` 为设备并集与逐文档支持矩阵。未确认场景时 `batch_state.py claim`
返回 `action=needs_scene`，不会认领算子。
每个 operator 包含原文档绝对路径、PENDING/RUNNING/COMPLETED/SKIPPED 状态、单算子 run_id、
run_dir 与 terminal_state；场景确认后还会写 `scene_status`
（supported/partial/unsupported/not_listed/unparsed）和 `scene_text`（该文档设备别名 +
用户场景原文，claim 时作为 `--scenes` 透传）。被批次因设备不支持而跳过的算子状态为
`SKIPPED`、terminal_state 为 `SKIPPED_UNSUPPORTED_DEVICE`。任意时刻最多只能有一个 RUNNING 项。

`batch_summary.json` 是由批次状态确定性生成的只读汇总视图，包含 total、pending、
running、completed、skipped、success 和 failed。仅 `SUCCESS` 计入 success；`BLOCKED`、
`MAX_ITERATIONS`、`STOP_GENERATOR_BUG`、`STOP_EXECUTOR_BUG` 和 `STOPPED_BY_USER` 计入 failed；
`SKIPPED_UNSUPPORTED_DEVICE` 计入 skipped，不算成功也不算失败。
