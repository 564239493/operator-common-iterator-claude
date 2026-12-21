---
name: check-constraints
description: 对照算子文档及本轮明确补充证据检查最终 constraints.json，维护简洁的 constraint_check.json，供 constraint-checker 使用。
---

# 约束语义检查

## 输入

调度消息必须给出绝对路径：

- 当前 run 的 `run_state.json`；
- `run_state.operator_doc` 指向的算子文档快照；
- 当前 `<iter-dir>/constraints.json`（首轮已完成 SUPPLEMENT/冲突合并，或反馈轮已完成
  constraint update；两者均已通过结构校验）；
- 当前 `<iter-dir>/constraint_check.json`（第 2 轮起存在）；
- `operator_family=aclnn` 时：步骤 0 产出的 `<iter-dir>/relation_examples.json`
  （Z3 正反例取证，见「步骤 0」与检查规则第 10 条）；
- 若存在：`inputs/scene_directive.md`、`inputs/supplementary-doc.md`、
  `inputs/supplement_constraints.md`、`inputs/conflict_candidates.json`、
  `inputs/conflict_resolution.json`、触发本轮更新的上一轮 `analysis.json`、
  当前轮 `constraint_update.json` 或 `constraints_patch.json`；
- 首轮（初始化 EXTRACT 后）还必须读取：当前 `<iter-dir>/extraction_provenance.json`
  与 `inputs/prompt_preanalysis.json`（做必载知识审计，见检查规则第 9 条）；
- Metadata/TTK（`run_state.test_framework=ttk`、`run_state.csv_plugin` 为空、且存在
  `inputs/plugin_requirements.json`）还必须读取：`inputs/plugin_requirements.json`、
  `inputs/value_constraints.candidates.json`、
  `<iter-dir>/value_constraints.json`（若存在，权威值契约）、（若存在）
  `inputs/plugin_value_waivers.json` 与 `<iter-dir>/plugin_value_coverage.json`、
  `inputs/plugin_contract_review.json`，按「步骤 M」复核。
  **`run_state.csv_plugin` 非空时不做步骤 M**：`*_values` 由 csv-plugin 脚本写入
  最终 CSV，内置值契约与覆盖门禁都不参与本轮检查。

只读上述输入与理解结构所必需的 schema/校验代码；其他 run、历史产物、memory 与
Agent 对话的完整隔离禁令以 constraint-checker agent 定义为唯一权威，此处不再
复述。允许通过 skill 工具加载 `.opencode/skills/` 下按 family 匹配的知识 skill
（`aclnn-*` / `torch-npu-*`）复核对应规则是否被正确应用。

## 步骤 M：插件值契约复核（Metadata/TTK 条件触发）

当 `run_state.csv_plugin` 为空且存在 `inputs/plugin_requirements.json` 时复核值契约
（`csv_plugin` 非空时跳过本步，值由外部脚本接管）：

- 权威值契约是 `<iter-dir>/value_constraints.json`（PLUGIN VALUE CONTRACT 步由
  `plugin-contract-analyst` 读文档+插件源码**用模型判断后产出**）；
  `inputs/value_constraints.candidates.json` 是其文档证据来源（名字来自插件源码），
  仅用于追溯规则推理，脚本不写死 generator 映射。
- 逐条核对 `value_constraints.json`（含 candidates 推理）：
  - `value_attr` / `param` 必须与 `required_value_attrs` 一一对应；对不上或插件未要求 → open issue；
  - `rules` 必须被 `src_txt_line` 引用的原文支撑；窗口误命中（例如把 cuSeqlens 规则
    挂到 cmpResidualK）或缺少依据 → open issue；
  - `generator` 必须与语义一致：`cu_seqlens*`→`prefix_sum_prefix0`、`cmpResidualKv`→`lt_scalar`、
    纯单调占位→`non_negative_monotonic`；`seqused*` 的选择取决于布局——
    TND（有 `cu_seqlens` 参照）→`within_prefix`，**PA_BBND/BSND（`cu_seqlens` 为 None）→
    `capacity_seq`**（`seqused_ori`=`value_mode:kv_ori`、`seqused_cmp`=`kv_cmp`、
    `cmp_residual`=`residual`）。options 中 `length_from` / `total_from` / `ref_attr` /
    `ratio_attr` / `ori_capacity_from` / `value_mode` 必须能由文档参数表与 plugin 契约推出；
  - **PA/分页布局或 BSND 下（对应 cu_seqlens 为 None）**：`seqused_ori_kv`/`seqused_cmp_kv`/
    `cmp_residual_kv` 若仍用 `within_prefix`（会退化成全 1）或 `non_negative_monotonic`
    （`0,1,2,…` 索引占位）→ 记 open issue，应改为 `capacity_seq` 按容量派生；
  - `*TopkLength`（“0≤v≤索引末维”、可能多维）没有确定性 generator，应判为**未解析**
    （进 waiver 或 csv-plugin），**禁止**强行套 `lt_scalar`；
  - `within_prefix` 的 `block_budget_from` / `block_num_dim` / `block_size_dim` /
    `block_layout_*` 只用于 PA_BBND key 容量约束，必须能由 blockTable/PA 文档条款支撑；
- **覆盖硬门禁**：对 `required_value_attrs` 中“目标张量在本轮 cases 出现”的每一项，必须被
  `value_constraints.json` 覆盖或经 `inputs/plugin_value_waivers.json` 显式豁免；否则记 open
  issue（对应生成期 `PLUGIN_VALUE_CONTRACT_UNRESOLVED`）。
- `plugin_requirements.json.required_attributes`（如 `template_run_mode`）必须有生成侧
  覆盖证据（插件契约报告或生成代码/规则），否则记 open issue；
- 若存在 `inputs/plugin_contract_review.json`：其 `constraint_suggestions` 必须已落库
  或被明确拒绝并说明理由；`gaps` 非空时逐条记 open 或标注非阻断理由。

**修复语义（强制）**：value 候选/契约被判定错误时，唯一合法收口是“纠正规则（必要时重写
reviewed candidates）→ `finalize_value_constraints.py --confirm` 或 `prepare_plugin_values.py`
落 `value_constraints.json` → 本 checker 复检该文件与覆盖”。**禁止**把“不确认候选 / 让插件
回退张量 shape”当作 required value 的 `fixed` 结论；required 项缺失必须记为 `open`/`needs_repair`。

## 步骤 0：正反例取证（仅 operator_family=aclnn）

开始本轮检查前先执行（产物每轮覆盖写，repairer 刚修改过 constraints.json 也能
取到新证据）：

`python scripts/verify_relation_exprs.py <iter-dir>/constraints.json`

- 产物默认写同目录 `relation_examples.json`，读入后按检查规则第 10 条核对；
- exit 2 = 存在 syntax_error：按报告 `syntax_errors` 清单逐条记 open issue
  （expr 在 null 归一与关键词替换后仍非法），然后继续本轮完整检查；
- 脚本崩溃或无法运行：如实记录阻断原因并返回，不得跳过正反例核对宣称
  passed；
- torch_npu（hs）不执行本步骤（Z3 类型映射未适配），检查规则第 10 条不适用，
  行为与现状一致。

## 检查规则

1. 每轮都完整扫描当前 constraints，而不只是复核旧问题。
2. 算子文档是文档约束的主事实源；场景指令只允许收窄文档场景；补充/冲突证据只覆盖
   其明确说明的约束，不能成为无关推断依据。
   未裁决的 `conflict-doc.md` 仍按现有异步人工通道处理，不自动选边，也不因此制造
   blocking issue；只有 `conflict_resolution.json` 中已裁决结果可作为检查依据。
3. 至少检查：参数存在性、dtype、format、shape/dimensions、值域、平台、确定性标记、
   跨参数关系、约束条目 `id`（每条存在、全局唯一、`C-<NNN>` 格式、编号连续），
   以及遗漏、错提和无依据新增。
   **条款级覆盖审计（强制）**：逐个参数表的每个 `<li>`（尤其是「存在性校验」「特性
   交叉校验」两列）检查是否落库或给出不可形式化理由；不得只核对已抽取的约束。
   对「当 C 时开启/进入 X」类定义句与后续「X 开启/关闭时…」引用句，核对 X 是否已归一为
   显式参数条件且各引用处条件一致；若条款代换后成为同义反复，不得当作“无需约束”跳过，
   必须回溯真正判据并检查关联参数之间是否有交叉约束（典型反例：flash_attn 586 行把
   `block_table` 非空定义为 PA 开启，620 行“PA 开启时 block_table 必须不为空”被当作
   恒真丢弃，`layout_kv=PA_*` 与 `block_table` 存在性无任何关联约束）。条款级覆盖
   结论写入报告 `evidence.clause_coverage`（每条 `<li>` 对应 constraint id 或豁免理由）。
   同时核对每条 `constraints_in_parameters` 条目的 `src_txt_line`：字段存在、升序非空、
   且行号处的文档快照原文与该条目 `src_text` 摘录一致；缺失、行号错位或摘录与原文
   不符都记为 issue（`src_txt_line` 缺失/错位按普通 issue 报告，由 repairer 补正）。
   例外：`origin=param_pin` 的条目是用户在 PARAM PIN PROBE 里裁决的长度，
   `src_text` 记的是确认依据而非文档条款，本来就没有文档行号——不报 `src_txt_line`
   缺失，只核对它是否与文档约束、其它约束冲突（冲突照常记 blocking issue）。
   例外：`allowed_range_value.src_text` 以 `fallback_range:` 开头的条目，是知识模块
   `non_tensor_fallback_range` 给的建议取值范围（提取器写入），不是文档摘录——所以不要求有文档依据，
   也不要按“无依据新增”记 issue。只核对下面四件事，任何一件不满足就记 issue（修复方式：放宽或删除）：
   (1) 这个参数在文档里确实没有取值范围、枚举或固定值；
   (2) 它不是“文档建议传入 2147483647 表示不限制”的参数（如 `preTokens`/`nextTokens`），
       不是由多个值拼接组成的参数（如 `groupSize`），不是由框架传入的参数，也不是 NaN/Inf 替换值；
   (3) 文档的示例值、建议值、默认值都落在这个范围内；
   (4) 整型参数的上下限是整数。
4. `validate_artifacts.py constraints` 通过只说明结构/确定性规则合法，不能替代本检查。
5. 使用 read 显示的实际行号记录错误；`line` 必须指向当前约束中最直接的错误行。
6. 第 2 轮起逐条复核原有 open/unfixed：已正确则 fixed，仍错误则 unfixed 并更新
   `last_checked_round`。新问题追加新 id，不能复用旧 id。
7. fixed 历史项保留在同一个报告中，不删除。
8. 当前轮有诊断 finding/update/patch 时，逐条核对 finding_ids、basis 与 expected_effect；新增
   约束必须能拒绝/修正对应失败 case，同时不得与文档明确合法样例冲突。没有覆盖、效果
   不成立或 patch 只是等价 noop 时记为 blocking issue。
9. **必载知识审计（仅首轮，extraction_provenance.json 存在时）**：对照
   `prompt_preanalysis.json` 路由命中集（即 `extraction_provenance.required_modules`）
   逐模块审计：
   - 模块在 provenance 中缺失，或 `modules_applied` 未覆盖 → 记 open issue
     （"命中未加载"，属约束提取遗漏的高危信号）；
   - `status=not_applicable` 的理由不成立（模块信号在当前文档中确实存在）→ 记
     open issue；
   - `status=applied` 但约束实际未体现模块规则（可加载对应知识 skill 复核）→ 记
     open issue。
   该审计不替代第 1 条的完整扫描。
10. **正反例核对（仅 aclnn，relation_examples.json 存在时）**：机器已证明每条
    expr 在 Z3 世界「接受什么、拒绝什么」，你负责判断该行为是否符合文档意图：
    - `ok_with_witnesses`：对照 `src_text` 核对正反例——`satisfy_example`（正例，
      expr 接受的实例组合）必须是文档允许的组合、`violate_example`（反例，expr
      拒绝的实例组合）必须是文档禁止的组合；语义反向或边界不符记 open issue，
      引用具体实例值作为证据；
    - `tautology`：先判成因。参数卡 `allowed_range_value` 已收窄导致的冗余
      （如场景 fix 后 expr 与域重叠、前件在当前域永假）语义正确，不记 issue——
      域与 expr 一致本身就是场景屏蔽自洽的佐证；同理，条目带 `length_bounds`
      （取证脚本按参数卡 `array_length` / 伴随约束 `len(p) <= N` 登记并断言的
      列表长度上界）时，**界约束本身**（如 `len(repeats) <= 8`）被判恒真属
      界与 expr 同源，语义正确不记 issue，**不得因此删除或改写该约束**——它是
      `sum()`/`range(len(p))` 展开窗口的上界来源，删除会使生成期转换失败；
      表达式写法本身恒真（与取值域无关）记 open issue；
      **同义反复/循环定义导致的恒真不豁免**：若条款因“场景定义被回代成 presence
      条件”而退化为恒真（如“PA 开启⇒block_table 非空”在“PA 开启=block_table 非空”
      定义下恒真），必须回溯文档中真正可观测的场景判据（布局/枚举）并在
      `evidence.clause_coverage` 记录该条款的落库位置；找不到落库条目即记 open issue；
    - `unsatisfiable`（参数卡域内不可满足）、`bucket_status=contradiction`
      （整桶矛盾，引用 `unsat_core`）→ open issue；
    - `unconvertible`：按 `error` 归因。error 为 `'NoneType' object has no
      attribute 'get_z3_expr'` 表示参数未被成功声明——常见于
      `allowed_range_value=[null]`（"仅支持传 nullptr"编码）的 presence 参数，
      属脚本声明能力限制：确认参数卡存在且 `param is None` 语义与文档一致后
      不记 issue；其余转换错误（sort 错配、不支持的操作数/操作符）说明写法超出
      表达式语言、生成时同样难以消费，能定位错误记 open issue 并给出改写建议；
    - `undeclared_params` 非空：核对 expr 引用的参数名是否真的存在于
      inputs/outputs 参数卡；拼错或漏卡记 open issue；
    - `skipped_todo` 不记 issue；`unknown` 退回人工目视检查（同规则 3）。
11. **关键字参数名形式化审计**：扫描函数原型与 `inputs`/`outputs` 参数卡名，找出
    `keyword.iskeyword(name)` 为真的参数（当前语料为 `from`）。对每个命中参数：
    - 文档中与其相关的关系（如 `from <= to`、`from`/`to` 的 dtype 取值域）只出现在
      `description`/`src_text`，`constraints_in_parameters` 无对应 expr → 记 open issue；
      `suggestion` 要求用 `<参数名>_` 别名形式化（如
      `from_.range_value <= to_.range_value`），`relation_params` 仍写真实名；
    - expr 直接写裸关键字导致 `verify_relation_exprs.py` 报 syntax_error → 记 open issue，
      要求改为别名写法（关键字本身**不是**不可形式化的理由）；
    - 仅当关系语义本身不可形式化时才允许降级 `description`，不得以“参数名是关键字”
      作为降级依据。
12. **dim_axes 契约审计（`scene_directive.md` 含 dim_axes 段时）**：
    - **shape_axes**：directive「已由 layouts 覆盖的张量」之外、文档给出 shape 轴的
      Tensor 必须有其参数卡 `shape_axes`，`value` 只用 directive 的可用轴名或整数常量，
      且与文档 shape 语义一致（如 learnableSink=(Q_N)→`["N"]`、pseShift→`["B","N","S","S_k"]`）；
      已覆盖张量**不得**有 `shape_axes`；`dimensions` 仍应为 rank 枚举。缺失/多余/轴名
      不在可用清单 → open issue。
    - **dim_axes 优先且只收窄**：检查「文档约束 ∩ dim_axes 场景固定形状」可满足。若
      dim_axes 固定形状（如 attenMask 常量 2048）与文档硬约束冲突，正确做法是把相关
      **离散参数取值域收窄**（如 sparseMode）到可满足子集；发现删除/放宽文档约束或新增
      文档没有的约束 → open issue。若收窄后仍不可满足 → open issue，要求从 dim_axes 侧
      收窄轴值/布局，不得放宽文档。
    - **单布局多分支局限**：dim_axes 一个布局只能表达张量的一种形状，无法表达按参数
      分支的多形状张量（如 attenMask 在 sparseMode 0/1 与 2/3/4 不同）。发现场景形状
       只覆盖单一 regime 时，确认参数域已相应收窄（或应拆 scene），否则记 open。
13. **“不支持”必填标量取值核查**：标量参数的 `description`/`src_text` 含“不支持/
    暂不支持/不可用”时，`allowed_range_value` 必须把该参数钉成**单值**（取值来自文档
    调用示例或默认值，如 `enum [0]`），**不得为空**。为空 → 记 open issue（空域会让
    生成器按角色随机取值，产出非法非 0 值）；`suggestion` 给出应钉的具体值
    （如 `antiquantMode` → `0`）。

14. **presence 方向核对（条件必传/不支持传入）**：必须运行
    `python scripts/normalize_presence_semantics.py <iter-dir>/constraints.json --json`
    把每条 `presence_dependency` 翻译成「p is present iff (条件) / absent iff (条件)」，
    再对照文档“当 X 必须传入 / 不支持传入 / 必须不为空 / 必须为空”原文核对方向：
    - 文档“当 X 必须传入” → 语义必须是 `p is present iff (X)`；若出现
      `p is present iff (not X)`（即 `present iff layout != ...` 这类反向）→ open issue；
    - 文档“当 X 不支持传入” → 语义必须是 `p is present iff (not X)`；
    - 只有单向要求时，核对 `required present when (...)` / `required absent when (...)`
      的触发条件是否与文档一致；
    - 存在性条件不得用另一条 presence 条件代换造成自指（如文档 `PA开启→seqused_kv
      必传` 与 `PA开启→block_table 不为空` 一条用 `block_table is not None` 做条件、
      另一条用 `layout_kv in PA_*` 做条件）→ 记 open issue，要求统一归一到显式参数
      条件并补齐交叉约束。
    典型高危：`cu_seqlens_q/kv`（TND/NTD 必传、其它不支持）、PA 的
    `block_table/seqused_kv`（PA 必传）。方向反了会让组合/PICT 在应该传的行生成缺席、
    在不该传的行生成 present，必须记 blocking/open issue 并给出正确表达式。
    **无 presence 关联的 Optional 参数**：运行
    `python scripts/check_presence_binding.py <iter-dir>/constraints.json`，对每个
    “presence 不受其他参数条件约束”的 Optional 参数，逐参数核对文档是否规定了它
    的出现条件（必须传/不得传/必须不为空）；文档有规定但 constraints 没有对应约束 →
    记 blocking/open issue（若该参数在本轮用例中已出现 presence 组合违规，同时在报告中
    列出违规 case id）。典型反例：`block_table` 仅在值域守卫里出现、与任何 layout 条件
    都不关联，生成器随机产出 38 条 PA_NZ 缺 `block_table` + 14 条非 PA 多 `block_table`。
    **证据要求**：`evidence.presence_audit` 必须记录上述两个脚本的实际命令、exit code
    与关键输出摘要；禁止以“脚本不存在/无法运行”或纯人工翻译替代（脚本缺失时先如实
    报告阻断，不得宣称通过）。

15. **场景别名条件一致性**：收集 `src_text` 中引用同一场景名/模式名（如“PA 开启 /
    PagedAttention 开启 / layout_kv 为 PA”）的全部约束条目，逐条列出它们使用的触发
    条件：
    - 同一场景名被翻译成不同触发条件（如一条用 `block_table is not None`，另一条用
      `layout_kv.range_value in [PA_BBND, PA_BNBD, PA_NZ]`）且没有约束表达这两个条件的
      关联 → 记 open issue（blocking），说明该场景触发条件未归一，要求按文档中真正
      可观测的参数判据统一并补齐等价/关联约束；
    - 若文档对同一场景给出循环/不同定义（如“block_table 非空开启 PA”与“layout_kv 为
      PA”），以参数表中实际限定行为的判据为准，并把别名映射与关联约束落库；文档缺失的
      反向规则标为文档缺口，不得静默忽略条款。
    该审计的逐条映射表写入 `evidence.scenario_alias_audit`。

## 唯一报告

当前轮只维护 `<iter-dir>/constraint_check.json`：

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
      "problem": "文档仅支持 0 和 1，当前错误表达为连续范围。",
      "suggestion": "改为 type=enum、value=[0,1]。",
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

状态规则：

- 无 open/unfixed → `passed`；允许保留 fixed 历史。
- 有 open/unfixed 且 `current_round < max_rounds` → `needs_repair`。
- 有 open/unfixed 且 `current_round == max_rounds` → `failed`。该状态只表示
  **本 iteration 的检查轮次预算耗尽**，不代表问题不可修复；协调器可在用户选择
  「继续修复」后用 `scripts/extend_constraint_check.py` 扩容预算（report 的
  `max_rounds` 提升、`status` 改回 `needs_repair`），修复后由新一轮完整复检重写本报告。
- `max_rounds` 以 `run_state.constraint_check.max_rounds` 为准（`init_run.py`
  `--constraint-check-rounds` 配置，默认 3；可能已被扩容），不得写死 3。

每次写完运行：

`python scripts/validate_artifacts.py constraint_check <iter-dir>/constraint_check.json`

只有返回码为 0 才能交给协调器。
