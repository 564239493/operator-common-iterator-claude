---
name: extract-constraints
description: 从算子 Markdown 提取符合生成器模型的 constraints.json，供 constraint-extractor 使用。
---

# 约束提取规范

输入必须包含：算子文档、当前提示词、当前轮目录。若 `inputs/scene_directive.md`
存在（由 SCENE_SCAN 子步骤产出），也必须读取并严格按其场景指令屏蔽非选定场景，
并按其 `device_types` 收窄 `product_support`（详见
下文「设备→`product_support` 规则」）。

> 当前提示词是 family 隔离的冻结快照（见 `run_state.current_prompt_modules`）：ACLNN
> 由 `scripts/select_prompt.py` 经预分析、知识路由、适用性判断后冻结，torch_npu 由
> `scripts/select_torch_npu_prompt.py` 装配。快照 = base 核心层 + **必载知识清单**；
> 知识模块正文不在快照内，以其 `.opencode/skills/` 下生成的知识 skill
> （`aclnn-*` / `torch-npu-*`）按需加载。只按快照中实际存在的章节工作；不得从另一
> family 的 canonical prompt/模块补规则。

## 输入

- 当前任务的 `run_state.json`；
- 当前任务 `inputs/` 下的算子文档与提示词快照、当前轮目录；
- 为理解数据结构与执行校验所必需的 schema/规范化/校验脚本（只读）。

完整隔离禁令（其他 run、memory、历史构建脚本、历史 constraints 复制等）与知识
skill 例外以 constraint-extractor agent 定义为唯一权威，此处不再复述。

## 插件派生约束（`--ttk-plugin` 条件触发）

当 `run_state.ttk_plugin` 非空（或调度消息给出插件快照路径）时，除文档约束外还必须
读取 `inputs/ttk_plugin_snapshot/assets/`（`spec.py`、`impl/inputs.py`、
`impl/npu_preprocess.py`、`case_converter/README.md`、`case_converter/case_schema.py`）
与 `inputs/plugin_requirements.json`（schema 1.1），产出 `origin="plugin_contract"`
的约束。证据写 `src_text = "plugin: <file>:<line> <原文/事实>"`；仅有文档依据的条目
才填 `src_txt_line`，插件专属条目可缺省（checker 允许）。

必须逐条判断并按证据落库（无证据不要臆造）：

1. **模板与 ratio/mask**：cmpKv 缺席（SWA）⇒ `cmpRatio == 1`、`cmpMaskMode == 0`；
   cmpSparseIndices 存在（CSA）⇒ `cmpRatio == 4`（设备 OpDef 运行期口径）、
   `cmpMaskMode == 3`；cmpKv 存在且 cmpSparseIndices 缺席（HCA）⇒ `cmpRatio == 128`、
   `cmpMaskMode == 3`。
2. **dtype**：`q`、`oriKvOptional`、`cmpKvOptional`、`attnOutOut` 的 dtype 一致
   （OpDef 只接受全 FLOAT16 或全 BFLOAT16）。
3. **presence 反向**：blockTable 仅 `layoutKv == PA_BBND`（cmp 侧还需 cmpKv 存在）；
   `cuSeqlens*` 仅对应 `TND`；`cmpSparseIndices` 存在 ⇒ cmpKv 存在；
   `oriSparseIndices` 存在 ⇒ cmpKv/cmpSparseIndices 均缺席；cmpKv 缺席 ⇒
   `sequsedCmpKv` 缺席。
4. **rank/轴**：sparse indices 与 q 的 rank 关系（BSND 4 维 `(B,S1,N2,K)`、
   TND 3 维 `(T1,N2,K)`），末两维绑定 N2/K。
5. **PA 容量/稠密 cmp 长度**：block_num/block_table 与 seqused/block_size 的派生关系；
   稠密 cmp 在 residual 缺席时 `cmpKv` 序列长度 == `oriKv` 长度 // cmpRatio
   （BSND 用 `shape[1]`，TND 用 `shape[0]`）。
6. **规模上限**（如 B/T 上限）属人工补充，不归插件契约，除非插件源码明确声明。

冲突处理：插件/设备运行期证据优先于文档文字；同一语义已在文档约束中表达时保留
文档条目，不重复新增；差异写入 `src_text` 说明张力。每条仍须全局唯一 `id`。

## 必载知识协议（强制）

读取冻结快照 `prompt_v1.md` 末尾的「本次必载知识清单」（`<!-- required-knowledge-begin -->`
机读边界内），**逐条用 skill 工具加载并应用**，不得静默跳过：

- 认为某模块对本算子不适用的，必须在 provenance 中记 `not_applicable` 并给出理由
  （该理由会被 constraint-checker 独立复核）；
- 清单只保证"不少于"：文档出现清单之外的信号时，也应按 skill description 自主
  加载对应知识 skill（如文档含广播/量化/NZ 信号但清单未列，仍应加载）；
- skill 正文末尾标注依赖模块时，依赖也必须加载。

写完 `constraints.json` 后、运行校验前，写 `<iter-dir>/extraction_provenance.json`：

```json
{
  "schema_version": "1.0",
  "operator_family": "<aclnn|hs>",
  "required_modules": ["<必载清单全部 module_id>"],
  "modules_applied": [
    {"module_id": "...", "skill": "aclnn-...", "status": "applied", "reason": ""},
    {"module_id": "...", "skill": "aclnn-...", "status": "not_applicable", "reason": "<必须给出理由>"}
  ],
  "extra_modules_loaded": ["<清单外自主加载的 skill 名>"]
}
```

`required_modules` 必须与必载清单一一对应、无遗漏；`modules_applied` 覆盖全部
`required_modules`。constraint-checker 会对照 `prompt_preanalysis.json` 的命中集
审计"命中未应用"。

**场景屏蔽规则**（仅当 `inputs/scene_directive.md` 存在时执行；不存在则按全场景
提取，行为不变）：优先读取 directive 末尾机读块作为权威锚点（prose 段仅供人读）。
机读块为 `<!-- scene: {device_types, selection, param_modes, no_scene_devices, selection_policy} -->`。
其中 `selection` 是逐设备选中的模板及显式值配置；即使 `param_modes` 为空，也必须先按
`selection` 限定模板范围，不得回退到未选模板的参数域。**设备值为 `null`（或列入
`no_scene_devices`）的设备无场景维度**：不应用场景屏蔽与模板范围限定，仅按
`device_types` 收窄 `product_support`，按文档全量提取该设备可达约束；**不得虚构
量化/非量化区分**，也不得据此产出 `param is None`（无场景维度 ≠ 选择了非量化，不存在"未选场景专属参数"）。

**独占提取**（directive 存在时）：仅提取所选设备与所选场景可达的约束——未选设备、
未选量化场景专属的条目不产出（`no_scene_devices` 设备无"未选场景"概念，不做此过滤）；与所选场景共用的基础约束（dtype 合法域、通用 shape 关系等）照常保留。

**设备→`product_support` 规则**（同一 directive 存在条件下，覆盖提示词 §4.3 的
"仅取 √ 行"为"按选定设备收窄"）：先读文档"产品支持情况"表得到 √ 行全集 `D`；再按
机读块 `device_types` 决定本次 `product_support`——将 `device_types` 与 `D` 取交集
（剔除文档标 × 的设备，绝不生成算子不支持的平台），并按文档表格自上而下排序。
设备类型已来自"产品支持情况"、为具体设备名，**无"通用"通配符**，直接取交集。`device_types`
缺失或交集后为空时回退为 `D`（行为与无 directive 一致）。本规则与 §4.6.2 的"逐平台
复制 `ParamAttributes`"一致：`product_support` 收窄后，`inputs`/`outputs`/
`deterministic_computing`/`constraints_in_parameters` 的二级平台 key 仅按收窄后的
`product_support` 逐平台产出（仍不得用单一平台代笔）。

**场景适配（`param_modes`）**——按机读块 `param_modes[device][param]` 以**选择内容为基本限制**收窄每设备
每参数（未提及的按文档原文提取）：
- `{"expand": [取值清单]}` → **用户明确选择的清单是该特性参数的基本限制**：凡依赖该参数取值的约束均按清单收窄——无论体现为该参数自身的 `allowed_range_value` 枚举候选，还是以该取值为条件的 `dtype`/`format`/`dimensions` 分支或 `constraints_in_parameters` 行（保留命中清单内取值者、丢弃绑定清单外取值者）；与该参数取值**无关联**的约束按文档原文提取、不受清单影响。
- `{"fix": X}` → **仅产单值候选** `X`（取该值、不展开取值分支）；
- **缺键** → 继续根据算子文档和已选场景提取、适配 presence、dtype、shape、value
  等约束，不得解释为删除约束。已选场景明确禁止的 Optional 参数必须显式生成
  `param is None`；无 presence 约束会令 Optional 在存在/缺席之间自由生成，不能表示
  “不测试”。

**保留**与参数取值**无关**的通用约束（`shape_equality`、维度、`groupType` 等）；`dtype`/`format`/`dimensions` 以取值为条件分支者随选择收窄（保留命中已选取值的分支、丢弃绑定未选取值的分支），无条件者保留。
场景只做"屏蔽"，不臆造文档未声明的限制；结果仍须满足 `OperatorRule` 与
`validate_artifacts.py constraints` 校验。

**dim_axes 契约（仅当 `scene_directive.md` 含 dim_axes 段时执行）**：
- **未覆盖张量的轴序**：dim_axes `layouts` 已覆盖的张量（directive 会列出）不再写
  `shape_axes`；文档给出 shape 轴但未覆盖的 Tensor（如 `learnableSink=(Q_N)`、
  `pseShift`、左/右 padding、公共前缀）必须在其参数卡新增 `shape_axes`：`value` 用
  directive 给出的**场景轴名/整数常量**按物理轴序表达（如 `["N"]`、
  `["B","N","S","S_k"]`、`[1]`），`dimensions` 仍按 rank 枚举。不得改 dim_axes 布局，
  也不得把这些可选参数一律置空。
- **dim_axes 优先且只收窄**：以 dim_axes 场景定义的张量形状为权威。文档约束与之冲突时
  **禁止删除/放宽文档约束，禁止新增文档不存在的约束**；只允许把相关**离散参数取值域**
  收窄为与 dim_axes 固定形状可满足的子集（例：本场景 `attenMask` 固定 2048×2048 时，
  `sparseMode` 去掉需要完整 S×S mask 的 0/1 模式）。若文档约束比 dim_axes 更严（如需某
  张量维度为常量），应回报冲突由 dim_axes 侧收窄，不得放宽文档。

0. **必载知识加载**：先按「必载知识协议」逐条 skill 加载必载清单并应用，再开始
   逐节阅读；知识规则与文档冲突时以文档为准，冲突本身写入 provenance 的 reason。
1. 逐节阅读文档，区分明确约束、示例和说明性文字。
2. **模式判定**：先读取 `run_state.json.operator_family`。
   - `aclnn` 且 `run_state.prompt_assembly_record` 非空时，先执行
     `python scripts/validate_prompt_assembly.py --record <prompt_assembly_record>`；失败说明
     冻结上下文已漂移，必须阻断，不得在提取阶段重新路由或绕过哈希。
   - `hs`：按当前海思 prompt 处理 Python `torch_npu.*` 函数原型；不得要求
     `GetWorkspaceSize`，不得伪造 ACLNN 名称；`*` 和默认值决定 optional。
   - `aclnn`：看"函数原型"章节是否含 `aclnnXxxGetWorkspaceSize`。
   - 含 → 两段式（默认）。
   - 不含、只有 `aclnnXxx(...)` 单函数 → 一段式：按当前提示词 §4.4 一段式分支取 `function_signature`（唯一函数声明，不含 `workspaceSize`/`executor`）；标量指针输出（如 `uint64_t*`）进 `outputs`，不当流程参数排除（见提示词 §4.6.1 一段式例外、§4.6.3 非 Tensor 数组参数 dtype 规则）。**不得**在 JSON 中写入 `is_single_function_mode` 字段。

2.5 维度委派判定（强制）：按三个维度派发独立子 Agent：
   AttrsAgent=inputs&outputs 参数属性 / ExprAgent=constraints_in_parameters 关系式 / OtherAgent=其余参数；
   子产物各自执行 validate_operator_rule 验证，主 Agent 合并去重后整体执行 normalize + validate_artifacts。
   
3. 按当前提示词要求输出完整 JSON，不在 JSON 外夹带解释。
4. `operator_name` 必须与文档一致；平台、dtype、format、shape、取值范围和跨参数
   约束必须可追溯到原文。所有 family 共用的结构门禁只有：
   - `allowed_range_value.type=range` 的边界必须是实际数值，不允许 `null`，且遵循当前
     family 快照定义的开闭语义；torch_npu 中它只能表示双边开区间，闭/半开区间改用
     精确不等式并令 allowed range 为空。`type=enum` 只有在文档明确把 null/None 列为
     合法候选时才可包含 `null`。
   - `expr` 中裸 `null` 会规范化为 Python `None`，只用于空值/存在性判断。
   - 数值范围使用不等式，不使用 `.range_value in [[min, max]]`。
5. family 专用规则：
   - `hs` / torch_npu：以当前 torch_npu 快照为唯一规则源。默认 None 不自动成为
     `allowed_range_value` 候选；Tensor 缺省、空 Tensor、空 list 分别表达。不得套用
     ACLNN 的 epsilon 推导、workspace、aclDataType 或 C 指针规则。
   - `aclnn`：只有当前 ACLNN 快照要求时，才应用以下 ACLNN 规则：
     - 原文“空”表示空指针/nullptr 且形成合法枚举时用 JSON `null`，禁止字符串
       `"空"`；仅原文明示零长度容器时使用空容器候选。
     - `epsilon`/`eps` 明确作为除 0 或分母保护值且当前提示词允许推导时，合并严格
       正值与文档上界。
      - `type.value=="aclDataType"` 时按 ACLNN 快照处理 dtype 与 enum；
        `type.value=="aclIntArray"` 时按 ACLNN 快照处理元素 dtype，不能把关联 Tensor
        dtype 误写给数组。
      - 标量参数若文档定义为"某张量轴的根号倒数/1/√(d)"（典型如 `scaleValue = 1/sqrt(d)`），
        该值随 d 逐用例变化，**禁止**落成固定枚举/区间或随机取值；改用通用字段
        `value_expr` 引用命名轴表达，例如
        `"value_expr": {"value": "1/sqrt(query.D)", "src_text": "公式中d开根号的倒数", "type": null}`。
        `d` 属于哪根轴（如 = query 的 D 轴）按算子知识模块判定；表达式支持
        `tensor.axis`、`tensor.shape[i]`、`+ - * / **`、`sqrt()`。
      - 文档标注“不支持/暂不支持/不可用”的**必填标量**参数（典型如 `antiquantMode`），
        其取值列虽写“不支持”，仍必须按其**调用示例或默认值**把 `allowed_range_value`
        钉成**单值**（如 `enum [0]`，`src_text` 引用该示例/默认值），**不得留空**——留空
        会让生成器按角色随机取值，产出非法的非 0 值。
     - 非张量参数的建议取值范围：必载清单含 `non_tensor_fallback_range` 时，对文档没给取值范围
       （或只给单边不等式）、也没给枚举/固定值的非张量参数，这样处理：
       1. skill 加载 `aclnn-non-tensor-fallback-range`，看参数名、「描述」、「使用说明」三处判断它属于哪一类
          （名字相同但含义不同时，以描述为准）；
       2. 对上了某一类，就写
          `{"value": [[lo, hi]], "type": "range", "src_text": "fallback_range:<类id> <类名>"}`；
          文档的单边不等式照旧写，两者并存；
       3. 写之前逐条自检，任何一条不满足就不写（只写表达式）：
          - 文档的示例值、建议值、默认值都落在这个范围内；
          - 不是“文档建议传入 2147483647 表示不限制”的参数，不是由多个值拼接组成的参数，
            不是由框架传入的参数；
          - 上界不依赖其他参数（依赖的写成表达式）。
       `src_text` 必须以 `fallback_range:` 开头，不要写成文档摘录的样子；必载清单里没有这个模块时，
       不得出现这类条目。`extraction_provenance.json` 的 `modules_applied` 里列出本算子用到的类 id。

   **presence 方向自检（强制，防止“条件必传”写反）**：凡是文档写“当 X 时**必须传入** p”
   / “当 X 时**不支持传入** p”的 optional 参数，`presence_dependency` 必须用**取反 guard**
   表达“必须 present”的一半：
   - 当 X 时必须传入：`(not X) or (p is not None)`；
   - 当 X 时不支持传入：`(X) or (p is None)`；
   - 双向（X 必传、非 X 禁传）：`((not X) or (p is not None)) and ((X) or (p is None))`。
   以下两种是**反了**的形态，禁止写出：`(X) or (p is not None)`（变成“非 X 才要传”）、
   `(not X) or (p is None)`（变成“X 时必须不传”）。典型：`cu_seqlens_q` 在
   layout_q∈{TND,NTD} 时必传，应写 `((layout_q != "TND") and (layout_q != "NTD")) or
   (cu_seqlens_q is not None)`，而不是 `((layout_q == "TND") or (layout_q == "NTD")) or
   (cu_seqlens_q is not None)`。落盘前对每条 presence 约束口算一次：把 X 取真、p 取
   present，正确写法应为真；若为假说明方向反了，必须重写。

6. 写入 `<iter-dir>/constraints.json` 与 `<iter-dir>/extraction_provenance.json`
   （provenance 格式见「必载知识协议」）。`constraints_in_parameters` 每平台列表中的
   每条约束条目必须带 `id` 字段：全局唯一、格式 `C-<NNN>`，按条目在文件中的出现
   顺序从 1 连续编号（跨平台连续，不因平台切换重置）；编号后条目顺序调整不得改变
   已分配的 `id`。
   每条约束条目还必须带 `src_txt_line` 字段（整数数组，1-based、升序）：写该约束
   `src_text` 引用条款在**算子文档快照**（`inputs/` 下快照，非项目外原文）中的具体
   行号；约束来自多行/多条款时列出全部行号。落盘前逐条用 read/grep 核对：行号处的
   文档原文必须与 `src_text` 摘录一致，禁止凭记忆估算行号。补充来源条目
   （`origin != "doc"`）对应补充文档中的行号。
7. 执行：
   `python scripts/validate_operator_rule.py <iter-dir>/constraints.json`
8. 执行：
   `python scripts/normalize_constraints.py <iter-dir>/constraints.json`
9. 执行：
   `python scripts/validate_artifacts.py constraints <iter-dir>/constraints.json`
   该命令会实际构造 `agent.generators.common_model_definition.OperatorRule`；只有 Python
   返回码为 0 才是有效数据结构，模型文字自检不能替代。
10. 写入后逐项复核有限标量候选：原文出现“传入 A 或 B”“仅支持 A、B、C”“共有
   N 种模式”等明确候选语义时，必须使用扁平 `enum`；不得使用 `range` 或
   `[[A,B]]`。特别是 `src_text="传入0或1"` 必须为
   `{"value":[0,1],"type":"enum"}`。
11. 校验不通过时依据错误修正，最多三次；仍失败则明确返回阻断原因。
12. **场景屏蔽完整性自检**（仅当 `inputs/scene_directive.md` 存在时）：确认
    `param_modes` 已应用——`{"expand": [取值清单]}` 参数凡依赖其取值的约束（自身 `allowed_range_value`、
    `dtype`/`format`/`dimensions` 条件分支、`constraints_in_parameters` 行）均已按清单收窄（**不得超出清单回文档拉全集**）、
    `{"fix": X}` 参数取单值 `X` 且依赖其取值的约束同此收窄；缺键参数已按文档和
    已选场景适配，场景禁止的 Optional 参数均有 `param is None` 可执行约束；与取值
    **无关**的通用约束（shape/维度/groupType 等）未被误删。
    确认 `product_support` 已按机读块 `device_types` 收窄并与文档 √ 行取交集
    （直接交集，无"通用"展开），`inputs`/
    `outputs` 等二级平台 key 仅含收窄后的平台、无遗漏无代笔。确认**独占提取**已执行：
    未选设备、未选量化场景专属的约束条目未产出（`no_scene_devices` 设备不做场景屏蔽过滤，也不虚构量化/非量化区分）。
    **dim_axes 自检**：directive 列出「已由 layouts 覆盖的张量」中每个张量都**没有** `shape_axes`；
    文档给出 shape 轴但未被覆盖的 Tensor **都有** `shape_axes`（token 仅用 directive 的可用轴名或整数）、
    `dimensions` 仍为 rank 枚举；文档约束与 dim_axes 固定形状的冲突已通过**收窄离散参数取值域**解决
    （未删/未放宽文档约束、未新增文档没有的约束）。自检不通过则回到步骤 1
    重提，不放过半屏蔽的 constraints.json。
13. **必填 char/枚举参数识别与取值约束**（避免 equation 类参数静默丢失）：
    - 函数原型中 `const char *<param>` 或 `const <Enum> *<param>` 位置参数且无默认值
      → `is_optional.value=false`（判据：C 原型无默认值的位置参数；`src_text` 摘函数原型原文）。
    - 当 `allowed_range_value.value` 为非空 enum 候选（如 `["abcd,abced->abce", "a,b->ab"]`）
      时，**必须**在 `constraints_in_parameters` 显式补一条 `self_value_enum` 约束
      （`<param>.range_value in [<候选列表>]`），`src_txt_line` 指向文档"当前取值只支持"
      /"取值范围为"等候选条款行；禁止只写 `allowed_range_value` 而不补 `self_value_enum`，
      否则该参数在组合层因 `range_value_profile=None` 静默消失。
    - 枚举值含逗号/箭头/空格等 PICT 特殊字符（如 `abcd,abced->abce`）时，在
      `extraction_provenance.json` 备注"取值含 PICT 特殊字符，依赖生成器 token 映射"。
    - 落盘前逐项复核：凡 `is_optional.value=false` 且 `type.value` 含 `char`/`string`
      的参数，`allowed_range_value` 非空且对应 `self_value_enum` 约束存在；缺则回到步骤 1 重提。
    
## 维度委派提取

提取约束时可以根据最终输出件中的 inputs&outputs 参数属性, constraints_in_parameters 参数关系表达式, 剩余其他参数的 
这3部分维度 派发不同子Agent提取，避免注意力稀释，提高约束准确度


开始写文件前必须确认调度已将 run state 更新为 `EXTRACT`。成功后回报非空
`constraints.json` 的绝对路径；不得只返回聊天中的摘要。
