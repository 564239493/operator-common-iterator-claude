---
name: review-fa-case-coverage
description: 判读 FA 融合算子用例体检结论（fa_case_review/summary.md 的主要缺口/风险），判断是否合理并给出 dim_axes 或用例的最小修复动作。用于 GENERATE 之后对 dim_axes 命中的 FA 融合算子做闭环检查。
---

# FA 用例体检结论判读

## 何时使用

主协调器在 **GENERATE 完成、EXECUTE 之前**，对「命中 `dim_axes.json` 且属于 FA 融合家族
（fia_family / qfa_family / smla_family）」的算子运行：

```bash
python scripts/fa_case_review.py --run-dir <run-dir> [--iter N]
```

脚本产出 `<iter>/fa_case_review/{summary.md, findings.json, coverage_report.xlsx, raw_cases.xlsx,
apply_manifest.json}` 后，由本技能判读结论并落决策。

## 输入

- `<iter>/fa_case_review/summary.md`：人读结论（「主要缺口 / 风险」）
- `<iter>/fa_case_review/findings.json`：结构化 finding（type/axis/evidence/proposed_target）
- `<iter>/fa_case_review/apply_manifest.json`：算子、profile、选中场景、用例源、用例数
- `run_state.json`：`operator_doc`、`scene.selection`
- `<iter>/constraints.json`
- `agent/generators/configs/dim_axes.json`（选中 profile/scene 的 `axes`/`layouts`/`asserts`）
- 算子文档快照 `run_state.operator_doc`

## 步骤

1. 读 `apply_manifest.json` 与 `summary.md`，确认 `applies=true`、`scenes`、`n_cases`。
2. 逐条读 `findings.json.findings`，按下方判据给 `reasonable` 与 `action`。
3. 用 write 工具写 `<iter>/fa_case_review/fa_case_review_decision.json`，再 read 回读。
4. 返回 `overall` 与每条 finding 的判读摘要 + 决策文件绝对路径。

## 判据（关键）

先问一句：**这条结论在当前场景/用例规模下是否真实、值得修？** 不合理就 `reasonable=false` + `action=skip`。

| finding.type | 判合理的条件 | action | patch |
|---|---|---|---|
| `axis_typical_missing` | 缺失典型值属于该场景 `axis.typical`；且用例数足以按 `scheduled` 采样覆盖更多典型（缺失数 ≪ 用例数），属采样漏洞 | `cases` | `{"axis":X,"missing_typical":[...]}` |
| `axis_segment_missing` | 缺失区间在场景 `ranges` 内且文档/规格允许该量级；例如长序列段 `[131073,1048576]` 未覆盖 | `cases`（补采样）或 `dim_axes`（若域过大/硬件不可达） | `{"axis":X,"missing_segments":[...]}` |
| `axis_out_of_domain` | 先核对取值来源：若确为文档支持的合法业务值而 dim_axes 未声明 → 合理，补域；若是轴映射/派生量误读（如把 `Q_S` 当 `Q_Smax`）→ 不合理 | `dim_axes` 或 `skip` | `{"axis":X,"observed":[...]}` |
| `layout_missing` | 缺失布局组合由 dim_axes `layouts` 声明、文档支持；但若 `n_cases < 场景数×布局数` 属容量不足 → `skip` 或补采样 | `cases` | `{"missing_layouts":[...]}` |
| `layout_unexpected` | 出现 dim_axes 未声明的布局且文档不支持 → 合理（应为域外），需收窄；若文档支持 → 补 dim_axes | `dim_axes` | `{"unexpected_layouts":[...]}` |
| `max_seqlen_unset` | 算子规格要求 `max_seqlen_q/kv` 必传且正确（见 operator_specs/文档），却全为 -1 | `cases` | `null` |
| `dtype_mismatch` | q/k/v dtype 与文档一致性要求冲突 | `cases` | `null` |
| `seq_relation`（info） | 仅观测 | `skip` | — |

### 场景/N/A 过滤

- 只判**选中场景**内的缺口。未选中场景（如只选 prefill 时的 decode）不是缺口 → `skip`。
- dim_axes `asserts` 已排除的结构性组合（如 `Q_S<=KV_S`、`G<=16`）不判缺口。
- `out_of_domain` 若来自派生/辅助量（`Q_S_slack`/`KV_S_gap`/`*_g16`/`Bn` 等）→ 脚本已过滤；若仍出现需人工确认语义。

## 输出 schema（必须）

```json
{
  "operator": "torchapi_quant_flash_attn",
  "iter": 1,
  "applies": true,
  "overall": "fix",
  "findings": [
    {"id": "F01", "reasonable": true, "action": "cases",
     "reason": "B 典型 28/35/63 在 scheduled 采样遗漏，用例数 100 足以覆盖",
     "patch": {"axis": "B", "missing_typical": [28, 35, 63]}},
    {"id": "F04", "reasonable": false, "action": "skip",
     "reason": "Q_Smax=17/52 实为 Q_S 实际值被误当 Q_Smax，dim_axes 无需改", "patch": null}
  ]
}
```

- `overall`：至少一条 `reasonable=true` 且 action 非 skip → `fix`；全部 skip → `skip`；部分 → `partial`。
- 不得编造文档中没有的取值；`dim_axes` 只提“并入/补充”，不提删除或改表达式。

## 下游

主协调器随后运行：

```bash
python scripts/apply_fa_case_fix.py --run-dir <run-dir> [--iter N] [--apply-dim-axes]
```

- `action=cases` → 写 `case_supplement_request.json`（不直接改用例，供下轮定向补采样）。
- `action=dim_axes` → 写 `fa_dim_axes_patch.json`；仅当 `--apply-dim-axes` 时才把证据值并入
  `axis.typical`（先备份 `dim_axes.json`）。
