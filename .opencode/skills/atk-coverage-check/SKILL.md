---
name: atk-coverage-check
description: 根据 cases.json 按 ATK 用例覆盖规则 v2（21 条规则）校验用例覆盖情况，输出同目录 Markdown 报告并在控制台打印概要（PASS/GAP 条数与不满足明细）。
---

# ATK 用例覆盖规则检查

输入：`cases.json` 路径（必填）。同目录的 `constraints.json`（缺省自动使用）、
`atk_coverage_model.json`、`atk_coverage_generation.json`（有则自动使用）会被一起读入。
校验口径复用 `agent/generators/atk_coverage/measure.py`，**不修改规则计算方式**。

## 执行

```text
python scripts/atk_coverage_md_report.py --cases <cases.json路径>
```

常用可选参数：

- `--constraints <constraints.json>`：显式指定约束文件（缺省取 cases 同目录的 `constraints.json`）；
- `--n <N>`：请求的 N（缺省读同目录 `generation_summary.json` 的 `requested_per_platform`）；
- `--execution <execution_result.json>`：有执行结果时带上（规则 1 的有效用例数才准确）；
- `--output <md路径>`：Markdown 输出路径（缺省 cases 同目录的 `atk_coverage_report.md`）；
- `--strict`：有 GAP 时退出码 1（默认 0，不阻断）。

## 产物

- `<cases 同目录>/atk_coverage_report.md`：Markdown 报告，包含
  - 概要（结论、状态计数表、用例文件/约束文件/规范版本/N）；
  - 规则一览（21 条规则逐条的状态与说明）；
  - **不满足（GAP）明细**（每条规则的 `gap_detail`：哪个主体、哪个取值、实际多少 vs 允许范围）；
  - 可豁免明细、其它状态（不可达/无法验证/不适用/未实现）、健康指标（不同行占比）；
- 控制台输出检查概要：`summary` 各状态计数 + 各 GAP 规则的 `rule_id` 与第一条 `gap_detail` + md 路径。

## 读结果

- 文件末尾/概要里给出 PASS/GAP 的条数和 GAP 明细；把控制台概要原样转述给用户（至少包含
  状态计数、GAP 的规则 ID 与明细、md 报告路径）。
- 不要凭 PASS 数少就认为校验失败：UNREACHABLE / NOT_APPLICABLE / UNVERIFIABLE /
  NOT_IMPLEMENTED 都不是 GAP。
- 本 skill 只做「检查 + 报告」，**不做门禁**；GATE 阶段的检查由 `validate-run` 技能里的
  「ATK 覆盖规则 v2 检查」负责，只记 warnings、不阻断。
- dtype 名按含义比较（声明里的 `FLOAT16` 与用例里的 `fp16` 是同一个值），所以看起来像
  写法不一致的 GAP 行并不是 GAP。
- 规则 2 和规则 3 只豁免输出张量，输入张量一律照判。
- 退出码 2（输入或规范错误）和 3（内部错误）表示检查本身没跑成，不是 GAP。
