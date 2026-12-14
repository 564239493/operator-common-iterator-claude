#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_coverage_matrix.py — 覆盖度矩阵"最新统计"门禁核验（fused-op-testdesign-agent Phase 4/5/10）

覆盖度报告按 **L0 / L1 分别统计**，两个矩阵页签承载：
  覆盖度矩阵_L0 / 覆盖度矩阵_L1 / 按维度汇总_L0 / 按维度汇总_L1 / 说明

硬校验（任一失败 → exit 1）：
  C1  报告存在，含 L0/L1 两套矩阵+按维度汇总 与「说明」页签
  C2  评估输入（functional_all_cases.xlsx，可含 L0/L1 多页签）可读且有用例行
  C3  评估输入行数 == Σ raw_cases 行数（仅提供 --raw 时执行）
  C4  评估输入与 raw_cases 用例名多重集一致（仅提供 --raw 时执行）
  C5  说明页含：用例数合计、评估轮次、0格统计_L0、0格统计_L1（总数/强制豁免/结构性/应补）
  C6  说明.用例数合计 == 评估输入总行数；若给出一级用例数，还要与分页签行数一致
  C7  两矩阵0格数之和 == 说明两级0格总数之和，且每级 豁免+结构性+应补 == 该级总数
  C8  两矩阵每个0格均有红/黄底纹之一（红=应补未补，黄=豁免/结构性不可达）
  C9  红色0格总数 == 说明两级应补之和

收敛判定（已执行的硬校验全过时）：
  红色0格数 == 0 → exit 0（通过，无应补缺口）
  红色0格数 > 0 → exit 2（与说明一致但存在已记录剩余缺口，须在 Phase 6 如实汇报）

用法：
  python verify_coverage_matrix.py \
      --report  coverage_report_{op}.xlsx \
      --raw L0_{op}_22_raw_cases.xlsx --raw L0_{op}_33_raw_cases.xlsx \
      --raw L1_{op}_22_raw_cases.xlsx --raw L1_{op}_33_raw_cases.xlsx \
      --eval-input {op}_functional_all_cases.xlsx

  说明：--raw 支持 .xlsx（功能 raw_cases 唯一交付格式）与 .csv（历史用例），按扩展名自适应。
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter
from datetime import datetime

try:
    import openpyxl
except ImportError:
    print("[FAIL] 缺少 openpyxl，请先: pip install openpyxl")
    sys.exit(1)

NAME_HEADERS = ("testcase_name", "test_name", "case_name", "casename", "name")
RED_RGB_TOKENS = ("FF0000", "C00000")
YELLOW_RGB_TOKENS = ("FFF2CC", "FFFF00")
LEVELS = ("L0", "L1")
REQUIRED_SHEETS = tuple([f"覆盖度矩阵_{lv}" for lv in LEVELS] +
                        [f"按维度汇总_{lv}" for lv in LEVELS] + ["说明"])


class Checker:
    def __init__(self):
        self.fails = []
        self.passes = []

    def ok(self, cid, msg):
        self.passes.append((cid, msg))
        print("[%s] PASS %s" % (cid, msg))

    def fail(self, cid, msg):
        self.fails.append((cid, msg))
        print("[%s] FAIL %s" % (cid, msg))

    def done(self, cid, cond, ok_msg, fail_msg):
        if cond:
            self.ok(cid, ok_msg)
        else:
            self.fail(cid, fail_msg)


def classify_fill(cell):
    f = cell.fill
    if f is None or f.patternType != "solid":
        return "none"
    rgb = str(getattr(f.start_color, "rgb", "") or "").upper()
    if any(t in rgb for t in RED_RGB_TOKENS):
        return "red"
    if any(t in rgb for t in YELLOW_RGB_TOKENS):
        return "yellow"
    return "other"


def find_name_col(headers):
    for i, h in enumerate(headers):
        if str(h).strip().lower() in NAME_HEADERS:
            return i, str(h).strip()
    return 0, str(headers[0]).strip() if headers else "?"


def read_csv_names(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.reader(fh) if any(x.strip() for x in r)]
    if len(rows) < 1:
        return [], "?"
    idx, colname = find_name_col(rows[0])
    names = [r[idx].strip() for r in rows[1:] if len(r) > idx and r[idx].strip()]
    return names, colname


def read_xlsx_names_flat(path):
    """读取 raw_cases xlsx（任意页签数）的用例名列，返回 (names, colname)。"""
    wb = openpyxl.load_workbook(path, data_only=True)
    names, colname = [], "?"
    for ws in wb.worksheets:
        headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        if not headers:
            continue
        idx, cn = find_name_col(headers)
        if colname == "?":
            colname = cn
        for r in range(2, ws.max_row + 1):
            v = ws.cell(row=r, column=idx + 1).value
            if v is not None and str(v).strip():
                names.append(str(v).strip())
    return names, colname


def read_raw_names(path):
    """读取 raw_cases 用例名（xlsx / csv 自适应），返回 (names, colname)。"""
    if str(path).lower().endswith((".xlsx", ".xlsm")):
        return read_xlsx_names_flat(path)
    return read_csv_names(path)


def read_xlsx_names(path):
    """读取评估输入所有页签；返回 (names_all, per_level{lv: names}, per_sheet{sheet: n})"""
    wb = openpyxl.load_workbook(path, data_only=True)
    names, per_level, per_sheet = [], {lv: [] for lv in LEVELS}, {}
    for ws in wb.worksheets:
        headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
        idx, _ = find_name_col(headers)
        sheet_names = []
        for r in range(2, ws.max_row + 1):
            v = ws.cell(row=r, column=idx + 1).value
            if v is not None and str(v).strip():
                sheet_names.append(str(v).strip())
        per_sheet[ws.title] = len(sheet_names)
        names.extend(sheet_names)
        up = ws.title.upper()
        for lv in LEVELS:
            if lv in up:
                per_level[lv].extend(sheet_names)
    return names, per_level, per_sheet


def parse_info_sheet(ws):
    """说明页（A=key,B=value）：用例数合计 / 评估轮次 / 0格统计_L0/_L1 -> 四元组"""
    info = {"round": None, "cases": None, "levels": {}, "raw": {}}
    for r in range(1, ws.max_row + 1):
        k = ws.cell(row=r, column=1).value
        v = ws.cell(row=r, column=2).value
        if k is None or v is None:
            continue
        k, v = str(k).strip(), str(v).strip()
        info["raw"][k] = v
        if info["cases"] is None and ("用例数合计" in k or k == "用例数"):
            m = re.search(r"\d+", v)
            if m:
                info["cases"] = int(m.group())
        if info["round"] is None and ("轮次" in k or "round" in k.lower()):
            info["round"] = v
        m = re.search(r"总数\s*[=＝]\s*(\d+)\D*强制豁免\s*[=＝]\s*(\d+)\D*结构性\s*[=＝]\s*(\d+)\D*应补\s*[=＝]\s*(\d+)", v)
        if m:
            for lv in LEVELS:
                if k.endswith(lv) or ("_%s" % lv) in k:
                    info["levels"].setdefault(lv, tuple(int(m.group(i)) for i in (1, 2, 3, 4)))
        if k in ("用例数_L0", "用例数_L1"):
            info["raw"][k] = v
    return info


def scan_matrix(ws):
    header = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
    last = ws.max_column
    if last >= 2 and header[last - 1] is not None and "总计" in str(header[last - 1]):
        scen_cols = list(range(2, last))
    else:
        scen_cols = list(range(2, last + 1))
    scenarios = {c: str(header[c - 1]).strip() for c in scen_cols}
    zero_cells, section, sections, totals_row = [], None, 0, None
    for r in range(2, ws.max_row + 1):
        label = ws.cell(row=r, column=1).value
        if label is None:
            continue
        label = str(label).strip()
        vals = {c: ws.cell(row=r, column=c).value for c in scen_cols}
        if "总计" in label:
            totals_row = {scenarios[c]: vals[c] for c in scen_cols if isinstance(vals[c], (int, float))}
            continue
        if all(v is None or str(v).strip() == "" for v in vals.values()):
            sections += 1
            section = label
            continue
        for c in scen_cols:
            v = vals[c]
            if v is not None and str(v).strip() == "0":
                zero_cells.append({"section": section, "label": label,
                                   "scenario": scenarios[c],
                                   "fill": classify_fill(ws.cell(row=r, column=c)), "row": r})
    return zero_cells, sections, totals_row


def main():
    ap = argparse.ArgumentParser(description="覆盖度矩阵最新统计门禁核验（L0/L1 双矩阵）")
    ap.add_argument("--report", required=True)
    ap.add_argument("--raw", action="append", default=None,
                    help="raw_cases 文件（xlsx/csv 自适应；L0_22/L1_22/L1_33[/L1_22_decode]，可重复）；仅覆盖度评估模式可省略")
    ap.add_argument("--eval-input", required=True)
    args = ap.parse_args()

    print("=" * 64)
    print("覆盖度矩阵最新统计核验（L0/L1 分矩阵）")
    print("  report    : %s" % args.report)
    for p in (args.raw or []):
        print("  raw       : %s" % p)
    print("  eval-input: %s" % args.eval_input)
    print("=" * 64)
    ck = Checker()

    if not os.path.isfile(args.report):
        ck.fail("C1", "报告不存在: %s" % args.report)
        print("\n结果: FAIL（exit 1）")
        sys.exit(1)
    wb = openpyxl.load_workbook(args.report)
    missing = [s for s in REQUIRED_SHEETS if s not in wb.sheetnames]
    ck.done("C1", not missing,
            "报告页签齐全: %s" % "/".join(REQUIRED_SHEETS),
            "报告缺页签: %s（实际: %s）" % (missing, wb.sheetnames))

    zeros, info = {lv: [] for lv in LEVELS}, None
    if not missing:
        for lv in LEVELS:
            z, _, _ = scan_matrix(wb[f"覆盖度矩阵_{lv}"])
            zeros[lv] = z
        info = parse_info_sheet(wb["说明"])

    raw_names_all, raw_detail = [], []
    for p in (args.raw or []):
        if not os.path.isfile(p):
            ck.fail("C2", "raw_cases 不存在: %s" % p)
            continue
        names, colname = read_raw_names(p)
        raw_names_all.extend(names)
        raw_detail.append((os.path.basename(p), len(names), colname))
    if raw_detail:
        print("[INFO] raw_cases: " + "; ".join("%s=%d行(name列=%s)" % (b, n, c) for b, n, c in raw_detail))

    eval_names, per_level, per_sheet = [], {}, {}
    if os.path.isfile(args.eval_input):
        eval_names, per_level, per_sheet = read_xlsx_names(args.eval_input)
        ck.done("C2", len(eval_names) > 0,
                "评估输入可读: %d 行用例（页签 %s）" % (len(eval_names), per_sheet),
                "评估输入无用例行: %s" % args.eval_input)
        if args.raw:
            ck.done("C3", len(eval_names) == len(raw_names_all),
                    "行数一致: 评估输入 %d == Σraw_cases %d" % (len(eval_names), len(raw_names_all)),
                    "行数不一致: 评估输入 %d != Σraw_cases %d" % (len(eval_names), len(raw_names_all)))
            ce, cr = Counter(eval_names), Counter(raw_names_all)
            only_raw, only_eval = cr - ce, ce - cr
            ck.done("C4", not only_raw and not only_eval,
                    "用例名多重集一致（%d 个名字）" % len(cr),
                    "用例名不一致: 仅raw=%d%s 仅eval=%d%s" % (
                        sum(only_raw.values()), list(only_raw)[:5],
                        sum(only_eval.values()), list(only_eval)[:5]))
        else:
            print("[INFO] 未传入 --raw（仅覆盖度评估模式），跳过 C3/C4")
    else:
        ck.fail("C2", "评估输入不存在: %s" % args.eval_input)

    if info is not None:
        c5 = all(info[k] is not None for k in ("cases", "round")) and all(lv in info["levels"] for lv in LEVELS)
        ck.done("C5", c5,
                "说明页字段齐全: 用例数合计=%s 轮次=%s 0格(L0/L1)=%s/%s" % (
                    info["cases"], info["round"], info["levels"].get("L0"), info["levels"].get("L1")),
                "说明页缺字段: 用例数合计=%s 轮次=%s levels=%s（需含 用例数合计/评估轮次/"
                "0格统计_L0(总数=N，强制豁免=N，结构性=N，应补=N)/0格统计_L1）" % (
                    info["cases"], info["round"], info["levels"]))

        if info["cases"] is not None and eval_names:
            ck.done("C6", info["cases"] == len(eval_names),
                    "说明.用例数合计 %d == 评估输入行数 %d" % (info["cases"], len(eval_names)),
                    "说明.用例数合计 %d != 评估输入行数 %d" % (info["cases"], len(eval_names)))
            m6 = re.search(r"\d+", str(info["raw"].get("用例数_L0", "")))
            m6b = re.search(r"\d+", str(info["raw"].get("用例数_L1", "")))
            if m6 and m6b and per_level.get("L0") is not None:
                ck.done("C6b", int(m6.group()) == len(per_level["L0"]) and int(m6b.group()) == len(per_level["L1"]),
                        "说明.用例数 L0/L1 = %s/%s 与评估输入分页签一致" % (m6.group(), m6b.group()),
                        "说明.用例数 与评估输入分页签不一致: 说明 %s/%s vs 实际 %d/%d" % (
                            m6.group(), m6b.group(), len(per_level["L0"]), len(per_level["L1"])))

        lv_ok, detail = True, []
        for lv in LEVELS:
            lv_info = info["levels"].get(lv)
            if lv_info is None:
                lv_ok = False
                detail.append("%s 缺统计" % lv)
                continue
            total, exempt, structural, gap = lv_info
            cond = (len(zeros[lv]) == total and exempt + structural + gap == total)
            if not cond:
                lv_ok = False
                detail.append("%s 矩阵0格=%d 说明总数=%d 豁免%d+结构性%d+应补%d" % (
                    lv, len(zeros[lv]), total, exempt, structural, gap))
        ck.done("C7", lv_ok,
                "0格统计互证: L0 %d / L1 %d 均与说明一致" % (len(zeros["L0"]), len(zeros["L1"])),
                "0格统计不互证: " + "; ".join(detail))

        all_zero = zeros["L0"] + zeros["L1"]
        unclassified = [z for z in all_zero if z["fill"] in ("none", "other")]
        ck.done("C8", not unclassified,
                "全部 %d 个0格均有红/黄底纹分类" % len(all_zero),
                "有 %d 个0格无红/黄底纹（如 %s）" % (
                    len(unclassified),
                    ["%s§%s×%s(%s)" % (z["section"], z["label"], z["scenario"], z["fill"])
                     for z in unclassified[:5]]))

        reds = [z for z in all_zero if z["fill"] == "red"]
        gap_sum = sum(v[3] for v in info["levels"].values()) if info["levels"] else None
        if gap_sum is not None:
            ck.done("C9", len(reds) == gap_sum,
                    "红色0格 %d == 说明.应补合计 %d" % (len(reds), gap_sum),
                    "红色0格 %d != 说明.应补合计 %d" % (len(reds), gap_sum))
    else:
        for cid in ("C5", "C6", "C7", "C8", "C9"):
            ck.fail(cid, "说明页不可用，跳过%s" % cid)

    sup_cnt = sum(1 for n in raw_names_all if "_sup_" in n)
    print("[INFO] 补充用例(_sup_): raw_cases 中共 %d 条" % sup_cnt)
    if os.path.isfile(args.report) and os.path.isfile(args.eval_input):
        mt_report = os.path.getmtime(args.report)
        mt_cases = max([os.path.getmtime(p) for p in (args.raw or []) if os.path.isfile(p)]
                       + [os.path.getmtime(args.eval_input)])
        flag = "OK" if mt_report >= mt_cases else "STALE(报告早于用例文件，确认是否补充后未重评)"
        print("[INFO] mtime: 报告 %s vs 用例文件最晚 %s → %s" % (
            datetime.fromtimestamp(mt_report).strftime("%m-%d %H:%M:%S"),
            datetime.fromtimestamp(mt_cases).strftime("%m-%d %H:%M:%S"), flag))

    print("-" * 64)
    if ck.fails:
        print("结果: FAIL — %d 项硬校验未过（%s）" % (len(ck.fails), ", ".join(cid for cid, _ in ck.fails)))
        for cid, msg in ck.fails:
            print("  * [%s] %s" % (cid, msg))
        print("处理: 退回评估 subagent（T_A/T_E）重新评估/修复报告后重跑本脚本（重试 1 次）")
        sys.exit(1)
    reds = [z for z in zeros["L0"] + zeros["L1"] if z["fill"] == "red"]
    if reds:
        print("结果: PASS-WITH-GAPS — 报告与最终用例集一致，但存在 %d 个已记录应补缺口:" % len(reds))
        for z in reds[:20]:
            print("  * %s§%s × %s (R%d)" % (z["section"], z["label"], z["scenario"], z["row"]))
        print("处理: 按 Phase 6 要求在汇总中如实汇报剩余缺口")
        sys.exit(2)
    print("结果: PASS — L0/L1 双矩阵均基于最终用例集（%d 例）统计，无应补缺口" % len(eval_names))
    sys.exit(0)


if __name__ == "__main__":
    main()
