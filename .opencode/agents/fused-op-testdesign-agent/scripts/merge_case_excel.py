#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用例产物合并工具（fused-op-testdesign-agent 专用）。

将各设计场景产出的用例文件（CSV / XLSX）合并为一个多页签 Excel，
第一个页签固定为「汇总」，记录各页签来源与用例数。

用法:
  python merge_case_excel.py --output 合并.xlsx \
      [--meta key=value ...] \
      [--csv-tab LABEL PATH ...] \
      [--xlsx-tab LABEL PATH [SHEET] ...] \
      [--missing skip|error] [--max-rows N]

页签规则:
  - CSV 来源: utf-8-sig 优先读取，一个文件一个页签，自动加表头样式
  - XLSX 来源: 给定 SHEET 只合并该页签；省略 SHEET 则合并全部页签（LABEL 作前缀）
  - 保留来源 xlsx 单元格的填充色/字体颜色/加粗（异常用例红色高亮、基准行绿色等）
  - 页签名自动清洗非法字符，超过 31 字符截断，重名自动加后缀
  - 单页签超过 --max-rows 行自动分页签（_2/_3...），不丢弃任何用例
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

MAX_SHEET_NAME = 31
EXCEL_MAX_ROWS = 1048576
HEADER_FILL = PatternFill(start_color="FF4472C4", end_color="FF4472C4", fill_type="solid")
HEADER_FONT = Font(name="微软雅黑", bold=True, color="FFFFFFFF")
BODY_FONT = Font(name="微软雅黑")
INVALID_SHEET_CHARS = str.maketrans({c: "-" for c in "\\/:*?[]"})


def _stdout_utf8():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def read_csv_rows(path):
    """读取 CSV（utf-8-sig → utf-8 → gb18030），返回 list[list[str]]。"""
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                return [row for row in csv.reader(f)]
        except UnicodeDecodeError as e:
            last_err = e
            continue
    raise ValueError("CSV 解码失败: {} ({})".format(path, last_err))


def read_xlsx_sheet(path, sheet_name):
    """读取 xlsx 指定页签，返回 (rows, styles)。styles: {(r,c): fill_rgb/font_color/bold}"""
    wb = load_workbook(path, data_only=True)
    if sheet_name not in wb.sheetnames:
        raise ValueError("页签 {} 不存在于 {}（现有页签: {}）".format(
            sheet_name, path, ", ".join(wb.sheetnames)))
    ws = wb[sheet_name]
    rows = []
    styles = {}
    for r, row in enumerate(ws.iter_rows(), start=1):
        vals = []
        for c, cell in enumerate(row, start=1):
            vals.append("" if cell.value is None else cell.value)
            st = {}
            fill = cell.fill
            if fill is not None and fill.patternType == "solid":
                rgb = getattr(getattr(fill, "start_color", None), "rgb", None)
                if isinstance(rgb, str) and rgb not in ("00000000", "FFFFFFFF"):
                    st["fill"] = rgb
            font = cell.font
            if font is not None:
                if font.bold:
                    st["bold"] = True
                fc = getattr(font, "color", None)
                rgb = getattr(fc, "rgb", None) if fc is not None else None
                if isinstance(rgb, str) and rgb not in ("FF000000",):
                    st["font_color"] = rgb
            if st:
                styles[(r, c)] = st
        rows.append(vals)
    wb.close()
    return rows, styles


class SheetWriter:
    """管理页签名唯一性与写入。"""

    def __init__(self, wb):
        self.wb = wb
        self.used = set()

    def unique_name(self, label):
        name = str(label).translate(INVALID_SHEET_CHARS).strip() or "Sheet"
        name = name[:MAX_SHEET_NAME]
        base, idx, candidate = name, 1, name
        while candidate.lower() in self.used:
            suffix = "_{}".format(idx)
            candidate = base[:MAX_SHEET_NAME - len(suffix)] + suffix
            idx += 1
        self.used.add(candidate.lower())
        return candidate

    def write_sheet(self, label, rows, styles=None, style_header=True):
        """写入一个逻辑页签（自动处理行数分页）。返回 (实际页签名列表, 数据行数)。"""
        if not rows:
            name = self.unique_name(label)
            ws = self.wb.create_sheet(name)
            ws.append(["(空)"])
            return [name], 0

        max_data_rows = EXCEL_MAX_ROWS - 1  # 减去表头
        chunks = []
        total = len(rows) - 1  # 数据行数（首行为表头）
        if total <= max_data_rows:
            chunks.append((label, rows))
        else:
            header, data = rows[0], rows[1:]
            part = 1
            i = 0
            while i < len(data):
                take = data[i:i + max_data_rows]
                cname = "{}_{}".format(label, part) if part > 1 else label
                chunks.append((cname, [header] + take))
                i += max_data_rows
                part += 1

        written, data_count = [], 0
        for cname, chunk in chunks:
            name = self.unique_name(cname)
            ws = self.wb.create_sheet(name)
            for r, row in enumerate(chunk, start=1):
                ws.append(row)
                for c in range(1, len(row) + 1):
                    cell = ws.cell(row=r, column=c)
                    cell.font = BODY_FONT
                    if r == 1 and style_header:
                        cell.fill = HEADER_FILL
                        cell.font = HEADER_FONT
                        cell.alignment = Alignment(horizontal="center", vertical="center")
                    elif styles:
                        st = styles.get((r, c))
                        if st:
                            if "fill" in st:
                                cell.fill = PatternFill(start_color=st["fill"],
                                                        end_color=st["fill"],
                                                        fill_type="solid")
                            fkw = {"bold": st.get("bold", False)}
                            if "font_color" in st:
                                fkw["color"] = st["font_color"]
                            cell.font = Font(name="微软雅黑", **fkw)
            # 列宽（按内容长度粗略自适应，中文按2倍宽计）
            widths = {}
            for row in chunk:
                for c, v in enumerate(row, start=1):
                    if v is None:
                        continue
                    w = sum(2 if ord(ch) > 127 else 1 for ch in str(v)[:60])
                    widths[c] = min(max(widths.get(c, 8), w, 8), 60)
            for c, w in widths.items():
                ws.column_dimensions[get_column_letter(c)].width = w
            ws.freeze_panes = "A2"
            written.append(name)
            data_count += len(chunk) - 1
        return written, data_count


def main():
    _stdout_utf8()
    ap = argparse.ArgumentParser(description="用例产物合并：CSV/XLSX → 多页签 Excel")
    ap.add_argument("--output", required=True, help="输出 xlsx 路径")
    ap.add_argument("--meta", action="append", default=[],
                    metavar="KEY=VALUE", help="汇总页元信息，可多次")
    ap.add_argument("--csv-tab", nargs=2, action="append", default=[],
                    metavar=("LABEL", "PATH"), help="CSV 来源页签，可多次")
    ap.add_argument("--xlsx-tab", nargs="+", action="append", default=[],
                    metavar=("LABEL", "PATH [SHEET]"),
                    help="XLSX 来源页签，可多次；SHEET 省略时合并全部页签")
    ap.add_argument("--missing", choices=["skip", "error"], default="skip",
                    help="来源文件缺失时跳过（记录到汇总）或直接报错，默认 skip")
    ap.add_argument("--max-rows", type=int, default=EXCEL_MAX_ROWS - 1,
                    help="单页签最大数据行数，超出自动分页签")
    ap.add_argument("--no-summary", action="store_true",
                    help="不生成「汇总」页签（用例交付文件专用：只含用例页签，统计/元信息统一放覆盖度文件）")
    args = ap.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    if args.no_summary:
        wb.remove(wb.active)
        summary_ws = None
    else:
        summary_ws = wb.active
        summary_ws.title = "汇总"
    writer = SheetWriter(wb)

    meta = {"生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    for m in args.meta:
        if "=" in m:
            k, v = m.split("=", 1)
            meta[k] = v

    tab_records = []  # (页签名, 来源, 类型, 数据行数, 备注)

    def placeholder(label, path, kind, note):
        """缺失/读取失败时生成占位页签 + 汇总记录。"""
        names, _ = writer.write_sheet(label, [])
        tab_records.append((names[0], path, kind, 0, note))

    def add_csv_tab(label, path):
        p = Path(path)
        if not p.exists():
            if args.missing == "error":
                print("[FAIL] 文件缺失: {}".format(path), file=sys.stderr)
                return False
            placeholder(label, path, "csv", "文件缺失，已跳过")
            return True
        try:
            rows = read_csv_rows(path)
            names, count = writer.write_sheet(label, rows, style_header=True)
            note = "分页签" if len(names) > 1 else ""
            tab_records.append((names[0], path, "csv", count, note))
            for extra in names[1:]:
                tab_records.append((extra, path, "csv(续)", "", "续页签"))
            return True
        except Exception as e:  # noqa: BLE001
            if args.missing == "error":
                print("[FAIL] CSV 读取失败 {}: {}".format(path, e), file=sys.stderr)
                return False
            placeholder(label, path, "csv", "读取失败: {}".format(e))
            return True

    def add_xlsx_tab(label, path, sheet=None):
        p = Path(path)
        if not p.exists():
            if args.missing == "error":
                print("[FAIL] 文件缺失: {}".format(path), file=sys.stderr)
                return False
            placeholder(label, path, "xlsx", "文件缺失，已跳过")
            return True
        try:
            wb_src = load_workbook(path, read_only=True)
            sheet_names = [sheet] if sheet else list(wb_src.sheetnames)
            wb_src.close()
            for sn in sheet_names:
                rows, styles = read_xlsx_sheet(path, sn)
                sub_label = label if sheet else "{}_{}".format(label, sn)
                names, count = writer.write_sheet(sub_label, rows,
                                                  styles=styles, style_header=False)
                note = "分页签" if len(names) > 1 else ""
                tab_records.append((names[0], "{}#{}".format(path, sn), "xlsx",
                                    count, note))
            return True
        except Exception as e:  # noqa: BLE001
            if args.missing == "error":
                print("[FAIL] XLSX 读取失败 {}: {}".format(path, e), file=sys.stderr)
                return False
            placeholder(label, path, "xlsx", "读取失败: {}".format(e))
            return True

    ok = True
    for label, path in args.csv_tab:
        ok = add_csv_tab(label, path) and ok
    for spec in args.xlsx_tab:
        label, path = spec[0], spec[1]
        sheet = spec[2] if len(spec) >= 3 else None
        ok = add_xlsx_tab(label, path, sheet) and ok

    # ---- 汇总页 ----
    total = 0
    if summary_ws is not None:
        summary_ws.append(["{} 测试设计用例汇总".format(meta.get("operator", ""))])
        summary_ws["A1"].font = Font(name="微软雅黑", bold=True, size=14)
        summary_ws.append([])
        for k, v in meta.items():
            summary_ws.append(["{}: {}".format(k, v)])
            summary_ws.cell(row=summary_ws.max_row, column=1).font = BODY_FONT
        summary_ws.append([])
        header_row = summary_ws.max_row + 1
        summary_ws.append(["页签", "来源", "类型", "用例数", "备注"])
        for c in range(1, 6):
            cell = summary_ws.cell(row=header_row, column=c)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for rec in tab_records:
            summary_ws.append(list(rec))
            if isinstance(rec[3], int):
                total += rec[3]
        summary_ws.append(["总计", "", "", total, ""])
        for c in range(1, 6):
            cell = summary_ws.cell(row=summary_ws.max_row, column=c)
            cell.font = Font(name="微软雅黑", bold=True)
        for col, w in zip("ABCDE", (24, 70, 10, 10, 40)):
            summary_ws.column_dimensions[col].width = w
    else:
        total = sum(r[3] for r in tab_records if isinstance(r[3], int))

    wb.save(str(out))
    print("[OK] 输出: {}".format(out))
    print("[OK] 页签: {}{}".format(
        "" if args.no_summary else "汇总 + ", ", ".join(r[0] for r in tab_records)))
    print("[OK] 总用例数: {}".format(total))
    if not ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
