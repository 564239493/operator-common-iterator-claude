#!/usr/bin/env python3
"""通用 xlsx sheet 解析器：按 sheet 名输出每行单元格文本。

用法：
  python parse_xlsx_sheet.py --xlsx <path> --sheet <name> [--out <path>]
  python parse_xlsx_sheet.py --xlsx <path> --sheets
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import zipfile
from pathlib import Path


def read_shared_strings(z: zipfile.ZipFile) -> list[str]:
    try:
        xml = z.read("xl/sharedStrings.xml").decode("utf-8", "ignore")
    except KeyError:
        return []
    parts = re.split(r"</si>", xml)
    texts: list[str] = []
    for part in parts:
        texts.append(re.sub(r"<[^>]+>", "", part).strip())
    return texts


def list_sheets(z: zipfile.ZipFile) -> list[tuple[str, str]]:
    wb = z.read("xl/workbook.xml").decode("utf-8", "ignore")
    rels = z.read("xl/_rels/workbook.xml.rels").decode("utf-8", "ignore")
    rid_to_target = {}
    for m in re.finditer(r'<Relationship\s+Id="([^"]+)"[^>]*Target="([^"]+)"', rels):
        rid_to_target[m.group(1)] = m.group(2)
    sheets = []
    for m in re.finditer(r'<sheet\s+name="([^"]+)"\s+sheetId="\d+"\s+(?:state="[^"]*"\s+)?r:id="([^"]+)"', wb):
        name, rid = m.group(1), m.group(2)
        target = rid_to_target.get(rid, "")
        sheets.append((name, target))
    return sheets


def parse_sheet(z: zipfile.ZipFile, target: str, ss: list[str]) -> list[list[str]]:
    name = target.lstrip("/")
    if not name.startswith("xl/"):
        name = f"xl/{name}"
    xml = z.read(name).decode("utf-8", "ignore")
    rows_data: list[list[str]] = []
    rows = re.split(r"<row ", xml)[1:]
    for row in rows:
        cells = re.findall(r'<c\b[^>]*>', row)
        if not cells:
            continue
        max_col_idx = 0
        parsed = {}
        cell_frags = re.findall(r'<c\b[^>]*>(?:<v>[^<]*</v>)?(?:<is><t>[^<]*</t></is>)?</c>|<c\b[^>]*/>', row)
        for frag in cell_frags:
            m_ref = re.search(r'r="([A-Z]+)(\d+)"', frag)
            if not m_ref:
                continue
            col, rnum = m_ref.group(1), m_ref.group(2)
            col_idx = 0
            for ch in col:
                col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
            col_idx -= 1
            is_shared = 't="s"' in frag
            is_inline = 't="inlineStr"' in frag
            m_v = re.search(r'<v>([^<]*)</v>', frag)
            m_is = re.search(r'<is><t>([^<]*)</t></is>', frag)
            if is_inline and m_is:
                txt = m_is.group(1)
            elif is_shared and m_v:
                idx = int(m_v.group(1))
                txt = ss[idx] if idx < len(ss) else ""
            elif m_v:
                txt = m_v.group(1)
            else:
                txt = ""
            if txt and "&" in txt:
                txt = html.unescape(txt)
            parsed[col_idx] = txt
            max_col_idx = max(max_col_idx, col_idx)
        line = [parsed.get(i, "") for i in range(max_col_idx + 1)]
        rows_data.append(line)
    return rows_data


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xlsx", required=True)
    p.add_argument("--sheet", default=None)
    p.add_argument("--sheets", action="store_true", help="仅列出 sheet 名")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    xlsx = Path(args.xlsx)
    if not xlsx.is_file():
        print(json.dumps({"ok": False, "error": f"文件不存在: {xlsx}"}), ensure_ascii=False)
        return 2
    z = zipfile.ZipFile(xlsx)
    sheets = list_sheets(z)

    if args.sheets or args.sheet is None:
        names = [s[0] for s in sheets]
        print(json.dumps({"ok": True, "sheets": names}, ensure_ascii=False, indent=2))
        return 0

    target = None
    for name, tgt in sheets:
        if name == args.sheet:
            target = tgt
            break
    if target is None:
        print(json.dumps({"ok": False, "error": f"sheet 不存在: {args.sheet}", "sheets": [s[0] for s in sheets]}, ensure_ascii=False))
        return 2

    ss = read_shared_strings(z)
    rows = parse_sheet(z, target, ss)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".json":
            out.write_text(json.dumps({"sheet": args.sheet, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            lines = []
            for r in rows:
                lines.append("\t".join(r))
            out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"written: {out}")
    else:
        for r in rows:
            print("\t".join(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())