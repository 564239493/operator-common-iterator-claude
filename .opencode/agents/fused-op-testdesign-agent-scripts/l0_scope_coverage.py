#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""l0_scope_coverage.py — L0 用例在 operator_scope + 新特性放行值上的覆盖统计（2026-12）

统计 L0 raw_cases 中：
  - L0 总用例数
  - operator_scope 内（factors 全部命中）
  - 新特性放行（命中 new_feature_allowlist，且其余因子仍在 factors 内）
  - operator_scope 外（越界）
并可把结果写入覆盖度报告：
  - 新增/替换页签 `L0_scope_覆盖统计`
  - 追加「说明」页字段：L0_operator_scope_覆盖用例数 / L0_新特性放行用例数 / L0_越界用例数

用法：
  python l0_scope_coverage.py --scope operator_scope.json \
      --l0-raw L0_{op}_22_raw_cases.xlsx --l0-raw L0_{op}_33_raw_cases.xlsx \
      --report coverage_report_{op}.xlsx --write

退出码：0=无越界；1=存在越界；2=输入错误。
"""
import argparse
import json
import os
import sys

try:
    from openpyxl import load_workbook, Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
except ImportError:
    print('[FAIL] 缺少 openpyxl')
    sys.exit(2)

ALIASES = {
    'D': ['QK_D', 'D', 'head_dim'],
    'QK_D': ['QK_D', 'D'],
    'V_D': ['V_D', 'head_dim_v'],
    'G': ['G', 'GQA', 'group'],
}
HDR_FILL = PatternFill('solid', fgColor='FF4F81BD')
HDR_FONT = Font(name='微软雅黑', bold=True, color='FFFFFFFF')


def norm(v):
    if v is None:
        return ''
    s = str(v).strip()
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return s


def read_rows(path):
    if str(path).lower().endswith(('.xlsx', '.xlsm')):
        wb = load_workbook(path, read_only=True, data_only=True)
        out = []
        for ws in wb.worksheets:
            it = ws.iter_rows(values_only=True)
            try:
                hdr = list(next(it))
            except StopIteration:
                continue
            ix = {str(h).strip(): i for i, h in enumerate(hdr) if h is not None}
            for r in it:
                if r is not None:
                    out.append((ws.title, ix, r))
        wb.close()
        return out
    import csv
    with open(path, encoding='utf-8-sig', newline='') as f:
        rd = list(csv.reader(f))
    if not rd:
        return []
    ix = {str(h).strip(): i for i, h in enumerate(rd[0])}
    return [('csv', ix, r) for r in rd[1:]]


def get_value(ix, row, factor, colmap):
    col = colmap.get(factor)
    if col and col in ix:
        i = ix[col]
        return row[i] if i < len(row) else None
    for cand in [factor] + ALIASES.get(factor, []):
        if cand in ix:
            i = ix[cand]
            return row[i] if i < len(row) else None
    if factor == 'G' and 'Q_N' in ix and 'KV_N' in ix:
        try:
            qn = float(row[ix['Q_N']]); kn = float(row[ix['KV_N']])
            return qn / kn if kn else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    return None


def in_enum(val, allowed):
    return norm(val) in {norm(x) for x in allowed}


def in_range(val, spec):
    nv = norm(val)
    if nv in {str(x) for x in (spec.get('intervals') or [])}:
        return True
    try:
        f = float(nv)
    except ValueError:
        return False
    return any(float(r[0]) <= f <= float(r[1]) for r in (spec.get('ranges') or []))


def check_factor(factor, spec, val):
    typ = (spec.get('type') or 'enum').lower()
    return in_enum(val, spec.get('allowed') or []) if typ == 'enum' else in_range(val, spec)


def interval_label(val, spec):
    nv = norm(val)
    for name, rg in (spec.get('interval_bounds') or {}).items():
        try:
            f = float(nv)
        except ValueError:
            if nv == name:
                return name
            continue
        if float(rg[0]) <= f <= float(rg[1]):
            return name
    return nv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scope', required=True)
    ap.add_argument('--l0-raw', action='append', required=True)
    ap.add_argument('--report', default=None)
    ap.add_argument('--write', action='store_true')
    ap.add_argument('--column-map', default=None)
    args = ap.parse_args()

    if not os.path.isfile(args.scope):
        print('[FAIL] scope 文件不存在: %s' % args.scope); return 2
    scope = json.load(open(args.scope, encoding='utf-8'))
    factors = scope.get('factors') or {}
    allow = scope.get('new_feature_allowlist') or {}
    colmap = {}
    if args.column_map and os.path.isfile(args.column_map):
        colmap = json.load(open(args.column_map, encoding='utf-8'))

    total = in_scope = allow_rows = out_scope = 0
    per = {}  # factor -> {value_label: {'count':n,'kind':...}}
    details = []
    for path in args.l0_raw:
        for sheet, ix, row in read_rows(path):
            name = ''
            for cand in ('testcase_name', 'name', 'case_name'):
                if cand in ix:
                    name = row[ix[cand]]
                    break
            if not str(name).strip():
                continue
            total += 1
            used_allow = False
            violated = []
            for factor, spec in factors.items():
                val = get_value(ix, row, factor, colmap)
                if val is None or str(val).strip() == '':
                    continue
                ok = check_factor(factor, spec, val)
                if not ok and factor in allow and in_enum(val, allow[factor]):
                    ok = True
                    used_allow = True
                if not ok:
                    violated.append((factor, str(val)))
                # per-value statistics
                typ = (spec.get('type') or 'enum').lower()
                if typ == 'enum':
                    label = norm(val)
                    kind = '新特性' if (factor in allow and in_enum(val, allow[factor])) else 'operator_spec'
                else:
                    label = interval_label(val, spec)
                    kind = 'operator_spec'
                d = per.setdefault(factor, {})
                rec = d.setdefault(label, {'count': 0, 'kind': kind})
                rec['count'] += 1
            if violated:
                out_scope += 1
                if len(details) < 100:
                    details.append({'case': str(name), 'violations': violated})
            else:
                if used_allow:
                    allow_rows += 1
                else:
                    in_scope += 1

    allowed_total = total - out_scope
    print('[l0_scope_coverage] L0 total=%d | operator_scope内=%d | 新特性放行=%d | 允许域合计=%d | 越界=%d' %
          (total, in_scope, allow_rows, allowed_total, out_scope))
    for d in details[:10]:
        print('  - %s: %s' % (d['case'], d['violations']))

    if args.report and args.write:
        wb = load_workbook(args.report)
        sn = 'L0_scope_覆盖统计'
        if sn in wb.sheetnames:
            del wb[sn]
        ws = wb.create_sheet(sn)
        ws.append(['L0 用例 operator_scope + 新特性 覆盖统计'])
        ws['A1'].font = Font(name='微软雅黑', bold=True, size=13)
        ws.append([])
        ws.append(['指标', '值'])
        for c in range(1, 3):
            cell = ws.cell(row=3, column=c); cell.fill = HDR_FILL; cell.font = HDR_FONT
        for k, v in [('L0 总用例数', total), ('operator_scope 内用例数', in_scope),
                     ('新特性放行用例数', allow_rows),
                     ('允许域合计(operator_scope+新特性)', allowed_total),
                     ('允许域覆盖率', '%.2f%%' % (100.0 * allowed_total / total if total else 0)),
                     ('operator_scope 外用例数', out_scope)]:
            ws.append([k, v])
        ws.append([])
        ws.append(['因子', '取值/区间', '取值来源', 'L0 用例数', '占 L0 比例'])
        hr = ws.max_row
        for c in range(1, 6):
            cell = ws.cell(row=hr, column=c); cell.fill = HDR_FILL; cell.font = HDR_FONT
        for factor in factors:
            for label, rec in sorted(per.get(factor, {}).items(), key=lambda x: -x[1]['count']):
                ws.append([factor, label, rec['kind'], rec['count'],
                           '%.2f%%' % (100.0 * rec['count'] / total if total else 0)])
        for col, w in zip('ABCDE', (32, 24, 16, 12, 12)):
            ws.column_dimensions[col].width = w
        ws2 = wb['说明'] if '说明' in wb.sheetnames else wb.create_sheet('说明')
        existing = {str(ws2.cell(row=r, column=1).value).strip() for r in range(1, ws2.max_row + 1)}
        for k, v in [('L0_operator_scope_覆盖用例数', in_scope),
                     ('L0_新特性放行用例数', allow_rows),
                     ('L0_允许域覆盖用例数', allowed_total),
                     ('L0_越界用例数', out_scope),
                     ('L0_scope覆盖统计页签', sn)]:
            if k not in existing:
                ws2.append([k, v])
        wb.save(args.report)
        print('[OK] 已写入报告: %s -> %s' % (args.report, sn))

    return 1 if out_scope else 0


if __name__ == '__main__':
    sys.exit(main())
