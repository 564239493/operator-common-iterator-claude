#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""operator_scope_guard.py — L0 用例 operator_scope 硬约束校验（2026-12）

用途：当 `l0_source=operator_specs` 时，校验 L0 raw_cases 每一行的因子值都落在
`operator_scope.json.factors` 范围内；`new_feature_allowlist` 中的「因子→值」放行。

用法：
    python operator_scope_guard.py --scope operator_scope.json \
        --raw L0_{op}_22_raw_cases.xlsx --raw L0_{op}_33_raw_cases.xlsx \
        [--column-map colmap.json] [--report scope_report.json]

scope JSON 结构：
{
  "operator": "quant_flash_attn",
  "l0_source": "operator_specs",
  "factors": {
    "mask_mode": {"type": "enum", "allowed": ["0", "3"]},
    "QK_D":      {"type": "enum", "allowed": [64, 72, 128, 192, 256]},
    "B":         {"type": "range", "ranges": [[1, 256]]},
    "Q_S":       {"type": "range", "ranges": [[1, 1048576]],
                  "intervals": ["less16", "less1024"]},
    "G":         {"type": "range", "ranges": [[1, 16]]}
  },
  "new_feature_allowlist": {"mask_mode": ["4"], "QK_D": [512]}
}

退出码：0=全部在范围内（含放行）；1=存在越界；2=输入/配置错误。
"""
import argparse
import csv
import json
import os
import sys

try:
    from openpyxl import load_workbook
except ImportError:
    print('[FAIL] 缺少 openpyxl，请先安装')
    sys.exit(2)

ALIASES = {
    'D': ['QK_D', 'D', 'head_dim'],
    'QK_D': ['QK_D', 'D'],
    'V_D': ['V_D', 'head_dim_v'],
    'G': ['G', 'GQA', 'group'],
}


def norm(v):
    if v is None:
        return ''
    s = str(v).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
        return str(f)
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
                if r is None:
                    continue
                out.append((ws.title, ix, r))
        wb.close()
        return out
    rows = []
    with open(path, encoding='utf-8-sig', newline='') as f:
        rd = list(csv.reader(f))
    if not rd:
        return rows
    ix = {str(h).strip(): i for i, h in enumerate(rd[0])}
    for r in rd[1:]:
        rows.append(('csv', ix, r))
    return rows


def get_value(ix, row, factor, colmap, rowdict):
    col = colmap.get(factor)
    if col and col in ix:
        i = ix[col]
        return row[i] if i < len(row) else None
    for cand in [factor] + ALIASES.get(factor, []):
        if cand in ix:
            i = ix[cand]
            return row[i] if i < len(row) else None
    if factor == 'G' and 'Q_N' in ix and 'KV_N' in ix:
        qn = row[ix['Q_N']] if ix['Q_N'] < len(row) else None
        kn = row[ix['KV_N']] if ix['KV_N'] < len(row) else None
        try:
            return float(qn) / float(kn) if float(kn) else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    return None


def in_enum(val, allowed):
    nv = norm(val)
    return nv in {norm(x) for x in allowed}


def in_range(val, spec):
    nv = norm(val)
    intervals = spec.get('intervals') or []
    if nv in {str(x) for x in intervals}:
        return True
    try:
        f = float(nv)
    except ValueError:
        return False
    for rg in spec.get('ranges') or []:
        if len(rg) == 2 and float(rg[0]) <= f <= float(rg[1]):
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description='L0 operator_scope 硬约束校验')
    ap.add_argument('--scope', required=True)
    ap.add_argument('--raw', action='append', required=True)
    ap.add_argument('--column-map', default=None)
    ap.add_argument('--report', default=None)
    args = ap.parse_args()

    if not os.path.isfile(args.scope):
        print('[FAIL] scope 文件不存在: %s' % args.scope)
        return 2
    with open(args.scope, encoding='utf-8') as f:
        scope = json.load(f)
    factors = scope.get('factors') or {}
    allow = scope.get('new_feature_allowlist') or {}
    colmap = {}
    if args.column_map and os.path.isfile(args.column_map):
        with open(args.column_map, encoding='utf-8') as f:
            colmap = json.load(f)

    violations = []
    checked = 0
    for path in args.raw:
        if not os.path.isfile(path):
            print('[FAIL] raw 文件不存在: %s' % path)
            return 2
        for sheet, ix, row in read_rows(path):
            name = ''
            for cand in ('testcase_name', 'name', 'case_name'):
                if cand in ix:
                    i = ix[cand]
                    name = row[i] if i < len(row) else ''
                    break
            if not str(name).strip():
                continue
            checked += 1
            for factor, spec in factors.items():
                val = get_value(ix, row, factor, colmap, row)
                if val is None or str(val).strip() == '':
                    continue
                if factor in allow and in_enum(val, allow[factor]):
                    continue
                typ = (spec.get('type') or 'enum').lower()
                ok = in_enum(val, spec.get('allowed') or []) if typ == 'enum' else in_range(val, spec)
                if not ok:
                    violations.append({
                        'file': os.path.basename(path), 'sheet': sheet,
                        'case': str(name), 'factor': factor,
                        'value': str(val), 'type': typ,
                    })
    result = {'checked_rows': checked, 'violations': len(violations),
              'details': violations[:200]}
    if args.report:
        with open(args.report, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    print('[operator_scope_guard] rows=%d factors=%d violations=%d' %
          (checked, len(factors), len(violations)))
    if violations:
        for v in violations[:20]:
            print('  - %s#%s %s: %s=%s 不在 scope 内' %
                  (v['file'], v['sheet'], v['case'], v['factor'], v['value']))
        print('[FAIL] 存在 scope 越界，禁止产出 L0 用例')
        return 1
    print('[PASS] 全部 L0 行在 operator_scope 范围内（含新增特性放行）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
