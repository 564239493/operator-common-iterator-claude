#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因子表（factor_definition.csv）格式校验器 — 严格对齐 fused-op-test-design/references/factor_csv_spec.md

校验项：
  ENC    : 文件为 UTF-8 with BOM (utf-8-sig)
  HDR    : 表头严格为 9 列：因子类别,因子名称,因子取值,典型值,泛化范围,约束说明,是否参与因子交互,dtype,shape
  COL    : 每行严格 9 列（含逗号字段必须已用双引号包裹；csv 解析后列数稳定）
  CAT    : 因子类别属于规范集合
  INT    : 是否参与因子交互 ∈ {yes,no}
  CATR   : 类别级 典型值/泛化范围/dtype/shape 规则
  IVAL   : 区间因子(序列长度/B轴/GQA) 因子取值 完整性（必含规范 token；允许文档扩展）
  ITYP   : 区间因子 典型值 必须为 `区间名:值列表` 且覆盖全部区间 token
  R2     : 存在 QK_D 与 V_D 时必须存在 D_equal_len，取值 ⊆ {等长,不等长}；含"不等长"则 QK_D 必须含 192
  R3     : block_size 因子取值 必须为字面量 "block_size"
  TOK    : 标准 token 规范（区间 lessN、B BlessN、GQA Gless/Gmore；layout 大写集合）
  SRC    : 维度(no)因子 约束说明 须标注"典型值来源"
  NEW    : 新特性放行值存在性（--profile qfa_mxfp8：mask_mode 含 4；QK_D/V_D 含 512）
  BAD    : 禁止合成/复合因子名 branch/seq/heads

用法：
  python validate_factor_definition.py --input <csv 或 目录> [--profile qfa_mxfp8|generic]
退出码：0=PASS, 1=FAIL
"""
import argparse, csv, io, os, re, sys

HEADER = ['因子类别','因子名称','因子取值','典型值','泛化范围','约束说明','是否参与因子交互','dtype','shape']
CATEGORIES = {'数据类型','维度','维度关系','序列长度区间','B轴长度区间','GQA区间','实际序列等长','属性','可选Tensor','输出Tensor','可选输出Tensor','必选Tensor'}
NON_TENSOR_CATS = {'数据类型','维度','维度关系','序列长度区间','B轴长度区间','GQA区间','实际序列等长'}
TENSOR_CATS = {'可选Tensor','输出Tensor','可选输出Tensor','必选Tensor'}
FORBIDDEN_NAMES = {'branch','seq','heads'}

SEQ_REQUIRED = {'less16','less1024','less4096','less8192','less16K','less64K','less128K'}
SEQ_ALLOWED_EXTRA = {'less256K','less512K','less1M'}
B_REQUIRED = {'Bless16','Bless32','Bless128','Bless256'}
B_ALLOWED_EXTRA = {'Bless512'}
GQA_GENERIC = {'Gless16','Gmore16'}
LAYOUT_TOKENS = {'TND','BSND','BNSD','NTD','N2TGD','BN2SGD','PA_BBND','PA_BNBD','PA_NZ','PA_NZ'.replace('_','_')}

RE_SEQ = re.compile(r'^less\d+[KM]?$')
RE_B = re.compile(r'^Bless\d+$')
RE_GQA = re.compile(r'^G(less|more)\d+$')

class Checker:
    def __init__(self, path, profile):
        self.path = path
        self.profile = profile
        self.errors = []
        self.warnings = []
    def err(self, c, m): self.errors.append(f'[{c}] {m}')
    def warn(self, c, m): self.warnings.append(f'[{c}] {m}')

    def load(self):
        # ENC
        raw = open(self.path, 'rb').read()
        if not raw.startswith(b'\xef\xbb\xbf'):
            self.err('ENC', '缺少 UTF-8 BOM（须用 utf-8-sig 写入）')
        text = raw.decode('utf-8-sig')
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            self.err('HDR', '空文件'); return None
        # HDR
        if rows[0] != HEADER:
            self.err('HDR', f'表头不匹配规范 9 列。实际={rows[0]}')
        # COL
        for i, r in enumerate(rows):
            if len(r) != len(HEADER):
                self.err('COL', f'第{i+1}行 {len(r)} 列（应为 {len(HEADER)} 列）：{r[:4]}...')
        return rows

    def check_row(self, r):
        if len(r) != len(HEADER):
            return
        cat, name, vals, typ, rng, cons, inter, dtype, shape = [x.strip() for x in r]
        if cat not in CATEGORIES:
            self.err('CAT', f'{name}: 非法因子类别 {cat!r}')
        if inter not in ('yes','no'):
            self.err('INT', f'{name}: 是否参与因子交互 必须 yes/no，实际 {inter!r}')
        if name in FORBIDDEN_NAMES:
            self.err('BAD', f'禁止的合成/复合因子名 {name!r}')

        # dtype/shape 类别规则
        if cat in NON_TENSOR_CATS:
            if dtype != 'N/A': self.err('CATR', f'{name}: 类别 {cat} 的 dtype 应为 N/A，实际 {dtype!r}')
            if shape != 'N/A': self.err('CATR', f'{name}: 类别 {cat} 的 shape 应为 N/A，实际 {shape!r}')
        elif cat in TENSOR_CATS:
            if dtype == 'N/A': self.err('CATR', f'{name}: Tensor 类别 {cat} 的 dtype 不能为 N/A')
            if shape == 'N/A': self.err('CATR', f'{name}: Tensor 类别 {cat} 的 shape 不能为 N/A')
        elif cat == '属性':
            if dtype == 'N/A': self.err('CATR', f'{name}: 属性 dtype 不能为 N/A')
            if shape != 'N/A': self.err('CATR', f'{name}: 属性 shape 应为 N/A，实际 {shape!r}')

        # R3
        if name == 'block_size' and vals != 'block_size':
            self.err('R3', f'block_size 因子取值必须为字面量 "block_size"，实际 {vals!r}')

        # R2 / D_equal_len
        if name == 'D_equal_len':
            toks = set(t.strip() for t in vals.split(','))
            if not toks <= {'等长','不等长'}:
                self.err('R2', f'D_equal_len 取值须 ⊆ {{等长,不等长}}，实际 {vals!r}')

        # 区间因子
        if cat == '序列长度区间':
            self._check_interval(name, vals, typ, SEQ_REQUIRED, SEQ_ALLOWED_EXTRA, RE_SEQ)
        elif cat == 'B轴长度区间':
            self._check_interval(name, vals, typ, B_REQUIRED, B_ALLOWED_EXTRA, RE_B)
        elif cat == 'GQA区间':
            if self.profile == 'qfa_mxfp8':
                req, extra = {'Gless16'}, {'Gmore16'}
            else:
                req, extra = set(GQA_GENERIC), set()
            self._check_interval(name, vals, typ, req, extra, RE_GQA, gqa=True)

        # layout token 规范
        if name in ('layout_q','layout_q_descale','layout_kv','layout_out'):
            for t in vals.split(','):
                t = t.strip()
                if t and t not in LAYOUT_TOKENS:
                    self.err('TOK', f'{name}: 非法/非大写 layout token {t!r}')

        # 典型值规则
        if cat in ('序列长度区间','B轴长度区间','GQA区间'):
            pass  # handled in _check_interval
        elif inter == 'yes':
            # yes 普通枚举/属性/关系/等长 → 典型值 N/A（维度/block 除外）
            if cat in ('维度',):
                pass
            elif typ != 'N/A' and cat not in ('数据类型',):
                self.err('CATR', f'{name}: yes 普通枚举/属性 典型值应为 N/A，实际 {typ!r}')
        elif inter == 'no':
            if cat == '维度':
                if not typ or typ == 'N/A':
                    if name != 'block_size':
                        self.err('CATR', f'{name}: 维度(no) 典型值应为 参考区间因子 或具体值，实际 {typ!r}')
                if '典型值来源' not in cons:
                    self.err('SRC', f'{name}: 维度(no) 约束说明未标注"典型值来源"')

        # 泛化范围 N/A 规则（yes 普通枚举/属性/关系/等长 → N/A）
        if inter == 'yes' and cat in ('属性','维度关系','实际序列等长','数据类型'):
            if rng != 'N/A':
                self.err('CATR', f'{name}: yes 属性/关系/等长/数据类型 泛化范围应为 N/A，实际 {rng!r}')

    def _check_interval(self, name, vals, typ, required, allowed_extra, regex, gqa=False):
        toks = [t.strip() for t in vals.split(',') if t.strip()]
        tset = set(toks)
        missing = required - tset
        if missing:
            self.err('IVAL', f'{name}: 因子取值 缺少必含区间 {sorted(missing)}')
        extra = tset - required - allowed_extra
        if extra:
            self.err('IVAL', f'{name}: 因子取值 含非规范区间 {sorted(extra)}（仅允许规范+文档扩展 {sorted(allowed_extra)}）')
        for t in toks:
            if not regex.match(t):
                self.err('TOK', f'{name}: 非法区间 token {t!r}')
        # 典型值须覆盖全部区间 token（区间名:）
        for t in tset:
            if (t + ':') not in typ:
                self.err('ITYP', f'{name}: 典型值缺少区间 {t!r} 的 `{t}:值列表` 映射')

    def cross_checks(self, rowmap):
        # R2 存在 QK_D/V_D 必须有 D_equal_len
        if 'QK_D' in rowmap and 'V_D' in rowmap:
            if 'D_equal_len' not in rowmap:
                self.err('R2', '存在 QK_D/V_D 但缺少 D_equal_len 因子')
            else:
                dvals = set(t.strip() for t in rowmap['D_equal_len'][2].split(','))
                if '不等长' in dvals:
                    qkd = set(t.strip() for t in rowmap['QK_D'][2].split(','))
                    if '192' not in qkd:
                        self.err('R2', 'D_equal_len 含"不等长"但 QK_D 未含 192')
        # NEW
        if self.profile == 'qfa_mxfp8':
            for nm in ('mask_mode',):
                if nm in rowmap and '4' not in [t.strip() for t in rowmap[nm][2].split(',')]:
                    self.err('NEW', f'{nm}: 新特性缺少取值 4')
            for nm in ('QK_D','V_D'):
                if nm in rowmap and '512' not in [t.strip() for t in rowmap[nm][2].split(',')]:
                    self.err('NEW', f'{nm}: 新特性缺少取值 512')

def validate(path, profile):
    c = Checker(path, profile)
    rows = c.load()
    if rows is None:
        return c
    rowmap = {}
    # skip header; handle possible multi-line but our csv is 1 row each
    for i, r in enumerate(rows[1:], start=2):
        c.check_row(r)
        if len(r) == len(HEADER):
            rowmap[r[1].strip()] = r
    c.cross_checks(rowmap)
    return c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True, help='factor_definition.csv 或包含该文件的目录')
    ap.add_argument('--profile', default='qfa_mxfp8', choices=['qfa_mxfp8','generic'])
    args = ap.parse_args()
    targets = []
    if os.path.isdir(args.input):
        for f in sorted(os.listdir(args.input)):
            if f.endswith('factor_definition.csv'):
                targets.append(os.path.join(args.input, f))
    else:
        targets = [args.input]
    if not targets:
        print('[FAIL] 未找到 factor_definition.csv'); sys.exit(1)
    total_err = 0
    for t in targets:
        c = validate(t, args.profile)
        status = 'PASS' if not c.errors else 'FAIL'
        print(f'==== {status}  {t}  (errors={len(c.errors)}, warnings={len(c.warnings)}) ====')
        for w in c.warnings: print('  [WARN]', w)
        for e in c.errors: print('  ', e)
        total_err += len(c.errors)
    sys.exit(0 if total_err == 0 else 1)

if __name__ == '__main__':
    main()
