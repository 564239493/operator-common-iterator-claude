#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fused-op-coverage-evaluation 生成脚本模板（区间统计版）
输入: 算子接口文档 .md (主代理读取维度/场景) + 全量用例集 .xlsx
输出: coverage_report_{op}.xlsx
  Sheet「覆盖度矩阵」: A列=评估维度(区间行), 第1行=场景(quant_mode), 中间=用例数
  Sheet「按维度汇总」 / Sheet「说明」

用法: 主代理按算子的列结构/区间边界调整配置后运行。
"""
import os, sys
from collections import OrderedDict, defaultdict
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

# ===== 配置区（按算子调整） =====
XLSX_PATH = sys.argv[1] if len(sys.argv) > 1 else r'<全量用例集.xlsx>'
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else r'<输出目录>/coverage_report.xlsx'
OP_NAME = os.path.basename(XLSX_PATH).replace('.xlsx', '')

SCENE_COLS = ['quant_mode']               # 主场景列（报告第1行）
DIM_COLS = ['B', 'Q_S', 'KV_S', 'Q_N', 'KV_N', 'D']   # 数值维度（按区间）

# 区间定义：dim -> [(label, (lo_exclusive, hi_inclusive)), ...]  (0/空值落入第一档)
# ⚠️ B/QS/KVS 区间边界必须与 fa-test-design 的区间定义对齐(Bless16/Bless32/Bless64/Bless128/Bless256/Bless65536)
#    确保覆盖度统计的档位划分与用例生成的因子区间一致, 避免跨skill区间错位。
DIM_INTERVALS = {
    'B':   [(f'Bless16', (0, 16)), (f'Bless32', (16, 32)), (f'Bless64', (32, 64)),
            (f'Bless128', (64, 128)), (f'Bless256', (128, 256)), (f'Bless65536', (256, float('inf')))],
    'Q_S': [(f'less16', (0, 16)), (f'less1024', (16, 1024)), (f'less4096', (1024, 4096)),
            (f'less8192', (4096, 8192)), (f'less16K', (8192, 16384)), (f'less32K', (16384, 32768)),
            (f'less64K', (32768, 65536)), (f'less128K', (65536, 131072))],
    'KV_S': [(f'less16', (0, 16)), (f'less1024', (16, 1024)), (f'less4096', (1024, 4096)),
             (f'less8192', (4096, 8192)), (f'less16K', (8192, 16384)), (f'less32K', (16384, 32768)),
             (f'less64K', (32768, 65536)), (f'less128K', (65536, 131072))],
    'Q_N': [(f'0<QN<={32}', (0, 32)), (f'32<QN<={64}', (32, 64)), (f'64<QN<={128}', (64, 128)),
            (f'128<QN<={256}', (128, 256)), ('QN>256', (256, float('inf')))],
    'KV_N': [(f'0<KVN<={32}', (0, 32)), (f'32<KVN<={64}', (32, 64)), (f'64<KVN<={128}', (64, 128)),
             (f'128<KVN<={256}', (128, 256)), ('KVN>256', (256, float('inf')))],
    'D':   [(f'0<D<={64}', (0, 64)), (f'64<D<={128}', (64, 128)), (f'128<D<={256}', (128, 256)),
            (f'256<D<={512}', (256, 512)), ('D>512', (512, float('inf')))],
}
# 派生/枚举统计维度 -> (类型, 来源列)
EXTRA_DIMS = {
    'G':        ('ratio', ('Q_N', 'KV_N')),            # G=QN/KVN 数值，按区间
    'PA':       ('pa',    ('layout_kv', 'layout_k')),   # noPA/enablePA
    'sparsemode': ('enum', ('mask_mode',)),              # 0/1/2/3
}
G_INTERVALS = [('G=1', (1, 1)), ('1<G<=16', (1, 16)), ('16<G<=32', (16, 32)), ('32<G<=64', (32, 64))]
PA_LAYOUT_COLS = ['layout_kv', 'layout_k']
SPARSE_MASK_COLS = {'mask_mode': {0: '0', 1: '1', 2: '2', 3: '3'}}
LAYOUT_COMBOS = []   # 运行期自动收集实际出现的 {layout_q}_{layout_kv} 组合; 也可预填期望组合
LAYOUT_Q_COLS = ['layout_q', 'q_layout']
LAYOUT_K_COLS = ['layout_kv', 'layout_k', 'k_layout']
SHOW_LAYOUT = True

# ===== 读取 =====
wb_in = load_workbook(XLSX_PATH, data_only=True)
ws_in = wb_in.active
header = [c.value for c in ws_in[1]]
def col_idx(name):
    return header.index(name) if name in header else None
def cellval(r, name):
    i = col_idx(name)
    return ws_in.cell(row=r, column=i + 1).value if i is not None else None
mark_col = 'testcase_name' if 'testcase_name' in header else header[0]
# ⚠️ 仅评估 L0 和 L1 功能用例, 排除 L2/异常/特殊值/key-feature 等非功能用例
#    覆盖度评估针对功能用例的组合覆盖, 异常用例由 exception-keyfeature skill 专门评估
def is_l0l1_case(r):
    """判断是否为L0/L1功能用例: testcase_name含L0或L1标记"""
    nm = str(cellval(r, mark_col) or '')
    nm_upper = nm.upper()
    return '_L0_' in nm_upper or '_L1_' in nm_upper or nm_upper.endswith('_L0') or nm_upper.endswith('_L1')
rows = [r for r in range(2, ws_in.max_row + 1)
        if cellval(r, mark_col) is not None and is_l0l1_case(r)]
print(f'[覆盖度评估] 仅评估L0/L1功能用例, 共 {len(rows)} 条 (已排除L2/异常/特殊值/key-feature用例)')

# 场景
# ★ 多级场景规则(区分 QS/KV_S 时开启):
#   MULTI_LEVEL=True  → 一级 Decode(QS<=16)/Prefill(QS>16), 二级仅按量化模式资料名称
#   MULTI_LEVEL=False → 单级, 直接按 SCENE_COLS[0] 场景列
# ⚠️ 优先识别上游场景列: 当 fa-test-design 启用 L1 场景拆分时, raw_cases 可能含
#    'scene'/'case_type' 列(值为 decode/prefill), 应优先读取该列确定场景,
#    仅当无场景列时才按 Q_S 推断(DECODE_QS_LIMIT). 这保证覆盖度统计场景与
#    用例生成场景定义一致, 避免推断偏差.
MULTI_LEVEL = False
QS_COL = 'Q_S'                       # 一级场景用 QS 列
DECODE_QS_LIMIT = 16                 # QS<=limit -> Decode, 否则 Prefill
SCENE_TYPE_COL = 'scene'             # 上游场景列名(可选): decode/prefill; 兼容 'case_type'
SCENE_TYPE_ALIASES = ('scene', 'case_type')
# 量化模式: quant_mode 数字 -> 资料名称(以接口文档为准), 主代理按算子填充
QUANT_MODE_NAME = {1: 'FLOAT8_e4m3fn', 2: 'INT8', 3: 'MXFP8', 4: 'HIFLOAT8', 5: 'MXFP4'}
# 注意: 稀疏/掩码模式不作为场景维度(仅保留为 sparsemode 统计维度行)

# 检测上游是否提供场景列
scene_type_col = next((c for c in SCENE_TYPE_ALIASES if col_idx(c) is not None), None)

def derive_scene(row_idx):
    """确定用例场景: 优先读取上游场景列, 无则按 Q_S 推断"""
    if scene_type_col is not None:
        sv = cellval(row_idx, scene_type_col)
        if sv is not None and str(sv).strip():
            return str(sv).strip().capitalize()  # decode->Decode, prefill->Prefill
    if MULTI_LEVEL:
        qs = num(cellval(row_idx, QS_COL))
        return 'Decode' if (qs is not None and qs <= DECODE_QS_LIMIT) else 'Prefill'
    return None

scenes = []
seen = set()
for r in rows:
    lvl1 = derive_scene(r)
    if MULTI_LEVEL or lvl1 is not None:
        if lvl1 is None:
            lvl1 = 'Decode' if (num(cellval(r, QS_COL)) is not None and num(cellval(r, QS_COL)) <= DECODE_QS_LIMIT) else 'Prefill'
        qm = num(cellval(r, SCENE_COLS[0]))
        qname = QUANT_MODE_NAME.get(int(qm), f'quant{qm}') if qm is not None and float(qm)==int(qm) else ('非量化' if qm is None else f'quant{qm}')
        label = f'{lvl1}_{qname}'
    else:
        v = cellval(r, SCENE_COLS[0])
        label = v if v is not None else '默认'
    if label not in seen:
        seen.add(label); scenes.append(label)

def num(v):
    try: return float(v)
    except Exception: return None

def pick_interval(intervals, value):
    """返回区间label; value空/0 -> 第一档"""
    x = num(value)
    if x is None:
        return intervals[0][0]
    for label, (lo, hi) in intervals:
        if lo < x <= hi:
            return label
    return intervals[0][0]

# matrix[维度][区间][场景] -> count
mat = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

for r in rows:
    # 场景归属(与 scene 提取一致)
    if MULTI_LEVEL:
        qs = num(cellval(r, QS_COL))
        lvl1 = 'Decode' if (qs is not None and qs <= DECODE_QS_LIMIT) else 'Prefill'
        qm = num(cellval(r, SCENE_COLS[0]))
        qname = QUANT_MODE_NAME.get(int(qm), f'quant{qm}') if qm is not None and float(qm)==int(qm) else ('非量化' if qm is None else f'quant{qm}')
        sv = f'{lvl1}_{qname}'
    else:
        sv = cellval(r, SCENE_COLS[0]); sv = sv if sv is not None else '默认'
    # 数值维度
    for dc in DIM_COLS:
        inter = DIM_INTERVALS.get(dc)
        if not inter: continue
        iv = pick_interval(inter, cellval(r, dc))
        mat[dc][iv][sv] += 1
    # G
    qn = num(cellval(r, 'Q_N')); kn = num(cellval(r, 'KV_N'))
    if qn is not None and kn and kn != 0 and qn % kn == 0:
        g = int(qn // kn)
        iv = pick_interval(G_INTERVALS, g)
        mat['G'][iv][sv] += 1
    # PA
    pa = 'noPA'
    for c in PA_LAYOUT_COLS:
        lv = cellval(r, c)
        if lv and 'PA' in str(lv).upper():
            pa = 'enablePA'; break
    mat['PA'][pa][sv] += 1
    # sparsemode
    sm = '0'
    for mc, mp in SPARSE_MASK_COLS.items():
        mv = cellval(r, mc)
        if mv is not None:
            sm = mp.get(int(mv), str(mv)); break
    mat['sparsemode'][sm][sv] += 1
    # layout组合 {layout_q}_{layout_kv}
    LAYOUT_Q_COLS = ['layout_q', 'q_layout']
    LAYOUT_K_COLS = ['layout_kv', 'layout_k', 'k_layout']
    lq = None; lk = None
    for c in LAYOUT_Q_COLS:
        v = cellval(r, c)
        if v: lq = str(v); break
    for c in LAYOUT_K_COLS:
        v = cellval(r, c)
        if v: lk = str(v); break
    if lq and lk:
        combo = f'{lq}_{lk}'
        mat['layout'][combo][sv] += 1
        if combo not in LAYOUT_COMBOS:
            LAYOUT_COMBOS.append(combo)

# ===== 输出（美化版）=====
# 美化样式定义（标准参见 report-format-template.md §5）
FONT_NAME = '微软雅黑'                                  # 全表字体
HEADER_FILL = PatternFill('solid', fgColor='4472C4')   # 表头: 蓝色
DIM_FILL    = PatternFill('solid', fgColor='D9D9D9')   # 维度名: 浅灰
TOTAL_FILL  = PatternFill('solid', fgColor='C6EFCE')   # 总计: 浅绿
ZERO_FILL   = PatternFill('solid', fgColor='FF0000')   # 0值单元格: 红色
HEADER_FONT = Font(name=FONT_NAME, bold=True, color='FFFFFF')          # 表头: 白字加粗
BOLD = Font(name=FONT_NAME, bold=True)
NORMAL = Font(name=FONT_NAME)
thin = Side(style='thin', color='BFBFBF')
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
CENTER = Alignment(horizontal='center', vertical='center')
LEFT = Alignment(horizontal='left', vertical='center')
from openpyxl.utils import get_column_letter

def style_cell(c, font=NORMAL, fill=None, align=CENTER, border=True):
    c.font = font
    if fill: c.fill = fill
    c.alignment = align
    if border: c.border = BORDER

wb = Workbook()
ws = wb.active; ws.title = '覆盖度矩阵'
ws.cell(row=1, column=1, value='评估维度')
n_scene = len(scenes)
for j, sc in enumerate(scenes, start=2):
    ws.cell(row=1, column=j, value=sc)
ws.cell(row=1, column=n_scene + 2, value='总计(列)')
# 表头样式
for j in range(1, n_scene + 3):
    style_cell(ws.cell(row=1, column=j), font=HEADER_FONT, fill=HEADER_FILL, align=CENTER)
ws.column_dimensions['A'].width = 22
for j in range(2, n_scene + 3):
    ws.column_dimensions[get_column_letter(j)].width = 16

r = 2
grand = 0
col_totals = defaultdict(int)
all_rows = []  # (dim_prefix, interval, row_sum, covered)
def emit_dim(prefix, name, intervals):
    global r
    dim_start = r
    c = ws.cell(row=r, column=1, value=prefix)
    c.font = BOLD; c.fill = DIM_FILL; c.alignment = LEFT; c.border = BORDER
    r += 1
    labels = [x[0] for x in intervals]
    for iv in labels:
        ws.cell(row=r, column=1, value=iv)
        style_cell(ws.cell(row=r, column=1), font=NORMAL, align=LEFT)
        row_sum = 0; covered = 0
        for j, sc in enumerate(scenes, start=2):
            cnt = mat[name][iv].get(sc, 0)
            cell = ws.cell(row=r, column=j, value=cnt)
            # 0值单元格红色底纹突出
            fill = ZERO_FILL if cnt == 0 else None
            style_cell(cell, font=NORMAL, fill=fill, align=CENTER)
            row_sum += cnt; col_totals[sc] += cnt
            if cnt > 0: covered += 1
        style_cell(ws.cell(row=r, column=n_scene + 2, value=row_sum), font=NORMAL, align=CENTER)
        all_rows.append((prefix, name, iv, row_sum, covered))
        r += 1
    for j in range(1, n_scene + 3):
        ws.cell(row=dim_start, column=j).border = BORDER

for dc in DIM_COLS:
    prefix = f'{dc}范围'
    emit_dim(prefix, dc, DIM_INTERVALS[dc])
emit_dim('G范围', 'G', G_INTERVALS)
emit_dim('PA', 'PA', [('noPA',), ('enablePA',)])
emit_dim('sparsemode', 'sparsemode', [(x,) for x in ['0', '1', '2', '3']])
# 新增 layout 组合评估维度（{layout_q}_{layout_kv}，运行期自动收集）
if SHOW_LAYOUT and LAYOUT_COMBOS:
    emit_dim('layout组合', 'layout', [(x,) for x in LAYOUT_COMBOS])

# 总计行（美化）
grand = sum(col_totals.values())
for j in range(1, n_scene + 3):
    c = ws.cell(row=r, column=j)
    c.fill = TOTAL_FILL; c.font = BOLD; c.alignment = CENTER; c.border = BORDER
ws.cell(row=r, column=1, value='总计(行)')
for j, sc in enumerate(scenes, start=2):
    ws.cell(row=r, column=j, value=col_totals[sc])
ws.cell(row=r, column=n_scene + 2, value=grand)
ws.freeze_panes = 'B2'

# Sheet2 按维度汇总（美化）
ws2 = wb.create_sheet('按维度汇总')
h2 = ['评估维度', '区间/取值', '用例数合计', '覆盖场景数', '覆盖率']
ws2.append(h2)
for j, hh in enumerate(h2, start=1):
    style_cell(ws2.cell(row=1, column=j), font=HEADER_FONT, fill=HEADER_FILL, align=CENTER)
total_scenes = n_scene if n_scene else 1
prev_name = None
for i, (prefix, name, iv, row_sum, covered) in enumerate(all_rows, start=2):
    disp = prefix if prefix in ('PA', 'sparsemode') else f'{name}范围'
    vals = [disp, iv, row_sum, covered, f'{covered / total_scenes * 100:.1f}%']
    for j, v in enumerate(vals, start=1):
        c = ws2.cell(row=i, column=j, value=v)
        style_cell(c, font=NORMAL, align=CENTER if j >= 3 else LEFT)
    if disp != prev_name:
        ws2.cell(row=i, column=1).fill = DIM_FILL
        prev_name = disp
ws2.column_dimensions['A'].width = 18
ws2.column_dimensions['B'].width = 24
for j, col in enumerate(['C', 'D', 'E'], start=3):
    ws2.column_dimensions[col].width = 14

# Sheet3 说明
ws3 = wb.create_sheet('说明')
info = [
    ['算子/用例集', OP_NAME],
    ['场景列', ', '.join(SCENE_COLS)],
    ['数值维度(按区间)', ', '.join(f'{d}({len(DIM_INTERVALS[d])}档)' for d in DIM_COLS)],
    ['派生统计维度', 'G/PA/sparsemode/layout组合'],
    ['区间口径', 'B/QS/KVS 严格按参考模板 report_template.xlsx 强制区间'],
    ['区间定义来源', 'report_template.xlsx / report-format-template.md'],
]
for i, row in enumerate(info, start=1):
    style_cell(ws3.cell(row=i, column=1, value=row[0]), font=BOLD, align=LEFT)
    style_cell(ws3.cell(row=i, column=2, value=row[1]), font=NORMAL, align=LEFT)
ws3.column_dimensions['A'].width = 18
ws3.column_dimensions['B'].width = 60

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
wb.save(OUT_PATH)
print('saved:', OUT_PATH)
print('scenes:', scenes)
