#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FA 融合算子用例体检（GENERATE 之后、EXECUTE 之前）。

职责（确定性，不调用 LLM）：
  1. 判定算子是否被 dim_axes.json 命中，且属于 FA 融合算子家族
     （fia_family / qfa_family / smla_family，或算子/场景名含 attention|flash|mla）。
  2. 把本轮生成的用例（优先 cases_ttk.csv，回退 cases.json）转成 raw_case 表。
  3. 以 dim_axes 选中场景的轴 typical/segments 与 layouts 作为 L0 覆盖域，
     统计逐轴典型值/区间/布局覆盖，以及若干通用风险（dtype 不一致、
     max_seqlen 未传、softmax_scale 常量、QS/KVS 关系等）。
  4. 输出到 <iter>/fa_case_review/：
       raw_cases.xlsx / raw_cases.csv
       coverage_report.xlsx
       findings.json      # 结构化缺口/风险（含 proposed_target: dim_axes|cases|skip）
       summary.md         # 「主要缺口 / 风险」供 fa-case-reviewer 判读
       apply_manifest.json# 体检元信息（是否 FA、profile、scene、源文件）

不修改 dim_axes.json 或用例；修复由 apply_fa_case_fix.py 依据 reviewer 决策执行。

用法:
  python scripts/fa_case_review.py --run-dir runs/<id> [--iter 1]
退出码: 0=完成（无论是否有缺口）；2=输入/环境错误。
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.generators.operator_param_models.dim_axes import (  # noqa: E402
    load_dim_axes,
)

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
except ImportError:  # pragma: no cover
    Workbook = None  # type: ignore

DEFAULT_DIM_AXES = ROOT / "agent" / "generators" / "configs" / "dim_axes.json"
FA_PROFILE_IDS = {"fia_family", "qfa_family", "smla_family"}
FA_NAME_RE = re.compile(r"(attention|flash_?attn|flash_?mla|quant_flash|mla)", re.I)

SEQ_AXIS_CANDIDATES = {
    "Q_S": ["Q_S", "S", "S1", "Q_Smax"],
    "KV_S": ["KV_S", "S_k", "S2", "KV_Smax"],
}
KV_DTYPE_SHORT = {
    "float8_e4m3fn": "FP8e4m3", "hifloat8": "hifloat8",
    "bfloat16": "BF16", "float16": "FP16", "float32": "FP32",
    "float8_e8m0": "FP8e8m0",
}
QN_AXES = ["Q_N", "N", "q_n"]
KVN_AXES = ["KV_N", "N_k", "kv_n", "k_n"]
D_AXES = ["D", "D_v", "head_dim"]
BS_AXES = ["Bs", "block_size"]
B_AXES = ["B", "batch", "batch_size"]

# 只统计业务轴；派生/辅助轴（Q_S_slack、KV_S_gap、*_g16、Bn、Q_T…）不参与覆盖判定，
# 它们没有独立业务语义、且其“典型值”是采样内部旋钮，直接比较会制造噪声。
BUSINESS_AXES = {
    "B", "S", "S_k", "S1", "S2", "Q_S", "Q_Smax", "KV_S", "KV_Smax",
    "N", "N_k", "Q_N", "KV_N", "G", "D", "D_v", "D_k", "Bs", "block_size",
    "T", "T_k", "topK", "topk", "sparse_count", "cmp_ratio",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _type_value(param: dict) -> str:
    t = param.get("type")
    if isinstance(t, dict):
        t = t.get("value")
    return str(t or "")


def _is_tensor(param: dict) -> bool:
    defs = [param]
    defs.extend(v for v in param.values() if isinstance(v, dict))
    return any("tensor" in _type_value(d).lower() for d in defs)


def _ordered_params(constraints: dict) -> tuple[list[str], list[str]]:
    inputs = constraints.get("inputs") or {}
    tensor_names, attr_names = [], []
    for name, param in inputs.items():
        if not isinstance(param, dict):
            continue
        if _is_tensor(param):
            tensor_names.append(name)
        else:
            attr_names.append(name)
    return tensor_names, attr_names


def _attr_value(item: dict) -> Any:
    val = item.get("range_values")
    length = int(item.get("length") or 0)
    if item.get("type") == "attrs" and length > 0:
        if isinstance(val, list) and len(val) == length:
            return val
        return [val]
    if isinstance(val, list):
        if not val:
            return None
        return val[0]
    return val


def _shape_str(shape: Any) -> str:
    if not shape:
        return "" if shape in (None, []) else str(shape)
    return "[" + ", ".join(str(d) for d in shape) + "]"


def _range_str(rng: Any) -> str:
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        lo, hi = rng
        if lo is None and hi is None:
            return ""
        return f"[{lo}, {hi}]"
    return ""


def _value_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(str(x) for x in v) + "]"
    return str(v)


def _seq_max(attrs: dict, seq_key: str, cu_key: str, tensor, s_axis: str):
    seq = attrs.get(seq_key)
    if seq:
        return max(seq)
    cu = attrs.get(cu_key)
    if cu and len(cu) >= 2 and cu[0] == 0:
        return max(cu[i + 1] - cu[i] for i in range(len(cu) - 1))
    if tensor and s_axis:
        return tensor[s_axis]
    return None


def _first_axis(axis_vals: dict, keys: list[str]):
    for k in keys:
        if axis_vals.get(k) is not None:
            return axis_vals[k]
    return None


def detect_fa(operator: str, profile) -> tuple[bool, str]:
    if profile is None:
        return False, "no dim_axes profile"
    if profile.id in FA_PROFILE_IDS:
        return True, f"profile={profile.id}"
    names = [operator] + list(profile.scenes.keys())
    if any(FA_NAME_RE.search(n) for n in names):
        return True, f"name/profile matched FA family (profile={profile.id})"
    return False, f"profile={profile.id} not in FA families"


def load_ttk_attrs(iter_dir: Path) -> dict[int, dict]:
    path = iter_dir / "cases_ttk.csv"
    if not path.is_file():
        return {}
    out: dict[int, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row.get("testcase_name") or ""
            m = re.search(r"(\d+)$", name)
            if not m:
                continue
            try:
                attrs = ast.literal_eval(row.get("attributes") or "{}")
            except (ValueError, SyntaxError):
                attrs = {}
            out[int(m.group(1))] = attrs
    return out


def build_raw_cases(cases: list[dict], tensor_order: list[str], attr_order: list[str],
                    ttk_attrs: dict[int, dict]) -> tuple[list[OrderedDict], list[dict]]:
    rows: list[OrderedDict] = []
    metas: list[dict] = []
    for case in cases:
        cid = int(case.get("id", 0))
        outputs = {p.strip() for p in str(case.get("outputs") or "").split(",") if p.strip()}
        items = {it.get("name"): it for it in case.get("inputs", []) if isinstance(it, dict)}
        attrs = ttk_attrs.get(cid, {})
        axis_vals: dict[str, Any] = {}
        for it in case.get("inputs", []):
            av = it.get("axis_values")
            if isinstance(av, dict):
                for k, v in av.items():
                    axis_vals.setdefault(k, v)

        # dims
        q = items.get("q") or items.get("query") or {}
        k = items.get("k") or items.get("key") or {}
        q_shape = q.get("shape") or []
        k_shape = k.get("shape") or []
        lq = attrs.get("layout_q") or _scalar(items.get("layout_q"))
        lkv = attrs.get("layout_kv") or _scalar(items.get("layout_kv"))
        B = _first_axis(axis_vals, B_AXES)
        QN = _first_axis(axis_vals, QN_AXES)
        KVN = _first_axis(axis_vals, KVN_AXES)
        D = _first_axis(axis_vals, D_AXES)
        Bs = _first_axis(axis_vals, BS_AXES) or attrs.get("Bs")
        QS = _seq_max(attrs, "seqused_q_values", "cu_seqlens_q_values", q_shape,
                      _s_index(lq, "q"))
        KVS = _seq_max(attrs, "seqused_kv_values", "cu_seqlens_kv_values", k_shape,
                       _s_index(lkv, "k"))
        if QS is None:
            QS = _first_axis(axis_vals, ["Q_S", "S", "Q_Smax"]) 
        if KVS is None:
            KVS = _first_axis(axis_vals, ["KV_S", "S_k", "KV_Smax"])
        if D is None and q_shape:
            D = q_shape[-1]
        if B is None:
            B = _infer_b(q_shape, lq, items)

        kv_dtype = KV_DTYPE_SHORT.get(str(k.get("dtype", "")), str(k.get("dtype", "")))
        name = _std_name(operator_name=case.get("name") or case.get("aclnn_name") or "FA",
                         cid=cid, attrs=attrs, B=B, QN=QN, KVN=KVN, QS=QS, KVS=KVS,
                         D=D, layout_q=lq, layout_kv=lkv, kv_dtype=kv_dtype)

        row: OrderedDict = OrderedDict()
        row["testcase_name"] = name
        row["B"] = B
        row["Q_N"] = QN
        row["KV_N"] = KVN
        row["Q_S"] = QS
        row["KV_S"] = KVS
        row["D"] = D
        row["block_size"] = Bs if Bs else 0

        # attrs (signature order)
        for a in attr_order:
            it = items.get(a)
            row[a] = _attr_value(it) if it else attrs.get(a)

        # outputs
        out_names = [n for n in tensor_order if n in outputs]
        for n in outputs:
            if n not in out_names:
                out_names.append(n)
        for n in out_names:
            it = items.get(n, {})
            row[f"{n}_shape"] = _shape_str(it.get("shape"))
            row[f"{n}_dtype"] = it.get("dtype") or ""

        # input tensors (signature order), absent -> empty
        for n in tensor_order:
            if n in outputs:
                continue
            it = items.get(n)
            if not it or it.get("type") not in ("tensor", "tensors"):
                row[f"{n}_shape"] = ""
                row[f"{n}_dtype"] = ""
                row[f"{n}_datarange"] = ""
                continue
            row[f"{n}_shape"] = _shape_str(it.get("shape"))
            row[f"{n}_dtype"] = it.get("dtype") or ""
            row[f"{n}_datarange"] = _range_str(it.get("range_values"))
            if _is_seq_tensor(n):
                v = attrs.get(f"{n}_values")
                if v is None:
                    v = it.get("values") or it.get("value")
                row[f"{n}_value"] = _value_str(v)
        row["source_case"] = f"{case.get('name')}_{cid:03d}"
        rows.append(row)

        def _diffs(vals):
            if not vals or len(vals) < 2:
                return []
            return [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]

        sq = attrs.get("seqused_q_values")
        sk = attrs.get("seqused_kv_values")
        qb = list(sq) if sq else _diffs(attrs.get("cu_seqlens_q_values"))
        kb = list(sk) if sk else _diffs(attrs.get("cu_seqlens_kv_values"))
        metas.append({
            "id": cid, "attrs": attrs, "axis_values": axis_vals,
            "B": B, "Q_N": QN, "KV_N": KVN, "Q_S": QS, "KV_S": KVS, "D": D,
            "Bs": Bs, "layout_q": lq, "layout_kv": lkv,
            "outputs": outputs, "qb": qb, "kb": kb,
        })
    return rows, metas


def _scalar(item: Any):
    if not isinstance(item, dict):
        return None
    val = item.get("range_values")
    if isinstance(val, list):
        return val[0] if val else None
    return val


def _s_index(layout: Any, which: str):
    if not layout:
        return None
    l = str(layout)
    if which == "q":
        return {"BNSD": 2, "BSND": 1}.get(l)
    return {"BNSD": 2, "BSND": 1}.get(l)


def _infer_b(q_shape, lq, items) -> Any:
    bt = items.get("block_table") or items.get("blockTable")
    if bt and bt.get("shape"):
        return bt["shape"][0]
    if lq in ("BNSD", "BSND") and q_shape:
        return q_shape[0]
    for key in ("seqused_q", "seqused_kv"):
        it = items.get(key)
        if it and it.get("shape"):
            return it["shape"][0]
    for key in ("cu_seqlens_q", "cu_seqlens_kv"):
        it = items.get(key)
        if it and it.get("shape"):
            return max(0, it["shape"][0] - 1)
    return 1


def _is_seq_tensor(name: str) -> bool:
    low = name.lower()
    return any(t in low for t in ("seqused", "seqlens", "cu_seqlens", "actualseqlen"))


def _std_name(operator_name, cid, attrs, B, QN, KVN, QS, KVS, D, layout_q, layout_kv, kv_dtype):
    short = _op_short(operator_name)
    mode = "Prefill" if (QS or 0) > 16 else "Decode"
    qm = attrs.get("quant_mode")
    qm_seg = "NoQuant" if qm is None else f"Qm{qm}"
    parts = [short, mode, kv_dtype or "NA", qm_seg, "network_fuzz",
             str(B), str(QN), str(KVN), str(QS), str(KVS), str(D), str(D),
             str(layout_q), str(layout_kv).replace("_", "")]
    mm = attrs.get("mask_mode")
    if mm not in (None, "", 0, "0"):
        parts.append(f"Mm{mm}")
    parts.append(f"{cid:06d}")
    return "_".join(parts)


def _op_short(name: str) -> str:
    n = re.sub(r"^npu_", "", str(name).lower())
    words = [w for w in re.split(r"[^a-z0-9]+", n) if w]
    if not words:
        return "FA"
    acronym = {"mla": "MLA", "dsa": "DSA", "qfa": "QFA", "fia": "FIA"}
    if words[0] in acronym:
        return acronym[words[0]]
    return "".join(w[:1].upper() for w in words)


# ---------------- coverage ----------------
B_EDGES = [8, 20, 128, 256, 1000]
B_LABELS = ["0<B<=8", "8<B<=20", "20<B<=128", "128<B<=256", "256<B<=1000", "B>1000"]
QS_EDGES = [4, 16, 1024, 8192, 16384, 65536]
QS_LABELS = ["0<QS<=4", "4<QS<=16", "16<QS<=1024", "1024<QS<=8192",
             "8192<QS<=16384", "16384<QS<=65536", "QS>65536"]
KVS_EDGES = [1024, 8192, 16384, 65536]
KVS_LABELS = ["0<KVS<=1024", "1024<KVS<=8192", "8192<KVS<=16384",
              "16384<KVS<=65536", "KVS>65536"]
D_EDGES = [64, 128, 256, 512]
D_LABELS = ["0<D<=64", "64<D<=128", "128<D<=256", "256<D<=512", "D>512"]


def _bucket(val, edges, labels):
    if val is None:
        return labels[0]
    try:
        v = float(val)
    except (TypeError, ValueError):
        return str(val)
    for i, e in enumerate(edges):
        if v <= e:
            return labels[i]
    return labels[-1]


def _axis_domain(spec):
    typical: set[int] = set()
    segments: list[tuple[int, int]] = []
    if getattr(spec, "typical", None):
        typical.update(int(x) for x in spec.typical)
    if getattr(spec, "segments", None):
        segments.extend((int(s.lo), int(s.hi)) for s in spec.segments)
    for part in getattr(spec, "parts", None) or []:
        typical.update(int(x) for x in part.typical)
        segments.extend((int(s.lo), int(s.hi)) for s in part.segments)
    return typical, segments


def _in_segments(val, segments):
    if val is None:
        return False
    try:
        v = int(val)
    except (TypeError, ValueError):
        return False
    return any(lo <= v <= hi for lo, hi in segments)


def coverage_axes(metas, scene, meta_key_map):
    """Return per-axis coverage vs scene AxisSpec."""
    per_axis = OrderedDict()
    values_by_key = defaultdict(list)
    for m in metas:
        for key, meta_key in meta_key_map.items():
            v = m.get(meta_key)
            if v is not None:
                values_by_key[key].append(v)
        # generic axis_values fallback
        for k, v in m["axis_values"].items():
            values_by_key[k].append(v)
    for axis_name, spec in scene.axes.items():
        if axis_name not in BUSINESS_AXES:
            continue
        if getattr(spec, "is_expr", False) or getattr(spec, "expr", None):
            continue
        typical, segments = _axis_domain(spec)
        if not typical and not segments:
            continue
        observed = [v for v in values_by_key.get(axis_name, []) if v is not None]
        typical_hit = sorted({v for v in observed if v in typical})
        typical_missing = sorted(t for t in typical if t not in set(observed))
        seg_index = {f"[{lo},{hi}]": False for lo, hi in segments}
        for v in observed:
            for lo, hi in segments:
                try:
                    if lo <= int(v) <= hi:
                        seg_index[f"[{lo},{hi}]"] = True
                except (TypeError, ValueError):
                    continue
        out = [v for v in observed if v not in typical and not _in_segments(v, segments)]
        per_axis[axis_name] = {
            "axis": axis_name,
            "observed": sorted(set(observed)),
            "typical_total": len(typical),
            "typical_hit": typical_hit,
            "typical_missing": typical_missing,
            "segments_total": len(segments),
            "segments_hit": sorted(k for k, hit in seg_index.items() if hit),
            "segments_missing": sorted(k for k, hit in seg_index.items() if not hit),
            "out_of_domain": sorted(set(out)),
        }
    return per_axis


def coverage_layouts(metas, scene):
    params = scene.layout_params or ([scene.layout_param] if scene.layout_param else [])
    if not params:
        return None
    expected = set(scene.layouts.keys())
    observed = Counter()
    for m in metas:
        vals = []
        for p in params:
            v = m["attrs"].get(p)
            if v is None:
                v = m["axis_values"].get(p)
            vals.append(str(v) if v is not None else "")
        observed["_".join(vals)] += 1
    missing = sorted(expected - set(observed))
    unexpected = sorted(set(observed) - expected)
    return {"params": params, "expected": sorted(expected),
            "observed": dict(observed), "missing": missing, "unexpected": unexpected}


def risk_checks(metas, scene, operator):
    risks = []
    # max_seqlen unset (attr_axes maps max_seqlen_* -> Q_Smax/KV_Smax)
    for attr, src in (getattr(scene, "attr_axes", None) or {}).items():
        if not attr.startswith("max_seqlen"):
            continue
        unset = sum(1 for m in metas if m["attrs"].get(attr) in (-1, None))
        if unset:
            risks.append({
                "id": "max_seqlen_unset", "field": attr,
                "evidence": f"{attr} 取 -1/None: {unset}/{len(metas)}",
                "proposed_target": "cases", "severity": "medium",
            })
    # dtype consistency q/k/v
    bad = 0
    for m in metas:
        ds = [m["attrs"].get("_q_dtype"), m["attrs"].get("_k_dtype"), m["attrs"].get("_v_dtype")]
        ds = [d for d in ds if d]
        if len(set(ds)) > 1:
            bad += 1
    if bad:
        risks.append({"id": "dtype_mismatch", "field": "q/k/v",
                      "evidence": f"q/k/v dtype 不一致: {bad}/{len(metas)}",
                      "proposed_target": "cases", "severity": "high"})
    # sequence relation
    eq = sum(1 for m in metas if m["Q_S"] is not None and m["Q_S"] == m["KV_S"])
    lt = sum(1 for m in metas if m["Q_S"] is not None and m["KV_S"] is not None and m["Q_S"] < m["KV_S"])
    gt = sum(1 for m in metas if m["Q_S"] is not None and m["KV_S"] is not None and m["Q_S"] > m["KV_S"])
    risks.append({"id": "seq_relation", "field": "Q_S/KV_S",
                  "evidence": f"QS==KVS:{eq}, QS<KVS:{lt}, QS>KVS:{gt}",
                  "proposed_target": "skip", "severity": "info"})
    return risks


def _union_headers(rows):
    headers: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                headers.append(k)
    return headers


def write_raw_cases(rows, out_dir: Path):
    headers = _union_headers(rows)
    csv_path = out_dir / "raw_cases.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    if Workbook is None:
        return csv_path, None
    wb = Workbook()
    ws = wb.active
    ws.title = "cases"
    ws.append(headers)
    for r in rows:
        ws.append([r.get(h, "") for h in headers])
    for c in range(1, len(headers) + 1):
        ws.cell(row=1, column=c).font = Font(bold=True, color="FFFFFFFF")
        ws.cell(row=1, column=c).fill = PatternFill("solid", fgColor="4472C4")
    ws.freeze_panes = "B2"
    xlsx = out_dir / "raw_cases.xlsx"
    wb.save(xlsx)
    return csv_path, xlsx


def write_coverage(per_axis, layouts, metas, out_dir: Path):
    if Workbook is None:
        return None
    wb = Workbook()
    ws = wb.active
    ws.title = "dim_axes_轴覆盖"
    ws.append(["轴", "典型值覆盖", "典型值未覆盖", "区间覆盖", "区间未覆盖", "域外取值"])
    for c in range(1, 7):
        ws.cell(row=1, column=c).font = Font(bold=True, color="FFFFFFFF")
        ws.cell(row=1, column=c).fill = PatternFill("solid", fgColor="4472C4")
    for axis, rec in per_axis.items():
        ws.append([
            axis,
            f"{len(rec['typical_hit'])}/{rec['typical_total']}",
            ",".join(str(x) for x in rec["typical_missing"]),
            f"{len(rec['segments_hit'])}/{rec['segments_total']}",
            ",".join(rec["segments_missing"]),
            ",".join(str(x) for x in rec["out_of_domain"]),
        ])
    ws2 = wb.create_sheet("区间分布")
    ws2.append(["维度", "区间", "用例数"])
    for c in range(1, 4):
        ws2.cell(row=1, column=c).font = Font(bold=True, color="FFFFFFFF")
        ws2.cell(row=1, column=c).fill = PatternFill("solid", fgColor="4472C4")
    dist = OrderedDict([
        ("B范围", Counter(_bucket(m["B"], B_EDGES, B_LABELS) for m in metas)),
        ("QS范围", Counter(_bucket(m["Q_S"], QS_EDGES, QS_LABELS) for m in metas)),
        ("KVS范围", Counter(_bucket(m["KV_S"], KVS_EDGES, KVS_LABELS) for m in metas)),
        ("D范围", Counter(_bucket(m["D"], D_EDGES, D_LABELS) for m in metas)),
    ])
    for dim, counter in dist.items():
        for label, n in counter.items():
            ws2.append([dim, label, n])
    if layouts:
        ws3 = wb.create_sheet("layout组合")
        ws3.append(["项目", "值"])
        for k in ("expected", "missing", "unexpected", "observed", "params"):
            ws3.append([k, json.dumps(layouts.get(k), ensure_ascii=False)])
    out = out_dir / "coverage_report.xlsx"
    wb.save(out)
    return out


QFA_QUANT_NAMES = {0: "HIF8", 1: "MxFP8", 6: "FP8"}


def spec_findings_qfa(metas):
    """operator_specs(QFA) 专属 L0 规则核对。

    返回 (summary, actionable_findings)。summary 里给出全部分布供 summary.md 展示，
    actionable_findings 只保留应改「用例」的项（quant 模板缺失/偏少、有效 token<128）。
    """
    n = len(metas) or 1
    qm = Counter(m["attrs"].get("quant_mode") for m in metas)
    mask = Counter(str(m["attrs"].get("mask_mode")) for m in metas)
    layout_q = Counter(str(m["layout_q"]) for m in metas)
    lse = Counter(str(m["attrs"].get("return_softmax_lse")) for m in metas)
    eq = sum(1 for m in metas if m["Q_S"] is not None and m["Q_S"] == m["KV_S"])
    lt = sum(1 for m in metas if m["Q_S"] is not None and m["KV_S"] is not None and m["Q_S"] < m["KV_S"])
    gt = sum(1 for m in metas if m["Q_S"] is not None and m["KV_S"] is not None and m["Q_S"] > m["KV_S"])
    qb_total = sum(len(m["qb"]) for m in metas)
    kb_total = sum(len(m["kb"]) for m in metas)
    q_below = sum(1 for m in metas for v in m["qb"] if v < 128)
    k_below = sum(1 for m in metas for v in m["kb"] if v < 128)
    expected_qm = {0: "HIF8", 1: "MxFP8", 6: "FP8"}
    missing_qm = [k for k in expected_qm if k not in qm]
    low_qm = [k for k, v in qm.items() if v < max(1, n // 20)]
    summary = {
        "quant_mode": dict(qm),
        "quant_names": {k: expected_qm.get(k, str(k)) for k in qm},
        "missing_quant_mode": missing_qm,
        "low_quant_mode": low_qm,
        "mask_mode": dict(mask),
        "layout_q": dict(layout_q),
        "lse": dict(lse),
        "qs_kvs": {"eq": eq, "lt": lt, "gt": gt},
        "valid_token_lt128": {"q": f"{q_below}/{qb_total}", "kv": f"{k_below}/{kb_total}"},
    }
    findings = []
    if missing_qm:
        findings.append({
            "type": "quant_mode_missing", "axis": "quant_mode",
            "evidence": "文档/规格支持但未生成 quant_mode: " + ", ".join(
                f"{k}({expected_qm[k]})" for k in missing_qm),
            "proposed_target": "cases", "severity": "medium",
            "proposed_patch": {"missing_quant_mode": missing_qm},
        })
    if low_qm:
        findings.append({
            "type": "quant_mode_low", "axis": "quant_mode",
            "evidence": "quant_mode 用例数偏少: " + ", ".join(
                f"{k}={qm.get(k, 0)}" for k in low_qm),
            "proposed_target": "cases", "severity": "low",
            "proposed_patch": {"low_quant_mode": low_qm},
        })
    if k_below:
        findings.append({
            "type": "valid_token_lt128", "axis": "seqused_kv",
            "evidence": f"有效 token>128 性能规格：KV 每 batch<128 共 {k_below}/{kb_total}",
            "proposed_target": "cases", "severity": "medium", "proposed_patch": None,
        })
    return summary, findings


def build_findings(per_axis, layouts, risks, metas):
    findings = []
    fid = 0
    for axis, rec in per_axis.items():
        if rec["typical_total"] and rec["typical_missing"]:
            fid += 1
            miss = rec["typical_missing"]
            findings.append({
                "id": f"F{fid:02d}", "type": "axis_typical_missing", "axis": axis,
                "evidence": f"{axis} 典型值未覆盖 {len(miss)}/{rec['typical_total']}: {miss[:20]}",
                "proposed_target": "cases",
                "proposed_patch": {"axis": axis, "missing_typical": miss},
                "severity": "medium",
            })
        if rec["segments_total"] and rec["segments_missing"]:
            fid += 1
            findings.append({
                "id": f"F{fid:02d}", "type": "axis_segment_missing", "axis": axis,
                "evidence": f"{axis} 区间未覆盖: {rec['segments_missing']}",
                "proposed_target": "cases",
                "proposed_patch": {"axis": axis, "missing_segments": rec["segments_missing"]},
                "severity": "medium",
            })
        if rec["out_of_domain"]:
            fid += 1
            findings.append({
                "id": f"F{fid:02d}", "type": "axis_out_of_domain", "axis": axis,
                "evidence": f"{axis} 出现 dim_axes 域外取值: {rec['out_of_domain'][:20]}",
                "proposed_target": "dim_axes",
                "proposed_patch": {"axis": axis, "observed": rec["out_of_domain"]},
                "severity": "high",
            })
    if layouts:
        if layouts.get("missing"):
            fid += 1
            findings.append({
                "id": f"F{fid:02d}", "type": "layout_missing", "axis": "layout",
                "evidence": f"未覆盖 dim_axes 布局组合: {layouts['missing']}",
                "proposed_target": "cases",
                "proposed_patch": {"missing_layouts": layouts["missing"]},
                "severity": "medium",
            })
        if layouts.get("unexpected"):
            fid += 1
            findings.append({
                "id": f"F{fid:02d}", "type": "layout_unexpected", "axis": "layout",
                "evidence": f"出现 dim_axes 未声明布局组合: {layouts['unexpected']}",
                "proposed_target": "dim_axes",
                "proposed_patch": {"unexpected_layouts": layouts["unexpected"]},
                "severity": "high",
            })
    for r in risks:
        if r["severity"] == "info":
            continue
        fid += 1
        findings.append({
            "id": f"F{fid:02d}", "type": r["id"], "axis": r["field"],
            "evidence": r["evidence"], "proposed_target": r["proposed_target"],
            "proposed_patch": None, "severity": r["severity"],
        })
    return findings


def write_summary(path: Path, ctx: dict, per_axis, layouts, risks, findings, spec=None):
    lines = []
    lines.append(f"# FA 用例体检：{ctx['operator']} / iter_{ctx['iter']:03d}")
    lines.append("")
    lines.append("## 基本信息")
    lines.append(f"- 算子：`{ctx['operator']}`")
    lines.append(f"- dim_axes profile：`{ctx['profile_id']}`")
    lines.append(f"- 选中场景：{ctx['scenes']}")
    lines.append(f"- 用例集：`{ctx['cases_src']}`（{ctx['n_cases']} 条）")
    lines.append(f"- raw_case/覆盖报告：`{ctx['out_dir']}`")
    lines.append("- 覆盖域来源：dim_axes.json 选中场景的 axes.typical / ranges / layouts")
    lines.append("")
    lines.append("## dim_axes 轴覆盖")
    lines.append("| 轴 | 典型值覆盖 | 区间覆盖 | 域外取值数 |")
    lines.append("|---|---|---|---|")
    for axis, rec in per_axis.items():
        lines.append(f"| {axis} | {len(rec['typical_hit'])}/{rec['typical_total']} | "
                     f"{len(rec['segments_hit'])}/{rec['segments_total']} | "
                     f"{len(rec['out_of_domain'])} |")
    lines.append("")
    if layouts:
        lines.append("## 布局组合")
        lines.append(f"- 期望：{layouts['expected']}")
        lines.append(f"- 已观测：{list(layouts['observed'].keys())}")
        lines.append(f"- 未覆盖：{layouts['missing']}")
        lines.append(f"- 未声明：{layouts['unexpected']}")
        lines.append("")
    if spec:
        lines.append("## 算子专属 L0 规则核对（operator_specs QFA）")
        qn = spec["quant_names"]
        lines.append("- quant_mode 分布：" + ", ".join(
            f"qm{k}={v}({qn.get(k)})" for k, v in sorted(spec["quant_mode"].items())))
        lines.append(f"- quant_mode 缺失：{spec['missing_quant_mode'] or '无'}")
        lines.append(f"- quant_mode 偏少：{spec['low_quant_mode'] or '无'}")
        lines.append("- mask_mode 分布：" + ", ".join(
            f"{k}:{v}" for k, v in sorted(spec["mask_mode"].items())))
        lines.append("- layout_q 分布：" + ", ".join(
            f"{k}:{v}" for k, v in sorted(spec["layout_q"].items())))
        lines.append("- return_softmax_lse 分布：" + ", ".join(
            f"{k}:{v}" for k, v in sorted(spec["lse"].items())))
        r = spec["qs_kvs"]
        lines.append(f"- QS/KVS 关系：QS==KVS:{r['eq']}, QS<KVS:{r['lt']}, QS>KVS:{r['gt']}")
        vt = spec["valid_token_lt128"]
        lines.append(f"- 有效 token<128：Q {vt['q']}，KV {vt['kv']}")
        lines.append("")
    lines.append("## 主要缺口 / 风险")
    if not findings:
        lines.append("- 未发现缺口/风险（相对 dim_axes 选中场景）。")
    for f in findings:
        lines.append(f"- [{f['id']}][{f['severity']}] {f['evidence']} → 建议目标 `{f['proposed_target']}`")
    lines.append("")
    lines.append("## 判读要求（fa-case-reviewer）")
    lines.append("- 逐条判断上述结论是否**合理**（结合算子文档、用例数、dim_axes 设计意图、场景是否选中）。")
    lines.append("- 合理 → 给出修复动作（dim_axes / cases）与最小补丁；不合理 → skip 并说明理由。")
    lines.append("- 结果写入 `fa_case_review_decision.json`。")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--iter", type=int, default=None)
    ap.add_argument("--operator", default=None)
    ap.add_argument("--dim-axes", default=str(DEFAULT_DIM_AXES))
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"[FAIL] run dir 不存在: {run_dir}")
        return 2
    state = _load_json(run_dir / "run_state.json")
    iteration = args.iter or int(state.get("current_iteration") or 1)
    iter_dir = run_dir / f"iter_{iteration:03d}"
    if not iter_dir.is_dir():
        print(f"[FAIL] iteration 目录不存在: {iter_dir}")
        return 2

    # dim_axes 是 TTK 专属流程；非 TTK（ATK 等）不执行基于 dim_axes 的 FA 用例体检。
    if (state.get("test_framework") or "").lower() != "ttk":
        out_dir = iter_dir / "fa_case_review"
        out_dir.mkdir(parents=True, exist_ok=True)
        _operator_label = (
            args.operator
            or (state.get("operator_doc") and Path(state["operator_doc"]).stem)
            or "unknown"
        )
        manifest = {
            "operator": _operator_label, "applies": False,
            "reason": "dim_axes_disabled_non_ttk",
            "profile_id": None, "iter": iteration,
            "cases_source": None, "dim_axes": args.dim_axes,
            "test_framework": state.get("test_framework"),
        }
        (out_dir / "apply_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "findings.json").write_text("[]\n", encoding="utf-8")
        (out_dir / "summary.md").write_text(
            "# FA 用例体检跳过（dim_axes 为 TTK 专属）\n\n"
            f"- test_framework={state.get('test_framework')}，非 TTK，"
            "不执行基于 dim_axes 的 FA 用例体检。\n", encoding="utf-8")
        print(
            "[SKIP] dim_axes FA review disabled for non-TTK "
            f"(test_framework={state.get('test_framework')})"
        )
        return 0

    summary_path = iter_dir / "generation_summary.json"
    summary = _load_json(summary_path) if summary_path.is_file() else {}
    cases_src = summary.get("selected_execution_file") or str(iter_dir / "cases.json")
    operator = (args.operator or (state.get("operator_doc") and
                Path(state["operator_doc"]).stem) or "unknown")
    # normalize operator to the aclnn/torchapi style used by dim_axes
    candidates = [operator]
    if "operator_name" in summary:
        candidates.insert(0, summary["operator_name"])
    constraints_path = iter_dir / "constraints.json"
    constraints = _load_json(constraints_path) if constraints_path.is_file() else {}
    if constraints.get("operator_name"):
        candidates.insert(0, constraints["operator_name"])

    config = load_dim_axes(args.dim_axes, strict=False)
    profile = None
    operator_used = operator
    for cand in dict.fromkeys(candidates):
        if config is not None:
            p = config.resolve_profile(cand)
            if p is not None:
                profile, operator_used = p, cand
                break
    applies, reason = detect_fa(operator_used, profile)

    out_dir = iter_dir / "fa_case_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "operator": operator_used, "applies": applies, "reason": reason,
        "profile_id": getattr(profile, "id", None),
        "iter": iteration, "cases_source": cases_src,
        "dim_axes": args.dim_axes,
    }
    if not applies:
        (out_dir / "apply_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "findings.json").write_text("[]\n", encoding="utf-8")
        (out_dir / "summary.md").write_text(
            f"# FA 用例体检跳过\n\n- 算子 `{operator_used}` 未命中 FA 融合家族 dim_axes profile。\n"
            f"- 原因：{reason}\n", encoding="utf-8")
        print(f"[SKIP] {operator_used}: {reason}")
        return 0

    # selected scenes
    sel = ((state.get("scene") or {}).get("selection") or {})
    selected = []
    for dev, mapping in sel.items():
        if isinstance(mapping, dict):
            selected.extend(list(mapping.keys()))
    profile_scenes = list(profile.scenes.keys())
    scenes = [s for s in profile_scenes if s in selected] or profile_scenes

    cases = _load_json(Path(cases_src)) if Path(cases_src).is_file() else _load_json(iter_dir / "cases.json")
    if not isinstance(cases, list):
        print("[FAIL] cases 不是数组")
        return 2
    tensor_order, attr_order = _ordered_params(constraints) if constraints else ([], [])
    # strip outputs from input order later inside builder
    ttk_attrs = load_ttk_attrs(iter_dir)
    rows, metas = build_raw_cases(cases, tensor_order, attr_order, ttk_attrs)
    # enrich meta q/k/v dtype for risk checks
    for case, m in zip(cases, metas):
        by = {it.get("name"): it for it in case.get("inputs", []) if isinstance(it, dict)}
        m["attrs"]["_q_dtype"] = (by.get("q") or {}).get("dtype")
        m["attrs"]["_k_dtype"] = (by.get("k") or by.get("key") or {}).get("dtype")
        m["attrs"]["_v_dtype"] = (by.get("v") or by.get("value") or {}).get("dtype")

    csv_path, xlsx_path = write_raw_cases(rows, out_dir) if rows else (None, None)

    # coverage over merged selected scenes
    meta_key_map = {"B": "B", "Q_N": "Q_N", "KV_N": "KV_N", "D": "D", "Bs": "Bs"}
    per_axis_all = {}
    for scene_name in scenes:
        scene = profile.scenes[scene_name]
        pa = coverage_axes(metas, scene, meta_key_map)
        for axis, rec in pa.items():
            if axis in per_axis_all:
                prev = per_axis_all[axis]
                prev["typical_hit"] = sorted(set(prev["typical_hit"]) | set(rec["typical_hit"]))
                prev["typical_missing"] = sorted(set(prev["typical_missing"]) - set(rec["typical_hit"]))
                prev["segments_hit"] = sorted(set(prev["segments_hit"]) | set(rec["segments_hit"]))
                prev["segments_missing"] = sorted(set(prev["segments_missing"]) - set(rec["segments_hit"]))
                prev["out_of_domain"] = sorted(set(prev["out_of_domain"]) | set(rec["out_of_domain"]))
            else:
                per_axis_all[axis] = rec
    # layouts from first scene (QFA single scene typical)
    scene0 = profile.scenes[scenes[0]]
    layouts = coverage_layouts(metas, scene0) if len(scenes) == 1 else None
    risks = risk_checks(metas, scene0, operator_used)
    findings = build_findings(per_axis_all, layouts, risks, metas)
    spec = None
    if profile.id == "qfa_family":
        spec, spec_findings = spec_findings_qfa(metas)
        findings.extend(spec_findings)
    # 统一重编号，避免 dim_axes/spec 两来源 id 冲突
    for i, f in enumerate(findings, 1):
        f["id"] = f"F{i:02d}"

    cov_path = write_coverage(per_axis_all, layouts, metas, out_dir)
    (out_dir / "findings.json").write_text(
        json.dumps({"operator": operator_used, "applies": True,
                    "findings": findings, "spec": spec},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_summary(out_dir / "summary.md", {
        "operator": operator_used, "iter": iteration,
        "profile_id": profile.id, "scenes": scenes,
        "cases_src": cases_src, "n_cases": len(rows), "out_dir": str(out_dir),
    }, per_axis_all, layouts, risks, findings, spec)
    manifest.update({
        "scenes": scenes, "n_cases": len(rows),
        "raw_cases": str(xlsx_path or csv_path), "coverage_report": str(cov_path),
        "findings": str(out_dir / "findings.json"), "summary": str(out_dir / "summary.md"),
        "n_findings": len(findings),
    })
    (out_dir / "apply_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] {operator_used} FA={applies} profile={profile.id} scenes={scenes} "
          f"cases={len(rows)} findings={len(findings)} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
