#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""依据 fa-case-reviewer 的决策落地 FA 用例体检结果。

输入: <iter>/fa_case_review/fa_case_review_decision.json
  {
    "operator": "...", "iter": 1, "applies": true, "overall": "fix|skip|partial",
    "findings": [
      {"id": "F01", "reasonable": true, "action": "cases|dim_axes|skip",
       "reason": "...", "patch": {...}}
    ]
  }

行为（安全优先，不破坏已验证产物）:
  - action=skip / reasonable=false        → 仅记录。
  - action=cases                          → 汇总为 <iter>/fa_case_review/case_supplement_request.json，
                                            供下一轮 GENERATE 定向补采样（不直接改 cases.json）。
  - action=dim_axes                       → 生成 dim_axes 补丁提议（把证据值并入 axis.typical），
                                            默认只写 fa_dim_axes_patch.json；仅当 --apply-dim-axes
                                            且针对的是“域外取值/未声明布局”这类需要扩充域的证据时才落盘，
                                            落盘前备份 dim_axes.json。
  - 绝不删除既有轴/用例；dim_axes 只做典型值并集追加。

用法:
  python scripts/apply_fa_case_fix.py --run-dir runs/<id> [--iter 1] [--apply-dim-axes]
退出码: 0=完成；2=输入错误。
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIM_AXES = ROOT / "agent" / "generators" / "configs" / "dim_axes.json"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--iter", type=int, default=None)
    ap.add_argument("--dim-axes", default=str(DEFAULT_DIM_AXES))
    ap.add_argument("--apply-dim-axes", action="store_true",
                    help="允许把 dim_axes 补丁真正写入配置文件（会先备份）")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"[FAIL] run dir 不存在: {run_dir}")
        return 2
    state = _load(run_dir / "run_state.json")
    iteration = args.iter or int(state.get("current_iteration") or 1)
    review_dir = run_dir / f"iter_{iteration:03d}" / "fa_case_review"
    decision_path = review_dir / "fa_case_review_decision.json"
    if not decision_path.is_file():
        print(f"[FAIL] 决策文件不存在: {decision_path}")
        return 2
    decision = _load(decision_path)
    findings = decision.get("findings") or []

    case_requests = []
    dim_patches = []
    skipped = []
    invalid = []
    for f in findings:
        fid = f.get("id")
        reasonable = bool(f.get("reasonable"))
        action = f.get("action") or "skip"
        if not reasonable:
            action = "skip"
        if action == "skip":
            skipped.append({"id": fid, "reason": f.get("reason", "unreasonable/skip")})
            continue
        if action not in ("cases", "dim_axes"):
            invalid.append({"id": fid, "action": action, "reason": "未知 action"})
            continue
        if action == "cases":
            case_requests.append({
                "id": fid, "axis": f.get("axis"), "patch": f.get("patch"),
                "reason": f.get("reason", ""),
            })
        else:
            dim_patches.append({
                "id": fid, "axis": f.get("axis"), "patch": f.get("patch"),
                "reason": f.get("reason", ""),
            })

    # cases 补采样请求
    req_path = review_dir / "case_supplement_request.json"
    _dump(req_path, {
        "operator": decision.get("operator"),
        "iter": iteration,
        "requests": case_requests,
        "note": "下一轮 GENERATE 据此定向补采样；未自动改写 cases.json",
    })

    # dim_axes 补丁
    patch_path = review_dir / "fa_dim_axes_patch.json"
    applied = []
    if dim_patches:
        cfg_path = Path(args.dim_axes)
        cfg = _load(cfg_path)
        by_axis = {}
        for d in dim_patches:
            patch = d.get("patch") or {}
            axis = d.get("axis") or patch.get("axis")
            vals = _observed_values(patch)
            if axis and vals:
                by_axis.setdefault(axis, set()).update(vals)
        patch_record = {
            "dim_axes": str(cfg_path),
            "operator": decision.get("operator"),
            "axes": {a: sorted(v) for a, v in by_axis.items()},
            "applied": False,
        }
        if args.apply_dim_axes and by_axis:
            backup = cfg_path.with_suffix(cfg_path.suffix + f".bak.{int(time.time())}")
            shutil.copy2(cfg_path, backup)
            touched = []
            for profile in cfg.get("profiles", []):
                ops = (profile.get("match") or {}).get("operators") or []
                op = decision.get("operator") or ""
                if not any(_glob_match(op, p) for p in ops):
                    continue
                for scene in (profile.get("scenes") or {}).values():
                    axes = scene.get("axes") or {}
                    for axis_name, vals in by_axis.items():
                        spec = axes.get(axis_name)
                        if not isinstance(spec, dict) or "expr" in spec:
                            continue
                        # 仅向含 typical 的轴并入典型值（不新增轴、不动 ranges）
                        if isinstance(spec.get("typical"), list):
                            merged = sorted(set(spec["typical"]) | set(vals))
                            if merged != sorted(spec["typical"]):
                                spec["typical"] = merged
                                touched.append(f"{profile.get('id')}/{axis_name}")
                        elif isinstance(spec.get("part1"), dict):
                            # 分区轴：并入 part1.typical（保守）
                            p1 = spec["part1"]
                            if isinstance(p1.get("typical"), list):
                                p1["typical"] = sorted(set(p1["typical"]) | set(vals))
                                touched.append(f"{profile.get('id')}/{axis_name}")
            _dump(cfg_path, cfg)
            patch_record.update({"applied": True, "backup": str(backup), "touched": touched})
            applied = touched
        _dump(patch_path, patch_record)

    result = {
        "operator": decision.get("operator"),
        "iter": iteration,
        "overall": decision.get("overall"),
        "case_supplement_request": str(req_path) if case_requests else None,
        "dim_axes_patch": str(patch_path) if dim_patches else None,
        "dim_axes_applied": bool(applied),
        "applied_axes": applied,
        "skipped": skipped,
        "invalid": invalid,
        "counts": {"cases": len(case_requests), "dim_axes": len(dim_patches),
                   "skipped": len(skipped), "invalid": len(invalid)},
    }
    _dump(review_dir / "apply_result.json", result)
    print(f"[OK] cases={len(case_requests)} dim_axes={len(dim_patches)} "
          f"skipped={len(skipped)} invalid={len(invalid)} dim_axes_applied={bool(applied)} "
          f"-> {review_dir}")
    return 0


def _observed_values(patch) -> set[int]:
    if not isinstance(patch, dict):
        return set()
    vals = set()
    for key in ("observed", "missing_typical", "values"):
        for v in patch.get(key) or []:
            try:
                vals.add(int(v))
            except (TypeError, ValueError):
                continue
    return vals


def _glob_match(name: str, pattern: str) -> bool:
    import fnmatch
    return fnmatch.fnmatch(name, pattern)


if __name__ == "__main__":
    raise SystemExit(main())
