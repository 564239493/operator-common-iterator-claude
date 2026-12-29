#!/usr/bin/env python3
"""Create a run directory and initial workflow state."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from runtime_config import (
    ROOT,
    config_error_payload,
    default_test_framework,
    find_active_aclnn_prompt,
    find_latest_hs_prompt,
    resolve_input_path,
    validate_server_config,
)
from run_state import write_initial
from select_prompt import assemble as assemble_aclnn_prompt
from select_torch_npu_prompt import (
    assemble as assemble_torch_npu_prompt,
    extract_operator_name as extract_torch_npu_operator_name,
)
try:
    from validate_aclnn_knowledge import DEFAULT_KNOWLEDGE as ACLNN_KNOWLEDGE_ROOT
    from validate_aclnn_knowledge import validate as validate_aclnn_knowledge
except ModuleNotFoundError:  # pragma: no cover - alternate package path
    from scripts.validate_aclnn_knowledge import DEFAULT_KNOWLEDGE as ACLNN_KNOWLEDGE_ROOT
    from scripts.validate_aclnn_knowledge import validate as validate_aclnn_knowledge
try:
    from validate_torch_npu_knowledge import DEFAULT_KNOWLEDGE as TORCH_KNOWLEDGE_ROOT
    from validate_torch_npu_knowledge import validate as validate_torch_npu_knowledge
except ModuleNotFoundError:  # pragma: no cover - alternate package path
    from scripts.validate_torch_npu_knowledge import DEFAULT_KNOWLEDGE as TORCH_KNOWLEDGE_ROOT
    from scripts.validate_torch_npu_knowledge import validate as validate_torch_npu_knowledge
# L1 算子名 stem 全树闭包：路径含以下任一段的命中视为噪声跳过。
CLOSURE_NOISE_PARTS = frozenset({
    "tests", "ut", "examples", "binary_config", "tbe",
    "cann-ops-competitions", "cann-outreach", "data_preprocess",
    "dvpp", "dump_statistics", ".git",
})
# 闭包匹配的源码后缀（与 source_exts 一致）。
CLOSURE_EXTS = ("cc", "cpp", "h", "hpp", "c")

# run 终态集合（与 scripts/run_state.py、flow_control.py、guard.js 的 TERMINAL_STATES 同步）。
RESUME_TERMINAL_STATES = frozenset({
    "SUCCESS",
    "BLOCKED",
    "MAX_ITERATIONS",
    "STOP_GENERATOR_BUG",
    "STOP_EXECUTOR_BUG",
    "STOPPED_BY_USER",
})

# A Metadata-style prerequisite operator is referenced by name in the primary
# doc or lives as a sibling ``*Metadata*.md`` doc.  The plugin contract is
# mandatory for a full TTK run; constraints-only runs do not execute remotely.
ACLNN_DOC_NAME_RE = re.compile(r"\baclnn[A-Za-z0-9_]+")
COMPANION_HINT_TOKENS = ("前置算子", "前置", "配合使用", "依赖", "配套")


def _resolve_case_types(raw, standard, *, coverage_active, framework):
    """``--atk-case-types`` 解析：复用 ``generate_cases`` 的实现（单一真相源）。

    非 ATK、或未开 coverage 且没传参数时直接给默认，不承担 ``generate_cases`` 的导入成本。
    """
    if framework != "atk":
        return ("normal",), "ignored", ()
    if not coverage_active and not raw:
        return ("normal",), "legacy", ()
    try:  # 作为脚本运行时 scripts/ 在 sys.path 上
        from generate_cases import _resolve_atk_case_types
    except ImportError:  # 作为包导入时（tests / python -m）
        from scripts.generate_cases import _resolve_atk_case_types

    return _resolve_atk_case_types(
        raw, standard, coverage_active=coverage_active, framework=framework)


def _auto_detect_companion_docs(doc: Path, doc_text: str) -> list[Path]:
    """Find sibling ACLNN docs referenced as a prerequisite by the primary doc."""
    primary = doc.stem.casefold()
    found: dict[str, Path] = {}
    for match in ACLNN_DOC_NAME_RE.finditer(doc_text):
        name = match.group(0).rstrip("_")
        if name.casefold() == primary:
            continue
        line_start = doc_text.rfind("\n", 0, match.start()) + 1
        line_end = doc_text.find("\n", match.end())
        line = doc_text[line_start: line_end if line_end != -1 else len(doc_text)]
        related = name.casefold().startswith(primary) or any(
            token in line for token in COMPANION_HINT_TOKENS
        )
        if not related:
            continue
        for suffix in (doc.suffix or ".md", ".md", ".MD"):
            candidate = doc.with_name(f"{name}{suffix}")
            if candidate.is_file() and candidate.resolve() != doc.resolve():
                found[candidate.name.casefold()] = candidate.resolve()
                break
    return sorted(found.values(), key=lambda path: path.name.casefold())


def _metadata_operator_reasons(doc_text: str, companions: list[Path]) -> list[str]:
    """Deterministic signals that the operator depends on a Metadata pre-op."""
    reasons: list[str] = []
    for companion in companions:
        if "metadata" in companion.stem.casefold():
            reasons.append(f"companion:{companion.name}")
    if re.search(r"\bmetadataOptional\b", doc_text):
        reasons.append("signature:metadataOptional")
    if "aclnnLightningIndexerV2Metadata" in doc_text:
        reasons.append("reference:aclnnLightningIndexerV2Metadata")
    return reasons


def resume_run(run_ref: str) -> int:
    """全新会话的瘦恢复入口：只读校验 + 输出恢复上下文，不创建/复制任何文件。

    接续建议与 iterate-operator 技能「全新会话恢复」节的分支一致。
    """
    run_dir = resolve_input_path(run_ref)
    if not run_dir.is_dir():
        print(json.dumps(
            {
                "ok": False,
                "requires_user_action": True,
                "code": "RUN_DIR_NOT_FOUND",
                "message": "run 目录不存在，请提供 runs/<run-id> 或其绝对/相对路径。",
                "run_dir": str(run_dir),
            },
            ensure_ascii=False,
        ))
        return 2
    state_path = run_dir / "run_state.json"
    if not state_path.is_file():
        print(json.dumps(
            {
                "ok": False,
                "requires_user_action": True,
                "code": "RUN_STATE_NOT_FOUND",
                "message": "run 目录缺少 run_state.json，无法恢复。",
                "run_dir": str(run_dir),
            },
            ensure_ascii=False,
        ))
        return 2
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps(
            {
                "ok": False,
                "requires_user_action": True,
                "code": "RUN_STATE_INVALID",
                "message": f"run_state.json 读取/解析失败: {exc}",
                "run_dir": str(run_dir),
            },
            ensure_ascii=False,
        ))
        return 2

    run_state_name = str(state.get("state") or "")
    iteration = state.get("current_iteration") or 0
    if run_state_name == "AWAITING_HUMAN_CONSTRAINTS":
        next_action = (
            "执行 iterate-operator 第 4 步：挂 watch_constraints_copy.py 监听器，"
            "挂起等待用户上传 constraints_copy.json 后由 apply_human_constraints.py 接入下一轮。"
        )
    elif run_state_name == "UPDATE_CONSTRAINTS":
        iter_dir = run_dir / "iter_{:03d}".format(iteration)
        has_outputs = any(
            (iter_dir / name).is_file()
            for name in ("cases.json", "execution_result.json")
        )
        next_action = (
            "本轮已跑（iter_{:03d} 已有生成/执行产物），按正常状态机从 UPDATE_CONSTRAINTS 续跑。".format(iteration)
            if has_outputs
            else "接入已完成但轮次未跑（iter_{:03d} 无产物），直接从 CHECK/REPAIR 续跑。".format(iteration)
        )
    elif run_state_name in RESUME_TERMINAL_STATES:
        next_action = "run 已到终态，报告状态后结束。"
    else:
        next_action = "按 run_state.json 的当前状态从状态机续跑（产物目录是唯一真相源，不依赖聊天历史）。"

    print(json.dumps(
        {
            "ok": True,
            "resumed": True,
            "run_id": str(state.get("run_id") or run_dir.name),
            "run_dir": str(run_dir),
            "state": run_state_name,
            "terminal": run_state_name in RESUME_TERMINAL_STATES,
            "current_iteration": iteration,
            "operator_doc_snapshot": state.get("operator_doc"),
            "current_prompt": state.get("current_prompt"),
            "operator_family": state.get("operator_family"),
            "test_framework": state.get("test_framework"),
            "ttk_plugin": state.get("ttk_plugin") or "",
            "csv_plugin": state.get("csv_plugin") or "",
            "mode": state.get("mode"),
            "max_iterations": state.get("max_iterations"),
            "next_action": next_action,
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _closure_by_stem(
    src_root: Path, dest: Path, stems: list[str], seen: set[Path]
) -> int:
    """L1 算子名 stem 全树闭包：在 src_root 下按算子名找同名实现文件。

    SEED 的固定位置 glob 只抓算子目录的 op_host/op_api，漏掉 canndev 主力
    实现（如 canndev/ops/built-in/op_tiling/runtime/trans_data.cc，与算子
    目录同 stem）。此处对每个 stem（算子目录名）× 后缀 rglob 全树，命中且
    不在噪声路径、未已复制的，按 rel-to-src_root 路径复制进快照。

    严格 stem 匹配（不做前缀），避免 trans_data* 噪声；带后缀变体
    (_def/_tiling_arch35) 是已知盲区。闭包范围 = src_root：传树根跨子树含
    canndev，传算子目录仅该目录。基础算子（canndev 无同名文件）→ 空集跳过。
    """
    if not stems:
        return 0
    added = 0
    for stem in stems:
        if not stem:
            continue
        for ext in CLOSURE_EXTS:
            for hit in src_root.rglob(f"{stem}.{ext}"):
                if not hit.is_file():
                    continue
                if any(part in CLOSURE_NOISE_PARTS for part in hit.parts):
                    continue
                if hit in seen:
                    continue
                seen.add(hit)
                rel = hit.relative_to(src_root)
                dst = dest / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(hit, dst)
                added += 1
    return added


def _snapshot_operator_source(
    src_root: Path, dest: Path, aclnn_name: str = ""
) -> dict:
    """只读复制算子源码关键文件到快照目录，保持相对 src_root 的路径结构。

    **树根 + 算子名**（常见场景）走升级版 :func:`collect_operator_source.collect`：
    SEED + stem/后缀变体闭包 + canndev 多层 + **include 不动点闭包 + L0 反查**，
    覆盖跨目录 L0 实现（如 ``npu_format_cast`` → ``transdata``/``contiguous``/
    ``reshape``/``transpose``/``view_copy``），并落 ``manifest.json`` +
    ``closure_report.md``。L0 反查按声明头 stem 反查实现 ``.cpp``；当某 ``l0op``
    函数与声明头不同 stem（如 ``ViewCopy`` 声明在 ``contiguous.h``、实现在
    ``view_copy.cpp``）时会漏，需 ``collect-operator-source`` skill 手动补
    ``--extra-stem``（默认流程不传，接受该已知盲区）。

    **单算子目录**（src_root 自身即算子目录，SEED 直命中源码）或 **collect
    失败/异常**时，回退旧路径：SEED 固定位置 glob + L1 算子名 stem 全树闭包
    （``_closure_by_stem``，仅按算子目录名 rglob 同名 ``.cc/.cpp/.h``，不解析
    include）。带后缀变体 ``_def/_tiling_arch35`` 与跨目录依赖在此路径仍漏，
    由 source-analyst 标 ``missing_evidence`` 进 ``uncertain-doc.md``。

    --src 既可指单个算子目录（根下直接有 op_host/op_api/docs/config），也可指
    整棵源码树根（如 operators-src）。对后者，非递归 SEED globs 只会命中顶层
    docs/，漏掉埋在 <repo>/<class>/<op>/op_host/op_api 下的真实实现；故当直接
    扫描命中 0 个源码文件时，用 aclnn_name 调 locate_operator_source 在 src_root
    下定位算子目录，对定位结果套同样 SEED（仅扫算子目录，不带顶层 docs 噪声）。
    定位仍失败则回退扫 src_root（保持旧行为，返回 source_files=0 由 caller 提示）。

    返回 {"files": <总文件数>, "source_files": <源码文件数>,
           "closure_files": <L1 stem 闭包新增数>}。
    """
    # 源码目录 × 源码后缀，单一定义供 globs 与 source_files 判定共用。
    # CANN 真实算子主用 .cpp/.h；asc-devkit 自定义算子与 canndev 模板用 .cc；
    # .hpp/.c 兜底。docs/*.md 与 config/**/*.json 单列（config 含 tiling 配置等）。
    source_dirs = ("op_host", "op_host/op_api", "op_api")
    source_exts = ("cpp", "h", "cc", "hpp", "c")
    source_ext_dots = {f".{e}" for e in source_exts}
    seed_globs = [f"{d}/*.{e}" for d in source_dirs for e in source_exts]
    seed_globs += ["docs/*.md", "docs/**/*.md", "config/**/*.json"]

    def _collect(root: Path) -> list[Path]:
        hits: list[Path] = []
        for pattern in seed_globs:
            for src in root.glob(pattern):
                if src.is_file():
                    hits.append(src)
        return hits

    # 先探测 src_root 是否本身就是算子目录（直接套 globs 能命中源码文件）。
    direct = _collect(src_root)
    direct_has_source = any(p.suffix.lower() in source_ext_dots for p in direct)

    # 树根 + 有算子名：走升级版 collect_operator_source（include 不动点闭包 +
    # L0 反查），出全量快照 + manifest + closure_report，覆盖跨目录 L0 实现。
    # collect 内部做 locate+SEED+stem闭包+include闭包+L0反查；locate 失败返回
    # ok=False（未写任何文件），异常也被兜住——两种情况都回退下方旧 SEED 路径。
    if not direct_has_source and aclnn_name:
        try:
            import collect_operator_source as _col

            result = _col.collect(
                aclnn_name, src_root, dest,
                with_tbe_py=False, with_tests=False,
                with_external_stub=False,
            )
            if result.get("ok"):
                cstats = result.get("stats", {})
                closure = (
                    cstats.get("stem_closure", 0)
                    + cstats.get("include_closure", 0)
                    + cstats.get("l0_backref", 0)
                    + cstats.get("external_stub", 0)
                )
                source_files = sum(
                    1 for p in dest.rglob("*")
                    if p.is_file() and p.suffix.lower() in source_ext_dots
                )
                return {
                    "files": cstats.get("total_copied", source_files),
                    "source_files": source_files,
                    "closure_files": closure,
                    "collector": "collect_operator_source",
                    "layer_counts": result.get("layer_counts", {}),
                }
        except Exception:
            # collect 异常（import 失败/解析异常等）：dest 可能已被部分写入，
            # 回退旧 SEED 会 copy2 覆盖同名文件，剩余旧文件保留——保持鲁棒不中断。
            pass

    targets: list[Path]
    if direct_has_source:
        targets = [src_root]
    else:
        # src_root 是树根或无效目录：用算子名定位算子目录；定位失败回退 src_root。
        targets = []
        if aclnn_name:
            import locate_operator_source as _loc

            for d in _loc.locate(aclnn_name, src_root).get("operator_dirs", []):
                p = Path(d)
                if p.is_dir():
                    targets.append(p)
        if not targets:
            targets = [src_root]

    seen: set[Path] = set()
    files = 0
    source_files = 0
    for target in targets:
        for pattern in seed_globs:
            for src in target.glob(pattern):
                if not src.is_file() or src in seen:
                    continue
                seen.add(src)
                rel = src.relative_to(src_root)
                dst = dest / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                files += 1
                if src.suffix.lower() in source_ext_dots:
                    source_files += 1
    # L1 算子名 stem 全树闭包：补 SEED 抓不到的 canndev 主力实现
    #（如 trans_data.cc 的 OP_TILING_CHECK）。
    stems = [t.name for t in targets]
    closure_files = _closure_by_stem(src_root, dest, stems, seen)
    files += closure_files
    source_files += closure_files  # 闭包命中的全是源码后缀
    return {"files": files, "source_files": source_files,
            "closure_files": closure_files}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "创建 run 目录并初始化 workflow 状态。算子文档路径既可作为"
            "位置参数传入，也可通过 --doc 指定。"
        )
    )
    # 算子文档路径两种写法都接受:
    #   1) 位置参数:        init_run.py <doc>
    #   2) 显式 --doc flag:  init_run.py --doc <doc>
    # 显式 --doc 优先, 位置参数作为回退; 都不给则报错。
    parser.add_argument(
        "doc_pos",
        nargs="?",
        default=None,
        help="算子文档路径 (与 --doc 等价, 留空则必须用 --doc)",
    )
    parser.add_argument(
        "--doc",
        dest="doc",
        default=None,
        help="算子文档路径 (项目内或外部绝对路径)",
    )
    parser.add_argument(
        "--companion-doc",
        dest="companion_docs",
        action="append",
        default=[],
        help=(
            "前置/伴随算子文档路径（可重复）。省略时自动识别同目录下主文档引用的 "
            "aclnn* 前置文档（典型：aclnnLightningIndexerV2 自动识别 "
            "aclnnLightningIndexerV2Metadata）。只读快照到 run/inputs/。"
        ),
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help=(
            "约束提取提示词路径；省略时 ACLNN 使用拆分后的 active base 并路由知识，"
            "torch_npu 优先使用 torch_npu_constraints/base.md（缺失时回退数值版本最大的独立基线）"
        ),
    )
    parser.add_argument(
        "--supplement-constraints",
        dest="supplement_constraints",
        default=None,
        help=(
            "补充约束 Markdown 路径（项目内或外部）；省略则跳过约束补充阶段。"
            "EXTRACT 产出 constraints.json 后据此做关系补充（add/replace）。"
        ),
    )
    parser.add_argument(
        "--src",
        dest="src",
        default=None,
        help=(
            "算子源码目录绝对路径（可选，项目内或外部）。提供时把关键源码只读"
            "复制到 run/inputs/src_snapshot/，供 source-analyst 做交叉校验与"
            "失败反向推导。省略则跳过源码分析，退回纯文档驱动。算子源码典型"
            "结构: op_host/<op>_def.cpp|_tiling*.cpp|op_api/aclnn_<op>.cpp|docs/*.md。"
        ),
    )
    parser.add_argument(
        "--source-analysis-knowledge",
        action="store_true",
        help=(
            "显式启用源码分析约束知识。默认关闭；仅 ACLNN 自动装配提示词时生效，"
            "并继续按算子名精准路由。"
        ),
    )
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument(
        "--constraint-check-rounds",
        type=int,
        default=3,
        help=(
            "每轮完整 EXTRACT 后执行的约束语义检查/修复最大轮数，默认 3。"
            "每一轮先 check；发现问题且仍有额度时由独立 repair Agent 修复后复检。"
        ),
    )
    parser.add_argument("--case-count", type=int, default=None)
    parser.add_argument(
        "--atk-coverage",
        action="store_true",
        default=False,
        help="ATK 用例覆盖规则 v2；仅 test_framework=atk 时生效",
    )
    parser.add_argument(
        "--atk-coverage-mode",
        choices=("strict", "advisory"),
        default="strict",
        help="只记录到 run_state.atk_coverage_mode；当前 GATE 对 GAP 只记 warnings，不阻断",
    )
    parser.add_argument(
        "--atk-standard",
        choices=("commercial", "ecosystem"),
        default="commercial",
        help="ATK 标准（商用 / 生态）：决定 --atk-case-types 缺省时生成哪几类用例；仅 --atk-coverage 下生效",
    )
    parser.add_argument(
        "--atk-case-types",
        default=None,
        help=(
            "逗号分隔的用例类型 normal,special,invalid；显式整体替换，缺省按标准解析。"
            "仅 --atk-coverage 下有意义；解析结果写 run_state.atk_case_types"
        ),
    )
    parser.add_argument(
        "--scenes",
        dest="scenes",
        default="",
        help=(
            "场景预填文本：如 \"A2非量化groupListType等于2\"，原文存 "
            "run_state.scenes。场景收集固定为设备优先三段式：先只做设备对齐并让用户"
            "从文档支持的设备中确认，设备确定后再读文档识别该设备下的量化场景并让"
            "用户选择，最后可选参数取值，汇总写 selection.json。未提供时同样先交互"
            "选设备。至少选择出设备类型才进入 EXTRACT（legacy 全量场景扫描已下线）。"
        ),
    )
    parser.add_argument(
        "--human-constraints-upload",
        dest="human_constraints_upload",
        action="store_true",
        help=(
            "启用人工约束上传通道：前 human-checkpoint-round 轮纯自动迭代；到达检查点"
            "（constraint_extraction 失败）后弹四选一，选「人工修复」时挂起等待用户把"
            "修改后的约束上传到 <run>/iter_<N>/constraints_copy.json；"
            "监听器检测到文件出现 + 稳定后唤醒会话，走 apply_human_constraints.py 校验接入"
            "下一轮。默认关闭（缺省 false，现有路由行为不变）。"
        ),
    )
    parser.add_argument(
        "--human-checkpoint-round",
        type=int,
        default=3,
        help=(
            "人工补充检查点触发轮次：迭代到该轮仍以 constraint_extraction 失败时，"
            "在下一轮开始前暂停并向用户征询人工补充/自主迭代/立即停止。"
            "默认 3；0 表示禁用（全程自主，不弹检查点）。"
        ),
    )
    parser.add_argument(
        "--operator-family",
        choices=("auto", "aclnn", "hs", "torch_npu"),
        default="auto",
        help=(
            "算子文档类型；auto 根据文档名/首行识别。torch_npu 是 hs 的显式别名，"
            "二者均选择隔离的 torch_npu 提示词和 TTK 流程。"
        ),
    )
    parser.add_argument(
        "--test-framework",
        choices=("auto", "atk", "ttk", "constraints"),
        default="auto",
        help=(
            "测试框架；auto 对已适配的六个 torch_npu 算子选 ttk，其他 torch_npu "
            "文档选 constraints（仅约束提取），ACLNN 选 atk；ACLNN 可显式选择 ttk "
            "进入原生 TTK ACLNN 流程。"
        ),
    )
    parser.add_argument(
        "--ttk-plugin",
        default="",
        help=(
            "TTK 专用：写入 run_state.ttk_plugin，EXECUTE 阶段作为 ttk 的 "
            "--plugin 参数传入（本地文件或 / 开头的远端绝对路径）。"
            "仅 --test-framework ttk 可用。"
        ),
    )
    parser.add_argument(
        "--csv-plugin",
        default="",
        help=(
            "TTK 专用：写入 run_state.csv_plugin。GENERATE 完成 cases.json → "
            "cases_ttk.csv 后，以 --input_case_csv/--output_case_csv 调用该本地 "
            "Python 脚本生成新的执行 CSV；启用时跳过文档驱动的辅助参数构造流程。"
            "仅 --test-framework ttk 可用。"
        ),
    )
    parser.add_argument(
        "--ttk-plugin-root",
        default="",
        help=(
            "TTK 专用：写入 run_state.ttk_plugin_root，EXECUTE 阶段作为 ttk 插件"
            "打包根目录传入（--plugin-root）。当 --ttk-plugin 指向的插件目录依赖"
            "同级/上级共享模块（如 gmm/common/tests/ttk）时，用本参数指定包含它们的"
            "本地目录；仅 --test-framework ttk 可用。"
        ),
    )
    parser.add_argument(
        "--hs-scenario-mode",
        choices=("original", "planned"),
        default="original",
        help=(
            "torch_npu + TTK 用例生成策略；original（默认）直接使用原生生成器，"
            "planned 显式启用 TND/BSND/paged-attention 场景拆分和投影。"
        ),
    )
    parser.add_argument("--mode", choices=("mock", "real"), default="real")
    parser.add_argument("--server-config", default="servers.json")
    parser.add_argument(
        "--resume-run",
        dest="resume_run",
        default=None,
        help=(
            "从已有 run 目录恢复（全新会话的瘦恢复入口）：校验 run 目录与 "
            "run_state.json 存在，不创建新 run、不复制任何快照，输出恢复上下文"
            "（状态/轮次/接续建议）供主协调器按状态机续跑。"
            "与 --doc/--prompt/--supplement-constraints/--src 等建 run 参数互斥。"
        ),
    )
    args = parser.parse_args()

    if args.resume_run is not None:
        creation_flags = {
            "--doc": args.doc or args.doc_pos,
            "--prompt": args.prompt,
            "--supplement-constraints": args.supplement_constraints,
            "--src": args.src,
            "--source-analysis-knowledge": args.source_analysis_knowledge,
            "--scenes": args.scenes,
        }
        given = [flag for flag, value in creation_flags.items() if value]
        if given:
            parser.error(
                "--resume-run 与建 run 参数互斥（恢复不创建新 run）: "
                + ", ".join(given)
            )
        return resume_run(args.resume_run)

    if args.doc is None:
        args.doc = args.doc_pos
    if not args.doc:
        parser.error(
            "必须提供算子文档路径: 位置参数 doc_pos 或 --doc 二选一。"
        )

    doc = resolve_input_path(args.doc)
    if not doc.is_file():
        print(json.dumps(
            {
                "ok": False,
                "requires_user_action": True,
                "code": "OPERATOR_DOC_NOT_FOUND",
                "message": "算子文档不存在，请提供绝对路径、项目相对路径或包含 .. 的相对路径。",
                "operator_doc": str(doc),
            },
            ensure_ascii=False,
        ))
        return 2
    doc_text = doc.read_text(encoding="utf-8", errors="ignore")
    doc_head = doc_text[:4096]
    is_hs = args.operator_family in {"hs", "torch_npu"} or (
        args.operator_family == "auto"
        and (
            "torch_npu" in doc_head
            or "torch\\_npu" in doc_head
            or "torch.npu." in doc_head
            or "torch_npu" in doc.name
        )
    )
    operator_family = "hs" if is_hs else "aclnn"
    documented_operator_name = (
        extract_torch_npu_operator_name(doc_text) if is_hs else ""
    )
    if args.test_framework == "auto":
        test_framework = default_test_framework(
            operator_family, documented_operator_name
        )
    else:
        test_framework = args.test_framework
    if args.ttk_plugin and test_framework != "ttk":
        parser.error("--ttk-plugin 仅支持 --test-framework ttk")
    if args.ttk_plugin_root and test_framework != "ttk":
        parser.error("--ttk-plugin-root 仅支持 --test-framework ttk")
    if args.ttk_plugin_root and not args.ttk_plugin:
        parser.error("--ttk-plugin-root 必须与 --ttk-plugin 同时使用")
    ttk_plugin_root = ""
    if args.ttk_plugin_root:
        candidate_root = resolve_input_path(args.ttk_plugin_root)
        if not candidate_root.is_dir():
            parser.error(f"--ttk-plugin-root 不是本地目录: {candidate_root}")
        ttk_plugin_root = str(candidate_root)
    if args.csv_plugin and test_framework != "ttk":
        parser.error("--csv-plugin 仅支持 --test-framework ttk")

    explicit_companions: list[Path] = []
    for raw in args.companion_docs:
        candidate = resolve_input_path(raw)
        if not candidate.is_file():
            sibling = (doc.parent / Path(raw).name).resolve()
            if sibling.is_file():
                candidate = sibling
        if not candidate.is_file():
            print(json.dumps(
                {
                    "ok": False,
                    "requires_user_action": True,
                    "code": "COMPANION_DOC_NOT_FOUND",
                    "message": "--companion-doc 指向的文档不存在。",
                    "companion_doc": str(raw),
                },
                ensure_ascii=False,
            ))
            return 2
        explicit_companions.append(candidate)
    companions = explicit_companions or _auto_detect_companion_docs(doc, doc_text)
    metadata_reasons = _metadata_operator_reasons(doc_text, companions)
    if metadata_reasons and test_framework == "ttk" and not args.ttk_plugin:
        print(json.dumps(
            {
                "ok": False,
                "requires_user_action": True,
                "code": "TTK_PLUGIN_REQUIRED",
                "message": (
                    "检测到 Metadata 前置算子依赖；full TTK 执行必须提供 "
                    "--ttk-plugin <path>（对应 ttk 命令的 --plugin），"
                    "支持本地文件/目录或以 / 开头的远端绝对路径。"
                    "若只需要约束提取，请使用 --test-framework constraints。"
                ),
                "operator_doc": str(doc),
                "detected": metadata_reasons,
                "companion_docs": [str(path) for path in companions],
            },
            ensure_ascii=False,
        ))
        return 2

    prompt = (
        resolve_input_path(args.prompt)
        if args.prompt
        else (find_latest_hs_prompt() if is_hs else find_active_aclnn_prompt())
    )
    explicit_prompt = bool(args.prompt)
    if args.source_analysis_knowledge and explicit_prompt:
        parser.error(
            "--source-analysis-knowledge 不能与 --prompt 同用；"
            "显式 prompt 按合同原样复制，不追加任何知识模块。"
        )
    if args.source_analysis_knowledge and is_hs:
        parser.error(
            "--source-analysis-knowledge 当前仅支持 ACLNN 算子。"
        )
    if prompt is None or not prompt.is_file():
        print(json.dumps(
            {
                "ok": False,
                "requires_user_action": True,
                "code": "PROMPT_NOT_FOUND",
                "message": (
                    "约束提取提示词不存在。请通过 --prompt 指定文件，或在 prompts "
                    "目录恢复 ACLNN operator_constraints/base.md 或提供 "
                    "torch_npu_constraints_extract_vN.md。"
                ),
                "prompt": str(prompt) if prompt else "",
                "operator_family": operator_family,
            },
            ensure_ascii=False,
        ))
        return 2
    supplement_path = (
        resolve_input_path(args.supplement_constraints)
        if args.supplement_constraints
        else None
    )
    if supplement_path is not None and not supplement_path.is_file():
        print(json.dumps(
            {
                "ok": False,
                "requires_user_action": True,
                "code": "SUPPLEMENT_NOT_FOUND",
                "message": (
                    "补充约束文件不存在。请提供绝对路径、项目相对路径或包含 .. 的"
                    "相对路径，或省略 --supplement-constraints 以跳过约束补充阶段。"
                ),
                "supplement_constraints": str(supplement_path),
            },
            ensure_ascii=False,
        ))
        return 2
    src_path = resolve_input_path(args.src) if args.src else None
    if src_path is not None and not src_path.is_dir():
        print(json.dumps(
            {
                "ok": False,
                "requires_user_action": True,
                "code": "OPERATOR_SRC_NOT_FOUND",
                "message": (
                    "算子源码目录不存在。请提供有效的 --src 绝对路径，"
                    "或省略以跳过源码分析退回纯文档驱动。"
                ),
                "operator_src_source": str(args.src),
            },
            ensure_ascii=False,
        ))
        return 2
    atk_case_types, atk_case_types_source, atk_case_types_skipped = _resolve_case_types(
        args.atk_case_types, args.atk_standard,
        coverage_active=bool(args.atk_coverage and test_framework == "atk"),
        framework=test_framework)
    if (test_framework == "atk" and args.atk_coverage
            and "normal" not in atk_case_types):
        # 编排流程的 GENERATE 门禁（flow_control）要求 cases.json；只生成特殊值
        # 没有 cases.json，无法进入 EXECUTE。独立入口 scripts/generate_cases.py
        # 仍支持 `--atk-case-types special`。
        raise SystemExit(
            "--atk-case-types 不含 normal（只生成特殊值）仅支持独立调用 "
            "scripts/generate_cases.py；init_run / iterate-operator 编排流程需包含 normal")
    if args.case_count is None:
        if args.atk_coverage and test_framework == "atk" and "normal" in atk_case_types:
            raise SystemExit(
                "--atk-coverage 需要显式指定 --case-count（N 取传入的 case_count，不用默认值）")
        args.case_count = 10
    if (
        args.max_iterations < 1
        or args.constraint_check_rounds < 1
        or args.case_count < 1
    ):
        raise SystemExit(
            "max-iterations, constraint-check-rounds and case-count must be positive"
        )
    if args.human_checkpoint_round < 0:
        raise SystemExit("human-checkpoint-round must be >= 0 (0 disables the checkpoint)")

    server_config: Path | None = None
    if args.mode == "real" and test_framework != "constraints":
        server_config, config_errors = validate_server_config(args.server_config)
        if config_errors:
            print(json.dumps(
                config_error_payload(server_config, config_errors),
                ensure_ascii=False,
            ))
            return 2

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_id = f"{doc.stem}-{stamp}"
    run_dir = ROOT / "runs" / run_id
    input_dir = run_dir / "inputs"
    (run_dir / "iter_001").mkdir(parents=True, exist_ok=False)
    input_dir.mkdir(parents=True, exist_ok=False)

    # External inputs are read-only. All Agents consume immutable snapshots
    # inside this project so they never edit the user's original document.
    doc_snapshot = input_dir / doc.name
    prompt_snapshot = input_dir / "prompt_v1.md"
    prompt_preanalysis = input_dir / "prompt_preanalysis.json"
    prompt_assembly_record = input_dir / "prompt_assembly.json"
    prompt_update_decisions = input_dir / "prompt_update_decisions.json"
    supplement_snapshot = input_dir / "supplement_constraints.md"
    shutil.copy2(doc, doc_snapshot)
    companion_snapshots: list[dict[str, str]] = []
    for companion in companions:
        companion_snapshot = input_dir / companion.name
        shutil.copy2(companion, companion_snapshot)
        companion_snapshots.append({
            "role": "prerequisite",
            "source": str(companion),
            "snapshot": str(companion_snapshot),
            "sha256": _file_sha256(companion_snapshot),
            "auto_detected": companion not in explicit_companions,
        })
    if supplement_path is not None:
        # --supplement-constraints：外部补充约束文件只读复制到 inputs/，
        # EXTRACT 后据此对 constraints.json 做关系补充（add/replace）。
        shutil.copy2(supplement_path, supplement_snapshot)
    # --src：外部算子源码目录只读快照到 inputs/src_snapshot/，供
    # source-analyst 做交叉校验与失败反向推导。空则跳过源码分析。
    # 传树根时 _snapshot_operator_source 会用 doc.stem 自动定位算子目录。
    operator_src_source = ""
    operator_src_snapshot = ""
    operator_src_stats = {"files": 0, "source_files": 0, "closure_files": 0}
    if src_path is not None:
        src_snapshot = input_dir / "src_snapshot"
        src_snapshot.mkdir(parents=True, exist_ok=False)
        operator_src_stats = _snapshot_operator_source(
            src_path, src_snapshot, aclnn_name=doc.stem
        )
        operator_src_source = str(src_path)
        operator_src_snapshot = str(src_snapshot)
    if explicit_prompt:
        # --prompt 是原样复制的逃生口，不隐式追加任何 family 知识。
        shutil.copy2(prompt, prompt_snapshot)
        loaded_modules = []
    elif is_hs:
        # 预校验 torch_npu 知识库 canonical 完整性（manifest/默认集/依赖/跨 family
        # 隔离/reject_on），任一不通过即终止。
        knowledge_errors = validate_torch_npu_knowledge(TORCH_KNOWLEDGE_ROOT)
        if knowledge_errors:
            print(json.dumps(
                {"ok": False, "code": "TORCH_NPU_KNOWLEDGE_INVALID",
                 "errors": knowledge_errors},
                ensure_ascii=False, indent=2,
            ))
            return 2
        # torch_npu 使用完全独立的 baseline + knowledge 装配器；该装配器不会
        # 扫描 knowledge/aclnn，因此不会混入 ACLNN workspace/API 假设。
        loaded_modules = assemble_torch_npu_prompt(
            prompt, doc_snapshot, prompt_snapshot,
            record_path=prompt_assembly_record,
            preanalysis_path=prompt_preanalysis,
        )
    else:
        # 预校验 ACLNN 知识库 canonical 完整性：manifest/默认集/依赖/跨 family
        # 隔离/reject_on 合法性等任一不通过即终止，避免装配出不可用快照。
        knowledge_errors = validate_aclnn_knowledge(ACLNN_KNOWLEDGE_ROOT)
        if knowledge_errors:
            print(json.dumps(
                {"ok": False, "code": "ACLNN_KNOWLEDGE_INVALID",
                 "errors": knowledge_errors},
                ensure_ascii=False, indent=2,
            ))
            return 2
        # ACLNN：文档预分析 -> 知识路由 -> 适用性判断 -> 冻结快照与组装记录。
        loaded_modules = assemble_aclnn_prompt(
            prompt,
            doc_snapshot,
            prompt_snapshot,
            record_path=prompt_assembly_record,
            preanalysis_path=prompt_preanalysis,
            source_analysis_knowledge=args.source_analysis_knowledge,
        )

    prompt_update_decisions.write_text(
        json.dumps({"schema_version": "1.0", "decisions": []}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    now = datetime.now(timezone.utc).isoformat()
    state = {
        "run_id": run_id,
        "operator_doc_source": str(doc),
        "operator_doc": str(doc_snapshot),
        "companion_docs": companion_snapshots,
        "metadata_dependency_reasons": metadata_reasons,
        "ttk_plugin_required": bool(metadata_reasons and test_framework == "ttk"),
        "current_prompt_source": str(prompt),
        "current_prompt": str(prompt_snapshot),
        "current_prompt_modules": loaded_modules,
        "source_analysis_knowledge": args.source_analysis_knowledge,
        "prompt_preanalysis": str(prompt_preanalysis) if not explicit_prompt else "",
        "prompt_preanalysis_sha256": _file_sha256(prompt_preanalysis) if prompt_preanalysis.is_file() else "",
        "prompt_assembly_record": str(prompt_assembly_record) if not explicit_prompt else "",
        "prompt_assembly_record_sha256": _file_sha256(prompt_assembly_record) if prompt_assembly_record.is_file() else "",
        "current_prompt_sha256": _file_sha256(prompt_snapshot),
        "prompt_update_decisions": str(prompt_update_decisions),
        "prompt_update_proposals": [],
        "supplement_constraints_source": str(supplement_path) if supplement_path else "",
        "supplement_constraints": str(supplement_snapshot) if supplement_path else "",
        "supplement_revision": 1 if supplement_path else 0,
        "supplement_hash": _file_sha256(supplement_snapshot) if supplement_path else "",
        "last_consumed_supplement_hash": "",
        "supplement_updated_iteration": 0,
        "operator_src_source": operator_src_source,
        "operator_src_snapshot": operator_src_snapshot,
        "mode": args.mode,
        "server_config": str(server_config) if server_config else "",
        "max_iterations": args.max_iterations,
        "constraint_check": {
            "max_rounds": args.constraint_check_rounds,
            "iteration": 0,
            "current_round": 0,
            "status": "pending",
            "report": "",
        },
        "case_count": args.case_count,
        "atk_coverage": bool(args.atk_coverage and test_framework == "atk"),
        "atk_coverage_mode": args.atk_coverage_mode,
        "atk_standard": args.atk_standard,
        "atk_case_types": list(atk_case_types),
        "atk_case_types_source": atk_case_types_source,
        "atk_case_types_skipped": list(atk_case_types_skipped),
        "scenes": args.scenes or "",  # 场景预填文本（--scenes 原文；空 = 交互选择设备/场景）
        "human_constraints_upload": args.human_constraints_upload,  # 人工约束上传通道：检查点选「人工修复」后挂起等用户上传 constraints_copy.json
        "allow_fa_dim_axes_patch": False,  # FA 用例体检结论合理时是否自动改全局 dim_axes.json（默认关，需显式开启）
        "human_checkpoint_round": args.human_checkpoint_round,  # 0=禁用；>=1 时第 N 轮 constraint_extraction 失败触发人工补充检查点
        "human_checkpoint_resolved_iteration": 0,  # 已决断到的最大轮次；防上下文压缩后对同一轮重复询问
        "operator_family": operator_family,
        "test_framework": test_framework,
        "ttk_plugin": args.ttk_plugin or "",
        "ttk_plugin_root": ttk_plugin_root,
        "csv_plugin": args.csv_plugin or "",
        "hs_scenario_mode": args.hs_scenario_mode,
        "run_scope": "constraints_only" if test_framework == "constraints" else "full",
        "scene": None,  # EXTRACT 前 SCENE_SCAN 回写: {enabled, scope, device_types, selection, param_modes, selection_policy, directive, scan}
        "execution_strategy": None,  # EXTRACT 后 orchestrator 跑 classify_operator.py 回写: fusion | default
        "operator_category": None,  # fusion_comm_compute | default | None
        "operator_category_evidence": [],  # 分类证据 (规则编号 + 原文摘录)
        "current_iteration": 1,
        "state": "PLAN",
        "history": [{"state": "PLAN", "at": now}],
        "created_at": now,
        "updated_at": now,
    }
    write_initial(run_dir, state)
    print(json.dumps(
        {
            "ok": True,
            "run_id": run_id,
            "run_dir": str(run_dir),
            "operator_doc_source": str(doc),
            "operator_doc_snapshot": str(doc_snapshot),
            "companion_docs": companion_snapshots,
            "metadata_dependency_reasons": metadata_reasons,
            "ttk_plugin_required": bool(metadata_reasons and test_framework == "ttk"),
            "prompt_snapshot": str(prompt_snapshot),
            "prompt_modules": loaded_modules,
            "prompt_preanalysis": str(prompt_preanalysis) if prompt_preanalysis.is_file() else "",
            "prompt_assembly_record": str(prompt_assembly_record) if prompt_assembly_record.is_file() else "",
            "supplement_constraints_source": str(supplement_path) if supplement_path else "",
            "supplement_constraints_snapshot": str(supplement_snapshot) if supplement_path else "",
            "operator_src_source": operator_src_source,
            "operator_src_snapshot": operator_src_snapshot,
            "operator_src_stats": operator_src_stats,
            "operator_src_warning": (
                "快照命中 0 个源码文件（--src 可能是树根且未定位到算子目录）；"
                "source-analyst 将无源码可析，建议用 locate_operator_source.py "
                "确认算子目录后重传 --src。"
                if src_path is not None and operator_src_stats["source_files"] == 0
                else ""
            ),
            "mode": args.mode,
            "operator_family": operator_family,
            "test_framework": test_framework,
            "ttk_plugin": args.ttk_plugin or "",
            "ttk_plugin_root": ttk_plugin_root,
            "csv_plugin": args.csv_plugin or "",
            "hs_scenario_mode": args.hs_scenario_mode,
            "run_scope": "constraints_only" if test_framework == "constraints" else "full",
            "server_config": str(server_config) if server_config else "",
            "constraint_check_rounds": args.constraint_check_rounds,
            "human_constraints_upload": args.human_constraints_upload,
        },
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
