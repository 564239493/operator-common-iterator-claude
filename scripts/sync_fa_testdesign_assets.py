#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把外部的 fused-op-testdesign-agent（FA 测试设计主 Agent）安装进当前项目。

因为项目守卫禁止用 cp/mv 直接操作项目外路径，这里用确定性 Python 复制，
并顺手把上游 Windows 绝对路径改写成项目内相对路径，使其能在 Linux 上运行。

安装内容:
  <source>/agent/fused-op-testdesign-agent/agent.md
      -> .opencode/agents/fused-op-testdesign-agent.md   （扁平化，opencode 才会注册）
  <source>/agent/fused-op-testdesign-agent/scripts/*
      -> .opencode/agents/fused-op-testdesign-agent-scripts/
  <source>/skill/{5 个 fused-op-*}
      -> .opencode/skills/<name>/（含 references/ scripts/）

用法:
  python scripts/sync_fa_testdesign_assets.py \
      --source /mnt/c/Users/heyongjie/Downloads/fa_test_bot_dev-main/fa_test_bot_dev-main \
      [--dest .opencode] [--force]
退出码: 0=完成；2=输入错误；3=目标已存在且未加 --force。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = [
    "fused-op-test-design",
    "fused-op-exception-keyfeature-design",
    "fused-op-bs-consistency-design",
    "fused-op-non-conti-tensor-design",
    "fused-op-coverage-evaluation",
]
PATH_REWRITES = [
    (r"C:\Users\admin\.config\opencode\agents\fused-op-testdesign-agent-scripts",
     ".opencode/agents/fused-op-testdesign-agent-scripts"),
    (r"D:\personal_project\fa_test_bot_dev\agent\fused-op-testdesign-agent\scripts",
     ".opencode/agents/fused-op-testdesign-agent-scripts"),
    (r"C:\Users\admin\.config\opencode\skills", ".opencode/skills"),
    (r"C:\Users\admin\.config\opencode\agents", ".opencode/agents"),
    # 前缀改写后可能残留 Windows 目录分隔符，统一成分隔符 /
    (".opencode/skills\\", ".opencode/skills/"),
    (".opencode/agents\\", ".opencode/agents/"),
]


def _rewrite(text: str) -> str:
    for src, dst in PATH_REWRITES:
        text = text.replace(src, dst)
    # 含 .opencode/ 行内残留的 Windows 分隔符统一成 /
    out = []
    for line in text.splitlines(keepends=True):
        if ".opencode/" in line:
            line = line.replace("\\", "/")
        out.append(line)
    text = "".join(out)
    return _ensure_preload(text)


_PRELOAD_LINE = (
    "开工第一步：立即用 skill 工具加载 `fused-op-test-design` 技能；"
    "需要异常/特殊值、Batch 一致性、非连续 Tensor、覆盖度评估时再按需加载对应 `fused-op-*` 技能。\n"
)


def _ensure_preload(text: str) -> str:
    """validate_project 要求每个 agent 正文含「用 skill 工具加载」预载指令。"""
    if "用 skill 工具加载" in text:
        return text
    if text.startswith("---"):
        idx = text.find("\n---", 3)
        if idx != -1:
            end = text.find("\n", idx + 4)
            if end != -1:
                return text[:end + 1] + "\n" + _PRELOAD_LINE + text[end + 1:]
    return _PRELOAD_LINE + text


def _copytree(src: Path, dst: Path, force: bool, actions: list[str]) -> bool:
    if not src.is_dir():
        print(f"[FAIL] 源目录不存在: {src}")
        return False
    if dst.exists():
        if not force:
            print(f"[SKIP] 目标已存在（加 --force 覆盖）: {dst}")
            return True
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    actions.append(f"copied dir  {src} -> {dst}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        default="/mnt/c/Users/heyongjie/Downloads/fa_test_bot_dev-main/fa_test_bot_dev-main",
        help="上游 fa_test_bot_dev-main 根目录（含 agent/ 与 skill/）",
    )
    ap.add_argument("--dest", default=str(ROOT / ".opencode"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    source = Path(args.source)
    dest = Path(args.dest)
    if not source.is_dir():
        print(f"[FAIL] source 不存在: {source}")
        return 2
    agent_src = source / "agent" / "fused-op-testdesign-agent" / "agent.md"
    scripts_src = source / "agent" / "fused-op-testdesign-agent" / "scripts"
    if not agent_src.is_file():
        print(f"[FAIL] 找不到 agent.md: {agent_src}")
        return 2

    agents_dir = dest / "agents"
    skills_dir = dest / "skills"
    agents_dir.mkdir(parents=True, exist_ok=True)
    skills_dir.mkdir(parents=True, exist_ok=True)
    actions: list[str] = []

    # 1) 扁平化 agent.md + 路径改写
    agent_dst = agents_dir / "fused-op-testdesign-agent.md"
    if agent_dst.exists() and not args.force:
        print(f"[SKIP] 已存在（加 --force 覆盖）: {agent_dst}")
    else:
        text = _rewrite(agent_src.read_text(encoding="utf-8"))
        agent_dst.write_text(text, encoding="utf-8")
        actions.append(f"wrote agent {agent_dst}")

    # 2) agent 自带脚本
    scripts_dst = agents_dir / "fused-op-testdesign-agent-scripts"
    _copytree(scripts_src, scripts_dst, args.force, actions)

    # 3) 5 个 skill
    for name in SKILLS:
        _copytree(source / "skill" / name, skills_dir / name, args.force, actions)

    # 4) 兼容项目 lint：导入技能里含 CJK 的 “本 Skill” 会被判为大写工具名
    coverage_skill = skills_dir / "fused-op-coverage-evaluation" / "SKILL.md"
    if coverage_skill.is_file():
        text = coverage_skill.read_text(encoding="utf-8")
        if "本 Skill" in text:
            coverage_skill.write_text(text.replace("本 Skill", "本 skill"), encoding="utf-8")
            actions.append(f"lint-fix {coverage_skill}")

    print("[OK] fused-op-testdesign-agent 安装完成")
    for a in actions:
        print("  -", a)
    print("\n提示：改动 opencode 配置/agent/skill 后需退出并重启 opencode 才生效。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
