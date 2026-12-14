#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""脑图文件解析工具（fused-op-testdesign-agent 专用）。

将用户提供的脑图文件解析为 markdown 嵌套列表树，供主 Agent 提取增量设计点。

支持格式:
  .xmind   XMind 2020+/Zen（ZIP + content.json）与 XMind 8（ZIP + content.xml）
  .emmx    MindMaster/亿图脑图（ZIP 或 XML，启发式主题树探测）
  .opml    OPML 大纲
  .md/.markdown/.txt   缩进大纲文本（尽力解析）

输出:
  markdown 文件，包含：来源信息、解析策略、节点统计（含 labels/markers 汇总）、
  嵌套列表主题树（节点标注 [labels: ...] [marker: ...] 与备注块）。

用法:
  python parse_mindmap.py --input 脑图.xmind --output mindmap_tree.md
"""

import argparse
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

# ---------------------------------------------------------------------------
# 通用配置
# ---------------------------------------------------------------------------

JSON_TITLE_KEYS = ("title", "text", "name", "topicTitle")
JSON_CHILDREN_KEYS = ("children", "topics", "subTopics", "subtopics",
                      "childrenTopics", "childTopics", "childNodes", "nodes")
XML_TITLE_ATTRS = ("text", "title", "name")
XML_TITLE_CHILD_TAGS = ("title", "text", "name", "plain")
XML_NOTE_CHILD_TAGS = ("notes", "note", "plain-note", "plainnote", "plain", "comment")
XML_LABEL_CHILD_TAGS = ("labels", "label")
# 这些标签本身是"标题/标注载体"或容器，不作为主题节点（防止与宿主 topic 重复）
XML_NON_TOPIC_TAGS = frozenset([
    "title", "text", "name", "label", "labels",
    "note", "notes", "plain-note", "plainnote", "plain", "comment",
    "marker", "markers", "marker-ref", "markerref", "marker-refs", "markerrefs",
    "topics", "children", "children-topics",
])


def _stdout_utf8():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 节点模型
# ---------------------------------------------------------------------------

class Node:
    __slots__ = ("title", "labels", "markers", "note", "children")

    def __init__(self, title):
        self.title = title or "(无标题)"
        self.labels = []
        self.markers = []
        self.note = ""
        self.children = []


def tree_stats(roots):
    """统计节点数 / 最大深度 / labels / markers。"""
    total = 0
    max_depth = 0
    labels = {}
    markers = {}

    def walk(node, depth):
        nonlocal total, max_depth
        total += 1
        max_depth = max(max_depth, depth)
        for lb in node.labels:
            labels[lb] = labels.get(lb, 0) + 1
        for mk in node.markers:
            markers[mk] = markers.get(mk, 0) + 1
        for ch in node.children:
            walk(ch, depth + 1)

    for r in roots:
        walk(r, 1)
    return {"nodes": total, "max_depth": max_depth,
            "labels": labels, "markers": markers}


def render_tree(roots, sheet_headers=None):
    """渲染为 markdown 嵌套列表。sheet_headers: 与 roots 等长的分节标题（可None）。"""
    lines = ["## 主题树", ""]

    def emit(node, depth, out):
        indent = "  " * depth
        tags = ""
        if node.labels:
            tags += " [labels: {}]".format(", ".join(node.labels))
        if node.markers:
            tags += " [marker: {}]".format(", ".join(node.markers))
        out.append("{}- {}{}".format(indent, node.title, tags))
        if node.note:
            for ln in node.note.strip().splitlines():
                out.append("{}  > note: {}".format(indent, ln))
        for ch in node.children:
            emit(ch, depth + 1, out)

    for idx, root in enumerate(roots):
        if sheet_headers:
            lines.append("### {}".format(sheet_headers[idx]))
            lines.append("")
        emit(root, 0, lines)
        lines.append("")
    return lines


# ---------------------------------------------------------------------------
# 解析策略 1：XMind content.json（XMind 2020+/Zen）
# ---------------------------------------------------------------------------

def parse_xmind_json(data):
    """解析 XMind content.json。返回 (roots, sheet_titles)。"""
    obj = json.loads(data)
    if isinstance(obj, dict):
        obj = [obj]
    if not isinstance(obj, list):
        raise ValueError("content.json 顶层不是列表/对象")

    roots, sheet_titles = [], []
    for sheet in obj:
        if not isinstance(sheet, dict):
            continue
        sheet_titles.append(str(sheet.get("title") or "Sheet {}".format(len(sheet_titles) + 1)))
        topic = sheet.get("rootTopic")
        if isinstance(topic, dict):
            roots.append(_xmind_json_topic(topic))
    if not roots:
        raise ValueError("content.json 中未找到 rootTopic")
    return roots, sheet_titles


def _xmind_json_topic(d):
    node = Node(str(d.get("title") or "").strip() or "(无标题)")
    node.labels = [str(x) for x in (d.get("labels") or []) if str(x).strip()]
    node.markers = []
    for m in (d.get("markers") or []):
        if isinstance(m, dict):
            mid = str(m.get("markerId") or m.get("id") or "").strip()
            if mid:
                node.markers.append(mid)
        elif isinstance(m, str) and m.strip():
            node.markers.append(m.strip())
    notes = d.get("notes")
    if isinstance(notes, dict):
        plain = notes.get("plain")
        if isinstance(plain, dict):
            node.note = str(plain.get("content") or "")
        elif isinstance(plain, str):
            node.note = plain
    elif isinstance(notes, str):
        node.note = notes

    children = d.get("children")
    kids = []
    if isinstance(children, dict):
        for key in ("attached", "detached"):
            v = children.get(key)
            if isinstance(v, list):
                kids.extend(x for x in v if isinstance(x, dict))
    elif isinstance(children, list):
        kids.extend(x for x in children if isinstance(x, dict))
    for k in kids:
        node.children.append(_xmind_json_topic(k))
    return node


# ---------------------------------------------------------------------------
# 解析策略 2：XML 标题森林（XMind 8 content.xml / OPML / MindMaster XML 通用）
# ---------------------------------------------------------------------------

def _local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _build_parent_map(root):
    pm = {}
    for parent in root.iter():
        for child in parent:
            pm[child] = parent
    return pm


def _is_ancestor(a, b, pm):
    cur = b
    while cur is not None:
        if cur is a:
            return True
        cur = pm.get(cur)
    return False


def _xml_extract_title(el):
    for attr in XML_TITLE_ATTRS:
        v = el.get(attr)
        if v and v.strip():
            return v.strip()
    for child in el:
        if _local(child.tag).lower() in XML_TITLE_CHILD_TAGS:
            t = (child.text or "").strip()
            if t:
                return t
    if el.text and el.text.strip() and len(el) == 0:
        return el.text.strip()
    return None


def _xml_extract_extra(el):
    labels, markers, note = [], [], ""
    # OPML 备注属性 _note
    note_attr = el.get("_note") or el.get("note")
    if note_attr and note_attr.strip():
        note = note_attr.strip()
    for child in el:
        ctag = _local(child.tag).lower()
        if ctag in ("label",):
            t = (child.text or el.get("label") or "").strip()
            if t:
                labels.append(t)
        elif ctag == "labels":
            for sub in child.iter():
                if _local(sub.tag).lower() == "label":
                    t = (sub.text or "").strip()
                    if t:
                        labels.append(t)
        elif ctag in ("marker-ref", "markerref", "marker"):
            mid = child.get("marker-id") or child.get("markerId") or (child.text or "").strip()
            if mid:
                markers.append(mid)
        elif ctag in ("marker-refs", "markerrefs", "markers"):
            for sub in child.iter():
                mid = sub.get("marker-id") or sub.get("markerId") or (sub.text or "").strip()
                if mid:
                    markers.append(mid)
        elif ctag in XML_NOTE_CHILD_TAGS:
            # 备注文本可能在子元素中（如 <notes><plain-note>...</plain-note></notes>）
            parts = []
            if child.text and child.text.strip():
                parts.append(child.text.strip())
            for sub in child.iter():
                st = (sub.text or "").strip()
                if st:
                    parts.append(st)
            if parts:
                note = "\n".join(parts)
    if not labels:
        lv = el.get("labels")
        if lv and lv.strip():
            labels = [x.strip() for x in re.split(r"[;；,，]", lv) if x.strip()]
    return labels, markers, note


def parse_xml_forest(data):
    """通用 XML 主题树解析：收集所有"有标题"的元素，按祖先链构建森林。"""
    root = ET.fromstring(data)
    pm = _build_parent_map(root)

    titled = []
    for el in root.iter():
        if _local(el.tag).lower() in XML_NON_TOPIC_TAGS:
            continue  # 标题/标注载体元素不作为主题节点
        t = _xml_extract_title(el)
        if t is not None:
            titled.append((el, t))
    if not titled:
        raise ValueError("XML 中未找到任何带标题的节点")

    forest = []
    stack = []
    for el, title in titled:
        node = Node(title)
        node.labels, node.markers, node.note = _xml_extract_extra(el)
        while stack and not _is_ancestor(stack[-1][0], el, pm):
            stack.pop()
        if stack:
            stack[-1][1].children.append(node)
        else:
            forest.append(node)
        stack.append((el, node))

    # 树太浅且根很多（可能是按平铺误判）时，仅保留包含子孙最多的前若干根
    if len(forest) > 1:
        def size(n):
            return 1 + sum(size(c) for c in n.children)
        forest.sort(key=size, reverse=True)
        if size(forest[0]) >= max(2, len(titled) // 2):
            forest = forest[:1]
    return forest


# ---------------------------------------------------------------------------
# 解析策略 3：启发式 JSON 主题树（MindMaster .emmx 等）
# ---------------------------------------------------------------------------

def _norm_json_topic(d):
    """尝试将 dict 规整为 Node；不匹配返回 None。"""
    if not isinstance(d, dict):
        return None
    title = None
    for k in JSON_TITLE_KEYS:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            title = v.strip()
            break
    kids = []
    for k in JSON_CHILDREN_KEYS:
        v = d.get(k)
        if isinstance(v, list):
            kids.extend(x for x in v if isinstance(x, (dict, list)))
        elif isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, list):
                    kids.extend(x for x in vv if isinstance(x, (dict, list)))
    if title is None and not kids:
        return None
    node = Node(title or "(无标题)")
    labels = d.get("labels")
    if isinstance(labels, list):
        node.labels = [str(x) for x in labels if str(x).strip()]
    elif isinstance(labels, str) and labels.strip():
        node.labels = [labels.strip()]
    notes = d.get("notes") or d.get("note")
    if isinstance(notes, dict):
        plain = notes.get("plain") or notes.get("content")
        if isinstance(plain, dict):
            node.note = str(plain.get("content") or "")
        elif isinstance(plain, str):
            node.note = plain
    elif isinstance(notes, str):
        node.note = notes
    for k in kids:
        if isinstance(k, list):
            for kk in k:
                child = _norm_json_topic(kk)
                if child:
                    node.children.append(child)
        else:
            child = _norm_json_topic(k)
            if child:
                node.children.append(child)
    return node


def parse_json_heuristic(data):
    """在任意 JSON 结构中探测最大主题树。"""
    obj = json.loads(data)

    candidates = []  # (subtree_size, node)

    def collect(o):
        if isinstance(o, list):
            for x in o:
                collect(x)
            return
        if not isinstance(o, dict):
            return
        node = _norm_json_topic(o)
        if node is not None:
            candidates.append((_count_nodes(node), node))
        for v in o.values():
            collect(v)

    def _count_nodes(n):
        return 1 + sum(_count_nodes(c) for c in n.children)

    collect(obj)
    if not candidates:
        raise ValueError("JSON 中未探测到主题树结构")
    candidates.sort(key=lambda x: x[0], reverse=True)
    best_size, best = candidates[0]
    if best_size < 2:
        raise ValueError("JSON 探测到的主题树仅 1 个节点，疑似无效")
    # 无标题根节点提升：单子节点时逐级上提；仍无标题则显示为"(根)"
    while best.title == "(无标题)" and len(best.children) == 1:
        best = best.children[0]
    if best.title == "(无标题)":
        best.title = "(根)"
    return [best]


# ---------------------------------------------------------------------------
# 解析策略 4：markdown / 纯文本大纲
# ---------------------------------------------------------------------------

def parse_outline(text):
    """解析 markdown/缩进大纲：标题行(#..)定层，列表行按缩进相对定层。"""
    roots = []
    heading_stack = []          # (level, node)
    list_stack = []             # (indent, node)

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        s = line.strip()
        node = None
        m = re.match(r"^(#{1,9})\s+(.*)$", s)
        if m:
            depth = len(m.group(1))
            node = Node(m.group(2).strip())
            while heading_stack and heading_stack[-1][0] >= depth:
                heading_stack.pop()
            if heading_stack:
                heading_stack[-1][1].children.append(node)
            else:
                roots.append(node)
            heading_stack.append((depth, node))
            list_stack = []
            continue
        m = re.match(r"^([-*+]|\d+[.)])\s+(.*)$", s)
        if m:
            indent = len(line) - len(line.lstrip())
            title = m.group(2).strip()
            # 去掉行内 markdown 强调符，保留纯文本
            title = re.sub(r"\*\*?([^*]*)\*\*?", r"\1", title)
            note = ""
            nm = re.search(r"`([^`]*)`", title)
            node = Node(title)
            while list_stack and list_stack[-1][0] >= indent:
                list_stack.pop()
            if list_stack:
                list_stack[-1][1].children.append(node)
            elif heading_stack:
                heading_stack[-1][1].children.append(node)
            else:
                roots.append(node)
            list_stack.append((indent, node))
            continue
        # 普通文本行：归属到最近节点作为备注/正文（去掉行首引用符）
        plain = re.sub(r"^>\s?", "", s)
        if list_stack:
            if list_stack[-1][1].note:
                list_stack[-1][1].note += "\n" + plain
            else:
                list_stack[-1][1].note = plain
        elif heading_stack:
            if heading_stack[-1][1].note:
                heading_stack[-1][1].note += "\n" + plain
            else:
                heading_stack[-1][1].note = plain

    if not roots:
        raise ValueError("大纲文本中未解析出任何标题/列表节点")
    return roots


# ---------------------------------------------------------------------------
# 格式探测与调度
# ---------------------------------------------------------------------------

def _try_zip_members(path):
    """按优先级在 ZIP 成员中探测主题树，返回 (strategy, roots, sheet_titles)。"""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        # XMind 新版
        if "content.json" in names:
            return "xmind-json", *parse_xmind_json(z.read("content.json").decode("utf-8"))
        # XMind 8
        if "content.xml" in names:
            return "xmind-xml", parse_xml_forest(z.read("content.xml").decode("utf-8")), None
        # 启发式：优先 content/document 命名的 json，其次任意 json，最后 xml
        def prio(n):
            nlow = n.lower()
            base = 0
            if "content" in nlow or "document" in nlow:
                base -= 2
            if nlow.endswith(".json"):
                base -= 1
            return base
        best = None
        for name in sorted(names, key=prio):
            if name.endswith("/"):
                continue
            low = name.lower()
            try:
                raw = z.read(name)
                if low.endswith(".json"):
                    roots = parse_json_heuristic(raw.decode("utf-8", errors="strict"))
                elif low.endswith(".xml"):
                    roots = parse_xml_forest(raw.decode("utf-8", errors="strict"))
                else:
                    continue
                size = tree_stats(roots)["nodes"]
                if best is None or size > best[0]:
                    best = (size, "zip-heuristic:{}".format(name), roots, None)
            except Exception:
                continue
        if best and best[0] >= 2:
            return best[1], best[2], best[3]
    raise ValueError("ZIP 中未找到可解析的主题树成员")


def parse_file(path):
    """主入口：探测格式并解析。返回 (strategy, roots, sheet_titles)。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError("文件不存在: {}".format(path))
    suffix = p.suffix.lower()

    if zipfile.is_zipfile(str(p)):
        return _try_zip_members(str(p))

    raw_bytes = p.read_bytes()
    text = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("无法解码文件（尝试 utf-8/gb18030 均失败）")

    if suffix in (".md", ".markdown", ".txt"):
        return "markdown-outline", parse_outline(text), None
    if suffix == ".opml" or text.lstrip().startswith("<?xml"):
        return "xml-forest", parse_xml_forest(text), None
    # 裸 JSON
    st = text.lstrip()
    if st.startswith("{") or st.startswith("["):
        return "json-heuristic", parse_json_heuristic(text), None
    # 最后按大纲文本兜底
    return "markdown-outline", parse_outline(text), None


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

def write_report(path, source, strategy, roots, sheet_titles):
    stats = tree_stats(roots)
    lines = ["# 脑图解析结果", ""]
    lines.append("- 来源文件: {}".format(source))
    lines.append("- 解析策略: {}".format(strategy))
    lines.append("- 节点总数: {}（最大深度 {}）".format(stats["nodes"], stats["max_depth"]))
    if stats["labels"]:
        lv = ", ".join("{}×{}".format(k, v) for k, v in sorted(stats["labels"].items()))
        lines.append("- labels: {}".format(lv))
    else:
        lines.append("- labels: 无")
    if stats["markers"]:
        mv = ", ".join("{}×{}".format(k, v) for k, v in sorted(stats["markers"].items()))
        lines.append("- markers: {}".format(mv))
    else:
        lines.append("- markers: 无")
    lines.append("")
    lines.extend(render_tree(roots, sheet_titles if sheet_titles else None))

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return stats


def main():
    _stdout_utf8()
    ap = argparse.ArgumentParser(description="脑图文件解析：xmind/emmx/opml/md → markdown 主题树")
    ap.add_argument("--input", required=True, help="脑图文件路径（.xmind/.emmx/.opml/.md/.txt）")
    ap.add_argument("--output", required=True, help="输出 markdown 路径")
    args = ap.parse_args()

    errors = []
    try:
        strategy, roots, sheet_titles = parse_file(args.input)
    except Exception as e:  # noqa: BLE001
        errors.append("{}: {}".format(type(e).__name__, e))
        print("[FAIL] 解析失败：{}".format("; ".join(errors)), file=sys.stderr)
        print("请将脑图导出为 .xmind（推荐）或 markdown 大纲后重试。", file=sys.stderr)
        return 1

    stats = write_report(args.output, args.input, strategy, roots, sheet_titles)
    print("[OK] strategy={} nodes={} max_depth={}".format(
        strategy, stats["nodes"], stats["max_depth"]))
    print("[OK] 输出: {}".format(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
