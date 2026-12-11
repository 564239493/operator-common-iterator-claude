"""合法簇元组枚举：把「一组互相牵连的列」的可行取值先算出来，供构造式生成使用。

背景：本算子的约束集可行域极稀疏（随机采样 3,000 行 0 通过），逐属性回溯填充几乎必然
在深层失败并反复重算前缀。若先把「紧耦合的列」（簇）上的合法元组枚举出来，后续生成
就可以从必然合法的元组出发，把搜索问题变成查表问题。

设计约束：
- 剪枝只用「引用列全部落在簇内」的约束——这是**安全的下界**（弱剪枝只会多枚举，不会漏解），
  同时避免在每一层去求值那些引用了簇外列、注定不可判定的长表达式（性能关键）。
- 列序按域大小升序，小域先试以更早剪枝。
- 枚举带节点数与墙钟双上限，超限返回已枚举到的部分并标记 truncated，调用方据此告警。
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.generators.common_utils.logger_util import LazyLogger

from agent.generators.operator_param_combine.combination_result_generator.engine import build_constraint

logger = LazyLogger()


def _log(level: str, msg: str, *args) -> None:
    """日志未初始化时静默：库代码不应因为调用方没 init_logger 而失败。"""
    try:
        getattr(logger, level)(msg, *args)
    except RuntimeError:
        pass

MIN_BRANCHES = 20          # 支数达到该值才认为「大析取」，其引用列进入簇
MAX_NODES = 500_000        # 节点上限：防止组合爆炸挂死
TIMEOUT_S = 30.0           # 墙钟上限：超限返回部分结果


def _safe_parse(expr: str) -> Optional[ast.AST]:
    try:
        return ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None


def _columns_of(node: ast.AST) -> List[str]:
    """表达式引用的列名（param.attr -> param_attr），保持出现顺序。"""
    columns: List[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
            column = sub.value.id + "_" + sub.attr
            if column not in columns:
                columns.append(column)
    return columns


def select_cluster(constraints: List[str], parameters: Dict[str, Any]) -> List[str]:
    """取「支数 >= MIN_BRANCHES 的析取」所引用列的并集。

    :param constraints: 约束表达式列表
    :param parameters: {param: {attr: [values]}}，用于过滤掉不存在值域的列
    :return: 簇列名列表；没有大析取时返回空列表（调用方应回退到原 DFS）
    """
    domains = _column_domains(parameters)
    cluster: List[str] = []
    for expr in constraints:
        tree = _safe_parse(expr)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)):
                continue
            if len(node.values) < MIN_BRANCHES:
                continue
            for column in _columns_of(node):
                if column in domains and column not in cluster:
                    cluster.append(column)
    return cluster


def _column_domains(parameters: Dict[str, Any]) -> Dict[str, List[Any]]:
    domains: Dict[str, List[Any]] = {}
    for param, attrs in (parameters or {}).items():
        if not isinstance(attrs, dict):
            continue
        for attr, values in attrs.items():
            if isinstance(values, list) and values:
                domains[param + "_" + attr] = list(values)
    return domains


def enumerate_cluster_tuples(
        parameters: Dict[str, Any],
        constraints: List[str],
        cluster: List[str],
        *,
        timeout_s: float = TIMEOUT_S,
        max_nodes: int = MAX_NODES,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """在簇上用带剪枝 DFS 枚举合法元组。

    :return: (tuples, stats)；stats 含 nodes / truncated / elapsed
    """
    domains = _column_domains(parameters)
    cluster = [column for column in cluster if column in domains]
    usable = [
        expr for expr in constraints
        if _safe_parse(expr) is not None
        and _columns_of(_safe_parse(expr))
        and set(_columns_of(_safe_parse(expr))) <= set(cluster)
    ]
    constraint = build_constraint(tuple(usable)) if usable else None
    order = sorted(cluster, key=lambda column: len(domains[column]))

    context: Dict[str, Dict[str, Any]] = {}
    assignment: Dict[str, Any] = {}
    tuples: List[Dict[str, Any]] = []
    start = time.monotonic()
    state = {"nodes": 0, "truncated": False}

    def dfs(depth: int) -> None:
        if state["truncated"]:
            return
        if depth == len(order):
            tuples.append(dict(assignment))
            return
        column = order[depth]
        param, attr = column.split("_", 1)
        for value in domains[column]:
            state["nodes"] += 1
            if state["nodes"] > max_nodes or (time.monotonic() - start) > timeout_s:
                state["truncated"] = True
                return
            context.setdefault(param, {})[attr] = value
            assignment[column] = value
            # 只在「确定违反」时剪枝：不可判定（依赖未绑定）一律放行
            if constraint is None or constraint.evaluate(context):
                dfs(depth + 1)
            del assignment[column]
            del context[param][attr]
            if not context[param]:
                del context[param]

    dfs(0)
    stats = {
        "nodes": state["nodes"],
        "truncated": state["truncated"],
        "elapsed": round(time.monotonic() - start, 3),
        "usable_constraints": len(usable),
    }
    _log(
        "info",
        "[joint-cluster] cluster=%d tuples=%d nodes=%d truncated=%s elapsed=%.2fs usable=%d",
        len(order), len(tuples), stats["nodes"], stats["truncated"], stats["elapsed"],
        stats["usable_constraints"])
    return tuples, stats


@dataclass(frozen=True)
class ClusterIndex:
    """簇元组容器：列名 + 合法元组（已按字典序排序，保证跨次运行一致）。"""

    columns: Tuple[str, ...]
    tuples: Tuple[Dict[str, Any], ...]
    stats: Dict[str, Any]

    def __post_init__(self) -> None:
        # 元组表可能有上万个元素，rng.sample 需要序列；每次调用都 list() 一遍是纯浪费，
        # 因此在构造时缓存一次（frozen dataclass 只能这样写入私有属性）。
        object.__setattr__(self, "_flat_tuples", list(self.tuples))

    def sample(self, rng, size: int) -> List[Dict[str, Any]]:
        """按需抽样；元组数不超过 size 时返回全部（二者都只做浅拷贝，不再重建整表）。"""
        flat = self._flat_tuples
        if len(flat) <= size:
            return list(flat)
        return rng.sample(flat, size)


CACHE_VERSION = 1


def _cache_path(cache_dir: str, constraints: List[str], cluster: List[str]) -> str:
    key = hashlib.sha256(("\n".join(constraints)).encode("utf-8")).hexdigest()[:16]
    return os.path.join(cache_dir, "cluster_v{}_{}_{}.json".format(CACHE_VERSION, key, len(cluster)))


def build_cluster_index(
        parameters: Dict[str, Any],
        constraints: List[str],
        *,
        timeout_s: float = TIMEOUT_S,
        max_nodes: int = MAX_NODES,
        cache_dir: Optional[str] = None,
) -> Optional[ClusterIndex]:
    """选簇 + 枚举；簇为空、枚举为空或输入不可用时返回 None（调用方回退旧路径）。

    :param cache_dir: 非空时按「约束内容哈希 + 簇列数 + 算法版本」缓存枚举结果，
        命中直接读盘，避免每次运行都重付约 24 s 的枚举成本。
    """
    if not parameters or not constraints:
        return None
    cluster = select_cluster(constraints, parameters)
    if not cluster:
        _log("info", "[joint-cluster] 未发现大析取，构造式生成不可用")
        return None
    cache_file = None
    if cache_dir:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            cache_file = _cache_path(cache_dir, constraints, cluster)
        except OSError:
            cache_file = None
    if cache_file and os.path.exists(cache_file):
        try:
            payload = json.loads(Path(cache_file).read_text(encoding="utf-8"))
            if payload.get("version") == CACHE_VERSION and payload.get("columns") == cluster:
                _log("info", "[joint-cluster] 命中缓存 {}（tuples=%d）", cache_file,
                     len(payload.get("tuples") or ()))
                return ClusterIndex(
                    columns=tuple(cluster),
                    tuples=tuple(payload["tuples"]),
                    stats=dict(payload.get("stats") or {}),
                )
            _log("warning", "[joint-cluster] 缓存失效（version/columns 不匹配），重新枚举")
        except (OSError, ValueError, KeyError) as exc:
            _log("warning", "[joint-cluster] 缓存读取失败（%s），重新枚举", exc)
    tuples, stats = enumerate_cluster_tuples(
        parameters, constraints, cluster, timeout_s=timeout_s, max_nodes=max_nodes)
    if not tuples:
        _log("warning", "[joint-cluster] 枚举结果为空（truncated=%s），回退旧路径", stats["truncated"])
        return None
    tuples.sort(key=lambda item: tuple(str(item[column]) for column in cluster))
    if cache_file:
        try:
            Path(cache_file).write_text(json.dumps(
                {"version": CACHE_VERSION, "columns": cluster, "tuples": tuples, "stats": stats},
                ensure_ascii=False), encoding="utf-8")
            _log("info", "[joint-cluster] 枚举结果已缓存 {}", cache_file)
        except OSError as exc:
            _log("warning", "[joint-cluster] 缓存写入失败（%s），本次不使用缓存", exc)
    return ClusterIndex(columns=tuple(cluster), tuples=tuple(tuples), stats=stats)
