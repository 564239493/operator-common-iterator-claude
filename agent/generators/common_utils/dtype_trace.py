"""按阶段输出参数属性快照与差异的调试埋点。

只写 DEBUG 日志，不改变任何生成行为；内部异常一律吞掉，避免拖垮主流程。
机制：在每个阶段从**内存对象**取一次属性快照，与上一阶段快照做差，只输出变化项；
不做日志文本解析。阶段命名：combination -> case_built -> prefilter -> z3_done -> final。
与具体算子无关：不预设参数名与属性名，均由调用方传入。
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

STAGE_TAG = "[attr-trace]"
DEFAULT_ATTRS: Tuple[str, ...] = ("dtype",)
MAX_PARAMS = 8
MAX_CHANGES = 12
VALUE_WIDTH = 24
FINAL_STAGE = "final"

_SNAPSHOTS: Dict[str, Dict[str, str]] = {}
_SNAPSHOT_LOCK = threading.Lock()


def _debug_enabled(logger: Any) -> bool:
    """判断 logger 是否允许 DEBUG 输出（不可判定时按允许处理）。

    :param logger: 调用方 logger（可能是包装类）
    :return: True 表示需要采集并输出
    """
    for candidate in (logger, getattr(logger, "logger", None)):
        checker = getattr(candidate, "isEnabledFor", None)
        if callable(checker):
            try:
                return bool(checker(logging.DEBUG))
            except Exception:
                return True
    getter = getattr(logger, "_get_real_logger", None)
    if callable(getter):
        try:
            return _debug_enabled(getter())
        except Exception:
            return True
    return True


def _iter_entries(value: Any) -> List[Any]:
    """把可能是嵌套 list 的容器摊平成条目列表。

    :param value: 容器（list/tuple 或单元素）
    :return: 条目列表
    """
    flattened: List[Any] = []
    for entry in value or []:
        if isinstance(entry, (list, tuple)):
            flattened.extend(entry)
        else:
            flattened.append(entry)
    return flattened


def _normalize(value: Any) -> str:
    """把属性值转成可比较、可打印的短字符串。

    :param value: 原始取值（可能是 list/None/标量）
    :return: 归一化字符串
    """
    if isinstance(value, (list, tuple)):
        text = "[{}]".format(",".join(str(item) for item in value))
    else:
        text = str(value)
    return text if len(text) <= VALUE_WIDTH else text[:VALUE_WIDTH] + "…"


def _snapshot_of_case(case: Any, attrs: Sequence[str]) -> Dict[str, str]:
    """采集用例对象在指定属性上的快照。

    :param case: 用例对象（含 inputs）
    :param attrs: 要采集的属性名
    :return: {"参数.属性": 归一化取值}
    """
    snapshot: Dict[str, str] = {}
    for item in _iter_entries(getattr(case, "inputs", None)):
        name = getattr(item, "name", None)
        if not name:
            continue
        for attr in attrs:
            if not hasattr(item, attr):
                continue
            snapshot["{}.{}".format(name, attr)] = _normalize(getattr(item, attr))
    return snapshot


def _snapshot_of_combination(combination: Dict[str, Any], attrs: Sequence[str]) -> Dict[str, str]:
    """采集组合行在指定属性上的快照。

    :param combination: {参数名: 参数属性对象}
    :param attrs: 要采集的属性名
    :return: {"参数.属性": 归一化取值}
    """
    snapshot: Dict[str, str] = {}
    for name, prop in (combination or {}).items():
        if not name:
            continue
        for attr in attrs:
            if not hasattr(prop, attr):
                continue
            snapshot["{}.{}".format(name, attr)] = _normalize(getattr(prop, attr))
    return snapshot


def _format_snapshot(snapshot: Dict[str, str], max_params: int) -> str:
    """把快照格式化为一行摘要。

    :param snapshot: {"参数.属性": 取值}
    :param max_params: 最多展示条数
    :return: 展示文本
    """
    items = ["{}={}".format(key, value) for key, value in list(snapshot.items())[:max_params]]
    if len(snapshot) > max_params:
        items.append("…(+{})".format(len(snapshot) - max_params))
    return "[{}]".format(", ".join(items)) if items else "[]"


def _format_diff(previous: Dict[str, str], current: Dict[str, str], max_changes: int) -> str:
    """计算并格式化两个快照之间的差异。

    :param previous: 上一阶段快照
    :param current: 当前快照
    :param max_changes: 最多展示条数
    :return: 展示文本
    """
    changes = [
        "{}: {}→{}".format(key, previous[key], current[key])
        for key in current
        if key in previous and previous[key] != current[key]]
    changes.extend("{}: <none>→{}".format(key, current[key])
                   for key in current if key not in previous)
    changes.extend("{}: {}→<none>".format(key, previous[key])
                   for key in previous if key not in current)
    if len(changes) > max_changes:
        shown = changes[:max_changes]
        shown.append("…(+{})".format(len(changes) - max_changes))
        changes = shown
    return "[{}]".format(", ".join(changes)) if changes else "[]"


def reset(key: Optional[str] = None) -> None:
    """清理快照（key 为 None 时清空全部）。

    :param key: 要清理的用例键
    :return: None
    """
    with _SNAPSHOT_LOCK:
        if key is None:
            _SNAPSHOTS.clear()
        else:
            _SNAPSHOTS.pop(key, None)


def trace(stage: str, logger: Any, case: Any = None, combination: Dict[str, Any] = None,
          extra: str = "", attrs: Sequence[str] = DEFAULT_ATTRS, diff: bool = True,
          key: Optional[str] = None, max_params: int = MAX_PARAMS,
          max_changes: int = MAX_CHANGES) -> None:
    """采集并输出某阶段的参数属性快照/差异（DEBUG 级，异常静默）。

    示例数据：
        trace("z3_done", logger, case=case, key="case:12")
        -> "[attr-trace] stage=z3_done case_index=12 changed=[参数A.dtype: int8→fp16]"
    :param stage: 阶段名（combination / case_built / prefilter / z3_done / final）
    :param logger: 调用方模块的 logger
    :param case: 用例对象（优先）
    :param combination: 组合行（case 缺失时回退）
    :param extra: 附加信息（如 case_index）
    :param attrs: 要跟踪的属性名集合
    :param diff: True 时只输出与上一阶段的差异；False 时输出全量快照
    :param key: 用例键（跨阶段一致才能做差；缺省按对象身份推断）
    :param max_params: 全量快照最多展示条数
    :param max_changes: 差异最多展示条数
    :return: None
    """
    try:
        if not attrs or not _debug_enabled(logger):
            return
        snapshot = _snapshot_of_case(case, attrs) if case is not None else {}
        if not snapshot:
            snapshot = _snapshot_of_combination(combination, attrs)
        identity = key or "obj:{}".format(id(case) if case is not None else id(combination))
        with _SNAPSHOT_LOCK:
            previous = _SNAPSHOTS.get(identity)
            if stage == FINAL_STAGE:
                _SNAPSHOTS.pop(identity, None)
            else:
                _SNAPSHOTS[identity] = snapshot
        if diff and previous is not None:
            body = "changed={}".format(_format_diff(previous, snapshot, max_changes))
        else:
            body = "snapshot={}".format(_format_snapshot(snapshot, max_params))
        message = "{} stage={} {}".format(STAGE_TAG, stage, body)
        if extra:
            message = "{} {}".format(message, extra)
        logger.debug(message)
    except Exception:
        return