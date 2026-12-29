# -*- coding: UTF-8 -*-
"""主 Tensor 选择：MAX_DTYPE_COUNT_THEN_DECLARATION_ORDER。

候选为输入参数中的 Tensor / list(Tensor)，按声明 dtype 数量取最多者，并列取声明靠前者；
输出张量与联合类型参数不参与。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

SELECTOR_MAX_DTYPE_COUNT = "MAX_DTYPE_COUNT_THEN_DECLARATION_ORDER"

REASON_NO_TENSOR_INPUT = "NO_TENSOR_INPUT"
REASON_NO_DTYPE_DECLARED = "NO_DTYPE_DECLARED"


@dataclass(frozen=True)
class MainTensorChoice:
    name: str
    atk_type: str
    is_list_tensor: bool
    dtype_values: Tuple[Any, ...]
    dimension_values: Tuple[int, ...]
    decl_index: int
    dtype_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "atk_type": self.atk_type,
            "is_list_tensor": self.is_list_tensor,
            "dtype_values": [str(v) for v in self.dtype_values],
            "dimension_values": [int(v) for v in self.dimension_values],
            "decl_index": self.decl_index,
            "dtype_count": self.dtype_count,
        }


@dataclass(frozen=True)
class MainTensorSelection:
    choice: Optional[MainTensorChoice]
    candidates: Tuple[Dict[str, Any], ...]
    reason: str


def select_main_tensor(subjects: Any, *,
                       selector: str = SELECTOR_MAX_DTYPE_COUNT) -> MainTensorSelection:
    """从主体索引（SubjectIndex）中按声明顺序选主 Tensor。"""
    if selector != SELECTOR_MAX_DTYPE_COUNT:
        raise ValueError(f"unsupported main tensor selector: {selector!r}")

    candidates = []
    choices = []
    index = 0
    for name, info in (getattr(subjects, "params", None) or {}).items():
        if getattr(info, "origin", "") != "input":
            continue
        if not (getattr(info, "is_tensor", False) or getattr(info, "is_list_tensor", False)):
            continue
        dtype_values = tuple(getattr(info, "dtype_values", ()) or ())
        dimension_values = tuple(getattr(info, "dimension_values", ()) or ())
        candidates.append({
            "name": name,
            "atk_type": getattr(info, "atk_type", ""),
            "dtype_count": len(dtype_values),
            "decl_index": index,
        })
        if dtype_values:
            choices.append(MainTensorChoice(
                name=name,
                atk_type=getattr(info, "atk_type", ""),
                is_list_tensor=bool(getattr(info, "is_list_tensor", False)),
                dtype_values=dtype_values,
                dimension_values=dimension_values,
                decl_index=index,
                dtype_count=len(dtype_values),
            ))
        index += 1

    if not candidates:
        return MainTensorSelection(None, tuple(candidates), REASON_NO_TENSOR_INPUT)
    if not choices:
        return MainTensorSelection(None, tuple(candidates), REASON_NO_DTYPE_DECLARED)
    best = min(choices, key=lambda item: (-item.dtype_count, item.decl_index))
    return MainTensorSelection(best, tuple(candidates), "")
