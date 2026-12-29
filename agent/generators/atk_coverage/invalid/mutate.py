# -*- coding: UTF-8 -*-
"""INVALID 单点改动：只改一个参数的一个属性，并同步派生字段。"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.generators.common_utils.data_handle_utils import DataHandleUtil
from agent.generators.operator_param_models.case_generate import eval_storage_layout

from ..common import flatten_inputs


@dataclass
class MutationResult:
    payload: Dict[str, Any]
    param: str
    field: str
    before: Optional[Dict[str, Any]]
    after: Optional[Dict[str, Any]]
    outputs_before: Any = None
    outputs_after: Any = None

    def change(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "param": self.param,
            "field": self.field,
            "before": self.before,
            "after": self.after,
        }
        if self.outputs_before != self.outputs_after:
            payload["outputs_before"] = self.outputs_before
            payload["outputs_after"] = self.outputs_after
        return payload


def find_entry(payload: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    for entry in flatten_inputs((payload or {}).get("inputs")):
        if isinstance(entry, dict) and entry.get("name") == name:
            return entry
    return None


def _remove_from_inputs(items: Any, name: str) -> Any:
    result: List[Any] = []
    if not isinstance(items, list):
        return items
    for item in items:
        if isinstance(item, list):
            cleaned = _remove_from_inputs(item, name)
            if cleaned:
                result.append(cleaned)
            continue
        if isinstance(item, dict) and item.get("name") == name:
            continue
        result.append(item)
    return result


def remove_param(payload: Dict[str, Any], name: str, *, is_output: bool = False) -> MutationResult:
    new_payload = copy.deepcopy(payload)
    entry = find_entry(new_payload, name)
    before = copy.deepcopy(entry) if entry is not None else None
    outputs_before = new_payload.get("outputs")
    new_payload["inputs"] = _remove_from_inputs(new_payload.get("inputs"), name)
    outputs_after = outputs_before
    if is_output and isinstance(outputs_before, str):
        names = [part.strip() for part in outputs_before.split(",") if part.strip()]
        names = [item for item in names if item != name]
        outputs_after = ",".join(names)
        new_payload["outputs"] = outputs_after
    return MutationResult(
        payload=new_payload,
        param=name,
        field="presence",
        before=before,
        after=None,
        outputs_before=outputs_before,
        outputs_after=outputs_after,
    )


def _perm(entry: Dict[str, Any]) -> Optional[List[int]]:
    if not entry.get("is_transpose"):
        return None
    perm = entry.get("transpose_id")
    shape = entry.get("shape")
    if not isinstance(perm, list) or not isinstance(shape, list) or not shape:
        return None
    rank = len(shape[0]) if isinstance(shape[0], list) else len(shape)
    if len(perm) != rank or sorted(perm) != list(range(rank)):
        return None
    return list(perm)


def _permute_shape(shape: Any, perm: List[int]) -> Any:
    if isinstance(shape, list) and shape and isinstance(shape[0], list):
        return [_permute_shape(sub, perm) for sub in shape]
    if isinstance(shape, list) and len(shape) == len(perm):
        return [shape[index] for index in perm]
    return shape


def _inverse_permute_shape(shape: Any, perm: List[int]) -> Any:
    if isinstance(shape, list) and shape and isinstance(shape[0], list):
        return [_inverse_permute_shape(sub, perm) for sub in shape]
    if isinstance(shape, list) and len(shape) == len(perm):
        inv = [0] * len(perm)
        for index, axis in enumerate(perm):
            inv[axis] = index
        return [shape[inv[j]] for j in range(len(shape))]
    return shape


def _logical_shape(entry: Dict[str, Any], perm: Optional[List[int]]) -> Any:
    shape = copy.deepcopy(entry.get("shape"))
    if perm is None:
        return shape
    return _permute_shape(shape, perm)


def _logical_element_shapes(entry: Dict[str, Any], perm: Optional[List[int]]) -> Any:
    raw = entry.get("element_shapes")
    if not isinstance(raw, list):
        return raw
    result = []
    for sub in raw:
        if isinstance(sub, list) and perm is not None:
            result.append(_permute_shape(sub, perm))
        else:
            result.append(copy.deepcopy(sub))
    return result


def _sync_shape(payload: Dict[str, Any], effective, name: str, entry: Dict[str, Any],
                perm: Optional[List[int]], logical_shape: Any,
                logical_element_shapes: Any) -> None:
    entry["storage_shape"] = None
    if logical_element_shapes is not None:
        entry["element_shapes"] = (
            _inverse_permute_shape(logical_element_shapes, perm)
            if perm is not None else copy.deepcopy(logical_element_shapes)
        )
    entry["shape"] = (
        _inverse_permute_shape(logical_shape, perm)
        if perm is not None else copy.deepcopy(logical_shape)
    )
    if perm is not None:
        entry["is_transpose"] = True
        entry["transpose_id"] = list(perm)
    entry["storage_shape"] = _storage_shape(payload, effective, name, logical_shape)


def _resolve_flag(payload: Dict[str, Any], name: str) -> Optional[bool]:
    entry = find_entry(payload, f"{name}_transposed")
    if entry is None:
        return None
    value = entry.get("range_values")
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "false"):
            return lowered == "true"
    return None


def is_transposed(payload: Dict[str, Any], name: str) -> bool:
    """张量是否处于转置态：条目自带标记，或独立输入 ``<name>_transposed`` 为真。"""
    entry = find_entry(payload, name)
    if entry is not None and entry.get("is_transpose"):
        return True
    return _resolve_flag(payload, name) is True


def _storage_shape(payload: Dict[str, Any], effective, name: str,
                   logical_shape: Any) -> Optional[List[Any]]:
    inputs = getattr(effective, "inputs", None) or {}
    attrs = inputs.get(name)
    if attrs is None:
        return None
    layout, _ = DataHandleUtil.get_relevant_attribute_value(
        name, getattr(attrs, "storage_layout", None), "storage_layout")
    if not layout or not isinstance(layout, list):
        return None
    transposed = _resolve_flag(payload, name)
    try:
        return eval_storage_layout(layout, logical_shape, name, transposed=transposed)
    except Exception:  # noqa: BLE001 - 算不出就留空
        return None


def change_dtype(payload: Dict[str, Any], name: str, new_dtype: str,
                 default_range: Any) -> MutationResult:
    new_payload = copy.deepcopy(payload)
    entry = find_entry(new_payload, name)
    if entry is None:
        raise KeyError(name)
    before = copy.deepcopy(entry)
    default = copy.deepcopy(default_range)
    if entry.get("type") in ("tensor", "tensors"):
        shapes = entry.get("element_shapes")
        per_element = (
            isinstance(shapes, list) and bool(shapes)
            and isinstance(entry.get("range_values"), list)
            and any(isinstance(item, (list, dict)) for item in entry.get("range_values"))
        )
        entry["dtype"] = new_dtype
        entry["range_values"] = (
            [copy.deepcopy(default) for _ in shapes] if per_element else copy.deepcopy(default)
        )
    else:
        entry["dtype"] = new_dtype
        entry["range_values"] = copy.deepcopy(default)
    return MutationResult(new_payload, name, "dtype", before, copy.deepcopy(entry))


def change_enum_value(payload: Dict[str, Any], name: str, value: Any) -> MutationResult:
    new_payload = copy.deepcopy(payload)
    entry = find_entry(new_payload, name)
    if entry is None:
        raise KeyError(name)
    before = copy.deepcopy(entry)
    entry["range_values"] = copy.deepcopy(value)
    return MutationResult(new_payload, name, "range_values", before, copy.deepcopy(entry))


def change_format(payload: Dict[str, Any], name: str, fmt: str, effective) -> MutationResult:
    new_payload = copy.deepcopy(payload)
    entry = find_entry(new_payload, name)
    if entry is None:
        raise KeyError(name)
    before = copy.deepcopy(entry)
    perm = _perm(entry)
    logical_shape = _logical_shape(entry, perm)
    logical_elements = _logical_element_shapes(entry, perm)
    entry["format"] = fmt
    _sync_shape(new_payload, effective, name, entry, perm, logical_shape, logical_elements)
    return MutationResult(new_payload, name, "format", before, copy.deepcopy(entry))


def change_axis(payload: Dict[str, Any], name: str, axis_index: int, value: int,
                effective) -> MutationResult:
    new_payload = copy.deepcopy(payload)
    entry = find_entry(new_payload, name)
    if entry is None:
        raise KeyError(name)
    before = copy.deepcopy(entry)
    perm = _perm(entry)
    logical_shape = _logical_shape(entry, perm)
    logical_elements = _logical_element_shapes(entry, perm)
    if not isinstance(logical_shape, list):
        raise ValueError(f"{name}: shape 不是数组")
    if isinstance(logical_shape[0], list):
        for sub in logical_shape:
            if isinstance(sub, list) and 0 <= axis_index < len(sub):
                sub[axis_index] = value
    elif 0 <= axis_index < len(logical_shape):
        logical_shape[axis_index] = value
    else:
        raise IndexError(f"{name}: axis index {axis_index} out of range")
    if isinstance(logical_elements, list):
        for sub in logical_elements:
            if isinstance(sub, list) and 0 <= axis_index < len(sub):
                sub[axis_index] = value
    _sync_shape(new_payload, effective, name, entry, perm, logical_shape, logical_elements)
    return MutationResult(new_payload, name, f"shape[{axis_index}]", before,
                          copy.deepcopy(entry))


def change_rank(payload: Dict[str, Any], name: str, target_rank: int,
                effective) -> MutationResult:
    new_payload = copy.deepcopy(payload)
    entry = find_entry(new_payload, name)
    if entry is None:
        raise KeyError(name)
    before = copy.deepcopy(entry)
    perm = _perm(entry)
    if perm is not None:
        raise ValueError(f"{name}: 转置态张量不支持改秩")
    logical_shape = _logical_shape(entry, None)
    logical_elements = _logical_element_shapes(entry, None)
    if not isinstance(logical_shape, list):
        raise ValueError(f"{name}: shape 不是数组")

    def resize(shape: List[Any], rank: int) -> List[Any]:
        if rank < len(shape):
            return shape[:rank]
        return shape + [1] * (rank - len(shape))

    if isinstance(logical_shape, list) and logical_shape \
            and isinstance(logical_shape[0], list):
        logical_shape = [resize(sub, target_rank) for sub in logical_shape]
    else:
        logical_shape = resize(logical_shape, target_rank)
    if isinstance(logical_elements, list):
        logical_elements = [
            resize(sub, target_rank) if isinstance(sub, list) else sub
            for sub in logical_elements
        ]
    _sync_shape(new_payload, effective, name, entry, None, logical_shape, logical_elements)
    return MutationResult(new_payload, name, "rank", before, copy.deepcopy(entry))
