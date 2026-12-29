# -*- coding: UTF-8 -*-
"""INVALID 单测小工具：合成声明、effective rule、合成场景。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

PLATFORM = "P"


def _value(value, src_text="", value_type=None):
    return {"value": value, "src_text": src_text, "type": value_type}


def tensor_attr(*, type_name="aclTensor", dtype=("FLOAT16",), dimensions=(2,),
                fmt=("ND",), optional=False, allowed=(), allowed_type=None,
                description="", storage_layout=None, transpose_id=None,
                array_length=()):
    attr = {
        "description": description,
        "type": _value(type_name, type_name),
        "format": _value(list(fmt), "format"),
        "is_optional": _value(optional, "optional"),
        "is_support_discontinuous": _value(False, ""),
        "is_operator_param": _value(True, ""),
        "array_length": _value(list(array_length), ""),
        "dtype": _value(list(dtype), "dtype"),
        "dimensions": _value(list(dimensions), "dimensions"),
    }
    if allowed:
        attr["allowed_range_value"] = _value(list(allowed), "allowed", allowed_type)
    if storage_layout is not None:
        attr["storage_layout"] = _value(list(storage_layout), "storage_layout")
    if transpose_id is not None:
        attr["transpose_id"] = _value(list(transpose_id), "transpose_id")
    return attr


def scalar_attr(*, type_name="aclScalar", dtype=("INT32",), allowed=(),
                allowed_type=None, optional=False, description=""):
    attr = {
        "description": description,
        "type": _value(type_name, type_name),
        "format": _value("N/A", ""),
        "is_optional": _value(optional, "optional"),
        "is_support_discontinuous": _value("N/A", ""),
        "is_operator_param": _value(True, ""),
        "array_length": _value([], ""),
        "dtype": _value(list(dtype), "dtype"),
        "dimensions": _value([], ""),
    }
    if allowed:
        attr["allowed_range_value"] = _value(list(allowed), "allowed", allowed_type)
    return attr


def make_doc(*, inputs: Dict[str, Any], outputs: Optional[Dict[str, Any]] = None,
             constraints: Optional[List[Dict[str, Any]]] = None,
             operator_name="synthetic"):
    return {
        "operator_name": operator_name,
        "function_explanation": "",
        "product_support": [PLATFORM],
        "function_signature": "",
        "inputs": {name: {PLATFORM: attr} for name, attr in inputs.items()},
        "outputs": {name: {PLATFORM: attr} for name, attr in (outputs or {}).items()},
        "constraints_in_parameters": {PLATFORM: list(constraints or [])},
    }


def make_effective(*, inputs: Dict[str, Any], outputs: Optional[Dict[str, Any]] = None,
                   constraints: Optional[List[Dict[str, Any]]] = None,
                   operator_name="synthetic"):
    from agent.generators.common_utils.data_handle_utils import DataHandleUtil
    from agent.generators.operator_handle_main import _build_constraint_data

    doc = make_doc(inputs=inputs, outputs=outputs, constraints=constraints,
                   operator_name=operator_name)
    rule = _build_constraint_data(doc)
    assert rule is not None
    effective = DataHandleUtil.select_effective_parameters(rule, target_platform=PLATFORM)
    assert effective is not None
    return effective


def constraint(cid: str, expr: str, params: List[str], expr_type="value_dependency"):
    return {
        "id": cid,
        "expr_type": expr_type,
        "expr": expr,
        "relation_params": list(params),
        "src_text": "",
        "src_txt_line": [],
    }


def tensor_entry(name: str, *, dtype="fp16", shape=(2, 3), fmt="ND",
                 optional=False, range_values=0, entry_type="tensor",
                 length=None, **extra):
    entry = {
        "name": name,
        "type": entry_type,
        "required": not optional,
        "dtype": dtype,
        "shape": list(shape) if shape is not None else None,
        "range_values": range_values,
        "length": length,
        "format": fmt,
        "backward": False,
        "align_32B": None,
        "outlier_values": None,
        "is_transpose": False,
        "transpose_id": None,
        "storage_shape": None,
    }
    entry.update(extra)
    return entry


def scalar_entry(name: str, *, dtype="int32", value=0, entry_type="attr", **extra):
    entry = {
        "name": name,
        "type": entry_type,
        "required": True,
        "dtype": dtype,
        "shape": None,
        "range_values": value,
        "length": None,
        "format": None,
        "backward": False,
        "align_32B": None,
        "outlier_values": None,
        "is_transpose": False,
        "transpose_id": None,
        "storage_shape": None,
    }
    entry.update(extra)
    return entry


def base_payload(*, case_id=0, inputs=None, outputs="out"):
    return {
        "id": case_id,
        "name": "synthetic",
        "aclnn_name": "synthetic",
        "outputs": outputs,
        "inputs": list(inputs or []),
    }


# ---------------------------------------------------------------------------
# 合成场景：每个场景给 (effective, doc, bases) 三件套
# ---------------------------------------------------------------------------
def _simple_spec():
    inputs = {
        "x": tensor_attr(),
        "mode": scalar_attr(allowed=[0, 1], allowed_type="enum"),
    }
    return inputs, {"out": tensor_attr()}


def simple_effective():
    """x/out 张量 + mode 枚举：覆盖 E1/E3/E4/E7。"""
    inputs, outputs = _simple_spec()
    return make_effective(inputs=inputs, outputs=outputs)


def simple_doc():
    inputs, outputs = _simple_spec()
    return make_doc(inputs=inputs, outputs=outputs)


def simple_bases(count=10):
    inputs = [
        tensor_entry("x"),
        scalar_entry("mode", value=0),
        tensor_entry("out"),
    ]
    return [base_payload(case_id=index, inputs=inputs) for index in range(count)]


def _relation_spec():
    inputs = {
        "x": tensor_attr(dtype=("FLOAT16", "FLOAT32")),
        "y": tensor_attr(dtype=("FLOAT16", "FLOAT32")),
    }
    constraints = [
        constraint("C1", "x.dtype == y.dtype", ["x", "y"]),
        constraint("C2", "x.shape[0] == y.shape[0]", ["x", "y"]),
    ]
    return inputs, constraints


def relation_effective():
    """x/y 两个张量 + dtype 关系 + shape 关系：覆盖 E5/E6。"""
    inputs, constraints = _relation_spec()
    return make_effective(inputs=inputs, outputs={}, constraints=constraints)


def relation_doc():
    inputs, constraints = _relation_spec()
    return make_doc(inputs=inputs, outputs={}, constraints=constraints)


def relation_bases(count=12):
    inputs = [
        tensor_entry("x", dtype="fp16", shape=(2, 3)),
        tensor_entry("y", dtype="fp16", shape=(2, 3)),
    ]
    return [base_payload(case_id=index, inputs=inputs, outputs="") for index in range(count)]


def _axis_spec(exprs, *, dims=(2,), dtype=("FLOAT16",)):
    constraints = [
        constraint(f"C{index}", expr, ["x"])
        for index, expr in enumerate(exprs, start=1)
    ]
    return {"x": tensor_attr(dimensions=dims, dtype=dtype)}, constraints


def axis_effective(exprs, *, dims=(2,), dtype=("FLOAT16",)):
    """单个张量 x + 一组轴约束表达式：覆盖 E2。"""
    inputs, constraints = _axis_spec(exprs, dims=dims, dtype=dtype)
    return make_effective(inputs=inputs, outputs={}, constraints=constraints)


def axis_doc(exprs, *, dims=(2,), dtype=("FLOAT16",)):
    inputs, constraints = _axis_spec(exprs, dims=dims, dtype=dtype)
    return make_doc(inputs=inputs, outputs={}, constraints=constraints)


def axis_bases(count=12, *, shape=(2, 4), dtype="fp16", transpose=None):
    extra = {}
    if transpose is not None:
        extra = {"is_transpose": True, "transpose_id": list(transpose)}
    inputs = [tensor_entry("x", shape=shape, dtype=dtype, **extra)]
    return [base_payload(case_id=index, inputs=inputs, outputs="") for index in range(count)]


def _presence_spec(*, nullonly=False):
    inputs = {
        "x": tensor_attr(),
        "b": tensor_attr(optional=True),
    }
    if nullonly:
        inputs["nullonly"] = tensor_attr(description="仅支持 nullptr")
    outputs = {
        "out": tensor_attr(),
        "y": tensor_attr(optional=True),
    }
    constraints = [
        constraint("C1", "b is not None", ["b"]),
        constraint("C2", "y is not None", ["y"]),
    ]
    return inputs, outputs, constraints


def presence_effective(*, extra_constraint=None, nullonly=False):
    """必填 x/out + 可选 b/y（各带 ``p is not None`` 原子）：覆盖 E0/E0b。"""
    inputs, outputs, constraints = _presence_spec(nullonly=nullonly)
    if extra_constraint:
        constraints.append(extra_constraint)
    return make_effective(inputs=inputs, outputs=outputs, constraints=constraints)


def presence_doc(*, nullonly=False):
    inputs, outputs, constraints = _presence_spec(nullonly=nullonly)
    return make_doc(inputs=inputs, outputs=outputs, constraints=constraints)


def presence_bases(count=20):
    inputs = [
        tensor_entry("x"),
        tensor_entry("b", optional=True),
        tensor_entry("out"),
        tensor_entry("y", optional=True),
    ]
    return [base_payload(case_id=index, inputs=inputs, outputs="out,y")
            for index in range(count)]


def build_scenario(name: str):
    """独立校验器要过的四类合成场景：名字 -> (effective, doc, bases)。"""
    if name == "simple":
        return simple_effective(), simple_doc(), simple_bases(10)
    if name == "relation":
        return relation_effective(), relation_doc(), relation_bases(12)
    if name == "axis":
        exprs = ["x.shape[0] >= 2", "x.shape[1] % 2 == 0"]
        return axis_effective(exprs), axis_doc(exprs), axis_bases(10)
    if name == "presence":
        return presence_effective(), presence_doc(), presence_bases(20)
    raise KeyError(name)
