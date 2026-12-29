# -*- coding: UTF-8 -*-
"""特殊值（SPECIAL_VALUE）用例：目标推导、生成、执行回写与逐规则报告。"""
from .applicability import (
    ContentApplicability,
    ModeExclusion,
    content_applicability,
    dtype_family,
)
from .config import (
    DEFAULT_SPEC_PATH,
    SpecialRule,
    SpecialSpec,
    SpecialSpecError,
    load_spec,
)
from .execution import (
    STATUS_NOT_EXECUTABLE,
    apply_execution,
    summarize,
)
from .main_tensor import MainTensorChoice, MainTensorSelection, select_main_tensor
from .targets import (
    STATUS_EXCLUDED,
    STATUS_NOT_GENERATED,
    STATUS_PLANNED,
    SpecialTarget,
    TargetSet,
    derive_targets,
)

__all__ = [
    "ContentApplicability",
    "ModeExclusion",
    "content_applicability",
    "dtype_family",
    "DEFAULT_SPEC_PATH",
    "SpecialRule",
    "SpecialSpec",
    "SpecialSpecError",
    "load_spec",
    "STATUS_NOT_EXECUTABLE",
    "apply_execution",
    "summarize",
    "MainTensorChoice",
    "MainTensorSelection",
    "select_main_tensor",
    "STATUS_EXCLUDED",
    "STATUS_NOT_GENERATED",
    "STATUS_PLANNED",
    "SpecialTarget",
    "TargetSet",
    "derive_targets",
]
