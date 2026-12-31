# -*- coding: UTF-8 -*-
"""异常用例（INVALID）包：目标推导、生成、目标记录、报告与执行回写。"""
from .config import (
    DEFAULT_SPEC_PATH,
    InvalidRule,
    InvalidSpec,
    InvalidSpecError,
    load_spec,
)
from .targets import (
    SLOT_EXCLUDED,
    SLOT_PLANNED,
    InvalidTarget,
    Slot,
    TargetSet,
    derive_targets,
)
from .generate import generate_invalid_cases
from .execution import apply_execution

__all__ = [
    "DEFAULT_SPEC_PATH",
    "InvalidRule",
    "InvalidSpec",
    "InvalidSpecError",
    "load_spec",
    "SLOT_EXCLUDED",
    "SLOT_PLANNED",
    "InvalidTarget",
    "Slot",
    "TargetSet",
    "derive_targets",
    "generate_invalid_cases",
    "apply_execution",
]
