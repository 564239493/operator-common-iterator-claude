# -*- coding: UTF-8 -*-
"""Exception (negative) case generator.

Generate constraint-violating cases from ``constraints.json`` by mutating
valid base cases produced by the existing positive generator.
"""
from .generator import generate_negative_cases
from .rules import list_platforms, select_platform

__all__ = [
    "generate_negative_cases",
    "list_platforms",
    "select_platform",
]
