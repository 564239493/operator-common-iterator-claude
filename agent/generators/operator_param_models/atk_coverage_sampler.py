# -*- coding: UTF-8 -*-
"""
功能：ATK 用例覆盖规则的属性权重抽样器（ATK 流程专用）

按 ATK 用例覆盖规则规范的 A 组规则（规则 4/5/11/12/13/14）在
PICT 候选值域生成阶段做权重抽样。PICT 本身不支持权重，本类在
combination_input_generate.generate_xxx_property 阶段按权重
random.choices 抽样，返回单值候选列表让 PICT 透传。

20% 容差：规范允许计数类配额 ±20% 容差，random.choices 的统计波动
在 N=200 下标准差约 3~5 条，落在容差区间内几乎必 PASS。
"""
import copy
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from agent.generators.common_utils.logger_util import LazyLogger

logger = LazyLogger()


class AtkCoverageSampler:
    """ATK 用例覆盖规则的属性权重抽样器。

    只作用于 ATK 流程（TTK 走 dim_axes，不调用本类）。
    在 combination_input_generate.generate_xxx_property 阶段调用，
    按权重 random.choices 抽样，返回单值候选列表让 PICT 透传。
    """

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            _generators_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config_path = os.path.join(_generators_dir, "configs", "atk_coverage_distribution.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"ATK coverage distribution config not found: {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self._preferred_set = set(self.get_preferred_axis_values())
        logger.info("AtkCoverageSampler initialized with config: %s", config_path)

    # ===== 规则 12：range_distribution 4 档分布 =====

    def is_float_dtype(self, dtype: str) -> bool:
        """判断 dtype 是否属于浮点类型（规则 12 适用域）。"""
        if dtype is None:
            return False
        return dtype in self.config["range_distribution"]["applicable_dtypes"]

    def sample_range_distribution(self, dtype: str) -> Tuple[Optional[str], dict]:
        """规则 12：浮点 dtype 的 Tensor 参数按 8/16/24/32 权重抽 4 档之一。

        返回 (profile_name, {"range_values":..., "outlier_values":...})。
        非浮点 dtype 返回 (None, {})，由上层走原逻辑。
        """
        if not self.is_float_dtype(dtype):
            return None, {}
        candidates = self.config["range_distribution"]["candidates"]
        weights = [c["weight"] for c in candidates]
        pick = random.choices(candidates, weights=weights, k=1)[0]
        logger.debug(
            "ATK coverage range_distribution sampled: %s (dtype=%s)", pick["name"], dtype)
        return pick["name"], {
            "range_values": copy.deepcopy(pick["range_values"]),
            "outlier_values": copy.deepcopy(pick["outlier_values"]),
        }

    # ===== 规则 5：tensor_ndim 权重 =====

    def sample_ndim(self, supported_ndims: Optional[list] = None) -> Optional[int]:
        """规则 5：在参数支持的 ndim 域内按权重比例抽样。

        权重表 5/20/20/20/20/1/1/1 是全量 1..8 的参考比例，不是直接对 1..8 抽样：
        当参数实际只支持子集（如 [5, 6]）时，取子集内各档的权重做比例划分
        （如 5维:6维 = 20:1），归一化后在子集内抽样。
        无声明域（supported_ndims=None/空）→ 按全量 [1..8] 抽。
        域内出现权重表外的 ndim（如 9+）→ 默认权重 1。
        """
        ndim_cfg = self.config["ndim"]
        weight_table = dict(zip(ndim_cfg["candidates"], ndim_cfg["weights"]))

        if supported_ndims:
            domain = [d for d in supported_ndims if isinstance(d, int)]
        else:
            domain = list(ndim_cfg["candidates"])
        if not domain:
            return None

        domain_weights = [weight_table.get(d, 1) for d in domain]
        pick = random.choices(domain, weights=domain_weights, k=1)[0]
        logger.debug(
            "ATK coverage ndim sampled: %d (domain=%s, weights=%s)",
            pick, domain, domain_weights)
        return pick

    # ===== 规则 14：tensorlist_length 8 档 =====

    def sample_list_length(self, array_length_constraint: Optional[Tuple[int, int]] = None) -> Optional[int]:
        """规则 14：长度域 1..128 均匀划分为 8 个等价类，等权抽样。

        参数 array_length_constraint: 算子声明的 [lo, hi] 区间约束，用于夹取。
        返回具体长度值（区间中点）。
        """
        length_cfg = self.config["tensorlist_length"]
        buckets = length_cfg["buckets"]
        weights = [b["weight"] for b in buckets]
        bucket = random.choices(buckets, weights=weights, k=1)[0]
        lo, hi = bucket["range"]

        # 受算子 array_length 约束时夹取
        if array_length_constraint is not None:
            clo, chi = array_length_constraint
            lo = max(lo, clo)
            hi = min(hi, chi)
            if lo > hi:
                logger.debug(
                    "ATK coverage list_length bucket [%d,%d] unreachable with constraint [%d,%d]",
                    bucket["range"][0], bucket["range"][1], clo, chi)
                return None

        sampling = length_cfg.get("sampling", "midpoint")
        if sampling == "uniform":
            value = random.randint(lo, hi)
        else:
            value = (lo + hi) // 2  # midpoint
        logger.debug("ATK coverage list_length sampled: %d (bucket=[%d,%d])", value, lo, hi)
        return value

    # ===== 规则 3：preferred_axis_values 优选轴值 =====

    def get_preferred_axis_values(self) -> List[int]:
        """规则 3：39 个优选轴值列表。"""
        return self.config.get("preferred_axis_values", {}).get("values", [])

    def get_non_preferred_budget(self) -> float:
        """规则 3：非优选占比预算（默认 0.2，即优选占比 ≥ 80% 硬门槛）。"""
        return self.config.get("preferred_axis_values", {}).get("non_preferred_budget", 0.2)

    def is_preferred_axis_value(self, value: int) -> bool:
        """判断某轴值是否属于优选值。"""
        return value in self._preferred_set

    def preferred_values_in_range(self, lo: int, hi: int) -> List[int]:
        """规则 3：池范围内（角色语义）的优选值候选。

        返回 [lo, hi] 区间内的优选值列表；区间无优选值时返回空列表。
        """
        return [v for v in self.get_preferred_axis_values() if lo <= v <= hi]

    # ===== 规则 3：静态轴约束提取 =====

    # 4 种静态单参数模式（整除/边界/定值/枚举），全表达式匹配（可带括号）。
    # 跨参数/符号约束不提取，交 Z3 兜底。
    _PATTERN_DIV = re.compile(r"^\(?\s*(\w+)\.shape\[(\d+)\]\s*%\s*(\d+)\s*==\s*0\s*\)?$")
    _PATTERN_EQ = re.compile(r"^\(?\s*(\w+)\.shape\[(\d+)\]\s*==\s*(\d+)\s*\)?$")
    _PATTERN_CMP = re.compile(r"^\(?\s*(\w+)\.shape\[(\d+)\]\s*(>=|<=|>|<)\s*(\d+)\s*\)?$")
    _PATTERN_IN = re.compile(r"^\(?\s*(\w+)\.shape\[(\d+)\]\s*in\s*\[([^\]]+)\]\s*\)?$")

    @classmethod
    def extract_static_axis_constraints(cls, inter_param_constraints) -> Dict[str, Dict[int, Dict[str, Any]]]:
        """规则 3：从 constraints_in_parameters 提取静态单参数轴约束。

        只识别 4 种模式（整条表达式匹配，可带一层括号）：
          x.shape[i] % N == 0        → {"div": N}
          x.shape[i] == V            → {"eq": V}
          x.shape[i] >= V / <= / > / < → {"ge"/"le"/"gt"/"lt": V}
          x.shape[i] in [v1, v2, ..] → {"in": [v1, v2, ..]}
        跨参数（x.shape[0] == y.shape[0]）、符号运算、复合 and/or 表达式一律不提取，
        交 Z3 校正兜底。

        返回 {param_name: {axis_idx: 约束spec}}。
        """
        result: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for constraint in inter_param_constraints or []:
            expr = getattr(constraint, "expr", None)
            if not isinstance(expr, str):
                continue
            text = expr.strip()

            m = cls._PATTERN_DIV.match(text)
            if m:
                param, axis, div = m.group(1), int(m.group(2)), int(m.group(3))
                if div > 0:
                    result.setdefault(param, {})[axis] = {"div": div}
                    continue

            m = cls._PATTERN_EQ.match(text)
            if m:
                param, axis, value = m.group(1), int(m.group(2)), int(m.group(3))
                result.setdefault(param, {})[axis] = {"eq": value}
                continue

            m = cls._PATTERN_CMP.match(text)
            if m:
                param, axis, op, value = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
                key = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge"}[op]
                result.setdefault(param, {})[axis] = {key: value}
                continue

            m = cls._PATTERN_IN.match(text)
            if m:
                param, axis = m.group(1), int(m.group(2))
                try:
                    values = [int(v.strip()) for v in m.group(3).split(",") if v.strip()]
                except ValueError:
                    continue
                if values:
                    result.setdefault(param, {})[axis] = {"in": values}
                    continue

        if result:
            logger.debug("ATK coverage static axis constraints extracted: %s", result)
        return result

    @staticmethod
    def axis_constraint_allows(spec: Optional[Dict[str, Any]], value: int) -> bool:
        """判断某轴值是否满足静态轴约束 spec（None 视为无约束）。"""
        if not spec:
            return True
        if "div" in spec and value % spec["div"] != 0:
            return False
        if "eq" in spec and value != spec["eq"]:
            return False
        if "lt" in spec and not value < spec["lt"]:
            return False
        if "le" in spec and not value <= spec["le"]:
            return False
        if "gt" in spec and not value > spec["gt"]:
            return False
        if "ge" in spec and not value >= spec["ge"]:
            return False
        if "in" in spec and value not in spec["in"]:
            return False
        return True