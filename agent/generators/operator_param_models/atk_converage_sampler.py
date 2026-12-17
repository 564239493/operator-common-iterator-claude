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
from typing import Any, Optional, Tuple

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