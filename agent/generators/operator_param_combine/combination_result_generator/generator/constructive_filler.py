"""构造式候选生成：从「必然合法的簇元组」出发填充其余属性，失败整行重试。

为什么需要它（实测依据）：
- 本算子的约束集可行域极稀疏（随机采样 3,000 行 0 通过），逐属性回溯填充会在深层反复失败，
  同一批前缀被重算：实测 693 万次部分求值才产出 263 条用例（约 2 小时）。
- 而「固定一个合法簇元组 + 其余列贪心填 + 失败整行重来」实测成功率 15.5%、
  平均 58.9 次评价/行，推算凑够 200 条只需约 7.6 万次评价（约 1/90 的工作量）。

设计要点：
- 行内**不回溯**（max_backtracks=0，M1 行为）：某列所有取值都违反时直接判该行失败，
  由外层换簇元组重试。回溯预算非 0 时才允许「退回上一列换值」（M3）。
- 回溯预算**每次重试重置**：否则第一次尝试就用光预算，后续重试全部立即失败。
- 随机性全部走传入的 Random 实例，便于用固定种子复现。
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent.generators.common_utils.logger_util import LazyLogger

from agent.generators.operator_param_combine.combination_result_generator.generator.joint_cluster import (
    ClusterIndex,
)
from agent.generators.operator_param_combine.combination_result_generator.generator.model import (
    TestCase,
    TestValue,
)

logger = LazyLogger()


def _log(level: str, msg: str, *args) -> None:
    """日志未初始化时静默：库代码不应因为调用方没 init_logger 而失败。"""
    try:
        getattr(logger, level)(msg, *args)
    except RuntimeError:
        pass


class ConstructiveFiller:
    """从合法簇元组出发，贪心填充簇外属性；失败整行重试。"""

    def __init__(
            self,
            *,
            parameters: Dict[str, Any],
            cluster_index: ClusterIndex,
            checker: Callable[[TestCase, str, str, Any], bool],
            gain_of_value: Callable[[TestCase, str, str, Any, int], int],
            gain_of_testcase: Callable[[TestCase, int], int],
            is_valid: Callable[[TestCase], bool] = None,
            rng: random.Random,
            retry_limit: int = 200,
            sample_k: int = 48,
            max_backtracks: int = 0,
    ) -> None:
        self._parameters = parameters or {}
        self._index = cluster_index
        self._checker = checker
        self._gain_of_value = gain_of_value
        self._gain_of_testcase = gain_of_testcase
        self._is_valid = is_valid or (lambda _testcase: True)
        self._rng = rng
        self._retry_limit = max(1, retry_limit)
        self._sample_k = max(1, sample_k)
        self._max_backtracks = max(0, max_backtracks)
        self._fill_order: List[Tuple[str, str, List[Any]]] = self._build_fill_order()
        # 观测计数：成功率与回溯次数写日志，便于回归对比
        self.attempts = 0
        self.successes = 0
        self.backtracks = 0
        # 诊断用：最近一次失败的落点（第几列、哪一列、多少个候选值被拒），以及复检淘汰次数
        self._last_failure: Dict[str, Any] = {}
        self.rejected_by_validity = 0

    def _build_fill_order(self) -> List[Tuple[str, str, List[Any]]]:
        """簇外属性，按取值个数升序（小域先填，冲突早暴露）。"""
        cluster_columns = set(self._index.columns)
        items: List[Tuple[str, str, List[Any]]] = []
        for param_name, attrs in self._parameters.items():
            if not isinstance(attrs, dict):
                continue
            for attr_name, values in attrs.items():
                if not isinstance(values, list) or not values:
                    continue
                if param_name + "_" + attr_name in cluster_columns:
                    continue
                items.append((param_name, attr_name, list(values)))
        items.sort(key=lambda item: len(item[2]))
        return items

    def fill(self, uncovered_mask: int) -> Optional[TestCase]:
        """尝试产出一条合法用例；连续 retry_limit 次失败则返回 None。"""
        if not self._fill_order and not self._index.tuples:
            return None
        for _ in range(self._retry_limit):
            self.attempts += 1
            testcase = self._seed_testcase(self._pick_seed(uncovered_mask))
            # 预算每次重试重置：否则首次尝试用光后，后续重试会立即失败
            budget = {"backtracks": self._max_backtracks}
            if self._fill(0, testcase, uncovered_mask, budget):
                if self._is_valid(testcase):
                    self.successes += 1
                    return testcase
                self.rejected_by_validity += 1
                self._last_failure = {"stage": "is_valid", "index": -1, "column": ""}
        _log(
            "warning",
            "[constructive] 连续 %d 次尝试未能产出合法用例（簇元组 %d 个，属性 %d 个）；"
            "最近失败点=%s（复检淘汰累计 %d 次）",
            self._retry_limit, len(self._index.tuples), len(self._fill_order),
            self._last_failure, self.rejected_by_validity)
        return None

    def _pick_seed(self, uncovered_mask: int) -> Dict[str, Any]:
        """抽 sample_k 个簇元组后**随机**取一个。

        实测教训：改成「按覆盖增益取最优」会显著降低填充成功率——增益高的元组往往把
        后续属性逼进死路（15.5% → 3.9%）。增益仍保留给上层的用例筛选，不用在种子选择上。
        """
        candidates = self._index.sample(self._rng, self._sample_k)
        return self._rng.choice(candidates)

    @staticmethod
    def _seed_testcase(seed_tuple: Dict[str, Any]) -> TestCase:
        testcase = TestCase()
        for column, value in seed_tuple.items():
            param_name, attr_name = column.split("_", 1)
            testcase.add_value(TestValue(param_name, attr_name, value))
        return testcase

    def _fill(
            self,
            index: int,
            testcase: TestCase,
            uncovered_mask: int,
            budget: Dict[str, int],
    ) -> bool:
        if index == len(self._fill_order):
            return True
        param_name, attr_name, values = self._fill_order[index]
        # 值序用随机：实测「按增益排序」会因贪心陷入死路，成功率从 15.5% 掉到 0.3%
        ranked = list(values)
        self._rng.shuffle(ranked)
        for value in ranked:
            if not self._checker(testcase, param_name, attr_name, value):
                continue
            testcase.add_value(TestValue(param_name, attr_name, value))
            if self._fill(index + 1, testcase, uncovered_mask, budget):
                return True
            # 回退当前赋值
            attrs = testcase.values.get(param_name, {})
            attrs.pop(attr_name, None)
            if not attrs:
                testcase.values.pop(param_name, None)
            budget["backtracks"] -= 1
            self.backtracks += 1
            if budget["backtracks"] < 0:
                return False
        # 本列所有候选值都被约束拒绝：记录落点（这是「填不动」的最常见原因）
        self._last_failure = {
            "stage": "fill",
            "index": index,
            "column": param_name + "." + attr_name,
            "candidates": len(ranked),
        }
        return False

    def stats(self) -> Dict[str, Any]:
        return {
            "attempts": self.attempts,
            "successes": self.successes,
            "backtracks": self.backtracks,
            "success_rate": round(self.successes / self.attempts, 4) if self.attempts else 0.0,
            "fill_columns": len(self._fill_order),
        }
