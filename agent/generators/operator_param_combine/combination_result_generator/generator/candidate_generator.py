from __future__ import annotations

import random

from typing import Any
from typing import List
from typing import Optional
from typing import Tuple

from agent.generators.common_utils.timing import track
from agent.generators.operator_param_combine.combination_result_generator.constraint.exceptions import UNFILLED
from agent.generators.operator_param_combine.combination_result_generator.constraint.interfaces import ConstraintProtocol
from agent.generators.operator_param_combine.combination_result_generator.coverage import PairUniverse, CoverageTracker, Pair
from agent.generators.operator_param_combine.combination_result_generator.coverage.parameter import Factor
from agent.generators.operator_param_combine.combination_result_generator.coverage.value import FactorValue
from agent.generators.operator_param_combine.combination_result_generator.generator.model import TestCase, TestValue
from agent.generators.operator_param_combine.combination_result_generator.generator.exceptions import CandidateGenerationError
from agent.generators.operator_param_combine.combination_result_generator.model.generator_config import GeneratorConfig


# 每个待填属性分到的搜索节点数：8 表示「一次下行 + 约 7 次回溯」的搜索余量。
# 下限 200 保持小算子（19 因子）行为与历史一致；上限 4000 防止大算子单次候选
# 从毫秒级膨胀到分钟级（单次 _check_value_partial 实测 0.616ms）。
_NODE_BUDGET_PER_ATTR = 8
_NODE_BUDGET_FLOOR = 200
_NODE_BUDGET_CEILING = 4000


def _node_budget(attr_count: int) -> int:
    """按待填属性数给出回溯节点预算。

    :param attr_count: 待填属性个数，即 attrs_to_fill 的长度
    :return: 落在 [FLOOR, CEILING] 内的节点预算
    """
    return max(
        _NODE_BUDGET_FLOOR,
        min(_NODE_BUDGET_PER_ATTR * max(1, attr_count), _NODE_BUDGET_CEILING),
    )




_DEFAULT_ROW_KEYS = ("dimension", "shape_property", "format", "length")


class _PartialRowView(dict):
    """部分求值用的只读行视图（dict 子类，保持 evaluator 的 isinstance(row, dict) 分支）。

    背景：每次候选值检查都重建上下文（16 次 dict 拷贝 + 64 次 setdefault）占单次检查
    约 1/8 的耗时；这里改为「不复制真实行 + 缺失属性按 UNFILLED 兜底 + 单个候选值覆盖」，
    语义与原实现逐字对齐（_DEFAULT_ROW_KEYS 缺省为 UNFILLED，候选值优先）。
    """

    __slots__ = ("_row", "_overlay_attr", "_overlay_value")

    def __init__(self, row, overlay_attr=None, overlay_value=UNFILLED):
        super().__init__()
        self._row = row if row is not None else {}
        self._overlay_attr = overlay_attr
        self._overlay_value = overlay_value

    def __contains__(self, key):
        if self._overlay_attr is not None and key == self._overlay_attr:
            return True
        return key in self._row or key in _DEFAULT_ROW_KEYS

    def __getitem__(self, key):
        if self._overlay_attr is not None and key == self._overlay_attr:
            return self._overlay_value
        row = self._row
        if key in row:
            return row[key]
        if key in _DEFAULT_ROW_KEYS:
            return UNFILLED
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


class CandidateGenerator:

    def __init__(
            self,
            config: GeneratorConfig,
            constraint: Optional[ConstraintProtocol] = None,
            *,
            random_seed: Optional[int] = None,
            max_iterations: int = 10000,
            universe: Optional[PairUniverse] = None,
            coverage_tracker: Optional[CoverageTracker] = None,
    ) -> None:
        self._config = config
        self._constraint = constraint
        self._max_iterations = max_iterations
        self._random = random.Random(random_seed)
        self._universe = universe
        self._coverage_tracker = coverage_tracker
        self._use_greedy = universe is not None and coverage_tracker is not None

    @property
    def is_greedy(self) -> bool:
        return self._use_greedy

    @track("CandidateGenerator.generate_candidate")
    def generate_candidate(self, fixed_values: dict[str, dict[str, Any]] | None = None) -> Tuple[TestCase, int]:
        fixed_values = fixed_values or {}
        greedy_max_retries = 1
        random_max_retries = 3

        uncovered_mask = (self._coverage_tracker.uncovered_pairs_mask() if self._use_greedy else 0)

        # 基于seed与构建用例，只包含seed中的属性
        seed_testcase = TestCase()
        for param_name, param_fixed in fixed_values.items():
            parameter = self._config.parameters.get(param_name)
            if parameter is None:
                raise CandidateGenerationError(f"unknown parameter '{param_name}'")
            for attr_name, value in param_fixed.items():
                domain = parameter.attributes().get(attr_name)
                if not domain:
                    raise CandidateGenerationError(f"{param_name}.{attr_name} has empty domain")
                if value not in domain:
                    raise CandidateGenerationError(f"{param_name}.{attr_name}={value} not in domain")
                seed_testcase.add_value(TestValue(param_name, attr_name, value))

        # 获取待填充的属性，除seed中的属性，即需要填充的
        attrs_to_fill: list[tuple[str, str, tuple[Any, ...]]] = []
        for parameter in self._config.parameters.values():
            param_fixed = fixed_values.get(parameter.name, {})
            for attr_name, domain in parameter.attributes().items():
                if domain and attr_name not in param_fixed:
                    attrs_to_fill.append((parameter.name, attr_name, domain))

        seed_params = set(fixed_values.keys())
        attrs_to_fill.sort(key=lambda item: (
            0 if item[0] in seed_params else 1,
            len(item[2]),
        ))

        for attempt in range(self._max_iterations):
            use_greedy = self._use_greedy and attempt < greedy_max_retries
            if attempt >= greedy_max_retries + random_max_retries:
                break

            testcase = TestCase()
            testcase.values = {
                p: dict(attrs) for p, attrs in seed_testcase.values.items()
            }

            # 节点预算按待填属性数放大：固定 200 对 86 因子的模型只够 2.3 次下行，
            # 一次回溯都用不上（gmmV5 实证：467 次候选仅 9 次成功）。
            nodes = [_node_budget(len(attrs_to_fill))]
            success = self._backtrack_fill(
                testcase, attrs_to_fill, 0,
                uncovered_mask, sort_by_gain=use_greedy, nodes_remaining=nodes,
            )
            if not success:
                continue

            total_gain = (
                self._compute_total_gain(testcase, uncovered_mask)
                if self._use_greedy else 0
            )
            if self._is_valid(testcase):
                return testcase, total_gain

        raise CandidateGenerationError("failed to generate legal testcase")

    @track("CandidateGenerator._get_candidates_ranked")
    def _get_candidates_ranked(
            self, *, testcase, param_name, attr_name, domain, uncovered_mask, sort_by_gain: bool,
    ) -> list[tuple[Any, int]]:
        existing_factors = self._extract_existing_factors(testcase)
        candidates = []
        for value in domain:
            if not self._check_value_partial(testcase, param_name, attr_name, value):
                continue
            gain = 0
            if sort_by_gain:
                gain = self._compute_incremental_gain(
                    new_value=FactorValue(Factor(param_name, attr_name), value),
                    existing_factors=existing_factors, uncovered_mask=uncovered_mask,
                )
            candidates.append((value, gain))
        if sort_by_gain:
            candidates.sort(key=lambda x: x[1], reverse=True)
        else:
            self._random.shuffle(candidates)
        return candidates

    @track("CandidateGenerator._backtrack_fill")
    def _backtrack_fill(
            self, testcase, attributes, index, uncovered_mask, nodes_remaining, sort_by_gain: bool) -> bool:

        if index == len(attributes):
            return True  # 全部属性赋值完成
        if nodes_remaining[0] <= 0:
            return False  # 搜索预算耗尽

        param_name, attr_name, domain = attributes[index]
        candidates = self._get_candidates_ranked(
            testcase=testcase,
            param_name=param_name, attr_name=attr_name,
            domain=domain, uncovered_mask=uncovered_mask, sort_by_gain=sort_by_gain)

        for value, _ in candidates:
            nodes_remaining[0] -= 1
            testcase.add_value(TestValue(param_name, attr_name, value))
            if self._backtrack_fill(testcase, attributes, index + 1, uncovered_mask, nodes_remaining, sort_by_gain):
                return True
            # 回退：移除当前值
            del testcase.values[param_name][attr_name]
            if not testcase.values[param_name]:
                del testcase.values[param_name]

        return False  # 所有候选值均失败

    @track("CandidateGenerator._compute_total_gain")
    def _compute_total_gain(
            self, testcase: TestCase, uncovered_mask: int) -> int:
        existing = self._extract_existing_factors(testcase)
        mask = 0
        exist_num = len(existing)
        for i in range(exist_num):
            for j in range(i + 1, exist_num):
                factor_value1, factor_value2 = existing[i], existing[j]
                if factor_value1.factor == factor_value2.factor:
                    continue
                pair = Pair(factor_value1, factor_value2)
                idx = self._universe.get_index(pair)
                if idx is not None:
                    mask |= (1 << idx)
        return (mask & uncovered_mask).bit_count()

    @track("CandidateGenerator._compute_incremental_gain")
    def _compute_incremental_gain(self, *, new_value: FactorValue, existing_factors: List[FactorValue],
                                  uncovered_mask: int) -> int:
        mask = 0
        for existing in existing_factors:
            if new_value.factor == existing.factor:
                continue
            pair = Pair(existing, new_value)
            index = self._universe.get_index(pair)
            if index is not None:
                mask |= (1 << index)
        return (mask & uncovered_mask).bit_count()

    @staticmethod
    def _extract_existing_factors(testcase: TestCase) -> List[FactorValue]:
        factors = []
        for param_name, attrs in testcase.values.items():
            for attr_name, val in attrs.items():
                factors.append(FactorValue(factor=Factor(parameter=param_name, attribute=attr_name), value=val))
        return factors

    @track("CandidateGenerator._is_valid")
    def _is_valid(self, testcase: TestCase) -> bool:
        if self._constraint is None:
            return True
        return self._constraint.evaluate(testcase.values)

    def check_value_partial(self, testcase, param_name, attr_name, value) -> bool:
        """构造式生成复用的公开入口：当前赋值是否仍可能满足约束（部分求值）。"""
        return self._check_value_partial(testcase, param_name, attr_name, value)

    def gain_of_value(self, testcase, param_name, attr_name, value, uncovered_mask: int) -> int:
        """构造式生成复用的公开入口：把 value 追加到 testcase 能新覆盖多少未覆盖对。"""
        if self._constraint is None and self._universe is None:
            return 0
        existing_factors = self._extract_existing_factors(testcase)
        return self._compute_incremental_gain(
            new_value=FactorValue(factor=Factor(parameter=param_name, attribute=attr_name), value=value),
            existing_factors=existing_factors,
            uncovered_mask=uncovered_mask,
        )

    def is_valid(self, testcase) -> bool:
        """构造式生成复用的公开入口：整行是否满足全部约束（填充完成后的复检）。"""
        return self._is_valid(testcase)

    def gain_of_testcase(self, testcase, uncovered_mask: int) -> int:
        """构造式生成复用的公开入口：整个（部分）用例能新覆盖多少未覆盖对。"""
        return self._compute_total_gain(testcase, uncovered_mask)

    @track("CandidateGenerator._check_value_partial")
    def _check_value_partial(self, testcase, param_name, attr_name, value):
        if self._constraint is None:
            return True
        # M4：部分求值时"尚未填充的属性"必须不可判定（放行），不能用 None 冒充
        # 实值——None == 2 会求值为 False，把增量填充中途的候选错杀
        # （gmmV5 实证：400 轮 0 行）。UNFILLED 哨兵在 evaluator 中按
        # 不可判定处理（缺席降级路径放行）。
        # 零拷贝：真实行直接引用，缺失属性由视图兜底成 UNFILLED，候选值作为覆盖层。
        context = {}
        values = testcase.values
        for p, attrs in values.items():
            if attrs is None:
                # 缺席参数必须原样传 None：evaluator 依赖 None 判定 is_present=False
                context[p] = None
                continue
            if p == param_name:
                context[p] = _PartialRowView(attrs, attr_name, value)
            else:
                context[p] = _PartialRowView(attrs)
        if param_name not in context:
            context[param_name] = _PartialRowView({}, attr_name, value)
        return self._constraint.evaluate(context)
