from __future__ import annotations

import random
import time
from typing import Optional
from typing import Tuple

from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.common_utils.timing import track
from agent.generators.operator_param_combine.combination_result_generator.constraint.interfaces import \
    ConstraintProtocol
from agent.generators.operator_param_combine.combination_result_generator.coverage import PairUniverse, CoverageTracker
from agent.generators.operator_param_combine.combination_result_generator.coverage.pair_builder import PairBuilder
from agent.generators.operator_param_combine.combination_result_generator.coverage.parameter import Factor
from agent.generators.operator_param_combine.combination_result_generator.coverage.value import FactorValue
from agent.generators.operator_param_combine.combination_result_generator.generator.base import BaseGenerator
from agent.generators.operator_param_combine.combination_result_generator.generator.generator_options import \
    GeneratorOptions
from agent.generators.operator_param_combine.combination_result_generator.generator.candidate_generator import \
    CandidateGenerator
from agent.generators.operator_param_combine.combination_result_generator.generator.coverage_selector import \
    CoverageSelector, RandomUncoveredPairSelector
from agent.generators.operator_param_combine.combination_result_generator.generator.scoring import ScoringStrategy, \
    UncoveredPairScoring
from agent.generators.operator_param_combine.combination_result_generator.generator.cache import TestCaseCache
from agent.generators.operator_param_combine.combination_result_generator.generator.pair_seed_generator import \
    PairSeedGenerator
from agent.generators.operator_param_combine.combination_result_generator.generator.model import TestSuite, \
    GenerationResult, TestCase


logger = LazyLogger()


class CoverageDrivenGenerator(BaseGenerator):

    def __init__(
            self,
            universe: PairUniverse,
            coverage_tracker: CoverageTracker,
            constraint: Optional[ConstraintProtocol],
            config: GeneratorOptions,
            candidate_generator: CandidateGenerator,
            pair_builder: PairBuilder,
            *,
            selector: Optional[CoverageSelector] = None,
            scoring: Optional[ScoringStrategy] = None,
            cache: Optional[TestCaseCache] = None,
            candidate_pool_size: int = 50,
            parameters: Optional[dict] = None,
            constraint_expressions: Optional[list] = None,
    ) -> None:
        super().__init__(universe, coverage_tracker, constraint, config)

        self._candidate_generator = candidate_generator
        self._pair_builder = pair_builder
        self._pair_seed_generator = PairSeedGenerator(universe, coverage_tracker)
        self._selector = selector or RandomUncoveredPairSelector(seed=config.random_seed)
        self._scoring = scoring or UncoveredPairScoring(pair_builder)
        self._cache = cache or TestCaseCache()
        self._candidate_pool_size = candidate_pool_size
        self._suite: Optional[TestSuite] = None
        self._universe = universe
        # 本次运行内已判定"无法补全为合法用例"的 pair universe 索引，
        # 下一轮取种子时跳过，避免队首不可达 pair 吃掉全部搜索预算。
        self._unreachable_seeds: set[int] = set()
        # 构造式生成需要「属性值域」；为空时该策略不可用，自动退回 backtrack
        self._parameters = parameters or {}
        self._constraint_expressions = list(constraint_expressions or ())
        self._filler = None

    def initialize(self) -> None:
        self._suite = TestSuite()
        self._cache.clear()

    @track("CoverageDrivenGenerator.build")
    def build(self) -> GenerationResult:
        start_time = time.time()
        iterations = 0
        # 记录连续未产生实际收益的迭代次数
        no_improvement_streak = 0
        # 未产生实际收益的迭代次数上限，即若连续max_no_improvement未产生实际的收益，就停止继续尝试，结束迭代，不产生新的用例
        max_no_improvement = max(300, self._candidate_pool_size * 4)
        # 构造式模式下覆盖率很快饱和（实测 0.97 附近），而每次失败尝试要付 12 × ~0.15s；
        # 沿用 300 次停滞判据会白跑约 9 分钟，因此在构造式模式收紧到 40。
        if getattr(self._config, "strategy", "backtrack") == "constructive":
            max_no_improvement = min(max_no_improvement, 40)

        while (self._coverage_tracker.coverage_rate() < self._config.target_coverage
               and iterations < self._config.max_iterations):
            iterations += 1

            result = self._select_best_candidate()
            if result is None:
                no_improvement_streak += 1
                if no_improvement_streak >= max_no_improvement:
                    break
                continue

            best_candidate, gain = result

            if not self._cache.add(best_candidate):
                no_improvement_streak += 1
                if no_improvement_streak >= max_no_improvement:
                    break
                continue

            if gain == 0:
                no_improvement_streak += 1
                if no_improvement_streak >= max_no_improvement:
                    break
                continue

            no_improvement_streak = 0

            factor_values = self._extract_factor_values(best_candidate)
            pairs = self._pair_builder.build(factor_values)
            self._coverage_tracker.update(pairs)
            self._suite.add(best_candidate)

        if self._filler is not None:
            try:
                logger.info("[constructive] %s", self._filler.stats())
            except RuntimeError:
                # 调用方未初始化日志（脚本/单测）：不因日志失败中断生成
                pass
        return GenerationResult(
            suite=self._suite,
            coverage_rate=self._coverage_tracker.coverage_rate(),
            iterations=iterations,
            elapsed_time=time.time() - start_time,
            engine="in_process_fallback",
        )

    def finalize(self) -> None:
        pass

    def _ensure_filler(self):
        """惰性构建构造式填充器；不可用（无值域/无大析取）时把策略退回 backtrack。"""
        if self._filler is not None or getattr(self._config, "strategy", "backtrack") != "constructive":
            return
        from agent.generators.operator_param_combine.combination_result_generator.generator.constructive_filler import \
            ConstructiveFiller
        from agent.generators.operator_param_combine.combination_result_generator.generator.joint_cluster import \
            build_cluster_index

        constraints = self._constraint_expressions or [
            getattr(item, "expression", "")
            for item in getattr(self._constraint, "compiled", ()) or ()
        ]
        index = build_cluster_index(
            self._parameters,
            [item for item in constraints if item],
            cache_dir=getattr(self._config, "cluster_cache_dir", None),
        )
        if index is None:
            self._config.strategy = "backtrack"
            return
        self._filler = ConstructiveFiller(
            parameters=self._parameters,
            cluster_index=index,
            checker=self._candidate_generator.check_value_partial,
            gain_of_value=self._candidate_generator.gain_of_value,
            gain_of_testcase=self._candidate_generator.gain_of_testcase,
            is_valid=self._candidate_generator.is_valid,
            rng=random.Random(self._config.random_seed),
            retry_limit=getattr(self._config, "constructive_retry_limit", 200),
            sample_k=getattr(self._config, "cluster_sample_k", 48),
            max_backtracks=getattr(self._config, "max_backtracks", 0),
        )

    @track("CoverageDrivenGenerator._select_best_candidate")
    def _select_best_candidate(self) -> Optional[Tuple[TestCase, int]]:
        self._ensure_filler()
        if self._filler is not None:
            uncovered_mask = self._coverage_tracker.uncovered_pairs_mask()
            candidate = self._filler.fill(uncovered_mask)
            if candidate is None:
                return None
            return candidate, self._compute_gain_fast(candidate, uncovered_mask)
        return self._select_best_candidate_backtrack()

    def _select_best_candidate_backtrack(self) -> Optional[Tuple[TestCase, int]]:
        seed, seed_idx = self._pair_seed_generator.next_seed_and_index(self._unreachable_seeds)
        if seed is None:
            return None
        is_greedy = self._candidate_generator.is_greedy

        if is_greedy:
            try:
                candidate, gain = self._candidate_generator.generate_candidate(fixed_values=seed)
            except Exception:
                # 该种子补不出合法用例：登记不可达，下一轮自动跳过它
                self._unreachable_seeds.add(seed_idx)
                return None
            if self._cache.contains(candidate):
                return None
            return candidate, gain

        best_candidate = None
        best_gain = -1

        uncovered_mask = self._coverage_tracker.uncovered_pairs_mask()

        for _ in range(self._candidate_pool_size):
            try:
                candidate, _ = self._candidate_generator.generate_candidate(
                    fixed_values=seed
                )
            except Exception:
                continue

            if self._cache.contains(candidate):
                continue

            gain = self._compute_gain_fast(candidate, uncovered_mask)
            if gain > best_gain:
                best_gain = gain
                best_candidate = candidate

        if best_candidate is None:
            # 整个候选池都补不出：登记不可达，避免下一轮重复消耗同一个种子
            self._unreachable_seeds.add(seed_idx)
            return None
        return best_candidate, best_gain

    @track("CoverageDrivenGenerator._compute_gain_fast")
    def _compute_gain_fast(self, testcase: TestCase, uncovered_mask: int) -> int:
        factor_values = self._extract_factor_values(testcase)
        pairs = self._pair_builder.build(factor_values)

        testcase_mask = 0
        for p in pairs:
            idx = self._universe.get_index(p)
            if idx is not None:
                testcase_mask |= (1 << idx)

        return (testcase_mask & uncovered_mask).bit_count()

    def _compute_gain(self, testcase: TestCase) -> int:
        uncovered_mask = self._coverage_tracker.uncovered_pairs_mask()
        return self._compute_gain_fast(testcase, uncovered_mask)

    @staticmethod
    def _extract_factor_values(testcase: TestCase):
        values = []
        for param_name, attrs in testcase.values.items():
            for attr_name, val in attrs.items():
                values.append(
                    FactorValue(
                        factor=Factor(parameter=param_name, attribute=attr_name),
                        value=val,
                    )
                )
        return values
