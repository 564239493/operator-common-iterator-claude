from __future__ import annotations

from typing import Any

from agent.generators.operator_param_combine.combination_result_generator.coverage import PairUniverse, CoverageTracker, Pair


class PairSeedGenerator:
    """
    Convert uncovered pairs into
    seed assignments.
    Example:
        Pair
            x.dtype=fp16
            weight.dtype=int8
        ->
        {
            "x": {
                "dtype": "fp16"
            },
            "weight": {
                "dtype": "int8"
            }
        }
    """

    def __init__(self, universe: PairUniverse, coverage_tracker: CoverageTracker) -> None:

        if universe is None:
            raise ValueError("universe cannot be None")
        if coverage_tracker is None:
            raise ValueError("coverage_tracker cannot be None")
        self._universe = universe
        self._coverage_tracker = coverage_tracker

    def _next_pair_with_index(
            self, skip_indices: frozenset = frozenset()
    ) -> tuple[Pair | None, int]:
        """返回第一个未覆盖且未被登记为不可达的 (pair, index)。

        :param skip_indices: 不可达 pair 的 universe 索引集合；为空时行为与历史版本一致
        :return: (pair, index)；无可取 pair 时 (None, -1)
        """
        for idx in self._coverage_tracker.uncovered_indices():
            if skip_indices and idx in skip_indices:
                continue
            pair = self._universe.get_by_index(idx)
            if pair is not None:
                return pair, idx
        return None, -1

    def pair_to_seed(self, pair: Pair) -> dict[str, dict[str, Any]]:
        seed: dict[str, dict[str, Any]] = {}
        self._add_factor_value(seed, pair.left)

        self._add_factor_value(seed, pair.right)
        return seed

    def next_seed_and_index(
            self, skip_indices: frozenset = frozenset()
    ) -> tuple[dict[str, dict[str, Any]] | None, int]:
        """取下一个未覆盖种子，同时返回其 universe 索引。

        索引是「失败即登记不可达」的唯一凭据：不返回索引就无法区分
        「所有 pair 都已覆盖」与「队首 pair 补不出来」。

        :param skip_indices: 不可达 pair 的 universe 索引集合
        :return: (seed, index)；无可取 pair 时 (None, -1)
        """
        pair, idx = self._next_pair_with_index(skip_indices)
        if pair is None:
            return None, -1
        return self.pair_to_seed(pair), idx

    @staticmethod
    def _add_factor_value(seed: dict[str, dict[str, Any]], factor_value) -> None:

        parameter = factor_value.factor.parameter

        attribute = factor_value.factor.attribute

        value = factor_value.value

        if parameter not in seed:
            seed[parameter] = {}

        seed[parameter][attribute] = value
