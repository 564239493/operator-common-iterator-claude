from agent.generators.operator_param_combine.combination_result_generator.coverage import Pair, PairUniverse
from agent.generators.operator_param_combine.combination_result_generator.coverage.coverage import CoverageTracker
from agent.generators.operator_param_combine.combination_result_generator.coverage.parameter import Factor
from agent.generators.operator_param_combine.combination_result_generator.coverage.value import FactorValue

from agent.generators.operator_param_combine.combination_result_generator.generator.pair_seed_generator import (
    PairSeedGenerator,
)



def create_pair() -> Pair:
    left = FactorValue(
        factor=Factor(
            parameter="x",
            attribute="dtype",
        ),
        value="fp16",
    )

    right = FactorValue(
        factor=Factor(
            parameter="weight",
            attribute="dtype",
        ),
        value="int8",
    )

    return Pair(
        left=left,
        right=right,
    )

def create_generator() -> PairSeedGenerator:
    pair = create_pair()
    universe = PairUniverse(
        [pair]
    )

    coverage = CoverageTracker(
        universe
    )

    return PairSeedGenerator(
        universe,
        coverage,
    )

class TestPairSeedGenerator:

    def test_pair_to_seed(self):

        generator = create_generator()

        pair = create_pair()

        seed = generator.pair_to_seed(
            pair
        )

        assert seed == {
            "x": {
                "dtype": "fp16"
            },
            "weight": {
                "dtype": "int8"
            }
        }

    def test_private_next_pair_with_index(self):

        generator = create_generator()

        pair, idx = generator._next_pair_with_index()

        assert pair is not None

        assert (
            pair.left.value == "int8"
        )

        assert (
            pair.right.value == "fp16"
        )

        assert idx == 0

    def test_next_seed_and_index(self):

        generator = create_generator()

        seed, idx = generator.next_seed_and_index()

        assert seed == {
            "x": {
                "dtype": "fp16"
            },
            "weight": {
                "dtype": "int8"
            }
        }

        assert idx == 0

    def test_private_next_pair_with_index_empty(self):

        generator = _create_fully_covered_generator()

        assert generator._next_pair_with_index() == (None, -1)

    def test_next_seed_and_index_empty(self):

        generator = _create_fully_covered_generator()

        assert generator.next_seed_and_index() == (None, -1)

    def test_next_seed_and_index_skips_unreachable(self):

        generator = create_generator()

        # 索引 0 已登记不可达：跳过之后没有剩余 pair
        assert generator.next_seed_and_index(frozenset({0})) == (None, -1)

        # 不传 skip 时仍可取到该 pair，说明跳过只作用于本次调用
        seed, idx = generator.next_seed_and_index()

        assert idx == 0

        assert seed == {
            "x": {
                "dtype": "fp16"
            },
            "weight": {
                "dtype": "int8"
            }
        }


def _create_fully_covered_generator() -> PairSeedGenerator:

    """构造一个「唯一 pair 已被标记覆盖」的生成器，用于空结果路径。"""

    pair = create_pair()

    universe = PairUniverse(
        [pair]
    )

    coverage = CoverageTracker(
        universe
    )

    coverage.mark_covered(
        pair
    )

    return PairSeedGenerator(
        universe,
        coverage,
    )
