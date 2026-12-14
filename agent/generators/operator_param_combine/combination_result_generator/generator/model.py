from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List


@dataclass(
    frozen=True
)
class TestValue:
    """
    Single test value.
    """
    parameter: str
    attribute: str
    value: Any


@dataclass
class TestCase:
    """
    One generated test case.
    """
    values: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_value(self, value: TestValue, ) -> None:
        """
        Add test value.
        """
        if value.parameter not in self.values:
            self.values[value.parameter] = {}

        self.values[value.parameter][value.attribute] = value.value

    def get_value(self, parameter: str, attribute: str) -> Any:
        """
        Get attribute value.
        """
        return self.values[parameter][attribute]

    def parameters(self) -> List[str]:
        """
        Return parameters.
        """
        return list(self.values.keys())


@dataclass
class TestSuite:
    """
    Collection of test cases.
    """
    cases: List[TestCase] = field(default_factory=list)

    def add(self,case: TestCase,) -> None:
        self.cases.append(case)

    def size(self) -> int:
        return len(self.cases)

    def __iter__(self,) -> Iterator[TestCase]:
        return iter(self.cases)


@dataclass
class GenerationResult:
    """
    Generator output.
    """
    suite: TestSuite
    coverage_rate: float
    iterations: int
    elapsed_time: float
    # M5：生成引擎标识："real_pict" | "in_process_fallback"。
    # 旧行为不区分，产物元信息看不出「以为在用 PICT 实际回退」。
    engine: str = "in_process_fallback"
    pict_failure_category: str = ""
    # 组合期无法保证的约束 ((表达式, 原因), ...)：原因 ∈ relaxed / translation_dropped。
    # 这些约束不参与组合期后过滤，由 Z3 侧（correct_case -> solve_z3_constraints）保证。
    combination_unenforced: tuple = ()
    # 稀有行统计（见 row_completion）；未启用时为空 dict。
    row_completion: dict = field(default_factory=dict)
    # 引擎选择依据：{"engine", "reason", "signals"}，让回退不再是黑箱。
    engine_decision: dict = field(default_factory=dict)
