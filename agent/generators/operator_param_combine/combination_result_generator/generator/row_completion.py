"""稀有行就地成套化：以「多列联合约束」的可行分支为锚，补齐其余列使其合法。

背景（见 docs/Z3布尔合取守卫提升缺陷-修复方案.md §10.11 / §10.14 / §10.17）：
  组合阶段会产出「取值罕见但整行不合法」的行，这些行进入求解阶段后会被逐项丢弃软静态、
  由求解器改写成常用取值。本模块在组合结果写盘前，对这类行做就地成套化：
  锁定目标列的当前取值，补齐其余列，使整行满足全部约束。

通用性（不绑定任何具体算子/约束）：
  - 目标列由「分支 pin 的覆盖度」自动推导（谁被最多分支固定，谁就是结构性列），
    也可由调用方显式指定；
  - 「罕见取值」由行集内的频次定义（占比 <= rare_fraction），不使用任何 dtype 白名单；
  - 是否可成套由约束求值器判定，不依赖约束语义解析。
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

DNF_CONJUNCTION_LIMIT = 4000
DEFAULT_MAX_TARGET_COLUMNS = 1
DEFAULT_RARE_MEAN_FACTOR = 1.0
SMALL_SAMPLE_ROWS = 5
DEFAULT_MIN_DISTINCT_VALUES = 3


@dataclass
class Branch:
    """联合约束的一个合取项（部分赋值）。

    :param source_constraint: 来源约束下标，仅用于日志定位
    :param pins: {列名: 取值}，列名形如「参数名_属性名」
    """

    source_constraint: int
    pins: Dict[str, Any]


@dataclass
class CompletionOutcome:
    """单行成套化结果。

    :param row_index: 组合行下标
    :param anchors: 被锁定的目标列取值 {列名: 值}
    :param status: skipped / already_legal / completed / not_fixed / budget
    :param changed: 改动列列表 [(列, 原值, 新值)]
    :param branch_index: 命中的分支下标，未命中为 -1
    """

    row_index: int
    anchors: Dict[str, Any]
    status: str
    changed: List[Tuple[str, Any, Any]] = field(default_factory=list)
    branch_index: int = -1

    @property
    def anchor_dtype(self) -> str:
        """兼容旧字段：返回首个锚定取值的字符串形式。

        :return: 锚定取值字符串，无锚定时为空串
        """
        if not self.anchors:
            return ""
        return str(next(iter(self.anchors.values())))


@dataclass
class CompletionReport:
    """整体统计。"""

    rows_total: int = 0
    rows_targeted: int = 0
    target_columns: List[str] = field(default_factory=list)
    already_legal: int = 0
    completed: int = 0
    not_fixed: int = 0
    budget: int = 0
    skipped: int = 0
    elapsed_ms: int = 0
    dry_run: bool = True
    outcomes: List[CompletionOutcome] = field(default_factory=list)

    def stats(self) -> Dict[str, Any]:
        """返回可落盘的统计字段。

        :return: 统计字典
        """
        changed_counts = [len(item.changed) for item in self.outcomes if item.status == "completed"]
        return {
            "rows_total": self.rows_total,
            "rows_targeted": self.rows_targeted,
            "target_columns": list(self.target_columns),
            "already_legal": self.already_legal,
            "completed": self.completed,
            "not_fixed": self.not_fixed,
            "budget": self.budget,
            "skipped": self.skipped,
            "changed_columns_avg": (round(sum(changed_counts) / len(changed_counts), 2)
                                     if changed_counts else 0),
            "changed_columns_max": max(changed_counts) if changed_counts else 0,
            "elapsed_ms": self.elapsed_ms,
            "dry_run": self.dry_run,
            "outcomes": [
                {"row_index": item.row_index, "anchors": item.anchors,
                 "status": item.status, "branch_index": item.branch_index,
                 "changed_count": len(item.changed)}
                for item in self.outcomes
            ],
        }


def _const_value(node: ast.AST) -> Any:
    """折叠常量节点（含负号）。

    示例数据：节点 -1 -> -1；节点 "VALUE" -> "VALUE"；节点 参数.属性 -> None
    :param node: AST 节点
    :return: 折叠后的值，无法折叠返回 None
    """
    if isinstance(node, ast.Constant):
        return node.value
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant)):
        value = node.operand.value
        return -value if isinstance(node.op, ast.USub) else value
    return None


def to_dnf(node: ast.AST, limit: int = DNF_CONJUNCTION_LIMIT) -> Optional[List[List[Tuple[str, Any]]]]:
    """表达式转 DNF（只支持三种字面量），超限或不支持返回 None。

    :param node: AST 节点
    :param limit: 合取项上限
    :return: [[("in", 列, [取值...]) 或 ("eqcol", 左列, 右列)], ...]
    """
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or not isinstance(node.ops[0], (ast.Eq, ast.In)):
            return None
        left = node.left
        if not (isinstance(left, ast.Attribute) and isinstance(left.value, ast.Name)):
            return None
        column = "{}_{}".format(left.value.id, left.attr)
        comparator = node.comparators[0]
        if isinstance(comparator, ast.Attribute) and isinstance(comparator.value, ast.Name):
            return [([("eqcol", column, "{}_{}".format(comparator.value.id, comparator.attr))])]
        if isinstance(comparator, (ast.List, ast.Tuple, ast.Set)):
            folded = [_const_value(item) for item in comparator.elts]
            if any(item is None for item in folded):
                return None
            return [([("in", column, list(folded))])]
        single = _const_value(comparator)
        if single is None:
            return None
        return [([("in", column, [single])])]
    if isinstance(node, ast.BoolOp):
        parts = [to_dnf(value, limit) for value in node.values]
        if any(part is None for part in parts):
            return None
        if isinstance(node.op, ast.Or):
            merged = [conjunction for part in parts for conjunction in part]
            return merged if len(merged) <= limit else None
        accumulator: List[List[Tuple[str, Any]]] = [[]]
        for part in parts:
            accumulator = [head + tail for head in accumulator for tail in part]
            if len(accumulator) > limit:
                return None
        return accumulator
    return None

def extract_branches(expressions: Sequence[str]) -> List[Branch]:
    """抽取所有约束的 DNF 分支（按 pins 去重）。

    :param expressions: 约束表达式列表
    :return: 分支列表
    """
    branches: List[Branch] = []
    seen: Set[Tuple[Tuple[str, str], ...]] = set()
    for position, expression in enumerate(expressions):
        try:
            body = ast.parse(expression, mode="eval").body
        except SyntaxError:
            continue
        dnf = to_dnf(body)
        if not dnf:
            continue
        for conjunction in dnf:
            pins: Dict[str, Any] = {}
            expanded = [pins]
            for literal in conjunction:
                if literal[0] != "in":
                    continue
                # 多值字面量保留为列表：展开会成倍放大分支数，拖垮后续搜索
                pin_value = literal[2][0] if len(literal[2]) == 1 else list(literal[2])
                for item in expanded:
                    item[literal[1]] = pin_value
            for candidate in expanded:
                if not candidate:
                    continue
                key = tuple(sorted((str(name), str(value)) for name, value in candidate.items()))
                if key in seen:
                    continue
                seen.add(key)
                branches.append(Branch(position, candidate))
    return branches


def select_target_columns(branches: Sequence[Branch],
                          domains: Dict[str, Dict[str, List[Any]]],
                          max_columns: int = DEFAULT_MAX_TARGET_COLUMNS,
                          min_distinct_values: int = DEFAULT_MIN_DISTINCT_VALUES) -> List[str]:
    """自动推导「结构性目标列」：被最多分支固定的列，其次域更大者优先。

    示例数据：
        branches 中「参数A_属性a」被 30 个分支固定、「参数B_属性b」被 6 个分支固定
        -> ["参数A_属性a"]（max_columns=1）
    :param branches: extract_branches 的结果
    :param domains: {param: {attr: [取值...]}}
    :param max_columns: 取前几列
    :return: 目标列名列表
    """
    coverage: Dict[str, int] = {}
    distinct: Dict[str, Set[str]] = {}
    for branch in branches:
        for column, value in branch.pins.items():
            coverage[column] = coverage.get(column, 0) + 1
            distinct.setdefault(column, set()).add(str(value))

    def _domain_size(column: str) -> int:
        param, attr = column.split("_", 1)
        values = (domains.get(param) or {}).get(attr) or []
        return len(values)

    # 只看「被约束枚举出多个取值」的列：布尔/二值开关列（is_present、dimension 等）
    # 锁定它们没有覆盖价值，且会主导「被最多分支固定」的统计。
    candidates = [column for column in coverage
                  if len(distinct.get(column) or ()) >= min_distinct_values]
    ranked = sorted(candidates, key=lambda column: (-coverage[column], -_domain_size(column), column))
    return ranked[:max_columns]


def _column_value(row: Dict[str, Dict[str, Any]], column: str) -> Any:
    """读取行内某列取值。

    :param row: {param: {attr: value}}
    :param column: 列名（param_attr）
    :return: 取值，缺失返回 None
    """
    param, attr = column.split("_", 1)
    return (row.get(param) or {}).get(attr)


def rare_anchor(row: Dict[str, Dict[str, Any]],
                target_columns: Sequence[str],
                frequencies: Dict[Tuple[str, str], int],
                rows_total: int,
                mean_factor: float = DEFAULT_RARE_MEAN_FACTOR) -> Dict[str, Any]:
    """返回该行需要锁定的「罕见取值」锚。

    :param row: 组合行
    :param target_columns: 目标列
    :param frequencies: {(列, str(取值)): 出现行数}
    :param rows_total: 总行数
    :param mean_factor: 频次低于「平均频次 × mean_factor」视为罕见
    :return: {列: 取值}，没有罕见取值时为空 dict
    """
    anchors: Dict[str, Any] = {}
    if rows_total <= 0:
        return anchors
    # 行数过少时频次统计不可靠（1/N 恒为多数），此时一律视为罕见
    small_sample = rows_total < SMALL_SAMPLE_ROWS
    for column in target_columns:
        value = _column_value(row, column)
        if value is None:
            continue
        counts = [count for (name, _value), count in frequencies.items() if name == column]
        mean_count = rows_total / max(1, len(counts))
        count = frequencies.get((column, str(value)), 0)
        if small_sample or count <= mean_count * mean_factor:
            anchors[column] = value
    return anchors


def pin_matches(pin: Any, value: Any) -> bool:
    """判断某个取值是否满足 pin（pin 可能是列表）。

    :param pin: 分支里的 pin 值（标量或列表）
    :param value: 行里的当前取值
    :return: True 表示满足
    """
    if isinstance(pin, list):
        return value in pin
    return pin == value


def resolve_pin(pin: Any, value: Any) -> Any:
    """按 pin 与当前值决定最终取值（当前值合法则保留，否则取首个候选）。

    :param pin: 分支里的 pin 值（标量或列表）
    :param value: 行里的当前取值
    :return: 写入用的取值
    """
    if isinstance(pin, list):
        return value if value in pin else pin[0]
    return pin


def apply_pins(row: Dict[str, Dict[str, Any]], pins: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """在行副本上写入 pins。

    :param row: 原始行
    :param pins: {列名: 取值}
    :return: 新行
    """
    new_row = {param: dict(attrs) for param, attrs in row.items()}
    for column, pin in pins.items():
        param, attr = column.split("_", 1)
        current = (new_row.get(param) or {}).get(attr)
        new_row.setdefault(param, {})[attr] = resolve_pin(pin, current)
    return new_row


def referenced_columns(expression: str) -> Set[str]:
    """提取表达式引用的列（param_attr 形式）。

    :param expression: 约束表达式
    :return: 列集合
    """
    columns: Set[str] = set()
    try:
        body = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return columns
    for node in ast.walk(body):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            columns.add("{}_{}".format(node.value.id, node.attr))
    return columns

def make_evaluator(expression: str, param_names: Sequence[str]) -> Callable[[Dict[str, Dict[str, Any]]], Optional[bool]]:
    """构造单条约束的求值器：DNF 可编译则走快速路径，否则回退官方求值器。

    :param expression: 约束表达式
    :param param_names: 参数名列表
    :return: 求值函数，返回 True / False / None(不可判定)
    """
    try:
        body = ast.parse(expression, mode="eval").body
    except SyntaxError:
        body = None
    dnf = to_dnf(body) if body is not None else None
    if dnf is not None:
        return lambda row: any(literal_matches(row, conjunction) for conjunction in dnf)

    from agent.generators.operator_param_combine.combination_result_generator.engine import build_constraint
    constraint = build_constraint((expression,), list(param_names))

    def _evaluate(row: Dict[str, Dict[str, Any]]) -> Optional[bool]:
        try:
            return constraint.evaluate(row)
        except Exception:
            return None

    return _evaluate


def literal_matches(row: Dict[str, Dict[str, Any]], literals: Sequence[Tuple[str, Any]]) -> bool:
    """判断一组字面量在行上是否全部成立。

    :param row: {param: {attr: value}}
    :param literals: 来自 to_dnf 的字面量序列
    :return: True 表示全部成立
    """
    for literal in literals:
        if literal[0] == "in":
            if _column_value(row, literal[1]) not in literal[2]:
                return False
        else:
            left_value = _column_value(row, literal[1])
            right_value = _column_value(row, literal[2])
            if left_value is None or right_value is None or left_value != right_value:
                return False
    return True


def complete_row(row: Dict[str, Dict[str, Any]],
                 pins: Dict[str, Any],
                 evaluators: Sequence[Callable[[Dict[str, Dict[str, Any]]], Optional[bool]]],
                 expressions: Sequence[str],
                 domains: Dict[str, Dict[str, List[Any]]],
                 max_nodes: int,
                 deadline: float) -> Optional[Dict[str, Dict[str, Any]]]:
    """以 pins 为锚补齐其余列，使整行满足全部约束。

    :param row: 原始行
    :param pins: 锚定的列取值（含目标列，不可改）
    :param evaluators: 全量约束求值器
    :param expressions: 全量约束表达式（用于定位可改列）
    :param domains: {param: {attr: [取值...]}}
    :param max_nodes: 搜索节点上限
    :param deadline: 时间上限（time.time() 语义）
    :return: 补齐后的行；失败返回 None
    """
    seed = apply_pins(row, pins)
    if all(evaluate(seed) is not False for evaluate in evaluators):
        return seed

    violated = [index for index, evaluate in enumerate(evaluators) if evaluate(seed) is False]
    editable: Set[str] = set()
    for index in violated:
        editable |= referenced_columns(expressions[index])
    editable -= set(pins.keys())
    ordered = sorted(editable)
    counter = {"nodes": 0}

    def consistent(candidate: Dict[str, Dict[str, Any]]) -> bool:
        for evaluate in evaluators:
            if evaluate(candidate) is False:
                return False
        return True

    def search(position: int, current: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Dict[str, Any]]]:
        counter["nodes"] += 1
        if counter["nodes"] > max_nodes or time.time() > deadline:
            return None
        if position == len(ordered):
            return current if consistent(current) else None
        column = ordered[position]
        param, attr = column.split("_", 1)
        values = (domains.get(param) or {}).get(attr) or []
        if not values:
            return search(position + 1, current)
        for value in values:
            candidate = {name: dict(attrs) for name, attrs in current.items()}
            candidate.setdefault(param, {})[attr] = value
            found = search(position + 1, candidate)
            if found is not None:
                return found
        return None

    return search(0, seed)

def complete_rows(rows: List[Dict[str, Dict[str, Any]]],
                  expressions: Sequence[str],
                  param_names: Sequence[str],
                  domains: Dict[str, Dict[str, List[Any]]],
                  row_budget_ms: float = 500.0,
                  total_budget_s: float = 20.0,
                  max_nodes: int = 20000,
                  dry_run: bool = True,
                  target_columns: Optional[Sequence[str]] = None,
                  max_target_columns: int = DEFAULT_MAX_TARGET_COLUMNS,
                  mean_factor: float = DEFAULT_RARE_MEAN_FACTOR) -> CompletionReport:
    """对组合行做就地成套化（默认 dry-run，只统计不改行）。

    示例数据：
        给定组合行与约束集 -> 自动锁定结构性目标列，把取值罕见的非法行补成合法行
    :param rows: 组合行列表（非 dry_run 时会就地修改）
    :param expressions: 全量约束表达式
    :param param_names: 参数名列表
    :param domains: 参数域
    :param row_budget_ms: 单行时间预算（毫秒）
    :param total_budget_s: 总时间预算（秒）
    :param max_nodes: 单行节点上限
    :param dry_run: True 时只统计，不改动 rows
    :param target_columns: 显式指定目标列；None 时按分支覆盖度自动推导
    :param max_target_columns: 自动推导时取前几列
    :param mean_factor: 目标列取值频次低于「平均频次 × 该系数」即视为罕见
    :return: CompletionReport
    """
    started = time.time()
    report = CompletionReport(rows_total=len(rows), dry_run=dry_run)
    evaluators = [make_evaluator(expression, param_names) for expression in expressions]
    branches = extract_branches(expressions)
    targets = list(target_columns) if target_columns else select_target_columns(
        branches, domains, max_target_columns)
    report.target_columns = targets
    frequencies: Dict[Tuple[str, str], int] = {}
    for row in rows:
        for column in targets:
            value = _column_value(row, column)
            if value is None:
                continue
            key = (column, str(value))
            frequencies[key] = frequencies.get(key, 0) + 1
    for row_index, row in enumerate(rows):
        anchors = rare_anchor(row, targets, frequencies, len(rows), mean_factor)
        if not anchors:
            report.skipped += 1
            report.outcomes.append(CompletionOutcome(row_index, {}, "skipped"))
            continue
        report.rows_targeted += 1
        if all(evaluate(row) is not False for evaluate in evaluators):
            report.already_legal += 1
            report.outcomes.append(CompletionOutcome(row_index, anchors, "already_legal"))
            continue
        if time.time() - started > total_budget_s:
            report.budget += 1
            report.outcomes.append(CompletionOutcome(row_index, anchors, "budget"))
            continue
        deadline = time.time() + row_budget_ms / 1000.0
        # 只考虑「明确固定了每个目标列且取值一致」的分支：这类分支信息量最大；
        # 不固定目标列的分支无法约束该列的合法配套，试了也只是消耗预算。
        candidates = [
            (position, branch) for position, branch in enumerate(branches)
            if all(column in branch.pins and pin_matches(branch.pins[column], value)
                   for column, value in anchors.items())]
        candidates.sort(key=lambda item: (
            -len(item[1].pins),
            sum(1 for column, pin in item[1].pins.items()
                if not pin_matches(pin, _column_value(row, column))),
            item[0]))
        done = False
        for branch_index, branch in candidates:
            pins = dict(branch.pins)
            pins.update(anchors)
            completed = complete_row(row, pins, evaluators, expressions, domains, max_nodes, deadline)
            if completed is None:
                if time.time() > deadline:
                    break
                continue
            changed = []
            for param, attrs in completed.items():
                for attr, value in attrs.items():
                    original = (row.get(param) or {}).get(attr)
                    if original != value:
                        changed.append(("{}__{}".format(param, attr), original, value))
            report.completed += 1
            report.outcomes.append(
                CompletionOutcome(row_index, anchors, "completed", changed, branch_index))
            if not dry_run:
                rows[row_index] = completed
            done = True
            break
        if done:
            continue
        if time.time() > deadline:
            report.budget += 1
            report.outcomes.append(CompletionOutcome(row_index, anchors, "budget"))
        else:
            report.not_fixed += 1
            report.outcomes.append(CompletionOutcome(row_index, anchors, "not_fixed"))
    report.elapsed_ms = int((time.time() - started) * 1000)
    return report

def completion_diagnosis(report: CompletionReport, operator_name: str = "") -> str:
    """返回「为何没有产生任何成套行」的诊断信息；有产出时返回空串。

    示例数据：completed=0 且 target_columns=[] -> 提示自动推导未找到目标列，需显式指定
    :param report: 统计结果
    :param operator_name: 算子名（用于日志定位）
    :return: 诊断文本，无问题时为空串
    """
    if report.completed > 0:
        return ""
    prefix = "[row-completion] completed 0, operator '{}': ".format(operator_name or "<unknown>")
    if not report.target_columns:
        return prefix + ("自动推导未找到可用目标列（约束里没有被枚举出 >= 3 个取值的列）；"
                         "若该算子确有场景表，请用 --row_completion_target_columns 显式指定")
    if report.rows_targeted == 0:
        return prefix + "目标列 {} 的取值在本次行集里都不属罕见（频次均高于平均），无需成套化".format(
            report.target_columns)
    if report.already_legal == report.rows_targeted:
        return prefix + "目标行 {} 条本来就合法，没有需要补齐的行".format(report.rows_targeted)
    if report.not_fixed:
        return prefix + "目标行 {} 条不合法，但 {} 条在任何固定目标列的分支下都找不到合法补齐".format(
            report.rows_targeted, report.not_fixed)
    if report.budget:
        return prefix + "目标行 {} 条不合法，其中 {} 条因预算耗尽未完成（可调大 row_budget_ms）".format(
            report.rows_targeted, report.budget)
    return prefix + "没有可成套化的行"