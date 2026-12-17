# -*- coding: UTF-8 -*-
"""确定性预检（static pre-filter）：进 Z3 冲突消解之前，先用 Python 摘掉必然冲突的采样值。

为什么需要
    采样值（shape、标量取值、列表长度、维度数意图）是各参数独立抽的，常与跨参数约束矛盾。
    现在全靠 Z3 的 unsat_core 一轮轮摘，摘谁取决于 Z3 每轮返回的冲突核。一旦先摘掉标量种子（如 headSize == 8），
    另一头仍钉着的 shape（keyIn.shape == [2, 65534]）就与已变自由的标量组成「实际无解、Z3 却证不出」的残余公式，整次尝试空等两个 90 秒

做什么（只摘软静态；不改采样值，不改文档约束）
    0 自相矛盾的标量种子：某条约束为假，而它能摘的候选只有这一个种子 → 先摘种子。
    1 非种子：约束为假时，按「输出侧 > 派生侧 > 登记顺序」摘一条 shape / 维度数意图 / 列表长度。
    2 其余种子：第 1 步做不动时才轮到种子（与 choice_core 的「种子最后扔」同序）。
    3 整除可行性：``A % S == 0`` 里 A 钉着、S 已自由时，枚举 S 的合法取值（只能取 A 的因子）；
      一个都不成立就摘掉 A 的 shape。

修复优先
    开启后，上面本该摘掉的那条软静态先尝试就地修复，修不好才摘：
    - 回代：``y.shape == x.shape``、``a.shape[1] == b.shape[1]``、``n == x.shape[0]``、``len(x) == 3``，
      等号一侧是待修的采样值、另一侧能求出具体值 → 直接写入。
    - 就近重采样：区间 / 同余 / 成员约束（``H <= c``、``H % 16 == 0``、``H in [...]``）→
      从当前值就近找一个使该式成立的值；整除式 ``A % S == 0`` 对自由的 S 无解时同理。
    每次修复都要过三道检查才采纳：触发约束成立、同一参数原先成立的约束不回退、张量元素总数不超限；
    同一条软静态最多修 2 次，防止两条约束来回拉锯。修复值写回采样值和软静态，Z3 拿到的是钉死的合法值。
    整 shape 修成不同维度数时，该参数原来的维度数意图（``len(x.shape) == N``）一并摘掉，撤销时恢复：
    留着就和修好的 shape 矛盾，Z3 会把两条一起摘掉，修了等于白修。

不做什么
    - 不替换 choice_no_conflicts_expr_core：Python 判不了的冲突仍由它兜底。
    - 不摘 dtype / format：这类冲突 Z3 判得很快，而 dtype 字面量写法多，求值容易误判。
    - 不改采样值（修复），那是后续增强。

求值器（本文件自带；没有改 case_expr_evaluator.eval_constraint，那个函数用例落盘前的复核还在用）
    求值做的事：把这次用例已知的采样值代入约束表达式，算出「成立 / 不成立 / 算不出来」。
    算不出来的约束（某个参数的 shape、取值、长度这次没有采样值，或表达式里有不认识的写法）不处理，留给 Z3。
    没有直接用现成的 eval_constraint，是因为它算不了三类常见约束：
    - 带 all(...) / any(...) 的约束：报 NameError。一是没有 range 这个函数；二是它把参数放在局部作用域，
      而 all(...) / any(...) 括号里的参数名只在全局作用域找。
    - len(列表参数)、不带 .range_value 的标量运算（如 n % 16）：报 TypeError。
    - dtype 写法对不上：约束里写 'FLOAT32'，采样值里是 'fp32'，会被算成不成立。
    本文件的求值器对这三处做了处理：参数名放到全局作用域；内置函数补上 range、prod；
    约束表达式先做一次和 Z3 入口相同的写法替换（apply_keyword_replace，'FLOAT16' 改成 'fp16'）再比较；
    不带引号的 dtype 名（如 x.dtype in [FLOAT16, FLOAT32]）当作字符串。
"""
from __future__ import annotations

import ast
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor
from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import DataMatchMap, GlobalConfig, ParamModelConfig
from agent.generators.param_constraint_solve.case_expr_evaluator import SAFE_BUILTINS, _CeilDivRewriter

logger = LazyLogger()

# 约束字面量替换后可能出现的全部 dtype 短名；采样值的 dtype 归一后不在其中就不钉
_KNOWN_DTYPES = frozenset(DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP.values())

# 可摘的通道：shape（含被 len(x.shape) 引用时的维度数意图）、标量取值、列表长度
CHANNEL_SHAPE = "shape"
CHANNEL_RANK = "rank"
CHANNEL_VALUE = "range_value"
CHANNEL_LENGTH = "length"

REASON_SEED_SELF = "self-invalid-seed"
REASON_NON_SEED = "conflict-non-seed"
REASON_SEED = "conflict-seed"
REASON_DIVISIBILITY = "divisibility-infeasible"
REASON_RANK_FOLLOW = "shape-repaired-rank-changed"

_EVAL_BUILTINS = dict(SAFE_BUILTINS)
_EVAL_BUILTINS.setdefault("range", range)
_EVAL_BUILTINS.setdefault("prod", math.prod)
# 约束里的裸 dtype 名（apply_keyword_replace 之后是短名）当字符串字面量用
for _short in set(DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP.values()):
    _EVAL_BUILTINS.setdefault(_short, _short)


class _Undecided(Exception):
    """取值未钉或无法求值：所在约束不可判定。"""


class _Unknown:
    """未钉的通道：任何取值、运算、求真值都抛错。"""

    def _bad(self, *args, **kwargs):
        raise _Undecided("unpinned")
    __getattr__ = _bad
    __getitem__ = _bad
    __len__ = _bad
    __iter__ = _bad
    __bool__ = _bad
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _bad
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _bad
    __truediv__ = __rtruediv__ = __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = _bad
    __hash__ = None


class _UnknownShape(_Unknown):
    """shape 各维未知、维度数已知：只有 len() 可用。"""

    def __init__(self, rank: int):
        self.rank = rank

    def __len__(self):
        return self.rank


class _Scalar:
    """标量取值：支持与数值的算术和比较，暴露 .range_value / .dtype。"""

    __slots__ = ("value", "dtype")

    def __init__(self, value, dtype=None):
        self.value = value
        self.dtype = dtype

    @property
    def range_value(self):
        return self.value

    def __bool__(self):
        return bool(self.value)

    def __eq__(self, other):
        if isinstance(other, _Unknown):
            raise _Undecided("unpinned")
        if isinstance(other, (int, float, str)) or other is None:
            return self.value == other
        raise _Undecided("unsupported comparison")

    def __ne__(self, other):
        return not self.__eq__(other)

    def _arith(self, other, fn, reflected=False):
        if isinstance(other, _Unknown) or not isinstance(other, (int, float)):
            raise _Undecided("unpinned")
        left, right = (other, self.value) if reflected else (self.value, other)
        return fn(left, right)

    def __lt__(self, other): return self._arith(other, lambda a, b: a < b)
    def __le__(self, other): return self._arith(other, lambda a, b: a <= b)
    def __gt__(self, other): return self._arith(other, lambda a, b: a > b)
    def __ge__(self, other): return self._arith(other, lambda a, b: a >= b)
    def __add__(self, other): return self._arith(other, lambda a, b: a + b)
    def __radd__(self, other): return self._arith(other, lambda a, b: a + b, True)
    def __sub__(self, other): return self._arith(other, lambda a, b: a - b)
    def __rsub__(self, other): return self._arith(other, lambda a, b: a - b, True)
    def __mul__(self, other): return self._arith(other, lambda a, b: a * b)
    def __rmul__(self, other): return self._arith(other, lambda a, b: a * b, True)
    def __truediv__(self, other): return self._arith(other, lambda a, b: a / b)
    def __rtruediv__(self, other): return self._arith(other, lambda a, b: a / b, True)
    def __floordiv__(self, other): return self._arith(other, lambda a, b: a // b)
    def __rfloordiv__(self, other): return self._arith(other, lambda a, b: a // b, True)
    def __mod__(self, other): return self._arith(other, lambda a, b: a % b)
    def __rmod__(self, other): return self._arith(other, lambda a, b: a % b, True)
    def __neg__(self): return -self.value
    __hash__ = None


class _Param:
    """命名空间里的参数：只暴露已钉死的通道。"""

    __slots__ = ("name", "kind", "_shape", "_rank", "_value", "_length", "_dtype", "_format")

    def __init__(self, name: str, kind: str):
        self.name = name
        self.kind = kind
        self._shape = self._rank = self._value = self._length = None
        self._dtype = self._format = None

    @property
    def shape(self):
        if self._shape is not None:
            return self._shape
        if self._rank is not None:
            return _UnknownShape(self._rank)
        return _Unknown()

    @property
    def dtype(self):
        return self._dtype if self._dtype is not None else _Unknown()

    @property
    def format(self):
        return self._format if self._format is not None else _Unknown()

    @property
    def range_value(self):
        # 列表元素未钉：len() 之外一律不可判定
        if self.kind == "scalar" and self._value is not None:
            return self._value
        return _Unknown()

    def value(self):
        """裸参数名的求值结果：标量给取值，其余给自身（只支持 is None / 属性访问 / len）。"""
        if self.kind == "scalar":
            return self._value if self._value is not None else _Unknown()
        return self

    def __len__(self):
        if self._length is None:
            raise _Undecided("unpinned")
        return self._length

    def __getitem__(self, item):
        raise _Undecided("list element unpinned")

    def __eq__(self, other):
        raise _Undecided("bare tensor/list name is not comparable")

    __hash__ = None

    @property
    def is_pinned(self):
        """标量：取值已钉；其余：任意一个可摘通道已钉。"""
        if self.kind == "scalar":
            return self._value is not None
        return self._shape is not None or self._rank is not None or self._length is not None

    def has_channel(self, channel: str) -> bool:
        if channel == CHANNEL_SHAPE:
            return self._shape is not None
        if channel == CHANNEL_RANK:
            return self._rank is not None
        if channel == CHANNEL_VALUE:
            return self._value is not None
        if channel == CHANNEL_LENGTH:
            return self._length is not None
        return False

    def pin_value(self, value):
        self._value = _Scalar(value, self._dtype)

    def unpin(self, channel: str):
        if channel == CHANNEL_SHAPE:
            self._shape = None
        elif channel == CHANNEL_RANK:
            self._rank = None
        elif channel == CHANNEL_VALUE:
            self._value = None
        elif channel == CHANNEL_LENGTH:
            self._length = None


@dataclass
class PrefilterResult:
    """预检结果：筛选后的软静态 + 摘除明细（静态式, 原因, 触发约束）+ 计数。"""
    static_exprs: List[str]
    dropped: List[Tuple[str, str, str]] = field(default_factory=list)
    # 修复明细：(目标描述, 旧值, 新值)
    repaired: List[Tuple[str, Any, Any]] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)


def static_prefilter_enabled() -> bool:
    """环境变量 STATIC_PREFILTER（0/false/off/no 关闭）> GlobalConfig.STATIC_PREFILTER_ENABLED。"""
    raw = os.environ.get("STATIC_PREFILTER")
    if raw is not None and raw.strip():
        return raw.strip().lower() not in ("0", "false", "off", "no")
    return bool(GlobalConfig.STATIC_PREFILTER_ENABLED)


def static_prefilter_repair_enabled() -> bool:
    """环境变量 STATIC_PREFILTER_REPAIR（0/false/off/no 关闭）> GlobalConfig.STATIC_PREFILTER_REPAIR。"""
    raw = os.environ.get("STATIC_PREFILTER_REPAIR")
    if raw is not None and raw.strip():
        return raw.strip().lower() not in ("0", "false", "off", "no")
    return bool(GlobalConfig.STATIC_PREFILTER_REPAIR)


# ---------------------------------------------------------------------------
# 求值
# ---------------------------------------------------------------------------

def _parse(expr: str, keywords) -> Optional[ast.expr]:
    try:
        text = ExpressionPreprocessor.apply_keyword_replace(
            ExpressionPreprocessor.normalize_json_null(expr))
        tree = _CeilDivRewriter().visit(ExpressionPreprocessor.parse_expression(text, keywords))
        return tree.body if isinstance(tree, ast.Expression) else None
    except Exception:  # noqa: BLE001 病态表达式统一按不可判定处理
        return None


def _scope(ns: Dict[str, _Param]) -> dict:
    """求值用的 globals：参数名 → 裸名求值结果（标量给取值，其余给自身）。

    推导式 / 生成器的自由变量只查 globals，所以命名空间放进 globals 而不是 locals。
    """
    scope = {"__builtins__": _EVAL_BUILTINS}
    scope.update({name: p.value() for name, p in ns.items()})
    return scope


def _eval_node(node: ast.AST, ns: Dict[str, _Param], keywords=()) -> Optional[bool]:
    """在钉值命名空间上对 AST 节点求值：True / False / None（不可判定）。节点不被改写。"""
    try:
        return bool(eval(_compiled(node), _scope(ns), {}))  # noqa: S307 沙箱内建
    except Exception:  # noqa: BLE001 含 _Undecided
        return None


def _eval_value(node: ast.AST, ns: Dict[str, _Param], keywords=()):
    """对子表达式取具体值；取不到返回 None。"""
    try:
        return eval(_compiled(node), _scope(ns), {})  # noqa: S307
    except Exception:  # noqa: BLE001
        return None


def _compiled(node: ast.AST):
    """编译结果缓存在节点上：同一轮预检里一个节点会被反复求值（每摘一条就全量重估）。"""
    code = getattr(node, "_prefilter_code", None)
    if code is None:
        code = compile(ast.Expression(body=node), "<static-prefilter>", "eval")
        node._prefilter_code = code
    return code


def _false_units(node: ast.AST, ns, keywords=()) -> List[ast.expr]:
    """拆出当前求值为假的最小子式（修复目标的最小单元）。

    And 逐项下钻；IfExp 守卫为真时下钻 body（守卫为假则无违例，守卫不可判定则整节点保留）；
    Or 整体为假时作为违例单元（不深入，避免语义歧义）。
    """
    units: List[ast.expr] = []
    _collect_units(node, ns, keywords, units)
    return units


def _collect_units(node, ns, keywords, units: List[ast.expr]) -> None:
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        for operand in node.values:
            _collect_units(operand, ns, keywords, units)
        return
    if isinstance(node, ast.IfExp):
        guard = _eval_node(node.test, ns, keywords)
        if guard is True:
            _collect_units(node.body, ns, keywords, units)
        elif guard is False:
            _collect_units(node.orelse, ns, keywords, units)
        else:
            if _eval_node(node, ns, keywords) is False:
                units.append(node)
        return
    if _eval_node(node, ns, keywords) is False:
        units.append(node)


def _leaf_units(node: ast.AST, ns, keywords=()) -> List[ast.expr]:
    """把约束拆成「合取单元」：And 逐项、守卫可判定的 IfExp 取命中的分支。"""
    units: List[ast.expr] = []

    def walk(n):
        if isinstance(n, ast.BoolOp) and isinstance(n.op, ast.And):
            for operand in n.values:
                walk(operand)
            return
        if isinstance(n, ast.IfExp):
            guard = _eval_node(n.test, ns, keywords)
            if guard is True:
                walk(n.body)
            elif guard is False:
                walk(n.orelse)
            return
        units.append(n)

    walk(node)
    return units


def _channels(node: ast.AST, names: Set[str]) -> Set[Tuple[str, str]]:
    """子式引用的 (参数, 通道)；p.shape 被 len() 包住时同时引用维度数。"""
    out: Set[Tuple[str, str]] = set()
    len_args = {id(n.args[0]) for n in ast.walk(node)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "len" and n.args}
    attr_bases = {n.value.id for n in ast.walk(node)
                  if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    for n in ast.walk(node):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in names:
            if n.attr == "shape":
                out.add((n.value.id, CHANNEL_SHAPE))
                if id(n) in len_args:
                    out.add((n.value.id, CHANNEL_RANK))
            elif n.attr == "range_value":
                out.add((n.value.id, CHANNEL_VALUE))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "len" \
                and n.args and isinstance(n.args[0], ast.Name) and n.args[0].id in names:
            out.add((n.args[0].id, CHANNEL_LENGTH))
        elif isinstance(n, ast.Name) and n.id in names and n.id not in attr_bases \
                and id(n) not in len_args:
            out.add((n.id, CHANNEL_VALUE))
    return out


_RE_STATIC_SHAPE = re.compile(r"^(\w+)\.shape == ")
_RE_STATIC_RANK = re.compile(r"^len\((\w+)\.shape\) == (\d+)$")
_RE_STATIC_LIST_VALUE = re.compile(r"^(\w+)\.range_value\[0\] == ")
_RE_STATIC_VALUE = re.compile(r"^(\w+)\.range_value == (.+)$")
_RE_STATIC_LENGTH = re.compile(r"^len\((\w+)\) == (-?\d+)$")


def static_channel(static_expr: str) -> Optional[Tuple[str, str]]:
    """软静态表达式 → (参数, 通道)。域约束、dtype/format、维度上限等不可摘的返回 None。"""
    m = _RE_STATIC_SHAPE.match(static_expr)
    if m:
        return (m.group(1), CHANNEL_SHAPE)
    m = _RE_STATIC_RANK.match(static_expr)
    if m:
        return (m.group(1), CHANNEL_RANK)
    m = _RE_STATIC_LIST_VALUE.match(static_expr)
    if m:
        return (m.group(1), CHANNEL_VALUE)
    m = _RE_STATIC_VALUE.match(static_expr)
    if m:
        rhs = m.group(2).strip()
        if re.fullmatch(r"-?\d+(\.\d+)?|True|False|\[[-\d,\.\ ]*\]", rhs):
            return (m.group(1), CHANNEL_VALUE)
        return None
    m = _RE_STATIC_LENGTH.match(static_expr)
    if m:
        return (m.group(1), CHANNEL_LENGTH)
    return None


def _is_seed(static_expr: str) -> bool:
    return bool(re.match(r"^(\w+)\.range_value == ", static_expr or ""))


def _is_rank_pin(static_expr: str) -> bool:
    return bool(re.match(r"^len\(\w+(\.shape)?\)\s*(in\b|==)", static_expr or ""))


def run_static_prefilter(operator_name: str, case_input_map: Dict[str, Any], constraint_exprs: Iterable[str],
                         static_exprs: List[str], output_params: Set[str], derived_params: Set[str],
                         param_names: Iterable[str] = (), repair: Optional[bool] = None) -> PrefilterResult:
    """预检主入口：采样值代入文档约束逐条求值，按固定顺序摘掉必然冲突的软静态。

    :param operator_name: 算子名（日志用）
    :param case_input_map: {参数名: InputCaseConfig}，只读
    :param constraint_exprs: 硬约束文本（缺席参数已替换），可含取值域等 domain 静态式
    :param static_exprs: choice_core 待用的软静态列表
    :param output_params / derived_params: 丢弃优先级用的输出侧、派生侧参数名
    :param param_names: 参数全集（含 Python 关键字参数名时用于别名转义）
    :param repair: 是否「修复优先」；None 表示按开关（环境变量 STATIC_PREFILTER_REPAIR / GlobalConfig）
    :return: PrefilterResult；预检自身出错时原样返回输入（fail-open）
    """
    statics = list(static_exprs)
    try:
        return _prefilter(operator_name, case_input_map, list(constraint_exprs or []),
                          statics, set(output_params or ()), set(derived_params or ()),
                          list(param_names or ()), _repair_flag(repair))
    except Exception as e:  # noqa: BLE001 预检自身出错不得影响主流程
        logger.warning(f"[prefilter] skipped by error, operator name : '{operator_name}', err msg : '{e!r}'")
        return PrefilterResult(static_exprs=statics, stats={"error": 1})


def _kind_of(case_input) -> str:
    z3_type = DataMatchMap.Z3_VAR_TYPE_MAP.get(getattr(case_input, "type", None))
    if z3_type in ("tensor", "tensor_list"):
        return "tensor"
    return "list" if z3_type == "list" else "scalar"


def _normalize_dtype(dtype: str) -> str:
    """采样值里的 dtype 写法归一到约束字面量替换后的写法。

    apply_keyword_replace 把约束里的 'DOUBLE' / 'float32' 都换成 'fp64' / 'fp32'，而采样值里
    仍有 'double'（2664 次 / 13024 条用例）、'int'、'float32' 的旧写法；不归一就会把
    ``x.dtype == 'DOUBLE'`` 误判成假。两处用同一张表。
    """
    return DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP.get(dtype, dtype)


def _touches_dtype_or_format(node: ast.AST) -> bool:
    """子式是否引用 dtype / format：这两类不归预检摘，涉及它们的冲突留给 choice_core。"""
    return any(isinstance(n, ast.Attribute) and n.attr in ("dtype", "format") for n in ast.walk(node))


def _divisors(n: int) -> List[int]:
    """|n| 的全部正因子（升序）。"""
    n = abs(n)
    small, large = [], []
    d = 1
    while d * d <= n:
        if n % d == 0:
            small.append(d)
            if d != n // d:
                large.append(n // d)
        d += 1
    return small + large[::-1]


def _repair_flag(repair) -> bool:
    return static_prefilter_repair_enabled() if repair is None else bool(repair)


def _prefilter(operator_name, case_input_map, constraint_exprs, statics, output_params, derived_params,
               param_names, do_repair) -> PrefilterResult:
    keywords = ExpressionPreprocessor.keyword_param_names(param_names)
    # ---- 1. 命名空间：dtype/format 有值就钉；其余通道只在对应软静态存在时才钉 ----
    ns: Dict[str, _Param] = {}
    for name, case_input in case_input_map.items():
        p = _Param(name, _kind_of(case_input))
        dtype = getattr(case_input, "dtype", None)
        if isinstance(dtype, str) and dtype:
            # 认不出的 dtype 写法不钉：留着当「不可判定」，比钉一个对不上字面量的值安全
            normalized = _normalize_dtype(dtype)
            if normalized in _KNOWN_DTYPES:
                p._dtype = normalized
        if isinstance(getattr(case_input, "format", None), str) and case_input.format:
            p._format = case_input.format
        ns[name] = p
    channel_of: Dict[str, Optional[Tuple[str, str]]] = {s: static_channel(s) for s in statics}
    for static_expr, channel in channel_of.items():
        if channel is None or channel[0] not in ns:
            continue
        p, case_input = ns[channel[0]], case_input_map[channel[0]]
        kind = channel[1]
        if kind == CHANNEL_SHAPE and isinstance(getattr(case_input, "shape", None), list):
            p._shape = list(case_input.shape)
        elif kind == CHANNEL_RANK:
            p._rank = int(_RE_STATIC_RANK.match(static_expr).group(2))
        elif kind == CHANNEL_VALUE and p.kind == "scalar" \
                and isinstance(getattr(case_input, "range_values", None), (int, float, bool)):
            p.pin_value(case_input.range_values)
        elif kind == CHANNEL_LENGTH and isinstance(getattr(case_input, "length", None), int):
            p._length = case_input.length

    # ---- 2. 硬约束解析 ----
    parsed: List[Tuple[str, ast.expr]] = []
    skipped = 0
    for expr in constraint_exprs:
        if not expr or not expr.strip() or expr.strip() == "True":
            continue
        node = _parse(expr, keywords)
        if node is None:
            skipped += 1
            continue
        parsed.append((expr, node))

    def unit_text(node: ast.expr) -> str:
        try:
            return ast.unparse(node)[:120]
        except Exception:  # noqa: BLE001
            return "<expr>"

    def candidates_of(unit: ast.expr, alive: List[str]) -> List[str]:
        refs = _channels(unit, set(ns))
        found = []
        for s in alive:
            if s in invalidated:
                continue
            channel = channel_of[s]
            if channel is None:
                continue
            if channel in refs or (channel[1] == CHANNEL_RANK and (channel[0], CHANNEL_SHAPE) in refs):
                found.append(s)
        return found

    def ordered(cands: List[str]) -> List[str]:
        """候选按处理优先级排好序：输出侧（维度数意图除外）> 派生侧 > 登记顺序。"""
        outs = [s for s in cands if channel_of[s][0] in output_params and not _is_rank_pin(s)]
        ders = [s for s in cands if channel_of[s][0] in derived_params and s not in outs]
        return outs + ders + [s for s in cands if s not in outs and s not in ders]

    alive = list(statics)
    dropped: List[Tuple[str, str, str]] = []
    repaired: List[Tuple[str, Any, Any]] = []
    # 整 shape 修复改成不同维度数后作废的维度数意图：只记在这里、不从 alive 里拿走，
    # 拿走会让后面的软静态位置前移，撤销时写不回原处；产出结果时再过滤
    invalidated: Set[str] = set()
    # 同一条软静态最多修 2 次、一轮预检的总修复次数有上限：防止两条约束来回拉锯
    repair_counts: Dict[Tuple[str, str], int] = {}
    repair_budget = 2 * len(statics) + 4

    def false_units_by_expr():
        """按约束顺序产出 (违例单元, 可摘候选)；只返回有可摘候选的违例。"""
        for expr, node in parsed:
            for unit in _false_units(node, ns, keywords):
                cands = candidates_of(unit, alive)
                if cands:
                    yield unit, cands

    def drop(static_expr: str, reason: str, trigger: str):
        alive.remove(static_expr)
        channel = channel_of[static_expr]
        if channel is not None and channel[0] in ns:
            ns[channel[0]].unpin(channel[1])
        dropped.append((static_expr, reason, trigger))
        logger.debug(f"[prefilter] drop '{static_expr[:80]}' ({reason}) : '{trigger}'")

    # ---- 修复优先（开关关闭时 try_repair* 恒返回 False，退化为只摘）----
    def related_units(param: str) -> List[ast.expr]:
        """引用该参数的约束，拆到合取单元。

        回退检查必须按单元比：``A and B`` 整条为假时 A 其实是成立的，只记整条的话，
        「修 B 把 A 弄坏」查不出来，同一个采样值会被来回改两次再被摘掉
        （2026-11-30 aclnnRopeWithSinCosCacheV2 真机运行实证：positions.shape 65534→4096→2）。
        """
        return [unit for _, node in parsed
                if any(isinstance(n, ast.Name) and n.id == param for n in ast.walk(node))
                for unit in _leaf_units(node, ns, keywords)]

    def snapshot(param: str) -> List[Tuple[ast.expr, Optional[bool]]]:
        """修复前，该参数涉及的每个合取单元的成立情况。"""
        return [(unit, _eval_node(unit, ns, keywords)) for unit in related_units(param)]

    # 写回栈：一次修复（含连带、连带中被弄坏约束的再修复）的所有写回都在上面，不采纳时整体撤销
    undo_stack: List[tuple] = []

    def write_value(param: str, channel: str, index: Optional[int], value) -> tuple:
        """把修复值写回采样值、软静态和命名空间；返回写回状态（压入写回栈，用于撤销）。"""
        p, case_input = ns[param], case_input_map[param]
        if channel == CHANNEL_SHAPE:
            old = list(case_input.shape)
            new = list(value) if index is None else list(old)
            if index is not None:
                new[index] = value
            case_input.shape = list(new)
            p._shape = list(new)
            text = f"{param}.shape == {list(new)}"
        elif channel == CHANNEL_VALUE:
            old = case_input.range_values
            case_input.range_values = value
            p.pin_value(value)
            text = f"{param}.range_value == {value}"
        else:
            old = case_input.length
            case_input.length = int(value)
            p._length = int(value)
            text = f"len({param}) == {int(value)}"
        position = next(i for i, s in enumerate(alive)
                        if s not in invalidated and channel_of[s] == (param, channel))
        old_text = alive[position]
        alive[position] = text
        channel_of[text] = (param, channel)
        # 整 shape 改成了不同维度数：该参数原来的维度数意图 len(p.shape) == N 已经不对，一并摘掉。
        # 不摘的话 Z3 会同时拿到「shape == 新值」和「len(shape) == 旧维度数」，把两条一起摘掉，修了等于白修
        # （2026-12-01 随机抽样 30 个算子：203 次整 shape 修复里 95 次如此，EluBackward 一个算子 50 次）。
        stale: List[str] = []
        if channel == CHANNEL_SHAPE and index is None and len(new) != len(old):
            for s in alive:
                if s not in invalidated and channel_of[s] == (param, CHANNEL_RANK):
                    invalidated.add(s)
                    p.unpin(CHANNEL_RANK)
                    dropped.append((s, REASON_RANK_FOLLOW, text))
                    stale.append(s)
                    logger.debug(f"[prefilter] drop '{s}' ({REASON_RANK_FOLLOW}) : '{text}'")
        state = (param, channel, old, old_text, position, stale)
        undo_stack.append(state)
        return state

    def undo_write(state):
        for i in range(len(undo_stack) - 1, -1, -1):
            if undo_stack[i] is state:
                del undo_stack[i]
                break
        param, channel, old, old_text, position, stale = state
        p, case_input = ns[param], case_input_map[param]
        if channel == CHANNEL_SHAPE:
            case_input.shape = list(old)
            p._shape = list(old)
        elif channel == CHANNEL_VALUE:
            case_input.range_values = old
            p.pin_value(old)
        else:
            case_input.length = old
            p._length = old
        alive[position] = old_text
        for s in stale:                                   # 维度数意图随 shape 一起恢复
            invalidated.discard(s)
            p._rank = int(_RE_STATIC_RANK.match(s).group(2))

    def mark() -> dict:
        """记下当前现场，供 rollback 整体回到这里。"""
        return {"undo": len(undo_stack), "repaired": len(repaired), "links": len(links),
                "link_undo": len(link_undo), "counts": dict(repair_counts), "dropped": len(dropped)}

    def rollback(mark) -> None:
        while len(undo_stack) > mark["undo"]:
            undo_write(undo_stack[-1])
        while len(link_undo) > mark["link_undo"]:
            link, source_value, dep_value = link_undo.pop()
            link["source_value"] = source_value
            link["dep_value"] = dep_value
        del repaired[mark["repaired"]:]
        del links[mark["links"]:]
        del dropped[mark["dropped"]:]
        repair_counts.clear()
        repair_counts.update(mark["counts"])

    def no_regression(before) -> bool:
        """修复前成立的约束单元，修复后必须仍然成立。"""
        return all(_eval_node(other, ns, keywords) is True for other, was in before if was is True)

    def channel_value(p: _Param, channel: str):
        """某个通道当前的完整取值（shape 是整个列表）；没值返回 None。"""
        if channel == CHANNEL_SHAPE:
            return list(p._shape) if isinstance(p._shape, list) else None
        if channel == CHANNEL_VALUE:
            return p._value.value if p._value is not None else None
        return p._length

    # 连带更新：回代时记下「谁的采样值是照着谁改出来的」。来源参数之后变了，照它改过的采样值要跟着变，
    # 否则再改来源就会被判成「弄坏了已经改好的那一方」，最后两边都被摘
    # （2026-11-30 aclnnRopeWithSinCosCacheV2 真机运行实证：queryOut 照 queryIn 改好后，queryIn 再要改就被拒）。
    links: List[Dict[str, Any]] = []
    # 回代关系被连带更新改动的撤销记录：(回代关系, 改动前的来源值, 改动前的依赖方值)
    link_undo: List[tuple] = []

    def cascade(param: str, channel: str, index: Optional[int], extra_before: List) -> List[tuple]:
        """把照着 (param, channel) 回代出来的采样值更新到它现在的新值；返回写回状态（用于撤销）。

        只在依赖方仍等于上次回代结果时才更新：它若已被别的修复改走，就不再跟着动，交给回退检查裁决。
        来源没有变化时什么都不做。
        """
        written: List[tuple] = []
        touched = {(param, channel)}
        for _ in range(len(links) + 1):
            changed = False
            for link in links:
                src_param, src_channel, src_index = link["src"]
                if (src_param, src_channel) not in touched:
                    continue
                if src_index is not None and index is not None and src_index != index:
                    continue
                source_now = channel_value(ns[src_param], src_channel)
                new_source = source_now if src_index is None else (source_now[src_index] if source_now is not None else None)
                if new_source is None or new_source == link["source_value"]:
                    continue
                dep_param, dep_channel, dep_index = link["dep"]
                if channel_value(ns[dep_param], dep_channel) != link["dep_value"]:
                    continue        # 依赖方已经被别的修复改走
                if dep_index is not None and not isinstance(new_source, (int, float)):
                    continue
                value = list(new_source) if dep_index is None and isinstance(new_source, list) else new_source
                if dep_channel == CHANNEL_VALUE and isinstance(value, list):
                    continue
                extra_before.append((snapshot(dep_param), dep_param))
                written.append(write_value(dep_param, dep_channel, dep_index, value))
                # 记下这条回代关系改动前的样子：整次修复不采纳时，回代关系也要一起还原，
                # 否则下一次尝试会因为「依赖方的值对不上」而不再连带
                link_undo.append((link, link["source_value"], link["dep_value"]))
                link["source_value"] = list(new_source) if isinstance(new_source, list) else new_source
                link["dep_value"] = channel_value(ns[dep_param], dep_channel)
                touched.add((dep_param, dep_channel))
                changed = True
            if not changed:
                break
        return written

    def may_follow(other: str, param: str) -> bool:
        """连带修复只允许「输出 / 派生侧跟着变」或「输入之间互相迁就」；不让输入去迁就输出的修改。"""
        if other in output_params or other in derived_params:
            return True
        return param not in output_params and param not in derived_params

    def fix_broken_units(before, param: str) -> bool:
        """X 改完后，把因这次改动由成立变成不成立的约束单元修回来（改等号另一侧的采样值）。

        只管这次改动之前就成立的单元；逐个尝试修另一侧，有一个修不回来就整体算失败。
        """
        for other, was in before:
            if was is True and _eval_node(other, ns, keywords) is False:
                cands = [s for s in ordered(candidates_of(other, alive))
                         if channel_of[s][0] != param and may_follow(channel_of[s][0], param)]
                if not any(try_repair(other, s, depth=1) for s in cands):
                    return False
        return True

    def dependents_ok(extra_before) -> bool:
        return all(no_regression(dep_before) and _element_count_ok(ns[dep_param])
                   for dep_before, dep_param in extra_before)

    def remember_link(param, channel, index, source):
        if source is not None and source[0] != param:
            links.append({"dep": (param, channel, index), "src": source,
                          "source_value": channel_value(ns[source[0]], source[1]) if source[2] is None
                          else channel_value(ns[source[0]], source[1])[source[2]],
                          "dep_value": channel_value(ns[param], channel)})

    def try_repair(unit: ast.expr, target_static: str, depth: int = 0) -> bool:
        key = channel_of[target_static]
        if not do_repair or len(repaired) >= repair_budget or repair_counts.get(key, 0) >= 2:
            return False
        param, channel = key
        before = snapshot(param)
        for index, value, source in _repair_plans(unit, param, channel, ns, keywords):
            saved = mark()
            try:
                state = write_value(param, channel, index, value)
            except Exception:  # noqa: BLE001 写回失败（如找不到对应软静态）就换下一个候选
                rollback(saved)
                continue
            extra_before: List = []
            cascade_states = cascade(param, channel, index, extra_before)
            ok = (_eval_node(unit, ns, keywords) is True and _element_count_ok(ns[param])
                  and dependents_ok(extra_before))
            if ok and not no_regression(before) and depth == 0:
                # 这次改动把原先成立的约束弄坏了：试着改另一侧把它修回来
                ok = fix_broken_units(before, param)
            if ok and no_regression(before):
                repair_counts[key] = repair_counts.get(key, 0) + 1
                repaired.append((f"{param}.{channel}", state[2], value))
                remember_link(param, channel, index, source)
                for dep_state in cascade_states:
                    repaired.append((f"{dep_state[0]}.{dep_state[1]}", dep_state[2],
                                    channel_value(ns[dep_state[0]], dep_state[1])))
                logger.debug(f"[prefilter] repair '{param}.{channel}' {state[2]} -> {value} : '{unit_text(unit)}'")
                return True
            rollback(saved)
        return False

    def try_repair_divisibility(unit, left_node, shape_static, a: int, scalar_name: str) -> bool:
        """A % S == 0 对自由的 S 无解：把 A（X.shape[i]）就近改成一个存在合法因子的值。"""
        key = channel_of[shape_static]
        if not do_repair or len(repaired) >= repair_budget or repair_counts.get(key, 0) >= 2:
            return False
        param = key[0]
        index = _const_index(left_node, param)
        if index is None:
            return False
        before = snapshot(param)
        for delta in range(1, 257):
            for value in (a - delta, a + delta):
                if not 1 <= value <= ParamModelConfig.TENSOR_SHAPE_MAX_VALUE:
                    continue
                saved = mark()
                state = write_value(param, CHANNEL_SHAPE, index, value)
                extra_before: List = []
                cascade_states = cascade(param, CHANNEL_SHAPE, index, extra_before)
                if (_divisibility_feasible(value, scalar_name, unit, parsed, ns, keywords)
                        and no_regression(before) and _element_count_ok(ns[param])
                        and dependents_ok(extra_before)):
                    repair_counts[key] = repair_counts.get(key, 0) + 1
                    repaired.append((f"{param}.shape[{index}]", a, value))
                    for dep_state in cascade_states:
                        repaired.append((f"{dep_state[0]}.{dep_state[1]}", dep_state[2],
                                        channel_value(ns[dep_state[0]], dep_state[1])))
                    logger.debug(f"[prefilter] repair '{param}.shape[{index}]' {a} -> {value} : '{unit_text(unit)}'")
                    return True
                rollback(saved)
        return False

    # ---- 3. 摘除（能修则先修）：自相矛盾的种子 → 非种子 → 其余种子 ----
    def run_phase(choose) -> int:
        """反复调用 choose() 选出 (按优先级排好的候选, 原因, 违例单元)，直到选不出为止。

        候选按优先级逐个尝试修复：排第一的修不了（或修了会让原先成立的约束不成立）就换下一个；
        都修不了才摘掉排第一的那个。
        """
        count = 0
        for _ in range(3 * len(statics) + repair_budget + 1):
            target = choose()
            if target is None:
                return count
            cands, reason, unit = target
            if not any(try_repair(unit, static_expr) for static_expr in cands):
                drop(cands[0], reason, unit_text(unit))
                count += 1
        return count

    def choose_seed_self():
        """约束为假，且它能摘的候选全是同一个标量的种子：这个种子必然要处理，先处理。

        子式还引用了 dtype / format 时不走这里 —— 那种冲突 choice_core 可以靠丢 dtype 解决，
        而「种子最后扔」的优先级应当保留。
        """
        for unit, cands in false_units_by_expr():
            if (all(_is_seed(s) for s in cands) and len({channel_of[s][0] for s in cands}) == 1
                    and not _touches_dtype_or_format(unit)):
                return ordered(cands), REASON_SEED_SELF, unit
        return None

    def choose_non_seed():
        for unit, cands in false_units_by_expr():
            non_seed = [s for s in cands if not _is_seed(s)]
            if non_seed:
                return ordered(non_seed), REASON_NON_SEED, unit
        return None

    def choose_seed():
        for unit, cands in false_units_by_expr():
            return ordered(cands), REASON_SEED, unit
        return None

    n_seed_self = run_phase(choose_seed_self)
    n_non_seed = run_phase(choose_non_seed)
    n_seed = run_phase(choose_seed)

    # ---- 4. 整除可行性：A % S == 0 里 A 钉着、S 已自由 ----
    n_divisibility = 0
    for expr, node in parsed:
        for unit in _leaf_units(node, ns, keywords):
            hit = _divisibility_target(unit, ns, keywords)
            if hit is None:
                continue
            a, scalar_name, left_node = hit
            shape_static = _pinned_shape_static(left_node, ns, alive, channel_of)
            if shape_static is None or _divisibility_feasible(a, scalar_name, unit, parsed, ns, keywords):
                continue
            if try_repair_divisibility(unit, left_node, shape_static, a, scalar_name):
                continue
            drop(shape_static, REASON_DIVISIBILITY, unit_text(unit))
            n_divisibility += 1

    unevaluable = skipped + sum(1 for _, node in parsed if _eval_node(node, ns, keywords) is None)
    kept = [s for s in alive if s not in invalidated]
    n_rank_follow = sum(1 for _, reason, _ in dropped if reason == REASON_RANK_FOLLOW)
    stats = {
        "constraints": len(parsed) + skipped, "unevaluable": unevaluable, "statics": len(statics),
        "dropped_seed_self": n_seed_self, "dropped_non_seed": n_non_seed, "dropped_seed": n_seed,
        "dropped_divisibility": n_divisibility, "dropped_rank_follow": n_rank_follow,
        "repaired": len(repaired), "kept": len(kept),
    }
    summary = (f"[prefilter] operator '{operator_name}': {stats['constraints']} hard constraints "
               f"({unevaluable} unevaluable), {len(statics)} statics | dropped {len(dropped)} "
               f"(self-invalid seed {n_seed_self}, non-seed {n_non_seed}, seed {n_seed}, "
               f"divisibility {n_divisibility}, shape-repaired rank-changed {n_rank_follow}), "
               f"repaired {len(repaired)} | kept {len(kept)}")
    if dropped:
        logger.info(summary)
    else:
        logger.debug(summary)
    return PrefilterResult(static_exprs=kept, dropped=dropped, repaired=repaired, stats=stats)


def _element_count_ok(p) -> bool:
    """张量元素总数不超过上限（与落盘前复核同一个上限）；不是张量或维度不是整数时放行。"""
    if p.kind != "tensor" or not isinstance(p._shape, list):
        return True
    if not all(isinstance(d, int) and not isinstance(d, bool) for d in p._shape):
        return True
    product = 1
    for dim in p._shape:
        product *= dim
    return GlobalConfig.DIM_AXES_ELEMENT_LIMIT_EXEMPT or product <= ParamModelConfig.TENSOR_TENSOR_ELEMENT_LIMIT


def _const_index(node: ast.AST, param: str) -> Optional[int]:
    """``X.shape[i]`` 的常量下标（负数原样返回，按 Python 列表语义使用）；不是这一形态返回 None。"""
    if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape" and isinstance(node.value.value, ast.Name)
            and node.value.value.id == param):
        return None
    index = node.slice
    if isinstance(index, ast.UnaryOp) and isinstance(index.op, ast.USub) and isinstance(index.operand, ast.Constant):
        value = -index.operand.value
    else:
        value = index.value if isinstance(index, ast.Constant) else None
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _hole_of(node: ast.AST, param: str, channel: str) -> Optional[Tuple[str, Optional[int]]]:
    """识别「待修的采样值」：X.shape / X.shape[i] / X.range_value / 裸 X / len(X)。"""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == param:
        if node.attr == "shape" and channel == CHANNEL_SHAPE:
            return CHANNEL_SHAPE, None
        if node.attr == "range_value" and channel == CHANNEL_VALUE:
            return CHANNEL_VALUE, None
        return None
    if channel == CHANNEL_SHAPE and isinstance(node, ast.Subscript) and _const_index(node, param) is not None:
        return CHANNEL_SHAPE, _const_index(node, param)
    if isinstance(node, ast.Name) and node.id == param and channel == CHANNEL_VALUE:
        return CHANNEL_VALUE, None
    if (channel == CHANNEL_LENGTH and isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "len" and node.args and isinstance(node.args[0], ast.Name)
            and node.args[0].id == param):
        return CHANNEL_LENGTH, None
    return None


def _is_dim(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= ParamModelConfig.TENSOR_SHAPE_MAX_VALUE


def _is_hole_expr(node: ast.AST, hole_node: ast.AST) -> bool:
    """子式是否就是待修的采样值（同余式 ``H % m`` 的左操作数也算）。"""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _is_hole_expr(node.left, hole_node)
    return ast.dump(node) == ast.dump(hole_node)


def _congruence_modulus(node: ast.AST, hole_node: ast.AST, ns, keywords) -> Optional[int]:
    """``H % m`` 里的 m（能求出正整数才返回）。"""
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) and _is_hole_expr(node.left, hole_node)):
        return None
    modulus = _eval_value(node.right, ns, keywords)
    if isinstance(modulus, bool) or not isinstance(modulus, int) or modulus <= 0:
        return None
    return modulus


def _near_candidates(unit: ast.expr, hole_node: ast.AST, current, ns, keywords, span: int = 64) -> List[int]:
    """从当前值就近找使约束成立的候选：区间夹取、同余就近、成员取最近。

    只负责生成候选，是否成立由调用方对整条约束重新求值确认。
    """
    if isinstance(current, bool) or not isinstance(current, int):
        return []
    lo = hi = modulus = None
    members = None
    for cmp_node in [n for n in ast.walk(unit) if isinstance(n, ast.Compare)]:
        operands = [cmp_node.left] + list(cmp_node.comparators)
        for op, lhs, rhs in zip(cmp_node.ops, operands[:-1], operands[1:]):
            left_hit = _is_hole_expr(lhs, hole_node)
            right_hit = _is_hole_expr(rhs, hole_node)
            if isinstance(op, ast.In):
                if left_hit and isinstance(rhs, (ast.List, ast.Tuple)):
                    values = [e.value for e in rhs.elts
                              if isinstance(e, ast.Constant) and isinstance(e.value, int)
                              and not isinstance(e.value, bool)]
                    if len(values) == len(rhs.elts):
                        members = values
                continue
            if not (left_hit or right_hit):
                continue
            other = rhs if left_hit else lhs
            value = _eval_value(other, ns, keywords)
            if isinstance(value, bool) or not isinstance(value, int):
                continue
            if isinstance(op, ast.Eq):
                mod = _congruence_modulus(lhs if left_hit else rhs, hole_node, ns, keywords)
                if mod is not None and value == 0:
                    modulus = mod
                else:
                    lo = value if lo is None else max(lo, value)
                    hi = value if hi is None else min(hi, value)
            elif isinstance(op, (ast.Lt, ast.LtE)):       # H < c / H <= c / c < H / c <= H
                if left_hit:
                    bound = value if isinstance(op, ast.LtE) else value - 1
                    hi = bound if hi is None else min(hi, bound)
                else:
                    bound = value if isinstance(op, ast.LtE) else value + 1
                    lo = bound if lo is None else max(lo, bound)
            elif isinstance(op, (ast.Gt, ast.GtE)):       # H > c / H >= c / c > H / c >= H
                if left_hit:
                    bound = value if isinstance(op, ast.GtE) else value + 1
                    lo = bound if lo is None else max(lo, bound)
                else:
                    bound = value if isinstance(op, ast.GtE) else value - 1
                    hi = bound if hi is None else min(hi, bound)
    if members:
        candidates = list(members)
    elif modulus:
        base = (current // modulus) * modulus
        candidates = [base + k * modulus for k in range(span + 1)] + \
                     [base - k * modulus for k in range(1, span + 1)]
    else:
        anchor = current
        if lo is not None:
            anchor = max(anchor, lo)
        if hi is not None:
            anchor = min(anchor, hi)
        candidates = [anchor + d for d in range(span + 1)] + [anchor - d for d in range(1, span + 1)]
    in_range = [c for c in candidates
                if c >= 1 and (lo is None or c >= lo) and (hi is None or c <= hi)]
    in_range.sort(key=lambda c: (abs(c - current), c))
    return in_range[:128]


def _hole_of_any(node: ast.AST, names) -> Optional[Tuple[str, str, Optional[int]]]:
    """子式如果正好是某个参数的采样值，返回它是哪个参数的哪个通道。

    ``X.shape`` / ``X.shape[i]`` / ``X.range_value`` / 裸 ``X`` / ``len(X)`` 能认出来；
    ``2 * X.shape[1]`` 这类要计算的不认（没法连带更新）。
    """
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in names:
        if node.attr == "shape":
            return (node.value.id, CHANNEL_SHAPE, None)
        if node.attr == "range_value":
            return (node.value.id, CHANNEL_VALUE, None)
        return None
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
            and node.value.attr == "shape" and isinstance(node.value.value, ast.Name)
            and node.value.value.id in names):
        index = _const_index(node, node.value.value.id)
        return (node.value.value.id, CHANNEL_SHAPE, index) if index is not None else None
    if isinstance(node, ast.Name) and node.id in names:
        return (node.id, CHANNEL_VALUE, None)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len"
            and node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in names):
        return (node.args[0].id, CHANNEL_LENGTH, None)
    return None


def _repair_plans(unit: ast.expr, param: str, channel: str, ns, keywords) -> List[Tuple[Optional[int], Any, Optional[tuple]]]:
    """待修采样值的候选修复值 (下标或 None, 值, 值的来源)，按优先级排列；空列表表示修不了。

    1. 回代：等号一侧是这个采样值，另一侧能求出具体值（``y.shape == x.shape``、``a.shape[1] == 2*b.shape[1]``、
       ``n.range_value == x.shape[0]``、``len(x) == 3``）。
    2. 就近重采样：这条约束只涉及这一个可摘通道，按区间 / 同余 / 成员从当前值就近找。

    「值的来源」是另一侧正好是哪个参数的哪个通道（来源参数之后变了，这个采样值要跟着变），
    要计算的式子和就近重采样没有来源，记 None。
    """
    plans: List[Tuple[Optional[int], Any, Optional[tuple]]] = []
    if isinstance(unit, ast.Compare) and len(unit.ops) == 1 and isinstance(unit.ops[0], ast.Eq):
        for hole_side, value_side in ((unit.left, unit.comparators[0]), (unit.comparators[0], unit.left)):
            hole = _hole_of(hole_side, param, channel)
            if hole is None:
                continue
            value = _eval_value(value_side, ns, keywords)
            source = _hole_of_any(value_side, set(ns))
            if hole[0] == CHANNEL_SHAPE:
                if hole[1] is None and isinstance(value, (list, tuple)) and value and all(_is_dim(d) for d in value):
                    plans.append((None, list(value), source))
                elif hole[1] is not None and _is_dim(value):
                    plans.append((hole[1], value, source))
            elif hole[0] == CHANNEL_LENGTH and _is_dim(value):
                plans.append((None, int(value), source))
            elif hole[0] == CHANNEL_VALUE and isinstance(value, (int, float)) and not isinstance(value, bool):
                plans.append((None, value, source))

    # 就近重采样：约束判得出为假，说明它引用的通道都已钉住；只要待修通道在式子里只有一个「洞」，
    # 就按区间 / 同余 / 成员从当前值就近找（其余通道原样不动，成立与否由整条约束重新求值确认）。
    subscript_bases = {id(n.value) for n in ast.walk(unit) if isinstance(n, ast.Subscript)}
    holes = [(n, hole) for n in ast.walk(unit)
             if not (isinstance(n, ast.Attribute) and id(n) in subscript_bases)
             for hole in [_hole_of(n, param, channel)] if hole is not None]
    if not holes or len({hole for _, hole in holes}) != 1 or holes[0][1][1] is None and channel == CHANNEL_SHAPE:
        return plans
    hole_node, (_, index) = holes[0]
    p = ns[param]
    if channel == CHANNEL_SHAPE:
        current = p._shape[index] if isinstance(p._shape, list) else None
    elif channel == CHANNEL_VALUE:
        current = p._value.value if p._value is not None else None
    else:
        current = p._length
    candidates = _near_candidates(unit, hole_node, current, ns, keywords)
    if channel == CHANNEL_SHAPE:
        candidates = [c for c in candidates if _is_dim(c)]     # 维度不超过 65535（与软上限一致）
    plans.extend((index, candidate, None) for candidate in candidates)
    return plans


def _divisibility_target(unit: ast.expr, ns, keywords):
    """识别 ``A % S == 0``：返回 (A 的具体整数, 已自由的标量参数名, A 节点)；不是这一形态返回 None。"""
    if not (isinstance(unit, ast.Compare) and len(unit.ops) == 1 and isinstance(unit.ops[0], ast.Eq)):
        return None
    left, right = unit.left, unit.comparators[0]
    mod_node, other = (left, right) if isinstance(left, ast.BinOp) else (right, left)
    if not (isinstance(mod_node, ast.BinOp) and isinstance(mod_node.op, ast.Mod)):
        return None
    if not (isinstance(other, ast.Constant) and other.value == 0 and not isinstance(other.value, bool)):
        return None
    s_node = mod_node.right
    if isinstance(s_node, ast.Attribute) and s_node.attr == "range_value" and isinstance(s_node.value, ast.Name):
        scalar_name = s_node.value.id
    elif isinstance(s_node, ast.Name):
        scalar_name = s_node.id
    else:
        return None
    p = ns.get(scalar_name)
    if p is None or p.kind != "scalar" or p.is_pinned:
        return None
    a = _eval_value(mod_node.left, ns, keywords)
    if isinstance(a, bool) or not isinstance(a, int) or a == 0:
        return None
    return a, scalar_name, mod_node.left


def _pinned_shape_static(a_node: ast.expr, ns, alive: List[str], channel_of) -> Optional[str]:
    """A 引用的、仍钉着的 shape 软静态；A 恰好只引用一个参数的 shape 时才返回。"""
    refs = _channels(a_node, set(ns))
    shape_params = sorted({name for name, channel in refs if channel == CHANNEL_SHAPE})
    if len(shape_params) != 1:
        return None
    for static_expr in alive:
        if channel_of[static_expr] == (shape_params[0], CHANNEL_SHAPE):
            return static_expr
    return None


def _scalar_own_units(scalar_name: str, parsed, ns, keywords) -> List[ast.expr]:
    """只约束标量自身合法性的单元：引用了该标量，且除它之外不再引用任何钉着的可摘通道。

    ``headSize % 16 == 0 if dtype == ... else ...`` 是；``keyIn.shape[1] % headSize == 0``
    不是 —— 它正是待判定的冲突，不能反过来当「合法取值」的门槛。
    """
    own = []
    for _, node in parsed:
        for unit in _leaf_units(node, ns, keywords):
            channels = _channels(unit, set(ns))
            if (scalar_name, CHANNEL_VALUE) not in channels:
                continue
            if any(name != scalar_name and name in ns and ns[name].has_channel(channel)
                   for name, channel in channels):
                continue
            own.append(unit)
    return own


def _divisibility_feasible(a: int, scalar_name: str, unit: ast.expr, parsed, ns, keywords) -> bool:
    """是否存在标量的合法取值使 ``A % S == 0`` 成立。

    合法取值只能取 |A| 的因子（含负数），所以枚举是完备的；「合法」指标量自身的约束
    （取值域、对齐要求等）没有一条为假（判不了的算通过）。
    """
    p = ns[scalar_name]
    own_units = _scalar_own_units(scalar_name, parsed, ns, keywords)
    try:
        for d in _divisors(a):
            for value in (d, -d):
                p.pin_value(value)
                if all(_eval_node(u, ns, keywords) is not False for u in own_units) \
                        and _eval_node(unit, ns, keywords) is True:
                    return True
    finally:
        p.unpin(CHANNEL_VALUE)
    return False
