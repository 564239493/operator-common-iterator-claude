# -*- coding: UTF-8 -*-
"""Python 侧约束评估器：生成器 per-case post-check 用真 Python 语义复核约束。

移植 `runs/<run-id>/<iter>/post_check_cases.py` 已验证可用的逻辑（它用真 `len()`/
`shape[-1]` 正确抓到 50/100 S4 伪 SAT 违反），适配消费 `InputCaseConfig` 对象
（而非 cases.json dict）。供 `ParamConstraintUtils._post_check_resolved_case` 替换
Z3 `solver.check()` 复检——后者对 `Length(SeqSort)`+`ProdShape` 递归同样不完备，
且 `_pin_case_value` 的 shape pin per-项异常仅 debug 静默跳过，抓不到 shape-rank 违例。
"""
import ast
import math
from typing import Any, Dict, Iterable, Optional, Tuple

from agent.generators.atk_common_utils.case_config import InputCaseConfig
from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import DataMatchMap
from agent.generators.param_constraint_solve.z3_expression_solver_utils import ExpressionPreprocessor

logger = LazyLogger()


def _dtype_table(kind):
    """数据类型各种写法的映射表。张量和标量各用一张，两者对 DOUBLE、INT 的映射不同。"""
    if kind in ("tensor", "tensors"):
        return DataMatchMap.ACL_DTYPE_TRANSFER_TENSOR_MAP
    return DataMatchMap.ACL_DTYPE_TRANSFER_SCALAR_MAP


class _Dtype(str):
    """参数的数据类型名：和同一个数据类型的其他写法比较时相等。

    约束里常写 'FLOAT32'、'fp32' 或 'float32'，用例里存的是 'fp32'。按字面比较时
    `x.dtype != 'INT8'` 这类判断会得出相反的结果，带 `if x.dtype == ... else ...` 的约束因此走错分支。
    """

    __slots__ = ("_table",)

    def __new__(cls, name, table):
        self = super().__new__(cls, name)
        self._table = table
        return self

    def _spelling(self, name):
        table = self._table
        return table.get(name) or table.get(name.lower()) or table.get(name.upper()) or name

    def __eq__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        return self._spelling(str(self)) == self._spelling(other)

    def __ne__(self, other):
        equal = self.__eq__(other)
        return NotImplemented if equal is NotImplemented else not equal

    def __hash__(self):
        return hash(self._spelling(str(self)))


class _DataRange:
    """张量的数据范围 [最小值, 最大值]。

    用例里没有张量的元素值，只有数据范围：遍历它得到两个端点，可以用来检查取值范围；
    按下标取元素则无从得知，算不可求值。
    """

    __slots__ = ("_endpoints",)

    def __init__(self, endpoints):
        self._endpoints = endpoints

    def __iter__(self):
        return iter(self._endpoints)

    def __getitem__(self, index):
        raise TypeError("the elements of a tensor are not in the case, only its data range")

    def __eq__(self, other):
        # 单值 range_values（如 -8）既可按数据范围迭代，也要保持旧的
        # ``x.range_value == -8`` 比较语义（见既有求值器测试）。
        if (isinstance(other, (int, float)) and not isinstance(other, bool)
                and len(self._endpoints) == 1):
            return self._endpoints[0] == other
        if isinstance(other, (list, tuple)):
            return list(self._endpoints) == list(other)
        return NotImplemented

    def __hash__(self):
        # 与 __eq__ 一致：单端点的范围等于那个数（`x.range_value == -8`），多端点的范围
        # 等于端点元组。端点里有不可哈希的对象（嵌套列表）时按身份哈希，这样的范围和
        # 任何可哈希的对象都不相等。
        try:
            if len(self._endpoints) == 1:
                return hash(self._endpoints[0])
            return hash(tuple(self._endpoints))
        except TypeError:
            return object.__hash__(self)


class _ScalarRangeInt(int):
    """单值张量 range_values 的 int 形态：保留数值/比较语义，同时可被 for 迭代。"""

    def __iter__(self):
        return iter([int(self)])


class _ScalarRangeFloat(float):
    """单值张量 range_values 的 float 形态：保留数值/比较语义，同时可被 for 迭代。"""

    def __iter__(self):
        return iter([float(self)])


def _ceil_div(a, b):
    """向上取整除法（整数运算，不经过浮点）。"""
    return -((-a) // b)


def _floor_div(a, b):
    """向下取整除法（整数运算，不经过浮点）。"""
    return a // b


def _ceil_align(a, b):
    """向上对齐到 b 的倍数。"""
    return -((-a) // b) * b


def _ceil_div_any(a, b):
    """`ceil(a / b)` 的求值实现：整数操作数走精确整数运算，其余退回真除法。

    `ceil(A / B)` 里的 `/` 在 Python 是浮点真除法，操作数超过 2^53 时相邻整数
    无法区分（`(2**53 + 1) / 1` 会变回 `2**53`），`math.ceil` 之后结果就错了。
    求值前把这种写法整体改写成本函数，与求解期用不等式组确定商的编码保持同一整数语义。
    """
    if (isinstance(a, int) and isinstance(b, int)
            and not isinstance(a, bool) and not isinstance(b, bool)):
        return -((-a) // b)
    return math.ceil(a / b)


def _floor_div_any(a, b):
    """`floor(a / b)` 的求值实现：整数操作数走精确整数运算，其余退回真除法。

    `floor(A / B)` 里的 `/` 在 Python 是浮点真除法，操作数超过 2^53 时相邻整数
    无法区分（`(2**53 + 1) / 1` 会变回 `2**53`），`math.floor` 之后结果就错了。
    求值前把这种写法整体改写成本函数，与求解期用不等式组确定商的编码保持同一整数语义。
    """
    if (isinstance(a, int) and isinstance(b, int)
            and not isinstance(a, bool) and not isinstance(b, bool)):
        return a // b
    return math.floor(a / b)


class _CeilDivRewriter(ast.NodeTransformer):
    """把 `ceil(A / B)` / `Ceil(A / B)` 改写成 `_ceil_div_any(A, B)`。

    只改单参数且参数是 `/` 的形式；`ceil(A // B)` 的 `//` 本身是整数运算，
    不会丢精度，保持原样。嵌套调用先由 `generic_visit` 自底向上处理。
    """

    _NAMES = ("ceil", "Ceil")

    def visit_Call(self, node):
        self.generic_visit(node)
        inner = node.args[0] if len(node.args) == 1 and not node.keywords else None
        if (isinstance(node.func, ast.Name) and node.func.id in self._NAMES
                and isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Div)):
            new = ast.Call(
                func=ast.Name(id="_ceil_div_any", ctx=ast.Load()),
                args=[inner.left, inner.right],
                keywords=[],
            )
            return ast.copy_location(new, node)
        return node


class _FloorDivRewriter(ast.NodeTransformer):
    """把 `floor(A / B)` / `Floor(A / B)` 改写成 `_floor_div_any(A, B)`。

    只改单参数且参数是 `/` 的形式；`floor(A // B)` 的 `//` 本身是整数运算，
    不会丢精度，保持原样。嵌套调用先由 `generic_visit` 自底向上处理。
    """

    _NAMES = ("floor", "Floor")

    def visit_Call(self, node):
        self.generic_visit(node)
        inner = node.args[0] if len(node.args) == 1 and not node.keywords else None
        if (isinstance(node.func, ast.Name) and node.func.id in self._NAMES
                and isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Div)):
            new = ast.Call(
                func=ast.Name(id="_floor_div_any", ctx=ast.Load()),
                args=[inner.left, inner.right],
                keywords=[],
            )
            return ast.copy_location(new, node)
        return node


SAFE_BUILTINS = {
    "len": len, "min": min, "max": max, "abs": abs, "sum": sum,
    "any": any, "all": all, "range": range, "prod": math.prod,
    "True": True, "False": False, "None": None,
    "ceil": math.ceil, "Ceil": math.ceil,
    "ceil_div": _ceil_div, "ceildiv": _ceil_div, "ceilDiv": _ceil_div,
    "CeilDiv": _ceil_div,
    "ceil_align": _ceil_align, "CeilAlign": _ceil_align, "AlignUp": _ceil_align,
    "RoundUp": _ceil_align,
    "floor": math.floor, "Floor": math.floor,
    "floor_div": _floor_div, "floordiv": _floor_div, "floorDiv": _floor_div,
    "FloorDiv": _floor_div,
    # `_CeilDivRewriter` 的改写目标（ceil(A / B) 精确求值）
    "_ceil_div_any": _ceil_div_any,
    # `_FloorDivRewriter` 的改写目标（floor(A / B) 精确求值）
    "_floor_div_any": _floor_div_any,
}


class Param:
    """包一个 `InputCaseConfig`，使约束 expr 能自然 eval。

    暴露 `.format`/`.dtype`/`.shape`/`.range_value`；`__eq__` 对 int/float/str 比 `range_value`
    （故裸名 `dstFormat in [2,29,30,32,33]`、`dstFormat == 29`、`layout == 'ND'` 经 `__eq__` 可求值），
    同时规范形 `dstFormat.range_value == 29`/`additionalDtype.range_value in [1,27,2,36]`
    也成立（`.range_value` 暴露标量 int）。`__eq__` 仅对数值和字符串匹配，否则 NotImplemented 回退身份比较。
    `.dtype` 按含义比较（见 `_Dtype`）。`len(p)` 给出列表、tensorList 参数的元素个数；
    列表参数各元素同值时只存一个值，这里按长度展开成逐元素的列表。
    张量的 `.range_value` 是数据范围，不能按下标取元素（见 `_DataRange`）。
    """

    __slots__ = ("name", "format", "dtype", "shape", "range_value", "length",
                 "is_present", "is_attr_scalar", "dimension")

    def __init__(self, case_input: InputCaseConfig):
        self.name = getattr(case_input, "name", None)
        short = getattr(case_input, "dtype", None)
        kind = getattr(case_input, "type", None)
        self.dtype = _Dtype(short, _dtype_table(kind)) if short else None
        self.format = getattr(case_input, "format", None)
        self.shape = getattr(case_input, "shape", None)
        self.range_value = getattr(case_input, "range_values", None)
        self.length = getattr(case_input, "length", None)
        # 约束里写 `x.dimension` 的形式（维度数）也能求值：与 `len(x.shape)` 同义。
        self.dimension = len(self.shape) if isinstance(self.shape, list) else None
        # 命名空间只含 present 的输入（缺席的可选参数没有 entry）；对已存在的 Param
        # ``is_present`` 恒为 True，供约束里的 ``x.is_present == False or ...`` 求值。
        self.is_present = True
        if kind in ("attrs", "scalars") and self.length and not isinstance(self.range_value, list):
            # 列表参数各元素同值时只存“一个值 + 长度”，比较、遍历、取下标都要按逐元素来看
            self.range_value = [self.range_value] * self.length
        elif kind in ("tensor", "tensors"):
            if isinstance(self.range_value, (list, tuple)):
                self.range_value = _DataRange(self.range_value)
            elif isinstance(self.range_value, int) and not isinstance(self.range_value, bool):
                # 单值 range_values（如 Rope.positions=5）也是数据范围语义；按只有一个
                # 端点的范围暴露：保留 int 的比较/算术/等值语义，同时可 `for v in ...`。
                self.range_value = _ScalarRangeInt(self.range_value)
            elif isinstance(self.range_value, float):
                self.range_value = _ScalarRangeFloat(self.range_value)
        self.is_attr_scalar = kind == "attr"

    def __len__(self):
        # 张量的 range_values 是数据范围 [最小值, 最大值]，不是元素个数，不能拿来数
        if self.length is None:
            raise TypeError(f"object of type 'Param' has no len(): {self.name}")
        return self.length

    def __eq__(self, other):
        if isinstance(other, bool):
            return bool(self.range_value) == other
        if isinstance(other, (int, float)):
            return self.range_value == other
        if isinstance(other, str):                # 字符串参数写成裸名：layout == 'ND'
            return isinstance(self.range_value, str) and self.range_value == other
        return NotImplemented

    def __ne__(self, other):
        eq = self.__eq__(other)
        if eq is NotImplemented:
            return NotImplemented
        return not eq

    def __hash__(self):
        return id(self)

    def __repr__(self):
        return (f"<Param {self.name} dtype={self.dtype} format={self.format} "
                f"shape={self.shape} rv={self.range_value}>")


def build_namespace(case_input_map: Dict[str, InputCaseConfig]) -> Dict[str, Param]:
    """{param_name: InputCaseConfig} → {param_name: Param}。

    所有参数（含 int 标量 additionalDtype/dstFormat）一律包成 Param——同时支持裸名
    （`additionalDtype == 1`，经 `__eq__`）与规范 `.range_value` 形
    （`additionalDtype.range_value == 1`），对齐 `prompts/modules/acl_format_enum.md` §C.4
    与 generate-cases post-check 命名空间约定。不沿用 per-run 脚本把 additionalDtype
    特判成裸 int 的做法（裸 int 不支持 `.range_value`）。
    """
    namespace = {name: Param(ci) for name, ci in case_input_map.items()}
    # 关键字参数名（如 from）在表达式层以 from_ 兼容；同时注册别名键，
    # 使直接使用别名写法的约束也能求值（schema/执行层仍用真实名）。
    for real_name, alias in ExpressionPreprocessor.keyword_param_alias_map(
            case_input_map.keys()).items():
        namespace[alias] = namespace[real_name]
    return namespace


def _compile_normalized_constraint(
    normed: str, param_names: Optional[Iterable[str]] = None
) -> Any:
    """把已 normalize 的约束表达式解析、改写并编译成 code 对象。"""
    keyword_param_names = ExpressionPreprocessor.keyword_param_names(param_names or ())
    tree = _CeilDivRewriter().visit(
        ExpressionPreprocessor.parse_expression(normed, keyword_param_names))
    tree = _FloorDivRewriter().visit(tree)
    ast.fix_missing_locations(tree)
    return compile(tree, "<constraint>", "eval")


def compile_constraint(
    expr: str, param_names: Optional[Iterable[str]] = None
) -> Any:
    """编译约束表达式一次，返回可重复 eval 的 code 对象。

    预处理步骤与 ``eval_constraint`` 完全一致：normalize_json_null →
    parse_expression → ceil/floor 改写 → compile。解析/改写失败时按原样抛异常，
    由调用方决定如何记录错误（例如逐条规则编译时标记该规则不可用）。
    """
    return _compile_normalized_constraint(
        ExpressionPreprocessor.normalize_json_null(expr), param_names)


def eval_compiled(
    code, namespace: Dict[str, Param]
) -> Tuple[Optional[bool], Optional[str]]:
    """用统一沙箱执行 ``compile_constraint`` 返回的 code，返回 (ok, err)。"""
    try:
        # 不分开传 globals 和 locals：分开时推导式里的循环体看不到参数（NameError）
        sandbox = dict(namespace)
        sandbox["__builtins__"] = SAFE_BUILTINS
        result = eval(code, sandbox)  # noqa: S307/B307 沙箱 builtins
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    if isinstance(result, bool):
        return result, None
    try:
        return bool(result), None
    except Exception as e:
        return None, f"truthy_conv: {type(e).__name__}: {e}"


def eval_constraint(expr: str, namespace: Dict[str, Param]) -> Tuple[Optional[bool], Optional[str]]:
    """对 resolved case 命名空间求值约束 expr 为 Python bool。

    返回 (ok, err)。ok=False=expr 显式求值假（违例）；ok=True=求值真；
    ok=None 且 err 非 None=eval 本身失败（调用方应 fail-open，不阻断）。
    先 `normalize_json_null`（裸 `null`→`None`，tokenizer 安全，不动引号内串），再
    `ast.parse(mode='eval')` 校验并把 `ceil(A / B)` 改写成精确整数求值，最后编译执行
    （沙箱 builtins 仅 len/min/max/abs/sum/any/all/range/prod 与约束函数）。参数和内置函数
    放在同一个命名空间里：`all(... for i in range(...))` 的循环体只能从这个命名空间找名字。
    """
    if not expr:
        return True, None
    try:
        normed = ExpressionPreprocessor.normalize_json_null(expr)
    except Exception as e:  # 病态 expr tokenize 失败
        return None, f"normalize: {type(e).__name__}: {e}"
    try:
        # 只把关键字参数名交给转义白名单：namespace 里同时注册了 `from_` 别名键，
        # 若把别名当真实参数名会与 `from`→`from_` 的映射冲突。
        code = _compile_normalized_constraint(normed, namespace.keys())
    except SyntaxError as e:
        return None, f"ast.parse(SyntaxError): {e}"
    except Exception as e:
        return None, f"rewrite({type(e).__name__}): {e}"
    return eval_compiled(code, namespace)
