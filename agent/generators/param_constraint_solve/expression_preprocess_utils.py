# -*- coding: UTF-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""
版权信息：华为技术有限公司，版本所有(C) 2026-2026
修改记录：2026/3/26 9:56
功能：基于AST转换器，对输入的表达式进行处理，转换为Z3可接受的数据格式
"""
import ast
import math
import operator

import z3

from agent.generators.common_utils.logger_util import LazyLogger
from agent.generators.data_definition.constants import ParamModelConfig
from agent.generators.param_constraint_solve.param_var_definition import TensorVar, ListVar, ScalarVar, TensorListVar, DTYPE_MAP

logger = LazyLogger()

# 进程级全局计数器：Z3 的 RecFunction/RecAddDefinition 注册在模块全局 ctx
# （z3.main_ctx()）。z3 5.0+ 对同名函数第二次 RecAddDefinition 会抛
# "recursive function ... already defined"。若用 per-builder 的
# get_next_slice_id() 命名（跨 case/重试会归零），重试时同名重注册异常会被
# z3_expression_solver_utils.add_constraint 静默捕获并丢弃约束，导致生成器产出
# 违反文档关系的"伪 SAT"非法用例（如 aclnnApplyAdamWQuant 的 absmax 尺寸失控）。
# 改用进程级单调计数 + 按名幂等注册（见 _register_rec_fn），彻底杜绝该类冲突。
_rec_fn_counter = 0


def _next_rec_fn_id() -> int:
    global _rec_fn_counter
    _rec_fn_counter += 1
    return _rec_fn_counter


# 按名幂等注册 RecFunction：首次 RecAddDefinition，之后直接复用。RecFunction
# 的定义体只依赖序列 sort，与具体调用无关，可安全跨 case/builder 复用（与
# param_var_definition._get_or_register_prod_shape 同一模式）。
_REC_FUNCS: dict[str, z3.FuncDeclRef] = {}


def _register_rec_fn(name: str, seq_sort, arg_sort, body_builder):
    """返回名为 ``name`` 的共享递归函数；首次注册，之后复用。"""
    existing = _REC_FUNCS.get(name)
    if existing is not None:
        return existing
    fn = z3.RecFunction(name, seq_sort, arg_sort)
    arg = z3.Const(f"{name}_arg", seq_sort)
    z3.RecAddDefinition(fn, [arg], body_builder(fn, arg))
    _REC_FUNCS[name] = fn
    return fn


# prod(shape) 秩有界 If 展开（见 _prod_z3_sequence）的兜底因子数：求解器里读不到
# 已硬断言的维度个数上界时使用。与 PICT 组合期未声明 dimensions 的默认维度池
# DEFAULT_TENSOR_SHAPE_SET（1-8 维）同口径，不依赖 Z3 递归函数。
_PROD_RANK_FALLBACK = ParamModelConfig.DEFAULT_TENSOR_SHAPE_DIM_MAX

# TensorListVar 的 tensor 个数是独立 Int 常量 "<参数名>.length"，名称后缀须与
# param_var_definition.TensorListVar 保持一致。
_TENSOR_LIST_LEN_SUFFIX = ".length"


# ==========================================
# 共享模板 TensorListVar 元素代理
# ==========================================
class TensorElementProxy:
    def __init__(self, list_var, idx):
        self._list_var = list_var
        self._idx = idx

    @property
    def shape(self):
        return self._list_var.elem_shape

    @property
    def dtype(self):
        return self._list_var.elem_dtype

    @property
    def format(self):
        return self._list_var.elem_format

    @property
    def range_value(self):
        return self._list_var.range_value

    def _scalar(self):
        return z3.Select(self._list_var.range_value, self._idx)


# ==========================================
# AST 转换器
# ==========================================
class ASTtoZ3Converter(ast.NodeVisitor):
    """
    将 Python AST 节点转换为 Z3 表达式
    支持的节点类型：
    - 常量（int/float/str/list/tuple）
    - 变量（通过 VariableBuilder 管理）
    - 属性访问（如 .dtype/.shape）
    - 条件表达式（if-else）
    - 布尔运算（and/or）
    - 一元运算（not/-）
    - 比较运算（==/!=/< etc.）
    - 二元运算（+/-/* etc.）
    - 下标与切片
    - 函数调用（len/all/any/max/min）
    """
    # --- 二元运算 ---
    _BIN_OP_MAP = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod,
    }
    # --- 序比较算符反转（标量在左的Seq比较折叠使用） ---
    _REVERSED_ORDER_OPS = {
        ast.Lt: ast.Gt, ast.LtE: ast.GtE, ast.Gt: ast.Lt, ast.GtE: ast.LtE,
    }
    # --- 函数调用 ---
    _CALL_DISPATCH_TABLE = {
        'len': '_handle_len', 'all': '_handle_all', 'any': '_handle_any',
        'max': '_handle_max_min', 'min': '_handle_max_min',
        'sum': '_handle_sum', 'prod': '_handle_prod',
        # 向上取整除法（ceil(a/b) 及文档同义记号）
        'ceil': '_handle_ceil_div', 'Ceil': '_handle_ceil_div',
        'ceildiv': '_handle_ceil_div', 'ceilDiv': '_handle_ceil_div',
        'CeilDiv': '_handle_ceil_div',
        # 向上对齐到 b 的倍数：ceil(a/b)*b
        'CeilAlign': '_handle_ceil_align', 'AlignUp': '_handle_ceil_align',
        'RoundUp': '_handle_ceil_align',
        # 向下取整除法（floor(a/b) 及文档同义记号）
        'floor': '_handle_floor', 'Floor': '_handle_floor',
        'floordiv': '_handle_floor', 'floorDiv': '_handle_floor',
        'FloorDiv': '_handle_floor',
    }
    def __init__(self, builder):
        self.builder = builder
        self._dtype_compare_context = False

    def visit(self, node):
        method = 'visit_' + node.__class__.__name__
        visitor = getattr(self, method, self.generic_visit)
        return visitor(node)

    def generic_visit(self, node):
        raise NotImplementedError(f"Unsupported syntax node: {type(node).__name__}")

    # --- 辅助方法 ---
    @staticmethod
    def _promote_numeric_types(left, right):
        # bool is a subclass of int in Python.  Promote it first, otherwise
        # ``flag == False`` becomes ``Bool == IntVal(0)`` and Z3 raises a
        # sort-mismatch exception.
        if isinstance(left, bool):
            left = z3.BoolVal(left)
        elif isinstance(left, int):
            left = z3.IntVal(left)
        elif isinstance(left, float):
            left = z3.RealVal(left)
        if isinstance(right, bool):
            right = z3.BoolVal(right)
        elif isinstance(right, int):
            right = z3.IntVal(right)
        elif isinstance(right, float):
            right = z3.RealVal(right)
        if not z3.is_expr(left) or not z3.is_expr(right): return left, right
        try:
            if z3.is_real(left) and z3.is_int(right):
                return left, z3.ToReal(right)
            elif z3.is_int(left) and z3.is_real(right):
                return z3.ToReal(left), right
        except:
            pass
        return left, right

    # --- 节点访问 ---
    def visit_Constant(self, node):
        if (isinstance(node.value, str) and self._dtype_compare_context
                and node.value in DTYPE_MAP):
            # dtype 比较上下文中的字符串字面量归一为 DType 枚举常量：
            # `biasOptional.dtype == ('fp32' if x.dtype == 'bf16' else 'fp16')`
            # 的 IfExp 分支经 z3.If 产生 String sort，与 DType 比较 sort
            # mismatch（aclnnGroupedMatmulV5 Mode A 表达式之二）
            return DTYPE_MAP[node.value]
        return node.value

    def visit_Name(self, node):
        return self.builder.get_var(node.id).get_z3_expr()

    def visit_List(self, node):
        return [self.visit(e) for e in node.elts]

    def visit_Tuple(self, node):
        return [self.visit(e) for e in node.elts]

    def visit_Attribute(self, node):
        # --- 链式访问: x[i].shape / x[i].dtype / x[i].format / x[i].range_value ---
        if not isinstance(node.value, ast.Name):
            visited = self.visit(node.value)
            if isinstance(visited, TensorElementProxy):
                if node.attr == 'shape':
                    return visited.shape
                elif node.attr == 'dtype':
                    return visited.dtype
                elif node.attr == 'format':
                    return visited.format
                elif node.attr == 'range_value':
                    return visited.range_value
                raise AttributeError(f"Attribute '{node.attr}' not supported on tensor element proxy")
            raise AttributeError(f"Attribute '{node.attr}' not supported for chained access")

        # --- 直接属性访问: var.attr ---
        var_name = node.value.id
        t_var = self.builder.get_var(var_name)
        if isinstance(t_var, TensorListVar):
            if node.attr == 'is_present':
                return t_var.is_present
            if node.attr == 'length':
                return t_var.length
            elif node.attr == 'dtype':
                return t_var.elem_dtype
            elif node.attr == 'shape':
                return t_var.elem_shape
            elif node.attr == 'format':
                return t_var.elem_format
            elif node.attr == 'range_value':
                t_var._range_constraint_used = True
                return t_var.range_value
            raise AttributeError(f"Attribute '{node.attr}' not supported for var '{var_name}'")
        if isinstance(t_var, TensorVar):
            if node.attr == 'dtype':
                return t_var.dtype
            elif node.attr == 'shape':
                return t_var.shape
            elif node.attr == 'format':
                return t_var.format
            elif node.attr == 'range_value':
                t_var._range_constraint_used = True
                return t_var.range_value
            elif node.attr == 'is_present':
                # 通用规则：optional 参数的 presence 检查（约束写为
                # `(not param.is_present) or (param.range_value >= 0)` 形式
                # 可在 absent 时 trivially satisfied；Z3 Bool 直接暴露。
                return t_var.is_present
        elif isinstance(t_var, ListVar):
            if node.attr == 'dtype':
                return t_var.dtype
            elif node.attr == 'range_value':
                t_var._range_constraint_used = True
                return t_var.z3_var
            elif node.attr == 'is_present':
                return t_var.is_present
        elif isinstance(t_var, ScalarVar):
            if node.attr == 'dtype':
                return t_var.dtype
            elif node.attr == 'range_value':
                return t_var.z3_var
            elif node.attr == 'is_present':
                return t_var.is_present
        raise AttributeError(f"Attribute '{node.attr}' not supported for var '{var_name}'")

    def visit_IfExp(self, node):
        return z3.If(self.visit(node.test), self.visit(node.body), self.visit(node.orelse))

    def _is_pure_guard(self, node):
        """检查 AST 节点是否完全由 is None / is not None 检查组成（守卫条件）"""
        if isinstance(node, ast.Compare):
            if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
                if len(node.comparators) == 1 and isinstance(node.comparators[0], ast.Constant) and node.comparators[0].value is None:
                    return True
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            return all(self._is_pure_guard(v) for v in node.values)
        return False

    def visit_BoolOp(self, node):
        if isinstance(node.op, ast.And):
            guards = [v for v in node.values if self._is_pure_guard(v)]
            rests = [v for v in node.values if not self._is_pure_guard(v)]
            if guards and rests:
                guard_exprs = [self.visit(g) for g in guards]
                rest_exprs = [self.visit(r) for r in rests]
                return z3.Implies(z3.And(*guard_exprs), z3.And(*rest_exprs))
            vals = [self.visit(v) for v in node.values]
            return z3.And(*vals)
        elif isinstance(node.op, ast.Or):
            vals = [self.visit(v) for v in node.values]
            return z3.Or(*vals)

    def visit_UnaryOp(self, node):
        op = self.visit(node.operand)
        if isinstance(op, TensorElementProxy):
            op = op._scalar()
        if isinstance(node.op, ast.Not): return z3.Not(op)
        if isinstance(node.op, ast.USub): return -op
        raise NotImplementedError(f"Unsupported unary operator: {type(node.op).__name__}")

    def visit_Compare(self, node):
        left = self.visit(node.left)
        # 展开 TensorElementProxy → 标量 Z3 Select
        if isinstance(left, TensorElementProxy):
            left = left._scalar()

        ops = node.ops
        # dtype 比较上下文：左侧为 DType-sort 时，比较数子树中的 dtype 字符串
        # 字面量（含 IfExp 分支，如 'fp32' if x.dtype == 'bf16' else 'fp16'）
        # 在 visit_Constant 处归一为 DType 枚举常量，避免 z3.If 产生 String
        # sort 与 DType 比较 sort mismatch；嵌套比较按各自左侧 sort 重置、
        # 结束后恢复（format 等 String 上下文不受影响）
        prev_dtype_ctx = self._dtype_compare_context
        self._dtype_compare_context = z3.is_expr(left) and left.sort().name() == 'DType'
        try:
            comps = [self.visit(c) for c in node.comparators]
        finally:
            self._dtype_compare_context = prev_dtype_ctx

        res = []
        cur_left = left
        for op, right in zip(ops, comps):
            if isinstance(right, TensorElementProxy):
                right = right._scalar()
            # 处理类型转换（仅针对非 None 值）
            def convert_operand(l, r):
                if r is None: return r  # 不转换 None
                if z3.is_bool(l) and isinstance(r, bool):
                    return z3.BoolVal(r)
                if z3.is_expr(l) and l.sort().name() == 'DType' and isinstance(r, str):
                    if r in DTYPE_MAP: return DTYPE_MAP[r]
                    raise ValueError(f"Unknown dtype string: {r}")
                elif z3.is_string(l) and isinstance(r, str):
                    return z3.StringVal(r)
                return r

            right = convert_operand(cur_left, right)

            # --- 处理 is / is not ---
            if isinstance(op, (ast.Is, ast.IsNot)):
                if right is None:
                    # 优先使用变量的 is_present 标志（使 None 检查成为 Z3 约束）
                    if isinstance(node.left, ast.Name):
                        var_name = node.left.id
                        if var_name in self.builder.var_map:
                            var_obj = self.builder.var_map[var_name]
                            if hasattr(var_obj, 'is_present'):
                                result = z3.Not(var_obj.is_present) if isinstance(op, ast.Is) else var_obj.is_present
                                res.append(result)
                                cur_left = right
                                continue
                    # 回退：Z3 表达式永远不是 None，Python 常量直接比较
                    if z3.is_expr(cur_left):
                        result = z3.BoolVal(False) if isinstance(op, ast.Is) else z3.BoolVal(True)
                    else:
                        result = (cur_left is None) if isinstance(op, ast.Is) else (cur_left is not None)
                    res.append(result)
                elif isinstance(right, bool):
                    # 通用规则：Python 中 `is True`/`is False` 是合法用法（PEP 8 推荐），
                    # 与 ==/!= 等价；旧实现按 None-only 报错致 `(return_value is False)`
                    # 类约束被 silently dropped。归一化为 Z3 BoolVal 等式/不等式。
                    right_val = z3.BoolVal(right)
                    if isinstance(op, ast.Is):
                        res.append(cur_left == right_val)
                    else:
                        res.append(cur_left != right_val)
                else:
                    raise NotImplementedError(f"'is' operator only supports None/True/False comparison, got {right}")
                cur_left = right
                continue

            # --- 处理其他操作符 ---
            # 如果操作数包含 None 且不是 is/is not，则报错
            if cur_left is None or right is None:
                raise TypeError(f"Operator {type(op).__name__} does not support None operands")

            # 【新增】处理 Python List 与 Z3 Seq 的比较
            if z3.is_seq(cur_left) and isinstance(right, (list, tuple)) and not isinstance(op, (ast.In, ast.NotIn)):
                if isinstance(op, ast.Eq):
                    len_c = z3.Length(cur_left) == len(right)
                    elem_cs = [cur_left[i] == v for i, v in enumerate(right)]
                    res.append(z3.And(len_c, *elem_cs))
                elif isinstance(op, ast.NotEq):
                    len_diff = z3.Length(cur_left) != len(right)
                    elem_diffs = [cur_left[i] != v for i, v in enumerate(right)]
                    res.append(z3.Or(len_diff, *elem_diffs))
                else:
                    raise TypeError(f"Cannot compare Seq and List with op {type(op).__name__}")

            # 【新增】处理 Python List 与 Python List 的比较 (全常量情况)
            elif isinstance(cur_left, (list, tuple)) and isinstance(right, (list, tuple)):
                if isinstance(op, ast.Eq):
                    res.append(cur_left == right)
                elif isinstance(op, ast.NotEq):
                    res.append(cur_left != right)
                else:
                    raise NotImplementedError

            elif z3.is_array(cur_left) and not z3.is_array(right):
                res.append(self._handle_array_scalar_compare(cur_left, op, right))
            elif (isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                  and z3.is_seq(cur_left) and not z3.is_seq(right)
                  and not isinstance(right, (list, tuple))):
                # 处理ListVar.range_value（Seq sort）与标量的序比较的情况，转化为序列中的每个元素都和标量比较，此处为标量在右的场景
                res.append(self._handle_seq_scalar_compare(cur_left, op, right))
            elif (isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                  and z3.is_seq(right) and not z3.is_seq(cur_left)
                  and not isinstance(cur_left, (list, tuple))
                  and not z3.is_array(cur_left)):
                # 处理ListVar.range_value（Seq sort）与标量的序比较的情况，转化为序列中的每个元素都和标量比较，此处为标量在左的场景
                res.append(self._handle_seq_scalar_compare(
                    right, self._REVERSED_ORDER_OPS[type(op)](), cur_left))
            else:
                cur_left, right = self._promote_numeric_types(cur_left, right)
                if isinstance(op, ast.Eq):
                    if isinstance(right, (list, tuple)) and z3.is_seq(cur_left):
                        len_constraint = z3.Length(cur_left) == len(right)
                        elem_constraints = [cur_left[i] == val for i, val in enumerate(right)]
                        res.append(z3.And(len_constraint, *elem_constraints))
                    else:
                        res.append(cur_left == right)
                elif isinstance(op, ast.NotEq):
                    if isinstance(right, (list, tuple)) and z3.is_seq(cur_left):
                        res.append(z3.Length(cur_left) != len(right))
                    else:
                        res.append(cur_left != right)
                elif isinstance(op, ast.Lt):
                    res.append(cur_left < right)
                elif isinstance(op, ast.LtE):
                    res.append(cur_left <= right)
                elif isinstance(op, ast.Gt):
                    res.append(cur_left > right)
                elif isinstance(op, ast.GtE):
                    res.append(cur_left >= right)
                elif isinstance(op, ast.In):
                    if isinstance(right, list):
                        vals = [convert_operand(cur_left, v) for v in right]
                        res.append(z3.Or([cur_left == v for v in vals]))
                    elif z3.is_seq(right):
                        length = z3.Length(right)
                        idx = z3.Int(f"__in_{self.builder.get_next_slice_id()}")
                        res.append(z3.Exists([idx], z3.And(idx >= 0, idx < length, right[idx] == cur_left)))
                    else:
                        raise TypeError("'in' right operand must be a list or sequence")
                elif isinstance(op, ast.NotIn):
                    if isinstance(right, list):
                        vals = [convert_operand(cur_left, v) for v in right]
                        res.append(z3.And([cur_left != v for v in vals]))
                    elif z3.is_seq(right):
                        length = z3.Length(right)
                        idx = z3.Int(f"__notin_{self.builder.get_next_slice_id()}")
                        res.append(z3.ForAll([idx], z3.Implies(z3.And(idx >= 0, idx < length), right[idx] != cur_left)))
                    else:
                        raise TypeError("'not in' right operand must be a list or sequence")
                else:
                    raise NotImplementedError(f"Unsupported op: {type(op).__name__}")
            cur_left = right

        if not res: return z3.BoolVal(True)
        return z3.And(*res) if len(res) > 1 else res[0]

    def _handle_array_scalar_compare(self, arr, op, scalar):
        idx = z3.Int('idx')
        elem = z3.Select(arr, idx) if z3.is_array(arr) else arr[idx]
        bounds = idx >= 0 if z3.is_array(arr) else z3.And(idx >= 0, idx < z3.Length(arr))

        elem, scalar = self._promote_numeric_types(elem, scalar)
        if isinstance(op, ast.Gt):
            cond = elem > scalar
        elif isinstance(op, ast.GtE):
            cond = elem >= scalar
        elif isinstance(op, ast.Lt):
            cond = elem < scalar
        elif isinstance(op, ast.LtE):
            cond = elem <= scalar
        elif isinstance(op, ast.Eq):
            cond = elem == scalar
        elif isinstance(op, ast.NotEq):
            cond = elem != scalar
        else:
            raise NotImplementedError
        return z3.ForAll([idx], z3.Implies(bounds, cond))

    def _handle_seq_scalar_compare(self, seq, op, scalar):
        """Seq（ListVar.z3_var）与标量的序比较：全元素 ForAll 语义。

        与 _handle_array_scalar_compare（TensorListVar._range_value_arr 的
        Array 形态）保持一致：`0 <= A.range_value <= x.shape[0]` 中 ListVar
        裸 .range_value 返回 Seq sort，通用分支构造 `标量 op Seq` 触发
        sort mismatch；此处展开为对全部元素的一致性约束。
        """
        idx = z3.Int('idx')
        elem = seq[idx]
        elem, scalar = self._promote_numeric_types(elem, scalar)
        if isinstance(op, ast.Lt):
            cond = elem < scalar
        elif isinstance(op, ast.LtE):
            cond = elem <= scalar
        elif isinstance(op, ast.Gt):
            cond = elem > scalar
        elif isinstance(op, ast.GtE):
            cond = elem >= scalar
        else:
            raise NotImplementedError(
                f"Unsupported op for seq-scalar compare: {type(op).__name__}")
        bounds = z3.And(idx >= 0, idx < z3.Length(seq))
        return z3.ForAll([idx], z3.Implies(bounds, cond))

    def visit_BinOp(self, node):
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(left, TensorElementProxy):
            left = left._scalar()
        if isinstance(right, TensorElementProxy):
            right = right._scalar()
        if left is None or right is None: raise ValueError(f"Binary op failed: {ast.dump(node)}")

        # 常量折叠
        if not z3.is_expr(left) and not z3.is_expr(right):
            if isinstance(node.op, ast.Pow): return left ** right
            if isinstance(node.op, ast.FloorDiv): return left // right
            op_func = self._BIN_OP_MAP.get(type(node.op))
            if op_func: return op_func(left, right)
            raise NotImplementedError(f"Unsupported constant op: {type(node.op).__name__}")

        left, right = self._promote_numeric_types(left, right)
        if isinstance(node.op, ast.Pow): return self._handle_pow(left, right)
        if isinstance(node.op, ast.FloorDiv): return self._handle_floor_div(left, right)

        op_func = self._BIN_OP_MAP.get(type(node.op))
        if op_func: return op_func(left, right)
        raise NotImplementedError(f"Unsupported binary op: {type(node.op).__name__}")

    def _handle_pow(self, left, right):
        # 常数指数：visit_BinOp 已把普通数字转成 Z3 的整数常量
        if z3.is_int_value(right):
            exp_val = right.as_long()
        elif not z3.is_expr(right) and isinstance(right, (int, float)):
            exp_val = int(right)
        else:
            raise NotImplementedError("Only small integer constant exponents supported")
        if exp_val < 0: raise NotImplementedError("Negative exponents not supported")
        if exp_val == 0: return 1
        if exp_val == 1: return left
        if exp_val > 8: raise NotImplementedError(f"Exponent {exp_val} too large")
        res = left
        for _ in range(exp_val - 1): res = res * left
        return res

    def _handle_floor_div(self, left, right):
        """向下取整除法（Python `//`，ast.FloorDiv）。

        A2：整数域改用“整数带”编码（同 ceil），不再走
        `ToInt(ToReal(left)/ToReal(right))` 的实数非线性算术，规避符号除数时
        组合爆炸（Im2colBackward 139s、StridedSlice 30s unknown）。
        实数域保持历史行为（ToInt 实数除法）。
        """
        if z3.is_real(left) or z3.is_real(right):
            return z3.ToInt(left / right)
        return self._floor_div_int(left, right)

    # --- 向上取整除法 / 向上对齐（ceil(a/b) 及文档同义记号） ---
    def _ceil_div_int(self, left, right):
        """向上取整除法 ceil(left / right)，返回整数表达式 q。

        做法：新建一个整数变量 q 代表结果，用一对不等式把它卡在唯一取值上——
        right > 0 时 `(q-1)*right < left <= q*right`（也就是
        `q-1 < left/right <= q`），right < 0 时不等号方向翻过来：
        `q*right <= left < (q-1)*right`。整个过程只用整数运算，不碰实数除法；
        除数是常量时每项都是常数乘 q，属于线性约束。

        除数正负未知时，把“正/负/零”的判断写成 If 放进约束内部；不单独写一条
        `right > 0` 断言，因为断言不受外层 If/Implies 条件约束，会让本该被
        条件挡掉的“除数为 0”组合直接判成无解（unsat）。

        除数为 0：常量在转换期抛 ValueError；符号除数时这条约束不限制 q。
        两边都是 Python 整数常量时按整除语义直接算出结果，不建约束。

        builder.ceil_div_inline 打开时不建变量、不加断言，直接返回除法表达式
        （量词兜底路径用：断言会落在量词外面，只能靠纯表达式表达）。
        """
        if isinstance(left, TensorElementProxy):
            left = left._scalar()
        if isinstance(right, TensorElementProxy):
            right = right._scalar()
        if (isinstance(left, int) and isinstance(right, int)
                and not isinstance(left, bool) and not isinstance(right, bool)):
            if right == 0:
                raise ValueError("Integer division by zero")
            return -((-left) // right)

        left = left if z3.is_expr(left) else z3.IntVal(left)
        right = right if z3.is_expr(right) else z3.IntVal(right)
        if not (z3.is_int(left) and z3.is_int(right)):
            raise TypeError(
                f"Ceil division requires Int operands, got {left.sort()}/{right.sort()}")

        # 纯表达式模式：直接返回除法表达式（不建变量、不加断言）。除数为正时
        # 除数为负时 Z3 的 Div 恰好就是向上取整；除数为 0 退化成 0。
        if getattr(self.builder, "ceil_div_inline", False):
            return z3.If(right > 0, -((-left) / right),
                         z3.If(right < 0, left / right, z3.IntVal(0)))

        # 缓存挂在 builder 上：每条约束都会 new 一个转换器，挂在转换器上等于不去重。
        cache = getattr(self.builder, "_div_cache", None)
        if cache is None:
            cache = {}
            self.builder._div_cache = cache
        key = (str(left), str(right), "ceil")
        cached = cache.get(key)
        if cached is not None:
            return cached

        div_id = self.builder.get_next_slice_id()
        q = z3.Int(f"__div_{div_id}")
        pos_band = z3.And((q - 1) * right < left, left <= q * right)
        neg_band = z3.And(q * right <= left, left < (q - 1) * right)
        if z3.is_int_value(right):                     # 常量除数：正负已知，只加对应方向的不等式
            rv = right.as_long()
            if rv == 0:
                raise ValueError("Integer division by zero (constant divisor)")
            band = pos_band if rv > 0 else neg_band
        else:
            band = z3.If(right > 0, pos_band, z3.If(right < 0, neg_band, z3.BoolVal(True)))

        self.builder.solver.assert_and_track(band, f"__div_{div_id}:band")
        cache[key] = q
        return q

    def _ceil_div_expr(self, left, right, func_name):
        if isinstance(left, TensorElementProxy):
            left = left._scalar()
        if isinstance(right, TensorElementProxy):
            right = right._scalar()
        if isinstance(left, bool) or isinstance(right, bool):
            raise TypeError(f"{func_name}() does not accept bool operands")
        return self._ceil_div_int(left, right)

    def _handle_ceil_div(self, node, func_name):
        """ceil(a/b)、Ceil(a/b)、ceildiv(a,b)、CeilDiv(a,b)、ceilDiv(a,b) → 向上取整除法。"""
        args = node.args
        if len(args) == 2:
            return self._ceil_div_expr(self.visit(args[0]), self.visit(args[1]), func_name)
        if len(args) != 1:
            raise ValueError(f"{func_name}() expects 1 or 2 arguments, got {len(args)}")

        inner = args[0]
        if isinstance(inner, ast.BinOp) and isinstance(inner.op, (ast.Div, ast.FloorDiv)):
            # 必须分别取分子分母：若先 visit(inner)，会先做一次向下取整，
            # ceil(floor(a/b)) 恒等于 floor(a/b)，非整除时差 1。
            return self._ceil_div_expr(
                self.visit(inner.left), self.visit(inner.right), func_name)

        value = self.visit(inner)
        if isinstance(value, TensorElementProxy):
            value = value._scalar()
        if isinstance(value, bool) or not (isinstance(value, int) or z3.is_int(value)):
            raise TypeError(f"{func_name}() on non-integer operand: {type(value).__name__}")
        return value                                  # ceil(整数) = 本身

    def _handle_ceil_align(self, node, func_name):
        """CeilAlign(a,b) / AlignUp(a,b) / RoundUp(a,b) = ceil(a/b)*b。"""
        if len(node.args) != 2:
            raise ValueError(f"{func_name}() expects 2 arguments (value, align)")
        value = self.visit(node.args[0])
        align = self.visit(node.args[1])
        if isinstance(align, TensorElementProxy):
            align = align._scalar()
        return self._ceil_div_expr(value, align, func_name) * align

    # --- 向下取整除法（floor(a/b) 及文档同义记号） ---
    def _floor_div_int(self, left, right):
        """向下取整除法 floor(left / right)，返回整数表达式 q。

        做法：新建一个整数变量 q 代表结果，用一对不等式把它卡在唯一取值上——
        right > 0 时 `q*right <= left < (q+1)*right`（也就是
        `q <= left/right < q+1`），right < 0 时不等号方向翻过来：
        `(q+1)*right < left <= q*right`。整个过程只用整数运算，不碰实数除法；
        除数是常量时每项都是常数乘 q，属于线性约束。

        除数正负未知时，把“正/负/零”的判断写成 If 放进约束内部；不单独写一条
        `right > 0` 断言，因为断言不受外层 If/Implies 条件约束，会让本该被
        条件挡掉的“除数为 0”组合直接判成无解（unsat）。

        除数为 0：常量在转换期抛 ValueError；符号除数时这条约束不限制 q。
        两边都是 Python 整数常量时按整除语义直接算出结果，不建约束。

        builder.ceil_div_inline 打开时不建变量、不加断言，直接返回除法表达式
        （量词兜底路径用：断言会落在量词外面，只能靠纯表达式表达）。
        """
        if isinstance(left, TensorElementProxy):
            left = left._scalar()
        if isinstance(right, TensorElementProxy):
            right = right._scalar()
        if (isinstance(left, int) and isinstance(right, int)
                and not isinstance(left, bool) and not isinstance(right, bool)):
            if right == 0:
                raise ValueError("Integer division by zero")
            return left // right

        left = left if z3.is_expr(left) else z3.IntVal(left)
        right = right if z3.is_expr(right) else z3.IntVal(right)
        if not (z3.is_int(left) and z3.is_int(right)):
            raise TypeError(
                f"Floor division requires Int operands, got {left.sort()}/{right.sort()}")

        # 纯表达式模式：直接返回除法表达式（不建变量、不加断言）。除数为正时
        # Z3 的 Div 恰好就是向下取整；除数为负时取负转向上取整再取负；除数为 0 退化成 0。
        if getattr(self.builder, "ceil_div_inline", False):
            return z3.If(right > 0, left / right,
                         z3.If(right < 0, -((-left) / right), z3.IntVal(0)))

        # 缓存挂在 builder 上：每条约束都会 new 一个转换器，挂在转换器上等于不去重。
        cache = getattr(self.builder, "_div_cache", None)
        if cache is None:
            cache = {}
            self.builder._div_cache = cache
        key = (str(left), str(right), "floor")
        cached = cache.get(key)
        if cached is not None:
            return cached

        div_id = self.builder.get_next_slice_id()
        q = z3.Int(f"__div_{div_id}")
        pos_band = z3.And(q * right <= left, left < (q + 1) * right)
        neg_band = z3.And((q + 1) * right < left, left <= q * right)
        if z3.is_int_value(right):                     # 常量除数：正负已知，只加对应方向的不等式
            rv = right.as_long()
            if rv == 0:
                raise ValueError("Integer division by zero (constant divisor)")
            band = pos_band if rv > 0 else neg_band
        else:
            band = z3.If(right > 0, pos_band, z3.If(right < 0, neg_band, z3.BoolVal(True)))

        self.builder.solver.assert_and_track(band, f"__div_{div_id}:band")
        cache[key] = q
        # 记下 q 代表的除法：_int_bounds 给 range(...) 推算取值范围时要用
        terms = self.builder.__dict__.setdefault("_div_terms", {})
        terms[str(q)] = (left, right)
        return q

    def _floor_div_expr(self, left, right, func_name):
        if isinstance(left, TensorElementProxy):
            left = left._scalar()
        if isinstance(right, TensorElementProxy):
            right = right._scalar()
        if isinstance(left, bool) or isinstance(right, bool):
            raise TypeError(f"{func_name}() does not accept bool operands")
        # 有一边是实数时（如 floor(x / 2.5)、floorDiv(x * s, 1)），相除后向下取整
        if isinstance(left, float) or isinstance(right, float) or z3.is_real(left) or z3.is_real(right):
            left, right = self._promote_numeric_types(left, right)
            if z3.is_rational_value(right) and right.as_fraction() == 0:
                raise ValueError("Floor division by zero (constant divisor)")
            return z3.ToInt(left / right)
        return self._floor_div_int(left, right)

    def _handle_floor(self, node, func_name):
        """floor(a/b)、Floor(a/b)、floordiv(a,b)、FloorDiv(a,b)、floorDiv(a,b) → 向下取整除法。

        单参形态额外支持 floor(整数)（恒等）与 floor(实数)（向下取整到整数，Z3 real2int），
        覆盖 Upsample 族的 `floor(H × scale)`（Int × Float → Real）形态。
        """
        args = node.args
        if len(args) == 2:
            return self._floor_div_expr(self.visit(args[0]), self.visit(args[1]), func_name)
        if len(args) != 1:
            raise ValueError(f"{func_name}() expects 1 or 2 arguments, got {len(args)}")

        inner = args[0]
        if isinstance(inner, ast.BinOp) and isinstance(inner.op, (ast.Div, ast.FloorDiv)):
            # 必须分别取分子分母：若先 visit(inner)，会先做一次除法（Z3_mk_div 在
            # 负除数时是欧几里得除法，与 floor 语义不同），floor(欧几里得商) 非整除时差 1。
            return self._floor_div_expr(
                self.visit(inner.left), self.visit(inner.right), func_name)

        value = self.visit(inner)
        if isinstance(value, TensorElementProxy):
            value = value._scalar()
        if isinstance(value, bool):
            raise TypeError(f"{func_name}() on bool operand")
        if isinstance(value, int):
            return value                                  # floor(整数常量) = 本身
        if isinstance(value, float):
            return math.floor(value)                      # floor(浮点常量) 折叠
        if z3.is_int(value):
            return value                                  # floor(整数) = 本身
        if z3.is_real(value):
            return z3.ToInt(value)                        # floor(实数) = 向下取整（real2int）
        raise TypeError(f"{func_name}() on unsupported operand: {type(value).__name__}")

    # --- 下标与切片 ---
    def visit_Subscript(self, node):
        value = self.visit(node.value)
        if value is None: raise ValueError(f"Subscript on None")
        if isinstance(node.slice, ast.Slice):
            seq = value if z3.is_seq(value) else (value.z3_var if hasattr(value, 'z3_var') else None)
            if seq is None: raise TypeError("Slice on non-sequence")
            return self._handle_slice(seq, node.slice)

        idx = self.visit(node.slice)
        if idx is None: raise ValueError("Subscript index failed")

        actual_idx = idx
        if hasattr(value, 'z3_var') and z3.is_seq(value.z3_var):
            actual_idx = z3.If(idx < 0, z3.Length(value.z3_var) + idx, idx)
        elif z3.is_seq(value):
            actual_idx = z3.If(idx < 0, z3.Length(value) + idx, idx)

        if isinstance(value, TensorListVar):
            value._range_constraint_used = True
            return TensorElementProxy(value, actual_idx)
        if hasattr(value, 'get_element_at') and hasattr(value, '_range_constraint_used'):
            return value.get_element_at(actual_idx)
        elif hasattr(value, 'get_element_at'):
            return value.get_element_at(actual_idx)
        elif z3.is_seq(value):
            return value[actual_idx]
        elif z3.is_array(value):
            return z3.Select(value, actual_idx)
        raise TypeError(f"Invalid subscript target: {type(value).__name__}")

    def _handle_slice(self, seq, slice_node):
        len_seq = z3.Length(seq)
        start = z3.IntVal(0) if slice_node.lower is None else self.visit(slice_node.lower)
        start = z3.If(start < 0, len_seq + start, start)
        stop = len_seq if slice_node.upper is None else self.visit(slice_node.upper)
        stop = z3.If(stop < 0, len_seq + stop, stop)
        slice_id = self.builder.get_next_slice_id()
        slice_var = z3.Const(f"__slice_{slice_id}", z3.SeqSort(z3.IntSort()))
        slice_len = z3.If(stop > start, stop - start, 0)
        self.builder.solver.add(z3.Length(slice_var) == slice_len)
        k = z3.Int(f"__k_{slice_id}")
        body = z3.Implies(z3.And(k >= 0, k < slice_len),
                          z3.And(start + k < len_seq, slice_var[k] == seq[start + k]))
        self.builder.solver.add(z3.ForAll([k], body))
        return slice_var

    def visit_Call(self, node):
        func_name = node.func.id
        handler_name = self._CALL_DISPATCH_TABLE.get(func_name)
        if handler_name:
            return getattr(self, handler_name)(node, func_name)
        raise NotImplementedError(f"Unsupported function: {func_name}")

    def _handle_prod(self, node, func_name):
        if len(node.args) != 1:
            raise ValueError("prod() requires exactly 1 argument")
        arg = self.visit(node.args[0])
        if arg is None:
            raise ValueError("prod() argument failed")
        if z3.is_seq(arg):
            return self._prod_z3_sequence(arg)
        raise TypeError(f"prod() on unsupported type: {type(arg).__name__}")

    def _handle_len(self, node, func_name):
        if len(node.args) != 1:
            raise ValueError("len() expects 1 argument")
        arg = self.visit(node.args[0])
        if arg is None:
            raise ValueError("len() argument failed")
        if isinstance(arg, TensorListVar):
            return arg.length  # TensorListVar → tensor 个数
        if z3.is_seq(arg):
            return z3.Length(arg)  # shape / ListVar → 维度数 / 元素个数
        raise TypeError(f"len() on unsupported type: {type(arg).__name__}")

    def _handle_all(self, node, func_name):
        if len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp):
            return self._handle_quantifier(node.args[0], z3.ForAll)
        raise ValueError("all() argument must be a generator expression")

    def _handle_any(self, node, func_name):
        if len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp):
            return self._handle_quantifier(node.args[0], z3.Exists)
        raise ValueError("any() argument must be a generator expression")

    def _handle_max_min(self, node, func_name):
        if len(node.args) == 0: raise ValueError(f"{func_name}() requires at least 1 argument")
        is_max = (func_name == 'max')
        if len(node.args) == 1:
            if isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp)):
                return self._handle_max_min_generator(node.args[0], is_max)
            seq_var = self._resolve_sequence_var(node.args[0])
            if seq_var is not None:
                return self._handle_max_min_seq(seq_var, is_max)
        args_z3 = [self.visit(arg) for arg in node.args]
        if any(a is None for a in args_z3): raise ValueError(f"{func_name}() argument failed")
        if len(node.args) == 1:
            return self._handle_max_min_seq(args_z3[0], is_max)
        else:
            return self._handle_max_min_scalars(args_z3, is_max)

    def _resolve_sequence_var(self, arg_node):
        """把 max/min 的单参数按 AST 形态解析回参数变量对象。

        整列表/整张量的 max/min 需要按变量类型取序列长度和元素，而``visit_Name`` 对 ListVar 返回 z3 序列常量、对 ``.range_value``
        属性访问返回该属性表达式，均不是变量对象本身。这里直接按``名字`` / ``名字.range_value`` 取回 TensorVar、TensorListVar 或
        ListVar；其它形态返回 None，由调用方走原有 visit 分支。
        """
        if isinstance(arg_node, ast.Name):
            name = arg_node.id
        elif isinstance(arg_node, ast.Attribute) and arg_node.attr == 'range_value' \
                and isinstance(arg_node.value, ast.Name):
            name = arg_node.value.id
        else:
            return None
        var = self.builder.get_var(name)
        if isinstance(var, (TensorVar, TensorListVar, ListVar)):
            return var
        return None

    def _handle_range_quantifier(self, comprehension, condition_ast, quantifier_op):
        range_call = comprehension.iter
        if len(range_call.args) not in (1, 2, 3):
            raise ValueError("range() expects 1-3 arguments")

        args = [self.visit(a) for a in range_call.args]
        if any(a is None for a in args):
            raise ValueError("range() argument failed")

        if len(args) == 1:
            start, stop, step = z3.IntVal(0), args[0], z3.IntVal(1)
        elif len(args) == 2:
            start, stop, step = args[0], args[1], z3.IntVal(1)
        else:
            start, stop, step = args[0], args[1], args[2]

        if isinstance(step, int):
            step = z3.IntVal(step)
        if isinstance(start, int):
            start = z3.IntVal(start)
        # 写成 -1 的步长转出来是“负号作用在 1 上”，折叠成常数后才能判断方向
        step = z3.simplify(step)
        if z3.is_int_value(step) and step.as_long() == 0:
            raise ValueError("range() arg 3 must not be zero")

        loop_var_name = comprehension.target.id
        slice_id = self.builder.get_next_slice_id()
        k = z3.Int(f"__k_q_{slice_id}")

        class TempVisitor(ASTtoZ3Converter):
            def __init__(self, builder, vn, ph):
                super().__init__(builder)
                self.vn, self.ph = vn, ph
            def visit_Name(self, node):
                if node.id == self.vn: return self.ph
                return super().visit_Name(node)

        def build_cond(index_value):
            """按具体下标重新转换一次生成器体（含生成器自带的 if 过滤条件）。

            必须逐个下标重新转换，不能只转一次再 substitute：CeilDiv 这类函数在转换时会向求解器额外添加关于中间变量的断言，
            substitute 改不到它们，所有展开子句就会共用同一个自由变量，约束等于没写。
            """
            visitor = TempVisitor(self.builder, loop_var_name, index_value)
            cond = visitor.visit(condition_ast)
            return self._apply_generator_filters(visitor, comprehension, cond, quantifier_op)

        # 守护式定长展开：上界可由文档的维度个数范围推出时，把 range() 量词改写成逐下标
        # 子句，避免 Z3 对含 shape 索引的量词反复实例化导致超时。
        unrolled = self._try_unroll_range(start, stop, step, build_cond, quantifier_op)
        if unrolled is not None:
            return unrolled

        # 推不出展开窗口时只能保留量词。量词体泄漏断言时先用无断言的纯表达式
        # 仍泄漏才报错（见 _convert_quantifier_body）。
        cond_expr = self._convert_quantifier_body(
            lambda: build_cond(k), {k.decl()},
            f"range() 量词 {ast.unparse(condition_ast)[:160]}")

        bounds = self._range_bounds(k, start, stop, step)

        if quantifier_op == z3.ForAll:
            return z3.ForAll([k], z3.Implies(bounds, cond_expr))
        else:
            return z3.Exists([k], z3.And(bounds, cond_expr))

    @staticmethod
    def _range_bounds(index, start, stop, step):
        """index 取自 range(start, stop, step) 的条件。

        步长为正时下标从 start 往上数：start <= index < stop；
        步长为负时从 start 往下数：stop < index <= start。
        方向写反时条件恒为假，整条 all()/any() 就等于没写。
        """
        if z3.is_int_value(step):
            step_value = step.as_long()
            if step_value > 0:
                bounds = z3.And(index >= start, index < stop)
            else:
                bounds = z3.And(index <= start, index > stop)
            if abs(step_value) != 1:
                bounds = z3.And(bounds, (index - start) % abs(step_value) == 0)
            return bounds
        # 步长是变量时两种方向都写出来；步长为 0 时 Python 会报错，这里按空范围处理
        ascending = z3.And(index >= start, index < stop, (index - start) % step == 0)
        descending = z3.And(index <= start, index > stop, (index - start) % (-step) == 0)
        return z3.And(step != 0, z3.If(step > 0, ascending, descending))

    @staticmethod
    def _apply_generator_filters(visitor, comprehension, cond_expr, quantifier_op):
        """把生成器末尾的 ``if`` 过滤条件并入判断条件。

        ``all(P(i) for i in R if C(i))`` 只在满足 ``C(i)`` 的下标上要求 ``P(i)``；
        ``any`` 同理，只在满足 ``C(i)`` 的下标上找见证。并入后等价于：

        - ``ForAll``：``bounds => P``  变为  ``bounds => C => P``
        - ``Exists``：``bounds and P`` 变为  ``bounds and C and P``

        只处理 ``cond_expr`` 本身：量词与定长展开两条下游路径都会把它原样包进
        ``Implies(bounds, ·)`` / ``And(bounds, ·)``，所以在这里并入一次即可。
        没有过滤条件时原样返回。
        """
        filters = getattr(comprehension, "ifs", None)
        if not filters:
            return cond_expr
        guard = z3.And(*[visitor.visit(item) for item in filters])
        if quantifier_op == z3.ForAll:
            return z3.Implies(guard, cond_expr)
        return z3.And(guard, cond_expr)

    def _convert_quantifier_body(self, build_body, decls, context):
        """转换保留下来的量词体；泄漏断言时改用无断言的纯表达式除法重转。

        量词体在转换期可能向求解器追加断言（CeilDiv 的取值区间、切片长度等）。
        这些断言不受量词约束，一旦引用循环变量就会落到量词外面，把「每个下标都
        成立」悄悄放宽成「存在某个值成立」。CeilDiv 可以换成不加断言的除法表达式
        （builder.ceil_div_inline），量词得以保留，代价是求解更慢；其它来源的泄漏
        无法并入量词，仍抛错，由上层按 conversion_failed 拒产该 case。

        :param build_body: 无参回调，按当前模式转换一次量词体
        :param decls: 判泄漏的常量集合（循环变量 / 元素占位符）
        :param context: 日志与报错里的定位文本
        """
        builder = self.builder
        solver = builder.solver
        cache = getattr(builder, "_div_cache", None)
        cached_keys = set(cache or ())

        # 探测：断言全部回滚，试转产生的中间变量不能残留在真实求解器里
        before = len(solver.assertions())
        solver.push()
        try:
            build_body()
            leaked = [a for a in solver.assertions()[before:]
                      if self._expr_mentions_decl(a, decls)]
        finally:
            solver.pop()
            if cache is not None:
                for key in set(cache) - cached_keys:
                    del cache[key]
        if not leaked:
            return build_body()

        logger.warning(f"[Unroll] 量词体追加了 {len(leaked)} 条引用循环变量的断言，"
                       f"改用无断言的纯表达式除法保留量词: {context}")
        builder.ceil_div_inline = True
        try:
            before = len(solver.assertions())
            cond_expr = build_body()
            self._reject_leaked_quantifier_assertions(before, decls, context)
        finally:
            builder.ceil_div_inline = False
        return cond_expr

    def _reject_leaked_quantifier_assertions(self, before_count, decls, context):
        """保留量词前的检查：转换期新增的断言不能引用循环变量。

        这类断言落在量词外面，会把「对所有下标成立」放宽成「存在某个值成立」，
        求解照样 sat，但约束已经被削弱。检出即抛错中止转换，上层按
        ``conversion_failed`` 拒产该 case。

        :param before_count: 转换量词体之前 ``solver.assertions()`` 的条数
        :param decls: 要检查的常量（循环变量 / 元素占位符）
        :param context: 报错信息里的定位文本，通常是原表达式片段
        """
        new_assertions = self.builder.solver.assertions()[before_count:]
        leaked = [a for a in new_assertions if self._expr_mentions_decl(a, decls)]
        if not leaked:
            return
        raise NotImplementedError(
            f"量词体转换时额外添加了 {len(leaked)} 条引用循环变量的断言，无法并入量词: "
            f"{self._short_expr(leaked[0], 400)}；上下文: {context}。"
            "请把循环范围改写成能静态展开的常量或长度窗口。")

    @staticmethod
    def _expr_mentions_decl(expr, decls):
        """表达式中是否出现给定常量（按 decl 精确匹配，含量词体内部）。"""
        if z3.is_app(expr):
            if expr.decl() in decls:
                return True
            return any(ASTtoZ3Converter._expr_mentions_decl(arg, decls)
                       for arg in expr.children())
        if z3.is_quantifier(expr):
            return ASTtoZ3Converter._expr_mentions_decl(expr.body(), decls)
        return False

    @staticmethod
    def _short_expr(expr, limit=3000):
        """日志用：压成单行并截断，让每条转后子句都能完整打印。"""
        text = " ".join(str(expr).split())
        if len(text) <= limit:
            return text
        return f"{text[:limit]}...(truncated, total {len(text)} chars)"

    def _int_bounds(self, expr, depth=0):
        """整数表达式的保守区间 (lo, hi)；推不出返回 None（一律回退量词）。

        只处理确定性的取值来源：整数常量、``Length(<seq>)`` 与 ``<p>.length``（上界来自
        已硬断言的维度个数范围或列表长度上界）、max/min 译成的 If 链、标量参数的声明区间、
        一元负号、``//``（除数为非零整数常量）、以及 + - * 的区间运算。
        任何不认识的形态都返回 None —— 宁可不展开，也不用猜测的界改变语义。

        取自参数声明区间的界会被 ``_try_unroll_range`` 一并断言进求解器：只有模型
        取不到区间外的值，展开才是精确的。
        """
        if depth > 8:
            return None
        if isinstance(expr, int) and not isinstance(expr, bool):
            return (expr, expr)
        if z3.is_int_value(expr):
            value = expr.as_long()
            return (value, value)
        if not z3.is_app(expr):
            return None
        kind = expr.decl().kind()
        args = expr.children()
        if kind == z3.Z3_OP_SEQ_LENGTH and len(args) == 1:
            seq = args[0]
            if z3.is_const(seq):
                # shape seq 用维度个数上界；列表 seq 用约束推出的长度上界（或精确长度）。
                # 取最小的已知界：精确长度优先于长度上界，否则上界被截断到展开阈值后，
                # 精确长度更小的参数也会按满窗口展开。
                name = seq.decl().name()
                upper = min(filter(None, (
                    self.builder.get_rank_max(name),
                    self.builder.get_static_length(name),
                    self.builder.get_length_max(name),
                )), default=None)
                if upper:
                    # 上界来自已硬断言的文档维度范围 / 约束 len(p) 关系；下界保守取 0，
                    # 不依赖文档是否允许 0 维（下界只影响展开起点，取小只会多出被 guard 短路成真的子句，不会漏掉任何可达下标）。
                    return (0, upper)
            return None
        if kind == z3.Z3_OP_ITE and len(args) == 3:
            then_bounds = self._int_bounds(args[1], depth + 1)
            else_bounds = self._int_bounds(args[2], depth + 1)
            if then_bounds and else_bounds:
                return (min(then_bounds[0], else_bounds[0]),
                        max(then_bounds[1], else_bounds[1]))
            return None
        # 取整表达式 ToInt(...)：带实数的 // 或 floor(a / b)，以及 floor(实数)
        if kind == z3.Z3_OP_TO_INT and len(args) == 1:
            return self._trunc_bounds(args[0], depth)
        # 一元负号：区间取反（-min(...) 这类尾部窗口的起点）
        if kind == z3.Z3_OP_UMINUS and len(args) == 1:
            inner = self._int_bounds(args[0], depth + 1)
            if inner is None:
                return None
            return (-inner[1], -inner[0])
        # 标量参数：取声明区间（如 range(0, axis.range_value) 的上界）
        if kind == z3.Z3_OP_UNINTERPRETED and not args:
            # tensor_list 的个数是 Int 常量 `<参数名>.length`（不是 Length(seq)），
            # 上界同样来自约束里 len(p) 推出的列表长度上界。
            name = expr.decl().name()
            # `//` 译成的辅助整数变量（见 _floor_div_int）：除数是非零整数常量时，
            # 取值范围由被除数的范围整除得到
            divided = getattr(self.builder, "_div_terms", {}).get(name)
            if divided is not None:
                divisor = self._int_constant(divided[1])
                inner = self._int_bounds(divided[0], depth + 1) if divisor else None
                if inner is not None:
                    return (min(inner[0] // divisor, inner[1] // divisor),
                            max(inner[0] // divisor, inner[1] // divisor))
            if name.endswith(_TENSOR_LIST_LEN_SUFFIX):
                param_name = name[:-len(_TENSOR_LIST_LEN_SUFFIX)]
                upper = min(filter(None, (
                    self.builder.get_static_length(param_name),
                    self.builder.get_length_max(param_name),
                )), default=None)
                if upper:
                    return (0, upper)
            return self._param_int_range(expr)
        children = [self._int_bounds(arg, depth + 1) for arg in args]
        if not children or any(bound is None for bound in children):
            return None
        if kind == z3.Z3_OP_SUB and len(children) == 2:
            return (children[0][0] - children[1][1], children[0][1] - children[1][0])
        if kind == z3.Z3_OP_ADD:
            return (sum(bound[0] for bound in children), sum(bound[1] for bound in children))
        if kind == z3.Z3_OP_MUL and all(bound[0] >= 0 for bound in children):
            lo, hi = 1, 1
            for bound in children:
                lo, hi = lo * bound[0], hi * bound[1]
            return (lo, hi)
        return None

    def _trunc_bounds(self, quotient, depth):
        """``ToInt(a / b)`` 的保守区间；只处理 b 为非零整数常量的实数除法。

        ToInt 是向零截断，对被除数区间 ``[lo, hi]`` 保守取 ``floor/ceil`` 两端，
        得到的窗口可能略宽于真实取值，多出的下标由 guard 短路，不改变语义。
        """
        if not (z3.is_app(quotient) and quotient.decl().kind() == z3.Z3_OP_DIV
                and quotient.num_args() == 2):
            return None
        divisor = self._int_constant(quotient.arg(1))
        if not divisor:
            return None
        inner = self._int_bounds(self._strip_to_real(quotient.arg(0)), depth + 1)
        if inner is None:
            return None
        lo, hi = inner
        return (min(lo // divisor, hi // divisor),
                max(-((-lo) // divisor), -((-hi) // divisor)))

    @staticmethod
    def _strip_to_real(expr):
        """剥掉 ``ToReal(...)``，取回原始整数表达式。"""
        while z3.is_app(expr) and expr.decl().kind() == z3.Z3_OP_TO_REAL and expr.num_args() == 1:
            expr = expr.arg(0)
        return expr

    def _int_constant(self, expr):
        """整数常量（可带 ``ToReal`` 包装）的 Python 值；不是常量或为 0 返回 None。"""
        expr = self._strip_to_real(expr)
        if not z3.is_int_value(expr):
            return None
        return expr.as_long() or None

    def _param_int_range(self, expr):
        """标量参数声明的整数区间 (lo, hi)；不是带整数区间的标量返回 None。

        优先取 ``builder.static_param_ranges``（由硬约束 ``lo <= p.range_value <= hi``
        解析而来，是确定性事实）；否则退回 ``_range_spec`` 恰为 ``[lo, hi]`` 二元整数
        且 lo <= hi 的声明区间。生成期的组合种子（单个整数）不是取值范围，不能用。
        """
        if not z3.is_const(expr) or expr.sort() != z3.IntSort():
            return None
        declared = self.builder.get_param_range(expr.decl().name())
        if declared is not None:
            return declared
        var = self.builder.var_map.get(expr.decl().name())
        spec = getattr(var, "_range_spec", None)
        if not (isinstance(spec, (list, tuple)) and len(spec) == 2):
            return None
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in spec):
            return None
        if spec[0] > spec[1]:
            return None
        return (int(spec[0]), int(spec[1]))

    def _param_domain_assertions(self, expr, depth=0):
        """收集 expr 中出现的、声明区间已知的标量参数。

        :return: ``(参数名, (lo, hi), 区间断言)`` 三元组列表。
        """
        if depth > 8 or not z3.is_app(expr):
            return []
        bounds = self._param_int_range(expr)
        if bounds is not None:
            return [(expr.decl().name(), bounds, z3.And(expr >= bounds[0], expr <= bounds[1]))]
        found = []
        # `//` 译成的辅助整数变量：界的取值取决于它代表的除法的两边
        divided = (getattr(self.builder, "_div_terms", {}).get(expr.decl().name())
                   if z3.is_const(expr) else None)
        for arg in (divided if divided is not None else expr.children()):
            found.extend(self._param_domain_assertions(arg, depth + 1))
        return found

    def _try_unroll_range(self, start, stop, step, build_term, quantifier_op):
        """range() 量词守护式展开；返回 None 表示保持原量词。

        等价性：设 ``[lo, hi)`` 覆盖所有可达模型里 ``range(start, stop, step)`` 的全部下标
        （步长是整数常量时），则

            ForAll(k, start<=k<stop => P(k))  ==  And(Implies(i>=start & i<stop, P(i)) for i in [lo,hi))
            Exists(k, start<=k<stop &  P(k))  ==  Or (And     (i>=start & i<stop, P(i)) for i in [lo,hi))

        区间外的下标由 guard 短路，不改变约束力。``lo/hi`` 推不出、或展开宽度
        超过 ``builder.unroll_limit`` 时返回 None（继续用量词）。

        ``build_term`` 输入一个具体下标，返回该下标下的子句。调用方必须逐下标
        重新转换，不能转一次再 substitute：转换期额外添加的断言（如 CeilDiv 的
        ``__div_N`` 取值）改不到，所有子句会共用同一个自由变量。

        ``lo < 0`` 同样允许展开：下标转换已把负索引归一成 ``If(idx < 0, Len+idx, idx)``，
        代入负常量后与执行期的 Python 负索引语义一致（``range(-2, 0)`` 对应末两维）。

        界的区间可能来自标量参数的声明区间；此时把该区间断言进求解器，否则模型可以
        取到区间外的值，展开就会漏掉可达下标、悄悄削弱约束。
        """
        step_value = self._int_constant(step)
        if step_value is None:                 # 步长不是非零整数常量，下标列不出来
            return None
        start_bounds = self._int_bounds(start)
        stop_bounds = self._int_bounds(stop)
        if not start_bounds or not stop_bounds:
            return None
        # 步长为正时下标落在 [start 的最小值, stop 的最大值)，为负时落在 (stop 的最小值, start 的最大值]
        if step_value > 0:
            lo, hi = start_bounds[0], stop_bounds[1]
        else:
            lo, hi = stop_bounds[0], start_bounds[1] + 1
        if hi <= lo:
            return None
        unroll_limit = self.builder.unroll_limit
        if hi - lo > unroll_limit:
            logger.debug(f"[Unroll] range width {hi - lo} exceeds limit {unroll_limit}, keep quantifier")
            return None

        # 区间可能由参数声明区间推出：断言进去，保证展开覆盖所有可达下标。
        for bound_expr in (start, stop):
            for name, bounds, assertion in self._param_domain_assertions(bound_expr):
                self.builder.assert_param_domain(name, bounds, assertion)

        values = range(lo, hi)
        terms = []
        for value in values:
            guard = self._range_bounds(z3.IntVal(value), start, stop, step)
            body = z3.simplify(build_term(z3.IntVal(value)))
            terms.append(z3.Implies(guard, body) if quantifier_op == z3.ForAll
                         else z3.And(guard, body))
        kind = "all" if quantifier_op == z3.ForAll else "any"
        if quantifier_op == z3.ForAll:
            unrolled = z3.And(*terms)
        else:
            unrolled = z3.Or(*terms)
        self.builder.record_unroll("range", kind, hi - lo)

        # 逐条打印转后子句，方便核对下标替换是否正确；单行打印过宽会被截断，
        # 超过 16 条时只打首 8 + 尾 4。
        logger.info(f"[Unroll-Range] 转后表达式 ({hi - lo} 条, {kind}) :")
        total = len(terms)
        for index, (value, term) in enumerate(zip(values, terms), 1):
            if total > 16 and 8 < index <= total - 4:
                if index == 9:
                    logger.info(f"[Unroll-Range]   ...（省略 {total - 12} 条）...")
                continue
            logger.info(f"[Unroll-Range]   [{index}/{total}] k={value} : {self._short_expr(term, 1500)}")
        return unrolled
    # --- 量词与 Max/Min 内部实现 ---
    @staticmethod
    def _iter_param_name(node):
        """量词迭代对象对应的参数名（Name / p.range_value / p.shape），其余形态返回 None。"""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return node.value.id
        return None

    def _handle_quantifier(self, gen_node, quantifier_op):
        try:
            if len(gen_node.generators) > 1:
                # 目前只建模第一个 for 子句，其余会被忽略，可能与 Python 语义不一致。
                logger.warning(
                    f"[Quantifier] {len(gen_node.generators)} 个 for 子句，仅建模第 1 个: "
                    f"{ast.unparse(gen_node)[:200]}"
                )
            comprehension = gen_node.generators[0]

            # --- range() special case ---
            if isinstance(comprehension.iter, ast.Call) and isinstance(comprehension.iter.func, ast.Name) and comprehension.iter.func.id == 'range':
                return self._handle_range_quantifier(comprehension, gen_node.elt, quantifier_op)

            iter_param_name = self._iter_param_name(comprehension.iter)
            iter_target = self.visit(comprehension.iter)
            if iter_target is None: raise ValueError("Quantifier iter target is None")

            if hasattr(iter_target, 'get_element_sort'):
                element_sort = iter_target.get_element_sort()
                is_sequence = not isinstance(iter_target, TensorVar)
                if isinstance(iter_target, TensorVar):
                    _ = iter_target.range_value
                    target_obj = iter_target.range_value
                    is_sequence = False
                else:
                    target_obj = iter_target.get_z3_expr()
            elif z3.is_seq(iter_target):
                target_obj = iter_target
                is_sequence = True
                element_sort = z3.IntSort()
            elif z3.is_array(iter_target):
                target_obj = iter_target
                is_sequence = False
                element_sort = iter_target.sort().range()  # Array的值域sort
            else:
                raise TypeError(f"Cannot iterate over type: {type(iter_target).__name__}")

            loop_var_name = comprehension.target.id
            condition_ast = gen_node.elt
            slice_id = self.builder.get_next_slice_id()
            k = z3.Int(f"__k_q_{slice_id}")
            placeholder = z3.Const(f"__ph_{loop_var_name}", element_sort)

            class TempVisitor(ASTtoZ3Converter):
                def __init__(self, builder, vn, ph):
                    super().__init__(builder)
                    self.vn, self.ph = vn, ph

                def visit_Name(self, node):
                    if node.id == self.vn: return self.ph
                    return super().visit_Name(node)

            def build_cond(element_value):
                """按具体元素值重新转换一次生成器体，原因见 _handle_range_quantifier。"""
                visitor = TempVisitor(self.builder, loop_var_name, element_value)
                cond = visitor.visit(condition_ast)
                # 列表路径同样要并入生成器的 if 过滤条件，见 _apply_generator_filters。
                return self._apply_generator_filters(visitor, comprehension, cond, quantifier_op)

            # 定长展开：Seq 长度已确定时把量词改成逐元素 And/Or——
            # ForAll(k, 0<=k<N => P(k)) ≡ And(P(0..N-1))，Exists 同理变 Or（N>=1）。
            # 约束文本仍是 all()/any()，求解器只看到点对点子句。
            static_len = self.builder.get_static_length(iter_param_name) if iter_param_name else None
            if is_sequence and static_len:
                elements = [build_cond(target_obj[index]) for index in range(static_len)]
                kind = "all" if quantifier_op == z3.ForAll else "any"
                self.builder.record_unroll(iter_param_name, kind, static_len)
                logger.debug(f"[Unroll] {kind}() over '{iter_param_name}' unrolled to {static_len} elements")
                return z3.And(*elements) if quantifier_op == z3.ForAll else z3.Or(*elements)

            # 长度不可静态确定，只能保留量词；泄漏断言时同样先尝试纯表达式除法
            # （见 _convert_quantifier_body）。
            cond_expr = self._convert_quantifier_body(
                lambda: build_cond(placeholder), {placeholder.decl(), k.decl()},
                f"对 '{iter_param_name}' 的量词 {ast.unparse(condition_ast)[:160]}")
            actual_val = target_obj[k] if is_sequence else z3.Select(target_obj, k)
            final_cond = z3.substitute(cond_expr, (placeholder, actual_val))

            if quantifier_op == z3.ForAll:
                bounds = z3.And(k >= 0, k < z3.Length(target_obj)) if is_sequence else (k >= 0)
                return z3.ForAll([k], z3.Implies(bounds, final_cond))
            else:
                bounds = z3.And(k >= 0, k < z3.Length(target_obj)) if is_sequence else (k >= 0)
                return z3.Exists([k], z3.And(bounds, final_cond))
        except Exception as e:
            logger.error(f"[AST] Quantifier handling failed: {e}", exc_info=True)
            raise e

    def _handle_max_min_scalars(self, values, is_max):
        has_real = any(z3.is_real(v) or isinstance(v, float) for v in values)
        converted_values = []
        for v in values:
            if has_real:
                if z3.is_int(v):
                    converted_values.append(z3.ToReal(v))
                elif isinstance(v, int):
                    converted_values.append(z3.RealVal(v))
                elif isinstance(v, float):
                    converted_values.append(z3.RealVal(v))
                else:
                    converted_values.append(v)
            else:
                if isinstance(v, int):
                    converted_values.append(z3.IntVal(v))
                else:
                    converted_values.append(v)
        result = converted_values[0]
        for i in range(1, len(converted_values)):
            next_val = converted_values[i]
            if result.sort() != next_val.sort(): raise TypeError(f"Type mismatch in max/min")
            cond = result >= next_val if is_max else result <= next_val
            result = z3.If(cond, result, next_val)
        return result

    def _handle_max_min_seq(self, target, is_max):
        # 优化：如果是具体单值，直接返回。
        # 列表参数的 range_value 只是元素取值的静态种子，元素本身仍由求解模型
        # 决定（可能被其他约束改写），不能按单值折叠，否则 max/min 会算成种子值。
        spec = getattr(target, '_range_spec', None)
        if spec is not None and not isinstance(spec, (list, tuple)) \
                and not isinstance(target, ListVar):
            logger.info(f"[Optimize] max/min on fixed value tensor {target.name}: {spec}")
            if isinstance(spec, bool):
                return z3.BoolVal(spec)
            elif isinstance(spec, int):
                return z3.IntVal(spec)
            elif isinstance(spec, float):
                return z3.RealVal(spec)
            elif isinstance(spec, str):
                return z3.StringVal(spec)

        if isinstance(target, TensorVar):
            arr = target.range_value
        elif isinstance(target, TensorListVar):
            arr = target.range_value
        elif isinstance(target, ListVar):
            arr = target.z3_var
        else:
            raise TypeError("max/min requires Tensor, TensorList, or List")

        element_sort = target.get_element_sort()
        res_name = f"__{'max' if is_max else 'min'}_{target.name}_{self.builder.get_next_slice_id()}"
        result_var = z3.Const(res_name, element_sort)

        length = self._get_sequence_length_for_maxmin(target)
        k = z3.Int(f"k_{res_name}")
        bounds = z3.And(k >= 0, k < length)

        if isinstance(target, TensorVar):
            elem = z3.Select(arr, k)
        else:
            elem = arr[k]

        self.builder.solver.add(length > 0)
        self.builder.solver.add(z3.Exists([k], z3.And(bounds, result_var == elem)))
        if is_max:
            self.builder.solver.add(z3.ForAll([k], z3.Implies(bounds, elem <= result_var)))
        else:
            self.builder.solver.add(z3.ForAll([k], z3.Implies(bounds, elem >= result_var)))

        # 优化：如果是范围，添加边界提示
        if isinstance(spec, (list, tuple)) and len(spec) == 2:
            min_val, max_val = spec
            if is_max:
                self.builder.solver.add(result_var <= max_val)
                logger.info(f"[Optimize] Bound hint: max({target.name}) <= {max_val}")
            else:
                self.builder.solver.add(result_var >= min_val)
                logger.info(f"[Optimize] Bound hint: min({target.name}) >= {min_val}")

        return result_var

    def _get_sequence_length_for_maxmin(self, target):
        if isinstance(target, ListVar):
            return z3.Length(target.z3_var)
        elif isinstance(target, TensorListVar):
            _ = target.range_value
            rank = z3.Length(target.elem_shape)
            self.builder.solver.add(rank == 1)
            return target.elem_shape[0]
        elif isinstance(target, TensorVar):
            _ = target.range_value
            rank = z3.Length(target.shape)
            self.builder.solver.add(rank == 1)
            return target.shape[0]
        raise NotImplementedError(f"Cannot determine length for type {type(target).__name__}")

    def _handle_max_min_generator(self, generator_node, is_max):
        """``max/min(elt for i in R [if C])`` 取最值。

        与 ``sum`` 的生成器写法一样，只有迭代窗口能静态确定时才有确定语义：
        窗口由 ``_int_bounds`` 或静态长度表推出，逐项展开后按 ``If`` 链折叠；
        推不出或超展开上限时保持抛错（宁可不支持，不猜界）。
        """
        comprehensions = generator_node.generators
        if len(comprehensions) > 1:
            raise NotImplementedError(
                f"max/min with multiple for clauses is not supported: {ast.unparse(generator_node)[:200]}")
        comprehension = comprehensions[0]
        if getattr(comprehension, "is_async", 0):
            raise NotImplementedError("max/min over async comprehension is not supported")
        if (isinstance(comprehension.iter, ast.Call)
                and isinstance(comprehension.iter.func, ast.Name)
                and comprehension.iter.func.id == 'range'):
            return self._handle_max_min_range(comprehension, generator_node.elt, is_max)
        return self._handle_max_min_sequence(comprehension, generator_node.elt, is_max)

    def _maxmin_whole_list_var(self, comprehension, elt_node):
        """识别 ``p.range_value[i] for i in range(len(p))`` 这类整列表最值。

        元素逐个取满 ``p`` 的全部元素、且没有 ``if`` 过滤时，生成器写法与
        ``max(p.range_value)`` 完全等价，直接复用整列表的量词编码即可；
        列表长度是否静态已知都不影响。其它形态返回 None，交给逐项展开路径。
        """
        if comprehension.ifs:
            return None
        loop_var = getattr(comprehension.target, 'id', None)
        if not loop_var:
            return None
        range_call = comprehension.iter
        if not (isinstance(range_call, ast.Call)
                and isinstance(range_call.func, ast.Name)
                and range_call.func.id == 'range'):
            return None
        rargs = range_call.args
        if len(rargs) == 2:
            start = rargs[0]
            if not (isinstance(start, ast.Constant) and start.value == 0):
                return None
            stop = rargs[1]
        elif len(rargs) == 1:
            stop = rargs[0]
        else:
            return None
        if not (isinstance(stop, ast.Call)
                and isinstance(stop.func, ast.Name) and stop.func.id == 'len'
                and len(stop.args) == 1 and isinstance(stop.args[0], ast.Name)):
            return None
        param_name = stop.args[0].id
        if not isinstance(elt_node, ast.Subscript) \
                or not (isinstance(elt_node.slice, ast.Name)
                        and elt_node.slice.id == loop_var):
            return None
        base = elt_node.value
        if isinstance(base, ast.Attribute) and base.attr == 'range_value':
            base = base.value
        if not (isinstance(base, ast.Name) and base.id == param_name):
            return None
        var = self.builder.get_var(param_name)
        return var if isinstance(var, ListVar) else None

    def _handle_max_min_range(self, comprehension, elt_node, is_max):
        """``max/min(f(i) for i in range(...))``：按静态窗口逐下标展开后折叠。"""
        range_call = comprehension.iter
        if len(range_call.args) not in (1, 2, 3):
            raise ValueError("range() expects 1-3 arguments")
        args = [self.visit(arg) for arg in range_call.args]
        if any(arg is None for arg in args):
            raise ValueError("range() argument failed")

        if len(args) == 1:
            start, stop, step = z3.IntVal(0), args[0], z3.IntVal(1)
        elif len(args) == 2:
            start, stop, step = args[0], args[1], z3.IntVal(1)
        else:
            start, stop, step = args
        if not (z3.is_int_value(step) and step.as_long() == 1):
            raise NotImplementedError(f"max/min over range() with step {step} is not supported")

        start_bounds = self._int_bounds(start)
        stop_bounds = self._int_bounds(stop)
        unroll_limit = self.builder.unroll_limit
        too_wide = start_bounds and stop_bounds and stop_bounds[1] - start_bounds[0] > unroll_limit
        if not start_bounds or not stop_bounds or too_wide:
            # 窗口确定不了（常见于列表长度只由求解决定）时，整列表遍历没有逐项展开的必要：
            # `p.range_value[i] for i in range(len(p))` 与 `max(p.range_value)` 同义，
            # 直接复用整列表的量词编码。其它形态保持 fail-closed。
            whole_list_var = self._maxmin_whole_list_var(comprehension, elt_node)
            if whole_list_var is not None:
                return self._handle_max_min_seq(whole_list_var, is_max)
        if not start_bounds or not stop_bounds:
            raise NotImplementedError(
                f"max/min over range() requires statically known bounds: {ast.unparse(range_call)[:200]}")
        lo, hi = start_bounds[0], stop_bounds[1]
        if too_wide:
            raise NotImplementedError(
                f"max/min unroll width {hi - lo} exceeds limit {unroll_limit}: {ast.unparse(range_call)[:200]}")

        # 窗口可能由标量参数的声明区间推出：断言进去，保证展开覆盖所有可达下标。
        for bound_expr in (start, stop):
            for name, bounds, assertion in self._param_domain_assertions(bound_expr):
                self.builder.assert_param_domain(name, bounds, assertion)

        terms = []
        for value in range(lo, hi):
            body = self._maxmin_element(comprehension, elt_node, z3.IntVal(value), is_max)
            guard = z3.And(z3.IntVal(value) >= start, z3.IntVal(value) < stop)
            terms.append(z3.If(guard, body, self._extreme_like(body, is_max)))
        self.builder.record_unroll("range", "max" if is_max else "min", len(terms))
        if not terms:
            raise ValueError("max/min() over empty window")
        return self._handle_max_min_scalars(terms, is_max)

    def _handle_max_min_sequence(self, comprehension, elt_node, is_max):
        """``max/min(f(v) for v in p.range_value)``：按静态长度逐元素展开后折叠。"""
        iter_param_name = self._iter_param_name(comprehension.iter)
        iter_target = self.visit(comprehension.iter)
        if iter_target is None:
            raise ValueError("max/min() iter target is None")

        if hasattr(iter_target, 'get_element_sort'):
            if isinstance(iter_target, TensorVar):
                target_obj = iter_target.range_value
                is_sequence = False
            else:
                target_obj = iter_target.get_z3_expr()
                is_sequence = True
        elif z3.is_seq(iter_target):
            target_obj = iter_target
            is_sequence = True
        elif z3.is_array(iter_target):
            target_obj = iter_target
            is_sequence = False
        else:
            raise TypeError(f"Cannot iterate over type: {type(iter_target).__name__}")

        static_len = self.builder.get_static_length(iter_param_name) if iter_param_name else None
        if not static_len:
            raise NotImplementedError(
                f"max/min() over '{ast.unparse(comprehension.iter)[:200]}' requires a statically known length")

        terms = []
        for index in range(static_len):
            element = target_obj[index] if is_sequence else z3.Select(target_obj, index)
            body = self._maxmin_element(comprehension, elt_node, element, is_max)
            if is_sequence:
                # 静态长度可能是上界：超出实际长度的下标不参与折叠。
                guard = z3.IntVal(index) < z3.Length(target_obj)
                body = z3.If(guard, body, self._extreme_like(body, is_max))
            terms.append(body)
        self.builder.record_unroll(iter_param_name, "max" if is_max else "min", static_len)
        return self._handle_max_min_scalars(terms, is_max)

    def _maxmin_element(self, comprehension, elt_node, loop_value, is_max):
        """把循环变量替换成具体值得到单项表达式；尾部 ``if`` 过滤写成单位元分支。"""
        loop_var_name = comprehension.target.id

        class TempVisitor(ASTtoZ3Converter):
            def __init__(self, builder, vn, ph):
                super().__init__(builder)
                self.vn, self.ph = vn, ph

            def visit_Name(self, node):
                if node.id == self.vn:
                    return self.ph
                return super().visit_Name(node)

        visitor = TempVisitor(self.builder, loop_var_name, loop_value)
        body = visitor.visit(elt_node)
        if body is None:
            raise ValueError("max/min() element expression failed")
        if isinstance(body, bool):
            raise NotImplementedError(
                f"max/min over non-numeric element is not supported: {ast.unparse(elt_node)[:200]}")
        if isinstance(body, int):
            body = z3.IntVal(body)
        elif isinstance(body, float):
            body = z3.RealVal(body)
        if not z3.is_expr(body) or not z3.is_arith(body):
            raise NotImplementedError(
                f"max/min over non-numeric element is not supported: {ast.unparse(elt_node)[:200]}")
        filters = getattr(comprehension, "ifs", None)
        if filters:
            guard = z3.And(*[visitor.visit(item) for item in filters])
            body = z3.If(guard, body, self._extreme_like(body, is_max))
        return body

    @staticmethod
    def _extreme_like(expr, is_max):
        """与 expr 同 sort 的折叠单位元：取 max 用下界，取 min 用上界。"""
        if z3.is_real(expr):
            return z3.RealVal(-(10 ** 308)) if is_max else z3.RealVal(10 ** 308)
        if z3.is_int(expr):
            return z3.IntVal(-(2 ** 63)) if is_max else z3.IntVal(2 ** 63 - 1)
        raise NotImplementedError(
            f"max/min over unsupported element sort: {expr.sort()}")

    def _handle_sum(self, node, func_name):
        if len(node.args) == 0:
            raise ValueError("sum() requires at least 1 argument")

        if len(node.args) == 1 and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp)):
            return self._handle_sum_generator(node.args[0])

        if len(node.args) == 1 and isinstance(node.args[0], ast.Name):
            var = self.builder.get_var(node.args[0].id)
            if isinstance(var, TensorVar):
                return self._sum_tensor_elements(var)
            if isinstance(var, TensorListVar):
                return self._sum_tensor_elements(var)
            if isinstance(var, ListVar):
                return self._sum_z3_sequence(var.z3_var, var.get_element_sort())


        if len(node.args) == 1 and isinstance(node.args[0], ast.Attribute) \
                and node.args[0].attr == 'range_value' \
                and isinstance(node.args[0].value, ast.Name):
            var = self.builder.get_var(node.args[0].value.id)
            if isinstance(var, TensorVar):
                return self._sum_tensor_elements(var)
            if isinstance(var, TensorListVar):
                return self._sum_tensor_elements(var)
            if isinstance(var, ListVar):
                return self._sum_z3_sequence(var.z3_var, var.get_element_sort())

        args = [self.visit(arg) for arg in node.args]
        if any(a is None for a in args):
            raise ValueError("sum() argument failed")

        if len(node.args) == 1 and isinstance(node.args[0], ast.Attribute) \
                and node.args[0].attr == 'range_value' \
                and isinstance(node.args[0].value, ast.Name):
            var = self.builder.get_var(node.args[0].value.id)
            if isinstance(var, TensorVar):
                return self._sum_tensor_elements(var)
            if isinstance(var, TensorListVar):
                return self._sum_tensor_elements(var)
            if isinstance(var, ListVar):
                return self._sum_z3_sequence(var.z3_var, var.get_element_sort())

        return self._sum_scalars(args)

    def _sum_z3_sequence(self, seq, element_sort=None):
        if element_sort is None:
            element_sort = z3.IntSort()

        seq_sort = seq.sort()
        func_name = f"__sum_seq_{_next_rec_fn_id()}"

        def _body(fn, seq_var):
            if element_sort == z3.IntSort():
                zero = z3.IntVal(0)
            elif element_sort == z3.RealSort():
                zero = z3.RealVal(0)
            else:
                zero = z3.IntVal(0)
            return z3.If(
                z3.Length(seq_var) == 0,
                zero,
                seq_var[0] + fn(z3.SubSeq(seq_var, 1, z3.Length(seq_var) - 1)))

        SumSeq = _register_rec_fn(func_name, seq_sort, element_sort, _body)
        return SumSeq(seq)

    def _prod_z3_sequence(self, seq):
        # 秩有界 If 展开替代 Z3 递归函数（递归函数求解慢、且同名 RecAddDefinition
        # 在全局 ctx 重复注册抛异常致约束被静默丢弃）。因子数优先取求解器已硬断言的
        # 维度个数上界 builder.static_rank_max（四档口径见
        # param_constraint_utils._static_rank_max_for_unroll：文档 dimensions /
        # 约束 len(p.shape)<=N / 兜底 8，文档给出更高上界如 0～25 维时按 25 展开），
        # 读取不到再兜底 _PROD_RANK_FALLBACK。逐维连乘，Length<=i 的维度贡献
        # 因子 1；空序列（Length==0）结果恒为 1。
        rank_max = (self.builder.get_rank_max(seq.decl().name())
                    if z3.is_const(seq) else None)
        bound = rank_max if rank_max else _PROD_RANK_FALLBACK
        result = z3.IntVal(1)
        for i in range(bound):
            result = z3.If(z3.Length(seq) > i, seq[i], 1) * result
        return result

    def _sum_tensor_elements(self, tensor_var):
        arr = tensor_var.range_value
        element_sort = tensor_var.get_element_sort()

        func_name = f"__sum_tensor_{tensor_var.name}_{_next_rec_fn_id()}"

        array_sort = z3.ArraySort(z3.IntSort(), element_sort)

        SumArr = z3.RecFunction(func_name, array_sort, z3.IntSort(), z3.IntSort(), element_sort)
        arr_var = z3.Const(f"{func_name}_arr", array_sort)
        start_var = z3.Int(f"{func_name}_start")
        end_var = z3.Int(f"{func_name}_end")

        if element_sort == z3.IntSort():
            zero = z3.IntVal(0)
        elif element_sort == z3.RealSort():
            zero = z3.RealVal(0)
        else:
            zero = z3.IntVal(0)

        z3.RecAddDefinition(SumArr, [arr_var, start_var, end_var],
            z3.If(start_var >= end_var,
                   zero,
                   z3.Select(arr_var, start_var) + SumArr(arr_var, start_var + 1, end_var)))

        shape = tensor_var.shape if isinstance(tensor_var, TensorVar) else tensor_var.elem_shape
        rank = z3.Length(shape)
        self.builder.solver.add(rank == 1)
        n_elements = shape[0]
        return SumArr(arr, z3.IntVal(0), n_elements)

    def _sum_scalars(self, values):
        result = values[0]
        for v in values[1:]:
            result, v = self._promote_numeric_types(result, v)
            result = result + v
        return result

    def _handle_sum_generator(self, generator_node):
        """``sum(elt for i in R [if C])`` / ``sum([elt for i in R [if C]])`` 求和。

        只有在迭代窗口能静态确定时才有确定语义：``range()`` 的界由 ``_int_bounds``
        推出，序列取静态长度表。推不出或超展开上限时保持抛错（宁可不支持，不猜界）。
        """
        comprehensions = generator_node.generators
        if len(comprehensions) > 1:
            raise NotImplementedError(
                f"sum() with multiple for clauses is not supported: {ast.unparse(generator_node)[:200]}")
        comprehension = comprehensions[0]
        if getattr(comprehension, "is_async", 0):
            raise NotImplementedError("sum() over async comprehension is not supported")
        if (isinstance(comprehension.iter, ast.Call)
                and isinstance(comprehension.iter.func, ast.Name)
                and comprehension.iter.func.id == 'range'):
            return self._handle_sum_range(comprehension, generator_node.elt)
        return self._handle_sum_sequence(comprehension, generator_node.elt)

    def _handle_sum_range(self, comprehension, elt_node):
        """``sum(f(i) for i in range(...))``：按静态窗口逐下标展开后相加。"""
        range_call = comprehension.iter
        if len(range_call.args) not in (1, 2, 3):
            raise ValueError("range() expects 1-3 arguments")
        args = [self.visit(arg) for arg in range_call.args]
        if any(arg is None for arg in args):
            raise ValueError("range() argument failed")

        if len(args) == 1:
            start, stop, step = z3.IntVal(0), args[0], z3.IntVal(1)
        elif len(args) == 2:
            start, stop, step = args[0], args[1], z3.IntVal(1)
        else:
            start, stop, step = args
        if not (z3.is_int_value(step) and step.as_long() == 1):
            raise NotImplementedError(f"sum() over range() with step {step} is not supported")

        start_bounds = self._int_bounds(start)
        stop_bounds = self._int_bounds(stop)
        if not start_bounds or not stop_bounds:
            raise NotImplementedError(
                f"sum() over range() requires statically known bounds: {ast.unparse(range_call)[:200]}")
        lo, hi = start_bounds[0], stop_bounds[1]
        unroll_limit = self.builder.unroll_limit
        if hi - lo > unroll_limit:
            raise NotImplementedError(
                f"sum() unroll width {hi - lo} exceeds limit {unroll_limit}: {ast.unparse(range_call)[:200]}")

        # 窗口可能由标量参数的声明区间推出：断言进去，保证展开覆盖所有可达下标。
        for bound_expr in (start, stop):
            for name, bounds, assertion in self._param_domain_assertions(bound_expr):
                self.builder.assert_param_domain(name, bounds, assertion)

        terms = []
        for value in range(lo, hi):
            body = self._summand(comprehension, elt_node, z3.IntVal(value))
            guard = z3.And(z3.IntVal(value) >= start, z3.IntVal(value) < stop)
            terms.append(z3.If(guard, body, self._zero_like(body)))
        self.builder.record_unroll("range", "sum", len(terms))
        return self._sum_scalars(terms) if terms else z3.IntVal(0)

    def _handle_sum_sequence(self, comprehension, elt_node):
        """``sum(f(v) for v in p.range_value)``：按静态长度逐元素展开后相加。"""
        iter_param_name = self._iter_param_name(comprehension.iter)
        iter_target = self.visit(comprehension.iter)
        if iter_target is None:
            raise ValueError("sum() iter target is None")

        if hasattr(iter_target, 'get_element_sort'):
            if isinstance(iter_target, TensorVar):
                target_obj = iter_target.range_value
                is_sequence = False
            else:
                target_obj = iter_target.get_z3_expr()
                is_sequence = True
        elif z3.is_seq(iter_target):
            target_obj = iter_target
            is_sequence = True
        elif z3.is_array(iter_target):
            target_obj = iter_target
            is_sequence = False
        else:
            raise TypeError(f"Cannot iterate over type: {type(iter_target).__name__}")

        static_len = self.builder.get_static_length(iter_param_name) if iter_param_name else None
        if not static_len:
            raise NotImplementedError(
                f"sum() over '{ast.unparse(comprehension.iter)[:200]}' requires a statically known length")

        terms = []
        for index in range(static_len):
            element = target_obj[index] if is_sequence else z3.Select(target_obj, index)
            terms.append(self._summand(comprehension, elt_node, element))
        self.builder.record_unroll(iter_param_name, "sum", static_len)
        return self._sum_scalars(terms)

    def _summand(self, comprehension, elt_node, loop_value):
        """把循环变量替换成具体值，得到单项表达式；尾部 ``if`` 过滤写成 ``If(C, elt, 0)``。"""
        loop_var_name = comprehension.target.id

        class TempVisitor(ASTtoZ3Converter):
            def __init__(self, builder, vn, ph):
                super().__init__(builder)
                self.vn, self.ph = vn, ph

            def visit_Name(self, node):
                if node.id == self.vn:
                    return self.ph
                return super().visit_Name(node)

        visitor = TempVisitor(self.builder, loop_var_name, loop_value)
        body = visitor.visit(elt_node)
        if body is None:
            raise ValueError("sum() element expression failed")
        if isinstance(body, bool):
            raise NotImplementedError(
                f"sum() over non-numeric element is not supported: {ast.unparse(elt_node)[:200]}")
        if isinstance(body, int):
            # visit_Constant 对字面量返回裸 Python 值：纯常量被求和项（如 sum(1 for ...)
            # 的计数写法）包回 z3 数值，不再误判为"非数字"。
            body = z3.IntVal(body)
        elif isinstance(body, float):
            body = z3.RealVal(body)
        if not z3.is_expr(body) or not z3.is_arith(body):
            raise NotImplementedError(
                f"sum() over non-numeric element is not supported: {ast.unparse(elt_node)[:200]}")
        filters = getattr(comprehension, "ifs", None)
        if filters:
            guard = z3.And(*[visitor.visit(item) for item in filters])
            body = z3.If(guard, body, self._zero_like(body))
        return body

    @staticmethod
    def _zero_like(expr):
        """与 expr 同 sort 的零值，用于 If 分支和空窗口。"""
        return z3.RealVal(0) if z3.is_real(expr) else z3.IntVal(0)
