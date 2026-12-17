"""
Sub-Expression Remover.

Module:
    M2 Constraint AST Adapter (standalone utility)

Version:
    V1.0

Responsibility:
    移除约束表达式中引用不存在参数的子表达式。

独立接口，不与现有编译管线混用：

    输入：原始表达式字符串 + 已存在参数集合
    输出：移除不存在参数相关子表达式后的字符串

    from agent.generators.operator_param_combine.combination_result_generator.constraint.remover import (
        remove_missing_param_exprs,
    )

    expr = (
        "(x.dtype == 'fp32' and weight.dtype == 'fp32' and biasOptional.dtype == 'fp32' "
        "and groupListOptional.dtype == 'int64' and out.dtype == 'fp32') "
        "or (x.dtype == 'fp16' and weight.dtype == 'fp16' and biasOptional.dtype == 'fp16' "
        "and groupListOptional.dtype == 'int64' and out.dtype == 'fp16')"
    )

    existing = {"x", "weight", "groupListOptional", "out"}   # biasOptional 不存在

    result = remove_missing_param_exprs(expr, existing)
    # result 为不含 biasOptional 的表达式字符串

语义规则:
    - 空结果（所有子式都被移除）          -> And 删空为 True，Or 删空为 False
    - ``param is None``（参数存在）       -> False
    - ``param is None``（参数缺失）       -> True
    - ``param is not None``（参数存在）   -> True
    - ``param is not None``（参数缺失）   -> False
    - 其他引用缺失参数的子表达式           -> True（空泛满足）
"""

import ast

from agent.generators.common_utils.expression_analysis import ExpressionPreprocessor
from agent.generators.operator_param_combine.combination_result_generator.constraint.dependency import \
    DependencyAnalyzer


def _params_of(node: ast.AST) -> set[str]:
    """提取子树引用的参数名集合（复用 DependencyAnalyzer）。"""
    analyzer = DependencyAnalyzer()
    deps = analyzer.analyze(node)
    return {d.split(".")[0] for d in deps}


class _SubExprRemover(ast.NodeTransformer):
    """移除引用不存在参数的子表达式，并做布尔化简。"""

    def __init__(self, existing_params: frozenset) -> None:
        self.existing_params = existing_params

    def _references_missing(self, node: ast.AST) -> bool:
        params = _params_of(node)
        return any(p not in self.existing_params for p in params)

    def visit_Compare(self, node: ast.Compare):
        # 存在性检查（is None / is not None）统一按 existing_params 判定，
        # 不区分参数是否存在。
        if len(node.ops) == 1:
            op = node.ops[0]
            comp = node.comparators[0]
            if isinstance(comp, ast.Constant) and comp.value is None:
                if isinstance(op, ast.Is) or isinstance(op, ast.IsNot):
                    param_exists = not self._references_missing(node.left)
                    if isinstance(op, ast.Is):
                        # param is None: 存在 → False，缺失 → True
                        return ast.copy_location(ast.Constant(value=not param_exists), node)
                    # param is not None: 存在 → True，缺失 → False
                    return ast.copy_location(ast.Constant(value=param_exists), node)

        # 非存在性检查：参数缺失 → True（空泛满足），存在 → 原样保留
        if not self._references_missing(node):
            return node
        return ast.copy_location(ast.Constant(value=True), node)

    def visit_BoolOp(self, node: ast.BoolOp):
        self.generic_visit(node)
        values = node.values

        if isinstance(node.op, ast.And):
            if any(isinstance(v, ast.Constant) and v.value is False for v in values):
                return ast.copy_location(ast.Constant(value=False), node)
            values = [
                v for v in values
                if not (isinstance(v, ast.Constant) and v.value is True)
            ]
        else:  # Or
            if any(isinstance(v, ast.Constant) and v.value is True for v in values):
                return ast.copy_location(ast.Constant(value=True), node)
            values = [
                v for v in values
                if not (isinstance(v, ast.Constant) and v.value is False)
            ]

        if not values:
            identity = isinstance(node.op, ast.And)
            return ast.copy_location(ast.Constant(value=identity), node)
        if len(values) == 1:
            return values[0]

        node.values = values
        return node

    def _simplify_static(self, node):
        """三值化简 + 残差：返回 ``(verdict, residual)``。

        verdict 为 True/False 表示测试式可完全判定；为 None 时 residual
        是去掉恒真/恒假子式后的剩余测试式。只有存在性比较（按
        existing_params）与 And/Or/Not 常量折叠能判定，其余节点原样保留。

        保留残差是为了区分“缺失参数只出现在已被短路掉的死分支里”与
        “缺失参数仍决定结果”：前者不应把整条 IfExp 折成 True（例如
        `(A) if (p is None and opt is not None) or (p is not None and p.x==1) else B`
        在 p 存在、opt 缺失时，第一支已恒假，opt 缺失不应丢弃第二支）。
        """
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = node.ops[0]
            comp = node.comparators[0]
            if isinstance(comp, ast.Constant) and comp.value is None \
                    and isinstance(op, (ast.Is, ast.IsNot)):
                exists = not self._references_missing(node.left)
                verdict = exists if isinstance(op, ast.IsNot) else not exists
                return verdict, None
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return node.value, None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            verdict, residual = self._simplify_static(node.operand)
            if verdict is not None:
                return not verdict, None
            return None, ast.copy_location(
                ast.UnaryOp(op=ast.Not(), operand=residual), node)
        if isinstance(node, ast.BoolOp) \
                and isinstance(node.op, (ast.And, ast.Or)):
            is_and = isinstance(node.op, ast.And)
            residuals = []
            for value in node.values:
                verdict, residual = self._simplify_static(value)
                if is_and:
                    if verdict is False:
                        return False, None
                    if verdict is True:
                        continue
                else:
                    if verdict is True:
                        return True, None
                    if verdict is False:
                        continue
                residuals.append(residual)
            if not residuals:
                return is_and, None
            if len(residuals) == 1:
                return None, residuals[0]
            return None, ast.copy_location(
                ast.BoolOp(op=node.op, values=residuals), node)
        return None, node

    def visit_IfExp(self, node: ast.IfExp):
        # 旧实现“测试式引用缺失参数就直接返回 body”会取错分支：
        # `A if p is not None else B` 在 p 缺失时应取 B，旧代码取 A，
        # 常把整条约束折成字面量 False（该组合行必然 unsat，整轮 0 用例）。
        # 新规则：
        # 1) 测试式先做三值化简（含 And/Or 短路），能定死就直接取分支；
        # 2) 只在“剩余测试式”仍引用缺失参数取值时才整条折成 True
        #    （空泛满足，同本模块既有约定）——死分支里的缺失引用不再误伤；
        # 3) 无缺失引用 → 保留 IfExp，分支各自化简。
        verdict, residual = self._simplify_static(node.test)
        if verdict is True:
            return self.visit(node.body)
        if verdict is False:
            return self.visit(node.orelse)
        if self._references_missing(residual):
            return ast.copy_location(ast.Constant(value=True), node)
        node.test = self.visit(residual)
        node.body = self.visit(node.body)
        node.orelse = self.visit(node.orelse)
        return node

    def visit_Call(self, node: ast.Call):
        if self._references_missing(node):
            return ast.copy_location(ast.Constant(value=True), node)
        self.generic_visit(node)
        return node

    def visit_GeneratorExp(self, node: ast.GeneratorExp):
        if self._references_missing(node):
            return ast.copy_location(ast.Constant(value=True), node)
        return node


def remove_missing_param_exprs(expression: str, existing_params: set[str],
                               param_names=None) -> str:
    """
    移除约束表达式中引用不存在参数的子表达式。

    Args:
        expression:
            原始约束表达式字符串。
        existing_params:
            已存在的参数名集合。
        param_names:
            全部参数名清单（用于兼容 Python 关键字参数名，如 from）。
            缺省时退回 existing_params。

    Returns:
        移除不存在参数相关子表达式后的字符串。
    """
    if expression is None or expression.strip() == "" or existing_params is None:
        return expression
    tree = ExpressionPreprocessor.parse_expression(
        expression, param_names if param_names is not None else existing_params)
    remover = _SubExprRemover(frozenset(existing_params))
    new_tree = remover.visit(tree)
    return ast.unparse(new_tree)
