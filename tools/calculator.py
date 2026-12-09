"""
MARK-3 Calculator Tool
======================
Safe arithmetic evaluation using Python's `ast` module — never `eval()`.
Only numbers, + - * / % ** //, parentheses, unary signs and a small set of
math functions are allowed. Anything else is rejected.
"""

from __future__ import annotations

import ast
import math
import operator

from tools.registry import ToolRegistry

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "pi": math.pi,
    "e": math.e,
}

_MAX_EXPRESSION_LENGTH = 500


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric literals are allowed.")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        return _FUNCS[node.func.id](*[_evaluate(arg) for arg in node.args])
    if isinstance(node, ast.Name) and node.id in _FUNCS:
        return _FUNCS[node.id]
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> dict:
    """Evaluate a mathematical expression safely and return the result."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must be a non-empty string.")
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("Expression is too long.")

    tree = ast.parse(expression, mode="eval")
    result = _evaluate(tree)
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return {"expression": expression, "result": result}


def register_calculator(registry: ToolRegistry) -> None:
    registry.register(
        name="calculate",
        description=(
            "Evaluate a mathematical expression. Supports + - * / % ** //, "
            "parentheses, and functions: sqrt, sin, cos, tan, log, exp, abs, round."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate, e.g. '(45 * 12) + 7'.",
                }
            },
            "required": ["expression"],
        },
        func=calculate,
    )
