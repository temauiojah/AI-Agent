"""Tools the agent can call."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass

_MAX_EXPRESSION_LENGTH = 200
_MAX_ABS_EXPONENT = 32
_ALLOWED_CHARS = set("0123456789.+-*/%() \t")
_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


@dataclass(frozen=True)
class Tool:
    """A single operation the agent can run."""

    name: str
    description: str
    func: Callable[[str], str]

    def run(self, argument: str) -> str:
        """Run the tool and return its text result."""
        return self.func(argument)


def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression.

    Only numbers and arithmetic operators are allowed. Names, calls, and
    other Python syntax are rejected.
    """
    value = _evaluate(parse_expression(expression))
    return _format_number(value)


def calculator_tool() -> Tool:
    """Return the built-in calculator tool."""
    return Tool(
        name="calculator",
        description="Evaluate a basic arithmetic expression. Example: (2 + 3) * 4",
        func=calculate,
    )


def parse_expression(expression: str) -> ast.Expression:
    """Parse an arithmetic expression, or raise ValueError."""
    text = expression.strip()
    if not text:
        raise ValueError("empty expression")
    if len(text) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("expression too long")
    if any(char not in _ALLOWED_CHARS for char in text):
        raise ValueError("unsupported expression")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc
    if not isinstance(tree, ast.Expression):
        raise ValueError("invalid expression")
    return tree


def _evaluate(node: ast.AST) -> float:
    """Evaluate an arithmetic AST. Any other node is rejected."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise ValueError("unsupported expression")
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return _power(_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        try:
            value = _BIN_OPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ValueError("division by zero") from exc
        return float(value)
    raise ValueError("unsupported expression")


def _power(base: float, exponent: float) -> float:
    if abs(exponent) > _MAX_ABS_EXPONENT:
        raise ValueError("exponent too large")
    try:
        value = base**exponent
    except OverflowError as exc:
        raise ValueError("result too large") from exc
    except ZeroDivisionError as exc:
        raise ValueError("division by zero") from exc
    if isinstance(value, complex):
        raise ValueError("result is not a real number")
    return float(value)


def _format_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("result is not a finite number")
    if value.is_integer() and abs(value) < 10**15:
        return str(int(value))
    return f"{value:.10g}"
