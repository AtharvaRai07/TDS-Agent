from __future__ import annotations

import ast
import hashlib
import operator
from typing import Any


class SafeMathError(ValueError):
    pass


_ALLOWED_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calculate(expression: str) -> int | float:
    """Evaluate a tiny arithmetic language. This does not execute Python code."""
    if not expression or len(expression) > 250:
        raise SafeMathError("Expression is empty or too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise SafeMathError("Invalid arithmetic expression") from exc

    def visit(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise SafeMathError("Exponent too large")
            value = _ALLOWED_BINARY[type(node.op)](left, right)
            if isinstance(value, complex) or abs(value) > 1e100:
                raise SafeMathError("Result outside allowed range")
            return value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            return _ALLOWED_UNARY[type(node.op)](visit(node.operand))
        raise SafeMathError(f"Unsupported expression element: {type(node).__name__}")

    try:
        return visit(tree)
    except ZeroDivisionError as exc:
        raise SafeMathError("Division by zero") from exc


def git_object_hash(content: str, object_type: str = "blob") -> str:
    """Compute the standard Git SHA-1 object ID for explicitly provided content."""
    if object_type not in {"blob", "tree", "commit", "tag"}:
        raise ValueError("Unsupported Git object type")
    payload = content.encode("utf-8")
    header = f"{object_type} {len(payload)}\0".encode("ascii")
    return hashlib.sha1(header + payload).hexdigest()


def execute_declared_tool(tool_name: str, tool_input: str, object_type: str = "blob") -> dict[str, Any]:
    """Run only fixed, allow-listed operations selected by the classifier."""
    if tool_name == "calculator":
        return {"ok": True, "tool": tool_name, "result": safe_calculate(tool_input)}
    if tool_name == "git_blob_hash":
        return {"ok": True, "tool": tool_name, "result": git_object_hash(tool_input, object_type)}
    if tool_name in {"", "none", None}:
        return {"ok": True, "tool": "none", "result": None}
    return {"ok": False, "tool": str(tool_name), "error": "Tool is not allow-listed"}
