"""Declarative AST rule checker for code grading."""

import ast
from typing import Any


def _extract_call_names(func: ast.AST) -> set[str]:
    """Return candidate call names (simple and dotted) for an ast.Call target."""
    if isinstance(func, ast.Name):
        return {func.id}
    if isinstance(func, ast.Attribute):
        names = {func.attr}
        parts = [func.attr]
        cur = func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            names.add(".".join(reversed(parts)))
        return names
    return set()


def check_ast_rules(source: str, rules: dict[str, Any] | None) -> dict[str, Any]:
    """Evaluate declarative AST rules against Python source code."""
    if not rules:
        return {"passed": True, "violations": []}

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        line_prefix = f"Line {exc.lineno}: " if exc.lineno is not None else ""
        return {
            "passed": False,
            "violations": [f"{line_prefix}SyntaxError: {exc.msg}"],
        }

    node_lines: dict[str, list[int]] = {}
    calls: list[tuple[set[str], int, set[str]]] = []
    operators: list[tuple[str, int]] = []

    for node in ast.walk(tree):
        node_name = type(node).__name__
        lineno = getattr(node, "lineno", 0)
        node_lines.setdefault(node_name, []).append(lineno)

        if isinstance(node, ast.Call):
            names = _extract_call_names(node.func)
            kwargs = {kw.arg for kw in node.keywords if kw.arg is not None}
            calls.append((names, node.lineno, kwargs))
        elif isinstance(node, (ast.BinOp, ast.AugAssign, ast.UnaryOp, ast.BoolOp)):
            operators.append((type(node.op).__name__, node.lineno))
        elif isinstance(node, ast.Compare):
            for op in node.ops:
                operators.append((type(op).__name__, node.lineno))

    violations: list[str] = []

    for node_name in rules.get("require_nodes") or []:
        if node_name not in node_lines:
            violations.append(f"Missing required AST node '{node_name}'")

    for node_name in rules.get("forbid_nodes") or []:
        for lineno in sorted(node_lines.get(node_name, [])):
            prefix = f"Line {lineno}: " if lineno else ""
            violations.append(f"{prefix}forbidden AST node '{node_name}' used")

    for call_name in rules.get("require_calls") or []:
        if not any(call_name in names for names, _, _ in calls):
            violations.append(f"Missing required call '{call_name}'")

    for call_name in rules.get("forbid_calls") or []:
        for names, lineno, _ in sorted(calls, key=lambda item: item[1]):
            if call_name in names:
                violations.append(f"Line {lineno}: forbidden call '{call_name}' used")

    for op_name in rules.get("require_operators") or []:
        if not any(op == op_name for op, _ in operators):
            violations.append(f"Missing required operator '{op_name}'")

    for op_name in rules.get("forbid_operators") or []:
        for op, lineno in sorted(operators, key=lambda item: item[1]):
            if op == op_name:
                violations.append(f"Line {lineno}: forbidden operator '{op_name}' used")

    for kw_rule in rules.get("require_keyword_args") or []:
        target_call = kw_rule["call"]
        required_kwarg = kw_rule["kwarg"]
        for names, lineno, kwargs in sorted(calls, key=lambda item: item[1]):
            if target_call in names and required_kwarg not in kwargs:
                violations.append(
                    f"Line {lineno}: call '{target_call}' missing required keyword argument '{required_kwarg}'"
                )

    return {"passed": len(violations) == 0, "violations": violations}
