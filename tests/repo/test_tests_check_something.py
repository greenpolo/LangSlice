"""Every test checks something that could be wrong: it asserts, expects an error or warning, or
calls a helper of the tests that does, and not only that a value exists or has a type. Ruff's
B017 and PT011 hold the rest (any exception, a refusal without ``match``)."""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
CHECKERS = {"raises", "warns"}


def called(node: ast.AST) -> set[str]:
    return {
        call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", "")
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
    }


def only_presence(check: ast.Assert) -> bool:
    test = check.test
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        right = test.comparators[0]
        return isinstance(test.ops[0], ast.IsNot) and isinstance(right, ast.Constant)
    return isinstance(test, ast.Call) and getattr(test.func, "id", "") == "isinstance"


def test_every_test_checks_something_that_could_be_wrong() -> None:
    functions = [
        (path, node)
        for path in sorted(TESTS.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef)
    ]
    asserts = {
        id(node): [a for a in ast.walk(node) if isinstance(a, ast.Assert)] for _, node in functions
    }
    checking = set(CHECKERS)
    helpers = [node for _, node in functions if not node.name.startswith("test_")]
    while more := {
        node.name
        for node in helpers
        if node.name not in checking and (asserts[id(node)] or called(node) & checking)
    }:
        checking |= more
    found = [
        f"{path.relative_to(TESTS).as_posix()}::{node.name}"
        for path, node in functions
        if node.name.startswith("test_")
        and not called(node) & checking
        and (not asserts[id(node)] or all(only_presence(a) for a in asserts[id(node)]))
    ]
    assert len(functions) > 200
    assert found == []
