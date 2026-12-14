"""Every test checks something that could be wrong.

A test that asserts nothing, that asserts only that a value exists or has a
type, that accepts any exception, or that accepts a refusal without reading
its code passes whatever the code under test does. These are read off the
tests' syntax, so the rule holds for every test written from now on.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
ANY_EXCEPTION = {"Exception", "BaseException"}
REFUSAL = "RefusedError"
CHECKERS = {"raises", "warns", "approx"}


def python_files() -> list[Path]:
    return sorted(TESTS.rglob("*.py"))


def functions(tree: ast.Module) -> Iterator[ast.FunctionDef]:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            yield node


def called_names(node: ast.AST) -> set[str]:
    """The bare and dotted-tail names *node* calls."""
    names: set[str] = set()
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            if isinstance(call.func, ast.Name):
                names.add(call.func.id)
            elif isinstance(call.func, ast.Attribute):
                names.add(call.func.attr)
    return names


def asserts_of(node: ast.AST) -> list[ast.Assert]:
    return [inner for inner in ast.walk(node) if isinstance(inner, ast.Assert)]


def raises_calls(node: ast.AST) -> Iterator[ast.Call]:
    for call in ast.walk(node):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "raises"
        ):
            yield call


def checking_helpers(trees: dict[Path, ast.Module]) -> set[str]:
    """The names of the tests' own functions that assert, or that call one
    that does: a test may leave its checking to one of them."""
    bodies = {
        function.name: function
        for tree in trees.values()
        for function in functions(tree)
        if not function.name.startswith("test_")
    }
    checking = {name for name, body in bodies.items() if asserts_of(body)}
    grew = True
    while grew:
        more = {
            name
            for name, body in bodies.items()
            if name not in checking and called_names(body) & checking
        }
        grew = bool(more)
        checking |= more
    return checking


def only_presence(check: ast.Assert) -> bool:
    """Whether *check* says only that a value is there or has a type."""
    test = check.test
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        right = test.comparators[0]
        return isinstance(test.ops[0], ast.IsNot) and (
            isinstance(right, ast.Constant) and right.value is None
        )
    return (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Name)
        and test.func.id == "isinstance"
    )


def reads_code(function: ast.FunctionDef, held: str) -> bool:
    """Whether *function* reads ``<held>.value.code``."""
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "code"
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "value"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == held
        ):
            return True
    return False


def refusals_unread(function: ast.FunctionDef) -> list[int]:
    """The lines where *function* expects a refusal and never reads its code."""
    held_by_call: dict[int, str] = {}
    for node in ast.walk(function):
        if isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.optional_vars, ast.Name):
                    held_by_call[id(item.context_expr)] = item.optional_vars.id
    lines = []
    for call in raises_calls(function):
        expected = call.args[0] if call.args else None
        if isinstance(expected, ast.Name) and expected.id == REFUSAL:
            held = held_by_call.get(id(call))
            if held is None or not reads_code(function, held):
                lines.append(call.lineno)
    return lines


def findings(trees: dict[Path, ast.Module]) -> list[str]:
    helpers = checking_helpers(trees)
    found: list[str] = []
    for path, tree in trees.items():
        where = path.relative_to(TESTS).as_posix()
        for function in functions(tree):
            if not function.name.startswith("test_"):
                continue
            name = f"{where}::{function.name}"
            checks = asserts_of(function)
            called = called_names(function)
            if not checks and not called & (CHECKERS | helpers):
                found.append(f"{name} asserts nothing")
            if checks and all(only_presence(check) for check in checks) and not called & CHECKERS:
                found.append(f"{name} asserts only that values exist or have a type")
            for call in raises_calls(function):
                expected = call.args[0] if call.args else None
                if isinstance(expected, ast.Name) and expected.id in ANY_EXCEPTION:
                    found.append(f"{name}:{call.lineno} accepts any exception")
            found.extend(
                f"{name}:{line} expects a refusal and never reads its code"
                for line in refusals_unread(function)
            )
    return found


def parsed(source: str) -> dict[Path, ast.Module]:
    return {TESTS / "sample.py": ast.parse(source)}


def test_every_test_checks_something_that_could_be_wrong() -> None:
    trees = {path: ast.parse(path.read_text(encoding="utf-8")) for path in python_files()}
    assert len(trees) > 50
    assert findings(trees) == []


def test_the_check_finds_each_kind_of_empty_test() -> None:
    empty = parsed("def test_it():\n    run()\n")
    assert findings(empty) == ["sample.py::test_it asserts nothing"]
    present = parsed(
        "def test_it():\n    assert made is not None\n    assert isinstance(made, int)\n"
    )
    assert findings(present) == ["sample.py::test_it asserts only that values exist or have a type"]
    anything = parsed("def test_it():\n    with pytest.raises(Exception):\n        run()\n")
    assert findings(anything) == ["sample.py::test_it:2 accepts any exception"]
    unread = parsed("def test_it():\n    with pytest.raises(RefusedError):\n        run()\n")
    assert findings(unread) == ["sample.py::test_it:2 expects a refusal and never reads its code"]


def test_the_check_passes_a_test_that_checks() -> None:
    helped = parsed(
        "def ok(reply):\n    assert reply == 1\n\n"
        "def both(reply):\n    ok(reply)\n\n"
        "def test_it():\n    both(run())\n"
    )
    assert findings(helped) == []
    read = parsed(
        "def test_it():\n"
        "    with pytest.raises(RefusedError) as refused:\n        run()\n"
        "    assert refused.value.code == 1\n"
    )
    assert findings(read) == []
