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
CHECKERS = {"raises", "warns"}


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


def module_of(path: Path) -> str:
    """The dotted module a test file is imported as (``tests.slab_job``)."""
    return ".".join(("tests", *path.relative_to(TESTS).with_suffix("").parts))


def visible_names(path: Path, tree: ast.Module) -> dict[str, tuple[str, str]]:
    """The functions a file can call by a bare name: its own, and those it
    imports from the tests' modules, each as (module, name)."""
    own = module_of(path)
    seen = {function.name: (own, function.name) for function in functions(tree)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("tests"):
            for alias in node.names:
                seen[alias.asname or alias.name] = (node.module, alias.name)
    return seen


def checking_helpers(trees: dict[Path, ast.Module]) -> dict[Path, set[str]]:
    """Per file, the names it calls that are the tests' own functions that
    assert, or that call one that does: a test may leave its checking to one
    of them. A name counts only where it resolves to that function, in the
    file itself or through an import from the tests' modules."""
    bodies = {
        (module_of(path), function.name): function
        for path, tree in trees.items()
        for function in functions(tree)
        if not function.name.startswith("test_")
    }
    scopes = {module_of(path): visible_names(path, tree) for path, tree in trees.items()}
    checking = {key for key, body in bodies.items() if asserts_of(body)}
    grew = True
    while grew:
        more = {
            key
            for key, body in bodies.items()
            if key not in checking
            and any(scopes[key[0]].get(name) in checking for name in called_names(body))
        }
        grew = bool(more)
        checking |= more
    return {
        path: {name for name, key in scopes[module_of(path)].items() if key in checking}
        for path in trees
    }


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


def reads_value(function: ast.FunctionDef, held: str) -> bool:
    """Whether *function* reads ``<held>.value``: the refusal's words or facts."""
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "value"
            and isinstance(node.value, ast.Name)
            and node.value.id == held
        ):
            return True
    return False


def refusals_unread(function: ast.FunctionDef) -> list[int]:
    """The lines where *function* expects a refusal and never reads its words: no ``match``
    and no read of the refusal it caught."""
    held_by_call: dict[int, str] = {}
    for node in ast.walk(function):
        if isinstance(node, ast.With):
            for item in node.items:
                if isinstance(item.optional_vars, ast.Name):
                    held_by_call[id(item.context_expr)] = item.optional_vars.id
    lines = []
    for call in raises_calls(function):
        expected = call.args[0] if call.args else None
        if not isinstance(expected, ast.Name) or expected.id != REFUSAL:
            continue
        if any(word.arg == "match" for word in call.keywords):
            continue
        held = held_by_call.get(id(call))
        if held is None or not reads_value(function, held):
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
            if not checks and not called & (CHECKERS | helpers[path]):
                found.append(f"{name} asserts nothing")
            if checks and all(only_presence(check) for check in checks) and not called & CHECKERS:
                found.append(f"{name} asserts only that values exist or have a type")
            for call in raises_calls(function):
                expected = call.args[0] if call.args else None
                if isinstance(expected, ast.Name) and expected.id in ANY_EXCEPTION:
                    found.append(f"{name}:{call.lineno} accepts any exception")
            found.extend(
                f"{name}:{line} expects a refusal and never reads its words"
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
    assert findings(unread) == ["sample.py::test_it:2 expects a refusal and never reads its words"]


def test_the_check_passes_a_test_that_checks() -> None:
    helped = parsed(
        "def ok(reply):\n    assert reply == 1\n\n"
        "def both(reply):\n    ok(reply)\n\n"
        "def test_it():\n    both(run())\n"
    )
    assert findings(helped) == []
    elsewhere = {
        TESTS / "sample.py": ast.parse("def test_it():\n    ok(run())\n"),
        TESTS / "other.py": ast.parse("def ok(reply):\n    assert reply == 1\n"),
    }
    assert findings(elsewhere) == ["sample.py::test_it asserts nothing"]
    imported = {
        TESTS / "sample.py": ast.parse(
            "from tests.other import ok\n\ndef test_it():\n    ok(run())\n"
        ),
        TESTS / "other.py": ast.parse("def ok(reply):\n    assert reply == 1\n"),
    }
    assert findings(imported) == []
    approx = parsed("def test_it():\n    pytest.approx(run())\n")
    assert findings(approx) == ["sample.py::test_it asserts nothing"]
    read = parsed(
        "def test_it():\n"
        "    with pytest.raises(RefusedError) as refused:\n        run()\n"
        "    assert 'why' in str(refused.value)\n"
    )
    assert findings(read) == []
    matched = parsed(
        "def test_it():\n    with pytest.raises(RefusedError, match='why'):\n        run()\n"
    )
    assert findings(matched) == []
