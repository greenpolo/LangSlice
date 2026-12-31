"""No function, class or constant of LangSlice is defined and never named again.

A name that appears once in the package, the docs, the connectors and the packaging is its own
definition and nothing else: dead code. A use in the tests does not count, so nothing in the
package lives only for its tests. The check reads
names as words, so a use in a docstring or a page counts; it leaves out what a
framework calls by name: decorated definitions, dunder methods and the methods
of a class that extends another.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "langslice"
READ_BESIDE = ("docs", "connectors", "packaging")
READ_KINDS = {".py", ".md", ".toml"}
OWN_BASES = {"Protocol", "Exception"}
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def package_sources() -> list[Path]:
    return list(PACKAGE.rglob("*.py"))


def word_counts() -> Counter[str]:
    beside = [
        path
        for folder in READ_BESIDE
        for path in (REPO / folder).rglob("*")
        if path.suffix in READ_KINDS
    ]
    counts: Counter[str] = Counter()
    for path in [*package_sources(), *beside, REPO / "pyproject.toml", REPO / "README.md"]:
        counts.update(WORD.findall(path.read_text(encoding="utf-8", errors="replace")))
    return counts


def extends_a_framework(owner: ast.ClassDef | None) -> bool:
    if owner is None:
        return False
    return not all(isinstance(base, ast.Name) and base.id in OWN_BASES for base in owner.bases)


def defined_names(body: list[ast.stmt], owner: ast.ClassDef | None = None) -> list[tuple[int, str]]:
    names: list[tuple[int, str]] = []
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            called_by_name = node.name.startswith("__") or bool(node.decorator_list)
            if not called_by_name and not extends_a_framework(owner):
                names.append((node.lineno, node.name))
        elif isinstance(node, ast.ClassDef):
            if not node.decorator_list:
                names.append((node.lineno, node.name))
            names.extend(defined_names(node.body, node))
        elif isinstance(node, ast.Assign) and owner is None:
            for target in node.targets:
                parts = target.elts if isinstance(target, ast.Tuple) else [target]
                names.extend(
                    (node.lineno, part.id)
                    for part in parts
                    if isinstance(part, ast.Name) and part.id.isupper()
                )
    return names


def test_every_definition_is_named_somewhere_else() -> None:
    counts = word_counts()
    unused = [
        f"{path.relative_to(REPO).as_posix()}:{line} {name}"
        for path in package_sources()
        for line, name in defined_names(ast.parse(path.read_text(encoding="utf-8")).body)
        if counts[name] == 1
    ]
    assert not unused, "defined and never used:\n" + "\n".join(unused)
