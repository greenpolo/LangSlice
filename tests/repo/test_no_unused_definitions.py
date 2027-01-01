"""No function, class or constant of LangSlice is defined and never named again.

A name that appears once in the package, the docs, the connectors and the packaging is its own
definition and nothing else: dead code. A use in the tests does not count, so nothing in the
package lives only for its tests. Names are read as words, so a use in a docstring or a page
counts; what a framework calls by name is left out: decorated definitions, dunder methods and
the methods of a class that extends another.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = sorted((REPO / "src" / "langslice").rglob("*.py"))
BESIDE = [
    path
    for folder in ("docs", "connectors", "packaging")
    for path in (REPO / folder).rglob("*")
    if path.suffix in {".py", ".md", ".toml"}
]
OWN_BASES = {"Protocol", "Exception"}
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def defined_names(body: list[ast.stmt], owner: ast.ClassDef | None = None) -> list[tuple[int, str]]:
    framework = owner is not None and not all(
        isinstance(base, ast.Name) and base.id in OWN_BASES for base in owner.bases
    )
    names: list[tuple[int, str]] = []
    for node in body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if not (node.name.startswith("__") or node.decorator_list or framework):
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
    counts: Counter[str] = Counter()
    for path in [*PACKAGE, *BESIDE, REPO / "pyproject.toml", REPO / "README.md"]:
        counts.update(WORD.findall(path.read_text(encoding="utf-8", errors="replace")))
    unused = [
        f"{path.relative_to(REPO).as_posix()}:{line} {name}"
        for path in PACKAGE
        for line, name in defined_names(ast.parse(path.read_text(encoding="utf-8")).body)
        if counts[name] == 1
    ]
    assert not unused, "defined and never used:\n" + "\n".join(unused)
