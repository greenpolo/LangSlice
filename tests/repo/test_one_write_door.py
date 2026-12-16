"""Library code (``engines``, ``core``) saves a section only through ``Job.set_section``: it never
calls the store's ``commit`` or ``amend`` itself, so every save it makes goes under the folder's
lock, after a sync, with its numbers checked finite."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "langslice"
LIBRARY = ("engines", "core")
STORE_CALLS = {"commit", "amend"}


def store_calls(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        f"{path.relative_to(SRC).as_posix()}:{node.lineno} .{node.func.attr}()"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in STORE_CALLS
    ]


def test_library_code_never_calls_the_store_itself() -> None:
    found = [
        hit for part in LIBRARY for path in (SRC / part).rglob("*.py") for hit in store_calls(path)
    ]
    assert found == []
