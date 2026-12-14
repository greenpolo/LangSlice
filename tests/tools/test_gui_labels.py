"""The window's tool labels name the tool table's tools, and only the window reads them."""

from __future__ import annotations

import ast
from pathlib import Path

from langslice.gui.labels import TOOL_LABELS
from langslice.job.settings.tool_table import TOOLS

SOURCE = Path(__file__).resolve().parents[2] / "src" / "langslice"


def test_every_tool_has_a_label_and_every_label_a_tool() -> None:
    assert set(TOOL_LABELS) == set(TOOLS)


def imported_modules(path: Path, node: ast.AST) -> list[str]:
    """The dotted names an import statement of the file *path* brings in,
    relative imports resolved against the file's own package."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    module = node.module or ""
    if node.level:
        package = ["langslice", *path.relative_to(SOURCE).parts[:-1]]
        kept = package[: len(package) - node.level + 1]
        module = ".".join([*kept, *([node.module] if node.module else [])])
    return [module, *(f"{module}.{alias.name}" for alias in node.names)]


def test_only_the_window_imports_the_labels() -> None:
    readers = []
    for path in SOURCE.rglob("*.py"):
        if "_vendor" in path.parts or path.relative_to(SOURCE).parts[0] == "gui":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if "langslice.gui.labels" in imported_modules(path, node):
                readers.append(str(path.relative_to(SOURCE)))
    assert not readers, readers


def test_a_relative_import_of_the_labels_is_seen_for_what_it_is() -> None:
    elsewhere = SOURCE / "toolbox" / "build.py"
    inside = SOURCE / "gui" / "pages.py"
    relative = ast.parse("from ..gui.labels import TOOL_LABELS").body[0]
    same_package = ast.parse("from .labels import TOOL_LABELS").body[0]
    assert "langslice.gui.labels" in imported_modules(elsewhere, relative)
    assert "langslice.gui.labels" in imported_modules(inside, same_package)
    assert "langslice.gui.labels" not in imported_modules(elsewhere, same_package)
