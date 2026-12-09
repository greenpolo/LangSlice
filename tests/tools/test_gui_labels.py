"""The window's tool labels name the tool table's tools, and only the window reads them."""

from __future__ import annotations

import ast
from pathlib import Path

from langslice.gui.labels import TOOL_LABELS
from langslice.job.settings.tool_table import TOOLS

SOURCE = Path(__file__).resolve().parents[2] / "src" / "langslice"


def test_every_tool_has_a_label_and_every_label_a_tool() -> None:
    assert set(TOOL_LABELS) == set(TOOLS)


def test_only_the_window_imports_the_labels() -> None:
    readers = []
    for path in SOURCE.rglob("*.py"):
        if "_vendor" in path.parts or path.relative_to(SOURCE).parts[0] == "gui":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                named = [f"{node.module}.{alias.name}" for alias in node.names]
                named.append(node.module or "")
            elif isinstance(node, ast.Import):
                named = [alias.name for alias in node.names]
            else:
                continue
            if "langslice.gui.labels" in named:
                readers.append(str(path.relative_to(SOURCE)))
    assert not readers, readers
