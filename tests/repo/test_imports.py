"""Every LangSlice module imports: a module that names something deleted fails here, whether or
not another test reaches it. A module whose optional third-party library is missing is passed
over, and so is a ``__main__`` (importing it runs it)."""

from __future__ import annotations

import importlib
import pkgutil

import langslice


def test_every_module_imports() -> None:
    names = [
        found.name
        for found in pkgutil.walk_packages(langslice.__path__, "langslice.")
        if not found.name.endswith(".__main__")
    ]
    broken: list[str] = []
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError as error:
            if (error.name or "").startswith("langslice"):
                broken.append(f"{name}: {error}")
    assert len(names) > 100
    assert not broken, "\n".join(broken)
