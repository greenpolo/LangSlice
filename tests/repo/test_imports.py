"""Every LangSlice module imports.

A module that names something deleted fails here, whether or not another
test reaches it. A module whose own optional third-party library is not
installed is passed over, and so is a ``__main__`` (importing it runs it).
A vendored module (``langslice._vendor``) is passed over when anything it
imports is missing, its optional compiled engine included.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys

import langslice

VENDORED = "langslice._vendor"


def fault_is_langslices(error: ImportError) -> bool:
    """Whether *error* is a LangSlice module's own fault (it names something of
    LangSlice that is gone), not an optional third-party library missing."""
    return (error.name or "").startswith("langslice")


def test_every_module_imports() -> None:
    broken: list[str] = []

    def package_failed(name: str) -> None:
        error = sys.exc_info()[1]
        if (
            isinstance(error, ImportError)
            and not name.startswith(VENDORED)
            and fault_is_langslices(error)
        ):
            broken.append(f"{name}: {error}")
        elif not isinstance(error, ImportError):
            raise error

    walked = 0
    for found in pkgutil.walk_packages(langslice.__path__, "langslice.", onerror=package_failed):
        walked += 1
        if found.name.endswith(".__main__"):
            continue
        try:
            importlib.import_module(found.name)
        except ImportError as error:
            if not found.name.startswith(VENDORED) and fault_is_langslices(error):
                broken.append(f"{found.name}: {error}")
    assert walked > 100
    assert not broken, "\n".join(broken)
