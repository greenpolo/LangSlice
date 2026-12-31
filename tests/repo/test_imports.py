"""Every LangSlice module imports.

A module that names something deleted fails here, whether or not another
test reaches it. A module whose own optional third-party library is not
installed is passed over, and so is a ``__main__`` (importing it runs it).
"""

from __future__ import annotations

import importlib
import pkgutil
import sys

import langslice


def fault_is_langslices(error: ImportError) -> bool:
    """Whether *error* is a LangSlice module's own fault (it names something of
    LangSlice that is gone), not an optional third-party library missing."""
    return (error.name or "").startswith("langslice")


def test_every_module_imports() -> None:
    broken: list[str] = []

    def package_failed(name: str) -> None:
        error = sys.exc_info()[1]
        if isinstance(error, ImportError) and fault_is_langslices(error):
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
            if fault_is_langslices(error):
                broken.append(f"{found.name}: {error}")
    assert walked > 100
    assert not broken, "\n".join(broken)


def test_no_engine_call_shares_its_name_with_a_module() -> None:
    """``import langslice.engines.<package>.<module>`` reaches the module only when no
    function of ``langslice.engines`` has the package's name."""
    import langslice.engines as engines

    modules = {found.name for found in pkgutil.iter_modules(engines.__path__)}
    calls = {name for name in dir(engines) if callable(getattr(engines, name))}
    assert modules and calls
    assert not modules & {name for name in calls if not isinstance(getattr(engines, name), type)}
    importlib.import_module("langslice.engines.spomialign_fit.engine")
    assert callable(engines.spomialign)
