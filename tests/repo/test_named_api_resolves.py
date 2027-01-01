"""Every library name the model-facing text names is a name the library has: an agent that reads
a name the library no longer has writes its own code instead.

The text is what a model is given: the launch prompt, each tool's docstring, the reference card
and its worked examples, ``ENGINES.md``, the connectors' skills and agents and the agent and
reference docs. Each ``langslice.<dotted.name>``, each ``from langslice... import ...``, each
attribute of a variable the text uses for a library object (:data:`ROOTS`), each attribute of a
class ``langslice`` or ``langslice.engines`` exports, and the keywords of each such call written
with its parentheses are resolved against the live package. A part in capitals is a placeholder
(``job.TOOL``), a last part in :data:`FILE_SUFFIXES` a file name (``job.json``), and
:data:`NOT_API` a key of the job folder's JSON files.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import typing
from pathlib import Path
from types import ModuleType

import langslice
from langslice import engines
from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.pictures.picture import Picture
from langslice.job.atlas import Atlas
from langslice.job.registration import Registration, Registrations
from langslice.job.section import Section
from langslice.verbs.handle import JobHandle

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "langslice"
PYTHON_TEXT = [SOURCE / "verbs" / name for name in ("prompt.py", "handle.py", "reference_card.py")]
MARKDOWN_TEXT = [
    SOURCE / "engines" / "ENGINES.md",
    *sorted((ROOT / "connectors").rglob("*.md")),
    *sorted((ROOT / "docs" / "agents").glob("*.md")),
    *sorted((ROOT / "docs" / "reference").glob("*.md")),
]
FILE_SUFFIXES = frozenset({"json", "jsonl", "lock", "exe", "rules", "md", "py", "tif", "png"})
NOT_API = frozenset({"atlas.orientation"})
ROOTS: dict[str, object] = {
    "langslice": langslice,
    "engines": engines,
    "job": JobHandle,
    "job.section()": Section,
    "section": Section,
    "s": Section,
    "atlas": Atlas,
    "planes": AtlasPlanes,
    "picture": Picture,
    "registration": Registration,
    "registrations": Registrations,
}
EXPORTED: dict[str, object] = {
    name: getattr(module, name)
    for module, names in ((langslice, langslice.LIBRARY), (engines, engines.__all__))
    for name in names
    if name[:1].isupper()
}
NAMED = re.compile(
    r"(?<![\w./\\-])(job\.section\([^()]*\)|[A-Za-z_]\w*)((?:\.[A-Za-z_]\w*)*)(\([^()]*\))?"
)
IMPORTED = re.compile(r"from (langslice(?:\.\w+)*) import (?:\(([^)]*)\)|([\w, ]+))")
KEYWORD = re.compile(r"(?<![\w=])([a-z_]\w*)=(?!=)")


def texts() -> list[tuple[str, str]]:
    """Each model-facing text with where it is: the string literals of the Python sources that
    are not docstrings, and the Markdown files whole."""
    found: list[tuple[str, str]] = []
    for path in PYTHON_TEXT:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            and node.body
            and isinstance(node.body[0], ast.Expr)
        }
        found += [
            (path.relative_to(ROOT).as_posix(), node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
        ]
    return found + [
        (path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8"))
        for path in MARKDOWN_TEXT
    ]


def hints(owner: typing.Callable[..., object] | type) -> dict[str, object]:
    """*owner*'s annotations, evaluated where they can be (a name imported only for type
    checking stays a string)."""
    try:
        return typing.get_type_hints(owner)
    except NameError:
        return dict(inspect.get_annotations(owner))


def member(owner: object, name: str) -> tuple[bool, object]:
    """Whether *owner* has *name*, and what it is (None where what follows is not followed)."""
    if isinstance(owner, ModuleType):
        if hasattr(owner, name):
            return True, getattr(owner, name)
        try:
            return True, importlib.import_module(f"{owner.__name__}.{name}")
        except ModuleNotFoundError:
            return False, None
    assert isinstance(owner, type)
    static = inspect.getattr_static(owner, name, None)
    if isinstance(static, property) and static.fget is not None:
        return True, hints(static.fget).get("return")
    if static is not None:
        return True, getattr(owner, name)
    if name in hints(owner):
        return True, hints(owner)[name]
    assigned = re.compile(rf"\bself\.{name}\s*[:=][^=]")
    for cls in owner.__mro__[:-1]:
        try:
            if assigned.search(inspect.getsource(cls)):
                return True, None
        except (OSError, TypeError):
            continue
    return False, None


def problem(root: str, parts: list[str], keywords: list[str]) -> str:
    """What is wrong with a name, or empty when it resolves."""
    owner = ROOTS.get(root, EXPORTED.get(root))
    for part in parts:
        if not isinstance(owner, ModuleType | type):
            return ""
        found, owner = member(owner, part)
        if not found:
            return "no such name"
    if not callable(owner) or not keywords:
        return ""
    try:
        parameters = inspect.signature(owner).parameters
    except (TypeError, ValueError):
        return ""
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return ""
    missing = sorted(set(keywords) - set(parameters))
    return f"takes no {missing}" if missing else ""


def named(text: str) -> list[tuple[str, list[str], list[str]]]:
    """Each library name *text* names: its root, its parts, the keywords of its call."""
    found: list[tuple[str, list[str], list[str]]] = []
    for match in NAMED.finditer(text):
        root, dotted, call = re.sub(r"\(.*\)", "()", match.group(1)), match.group(2), match.group(3)
        if (dotted and root in ROOTS) or (root in EXPORTED and (dotted or call)):
            found.append(
                (root, dotted[1:].split(".") if dotted else [], KEYWORD.findall(call or ""))
            )
    for match in IMPORTED.finditer(text):
        module = match.group(1).split(".")
        found += [
            (module[0], [*module[1:], name.split(" as ")[0].strip()], [])
            for name in (match.group(2) or match.group(3)).split(",")
            if name.strip()
        ]
    return [
        (root, parts, keywords)
        for root, parts, keywords in found
        if not parts
        or not (
            parts[-1] in FILE_SUFFIXES
            or any(part.isupper() for part in parts)
            or f"{root}.{parts[0]}" in NOT_API
        )
    ]


def test_every_library_name_in_the_model_facing_text_resolves() -> None:
    every: set[str] = set()
    stale: dict[str, set[str]] = {}
    for where, text in texts():
        for root, parts, keywords in named(text):
            every.add(".".join((root, *parts)))
            if wrong := problem(root, parts, keywords):
                stale.setdefault(f"{'.'.join((root, *parts))}: {wrong}", set()).add(where)
    assert {"langslice.open_job", "langslice.register", "section.registration_from"} <= every
    listed = "\n".join(f"  {name} in {sorted(where)}" for name, where in sorted(stale.items()))
    assert not stale, f"model-facing text names what the library does not have:\n{listed}"
