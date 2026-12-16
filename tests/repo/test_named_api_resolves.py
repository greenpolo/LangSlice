"""Every library name the model-facing text names is a name the library has.

An agent that reads a name the library no longer has writes its own code
instead. This reads the text a model is given (the launch prompt and tool
declarations of ``verbs/descriptions``, the reference card, the job folder's
``LIBRARY.md``, the connectors' skills and agents and the agent and reference
docs) and resolves against the live package and classes each
``langslice.<dotted.name>``, each ``from langslice... import ...``, each
attribute of a variable the text uses for a library object (:data:`ROOTS`:
``job.``, ``job.section(...).``, ``section.``, ``s.``, ``job.atlas.``,
``c.`` and ``ctx.`` ...), each attribute of a class ``langslice``,
``langslice.engines`` or ``langslice.engines.stackfit`` exports
(``SectionMask.pieces``), and the keywords of each such call written with
its parentheses (``register(fixed_mask=...)``). ``job.<tool>`` resolves
against the tool table.

Words that are not the library's API are not checked: a part in capitals is
a placeholder (``job.TOOL``), a last part in :data:`FILE_SUFFIXES` is a file
name (``job.json``, ``langslice.exe``), and :data:`NOT_API` holds the two
keys of the job folder's JSON files that read like attributes
(``state.json``'s ``section.history``, the atlas metadata's
``atlas.orientation``).
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import sys
import textwrap
import typing
from pathlib import Path
from types import ModuleType

import pytest

import langslice
from langslice import engines
from langslice.core.atlas.planes import AtlasPlanes
from langslice.engines import stackfit
from langslice.job.atlas import Atlas
from langslice.job.picture import Picture
from langslice.job.proposal import Proposal
from langslice.job.proposals import Proposals
from langslice.job.section import Section
from langslice.job.settings.tool_table import TOOLS
from langslice.verbs.handle import JobHandle
from langslice.verbs.script_context import ScriptContext

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "langslice"
PYTHON_TEXT = (
    *sorted((SOURCE / "verbs" / "descriptions").glob("*.py")),
    SOURCE / "verbs" / "reference_card.py",
    SOURCE / "verbs" / "library_reference.py",
)
MARKDOWN_TEXT = (
    *sorted((ROOT / "connectors").rglob("*.md")),
    ROOT / "docs" / "developers" / "library.md",
    *sorted((ROOT / "docs" / "agents").glob("*.md")),
    *sorted((ROOT / "docs" / "reference").glob("*.md")),
)
FILE_SUFFIXES = frozenset({"json", "jsonl", "lock", "exe", "rules", "md", "py", "tif", "png"})
NOT_API = frozenset({"section.history", "atlas.orientation"})
ROOTS: dict[str, object] = {
    "langslice": langslice,
    "engines": engines,
    "stackfit": stackfit,
    "job": JobHandle,
    "job.section()": Section,
    "section": Section,
    "s": Section,
    "atlas": Atlas,
    "c": ScriptContext,
    "ctx": ScriptContext,
    "planes": AtlasPlanes,
    "picture": Picture,
    "proposal": Proposal,
    "proposals": Proposals,
}
EXPORTED: dict[str, object] = {
    name: getattr(module, name)
    for module, names in (
        (langslice, langslice.LIBRARY),
        (engines, engines.__all__),
        (stackfit, [name for name in dir(stackfit) if name[:1].isupper()]),
    )
    for name in names
    if name[:1].isupper()
}
NAMED = re.compile(
    r"(?<![\w./\\-])(job\.section\([^()]*\)|[A-Za-z_]\w*)((?:\.[A-Za-z_]\w*)*)(\([^()]*\))?"
)
IMPORTED = re.compile(r"from (langslice(?:\.\w+)*) import (?:\(([^)]*)\)|([\w, ]+))")
KEYWORD = re.compile(r"(?<![\w=])([a-z_]\w*)=(?!=)")


def prompt_strings(path: Path) -> list[str]:
    """The string literals of *path* that are not docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def texts() -> list[tuple[str, str]]:
    found = [
        (path.relative_to(ROOT).as_posix(), text)
        for path in PYTHON_TEXT
        for text in prompt_strings(path)
    ]
    found += [
        (path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8"))
        for path in MARKDOWN_TEXT
    ]
    return found


def hints(owner: typing.Callable[..., object] | type) -> dict[str, object]:
    """*owner*'s annotations, evaluated where they can be (a name imported only for
    type checking stays a string)."""
    try:
        return typing.get_type_hints(owner)
    except NameError:
        return dict(inspect.get_annotations(owner))


def instance_attributes(owner: type) -> dict[str, object]:
    """The ``self.<name> = ...`` attributes of *owner* and its bases, each with the
    class it is made from when the value is a call of a class by name."""
    found: dict[str, object] = {}
    for cls in reversed(owner.__mro__[:-1]):
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
        except (OSError, TypeError):
            continue
        names = vars(sys.modules[cls.__module__])
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign | ast.AnnAssign):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            made = node.value
            for target in targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    found[target.attr] = (
                        names.get(made.func.id)
                        if isinstance(made, ast.Call) and isinstance(made.func, ast.Name)
                        else None
                    )
    return found


def member(owner: object, name: str) -> tuple[bool, object]:
    """Whether *owner* has *name*, and what it is: a module, a class, a callable,
    or None when what follows it is not followed."""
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
    attributes = instance_attributes(owner)
    return name in attributes, attributes.get(name)


def resolved(owner: object, parts: list[str]) -> tuple[bool, object]:
    """Whether every part of a dotted name resolves from *owner*, and the last."""
    for part in parts:
        if not isinstance(owner, ModuleType | type):
            return True, None
        found, owner = member(owner, part)
        if not found:
            return False, None
    return True, owner


def untaken(target: object, keywords: list[str]) -> list[str]:
    """The *keywords* a call of *target* does not take."""
    if not callable(target) or not keywords:
        return []
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return []
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return []
    return sorted(set(keywords) - set(parameters))


def named(text: str) -> list[tuple[str, list[str], list[str]]]:
    """Each library name *text* names: its root, its parts, the keywords of its call."""
    found: list[tuple[str, list[str], list[str]]] = []
    for match in NAMED.finditer(text):
        root = re.sub(r"\(.*\)", "()", match.group(1))
        dotted = match.group(2)
        if (dotted and root in ROOTS) or (root in EXPORTED and (dotted or match.group(3))):
            keywords = KEYWORD.findall(match.group(3) or "")
            found.append((root, dotted[1:].split(".") if dotted else [], keywords))
    for match in IMPORTED.finditer(text):
        module = match.group(1).split(".")
        found += [
            (module[0], [*module[1:], name.split(" as ")[0].strip()], [])
            for name in (match.group(2) or match.group(3)).split(",")
            if name.strip()
        ]
    return found


def is_api(root: str, parts: list[str]) -> bool:
    if not parts:
        return True
    return not (
        parts[-1] in FILE_SUFFIXES
        or any(part.isupper() for part in parts)
        or f"{root}.{parts[0]}" in NOT_API
    )


def problem(root: str, parts: list[str], keywords: list[str]) -> str:
    """What is wrong with a name, or empty when it resolves."""
    if root == "job" and parts and parts[0] in TOOLS:
        return ""
    found, target = resolved(ROOTS.get(root, EXPORTED.get(root)), parts)
    if not found:
        return "no such name"
    missing = untaken(target, keywords)
    return f"takes no {missing}" if missing else ""


def stale_names() -> dict[str, set[str]]:
    stale: dict[str, set[str]] = {}
    for where, text in texts():
        for root, parts, keywords in named(text):
            if not is_api(root, parts):
                continue
            wrong = problem(root, parts, keywords)
            if wrong:
                stale.setdefault(f"{'.'.join((root, *parts))}: {wrong}", set()).add(where)
    return stale


def test_the_model_facing_text_is_read() -> None:
    assert all(path.is_file() for path in (*PYTHON_TEXT, *MARKDOWN_TEXT))
    every = {".".join((root, *parts)) for _, text in texts() for root, parts, _ in named(text)}
    assert {
        "langslice.open_job",
        "langslice.register",
        "job.atlas.reslice",
        "section.proposal_from",
        "SectionMask.pieces",
    } <= every


@pytest.mark.parametrize(
    "written",
    [
        "langslice.engines.elastix_affine(sections)",
        "engines.fireants_affine(sections)",
        "from langslice.engines import FitPair",
        "job.export_abba()",
        "job.section(name).prepare_fit()",
        "job.atlas.no_such_plane",
        "job.context.writes.no_such_write(id)",
        "langslice.register(sections, method, restrict_to=regions)",
        "FireantsAffineRegistration(options=None)",
    ],
)
def test_a_removed_name_is_caught(written: str) -> None:
    assert any(problem(root, parts, keywords) for root, parts, keywords in named(written))


def test_every_library_name_in_the_model_facing_text_resolves() -> None:
    stale = stale_names()
    listed = "\n".join(f"  {name} in {sorted(where)}" for name, where in sorted(stale.items()))
    assert not stale, f"model-facing text names what the library does not have:\n{listed}"
