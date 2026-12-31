"""The worked examples the job folder's ``AGENTS.md`` ends with stay in step with the library
they call, and the launch prompt points at them and at ``ENGINES.md``."""

from __future__ import annotations

import ast
import inspect
import re
from collections.abc import Callable
from pathlib import Path

import langslice
from langslice import engines
from langslice.job.folder.layout import JobLayout
from langslice.job.masks import AtlasMask, SectionMask
from langslice.job.section import Section
from langslice.verbs.descriptions.door_text import folder_slots, scripting
from langslice.verbs.library_reference import OWN_FIT_EXAMPLE, PIECE_EXAMPLE
from langslice.verbs.reference_card import card_text


def example_code(text: str) -> str:
    """The Python of the last fenced block of *text*."""
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    return blocks[-1]


def keywords_and_arity_fit(call: ast.Call, target: Callable[..., object]) -> bool:
    """Whether *call*'s keywords name parameters of *target* and its positional
    arguments are not more than *target* takes."""
    parameters = inspect.signature(target).parameters
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    named = {keyword.arg for keyword in call.keywords if keyword.arg is not None}
    positional = [
        p
        for name, p in parameters.items()
        if name not in ("self", "cls")
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
    ]
    too_many = len(call.args) > len(positional) and not any(
        p.kind is p.VAR_POSITIONAL for p in positional
    )
    return (takes_any or named <= set(parameters)) and not too_many


def test_the_card_ends_with_the_examples_for_its_job(tmp_path: Path) -> None:
    text = card_text(JobLayout(tmp_path))
    for example in (OWN_FIT_EXAMPLE, PIECE_EXAMPLE):
        assert example.replace("{folder}", str(tmp_path)) in text
    assert text.rstrip().endswith(PIECE_EXAMPLE.replace("{folder}", str(tmp_path)).rstrip())
    for code in re.findall(r"```python\n(.*?)```", text, re.S):
        assert f'langslice.open_job(r"{tmp_path}")' in code
        ast.parse(code)


def test_every_call_of_the_piece_example_fits_the_library_it_calls() -> None:
    targets = {
        "pieces": SectionMask.pieces,
        "initial_transform": Section.initial_transform,
        "from_regions": AtlasMask.from_regions,
        "dilate": AtlasMask.dilate,
        "register": engines.register,
        "ElastixAffineRegistration": engines.ElastixAffineRegistration,
        "FireantsSyNRegistration": engines.FireantsSyNRegistration,
        "ResampleToSpacing": langslice.ResampleToSpacing,
        "EdgeChannel": langslice.EdgeChannel,
        "pieces_deformation": Section.pieces_deformation,
        "open_job": langslice.open_job,
    }
    calls = [
        node
        for node in ast.walk(ast.parse(example_code(PIECE_EXAMPLE)))
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr in targets)
            or (isinstance(node.func, ast.Name) and node.func.id in targets)
        )
    ]
    called = {
        call.func.attr if isinstance(call.func, ast.Attribute) else call.func.id for call in calls
    }
    assert called == set(targets)
    misfits = [
        ast.unparse(call.func)
        for call in calls
        if not keywords_and_arity_fit(
            call,
            targets[call.func.attr if isinstance(call.func, ast.Attribute) else call.func.id],
        )
    ]
    assert not misfits, f"the piece example calls {misfits} with arguments they do not take"


def test_the_launch_paragraph_sends_scripts_to_help_and_the_examples_and_leaves_no_blank() -> None:
    assert "pieces_deformation" in PIECE_EXAMPLE and hasattr(Section, "pieces_deformation")
    for several in (False, True):
        paragraph = scripting(several=several).format(
            **folder_slots("F", "B"), python="py", machine="a GPU", slots=2
        )
        assert "`help(langslice)` says where to find every class and function" in paragraph
        assert f"`{Path('B') / 'AGENTS.md'}` ends with worked examples" in paragraph
        assert "pieces" in paragraph and "help(name)" in paragraph
        assert not re.search(r"\{[a-z_]+\}", paragraph)


def test_the_job_folder_gets_the_engine_notes_and_the_launch_paragraph_points_at_them(
    tmp_path: Path,
) -> None:
    from langslice.verbs.library_reference import ENGINES_FILE, engines_text, write_engine_notes

    assert write_engine_notes(tmp_path) == tmp_path / ENGINES_FILE
    assert (tmp_path / ENGINES_FILE).read_text(encoding="utf-8") == engines_text()
    assert not (tmp_path / "LIBRARY.md").exists()
    paragraph = scripting(several=False).format(
        **folder_slots("F", "B"), python="py", machine="a GPU", slots=2
    )
    assert f"`{Path('B') / ENGINES_FILE}` says what each engine is" in paragraph


def test_every_name_the_engine_notes_give_exists() -> None:
    from langslice.job.settings.tool_table import TOOLS
    from langslice.verbs.library_reference import engines_text

    named = re.findall(r"`((?:langslice\.engines\.)?[A-Za-z_]+)`", engines_text())
    missing = [
        name
        for name in named
        if not (
            hasattr(langslice.engines, name.removeprefix("langslice.engines."))
            or hasattr(langslice, name)
            or name in TOOLS
        )
    ]
    assert named and not missing, f"ENGINES.md names {missing}, which the library does not have"
