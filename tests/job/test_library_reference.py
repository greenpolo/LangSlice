"""LIBRARY.md's worked example stays in step with the library it calls."""

from __future__ import annotations

import ast
import inspect
import re
from collections.abc import Callable
from pathlib import Path

import langslice
from langslice import engines
from langslice.job.masks import AtlasMask, SectionMask
from langslice.job.section import Section
from langslice.verbs.descriptions.door_text import folder_slots, scripting
from langslice.verbs.library_reference import PIECE_EXAMPLE, library_text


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


def test_library_ends_with_the_piece_example_for_its_job(tmp_path: Path) -> None:
    text = library_text(str(tmp_path))
    example = PIECE_EXAMPLE.format(folder=tmp_path).rstrip()
    assert text.rstrip().endswith(example)
    code = example_code(text)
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
        "StainPreprocessing": engines.StainPreprocessing,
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


def test_the_launch_paragraph_sends_pieces_to_the_library_and_leaves_no_blank() -> None:
    assert "pieces_deformation" in library_text("B") and hasattr(Section, "pieces_deformation")
    for several in (False, True):
        paragraph = scripting(several=several).format(
            **folder_slots("F", "B"), python="py", machine="a GPU", slots=2
        )
        assert f"`{Path('B') / 'LIBRARY.md'}` documents every class and function" in paragraph
        assert "pieces" in paragraph and "help(name)" in paragraph
        assert not re.search(r"\{[a-z_]+\}", paragraph)


def test_the_job_folder_gets_the_engine_notes_and_the_launch_paragraph_points_at_them(
    tmp_path: Path,
) -> None:
    from langslice.verbs.library_reference import ENGINES_FILE, engines_text, write_library

    assert write_library(tmp_path) == tmp_path / "LIBRARY.md"
    assert (tmp_path / ENGINES_FILE).read_text(encoding="utf-8") == engines_text()
    paragraph = scripting(several=False).format(
        **folder_slots("F", "B"), python="py", machine="a GPU", slots=2
    )
    assert f"`{Path('B') / ENGINES_FILE}` says what each engine is" in paragraph


def test_every_name_the_engine_notes_give_exists() -> None:
    import langslice
    from langslice.verbs.library_reference import VERBS, engines_text

    named = re.findall(r"`((?:langslice\.engines\.)?[A-Za-z_]+)`", engines_text())
    missing = [
        name
        for name in named
        if not (
            hasattr(langslice.engines, name.removeprefix("langslice.engines."))
            or hasattr(langslice, name)
            or name in VERBS
        )
    ]
    assert named and not missing, f"ENGINES.md names {missing}, which the library does not have"


def test_the_stack_fit_example_runs_and_writes_on_a_job() -> None:
    from langslice.verbs.library_reference import STACK_FIT_EXAMPLE
    from tests.slab_job import POSITIONS, slab_job

    opened = 'langslice.open_job(r"F")'
    code = example_code(STACK_FIT_EXAMPLE.replace("{folder}", "F"))
    assert opened in code and "range(200)" in code
    with slab_job(positions=POSITIONS) as job:
        before = {section.id: section.position_mm for section in job.sections}
        quick = code.replace(opened, "given").replace("range(200)", "range(4)")
        exec(compile(quick, "STACK_FIT_EXAMPLE", "exec"), {"given": job})
        after = {section.id: section.position_mm for section in job.sections}
        assert "painted" in job.atlas.images
        assert set(after) == set(before) and after != before
