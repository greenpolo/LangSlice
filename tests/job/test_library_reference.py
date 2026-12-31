"""The job folder's ``AGENTS.md`` ends with worked examples that parse and open its own folder, the
folder gets ``ENGINES.md``, and the launch prompt points at both. That every name they call
exists is ``tests/repo/test_named_api_resolves.py``'s."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from langslice.job.folder.layout import JobLayout
from langslice.verbs.descriptions.door_text import folder_slots, scripting
from langslice.verbs.library_reference import (
    ENGINES_FILE,
    OWN_FIT_EXAMPLE,
    PIECE_EXAMPLE,
    engines_text,
    write_engine_notes,
)
from langslice.verbs.reference_card import card_text


def test_the_card_ends_with_the_examples_for_its_job(tmp_path: Path) -> None:
    text = card_text(JobLayout(tmp_path))
    for example in (OWN_FIT_EXAMPLE, PIECE_EXAMPLE):
        assert example.replace("{folder}", str(tmp_path)) in text
    assert text.rstrip().endswith(PIECE_EXAMPLE.replace("{folder}", str(tmp_path)).rstrip())
    for code in re.findall(r"```python\n(.*?)```", text, re.S):
        assert f'langslice.open_job(r"{tmp_path}")' in code
        ast.parse(code)


def test_the_launch_paragraph_points_at_help_the_examples_and_the_engine_notes(
    tmp_path: Path,
) -> None:
    assert write_engine_notes(tmp_path) == tmp_path / ENGINES_FILE
    assert (tmp_path / ENGINES_FILE).read_text(encoding="utf-8") == engines_text()
    for several in (False, True):
        paragraph = scripting(several=several).format(
            **folder_slots("F", "B"), python="py", machine="a GPU", slots=2
        )
        assert "`help(langslice)` says where to find every class and function" in paragraph
        assert f"`{Path('B') / 'AGENTS.md'}` ends with worked examples" in paragraph
        assert f"`{Path('B') / ENGINES_FILE}` says what each engine is" in paragraph
        assert not re.search(r"\{[a-z_]+\}", paragraph)
