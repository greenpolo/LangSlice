"""The job folder's ``AGENTS.md`` ends with worked examples that parse and open its own folder, a
launch writes ``ENGINES.md``, and the launch paragraph points at both and at ``help``. That every
name they call exists is ``tests/repo/test_named_api_resolves.py``'s."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from langslice.verbs.prompt import folder_slots, scripting
from langslice.verbs.reference_card import ENGINES_FILE, engines_text, write_engine_notes
from tests.slab_job import POSITIONS, slab_job


def test_the_card_ends_with_examples_that_open_its_own_folder() -> None:
    with slab_job(positions=POSITIONS) as job:
        text = (Path(job.folder) / "AGENTS.md").read_text(encoding="utf-8")
        examples = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
        assert len(examples) >= 2 and text.rstrip().endswith(examples[-1].rstrip() + "\n```")
        for code in examples:
            assert f'langslice.open_job(r"{job.folder}")' in code
            ast.parse(code)


def test_the_launch_paragraph_points_at_help_the_examples_and_the_engine_notes(
    tmp_path: Path,
) -> None:
    written = write_engine_notes(tmp_path)
    assert written is not None and written.read_text(encoding="utf-8") == engines_text()
    for several in (False, True):
        paragraph = scripting(several=several).format(
            **folder_slots("F", "B"),
            python="py",
            machine="a GPU",
            slots=", up to 2 fits on the GPU at once",
        )
        assert "`help(langslice)` says where to find every class and function" in paragraph
        assert f"`{Path('B') / 'AGENTS.md'}` ends with worked examples" in paragraph
        assert f"`{Path('B') / ENGINES_FILE}` says what each engine is" in paragraph
        assert "The library in" not in paragraph and not re.search(r"\{[a-z_]+\}", paragraph)
