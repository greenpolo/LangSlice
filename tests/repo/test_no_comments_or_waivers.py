"""LangSlice's own Python carries no comment and no waiver: a name says what a line is and a
docstring says why. A ``noqa``, ``type: ignore``, ``pyright: ignore``, ``pragma`` or ``fmt``
switch is a comment too, so one rule covers them all."""

from __future__ import annotations

import tokenize
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCES = sorted([*(REPO / "src" / "langslice").rglob("*.py"), *(REPO / "tests").rglob("*.py")])


def test_no_file_carries_a_comment_or_a_waiver() -> None:
    carried: list[str] = []
    for path in SOURCES:
        with tokenize.open(path) as source:
            carried += [
                f"{path.relative_to(REPO).as_posix()}:{token.start[0]}: {token.string}"
                for token in tokenize.generate_tokens(source.readline)
                if token.type == tokenize.COMMENT
                and not (token.start[0] == 1 and token.string.startswith("#!"))
            ]
    assert not carried, "Delete these and say the rest in a name or a docstring:\n" + "\n".join(
        carried
    )
