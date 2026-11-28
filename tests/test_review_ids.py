"""A review comment's number is never handed out twice, so an agent told of comment 2
never reads another comment under that number after the first was deleted."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.job import review
from langslice.job.folder.layout import JobLayout


class OneSectionStack:
    def by_id(self, section_id: str) -> object:
        return object()


def test_a_deleted_comments_number_never_comes_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(review, "section_key", lambda _state, _section: "key")
    layout = JobLayout(tmp_path)
    stack = OneSectionStack()
    first = review.add_comment(layout, stack, "s1.png", [0, 0, 0.5, 0.5], "one")
    second = review.add_comment(layout, stack, "s1.png", [0, 0, 0.5, 0.5], "two")
    assert review.remove_comment(layout, second.id)
    third = review.add_comment(layout, stack, "s1.png", [0, 0, 0.5, 0.5], "three")
    assert [first.id, second.id, third.id] == ["1", "2", "3"]
    assert [comment.id for comment in review.read_comments(layout)] == ["1", "3"]
