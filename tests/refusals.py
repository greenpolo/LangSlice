"""The one way a test expects a refusal: by its code."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from langslice.core.refusal import RefusalCode, Refused


@contextmanager
def refused(code: RefusalCode, match: str | None = None) -> Iterator[pytest.ExceptionInfo[Refused]]:
    """The block is refused with *code*, in words that hold *match*; the
    refusal is yielded for a test that also reads its facts."""
    with pytest.raises(Refused, match=match) as raised:
        yield raised
    assert raised.value.code == code, raised.value
