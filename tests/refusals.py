"""The one way a test expects a refusal: by its words."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from langslice.core.refusal import RefusedError


@contextmanager
def refused(match: str | None = None) -> Iterator[pytest.ExceptionInfo[RefusedError]]:
    """The block is refused in words that hold *match*, and a refusal always has words; the
    refusal is yielded for a test that also reads its facts."""
    with pytest.raises(RefusedError, match=match) as raised:
        yield raised
    assert raised.value.message, "a refusal says why in words"
