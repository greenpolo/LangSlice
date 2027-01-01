"""The one way a test expects a refusal: by its words."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import pytest

from langslice.core.refusal import RefusedError


@contextmanager
def refused(match: str | None = None) -> Generator[pytest.ExceptionInfo[RefusedError], None, None]:
    """The block is refused in words that hold *match*; the refusal is yielded for its facts."""
    with pytest.raises(RefusedError, match=match) as raised:
        yield raised
