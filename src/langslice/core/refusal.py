"""The refusal: what LangSlice answers when it cannot do what it was asked."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Literal

from langslice.core.jsonable import Json


class TextEnum(StrEnum):
    """A string enum whose ``repr`` is the value's, so a reply prints as plain text."""

    def __repr__(self) -> str:
        return repr(self.value)


class ReplyStatus(TextEnum):
    """The ``status`` word of a reply or a per-section row."""

    OK = "ok"
    ERROR = "error"
    REFUSED = "refused"


FAILED_STATUSES = (ReplyStatus.ERROR, ReplyStatus.REFUSED)


class RefusedError(Exception):
    """A call refused, with nothing written.

    Its name ends in ``Error`` so a script that stops on one ends its output
    with ``langslice.core.refusal.RefusedError: <message>``, a line that
    whatever watches the script for ``Error`` finds.

    Parameters
    ----------
    message
        What was attempted, what was found and what to do: the one thing a
        caller reads, so it names the reason.
    status
        ``error`` (the call could not run) or ``refused`` (the call is valid
        but the job is not ready).
    **facts
        The plain facts behind it (the ids, the allowed values).
    """

    def __init__(
        self,
        message: str,
        *,
        status: Literal["error", "refused"] = "error",
        **facts: Json,
    ) -> None:
        self.message = message
        self.status = ReplyStatus(status)
        self.facts: dict[str, Json] = {"message": message, **facts}
        super().__init__(message)

    def __reduce__(self) -> tuple[Callable[..., RefusedError], tuple[str, dict[str, Json]]]:
        """Pickle status and facts, so a refusal from the engine service arrives whole."""
        return refusal_from, (self.status.value, self.facts)

    def payload(self, *, section_id: str | None = None) -> dict[str, object]:
        """Return ``status`` then the facts, ``message`` first; ``id`` first for a section row."""
        reply: dict[str, object] = {"status": self.status.value, **self.facts}
        return reply if section_id is None else {"id": section_id, **reply}


def refusal_from(status: Literal["error", "refused"], facts: Mapping[str, Json]) -> RefusedError:
    """Rebuild a refusal from its status and the ``facts`` it was stored with."""
    rest = dict(facts)
    return RefusedError(str(rest.pop("message", "")), status=status, **rest)
