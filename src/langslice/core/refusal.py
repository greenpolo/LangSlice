"""The refusal: what LangSlice answers when it cannot do what it was asked."""

from __future__ import annotations

from collections.abc import Callable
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
        caller reads, so it names the reason. Give ``message=`` among the
        facts instead to place it there.
    status
        The reply's status word: ``error`` (the call could not run) or
        ``refused`` (a gate: the call is valid but the job is not ready).
    **facts
        The plain facts behind it (the ids, the allowed values), in the
        reply's order.
    """

    def __init__(
        self,
        message: str = "",
        /,
        *,
        status: Literal["error", "refused"] = "error",
        **facts: Json,
    ) -> None:
        self.status = ReplyStatus(status)
        self.facts: dict[str, Json] = {"message": message, **facts} if message else dict(facts)
        super().__init__(self.message)

    def __reduce__(self) -> tuple[Callable[..., RefusedError], tuple[str, dict[str, Json]]]:
        """Pickle status and facts, so a refusal from the engine service arrives whole."""
        return _refused, (self.status.value, self.facts)

    @property
    def message(self) -> str:
        """Return the refusal's message, empty when it has none."""
        text = self.facts.get("message")
        return text if isinstance(text, str) else ""

    def payload(self, *, section_id: str | None = None) -> dict[str, object]:
        """Return the reply every door answers with.

        It holds ``status``, then the facts, ``message`` first. *section_id*
        is the filename of a per-section row, which has its ``id`` first;
        None for the reply to a whole call.
        """
        reply: dict[str, object] = {"status": self.status.value, **self.facts}
        return reply if section_id is None else {"id": section_id, **reply}


def _refused(status: Literal["error", "refused"], facts: dict[str, Json]) -> RefusedError:
    return RefusedError(status=status, **facts)
