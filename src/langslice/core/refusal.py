"""The refusal: what LangSlice answers when it cannot do what it was asked."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

from langslice.core.jsonable import Json

RefusalStatus = Literal["error", "refused"]


class RefusedError(Exception):
    """A call refused, with nothing written: *message* says what was attempted, what was found
    and what to do; *status* is ``error`` (the call could not run) or ``refused`` (valid, but the
    job is not ready); *facts* are the plain facts behind it. The name ends in ``Error`` so a
    script that stops on one prints a line a watcher of ``Error`` finds."""

    def __init__(self, message: str, *, status: RefusalStatus = "error", **facts: Json) -> None:
        self.message = message
        self.status: RefusalStatus = status
        self.facts: dict[str, Json] = {"message": message, **facts}
        super().__init__(message)

    def __reduce__(
        self,
    ) -> tuple[Callable[..., RefusedError], tuple[RefusalStatus, dict[str, Json]]]:
        """Pickle status and facts, so a refusal from the engine service arrives whole."""
        return refusal_from, (self.status, self.facts)

    def payload(self, *, section_id: str | None = None) -> dict[str, object]:
        """``status`` then the facts, ``message`` first; ``id`` first for a section row."""
        reply: dict[str, object] = {"status": self.status, **self.facts}
        return reply if section_id is None else {"id": section_id, **reply}


def refusal_from(status: RefusalStatus, facts: Mapping[str, Json]) -> RefusedError:
    """Rebuild a refusal from its status and the ``facts`` it was stored with."""
    rest = dict(facts)
    return RefusedError(str(rest.pop("message", "")), status=status, **rest)
