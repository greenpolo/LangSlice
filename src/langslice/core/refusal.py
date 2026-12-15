"""The refusal: what LangSlice answers when it cannot do what it was asked."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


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


class RefusalCode(TextEnum):
    """Every refusal code, once, with its meaning.

    ``BAD_ARGUMENT``
        The call's arguments are wrong: a bad value or shape, an unknown mode,
        option or key, too many of something, a value out of range.
    ``NOT_FOUND``
        A named thing does not exist: a section, picture, region, image, mask,
        registration, layer, path, job or run.
    ``BUSY``
        Something else holds what the call needs: a job lock that timed out.
    ``STALE_INPUT``
        What the call computed from changed underneath it, or a saved thing no
        longer matches the section.
    ``PRECONDITION``
        The job is not in the state the call needs: no transform yet, no
        deformation, a deformation already held, an opening not read, nothing
        to export, no sides on this plane.
    ``GATE_REFUSED``
        A submit gate refused: missing positions, transforms or deformations,
        a strict interval, interval breaks that are not supported.
    ``TOOL_OFF``
        The tool or verb is not offered in this job or at this door.
    ``ENGINE_UNAVAILABLE``
        An engine or its weights cannot be loaded or reached.
    ``FIT_FAILED``
        An engine ran and failed, or produced an unusable result.
    ``IO_ERROR``
        Reading or writing a file failed: a render, a record.
    ``INTERNAL``
        A fault in LangSlice, or an unexpected exception
        answered by the tool pipeline.
    """

    BAD_ARGUMENT = "BAD_ARGUMENT"
    NOT_FOUND = "NOT_FOUND"
    BUSY = "BUSY"
    STALE_INPUT = "STALE_INPUT"
    PRECONDITION = "PRECONDITION"
    GATE_REFUSED = "GATE_REFUSED"
    TOOL_OFF = "TOOL_OFF"
    ENGINE_UNAVAILABLE = "ENGINE_UNAVAILABLE"
    FIT_FAILED = "FIT_FAILED"
    IO_ERROR = "IO_ERROR"
    INTERNAL = "INTERNAL"


class RefusedError(Exception):
    """A call refused, with nothing written.

    Its name ends in ``Error`` so a script that stops on one ends its output
    with ``langslice.core.refusal.RefusedError: <message>``, a line that
    whatever watches the script for ``Error`` finds.

    Parameters
    ----------
    code
        The reason, a :class:`RefusalCode` member.
    message
        What was attempted, what was found and what to do; it stands right
        after the code in the reply. Give ``message=`` among the facts instead
        to place it there.
    **facts
        The plain facts behind it (the ids, the allowed values), in the
        reply's order. ``status`` among them is the reply's status word:
        ``error`` (the call could not run; the default) or ``refused`` (a
        gate: the call is valid but the job is not ready, as the opening
        pages' gate and the submit gates).
    """

    def __init__(
        self,
        code: str,
        message: str = "",
        /,
        **facts: Any,
    ) -> None:
        told: dict[str, object] = {"message": message} if message else {}
        told.update(facts)
        status = told.pop("status", ReplyStatus.ERROR)
        self.code = code
        self.status = str(status)
        self.facts = told
        super().__init__(self.message or code)

    def __reduce__(self) -> tuple[Any, tuple[str, str, dict[str, object]]]:
        """Pickle code, status and facts, so a refusal from the engine service arrives whole."""
        return _refused, (self.code, self.status, self.facts)

    @property
    def message(self) -> str:
        """Return the refusal's message, empty when it has none."""
        text = self.facts.get("message")
        return text if isinstance(text, str) else ""

    @classmethod
    def from_exception(cls, error: BaseException) -> RefusedError:
        """Return the ``INTERNAL`` refusal an unexpected exception is answered with.

        The message is the exception's class name, then its text.
        """
        return cls(RefusalCode.INTERNAL, message=f"{type(error).__name__}: {error}")

    def payload(self, *, section_id: str | None = None) -> dict[str, object]:
        """Return the reply every door answers with.

        It holds ``status``, ``error`` (the code), then the facts. *section_id*
        is the filename of a per-section row, which has its ``id`` first;
        None for the reply to a whole call.
        """
        reply: dict[str, object] = {"status": self.status, "error": self.code}
        reply.update(self.facts)
        if section_id is None:
            return reply
        return {"id": section_id, **reply}


def _refused(code: str, status: str, facts: dict[str, object]) -> RefusedError:
    return RefusedError(code, status=status, **facts)
