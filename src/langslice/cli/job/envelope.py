"""The agent CLI's answer: one JSON envelope on stdout, an exit code.

Every ``langslice job FOLDER COMMAND`` prints exactly one JSON object on stdout and nothing else;
progress and logs go to stderr. Exit codes: 0 ok, 2 bad arguments (``BAD_ARGUMENT``, ``NOT_FOUND``),
3 refused by the job, 4 internal error. Pictures are saved in the job folder and listed under
``artifacts``; ``picture_files`` repeats the JPEGs' paths, second in the envelope, where an agent
reading the reply sees them first."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from langslice.core.refusal import RefusalCode

PICTURE_KINDS = ("view", "opening")

EXIT_OK = 0
EXIT_ARGUMENTS = 2
EXIT_REFUSED = 3
EXIT_INTERNAL = 4

ARGUMENT_CODES = frozenset({RefusalCode.BAD_ARGUMENT, RefusalCode.NOT_FOUND})


def exit_code(code: str) -> int:
    """The exit code of a refusal *code*."""
    return EXIT_ARGUMENTS if code in ARGUMENT_CODES else EXIT_REFUSED


@dataclass
class Envelope:
    """One answer (see the module text)."""

    ok: bool = True
    result: Any = None
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    next: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None
    exit: int = EXIT_OK

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": self.ok}
        pictures = [
            str(item.get("path")) for item in self.artifacts if item.get("kind") in PICTURE_KINDS
        ]
        if pictures:
            out["picture_files"] = pictures
        out.update(
            {
                "result": self.result,
                "artifacts": self.artifacts,
                "warnings": self.warnings,
                "next": self.next,
            }
        )
        if self.error is not None:
            out["error"] = self.error
        return out

    @classmethod
    def failure(
        cls,
        code: str,
        message: str = "",
        *,
        exit: int | None = None,
        result: Any = None,
    ) -> Envelope:
        """A refused or failed call."""
        error: dict[str, Any] = {"code": code, "message": message}
        return cls(
            ok=False,
            result=result,
            exit=exit if exit is not None else exit_code(code),
            error=error,
            next=[],
        )


def dumps(envelope: Envelope) -> str:
    """The envelope as one line of JSON."""
    return json.dumps(envelope.to_dict(), default=str, ensure_ascii=True)


def emit(envelope: Envelope) -> int:
    """Print the envelope on stdout; its exit code."""
    sys.stdout.write(dumps(envelope) + "\n")
    sys.stdout.flush()
    return envelope.exit


@contextlib.contextmanager
def stdout_to_stderr() -> Iterator[None]:
    """Everything printed to stdout in the block lands on stderr, so stdout holds the envelope
    alone."""
    sys.stdout.flush()
    saved: int | None = None
    try:
        fd = sys.stdout.fileno()
        saved = os.dup(fd)
        os.dup2(sys.stderr.fileno(), fd)
    except (AttributeError, OSError, io.UnsupportedOperation):
        saved = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        sys.stdout.flush()
        if saved is not None:
            os.dup2(saved, sys.stdout.fileno())
            os.close(saved)


class Refusal(Exception):
    """Carry a command's own refusal out of a call, its envelope made where it is raised."""

    def __init__(self, envelope: Envelope) -> None:
        super().__init__(envelope.error)
        self.envelope = envelope


class JobParser(argparse.ArgumentParser):
    """argparse that raises instead of exiting (the envelope reports it)."""

    def error(self, message: str) -> typing.NoReturn:
        usage = " ".join(self.format_usage().removeprefix("usage:").split())
        raise Refusal(Envelope.failure(RefusalCode.BAD_ARGUMENT, f"{message}. Usage: {usage}"))
