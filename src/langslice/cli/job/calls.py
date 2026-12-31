"""``langslice job FOLDER COMMAND [arguments]``: the main agent's commands on one job folder."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from langslice.cli.job.envelope import (
    EXIT_INTERNAL,
    Artifact,
    Envelope,
    Failed,
    JobParser,
    Ok,
    Refusal,
    emit,
    failure,
    invalid,
    stdout_to_stderr,
)
from langslice.job import library_copy
from langslice.job.folder.layout import JobLayout
from langslice.job.folder.opening import NoJob, find
from langslice.verbs.handle import JobHandle

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Command:
    """A job command: how it is called and what it does."""

    usage: str
    about: str


COMMANDS: dict[str, Command] = {
    "launch": Command(
        "launch",
        "The exact prompt that launches the registering subagent (`result.prompt`, "
        "`result.role` is `register`): pass the prompt unchanged as its whole prompt. The "
        "subagent has the MCP tools and a shell for scripts of its own (the launch makes the "
        "job's Python environment); the prompt is also saved in logs/launches/. Run it again "
        "for each launch: it reflects the job as it stands.",
    ),
    "env": Command(
        "env",
        "The job's own Python environment (made when missing; it also imports LangSlice's "
        "packages): its python.",
    ),
    "python": Command(
        "python SCRIPT [ARGS ...] | python -c CODE",
        "Run your own Python script, or a line of code, with the job's environment's python "
        "(`env`, made when missing): its output and exit code are the script's.",
    ),
    "snapshot": Command(
        "snapshot",
        "Save the brain as it stands (every section's position, cutting angles, orientation, "
        "transform and deformation) to a file in scratch/review/, before a fix the fresh-eyes "
        "review asks for (`result.snapshot`).",
    ),
    "compare": Command(
        "compare SNAPSHOT",
        "Draw each section that changed since SNAPSHOT twice, as it stands and as the "
        "snapshot held it, as A and B in a random order (`result.pairs`, picture files beside "
        "the snapshot), and print the prompt of the reviewer that judges them (`result.judge`) "
        "and which letter is the section as it stands (`result.key`, for you alone). Writes "
        "nothing to the job.",
    ),
    "put_back": Command(
        "put_back SNAPSHOT SECTION [SECTION ...]",
        "Put those sections back as SNAPSHOT held them, as one write.",
    ),
}
HELP_FLAGS = frozenset({"--help", "-h"})


def canonical_verb(name: str) -> str:
    """A command's name from what a caller typed (kebab-case accepted)."""
    return name.strip().replace("-", "_")


def progress(message: str) -> None:
    """The job's progress lines: stderr, never stdout."""
    print(message, file=sys.stderr, flush=True)


def add_job_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """``langslice job FOLDER COMMAND [arguments]`` (:func:`run`)."""
    commands = "\n".join(
        f"  {command.usage}\n"
        + textwrap.fill(command.about, width=90, initial_indent="    ", subsequent_indent="    ")
        for command in COMMANDS.values()
    )
    p = subparsers.add_parser(
        "job",
        help="One command on a job folder, JSON on stdout (for a coding agent)",
        description="One command on a LangSlice job folder, JSON on stdout. COMMAND is one "
        "of:\n\n" + commands,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("folder", help="The job folder, or the image folder beside it")
    p.add_argument("verb", metavar="COMMAND", help="A command, as listed above")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="The command's own arguments")


def run(args: argparse.Namespace) -> int:
    if canonical_verb(args.verb) == "python" and not HELP_FLAGS & set(args.rest[:1]):
        from langslice.cli.job.environment import python

        return python(args.folder, list(args.rest))
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    with stdout_to_stderr():
        envelope = execute(args.folder, args.verb, list(args.rest))
    return emit(envelope)


def execute(
    folder: str,
    verb: str,
    rest: list[str],
    *,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
) -> Envelope:
    """One command (see the module text); never raises. Every call on a job is logged."""
    started = time.perf_counter()
    name = canonical_verb(verb)
    try:
        envelope = _execute(folder, name, rest, atlas_loader=atlas_loader)
    except Refusal as refusal:
        envelope = refusal.envelope
    except Exception as exc:
        logger.exception("langslice job %s %s failed", folder, verb)
        envelope = failure(f"{type(exc).__name__}: {exc}", exit=EXIT_INTERNAL)
    record(folder, name, rest, envelope, seconds=time.perf_counter() - started)
    return envelope


def _execute(
    folder: str, name: str, rest: list[str], *, atlas_loader: Callable[[str], BrainAtlas] | None
) -> Envelope:
    command = COMMANDS.get(name)
    if command is None:
        commands = ", ".join(COMMANDS).replace("_", "-")
        return invalid(
            f"No command {name.replace('_', '-')!r}. The commands: {commands} "
            "(`langslice job --help`). A script reads and changes the job through "
            "`langslice.open_job(FOLDER)`.",
        )
    if HELP_FLAGS & set(rest):
        usage = f"langslice job FOLDER {command.usage}"
        return Ok(result={"command": name, "usage": usage, "about": command.about})
    match name:
        case "launch":
            return launch(folder, rest, atlas_loader=atlas_loader)
        case "env":
            from langslice.cli.job import environment

            return environment.command(_layout(folder), list(rest))
        case _:
            return _review(folder, name, rest, atlas_loader=atlas_loader)


def _layout(folder: str) -> JobLayout:
    try:
        return JobLayout(find(folder))
    except NoJob as exc:
        raise Refusal(invalid(str(exc))) from exc


def _review(
    folder: str, name: str, rest: list[str], *, atlas_loader: Callable[[str], BrainAtlas] | None
) -> Envelope:
    """One of the fresh-eyes review's commands (:mod:`langslice.cli.job.review`)."""
    from langslice.cli.job import review

    opened = _open(folder, atlas_loader=atlas_loader)
    try:
        return review.run(opened, name, rest)
    finally:
        opened.close()


def record(folder: str, verb: str, rest: list[str], envelope: Envelope, *, seconds: float) -> None:
    """Log one call in the job folder (a ``call`` line of ``logs/events.jsonl``); never raises.

    It holds the command, its arguments and the outcome: whether it answered, its exit code,
    its message, the count of warnings, the artifact paths and the seconds it took."""
    from langslice.job.folder.events import CliCall

    try:
        layout = JobLayout(find(folder))
    except (NoJob, OSError, ValueError):
        return
    match envelope:
        case Failed(message=message):
            said: dict[str, object] = {"ok": False, "message": message, "warnings": 0}
            artifacts: list[str] = []
        case Ok(warnings=warnings):
            said = {"ok": True, "warnings": len(warnings)}
            artifacts = [item.path for item in envelope.artifacts]
    outcome = {**said, "exit": envelope.exit, "artifacts": artifacts, "seconds": round(seconds, 3)}
    layout.log(CliCall(door="cli", tool=verb, args=tuple(rest), outcome=outcome))


def _open(folder: str, *, atlas_loader: Callable[[str], BrainAtlas] | None) -> JobHandle:
    from langslice.verbs.handle import open_folder

    try:
        return open_folder(folder, atlas_loader=atlas_loader, emit=progress, door="cli")
    except NoJob as exc:
        raise Refusal(invalid(str(exc))) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise Refusal(failure(str(exc))) from exc


def launch(
    folder: str, rest: list[str], *, atlas_loader: Callable[[str], BrainAtlas] | None = None
) -> Envelope:
    """``launch``: the prompt that launches the registering agent, saved in ``logs/launches/``."""
    from langslice.cli.job import launch as launches

    JobParser(prog="langslice job FOLDER launch", add_help=False).parse_args(rest)
    layout = _layout(folder)
    role = launches.ROLE
    try:
        library = library_copy.make_copy(layout.folder)
        prompt = launches.launch_prompt(
            [layout.folder], layout, atlas_loader=atlas_loader, library=library
        )
    except ImportError as exc:
        return failure(
            f"The {role} prompt needs the `mcp` package ({exc}); install it in LangSlice's "
            "environment (pip install mcp).",
        )
    except (LookupError, OSError, ValueError, subprocess.SubprocessError) as exc:
        return failure(str(exc))
    saved = launches.save(layout, role, prompt)
    return Ok(
        result={
            "role": role,
            "job_folder": str(layout.folder),
            "library": str(library),
            "prompt": prompt,
        },
        artifacts=(Artifact(str(saved), "launch"),),
    )


__all__ = ["add_job_parser", "execute", "run"]
