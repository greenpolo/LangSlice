"""``langslice job FOLDER COMMAND [arguments]``: the main agent's commands on one job folder.

``snapshot``, ``compare`` and ``put-back`` are the fresh-eyes review's steps
(:class:`~langslice.job.project.ProjectReview`)."""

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

from pydantic import JsonValue

from langslice.cli.job.envelope import (
    EXIT_INTERNAL,
    Artifact,
    Envelope,
    Failed,
    JobParser,
    Ok,
    Refusal,
    emit,
    invalid,
    stdout_to_stderr,
)
from langslice.core.refusal import RefusedError
from langslice.job import library_copy
from langslice.job.folder.events import CliCall
from langslice.job.folder.layout import JobLayout
from langslice.job.folder.opening import NoJobError, find
from langslice.verbs.handle import JobHandle

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas

logger = logging.getLogger(__name__)
HELP_FLAGS = frozenset({"--help", "-h"})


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


def add_job_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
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
    if args.verb.strip().replace("-", "_") == "python" and not HELP_FLAGS & set(args.rest[:1]):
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
    """One command; never raises. Each call is a ``call`` line of the job's event log."""
    started = time.perf_counter()
    name = verb.strip().replace("-", "_")
    try:
        envelope = _execute(folder, name, rest, atlas_loader=atlas_loader)
    except Refusal as refusal:
        envelope = refusal.envelope
    except RefusedError as refusal:
        facts = {k: v for k, v in refusal.facts.items() if k != "message"}
        envelope = Failed(message=refusal.message, result=facts or None)
    except Exception as exc:
        logger.exception("langslice job %s %s failed", folder, verb)
        envelope = Failed(message=f"{type(exc).__name__}: {exc}", exit=EXIT_INTERNAL)
    try:
        layout = JobLayout(find(folder))
    except (NoJobError, OSError, ValueError):
        return envelope
    match envelope:
        case Failed(message=message):
            said: dict[str, JsonValue] = {"ok": False, "message": message, "warnings": 0}
        case Ok(warnings=warnings):
            said = {"ok": True, "warnings": len(warnings)}
    artifacts: list[JsonValue] = (
        [item.path for item in envelope.artifacts] if isinstance(envelope, Ok) else []
    )
    seconds = round(time.perf_counter() - started, 3)
    outcome: dict[str, JsonValue] = {
        **said,
        "exit": envelope.exit,
        "artifacts": artifacts,
        "seconds": seconds,
    }
    layout.log(CliCall(door="cli", tool=name, args=tuple(rest), outcome=outcome))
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
    if name == "launch":
        return launch(folder, rest, atlas_loader=atlas_loader)
    if name == "env":
        from langslice.cli.job import environment

        return environment.command(_layout(folder), list(rest))
    from langslice.verbs.handle import open_folder

    try:
        handle = open_folder(folder, atlas_loader=atlas_loader, emit=progress, door="cli")
    except NoJobError as exc:
        raise Refusal(invalid(str(exc))) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise Refusal(Failed(message=str(exc))) from exc
    return REVIEW_COMMANDS[name](handle, rest)


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _layout(folder: str) -> JobLayout:
    try:
        return JobLayout(find(folder))
    except NoJobError as exc:
        raise Refusal(invalid(str(exc))) from exc


def launch(
    folder: str, rest: list[str], *, atlas_loader: Callable[[str], BrainAtlas] | None = None
) -> Envelope:
    """``launch``: the prompt that launches the registering agent, saved in ``logs/launches/``."""
    from langslice.cli.job.launch import ROLE, launch_prompt, save

    JobParser(prog="langslice job FOLDER launch", add_help=False).parse_args(rest)
    layout = _layout(folder)
    try:
        library = library_copy.make_copy(layout.folder)
        prompt = launch_prompt([layout.folder], layout, atlas_loader=atlas_loader, library=library)
    except ImportError as exc:
        return Failed(
            message=f"The {ROLE} prompt needs the `mcp` package ({exc}); install it in "
            "LangSlice's environment (pip install mcp).",
        )
    except (LookupError, OSError, ValueError, subprocess.SubprocessError) as exc:
        return Failed(message=str(exc))
    saved = save(layout, ROLE, prompt)
    return Ok(
        result={
            "role": ROLE,
            "job_folder": str(layout.folder),
            "library": str(library),
            "prompt": prompt,
        },
        artifacts=(Artifact(str(saved), "launch"),),
    )


def snapshot(handle: JobHandle, rest: list[str]) -> Envelope:
    """``snapshot``: the brain as it stands, saved to a file in ``scratch/review/``."""
    from langslice.job.looking.compare import save_snapshot

    JobParser(prog="langslice job FOLDER snapshot", add_help=False).parse_args(rest)
    return Ok(result={"snapshot": str(save_snapshot(handle.job))})


def compare(handle: JobHandle, rest: list[str]) -> Envelope:
    """``compare SNAPSHOT``: the blind pairs of the sections changed since *SNAPSHOT*."""
    from langslice.job.looking.compare import blind_pairs
    from langslice.verbs.prompt import judge_prompt

    parser = JobParser(prog="langslice job FOLDER compare", add_help=False)
    parser.add_argument("snapshot")
    compared = blind_pairs(handle.job, handle.workspace, parser.parse_args(rest).snapshot)
    pairs = compared.pairs
    result = {
        "pairs": [{"section": p.section, "A": str(p.a), "B": str(p.b)} for p in pairs],
        "judge": judge_prompt([(p.section, p.a, p.b) for p in pairs]) if pairs else "",
        "key": {p.section: p.now for p in pairs},
        "unchanged": compared.same,
    }
    warnings = [f"{section}: not drawn: {why}" for section, why in compared.failed.items()]
    if not pairs:
        warnings.append("No section changed since the snapshot: there is nothing to compare.")
    artifacts = tuple(Artifact(str(path), "picture") for p in pairs for path in (p.a, p.b))
    return Ok(result=result, artifacts=artifacts, warnings=tuple(warnings))


def put_back(handle: JobHandle, rest: list[str]) -> Envelope:
    """``put-back SNAPSHOT SECTION ...``: those sections as the snapshot held them, one write."""
    from langslice.job.changing.put_back import NotPutBack, PutBack
    from langslice.job.changing.put_back import put_back as put_sections_back

    parser = JobParser(prog="langslice job FOLDER put-back", add_help=False)
    parser.add_argument("snapshot")
    parser.add_argument("sections", nargs="+")
    args = parser.parse_args(rest)
    rows: list[dict[str, object]] = []
    warnings: list[str] = []
    for row in put_sections_back(handle.job, args.snapshot, args.sections):
        match row:
            case PutBack(id=section, unchanged=unchanged):
                rows.append(
                    {"id": section, "status": "ok", **({"unchanged": True} if unchanged else {})}
                )
            case NotPutBack(id=section, refusal=refusal):
                rows.append(refusal.payload(section_id=section))
                warnings.append(f"{section}: {refusal.message}")
    return Ok(result={"results": rows}, warnings=tuple(warnings))


REVIEW_COMMANDS: dict[str, Callable[[JobHandle, list[str]], Envelope]] = {
    "snapshot": snapshot,
    "compare": compare,
    "put_back": put_back,
}
