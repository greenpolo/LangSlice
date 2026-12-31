"""``langslice job FOLDER COMMAND [arguments]``: the main agent's commands on one job folder."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import textwrap
import time
from typing import Any

from langslice.cli.job.envelope import (
    EXIT_INTERNAL,
    Envelope,
    JobParser,
    Refusal,
    dumps,
    emit,
    stdout_to_stderr,
)
from langslice.core.refusal import RefusalCode
from langslice.job import library_copy
from langslice.job.folder.lock import JobBusy
from langslice.verbs.jobs import Opened

logger = logging.getLogger(__name__)

JOB_COMMANDS: dict[str, str] = {
    "launch": "The exact prompt that launches the registering subagent "
    "(`result.prompt`, `result.role` is `register`): pass the prompt unchanged as its "
    "whole prompt. The subagent has the MCP tools and a shell for scripts of its own "
    "(the launch makes the job's Python environment); the prompt is also saved in "
    "logs/launches/. Run it again for each launch: it reflects the job as it stands.",
    "env [install PACKAGE ...|remove]": "The job's own Python environment (made when "
    "missing; it also imports LangSlice's packages): its python, and `install` puts "
    "pip packages in it, listed in scripts/requirements.txt; `remove` deletes it and "
    "keeps that list, from which `env` rebuilds it.",
    "python SCRIPT [ARGS ...] | python -c CODE": "Run your own Python script, or a line of "
    "code, with the job's environment's python (`env`, made when missing): its output and "
    "exit code are the script's.",
    "snapshot": "Save the brain as it stands (every section's position, cutting angles, "
    "orientation, transform and deformation) to a file in scratch/review/, before a fix the "
    "fresh-eyes review asks for (`result.snapshot`).",
    "compare SNAPSHOT": "Draw each section that changed since SNAPSHOT twice, as it stands "
    "and as the snapshot held it, as A and B in a random order (`result.pairs`, picture "
    "files beside the snapshot), and print the prompt of the reviewer that judges them "
    "(`result.judge`) and which letter is the section as it stands (`result.key`, for you "
    "alone). Writes nothing to the job.",
    "put_back SNAPSHOT SECTION [SECTION ...]": "Put those sections back as SNAPSHOT held "
    "them, as one write.",
}
HELP_FLAGS = frozenset({"--help", "-h"})


def command_names() -> list[str]:
    """The job commands by name."""
    return [key.split()[0] for key in JOB_COMMANDS]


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
        f"  {key}\n"
        + textwrap.fill(text, width=90, initial_indent="    ", subsequent_indent="    ")
        for key, text in JOB_COMMANDS.items()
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


def execute(folder: str, verb: str, rest: list[str], *, atlas_loader: Any = None) -> Envelope:
    """One command (see the module text); never raises. Every call on a job is logged."""
    started = time.perf_counter()
    name = canonical_verb(verb)
    try:
        envelope = _execute(folder, name, rest, atlas_loader=atlas_loader)
    except Refusal as refusal:
        envelope = refusal.envelope
    except JobBusy as exc:
        envelope = Envelope.failure(RefusalCode.BUSY, str(exc))
    except Exception as exc:
        logger.exception("langslice job %s %s failed", folder, verb)
        envelope = Envelope.failure(
            RefusalCode.INTERNAL, f"{type(exc).__name__}: {exc}", exit=EXIT_INTERNAL
        )
    record(folder, name, rest, envelope, seconds=time.perf_counter() - started)
    return envelope


def _execute(folder: str, name: str, rest: list[str], *, atlas_loader: Any) -> Envelope:
    if name not in command_names():
        commands = ", ".join(command_names()).replace("_", "-")
        return Envelope.failure(
            RefusalCode.BAD_ARGUMENT,
            f"No command {name.replace('_', '-')!r}. The commands: {commands} "
            "(`langslice job --help`). A script reads and changes the job through "
            "`langslice.open_job(FOLDER)`.",
        )
    if HELP_FLAGS & set(rest):
        key = next(key for key in JOB_COMMANDS if key.split()[0] == name)
        return Envelope(
            result={"command": name, "usage": f"langslice job FOLDER {key}"},
            next=[JOB_COMMANDS[key]],
        )
    if name == "launch":
        return launch(folder, rest, atlas_loader=atlas_loader)
    if name == "env":
        from langslice.cli.job import environment as jobenv
        from langslice.job.folder.layout import JobLayout
        from langslice.job.folder.opening import NoJob, find

        try:
            layout = JobLayout(find(folder))
        except NoJob as exc:
            return Envelope.failure(RefusalCode.NOT_FOUND, str(exc))
        return jobenv.command(layout, list(rest))
    return _review(folder, name, rest, atlas_loader=atlas_loader)


def _review(folder: str, name: str, rest: list[str], *, atlas_loader: Any) -> Envelope:
    """One of the fresh-eyes review's commands (:mod:`langslice.cli.job.review`)."""
    from langslice.cli.job import review

    opened = _open(folder, atlas_loader=atlas_loader)
    try:
        return review.run(opened, name, rest)
    finally:
        opened.close()


def record(
    folder: str,
    verb: str,
    rest: list[str],
    envelope: Envelope,
    *,
    seconds: float,
) -> None:
    """Log one call in the job folder (a ``call`` line of ``logs/events.jsonl``); never raises.

    It holds the command, arguments, outcome and message, artifact paths, and ``reply``, the
    envelope as printed, kept in ``logs/replies/``."""
    from langslice.job.folder.layout import JobLayout
    from langslice.job.folder.opening import NoJob, find
    from langslice.verbs.call_log import log_call, save_reply

    try:
        layout = JobLayout(find(folder))
    except (NoJob, OSError, ValueError):
        return
    try:
        kept = save_reply(layout, verb, dumps(envelope))
        outcome: dict[str, Any] = {
            "ok": envelope.ok,
            "exit": envelope.exit,
            **(
                {"error": envelope.error.get("code"), "message": envelope.error.get("message")}
                if envelope.error
                else {}
            ),
            "warnings": len(envelope.warnings),
            "artifacts": [str(item.get("path")) for item in envelope.artifacts],
            "seconds": round(seconds, 3),
        }
        log_call(
            layout,
            verb,
            rest,
            outcome=outcome,
            reply=layout.relative(kept) if kept is not None else None,
        )
    except Exception:
        logger.warning("Could not log the call %s %s", folder, verb, exc_info=True)


def _open(folder: str, *, atlas_loader: Any) -> Opened:
    from langslice.job.folder.opening import NoJob
    from langslice.verbs.jobs import open_folder

    try:
        return open_folder(folder, atlas_loader=atlas_loader, emit=progress, door="cli")
    except NoJob as exc:
        raise Refusal(Envelope.failure(RefusalCode.NOT_FOUND, str(exc))) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise Refusal(Envelope.failure(RefusalCode.IO_ERROR, str(exc))) from exc


def launch(folder: str, rest: list[str], *, atlas_loader: Any = None) -> Envelope:
    """``launch``: the prompt that launches the registering agent, saved in ``logs/launches/``."""
    from langslice.cli.job import launch as launches
    from langslice.job.folder.layout import JobLayout
    from langslice.job.folder.opening import NoJob, find

    JobParser(prog="langslice job FOLDER launch", add_help=False).parse_args(rest)
    try:
        layout = JobLayout(find(folder))
    except NoJob as exc:
        return Envelope.failure(RefusalCode.NOT_FOUND, str(exc))
    role = launches.ROLE
    try:
        library = library_copy.make_copy(layout.folder)
        prompt = launches.launch_prompt(
            [layout.folder], layout, atlas_loader=atlas_loader, library=library
        )
    except ImportError as exc:
        return Envelope.failure(
            RefusalCode.ENGINE_UNAVAILABLE,
            f"The {role} prompt needs the `mcp` package ({exc}); install it in LangSlice's "
            "environment (pip install mcp).",
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return Envelope.failure(RefusalCode.IO_ERROR, str(exc))
    saved = launches.save(layout, role, prompt)
    return Envelope(
        result={
            "role": role,
            "job_folder": str(layout.folder),
            "library": str(library),
            "prompt": prompt,
        },
        artifacts=[{"path": str(saved), "kind": "launch"}],
    )


__all__ = ["add_job_parser", "execute", "run"]
