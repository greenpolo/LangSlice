"""``langslice job FOLDER COMMAND [arguments]``: one command on a job folder, for agents.

The agent CLI: the tools of a session that sets a job up and checks it
(:data:`langslice.cli.job.catalog.CLI_VERBS`: ``status``, ``review-comments``,
``export-maps``, snake case accepted; any other tool is a registration tool
and is refused, ``TOOL_OFF``), plus ``init`` (create the job for a folder of
images), ``launch --role ROLE`` (the launch prompt of a registration subagent,
:mod:`langslice.cli.job.launch`), ``schema``, ``runs [ID]``, ``wait [ID]``
(background runs), ``env`` and ``python``. FOLDER is the job folder or the
image folder beside it.

A tool's arguments are flags (:func:`langslice.cli.job.parsers.verb_parser`):
``export-maps --sections NAME ... --full-resolution``. Options:
``--dry-run`` (``export-maps`` lists the files it would write and writes none;
not with ``--background``), ``--background`` (answer at once with a run id;
without it a long tool runs as a background run all the same where a process
may outlive its command, the call waiting up to ``background.WAIT_S`` for it,
:func:`_detached`), ``--verbose`` (the whole reply: whole-stack rows, the
descriptions written for a model), ``--timeout SECONDS`` (``wait``).

Each call opens the job as it stands on disk (``langslice.toolbox.jobs.open_folder``), runs
the verb through the same tool a running agent has and closes it, so a call
sees what a running agent has written (``Job.sync``). The answer is the JSON
envelope of :mod:`langslice.cli.job.envelope` on stdout; anything a
library prints goes to stderr.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from langslice.cli.job import background
from langslice.cli.job.catalog import (
    CLI_VERBS,
    canonical_verb,
    command_names,
    describe,
    schema,
)
from langslice.cli.job.envelope import (
    EXIT_INTERNAL,
    EXIT_OK,
    EXIT_REFUSED,
    Envelope,
    dumps,
    emit,
    stdout_to_stderr,
)
from langslice.cli.job.parsers import (
    JobParser,
    Refusal,
    flag_parser,
    verb_arguments,
    verb_flags,
    verb_parser,
)
from langslice.core.refusal import FAILED_STATUSES, RefusalCode, ReplyStatus
from langslice.handle.reference import write_library
from langslice.job.folder.lock import JobBusy
from langslice.toolbox.jobs import Opened
from langslice.toolbox.served import SERVED
from langslice.tools.descriptions.door_text import NOTES_KEY

if TYPE_CHECKING:
    from collections.abc import Callable

    from langslice.job.job import Job


logger = logging.getLogger(__name__)

WARN_KEYS = (
    "unknown_ids",
    "unknown",
    "rejected",
    "render_failed",
    "clamped",
    "deformation_cleared",
    "truncated",
    "dropped_positions_mm",
    "not_shown",
)
HELP_FLAGS = frozenset({"--help", "-h"})
ROW_VERBS = frozenset({"status"})


def progress(message: str) -> None:
    """The job's progress lines: stderr, never stdout."""
    print(message, file=sys.stderr, flush=True)


def add_job_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """``langslice job FOLDER COMMAND [arguments]`` (:func:`run`)."""
    from langslice.cli.job.catalog import JOB_COMMANDS

    commands = "\n".join(
        f"  {key}\n"
        + textwrap.fill(text, width=90, initial_indent="    ", subsequent_indent="    ")
        for key, text in JOB_COMMANDS.items()
    )
    p = subparsers.add_parser(
        "job",
        help="One command on a job folder, JSON on stdout (for a coding agent)",
        description="One command on a LangSlice job folder, JSON on stdout. COMMAND is "
        "status, review-comments, export-maps [--sections NAME ...] [--full-resolution] "
        "(each with --dry-run, --background, --verbose), or one of:\n\n" + commands,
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
    """One agent-CLI call (see the module text); never raises. Every call on
    a job is logged in its folder (:func:`record`)."""
    started = time.perf_counter()
    name = canonical_verb(verb)
    run_id = None if name == "init" else _run_id(rest)
    try:
        envelope = _execute(folder, name, rest, atlas_loader=atlas_loader)
    except Refusal as refusal:
        envelope = refusal.envelope
    except JobBusy as exc:
        envelope = Envelope.failure(RefusalCode.BUSY, str(exc), exit=EXIT_REFUSED)
    except Exception as exc:
        logger.exception("langslice job %s %s failed", folder, verb)
        envelope = Envelope.failure(
            RefusalCode.INTERNAL, f"{type(exc).__name__}: {exc}", exit=EXIT_INTERNAL
        )
    if run_id:
        _finish_run(folder, run_id, envelope)
    record(folder, name, rest, envelope, seconds=time.perf_counter() - started, run_id=run_id)
    return envelope


def _run_id(rest: list[str]) -> str | None:
    """A background child's ``--run-id`` (:mod:`.background`)."""
    for index, token in enumerate(rest):
        if token.startswith("--run-id="):
            return token.partition("=")[2] or None
        if token in ("--run-id", "--run_id") and index + 1 < len(rest):
            return rest[index + 1]
    return None


def _execute(folder: str, name: str, rest: list[str], *, atlas_loader: Any) -> Envelope:
    if HELP_FLAGS & set(rest):
        return describe(name, folder)
    if name == "init":
        return init(folder, rest, atlas_loader=atlas_loader)
    if name == "launch":
        return launch(folder, rest, atlas_loader=atlas_loader)
    if name == "schema":
        parser = JobParser(prog="langslice job FOLDER schema", add_help=False)
        parser.add_argument("verb", nargs="*")
        return schema(folder, parser.parse_args(rest).verb)
    if name in ("runs", "wait"):
        return runs(folder, name, rest)
    if name == "env":
        from langslice.cli.job import environment as jobenv
        from langslice.job.folder.layout import JobLayout
        from langslice.toolbox.jobs import NoJob, find

        try:
            layout = JobLayout(find(folder))
        except NoJob as exc:
            return Envelope.failure(RefusalCode.NOT_FOUND, str(exc))
        return jobenv.command(layout, list(rest))
    if name not in CLI_VERBS:
        raise _unknown_command(folder, name)
    parsed = verb_parser(name).parse_args(rest)
    options = {
        "dry_run": parsed.dry_run,
        "background": parsed.background,
        "verbose": parsed.verbose,
        "run_id": parsed.run_id,
    }
    return call(folder, name, verb_arguments(name, parsed), options, atlas_loader=atlas_loader)


def record(
    folder: str,
    verb: str,
    rest: list[str],
    envelope: Envelope,
    *,
    seconds: float,
    run_id: str | None = None,
) -> None:
    """Log one call in the job folder (``logs/calls.jsonl``: the verb, its
    arguments as given, the envelope's outcome and message, the artifacts'
    paths, and ``reply``: the envelope itself as printed, kept in
    ``logs/calls/``, :func:`langslice.toolbox.call_log.save_reply`) and, with
    ``LANGSLICE_TRACE_DIR`` set, trace it as the MCP door traces a tool call
    (:mod:`langslice.toolbox.call_log`). Never raises; a folder without a job
    logs
    nothing."""
    import os

    from langslice.job.folder.layout import JobLayout
    from langslice.toolbox.call_log import (
        TRACE_DIR_ENV,
        cli_trace,
        log_call,
        save_reply,
    )
    from langslice.toolbox.jobs import NoJob, find

    try:
        layout = JobLayout(find(folder))
    except (NoJob, OSError, ValueError):
        return
    try:
        paths = [str(item.get("path")) for item in envelope.artifacts]
        kept = save_reply(layout.logs_dir, verb, dumps(envelope))
        log_call(
            layout.logs_dir,
            {
                "verb": verb,
                "arguments": list(rest),
                "ok": envelope.ok,
                "exit": envelope.exit,
                **(
                    {"error": envelope.error.get("code"), "message": envelope.error.get("message")}
                    if envelope.error
                    else {}
                ),
                **({"run": run_id} if run_id else {}),
                "warnings": len(envelope.warnings),
                "artifacts": paths,
                **({"reply": layout.relative(kept)} if kept is not None else {}),
                "seconds": round(seconds, 3),
            },
        )
        trace = cli_trace(layout.folder, os.environ.get(TRACE_DIR_ENV))
        if trace is not None:
            content: list[dict[str, Any]] = [{"text": dumps(envelope)}]
            for item in envelope.artifacts:
                if item.get("kind") in ("view", "opening"):
                    path = Path(str(item.get("path")))
                    content.append(
                        {
                            "image": "image/jpeg",
                            "path": str(path),
                            "bytes": path.stat().st_size if path.exists() else None,
                        }
                    )
            trace.write(
                "tool_result",
                name=verb,
                args=envelope.call or {"argv": list(rest)},
                content=content,
            )
    except Exception:
        logger.warning("Could not log the call %s %s", folder, verb, exc_info=True)


def _finish_run(folder: str, run_id: str, envelope: Envelope) -> None:
    from langslice.job.folder.layout import JobLayout
    from langslice.toolbox.jobs import find

    try:
        background.finish(JobLayout(find(folder)), run_id, envelope.to_dict(), envelope.exit)
    except Exception:
        logger.exception("Could not record background run %s", run_id)


def _spec_of(folder: str) -> Any:
    """The settings of the job at *folder* (its tool plugins loaded), or None
    when it has no readable ones (the call then fails on its own)."""
    from langslice.toolbox.jobs import find, read_spec

    try:
        return read_spec(find(folder))
    except (LookupError, OSError, TypeError, ValueError):
        return None


def _open(folder: str, *, persist: bool, atlas_loader: Any) -> Opened:
    from langslice.toolbox.jobs import NoJob, open_folder

    try:
        return open_folder(
            folder, atlas_loader=atlas_loader, emit=progress, persist=persist, door="cli"
        )
    except NoJob as exc:
        raise Refusal(Envelope.failure(RefusalCode.NOT_FOUND, str(exc))) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise Refusal(Envelope.failure(RefusalCode.IO_ERROR, str(exc), exit=EXIT_REFUSED)) from exc


def call(
    folder: str,
    verb: str,
    arguments: dict[str, Any],
    options: dict[str, Any],
    *,
    atlas_loader: Any = None,
) -> Envelope:
    """Run the tool *verb* with *arguments* on the job *folder* names (see
    the module text)."""
    from langslice.toolbox.catalog import verbs_for

    dry_run = bool(options.get("dry_run"))
    if dry_run and options.get("background"):
        raise Refusal(
            Envelope.failure(
                RefusalCode.BAD_ARGUMENT,
                "--dry-run and --background do not go together: a dry run answers at once.",
            )
        )
    opened = _open(folder, persist=not dry_run, atlas_loader=atlas_loader)
    job_folder = str(opened.job.folder)
    try:
        box = opened.tools()
        tools = {tool.__name__: tool for tool in box.tools}
        offered = opened.listed_verbs()
        if verb not in tools:
            spec = opened.spec
            tasks = spec.tasks
            raise Refusal(
                Envelope.failure(
                    RefusalCode.TOOL_OFF,
                    f"This job's settings (tasks {tasks}"
                    + (f", disabled {spec.disabled}" if spec.disabled else "")
                    + f") have no {verb}. `langslice job {job_folder} status` lists the job's "
                    "verbs under `verbs`.",
                    result={"verbs": offered},
                )
            )
        tool = tools[verb]
        long = verbs_for(opened.spec)[verb].long
        if options.get("run_id"):
            background.begin(opened.job.layout, options["run_id"])
        if options.get("background") and not options.get("run_id"):
            run_id = background.start(
                opened.job.layout, verb, arguments, verbose=bool(options.get("verbose"))
            )
            envelope = Envelope(
                result={"run": run_id, "verb": verb, "state": "running"},
                next=[f"langslice job {job_folder} wait {run_id}"],
            )
        elif long and not dry_run and not options.get("run_id") and background.detaching():
            envelope = _detached(
                opened.job.layout, job_folder, verb, arguments, verbose=bool(options.get("verbose"))
            )
        else:
            envelope = _run(
                opened, verb, tool, arguments, dry_run=dry_run, verbose=bool(options.get("verbose"))
            )
        if dry_run and envelope.ok and long and not envelope.next:
            envelope.next = [_command(job_folder, verb, arguments)]
        envelope.call = arguments
        return envelope
    finally:
        opened.close()


def _unknown_command(folder: str, name: str) -> Refusal:
    """Return the refusal of a command ``langslice job`` does not have.

    Parameters
    ----------
    folder
        The folder the call named.
    name
        The command as given (snake case).

    Returns
    -------
    Refusal
        ``TOOL_OFF`` for a registration tool, its message saying where the
        tool is; else ``BAD_ARGUMENT``, naming the commands.
    """
    from langslice.toolbox.catalog import verbs_for

    tools = ", ".join(sorted(name.replace("_", "-") for name in CLI_VERBS))
    if name in verbs_for(_spec_of(folder)):
        return Refusal(
            Envelope.failure(
                RefusalCode.TOOL_OFF,
                f"{name} is a registration tool, not a command: the command "
                f"line sets a job up and checks it ({tools}, init, launch, runs). A script calls "
                f"`langslice.open_job(FOLDER).{name}(...)`"
                + ("; a registration agent also has it as an MCP tool." if name in SERVED else "."),
            )
        )
    commands = ", ".join([*command_names(), *sorted(CLI_VERBS)]).replace("_", "-")
    return Refusal(
        Envelope.failure(
            RefusalCode.BAD_ARGUMENT,
            f"No command {name.replace('_', '-')!r}. The commands: {commands} "
            "(`langslice job --help`).",
        )
    )


def _detached(
    layout: Any, job_folder: str, verb: str, arguments: dict[str, Any], *, verbose: bool
) -> Envelope:
    """A long verb's call where a process may outlive its command
    (:func:`background.detaching`): the verb runs as a background run and the
    call waits for it, at most :data:`background.WAIT_S`, then answers as
    ``wait`` does. A command ended meanwhile ends only the waiting (the run
    goes on); Ctrl-C ends the run too."""
    run_id = background.start(layout, verb, arguments, verbose=verbose)
    progress(
        f"langslice job: {verb} runs as run {run_id}; if this command is ended, the "
        f"run goes on: `langslice job {job_folder} wait {run_id}`"
    )
    try:
        record = background.wait(layout, run_id, background.WAIT_S)
    except KeyboardInterrupt:
        background.cancel(layout, run_id)
        raise
    if record is None:
        return _no_run(job_folder, run_id)
    return run_answer(job_folder, run_id, record, background.WAIT_S)


def _no_run(job_folder: str, run_id: str) -> Envelope:
    """The refusal for a run id the job does not hold."""
    return Envelope.failure(
        RefusalCode.NOT_FOUND,
        f"No run {run_id}. List the background runs with `langslice job {job_folder} runs`.",
    )


def _command(job_folder: str, verb: str, arguments: dict[str, Any]) -> str:
    """The command line that calls *verb* with *arguments* on the job."""
    import shlex

    flags = " ".join(shlex.quote(flag) for flag in verb_flags(verb, arguments))
    return f"langslice job {job_folder} {verb.replace('_', '-')} {flags}".rstrip()


def _run(
    opened: Any, verb: str, tool: Any, arguments: dict[str, Any], *, dry_run: bool, verbose: bool
) -> Envelope:
    from langslice.job.pictures import artifacts as picture_artifacts
    from langslice.job.pictures import captured
    from langslice.toolbox.catalog import verbs_for
    from langslice.tools.pipeline import work_pictures

    verbs = verbs_for(opened.spec)
    job = opened.job
    with captured() as saved:
        reply = tool(**arguments)
        work = cast("Job", job).background
        work.wait_all()
    if isinstance(reply, dict):
        from langslice.tools.pipeline import with_notices

        reply = with_notices(job, reply)
    artifacts: list[dict[str, Any]] = []
    warnings: list[str] = []
    ok = not (isinstance(reply, dict) and reply.get("status") in FAILED_STATUSES)
    if verb == "export_maps" and isinstance(reply, dict) and not dry_run:
        artifacts += [dict(item) for item in reply.get("files") or []]
    job.views.flush()
    pictures, unsaved = picture_artifacts(saved, verb)
    artifacts += pictures
    warnings += unsaved
    artifacts += work_pictures(cast("Job", job), cast(object, reply), start=len(pictures))
    result = shape(verb, reply, verbose=verbose)
    if verb == "status" and isinstance(result, dict):
        result["verbs"] = opened.listed_verbs()
    if dry_run and isinstance(result, dict):
        result["dry_run"] = True
        if verbs[verb].scripting:
            warnings.append(
                f"{verb} wrote nothing under --dry-run; `files` lists what it would write."
            )
        else:
            warnings.append(f"{verb} only reads; --dry-run changes nothing about it.")
    if isinstance(reply, dict):
        for key in WARN_KEYS:
            value = reply.get(key)
            if value:
                warnings.append(f"{key}: {json.dumps(value, default=str)}")
        if ok and isinstance(reply.get("results"), list):
            warnings += [
                f"{row.get('id')}: {row.get('error')}"
                for row in reply["results"]
                if isinstance(row, dict) and row.get("status") == ReplyStatus.ERROR
            ]
    if not ok:
        unnamed = RefusalCode.INTERNAL
        told = cast("dict[str, object]", reply)
        code = str(told.get("error") or unnamed)
        message = str(told.get("message") or "")
        rows = told.get("results")
        if not message and isinstance(rows, list):
            message = "; ".join(
                f"{row.get('id')}: {row.get('error')}"
                for row in rows
                if isinstance(row, dict) and row.get("error")
            )
        failed = Envelope.failure(code, message, result=result)
        failed.artifacts, failed.warnings = artifacts, warnings
        return failed
    return Envelope(result=result, artifacts=artifacts, warnings=warnings)


def shape(verb: str, reply: Any, *, verbose: bool) -> Any:
    """A tool reply for the CLI: pictures out (they are artifacts); status
    rows uniform (every field, null where absent:
    :func:`langslice.core.stack.status.with_uniform_rows`); concise unless
    *verbose* (no whole-stack rows on a write; a reply with pictures keeps
    what they are as one line, ``picture_note``; *verbose* keeps the
    description and the pictures' text lines as written for a model)."""
    from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
    from langslice.core.stack.status import with_uniform_rows

    if not isinstance(reply, dict):
        return reply
    body = with_uniform_rows(dict(reply))
    media = body.pop(TOOL_MEDIA_PARTS_KEY, None)
    if verbose:
        texts = [item for item in media if isinstance(item, str)] if isinstance(media, list) else []
        if texts:
            body["media_texts"] = texts
        return body
    description = body.pop("description", None)
    pictured = isinstance(media, list) and any(not isinstance(item, str) for item in media)
    if pictured and isinstance(description, str) and description.strip():
        body["picture_note"] = " ".join(description.split())
    if verb not in ROW_VERBS and isinstance(body.get("rows"), list):
        body["n_rows"] = len(body.pop("rows"))
    if body.get("files_written") and isinstance(body.get("files"), list):
        body["n_files"] = len(body.pop("files"))
    return body


def init(folder: str, rest: list[str], *, atlas_loader: Any = None) -> Envelope:
    """Create (or continue) the job for the image folder *folder*: the job
    flags of ``langslice linear run``; ingest as every host does. With
    ``--registration FILE`` the file's linear registration is the job's
    supplied placement (``langslice.toolbox.jobs.with_registration``): the result's
    ``registration`` says what was placed and what was not, and its
    warnings are the envelope's (``BAD_ARGUMENT`` when it cannot be
    read, matched one to one, or places no section)."""
    from langslice.cli.linear import spec_from_args
    from langslice.core.sections.discovery import discover_slices
    from langslice.job.host_inputs import InputsChanged
    from langslice.toolbox.jobs import (
        NoJob,
        create,
        find,
        read_spec,
        with_registration,
    )

    args = flag_parser("init").parse_args(rest)
    images = Path(folder).expanduser().resolve()
    if not images.is_dir() or not discover_slices(str(images)):
        return Envelope.failure(
            RefusalCode.NOT_FOUND,
            f"No section images in {images}. Point init at a folder of section images "
            "(TIFF, PNG or JPEG).",
        )
    try:
        spec = spec_from_args(args, str(images))
    except ValueError as exc:
        return Envelope.failure(RefusalCode.BAD_ARGUMENT, str(exc))
    imported: dict[str, Any] | None = None
    if args.registration:
        try:
            spec, imported = with_registration(
                spec, args.registration, atlas_loader=atlas_loader, emit=progress
            )
        except (OSError, ValueError) as exc:
            return Envelope.failure(
                RefusalCode.BAD_ARGUMENT,
                f"{exc} Give --registration a QuickNII/VisuAlign JSON or XML, a DeepSlice "
                "CSV/JSON/XML or a LangSlice registration.json whose entries name this "
                "folder's section images (by file name, stem or _sNNN number) on the job's "
                "atlas.",
            )
    if spec.resume:
        try:
            existing = find(spec.job_dir or images)
            saved = read_spec(existing).to_dict()
        except NoJob:
            existing, saved = None, None
        if existing is not None and saved is not None:
            asked = spec.to_dict()
            changed = sorted(
                key
                for key in set(asked) | set(saved)
                if key not in ("resume", "inputs", "image_folder")
                and asked.get(key) != saved.get(key)
            )
            if changed:
                return Envelope.failure(
                    RefusalCode.STALE_INPUT,
                    f"The job in this folder was made with other settings: {', '.join(changed)}. "
                    "Give init the job flags it was made with (job.json, spec) to continue "
                    "it, or --no-resume to start it over (its work is discarded).",
                )
    try:
        opened = create(spec, atlas_loader=atlas_loader, emit=progress, door="cli")
    except InputsChanged as exc:
        return Envelope.failure(
            RefusalCode.STALE_INPUT,
            f"{exc} Rerun `langslice job {images} init` with --no-resume to start a new job "
            "from these inputs (the old one's work is replaced), or with the inputs the job "
            "was made from (job.json, spec.inputs) to continue it.",
        )
    try:
        from langslice.cli.job import launch as launches
        from langslice.job.folder.layout import write_job_file
        from langslice.toolbox.jobs import VIEWER_KEY, job_viewer

        layout = opened.job.layout
        state = opened.job.state
        settings = {
            **({NOTES_KEY: args.notes} if args.notes is not None else {}),
            **({VIEWER_KEY: args.viewer} if args.viewer else {}),
        }
        if settings:
            write_job_file(layout, **settings)
            opened.viewer = job_viewer(layout)
        listed_verbs = opened.listed_verbs()
        result = {
            "job_folder": str(layout.folder),
            "image_folder": str(images),
            "sections": [record.id for record in state.in_order()],
            "tasks": list(opened.spec.tasks),
            "atlas": opened.spec.atlas,
            "plane": opened.spec.plane,
            "verbs": listed_verbs,
            "resumed": bool(opened.job.undo.steps or opened.job.undo.redo_steps),
            **launches.facts(opened),
        }
        if imported is not None:
            result["registration"] = {
                key: value for key, value in imported.items() if key != "warnings"
            }
        artifacts = [
            {"path": str(layout.folder / name), "kind": "card"}
            for name in ("AGENTS.md", "CLAUDE.md")
        ]
        artifacts.append({"path": str(layout.state_file), "kind": "state"})
        tools = launches.write_tools(layout.folder, opened.tools())
        if tools is not None:
            artifacts.append({"path": str(tools), "kind": "tools"})
        library = write_library(layout.folder)
        if library is not None:
            artifacts.append({"path": str(library), "kind": "library"})
        return Envelope(
            result=result,
            artifacts=artifacts,
            warnings=list((imported or {}).get("warnings") or []),
            next=[f"langslice job {layout.folder} launch"],
        )
    finally:
        opened.close()


def launch(folder: str, rest: list[str], *, atlas_loader: Any = None) -> Envelope:
    """``launch``: the exact prompt that launches the registering agent, saved
    in ``logs/launches/`` (:mod:`langslice.cli.job.launch`), and the
    LangSlice window opened on the job so the user sees the run, unless a
    window is open on it already (:func:`langslice.gui.windows.show`)."""
    from langslice.cli.job import launch as launches
    from langslice.gui.windows import show
    from langslice.job.folder.layout import JobLayout
    from langslice.toolbox.jobs import NoJob, find

    flag_parser("launch").parse_args(rest)
    try:
        layout = JobLayout(find(folder))
    except NoJob as exc:
        return Envelope.failure(RefusalCode.NOT_FOUND, str(exc))
    role = launches.ROLE
    try:
        prompt = launches.register_prompt(
            layout.folder,
            atlas_loader=cast("Callable[[str], object] | None", atlas_loader),
        )
    except ImportError as exc:
        return Envelope.failure(
            RefusalCode.ENGINE_UNAVAILABLE,
            f"The {role} prompt needs the `mcp` package ({exc}); install it in LangSlice's "
            "environment (pip install mcp).",
        )
    except (FileNotFoundError, ValueError) as exc:
        return Envelope.failure(RefusalCode.IO_ERROR, str(exc), exit=EXIT_REFUSED)
    except (OSError, subprocess.SubprocessError) as exc:
        return Envelope.failure(RefusalCode.IO_ERROR, str(exc))
    made = launches.Launch(role=role, prompt=prompt)
    saved = launches.save(layout, role, made.prompt)
    return Envelope(
        result={
            "role": role,
            "job_folder": str(layout.folder),
            "prompt": made.prompt,
            "window_opened": show(layout.folder),
        },
        artifacts=[{"path": str(saved), "kind": "launch"}],
    )


def runs(folder: str, verb: str, rest: list[str]) -> Envelope:
    """``runs [ID]`` (every run, or one) and ``wait [ID] [--timeout SECONDS]``
    (the latest without ID)."""
    from langslice.job.folder.layout import JobLayout
    from langslice.toolbox.jobs import NoJob, find

    try:
        layout = JobLayout(find(folder))
    except NoJob as exc:
        return Envelope.failure(RefusalCode.NOT_FOUND, str(exc))
    job_folder = str(layout.folder)
    parser = flag_parser("wait") if verb == "wait" else JobParser(add_help=False)
    parser.add_argument("run", nargs="?", help="The run's id")
    given = parser.parse_args(rest)
    positional = [given.run] if given.run else []
    if verb == "runs" and not positional:
        listed = background.listing(layout)
        return Envelope(
            result={"runs": listed},
            next=[
                f"langslice job {job_folder} wait {run['id']}"
                for run in listed
                if run.get("state") == "running"
            ][:1],
        )
    run_id = positional[0] if positional else background.latest(layout)
    if run_id is None:
        return Envelope.failure(
            RefusalCode.NOT_FOUND,
            "This job has no background runs: wait waits for a run started with --background "
            f"(langslice job {job_folder} python --background SCRIPT, or a long verb). A "
            "script started another way is not one; an engine call in it names the file "
            "that keeps its results so far.",
        )
    if verb == "runs":
        record = background.read(layout, run_id)
        if record is None:
            return _no_run(job_folder, run_id)
        return Envelope(
            result={
                **background.brief(record),
                **({"envelope": record["envelope"]} if "envelope" in record else {}),
            },
            next=[]
            if record.get("state") != "running"
            else [f"langslice job {job_folder} wait {run_id}"],
        )
    waited = given.timeout
    record = background.wait(layout, run_id, waited)
    if record is None:
        return _no_run(job_folder, run_id)
    answer = run_answer(job_folder, run_id, record, waited)
    if record.get("verb") == "python" and isinstance(answer.result, dict):
        answer.result = {**answer.result, "log_tail": background.log_tail(layout, record)}
    return answer


def run_answer(job_folder: str, run_id: str, record: dict[str, Any], waited: float) -> Envelope:
    """What ``wait`` (or a long verb's detached call) answers after waiting
    *waited* seconds for run *run_id*: its answer once it has one; while it
    runs, ``ok`` with its state ``running`` and the command that waits again;
    ``INTERNAL`` when its process ended without one."""
    state = record.get("state")
    if state == "running":
        return Envelope(
            result={
                **background.brief(record),
                "waited_s": waited,
                "message": f"Still running after {waited:g} s; the run goes on. Wait "
                "again for its answer.",
            },
            next=[f"langslice job {job_folder} wait {run_id}"],
        )
    if state != "finished" or not isinstance(record.get("envelope"), dict):
        return Envelope.failure(
            RefusalCode.INTERNAL,
            f"Run {run_id} ended without an answer; see its log under logs/runs/ and run the "
            "verb again. If every background run is lost, your shell ends the processes a "
            "command leaves running when it returns (sandboxes do this): run the verb as "
            "`LANGSLICE_DETACH=0 langslice job ...`, without --background, in your harness's "
            "own background mode if it has one.",
            result=background.brief(record),
            exit=EXIT_INTERNAL,
        )
    answer = Envelope.from_dict(record["envelope"], int(record.get("exit", EXIT_OK)))
    if isinstance(answer.result, dict):
        answer.result = {**answer.result, "run": run_id}
    return answer


__all__ = ["add_job_parser", "execute", "run"]
