"""``langslice project FOLDER COMMAND``: a project, as the main agent edits it.

The person edits a project in the LangSlice window; their main agent edits the
same project file (:mod:`langslice.job.project`) with these commands, and the
window shows the change as the file changes. Each command checks its change,
writes the file whole and prints one JSON envelope on stdout
(:mod:`langslice.cli.job.envelope`) whose ``result`` is the project as it now
stands, with what keeps it from a run (``problems``) and the brains no agent
registers yet (``unassigned``).

Commands: ``new``, ``show``, ``add``, ``move``, ``order``, ``rename``, ``set``,
``assign`` and ``prepare`` (each brain's job folder made, or continued, from the
project).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from langslice.cli.job.envelope import Envelope, emit, stdout_to_stderr
from langslice.core.refusal import RefusalCode
from langslice.job import project as projects
from langslice.job.project import Project

COMMANDS = {
    "new": "make the project in FOLDER (made when missing): new [--name NAME]",
    "show": "print the project",
    "add": "add images or folders of images: add PATH [PATH ...] [--brain NAME]; "
    "without --brain they are grouped into proposed brains",
    "move": "move images to a brain (made when new): move IMAGE [IMAGE ...] --to BRAIN",
    "order": "put a brain's images in order: order BRAIN IMAGE [IMAGE ...]",
    "rename": "rename a brain: rename OLD NEW",
    "set": "set the project's settings, or one brain's with --brain NAME: set [--brain NAME] "
    "[--atlas A] [--plane P] [--thickness-um N] [--interval-um N] [--pixel-size-um N] "
    "[--stain TEXT] [--registration FILE] [--notes TEXT] (the last three per brain) "
    "[--tasks position,transform,nonlinear] [--instructions TEXT]",
    "assign": "give a brain to an agent (made when new): assign BRAIN --agent NAME "
    "[--model M] [--effort E]",
    "prepare": "make or continue each brain's job folder from the project",
}


def add_project_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """``langslice project FOLDER COMMAND [arguments]`` (:func:`run`)."""
    listed = "\n".join(f"  {name}: {text}" for name, text in COMMANDS.items())
    p = subparsers.add_parser(
        "project",
        help="One command on a LangSlice project, JSON on stdout (for a coding agent)",
        description="One command on a LangSlice project, JSON on stdout:\n\n" + listed,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("folder", help="The project folder")
    p.add_argument("action", metavar="COMMAND", choices=sorted(COMMANDS))
    p.add_argument("rest", nargs=argparse.REMAINDER, help="The command's own arguments")


def _parser(command: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=f"langslice project FOLDER {command}", exit_on_error=False)
    if command == "new":
        p.add_argument("--name", default="")
    elif command == "add":
        p.add_argument("paths", nargs="+")
        p.add_argument("--brain", default="")
    elif command == "move":
        p.add_argument("images", nargs="+")
        p.add_argument("--to", required=True)
    elif command == "order":
        p.add_argument("brain")
        p.add_argument("images", nargs="+")
    elif command == "rename":
        p.add_argument("old")
        p.add_argument("new")
    elif command == "set":
        p.add_argument("--brain")
        p.add_argument("--atlas")
        p.add_argument("--plane", choices=["coronal", "sagittal", "horizontal"])
        p.add_argument("--thickness-um", type=float)
        p.add_argument("--interval-um", type=float)
        p.add_argument("--pixel-size-um", type=float)
        p.add_argument("--stain")
        p.add_argument("--registration")
        p.add_argument("--notes")
        p.add_argument("--tasks")
        p.add_argument("--instructions")
    elif command == "assign":
        p.add_argument("brain")
        p.add_argument("--agent", required=True)
        p.add_argument("--model")
        p.add_argument("--effort")
    return p


def described(folder: Path, project: Project) -> dict[str, Any]:
    """The project as a command's ``result`` prints it."""
    return {
        "folder": str(folder),
        "project": project.model_dump(mode="json"),
        "problems": projects.problems(project),
        "unassigned": projects.unassigned(project),
    }


SHARED = ("atlas", "plane", "thickness_um", "interval_um", "pixel_size_um")
BRAIN_ONLY = ("stain", "registration", "notes")


def _set(project: Project, args: argparse.Namespace) -> Project:
    """*project* with the settings ``set`` names: the project's, or with
    ``--brain`` that brain's (``--stain``, ``--registration`` and ``--notes``
    are a brain's only); the steps and the instructions are the project's."""
    shared = {key: getattr(args, key) for key in SHARED if getattr(args, key) is not None}
    own = {key: getattr(args, key) for key in BRAIN_ONLY if getattr(args, key) is not None}
    if args.brain:
        brain = project.brains[args.brain].model_copy(update={**shared, **own})
        project = project.model_copy(update={"brains": {**project.brains, args.brain: brain}})
    elif own:
        raise ValueError("--stain, --registration and --notes are a brain's: add --brain NAME")
    else:
        project = project.model_copy(update=shared)
    asked: dict[str, Any] = {}
    if args.tasks is not None:
        asked["tasks"] = [task.strip() for task in args.tasks.split(",") if task.strip()]
    if args.instructions is not None:
        asked["instructions"] = args.instructions
    return project.model_copy(update=asked)


def _assign(project: Project, args: argparse.Namespace) -> Project:
    if args.brain not in project.brains:
        raise KeyError(args.brain)
    project = projects.assign(project, args.brain, args.agent)
    extra = {key: getattr(args, key) for key in ("model", "effort") if getattr(args, key)}
    if extra:
        agent = project.agents[args.agent].model_copy(update=extra)
        project = project.model_copy(update={"agents": {**project.agents, args.agent: agent}})
    return project


def prepare(folder: Path, project: Project, *, atlas_loader: Any = None) -> dict[str, Any]:
    """Make or continue each brain's job folder from *project*; each brain's
    folder and section count, and the brains that failed with why."""
    from langslice.toolbox.jobs import create, with_registration

    made: dict[str, Any] = {}
    failed: dict[str, str] = {}
    for name, brain in project.brains.items():
        spec = projects.brain_spec(folder, project, name)
        try:
            if brain.registration:
                spec, _imported = with_registration(
                    spec, brain.registration, atlas_loader=atlas_loader
                )
            opened = create(spec, atlas_loader=atlas_loader, door="cli")
        except (OSError, ValueError) as exc:
            failed[name] = str(exc)
            continue
        try:
            made[name] = {
                "job_folder": str(opened.job.layout.folder),
                "sections": len(opened.job.state.in_order()),
            }
        finally:
            opened.close()
    return {"brains": made, "failed": failed}


def call(folder: str, command: str, rest: list[str], *, atlas_loader: Any = None) -> Envelope:
    """Run one command on the project in *folder*; its envelope."""
    where = Path(folder).expanduser().resolve()
    try:
        args = _parser(command).parse_args(rest)
    except (argparse.ArgumentError, SystemExit) as exc:
        return Envelope.failure(RefusalCode.BAD_ARGUMENT, f"{command}: {exc}")
    if command == "new":
        try:
            project = projects.new_project(where, args.name)
        except FileExistsError as exc:
            return Envelope.failure(RefusalCode.BAD_ARGUMENT, str(exc))
        return Envelope(result=described(where, project))
    try:
        project = projects.read_project(where)
    except FileNotFoundError:
        return Envelope.failure(
            RefusalCode.NOT_FOUND,
            f"No LangSlice project in {where}: make it with `langslice project {where} new`.",
        )
    except ValueError as exc:
        return Envelope.failure(RefusalCode.BAD_ARGUMENT, str(exc))
    if command == "show":
        return Envelope(result=described(where, project))
    if command == "prepare":
        found = projects.problems(project)
        if found:
            return Envelope.failure(
                RefusalCode.BAD_ARGUMENT, "; ".join(found), result=described(where, project)
            )
        with stdout_to_stderr():
            made = prepare(where, project, atlas_loader=atlas_loader)
        envelope = Envelope(result={**described(where, project), **made})
        envelope.warnings = [f"brain {name}: {why}" for name, why in made["failed"].items()]
        return envelope
    edits: dict[str, Callable[[], Project]] = {
        "add": lambda: projects.add_images(project, args.paths, args.brain),
        "move": lambda: projects.move_images(project, args.images, args.to),
        "order": lambda: projects.order_images(project, args.brain, args.images),
        "rename": lambda: projects.rename_brain(project, args.old, args.new),
        "set": lambda: _set(project, args),
        "assign": lambda: _assign(project, args),
    }
    try:
        changed = Project.model_validate_json(edits[command]().model_dump_json())
    except KeyError as exc:
        return Envelope.failure(RefusalCode.NOT_FOUND, f"The project has no brain {exc}.")
    except (ValueError, ValidationError) as exc:
        return Envelope.failure(RefusalCode.BAD_ARGUMENT, str(exc))
    try:
        written = projects.write_project(where, changed)
    except projects.StaleProject as exc:
        return Envelope.failure(RefusalCode.STALE_INPUT, str(exc))
    return Envelope(result=described(where, written))


def run(args: argparse.Namespace) -> int:
    """``langslice project``: one command, its envelope on stdout; the exit code."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    return emit(call(args.folder, args.action, list(args.rest)))
