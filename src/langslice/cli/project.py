"""``langslice project FOLDER COMMAND``: a project, as the main agent edits it."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from langslice.cli.converting import ConvertingLines
from langslice.cli.job.envelope import Envelope, emit, stdout_to_stderr
from langslice.cli.window import shown
from langslice.core.refusal import RefusalCode
from langslice.job import project as projects
from langslice.job.converting import CONVERTED_DIR, describe_skipped, section_images
from langslice.job.folder.layout import JobLayout
from langslice.job.library_copy import make_copy, package_folder
from langslice.job.project import Project, ProjectReview

COMMANDS = {
    "new": "make the project in FOLDER (made when missing): new [--name NAME]",
    "show": "print the project and what the LangSlice window shows now",
    "add": "add images, slides, QuPath projects or folders of them: add PATH [PATH ...] "
    "[--brain NAME]; each slide's sections and each QuPath image are converted into "
    "FOLDER/converted first; without --brain they are grouped into proposed brains",
    "move": "move images to a brain (made when new): move IMAGE [IMAGE ...] --to BRAIN",
    "order": "put a brain's images in order: order BRAIN IMAGE [IMAGE ...]",
    "rename": "rename a brain: rename OLD NEW",
    "set": "set the project's settings, or one brain's with --brain NAME: set [--brain NAME] "
    "[--atlas A] [--plane P] [--thickness-um N] [--interval-um N] [--pixel-size-um N or JSON] "
    "[--stain TEXT] [--registration FILE] [--notes TEXT] [--cells JSON] (the last four per "
    "brain) [--tasks position,transform,nonlinear] [--instructions TEXT] "
    "[--exports quint,dmc-brainmap,abba,qupath,fiji,napari] "
    "[--programs claude-code,codex,antigravity] "
    "[--review MODEL|session|off] [--review-effort E] [--review-rounds N]",
    "assign": "give a brain to an agent (made when new): assign BRAIN --agent NAME "
    "[--model M] [--effort E]",
    "prepare": "make or continue each brain's job folder from the project",
    "launch": "prepare the agents' brains and write each agent's launch prompt (a brain "
    "no agent has is left out): launch [--agent NAME]",
}


def load_json_arg(value: str | None, flag: str = "JSON argument") -> object | None:
    """A JSON argument, given inline or as a path to a JSON file.

    An inline object or list (``{...}``, ``[...]``) is parsed as JSON, never tried as a file
    name. Anything else is a path when that file exists, else inline JSON. Neither is a
    ``ValueError`` naming *flag*.
    """
    if not value:
        return None
    path: Path | None = None
    if not value.lstrip().startswith(("{", "[")):
        try:
            candidate = Path(value).expanduser()
            path = candidate if candidate.is_file() else None
        except OSError:
            path = None
    if path is not None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{flag}: could not read JSON from {path}: {exc}") from exc
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{flag}: neither an existing JSON file nor inline JSON ({exc})") from exc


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
        p.add_argument("--pixel-size-um")
        p.add_argument("--stain")
        p.add_argument("--registration")
        p.add_argument("--notes")
        p.add_argument("--cells")
        p.add_argument("--tasks")
        p.add_argument("--instructions")
        p.add_argument("--exports")
        p.add_argument("--programs")
        p.add_argument("--review")
        p.add_argument("--review-effort")
        p.add_argument("--review-rounds", type=int)
    elif command == "launch":
        p.add_argument("--agent", default="")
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
        "pixel_size_unknown": projects.unknown_pixel_sizes(project),
    }


def pixel_size_warnings(project: Project) -> list[str]:
    """One warning per brain whose files have no pixel size, saying what to ask."""
    return [
        f"brain {name}: {len(files)} of its files give no pixel size ({files[0]}, ...): ask the "
        "person for the micrometres per pixel of the scans and set --pixel-size-um"
        for name, files in projects.unknown_pixel_sizes(project).items()
    ]


REVIEW_ROLE = "review"
SHARED = ("atlas", "plane", "thickness_um", "interval_um", "pixel_size_um")
BRAIN_ONLY = ("stain", "registration", "notes", "cells")


def _listed(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _set(project: Project, args: argparse.Namespace) -> Project:
    """*project* with the settings ``set`` names: the project's, or with ``--brain`` that brain's.

    ``--stain``, ``--registration``, ``--notes`` and ``--cells`` are a brain's only."""
    shared = {key: getattr(args, key) for key in SHARED if getattr(args, key) is not None}
    own: dict[str, Any] = {
        key: getattr(args, key) for key in BRAIN_ONLY if getattr(args, key) is not None
    }
    if "cells" in own:
        own["cells"] = load_json_arg(own["cells"], "--cells")
    if "pixel_size_um" in shared:
        shared["pixel_size_um"] = pixel_sizes(shared["pixel_size_um"], brain=bool(args.brain))
    if args.brain:
        project = projects.set_brain(project, args.brain, **shared, **own)
    elif own:
        raise ValueError(
            "--stain, --registration, --notes and --cells are a brain's: add --brain NAME"
        )
    else:
        project = projects.set_project(project, **shared)
    asked: dict[str, Any] = {}
    if args.tasks is not None:
        asked["tasks"] = _listed(args.tasks)
    if args.instructions is not None:
        asked["instructions"] = args.instructions
    if args.exports is not None:
        asked["exports"] = _listed(args.exports)
    if args.programs is not None:
        asked["programs"] = _listed(args.programs)
    review = _review(project, args)
    if review is not project.review:
        asked["review"] = review
    return projects.set_project(project, **asked)


REVIEW_OFF = "off"
REVIEW_SESSION = "session"


def _review(project: Project, args: argparse.Namespace) -> ProjectReview | None:
    """The review ``set`` leaves: ``--review MODEL`` turns it on with that model (``session``:
    the main session's own), ``off`` turns it off; ``--review-effort`` and ``--review-rounds``
    change one that is on."""
    held = project.review
    if args.review == REVIEW_OFF:
        if args.review_effort is not None or args.review_rounds is not None:
            raise ValueError("--review off takes no --review-effort or --review-rounds")
        return None
    changes: dict[str, Any] = {}
    if args.review is not None:
        changes["model"] = "" if args.review == REVIEW_SESSION else args.review
    if args.review_effort is not None:
        changes["effort"] = args.review_effort
    if args.review_rounds is not None:
        changes["rounds"] = args.review_rounds
    if not changes:
        return held
    if held is None and args.review is None:
        raise ValueError("the review is off: turn it on with --review MODEL (or session)")
    return ProjectReview.model_validate({**(held or ProjectReview()).model_dump(), **changes})


def pixel_sizes(text: str, *, brain: bool) -> object:
    """``--pixel-size-um``: one number, or JSON ``{file name: um}`` when a brain's files differ."""
    try:
        return float(text)
    except ValueError:
        if not brain:
            raise ValueError(
                "--pixel-size-um per file is a brain's: add --brain NAME, or give one number"
            ) from None
    return load_json_arg(text, "--pixel-size-um")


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
    """Make or continue each brain's job folder from *project*; report each and the failures.

    A brain whose job was made from other settings (a pixel size set after an earlier
    ``prepare``) is remade from the project's when its job holds no registration yet;
    with one, the refusal stands, since remaking it would set the work aside."""
    from langslice.job.host_inputs import InputsChanged
    from langslice.verbs.jobs import create, with_registration

    made: dict[str, Any] = {}
    failed: dict[str, str] = {}
    for name, brain in project.brains.items():
        spec = projects.brain_spec(folder, project, name)
        remade = False
        try:
            if brain.registration:
                spec, _imported = with_registration(
                    spec, brain.registration, atlas_loader=atlas_loader
                )
            try:
                opened = create(spec, atlas_loader=atlas_loader, door="cli")
            except InputsChanged:
                if not projects.nothing_registered(folder, name):
                    raise
                fresh = spec.with_changes(resume=False)
                opened = create(fresh, atlas_loader=atlas_loader, door="cli")
                remade = True
        except (OSError, ValueError) as exc:
            failed[name] = str(exc)
            continue
        try:
            made[name] = {
                "job_folder": str(opened.job.layout.folder),
                "sections": len(opened.job.state.in_order()),
                "remade": remade,
            }
        finally:
            opened.close()
    return {"brains": made, "failed": failed}


def agent_prompt(folder: Path, project: Project, agent: str, *, atlas_loader: Any = None) -> str:
    """The prompt that launches agent *agent* of the project in *folder* on its brains.

    Its Python environment, scripts and scratch are the agent's own folder (``agents/<agent>/``),
    and its own copy of the library is made there anew from the release."""
    from langslice.cli.job.launch import launch_prompt

    brains = project.agents[agent].brains
    library = make_copy(projects.agent_folder(folder, agent))
    notes = {
        name: " ".join(
            part
            for part in (
                f"Stain: {project.brains[name].stain}." if project.brains[name].stain else "",
                project.brains[name].notes,
            )
            if part
        )
        for name in brains
    }
    return launch_prompt(
        [projects.brain_folder(folder, name) for name in brains],
        JobLayout(projects.agent_folder(folder, agent)),
        project=project.name,
        notes=notes,
        instructions=project.instructions,
        atlas_loader=atlas_loader,
        library=library,
    )


def launch(folder: Path, project: Project, agent: str, *, atlas_loader: Any = None) -> Envelope:
    """``launch``: the agents' brains prepared, and each agent's prompt saved in its ``launches/``.

    A brain no agent has is left out of the run: the person gives each agent its brains."""
    from langslice.cli.job import launch as launches

    found = projects.problems(project)
    if found:
        return Envelope.failure(
            RefusalCode.BAD_ARGUMENT, "; ".join(found), result=described(folder, project)
        )
    chosen = [agent] if agent else [name for name, held in project.agents.items() if held.brains]
    if agent and (agent not in project.agents or not project.agents[agent].brains):
        return Envelope.failure(
            RefusalCode.NOT_FOUND, f"The project has no agent {agent} with brains."
        )
    if not chosen:
        return Envelope.failure(
            RefusalCode.BAD_ARGUMENT,
            "No agent has a brain yet: give each agent its brains "
            f"(`langslice project {folder} assign BRAIN --agent NAME`, or in the window).",
        )
    running = [name for held in (project.agents[a] for a in chosen) for name in held.brains]
    project = project.model_copy(
        update={"brains": {name: project.brains[name] for name in running}}
    )
    made = prepare(folder, project, atlas_loader=atlas_loader)
    if made["failed"]:
        failed = "; ".join(f"brain {name}: {why}" for name, why in made["failed"].items())
        return Envelope.failure(RefusalCode.BAD_ARGUMENT, failed, result=made)
    agents: dict[str, Any] = {}
    for name in chosen:
        prompt = agent_prompt(folder, project, name, atlas_loader=atlas_loader)
        layout = JobLayout(projects.agent_folder(folder, name))
        saved = launches.save(layout, launches.ROLE, prompt)
        held = project.agents[name]
        agents[name] = {
            "brains": held.brains,
            "model": held.model,
            "effort": held.effort,
            "library": str(package_folder(layout.folder)),
            "prompt": prompt,
            "prompt_file": str(saved),
            "role": launches.ROLE,
        }
    result = {**described(folder, project), "agents": agents}
    if project.review is not None:
        result["review"] = review_launch(folder, project)
    envelope = Envelope(result=result)
    envelope.warnings = pixel_size_warnings(project)
    return envelope


def review_launch(folder: Path, project: Project) -> dict[str, Any]:
    """The fresh-eyes review as ``launch`` prints it: the reviewers' ``model``, ``effort`` and
    ``role``, the most ``rounds`` a brain gets, and each brain's ``critique`` prompt."""
    from langslice.verbs.descriptions.review import critique_prompt

    review = project.review
    assert review is not None
    return {
        "model": review.model,
        "effort": review.effort,
        "rounds": review.rounds,
        "role": REVIEW_ROLE,
        "critique": {
            name: critique_prompt(name, projects.brain_folder(folder, name))
            for name in project.brains
        },
    }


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
        return Envelope(result={**described(where, project), "window": shown()})
    if command == "launch":
        with stdout_to_stderr():
            return launch(where, project, args.agent, atlas_loader=atlas_loader)
    if command == "prepare":
        found = projects.problems(project)
        if found:
            return Envelope.failure(
                RefusalCode.BAD_ARGUMENT, "; ".join(found), result=described(where, project)
            )
        with stdout_to_stderr():
            made = prepare(where, project, atlas_loader=atlas_loader)
        envelope = Envelope(result={**described(where, project), **made})
        envelope.warnings = [
            *(f"brain {name}: {why}" for name, why in made["failed"].items()),
            *pixel_size_warnings(project),
        ]
        return envelope
    warnings: list[str] = []
    if command == "add":
        with stdout_to_stderr():
            found = section_images(args.paths, where / CONVERTED_DIR, progress=ConvertingLines())
        args.paths = found.images
        if found.skipped:
            warnings.append(f"Left out: {describe_skipped(found.skipped)}")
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
    envelope = Envelope(result=described(where, written))
    envelope.warnings = warnings
    return envelope


def run(args: argparse.Namespace) -> int:
    """``langslice project``: one command, its envelope on stdout; the exit code."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    return emit(call(args.folder, args.action, list(args.rest)))
