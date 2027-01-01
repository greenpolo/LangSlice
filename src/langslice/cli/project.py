"""``langslice project FOLDER COMMAND``: a project, as the main agent edits it."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.cli.job.envelope import Envelope, Failed, Ok, emit, invalid, stdout_to_stderr
from langslice.job import project as projects
from langslice.job.converting import CONVERTED_DIR, Converting, describe_skipped, section_images
from langslice.job.folder.layout import JobLayout
from langslice.job.folder.window import current_view
from langslice.job.library_copy import make_copy, package_folder
from langslice.job.project import Project

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas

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
    "KEY=VALUE [KEY=VALUE ...], each VALUE JSON (a bare word is text; null gives a brain's "
    "setting back to the project's). The project's: atlas, plane, thickness_um, interval_um, "
    "pixel_size_um, tasks, instructions, exports, programs, and review "
    '({"model": M, "effort": E, "rounds": N}, model "" the main session\'s; null: no review). '
    "A brain's: atlas, plane, "
    "thickness_um, interval_um, pixel_size_um, stain, registration, notes, cells; pixel_size_um "
    "and cells also take a JSON file's path",
    "assign": "give a brain to an agent (made when new): assign BRAIN --agent NAME "
    "[--model M] [--effort E]",
    "prepare": "make or continue each brain's job folder from the project",
    "launch": "prepare the agents' brains and write each agent's launch prompt (a brain "
    "no agent has is left out): launch [--agent NAME]",
}
ARGUMENTS: dict[str, tuple[tuple[str, dict[str, Any]], ...]] = {
    "new": (("--name", {"default": ""}),),
    "add": (("paths", {"nargs": "+"}), ("--brain", {"default": ""})),
    "move": (("images", {"nargs": "+"}), ("--to", {"required": True})),
    "order": (("brain", {}), ("images", {"nargs": "+"})),
    "rename": (("old", {}), ("new", {})),
    "set": (("--brain", {}), ("settings", {"nargs": "+", "metavar": "KEY=VALUE"})),
    "launch": (("--agent", {"default": ""}),),
    "assign": (("brain", {}), ("--agent", {"required": True}), ("--model", {}), ("--effort", {})),
}
REVIEW_ROLE = "review"
JSON_FILE_SETTINGS = ("pixel_size_um", "cells")
"""The settings whose value may be the path of a JSON file holding it."""


def add_project_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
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


def shown() -> dict[str, Any]:
    """What the window shows: ``open`` false when no window is open, else its view's fields."""
    view = current_view()
    return view.model_dump(mode="json") if view is not None and view.open else {"open": False}


def converting_lines() -> Callable[[Converting], None]:
    """Slide conversion progress as stderr lines: one when a scene starts, one each quarter."""
    said: list[tuple[str, str, int]] = []

    def hear(heard: Converting) -> None:
        step = (Path(heard.source).name, heard.scene, int(heard.fraction * 4))
        if said[-1:] != [step]:
            said.append(step)
            percent = round(heard.fraction * 100)
            print(f"[convert] {step[0]} {heard.scene}: {percent}%", file=sys.stderr, flush=True)

    return hear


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
    return [
        f"brain {name}: {len(files)} of its files give no pixel size ({files[0]}, ...): ask the "
        "person for the micrometres per pixel of the scans and set pixel_size_um"
        for name, files in projects.unknown_pixel_sizes(project).items()
    ]


def setting_value(key: str, text: str) -> object:
    """``set``'s value of *key*: JSON, else the text; for :data:`JSON_FILE_SETTINGS` also the
    contents of the JSON file *text* names."""
    path = Path(text).expanduser()
    if key in JSON_FILE_SETTINGS and not text.lstrip().startswith(("{", "[")) and path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{key}: could not read JSON from {path}: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        if key in JSON_FILE_SETTINGS:
            raise ValueError(f"{key}: neither an existing JSON file nor inline JSON") from None
        return text


def edit_request(command: str, args: argparse.Namespace) -> dict[str, object]:
    """The project edit (:data:`~langslice.job.project.ProjectEdit`) a command asks for."""
    match command:
        case "add":
            return {"op": "add", "paths": args.paths, "brain": args.brain}
        case "move":
            return {"op": "move", "images": args.images, "to": args.to}
        case "order":
            return {"op": "order", "brain": args.brain, "images": args.images}
        case "rename":
            return {"op": "rename", "brain": args.old, "to": args.new}
        case "assign":
            return {
                "op": "assign",
                "brain": args.brain,
                "agent": args.agent,
                "model": args.model or None,
                "effort": args.effort or None,
            }
        case _:
            settings: dict[str, object] = {}
            for given in args.settings:
                key, equals, text = str(given).partition("=")
                if not equals or not key:
                    raise ValueError(f"set takes KEY=VALUE settings; got {given!r}")
                settings[key] = setting_value(key, text)
            if args.brain:
                return {"op": "facts", "brain": args.brain, "facts": settings}
            only = sorted(
                set(settings) & set(projects.BRAIN_FACTS) - set(projects.PROJECT_SETTINGS)
            )
            if only:
                raise ValueError(f"{', '.join(only)}: a brain's setting; add --brain NAME")
            return {"op": "settings", "settings": settings}


def prepare(
    folder: Path, project: Project, *, atlas_loader: Callable[[str], BrainAtlas] | None = None
) -> dict[str, Any]:
    """Make or continue each brain's job folder; each brain made and the failures.

    A brain whose job was made from other settings is remade when its job holds no
    registration yet; with one, the refusal stands."""
    from langslice.job.host_inputs import InputsChangedError
    from langslice.verbs.handle import create, with_registration

    made: dict[str, Any] = {}
    failed: dict[str, str] = {}
    for name, brain in project.brains.items():
        spec = projects.brain_spec(folder, project, name)
        remade = False
        try:
            if brain.registration:
                spec, _report = with_registration(
                    spec, brain.registration, atlas_loader=atlas_loader
                )
            try:
                opened = create(spec, atlas_loader=atlas_loader, door="cli")
            except InputsChangedError:
                if not projects.nothing_registered(folder, name):
                    raise
                fresh = spec.with_changes(resume=False)
                opened = create(fresh, atlas_loader=atlas_loader, door="cli")
                remade = True
        except (OSError, ValueError) as exc:
            failed[name] = str(exc)
            continue
        made[name] = {
            "job_folder": str(opened.job.layout.folder),
            "sections": len(opened.job.state.slices),
            "remade": remade,
        }
    return {"brains": made, "failed": failed}


def launch(
    folder: Path,
    project: Project,
    agent: str,
    *,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
) -> Envelope:
    """``launch``: the agents' brains prepared, each agent's prompt saved in its ``launches/``.

    A brain no agent has is left out: the person gives each agent its brains."""
    from langslice.cli.job.launch import ROLE, launch_prompt, save

    chosen = [agent] if agent else [name for name, held in project.agents.items() if held.brains]
    if agent and (agent not in project.agents or not project.agents[agent].brains):
        return invalid(f"The project has no agent {agent} with brains.")
    if not chosen:
        return invalid(
            "No agent has a brain yet: give each agent its brains "
            f"(`langslice project {folder} assign BRAIN --agent NAME`, or in the window).",
        )
    running = [name for held in (project.agents[a] for a in chosen) for name in held.brains]
    project = project.model_copy(update={"brains": {n: project.brains[n] for n in running}})
    made = prepare(folder, project, atlas_loader=atlas_loader)
    if made["failed"]:
        failed = "; ".join(f"brain {name}: {why}" for name, why in made["failed"].items())
        return invalid(failed, result=made)
    agents: dict[str, Any] = {}
    for name in chosen:
        held = project.agents[name]
        layout = JobLayout(projects.agent_folder(folder, name))
        brains = [project.brains[brain] for brain in held.brains]
        notes = {
            brain: " ".join(
                part for part in (f"Stain: {b.stain}." if b.stain else "", b.notes) if part
            )
            for brain, b in zip(held.brains, brains, strict=True)
        }
        prompt = launch_prompt(
            [projects.brain_folder(folder, brain) for brain in held.brains],
            layout,
            project=project.name,
            notes=notes,
            instructions=project.instructions,
            atlas_loader=atlas_loader,
            library=make_copy(layout.folder),
        )
        agents[name] = {
            "brains": held.brains,
            "model": held.model,
            "effort": held.effort,
            "library": str(package_folder(layout.folder)),
            "prompt": prompt,
            "prompt_file": str(save(layout, ROLE, prompt)),
            "role": ROLE,
        }
    result = {**described(folder, project), "agents": agents}
    if project.review is not None:
        result["review"] = review_launch(folder, project)
    return Ok(result=result, warnings=tuple(pixel_size_warnings(project)))


def review_launch(folder: Path, project: Project) -> dict[str, Any]:
    """The fresh-eyes review as ``launch`` prints it: the reviewers' ``model``, ``effort``,
    ``role``, the most ``rounds`` a brain gets, and each brain's ``critique`` prompt."""
    from langslice.verbs.prompt import critique_prompt

    review = project.review or projects.ProjectReview()
    critique = {
        name: critique_prompt(name, projects.brain_folder(folder, name)) for name in project.brains
    }
    return {
        "model": review.model,
        "effort": review.effort,
        "rounds": review.rounds,
        "role": REVIEW_ROLE,
        "critique": critique,
    }


def call(
    folder: str,
    command: str,
    rest: list[str],
    *,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
) -> Envelope:
    """Run one command on the project in *folder*; its envelope."""
    where = Path(folder).expanduser().resolve()
    parser = argparse.ArgumentParser(
        prog=f"langslice project FOLDER {command}", exit_on_error=False
    )
    for name, options in ARGUMENTS.get(command, ()):
        parser.add_argument(name, **options)
    try:
        args = parser.parse_args(rest)
        if command == "new":
            return Ok(result=described(where, projects.new_project(where, args.name)))
        project = projects.read_project(where)
    except FileNotFoundError:
        return invalid(
            f"No LangSlice project in {where}: make it with `langslice project {where} new`."
        )
    except (argparse.ArgumentError, SystemExit, FileExistsError, ValueError) as exc:
        return invalid(f"{command}: {exc}")
    if command == "show":
        return Ok(result={**described(where, project), "window": shown()})
    if command in ("launch", "prepare") and (found := projects.problems(project)):
        return invalid("; ".join(found), result=described(where, project))
    if command == "launch":
        with stdout_to_stderr():
            return launch(where, project, args.agent, atlas_loader=atlas_loader)
    if command == "prepare":
        with stdout_to_stderr():
            made = prepare(where, project, atlas_loader=atlas_loader)
        failed = [f"brain {name}: {why}" for name, why in made["failed"].items()]
        warnings = (*failed, *pixel_size_warnings(project))
        return Ok(result={**described(where, project), **made}, warnings=warnings)
    said: list[str] = []
    if command == "add":
        with stdout_to_stderr():
            found = section_images(args.paths, where / CONVERTED_DIR, progress=converting_lines())
        args.paths = found.images
        if found.skipped:
            said.append(f"Left out: {describe_skipped(found.skipped)}")
    try:
        changed = projects.edited(project, edit_request(command, args))
        checked = Project.model_validate_json(changed.model_dump_json())
        written = projects.write_project(where, checked)
    except projects.StaleProject as exc:
        return Failed(message=str(exc))
    except ValueError as exc:
        return invalid(str(exc))
    return Ok(result=described(where, written), warnings=tuple(said))


def run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    return emit(call(args.folder, args.action, list(args.rest)))
