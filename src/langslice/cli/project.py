"""``langslice project FOLDER COMMAND``: a project, as the main agent edits it.

The person edits a project in the LangSlice window; their main agent edits the
same project file (:mod:`langslice.job.project`) with these commands, and the
window shows the change as the file changes. Each command checks its change,
writes the file whole and prints one JSON envelope on stdout
(:mod:`langslice.cli.job.envelope`) whose ``result`` is the project as it now
stands, with what keeps it from a run (``problems``) and the brains no agent
registers yet (``unassigned``).

Commands: ``new``, ``show``, ``add``, ``move``, ``order``, ``rename``, ``set``,
``assign``, ``prepare`` (each brain's job folder made, or continued, from the
project) and ``launch`` (the agents' brains prepared and one launch prompt per
agent written into its folder; a brain no agent has is left out of the run).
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
from langslice.job.folder.layout import JobLayout
from langslice.job.project import Project
from langslice.job.settings.flags import load_json_arg

COMMANDS = {
    "new": "make the project in FOLDER (made when missing): new [--name NAME]",
    "show": "print the project",
    "add": "add images or folders of images: add PATH [PATH ...] [--brain NAME]; "
    "without --brain they are grouped into proposed brains",
    "move": "move images to a brain (made when new): move IMAGE [IMAGE ...] --to BRAIN",
    "order": "put a brain's images in order: order BRAIN IMAGE [IMAGE ...]",
    "rename": "rename a brain: rename OLD NEW",
    "set": "set the project's settings, or one brain's with --brain NAME: set [--brain NAME] "
    "[--atlas A] [--plane P] [--thickness-um N] [--interval-um N] [--pixel-size-um N or JSON] "
    "[--stain TEXT] [--registration FILE] [--notes TEXT] [--cells JSON] (the last four per "
    "brain) [--tasks position,transform,nonlinear] [--instructions TEXT] "
    "[--exports quint,dmc-brainmap,abba]",
    "assign": "give a brain to an agent (made when new): assign BRAIN --agent NAME "
    "[--model M] [--effort E]",
    "prepare": "make or continue each brain's job folder from the project",
    "launch": "prepare the agents' brains and write each agent's launch prompt (a brain "
    "no agent has is left out): launch [--agent NAME]",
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
        p.add_argument("--pixel-size-um")
        p.add_argument("--stain")
        p.add_argument("--registration")
        p.add_argument("--notes")
        p.add_argument("--cells")
        p.add_argument("--tasks")
        p.add_argument("--instructions")
        p.add_argument("--exports")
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
    }


SHARED = ("atlas", "plane", "thickness_um", "interval_um", "pixel_size_um")
BRAIN_ONLY = ("stain", "registration", "notes", "cells")


def _listed(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _set(project: Project, args: argparse.Namespace) -> Project:
    """*project* with the settings ``set`` names: the project's, or with
    ``--brain`` that brain's (``--stain``, ``--registration``, ``--notes`` and
    ``--cells``, a JSON list of cell maps, are a brain's only); the steps, the
    instructions and the exports are the project's. Every value is checked
    (:func:`langslice.job.project.set_project`, ``set_brain``)."""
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
    return projects.set_project(project, **asked)


def pixel_sizes(text: str, *, brain: bool) -> object:
    """``--pixel-size-um``: one number, or for a brain whose files differ JSON
    ``{file name: um}`` (inline or a file's path)."""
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
    """Make or continue each brain's job folder from *project*; each brain's
    folder and section count, and the brains that failed with why."""
    from langslice.verbs.jobs import create, with_registration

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


def agent_prompt(folder: Path, project: Project, agent: str, *, atlas_loader: Any = None) -> str:
    """The prompt that launches agent *agent* of the project in *folder* on its
    brains, each brain's job folder already made (:func:`prepare`).

    Its Python environment, scripts and scratch are the agent's own folder
    (``agents/<agent>/``), shared by its brains; the rest is
    :func:`langslice.mcp.server.brains_mcp_statement`.
    """
    from langslice.cli.job import environment
    from langslice.job.folder.layout import JobLayout
    from langslice.mcp.server import Session, brains_mcp_statement, open_folder
    from langslice.runtime.machine import machine_words
    from langslice.runtime.slots import gpu_slots
    from langslice.verbs.descriptions.door_text import BRAINS_ROLE, BRAINS_SCRIPTING
    from langslice.verbs.library_reference import write_library

    def no_job(path: str) -> Any:
        raise ValueError(f"No LangSlice job in {path}: run `langslice project {folder} prepare`")

    brains = project.agents[agent].brains
    own = JobLayout(projects.agent_folder(folder, agent))
    for part in (own.folder / "scripts", own.folder / "scratch"):
        part.mkdir(parents=True, exist_ok=True)
    environment.ensure(own)
    write_library(own.folder)
    places = {name: projects.brain_folder(folder, name) for name in brains}
    for place in places.values():
        write_library(place)
    first = places[brains[0]]
    scripting = BRAINS_SCRIPTING.format(
        folder=own.folder,
        brain=first,
        python=environment.python_of(environment.env_dir(own)),
        install=environment.install_command(own),
        machine=machine_words(),
        slots=gpu_slots(),
    )
    named: list[tuple[str, Session]] = []
    try:
        for name, place in places.items():
            named.append((name, open_folder(str(place), no_job, atlas_loader)))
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
        statement = brains_mcp_statement(
            named, scripting=scripting, notes=notes, instructions=project.instructions
        )
    finally:
        for _name, session in named:
            session.close()
    listed = ", ".join(f"{name} ({place})" for name, place in places.items())
    return BRAINS_ROLE.format(project=project.name, listed=listed) + "\n\n" + statement


def launch(folder: Path, project: Project, agent: str, *, atlas_loader: Any = None) -> Envelope:
    """``launch``: the agents' brains prepared, and each agent's prompt (or
    *agent*'s) saved in its folder's ``launches/``; the result names each
    prompt and its file. A brain no agent has is left out of the run: the
    person gives each agent its brains."""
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
            "prompt": prompt,
            "prompt_file": str(saved),
            "role": launches.ROLE,
        }
    return Envelope(result={**described(folder, project), "agents": agents})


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
