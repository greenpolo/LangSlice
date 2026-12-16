"""``langslice linear run``: the registration run of an agent LangSlice drives itself, and the job
spec every command that opens a stack makes from the job flags."""

from __future__ import annotations

import argparse
import textwrap
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from langslice.core.stack.section import INITIAL
from langslice.job.settings.flags import add_flags, values_from_args
from langslice.runtime.processes import module_command, start_detached

if TYPE_CHECKING:
    from langslice.job.settings.spec import JobSpec


def add_run_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p = subparsers.add_parser(
        "run",
        help="Order, position and transform a folder of sections",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("image_folder", help="Folder containing the section images")
    add_flags(p, "job")
    add_flags(p, "session")
    add_trace_argument(p)
    add_flags(p, "resume")
    p.add_argument(
        "--gui",
        action="store_true",
        help="Open the LangSlice window on this job (`langslice gui`) to watch the run; "
        "closing it does not stop the run",
    )


def add_trace_argument(p: argparse.ArgumentParser) -> None:
    """``--trace-dir`` (``linear run``, :func:`apply_trace_dir`)."""
    p.add_argument(
        "--trace-dir",
        default=None,
        metavar="PATH",
        help="Write a full-content JSONL trace of the agent session here. Overrides "
        "LANGSLICE_TRACE_DIR; without either there is none (the job folder's "
        "logs/events.jsonl holds the session's turns and calls)",
    )


def apply_trace_dir(args: argparse.Namespace) -> None:
    """``--trace-dir`` overrides ``LANGSLICE_TRACE_DIR`` for this process."""
    import os

    from langslice.agent.trace import TRACE_DIR_ENV

    if args.trace_dir:
        os.environ[TRACE_DIR_ENV] = args.trace_dir


def build_job_spec(
    args: argparse.Namespace,
    image_folder: str,
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
) -> tuple[JobSpec, dict[str, Any] | None]:
    """The spec the job flags give every command that opens a stack, ``--registration`` imported.

    Returns its report (None without one). ``ValueError`` for flags that cannot be combined, an
    unreadable or ambiguous registration, or one that places no section."""
    spec = spec_from_args(args, image_folder)
    registration = getattr(args, "registration", None)
    if not registration:
        return spec, None
    from langslice.verbs.jobs import with_registration

    return with_registration(spec, registration, atlas_loader=atlas_loader, emit=emit)


def spec_from_args(args: argparse.Namespace, image_folder: str) -> JobSpec:
    """The spec the parsed job flags give, ``--registration`` not yet imported."""
    from langslice.cli.converting import ConvertingLines
    from langslice.job.settings.spec import JobSpec

    registration = bool(getattr(args, "registration", None))
    return JobSpec.make(
        image_folder,
        registration=registration,
        progress=ConvertingLines(),
        **values_from_args(args),
    )


def open_gui(spec: Any) -> None:
    """Start ``langslice gui`` on the run's job folder in its own process (``logs/gui.log``)."""
    from langslice.job.folder.layout import locate_job_folder

    folder = locate_job_folder(spec.image_folder, spec.job_dir, register=False)
    try:
        start_detached(module_command("langslice", "gui", str(folder)), folder / "logs" / "gui.log")
    except OSError as exc:
        print(f"The LangSlice window could not be started: {exc}")


def apply_saved_agent_choice(args: argparse.Namespace) -> bool:
    """Fill ``--model`` (and ``--reasoning``) from the user's settings when none is named.

    True when it did; without the file, a chosen connection or a saved model, *args* stays."""
    if getattr(args, "model", None):
        return False
    from langslice.providers.user_settings import agent_choice

    choice = agent_choice()
    if choice is None:
        return False
    args.model = choice[0]
    if not getattr(args, "reasoning", None):
        args.reasoning = choice[1]
    return True


def run_linear(args: argparse.Namespace) -> None:
    import asyncio
    import os

    from langslice.agent.engine import run
    from langslice.agent.trace import TRACE_DIR_ENV

    apply_trace_dir(args)
    chosen = apply_saved_agent_choice(args)
    if chosen:
        print(
            f"Model: {args.model}"
            + (f"  Reasoning: {args.reasoning}" if args.reasoning else "")
            + " (from the LangSlice window's Settings)"
        )
    try:
        spec, _report = build_job_spec(args, args.image_folder)
    except ValueError as exc:
        raise SystemExit(f"langslice linear run: {exc}") from exc
    if getattr(args, "gui", False):
        open_gui(spec)

    print(f"Atlas: {spec.atlas}  Plane: {spec.plane}")
    print(f"Tasks: {', '.join(spec.tasks) or '(none)'}")
    interval = (
        f"{spec.position.interval_um}um"
        if spec.position.interval_um is not None
        else "not supplied"
    )
    thickness = (
        f"{spec.position.thickness_um}um"
        if spec.position.thickness_um is not None
        else "not supplied"
    )
    print(f"Interval: {interval}  Thickness: {thickness}")
    print(f"Folder: {spec.image_folder}  Resume: {spec.resume}")
    if os.environ.get(TRACE_DIR_ENV):
        print(f"Agent traces: {os.environ[TRACE_DIR_ENV]}")
    print()

    from langslice.verbs.library_reference import write_library

    state = asyncio.run(run(spec, emit=print, prepare=write_library))

    positioned = [s for s in state.slices if s.position_source != INITIAL]
    transformed = [s for s in state.slices if s.transform is not None]
    print()
    print("Linear run complete" if state.submitted else "Linear run ended without a submission")
    print(
        f"  Sections: {len(state.slices)}  Positioned: {len(positioned)}  "
        f"Transformed: {len(transformed)}"
    )
    if state.debrief:
        print("\nAgent debrief (what it reached for that was not there):")
        print(textwrap.indent(state.debrief, "  "))
    if state.interval_breaks:
        print(f"  Interval breaks: {state.interval_breaks}")
