"""DeepSlice as a LangSlice tool, ``deepslice_place``: the adapter.

It is a tool of every job (its row of the tool table names
``langslice.engines._deepslice.plugin:tools``).

Options (``plugin_config``; any other is refused when the tool is built):
``ensemble`` (true: the paper's two-network model, DeepSlice's own default
for mouse), ``long_edge`` (3072: the long edge, in
pixels, of the image written for DeepSlice; a file of that size or smaller
goes in with its delivered pixels, and DeepSlice shrinks it to 299 itself)
and ``cache_folder`` (where its weights are kept; empty is
``~/.cache/langslice/deepslice``). DeepSlice 1.2.8 is vendored beside this
module and runs in this process (``engine.py``) on TensorFlow, imported
only when the tool runs; when its weights cannot be fetched a call is
refused ``ENGINE_UNAVAILABLE``.

Offered on the Allen mouse atlases and ``ccfv3augmented_mouse_25um``,
coronal jobs only; absent (and unnamed in any other tool's text) elsewhere.
Its inputs are the sections as the agent oriented them (quarter turn and
flip), the delivered pixels, no preprocessing. Its parts: ``positions``,
``angles`` and, only while the transform task is on and ``elastix_affine``
is on (the marks in the description), ``transform``. A call writes the
parts asked for as one undo step (``writes.py``); an empty ``write``
proposes and writes nothing. Every call saves
``plugins/deepslice_place/calls/<n>_place/``: the images written, DeepSlice's run
(``engine/``), ``out.json`` (the run's request and answer),
``settings.json`` and ``rows.json`` (``reply.py``).

Signs. With ``order`` anterior first, DeepSlice's depth falls along the
index, so the interval it is given is NEGATIVE; the tool passes
``-interval`` and the agent never sees or chooses a sign.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from langslice.engines._deepslice import engine, reply, writes
from langslice.engines._deepslice.engine import EngineRequest
from langslice.engines._deepslice.network import ENGINE
from langslice.engines._deepslice.proposal import (
    Plane,
    ProposalRow,
    in_plane_params,
    proposal_rows,
    voted_angles,
)
from langslice.engines._deepslice.reply import Answer, Arguments, CallFacts
from langslice.engines._deepslice.writes import (
    PROPERTY,
    AnswerPart,
    PartChoice,
    Written,
)
from langslice.engines._shared.blocks import call_folder
from langslice.engines._shared.declared import engine_tool
from langslice.engines._shared.options import known_options
from langslice.engines._shared.positioning import listed, long_edge, option, write_png
from langslice.engines._shared.weights import weights_folder
from langslice.plugin_api import (
    Picture,
    Proposal,
    RefusalCode,
    Refused,
    Section,
    ToolContext,
    ToolResult,
    ToolsOn,
    ToolSpec,
)
from langslice.runtime import service

OPTIONS = ("ensemble", "long_edge", "cache_folder")
NAMED, MARKED = "named", "marked damage"


@dataclass(frozen=True)
class Options:
    """Hold the plugin's options (``plugin_config``).

    Parameters
    ----------
    ensemble
        Whether DeepSlice averages its two mouse networks.
    long_edge
        The long edge, in pixels, of the image written for DeepSlice.
    cache_folder
        Where DeepSlice's weights are kept; empty is
        ``~/.cache/langslice/deepslice``.
    """

    ensemble: bool = True
    long_edge: int = 3072
    cache_folder: str = ""

    @classmethod
    def from_config(cls, config: Mapping[str, object] | None) -> Options:
        """Read the options a job's ``plugin_config`` gives.

        Parameters
        ----------
        config
            The plugin's entry of ``plugin_config``; None gives the defaults.

        Returns
        -------
        Options
            The options.

        Raises
        ------
        PluginError
            For an option the plugin does not take.
        ValueError
            For a value of the wrong kind.
        """
        given = known_options("deepslice_place", config, OPTIONS)
        return cls(
            ensemble=option(given, "ensemble", cls.ensemble),
            long_edge=long_edge(given),
            cache_folder=option(given, "cache_folder", cls.cache_folder),
        )

    @property
    def weights_folder(self) -> Path:
        """Return the folder that keeps DeepSlice's weights."""
        return weights_folder(ENGINE, self.cache_folder)


EVERY_SECTION: list[str] = []
FOLDER_ORDER: list[str] = []


def _deepslice_description(on: ToolsOn) -> str:
    rough_transform = on.say("elastix_affine", ", and rough in-plane transform")
    orient_first = on.say("interactive_transform", "Orient sections first so angle votes agree. ")
    damage_named = on.say("mark_damage", " (mark_damage)")
    parts = on.listed(
        [
            ("", '"positions"'),
            ("", '"angles"'),
            ("elastix_affine", '"transform" (poor on damaged sections)'),
        ],
        last="or",
    )
    return "\n".join(
        (
            "Place coronal mouse sections with DeepSlice (neural network).",
            "",
            f"Predicts position, pitch, yaw{rough_transform} per section from oriented images "
            "alone (whole coronal mouse sections only; does not read the atlas), then votes one "
            f"stack cutting angle (mid-brain sections weigh most). {orient_first}Writes the parts "
            "listed in write as one undo step (clears affected deformations; frozen properties "
            "answer FROZEN).",
            "",
            "Args:",
            "  sections: Filenames to run (empty=all); angle vote and spacing use these.",
            "  order: Established anterior-to-posterior order listing every run section once; "
            "spaces evenly using job interval or DeepSlice estimate. Empty keeps independent "
            "predictions.",
            "  bad_sections: Filenames excluded from angle vote and spacing (damaged, hemisected, "
            "outside atlas; still placed from neighbours when ordered). Omit to exclude marked "
            f"damage{damage_named}; [] excludes none.",
            f"  write: List of {parts}. Omit for all writable parts; [] proposes without writing.",
            "  view: Return positioning picture of written or proposed sections.",
        )
    )


def deepslice_place(
    *,
    sections: list[str] = EVERY_SECTION,
    order: list[str] = FOLDER_ORDER,
    bad_sections: list[str] | None = None,
    write: list[str] | None = None,
    view: bool = False,
) -> None: ...


def tools(config: Mapping[str, object] | None = None) -> list[ToolSpec]:
    """Return the plugin's one tool, ``deepslice_place``.

    Parameters
    ----------
    config
        The plugin's entry of the job's ``plugin_config`` (``ensemble``,
        ``long_edge``, ``cache_folder``), when the job has one.

    Returns
    -------
    list of ToolSpec
        The tool, offered on the Allen mouse atlases and the augmented
        CCFv3 atlas, coronal jobs only.
    """
    options = Options.from_config(config)
    meta = {
        "method": "DeepSlice 1.2.8",
        "commit": "b0d6965",
        "paper": "Carey et al. 2023, Nat Commun",
        "engine": "langslice.engines._deepslice",
        "ensemble": options.ensemble,
    }
    return [
        engine_tool(
            "deepslice_place",
            deepslice_place,
            Handler(options),
            description=_deepslice_description,
            version="1",
            meta=meta,
        )
    ]


@dataclass(frozen=True)
class Handler:
    """Answer ``deepslice_place`` calls with the plugin's options.

    Parameters
    ----------
    options
        The plugin's options.
    """

    options: Options

    def __call__(
        self,
        context: ToolContext,
        sections: list[str] | None = None,
        order: list[str] | None = None,
        bad_sections: list[str] | None = None,
        write: list[str] | None = None,
        view: bool = False,
    ) -> ToolResult:
        """Run DeepSlice on a call's sections and write what it asks.

        Parameters
        ----------
        context
            The tool call's context.
        sections
            Filenames to run; None or empty for every section.
        order
            The cutting order as filenames; None or empty for none.
        bad_sections
            Filenames left out of DeepSlice's vote; None for the sections
            with marked damage.
        write
            The parts to write; None for every part the job allows.
        view
            Whether the reply carries the positioning picture.

        Returns
        -------
        ToolResult
            The reply and, with ``view``, the positioning pictures.
        """
        arguments = Arguments(
            sections=list(sections or []),
            order=list(order or []),
            bad_sections=listed(bad_sections),
            write=listed(write),
            view=view,
        )
        return place(context, self.options, arguments)


def place(context: ToolContext, options: Options, arguments: Arguments) -> ToolResult:
    """Run DeepSlice on a call's sections and write the parts it asks.

    Parameters
    ----------
    context
        The tool call's context.
    options
        The plugin's options.
    arguments
        The call's arguments.

    Returns
    -------
    ToolResult
        The reply (the stack, the per-section rows, what was written) and,
        with ``view``, the positioning pictures.

    Raises
    ------
    Refused
        ``ENGINE_UNAVAILABLE`` without its weights; ``BAD_ARGUMENT``
        for arguments that cannot run; ``FIT_FAILED`` when DeepSlice fails.
    """
    views = {section.id: section for section in context.sections}
    run_ids, ordered = _run_and_order(context, arguments)
    choice = _asked(context, views, run_ids, arguments.write)
    bad = _bad_sections(context, run_ids, arguments.bad_sections)
    interval = _job_interval(context)
    signed = -interval if ordered and interval else None
    folder = call_folder(context, "place")
    ran = _ran(context, options, run_ids, ordered, bad, signed, folder)
    run, rows, stack = ran.run, ran.rows, ran.stack
    if choice.writes:
        written = writes.write(context, run, rows, stack, choice)
    else:
        written = writes.proposed(context, run, rows, stack, choice)

    facts = CallFacts(
        views=views,
        run_ids=run_ids,
        ordered=bool(ordered),
        bad=bad,
        interval_um=interval,
        angles_frozen=any("angles" in view.frozen for view in views.values()),
    )
    answer = Answer(facts, choice, run, rows, stack, written)
    settings = reply.Settings(
        arguments=arguments,
        interval_um_signed_passed=signed,
        ensemble=options.ensemble,
        long_edge=options.long_edge,
    )
    reply.save_record(answer, settings, folder)
    pictures = _pictures(context, answer, view=arguments.view)
    return reply.answered(answer, pictures, view_sentence=not arguments.view)


@dataclass(frozen=True)
class _Ran:
    """Hold one DeepSlice run, its rows in proposed order and its voted angles."""

    run: engine.EngineRun
    rows: list[ProposalRow]
    stack: tuple[float, float] | None


def _ran(
    context: ToolContext,
    options: Options,
    run_ids: list[str],
    ordered: list[str],
    bad: Mapping[str, str],
    signed: float | None,
    folder: Path,
) -> _Ran:
    """Run DeepSlice on *run_ids*, its images and files under *folder*."""
    weights = engine.fetched_weights(options.weights_folder)
    images = tuple((section, _write_png(context, section, folder, options)) for section in run_ids)
    request = EngineRequest(
        images=images,
        order=tuple(ordered),
        bad_sections=tuple(bad),
        interval_um=signed,
        ensemble=options.ensemble,
        weights=weights,
        out_folder=folder / "engine",
    )
    run = service.run(engine.run_deepslice, request)
    engine.save_run(request, run, folder / "out.json")
    rows = proposal_rows(context, run)
    rows.sort(key=_proposed_order)
    return _Ran(run, rows, voted_angles(rows))


def proposals(
    context: ToolContext,
    options: Options,
    sections: list[str],
    order: list[str],
    bad_sections: list[str] | None,
) -> tuple[list[Proposal], list[tuple[str, Refused]]]:
    """DeepSlice's answer for *sections* as proposals not written, and each
    section it placed nowhere with its refusal: what
    ``langslice.engines.deepslice`` returns. Each proposal holds at
    DeepSlice's plane (``at_position_mm``, and the stack's voted angles as
    ``at_angles``): its in-plane transform read there, or, where the section's
    affine is frozen or has no pixel size, its position alone. One run over
    the sections, in this process, its files in a folder deleted after."""
    arguments = Arguments(
        sections=list(sections), order=list(order), bad_sections=bad_sections, write=[], view=False
    )
    run_ids, ordered = _run_and_order(context, arguments)
    bad = _bad_sections(context, run_ids, bad_sections)
    interval = _job_interval(context)
    signed = -interval if ordered and interval else None
    with tempfile.TemporaryDirectory(prefix="langslice-deepslice-") as folder:
        ran = _ran(context, options, run_ids, ordered, bad, signed, Path(folder))
        planes: dict[str, Plane] = {
            row.id: (row.final.position_mm, ran.stack or context.section(row.id).angles)
            for row in ran.rows
            if row.final is not None and row.refused is None
        }
        params = in_plane_params(context, ran.run, planes)
    made: list[Proposal] = []
    failed: list[tuple[str, Refused]] = []
    for row in ran.rows:
        plane = planes.get(row.id)
        if plane is None:
            failed.append(
                (
                    row.id,
                    Refused(
                        RefusalCode.FIT_FAILED,
                        f"DeepSlice placed {row.id} nowhere: {row.refused or 'no plane'}",
                    ),
                )
            )
            continue
        here = context.section(row.id)
        numbers = params.get(row.id)
        if numbers is not None and "affine" not in here.frozen:
            proposal = here.transform_from(params=numbers, note=writes.TRANSFORM_NOTE)
        else:
            proposal = here.placed_at(plane[0])
        made.append(proposal.at(position_mm=plane[0], angles=plane[1]))
    return made, failed


def _proposed_order(row: ProposalRow) -> tuple[bool, float, str]:
    """Order rows by proposed position; unplaced rows last."""
    return row.position_mm is None, row.position_mm or 0.0, row.id


def _run_and_order(context: ToolContext, arguments: Arguments) -> tuple[list[str], list[str]]:
    """Return the section ids run and the cutting order as ids."""
    run = [section.id for section in context.sections]
    if arguments.sections:
        run = [context.section(name).id for name in arguments.sections]
    if len(set(run)) != len(run):
        raise Refused(RefusalCode.BAD_ARGUMENT, "a section is named twice in sections")

    ordered = [context.section(name).id for name in arguments.order]
    repeated = len(set(ordered)) != len(ordered)
    if ordered and (repeated or set(ordered) != set(run)):
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            "order must list every section run exactly once, anterior to posterior",
        )
    if ordered and len(run) < 2:
        raise Refused(RefusalCode.BAD_ARGUMENT, "order needs at least two sections")

    return run, ordered


def _bad_sections(context: ToolContext, run: list[str], names: list[str] | None) -> dict[str, str]:
    """Return the bad sections and why: those named, else the marked."""
    if names is None:
        bad = {section: MARKED for section in run if context.section(section).damaged_regions}
    else:
        bad = _named_bad(context, run, names)
    if len(bad) >= len(run):
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            "every section is a bad section; DeepSlice needs at least one section to vote",
        )
    return bad


def _named_bad(context: ToolContext, run: list[str], names: list[str]) -> dict[str, str]:
    """Return the bad sections a call names, each run."""
    named = [context.section(name).id for name in names]
    outside = [section for section in named if section not in run]
    if outside:
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            f"bad_sections names sections that are not run: {outside}",
        )
    return dict.fromkeys(named, NAMED)


def _asked(
    context: ToolContext,
    views: Mapping[str, Section],
    run: Sequence[str],
    write: list[str] | None,
) -> PartChoice:
    """Resolve the parts a call writes: those named, else every allowed."""
    available = [AnswerPart.POSITIONS, AnswerPart.ANGLES]
    if is_transform_available(context):
        available.append(AnswerPart.TRANSFORM)
    if write is None:
        parts = _writable(available, views, run)
        return PartChoice(available=available, parts=parts, propose_only=False)

    unknown = [part for part in write if part not in available]
    if unknown:
        takes = " and ".join(repr(str(part)) for part in available)
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            f"write takes {takes} (a list; empty writes nothing); got {unknown}",
        )
    parts = [part for part in available if part in write]
    return PartChoice(available=available, parts=parts, propose_only=not write)


def _writable(
    available: list[AnswerPart],
    views: Mapping[str, Section],
    run: Sequence[str],
) -> list[AnswerPart]:
    """Return the parts some section run lets the agent write."""
    parts: list[AnswerPart] = []
    for part in available:
        if any(PROPERTY[part] not in views[name].frozen for name in run):
            parts.append(part)
    return parts


def is_transform_available(context: ToolContext) -> bool:
    """Tell whether the ``transform`` part exists for a job.

    It exists exactly where the description names it: the transform task
    is on, ``elastix_affine`` is on (so its sentences stand), and some
    section's affine is not frozen.

    Parameters
    ----------
    context
        The tool call's context.

    Returns
    -------
    bool
        True where a call may write in-plane transforms.
    """
    if not context.task_on("transform"):
        return False
    switched_off = frozenset(str(name) for name in context.spec.get("disabled", ()))
    if not ToolsOn(switched_off).has("elastix_affine"):
        return False
    return not all("affine" in view.frozen for view in context.sections)


def _job_interval(context: ToolContext) -> float | None:
    """Return the job's section interval in micrometres, or None."""
    interval = context.spec["position"].get("interval_um")
    return None if interval is None else float(interval)


def _write_png(context: ToolContext, section: str, folder: Path, options: Options) -> Path:
    """Write a section as the agent oriented it, its delivered pixels."""
    raster = context.section(section).raster(level=options.long_edge, raw=True)
    return write_png(raster.array, folder, section)


def _pictures(context: ToolContext, answer: Answer, *, view: bool) -> list[Picture]:
    """Return the positioning pictures, none without ``view``.

    The written sections as they now stand; with nothing written, the
    proposal, captioned as not written.
    """
    if not view:
        return []
    if _has_landed(answer.choice, answer.written):
        positions = answer.written.positions
        moved = [row.id for row in answer.rows if row.id in positions]
        return context.pictures.positioning_picture(moved or [row.id for row in answer.rows])
    return _proposal_pictures(context, answer)


def _proposal_pictures(context: ToolContext, answer: Answer) -> list[Picture]:
    """Return the positioning pictures of the proposal, not written."""
    proposed = answer.choice.shown
    with_position = AnswerPart.POSITIONS in proposed
    angles = answer.stack if AnswerPart.ANGLES in proposed else None
    shown = [row for row in answer.rows if row.refused is None]
    proposals = [
        context.section(row.id).placed_at(row.position_mm)
        for row in shown
        if with_position and row.position_mm is not None
    ]
    return context.pictures.positioning_picture(
        [row.id for row in shown], proposals=proposals, angles=angles or None
    )


def _has_landed(choice: PartChoice, written: Written) -> bool:
    """Tell whether a call wrote positions or the stack's angles."""
    landed = bool(written.positions) or written.angles_written
    return choice.writes and landed
