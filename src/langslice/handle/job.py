"""The script door: ``langslice.open_job(folder)`` and the verbs as methods.

A script (or a coding agent's Python) opens a job folder and calls the same
verbs the agent tools and the CLI offer, by the same names and arguments
(:mod:`langslice.tools.descriptions.render`)::

    import langslice

    job = langslice.open_job("/data/brain1")       # the job folder or its images
    job.status()["rows"]
    reply = job.look(mode="overlay", sections=["s01.tif"])
    reply.pictures                                  # its pictures: .image, .number, .path

Each method returns the tool's reply as a plain, JSON-safe dict
(:class:`Reply`): the result the agent CLI gives under ``result`` (whole,
not shortened), every status row with every field (null where absent), and
each entry of its ``pictures`` with the ``path`` of its file. The pictures
are saved in the job folder with their layers as every door saves them, and
a method returns once they are on disk; the pictures themselves are on the
reply's ``pictures`` attribute (not a key), each a
:class:`~langslice.library.picture.Picture` (``image``, ``number``, ``path``,
``caption``). ``look``'s ``resolution`` takes any size from
128 px to the source's own pixels. Writes go through the job: one undo step each,
checkpointed, and picked up by an agent working on the same folder
(``Job.sync``), whose writes this handle picks up before each call.

A script makes a job with :func:`create_job` (a folder of sections and the
settings ``langslice job FOLDER init`` takes, or a :class:`JobSpec`), the
same ingest every host uses, and gets the same handle
(``docs/developers/library.md``).

A plugin's tool that starts background work returns once the call has
started; the work lands in the background and :meth:`JobHandle.wait` returns
the landing result (notice, pictures). :meth:`JobHandle.close` (or leaving the
``with`` block) waits for it, and a script that exits without either has every
open job closed for it at exit, while threads can still start
(:func:`langslice.job.pictures.at_exit`).

A method of the script's own goes into the job through :attr:`JobHandle.context`
(:class:`ScriptContext`): the context a tool plugin's handler gets
(:class:`langslice.library.context.ToolContext`), its writes recorded as
``script``, each outermost write one undo step, every read synced first.

Nothing here loads the agent framework or a model client.
"""

from __future__ import annotations

import contextlib
import dataclasses
import faulthandler
import functools
import inspect
import logging
import math
import os
import weakref
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langslice.handle.replies import Reply, library_reply
from langslice.handle.script_context import ScriptContext
from langslice.job.settings.spec import JobSpec
from langslice.library.atlas import Atlas
from langslice.library.picture import Picture
from langslice.library.pictures import Pictures
from langslice.library.proposal import Proposal
from langslice.library.section import Section
from langslice.library.writes import WriteResult, Writes
from langslice.toolbox.jobs import Opened, open_folder
from langslice.tools.bookkeeping.abba_export import AbbaExported, export_abba
from langslice.tools.bookkeeping.dmc_export import (
    DmcExported,
    export_dmc_brainmap,
)

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionMaps


logger = logging.getLogger(__name__)


_OPEN: dict[int, weakref.ref[Opened]] = {}
_BEHIND: weakref.WeakKeyDictionary[JobHandle, Opened] = weakref.WeakKeyDictionary()


def opened_behind(handle: JobHandle) -> Opened:
    """The open job behind a script's *handle* (its ``Job``, its workspace,
    its state), for LangSlice's own doors and tests. A script works through
    the handle: what is behind it is not part of the library, and changing
    the state there goes around the job's undo steps."""
    return _BEHIND[handle]


@functools.cache
def _hook_exit() -> None:
    """Close the jobs a script left open when the interpreter stops, once."""
    from langslice.job.pictures import at_exit

    at_exit(_close_open)


@functools.cache
def tell_crashes() -> None:
    """Have a crash in native code write where the script was to standard
    error, once (:mod:`faulthandler`). A script that an engine's library ends
    with an access violation otherwise leaves an exit code and an empty log:
    a stack search of a Kondo run ended so, with nothing to say where. A
    process without a standard error is left as it is."""
    if faulthandler.is_enabled():
        return
    with contextlib.suppress(AttributeError, OSError, RuntimeError, ValueError):
        faulthandler.enable()


def _track(opened: Opened) -> None:
    _hook_exit()
    tell_crashes()
    key = id(opened)
    _OPEN[key] = weakref.ref(opened, lambda _ref: _OPEN.pop(key, None))


def _close_open() -> None:
    """Close every job a script left open: its background work lands and
    its pictures are written before the interpreter stops taking work."""
    for ref in list(_OPEN.values()):
        opened = ref()
        if opened is None:
            continue
        try:
            opened.close()
        except Exception:
            logger.warning("Could not close the job %s at exit", opened.job.folder, exc_info=True)
    _OPEN.clear()


class JobHandle:
    """One open LangSlice job folder: ``job = langslice.open_job(folder)``.

    Tools: every tool this job's settings have is a method, with the same name
    and arguments as the agent's tool (listed below, ``help(job.look)`` for one).
    Each returns a :class:`~langslice.handle.replies.Reply`: the tool's
    reply as a JSON-safe dict, with its pictures on ``reply.pictures``: each a
    :class:`~langslice.library.picture.Picture`, saved (``path`` is the file
    to open, ``number`` what ``zoom`` takes, ``image`` the PIL image,
    ``caption`` what it says; the folder beside ``path`` holds its
    ``view.json`` and atlas layers). The tiles of a sheet are numbered under
    ``reply["tiled"]``: ``job.pictures.saved(number)`` gives one. A refusal is a
    reply too: check ``reply["status"]`` and ``reply["error"]``.

    The job's things, for a method of your own (indexed below, each with
    its own ``help``): :attr:`atlas` (planes through it at any depths and
    angles, regions by name, its volumes), :attr:`sections` and
    :meth:`section` (one section's facts, images, fit grid, atlas plane and
    points, and the proposals made for it) and :attr:`pictures` (several
    pictures on one sheet, a picture saved). A result of your own is a
    proposal a section makes (``job.section(name).transform_from(matrix)``,
    ``.deformation_from(native_xy)``, ``.placed_at(position_mm)``,
    or an engine's, ``langslice.engines.elastix(section)``);
    ``proposal.picture()`` draws it and :meth:`write`
    writes proposals as one undo step.

    The handle's own methods: :meth:`wait` (background fits land),
    :meth:`close`, :meth:`section_maps` (a section's atlas coordinates and labels
    as arrays), :meth:`export_stack`, :meth:`export_abba`,
    :meth:`export_dmc_brainmap`; and :attr:`verbs`, :attr:`folder`,
    :attr:`imported`.

    The rest of what a method of your own uses is on :attr:`context`
    (``help(job.context)``): ``job.context.writes`` (a section image, a layer
    or damage marks of your own) and ``job.context.exchange`` (the files of an
    engine outside LangSlice).

    The job folder's ``AGENTS.md`` describes its files; ``help(langslice)`` lists
    the rest of the library.
    """

    def __init__(self, opened: Opened, imported: dict[str, Any] | None = None) -> None:
        self._opened = opened
        self._imported = imported
        self._context: ScriptContext | None = None
        _BEHIND[self] = opened
        _track(opened)

    @property
    def verbs(self) -> list[str]:
        """The verbs this job has (its tasks decide), in registry order."""
        return self._opened.listed_verbs()

    def __getattr__(self, name: str) -> Any:
        from langslice.toolbox.catalog import verbs_for

        opened = self.__dict__.get("_opened")
        if opened is not None and name in verbs_for(opened.spec):
            spec = opened.spec
            raise AttributeError(f"This job (tasks {spec.tasks}) has no {name!r}; see .verbs")
        raise AttributeError(name)

    @property
    def context(self) -> ScriptContext:
        """The job as a method of the script's own reads and writes it
        (:class:`ScriptContext`, ``docs/developers/library.md``): the same reads,
        conversions and writes a tool plugin has, recorded as ``script``."""
        if self._context is None:
            run = self._opened.tools().run
            assert run is not None
            self._context = ScriptContext(run)
        return self._context

    @property
    def folder(self) -> str:
        """The job folder."""
        return str(self._opened.job.folder)

    @property
    def imported(self) -> dict[str, Any] | None:
        """What :func:`create_job`'s *registration* file placed (the import
        report: format, per section how it matched and where it was placed,
        ``unmatched`` entries, ``missing`` sections, ``refused`` ones with
        the reason, the pixel size, ``warnings``); None for a job made
        without one, or opened with :func:`open_job`."""
        return self._imported

    @property
    def atlas(self) -> Atlas:
        """The job's atlas (:class:`~langslice.library.atlas.Atlas`): its
        facts, planes through it at any positions and cutting angles
        (``job.atlas.planes``), regions by name (``job.atlas.regions``,
        ``job.atlas.find``) and its volumes."""
        return self.context.atlas

    @property
    def sections(self) -> list[Section]:
        """Every section as it stands now, in stack order
        (:class:`~langslice.library.section.Section`)."""
        return self.context.sections

    def section(self, name: object) -> Section:
        """One section as it stands now, by filename (the extension may be
        left off): its facts (position, angles, pixel size, transform) and
        what reads its images, its fit grid (``.frame()``), its atlas plane
        (``.plane``) and its points
        (:class:`~langslice.library.section.Section`). Ask again after a
        write: a section's facts are as of when it was asked for."""
        return self.context.section(name)

    @property
    def pictures(self) -> Pictures:
        """Pictures of your own (:class:`~langslice.library.pictures.Pictures`):
        a section's overlay with a proposal drawn, several pictures tiled
        into one sheet, a picture saved in the job for you to open, a saved
        picture's pixels in atlas micrometres."""
        return self.context.pictures

    def write(
        self, proposals: Sequence[Proposal], *, angles: Sequence[float] | None = None
    ) -> WriteResult:
        """Write *proposals* (each a section's position, transform or
        deformation, made by ``job.section(name)``) as one undo step, and with
        *angles* ``(pitch_deg, yaw_deg)`` the stack's cutting angles. The
        answer (:class:`~langslice.library.writes.WriteResult`) has one row
        per proposal, in order: ``ok``, or why it was not written
        (``STALE_INPUT`` when its section changed since the proposal was
        computed, ``BUSY``, ...); ``help(job.context.writes.write)`` has the
        rules."""
        return self.context.writes.write(proposals, angles=angles)

    def writing(self) -> AbstractContextManager[Writes]:
        """``with job.writing():`` makes the writes inside one undo step
        (several :meth:`write` calls, a made image and the fit that reads
        it)."""
        return self.context.writes.writing()

    def section_maps(self, section: str, *, full_resolution: bool = False) -> SectionMaps:
        """One section's maps in memory, written nowhere: the arrays
        ``export_maps`` writes to ``sections/<name>/``
        (:class:`langslice.core.maps.section_maps.SectionMaps`). ``coords``
        ``(rows, cols,
        3)`` float32 atlas micrometres (NaN outside the atlas volume, as
        ``coords.tif``), ``labels`` ``(rows, cols)`` uint32 atlas ids, ``residual``
        ``(rows, cols, 2)`` float32 ``(d_row, d_col)`` grid pixels over the
        whole grid (None without a deformation), ``pixel_to_atlas_um`` (3x3 on
        ``[row, col, 1]``: ``coords = pixel_to_atlas_um @ [row + d_row, col +
        d_col, 1]``), ``grid_size`` ``(width, height)``, ``um_per_px``,
        ``full_resolution``. The grid is the section's working copy, or with
        *full_resolution* the image file's own pixels. A section without a
        placement, or whose deformation record or file cannot be read, raises
        ``ValueError``; an unknown name, ``NOT_FOUND``
        (:class:`langslice.core.refusal.RefusedError`)."""
        from langslice.tools.bookkeeping.exports import section_maps

        return section_maps(
            self._opened.job, self._opened.ctx, section, full_resolution=full_resolution
        )

    def export_stack(self) -> list[str]:
        """Write what ``submit`` writes after its step, without submitting: the
        stack's exports and ``registration.json``
        (``tools.exports.export_stack``), never the per-section maps. Returns
        the files written."""
        from langslice.tools.bookkeeping.exports import export_stack

        return [path for path, _kind in export_stack(self._opened.job, self._opened.ctx).files]

    def export_dmc_brainmap(
        self,
        *,
        channel: str = "dapi",
        section_image: str = "preprocessed",
    ) -> DmcExported:
        """Write the job as a DMC-BrainMap animal folder.

        The folder is ``exports/dmc_brainmap/<animal>/``: ``params.json``,
        the section images resized to the atlas plane under
        ``sharpy_track/<channel>/``, their ``registration.json`` and
        ``langslice_export.json``. Linear only: each section's deformation
        is left out and named in the record's ``warps_left_out``.

        Parameters
        ----------
        channel : {"dapi", "green", "n3", "cy3", "cy5"}
            The DMC channel folder the registration is written to.
        section_image
            The section image written: ``preprocessed``, a raw channel or a
            made image.

        Returns
        -------
        DmcExported
            The folder, the files and the sections registered, skipped and
            written without their deformation.
        """
        return export_dmc_brainmap(
            self._opened.job,
            self._opened.ctx,
            channel=channel,
            section_image=section_image,
        )

    def export_abba(self, *, warps: bool = True, landmarks: int = 1089) -> AbbaExported:
        """Write the job as an ABBA project file.

        The file is ``exports/<image folder>.abba``, which ABBA 0.25 opens
        with File > Load State on its Allen CCFv3 atlas: each placed section
        at its position and the stack's cutting angles, the in-plane
        placement as an affine registration and an applied deformation as a
        BigWarp landmark registration (``tools.abba_export``).

        Parameters
        ----------
        warps
            Whether applied deformations are written (False: linear only).
        landmarks
            The most landmark pairs per warp, 16 to 1089 (the default:
            about 2.5 um from the deformation); fewer follow it less
            closely (100 about 45 um).

        Returns
        -------
        AbbaExported
            The file, the sections written and left out, and each warp's
            distance from the deformation.
        """
        return export_abba(
            self._opened.job,
            self._opened.ctx,
            warps=warps,
            landmarks=landmarks,
        )

    def wait(self, timeout: float | None = None) -> Reply:
        """Wait for the job's background work (a fit a tool started and
        answered ``started`` for) to land, and return its landing result as the
        agent CLI's ``langslice job FOLDER export-maps`` does: ``background`` holds each
        finished work's notice (what it wrote, its numbers, its picture numbers),
        ``work`` its summaries (id, kind, sections, status), the pictures on
        ``artifacts`` and ``images``. Work that finished meanwhile is delivered
        once, here or at the head of the next reply. *timeout* seconds (None: as
        long as it takes) leave work still running listed under ``running``."""
        from langslice.tools.pipeline import with_notices

        job = self._opened.job
        job.background.wait_all(timeout)
        job.views.flush()
        before = {work.id for work in job.background.all() if work.delivered}
        reply = with_notices(job, {"status": "ok"})
        done = [work for work in job.background.all() if work.delivered and work.id not in before]
        reply.setdefault("background", [])
        reply["work"] = [work.summary() for work in done]
        reply["running"] = [work.id for work in job.background.running()]
        return library_reply(job, reply)

    def close(self) -> None:
        """Finish the job's background work: its
        pictures are written. The job stays usable; a script that exits
        without closing has this done for it."""
        self._opened.close()

    def __enter__(self) -> JobHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<langslice job {self.folder} ({len(self._opened.job.state.slices)} sections)>"


def _named(value: Any) -> Any:
    """*value* as a tool takes it: a ``Section`` is its filename, alone or
    among the entries of a list, a tuple or a dict's values. The engines and
    ``job.write`` take sections, the tools take filenames; a script holds
    sections, so a tool's method takes either."""
    if isinstance(value, Section):
        return value.id
    if isinstance(value, (list, tuple)):
        return [_named(entry) for entry in value]
    if isinstance(value, dict):
        return {key: _named(entry) for key, entry in value.items()}
    return value


def _method(opened: Opened, tool: Callable[..., Any]) -> Callable[..., Reply]:
    """The tool *tool* as a method of a script's handle: the tool's call (a
    ``Section`` among its arguments given as its filename, :func:`_named`),
    then its pictures written, then its reply for a script
    (:func:`library_reply`)."""

    job = opened.job

    @functools.wraps(tool)
    def method(*args: Any, **kwargs: Any) -> Reply:
        reply = tool(
            *(_named(value) for value in args),
            **{name: _named(value) for name, value in kwargs.items()},
        )
        job.views.flush()
        return library_reply(job, reply)

    return method


def tool_index(tools: Mapping[str, Callable[..., Any]], groups: Mapping[str, str]) -> str:
    """The tools of a job, grouped as the hosts list them, each with the first
    line of its description: the tail of ``help(job)``."""
    from langslice.core.tool_kinds import GROUPS

    lines = ["This job's tools:"]
    for group in (*GROUPS, ""):
        names = [name for name in tools if groups.get(name, "") == group]
        if not names:
            continue
        lines.append(f"\n{group or 'Other'}:")
        for name in names:
            first = (inspect.getdoc(tools[name]) or "").split("\n", 1)[0].strip()
            lines.append(f"- {name}: {first}")
    return "\n".join(lines)


NOUNS: tuple[tuple[str, type], ...] = (
    ("job.atlas", Atlas),
    ("job.section(name), and each of job.sections", Section),
    ("a proposal (a section makes it; job.write writes it)", Proposal),
    ("job.pictures", Pictures),
    ("a picture (a section, a proposal or job.pictures draws it; a reply carries them)", Picture),
)


def first_sentence(member: object) -> str:
    """The first sentence of *member*'s docstring, on one line."""
    opening = (inspect.getdoc(member) or "").split("\n\n", 1)[0]
    return " ".join(opening.split()).split(". ", 1)[0].rstrip(".") + "."


def shown_signature(function: Callable[..., Any]) -> str:
    """*function*'s arguments as a caller writes them: no ``self``, the
    defaults kept, the annotations left to its own ``help``."""
    signature = inspect.signature(function)
    kept = [
        parameter.replace(annotation=inspect.Parameter.empty)
        for name, parameter in signature.parameters.items()
        if name != "self"
    ]
    return str(signature.replace(parameters=kept, return_annotation=inspect.Signature.empty))


def noun_index() -> str:
    """The job's things a script builds its own method from (the atlas, a
    section, the pictures), each member with its arguments and the first
    sentence of what it does: the head of ``help(job)``'s index, made from
    the classes so it never lags behind them."""
    lines = ["The job's things:"]
    for label, owner in NOUNS:
        lines.extend(["", f"{label}:"])
        if dataclasses.is_dataclass(owner):
            facts = [
                item.name
                for item in dataclasses.fields(owner)
                if item.repr and not item.name.startswith("_")
            ]
            lines.append(f"- facts: {', '.join(facts)}")
        for name, member in vars(owner).items():
            if name.startswith("_"):
                continue
            if isinstance(member, property):
                lines.append(f"- .{name}: {first_sentence(member)}")
            elif inspect.isfunction(member):
                lines.append(f"- .{name}{shown_signature(member)}: {first_sentence(member)}")
    return "\n".join(lines)


def job_handle(opened: Opened, imported: dict[str, Any] | None = None) -> JobHandle:
    """A :class:`JobHandle` of a class made for this job, whose tools are its
    own methods and whose docstring lists them, so ``help(job)``, ``dir(job)``
    and an editor show every tool with its arguments."""
    from langslice.toolbox.catalog import verbs_for

    tools = {tool.__name__: _method(opened, tool) for tool in opened.tools().tools}
    groups = {name: verb.group for name, verb in verbs_for(opened.spec).items()}
    own_names = sorted(name for name in tools if name in vars(JobHandle))
    if own_names:
        raise ValueError(
            f"A tool cannot be named {', '.join(own_names)}: the job handle has a member "
            "of that name. Rename the tool."
        )
    guide = inspect.cleandoc(JobHandle.__doc__ or "")
    own = type(
        JobHandle.__name__,
        (JobHandle,),
        {
            "__doc__": f"{guide}\n\n{noun_index()}\n\n{tool_index(tools, groups)}\n",
            "__module__": JobHandle.__module__,
            **{name: staticmethod(method) for name, method in tools.items()},
        },
    )
    return own(opened, imported)


def open_job(
    folder: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
) -> JobHandle:
    """Open the job in *folder* (the job folder, or the image folder beside
    it). Create one with :func:`create_job` or ``langslice job <images> init``.

    *atlas_loader* replaces BrainGlobe's
    (tests, offline hosts)."""
    opened = open_folder(folder, atlas_loader=atlas_loader, emit=emit)
    try:
        return job_handle(opened)
    except BaseException:
        opened.close()
        raise


def _transform(name: str, value: Any) -> dict[str, Any]:
    """A supplied in-plane transform: LangSlice's normalized six numbers
    ``[a, b, tx, c, d, ty]`` (``langslice.core.geometry.affine``), or a
    transform
    dictionary kept as given."""
    if isinstance(value, Mapping):
        return dict(value)
    try:
        params = [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"transforms[{name!r}] must be six numbers [a, b, tx, c, d, ty] "
            "or a transform dictionary"
        ) from exc
    if len(params) != 6 or not all(math.isfinite(item) for item in params):
        raise ValueError(f"transforms[{name!r}] must be six finite numbers [a, b, tx, c, d, ty]")
    return {
        "kind": "interactive",
        "params": params,
        "mirrored": params[0] * params[4] - params[1] * params[3] < 0,
    }


def _angles(value: Mapping[str, Any]) -> dict[str, Any]:
    """Supplied cutting angles in either form (``inputs.angles``), checked
    (:func:`langslice.job.settings.spec.supplied_angles`) and as plain
    floats."""
    from langslice.job.settings.spec import supplied_angles

    stack, sections = supplied_angles(dict(value))
    if stack is not None:
        return {"pitch": stack[0], "yaw": stack[1]}
    return {name: {"pitch": pitch, "yaw": yaw} for name, (pitch, yaw) in sections.items()}


def create_job(
    images: str | os.PathLike[str] | JobSpec,
    *,
    tasks: Sequence[str] | None = None,
    job_dir: str | os.PathLike[str] | None = None,
    positions: Mapping[str, float] | None = None,
    transforms: Mapping[str, Any] | None = None,
    angles: Mapping[str, Any] | None = None,
    orientation: Mapping[str, Mapping[str, Any]] | None = None,
    pixel_size_um: float | Mapping[str, float] | None = None,
    inputs: Mapping[str, Any] | None = None,
    registration: str | os.PathLike[str] | None = None,
    resume: bool | None = None,
    plugins: Any = None,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
    **settings: Any,
) -> JobHandle:
    """Create (or continue) the job of a folder of section images; the same
    handle as :func:`open_job`.

    *images* is the folder of sections (or a :class:`JobSpec`, used as it
    is: then only *atlas_loader* and *emit* apply). The job
    folder is *job_dir*, else ``<images>/langslice``.

    The registration you supply, by section filename: *positions* (atlas
    millimetres from the anterior edge of the volume), *transforms* (six
    numbers ``[a, b, tx, c, d, ty]``, LangSlice's normalized in-plane affine
    on the oriented section, or a transform dictionary), *orientation*
    (``{"flip": bool, "rotation_deg": 0|90|180|270}``), the cutting
    *angles* (``{"pitch": deg, "yaw": deg}`` for the whole stack, or
    ``{filename: {"pitch": deg, "yaw": deg}}`` for each section its own; a
    section the per-section form does not name is flat:
    :func:`langslice.job.settings.spec.supplied_angles`) and *pixel_size_um*
    (one number, or ``{filename: um}``); *inputs*
    takes any other key of ``JobSpec.inputs``. *tasks* None: every task, except
    ``position`` when *positions* names every section and ``transform`` when
    *transforms* does
    (:func:`langslice.job.settings.defaults.default_tasks`, the rule of every
    door).

    Or *registration*: a linear registration made elsewhere (a QuickNII or
    VisuAlign JSON/XML, a DeepSlice CSV/JSON/XML, a LangSlice
    ``registration.json``), imported as every section's position, cutting
    angles, orientation and transform (``langslice.toolbox.jobs.with_registration``; not
    with *positions*, *transforms*, *angles* or *orientation*; VisuAlign
    markers are not imported). *tasks* None is then ``["nonlinear"]``: the
    imported placement kept as it is. The handle's :attr:`JobHandle.imported`
    says what was placed; the warnings go to *emit* as well.

    *plugins* adds tool plugins to the job's toolbox (``docs/developers/plugins.md``):
    ``module:factory`` references, factory functions defined at module level,
    or :class:`~langslice.plugin_api.ToolSpec` objects, one or a list; the job
    records the references (``plugin_config`` in *settings* gives a factory its
    options), so reopening it loads the same plugins. Loading runs their code.

    *resume*
    False starts over instead of continuing the folder's job. *settings* are
    any :class:`JobSpec` fields (``atlas``, ``plane``, ``preprocess``,
    ``position={"interval_um": 40}``...), checked by it.
    """
    from langslice.job.settings.defaults import default_tasks
    from langslice.toolbox.jobs import (
        REGISTRATION_EXCLUDES,
        create,
        with_registration,
    )

    resume = True if resume is None else resume
    if plugins is not None:
        from langslice.job.plugins import as_refs

        refs = as_refs(plugins)
        if isinstance(images, JobSpec):
            raise ValueError("create_job takes a JobSpec as it is: set plugins on the spec instead")
        settings["plugins"] = [*list(settings.get("plugins") or ()), *refs]
    if isinstance(images, JobSpec):
        given = {
            name: value
            for name, value in {
                "positions": positions,
                "transforms": transforms,
                "angles": angles,
                "orientation": orientation,
                "pixel_size_um": pixel_size_um,
                "inputs": inputs,
                "tasks": tasks,
                "job_dir": job_dir,
                "registration": registration,
            }.items()
            if value is not None
        }
        if given or settings or not resume:
            raise ValueError(
                "create_job takes a JobSpec as it is: set "
                f"{sorted({*given, *settings})} on the spec instead"
            )
        spec = images
    else:
        folder = Path(os.path.abspath(os.path.expanduser(os.fspath(images))))
        supplied: dict[str, Any] = dict(inputs or {})
        if positions:
            supplied["positions"] = {str(name): float(mm) for name, mm in positions.items()}
        if transforms:
            supplied["transforms"] = {
                str(name): _transform(str(name), value) for name, value in transforms.items()
            }
        if angles:
            supplied["angles"] = _angles(angles)
        if orientation:
            supplied["orientation"] = {
                str(name): dict(value) for name, value in orientation.items()
            }
        if pixel_size_um is not None:
            supplied["pixel_size_um"] = (
                dict(pixel_size_um) if isinstance(pixel_size_um, Mapping) else pixel_size_um
            )
        if registration is not None:
            clashes = sorted(key for key in REGISTRATION_EXCLUDES if supplied.get(key))
            if clashes:
                raise ValueError(
                    f"registration= supplies every section's placement; "
                    f"it cannot be combined with {clashes}"
                )
        spec = JobSpec.from_dict(
            {
                **settings,
                "image_folder": str(folder),
                "tasks": list(tasks)
                if tasks is not None
                else default_tasks(folder, supplied, registration=registration is not None),
                "inputs": supplied,
                "job_dir": None
                if job_dir is None
                else os.path.abspath(os.path.expanduser(os.fspath(job_dir))),
                "resume": resume,
            }
        )
    imported: dict[str, Any] | None = None
    if registration is not None:
        spec, imported = with_registration(spec, registration, atlas_loader=atlas_loader, emit=emit)
    opened = create(spec, atlas_loader=atlas_loader, emit=emit)
    try:
        return job_handle(opened, imported)
    except BaseException:
        opened.close()
        raise
