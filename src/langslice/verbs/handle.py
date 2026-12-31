"""The script door: ``langslice.open_job(folder)`` and the verbs as methods, by the same names
and arguments as the agent tools."""

from __future__ import annotations

import contextlib
import dataclasses
import faulthandler
import functools
import inspect
import logging
import os
import weakref
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

from langslice.job.atlas import Atlas
from langslice.job.picture import Picture
from langslice.job.pictures import Pictures
from langslice.job.registration import Registration
from langslice.job.script_run import log_script_start
from langslice.job.section import Reach, Records, Section
from langslice.job.settings.spec import JobSpec
from langslice.job.writes import WriteResult, Writes
from langslice.verbs.jobs import Opened, open_folder
from langslice.verbs.replies import Reply, library_reply

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionMaps
    from langslice.core.pictures.section_layers import Layer
    from langslice.core.stack.images import LayerRef
    from langslice.job.exports.exporter import Progress, Written


logger = logging.getLogger(__name__)


_OPEN: dict[int, weakref.ref[Opened]] = {}
_BEHIND: weakref.WeakKeyDictionary[JobHandle, Opened] = weakref.WeakKeyDictionary()


def opened_behind(handle: JobHandle) -> Opened:
    """The open job behind *handle*, for tests."""
    return _BEHIND[handle]


@functools.cache
def _hook_exit() -> None:
    """Close the jobs a script left open when the interpreter stops, once."""
    from langslice.job.views import at_exit

    at_exit(_close_open)


@functools.cache
def tell_crashes() -> None:
    """Once, have a crash in native code write where the script was to standard error."""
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
    """Close every job a script left open, so its pictures are written."""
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

    Tools: every tool is a method, with the same name
    and arguments as the agent's tool (listed below, ``help(job.look)`` for one).
    Each returns a :class:`~langslice.verbs.replies.Reply`: the tool's
    reply as a JSON-safe dict, with its pictures on ``reply.pictures``: each a
    :class:`~langslice.job.picture.Picture`, saved (``path`` is the file
    to open, ``number`` what ``zoom`` takes, ``image`` the PIL image,
    ``caption`` what it says; the folder beside ``path`` holds its
    ``view.json`` and atlas layers). The tiles of a sheet are numbered under
    ``reply["tiled"]``: ``job.pictures.saved(number)`` gives one. A refusal is a
    reply too: check ``reply["status"]`` and ``reply["error"]``.

    The job's things, for a method of your own (indexed below, each with
    its own ``help``): :attr:`atlas`, :attr:`sections` and :meth:`section`,
    :attr:`pictures`. A result of your own is a
    registration a section makes (``job.section(name).transform_from(matrix)``,
    ``.deformation_from(native_xy)``, ``.placed_at(position_mm)``,
    or a registration's, ``langslice.register(section, method)``);
    ``registration.picture()`` draws it and :meth:`write`
    writes registrations as one write.

    The handle's own methods: :meth:`add_image` (an image of your own for the fits and
    pictures), :meth:`add_layer` (marks of your own on the pictures), :meth:`close`,
    :meth:`section_maps` (a section's atlas coordinates and labels as arrays), :meth:`export`
    (the job in another program's format); and :attr:`verbs`, :attr:`folder`,
    :attr:`imported`. Its writes are recorded as ``script`` and logged as one
    ``script_write`` line each in ``logs/events.jsonl``.

    The job folder's ``AGENTS.md`` describes its files; ``help(langslice)`` lists
    the rest of the library.
    """

    def __init__(self, opened: Opened, imported: dict[str, Any] | None = None) -> None:
        self._opened = opened
        self._imported = imported
        self._parts: tuple[Reach, Atlas, Writes, Pictures] | None = None
        _BEHIND[self] = opened
        _track(opened)

    @property
    def verbs(self) -> list[str]:
        """The job's verbs, in registry order."""
        return self._opened.listed_verbs()

    def _held(self) -> tuple[Reach, Atlas, Writes, Pictures]:
        """The job's sections, atlas, writes and pictures as a script reaches them, made once."""
        if self._parts is None:
            from langslice.job.caller import SCRIPT_CALLER, Call

            run = self._opened.tools().run
            assert run is not None
            records = Records(run)
            reach = Reach(run, records, Call(f"{SCRIPT_CALLER}-0"))
            self._parts = (reach, Atlas(run, records), Writes(reach), Pictures(reach))
        return self._parts

    @property
    def folder(self) -> str:
        """The job folder."""
        return str(self._opened.job.folder)

    @property
    def imported(self) -> dict[str, Any] | None:
        """The import report of :func:`create_job`'s *registration* file (format, per section
        how it matched and where it was placed, ``unmatched``, ``missing``, ``refused``, the
        pixel size, ``warnings``); None for a job made without one, or opened."""
        return self._imported

    @property
    def atlas(self) -> Atlas:
        """The job's atlas (:class:`~langslice.job.atlas.Atlas`): its
        facts, planes through it at any positions and cutting angles
        (``job.atlas.planes``), regions by name (``job.atlas.regions``,
        ``job.atlas.find``) and its volumes."""
        return self._held()[1]

    @property
    def sections(self) -> list[Section]:
        """Every section as it stands now, in stack order
        (:class:`~langslice.job.section.Section`)."""
        from langslice.job.section import section_of

        reach = self._held()[0]
        reach.records.fresh()
        return [section_of(reach, record) for record in reach.run.state.in_order()]

    def section(self, name: object) -> Section:
        """One section as it stands now, by filename (the extension may be left off): its facts
        (position, angles, pixel size, transform), its images, fixed image grid (``.image()``),
        atlas plane (``.plane``) and points (:class:`~langslice.job.section.Section`). Ask again
        after a write: a section's facts are as of when it was asked for.
        """
        return self._held()[0].section(name)

    @property
    def pictures(self) -> Pictures:
        """Pictures of your own (:class:`~langslice.job.pictures.Pictures`):
        a section's overlay with a registration drawn, several pictures tiled
        into one sheet, a picture saved in the job for you to open, a saved
        picture's pixels in atlas micrometres."""
        return self._held()[3]

    def write(
        self, registrations: Sequence[Registration], *, angles: Sequence[float] | None = None
    ) -> WriteResult:
        """Write *registrations* (a section's position, transform or deformation, made by
        ``job.section(name)``) as one write, and with *angles* ``(pitch_deg, yaw_deg)`` the stack's
        cutting angles. The answer (:class:`~langslice.job.writes.WriteResult`) has one row per
        registration, in order: ``ok``, or why it was not written (``STALE_INPUT`` when its section
        changed since the registration was computed, ...); ``help(Writes.write)``
        (:class:`~langslice.job.writes.Writes`) has the rules.
        """
        return self._held()[2].write(registrations, angles=angles)

    def writing(self) -> AbstractContextManager[Writes]:
        """``with job.writing():`` holds the lock across the writes inside."""
        return self._held()[2].writing()

    def add_image(self, section: object, name: str, array: Any, note: str = "") -> dict[str, Any]:
        """Give *section* an image of your own, *name*, for the fits (``fixed=name`` in
        ``register``, ``section_image=name`` in the other engines) and ``look``; *note* says how
        it was made. *array* is an ``Image`` of the section's (``section.image()`` or
        ``section.raster(...)`` with its array changed, grey levels 0..255), or an ``(H, W)``
        array in the image file's orientation (``section.raster(name, oriented=False)``),
        ``uint8`` or floats from 0 to 1. ``help(Writes.add_image)`` has the rules."""
        return self._held()[2].add_image(section, name, array, note)

    def add_layer(self, section: object, layer: Layer) -> LayerRef:
        """Leave *layer* (a :class:`langslice.core.pictures.section_layers.Layer`) on *section*,
        drawn by ``job.look(..., layers=[name])``; a layer of the same name replaces it."""
        return self._held()[2].add_layer(section, layer)

    def section_maps(self, section: str, *, full_resolution: bool = False) -> SectionMaps:
        """One section's maps in memory, written nowhere: the arrays
        ``export_maps`` writes to ``sections/<name>/``
        (:class:`langslice.core.maps.section_maps.SectionMaps`). ``coords``
        ``(rows, cols, 3)`` float32 atlas micrometres (NaN outside the atlas volume, as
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
        from langslice.job.exports.export import section_maps

        return section_maps(
            self._opened.job, self._opened.ctx, section, full_resolution=full_resolution
        )

    def export(self, format: str, *, progress: Progress | None = None, **options: Any) -> Written:
        """Write the job in *format*, under ``exports/`` (the per-section
        maps and ``registration.json`` in the job folder), from the stack as
        it stands; nothing in the state changes.

        The formats (:data:`langslice.job.exports.formats.EXPORTERS`) and
        their options:

        - ``abba``: ``exports/<image folder>.abba``, which ABBA
          0.25 opens with File > Load State on its Allen CCFv3 atlas, each
          placed section's in-plane placement as an affine registration and
          an applied deformation as a BigWarp landmark registration (``warps``
          False: the affines only). ``landmarks``: the most landmark pairs per warp, 16 to 1089 (the
          default: about 2.5 um from the deformation; 100 about 45 um).
        - ``quicknii``, ``visualign``, ``pynutil``: both QUINT files and the
          section images they name (what ``submit`` writes, with
          ``registration``); PyNutil reads ``visualign.json``.
        - ``dmc_brainmap``: ``exports/dmc_brainmap/<animal>/``, linear only
          (each deformation is named in ``facts["warps_left_out"]``).
          ``channel`` (``dapi``, ``green``, ``n3``, ``cy3``, ``cy5``) and
          ``section_image`` (``preprocessed``, a raw channel or a made image).
        - ``qupath``: each section's atlas regions as ABBA writes them for QuPath's
          ABBA extension, in the QuPath project its image came from or in
          ``exports/qupath/project.qpproj``.
          ``sections`` (ids; every placed section when empty).
        - ``fiji``: each section's atlas regions as an ImageJ ROI set,
          ``exports/fiji/<name>.zip``. ``sections``.
        - ``napari``: each section's image with its atlas regions as a label
          image, ``exports/napari/<name>.ome.zarr``. ``sections``.
        - ``viewer``: ``exports/viewer/<job name>.zip`` for the run viewer page
          (copied beside it as ``index.html``): each section's image at full
          resolution as JPEG tiles and its atlas borders as rings, in display pixels.
          ``sections`` (ids; every section when empty), ``compare`` (other job
          folders of the same images, each a layer of borders), ``finest_um`` (the
          level-0 pixel size asked for; None for the file's own) and ``quality``
          (JPEG, 88).
        - ``maps``: each section's maps in ``sections/<name>/``.
          ``sections`` (filenames; every section when empty) and
          ``full_resolution``.
        - ``registration``: ``registration.json`` and the layers' copy.

        *progress*, when given, is called ``(done, total)`` as the QuPath, Fiji,
        napari and maps exports write their sections.

        Returns the :class:`~langslice.job.exports.exporter.Written`: the file
        to open (``path``), every file, the sections written and skipped with
        why, and the format's own ``facts`` (an ABBA warp's distance from the
        deformation, ``warp_error_um``). An unknown format or option is
        ``BAD_ARGUMENT`` (:class:`langslice.core.refusal.RefusedError`).
        """
        from langslice.job.exports.export import export
        from langslice.job.exports.exporter import quiet

        heard = quiet if progress is None else progress
        return export(format, self._opened.job, self._opened.ctx, progress=heard, **options)

    def close(self) -> None:
        """Finish writing the job's pictures. The job stays usable; a script that exits without
        closing has this done for it.
        """
        self._opened.close()

    def __enter__(self) -> JobHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<langslice job {self.folder} ({len(self._opened.job.state.slices)} sections)>"


def _named(value: Any) -> Any:
    """*value* with every ``Section`` in it (also in lists, tuples, dict values) as its filename."""
    if isinstance(value, Section):
        return value.id
    if isinstance(value, (list, tuple)):
        return [_named(entry) for entry in value]
    if isinstance(value, dict):
        return {key: _named(entry) for key, entry in value.items()}
    return value


def _method(opened: Opened, tool: Callable[..., Any]) -> Callable[..., Reply]:
    """*tool* as a handle method: sections as filenames, pictures flushed, a script's reply."""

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
    """The tail of ``help(job)``: the tools grouped as the hosts list them, first line each."""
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
    ("a registration (a section makes it; job.write writes it)", Registration),
    ("job.pictures", Pictures),
    (
        "a picture (a section, a registration or job.pictures draws it; a reply carries them)",
        Picture,
    ),
)


def first_sentence(member: object) -> str:
    """The first sentence of *member*'s docstring, on one line."""
    opening = (inspect.getdoc(member) or "").split("\n\n", 1)[0]
    return " ".join(opening.split()).split(". ", 1)[0].rstrip(".") + "."


def shown_signature(function: Callable[..., Any]) -> str:
    """*function*'s arguments as a caller writes them: no ``self``, no annotations."""
    signature = inspect.signature(function)
    kept = [
        parameter.replace(annotation=inspect.Parameter.empty)
        for name, parameter in signature.parameters.items()
        if name != "self"
    ]
    return str(signature.replace(parameters=kept, return_annotation=inspect.Signature.empty))


def noun_index() -> str:
    """The head of ``help(job)``'s index: each noun's members, arguments and first sentence."""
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
    """A :class:`JobHandle` of a class made for this job, its tools methods listed in its help."""
    from langslice.job.settings.tool_table import TOOLS

    tools = {tool.__name__: _method(opened, tool) for tool in opened.tools().tools}
    groups = {name: verb.group for name, verb in TOOLS.items()}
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
    it). Create one with :func:`create_job`.
    *atlas_loader* replaces BrainGlobe's (tests, offline hosts)."""
    opened = open_folder(folder, atlas_loader=atlas_loader, emit=emit)
    try:
        handle = job_handle(opened)
    except BaseException:
        opened.close()
        raise
    log_script_start(opened.job.layout)
    return handle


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
    resume: bool = True,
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
    millimetres along the slicing axis), *transforms* (six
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
    (:func:`langslice.job.settings.spec.default_tasks`, the rule of every
    door; the spec is made by :meth:`JobSpec.make`).

    Or *registration*: a linear registration made elsewhere (a QuickNII or
    VisuAlign JSON/XML, a DeepSlice CSV/JSON/XML, a LangSlice
    ``registration.json``), imported as every section's position, cutting
    angles, orientation and transform (``langslice.verbs.jobs.with_registration``; not
    with *positions*, *transforms*, *angles* or *orientation*; VisuAlign
    markers are not imported). *tasks* None is then ``["nonlinear"]``: the
    imported placement kept as it is. The handle's :attr:`JobHandle.imported`
    says what was placed; the warnings go to *emit* as well.

    *resume* False starts over instead of continuing the folder's job. *settings* are
    any :class:`JobSpec` fields (``atlas``, ``plane``,
    ``position={"interval_um": 40}``...), checked by it.
    """
    from langslice.verbs.jobs import create, with_registration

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
        named = {
            "positions": positions,
            "transforms": transforms,
            "angles": angles,
            "orientation": orientation,
            "pixel_size_um": pixel_size_um,
        }
        supplied = {
            **(inputs or {}),
            **{key: value for key, value in named.items() if value is not None},
        }
        spec = JobSpec.make(
            images,
            tasks=tasks,
            inputs=supplied,
            registration=registration is not None,
            job_dir=job_dir,
            resume=resume,
            **settings,
        )
    imported: dict[str, Any] | None = None
    if registration is not None:
        spec, imported = with_registration(spec, registration, atlas_loader=atlas_loader, emit=emit)
    opened = create(spec, atlas_loader=atlas_loader, emit=emit)
    try:
        handle = job_handle(opened, imported)
    except BaseException:
        opened.close()
        raise
    log_script_start(opened.job.layout)
    return handle
