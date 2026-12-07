"""One section of the job (``job.section(name)``, ``ctx.section(name)``): what
the job holds of it, its images, its fit grid and its points in the atlas.

:class:`Section` is a section as it stood when it was asked for: its facts
(position, angles, orientation, transform, marks) are read then and do not
change, so ask for the section again after a write. Its methods read the
section as it stands when they are called: its images
(:meth:`Section.raster`, :meth:`Section.raw_plane`), its masks, its fit grid
with the atlas plane it is placed on (:meth:`Section.frame`,
:class:`FitFrame`), and its points carried to atlas micrometres and back
through its registration.

Pixel grids, named once: ``file`` is the image as stored (what layers call
``section_px``); ``fit`` is the fit grid, the section as its orientation sets
it at the size the fits and maps work on (:attr:`FitFrame.image`); a plane's
native grid is the atlas's own (:class:`~langslice.core.atlas.planes.AtlasPlanes`).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.regions import Regions
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.pictures.sizes import PICTURE_EDGES
from langslice.core.plugins import ToolError
from langslice.core.refusal import RefusalCode
from langslice.core.stack.section import Section as SectionRecord
from langslice.job.settings import frozen as freeze
from langslice.plugins.caller import Call, Caller
from langslice.tools.refusal import unknown_sections
from langslice.tools.stale import section_inputs

if TYPE_CHECKING:
    from langslice.core.stack.affine import StoredAffine
    from langslice.plugins.picture import Picture
    from langslice.plugins.proposal import Proposal
    from langslice.tools.run import Run

GRIDS = ("file", "fit")


@dataclass(frozen=True)
class AffineView:
    """A section's in-plane transform: ``kind`` (``interactive``, ``elastix``,
    ``plugin:<tool>``...), the six normalized numbers ``[a, b, tx, c, d, ty]``
    (``docs/reference/file_formats.md``), the knobs they are in (``rotation_deg``,
    ``scale_x``, ``scale_y``, ``shear``, ``translate_x_mm``, ``translate_y_mm``,
    ``pivot``), and whether it mirrors the section: ``kind``, ``params``
    (None when it holds no numbers), ``knobs`` (None when it was not made
    from them) and ``mirrored``; ``note`` is its maker's note and ``fit`` the
    settings a script's native fit ran at (None for any other transform)."""

    kind: str | None
    params: tuple[float, ...] | None
    knobs: dict[str, Any] | None
    mirrored: bool | None
    note: str = ""
    fit: dict[str, Any] | None = None


def affine_view(transform: StoredAffine) -> AffineView:
    """*transform*, a stored in-plane transform, as a caller gets it."""
    held = transform.to_json()
    fit = held.get("fit")
    return AffineView(
        kind=transform.kind,
        params=tuple(float(v) for v in transform.params) if transform.params else None,
        knobs=None if transform.physical is None else dict(transform.physical.to_json()),
        mirrored=transform.mirrored,
        note=str(transform.note or ""),
        fit=copy.deepcopy(dict(fit)) if isinstance(fit, dict) else None,
    )


@dataclass(frozen=True)
class SectionRaster:
    """A section image together with its frame.

    ``array`` is the section as its orientation sets it (quarter turn, then
    left-right flip) and at most the asked size: its pixels are NOT the image
    file's. ``section_px`` (what layers' points and lines are in) is the file's
    own pixels, unturned, unflipped and full size. :meth:`to_section_px` and
    :meth:`from_section_px` convert coordinates both ways;
    :meth:`mask_to_section_px` turns a raster computed on ``array`` into one in
    the file's orientation (a raster covers the whole file whatever its size, so
    needs no scaling); ``Layer.labels(mask, frame="oriented")`` does that when
    the layer is added. ``rotation_deg`` and ``flip`` are the orientation
    ``array`` was turned by. ``file_size`` is the file's ``(width, height)``,
    ``pixel_size_um`` the micrometres of one file pixel (None when the job
    knows none) and :attr:`um_per_px` those of one pixel of ``array``.
    """

    id: str
    array: np.ndarray
    file_size: tuple[int, int]
    rotation_deg: int
    flip: bool
    pixel_size_um: float | None = None

    @property
    def um_per_px(self) -> float | None:
        """Micrometres of one pixel of ``array``; None without a pixel size."""
        if self.pixel_size_um is None:
            return None
        return self.pixel_size_um * max(self.file_size) / max(self.array.shape[:2])

    def _matrix(self) -> np.ndarray:
        """3x3: oriented edge fractions to file edge fractions."""
        from langslice.core.fits.landmarks import affine_from_points
        from langslice.core.sections.native import unoriented_fractions

        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        x, y = unoriented_fractions(corners[:, 0], corners[:, 1], self.rotation_deg, self.flip)
        return affine_from_points(np.stack([x, y], axis=1))

    def to_section_px(self, xy: Any) -> np.ndarray:
        """``[x, y]`` pixels of ``array`` as ``section_px`` (file pixels)."""
        from langslice.core.fits.landmarks import transform

        height, width = self.array.shape[:2]
        fractions = (np.asarray(xy, dtype=np.float64) + 0.5) / np.array([width, height])
        theirs = transform(self._matrix(), fractions)
        return theirs * np.array(self.file_size) - 0.5

    def from_section_px(self, xy: Any) -> np.ndarray:
        """``section_px`` (file pixels) as ``[x, y]`` pixels of ``array``."""
        from langslice.core.fits.landmarks import transform

        height, width = self.array.shape[:2]
        fractions = (np.asarray(xy, dtype=np.float64) + 0.5) / np.array(self.file_size)
        return transform(np.linalg.inv(self._matrix()), fractions) * np.array([width, height]) - 0.5

    def mask_to_section_px(self, raster: Any) -> np.ndarray:
        """A raster in ``array``'s orientation as one in the file's."""
        return unorient_raster(np.asarray(raster), self.rotation_deg, self.flip)


def unorient_raster(raster: np.ndarray, rotation_deg: int, flip: bool) -> np.ndarray:
    """*raster*, drawn as a section's orientation sets it, in the file's orientation."""
    from langslice.core.sections.native import unorient

    kind = "F" if np.issubdtype(raster.dtype, np.floating) else "I"
    image = Image.fromarray(raster.astype(np.float32 if kind == "F" else np.int32), mode=kind)
    return np.asarray(unorient(image, rotation_deg, flip)).astype(raster.dtype)


@dataclass(frozen=True)
class LayerRef:
    """A layer registered on a section: its ``id``, the ``section``'s
    filename, its ``name`` (what ``look``'s ``layers`` takes), its ``kind``
    (``points``, ``lines``, ``labels``, ``scalar`` or ``picture``), the
    ``frame`` its coordinates are in (``section_px``, ``atlas_um`` or
    ``oriented``) and the ``file`` that holds it, relative to the job
    folder."""

    id: str
    section: str
    name: str
    kind: str
    frame: str
    file: str


@dataclass(frozen=True)
class FitFrame:
    """A section and the atlas plane it is placed on, on the grid LangSlice's
    fits work on.

    ``image`` is the section as its orientation sets it, at its current plane,
    with no in-plane transform (RGB, ``uint8``). ``atlas`` holds the plane at
    the section's position and cutting angles on the native atlas grid:
    ``annotation`` (region ids) and the atlas's images asked for (``template``
    and any additional reference the BrainGlobe atlas ships, by its name).
    ``atlas_to_section`` (3x3 on ``[x, y, 1]``) maps native atlas pixel centres
    to ``image`` pixel centres. ``plane`` is that atlas plane
    (:class:`~langslice.core.atlas.planes.AtlasPlanes`, one plane):
    ``plane.pixel_to_um()`` says where its native pixels lie in atlas
    micrometres, ``plane.px_um`` and ``plane.grid_shape`` its grid, and
    ``plane.sample(what, xy=frame.native_xy())`` reads the atlas on the
    section's own grid (:meth:`native_xy`).
    ``placed_atlas_to_section`` is the same map under the section's stored
    in-plane transform (its current linear placement, where an engine that
    refines it starts), None while it has no transform. ``excluded`` is the
    native plane's pixels of the section's marked damage regions (sides
    included), the regions every native fit leaves out; None while the section
    has none marked. ``damage_zone`` is ``excluded`` widened by the margin the
    native fits also leave out of their comparison
    (:data:`langslice.core.fits.deformable.masks.EXCLUSION_MARGIN_MM`, scaled
    to the atlas's brain size); None with ``excluded``. ``section_image`` is
    the section image ``frame(image=)`` asked for, on the same grid as
    ``image`` (RGB ``uint8``, three equal planes) and ``section_image_ref``
    what names it (``{name, kind, file, digest}``, a fit reply's
    ``inputs.section_image``); ``stain`` is the section's ``preprocessed``
    image the same way (``stain=True`` is ``image="preprocessed"``), the
    picture the native fits read by default; each None unless asked for.
    ``position_mm`` and ``angles`` ``(pitch_deg, yaw_deg)`` are the placement
    the plane was cut at. ``applied_map`` is the applied deformation as a
    ``(H, W, 2)`` map giving each ``image`` pixel's native atlas ``(x, y)``;
    None without a deformation. ``damage_margin_mm`` is the margin that
    widens ``excluded`` into ``damage_zone``. ``atlas_resolved`` maps each
    atlas image name asked for to the image it was read as (``"nissl"`` to
    ``template`` on an atlas whose template is a Nissl), and
    ``atlas_image_note`` says so in words; None otherwise. ``channels`` holds
    the further section images ``frame(channels=)`` asked for, by name, on
    the same grid as ``image`` (gray ``uint8``, ``(H, W)``), for an engine that
    fits several images of the section at once, and ``channel_refs`` what names
    each (as ``section_image_ref``); both empty unless asked for.
    ``digest`` is the digest of the section as the frame read it (placement,
    images, damage marks, deformation): a proposal made with it
    (``section.transform_from(matrix, digest=frame.digest)``) is refused by a
    write when the section has changed since.
    """

    id: str
    digest: str
    image: np.ndarray
    atlas: dict[str, np.ndarray]
    atlas_to_section: np.ndarray
    plane: AtlasPlanes
    position_mm: float
    angles: tuple[float, float]
    placed_atlas_to_section: np.ndarray | None = None
    applied_map: np.ndarray | None = None
    excluded: np.ndarray | None = None
    damage_zone: np.ndarray | None = None
    damage_margin_mm: float | None = None
    stain: np.ndarray | None = None
    section_image: np.ndarray | None = None
    section_image_ref: dict[str, Any] | None = None
    atlas_resolved: dict[str, str] = field(default_factory=dict)
    atlas_image_note: str | None = None
    channels: dict[str, np.ndarray] = field(default_factory=dict)
    channel_refs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def native_xy(self, matrix: Any = None) -> np.ndarray:
        """``(H, W, 2)``: the native atlas pixel ``[x, y]`` under each pixel of
        ``image``, what ``plane.sample(what, xy=...)`` takes to read the atlas
        on the section's grid (and the map ``Section.deformation_from`` takes).

        *matrix* is a candidate placement: the 2x3 (or 3x3) map from fit-grid
        pixels to native pixels, the form ``Section.transform_from`` takes and
        :attr:`Proposal.matrix <langslice.plugins.proposal.Proposal.matrix>`
        gives. None is
        the section as it stands: its applied deformation's map when it holds
        one, else its stored placement (``placed_atlas_to_section``), else the
        placement without a transform."""
        height, width = self.image.shape[:2]
        if matrix is None:
            if self.applied_map is not None:
                return np.asarray(self.applied_map, dtype=np.float64)
            placed = self.placed_atlas_to_section
            to_native = np.linalg.inv(self.atlas_to_section if placed is None else placed)
        else:
            to_native = np.asarray(matrix, dtype=np.float64)
            if to_native.shape not in ((2, 3), (3, 3)) or not np.isfinite(to_native).all():
                raise ToolError(
                    RefusalCode.BAD_ARGUMENT,
                    "matrix is the 2x3 map from fit-grid pixels to native atlas pixels",
                )
        y, x = np.mgrid[0:height, 0:width].astype(np.float64)
        return np.stack(
            [
                to_native[0, 0] * x + to_native[0, 1] * y + to_native[0, 2],
                to_native[1, 0] * x + to_native[1, 1] * y + to_native[1, 2],
            ],
            axis=-1,
        )


class Records:
    """Finds the job's sections by filename for one caller.

    Every part of a context that takes a section names it through one
    :class:`Records`; a script's reads first pick up what another writer
    saved, a plugin call is inside a tool call that did.

    Parameters
    ----------
    run
        The run the call belongs to: its job, workspace and spec.
    caller
        Who the context works for, a plugin tool or a script.
    """

    def __init__(self, run: Run, caller: Caller) -> None:
        self._run = run
        self._caller = caller

    def fresh(self) -> None:
        """A script's read first picks up what another writer saved."""
        if not self._caller.in_tool_call:
            self._run.job.sync()

    def get(self, section: object) -> SectionRecord:
        """The section named *section* (a filename, the extension may be left
        off), after :meth:`fresh`; ``unknown_sections`` when it names none."""
        self.fresh()
        state = self._run.state
        record = state.resolve(section)
        if record is None:
            raise unknown_sections(state, [str(section)])
        return record


class Grids:
    """The fit grid of a section, and where the atlas plane lies on it.

    One per context: the grid of a section is made once per state of its
    inputs.

    Parameters
    ----------
    run
        The run the call belongs to: its job, workspace and spec.
    records
        How a section is found by filename.
    """

    def __init__(self, run: Run, records: Records) -> None:
        self._run = run
        self._records = records
        self._made: dict[tuple[str, str], Any] = {}

    def of(self, record: SectionRecord) -> Any:
        """The fit grid of *record* with no in-plane transform
        (:func:`langslice.core.fits.deformation.fit_grid`); ``PRECONDITION``
        when the section cannot have one."""
        from langslice.core.fits import deformation
        from langslice.core.geometry.affine import IDENTITY_PARAMS

        key = (record.id, section_inputs(self._run.state, record))
        if key not in self._made:
            try:
                self._made[key] = deformation.fit_grid(
                    self._run.state, self._run.workspace, record, params=list(IDENTITY_PARAMS)
                )
            except ValueError as exc:
                raise ToolError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc
        return self._made[key]

    def placed(self, record: SectionRecord) -> np.ndarray:
        """3x3: native atlas pixels to fit-grid pixels under the section's
        current placement (its stored transform, else none);
        ``PRECONDITION`` when the placement cannot be made."""
        from langslice.core.fits import deformation

        if not record.transform:
            return np.asarray(self.of(record).placement.atlas_to_section, dtype=np.float64)
        try:
            grid = deformation.fit_grid(self._run.state, self._run.workspace, record)
        except ValueError as exc:
            raise ToolError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc
        return np.asarray(grid.placement.atlas_to_section, dtype=np.float64)


@dataclass(frozen=True)
class Reach:
    """How a :class:`Section` reaches the job it belongs to: the ``run`` (its
    job, workspace and spec), the ``records`` that find a section by filename,
    the fit ``grids`` of the context and the ``call`` its results are recorded
    under."""

    run: Run
    records: Records
    grids: Grids
    call: Call


@dataclass(frozen=True)
class Section:
    """One section as the job held it when it was asked for
    (``job.section(name)``, ``job.sections``).

    Attributes
    ----------
    id
        The section's filename.
    index
        Its place in the stack's order, from 0.
    file_size
        The image file's ``(width, height)`` in pixels.
    pixel_size_um
        Micrometres per file pixel; None when the job knows none.
    pixel_size_source
        Where that size came from: ``host`` (given when the job was made),
        ``file`` (the image file's own tags) or empty (none).
    position_mm
        Atlas millimetres along the slicing axis from the anterior edge.
    angles
        The section's cutting angles ``(pitch_deg, yaw_deg)``.
    flip, rotation_deg
        Its orientation: mirrored left-right, then turned 0, 90, 180 or 270.
    affine
        Its in-plane transform (:class:`AffineView`); None before it has one.
    deformation
        The applied deformation's ``key``, ``kind`` and ``steps``; None
        without one.
    damaged_regions, damage_note
        The atlas regions ``mark_damage`` marked as lost, and its note.
    layers
        The names of the layers it shows (:meth:`layer_refs` gives each one's
        file and kind).
    frozen
        The properties the job does not let anyone change on it.

    The methods read the section as it stands when they are called:
    :attr:`plane` (its atlas plane), :meth:`frame` (its fit grid and the atlas
    on it), :meth:`raster`, :meth:`raw_plane`, :meth:`working_rgb` (its
    pixels), :attr:`image_names`, :attr:`channels`, :meth:`mask`,
    :meth:`to_atlas_um`, :meth:`from_atlas_um`, :meth:`plane_distance_um`,
    :meth:`region_at` (points), :meth:`layer_refs`. A result for the section
    is a :class:`~langslice.plugins.proposal.Proposal`, which
    ``job.write([proposal])`` writes: :meth:`placed_at`, :meth:`transform_from`,
    :meth:`deformation_from`, :meth:`fit`; :meth:`overlay` draws the section
    as it stands or with a proposal.
    """

    id: str
    index: int
    file_size: tuple[int, int]
    pixel_size_um: float | None
    pixel_size_source: str
    position_mm: float
    angles: tuple[float, float]
    flip: bool
    rotation_deg: int
    affine: AffineView | None
    deformation: dict[str, Any] | None
    damaged_regions: tuple[str, ...]
    damage_note: str
    layers: tuple[str, ...]
    frozen: tuple[str, ...]
    _at: Reach = field(repr=False, compare=False)

    def __repr__(self) -> str:
        width, height = self.file_size
        size = "no pixel size" if self.pixel_size_um is None else f"{self.pixel_size_um:g} um/px"
        placed = "no transform" if self.affine is None else f"{self.affine.kind} transform"
        warped = "no deformation" if self.deformation is None else "deformed"
        marks = f", damage {list(self.damaged_regions)}" if self.damaged_regions else ""
        return (
            f"Section({self.id}: #{self.index}, {width} x {height} px, {size}; "
            f"{self.position_mm} mm pitch {self.angles[0]:g} yaw {self.angles[1]:g}; "
            f"turned {self.rotation_deg}{' flipped' if self.flip else ''}; "
            f"{placed}, {warped}{marks})"
        )

    def _record(self) -> SectionRecord:
        return self._at.records.get(self.id)

    @property
    def plane(self) -> AtlasPlanes:
        """The atlas plane the section is placed on now
        (:class:`~langslice.core.atlas.planes.AtlasPlanes`, one plane)."""
        record = self._record()
        return AtlasPlanes.at(
            self._at.run.workspace.atlas,
            self._at.run.state.plane,
            record.position_mm,
            record.pitch_deg,
            record.yaw_deg,
        )

    @property
    def channels(self) -> tuple[str, ...]:
        """The names of the section's raw channels, in file order (``red``,
        ``green``, ``blue``, or ``gray``, for a colour file; the host's names or
        ``ch1``, ``ch2``... for a multi-page file)."""
        record = self._record()
        names, _planes = self._at.run.workspace.section_channels(record.id)
        return tuple(str(name) for name in names)

    @property
    def image_names(self) -> tuple[str, ...]:
        """Every section image a fit or a picture can read on the section, by
        name: its raw channels (:meth:`channels`), then ``preprocessed`` and
        the images made since (``make_image``, ``ctx.writes.add_image``)."""
        from langslice.core.sections.images import image_names

        return tuple(image_names(self._at.run.workspace, self._record()))

    def raw_plane(self, name: str) -> np.ndarray:
        """Raw channel *name* of the section, ``uint8`` ``(H, W)`` on its working
        grid in the image file's orientation: the frame ``ctx.writes.add_image`` takes.
        ``ToolError`` ``NOT_FOUND`` for a name that is no raw channel."""
        from langslice.core.sections.images import raw_plane

        record = self._record()
        try:
            plane = raw_plane(self._at.run.workspace, record.id, str(name))
            return np.array(plane)
        except ValueError as exc:
            raise ToolError(RefusalCode.NOT_FOUND, str(exc)) from exc

    def working_rgb(self) -> np.ndarray:
        """The section's working copy as read, ``uint8`` ``(H, W, 3)`` in the image
        file's orientation (a colour file's red, green and blue: what a colour
        deconvolution reads): the frame ``ctx.writes.add_image`` takes."""
        from langslice.core.sections.reading import read_working_image

        record = self._record()
        workspace = self._at.run.workspace
        image, _factor = read_working_image(workspace.image_path(record.id))
        width, height = workspace.working_source(record.id)[0].size
        if image.size != (width, height):
            image = image.resize((width, height))
        return np.asarray(image.convert("RGB")).copy()

    @property
    def working_grid(self) -> tuple[int, int]:
        """``(H, W)`` of the section's working grid: the shape ``ctx.writes.add_image``
        takes, the file's orientation."""
        record = self._record()
        width, height = self._at.run.workspace.working_source(record.id)[0].size
        return height, width

    def mask(self, name: str) -> Any:
        """The section's mask *name* (``make_mask`` made it) as a
        :class:`langslice.core.sections.masks.MaskView`: ``weights`` (float
        ``(H, W)`` on the fit grid, 0 to 1), ``kind`` (``em`` / ``fit``),
        ``params`` and ``left_out``. ``ToolError`` ``NOT_FOUND`` for a name the
        section does not hold, ``STALE_INPUT`` when the section changed since
        the mask was made."""
        from langslice.tools.changing import masks as ops_masks

        record = self._record()
        view = ops_masks.read(self._at.run.job, record, str(name))
        if view.stale:
            raise ToolError(
                RefusalCode.STALE_INPUT,
                ops_masks.stale_mask(self._at.run.job, record.id, str(name)),
            )
        return view

    def raster(
        self,
        *,
        level: str | int = "auto",
        images: Sequence[str] | None = None,
        raw: bool = False,
    ) -> SectionRaster:
        """The section as its orientation sets it (RGB ``uint8`` ``array``,
        never larger than the source) with the frame it is in
        (:class:`SectionRaster`). *level* is the long edge in pixels, or ``low`` /
        ``medium`` / ``high`` / ``auto`` (the job's picture size). *images*: one
        section image by name (:attr:`image_names`; gray, three equal planes),
        or several raw channels drawn together in their colours; None is the
        ``preprocessed`` image, what the fits read by default.

        *raw* gives the file's own pixels, turned and flipped as the
        orientation sets it and reduced to *level*: with no *images*, the
        file as an image viewer shows it (8-bit RGB; what a delivered PNG
        is), no preprocessing; with exactly one raw channel name, that raw
        channel as gray RGB, as read from the file.
        The pixels come from the working copy (a file longer than 3072
        pixels is already reduced), so *level* at or above the file's long
        edge gives the file itself for a file of that size or less."""
        from langslice.core.maps.section_maps import render_sizes
        from langslice.core.pictures.sizes import picture_edge
        from langslice.core.sections.images import kind_of
        from langslice.core.sections.renders import render_slice

        record = self._record()
        workspace = self._at.run.workspace
        if isinstance(level, int):
            edge = int(level)
        elif level == "auto":
            edge = picture_edge(workspace)
        elif level in PICTURE_EDGES:
            edge = PICTURE_EDGES[level][1]
        else:
            raise ToolError(
                RefusalCode.BAD_ARGUMENT,
                f"level is a pixel size or one of {', '.join(PICTURE_EDGES)}; got {level!r}",
            )
        names = [str(name) for name in images or ()]
        known = self.image_names
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ToolError(
                RefusalCode.NOT_FOUND,
                f"{record.id} has no section image "
                f"{', '.join(map(repr, unknown))}; its images: {', '.join(known)}",
            )
        look: Any = None
        if raw:
            if len(names) > 1 or (names and kind_of(workspace, record, names[0]) != "raw"):
                raise ToolError(
                    RefusalCode.BAD_ARGUMENT,
                    "raw takes no image (the file as it is) or one raw channel name",
                )
            look = {"image": names[0]} if names else {"file": True}
        elif len(names) == 1:
            look = {"image": names[0]}
        elif names:
            if any(kind_of(workspace, record, name) != "raw" for name in names):
                raise ToolError(
                    RefusalCode.BAD_ARGUMENT,
                    "several images are drawn together only when all are raw channels",
                )
            look = {"overlay": names}
        try:
            image = render_slice(workspace, record, long_edge=edge, look=look)
        except ValueError as exc:
            raise ToolError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        pixel_size, _source = workspace.calibration(record.id)
        return SectionRaster(
            id=record.id,
            array=np.asarray(image.convert("RGB")),
            file_size=render_sizes(workspace, record.id).file_size,
            rotation_deg=int(record.rotation_deg),
            flip=bool(record.flip),
            pixel_size_um=None if pixel_size is None else float(pixel_size),
        )

    def layer_refs(self) -> list[LayerRef]:
        """The layers the section shows now."""
        record = self._record()
        return [
            LayerRef(
                id=ref.id,
                section=record.id,
                name=ref.name,
                kind=ref.kind,
                frame=ref.frame,
                file=ref.file,
            )
            for ref in record.layers
        ]

    def frame(
        self,
        *,
        atlas: Sequence[str] = ("template", "annotation"),
        image: str | None = None,
        stain: bool = False,
        channels: Sequence[str] = (),
    ) -> FitFrame:
        """The section and its atlas plane on the fit grid (:class:`FitFrame`).
        Needs a position. *atlas* picks the atlas planes to sample:
        ``annotation`` and any of the atlas's images
        (:func:`langslice.core.atlas.images.atlas_images`), and ``"nissl"``,
        the atlas's Nissl image where it has one, else its template
        (:func:`langslice.core.atlas.images.default_image`), under the name
        asked for and under the image's own; a name the atlas does not have is
        skipped. *image* adds that section image on the grid: a raw channel,
        ``"preprocessed"`` or another made image (:attr:`image_names`);
        ``ToolError`` ``NOT_FOUND`` for another. *stain* True is
        ``image="preprocessed"`` and also fills ``stain``. *channels* adds
        further section images on the grid, by name, the same way."""
        from langslice.core.atlas.brain_size import brain_scale
        from langslice.core.atlas.images import atlas_images, nissl_note, resolve_image
        from langslice.core.fits import deformation
        from langslice.core.fits.deformable.masks import (
            EXCLUSION_MARGIN_MM,
            dilate,
        )
        from langslice.core.sections.damage import exclusions

        record = self._record()
        grid = self._at.grids.of(record)
        oriented = grid.image.convert("RGB")
        placement = grid.placement
        workspace = self._at.run.workspace
        plane = placement.on(workspace.atlas)
        planes: dict[str, np.ndarray] = {}
        if "annotation" in atlas:
            planes["annotation"] = np.asarray(plane.sample(ANNOTATION))
        offered = set(atlas_images(workspace.atlas))
        resolved_names: dict[str, str] = {}
        for asked in atlas:
            if asked == "annotation" or asked in planes:
                continue
            try:
                kind = resolve_image(workspace.atlas, asked)
            except ValueError:
                continue
            if kind not in offered and asked not in offered:
                continue
            if kind not in planes:
                planes[kind] = np.asarray(plane.sample(kind), dtype=np.float32)
            planes[asked] = planes[kind]
            resolved_names[asked] = kind
        placed = self._at.grids.placed(record) if record.transform else None
        margin_mm = float(EXCLUSION_MARGIN_MM * brain_scale(workspace.atlas))
        applied = None
        if record.deformation:
            from langslice.core.fits.deformable.render import (
                composed_native_grid,
            )

            held = self._at.run.job.deformations.current(self._at.run.state, record)
            if held is not None and tuple(held.section_size) == oriented.size:
                applied = np.stack(composed_native_grid(held, 1), axis=-1)
        excluded = zone = None
        _, marked = exclusions(record)
        if marked:
            labels = planes.get("annotation")
            if labels is None:
                labels = np.asarray(plane.sample(ANNOTATION))
            lost = Regions.of(workspace.atlas, marked)
            excluded = lost.mask(labels, lost.sides_on(plane, placement.atlas_to_section))
            spacing_mm = float(np.mean(plane.px_um)) / 1000.0
            zone = dilate(excluded, margin_mm / spacing_mm)
        wanted = "preprocessed" if stain and image is None else image
        known = self.image_names

        def on_grid(name: str) -> tuple[np.ndarray, dict[str, Any]]:
            from langslice.core.sections.images import read_image

            if name not in known:
                raise ToolError(
                    RefusalCode.NOT_FOUND,
                    f"{record.id} has no section image {name!r}; its images: {', '.join(known)}",
                    images=list(known),
                )
            drawn = deformation.section_image(workspace, self._at.run.state, grid, name)[0]
            return np.asarray(drawn.convert("RGB")), read_image(workspace, record, name).payload()

        picture: np.ndarray | None = None
        reference: dict[str, Any] | None = None
        if wanted is not None:
            picture, reference = on_grid(wanted)
        preprocessed = (
            picture if wanted == "preprocessed" else (on_grid("preprocessed")[0] if stain else None)
        )
        extra = {name: on_grid(name) for name in dict.fromkeys(channels)}
        return FitFrame(
            id=record.id,
            digest=section_inputs(self._at.run.state, record, deformation=True),
            image=np.asarray(oriented),
            atlas=planes,
            atlas_to_section=np.asarray(placement.atlas_to_section, dtype=np.float64),
            plane=plane,
            position_mm=float(placement.cut.position_mm),
            angles=(float(placement.cut.pitch_deg), float(placement.cut.yaw_deg)),
            placed_atlas_to_section=placed,
            applied_map=applied,
            excluded=excluded,
            damage_zone=zone,
            damage_margin_mm=round(margin_mm, 4),
            stain=preprocessed,
            section_image=picture,
            section_image_ref=reference,
            atlas_resolved=resolved_names,
            atlas_image_note=nissl_note(workspace.atlas, "nissl")
            if "nissl" in resolved_names
            else None,
            channels={name: held[0][..., 0].copy() for name, held in extra.items()},
            channel_refs={name: held[1] for name, held in extra.items()},
        )

    def to_atlas_um(self, xy: Any, *, grid: str = "file") -> np.ndarray:
        """Section points *xy* (``(N, 2)`` ``[x, y]`` pixels: of the image file
        as stored with *grid* ``file``, the ``section_px`` of layers; of the
        fit grid, :attr:`FitFrame.image`, with ``fit``) in atlas micrometres,
        ``(N, 3)`` in the atlas's axis order, through the section's current
        registration, its deformation included; NaN outside the atlas volume."""
        from langslice.tools.looking.points import atlas_points

        return self._points(atlas_points, xy, grid).um

    def from_atlas_um(
        self,
        xyz_um: Any,
        *,
        grid: str = "file",
    ) -> np.ndarray:
        """Atlas points *xyz_um* (``(N, 3)`` micrometres, the atlas's axis
        order) as ``[x, y]`` pixels of the section (*grid* as
        :meth:`to_atlas_um`), each projected onto the section's atlas plane
        and carried back through its current registration, its deformation's
        inverse included. :meth:`plane_distance_um` says how far off the
        plane each point lies."""
        from langslice.tools.looking.points import section_points

        return self._points(section_points, xyz_um, grid).xy

    def plane_distance_um(self, xyz_um: Any) -> np.ndarray:
        """How far each atlas point *xyz_um* lies off the section's atlas
        plane, in micrometres, ``(N,)``."""
        from langslice.tools.looking.points import section_points

        return self._points(section_points, xyz_um, "file").off_plane_um

    def region_at(
        self,
        xy: Any,
        *,
        grid: str = "file",
    ) -> list[dict[str, Any] | None]:
        """The atlas region under each section point *xy* (*grid* as
        :meth:`to_atlas_um`) through the section's current registration:
        ``{"id", "acronym", "name"}`` per point, None outside the atlas."""
        from langslice.tools.looking.points import atlas_points

        found = self._points(atlas_points, xy, grid)
        structures = self._at.run.workspace.atlas.structures
        out: list[dict[str, Any] | None] = []
        for value in found.ids.tolist():
            if not value:
                out.append(None)
                continue
            try:
                entry = structures[int(value)]
                out.append(
                    {"id": int(value), "acronym": str(entry["acronym"]), "name": str(entry["name"])}
                )
            except KeyError:
                out.append({"id": int(value), "acronym": None, "name": None})
        return out

    def placed_at(self, position_mm: float) -> Proposal:
        """The section at *position_mm* (atlas millimetres from the anterior
        edge), as a proposal: ``job.write`` moves it there (clamped into the
        atlas range and reported) and puts the stack in the order of the
        positions."""
        from langslice.plugins.proposal import position_proposal

        return position_proposal(self._at, self._record(), position_mm)

    def transform_from(
        self,
        matrix: Any = None,
        *,
        params: Sequence[float] | None = None,
        note: str = "",
        images: Sequence[str] = (),
        digest: str | None = None,
    ) -> Proposal:
        """A method's linear result as a proposal for the section's in-plane
        transform, not written.

        *matrix* is the 2x3 map from the fit grid's pixels
        (:attr:`FitFrame.image`) to native atlas pixels (:attr:`FitFrame.atlas`),
        the form registration engines return: the result is a refinement of the
        section's current placement exactly as an Elastix fit is. Or give
        *params*, the six normalized numbers ``[a, b, tx, c, d, ty]`` on the
        section as its orientation sets it (what ``read_registration`` gives).
        *images* names the section images the method read, recorded with the
        transform so a later step can tell what the placement was fitted on.
        *digest* is the ``FitFrame.digest`` of the frame the answer was
        computed from; without it the proposal takes the section as it stands
        now. ``BAD_ARGUMENT`` for a degenerate map or for both or neither of
        *matrix* and *params*."""
        from langslice.plugins.proposal import matrix_proposal, params_proposal

        if (matrix is None) == (params is None):
            raise ToolError(
                RefusalCode.BAD_ARGUMENT, "give matrix (2x3, fit px to native px) or params (six)"
            )
        record = self._record()
        if params is not None:
            return params_proposal(
                self._at, record, params, note=note, images=images, digest=digest
            )
        return matrix_proposal(self._at, record, matrix, note=note, images=images, digest=digest)

    def deformation_from(
        self,
        native_xy: Any,
        *,
        note: str = "",
        meta: Mapping[str, Any] | None = None,
        weights: Any = None,
        provenance: Mapping[str, Any] | None = None,
        start: str = "linear",
        settings: Mapping[str, Any] | None = None,
        engine_settings: Mapping[str, Any] | None = None,
        engine_version: str = "",
        digest: str | None = None,
    ) -> Proposal:
        """A method's deformable result as a proposal for the section's
        deformation, not written.

        *native_xy* is a float ``(H, W, 2)`` array giving, for each pixel
        centre ``(x, y)`` of the fit grid (:attr:`FitFrame.image`, ``H`` by
        ``W``), the native atlas pixel ``(x, y)`` (:attr:`FitFrame.atlas`) it
        corresponds to: the whole map, linear placement and deformation
        composed (``FitFrame.native_xy()`` is the section as it stands). It is
        stored as every deformation is, the residual over the section's current
        linear placement, with an inverse LangSlice computes. *start*
        ``linear`` (the map was made from the linear placement): it replaces
        whatever deformation the section holds; ``current`` (the map was made
        on top of the deformation the section holds, as read through
        :attr:`FitFrame.applied_map`): that deformation is its record's parent
        and its steps stay before this one, as a native fit chains, and it is
        written only while the section still holds it (``STALE_INPUT``);
        ``BAD_ARGUMENT`` when it holds none. *settings* (the call's settings,
        by the tool's names) are the step's, which ``status`` and the
        registration list show; *engine_settings* (what the engine ran at, in
        its own units) and *engine_version* go to the record's ``engine``.
        *note* and *meta* (JSON values) are kept with it. *weights*: the
        weighting the engine estimated for itself, a float ``(H, W)`` array on
        the fit grid in [0, 1] (what ``make_mask(source="fit")`` copies); None
        when it estimated none. *provenance*: JSON values added to the record's
        provenance (the ``inputs`` and ``estimated`` blocks of a fit). *digest*
        is the ``FitFrame.digest`` of the frame the map was computed from;
        without it the proposal takes the section as it stands now.
        ``BAD_ARGUMENT`` for an array of another shape, not float or not
        finite; ``PRECONDITION`` for a section without a position or a
        transform."""
        from langslice.plugins.proposal import map_proposal

        return map_proposal(
            self._at,
            self._record(),
            native_xy,
            note=note,
            meta=meta,
            weights=weights,
            provenance=provenance,
            start=start,
            settings=settings,
            engine_settings=engine_settings,
            engine_version=engine_version,
            digest=digest,
        )

    def fit(
        self,
        engine: str,
        *,
        restrict_to: Sequence[str] = (),
        exclude: Sequence[str] = (),
        section_image: str = "preprocessed",
        atlas_image: str = "nissl",
        mask: str = "none",
        edges: bool = True,
        marked: bool = True,
        note: str = "",
        smoothness_um: float | None = None,
        metric: str | None = None,
        detail: str | None = None,
        start: str | None = None,
        position_mm: float | None = None,
        angles: Sequence[float] | None = None,
    ) -> Proposal:
        """Run a native engine on the section with settings of your own and
        return its result as a proposal, NOT written (``job.write`` writes it,
        recorded as the caller's with the settings it ran at).

        *engine* is the tool's name: ``elastix_affine`` (an in-plane transform,
        from the section's current placement) or ``fireants_syn`` (a
        deformation). The settings are that tool's, by its names and with its
        defaults: *restrict_to* (region entries, ``"CTX:left"`` for one side:
        fit these regions' neighbourhood only), *exclude* (regions to leave
        out), *section_image*, *atlas_image* (``"nissl"`` is the atlas's Nissl
        image where it has one, else its template), *mask* (``"none"`` or the
        NAME of a mask of the section, which ``make_mask`` made; an array is
        refused), *edges*, and *marked* (False leaves the section's marked
        damage regions in the fit).

        ``fireants_syn`` alone takes *smoothness_um* (80), *metric*
        (``mutual_information`` / ``local_correlation``), *detail* (``coarse``
        / ``standard`` / ``fine``) and *start* (``linear`` fits from the linear
        placement, ``current`` on top of the applied deformation).
        ``elastix_affine`` alone takes a candidate plane, *position_mm* and/or
        *angles* ``(pitch_deg, yaw_deg)``: the fit is made there instead (from
        the section's current transform, its deformation left out) and the
        proposal is at that plane (``Proposal.at``), so its picture and matrix
        hold there; keep it by writing ``section.placed_at(position_mm)`` with
        it. ``BAD_ARGUMENT`` for another engine or a setting the engine does
        not take."""
        from langslice.plugins.fits import fit_proposal

        return fit_proposal(
            self._at,
            self._record(),
            engine,
            restrict_to=restrict_to,
            exclude=exclude,
            section_image=section_image,
            atlas_image=atlas_image,
            mask=mask,
            edges=edges,
            marked=marked,
            note=note,
            smoothness_um=smoothness_um,
            metric=metric,
            detail=detail,
            start=start,
            position_mm=position_mm,
            angles=angles,
        )

    def overlay(
        self, proposal: Proposal | None = None, *, resolution: int | None = None
    ) -> Picture:
        """The overlay ``look`` draws of the section (the atlas borders on the
        section, captioned), as it stands, or with *proposal* applied and not
        written: its position or candidate plane, its transform, or its
        deformation on the section's current placement. *resolution* is the
        picture's long edge (None: the job's level). Nothing is saved or
        written here: a tool returns the picture, ``job.pictures.show`` saves
        it at once (saying in a caption band that a proposal is not written),
        and ``job.pictures.sheet`` tiles several candidates into one first."""
        from langslice.plugins.pictures import overlay_picture

        return overlay_picture(self._at, self.id, proposal, resolution)

    def _points(self, function: Callable[..., Any], values: Any, grid: str) -> Any:
        if grid not in GRIDS:
            raise ToolError(RefusalCode.BAD_ARGUMENT, f"grid is one of {list(GRIDS)}; got {grid!r}")
        self._at.records.fresh()
        return function(self._at.run.job, self._at.run.workspace, self.id, values, frame=grid)


def section_of(reach: Reach, record: SectionRecord) -> Section:
    """*record* as the :class:`Section` a caller gets: its facts as they stand."""
    from langslice.core.maps.section_maps import render_sizes

    run = reach.run
    workspace = run.workspace
    affine = None if record.transform is None else affine_view(record.transform)
    size = render_sizes(workspace, record.id).file_size
    pixel_size, source = workspace.calibration(record.id)
    held = None if record.deformation is None else record.deformation.to_json()
    return Section(
        id=record.id,
        index=int(record.index_corrected),
        file_size=(size[0], size[1]),
        pixel_size_um=pixel_size,
        pixel_size_source=source,
        position_mm=record.position_mm,
        angles=record.angles,
        flip=bool(record.flip),
        rotation_deg=int(record.rotation_deg),
        affine=affine,
        deformation=None
        if held is None
        else {key: copy.deepcopy(held[key]) for key in ("key", "kind", "steps") if key in held},
        damaged_regions=tuple(record.damaged_regions),
        damage_note=record.damage_note,
        layers=tuple(ref.name for ref in record.layers),
        frozen=tuple(name for name in freeze.PROPERTIES if name in run.spec.frozen_for(record.id)),
        _at=reach,
    )
