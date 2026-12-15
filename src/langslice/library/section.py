"""One section of the job (``job.section(name)``, ``ctx.section(name)``): what
the job holds of it, its images, its fit grid and its points in the atlas.

:class:`Section` is a section as it stood when it was asked for: its facts
(position, angles, orientation, transform, marks) are read then and do not
change, so ask for the section again after a write. Its methods read the
section as it stands when they are called: its images
(:meth:`Section.raster`), its masks (:meth:`Section.tissue_mask`,
:meth:`Section.mask`), its fit grid with the atlas plane it is placed on
(:meth:`Section.frame`, :class:`FitFrame`), and its points carried to atlas
micrometres and back through its registration.

Pixel grids, named once: ``file`` is the image as stored (what layers call
``section_px``); ``fit`` is the fit grid, the section as its orientation sets
it at the size the fits and maps work on (:attr:`FitFrame.image`); a plane's
native grid is the atlas's own (:class:`~langslice.core.atlas.planes.AtlasPlanes`).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import PIL.Image

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.atlas.regions import RegionSet
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.geometry.frames import ATLAS_FRAMES, Frame
from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.transforms import (
    AffineTransform,
    CompositeTransform,
    DisplacementField,
    Transform,
)
from langslice.core.maps.section_maps import section_grid
from langslice.core.pictures.sizes import PICTURE_EDGES
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.section import Section as SectionRecord
from langslice.library.caller import Call, Caller
from langslice.tools.refusal import unknown_sections
from langslice.tools.stale import section_inputs

if TYPE_CHECKING:
    from langslice.core.geometry.registration import RegistrationResult
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.affine import StoredAffine
    from langslice.library.context import ToolContext
    from langslice.library.history import Registration
    from langslice.library.picture import Picture
    from langslice.library.proposal import Proposal
    from langslice.library.writes import WriteResult
    from langslice.tools.run import Run


GRIDS = ("file", "fit")


@dataclass(frozen=True)
class AffineView:
    """A section's in-plane transform: ``kind`` (``interactive``, ``elastix``,
    ``script``...), the six normalized numbers ``[a, b, tx, c, d, ty]``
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


@dataclass(frozen=True, eq=False)
class SectionRaster:
    """A section image together with its frame and coordinate transforms.

    ``id`` is the section's filename. ``array`` is the image pixels (RGB
    ``uint8``). When ``oriented`` is True (the default), ``array`` has the
    section's quarter turn (``rotation_deg``) and left-right ``flip`` applied;
    when ``oriented`` is False, ``array`` is in the image file's own
    orientation (what ``ctx.writes.add_image`` takes). ``file_size`` is the
    image file's ``(width, height)`` and ``fit_size`` is the fit grid's
    ``(width, height)``. ``pixel_size_um`` is the micrometres of one file
    pixel (None when the job knows none) and :attr:`um_per_px` those of one
    pixel of ``array``.

    Coordinate matrices (3x3 ``float64`` on ``[x, y, 1]`` pixel centres):
    :attr:`to_file` and :attr:`from_file` map between ``array`` pixels and
    file pixels (``section_px``); :attr:`to_fit` and :attr:`from_fit` map
    between ``array`` pixels and fit-grid pixels (:attr:`FitFrame.image`).
    :attr:`grid` places ``array`` in the section's millimetres
    (``fit_mm_per_px`` a fit-grid pixel), as :meth:`Section.image` is.
    :meth:`mask_to_section_px` turns a raster in ``array``'s orientation into
    one in the file's orientation.
    """

    id: str
    array: np.ndarray
    file_size: tuple[int, int]
    fit_size: tuple[int, int]
    fit_mm_per_px: float
    rotation_deg: int
    flip: bool
    oriented: bool = True
    pixel_size_um: float | None = None

    @property
    def um_per_px(self) -> float | None:
        """Micrometres of one pixel of ``array``; None without a pixel size."""
        if self.pixel_size_um is None:
            return None
        return self.pixel_size_um * max(self.file_size) / max(self.array.shape[:2])

    @property
    def grid(self) -> Image:
        """``array`` as an image in the section's millimetres: its affine takes
        ``array``'s pixel centres ``[x, y]`` to the section's millimetres."""
        height, width = int(self.array.shape[0]), int(self.array.shape[1])
        placed = section_grid(
            (width, height),
            self.fit_size,
            self.rotation_deg,
            self.flip,
            oriented=self.oriented,
            mm_per_px=self.fit_mm_per_px,
        )
        return placed.with_array(self.array)

    @property
    def to_fit(self) -> np.ndarray:
        """3x3 ``float64`` map from ``array`` pixel centres ``[x, y, 1]`` to
        oriented fit-grid pixel centres (:attr:`FitFrame.image`)."""
        to_px = 1.0 / self.fit_mm_per_px
        return np.diag([to_px, to_px, 1.0]) @ self.grid.affine

    @property
    def from_fit(self) -> np.ndarray:
        """3x3 ``float64`` map from oriented fit-grid pixel centres to
        ``array`` pixel centres (inverse of :attr:`to_fit`)."""
        return np.linalg.inv(self.to_fit)

    @property
    def to_file(self) -> np.ndarray:
        """3x3 ``float64`` map from ``array`` pixel centres ``[x, y, 1]`` to
        unoriented image-file pixel centres (``section_px``)."""
        on_file = section_grid(
            self.file_size,
            self.fit_size,
            self.rotation_deg,
            self.flip,
            oriented=False,
            mm_per_px=self.fit_mm_per_px,
        )
        return np.linalg.inv(on_file.affine) @ self.grid.affine

    @property
    def from_file(self) -> np.ndarray:
        """3x3 ``float64`` map from unoriented image-file pixel centres
        (``section_px``) to ``array`` pixel centres (inverse of :attr:`to_file`)."""
        return np.linalg.inv(self.to_file)

    def mask_to_section_px(self, raster: Any) -> np.ndarray:
        """A raster in ``array``'s orientation as one in the file's."""
        arr = np.asarray(raster)
        if not self.oriented:
            return arr.copy()
        return unorient_raster(arr, self.rotation_deg, self.flip)


def unorient_raster(raster: np.ndarray, rotation_deg: int, flip: bool) -> np.ndarray:
    """*raster*, drawn as a section's orientation sets it, in the file's orientation."""
    from langslice.core.sections.native import unorient

    kind = "F" if np.issubdtype(raster.dtype, np.floating) else "I"
    image = PIL.Image.fromarray(raster.astype(np.float32 if kind == "F" else np.int32), mode=kind)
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

    ``id`` is the section's file name. ``image`` is the section as its
    orientation sets it, at its current plane, with no in-plane transform
    (RGB, ``uint8``). ``atlas`` holds the plane at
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
    write when the section has changed since. ``fit_um_per_px`` is the
    micrometres of one pixel on ``image``. :attr:`linear_section_to_atlas`,
    :attr:`identity_section_to_atlas` and :attr:`linear_atlas_to_section` give
    the linear coordinate maps between fit-grid pixels and native atlas pixels.
    """

    id: str
    digest: str
    image: np.ndarray
    atlas: dict[str, np.ndarray]
    atlas_to_section: np.ndarray
    plane: AtlasPlanes
    position_mm: float
    angles: tuple[float, float]
    fit_um_per_px: float = 0.0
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

    @property
    def linear_atlas_to_section(self) -> np.ndarray:
        """3x3 ``float64`` map from native atlas pixel centres to fit-grid
        pixel centres under the current linear placement
        (``placed_atlas_to_section`` when written, else ``atlas_to_section``)."""
        placed = self.placed_atlas_to_section
        return np.asarray(self.atlas_to_section if placed is None else placed, dtype=np.float64)

    @property
    def linear_section_to_atlas(self) -> np.ndarray:
        """2x3 ``float64`` map from fit-grid pixel centres to native atlas
        pixel centres under the current linear placement (inverse of
        :attr:`linear_atlas_to_section`)."""
        return np.asarray(np.linalg.inv(self.linear_atlas_to_section)[:2], dtype=np.float64)

    @property
    def identity_section_to_atlas(self) -> np.ndarray:
        """2x3 ``float64`` map from fit-grid pixel centres to native atlas
        pixel centres under the unplaced (identity) calibrated frame (inverse
        of ``atlas_to_section``)."""
        return np.asarray(np.linalg.inv(self.atlas_to_section)[:2], dtype=np.float64)

    @plain_numbers
    def native_xy(
        self,
        matrix: Any = None,
        *,
        warp: str = "applied",
        stride: int = 1,
    ) -> np.ndarray:
        """``(H', W', 2)``: the native atlas pixel ``[x, y]`` under each
        (strided) pixel of ``image``, what ``plane.sample(what, xy=...)``
        takes to read the atlas on the section's grid (and the map
        ``Section.deformation_from`` takes at ``stride=1``).

        *matrix* is a candidate placement: the 2x3 (or 3x3) map from fit-grid
        pixels to native pixels, the form ``Section.transform_from`` takes and
        :attr:`Proposal.matrix <langslice.library.proposal.Proposal.matrix>`
        gives. When *matrix* is None, *warp* ``"applied"`` (the default) uses
        ``applied_map`` if the section has a deformation, else the current
        linear placement (:attr:`linear_section_to_atlas`); *warp*
        ``"linear"`` ignores any applied deformation and always evaluates
        :attr:`linear_section_to_atlas`. *stride* subsamples the fit grid by
        taking every *stride*-th row and column (``>= 1``).
        """
        if warp not in ("applied", "linear"):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"warp is 'applied' or 'linear'; got {warp!r}",
            )
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"stride must be a positive integer; got {stride!r}",
            )
        height, width = self.image.shape[:2]
        if matrix is None:
            if warp == "applied" and self.applied_map is not None:
                return np.asarray(self.applied_map, dtype=np.float64)[::stride, ::stride]
            to_native = self.linear_section_to_atlas
        else:
            to_native = np.asarray(matrix, dtype=np.float64)
            if to_native.shape not in ((2, 3), (3, 3)) or not np.isfinite(to_native).all():
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "matrix is the 2x3 map from fit-grid pixels to native atlas pixels",
                )
        y, x = np.mgrid[0:height:stride, 0:width:stride].astype(np.float64)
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
    saved.

    Parameters
    ----------
    run
        The run the call belongs to: its job, workspace and spec.
    caller
        Who the context works for: a script.
    """

    def __init__(self, run: Run, caller: Caller) -> None:
        self._run = run
        self._caller = caller

    def fresh(self) -> None:
        """A script's read first picks up what another writer saved, under
        the job's lock or as a lock-free read (``Job.reading``): a sync beside
        another process's save could read its new steps without its new
        state and take that state for an edit from outside."""
        job = self._run.job
        if job.lock.held_here():
            job.sync()
            return
        with job.reading():
            return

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
                raise RefusedError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc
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
            raise RefusedError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc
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
class _Moments:
    """A shape's spread (the root mean square distance of its weight from its
    centre, pixels), centre ``[x, y]``, long-axis angle (radians) and whether
    it is long enough for that angle to mean anything (:data:`ELONGATED`: the
    axes' ratio of spread)."""

    spread: float
    centre: np.ndarray
    angle: float
    elongated: bool


ELONGATED = 1.15


def _moments(weight: np.ndarray) -> _Moments:
    """The moments of *weight* (a mask, or any non-negative image)."""
    held = np.clip(np.asarray(weight, dtype=np.float64), 0.0, None)
    rows, cols = np.mgrid[0 : held.shape[0], 0 : held.shape[1]]
    total = float(held.sum())
    centre = np.array([(cols * held).sum() / total, (rows * held).sum() / total])
    dx, dy = cols - centre[0], rows - centre[1]
    covariance = (
        np.array(
            [
                [(dx * dx * held).sum(), (dx * dy * held).sum()],
                [(dx * dy * held).sum(), (dy * dy * held).sum()],
            ]
        )
        / total
    )
    values, vectors = np.linalg.eigh(covariance)
    major = vectors[:, int(np.argmax(values))]
    ratio = float(np.sqrt(values.max() / max(values.min(), 1e-12)))
    return _Moments(
        float(np.sqrt(np.trace(covariance))),
        centre,
        float(np.arctan2(major[1], major[0])),
        ratio > ELONGATED,
    )


def _image_weight(raster: np.ndarray) -> np.ndarray:
    """An image's weight for its moments, no tissue cut: its grey, inverted
    when its border is bright (a slide's white glass), above the median of
    its border (the ground)."""
    grey = np.asarray(raster, dtype=np.float32)
    grey = grey.mean(axis=-1) if grey.ndim == 3 else grey
    border = np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])
    if float(np.median(border)) > 127.5:
        grey = 255.0 - grey
        border = 255.0 - border
    return np.clip(grey - float(np.median(border)), 0.0, None)


def _names(regions: Any) -> list[object]:
    return [regions] if isinstance(regions, str) else list(regions)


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

    The methods read the section as it stands when they are called:
    :attr:`plane` (its atlas plane), :attr:`fit_size` and
    :attr:`fit_um_per_px` (its fit grid), :meth:`frame` (its fit grid and the
    atlas on it), :meth:`raster` (its pixels at a requested scale or
    orientation), :attr:`image_names`, :attr:`channels`, :meth:`tissue_mask`,
    :meth:`mask`, :meth:`to_atlas_um`, :meth:`from_atlas_um`,
    :meth:`plane_distance_um`, :meth:`region_at` (points), :meth:`layer_refs`.
    A result for the section is a :class:`~langslice.library.proposal.Proposal`,
    which ``job.write([proposal])`` writes: :meth:`placed_at`,
    :meth:`transform_from`, :meth:`deformation_from`, :meth:`fit`;
    :meth:`overlay` draws the section as it stands or with a proposal.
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

    @property
    def name(self) -> str:
        """The section's filename, its :attr:`id`."""
        return self.id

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

    @property
    def fit_size(self) -> tuple[int, int]:
        """``(width, height)`` of the section's oriented fit grid
        (:attr:`FitFrame.image`)."""
        from langslice.core.fits.deformation import FIT_LONG_EDGE
        from langslice.core.sections.renders import render_slice

        width, height = render_slice(
            self._at.run.workspace, self._record(), long_edge=FIT_LONG_EDGE
        ).size
        return int(width), int(height)

    @property
    def fit_um_per_px(self) -> float:
        """Micrometres of one pixel on the section's fit grid
        (:attr:`FitFrame.fit_um_per_px`)."""
        grid = self._at.grids.of(self._record())
        return float(grid.handoff["section_um_per_px"])

    @plain_numbers
    def tissue_mask(
        self,
        *,
        image: str = "preprocessed",
        images: Sequence[str] | None = None,
        signal: Any = None,
        grid: str | SectionRaster = "fit",
        soft: bool = False,
        threshold: float = 0.5,
        **settings: Any,
    ) -> np.ndarray:
        """Cut the section's tissue out of one of its images with LangSlice's
        tissue cut (:func:`langslice.core.sections.tissue.tissue_alpha`), any
        of its settings changed.

        *image* names the section image to cut (default ``"preprocessed"``,
        or any name in :attr:`image_names`), or *images* several raw channels
        drawn together; *signal* is a signal of your own instead, ``(H, W)``
        on *grid*, 0 to 255, tissue high (cell density, local contrast, a
        channel sum: anything that stands above its ground), every pixel of
        it read as scanned: the floor is read over all of it and every large
        piece above the floor is tissue, as on a brightfield slide. *grid*
        picks the output grid: ``"fit"`` (the oriented fit grid, default),
        ``"working"`` (the unoriented working grid), or a
        :class:`SectionRaster` of this section. Returns a boolean
        mask thresholded at *threshold*, or ``float32`` weights in ``[0, 1]``
        when *soft* is True.

        *settings* change the cut's settings by name
        (:class:`~langslice.core.sections.tissue.TissueRules`:
        ``brightfield=False``, ``floor_factor=1.2``, ``grain_fraction=0``,
        ``fill_holes=False``, ``debris=False``, ``piece_fraction=0.001`` ...);
        ``RULES.settings()`` there lists every one with its default. No
        setting fits every stain: when the cut misses tissue, change one, or
        cut a *signal* of your own, or make the mask yourself (scikit-image,
        scipy) and hand it on as ``SectionMask.from_array``.
        """
        from langslice.core.fits.deformation import FIT_LONG_EDGE
        from langslice.core.sections.images import image_plane
        from langslice.core.sections.native import unorient
        from langslice.core.sections.renders import render_slice
        from langslice.core.sections.tissue import RULES, tissue_alpha, tissue_mask

        record = self._record()
        workspace = self._at.run.workspace
        known = self.image_names
        names = [str(name) for name in images] if images is not None else [str(image)]
        unknown = [name for name in names if name not in known]
        if unknown:
            raise RefusedError(
                RefusalCode.NOT_FOUND,
                f"{record.id} has no section image {', '.join(map(repr, unknown))}; "
                f"its images: {', '.join(known)}",
            )
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not np.isfinite(threshold)
        ):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"threshold must be a finite number; got {threshold!r}",
            )
        try:
            rules = RULES.with_settings(**settings)
        except (TypeError, ValueError) as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        look: Any = {"image": names[0]} if images is None else {"overlay": names}
        if grid == "fit":
            size = self.fit_size
        elif grid == "working":
            plane = image_plane(workspace, record, names[0])
            size = (int(plane.shape[1]), int(plane.shape[0]))
        elif isinstance(grid, SectionRaster):
            if grid.id != record.id:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"grid belongs to section {grid.id!r}, not {record.id!r}",
                )
            size = (int(grid.array.shape[1]), int(grid.array.shape[0]))
        else:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"grid is 'fit', 'working' or a SectionRaster; got {grid!r}",
            )
        if signal is not None:
            values = np.asarray(signal, dtype=np.float32)
            if values.shape != (size[1], size[0]):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"signal is {values.shape} on a grid of {(size[1], size[0])} (rows, cols)",
                )
            alpha = tissue_mask(
                np.clip(np.nan_to_num(values), 0.0, 255.0),
                rules.segmentation,
                scanned=np.ones(values.shape, dtype=bool),
                rules=rules,
            )
        else:
            if grid == "fit":
                pil_image = render_slice(workspace, record, long_edge=FIT_LONG_EDGE, look=look)
            elif grid == "working" and images is None:
                pil_image = PIL.Image.fromarray(image_plane(workspace, record, names[0]))
            else:
                oriented = isinstance(grid, SectionRaster) and grid.oriented
                pil_image = render_slice(workspace, record, long_edge=max(size), look=look)
                if not oriented:
                    pil_image = unorient(pil_image, int(record.rotation_deg), bool(record.flip))
            if pil_image.size != size:
                pil_image = pil_image.resize(size, PIL.Image.Resampling.BILINEAR)
            alpha = tissue_alpha(pil_image, rules)
        if soft:
            return np.asarray(alpha, dtype=np.float32)
        return np.asarray(alpha >= float(threshold), dtype=bool)

    @plain_numbers
    def raster(
        self,
        image: str | None = None,
        *,
        level: str | int | None = None,
        long_edge: int | None = None,
        um_per_px: float | None = None,
        images: Sequence[str] | None = None,
        raw: bool = False,
        oriented: bool = True,
    ) -> SectionRaster:
        """Read section pixels (RGB ``uint8`` ``array``, never larger than the
        working source) with coordinate maps (:class:`SectionRaster`).

        *image* names one section image (:attr:`image_names`; gray, three
        equal planes), or *images* names several raw channels drawn together in
        their colours; omitting both reads ``preprocessed`` (or, with *raw*
        True, the file as an image viewer shows it). *oriented* True (default)
        applies the section's quarter turn and flip; False returns pixels in
        the image file's own orientation (what ``ctx.writes.add_image`` takes).

        Give at most one size argument: *um_per_px* (requested physical pixel
        size in micrometres; requires a known ``pixel_size_um``), *long_edge*
        (maximum long edge in pixels), or *level* (pixel size or ``low`` /
        ``medium`` / ``high`` / ``auto``). When none is given, *oriented* True
        uses the job's picture size and *oriented* False uses the working
        copy's full size."""
        from langslice.core.maps.section_maps import render_sizes
        from langslice.core.pictures.sizes import picture_edge
        from langslice.core.sections.images import kind_of
        from langslice.core.sections.native import unorient
        from langslice.core.sections.renders import render_slice

        record = self._record()
        workspace = self._at.run.workspace
        if image is not None and images is not None:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "give image or images, not both")
        size_args = sum(arg is not None for arg in (level, long_edge, um_per_px))
        if size_args > 1:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "give at most one of level, long_edge and um_per_px",
            )
        file_size = render_sizes(workspace, record.id).file_size
        pixel_size, _source = workspace.calibration(record.id)
        if um_per_px is not None:
            if (
                isinstance(um_per_px, bool)
                or not isinstance(um_per_px, (int, float))
                or not np.isfinite(um_per_px)
                or float(um_per_px) <= 0
            ):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"um_per_px must be a positive finite number; got {um_per_px!r}",
                )
            if pixel_size is None:
                raise RefusedError(
                    RefusalCode.PRECONDITION,
                    f"{record.id} has no pixel_size_um; pass long_edge or level instead",
                )
            edge = max(1, round(max(file_size) * float(pixel_size) / float(um_per_px)))
        elif long_edge is not None:
            if isinstance(long_edge, bool) or not isinstance(long_edge, int) or long_edge < 1:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"long_edge must be a positive integer; got {long_edge!r}",
                )
            edge = int(long_edge)
        elif level is not None:
            if isinstance(level, bool):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"level is a pixel size or one of {', '.join(PICTURE_EDGES)}; got {level!r}",
                )
            if isinstance(level, int):
                if level < 1:
                    raise RefusedError(
                        RefusalCode.BAD_ARGUMENT,
                        f"level must be a positive integer; got {level!r}",
                    )
                edge = int(level)
            elif level == "auto":
                edge = picture_edge(workspace)
            elif level in PICTURE_EDGES:
                edge = PICTURE_EDGES[level][1]
            else:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"level is a pixel size or one of {', '.join(PICTURE_EDGES)}; got {level!r}",
                )
        elif oriented:
            edge = picture_edge(workspace)
        else:
            edge = max(workspace.working_source(record.id)[0].size)

        names = [str(image)] if image is not None else [str(name) for name in images or ()]
        known = self.image_names
        unknown = [name for name in names if name not in known]
        if unknown:
            raise RefusedError(
                RefusalCode.NOT_FOUND,
                f"{record.id} has no section image "
                f"{', '.join(map(repr, unknown))}; its images: {', '.join(known)}",
            )
        look: Any = None
        if raw:
            if len(names) > 1 or (names and kind_of(workspace, record, names[0]) != "raw"):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "raw takes no image (the file as it is) or one raw channel name",
                )
            look = {"image": names[0]} if names else {"file": True}
        elif len(names) == 1:
            look = {"image": names[0]}
        elif names:
            if any(kind_of(workspace, record, name) != "raw" for name in names):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "several images are drawn together only when all are raw channels",
                )
            look = {"overlay": names}
        try:
            rendered = render_slice(workspace, record, long_edge=edge, look=look)
        except ValueError as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        if not oriented:
            rendered = unorient(rendered, int(record.rotation_deg), bool(record.flip))
        return SectionRaster(
            id=record.id,
            array=np.asarray(rendered.convert("RGB")).copy(),
            file_size=file_size,
            fit_size=self.fit_size,
            fit_mm_per_px=self.mm_per_px,
            rotation_deg=int(record.rotation_deg),
            flip=bool(record.flip),
            oriented=bool(oriented),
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
        ``RefusedError`` ``NOT_FOUND`` for another. *stain* True is
        ``image="preprocessed"`` and also fills ``stain``. *channels* adds
        further section images on the grid, by name, the same way."""
        from langslice.core.atlas.brain_size import brain_scale
        from langslice.core.atlas.images import atlas_images, nissl_note, resolve_image
        from langslice.core.fits import deformation
        from langslice.core.fits.deformable.masks import (
            EXCLUSION_MARGIN_MM,
        )
        from langslice.core.sections.damage import exclusions
        from langslice.core.sections.mask_shapes import grown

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
            lost = RegionSet.of(workspace.atlas, marked)
            excluded = lost.mask(labels, lost.sides_on(plane, placement.atlas_to_section))
            spacing_mm = float(np.mean(plane.px_um)) / 1000.0
            zone = grown(excluded, margin_mm / spacing_mm) > 0
        wanted = "preprocessed" if stain and image is None else image
        known = self.image_names

        def on_grid(name: str) -> tuple[np.ndarray, dict[str, Any]]:
            from langslice.core.sections.images import read_image

            if name not in known:
                raise RefusedError(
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
            fit_um_per_px=float(grid.handoff["section_um_per_px"]),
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

    def map_points(
        self,
        xy: Any,
        *,
        src: Frame | str | SectionRaster,
        dst: Frame | str | SectionRaster,
        proposal: Proposal | None = None,
    ) -> np.ndarray:
        """Points *xy* (``(..., 2)`` ``[x, y]`` pixels, or ``(..., 3)`` atlas
        micrometres for ``atlas_um``) carried from frame *src* to frame *dst*:
        the one route between every frame of
        :class:`~langslice.core.geometry.frames.Frame` and any
        :class:`SectionRaster`'s own pixels.

        Between a section frame and the atlas the points go through the
        section's current registration, its deformation included, or through
        *proposal* when given (at its candidate plane, if it has one). From
        the atlas back to the section a proposal that holds a deformation is
        refused (``PRECONDITION``): its inverse is not worked out; the
        section's own registration is inverted, deformation and all. Points
        off the atlas volume come back NaN in ``atlas_um``; atlas points are
        projected onto the plane."""
        source, target = _frame_ref(src), _frame_ref(dst)
        points = np.asarray(xy, dtype=np.float64)
        width = 3 if source == Frame.ATLAS_UM else 2
        if points.shape[-1:] != (width,):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"xy in {_frame_name(source)} is (..., {width}); got shape {points.shape}",
            )
        if source == target and not isinstance(source, SectionRaster):
            return points.copy()
        if not _is_atlas(source) and not _is_atlas(target):
            route = AffineTransform(self._grid(target).affine).inverse() @ AffineTransform(
                self._grid(source).affine
            )
            return route.transform_points(points)
        to_native, plane, volume = self._to_atlas(proposal)
        if _is_atlas(source):
            native = points if source == Frame.NATIVE else plane.physical_to_index(points)
        else:
            native = (to_native @ AffineTransform(self._grid(source).affine)).transform_points(
                points
            )
        if target == Frame.NATIVE:
            return native
        if target == Frame.ATLAS_UM:
            um = plane.index_to_physical(native)
            um[~volume.contains(um)] = np.nan
            return um
        back = self._inverse(to_native, proposal)
        return (AffineTransform(self._grid(target).affine).inverse() @ back).transform_points(
            native
        )

    def _grid(self, frame: Frame | SectionRaster) -> Image:
        """The grid of a section frame or a raster, in the section's millimetres."""
        from langslice.core.geometry.affine import turned
        from langslice.core.maps.section_maps import render_sizes

        if isinstance(frame, SectionRaster):
            return frame.grid
        record = self._record()
        fit_size = self.fit_size
        step = self.mm_per_px
        if frame == Frame.FIT:
            return Image.grid((fit_size[1], fit_size[0]), np.diag([step, step, 1.0]))
        sizes = render_sizes(self._at.run.workspace, record.id)
        rotation = int(record.rotation_deg)
        if frame == Frame.FILE:
            size = sizes.file_size
        elif frame == Frame.WORKING:
            size = sizes.working_size
        else:
            size = turned(sizes.working_size, rotation)
        return section_grid(
            size,
            fit_size,
            rotation,
            bool(record.flip),
            oriented=frame == Frame.ORIENTED,
            mm_per_px=step,
        )

    def _frame(self) -> SectionFrame:
        """The section's linear frame; ``PRECONDITION`` while it has none."""
        from langslice.core.maps.section_maps import placement_problem, section_frame

        self._at.records.fresh()
        record = self._record()
        state = self._at.run.state
        problem = placement_problem(state, record)
        if problem is not None:
            raise RefusedError(RefusalCode.PRECONDITION, f"{record.id}: {problem}")
        return section_frame(state, self._at.run.workspace, record)

    def _placed(self) -> tuple[SectionFrame, Transform]:
        """The section's frame and its transform from the fit grid to the
        native plane, its applied deformation included; ``IO_ERROR`` when
        that deformation cannot be read."""
        from langslice.job.exports.exporter import applied_warp
        from langslice.tools.refusal import PUT_BACK

        frame = self._frame()
        run = self._at.run
        try:
            warp = applied_warp(run.job, run.state, self._record())[0]
        except ValueError as exc:
            raise RefusedError(RefusalCode.IO_ERROR, f"{self.id}: {exc} {PUT_BACK}") from exc
        return frame, frame.to_native(warp)

    def _to_atlas(self, proposal: Proposal | None) -> tuple[Transform, Image, Image]:
        """The transform from the section's millimetres to the native plane, the plane in
        atlas micrometres and the volume's grid: the section's own, or
        *proposal*'s at its plane."""
        from langslice.core.maps.section_maps import volume_grid
        from langslice.core.space import atlas_space_context

        if proposal is None:
            frame, to_native = self._placed()
            return to_native, frame.plane, frame.volume
        to_px = 1.0 / self.mm_per_px
        to_fit = AffineTransform(np.diag([to_px, to_px, 1.0]))
        if proposal.stored.warp is None:
            to_native: Transform = AffineTransform(np.vstack([proposal.matrix, [0.0, 0.0, 1.0]]))
        else:
            native = np.asarray(proposal.map, dtype=np.float64)
            grid = Image.grid(native.shape[:2], np.eye(3))
            to_native = DisplacementField(grid.with_array(native - grid.index_grid()))
        to_native = to_native @ to_fit
        planes = self.plane_of(proposal)
        to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
        plane = Image.grid(planes.grid_shape, homogeneous(to_um[:, :2], to_um[:, 2]))
        context = atlas_space_context(self._at.run.workspace.atlas)
        return to_native, plane, volume_grid(context.shape, context.resolution_um)

    def _inverse(self, to_native: Transform, proposal: Proposal | None) -> Transform:
        """*to_native*'s inverse: ``PRECONDITION`` for a proposal's
        deformation, ``IO_ERROR`` for a section's deformation without one."""
        from langslice.tools.refusal import PUT_BACK

        try:
            return to_native.inverse()
        except ValueError as exc:
            if proposal is not None:
                raise RefusedError(
                    RefusalCode.PRECONDITION,
                    "a proposal's deformation is not inverted: carry the points from the "
                    "section to the atlas, or write the proposal and map with the section's own",
                ) from exc
            raise RefusedError(RefusalCode.IO_ERROR, f"{self.id}: {exc} {PUT_BACK}") from exc

    @property
    def reach(self) -> Reach:
        """What the section's proposals read the job through (a loaded
        ``Proposals`` batch binds to it)."""
        return self._at

    def context(self) -> ToolContext:
        """The context the section was read through, as a tool's handler gets
        it: what an engine called from a script works in."""
        from langslice.library.context import ToolContext

        return ToolContext(self._at.run, self._at.call.caller, self._at.call.id)

    def plane_of(self, proposal: Proposal | None = None) -> AtlasPlanes:
        """The atlas plane the section lies on: its own, or *proposal*'s
        candidate plane (or proposed position) when it has one."""
        if proposal is None or (proposal.plane_mm is None and proposal.at_angles is None):
            return self.plane
        record = self._record()
        position = record.position_mm if proposal.plane_mm is None else proposal.plane_mm
        pitch, yaw = (
            (record.pitch_deg, record.yaw_deg) if proposal.at_angles is None else proposal.at_angles
        )
        return AtlasPlanes.at(
            self._at.run.workspace.atlas, self._at.run.state.plane, position, pitch, yaw
        )

    @property
    def fit_to_native(self) -> np.ndarray:
        """2x3: fit-grid pixels ``[x, y, 1]`` to native atlas pixels under the
        section's written transform at its plane (the identity placement
        when it has none); its deformation is not in it."""
        return np.linalg.inv(self._frame().atlas_to_fit)[:2]

    def to_atlas_um(self, xy: Any, *, grid: str = "file") -> np.ndarray:
        """Section points *xy* (``(N, 2)`` ``[x, y]`` pixels: of the image file
        as stored with *grid* ``file``, the ``section_px`` of layers; of the
        fit grid, :attr:`FitFrame.image`, with ``fit``) in atlas micrometres,
        ``(N, 3)`` in the atlas's axis order, through the section's current
        registration, its deformation included; NaN outside the atlas volume."""
        return self._atlas_points(xy, grid)[0]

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
        on = _grid_name(grid)
        points = _point_rows(xyz_um, 3, "xyz_um")
        frame, to_native = self._placed()
        native = frame.plane.physical_to_index(points)
        back = AffineTransform(self._grid(on).affine).inverse() @ self._inverse(to_native, None)
        return back.transform_points(native)

    def plane_distance_um(self, xyz_um: Any) -> np.ndarray:
        """How far each atlas point *xyz_um* lies off the section's atlas
        plane, in micrometres, ``(N,)``."""
        points = _point_rows(xyz_um, 3, "xyz_um")
        plane = self._frame().plane
        return np.linalg.norm(
            plane.index_to_physical(plane.physical_to_index(points)) - points, axis=-1
        )

    def _atlas_points(self, xy: Any, grid: str) -> tuple[np.ndarray, np.ndarray]:
        """Section points *xy* on *grid* as atlas micrometres and atlas ids
        (:meth:`~langslice.core.maps.section_maps.SectionFrame.place`)."""
        on = _grid_name(grid)
        points = _point_rows(xy, 2, "xy")
        frame, to_native = self._placed()
        native = (to_native @ AffineTransform(self._grid(on).affine)).transform_points(points)
        return frame.place(native)

    def coverage(
        self,
        regions: RegionSet,
        *,
        tissue: Any,
        proposal: Proposal | None = None,
    ) -> list[Any]:
        """How much of each region's footprint on this section lies on its
        tissue (:func:`langslice.library.masks.region_coverage`: area mm2 and
        covered share per entry of *regions*, through the registration or
        *proposal*; *tissue* the caller's tissue, a ``SectionMask`` or a
        fit-grid array). A region with little tissue under it is one the
        section lost, for ``mark_damage``, or one placed wrong."""
        from langslice.library.masks import region_coverage

        return list(region_coverage(self, regions, tissue=tissue, proposal=proposal))

    def pieces_deformation(
        self,
        moves: Sequence[tuple[Any, Any]],
        *,
        power: float = 2.0,
        soften_px: float = 1.0,
        note: str = "",
    ) -> Proposal:
        """A deformation carrying each tissue piece by its own map, the ground
        between blended (:func:`langslice.library.masks.pieces_deformation`):
        *moves* pairs each piece (``SectionMask.pieces(section)`` or a
        fit-grid array) with its fit-grid to native map (a 2x3 matrix or an
        ``(H, W, 2)`` map). A proposal, not written."""
        from langslice.library.masks import pieces_deformation

        return pieces_deformation(self, list(moves), power=power, soften_px=soften_px, note=note)

    def region_at(
        self,
        xy: Any,
        *,
        grid: str = "file",
    ) -> list[dict[str, Any] | None]:
        """The atlas region under each section point *xy* (*grid* as
        :meth:`to_atlas_um`) through the section's current registration:
        ``{"id", "acronym", "name"}`` per point, None outside the atlas."""
        ids = self._atlas_points(xy, grid)[1]
        structures = self._at.run.workspace.atlas.structures
        out: list[dict[str, Any] | None] = []
        for value in ids.tolist():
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

    @property
    def history(self) -> tuple[Registration, ...]:
        """The registrations written to the section, oldest first
        (:class:`~langslice.library.history.Registration`; ``held`` marks the
        one it holds). ``job.write([section.history[n]])`` puts one back."""
        from langslice.library.history import history

        return history(self._at.run.job, self.id)

    def undo(self) -> WriteResult:
        """Put back the registration listed before the one the section holds
        in its :attr:`history`, as one write that touches no other section;
        refused ``NOT_FOUND`` when it holds the first. The history lists each
        distinct registration once, in the order first written, so a section
        written back to an earlier registration steps from that one;
        ``job.write([section.history[n]])`` puts any entry back."""
        from langslice.library.history import previous

        entry = previous(self.history)
        if entry is None:
            raise RefusedError(
                RefusalCode.NOT_FOUND,
                f"{self.id} holds the first registration of its history: none is listed "
                "before it; job.write([section.history[n]]) puts any entry back",
            )
        return self.context().writes.write([entry])

    @plain_numbers
    def placed_at(self, position_mm: float, *, digest: str | None = None) -> Proposal:
        """The section at *position_mm* (atlas millimetres from the anterior
        edge), as a proposal: ``job.write`` moves it there (clamped into the
        atlas range and reported) and puts the stack in the order of the
        positions. *digest* is the section as an answer computed earlier read
        it (default: as it stands now)."""
        from langslice.library.proposal import position_proposal

        made = position_proposal(self._at, self._record(), position_mm)
        return made if digest is None else replace(made, digest=str(digest))

    def _fit_grid_image(self) -> np.ndarray:
        """The preprocessed image on the fit grid, as ``tissue_mask`` reads it."""
        from langslice.core.fits.deformation import FIT_LONG_EDGE
        from langslice.core.sections.renders import render_slice

        picture = render_slice(
            self._at.run.workspace,
            self._record(),
            long_edge=FIT_LONG_EDGE,
            look={"image": "preprocessed"},
        )
        if picture.size != self.fit_size:
            picture = picture.resize(self.fit_size, PIL.Image.Resampling.BILINEAR)
        return np.asarray(picture)

    @plain_numbers
    def initial_transform(
        self,
        regions: Any = None,
        *,
        size: float | None = None,
        turn: bool = True,
        tissue: Any = None,
        position_mm: float | None = None,
        angles: tuple[float, float] | None = None,
        note: str = "",
    ) -> Proposal:
        """A first in-plane transform from the section's shape, as a proposal
        not written: the section's centre on the centre of *regions* on the
        section's atlas plane (a ``RegionSet``, region names, or None for the
        whole brain), its size matched to theirs by spread, or held at *size*
        times its physical size when given (``search_depths``' ``scale``), and
        turned so the two shapes' long axes agree (the smaller of the two
        turns that do; none when either shape is near round, or *turn* is
        False). A start for Elastix or FireANTs' affine where the identity
        lies too far off, and for a piece of tissue placed on its own regions
        (``regions=["Cx:left"]``, *tissue* that piece). *tissue* is the
        tissue whose shape is matched (a ``SectionMask`` or a fit-grid array);
        without it no tissue is cut and the shape is the preprocessed image's
        own, its brightness over its ground (inverted on a white slide).
        *position_mm* and *angles* match it to
        the atlas at that candidate plane instead of the section's own: the
        proposal holds there (``proposal.at``), a start for a fit at that
        plane."""
        from langslice.library.masks import as_section_mask

        weight = (
            _image_weight(self._fit_grid_image())
            if tissue is None
            else as_section_mask(tissue, self).inside
        )
        record = self._record()
        plane = (
            self.plane
            if position_mm is None and angles is None
            else AtlasPlanes.at(
                self._at.run.workspace.atlas,
                self._at.run.state.plane,
                record.position_mm if position_mm is None else float(position_mm),
                *(record.angles if angles is None else (float(angles[0]), float(angles[1]))),
            )
        )
        if regions is None:
            target = np.asarray(plane.sample(ANNOTATION)).reshape(-1, *plane.grid_shape)[0] > 0
        else:
            chosen = regions if isinstance(regions, RegionSet) else self._at.run.workspace.atlas
            held = (
                regions
                if isinstance(regions, RegionSet)
                else RegionSet.of(chosen, [str(name) for name in _names(regions)])
            )
            target = np.asarray(plane.mask(held)).reshape(-1, *plane.grid_shape)[0] > 0
        if not np.any(weight > 0) or not target.any():
            raise RefusedError(
                RefusalCode.PRECONDITION,
                f"{self.id}: "
                + (
                    "the tissue is empty"
                    if not np.any(weight > 0)
                    else "the regions miss this plane"
                ),
            )
        tissue, atlas = _moments(weight), _moments(target)
        physical = self.fit_um_per_px / float(np.sqrt(np.prod(plane.px_um)))
        factor = atlas.spread / tissue.spread if size is None else float(size) * physical
        angle = 0.0
        if turn and tissue.elongated and atlas.elongated:
            angle = float(np.angle(np.exp(2j * (atlas.angle - tissue.angle))) / 2.0)
        cos, sin = np.cos(angle), np.sin(angle)
        linear = factor * np.array([[cos, -sin], [sin, cos]])
        offset = atlas.centre - linear @ tissue.centre
        matrix = np.hstack([linear, offset[:, None]])
        proposal = self.transform_from(matrix, note=note or "start from the tissue's shape")
        if position_mm is None and angles is None:
            return proposal
        return proposal.at(position_mm=position_mm, angles=angles)

    @plain_numbers
    def adjusted(
        self,
        *,
        shift_mm: Sequence[float] = (0.0, 0.0),
        rotate_deg: float = 0.0,
        scale: float | Sequence[float] = 1.0,
        shear: float = 0.0,
        start: str | Proposal = "current",
        note: str = "",
    ) -> Proposal:
        """The section's in-plane transform moved by knobs in plain units, as
        a proposal not written.

        *shift_mm* ``(x, y)`` moves the section right and down in millimetres
        of tissue, *rotate_deg* turns it counter-clockwise on screen, *scale*
        is one factor or ``(sx, sy)`` per axis and *shear* the slant
        ``decompose_affine`` reads (``0.1`` shifts each row by a tenth of its
        distance below the centre); rotation, scale and shear are about the
        section's centre. *start* is what they move: ``"current"`` (the
        written transform, the identity when there is none), ``"identity"``
        (the knobs are the whole transform) or an unwritten transform
        proposal, so adjustments chain without writing. ``BAD_ARGUMENT`` for a
        start that holds no transform, or a deformation."""
        from langslice.core.geometry.affine import (
            IDENTITY_PARAMS,
            denormalized_affine,
            normalized_affine,
            physical_affine_matrix,
        )
        from langslice.library.proposal import Proposal as Made

        record = self._record()
        if isinstance(start, Made):
            held = start.transform
            if start.stored.warp is not None or held is None or held.params is None:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "start is a transform proposal; this one holds no transform",
                )
            base = [float(v) for v in held.params]
        elif start == "identity" or (start == "current" and record.transform is None):
            base = list(IDENTITY_PARAMS)
        elif start == "current" and record.transform is not None:
            base = [float(v) for v in record.transform.params]
        else:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"start is 'current', 'identity' or a transform proposal; got {start!r}",
            )
        scales = (float(scale), float(scale)) if isinstance(scale, (int, float)) else tuple(scale)
        shift = tuple(float(v) for v in shift_mm)
        if len(scales) != 2 or len(shift) != 2 or not all(np.isfinite([*scales, *shift])):
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "shift_mm and scale are (x, y) numbers")
        size = self._at.grids.of(record).image.size
        knobs = physical_affine_matrix(
            rotation_deg=float(rotate_deg),
            scale_x=scales[0],
            scale_y=scales[1],
            translate_x_mm=shift[0],
            translate_y_mm=shift[1],
            size=(int(size[0]), int(size[1])),
            um_per_px=self.fit_um_per_px,
            shear=float(shear),
        )
        moved = np.vstack([knobs, [0.0, 0.0, 1.0]]) @ np.vstack(
            [denormalized_affine(base, size), [0.0, 0.0, 1.0]]
        )
        return self.transform_from(params=normalized_affine(moved[:2], size), note=note)

    @property
    def slice_plane(self) -> SlicePlane:
        """The atlas plane the section is placed on now, as a
        :class:`~langslice.core.atlas.planes.SlicePlane`."""
        record = self._record()
        return SlicePlane(float(record.position_mm), float(record.pitch_deg), float(record.yaw_deg))

    @property
    def mm_per_px(self) -> float:
        """Millimetres of one fit-grid pixel: the step of :meth:`image`."""
        return float(self._at.grids.of(self._record()).placement.section_mm_per_px)

    def image(self, name: str = "preprocessed") -> Image:
        """The section image *name* (:attr:`image_names`) on its fit grid,
        grey levels 0..255 as float32, as an
        :class:`~langslice.core.geometry.image.Image` in the section's
        millimetres (pixel ``(0, 0)``'s centre at the origin, :attr:`mm_per_px`
        apart): the fixed image of a registration. ``NOT_FOUND`` for a name
        the section lacks."""
        from langslice.core.fits import deformation

        record = self._record()
        grid = self._at.grids.of(record)
        try:
            picture, _identity = deformation.section_image(
                self._at.run.workspace, self._at.run.state, grid, str(name)
            )
        except ValueError as exc:
            raise RefusedError(RefusalCode.NOT_FOUND, str(exc)) from exc
        gray = np.asarray(picture.convert("L"), dtype=np.float32)
        step = self.mm_per_px
        return Image.from_spacing(gray, (step, step))

    def transform(
        self,
        plane: SlicePlane | None = None,
        *,
        start: Any = None,
        deformation: bool = False,
    ) -> Transform:
        """The section's placement as a transform from its millimetres
        (:meth:`image`'s points) to atlas micrometres: the initial transform
        of a registration. At *plane* (a
        :class:`~langslice.core.atlas.planes.SlicePlane`; the section's own by
        default) with its written in-plane transform (the identity before it
        has one), or *start*: a transform proposal of the section or a 2x3 /
        3x3 map from fit-grid pixels to native atlas pixels. *deformation*
        adds the deformation the section holds (its own plane only).
        ``PRECONDITION`` when the section cannot be placed there."""
        from langslice.core.geometry.affine import IDENTITY_PARAMS
        from langslice.library.proposal import Proposal, placement_matrix

        record = self._record()
        here = self.slice_plane if plane is None else plane
        own = here == self.slice_plane
        to_fit = AffineTransform(np.diag([1.0 / self.mm_per_px, 1.0 / self.mm_per_px, 1.0]))
        to_um = AffineTransform(_plane_affine(self._planes(here)))
        if deformation:
            if not own or start is not None:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "a deformation holds at the section's own plane and placement",
                )
            _frame, to_native = self._placed()
            return to_um @ to_native
        if start is None:
            held = record.transform
            params = list(IDENTITY_PARAMS) if held is None else [float(v) for v in held.params]
        else:
            proposal = start if isinstance(start, Proposal) else self.transform_from(start)
            if proposal.id != self.id or proposal.stored.transform is None:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT, f"start is a transform proposal of {self.id}"
                )
            params = [float(v) for v in proposal.stored.transform.params]
        matrix = placement_matrix(
            self._at,
            record,
            params,
            position_mm=None if own else here.position_mm,
            angles=None if own else here.angles,
        )
        return to_um @ AffineTransform(np.vstack([matrix, [0.0, 0.0, 1.0]])) @ to_fit

    def _planes(self, plane: SlicePlane) -> AtlasPlanes:
        return plane.on(self._at.run.workspace.atlas, self._at.run.state.plane)

    def proposal_from(
        self,
        result: RegistrationResult,
        plane: SlicePlane | None = None,
        *,
        note: str = "",
        record: Mapping[str, Any] | None = None,
        digest: str | None = None,
        taper: Any = None,
    ) -> Proposal:
        """A registration's *result* (its transform from the section's
        millimetres to atlas micrometres at *plane*, the section's own by
        default) as a proposal for the section, not written: an affine as the
        in-plane transform, anything else as the deformation over the
        section's fit grid, held at *plane* when one is given
        (:meth:`Proposal.at`). Its record keeps the method, its version, runtime
        and parameters, and *record* (what the caller wants kept of how it
        ran). *digest* is the section's as the registration read it (now
        by default). *taper* (a ``SectionMask`` of the section or fit-grid
        weights, ``SectionMask.taper``) weighs the deformation the method
        added over its initial transform: 1 keeps it, 0 keeps the initial
        transform (``BAD_ARGUMENT`` for an affine result)."""
        from langslice.core.geometry.registration import collapsed
        from langslice.library.proposal import map_proposal, matrix_proposal

        held = self._record()
        here = self.slice_plane if plane is None else plane
        own = plane is None
        planes = self._planes(here)
        native = Image.grid(planes.grid_shape, _plane_affine(planes))
        kept = {
            "engine": result.method,
            "version": result.version,
            "runtime_s": round(float(result.runtime_s), 2),
            **dict(record or {}),
        }
        text = note or f"{result.method}"
        step = self.mm_per_px
        affine = collapsed(result.transform)
        if affine is not None and taper is not None:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "a taper weighs a deformation")
        if affine is not None:
            to_index = AffineTransform(native.affine).inverse().matrix
            fit_matrix = to_index @ affine.matrix @ np.diag([step, step, 1.0])
            return matrix_proposal(
                self._at,
                held,
                fit_matrix,
                note=text,
                digest=digest,
                position_mm=None if own else here.position_mm,
                angles=None if own else here.angles,
                fit={**kept, "parameters": dict(result.parameters)},
            )
        width, height = self.fit_size
        fit = Image.grid((height, width), np.diag([step, step, 1.0]))
        points = _tapered(result.transform, fit, _taper_weights(taper, self))
        return map_proposal(
            self._at,
            held,
            native.physical_to_index(points),
            note=text,
            meta=kept,
            settings=kept,
            engine_settings=dict(result.parameters),
            engine_version=result.version,
            digest=digest,
            position_mm=None if own else here.position_mm,
            angles=None if own else here.angles,
        )

    def transform_from(
        self,
        matrix: Any = None,
        *,
        params: Sequence[float] | None = None,
        from_grid: str | SectionRaster = "fit",
        note: str = "",
        images: Sequence[str] = (),
        digest: str | None = None,
        position_mm: float | None = None,
        angles: Sequence[float] | None = None,
    ) -> Proposal:
        """A method's linear result as a proposal for the section's in-plane
        transform, not written. With *position_mm* and/or *angles*
        ``(pitch_deg, yaw_deg)`` the *matrix* holds at that candidate plane
        (the proposal is held there; write the plane with ``placed_at`` and
        ``job.write(..., angles=)``).

        *matrix* is the 2x3 (or 3x3) map from section pixels to native atlas
        pixels (:attr:`FitFrame.atlas`), the form registration engines return:
        the result is a refinement of the section's current placement exactly
        as an Elastix fit is. *from_grid* names the pixel grid *matrix* maps
        from: ``"fit"`` (the fit grid, :attr:`FitFrame.image`, default) or a
        :class:`SectionRaster` of this section (composed with
        ``from_grid.from_fit`` automatically). Or give *params*, the six
        normalized numbers ``[a, b, tx, c, d, ty]`` on the section as its
        orientation sets it (what ``read_registration`` gives). *images* names
        the section images the method read, recorded with the transform so a
        later step can tell what the placement was fitted on. *digest* is the
        ``FitFrame.digest`` of the frame the answer was computed from; without
        it the proposal takes the section as it stands now. ``BAD_ARGUMENT``
        for a degenerate map, an invalid *from_grid*, or both or neither of
        *matrix* and *params*."""
        from langslice.library.proposal import matrix_proposal, params_proposal

        if (matrix is None) == (params is None):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, "give matrix (2x3, fit px to native px) or params (six)"
            )
        record = self._record()
        if params is not None:
            if from_grid != "fit":
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "from_grid applies to matrix, not params",
                )
            return params_proposal(
                self._at, record, params, note=note, images=images, digest=digest
            )
        fit_matrix = matrix
        if from_grid != "fit":
            if isinstance(from_grid, SectionRaster):
                if from_grid.id != record.id:
                    raise RefusedError(
                        RefusalCode.BAD_ARGUMENT,
                        f"from_grid belongs to section {from_grid.id!r}, not {record.id!r}",
                    )
                given = np.asarray(matrix, dtype=np.float64)
                if given.shape == (3, 3):
                    if not np.allclose(given[2], [0.0, 0.0, 1.0], atol=1e-9):
                        raise RefusedError(
                            RefusalCode.BAD_ARGUMENT,
                            "3x3 matrix must be affine with bottom row [0, 0, 1]",
                        )
                    m3 = given
                elif given.size == 6:
                    m3 = np.vstack([given.reshape(2, 3), [0.0, 0.0, 1.0]])
                else:
                    raise RefusedError(
                        RefusalCode.BAD_ARGUMENT,
                        "matrix is the 2x3 or 3x3 map from raster pixels to native atlas pixels",
                    )
                fit_matrix = (m3 @ from_grid.from_fit)[:2]
            elif from_grid == "oriented":
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "from_grid='oriented' needs a SectionRaster for transform_from "
                    "(a bare matrix has no grid shape); pass from_grid=raster",
                )
            else:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"from_grid is 'fit' or a SectionRaster; got {from_grid!r}",
                )
        return matrix_proposal(
            self._at,
            record,
            fit_matrix,
            note=note,
            images=images,
            digest=digest,
            position_mm=position_mm,
            angles=angles,
        )

    def deformation_from(
        self,
        native_xy: Any,
        *,
        from_grid: str | SectionRaster = "fit",
        note: str = "",
        meta: Mapping[str, Any] | None = None,
        weights: Any = None,
        provenance: Mapping[str, Any] | None = None,
        start: str = "linear",
        settings: Mapping[str, Any] | None = None,
        engine_settings: Mapping[str, Any] | None = None,
        engine_version: str = "",
        digest: str | None = None,
        position_mm: float | None = None,
        angles: Sequence[float] | None = None,
    ) -> Proposal:
        """A method's deformable result as a proposal for the section's
        deformation, not written.

        *native_xy* is a float ``(H, W, 2)`` array giving, for each pixel
        centre ``(x, y)`` of its grid, the native atlas pixel ``(x, y)``
        (:attr:`FitFrame.atlas`) it corresponds to: the whole map, linear
        placement and deformation composed (``FitFrame.native_xy()`` is the
        section as it stands). *from_grid* names the grid *native_xy* is
        defined on: ``"fit"`` (the fit grid, :attr:`FitFrame.image`, default),
        a :class:`SectionRaster` of this section, or ``"oriented"`` (any
        oriented grid covering the full section, resampled to the fit grid by
        pixel-centre scaling). It is stored as every deformation is, the
        residual over the section's current linear placement, with an inverse
        LangSlice computes. *start* ``linear`` (the map was made from the
        linear placement): it replaces whatever deformation the section holds;
        ``current`` (the map was made on top of the deformation the section
        holds, as read through :attr:`FitFrame.applied_map`): that deformation
        is its record's parent and its steps stay before this one, as a native
        fit chains, and it is written only while the section still holds it
        (``STALE_INPUT``); ``BAD_ARGUMENT`` when it holds none. *settings* (the
        call's settings, by the tool's names) are the step's, which ``status``
        and the registration list show; *engine_settings* (what the engine ran
        at, in its own units) and *engine_version* go to the record's
        ``engine``. *note* and *meta* (JSON values) are kept with it.
        *weights*: the weighting the engine estimated for itself, a float
        ``(H, W)`` array in [0, 1] (resampled to the fit grid when it matches
        *native_xy*'s shape); None when it estimated none. *provenance*: JSON values added to the
        record's provenance (the ``inputs`` and ``estimated`` blocks of a fit). *digest*
        is the ``FitFrame.digest`` of the frame the map was computed from;
        without it the proposal takes the section as it stands now.
        With *position_mm* and/or *angles* ``(pitch_deg, yaw_deg)`` the map is
        on that candidate plane (its native atlas pixels are that plane's, the
        section's in-plane transform kept, *start* ``linear``): the proposal
        holds there (``at_position_mm``, ``at_angles``) and moves the section
        to *position_mm* when written; the stack's angles are written with
        ``job.write(..., angles=)``, and the deformation is written only if the
        section then sits at that plane (``STALE_INPUT`` otherwise).
        ``BAD_ARGUMENT`` for an array of another shape, not float or not
        finite; ``PRECONDITION`` for a section without a position or a
        transform."""
        from langslice.library.proposal import map_proposal

        record = self._record()
        mapped_xy = native_xy
        mapped_weights = weights
        if from_grid != "fit":
            mapped_xy, mapped_weights = self._resample_to_fit(record, native_xy, weights, from_grid)
        return map_proposal(
            self._at,
            record,
            mapped_xy,
            note=note,
            meta=meta,
            weights=mapped_weights,
            provenance=provenance,
            start=start,
            settings=settings,
            engine_settings=engine_settings,
            engine_version=engine_version,
            digest=digest,
            position_mm=None if position_mm is None else float(position_mm),
            angles=None if angles is None else (float(angles[0]), float(angles[1])),
        )

    def _resample_to_fit(
        self,
        record: SectionRecord,
        native_xy: Any,
        weights: Any,
        from_grid: str | SectionRaster,
    ) -> tuple[np.ndarray, Any]:
        import cv2

        from langslice.core.geometry.affine import pixel_center_map

        if isinstance(from_grid, SectionRaster):
            if from_grid.id != record.id:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"from_grid belongs to section {from_grid.id!r}, not {record.id!r}",
                )
        elif from_grid != "oriented":
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"from_grid is 'fit', 'oriented' or a SectionRaster; got {from_grid!r}",
            )
        arr = np.asarray(native_xy)
        if (
            arr.ndim != 3
            or arr.shape[2] != 2
            or not np.issubdtype(arr.dtype, np.floating)
            or not np.isfinite(arr).all()
        ):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "native_xy is a finite float (H, W, 2) array of native atlas [x, y] pixels",
            )
        rh, rw = int(arr.shape[0]), int(arr.shape[1])
        if rh < 1 or rw < 1:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "native_xy must be non-empty")
        if isinstance(from_grid, SectionRaster):
            expected = (int(from_grid.array.shape[0]), int(from_grid.array.shape[1]))
            if (rh, rw) != expected:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"native_xy shape {(rh, rw)} does not match from_grid raster shape {expected}",
                )
            fit_to_src = from_grid.from_fit
        else:
            fit_to_src = pixel_center_map(self.fit_size, (rw, rh))
        fit_w, fit_h = self.fit_size
        gy, gx = np.mgrid[0:fit_h, 0:fit_w].astype(np.float64)
        src_x = fit_to_src[0, 0] * gx + fit_to_src[0, 1] * gy + fit_to_src[0, 2]
        src_y = fit_to_src[1, 0] * gx + fit_to_src[1, 1] * gy + fit_to_src[1, 2]
        resampled = _bilinear_extended(np.asarray(arr, dtype=np.float64), src_x, src_y)
        out_weights = weights
        if weights is not None:
            w_arr = np.asarray(weights)
            if w_arr.ndim == 2 and tuple(w_arr.shape) == (rh, rw) and (rh, rw) != (fit_h, fit_w):
                mx = src_x.astype(np.float32)
                my = src_y.astype(np.float32)
                remapped = cv2.remap(
                    np.ascontiguousarray(w_arr, dtype=np.float32),
                    mx,
                    my,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                out_weights = np.clip(remapped, 0.0, 1.0)
        return resampled, out_weights

    def overlay(
        self,
        proposal: Proposal | None = None,
        *,
        resolution: int | None = None,
        space: str = "atlas",
        acronyms: bool = False,
        regions: Any = None,
        **look: Any,
    ) -> Picture:
        """The section with the atlas borders on it, as it stands, or with
        *proposal* applied and not written: its position or candidate plane,
        its transform, or its deformation on the section's current placement.
        *resolution* is the picture's long edge (None: the job's level).

        *space* ``atlas`` (the default) is the overlay ``look`` draws: the
        section carried onto the atlas plane, with every option ``look``
        takes in *look* (``images``, ``atlas_layers``, ``atlas_opacity``,
        ``warp="none"`` for the linear placement alone, ``zoom``,
        ``highlight``, ``region_only``, ``layers``, ``depth``).
        *space* ``section`` draws the section's own pixels, never resampled,
        with the borders its registration puts on them (``image`` or
        ``images`` pick what is drawn, ``depth`` how fine the regions are).
        *acronyms* writes each region's name in it; *regions* (a
        ``RegionSet`` or names) names and borders those regions only.
        Nothing is saved or written here: a tool returns the picture,
        ``job.pictures.show`` saves it at once (saying in a caption band that
        a proposal is not written), and ``job.pictures.sheet`` tiles several
        candidates into one first."""
        from langslice.library.pictures import (
            Pictures,
            overlay_picture,
            section_overlay,
        )

        if space == "section":
            known = {"image", "images", "depth"}
            unknown = sorted(set(look) - known)
            if unknown:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"a section-space overlay takes image, images and depth; not "
                    f"{', '.join(unknown)}",
                )
            return section_overlay(
                self,
                proposal,
                resolution,
                image=look.get("image"),
                images=look.get("images"),
                regions=regions,
                depth=look.get("depth"),
                acronyms=acronyms,
            )
        if space != "atlas":
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"space is atlas or section; got {space!r}"
            )
        picture = overlay_picture(self._at, self.id, proposal, resolution, look)
        if not acronyms and regions is None:
            return picture
        return Pictures(self._at).labelled(
            picture, regions=regions, depth=look.get("depth"), borders=regions is not None
        )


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
        _at=reach,
    )


def _taper_weights(taper: Any, section: Section) -> np.ndarray | None:
    """*taper* as fit-grid weights (None for none)."""
    from langslice.library.masks import as_section_mask

    if taper is None:
        return None
    return np.asarray(as_section_mask(taper, section).weights, dtype=np.float64)


def _tapered(transform: Transform, fit: Image, weights: np.ndarray | None) -> np.ndarray:
    """*transform* of every pixel of *fit*; with *weights*, its first step's
    displacement (the method's own, before its initial transform) scaled by
    them."""
    points = fit.index_to_physical(fit.index_grid())
    if weights is None:
        return transform.transform_points(points)
    if not isinstance(transform, CompositeTransform) or len(transform.transforms) < 2:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "a taper weighs a method's own deformation over its initial transform",
        )
    first, rest = transform.transforms[0], CompositeTransform(transform.transforms[1:])
    moved = points + weights[..., None] * (first.transform_points(points) - points)
    return rest.transform_points(moved)


def _plane_affine(planes: AtlasPlanes) -> np.ndarray:
    """``(4, 3)``: one plane's native pixel ``[x, y, 1]`` to its point in atlas
    micrometres."""
    to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
    return homogeneous(to_um[:, :2], to_um[:, 2])


def _bilinear_extended(values: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """*values* ``(H, W, C)`` read at pixel positions *x*, *y*, bilinear inside
    the grid and carried on linearly past its edge: a map of atlas positions
    keeps its slope beyond the last sample instead of repeating it."""
    rows, cols = values.shape[:2]
    if rows < 2 or cols < 2:
        row = np.clip(np.rint(y), 0, rows - 1).astype(np.intp)
        col = np.clip(np.rint(x), 0, cols - 1).astype(np.intp)
        return values[row, col]
    row0 = np.clip(np.floor(y), 0, rows - 2).astype(np.intp)
    col0 = np.clip(np.floor(x), 0, cols - 2).astype(np.intp)
    ty = (y - row0)[..., None]
    tx = (x - col0)[..., None]
    top = values[row0, col0] * (1 - tx) + values[row0, col0 + 1] * tx
    bottom = values[row0 + 1, col0] * (1 - tx) + values[row0 + 1, col0 + 1] * tx
    return top * (1 - ty) + bottom * ty


def _grid_name(grid: object) -> Frame:
    """*grid*, ``file`` or ``fit``, as its frame; ``BAD_ARGUMENT`` otherwise."""
    if grid not in GRIDS:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"grid is one of {list(GRIDS)}; got {grid!r}")
    return Frame(str(grid))


def _point_rows(value: Any, width: int, name: str) -> np.ndarray:
    """*value* as ``(N, width)`` finite points (one point may be 1-D);
    ``BAD_ARGUMENT`` otherwise."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != width or not np.isfinite(array).all():
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{name} is N x {width} finite numbers.")
    return array


def _frame_ref(value: object) -> Frame | SectionRaster:
    """*value* as a frame, or the raster it names; ``BAD_ARGUMENT`` otherwise."""
    if isinstance(value, SectionRaster):
        return value
    try:
        return Frame(str(value))
    except ValueError:
        names = ", ".join(frame.value for frame in Frame)
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"a frame is one of {names} or a SectionRaster; got {value!r}"
        ) from None


def _frame_name(frame: Frame | SectionRaster) -> str:
    return "a raster's pixels" if isinstance(frame, SectionRaster) else frame.value


def _is_atlas(frame: Frame | SectionRaster) -> bool:
    return not isinstance(frame, SectionRaster) and frame in ATLAS_FRAMES
