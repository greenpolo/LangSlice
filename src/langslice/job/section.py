"""One section of the job (``job.section(name)``, ``ctx.section(name)``): what
the job holds of it, its images, its fixed image grid and its points in the atlas."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import PIL.Image

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.atlas.regions import RegionSet
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.geometry.affine import IDENTITY_PARAMS
from langslice.core.geometry.coordinate_space import ATLAS_SPACES, CoordinateSpace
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
from langslice.core.stack.section import SectionRecord
from langslice.job.caller import Call
from langslice.job.refusal import unknown_sections

if TYPE_CHECKING:
    from langslice.core.geometry.registration import RegistrationResult
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.affine import StoredAffine
    from langslice.core.stack.deformation import DeformationRef
    from langslice.core.stack.images import LayerRef
    from langslice.job.context import ToolContext
    from langslice.job.fixed_space import FixedSpace
    from langslice.job.history import Registration as HistoryEntry
    from langslice.job.picture import Picture
    from langslice.job.registration import Registration
    from langslice.job.run import Run
    from langslice.job.writes import WriteResult


GRIDS = ("file", "fixed")
SCRIPT_METHOD = "script"
"""The method a registration records when :meth:`Section.registration_from` is handed a script's own
``Transform`` rather than a method's ``RegistrationResult``."""


def unorient_raster(raster: np.ndarray, rotation_deg: int, flip: bool) -> np.ndarray:
    from langslice.core.sections.native import unorient

    kind = "F" if np.issubdtype(raster.dtype, np.floating) else "I"
    image = PIL.Image.fromarray(raster.astype(np.float32 if kind == "F" else np.int32), mode=kind)
    return np.asarray(unorient(image, rotation_deg, flip)).astype(raster.dtype)


class Records:
    """Finds the job's sections by filename, for every part of a context."""

    def __init__(self, run: Run) -> None:
        self._run = run

    def fresh(self) -> None:
        """A script's read first picks up what another writer saved."""
        job = self._run.job
        if job.lock.held_here():
            job.sync()
            return
        with job.reading():
            return

    def get(self, section: object) -> SectionRecord:
        """The section named *section* (extension optional); ``unknown_sections`` when none."""
        self.fresh()
        state = self._run.state
        record = state.resolve(section)
        if record is None:
            raise unknown_sections(state, [str(section)])
        return record


def linear_frame(
    reach: Reach,
    record: SectionRecord,
    params: Sequence[float] | None = None,
    *,
    position_mm: float | None = None,
    angles: Sequence[float] | None = None,
) -> SectionFrame:
    """*record*'s linear frame (:class:`~langslice.core.maps.section_maps.SectionFrame`): at its
    written transform (the identity before it has one), or with the six numbers *params* in its
    place, at its own plane or the candidate *position_mm* and *angles*. ``PRECONDITION`` when it
    cannot be placed there.
    """
    from langslice.core.maps.section_maps import section_frame
    from langslice.core.stack.affine import StoredAffine

    update: dict[str, Any] = {"deformation": None}
    held = record.transform
    if params is not None:
        update["transform"] = StoredAffine(params=tuple(float(v) for v in params))
    elif held is not None and held.orientation is not None:
        expected = {"flip": record.flip, "rotation_deg": record.rotation_deg}
        if any(held.orientation.get(key, value) != value for key, value in expected.items()):
            raise RefusedError(
                RefusalCode.PRECONDITION,
                f"{record.id}: the written affine has a different section orientation; "
                "write the section's transform again",
            )
    if position_mm is not None:
        update["position_mm"] = float(position_mm)
    if angles is not None:
        update["angles"] = (float(angles[0]), float(angles[1]))
    try:
        return section_frame(reach.run.state, reach.run.workspace, record.model_copy(update=update))
    except ValueError as exc:
        raise RefusedError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc


@dataclass(frozen=True)
class Reach:
    """How a :class:`Section` reaches the job: its run, records and call."""

    run: Run
    records: Records
    call: Call


@dataclass(frozen=True)
class _Moments:
    """A shape's spread, centre, long-axis angle and whether that angle means anything."""

    spread: float
    centre: np.ndarray
    angle: float
    elongated: bool


ELONGATED = 1.15


def _moments(weight: np.ndarray) -> _Moments:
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
    """An image's moment weight: its grey above its border's median, inverted if bright."""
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
        ``host`` (given when the job was made), ``file`` (the image file's own
        tags) or empty (none).
    position_mm
        Atlas millimetres along the slicing axis.
    angles
        The section's cutting angles ``(pitch_deg, yaw_deg)``.
    flip, rotation_deg
        Its orientation: mirrored left-right, then turned 0, 90, 180 or 270.
    affine
        Its in-plane transform as the job stores it
        (:class:`~langslice.core.stack.affine.StoredAffine`: ``kind``, ``params``, the six
        normalized numbers, ``physical``, the same as affine parameters, ``mirrored``, ``note`` and,
        from a native fit, the ``fit`` it ran at); None before it has one.
    deformation
        The applied deformation as the job stores it
        (:class:`~langslice.core.stack.deformation.DeformationRef`: ``key``, ``steps``...);
        None without one.
    damaged_regions, damage_note
        The atlas regions ``mark_damage`` marked as lost, and its note.
    layers
        The names of the layers it shows (:meth:`layer_refs` gives each one's file
        and kind).

    The methods read the section as it stands when they are called. A result for the
    section is a :class:`~langslice.job.registration.Registration`, which
    ``job.write([registration])`` writes (:meth:`placed_at`, :meth:`transform_from`,
    :meth:`deformation_from`, :meth:`fit`); :meth:`overlay` draws the section as it
    stands or with a registration.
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
    affine: StoredAffine | None
    deformation: DeformationRef | None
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
        """The atlas plane the section is placed on now (one plane of ``AtlasPlanes``)."""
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
        """The names of the section's raw channels, in file order (``red``, ``green``,
        ``blue``, or ``gray``, for a colour file; the host's names or ``ch1``,
        ``ch2``... for a multi-page file).
        """
        record = self._record()
        names, _planes = self._at.run.workspace.section_channels(record.id)
        return tuple(str(name) for name in names)

    @property
    def image_names(self) -> tuple[str, ...]:
        """Every section image a fit or a picture can read, by name: its raw channels
        (:meth:`channels`), ``preprocessed`` and the images made since (``make_image``,
        ``ctx.writes.add_image``).
        """
        from langslice.core.sections.images import image_names

        return tuple(image_names(self._at.run.workspace, self._record()))

    @property
    def fixed_size(self) -> tuple[int, int]:
        """``(width, height)`` of the section's oriented fixed image grid
        (:meth:`image`)."""
        from langslice.core.sections.renders import render_slice
        from langslice.core.stack.record_store import FIT_LONG_EDGE

        width, height = render_slice(
            self._at.run.workspace, self._record(), long_edge=FIT_LONG_EDGE
        ).size
        return int(width), int(height)

    @property
    def spacing_um(self) -> float:
        """Micrometres of one pixel on the section's fixed image grid
        (:attr:`spacing_mm` times 1000)."""
        return self.spacing_mm * 1000.0

    @plain_numbers
    def fixed_space(
        self,
        *,
        size: int | None = None,
        square: bool = False,
        box: Any = None,
        fixed: Sequence[str] | Mapping[str, Any] = ("preprocessed",),
        moving: Sequence[str] | Mapping[str, Any] = ("nissl",),
        initial_transform: str | None = None,
    ) -> FixedSpace:
        """The section's fixed image space with the atlas resampled into it, as plain arrays for
        a registration of your own (:class:`~langslice.job.fixed_space.FixedSpace`): the
        section images *fixed* and the atlas images *moving* (lists of names, or ``{key:
        image}`` with images of your own as ``register`` takes them: a fixed image grid array
        or an ``Image`` in the section's millimetres, an atlas-grid volume or an ``Image`` in
        atlas micrometres; the space holds each under its key), with the atlas's label image
        (``labels``), the atlas resampled through the initial transform: the section's linear
        placement (None) or with its deformation too (``"current"``). The space covers the
        whole section, or *box* ``(x0, y0, x1, y1)`` in fixed image pixels: at the fixed image
        grid's spacing, or *size* pixels on the long edge (on both with *square*, the short
        side padded, so the spaces of several sections stack into one batch).
        ``space.mask(m)`` resamples a mask into it and ``space.registration(affine=,
        displacement_field=)`` turns your affine and displacement field into a registration of
        the section."""
        from langslice.job.fixed_space import make_fixed_space

        return make_fixed_space(
            self,
            size=size,
            square=square,
            box=box,
            fixed=fixed,
            moving=moving,
            initial_transform=initial_transform,
        )

    def tissue_mask(
        self,
        *,
        image: str = "preprocessed",
        images: Sequence[str] | None = None,
        signal: Any = None,
        grid: str | Image = "fixed",
        soft: bool = False,
        threshold: float = 0.5,
        **settings: Any,
    ) -> np.ndarray:
        """Cut the section's tissue out of one of its images with LangSlice's tissue cut
        (:func:`langslice.core.sections.tissue.tissue_alpha`), any of its settings changed.

        *image* names the section image to cut (default ``"preprocessed"``, or any name
        in :attr:`image_names`), or *images* several raw channels drawn together;
        *signal* is a signal of your own instead, ``(H, W)`` on *grid*, 0 to 255, tissue
        high (cell density, local contrast, a channel sum: anything that stands above its
        ground), every pixel of it read as scanned: the floor is read over all of it and
        every large piece above the floor is tissue, as on a brightfield slide. *grid*
        picks the output grid: ``"fixed"`` (the oriented fixed image grid, default), ``"working"``
        (the unoriented working grid), or an image of this section's (:meth:`raster`).
        Returns a boolean mask thresholded at *threshold*, or ``float32`` weights in
        ``[0, 1]`` when *soft* is True.

        *settings* change the cut's settings by name
        (:class:`~langslice.core.sections.tissue.TissueRules`: ``brightfield=False``,
        ``floor_factor=1.2``, ``grain_fraction=0``, ``fill_holes=False``,
        ``debris=False``, ``piece_fraction=0.001`` ...); ``RULES.settings()`` there lists
        every one with its default. No setting fits every stain: when the cut misses
        tissue, change one, or cut a *signal* of your own, or make the mask yourself
        (scikit-image, scipy) and hand it on as ``SectionMask.from_array``.
        """
        from langslice.core.sections.images import image_plane
        from langslice.core.sections.native import unorient
        from langslice.core.sections.renders import render_slice
        from langslice.core.sections.tissue import RULES, tissue_alpha, tissue_mask
        from langslice.core.stack.record_store import FIT_LONG_EDGE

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
        if grid == "fixed":
            size = self.fixed_size
        elif grid == "working":
            plane = image_plane(workspace, record, names[0])
            size = (int(plane.shape[1]), int(plane.shape[0]))
        elif isinstance(grid, Image):
            size = (int(grid.shape[1]), int(grid.shape[0]))
        else:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"grid is 'fixed', 'working' or an image of the section's; got {grid!r}",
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
            if grid == "fixed":
                pil_image = render_slice(workspace, record, long_edge=FIT_LONG_EDGE, look=look)
            elif grid == "working" and images is None:
                pil_image = PIL.Image.fromarray(image_plane(workspace, record, names[0]))
            else:
                oriented = isinstance(grid, Image) and self._is_oriented(grid)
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
    ) -> Image:
        """Read section pixels: an :class:`~langslice.core.geometry.image.Image` whose ``array``
        is RGB ``uint8`` (never larger than the working source) and whose affine places its pixel
        centres ``[x, y]`` in the section's millimetres, as :meth:`image` is placed (a fixed image
        grid pixel ``spacing_mm`` apart); ``transform_points``, ``transform_from``,
        ``deformation_from`` and the masks take it as a grid of the section's.

        *image* names one section image (:attr:`image_names`; gray, three equal planes),
        or *images* names several raw channels drawn together in their colours; omitting
        both reads ``preprocessed`` (or, with *raw* True, the file as an image viewer
        shows it). *oriented* True (default) applies the section's quarter turn and flip;
        False returns pixels in the image file's own orientation (what
        ``ctx.writes.add_image`` takes).

        Give at most one size argument: *um_per_px* (physical pixel size in micrometres;
        a section with no known ``pixel_size_um`` reads at the fixed image grid's scale),
        *long_edge* (maximum long edge in pixels), or *level* (pixel size or ``low`` / ``medium`` /
        ``high`` / ``auto``). With none,
        *oriented* True uses the job's picture size and False the working copy's full
        size.
        """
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
                edge = max(1, round(max(self.fixed_size) * self.spacing_um / float(um_per_px)))
            else:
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
            edge = max(workspace.working_size(record.id)[0])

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
        array = np.asarray(rendered.convert("RGB")).copy()
        placed = section_grid(
            (int(array.shape[1]), int(array.shape[0])),
            self.fixed_size,
            int(record.rotation_deg),
            bool(record.flip),
            oriented=bool(oriented),
            spacing_mm=self.spacing_mm,
        )
        return placed.with_array(array)

    def _is_oriented(self, grid: Image) -> bool:
        """Whether *grid*, an image of the section's, holds its pixels turned and flipped as
        the section's orientation sets them."""
        record = self._record()
        width, height = int(grid.shape[1]), int(grid.shape[0])
        placed = section_grid(
            (width, height),
            self.fixed_size,
            int(record.rotation_deg),
            bool(record.flip),
            oriented=True,
            spacing_mm=self.spacing_mm,
        )
        return bool(np.allclose(placed.affine, grid.affine))

    def _to_fit(self, grid: Image) -> np.ndarray:
        """3x3: pixel centres ``[x, y, 1]`` of *grid* (an image of the section's) to fixed image
        grid pixel centres."""
        to_px = 1.0 / self.spacing_mm
        return np.diag([to_px, to_px, 1.0]) @ grid.affine

    def layer_refs(self) -> list[LayerRef]:
        """The layers the section shows now."""
        return list(self._record().layers)

    def transform_points(
        self,
        xy: Any,
        *,
        src: CoordinateSpace | str | Image,
        dst: CoordinateSpace | str | Image,
        registration: Registration | None = None,
    ) -> np.ndarray:
        """Points *xy* (``(..., 2)`` ``[x, y]`` pixels, or ``(..., 3)`` atlas micrometres
        for ``atlas_um``) transformed from coordinate space *src* to *dst*: the one route
        between every space of
        :class:`~langslice.core.geometry.coordinate_space.CoordinateSpace` and the pixels of
        any image of the section's (:meth:`raster`).

        Between a section space and the atlas the points go through the section's current
        registration, its deformation included, or through *registration* when given (at its
        candidate plane, if it has one). From the atlas back to the section a registration
        that holds a deformation is refused (``PRECONDITION``): its inverse is not worked
        out; the section's own registration is inverted, deformation and all. Points off
        the atlas volume come back NaN in ``atlas_um``; atlas points are projected onto
        the plane.
        """
        source, target = _frame_ref(src), _frame_ref(dst)
        points = np.asarray(xy, dtype=np.float64)
        width = 3 if source == CoordinateSpace.ATLAS_UM else 2
        if points.shape[-1:] != (width,):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"xy in {_frame_name(source)} is (..., {width}); got shape {points.shape}",
            )
        if source == target and not isinstance(source, Image):
            return points.copy()
        if not _is_atlas(source) and not _is_atlas(target):
            route = AffineTransform(self._grid(target).affine).inverse() @ AffineTransform(
                self._grid(source).affine
            )
            return route.transform_points(points)
        to_native, plane, volume = self._to_atlas(registration)
        if _is_atlas(source):
            native = points if source == CoordinateSpace.NATIVE else plane.physical_to_index(points)
        else:
            native = (to_native @ AffineTransform(self._grid(source).affine)).transform_points(
                points
            )
        if target == CoordinateSpace.NATIVE:
            return native
        if target == CoordinateSpace.ATLAS_UM:
            um = plane.index_to_physical(native)
            um[~volume.contains(um)] = np.nan
            return um
        back = self._inverse(to_native, registration)
        return (AffineTransform(self._grid(target).affine).inverse() @ back).transform_points(
            native
        )

    def _grid(self, frame: CoordinateSpace | Image) -> Image:
        from langslice.core.geometry.affine import turned
        from langslice.core.maps.section_maps import render_sizes

        if isinstance(frame, Image):
            return frame
        record = self._record()
        fixed_size = self.fixed_size
        step = self.spacing_mm
        if frame == CoordinateSpace.FIXED:
            return Image.grid((fixed_size[1], fixed_size[0]), np.diag([step, step, 1.0]))
        sizes = render_sizes(self._at.run.workspace, record.id)
        rotation = int(record.rotation_deg)
        if frame == CoordinateSpace.FILE:
            size = sizes.file_size
        elif frame == CoordinateSpace.WORKING:
            size = sizes.working_size
        else:
            size = turned(sizes.working_size, rotation)
        return section_grid(
            size,
            fixed_size,
            rotation,
            bool(record.flip),
            oriented=frame == CoordinateSpace.ORIENTED,
            spacing_mm=step,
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
        """The section's frame and its fixed image grid to native-plane transform, deformation
        included."""
        from langslice.job.refusal import PUT_BACK

        frame = self._frame()
        run = self._at.run
        try:
            warp = run.job.deformations.applied_record(run.state, self._record())
        except RefusedError as exc:
            raise RefusedError(
                RefusalCode.IO_ERROR, f"{self.id}: {exc.message or exc} {PUT_BACK}"
            ) from exc
        return frame, frame.to_native(warp)

    def _to_atlas(self, registration: Registration | None) -> tuple[Transform, Image, Image]:
        """The transform from section millimetres to the native plane, the plane in um, the grid."""
        from langslice.core.maps.section_maps import volume_grid
        from langslice.core.space import atlas_space_context

        if registration is None:
            frame, to_native = self._placed()
            return to_native, frame.plane, frame.volume
        to_px = 1.0 / self.spacing_mm
        to_fit = AffineTransform(np.diag([to_px, to_px, 1.0]))
        if registration.full_map is None:
            to_native: Transform = AffineTransform(
                np.vstack([registration.matrix, [0.0, 0.0, 1.0]])
            )
        else:
            native = np.asarray(registration.map, dtype=np.float64)
            grid = Image.grid(native.shape[:2], np.eye(3))
            to_native = DisplacementField(grid.with_array(native - grid.index_grid()))
        to_native = to_native @ to_fit
        planes = self.plane_of(registration)
        to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
        plane = Image.grid(planes.grid_shape, homogeneous(to_um[:, :2], to_um[:, 2]))
        context = atlas_space_context(self._at.run.workspace.atlas)
        return to_native, plane, volume_grid(context.shape, context.resolution_um)

    def _inverse(self, to_native: Transform, registration: Registration | None) -> Transform:
        """*to_native*'s inverse: ``PRECONDITION`` for a registration's deformation."""
        from langslice.job.refusal import PUT_BACK

        try:
            return to_native.inverse()
        except ValueError as exc:
            if registration is not None:
                raise RefusedError(
                    RefusalCode.PRECONDITION,
                    "a registration's displacement field is not inverted: carry the points from "
                    "the section to the atlas, or write it and map with the section's own",
                ) from exc
            raise RefusedError(RefusalCode.IO_ERROR, f"{self.id}: {exc} {PUT_BACK}") from exc

    @property
    def reach(self) -> Reach:
        """What the section's registrations read the job through."""
        return self._at

    def context(self) -> ToolContext:
        """The context the section was read through, as a tool's handler gets it."""
        from langslice.job.context import ToolContext

        return ToolContext(self._at.run, self._at.call.id)

    def plane_of(self, registration: Registration | None = None) -> AtlasPlanes:
        """The atlas plane the section lies on: its own, or *registration*'s
        candidate plane (or the position it gives) when it has one."""
        if registration is None or (
            registration.plane_mm is None and registration.at_angles is None
        ):
            return self.plane
        record = self._record()
        position = record.position_mm if registration.plane_mm is None else registration.plane_mm
        pitch, yaw = (
            (record.pitch_deg, record.yaw_deg)
            if registration.at_angles is None
            else registration.at_angles
        )
        return AtlasPlanes.at(
            self._at.run.workspace.atlas, self._at.run.state.plane, position, pitch, yaw
        )

    @property
    def fixed_to_moving(self) -> np.ndarray:
        """2x3: fixed image grid pixels ``[x, y, 1]`` to native atlas pixels under the section's
        written transform at its plane (the identity when it has none); its deformation is
        not in it.
        """
        frame = self._frame()
        return frame.placement.pixels_to_plane(frame.spacing_mm)[:2]

    @property
    def digest(self) -> str:
        """The digest of the section as it stands now (placement, images, damage marks,
        deformation): a registration made from what was read now (``transform_from(...,
        digest=)``, ``deformation_from(..., digest=)``) is refused by a write once the section
        has changed since."""
        from langslice.job.stale import section_inputs

        return section_inputs(self._at.run.state, self._record(), deformation=True)

    @plain_numbers
    def native_xy(
        self,
        matrix: Any = None,
        *,
        warp: str = "applied",
        stride: int = 1,
    ) -> np.ndarray:
        """``(H', W', 2)``: the native atlas pixel ``[x, y]`` of the section's plane under each
        (strided) fixed image grid pixel centre, the map ``deformation_from`` takes (at
        ``stride=1``) and what ``plane.sample(what, xy=...)`` takes to read the atlas on the
        section's grid.

        *matrix* is a candidate placement: the 2x3 (or 3x3) map from fixed image grid pixels to
        native
        pixels, the form ``transform_from`` takes and :attr:`Registration.matrix
        <langslice.job.registration.Registration.matrix>` gives. Without it, *warp* ``"applied"``
        (the
        default) is the section's registration, its deformation included; ``"linear"`` its
        linear placement alone (:attr:`fixed_to_moving`). *stride* takes every *stride*-th row and
        column (``>= 1``).
        """
        if warp not in ("applied", "linear"):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"warp is 'applied' or 'linear'; got {warp!r}"
            )
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"stride must be a positive integer; got {stride!r}"
            )
        width, height = self.fixed_size
        if matrix is None and warp == "applied" and self.deformation:
            step = self.spacing_mm
            grid = Image.grid((height, width), np.diag([step, step, 1.0]))
            index = grid.index_grid()[::stride, ::stride]
            points = self.transform(deformation=True).transform_points(
                grid.index_to_physical(index)
            )
            return Image.grid(self.plane.grid_shape, _plane_affine(self.plane)).physical_to_index(
                points
            )
        if matrix is None:
            to_native = self.fixed_to_moving
        else:
            to_native = np.asarray(matrix, dtype=np.float64)
            if to_native.shape not in ((2, 3), (3, 3)) or not np.isfinite(to_native).all():
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "matrix is the 2x3 map from fixed image grid pixels to native atlas pixels",
                )
        y, x = np.mgrid[0:height:stride, 0:width:stride].astype(np.float64)
        return np.stack(
            [
                to_native[0, 0] * x + to_native[0, 1] * y + to_native[0, 2],
                to_native[1, 0] * x + to_native[1, 1] * y + to_native[1, 2],
            ],
            axis=-1,
        )

    def to_atlas_um(self, xy: Any, *, grid: str = "file") -> np.ndarray:
        """Section points *xy* (``(N, 2)`` ``[x, y]`` pixels: of the image file as stored
        with *grid* ``file``, the ``section_px`` of layers; of the fixed image grid,
        :meth:`image`, with ``fixed``) in atlas micrometres, ``(N, 3)`` in the
        atlas's axis order, through the section's current registration, its deformation
        included; NaN outside the atlas volume.
        """
        return self._atlas_points(xy, grid)[0]

    def from_atlas_um(
        self,
        xyz_um: Any,
        *,
        grid: str = "file",
    ) -> np.ndarray:
        """Atlas points *xyz_um* (``(N, 3)`` micrometres, the atlas's axis order) as
        ``[x, y]`` pixels of the section (*grid* as :meth:`to_atlas_um`), each projected
        onto the section's atlas plane and carried back through its current registration,
        its deformation's inverse included. :meth:`plane_distance_um` says how far off the
        plane each point lies.
        """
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
        registration: Registration | None = None,
    ) -> list[Any]:
        """How much of each region's footprint on this section lies on its
        tissue (:func:`langslice.job.masks.region_coverage`: area mm2 and
        covered share per entry of *regions*, through the registration or
        *registration*; *tissue* the caller's tissue, a ``SectionMask`` or a
        fixed image grid array). A region with little tissue under it is either lost tissue
        (``mark_damage``) or a region the plane or fit placed wrong: look at the picture
        first."""
        from langslice.job.masks import region_coverage

        return list(region_coverage(self, regions, tissue=tissue, registration=registration))

    def pieces_deformation(
        self,
        moves: Sequence[tuple[Any, Any]],
        *,
        power: float = 2.0,
        soften_px: float = 1.0,
        note: str = "",
    ) -> Registration:
        """A deformation carrying each tissue piece by its own map, the ground
        between blended (:func:`langslice.job.masks.pieces_deformation`):
        *moves* pairs each piece (``SectionMask.pieces(section)`` or a
        fixed image grid array) with its fixed image grid to native map (a 2x3 matrix or an
        ``(H, W, 2)`` map). A registration, not written."""
        from langslice.job.masks import pieces_deformation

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
    def history(self) -> tuple[HistoryEntry, ...]:
        """The registrations written to the section, oldest first
        (:class:`~langslice.job.history.Registration`; ``held`` marks the
        one it holds). ``job.write([section.history[n]])`` puts one back."""
        from langslice.job.changing.registrations import listing

        return listing(self._at.run.job, self.id)

    def undo(self) -> WriteResult:
        """Put back the registration listed before the one the section holds in its
        :attr:`history`, as one write that touches no other section; refused ``NOT_FOUND``
        when it holds the first. The history lists each distinct registration once, in the
        order first written, so a section written back to an earlier registration steps
        from that one.
        """
        from langslice.job.history import previous

        entry = previous(self.history)
        if entry is None:
            raise RefusedError(
                RefusalCode.NOT_FOUND,
                f"{self.id} holds the first registration of its history: none is listed "
                "before it; job.write([section.history[n]]) puts any entry back",
            )
        return self.context().writes.write([entry])

    @plain_numbers
    def placed_at(self, position_mm: float, *, digest: str | None = None) -> Registration:
        """The section at *position_mm* (atlas millimetres along the slicing
        axis), as a registration: ``job.write`` moves it there (clamped into the
        atlas range and reported) and puts the stack in the order of the
        positions. *digest* is the section as an answer computed earlier read
        it (default: as it stands now)."""
        from langslice.job.registration import position_registration

        made = position_registration(self._at, self._record(), position_mm)
        return made if digest is None else replace(made, digest=str(digest))

    def _fit_grid_image(self) -> np.ndarray:
        from langslice.core.sections.renders import render_slice
        from langslice.core.stack.record_store import FIT_LONG_EDGE

        picture = render_slice(
            self._at.run.workspace,
            self._record(),
            long_edge=FIT_LONG_EDGE,
            look={"image": "preprocessed"},
        )
        if picture.size != self.fixed_size:
            picture = picture.resize(self.fixed_size, PIL.Image.Resampling.BILINEAR)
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
    ) -> Registration:
        """A first in-plane transform from the section's shape, as a registration not written:
        the section's centre on the centre of *regions* on the section's atlas plane (a
        ``RegionSet``, region names, or None for the whole brain), its size matched to
        theirs by spread, or held at *size* times its physical size when given
        (``search_depths``' ``scale``), and turned so the two shapes' long axes agree (the
        smaller of the two turns that do; none when either shape is near round, or *turn*
        is False). A start for Elastix or FireANTs' affine where the identity lies too far
        off, and for a piece of tissue placed on its own regions (``regions=["Cx:left"]``,
        *tissue* that piece). *tissue* is the tissue whose shape is matched (a
        ``SectionMask`` or a fixed image grid array); without it no tissue is cut and the shape is
        the preprocessed image's own, its brightness over its ground (inverted on a white
        slide). *position_mm* and *angles* match it to the atlas at that candidate plane
        instead of the section's own: the registration holds there (``registration.at``).
        """
        from langslice.job.masks import as_section_mask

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
        physical = self.spacing_um / float(np.sqrt(np.prod(plane.px_um)))
        factor = atlas.spread / tissue.spread if size is None else float(size) * physical
        angle = 0.0
        if turn and tissue.elongated and atlas.elongated:
            angle = float(np.angle(np.exp(2j * (atlas.angle - tissue.angle))) / 2.0)
        cos, sin = np.cos(angle), np.sin(angle)
        linear = factor * np.array([[cos, -sin], [sin, cos]])
        offset = atlas.centre - linear @ tissue.centre
        matrix = np.hstack([linear, offset[:, None]])
        return self.transform_from(
            matrix,
            note=note or "start from the tissue's shape",
            position_mm=position_mm,
            angles=angles,
        )

    @plain_numbers
    def adjusted(
        self,
        *,
        shift_mm: Sequence[float] = (0.0, 0.0),
        rotate_deg: float = 0.0,
        scale: float | Sequence[float] = 1.0,
        shear: float = 0.0,
        initial_transform: str | Registration = "current",
        note: str = "",
    ) -> Registration:
        """The section's in-plane transform moved by affine parameters in plain units, as a
        registration not written.

        *shift_mm* ``(x, y)`` moves the section right and down in millimetres of tissue,
        *rotate_deg* turns it counter-clockwise on screen, *scale* is one factor or
        ``(sx, sy)`` per axis and *shear* the slant ``decompose_affine`` reads (``0.1``
        shifts each row by a tenth of its distance below the centre); rotation, scale and
        shear are about the section's centre. *initial_transform* is what they move: ``"current"``
        (the written transform, the identity when there is none), ``"identity"`` (the
        parameters are the whole transform) or an unwritten registration holding a transform, so
        adjustments chain without writing. ``BAD_ARGUMENT`` for an initial transform that holds no
        transform, or a deformation.
        """
        from langslice.core.geometry.affine import (
            denormalized_affine,
            normalized_affine,
            physical_affine_matrix,
        )
        from langslice.job.registration import Registration as Made

        record = self._record()
        if isinstance(initial_transform, Made):
            held = initial_transform.transform
            if initial_transform.full_map is not None or held is None or held.params is None:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "initial_transform is a registration holding a transform; this one holds none",
                )
            base = [float(v) for v in held.params]
        elif initial_transform == "identity" or (
            initial_transform == "current" and record.transform is None
        ):
            base = list(IDENTITY_PARAMS)
        elif initial_transform == "current" and record.transform is not None:
            base = [float(v) for v in record.transform.params]
        else:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "initial_transform is 'current', 'identity' or a registration holding a transform; "
                f"got {initial_transform!r}",
            )
        scales = (float(scale), float(scale)) if isinstance(scale, (int, float)) else tuple(scale)
        shift = tuple(float(v) for v in shift_mm)
        if len(scales) != 2 or len(shift) != 2 or not all(np.isfinite([*scales, *shift])):
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "shift_mm and scale are (x, y) numbers")
        size = self.fixed_size
        moved_by = physical_affine_matrix(
            rotation_deg=float(rotate_deg),
            scale_x=scales[0],
            scale_y=scales[1],
            translate_x_mm=shift[0],
            translate_y_mm=shift[1],
            size=(int(size[0]), int(size[1])),
            um_per_px=self.spacing_um,
            shear=float(shear),
        )
        moved = np.vstack([moved_by, [0.0, 0.0, 1.0]]) @ np.vstack(
            [denormalized_affine(base, size), [0.0, 0.0, 1.0]]
        )
        return self.transform_from(params=normalized_affine(moved[:2], size), note=note)

    @property
    def slice_plane(self) -> SlicePlane:
        """The atlas plane the section is placed on now, as a ``SlicePlane``."""
        record = self._record()
        return SlicePlane(float(record.position_mm), float(record.pitch_deg), float(record.yaw_deg))

    @property
    def spacing_mm(self) -> float:
        """Millimetres of one fixed image grid pixel: the step of :meth:`image`."""
        return float(linear_frame(self._at, self._record(), IDENTITY_PARAMS).spacing_mm)

    def image(self, name: str = "preprocessed") -> Image:
        """The section image *name* (:attr:`image_names`) on its fixed image grid, grey levels
        0..255 as float32, as an :class:`~langslice.core.geometry.image.Image` in the
        section's millimetres (pixel ``(0, 0)``'s centre at the origin, :attr:`spacing_mm`
        apart): the fixed image of a registration. ``NOT_FOUND`` for a name the section
        lacks.
        """
        from langslice.core.stack import record_store

        record = self._record()
        try:
            picture, _identity = record_store.section_image(
                self._at.run.workspace, record, str(name), self.fixed_size
            )
        except ValueError as exc:
            raise RefusedError(RefusalCode.NOT_FOUND, str(exc)) from exc
        gray = np.asarray(picture.convert("L"), dtype=np.float32)
        step = self.spacing_mm
        return Image.from_spacing(gray, (step, step))

    def transform(
        self,
        plane: SlicePlane | None = None,
        *,
        initial_transform: Any = None,
        deformation: bool = False,
    ) -> Transform:
        """The section's placement as a transform from its millimetres (:meth:`image`'s
        points) to atlas micrometres: the initial transform of a registration. At *plane*
        (a :class:`~langslice.core.atlas.planes.SlicePlane`; the section's own by default)
        with its written in-plane transform (the identity before it has one), or
        *initial_transform*: a registration of the section holding a transform, or a 2x3 / 3x3
        map from fixed image grid pixels to native atlas pixels. *deformation* adds the
        deformation the section holds (its own plane only). ``PRECONDITION`` when the section
        cannot be placed there.
        """
        from langslice.job.registration import Registration, placement_matrix

        record = self._record()
        here = self.slice_plane if plane is None else plane
        own = here == self.slice_plane
        to_fit = AffineTransform(np.diag([1.0 / self.spacing_mm, 1.0 / self.spacing_mm, 1.0]))
        to_um = AffineTransform(_plane_affine(self._planes(here)))
        if deformation:
            if not own or initial_transform is not None:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "a deformation holds at the section's own plane and placement",
                )
            _frame, to_native = self._placed()
            return to_um @ to_native
        if initial_transform is None:
            held = record.transform
            params = list(IDENTITY_PARAMS) if held is None else [float(v) for v in held.params]
        else:
            registration = (
                initial_transform
                if isinstance(initial_transform, Registration)
                else self.transform_from(initial_transform)
            )
            if registration.id != self.id or registration.transform is None:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"initial_transform is a registration of {self.id} holding a transform",
                )
            params = [float(v) for v in registration.transform.params]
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

    def registration_from(
        self,
        result: RegistrationResult | Transform,
        plane: SlicePlane | None = None,
        *,
        note: str = "",
        record: Mapping[str, Any] | None = None,
        digest: str | None = None,
        taper: Any = None,
    ) -> Registration:
        """A registration's *result* (its transform from the section's millimetres to
        atlas micrometres at *plane*, the section's own by default), or such a ``Transform``
        of your own (recorded as method ``script``), as a registration for the
        section, not written: an affine as the in-plane transform, anything else as the
        deformation over the section's fixed image grid, held at *plane* when one is given
        (:meth:`Registration.at`). Its record keeps the method, its version, runtime and
        parameters, and *record* (what the caller wants kept of how it ran). *digest* is
        the section's as the registration read it (now by default). *taper* (a
        ``SectionMask`` of the section or fixed image grid weights, ``SectionMask.taper``) weighs
        the deformation the method added over its initial transform: 1 keeps it, 0 keeps
        the transform before it (an affine ``LDDMMRegistration(refit_affine=True)`` refitted
        stays; ``BAD_ARGUMENT`` for an affine result).
        """
        from langslice.core.geometry.registration import RegistrationResult, collapsed
        from langslice.job.registration import map_registration, matrix_registration

        if isinstance(result, Transform):
            result = RegistrationResult(result, method=SCRIPT_METHOD)
        elif not isinstance(result, RegistrationResult):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "result is a RegistrationResult (method.register's) or a Transform from the "
                f"section's millimetres to atlas micrometres; got {type(result).__name__}",
            )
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
        text = " ".join([note or f"{result.method}", *result.parameters.get("warnings", ())])
        step = self.spacing_mm
        affine = collapsed(result.transform)
        if affine is not None and taper is not None:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "a taper weighs a deformation")
        if affine is not None:
            to_index = AffineTransform(native.affine).inverse().matrix
            fit_matrix = to_index @ affine.matrix @ np.diag([step, step, 1.0])
            return matrix_registration(
                self._at,
                held,
                fit_matrix,
                note=text,
                digest=digest,
                position_mm=None if own else here.position_mm,
                angles=None if own else here.angles,
                fit={**kept, "parameters": dict(result.parameters)},
            )
        width, height = self.fixed_size
        fit = Image.grid((height, width), np.diag([step, step, 1.0]))
        points = _tapered(result.transform, fit, _taper_weights(taper, self))
        return map_registration(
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
        from_grid: str | Image = "fixed",
        note: str = "",
        images: Sequence[str] = (),
        digest: str | None = None,
        position_mm: float | None = None,
        angles: Sequence[float] | None = None,
    ) -> Registration:
        """A method's linear result as a registration for the section's in-plane transform, not
        written. With *position_mm* and/or *angles* ``(pitch_deg, yaw_deg)`` the *matrix*
        holds at that candidate plane (the registration is held there; write the plane with
        ``placed_at`` and ``job.write(..., angles=)``).

        *matrix* is the 2x3 (or 3x3) map from section pixels to native atlas pixels
        (``job.atlas.reslice(section.slice_plane, ...)``), the form registration engines
        return: the result is a refinement of the section's current placement exactly as an
        Elastix fit is. *from_grid* names the pixel grid *matrix* maps from: ``"fixed"`` (the
        fixed image grid, :meth:`image`, default) or an image of this section's (:meth:`raster`). Or
        give *params*, the six normalized numbers ``[a, b, tx, c, d, ty]`` on the section as
        its orientation sets it (what ``read_registration`` gives). *images* names the
        section images the method read, recorded with the transform so a later step can tell
        what the placement was fitted on. *digest* is the section's :attr:`digest` read before
        the answer was computed; without it the registration takes the section as it stands
        now. ``BAD_ARGUMENT`` for a degenerate map, an invalid *from_grid*, or both or
        neither of *matrix* and *params*.
        """
        from langslice.job.registration import matrix_registration, params_registration

        if (matrix is None) == (params is None):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "give matrix (2x3, fixed image grid px to native px) or params (six)",
            )
        record = self._record()
        if params is not None:
            if from_grid != "fixed":
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "from_grid applies to matrix, not params",
                )
            return params_registration(
                self._at, record, params, note=note, images=images, digest=digest
            )
        fit_matrix = matrix
        if from_grid != "fixed":
            if isinstance(from_grid, Image):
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
                fit_matrix = (m3 @ np.linalg.inv(self._to_fit(from_grid)))[:2]
            else:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"from_grid is 'fixed' or an image of the section's; got {from_grid!r}",
                )
        return matrix_registration(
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
        from_grid: str | Image = "fixed",
        note: str = "",
        meta: Mapping[str, Any] | None = None,
        weights: Any = None,
        provenance: Mapping[str, Any] | None = None,
        initial_transform: str = "linear",
        settings: Mapping[str, Any] | None = None,
        engine_settings: Mapping[str, Any] | None = None,
        engine_version: str = "",
        digest: str | None = None,
        position_mm: float | None = None,
        angles: Sequence[float] | None = None,
        unfold: bool = False,
    ) -> Registration:
        """A method's deformable result as a registration for the section's deformation, not
        written.

        *native_xy* is a float ``(H, W, 2)`` array giving, for each pixel centre ``(x, y)``
        of its grid, the native atlas pixel ``(x, y)``
        (``job.atlas.reslice(section.slice_plane, ...)``) it corresponds to: the whole map,
        linear placement and deformation composed (:meth:`native_xy` is the section as it
        stands). *from_grid* names the grid *native_xy* is defined on: ``"fixed"`` (default),
        an image of this section's (:meth:`raster`), or ``"oriented"`` (any oriented grid
        covering the full section, resampled to the fixed image grid by pixel-centre scaling). It is
        stored as every deformation is, the residual over the section's current linear
        placement, with an inverse LangSlice computes. *initial_transform* ``linear`` (the map was
        made from the linear placement) replaces whatever deformation the section holds;
        ``current`` (made on top of the deformation the section holds, as read through
        :meth:`native_xy`) makes that deformation its record's parent, keeps its steps
        before this one as a native fit chains, and is written only while the section still
        holds it (``STALE_INPUT``); ``BAD_ARGUMENT`` when it holds none. *settings* (the
        call's settings, by the tool's names) are the step's, which ``status`` and the
        registration list show; *engine_settings* (what the engine ran at, in its own units)
        and *engine_version* go to the record's ``engine``. *note* and *meta* (JSON values)
        are kept with it. *weights*: the weighting the engine estimated for itself, a float
        ``(H, W)`` array in [0, 1] (resampled to the fixed image grid when it matches *native_xy*'s
        shape); None when it estimated none. *provenance*: JSON values added to the record's
        provenance (the ``inputs`` and ``estimated`` blocks of a fit). *digest* is the
        section's :attr:`digest` as the map's computation read it; without it the registration
        takes the section as it stands now.

        With *position_mm* and/or *angles* ``(pitch_deg, yaw_deg)`` the map is on that
        candidate plane (its native atlas pixels are that plane's, the section's in-plane
        transform kept, *initial_transform* ``linear``): the registration holds there and moves the
        section to *position_mm* when written; the stack's angles are written with
        ``job.write(..., angles=)``, and the deformation is written only if the section
        then sits at that plane (``STALE_INPUT`` otherwise). ``BAD_ARGUMENT`` for an array
        of another shape, not float or not finite; ``PRECONDITION`` for a section without a
        position or a transform.
        *unfold* smooths a folding map (a Jacobian determinant of 0 or less) around its folds
        only, its residual over the section's linear placement blended toward its smoothed self
        with widening Gaussians until every pixel's Jacobian determinant is at least 5% of the
        median (:func:`~langslice.core.geometry.unfolding.unfold`); without it a folding map is
        kept as it is, its folds in the record's diagnostics.
        """
        from langslice.job.registration import map_registration

        record = self._record()
        mapped_xy = native_xy
        mapped_weights = weights
        if from_grid != "fixed":
            mapped_xy, mapped_weights = self._resample_to_fit(record, native_xy, weights, from_grid)
        if unfold:
            from langslice.core.geometry.unfolding import unfold as unfold_points

            held = np.asarray(mapped_xy, dtype=np.float64)
            if held.ndim == 3 and held.shape[-1] == 2 and np.all(np.isfinite(held)):
                height, width = held.shape[:2]
                xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height))
                grid = np.stack([xs, ys, np.ones_like(xs)], axis=-1)
                mapped_xy, _sigma = unfold_points(held, grid @ np.asarray(self.fixed_to_moving).T)
        return map_registration(
            self._at,
            record,
            mapped_xy,
            note=note,
            meta=meta,
            weights=mapped_weights,
            provenance=provenance,
            start=initial_transform,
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
        from_grid: str | Image,
    ) -> tuple[np.ndarray, Any]:
        import cv2

        from langslice.core.geometry.affine import pixel_center_map

        if not isinstance(from_grid, Image) and from_grid != "oriented":
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"from_grid is 'fixed', 'oriented' or an image of the section's; got {from_grid!r}",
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
        if isinstance(from_grid, Image):
            expected = (int(from_grid.shape[0]), int(from_grid.shape[1]))
            if (rh, rw) != expected:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"native_xy shape {(rh, rw)} does not match from_grid image shape {expected}",
                )
            fit_to_src = np.linalg.inv(self._to_fit(from_grid))
        else:
            fit_to_src = pixel_center_map(self.fixed_size, (rw, rh))
        fit_w, fit_h = self.fixed_size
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
        registration: Registration | None = None,
        *,
        resolution: int | None = None,
        space: str = "atlas",
        acronyms: bool = False,
        regions: Any = None,
        **look: Any,
    ) -> Picture:
        """The section with the atlas borders on it, as it stands, or with *registration*
        applied and not written: its position or candidate plane, its transform, or its
        deformation on the section's current placement. *resolution* is the picture's long
        edge (None: the job's level).

        *space* ``atlas`` (the default) is the overlay ``look`` draws: the section carried
        onto the atlas plane, with every option ``look`` takes in *look* (``images``,
        ``atlas_layers``, ``atlas_opacity``, ``warp="none"`` for the linear placement
        alone, ``zoom``, ``highlight``, ``region_only``, ``layers``, ``depth``). *space*
        ``section`` draws the section's own pixels, never resampled, with the borders its
        registration puts on them (``image`` or ``images`` pick what is drawn, ``depth``
        how fine the regions are). *acronyms* writes each region's name in it; *regions*
        (a ``RegionSet`` or names) names and borders those regions only. Nothing is saved
        or written here: a tool returns the picture, ``job.pictures.show`` saves it at
        once (saying in a caption band that a registration is not written), and
        ``job.pictures.sheet`` tiles several candidates into one first.
        """
        from langslice.job.pictures import (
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
                registration,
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
        picture = overlay_picture(self._at, self.id, registration, resolution, look)
        if not acronyms and regions is None:
            return picture
        return Pictures(self._at).labelled(
            picture, regions=regions, depth=look.get("depth"), borders=regions is not None
        )


def section_of(reach: Reach, record: SectionRecord) -> Section:
    """*record* as the :class:`Section` a caller gets."""
    from langslice.core.maps.section_maps import render_sizes

    run = reach.run
    workspace = run.workspace
    size = render_sizes(workspace, record.id).file_size
    pixel_size, source = workspace.calibration(record.id)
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
        affine=None if record.transform is None else record.transform.model_copy(deep=True),
        deformation=None
        if record.deformation is None
        else record.deformation.model_copy(deep=True),
        damaged_regions=tuple(record.damaged_regions),
        damage_note=record.damage_note,
        layers=tuple(ref.name for ref in record.layers),
        _at=reach,
    )


def _taper_weights(taper: Any, section: Section) -> np.ndarray | None:
    from langslice.job.masks import as_section_mask

    if taper is None:
        return None
    return np.asarray(as_section_mask(taper, section).weights, dtype=np.float64)


def _tapered(transform: Transform, fit: Image, weights: np.ndarray | None) -> np.ndarray:
    """*transform* of every pixel of *fit*; with *weights*, its first step scaled by them."""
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
    to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
    return homogeneous(to_um[:, :2], to_um[:, 2])


def _bilinear_extended(values: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """*values* read at *x*, *y*: bilinear inside the grid, linear past its edge."""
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


def _grid_name(grid: object) -> CoordinateSpace:
    """*grid*, ``file`` or ``fixed``, as its coordinate space; ``BAD_ARGUMENT`` otherwise."""
    if grid not in GRIDS:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"grid is one of {list(GRIDS)}; got {grid!r}")
    return CoordinateSpace(str(grid))


def _point_rows(value: Any, width: int, name: str) -> np.ndarray:
    """*value* as ``(N, width)`` finite points (one may be 1-D); ``BAD_ARGUMENT`` otherwise."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != width or not np.isfinite(array).all():
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"{name} is N x {width} finite numbers.")
    return array


def _frame_ref(value: object) -> CoordinateSpace | Image:
    if isinstance(value, Image):
        return value
    try:
        return CoordinateSpace(str(value))
    except ValueError:
        names = ", ".join(frame.value for frame in CoordinateSpace)
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"a coordinate space is one of {names} or an image of the section's; got {value!r}",
        ) from None


def _frame_name(frame: CoordinateSpace | Image) -> str:
    return "an image's pixels" if isinstance(frame, Image) else frame.value


def _is_atlas(frame: CoordinateSpace | Image) -> bool:
    return not isinstance(frame, Image) and frame in ATLAS_SPACES
