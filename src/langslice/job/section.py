"""One section of the job (``job.section(name)``): what the job holds of it, its images, its
fixed image grid and its points in the atlas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.affine import IDENTITY_PARAMS, affine_grid
from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.core.maps.section_maps import render_sizes, section_grid
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusedError
from langslice.core.sections.cells import DENSITY
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import unknown_sections

if TYPE_CHECKING:
    from langslice.core.geometry.registration import RegistrationResult
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.pictures.picture import Picture
    from langslice.core.sections.native import Region
    from langslice.core.stack.affine import StoredAffine
    from langslice.core.stack.deformation import DeformationRef
    from langslice.job.registration import Registration
    from langslice.job.run import Run

Space = Literal["file", "fixed", "native", "atlas_um"]
"""A section's coordinate spaces: the image file's pixels, the fixed image grid (the section
turned and flipped as its orientation sets it, at the size the fits run at), the native atlas
plane's pixels and atlas micrometres."""

SPACES: tuple[Space, ...] = ("file", "fixed", "native", "atlas_um")


class Records:
    """Finds the job's sections by filename, for every part of a context."""

    def __init__(self, run: Run) -> None:
        self._run = run

    def fresh(self) -> None:
        """A script's read first picks up what another writer saved."""
        self._run.job.sync()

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
    """*record*'s linear frame at its written transform (the identity before it has one), or
    with the six numbers *params*, at its own plane or the candidate *position_mm* and
    *angles*. Refused when it cannot be placed there."""
    from langslice.core.maps.section_maps import section_frame
    from langslice.core.stack.affine import StoredAffine

    update: dict[str, Any] = {"deformation": None}
    if params is not None:
        update["transform"] = StoredAffine(params=tuple(float(v) for v in params))
    if position_mm is not None:
        update["position_mm"] = float(position_mm)
    if angles is not None:
        update["angles"] = (float(angles[0]), float(angles[1]))
    try:
        return section_frame(reach.run.state, reach.run.workspace, record.model_copy(update=update))
    except ValueError as exc:
        raise RefusedError(f"{record.id}: {exc}") from exc


@dataclass(frozen=True)
class Reach:
    """How a :class:`Section` reaches the job: its run and records."""

    run: Run
    records: Records

    def section(self, name: object) -> Section:
        """The section named *name* as it stands now (refused for a name the job lacks)."""
        return Section(self, self.records.get(name).id)


class Section:
    """One section of the job (``job.section(name)``, ``job.sections``). Every attribute reads
    the section as it stands when it is read. A result for the section is a registration
    (:meth:`placed_at`, :meth:`transform_from`, :meth:`deformation_from`,
    :meth:`registration_from`), which ``job.write([registration])`` writes; :meth:`overlay`
    draws the section as it stands or with a registration."""

    def __init__(self, reach: Reach, name: str) -> None:
        self._at = reach
        self.id = name

    def __repr__(self) -> str:
        record = self._record()
        width, height = self.file_size
        size = "no pixel size" if self.pixel_size_um is None else f"{self.pixel_size_um:g} um/px"
        held = record.transform
        placed = "no transform" if held is None else f"{held.kind} transform"
        warped = "no deformation" if record.deformation is None else "deformed"
        marks = f", damage {list(record.damaged_regions)}" if record.damaged_regions else ""
        pitch, yaw = record.angles
        return (
            f"Section({self.id}: #{self.index}, {width} x {height} px, {size}; "
            f"{record.position_mm} mm pitch {pitch:g} yaw {yaw:g}; "
            f"turned {record.rotation_deg}{' flipped' if record.flip else ''}; "
            f"{placed}, {warped}{marks})"
        )

    def _record(self) -> SectionRecord:
        return self._at.records.get(self.id)

    @property
    def name(self) -> str:
        """The section's filename, its :attr:`id`."""
        return self.id

    @property
    def index(self) -> int:
        """Its place in the stack's order, from 0."""
        return int(self._record().index_corrected)

    @property
    def file_size(self) -> tuple[int, int]:
        """The image file's full-resolution ``(width, height)`` in pixels (a slide section's
        scene's, read with :meth:`read_region`)."""
        width, height = render_sizes(self._at.run.workspace, self.id).file_size
        return int(width), int(height)

    @property
    def pixel_size_um(self) -> float | None:
        """Micrometres per file pixel; None when the job knows none."""
        return self._at.run.workspace.calibration(self.id)[0]

    @property
    def pixel_size_source(self) -> str:
        """``host`` (given when the job was made), ``file`` (the file's own tags) or empty."""
        return self._at.run.workspace.calibration(self.id)[1]

    @property
    def position_mm(self) -> float:
        """Atlas millimetres along the slicing axis."""
        return self._record().position_mm

    @property
    def angles(self) -> tuple[float, float]:
        """The cutting angles ``(pitch_deg, yaw_deg)``."""
        return self._record().angles

    @property
    def flip(self) -> bool:
        """Mirrored left-right before :attr:`rotation_deg` turns it."""
        return bool(self._record().flip)

    @property
    def rotation_deg(self) -> int:
        """Turned 0, 90, 180 or 270 degrees."""
        return int(self._record().rotation_deg)

    @property
    def affine(self) -> StoredAffine | None:
        """The in-plane transform as stored (``kind``, ``params``, ``physical``, ``note``...);
        None before it has one."""
        held = self._record().transform
        return None if held is None else held.model_copy(deep=True)

    @property
    def deformation(self) -> DeformationRef | None:
        """The applied deformation as stored (``key``, ``steps``...); None without one."""
        held = self._record().deformation
        return None if held is None else held.model_copy(deep=True)

    @property
    def damaged_regions(self) -> tuple[str, ...]:
        """The atlas regions ``mark_damage`` marked as lost."""
        return tuple(self._record().damaged_regions)

    @property
    def damage_note(self) -> str:
        """The note ``mark_damage`` kept."""
        return self._record().damage_note

    @property
    def reach(self) -> Reach:
        """What the section's registrations read the job through."""
        return self._at

    @property
    def plane(self) -> AtlasPlanes:
        """The atlas plane the section is placed on now."""
        return self._planes(self.slice_plane)

    @property
    def slice_plane(self) -> SlicePlane:
        """The atlas plane the section is placed on now, as a ``SlicePlane``."""
        record = self._record()
        return SlicePlane(float(record.position_mm), float(record.pitch_deg), float(record.yaw_deg))

    def plane_of(self, registration: Registration | None = None) -> AtlasPlanes:
        """The atlas plane the section lies on: its own, or *registration*'s candidate plane."""
        if registration is None or (registration.position_mm, registration.angles) == (None, None):
            return self.plane
        record = self._record()
        at = record.position_mm if registration.position_mm is None else registration.position_mm
        pitch, yaw = record.angles if registration.angles is None else registration.angles
        return self._planes(SlicePlane(float(at), float(pitch), float(yaw)))

    def _planes(self, plane: SlicePlane) -> AtlasPlanes:
        return plane.on(self._at.run.workspace.atlas, self._at.run.state.plane)

    @property
    def channels(self) -> tuple[str, ...]:
        """The names of the section's raw channels, in file order."""
        names, _planes = self._at.run.workspace.section_channels(self.id)
        return tuple(str(name) for name in names)

    @property
    def image_names(self) -> tuple[str, ...]:
        """Every section image a fit or a picture reads by name: the raw channels and
        ``preprocessed``."""
        from langslice.core.sections.images import image_names

        return tuple(image_names(self._at.run.workspace, self._record()))

    @property
    def fixed_size(self) -> tuple[int, int]:
        """``(width, height)`` of the fixed image grid (:meth:`image`)."""
        from langslice.core.sections.renders import render_slice
        from langslice.core.stack.record_store import FIT_LONG_EDGE

        width, height = render_slice(
            self._at.run.workspace, self._record(), long_edge=FIT_LONG_EDGE
        ).size
        return int(width), int(height)

    @property
    def spacing_mm(self) -> float:
        """Millimetres of one fixed image grid pixel: the step of :meth:`image`."""
        return float(linear_frame(self._at, self._record(), IDENTITY_PARAMS).spacing_mm)

    @property
    def fixed_to_moving(self) -> np.ndarray:
        """2x3: fixed image grid pixels ``[x, y, 1]`` to native atlas pixels under the written
        transform (the identity when there is none); the deformation is not in it."""
        frame = self._frame()
        return frame.placement.pixels_to_plane(frame.spacing_mm)[:2]

    @property
    def digest(self) -> str:
        """The section's inputs as they stand now (placement, damage): a write refuses a
        registration made with an older digest."""
        from langslice.job.registration import inputs_digest

        return inputs_digest(self._at.run.state, self._record())

    def image(self, name: str = "preprocessed") -> Image:
        """The section image *name* (:attr:`image_names`) on the fixed image grid, grey 0..255
        float32, in the section's millimetres (pixel ``(0, 0)`` at the origin, :attr:`spacing_mm`
        apart): the fixed image of a registration."""
        from langslice.core.stack import record_store

        try:
            picture = record_store.section_image(
                self._at.run.workspace, self._record(), str(name), self.fixed_size
            )
        except ValueError as exc:
            raise RefusedError(str(exc)) from exc
        step = self.spacing_mm
        return Image.from_spacing(np.asarray(picture.convert("L"), np.float32), (step, step))

    def read_region(self, box: Sequence[int], *, step: int = 1) -> Region:
        """The file's own pixels in *box* ``(x0, y0, x1, y1)`` of :attr:`file_size`, in its sample
        type, one per about *step* file pixels: ``pages`` holds ``(rows, cols, 3)`` for colour or
        one ``(rows, cols)`` per channel (``origin``, ``stride``, ``downsample`` say where they
        sit). A slide section is read from its slide; refused when the slide is gone."""
        from langslice.core.sections.native import section_region

        corners = [int(value) for value in box if isinstance(value, (int, np.integer))]
        if len(corners) != 4 or len(list(box)) != 4:
            raise RefusedError(f"box is four whole numbers (x0, y0, x1, y1); got {box!r}")
        width, height = self.file_size
        x0, y0, x1, y1 = corners
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise RefusedError(
                f"box {tuple(corners)} is not inside the {width} x {height} px file "
                "with x0 < x1 and y0 < y1"
            )
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise RefusedError(f"step must be a positive integer; got {step!r}")
        return section_region(self._at.run.workspace, self.id, (x0, y0, x1, y1), step)

    @plain_numbers
    def raster(
        self,
        image: str | None = None,
        *,
        um_per_px: float | None = None,
        long_edge: int | None = None,
        images: Sequence[str] | None = None,
    ) -> Image:
        """The section's pixels as RGB ``uint8`` (never larger than the working copy), placed in
        its millimetres as :meth:`image` is: one section image *image*, raw channels *images*
        drawn in their colours, or ``preprocessed``. At most one size: *um_per_px* or
        *long_edge* (default: the picture size, ``DEFAULT_EDGE_PX``)."""
        from langslice.core.pictures.requests import DEFAULT_EDGE_PX
        from langslice.core.sections.images import Channels, OneImage, SectionLook, kind_of
        from langslice.core.sections.renders import render_slice

        record = self._record()
        workspace = self._at.run.workspace
        if image is not None and images is not None:
            raise RefusedError("give image or images, not both")
        if long_edge is not None and um_per_px is not None:
            raise RefusedError("give long_edge or um_per_px, not both")
        if um_per_px is not None:
            if isinstance(um_per_px, bool) or not np.isfinite(um_per_px) or um_per_px <= 0:
                raise RefusedError(f"um_per_px must be a positive finite number; got {um_per_px!r}")
            pixel_size = self.pixel_size_um
            if pixel_size is None:
                across_um = max(self.fixed_size) * self.spacing_mm * 1000.0
            else:
                across_um = max(self.file_size) * pixel_size
            edge = max(1, round(across_um / float(um_per_px)))
        elif long_edge is not None:
            if isinstance(long_edge, bool) or not isinstance(long_edge, int) or long_edge < 1:
                raise RefusedError(f"long_edge must be a positive integer; got {long_edge!r}")
            edge = long_edge
        else:
            edge = DEFAULT_EDGE_PX
        names = [str(image)] if image is not None else [str(name) for name in images or ()]
        known = self.image_names
        unknown = [name for name in names if name not in known]
        if unknown:
            raise RefusedError(
                f"{record.id} has no section image {', '.join(map(repr, unknown))}; "
                f"its images: {', '.join(known)}",
            )
        look: SectionLook = OneImage(names[0]) if len(names) == 1 else OneImage()
        if len(names) > 1:
            if any(kind_of(workspace, record, name) != "raw" for name in names):
                raise RefusedError("several images are drawn together only when all are raw")
            look = Channels(tuple(names))
        try:
            rendered = render_slice(workspace, record, long_edge=edge, look=look)
        except ValueError as exc:
            raise RefusedError(str(exc)) from exc
        array = np.asarray(rendered.convert("RGB")).copy()
        placed = section_grid(
            (int(array.shape[1]), int(array.shape[0])),
            self.fixed_size,
            int(record.rotation_deg),
            bool(record.flip),
            space="oriented",
            spacing_mm=self.spacing_mm,
        )
        return placed.with_array(array)

    def cell_density(self, channel: str, *, kernel_um: float = DENSITY.blur_um) -> Image:
        """The density of the job's cell channel *channel* (``inputs.cells``) on the fixed image
        grid, placed as :meth:`image` is: each cell a Gaussian of *kernel_um*, the sum scaled to
        0..255 at its top percentile, float32; a fit's fixed image."""
        from langslice.core.sections.cells import cell_plane
        from langslice.job.given_images import fixed_on_grid

        if isinstance(kernel_um, bool) or not np.isfinite(kernel_um) or kernel_um <= 0:
            raise RefusedError(f"kernel_um is a positive number of micrometres; got {kernel_um!r}")
        run = self._at.run
        ids = [section.id for section in run.state.slices]
        try:
            plane = cell_plane(run.workspace, str(channel), self.id, ids, float(kernel_um))
        except ValueError as exc:
            raise RefusedError(str(exc)) from exc
        except (OSError, KeyError) as exc:
            raise RefusedError(f"{self.id}: {exc}") from exc
        working = section_grid(
            render_sizes(run.workspace, self.id).working_size,
            self.fixed_size,
            self.rotation_deg,
            self.flip,
            space="stored",
            spacing_mm=self.spacing_mm,
        )
        fixed = fixed_on_grid(working.with_array(plane.astype(np.float32)), self)
        return fixed.with_array(np.asarray(fixed.array, dtype=np.float32))

    def transform_points(
        self,
        xy: Any,
        *,
        src: Space | Image,
        dst: Space | Image,
        registration: Registration | None = None,
    ) -> np.ndarray:
        """Points *xy* (``(..., 2)`` ``[x, y]`` pixels, ``(..., 3)`` for ``atlas_um``) from *src*
        to *dst*, a :data:`Space` or the pixels of an image of the section's (:meth:`raster`).
        Through the section's registration, deformation included, or *registration* (at its
        candidate plane); a registration's displacement field is not inverted. Points off the
        atlas come back NaN in ``atlas_um``; atlas points are projected onto the plane."""
        _checked_space(src)
        _checked_space(dst)
        points = np.asarray(xy, dtype=np.float64)
        width = 3 if _named(src) == "atlas_um" else 2
        if points.shape[-1:] != (width,):
            name = "an image's pixels" if isinstance(src, Image) else src
            raise RefusedError(f"xy in {name} is (..., {width}); got shape {points.shape}")
        if isinstance(src, str) and src == dst:
            return points.copy()
        if not _is_atlas(src) and not _is_atlas(dst):
            route = AffineTransform(self._grid(dst).affine).inverse() @ AffineTransform(
                self._grid(src).affine
            )
            return route.transform_points(points)
        to_native, plane, volume = self._to_atlas(registration)
        if _named(src) == "native":
            native = points
        elif _named(src) == "atlas_um":
            native = plane.physical_to_index(points)
        else:
            native = (to_native @ AffineTransform(self._grid(src).affine)).transform_points(points)
        if _named(dst) == "native":
            return native
        if _named(dst) == "atlas_um":
            um = plane.index_to_physical(native)
            um[~volume.contains(um)] = np.nan
            return um
        back = self._inverse(to_native, registration)
        to_dst = AffineTransform(self._grid(dst).affine).inverse()
        return (to_dst @ back).transform_points(native)

    def _grid(self, space: Space | Image) -> Image:
        if isinstance(space, Image):
            return space
        width, height = self.fixed_size
        step = self.spacing_mm
        if space == "fixed":
            return Image.grid((height, width), np.diag([step, step, 1.0]))
        return section_grid(
            self.file_size,
            (width, height),
            self.rotation_deg,
            self.flip,
            space="stored",
            spacing_mm=step,
        )

    def _frame(self) -> SectionFrame:
        """The section's linear frame; refused while it has none."""
        from langslice.core.maps.section_maps import placement_problem, section_frame

        record = self._record()
        state = self._at.run.state
        problem = placement_problem(state, record)
        if problem is not None:
            raise RefusedError(f"{record.id}: {problem}")
        return section_frame(state, self._at.run.workspace, record)

    def _placed(self) -> Transform:
        """Section millimetres to native-plane pixels, the deformation included."""
        from langslice.core.stack.record_store import PUT_BACK

        frame = self._frame()
        run = self._at.run
        try:
            warp = run.job.deformations.applied_record(run.state, self._record())
        except RefusedError as exc:
            raise RefusedError(f"{self.id}: {exc.message or exc} {PUT_BACK}") from exc
        return frame.to_native(warp)

    def _to_atlas(self, registration: Registration | None) -> tuple[Transform, Image, Image]:
        """Section millimetres to the native plane, the plane in um, and the atlas volume."""
        from langslice.core.maps.section_maps import volume_grid
        from langslice.core.space import atlas_space_context

        if registration is None:
            to_native = self._placed()
        else:
            to_px = 1.0 / self.spacing_mm
            to_fit = AffineTransform(np.diag([to_px, to_px, 1.0]))
            if registration.kind == "field":
                native = np.asarray(registration.map, dtype=np.float64)
                grid = Image.grid(native.shape[:2], np.eye(3))
                moved: Transform = DisplacementField(grid.with_array(native - grid.index_grid()))
            else:
                moved = AffineTransform(np.vstack([registration.matrix, [0.0, 0.0, 1.0]]))
            to_native = moved @ to_fit
        planes = self.plane_of(registration)
        plane = Image.grid(planes.grid_shape, _plane_affine(planes))
        context = atlas_space_context(self._at.run.workspace.atlas)
        return to_native, plane, volume_grid(context.shape, context.resolution_um)

    def _inverse(self, to_native: Transform, registration: Registration | None) -> Transform:
        from langslice.core.stack.record_store import PUT_BACK

        try:
            return to_native.inverse()
        except ValueError as exc:
            if registration is not None:
                raise RefusedError(
                    "a registration's displacement field is not inverted: carry the points from "
                    "the section to the atlas, or write it and map with the section's own",
                ) from exc
            raise RefusedError(f"{self.id}: {exc} {PUT_BACK}") from exc

    @plain_numbers
    def native_xy(
        self,
        matrix: Any = None,
        *,
        warp: Literal["applied", "linear"] = "applied",
        stride: int = 1,
    ) -> np.ndarray:
        """``(H', W', 2)``: the native atlas pixel ``[x, y]`` under each (*stride*-th) fixed image
        grid pixel centre, the map ``deformation_from`` takes. *matrix* is a candidate 2x3
        placement (a registration's ``matrix``); without it *warp* ``applied`` is the section's
        registration, deformation included, and ``linear`` its :attr:`fixed_to_moving`."""
        if warp not in ("applied", "linear"):
            raise RefusedError(f"warp is 'applied' or 'linear'; got {warp!r}")
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise RefusedError(f"stride must be a positive integer; got {stride!r}")
        width, height = self.fixed_size
        if matrix is None and warp == "applied" and self._record().deformation:
            step = self.spacing_mm
            grid = Image.grid((height, width), np.diag([step, step, 1.0]))
            points = grid.index_to_physical(grid.index_grid()[::stride, ::stride])
            in_um = self.transform(deformation=True).transform_points(points)
            plane = self.plane
            return Image.grid(plane.grid_shape, _plane_affine(plane)).physical_to_index(in_um)
        if matrix is None:
            return affine_grid(self.fixed_to_moving, (width, height), stride)
        to_native = np.asarray(matrix, dtype=np.float64)
        if to_native.shape not in ((2, 3), (3, 3)) or not np.isfinite(to_native).all():
            raise RefusedError(
                "matrix is the 2x3 map from fixed image grid pixels to native atlas pixels",
            )
        return affine_grid(to_native, (width, height), stride)

    def transform(
        self,
        plane: SlicePlane | None = None,
        *,
        initial_transform: Any = None,
        deformation: bool = False,
    ) -> Transform:
        """The section's placement from its millimetres to atlas micrometres, the initial
        transform of a registration: at *plane* (its own by default) with its written transform,
        or *initial_transform* (an affine registration of the section, or a 2x3 / 3x3 matrix of
        fixed image grid to native pixels). *deformation* adds the one it holds (own plane)."""
        from langslice.job.registration import REGISTRATIONS, AffineFit, placement_matrix

        record = self._record()
        here = self.slice_plane if plane is None else plane
        own = here == self.slice_plane
        to_um = AffineTransform(_plane_affine(self._planes(here)))
        if deformation:
            if not own or initial_transform is not None:
                raise RefusedError("a deformation holds at the section's own plane and placement")
            return to_um @ self._placed()
        if initial_transform is None:
            held = record.transform
            params = list(IDENTITY_PARAMS) if held is None else [float(v) for v in held.params]
        else:
            registration = (
                initial_transform
                if isinstance(initial_transform, REGISTRATIONS)
                else self.transform_from(initial_transform)
            )
            if registration.id != self.id or not isinstance(registration, AffineFit):
                raise RefusedError(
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
        to_px = 1.0 / self.spacing_mm
        to_fit = AffineTransform(np.diag([to_px, to_px, 1.0]))
        return to_um @ AffineTransform(np.vstack([matrix, [0.0, 0.0, 1.0]])) @ to_fit

    @plain_numbers
    def placed_at(self, position_mm: float, *, digest: str | None = None) -> Registration:
        """The section at *position_mm* (atlas millimetres along the slicing axis): ``job.write``
        moves it there (clamped into the atlas and reported) and orders the stack by position.
        *digest* is the section as an earlier answer read it (default: now)."""
        from langslice.job.registration import position_registration

        return position_registration(self._at, self._record(), position_mm, digest=digest)

    def registration_from(
        self,
        result: RegistrationResult | Transform,
        plane: SlicePlane | None = None,
        *,
        note: str = "",
        digest: str | None = None,
        settings: str = "",
    ) -> Registration:
        """A method's *result* (section millimetres to atlas micrometres at *plane*, its own by
        default), or such a ``Transform`` of your own (method ``script``), as a registration: an
        affine as the in-plane transform, anything else as the displacement field. *settings*
        is kept with a field's record."""
        from langslice.core.geometry.registration import RegistrationResult, collapsed
        from langslice.job.registration import (
            SCRIPT_KIND,
            FitFacts,
            map_registration,
            matrix_registration,
        )

        if isinstance(result, Transform):
            result = RegistrationResult(result, method=SCRIPT_KIND)
        elif not isinstance(result, RegistrationResult):
            raise RefusedError(
                "result is a RegistrationResult (method.register's) or a Transform from the "
                f"section's millimetres to atlas micrometres; got {type(result).__name__}",
            )
        held = self._record()
        here = self.slice_plane if plane is None else plane
        position_mm, angles = (None, None) if plane is None else (here.position_mm, here.angles)
        planes = self._planes(here)
        native = Image.grid(planes.grid_shape, _plane_affine(planes))
        text = " ".join([note or result.method, *([result.warning] if result.warning else [])])
        step = self.spacing_mm
        affine = collapsed(result.transform)
        if affine is not None:
            to_index = AffineTransform(native.affine).inverse().matrix
            return matrix_registration(
                self._at,
                held,
                to_index @ affine.matrix @ np.diag([step, step, 1.0]),
                note=text,
                digest=digest,
                position_mm=position_mm,
                angles=angles,
            )
        width, height = self.fixed_size
        fit = Image.grid((height, width), np.diag([step, step, 1.0]))
        points = result.transform.transform_points(fit.index_to_physical(fit.index_grid()))
        return map_registration(
            self._at,
            held,
            native.physical_to_index(points),
            note=text,
            digest=digest,
            position_mm=position_mm,
            angles=angles,
            fit=FitFacts(
                method=result.method,
                version=result.version,
                runtime_s=round(float(result.runtime_s), 2),
                settings=settings,
            ),
        )

    def transform_from(
        self,
        matrix: Any,
        *,
        note: str = "",
        digest: str | None = None,
        position_mm: float | None = None,
        angles: Sequence[float] | None = None,
    ) -> Registration:
        """The 2x3 (or 3x3) *matrix* from fixed image grid pixels to native atlas pixels as the
        section's in-plane transform, held at the candidate *position_mm* and *angles* when
        given. *digest* is the section's as the answer read it (default: now). Refused for a
        degenerate map."""
        from langslice.job.registration import matrix_registration

        return matrix_registration(
            self._at,
            self._record(),
            matrix,
            note=note,
            digest=digest,
            position_mm=position_mm,
            angles=angles,
        )

    def deformation_from(
        self,
        native_xy: Any,
        *,
        note: str = "",
        initial_transform: Literal["linear", "current"] = "linear",
        digest: str | None = None,
        position_mm: float | None = None,
        angles: Sequence[float] | None = None,
        unfold: bool = False,
    ) -> Registration:
        """The float ``(H, W, 2)`` map *native_xy* (the native atlas pixel under each fixed image
        grid pixel centre, placement and deformation composed) as the section's displacement
        field. *initial_transform* ``linear`` replaces the deformation the section holds;
        ``current`` builds on it and is written only while the section still holds it. At the
        candidate *position_mm* and *angles* the map is that plane's. *unfold* smooths a folding
        map around its folds until no Jacobian determinant is below 5% of the median."""
        from langslice.job.registration import map_registration

        mapped_xy = native_xy
        if unfold:
            from langslice.core.geometry.unfolding import unfold as unfold_points

            held = np.asarray(mapped_xy, dtype=np.float64)
            if held.ndim == 3 and held.shape[-1] == 2 and np.all(np.isfinite(held)):
                linear = affine_grid(self.fixed_to_moving, (held.shape[1], held.shape[0]))
                mapped_xy, _sigma = unfold_points(held, linear)
        return map_registration(
            self._at,
            self._record(),
            mapped_xy,
            note=note,
            start=initial_transform,
            digest=digest,
            position_mm=None if position_mm is None else float(position_mm),
            angles=None if angles is None else (float(angles[0]), float(angles[1])),
        )

    def pieces_deformation(
        self, moves: Sequence[tuple[Any, Any]], *, note: str = ""
    ) -> Registration:
        """A field carrying each tissue piece (a fixed image grid mask, as
        :func:`langslice.job.masks.pieces` makes) by its own map (a 2x3 matrix or an
        ``(H, W, 2)`` map), the ground between carried by a flow that never folds."""
        from langslice.job.masks import pieces_deformation

        return pieces_deformation(self, list(moves), note=note)

    def overlay(
        self,
        registration: Registration | None = None,
        *,
        resolution: int | None = None,
        space: Literal["atlas", "section"] = "atlas",
        **look: Any,
    ) -> Picture:
        """The section with the atlas borders on it, as it stands or with *registration* drawn
        and not written; *resolution* is the long edge. *space* ``atlas`` draws the overlay
        ``look`` draws (*look* holds its fields: ``images``, ``atlas_layers``, ``warp``,
        ``zoom``, ``highlight``, ``depth``...); ``section`` the section's own pixels with the
        borders its registration puts on them (*look*: ``image``, ``images``, ``depth``)."""
        from langslice.job.pictures import overlay_picture, section_overlay

        if space == "atlas":
            return overlay_picture(self._at, self.id, registration, resolution, look)
        if space != "section":
            raise RefusedError(f"space is atlas or section; got {space!r}")
        unknown = sorted(set(look) - {"image", "images", "depth"})
        if unknown:
            raise RefusedError(
                f"a section-space overlay takes image, images and depth; not {', '.join(unknown)}",
            )
        return section_overlay(
            self,
            registration,
            resolution,
            image=look.get("image"),
            images=look.get("images"),
            depth=look.get("depth"),
        )


def section_of(reach: Reach, record: SectionRecord) -> Section:
    """*record* as the :class:`Section` a caller gets."""
    return Section(reach, record.id)


def _plane_affine(planes: AtlasPlanes) -> np.ndarray:
    to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
    return homogeneous(to_um[:, :2], to_um[:, 2])


def _named(space: Space | Image) -> str:
    return "" if isinstance(space, Image) else space


def _checked_space(space: object) -> None:
    if not isinstance(space, Image) and space not in SPACES:
        raise RefusedError(
            f"a coordinate space is one of {', '.join(SPACES)} or an image of the section's; "
            f"got {space!r}",
        )


def _is_atlas(space: Space | Image) -> bool:
    return _named(space) in ("native", "atlas_um")
