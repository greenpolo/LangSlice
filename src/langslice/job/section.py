"""One section of the job (``job.section(name)``): what the job holds of it, its images, its
fixed image grid and its points in the atlas."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import starmap
from typing import TYPE_CHECKING, Literal, SupportsIndex, TypedDict, Unpack

import numpy as np
import numpy.typing as npt

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.affine import affine_grid, turned
from langslice.core.geometry.image import Image, homogeneous, inside
from langslice.core.geometry.registration import RegistrationResult
from langslice.core.geometry.transforms import (
    AffineTransform,
    DisplacementField,
    Transform,
    as_affine,
)
from langslice.core.maps.section_maps import section_grid
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusedError
from langslice.core.sections.cells import DENSITY
from langslice.core.sections.reading import prepared_size
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import unknown_sections

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.pictures.picture import Picture
    from langslice.core.sections.native import Region
    from langslice.core.stack.affine import StoredAffine
    from langslice.core.stack.deformation import DeformationRef
    from langslice.job.registration import FieldFit, Registration
    from langslice.job.run import Run

Space = Literal["file", "fixed", "native", "atlas_um"]
"""A section's coordinate spaces: the image file's pixels, the fixed image grid (the section
oriented, at the size the fits run at), the native atlas plane's pixels and atlas micrometres."""

SPACES: tuple[Space, ...] = ("file", "fixed", "native", "atlas_um")

LandmarkKernel = Literal[
    "thin_plate_spline",
    "linear",
    "cubic",
    "quintic",
    "multiquadric",
    "inverse_multiquadric",
    "inverse_quadratic",
    "gaussian",
]
"""SciPy ``RBFInterpolator``'s kernels, which :meth:`Section.landmark_warp` takes."""


def linear_frame(
    reach: Reach,
    record: SectionRecord,
    transform: StoredAffine | Literal["held"] | None = "held",
    *,
    position_mm: float | None = None,
    angles: Sequence[float] | None = None,
) -> SectionFrame:
    """*record*'s linear frame under its written transform (or *transform*, None the identity),
    at its own plane or the candidate one; refused when it cannot be placed there."""
    from langslice.core.maps.section_maps import section_frame

    update: dict[str, object] = {"deformation": None}
    if not isinstance(transform, str):
        update["transform"] = transform
    if position_mm is not None:
        update["position_mm"] = float(position_mm)
    if angles is not None:
        update["angles"] = (float(angles[0]), float(angles[1]))
    try:
        return section_frame(reach.run.state, reach.run.workspace, record.model_copy(update=update))
    except ValueError as exc:
        raise RefusedError(f"{record.id}: {exc}") from exc


def _as_result(given: object, method: str) -> RegistrationResult:
    """A script's *given* result as a registration result, a bare ``Transform`` under *method*;
    refused for anything else."""
    match given:
        case Transform():
            return RegistrationResult(given, method=method)
        case RegistrationResult():
            return given
        case _:
            raise RefusedError(
                "result is a RegistrationResult (method.register's) or a Transform from the "
                f"section's millimetres to atlas micrometres; got {type(given).__name__}",
            )


def _points(value: npt.ArrayLike, name: str) -> np.ndarray:
    """*value* as ``(N, 2)`` finite float points (none for an empty sequence)."""
    held = np.asarray(value, dtype=np.float64)
    if held.size == 0:
        return np.zeros((0, 2))
    if held.ndim != 2 or held.shape[1] != 2 or not np.isfinite(held).all():
        raise RefusedError(f"{name} is (N, 2) finite [x, y] points; got shape {held.shape}")
    return held


def _whole(value: object, name: str) -> int:
    """*value* as a positive whole number; refused naming *name* otherwise."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RefusedError(f"{name} must be a positive integer; got {value!r}")
    return value


def _positive(value: object, name: str) -> float:
    """*value* as a positive finite number; refused naming *name* otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
        raise RefusedError(f"{name} must be a positive finite number; got {value!r}")
    return float(value)


def _native(planes: AtlasPlanes) -> Image:
    """The native plane *planes*' pixel grid in atlas micrometres."""
    to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
    return Image.grid(planes.grid_shape, homogeneous(to_um[:, :2], to_um[:, 2]))


class OverlayLook(TypedDict, total=False):
    """What :meth:`Section.overlay` draws with: ``look``'s overlay fields, and ``image`` (one
    section image) for a section-space overlay."""

    image: str
    images: Sequence[str]
    depth: int
    atlas_layers: Sequence[str]
    atlas_opacity: float
    warp: Literal["applied", "none"]
    highlight: Sequence[str]
    highlight_only: bool
    border_color: str
    border_thickness: float
    zoom: Sequence[float]


@dataclass(frozen=True)
class Reach:
    """How a :class:`Section` reaches the job: its run, synced before every read."""

    run: Run

    def record(self, name: object) -> SectionRecord:
        """The section named *name* (extension optional) as another writer last saved it;
        ``unknown_sections`` when none."""
        self.run.job.sync()
        state = self.run.state
        record = state.resolve(name)
        if record is None:
            raise unknown_sections(state, [str(name)])
        return record

    def section(self, name: object) -> Section:
        """The section named *name* as it stands now (refused for a name the job lacks)."""
        return Section(self, self.record(name).id)


class Section:
    """One section of the job (``job.section(name)``, ``job.sections``), read as it stands
    whenever an attribute is read. :meth:`placed_at`, :meth:`transform_from`,
    :meth:`deformation_from` and :meth:`registration_from` make registrations, which
    ``job.write([registration])`` writes; :meth:`overlay` draws it."""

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
        return self._at.record(self.id)

    @property
    def name(self) -> str:
        """The section's filename, its :attr:`id`."""
        return self.id

    @property
    def index(self) -> int:
        """Its place in the stack's order, from 0."""
        return self._record().index_corrected

    @property
    def file_size(self) -> tuple[int, int]:
        """The image file's full-resolution ``(width, height)`` (a slide's scene's)."""
        width, height = self._at.run.workspace.file_size(self.id)
        return int(width), int(height)

    @property
    def pixel_size_um(self) -> float | None:
        """Micrometres per file pixel; None when the job knows none."""
        return self._at.run.workspace.calibration(self.id)[0]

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
        """The in-plane transform as stored; None before it has one."""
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
        if registration is None:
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
        return tuple(self._at.run.workspace.channel_names(self.id))

    @property
    def image_names(self) -> tuple[str, ...]:
        """Every section image a fit or a picture reads by name: raw channels, ``preprocessed``."""
        from langslice.core.sections.images import image_names

        return tuple(image_names(self._at.run.workspace, self._record()))

    @property
    def fixed_size(self) -> tuple[int, int]:
        """``(width, height)`` of the fixed image grid (:meth:`image`)."""
        from langslice.core.stack.record_store import FIT_LONG_EDGE

        working, _factor = self._at.run.workspace.working_size(self.id)
        return turned(prepared_size(working, max_long_edge=FIT_LONG_EDGE), self.rotation_deg)

    @property
    def spacing_mm(self) -> float:
        """Millimetres of one fixed image grid pixel: the step of :meth:`image`."""
        return float(linear_frame(self._at, self._record(), None).spacing_mm)

    @property
    def fixed_to_moving(self) -> np.ndarray:
        """2x3: fixed image grid pixels ``[x, y, 1]`` to native atlas pixels under the written
        transform (the identity without one), the deformation left out."""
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
        float32, pixel ``(0, 0)`` at the origin and :attr:`spacing_mm` apart: a fit's fixed
        image."""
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
        """The file's own pixels in *box* ``(x0, y0, x1, y1)`` of :attr:`file_size`, one per
        about *step* file pixels: ``pages`` holds ``(rows, cols, 3)`` for colour or one
        ``(rows, cols)`` per channel. A slide section is read from its slide."""
        from langslice.core.sections.native import section_region

        given = list[object](box)
        corners = [operator.index(value) for value in given if isinstance(value, SupportsIndex)]
        if len(corners) != 4 or len(given) != 4:
            raise RefusedError(f"box is four whole numbers (x0, y0, x1, y1); got {box!r}")
        width, height = self.file_size
        x0, y0, x1, y1 = corners
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise RefusedError(
                f"box {tuple(corners)} is not inside the {width} x {height} px file "
                "with x0 < x1 and y0 < y1"
            )
        whole = _whole(step, "step")
        return section_region(self._at.run.workspace, self.id, (x0, y0, x1, y1), whole)

    @plain_numbers
    def raster(
        self,
        image: str | None = None,
        *,
        um_per_px: float | None = None,
        long_edge: int | None = None,
        images: Sequence[str] | None = None,
    ) -> Image:
        """The section's pixels as RGB ``uint8``, placed in its millimetres as :meth:`image`
        is: one section image *image*, raw channels *images* in their colours, or
        ``preprocessed``; at *um_per_px* or *long_edge* (default ``DEFAULT_EDGE_PX``)."""
        from langslice.core.pictures.requests import DEFAULT_EDGE_PX
        from langslice.core.sections.images import Channels, OneImage, kind_of, render_slice

        record = self._record()
        workspace = self._at.run.workspace
        if image is not None and images is not None:
            raise RefusedError("give image or images, not both")
        if long_edge is not None and um_per_px is not None:
            raise RefusedError("give long_edge or um_per_px, not both")
        edge = DEFAULT_EDGE_PX if long_edge is None else _whole(long_edge, "long_edge")
        if um_per_px is not None:
            pixel_size = self.pixel_size_um
            if pixel_size is None:
                across_um = max(self.fixed_size) * self.spacing_mm * 1000.0
            else:
                across_um = max(self.file_size) * pixel_size
            edge = max(1, round(across_um / _positive(um_per_px, "um_per_px")))
        names = [str(image)] if image is not None else [str(name) for name in images or ()]
        unknown = [name for name in names if name not in self.image_names]
        if unknown:
            raise RefusedError(
                f"{record.id} has no section image {', '.join(map(repr, unknown))}; "
                f"its images: {', '.join(self.image_names)}",
            )
        if len(names) > 1 and any(kind_of(workspace, record, name) != "raw" for name in names):
            raise RefusedError("several images are drawn together only when all are raw")
        look = Channels(tuple(names)) if len(names) > 1 else OneImage()
        if len(names) == 1:
            look = OneImage(names[0])
        try:
            rendered = render_slice(workspace, record, long_edge=edge, look=look)
        except ValueError as exc:
            raise RefusedError(str(exc)) from exc
        array = np.asarray(rendered.convert("RGB")).copy()
        return self._grid((array.shape[1], array.shape[0]), "oriented").with_array(array)

    def cell_density(self, channel: str, *, kernel_um: float = DENSITY.blur_um) -> Image:
        """The density of the job's cell channel *channel* (``inputs.cells``) on the fixed image
        grid, placed as :meth:`image` is: each cell a Gaussian of *kernel_um*, the sum scaled to
        0..255 at its top percentile, float32; a fit's fixed image."""
        from langslice.core.geometry.registration import resampled
        from langslice.core.sections.cells import cell_plane

        kernel = _positive(kernel_um, "kernel_um")
        run = self._at.run
        ids = [section.id for section in run.state.slices]
        try:
            plane = cell_plane(run.workspace, str(channel), self.id, ids, kernel)
        except ValueError as exc:
            raise RefusedError(str(exc)) from exc
        except (OSError, KeyError) as exc:
            raise RefusedError(f"{self.id}: {exc}") from exc
        working = self._grid(run.workspace.working_size(self.id)[0], "stored")
        fixed = self._grid(None, "fixed")
        held = working.with_array(plane.astype(np.float32))
        return fixed.with_array(resampled(held, AffineTransform.identity(2), fixed))

    def _grid(
        self, size: tuple[int, int] | None, space: Literal["file", "fixed", "stored", "oriented"]
    ) -> Image:
        """A grid of the section's pixels in its millimetres: the fixed image grid, the file,
        or an image of *size* as stored or oriented."""
        width, height = self.fixed_size
        step = self.spacing_mm
        if space == "fixed":
            return Image.grid((height, width), np.diag([step, step, 1.0]))
        held = self.file_size if size is None else size
        grid_space = "oriented" if space == "oriented" else "stored"
        return section_grid(
            held,
            (width, height),
            self.rotation_deg,
            flip=self.flip,
            space=grid_space,
            spacing_mm=step,
        )

    def transform_points(
        self,
        xy: npt.ArrayLike,
        *,
        src: Space | Image,
        dst: Space | Image,
        registration: Registration | None = None,
    ) -> np.ndarray:
        """Points *xy* (``(..., 2)`` pixels, ``(..., 3)`` for ``atlas_um``) from *src* to
        *dst*, a :data:`Space` or an image of the section's (:meth:`raster`), through the
        section's registration (deformation included) or *registration*. A registration's
        field is not inverted; points off the atlas are NaN in ``atlas_um``."""
        from langslice.core.space import atlas_space_context
        from langslice.core.stack.record_store import PUT_BACK

        for space in (src, dst):
            if not isinstance(space, Image) and space not in SPACES:
                raise RefusedError(
                    f"a coordinate space is one of {', '.join(SPACES)} or an image of the "
                    f"section's; got {space!r}",
                )
        points = np.asarray(xy, dtype=np.float64)
        width = 3 if src == "atlas_um" else 2
        if points.shape[-1:] != (width,):
            name = "an image's pixels" if isinstance(src, Image) else src
            raise RefusedError(f"xy in {name} is (..., {width}); got shape {points.shape}")
        if isinstance(src, str) and src == dst:
            return points.copy()
        atlas = ("native", "atlas_um")
        if src not in atlas and dst not in atlas:
            route = AffineTransform(self._space(dst).affine).inverse()
            return (route @ AffineTransform(self._space(src).affine)).transform_points(points)
        to_native = self._to_native(registration)
        plane = _native(self.plane_of(registration))
        if src == "native":
            native = points
        elif src == "atlas_um":
            native = plane.physical_to_index(points)
        else:
            native = (to_native @ AffineTransform(self._space(src).affine)).transform_points(points)
        if dst == "native":
            return native
        if dst == "atlas_um":
            um = plane.index_to_physical(native)
            context = atlas_space_context(self._at.run.workspace.atlas)
            index = np.asarray(um, dtype=np.float64) / np.asarray(context.resolution_um)
            um[~inside(index[..., ::-1], tuple(int(n) for n in context.shape)[::-1])] = np.nan
            return um
        try:
            back = to_native.inverse()
        except ValueError as exc:
            if registration is not None:
                raise RefusedError(
                    "a registration's displacement field is not inverted: carry the points from "
                    "the section to the atlas, or write it and map with the section's own",
                ) from exc
            raise RefusedError(f"{self.id}: {exc} {PUT_BACK}") from exc
        return (AffineTransform(self._space(dst).affine).inverse() @ back).transform_points(native)

    def _space(self, space: Space | Image) -> Image:
        if isinstance(space, Image):
            return space
        return self._grid(None, "fixed" if space == "fixed" else "file")

    def _frame(self) -> SectionFrame:
        """The section's linear frame; refused while it has none."""
        from langslice.core.maps.section_maps import placement_problem, section_frame

        record = self._record()
        state = self._at.run.state
        problem = placement_problem(record)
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

    def _to_native(self, registration: Registration | None) -> Transform:
        """Section millimetres to the native plane: the section's own, or *registration*'s."""
        if registration is None:
            return self._placed()
        to_px = 1.0 / self.spacing_mm
        to_fit = AffineTransform(np.diag([to_px, to_px, 1.0]))
        if registration.kind == "field":
            native = np.asarray(registration.map, dtype=np.float64)
            grid = Image.grid(native.shape[:2], np.eye(3))
            return DisplacementField(grid.with_array(native - grid.index_grid())) @ to_fit
        return AffineTransform(np.vstack([registration.matrix, [0.0, 0.0, 1.0]])) @ to_fit

    @plain_numbers
    def native_xy(
        self,
        matrix: npt.ArrayLike | None = None,
        *,
        warp: Literal["applied", "linear"] = "applied",
        stride: int = 1,
    ) -> np.ndarray:
        """``(H', W', 2)``: the native atlas pixel ``[x, y]`` under each (*stride*-th) fixed image
        grid pixel centre, the map ``deformation_from`` takes: under the candidate 2x3 *matrix*,
        else the section's registration (*warp* ``applied``, deformation included) or its
        :attr:`fixed_to_moving` (``linear``)."""
        if warp not in ("applied", "linear"):
            raise RefusedError(f"warp is 'applied' or 'linear'; got {warp!r}")
        stride = _whole(stride, "stride")
        size = self.fixed_size
        if matrix is None and warp == "applied" and self._record().deformation:
            grid = self._grid(None, "fixed")
            points = grid.index_to_physical(grid.index_grid()[::stride, ::stride])
            in_um = self.transform(deformation=True).transform_points(points)
            return _native(self.plane).physical_to_index(in_um)
        if matrix is None:
            return affine_grid(self.fixed_to_moving, size, stride)
        to_native = np.asarray(matrix, dtype=np.float64)
        if to_native.shape not in ((2, 3), (3, 3)) or not np.isfinite(to_native).all():
            raise RefusedError(
                "matrix is the 2x3 map from fixed image grid pixels to native atlas pixels",
            )
        return affine_grid(to_native, size, stride)

    def transform(
        self,
        plane: SlicePlane | None = None,
        *,
        initial_transform: object = None,
        deformation: bool = False,
    ) -> Transform:
        """The section's placement from its millimetres to atlas micrometres, a registration's
        initial transform: at *plane* (its own by default) under its written transform, or
        *initial_transform* (an affine registration, a 2x3 / 3x3 fixed-to-native matrix, or a
        displacement field registration at the own plane, written or not, such as
        ``pieces_deformation`` gives); *deformation* adds the one it holds (own plane)."""
        from langslice.job.registration import REGISTRATIONS, AffineFit, FieldFit, placement_matrix

        record = self._record()
        if isinstance(initial_transform, FieldFit):
            return self._field_start(initial_transform, plane)
        here = self.slice_plane if plane is None else plane
        own = here == self.slice_plane
        to_um = AffineTransform(_native(self._planes(here)).affine)
        if deformation:
            if not own or initial_transform is not None:
                raise RefusedError("a deformation holds at the section's own plane and placement")
            return to_um @ self._placed()
        stored = record.transform
        if initial_transform is not None:
            registration = (
                initial_transform
                if isinstance(initial_transform, REGISTRATIONS)
                else self.transform_from(np.asarray(initial_transform, dtype=np.float64))
            )
            if registration.id != self.id or not isinstance(registration, AffineFit):
                raise RefusedError(
                    f"initial_transform is a registration of {self.id} holding a transform",
                )
            stored = registration.transform
        matrix = placement_matrix(
            self._at,
            record,
            stored,
            position_mm=None if own else here.position_mm,
            angles=None if own else here.angles,
        )
        to_px = 1.0 / self.spacing_mm
        to_fit = AffineTransform(np.diag([to_px, to_px, 1.0]))
        return to_um @ AffineTransform(np.vstack([matrix, [0.0, 0.0, 1.0]])) @ to_fit

    def _field_start(self, registration: FieldFit, plane: SlicePlane | None) -> Transform:
        """*registration*'s displacement field, with its inverse, from the section's millimetres
        to atlas micrometres; refused for another section's or another plane's."""
        if registration.id != self.id:
            raise RefusedError(
                f"initial_transform is a registration of {self.id}; got one of {registration.id}",
            )
        candidate = registration.position_mm is not None or registration.angles is not None
        if candidate or (plane is not None and plane != self.slice_plane):
            raise RefusedError(
                "a displacement field starts a fit at the section's own plane; this one holds on "
                "another plane"
            )
        to_um = AffineTransform(_native(self.plane).affine)
        return to_um @ self._frame().to_native(registration.warp.record)

    @plain_numbers
    def placed_at(self, position_mm: float, *, digest: str | None = None) -> Registration:
        """The section at *position_mm* (atlas millimetres along the slicing axis): ``job.write``
        moves it there (clamped into the atlas and reported) and orders the stack by position.
        *digest* is the section as an earlier answer read it (default: now)."""
        from langslice.job.registration import Move

        value = float(position_mm)
        if not np.isfinite(value):
            raise RefusedError("position_mm must be finite")
        return Move(self.id, digest or self.digest, self._at, value)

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
        default), or such a ``Transform`` of your own, as a registration: an affine as the
        in-plane transform, anything else as the displacement field (*settings* kept with
        it)."""
        from langslice.job.registration import (
            SCRIPT_KIND,
            FitFacts,
            map_registration,
            matrix_registration,
        )

        result = _as_result(result, SCRIPT_KIND)
        record = self._record()
        position_mm, angles = (None, None) if plane is None else (plane.position_mm, plane.angles)
        native = _native(self._planes(self.slice_plane if plane is None else plane))
        text = " ".join([note or result.method, *([result.warning] if result.warning else [])])
        step = self.spacing_mm
        affine = as_affine(result.transform)
        if affine is not None:
            to_index = AffineTransform(native.affine).inverse().matrix
            return matrix_registration(
                self._at,
                record,
                to_index @ affine.matrix @ np.diag([step, step, 1.0]),
                note=text,
                digest=digest,
                position_mm=position_mm,
                angles=angles,
            )
        fit = self._grid(None, "fixed")
        points = result.transform.transform_points(fit.index_to_physical(fit.index_grid()))
        return map_registration(
            self._at,
            record,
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
        matrix: npt.ArrayLike,
        *,
        note: str = "",
        digest: str | None = None,
        position_mm: float | None = None,
        angles: Sequence[float] | None = None,
    ) -> Registration:
        """The 2x3 (or 3x3) *matrix* from fixed image grid pixels to native atlas pixels as the
        section's in-plane transform, at the candidate *position_mm* and *angles* when given.
        *digest* is the section's as the answer read it (default: now)."""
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
        native_xy: npt.ArrayLike,
        *,
        note: str = "",
        initial_transform: Literal["linear", "current"] = "linear",
        digest: str | None = None,
        position_mm: float | None = None,
        angles: Sequence[float] | None = None,
        unfold: bool = False,
    ) -> Registration:
        """The float ``(H, W, 2)`` map *native_xy* (the native atlas pixel under each fixed image
        grid pixel centre) as the section's displacement field, replacing its deformation
        (``linear``) or built on it (``current``); at the candidate plane when given. *unfold*
        smooths a folding map around its folds until no Jacobian is below 5% of the median."""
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
            position_mm=position_mm,
            angles=angles,
        )

    def pieces_deformation(
        self, moves: Sequence[tuple[npt.ArrayLike, npt.ArrayLike]], *, note: str = ""
    ) -> Registration:
        """A field carrying each tissue piece (a fixed image grid mask, as
        :func:`langslice.job.masks.pieces` makes) by its own map (a 2x3 matrix or an
        ``(H, W, 2)`` map), the ground between carried by a flow that never folds."""
        from langslice.job.masks import pieces_deformation

        return pieces_deformation(self, list(moves), note=note)

    def landmark_warp(
        self,
        source_xy: npt.ArrayLike,
        target_xy: npt.ArrayLike,
        *,
        hold_xy: npt.ArrayLike = (),
        kernel: LandmarkKernel = "thin_plate_spline",
        smoothing: float = 0.0,
        epsilon: float | None = None,
        warp: Literal["applied", "linear"] = "applied",
        unfold: bool = True,
        note: str = "",
    ) -> Registration:
        """A deformation moving the tissue the section's map (*warp*, as :meth:`native_xy`)
        puts at each native atlas pixel ``[x, y]`` of *source_xy* to the one of *target_xy*,
        *hold_xy* staying where they are (ring the tissue with them to keep the move local), the
        moves between interpolated by SciPy's ``RBFInterpolator`` (*kernel*, *smoothing*,
        *epsilon*). A look picture's ``frame.to_native`` gives its pixels in these coordinates.
        The map replaces the deformation, unfolded when *unfold*. ``RefusedError`` for shapes
        that are not ``(N, 2)`` finite numbers, a source or target off the plane, or landmarks
        the kernel cannot interpolate."""
        from scipy.interpolate import RBFInterpolator

        source, target, hold = starmap(
            _points, ((source_xy, "source_xy"), (target_xy, "target_xy"), (hold_xy, "hold_xy"))
        )
        if len(source) != len(target) or not len(source):
            raise RefusedError(
                f"source_xy and target_xy are one point per landmark; got {len(source)} and "
                f"{len(target)}"
            )
        rows, cols = (int(n) for n in self.plane.grid_shape)
        for points, name in ((source, "source_xy"), (target, "target_xy")):
            off = (points < -0.5).any(axis=1) | (points > [cols - 0.5, rows - 0.5]).any(axis=1)
            if off.any():
                raise RefusedError(
                    f"{name} {points[off][0].round(1).tolist()} lies off the native atlas plane "
                    f"({cols} x {rows} px): landmarks are native atlas pixels [x, y], as "
                    "native_xy and a look picture's frame.to_native give them"
                )
        mapped = self.native_xy(warp=warp)
        try:
            moves = RBFInterpolator(
                np.concatenate([source, hold]),
                np.concatenate([target - source, np.zeros_like(hold)]),
                kernel=kernel,
                smoothing=smoothing,
                epsilon=epsilon,
            )(mapped.reshape(-1, 2))
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise RefusedError(f"the landmarks cannot be interpolated: {exc}") from exc
        moved = mapped + moves.reshape(mapped.shape)
        return self.deformation_from(moved.astype(np.float32), note=note, unfold=unfold)

    def overlay(
        self,
        registration: Registration | None = None,
        *,
        resolution: int | None = None,
        space: Literal["atlas", "section"] = "atlas",
        **look: Unpack[OverlayLook],
    ) -> Picture:
        """The section with the atlas borders on it, as it stands or with *registration* drawn
        and not written; *resolution* is the long edge. *space* ``atlas`` draws ``look``'s
        overlay (*look* holds its fields); ``section`` the section's own pixels with the
        borders on them (*look*: ``image``, ``images``, ``depth``)."""
        from langslice.job.pictures import overlay_picture, section_overlay

        if space == "atlas":
            return overlay_picture(self._at, self.id, registration, resolution, dict(look))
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
