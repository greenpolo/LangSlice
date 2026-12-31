"""What a fit compares, on both sides: :class:`SectionMask` and :class:`AtlasMask`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.atlas.regions import RegionSet
from langslice.core.geometry.coordinate_space import CoordinateSpace
from langslice.core.geometry.inversion import invert_px
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections.mask_shapes import (
    brush_mask,
    disk,
    grown,
    hatched,
    polygon_mask,
    strokes_of,
)
from langslice.job.picture import Picture

if TYPE_CHECKING:
    from langslice.core.atlas.planes import AtlasPlanes
    from langslice.core.geometry.image import Image as Grid
    from langslice.job.proposal import Proposal
    from langslice.job.section import Section

PICTURE_MODE = "masks"
DAMAGE_MARGIN_MM = 0.1
"""The margin around marked damage the damage-aware fits leave out, mm at mouse size."""


def _grid_points(width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return np.stack([x, y], axis=-1)


def _on_fit(section: Section, points: Any, grid: CoordinateSpace | str | Grid) -> np.ndarray:
    return np.asarray(
        section.transform_points(points, src=grid, dst=CoordinateSpace.FIXED), dtype=np.float64
    )


def _shape(section: Section) -> tuple[int, int]:
    width, height = section.fixed_size
    return int(height), int(width)


@dataclass(frozen=True, eq=False)
class SectionMask:
    """A set of the section's pixels on its fixed image grid: what a fit compares.

    It is used as its pixels wherever an array is: ``np.asarray(mask)``, ``image[mask]``,
    ``np.count_nonzero(mask)`` and every numpy function read it as a bool array (the pixels at
    least half in it; ``weights`` holds a soft mask's 0..1 values). ``|``, ``&``, ``-`` and
    ``~`` keep it a mask, with a bool array of the grid's shape on either side. Anywhere a
    mask is taken, a plain bool array on the fixed image grid does as well.

    Attributes
    ----------
    section_id
        The section it belongs to.
    weights
        ``(rows, cols)`` float32 on the fixed image grid, 1.0 in the mask and 0.0 out of it;
        values between weigh a pixel.
    um_per_px
        Micrometres of one fixed image grid pixel.
    source
        How it was made, in words.
    """

    section_id: str
    weights: np.ndarray = field(repr=False)
    um_per_px: float
    source: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)`` of the fixed image grid."""
        return int(self.weights.shape[0]), int(self.weights.shape[1])

    @property
    def inside(self) -> np.ndarray:
        """Bool: the pixels at least half in the mask."""
        return self.weights >= 0.5

    @property
    def fraction(self) -> float:
        """The share of the grid in the mask."""
        return float(self.weights.mean()) if self.weights.size else 0.0

    def _made(self, weights: np.ndarray, source: str) -> SectionMask:
        values = np.clip(np.asarray(weights, dtype=np.float32), 0.0, 1.0)
        return replace(self, weights=values, source=source)

    @classmethod
    def empty(cls, section: Section) -> SectionMask:
        """No pixel."""
        return cls(section.id, np.zeros(_shape(section), np.float32), section.spacing_um, "empty")

    @classmethod
    def full(cls, section: Section) -> SectionMask:
        """Every pixel."""
        return cls(section.id, np.ones(_shape(section), np.float32), section.spacing_um, "full")

    @classmethod
    def tissue(cls, section: Section, *, soft: bool = False, **cut: Any) -> SectionMask:
        """The tissue, as LangSlice's tissue cut finds it with *cut*'s settings
        (``section.tissue_mask``'s arguments: ``image``, ``images``, ``signal``,
        ``brightfield``, ``floor_factor``, ``fill_holes`` ...).
        """
        tissue = np.asarray(section.tissue_mask(grid="fixed", soft=soft, **cut), np.float32)
        return cls(section.id, tissue, section.spacing_um, "tissue")

    @classmethod
    def unobserved(cls, section: Section, *, edge_um: float = 100.0) -> SectionMask:
        """The band *edge_um* wide along the section image's own border: a crop edge, or a
        cut medial edge, where the image says nothing about where the brain ends. A loss
        of your own counts it as neither tissue nor background; paint more of it (a medial
        cut inside the image) with :meth:`paint`.
        """
        height, width = _shape(section)
        band = max(1, round(float(edge_um) / section.spacing_um))
        y, x = np.mgrid[0:height, 0:width]
        edge = (x < band) | (x >= width - band) | (y < band) | (y >= height - band)
        return cls(
            section.id, edge.astype(np.float32), section.spacing_um, f"image edge {edge_um:g} um"
        )

    @classmethod
    def seen_background(
        cls, section: Section, *, edge_um: float = 100.0, tissue: Any = None, **cut: Any
    ) -> SectionMask:
        """The background the image shows: off the tissue (*tissue*, a mask or a fixed image grid
        array; else :meth:`tissue` with *cut*) and away from the image's border
        (:meth:`unobserved`); with them it splits the section into tissue, seen background
        and unobserved.
        """
        held = cls.tissue(section, **cut) if tissue is None else as_section_mask(tissue, section)
        seen = ~held - cls.unobserved(section, edge_um=edge_um)
        return replace(seen, source="seen background")

    @classmethod
    def pieces(
        cls,
        section: Section,
        *,
        min_area_mm2: float = 0.5,
        split_um: float = 0.0,
        tissue: Any = None,
        **cut: Any,
    ) -> list[SectionMask]:
        """The tissue's separate pieces (connected parts of *tissue*, a mask or a fixed image grid
        array, else :meth:`tissue` with *cut*; at least *min_area_mm2*), largest first,
        each a mask of that piece: a detached piece's own fit, or
        :func:`pieces_deformation`, starts from one. *split_um* above 0 also splits pieces
        that touch through a bridge narrower than twice it: the tissue is eroded by a disc
        of that radius, the parts left of at least *min_area_mm2* are the pieces, and every
        tissue pixel goes to the piece nearest it. To split along a line of your own,
        erase it (:meth:`erase`) and pass the result as *tissue*.
        """
        import cv2

        held = cls.tissue(section, **cut) if tissue is None else as_section_mask(tissue, section)
        inside = held.inside
        px_mm2 = (section.spacing_um / 1000.0) ** 2
        if split_um > 0:
            labels, count = _split_pieces(
                inside, split_um / section.spacing_um, min_area_mm2 / px_mm2
            )
        else:
            found, labels = cv2.connectedComponents(inside.astype(np.uint8), connectivity=8)
            count = int(found) - 1
        sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:] * px_mm2
        order = [int(k) + 1 for k in np.argsort(-sizes) if sizes[k] >= min_area_mm2]
        return [
            cls(
                section.id,
                (labels == k).astype(np.float32),
                section.spacing_um,
                f"tissue piece {rank + 1} ({sizes[k - 1]:.2f} mm2)",
            )
            for rank, k in enumerate(order)
        ]

    @classmethod
    def from_regions(
        cls, section: Section, regions: RegionSet, *, proposal: Proposal | None = None
    ) -> SectionMask:
        """The section pixels the atlas *regions* fall on, through the
        section's registration or *proposal*, hemisphere sides applied."""
        height, width = _shape(section)
        native = section.transform_points(
            _grid_points(width, height), src="fixed", dst="native", proposal=proposal
        )
        planes = section.plane_of(proposal)
        covered = planes.mask(regions, xy=native, xy_per_plane=False)
        return cls(
            section.id,
            np.asarray(covered, dtype=np.float32).reshape(height, width),
            section.spacing_um,
            "regions " + ", ".join(regions.names),
        )

    @classmethod
    def from_polygon(
        cls,
        section: Section,
        points: Any,
        *,
        grid: CoordinateSpace | str | Grid = CoordinateSpace.FIXED,
    ) -> SectionMask:
        """Inside a polygon whose vertices are pixels of *grid*."""
        inside = polygon_mask(_shape(section), _on_fit(section, points, grid))
        return cls(section.id, inside.astype(np.float32), section.spacing_um, "polygon")

    @classmethod
    def from_brush(
        cls,
        section: Section,
        strokes: Any,
        *,
        radius_um: float,
        grid: CoordinateSpace | str | Grid = CoordinateSpace.FIXED,
    ) -> SectionMask:
        """Painted: every pixel within *radius_um* of the brush *strokes*
        (one ``(N, 2)`` polyline of *grid* pixels, or a list of them)."""
        return cls.empty(section).paint(strokes, radius_um=radius_um, grid=grid, section=section)

    @classmethod
    def from_array(
        cls,
        section: Section,
        array: Any,
        *,
        grid: CoordinateSpace | str | Grid = CoordinateSpace.FIXED,
    ) -> SectionMask:
        """A mask of your own (bool, or weights in 0..1, 1 in the mask) on
        *grid* (the fixed image grid, a coordinate space ``section.transform_points`` knows, or a
        image of the section's, ``section.raster(...)``), carried onto the fixed image grid."""
        values = np.asarray(array, dtype=np.float32)
        if values.ndim != 2:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "a mask array is (rows, cols)")
        height, width = _shape(section)
        if str(grid) == CoordinateSpace.FIXED:
            if values.shape != (height, width):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"a fixed image grid mask is {(height, width)}; got {values.shape}",
                )
            held = values
        else:
            import cv2

            source = section.transform_points(_grid_points(width, height), src="fixed", dst=grid)
            held = cv2.remap(
                values,
                source[..., 0].astype(np.float32),
                source[..., 1].astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
        return cls(section.id, np.clip(held, 0.0, 1.0), section.spacing_um, "array")

    def on(self, grid: Grid) -> np.ndarray:
        """The mask's weights on *grid*, an image of its section's (``section.raster(...)``, any
        size or orientation), float32 0 to 1."""
        import cv2

        height, width = int(grid.shape[0]), int(grid.shape[1])
        xy1 = np.concatenate([_grid_points(width, height), np.ones((height, width, 1))], axis=-1)
        to_px = 1000.0 / self.um_per_px
        fit = xy1 @ (np.diag([to_px, to_px, 1.0]) @ grid.affine).T
        return np.asarray(
            cv2.remap(
                self.weights,
                fit[..., 0].astype(np.float32),
                fit[..., 1].astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            ),
            dtype=np.float32,
        )

    def _same(self, other: SectionMask) -> None:
        if other.section_id != self.section_id or other.shape != self.shape:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"masks of different sections: {self.section_id} and {other.section_id}",
            )

    def _other(self, other: Any) -> SectionMask:
        if isinstance(other, SectionMask):
            self._same(other)
            return other
        held = np.asarray(other)
        if held.shape != self.shape:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"a mask of {self.section_id} combines with an array of its fixed image grid, "
                f"{self.shape}; got {held.shape}",
            )
        return replace(self, weights=np.clip(held.astype(np.float32), 0.0, 1.0), source="array")

    def __or__(self, other: Any) -> SectionMask:
        held = self._other(other)
        return self._made(np.maximum(self.weights, held.weights), f"{self.source} | {held.source}")

    __ror__ = __or__

    def __and__(self, other: Any) -> SectionMask:
        held = self._other(other)
        return self._made(np.minimum(self.weights, held.weights), f"{self.source} & {held.source}")

    __rand__ = __and__

    def __sub__(self, other: Any) -> SectionMask:
        held = self._other(other)
        return self._made(self.weights * (1.0 - held.weights), f"{self.source} - {held.source}")

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        held = self.inside if dtype is None else self.inside.astype(dtype)
        return held.copy() if copy else held

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        plain = tuple(one.inside if isinstance(one, SectionMask) else one for one in inputs)
        return getattr(ufunc, method)(*plain, **kwargs)

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        return func(*_inside(args), **_inside(kwargs))

    def __getitem__(self, key: Any) -> Any:
        return self.inside[key]

    @property
    def dtype(self) -> np.dtype:
        """``bool``: the mask read as an array."""
        return np.dtype(bool)

    @property
    def ndim(self) -> int:
        """2: the mask read as an array."""
        return 2

    def __invert__(self) -> SectionMask:
        return self._made(1.0 - self.weights, f"~({self.source})")

    def dilate(self, um: float) -> SectionMask:
        """Dilated by *um* micrometres of tissue (negative erodes)."""
        return self._made(
            grown(self.weights, float(um) / self.um_per_px), f"{self.source} dilated {um} um"
        )

    def taper(self, um: float) -> SectionMask:
        """Softened outward over *um* micrometres: 1 in the mask, a raised cosine to 0
        across *um* beyond it. What a restricted fit's deformation is weighed by
        (``taper=`` of ``langslice.register`` and ``section.proposal_from``):
        ``SectionMask.from_regions(section, regions).dilate(300).taper(300)``.
        """
        from scipy import ndimage

        span = float(um) / self.um_per_px
        if span <= 0:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "taper takes a width above 0 um")
        distance = np.asarray(ndimage.distance_transform_edt(~self.inside), dtype=np.float64)
        step = np.clip(distance / span, 0.0, 1.0)
        return self._made(0.5 * (1.0 + np.cos(np.pi * step)), f"{self.source} tapered {um} um")

    def erode(self, um: float) -> SectionMask:
        """Eroded by *um* micrometres of tissue."""
        return self.dilate(-float(um))

    def hull(self, *, per_piece: bool = False, min_area_mm2: float = 0.5) -> SectionMask:
        """The convex hull of the mask's parts of at least *min_area_mm2* (smaller specks
        left out), or with *per_piece* each such part's own hull. A tissue cut on a
        brightfield stain can read pale white matter and ventricles as slide, breaking the
        outline into a ring and a core; the hull closes it. It fills concave edges too, so
        use it on a section whose outline is near convex.
        """
        import cv2

        inside = self.inside.astype(np.uint8)
        found, labels = cv2.connectedComponents(inside, connectivity=8)
        px_mm2 = (self.um_per_px / 1000.0) ** 2
        sizes = np.bincount(labels.ravel(), minlength=found)[1:] * px_mm2
        kept = [k + 1 for k in range(found - 1) if sizes[k] >= min_area_mm2]
        out = np.zeros(inside.shape, np.uint8)
        groups = [[k] for k in kept] if per_piece else ([kept] if kept else [])
        for group in groups:
            points = np.column_stack(np.nonzero(np.isin(labels, group)))[:, ::-1]
            if len(points) < 3:
                continue
            hull = cv2.convexHull(points.astype(np.int32))
            cv2.fillPoly(out, [hull], 1)
        return self._made(
            out.astype(np.float32), f"{self.source} hull{' per piece' if per_piece else ''}"
        )

    def paint(
        self,
        strokes: Any,
        *,
        radius_um: float,
        grid: CoordinateSpace | str | Grid = CoordinateSpace.FIXED,
        section: Section | None = None,
    ) -> SectionMask:
        """Brush strokes added to the mask (*grid* pixels; a grid other than
        the fixed image grid needs *section* to carry the strokes over)."""
        painted = self._brushed(strokes, radius_um, grid, section)
        return self._made(np.maximum(self.weights, painted), f"{self.source} + painted")

    def erase(
        self,
        strokes: Any,
        *,
        radius_um: float,
        grid: CoordinateSpace | str | Grid = CoordinateSpace.FIXED,
        section: Section | None = None,
    ) -> SectionMask:
        """Brush strokes taken out of the mask."""
        painted = self._brushed(strokes, radius_um, grid, section)
        return self._made(self.weights * (1.0 - painted), f"{self.source} - erased")

    def _brushed(
        self,
        strokes: Any,
        radius_um: float,
        grid: CoordinateSpace | str | Grid,
        section: Section | None,
    ) -> np.ndarray:
        try:
            lines = strokes_of(strokes)
        except (TypeError, ValueError) as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        if str(grid) != CoordinateSpace.FIXED:
            if section is None or section.id != self.section_id:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "strokes off the fixed image grid need the mask's section to carry them over",
                )
            lines = [_on_fit(section, line, grid) for line in lines]
        try:
            return brush_mask(self.shape, lines, float(radius_um) / self.um_per_px).astype(
                np.float32
            )
        except ValueError as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc


def _inside(value: Any) -> Any:
    """*value* with every :class:`SectionMask` in it, nested in lists, tuples and dicts, as its
    bool pixels."""
    if isinstance(value, SectionMask):
        return value.inside
    if isinstance(value, list | tuple):
        return type(value)(_inside(one) for one in value)
    if isinstance(value, dict):
        return {key: _inside(one) for key, one in value.items()}
    return value


def as_section_mask(mask: Any, section: Section) -> SectionMask:
    """*mask* (a :class:`SectionMask` of *section*, or a bool / 0..1 array on
    its fixed image grid, 1 in the mask) as a :class:`SectionMask`."""
    if isinstance(mask, SectionMask):
        if mask.section_id != section.id:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"the mask belongs to {mask.section_id}, not {section.id}",
            )
        return mask
    if isinstance(mask, np.ndarray):
        return SectionMask.from_array(section, mask)
    raise RefusedError(
        RefusalCode.BAD_ARGUMENT,
        "a section mask is a SectionMask or a (rows, cols) array on the section's fixed image grid",
    )


PlaneMask = Callable[["Section", "AtlasPlanes"], np.ndarray]


@dataclass(frozen=True, eq=False)
class AtlasMask:
    """A set of the atlas's pixels on a section's native atlas plane: what a fit
    compares there.

    It is worked out on the plane a fit asks it for (:meth:`on`: the section's own, or
    the candidate plane a fit runs at): whole regions (with their hemisphere sides)
    hold on every plane, pixels painted or given as an array on one section's own
    plane only.

    Attributes
    ----------
    pixels
        ``(section, planes) -> bool (rows, cols)``: the mask on that section's
        native grid at *planes* (one atlas plane).
    section_id
        The section whose plane painted pixels lie on, or None when the mask holds on
        every plane.
    source
        How it was made, in words.
    """

    pixels: PlaneMask = field(repr=False)
    section_id: str | None = None
    source: str = ""

    @classmethod
    def full(cls) -> AtlasMask:
        """Every atlas pixel."""
        return cls(lambda section, planes: np.ones(_grid(planes), dtype=bool), None, "full")

    @classmethod
    def empty(cls) -> AtlasMask:
        """No atlas pixel."""
        return cls(lambda section, planes: np.zeros(_grid(planes), dtype=bool), None, "empty")

    @classmethod
    def from_regions(cls, regions: RegionSet) -> AtlasMask:
        """The pixels of *regions* (their sides applied) on every plane;
        ``~AtlasMask.from_regions(lost)`` leaves them out, ``.dilate(um)``
        widens them."""

        def pixels(section: Section, planes: AtlasPlanes) -> np.ndarray:
            return np.asarray(planes.mask(regions), dtype=bool).reshape(_grid(planes))

        return cls(pixels, None, "regions " + ", ".join(regions.names))

    @classmethod
    def damage(cls, section: Section) -> AtlasMask:
        """The damage marked on *section* (``mark_damage``: its regions, their sides applied, a
        side of the picture read through the section's placement), on any plane the mask is
        asked for. ``~AtlasMask.damage(s)`` is the atlas a fit of your own compares, and
        ``.dilate(damage_margin_um(s))`` the zone LangSlice's own damage-aware fits leave out.
        Empty while nothing is marked. On a plane of your own, ``planes.mask(s.damaged_regions)``
        gives the regions too (hemisphere sides only)."""
        from langslice.core.atlas.sampling import ANNOTATION
        from langslice.core.geometry.affine import IDENTITY_PARAMS
        from langslice.core.sections.damage import exclusions
        from langslice.job.section import linear_frame

        def pixels(on: Section, planes: AtlasPlanes) -> np.ndarray:
            record = on.reach.records.get(on.id)
            _, marked = exclusions(record)
            if not marked:
                return np.zeros(_grid(planes), dtype=bool)
            lost = RegionSet.of(on.reach.run.workspace.atlas, marked)
            identity = linear_frame(on.reach, record, IDENTITY_PARAMS)
            to_fit = identity.placement.plane_to_pixels(identity.spacing_mm)
            labels = np.asarray(planes.sample(ANNOTATION, order=0)).reshape(_grid(planes))
            return np.asarray(lost.mask(labels, lost.sides_on(planes, to_fit)), dtype=bool)

        return cls(pixels, None, f"damage marked on {section.id}")

    @classmethod
    def from_array(cls, section: Section, array: Any) -> AtlasMask:
        """A mask of your own on *section*'s native atlas plane (bool,
        ``section.plane.grid_shape``)."""
        held = np.asarray(array, dtype=bool)
        if held.shape != _native_shape(section):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"a native-plane mask is {_native_shape(section)}; got {held.shape}",
            )
        return cls(lambda _section, _planes: held, section.id, "array")

    @classmethod
    def from_brush(
        cls,
        section: Section,
        strokes: Any,
        *,
        radius_um: float,
        grid: CoordinateSpace | str | Grid = CoordinateSpace.NATIVE,
    ) -> AtlasMask:
        """Painted on *section*'s native atlas plane (strokes in *grid*: the
        native plane, or any section coordinate space carried through its registration)."""
        return cls.from_array(section, _brushed_native(section, strokes, radius_um, grid))

    @classmethod
    def from_polygon(
        cls,
        section: Section,
        points: Any,
        *,
        grid: CoordinateSpace | str | Grid = CoordinateSpace.NATIVE,
    ) -> AtlasMask:
        """Inside a polygon on *section*'s native atlas plane."""
        inside = polygon_mask(_native_shape(section), _on_native(section, points, grid))
        return replace(cls.from_array(section, inside), source="polygon")

    def on(self, section: Section, planes: AtlasPlanes | None = None) -> np.ndarray:
        """Bool ``(rows, cols)`` on *section*'s native atlas grid at *planes* (None: the
        section's own plane): what the fit compares there. A mask with pixels painted or
        given on one section's own plane refuses another section, or another plane
        (``PRECONDITION``): those pixels are not anatomy that moves with the plane.
        """
        held = section.plane if planes is None else planes
        if self.section_id is not None:
            if self.section_id != section.id:
                raise RefusedError(
                    RefusalCode.PRECONDITION,
                    f"this atlas mask holds on {self.section_id}'s plane, not {section.id}'s",
                )
            if planes is not None and not _same_plane(planes, section.plane):
                raise RefusedError(
                    RefusalCode.PRECONDITION,
                    f"this atlas mask was painted on {section.id}'s own plane, not on the "
                    "candidate plane: make it from regions, or paint it on that plane",
                )
        return np.asarray(self.pixels(section, held), dtype=bool)

    def _joined(
        self, other: AtlasMask, join: Callable[[np.ndarray, np.ndarray], np.ndarray], word: str
    ) -> AtlasMask:
        if self.section_id and other.section_id and self.section_id != other.section_id:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, "masks on two sections' planes do not combine"
            )
        first, second = self.pixels, other.pixels
        return AtlasMask(
            lambda section, planes: join(first(section, planes), second(section, planes)),
            self.section_id or other.section_id,
            f"{self.source} {word} {other.source}",
        )

    def __or__(self, other: AtlasMask) -> AtlasMask:
        return self._joined(other, np.logical_or, "|")

    def __and__(self, other: AtlasMask) -> AtlasMask:
        return self._joined(other, np.logical_and, "&")

    def __sub__(self, other: AtlasMask) -> AtlasMask:
        return self._joined(other, lambda a, b: a & ~b, "-")

    def __invert__(self) -> AtlasMask:
        held = self.pixels
        return replace(
            self, pixels=lambda section, planes: ~held(section, planes), source=f"~({self.source})"
        )

    def dilate(self, um: float) -> AtlasMask:
        """Dilated by *um* micrometres of atlas (negative erodes)."""
        held = self.pixels

        def pixels(section: Section, planes: AtlasPlanes) -> np.ndarray:
            radius = float(um) / float(min(planes.px_um))
            return grown(held(section, planes), radius) >= 0.5

        return replace(self, pixels=pixels, source=f"{self.source} dilated {um} um")

    def erode(self, um: float) -> AtlasMask:
        """Eroded by *um* micrometres of atlas."""
        return self.dilate(-float(um))

    def paint(
        self,
        section: Section,
        strokes: Any,
        *,
        radius_um: float,
        grid: Any = CoordinateSpace.NATIVE,
    ) -> AtlasMask:
        """Brush strokes added on *section*'s native plane."""
        return self | AtlasMask.from_brush(section, strokes, radius_um=radius_um, grid=grid)

    def erase(
        self,
        section: Section,
        strokes: Any,
        *,
        radius_um: float,
        grid: Any = CoordinateSpace.NATIVE,
    ) -> AtlasMask:
        """Brush strokes taken out on *section*'s native plane."""
        return self - AtlasMask.from_brush(section, strokes, radius_um=radius_um, grid=grid)


def damage_marked(section: Section) -> np.ndarray | None:
    """:meth:`AtlasMask.damage` on *section*'s own native plane; None while nothing is marked."""
    return AtlasMask.damage(section).on(section) if section.damaged_regions else None


def damage_zone(section: Section) -> np.ndarray | None:
    """The marked damage widened by :func:`damage_margin_um`, on *section*'s own native plane:
    what LangSlice's damage-aware fits leave out; None while nothing is marked."""
    if not section.damaged_regions:
        return None
    return AtlasMask.damage(section).dilate(damage_margin_um(section)).on(section)


def damage_margin_um(section: Section) -> float:
    """The margin LangSlice's damage-aware fits leave around marked damage, um at the atlas's
    brain size."""
    from langslice.core.atlas.brain_size import brain_scale

    return round(
        float(DAMAGE_MARGIN_MM * brain_scale(section.reach.run.workspace.atlas)) * 1000.0, 1
    )


def _grid(planes: AtlasPlanes) -> tuple[int, int]:
    rows, cols = planes.grid_shape
    return int(rows), int(cols)


def _same_plane(first: AtlasPlanes, second: AtlasPlanes) -> bool:
    return bool(np.allclose(np.asarray(first.pixel_to_um()), np.asarray(second.pixel_to_um())))


def _brushed_native(section: Section, strokes: Any, radius_um: float, grid: Any) -> np.ndarray:
    try:
        lines = [_on_native(section, line, grid) for line in strokes_of(strokes)]
        radius = float(radius_um) / float(min(section.plane.px_um))
        return brush_mask(_native_shape(section), lines, radius)
    except (TypeError, ValueError) as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc


def _native_shape(section: Section) -> tuple[int, int]:
    rows, cols = section.plane.grid_shape
    return int(rows), int(cols)


def _on_native(section: Section, points: Any, grid: Any) -> np.ndarray:
    return np.asarray(
        section.transform_points(points, src=grid, dst=CoordinateSpace.NATIVE), dtype=np.float64
    )


@dataclass(frozen=True)
class RegionCoverage:
    """One region entry on a section: the area its footprint covers there (mm2 of tissue
    scale) and the share of it that lies on the tissue.
    """

    name: str
    area_mm2: float
    covered: float


def region_coverage(
    section: Section,
    regions: RegionSet,
    *,
    tissue: Any,
    proposal: Proposal | None = None,
) -> list[RegionCoverage]:
    """How much of each entry of *regions* the section's tissue covers, through the
    section's registration (or *proposal*), hemisphere sides applied: a region the
    placement puts on the section with little tissue under it is one the cut lost
    (``mark_damage``), or one placed in the wrong place. *tissue* is the caller's own
    (a :class:`SectionMask` or a fixed image grid array): nothing here cuts one.
    """
    height, width = _shape(section)
    native = section.transform_points(
        _grid_points(width, height), src="fixed", dst="native", proposal=proposal
    )
    planes = section.plane_of(proposal)
    footprints = np.asarray(planes.masks(regions, xy=native, xy_per_plane=False)).reshape(
        len(regions.entries), height, width
    )
    on_tissue = as_section_mask(tissue, section).weights
    px_mm2 = (section.spacing_um / 1000.0) ** 2
    found: list[RegionCoverage] = []
    for region, footprint in zip(regions.entries, footprints, strict=True):
        area = float(footprint.sum())
        covered = float(on_tissue[footprint].sum() / area) if area else float("nan")
        found.append(RegionCoverage(region.entry, area * px_mm2, covered))
    return found


def _split_pieces(inside: np.ndarray, radius_px: float, least_px: float) -> tuple[np.ndarray, int]:
    """``(labels, count)`` of *inside* split where a bridge is narrower than twice *radius_px*."""
    import cv2
    from scipy import ndimage

    tissue = inside.astype(bool)
    cores = cv2.erode(tissue.astype(np.uint8), disk(max(1.0, radius_px))).astype(bool)
    found, cut = cv2.connectedComponents(cores.astype(np.uint8), connectivity=8)
    labels = np.asarray(cut, dtype=np.int64)
    sizes = np.bincount(labels.ravel(), minlength=int(found))
    keep = sizes >= least_px
    keep[0] = False
    kept = np.where(keep[labels], labels, 0)
    if not kept.any():
        found, whole = cv2.connectedComponents(tissue.astype(np.uint8), connectivity=8)
        return np.asarray(whole), int(found) - 1
    nearest = np.asarray(
        ndimage.distance_transform_edt(kept == 0, return_distances=False, return_indices=True)
    )
    owner = kept[nearest[0], nearest[1]]
    relabelled = np.where(tissue, owner, 0)
    ids = np.unique(relabelled[relabelled > 0])
    lookup = np.zeros(int(relabelled.max()) + 1, dtype=np.int32)
    lookup[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return lookup[relabelled], len(ids)


def pieces_deformation(
    section: Section,
    moves: list[tuple[Any, Any]],
    *,
    note: str = "",
) -> Proposal:
    """A deformation that carries each tissue piece by its own map, as a proposal, not
    written: *moves* pairs a piece (a :class:`SectionMask` of the piece, as
    :meth:`SectionMask.pieces` makes, or a fixed image grid array) with its map from fixed image
    grid pixels to native atlas pixels: a 2x3 matrix (the form ``section.transform_from``
    takes), or an ``(H, W, 2)`` map on the fixed image grid (a deformation proposal's ``map``,
    a field of your own). Inside a piece its own map holds. The ground between is a
    log-Euclidean polyaffine transform (:mod:`langslice.core.geometry.polyaffine`): each piece's
    affine (an ``(H, W, 2)`` map's own least-squares affine over the piece) is turned along its
    logarithm and the ground follows the flow that blends them, so the pieces' affines never
    fold the ground between and the inverse is that flow run backwards; what an ``(H, W, 2)``
    map adds to its affine is blended in before the flow by the same weights. A piece is drawn
    where its map carries it, past the section's linear placement too. DISPLACEMENT_OUTSIZED
    counts only what the maps add to the pieces' affines: a piece moved on purpose is not
    outsized. ``BAD_ARGUMENT`` for a map of another shape, not finite, or one that mirrors a
    piece or turns it by half a turn (a flow cannot), and for an empty piece.
    """
    from langslice.core.geometry.polyaffine import Polyaffine
    from langslice.job.proposal import map_proposal

    if not moves:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "give at least one (piece, map) pair")
    height, width = _shape(section)
    to_native = np.vstack([np.asarray(section.fixed_to_moving, dtype=np.float64), [0, 0, 1]])
    to_section = np.linalg.inv(to_native)
    grid = _grid_points(width, height)
    insides: list[np.ndarray] = []
    affines: list[np.ndarray] = []
    rests: list[np.ndarray | None] = []
    for piece, move in moves:
        inside = as_section_mask(piece, section).inside
        held = _checked_move(move, (height, width))
        insides.append(inside)
        if held.ndim == 2:
            affines.append(to_section @ _homogeneous(held))
            rests.append(None)
            continue
        on_section = held @ to_section[:2, :2].T + to_section[:2, 2]
        affine = _fitted_affine(grid[inside], on_section[inside])
        affines.append(affine)
        undone = np.linalg.inv(affine)
        rests.append(on_section @ undone[:2, :2].T + undone[:2, 2] - grid)
    try:
        flow = Polyaffine.of(insides, affines)
    except ValueError as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
    started = grid
    rest_inverse: np.ndarray | None = None
    if any(rest is not None for rest in rests):
        added = np.zeros_like(grid)
        for share, rest in zip(flow.weights(grid), rests, strict=True):
            if rest is not None:
                added += share[..., None] * rest
        started = grid + added
        rest_inverse = invert_px(added, -added)
    carried = flow.carry(started)
    back = flow.carry(grid, inverse=True)
    if rest_inverse is not None:
        back = back + _read_at(rest_inverse, back)
    affine_only = carried if rest_inverse is None else flow.carry(grid)
    return map_proposal(
        section.reach,
        section.reach.records.get(section.id),
        carried @ to_native[:2, :2].T + to_native[:2, 2],
        note=note or "per-piece maps",
        inverse_xy=back,
        initial_xy=affine_only @ to_native[:2, :2].T + to_native[:2, 2],
    )


def _checked_move(move: Any, shape: tuple[int, int]) -> np.ndarray:
    held = np.asarray(move, dtype=np.float64)
    if held.shape not in ((2, 3), (3, 3), (*shape, 2)):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "each map is a 2x3 matrix or an (H, W, 2) map from fixed image grid pixels to "
            f"native atlas pixels, the fixed image grid being {shape}; got {held.shape}",
        )
    if not np.isfinite(held).all():
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "a piece's map is not finite")
    return held


def _homogeneous(matrix: np.ndarray) -> np.ndarray:
    return np.vstack([matrix[:2], [0.0, 0.0, 1.0]])


def _fitted_affine(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The 3x3 least-squares affine from *source* ``(n, 2)`` to *target* points."""
    design = np.column_stack([source, np.ones(len(source))])
    solved = np.linalg.lstsq(design, target, rcond=None)[0]
    return _homogeneous(solved.T)


def _read_at(field: np.ndarray, points: np.ndarray) -> np.ndarray:
    """*field* ``(H, W, 2)`` read bilinearly at *points* ``(H, W, 2)``, its edge held past it."""
    import cv2

    return np.asarray(
        cv2.remap(
            field.astype(np.float32),
            points[..., 0].astype(np.float32),
            points[..., 1].astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ),
        dtype=np.float64,
    )


def masks_picture(
    section: Section,
    mask: SectionMask | None = None,
    atlas_mask: AtlasMask | None = None,
    *,
    planes: AtlasPlanes | None = None,
) -> Picture:
    """The section beside its native atlas plane, each hatched where a fit with *mask* and
    *atlas_mask* leaves it out; not saved.
    """
    from langslice.core.sections.damage import beside

    raster = section.raster(long_edge=max(section.fixed_size))
    left = Image.fromarray(raster.array)
    if mask is not None:
        mask = as_section_mask(mask, section)
        shown = np.asarray(
            Image.fromarray((~mask.inside * 255).astype(np.uint8)).resize(
                left.size, Image.Resampling.NEAREST
            )
        )
        left = hatched(left, shown > 0)
    plane = section.plane if planes is None else planes
    template = np.asarray(plane.sample("template"), dtype=np.float32).reshape(plane.grid_shape)
    top = float(np.percentile(template, 99.5)) or 1.0
    right = Image.fromarray((np.clip(template / top, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    if atlas_mask is not None:
        right = hatched(right, ~atlas_mask.on(section))
    scale = left.height / max(1, right.height)
    right = right.resize(
        (max(1, round(right.width * scale)), left.height), Image.Resampling.BILINEAR
    )
    return Picture(
        beside(left, right),
        sections=(section.id,),
        mode=PICTURE_MODE,
        caption=f"{section.id}: masks",
    )
