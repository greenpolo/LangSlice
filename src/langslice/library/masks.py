"""What a fit leaves out, on both sides: :class:`SectionMask` and :class:`AtlasMask`.

A fit compares a section (fixed) with the atlas placed on it (moving). Some of
the section is not there to compare (a tear, a fold, debris, tissue past the
scan's edge) and some of the atlas has no tissue to match (a region the cut
lost). The section mask says which fit-grid pixels of the section to leave out;
the atlas mask says which atlas pixels to leave out, by region (with its
hemisphere side) and by pixels painted on the section's atlas plane. Both are
inputs of a fit, never a registration: making one writes nothing.

Both use one polarity, ``True`` (or 1.0) for left out, and are built from
regions, the tissue mask, polygons, brush strokes or plain arrays, in any frame
``section.map_points`` knows, and combine with ``|``, ``&``, ``-`` and ``~``.
Brush radii and grow/shrink distances are micrometres of tissue.
:func:`masks_picture` shows both side by side, so they can be seen to match.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.atlas.regions import RegionSet
from langslice.core.fits.deformable.masks import EXCLUSION_MARGIN_MM
from langslice.core.geometry.frames import Frame
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.sections.mask_shapes import (
    brush_mask,
    grown,
    hatched,
    polygon_mask,
    strokes_of,
)
from langslice.library.picture import Picture, drawn

if TYPE_CHECKING:
    from langslice.core.atlas.planes import AtlasPlanes
    from langslice.library.proposal import Proposal
    from langslice.library.section import Section, SectionRaster

PICTURE_MODE = "masks"


def _grid_points(width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return np.stack([x, y], axis=-1)


def _on_fit(section: Section, points: Any, grid: Frame | str | SectionRaster) -> np.ndarray:
    return np.asarray(section.map_points(points, src=grid, dst=Frame.FIT), dtype=np.float64)


def _shape(section: Section) -> tuple[int, int]:
    width, height = section.fit_size
    return int(height), int(width)


@dataclass(frozen=True, eq=False)
class SectionMask:
    """The section pixels a fit leaves out, on the section's fit grid.

    Attributes
    ----------
    section_id
        The section it belongs to.
    excluded
        ``(rows, cols)`` float32 on the fit grid, 1.0 where the fit leaves
        the pixel out and 0.0 where it compares it; values between weigh it.
    um_per_px
        Micrometres of one fit-grid pixel.
    source
        How it was made, in words.
    """

    section_id: str
    excluded: np.ndarray = field(repr=False)
    um_per_px: float
    source: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        """``(rows, cols)`` of the fit grid."""
        return int(self.excluded.shape[0]), int(self.excluded.shape[1])

    @property
    def left_out(self) -> np.ndarray:
        """Bool: the pixels at least half left out."""
        return self.excluded >= 0.5

    @property
    def weights(self) -> np.ndarray:
        """How much each pixel counts in a fit, ``1 - excluded``."""
        return 1.0 - self.excluded

    @property
    def excluded_fraction(self) -> float:
        """The share of the grid left out."""
        return float(self.excluded.mean()) if self.excluded.size else 0.0

    def _made(self, excluded: np.ndarray, source: str) -> SectionMask:
        values = np.clip(np.asarray(excluded, dtype=np.float32), 0.0, 1.0)
        return replace(self, excluded=values, source=source)

    @classmethod
    def empty(cls, section: Section) -> SectionMask:
        """Nothing left out."""
        return cls(section.id, np.zeros(_shape(section), np.float32), section.fit_um_per_px)

    @classmethod
    def outside_tissue(
        cls, section: Section, *, image: str = "preprocessed", soft: bool = False
    ) -> SectionMask:
        """Everything but the tissue, as LangSlice's tissue mask finds it."""
        tissue = np.asarray(section.tissue_mask(image=image, grid="fit", soft=soft), np.float32)
        return cls(section.id, 1.0 - tissue, section.fit_um_per_px, f"outside tissue ({image})")

    @classmethod
    def unobserved(cls, section: Section, *, edge_um: float = 100.0) -> SectionMask:
        """The band *edge_um* wide along the section image's own border: a
        crop edge, or a cut medial edge, where the image says nothing about
        where the brain ends. A loss of your own counts it as neither tissue
        nor background; paint more of it (a medial cut inside the image) with
        :meth:`paint`."""
        height, width = _shape(section)
        band = max(1, round(float(edge_um) / section.fit_um_per_px))
        y, x = np.mgrid[0:height, 0:width]
        edge = (x < band) | (x >= width - band) | (y < band) | (y >= height - band)
        return cls(
            section.id, edge.astype(np.float32), section.fit_um_per_px, f"image edge {edge_um:g} um"
        )

    @classmethod
    def seen_background(
        cls, section: Section, *, image: str = "preprocessed", edge_um: float = 100.0
    ) -> SectionMask:
        """The background the image shows: outside the tissue and away from
        the image's border (:meth:`unobserved`), 1.0 where it is. With
        ``outside_tissue`` and ``unobserved`` it splits the section into
        tissue, seen background and unobserved."""
        outside = cls.outside_tissue(section, image=image)
        seen = outside - cls.unobserved(section, edge_um=edge_um)
        return replace(seen, source=f"seen background ({image})")

    @classmethod
    def pieces(
        cls, section: Section, *, min_area_mm2: float = 0.5, image: str = "preprocessed"
    ) -> list[SectionMask]:
        """The tissue's separate pieces (LangSlice's tissue mask, connected
        parts of at least *min_area_mm2*), largest first, each a mask that
        leaves out everything but that piece: a detached piece's own fit, or
        :func:`pieces_deformation`, starts from one."""
        import cv2

        tissue = np.asarray(section.tissue_mask(image=image, grid="fit"), dtype=np.uint8)
        found, labels = cv2.connectedComponents(tissue, connectivity=8)
        count = int(found) - 1
        px_mm2 = (section.fit_um_per_px / 1000.0) ** 2
        sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:] * px_mm2
        order = [int(k) + 1 for k in np.argsort(-sizes) if sizes[k] >= min_area_mm2]
        return [
            cls(
                section.id,
                (labels != k).astype(np.float32),
                section.fit_um_per_px,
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
        native = section.map_points(
            _grid_points(width, height), src="fit", dst="native", proposal=proposal
        )
        planes = section.plane_of(proposal)
        covered = planes.mask(regions, xy=native, xy_per_plane=False)
        return cls(
            section.id,
            np.asarray(covered, dtype=np.float32).reshape(height, width),
            section.fit_um_per_px,
            "regions " + ", ".join(regions.names),
        )

    @classmethod
    def from_polygon(
        cls, section: Section, points: Any, *, grid: Frame | str | SectionRaster = Frame.FIT
    ) -> SectionMask:
        """Inside a polygon whose vertices are pixels of *grid*."""
        inside = polygon_mask(_shape(section), _on_fit(section, points, grid))
        return cls(section.id, inside.astype(np.float32), section.fit_um_per_px, "polygon")

    @classmethod
    def from_brush(
        cls,
        section: Section,
        strokes: Any,
        *,
        radius_um: float,
        grid: Frame | str | SectionRaster = Frame.FIT,
    ) -> SectionMask:
        """Painted: every pixel within *radius_um* of the brush *strokes*
        (one ``(N, 2)`` polyline of *grid* pixels, or a list of them)."""
        return cls.empty(section).paint(strokes, radius_um=radius_um, grid=grid)

    @classmethod
    def from_array(
        cls,
        section: Section,
        array: Any,
        *,
        grid: Frame | str | SectionRaster = Frame.FIT,
        invert: bool = False,
    ) -> SectionMask:
        """A mask of your own (bool, or weights in 0..1, 1 left out) on *grid*,
        carried onto the fit grid; *invert* when it marks what to keep."""
        values = np.asarray(array, dtype=np.float32)
        if values.ndim != 2:
            raise Refused(RefusalCode.BAD_ARGUMENT, "a mask array is (rows, cols)")
        height, width = _shape(section)
        if str(grid) == Frame.FIT:
            if values.shape != (height, width):
                raise Refused(
                    RefusalCode.BAD_ARGUMENT,
                    f"a fit-grid mask is {(height, width)}; got {values.shape}",
                )
            held = values
        else:
            import cv2

            source = section.map_points(_grid_points(width, height), src="fit", dst=grid)
            held = cv2.remap(
                values,
                source[..., 0].astype(np.float32),
                source[..., 1].astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
        held = 1.0 - held if invert else held
        return cls(section.id, np.clip(held, 0.0, 1.0), section.fit_um_per_px, "array")

    def _same(self, other: SectionMask) -> None:
        if other.section_id != self.section_id or other.shape != self.shape:
            raise Refused(
                RefusalCode.BAD_ARGUMENT,
                f"masks of different sections: {self.section_id} and {other.section_id}",
            )

    def __or__(self, other: SectionMask) -> SectionMask:
        self._same(other)
        return self._made(
            np.maximum(self.excluded, other.excluded), f"{self.source} | {other.source}"
        )

    def __and__(self, other: SectionMask) -> SectionMask:
        self._same(other)
        return self._made(
            np.minimum(self.excluded, other.excluded), f"{self.source} & {other.source}"
        )

    def __sub__(self, other: SectionMask) -> SectionMask:
        self._same(other)
        return self._made(self.excluded * (1.0 - other.excluded), f"{self.source} - {other.source}")

    def __invert__(self) -> SectionMask:
        return self._made(1.0 - self.excluded, f"~({self.source})")

    def grow(self, um: float) -> SectionMask:
        """Widened by *um* micrometres of tissue (negative shrinks)."""
        return self._made(
            grown(self.excluded, float(um) / self.um_per_px), f"{self.source} grown {um} um"
        )

    def shrink(self, um: float) -> SectionMask:
        """Narrowed by *um* micrometres of tissue."""
        return self.grow(-float(um))

    def paint(
        self,
        strokes: Any,
        *,
        radius_um: float,
        grid: Frame | str | SectionRaster = Frame.FIT,
        section: Section | None = None,
    ) -> SectionMask:
        """Brush strokes added to what is left out (*grid* pixels; a grid other
        than the fit grid needs *section* to carry the strokes over)."""
        painted = self._brushed(strokes, radius_um, grid, section)
        return self._made(np.maximum(self.excluded, painted), f"{self.source} + painted")

    def erase(
        self,
        strokes: Any,
        *,
        radius_um: float,
        grid: Frame | str | SectionRaster = Frame.FIT,
        section: Section | None = None,
    ) -> SectionMask:
        """Brush strokes taken out of what is left out."""
        painted = self._brushed(strokes, radius_um, grid, section)
        return self._made(self.excluded * (1.0 - painted), f"{self.source} - erased")

    def _brushed(
        self,
        strokes: Any,
        radius_um: float,
        grid: Frame | str | SectionRaster,
        section: Section | None,
    ) -> np.ndarray:
        try:
            lines = strokes_of(strokes)
        except (TypeError, ValueError) as exc:
            raise Refused(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        if str(grid) != Frame.FIT:
            if section is None or section.id != self.section_id:
                raise Refused(
                    RefusalCode.BAD_ARGUMENT,
                    "strokes off the fit grid need the mask's section to carry them over",
                )
            lines = [_on_fit(section, line, grid) for line in lines]
        try:
            return brush_mask(self.shape, lines, float(radius_um) / self.um_per_px).astype(
                np.float32
            )
        except ValueError as exc:
            raise Refused(RefusalCode.BAD_ARGUMENT, str(exc)) from exc


@dataclass(frozen=True, eq=False)
class AtlasMask:
    """The atlas a fit leaves out: whole regions (with their sides, and a
    margin around them) and pixels painted on or erased from one section's
    native atlas plane.

    Attributes
    ----------
    regions
        The regions left out, or None.
    margin_um
        The margin left out around *regions*, micrometres; None for
        LangSlice's own (``EXCLUSION_MARGIN_MM`` times the brain's scale).
    section_id
        The section whose native plane the painted pixels lie on, or None.
    painted
        Native-plane pixels added (bool), or None.
    erased
        Native-plane pixels taken out again, regions included (bool), or None.
    source
        How it was made, in words.
    """

    regions: RegionSet | None = None
    margin_um: float | None = None
    section_id: str | None = None
    painted: np.ndarray | None = field(default=None, repr=False)
    erased: np.ndarray | None = field(default=None, repr=False)
    source: str = ""

    @classmethod
    def from_regions(cls, regions: RegionSet, *, margin_um: float | None = None) -> AtlasMask:
        """Whole *regions* (and their margin) left out on every plane."""
        return cls(
            regions=regions, margin_um=margin_um, source="regions " + ", ".join(regions.names)
        )

    @classmethod
    def from_brush(
        cls,
        section: Section,
        strokes: Any,
        *,
        radius_um: float,
        grid: Frame | str | SectionRaster = Frame.NATIVE,
    ) -> AtlasMask:
        """Painted on *section*'s native atlas plane (strokes in *grid*: the
        native plane, or any section frame carried through its registration)."""
        return cls().paint(section, strokes, radius_um=radius_um, grid=grid)

    @classmethod
    def from_polygon(
        cls, section: Section, points: Any, *, grid: Frame | str | SectionRaster = Frame.NATIVE
    ) -> AtlasMask:
        """Inside a polygon on *section*'s native atlas plane."""
        shape = _native_shape(section)
        inside = polygon_mask(shape, _on_native(section, points, grid))
        return cls(section_id=section.id, painted=inside, source="polygon")

    def _plane_of(self, section: Section) -> None:
        if self.section_id is not None and self.section_id != section.id:
            raise Refused(
                RefusalCode.PRECONDITION,
                f"painted atlas pixels hold on {self.section_id}'s plane, not {section.id}'s",
            )

    def on(self, section: Section, *, margin: bool = True) -> np.ndarray:
        """Bool ``(rows, cols)`` on *section*'s native atlas plane: what the fit
        leaves out there, the regions' margin included unless *margin* is False."""
        self._plane_of(section)
        shape = _native_shape(section)
        out = np.zeros(shape, dtype=bool)
        if self.regions is not None and len(self.regions):
            planes = section.plane
            covered = np.asarray(planes.mask(self.regions), dtype=bool).reshape(shape)
            if margin:
                width_um = (
                    EXCLUSION_MARGIN_MM * 1000.0 * _brain_scale(section)
                    if self.margin_um is None
                    else float(self.margin_um)
                )
                covered = grown(covered, width_um / float(min(planes.px_um))) >= 0.5
            out |= covered
        if self.painted is not None:
            out |= self.painted
        if self.erased is not None:
            out &= ~self.erased
        return out

    def _pixels(self, section: Section, strokes: Any, radius_um: float, grid: Any) -> np.ndarray:
        self._plane_of(section)
        try:
            lines = [_on_native(section, line, grid) for line in strokes_of(strokes)]
            radius = float(radius_um) / float(min(section.plane.px_um))
            return brush_mask(_native_shape(section), lines, radius)
        except (TypeError, ValueError) as exc:
            raise Refused(RefusalCode.BAD_ARGUMENT, str(exc)) from exc

    def paint(
        self, section: Section, strokes: Any, *, radius_um: float, grid: Any = Frame.NATIVE
    ) -> AtlasMask:
        """Brush strokes added on *section*'s native plane."""
        brushed = self._pixels(section, strokes, radius_um, grid)
        painted = brushed if self.painted is None else self.painted | brushed
        erased = None if self.erased is None else self.erased & ~brushed
        return replace(self, section_id=section.id, painted=painted, erased=erased)

    def erase(
        self, section: Section, strokes: Any, *, radius_um: float, grid: Any = Frame.NATIVE
    ) -> AtlasMask:
        """Brush strokes taken out on *section*'s native plane, regions included."""
        brushed = self._pixels(section, strokes, radius_um, grid)
        erased = brushed if self.erased is None else self.erased | brushed
        painted = None if self.painted is None else self.painted & ~brushed
        return replace(self, section_id=section.id, painted=painted, erased=erased)

    def __or__(self, other: AtlasMask) -> AtlasMask:
        if self.section_id and other.section_id and self.section_id != other.section_id:
            raise Refused(RefusalCode.BAD_ARGUMENT, "painted pixels of two sections do not combine")
        regions = (
            other.regions
            if self.regions is None
            else self.regions
            if other.regions is None
            else self.regions | other.regions
        )
        painted = _either(self.painted, other.painted)
        return AtlasMask(
            regions=regions,
            margin_um=self.margin_um if self.margin_um is not None else other.margin_um,
            section_id=self.section_id or other.section_id,
            painted=painted,
            erased=_both(self.erased, other.erased),
            source=f"{self.source} | {other.source}",
        )


def _either(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
    if a is None:
        return b
    return a if b is None else a | b


def _both(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
    if a is None or b is None:
        return None
    return a & b


def _native_shape(section: Section) -> tuple[int, int]:
    rows, cols = section.plane.grid_shape
    return int(rows), int(cols)


def _on_native(section: Section, points: Any, grid: Any) -> np.ndarray:
    return np.asarray(section.map_points(points, src=grid, dst=Frame.NATIVE), dtype=np.float64)


def _brain_scale(section: Section) -> float:
    from langslice.core.atlas.brain_size import brain_scale

    return float(brain_scale(section.plane.atlas))


@dataclass(frozen=True)
class RegionCoverage:
    """One region entry on a section: the area its footprint covers there
    (mm2 of tissue scale) and the share of it that lies on the tissue."""

    name: str
    area_mm2: float
    covered: float


def region_coverage(
    section: Section,
    regions: RegionSet,
    *,
    tissue: SectionMask | None = None,
    proposal: Proposal | None = None,
) -> list[RegionCoverage]:
    """How much of each entry of *regions* the section's tissue covers, through
    the section's registration (or *proposal*), hemisphere sides applied: a
    region the placement puts on the section with little tissue under it is
    one the cut lost (``mark_damage``), or one the placement puts in the wrong
    place. *tissue* counts its kept pixels as tissue (default
    :meth:`SectionMask.outside_tissue`, whose kept pixels are the tissue)."""
    height, width = _shape(section)
    native = section.map_points(
        _grid_points(width, height), src="fit", dst="native", proposal=proposal
    )
    planes = section.plane_of(proposal)
    footprints = np.asarray(planes.masks(regions, xy=native, xy_per_plane=False)).reshape(
        len(regions.entries), height, width
    )
    held = SectionMask.outside_tissue(section) if tissue is None else tissue
    on_tissue = held.weights
    px_mm2 = (section.fit_um_per_px / 1000.0) ** 2
    found: list[RegionCoverage] = []
    for region, footprint in zip(regions.entries, footprints, strict=True):
        area = float(footprint.sum())
        covered = float(on_tissue[footprint].sum() / area) if area else float("nan")
        found.append(RegionCoverage(region.entry, area * px_mm2, covered))
    return found


@dataclass(frozen=True)
class _PieceBlend:
    """How :func:`pieces_deformation` fills the ground between pieces: each
    pixel takes each piece's map weighed by one over its distance to the piece
    (fit pixels, plus *soften_px*) to the power *power*; inside a piece its own
    map holds."""

    soften_px: float = 1.0
    power: float = 2.0


PIECE_BLEND = _PieceBlend()


def pieces_deformation(
    section: Section,
    moves: list[tuple[SectionMask, Any]],
    *,
    note: str = "",
) -> Proposal:
    """A deformation that carries each tissue piece by its own map, as a
    proposal, not written: *moves* pairs a piece (a :class:`SectionMask`
    whose kept pixels are the piece, as :meth:`SectionMask.pieces` makes) with
    its 2x3 map from fit-grid pixels to native atlas pixels (the form
    ``section.transform_from`` takes). The ground between pieces blends the
    maps by distance (:data:`PIECE_BLEND`), so the result is one smooth map a
    torn or displaced piece needs and a diffeomorphic warp cannot make. A
    deformation is drawn where the section's linear transform puts the
    section on the atlas, so a piece carried past that footprint is cut off
    at its edge: write a linear transform that covers where every piece goes
    first (the pieces' mean map, or one a little larger)."""
    from scipy import ndimage

    if not moves:
        raise Refused(RefusalCode.BAD_ARGUMENT, "give at least one (piece, map) pair")
    height, width = _shape(section)
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    total = np.zeros((height, width, 2))
    weight_sum = np.zeros((height, width))
    for piece, matrix in moves:
        if piece.section_id != section.id or piece.shape != (height, width):
            raise Refused(
                RefusalCode.BAD_ARGUMENT, f"a piece belongs to {piece.section_id}, not {section.id}"
            )
        to_native = np.asarray(matrix, dtype=np.float64)
        if to_native.shape not in ((2, 3), (3, 3)) or not np.isfinite(to_native).all():
            raise Refused(
                RefusalCode.BAD_ARGUMENT,
                "each map is the 2x3 map from fit-grid pixels to native atlas pixels",
            )
        inside = ~piece.left_out
        distance = np.asarray(ndimage.distance_transform_edt(~inside))
        weight = 1.0 / np.power(distance + PIECE_BLEND.soften_px, PIECE_BLEND.power)
        weight = np.where(inside, 1e12, weight)
        mapped = np.stack(
            [
                to_native[0, 0] * x + to_native[0, 1] * y + to_native[0, 2],
                to_native[1, 0] * x + to_native[1, 1] * y + to_native[1, 2],
            ],
            axis=-1,
        )
        total += weight[..., None] * mapped
        weight_sum += weight
    native = total / weight_sum[..., None]
    return section.deformation_from(native, from_grid="fit", note=note or "per-piece maps")


def masks_picture(
    section: Section,
    mask: SectionMask | None = None,
    atlas_mask: AtlasMask | None = None,
    *,
    planes: AtlasPlanes | None = None,
) -> Picture:
    """The section with *mask* hatched beside its native atlas plane with
    *atlas_mask* hatched, not saved: ``job.pictures.show`` saves it."""
    from langslice.core.sections.damage import beside

    raster = section.raster(long_edge=max(section.fit_size))
    left = Image.fromarray(raster.array)
    if mask is not None:
        if mask.section_id != section.id:
            raise Refused(RefusalCode.BAD_ARGUMENT, "the mask belongs to another section")
        shown = np.asarray(
            Image.fromarray((mask.left_out * 255).astype(np.uint8)).resize(
                left.size, Image.Resampling.NEAREST
            )
        )
        left = hatched(left, shown > 0)
    plane = section.plane if planes is None else planes
    template = np.asarray(plane.sample("template"), dtype=np.float32).reshape(plane.grid_shape)
    top = float(np.percentile(template, 99.5)) or 1.0
    right = Image.fromarray((np.clip(template / top, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    if atlas_mask is not None:
        right = hatched(right, atlas_mask.on(section))
    scale = left.height / max(1, right.height)
    right = right.resize(
        (max(1, round(right.width * scale)), left.height), Image.Resampling.BILINEAR
    )
    from langslice.core.pictures.drawn import PictureNote

    return drawn(
        beside(left, right),
        PictureNote(sections=(section.id,), mode=PICTURE_MODE, caption=f"{section.id}: masks"),
    )
