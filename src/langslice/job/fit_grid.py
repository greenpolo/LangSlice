"""A section and its atlas on one grid, as plain arrays, for a fit of your own: :class:`FitGrid`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult, after_initial, resampled
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.deformable_record import map_folds

if TYPE_CHECKING:
    from langslice.core.atlas.planes import SlicePlane
    from langslice.job.proposal import Proposal
    from langslice.job.section import Section

UNFOLD_SIGMAS_PX = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
"""The Gaussian widths, in grid pixels, ``proposal(unfold=True)`` smooths a displacement with
in turn until it no longer folds."""
UNFOLD_MIN_AREA = 0.05
"""The least a grid pixel's area may shrink to, against its own, once unfolded."""


@dataclass(frozen=True, eq=False)
class FitGrid:
    """One section and its atlas on one grid, for a registration written in your own code
    (made by ``section.grid(...)``).

    ``images`` holds the section images and ``atlas`` the atlas images, each a float32
    ``(H, W)`` array by name, the atlas read through the section's placement (``start``); a
    pixel of every array is the same point of the section. ``labels`` holds the atlas's
    region ids there (int64). ``mask(m)`` puts any ``SectionMask`` or ``AtlasMask`` on the
    grid. ``spacing_mm`` is a grid pixel's size on the section, ``origin_mm`` pixel
    ``(0, 0)``'s centre in the section's millimetres.

    A fit of your own moves the atlas over the section. It returns, for each grid pixel
    ``p = (x, y)``, the grid point ``m(p)`` the atlas is read at there: ``proposal(affine=A)``
    for ``m(p) = A @ (x, y, 1)`` (2x3, grid pixels), ``proposal(displacement=u)`` for
    ``m(p) = p + u(p)`` (``(H, W, 2)``, ``(dx, dy)`` in grid pixels), both for
    ``A @ (x, y, 1) + u(p)``. That is torch's ``grid_sample`` convention (``affine_grid``
    plus a flow) in pixels. ``proposal`` turns it into a proposal of the section, not
    written: LangSlice converts it to the section's frames, computes the inverse, keeps the
    fold numbers and, with ``unfold=True``, smooths a folding displacement until it no
    longer folds (a proposal's ``stored.warp.record.diagnostics`` holds its
    ``fold_fraction``). ``section.overlay(proposal)`` draws it, ``job.write([...])`` writes it.
    """

    section: Section
    plane: SlicePlane
    start: str
    grid: Image
    initial: Transform
    images: Mapping[str, np.ndarray]
    atlas: Mapping[str, np.ndarray]
    labels: np.ndarray
    digest: str
    _seen: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        """``(H, W)`` of every array of the grid."""
        return (int(self.grid.shape[0]), int(self.grid.shape[1]))

    @property
    def spacing_mm(self) -> float:
        """A grid pixel's size, in the section's millimetres."""
        return float(self.grid.spacing[0])

    @property
    def origin_mm(self) -> tuple[float, float]:
        """Grid pixel ``(0, 0)``'s centre in the section's millimetres, ``(x, y)``."""
        origin = self.grid.origin
        return (float(origin[0]), float(origin[1]))

    def mask(self, mask: Any) -> np.ndarray:
        """*mask* on the grid, bool ``(H, W)``: a ``SectionMask`` of the section (its tissue,
        pieces, regions, a polygon) or an ``AtlasMask`` (``AtlasMask.damage(section)``,
        ``AtlasMask.from_regions(job.atlas.regions([...]))``), the atlas one read through the
        grid's placement as ``atlas`` is."""
        from langslice.job.masks import AtlasMask, SectionMask

        if isinstance(mask, SectionMask):
            return np.asarray(mask.on(self.grid)) >= 0.5
        if isinstance(mask, AtlasMask):
            native = np.asarray(mask.on(self.section), dtype=np.float32)
            frame = _resliced(self.section, self.plane, "annotation").with_array(native)
            return np.asarray(resampled(frame, self.initial, self.grid, order=0)).astype(bool)
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, "mask is a SectionMask or an AtlasMask of the section"
        )

    def points(self, affine: Any = None, displacement: Any = None) -> np.ndarray:
        """``m(p)`` of every grid pixel, ``(H, W, 2)`` grid pixels ``(x, y)``: the identity, or
        *affine* (2x3) and/or *displacement* (``(H, W, 2)``) as :meth:`proposal` reads them."""
        height, width = self.shape
        xs, ys = np.meshgrid(
            np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
        )
        moved = np.stack([xs, ys], axis=-1)
        if affine is not None:
            matrix = np.asarray(affine, dtype=np.float64)
            if matrix.shape == (3, 3):
                matrix = matrix[:2]
            if matrix.shape != (2, 3) or not np.all(np.isfinite(matrix)):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"affine is a finite 2x3 map of grid pixels; got shape {matrix.shape}",
                )
            moved = moved @ matrix[:, :2].T + matrix[:, 2]
        if displacement is not None:
            flow = np.asarray(displacement, dtype=np.float64)
            if flow.shape != (height, width, 2) or not np.all(np.isfinite(flow)):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"displacement is finite ({height}, {width}, 2), (dx, dy) in grid pixels; "
                    f"got shape {flow.shape}",
                )
            moved = moved + flow
        return moved

    def proposal(
        self,
        *,
        affine: Any = None,
        displacement: Any = None,
        unfold: bool = False,
        taper: Any = None,
        method: str = "own fit",
        note: str = "",
        settings: Mapping[str, Any] | None = None,
    ) -> Proposal:
        """Your fit as a proposal of the section, not written: *affine* (2x3) and/or
        *displacement* ``(H, W, 2)``, in grid pixels, the atlas read at
        ``affine @ (x, y, 1) + displacement``. An affine alone is the section's in-plane
        transform; with a displacement the whole map is its deformation over its linear
        placement.

        *unfold* smooths a displacement that folds (a grid pixel whose area turns over) with
        widening Gaussians until no pixel shrinks below 5% of its area; without it a folding
        map is kept as it is, its folds in the record's diagnostics. *taper* weighs the fit over the
        grid's start as ``register(taper=)`` does. *method*, *note* and *settings* (JSON
        values: what your fit ran with) are kept in the record. ``BAD_ARGUMENT`` for neither
        argument or arrays of another shape; ``STALE_INPUT`` at write when the section changed
        since the grid was made.
        """
        if affine is None and displacement is None:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "give affine, displacement or both")
        moved = self.points(affine, displacement)
        unfolded_sigma = None
        if (
            unfold
            and displacement is not None
            and map_folds(moved)["min_area_ratio"] < UNFOLD_MIN_AREA
        ):
            moved, unfolded_sigma = _unfolded(self, affine, displacement)
        spacing = self.spacing_mm
        if displacement is None:
            to_mm = self.grid.affine
            step: Transform = AffineTransform(
                to_mm
                @ np.vstack([np.asarray(affine, np.float64)[:2], [0.0, 0.0, 1.0]])
                @ np.linalg.inv(to_mm)
            )
        else:
            height, width = self.shape
            xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height))
            shift_mm = (moved - np.stack([xs, ys], axis=-1)) * spacing
            step = DisplacementField(self.grid.with_array(shift_mm.astype(np.float64)))
        result = RegistrationResult(
            transform=after_initial(self.initial, step),
            method=str(method),
            parameters=dict(settings or {}),
        )
        record = {
            "grid": {
                "shape": list(self.shape),
                "spacing_mm": spacing,
                "start": self.start,
                "images": list(self.images),
                "atlas": list(self.atlas),
            },
            **({"unfolded_sigma_px": unfolded_sigma} if unfolded_sigma is not None else {}),
        }
        return self.section.proposal_from(
            result,
            None if self.plane == self.section.slice_plane else self.plane,
            note=note or str(method),
            record=record,
            digest=self.digest,
            taper=taper,
        )


def _unfolded(grid: FitGrid, affine: Any, displacement: Any) -> tuple[np.ndarray, float]:
    """The map with *displacement* smoothed by the narrowest Gaussian that leaves no pixel
    below :data:`UNFOLD_MIN_AREA` of its area; the widest when none does."""
    import cv2

    flow = np.asarray(displacement, dtype=np.float32)
    moved = grid.points(affine, flow)
    sigma = 0.0
    for sigma in UNFOLD_SIGMAS_PX:
        smooth = np.stack(
            [cv2.GaussianBlur(flow[..., k], (0, 0), sigma) for k in range(2)], axis=-1
        )
        moved = grid.points(affine, smooth)
        if map_folds(moved)["min_area_ratio"] >= UNFOLD_MIN_AREA:
            break
    return moved, float(sigma)


def _resliced(section: Section, plane: SlicePlane, name: str) -> Image:
    """The atlas image *name* cut at *plane*, on its native pixels in atlas micrometres."""
    from langslice.job.atlas import Atlas

    return Atlas(section.reach.run, section.reach.records).reslice(plane, name)


def _target(section: Section, size: int | None, square: bool) -> Image:
    """The grid: the section's fit grid, or *size* pixels on its long edge (both edges with
    *square*), covering the whole section."""
    width, height = section.fit_size
    step = section.mm_per_px
    if size is None:
        if square:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "square needs a size")
        return Image.from_spacing(np.zeros((height, width), np.float32), (step, step))
    count = int(size)
    if count < 8:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, f"size is 8 pixels or more; got {size}")
    spacing = step * max(width, height) / count
    columns = count if square else max(1, round(width * step / spacing))
    rows = count if square else max(1, round(height * step / spacing))
    centre = np.array([(width - 1) * step / 2.0, (height - 1) * step / 2.0])
    origin = centre - spacing * (np.array([columns, rows], dtype=np.float64) - 1.0) / 2.0
    affine = np.array([[spacing, 0.0, origin[0]], [0.0, spacing, origin[1]], [0.0, 0.0, 1.0]])
    return Image.grid((rows, columns), affine)


def _onto(image: Image, transform: Transform, grid: Image, *, order: int = 1) -> np.ndarray:
    """*image* read at *transform* of every pixel of *grid*, smoothed first by the share it
    shrinks by so a coarse grid does not alias."""
    import cv2

    values = np.asarray(image.array, dtype=np.float32)
    if order == 1:
        here = float(np.abs(image.spacing[0]))
        ahead = transform.transform_points(
            grid.index_to_physical(np.array([[0.0, 0.0], [1.0, 0.0]]))
        )
        reach = float(np.linalg.norm(ahead[1] - ahead[0]))
        shrink = reach / here if here > 0 else 1.0
        if shrink > 1.5:
            values = cv2.GaussianBlur(values, (0, 0), 0.4 * shrink)
    return np.asarray(resampled(image.with_array(values), transform, grid, order=order))


def make_grid(
    section: Section,
    *,
    size: int | None = None,
    square: bool = False,
    images: Sequence[str] = ("preprocessed",),
    atlas: Sequence[str] = ("nissl",),
    start: str = "linear",
) -> FitGrid:
    """:meth:`Section.grid`'s grid."""
    from langslice.job.proposal import digest_now

    if start not in ("linear", "current"):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "start is 'linear' or 'current'")
    reach = section.reach
    digest = digest_now(reach, reach.records.get(section.id))
    plane = section.slice_plane
    initial = section.transform(deformation=True) if start == "current" else section.transform()
    grid = _target(section, size, square)
    identity = AffineTransform.identity(2)
    section_arrays = {name: _onto(section.image(name), identity, grid) for name in images}
    atlas_arrays = {name: _onto(_resliced(section, plane, name), initial, grid) for name in atlas}
    labels = _onto(_resliced(section, plane, "annotation"), initial, grid, order=0)
    return FitGrid(
        section=section,
        plane=plane,
        start=start,
        grid=grid,
        initial=initial,
        images=section_arrays,
        atlas=atlas_arrays,
        labels=np.asarray(labels).astype(np.int64),
        digest=digest,
    )
