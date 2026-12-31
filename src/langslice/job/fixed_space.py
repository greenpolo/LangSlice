"""A section's fixed image space, with the atlas resampled into it, as plain arrays for a
registration of your own: :class:`FixedSpace`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult, after_initial, resampled
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.core.geometry.unfolding import folds
from langslice.core.geometry.unfolding import unfold as unfold_points
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.given_images import fixed_image_from, moving_image_from

if TYPE_CHECKING:
    from langslice.core.atlas.planes import SlicePlane
    from langslice.job.registration import Registration
    from langslice.job.section import Section


@dataclass(frozen=True, eq=False)
class FixedSpace:
    """A section's fixed image space, for a registration written in your own code (made by
    ``section.fixed_space(...)``): the section is the fixed image, the atlas the moving one.

    ``fixed`` holds the section images and ``moving`` the atlas images resampled into this
    space through the initial transform (the section's linear placement, or with its
    deformation: ``initial_transform="current"``), each a float32 ``(H, W)`` array by name;
    ``labels`` holds the atlas's label image resampled the same way (int64 region ids).
    ``mask(m)`` resamples any ``SectionMask`` or ``AtlasMask`` into the space, and
    ``job.atlas.regions(names).mask(space.labels)`` gives regions by name. The space is the
    reference image ``reference``: ``spacing_mm`` and ``origin_mm`` in the section's
    millimetres; ``section.transform_points(xy, src=space.reference, dst=...)`` takes its
    pixels to any coordinate space (``"fixed"`` image pixels, ``"native"`` atlas pixels,
    ``"atlas_um"``) and back with ``src``/``dst`` swapped.

    Your registration returns, for each pixel ``p = (x, y)`` of the space, the point the
    moving image is sampled at: an affine ``A`` (2x3) for ``A @ (x, y, 1)``, a displacement
    field ``u`` (``(H, W, 2)``, ``(dx, dy)``) for ``p + u(p)``, or both for
    ``A @ (x, y, 1) + u(p)``, all in pixels of the space: torch's ``grid_sample`` convention
    (``affine_grid`` plus a displacement field) in pixels. :meth:`registration` turns it into a
    registration of the section, not written: LangSlice composes it with the initial transform,
    computes its inverse and keeps its folding (the share of pixels with a Jacobian
    determinant of 0 or less) in the record's ``diagnostics``. ``section.overlay(registration)``
    draws it and ``job.write([registration])`` writes it.
    """

    section: Section
    plane: SlicePlane
    reference: Image
    initial_transform: Transform
    initial: str
    fixed: Mapping[str, np.ndarray]
    moving: Mapping[str, np.ndarray]
    labels: np.ndarray
    digest: str

    @property
    def shape(self) -> tuple[int, int]:
        """``(H, W)`` of every array of the space."""
        return (int(self.reference.shape[0]), int(self.reference.shape[1]))

    @property
    def spacing_mm(self) -> float:
        """A pixel's size, in the section's millimetres."""
        return float(self.reference.spacing[0])

    @property
    def origin_mm(self) -> tuple[float, float]:
        """Pixel ``(0, 0)``'s centre in the section's millimetres, ``(x, y)``."""
        origin = self.reference.origin
        return (float(origin[0]), float(origin[1]))

    def mask(self, mask: Any) -> np.ndarray:
        """*mask* resampled into the space, bool ``(H, W)``: a ``SectionMask`` of the section
        (its tissue, pieces, regions, a polygon) or an ``AtlasMask`` (``AtlasMask.damage(
        section)``, ``AtlasMask.from_regions(job.atlas.regions([...]))``), the atlas one
        through the initial transform as ``moving`` is."""
        from langslice.job.masks import AtlasMask, SectionMask

        if isinstance(mask, SectionMask):
            return np.asarray(mask.on(self.reference)) >= 0.5
        if isinstance(mask, AtlasMask):
            native = np.asarray(mask.on(self.section), dtype=np.float32)
            plane = _resliced(self.section, self.plane, "annotation").with_array(native)
            on_space = resampled(plane, self.initial_transform, self.reference, order=0)
            return np.asarray(on_space).astype(bool)
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, "mask is a SectionMask or an AtlasMask of the section"
        )

    def transformed_points(self, affine: Any = None, displacement_field: Any = None) -> np.ndarray:
        """Where every pixel of the space samples the moving image, ``(H, W, 2)`` pixels
        ``(x, y)``: the identity, or *affine* (2x3) and/or *displacement_field*
        (``(H, W, 2)``) as :meth:`registration` reads them."""
        height, width = self.shape
        xs, ys = np.meshgrid(
            np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
        )
        points = np.stack([xs, ys], axis=-1)
        if affine is not None:
            matrix = np.asarray(affine, dtype=np.float64)
            if matrix.shape == (3, 3):
                matrix = matrix[:2]
            if matrix.shape != (2, 3) or not np.all(np.isfinite(matrix)):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"affine is a finite 2x3 matrix in pixels of the space; got {matrix.shape}",
                )
            points = points @ matrix[:, :2].T + matrix[:, 2]
        if displacement_field is not None:
            field = np.asarray(displacement_field, dtype=np.float64)
            if field.shape != (height, width, 2) or not np.all(np.isfinite(field)):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"displacement_field is finite ({height}, {width}, 2), (dx, dy) in pixels "
                    f"of the space; got {field.shape}",
                )
            points = points + field
        return points

    def registration(
        self,
        *,
        affine: Any = None,
        displacement_field: Any = None,
        unfold: bool = False,
        taper: Any = None,
        method: str = "own registration",
        note: str = "",
        settings: Mapping[str, Any] | None = None,
    ) -> Registration:
        """Your registration as a registration of the section, not written: *affine* (2x3) and/or
        *displacement_field* ``(H, W, 2)``, in pixels of the space, the moving image sampled
        at ``affine @ (x, y, 1) + displacement_field``. An affine alone is the section's
        in-plane transform; with a displacement field the whole transform is its deformation
        over its linear placement.

        *unfold* smooths a folding displacement field (a Jacobian determinant of 0 or less) around
        its folds only, with widening Gaussians until every pixel's Jacobian determinant is at least
        5% of the median; without it a folding field is kept as it is. *taper* weighs the
        registration against the initial transform as ``register(taper=)`` does. *method*, *note*
        and *settings* (JSON values: what your registration ran with) are kept in the record.
        ``BAD_ARGUMENT`` for neither argument or arrays of another shape; ``STALE_INPUT`` at write
        when the section changed since the space was made.
        """
        if affine is None and displacement_field is None:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "give affine, displacement_field or both")
        points = self.transformed_points(affine, displacement_field)
        unfolded_sigma = None
        if unfold and displacement_field is not None and folds(points):
            points, unfolded_sigma = unfold_points(points, self.transformed_points(affine))
        spacing = self.spacing_mm
        if displacement_field is None:
            to_mm = self.reference.affine
            step: Transform = AffineTransform(
                to_mm
                @ np.vstack([np.asarray(affine, np.float64)[:2], [0.0, 0.0, 1.0]])
                @ np.linalg.inv(to_mm)
            )
        else:
            identity = self.transformed_points()
            field_mm = (points - identity) * spacing
            step = DisplacementField(self.reference.with_array(field_mm.astype(np.float64)))
        result = RegistrationResult(
            transform=after_initial(self.initial_transform, step),
            method=str(method),
            parameters=dict(settings or {}),
        )
        record = {
            "fixed_space": {
                "shape": list(self.shape),
                "spacing_mm": spacing,
                "initial_transform": self.initial,
                "fixed": list(self.fixed),
                "moving": list(self.moving),
            },
            **({"unfolded_sigma_px": unfolded_sigma} if unfolded_sigma is not None else {}),
        }
        return self.section.registration_from(
            result,
            None if self.plane == self.section.slice_plane else self.plane,
            note=note or str(method),
            record=record,
            digest=self.digest,
            taper=taper,
        )


def _resliced(section: Section, plane: SlicePlane, name: str) -> Image:
    """The atlas image *name* cut at *plane*, on its native pixels in atlas micrometres."""
    from langslice.job.atlas import Atlas

    return Atlas(section.reach.run, section.reach.records).reslice(plane, name)


def _reference(section: Section, size: int | None, square: bool, box: Any = None) -> Image:
    """The reference image of the space: the section's fixed image grid, or *size* pixels on its
    long edge (on both edges with *square*), over the whole section or over *box*
    ``(x0, y0, x1, y1)`` in fixed image pixels."""
    width, height = section.fixed_size
    step = section.spacing_mm
    if box is None:
        x0, y0, x1, y1 = 0.0, 0.0, float(width), float(height)
    else:
        corners = np.asarray(box, dtype=np.float64)
        if corners.shape != (4,) or not np.all(np.isfinite(corners)):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, "box is (x0, y0, x1, y1) in fixed image pixels"
            )
        x0, y0, x1, y1 = (float(v) for v in corners)
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"box is at least 2 pixels each way; got {tuple(box)}"
            )
    across, down = x1 - x0, y1 - y0
    centre = np.array([(x0 + x1 - 1.0) * step / 2.0, (y0 + y1 - 1.0) * step / 2.0])
    if size is None:
        if square:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "square needs a size")
        spacing = step
        columns, rows = max(1, round(across)), max(1, round(down))
    else:
        count = int(size)
        if count < 8:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, f"size is 8 pixels or more; got {size}")
        spacing = step * max(across, down) / count
        columns = count if square else max(1, round(across * step / spacing))
        rows = count if square else max(1, round(down * step / spacing))
    origin = centre - spacing * (np.array([columns, rows], dtype=np.float64) - 1.0) / 2.0
    affine = np.array([[spacing, 0.0, origin[0]], [0.0, spacing, origin[1]], [0.0, 0.0, 1.0]])
    return Image.grid((rows, columns), affine)


def _resampled_into(
    image: Image, transform: Transform, reference: Image, *, order: int = 1
) -> np.ndarray:
    """*image* resampled into *reference* through *transform*, Gaussian-smoothed first by how
    much coarser *reference* is, so a downsampled space does not alias."""
    import cv2

    values = np.asarray(image.array, dtype=np.float32)
    if order == 1:
        own = float(np.abs(image.spacing[0]))
        ends = transform.transform_points(
            reference.index_to_physical(np.array([[0.0, 0.0], [1.0, 0.0]]))
        )
        coarser = float(np.linalg.norm(ends[1] - ends[0])) / own if own > 0 else 1.0
        if coarser > 1.5:
            values = cv2.GaussianBlur(values, (0, 0), 0.4 * coarser)
    return np.asarray(resampled(image.with_array(values), transform, reference, order=order))


def _keyed(given: Any, side: str) -> dict[str, Any]:
    """*given* (names, or ``{key: image}``) as images by the key the space holds them under."""
    if isinstance(given, str):
        return {given: given}
    if isinstance(given, Mapping):
        return {str(key): value for key, value in cast("Mapping[Any, Any]", given).items()}
    held = list(given)
    if not all(isinstance(name, str) for name in held):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{side} is a list of image names, or {{key: image}} for images of your own",
        )
    return {name: name for name in held}


def make_fixed_space(
    section: Section,
    *,
    size: int | None = None,
    square: bool = False,
    box: Any = None,
    fixed: Sequence[str] | Mapping[str, Any] = ("preprocessed",),
    moving: Sequence[str] | Mapping[str, Any] = ("nissl",),
    initial_transform: str | None = None,
) -> FixedSpace:
    """:meth:`Section.fixed_space`'s space."""
    from langslice.job.registration import digest_now

    if initial_transform not in (None, "linear", "current"):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "initial_transform is None (the linear placement) or 'current' (with the deformation)",
        )
    current = initial_transform == "current"
    reach = section.reach
    digest = digest_now(reach, reach.records.get(section.id))
    plane = section.slice_plane
    initial = section.transform(deformation=True) if current else section.transform()
    reference = _reference(section, size, square, box)
    identity = AffineTransform.identity(2)
    return FixedSpace(
        section=section,
        plane=plane,
        reference=reference,
        initial_transform=initial,
        initial="current" if current else "linear",
        fixed={
            key: _resampled_into(fixed_image_from(value, section), identity, reference)
            for key, value in _keyed(fixed, "fixed").items()
        },
        moving={
            key: _resampled_into(moving_image_from(value, section, plane), initial, reference)
            for key, value in _keyed(moving, "moving").items()
        },
        labels=np.asarray(
            _resampled_into(_resliced(section, plane, "annotation"), initial, reference, order=0)
        ).astype(np.int64),
        digest=digest,
    )
