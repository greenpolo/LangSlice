"""One fit's two images on the grid an engine fits on: :class:`FitPair`.

LangSlice prepares a fit the same way for every engine: the section image on
the working grid (fixed), the atlas image placed on it through the section's
placement (moving), what each compares (the masks), the edge channels, and
the grid's spacing and origin in millimetres. An engine of the caller's own
(``langslice.engines.custom``) is handed a :class:`FitPair` and returns a
displacement field or an affine on that grid; LangSlice carries it back onto
the section and the atlas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from langslice.core.fits.deformable.building import EngineInputs, FitChannel, PreparedFit
    from langslice.library.section import Section


@dataclass(frozen=True)
class FitPair:
    """A prepared fit of one section, on the working grid (rows by columns).

    Attributes
    ----------
    section
        The section fitted.
    fixed, moving
        The section image and the atlas image placed on it, float32, as
        LangSlice prepares them (each scaled to about 0 to 1 in its mask).
    fixed_mask, moving_mask
        What the fit compares on each side, bool.
    fixed_edges, moving_edges
        The edge channels LangSlice adds (None with ``edges=False``).
    channels
        The pairs the call's *channels* named, each a
        :class:`~langslice.core.fits.deformable.building.FitChannel`
        (``section_image``, ``atlas_image``, ``fixed``, ``moving``,
        ``weight``, ``metric``), prepared as ``fixed`` and ``moving`` are.
    spacing_mm, origin_mm
        The grid's ``(x, y)`` pixel spacing and the millimetres of pixel 0.

    A deformation is a field ``(rows, cols, 2)`` of ``(dx, dy)`` millimetres:
    the moving image is read at ``x + u(x)`` to match the fixed image at
    ``x``. An affine is the 3x3 matrix taking a fixed point (millimetres,
    ``origin_mm`` at pixel 0) to where the moving image is read; :attr:`px_to_mm`
    turns a pixel matrix into it (``px_to_mm @ M @ inv(px_to_mm)``).
    :meth:`section_on_grid` and :meth:`atlas_on_grid` bring images of your
    own onto the grid, to fit in place of ``fixed`` and ``moving``.
    """

    section: Section
    inputs: EngineInputs = field(repr=False)
    prepared: PreparedFit = field(repr=False)

    @property
    def fixed(self) -> np.ndarray:
        return self.inputs.fixed

    @property
    def moving(self) -> np.ndarray:
        return self.inputs.moving

    @property
    def fixed_mask(self) -> np.ndarray:
        return self.inputs.fixed_mask

    @property
    def moving_mask(self) -> np.ndarray:
        return self.inputs.moving_mask

    @property
    def fixed_edges(self) -> np.ndarray | None:
        return self.inputs.fixed_edges

    @property
    def moving_edges(self) -> np.ndarray | None:
        return self.inputs.moving_edges

    @property
    def channels(self) -> tuple[FitChannel, ...]:
        return self.inputs.channels

    @property
    def spacing_mm(self) -> tuple[float, float]:
        return self.inputs.spacing_mm

    @property
    def origin_mm(self) -> tuple[float, float]:
        return self.inputs.origin_mm

    @property
    def px_to_mm(self) -> np.ndarray:
        """3x3: a grid pixel ``[x, y, 1]`` to its millimetres ``[x, y, 1]``."""
        sx, sy = self.spacing_mm
        ox, oy = self.origin_mm
        return np.array([[sx, 0.0, ox], [0.0, sy, oy], [0.0, 0.0, 1.0]])

    def section_on_grid(self, array: Any, *, nearest: bool = False) -> np.ndarray:
        """*array* on the section's fit grid (``(H, W)`` or ``(H, W, C)``, a
        :class:`~langslice.library.masks.SectionMask`'s ``weights``, an image
        of your own) on this grid, float32 (*nearest* for labels)."""
        values = np.asarray(array, dtype=np.float32)
        grid = self.prepared.grid
        width, height = grid.section_size
        if values.shape[:2] != (height, width):
            raise ValueError(
                f"a fit-grid array is ({height}, {width}) rows by columns; got {values.shape}"
            )
        if values.ndim == 3:
            return np.stack(
                [grid.to_working(values[..., k], nearest=nearest) for k in range(values.shape[2])],
                axis=-1,
            ).astype(np.float32)
        return np.asarray(grid.to_working(values, nearest=nearest), dtype=np.float32)

    def atlas_on_grid(self, image: Any) -> np.ndarray:
        """An atlas image on this grid where the fit placed the atlas: a name
        (one of the atlas's images, those added with ``job.atlas.add_image``
        included, read bilinearly as float32; or ``annotation``, read by
        nearest label as exact int64 region ids) or an array on the section's
        native atlas plane (``section.plane.grid_shape``): an integer array
        is read by nearest label and keeps its values exactly, any other
        bilinearly as float32."""
        from langslice.core.atlas.sampling import ANNOTATION
        from langslice.core.fits.deformable.geometry import sample_native

        coords = self.prepared.working_native_xy
        if coords is None:
            raise ValueError("this fit has no placed atlas")
        if isinstance(image, str) and image == ANNOTATION:
            native = np.asarray(self.prepared.native)
        elif isinstance(image, str):
            plane = self.prepared.placement.on(self.section.reach.run.workspace.atlas)
            native = np.asarray(plane.sample(image)).reshape(plane.grid_shape)
        else:
            native = np.asarray(image)
        if native.shape != self.prepared.native.shape:
            raise ValueError(
                f"a native-plane array is {self.prepared.native.shape}; got {native.shape}"
            )
        if np.issubdtype(native.dtype, np.integer) or native.dtype == np.bool_:
            return np.asarray(sample_native(native.astype(np.int64), coords, nearest=True))
        return np.asarray(
            sample_native(native.astype(np.float32), coords, nearest=False), dtype=np.float32
        )
