"""The job's atlas (``job.atlas``, ``ctx.atlas``): its facts, its planes, its
regions and its volumes.

:class:`Atlas` is the one place a script or a plugin tool reaches the atlas
the job registers to: planes through it at any placements
(:class:`~langslice.core.atlas.planes.AtlasPlanes`), regions by name
(:class:`~langslice.core.atlas.regions.Regions`), a search of its region
names, and its whole volumes. Nothing here is written.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.regions import Regions, split_side
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.plugins import ToolError
from langslice.core.refusal import RefusalCode
from langslice.core.space import Plane
from langslice.plugins.section import Records

if TYPE_CHECKING:
    from langslice.tools.run import Run


class Atlas:
    """The atlas the job registers to: ``job.atlas``, ``ctx.atlas``.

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

    def __repr__(self) -> str:
        return (
            f"Atlas({self.name}: {self.species}, {self.orientation}, shape {self.shape}, "
            f"{' x '.join(f'{v:g}' for v in self.resolution_um)} um, cut {self.slicing}; "
            f"images {', '.join(self.images)})"
        )

    @property
    def name(self) -> str:
        """The BrainGlobe atlas name, such as ``allen_mouse_25um``."""
        return str(self._run.state.atlas)

    @property
    def resolution_um(self) -> tuple[float, ...]:
        """Micrometres per voxel along each of the atlas's axes."""
        resolution = np.asarray(self._run.workspace.atlas.resolution, dtype=float)
        return tuple(float(v) for v in resolution)

    @property
    def orientation(self) -> str:
        """BrainGlobe's three-letter axis order (``asr``: anterior to
        posterior, superior to inferior, right to left)."""
        return str(getattr(self._run.workspace.atlas, "orientation", ""))

    @property
    def species(self) -> str:
        """The atlas's species."""
        return self._run.workspace.species

    @property
    def slicing(self) -> Plane:
        """The plane the job's sections are cut along: ``coronal``,
        ``sagittal`` or ``horizontal``."""
        return self._run.state.plane

    @property
    def shape(self) -> tuple[int, ...]:
        """The volume's shape in voxels, in the atlas's axis order."""
        return tuple(int(v) for v in np.shape(self._run.workspace.atlas.annotation))

    @property
    def images(self) -> tuple[str, ...]:
        """The names of the atlas's images (``template``, any additional
        reference, and ``nissl`` for its Nissl image where it has one, else
        its template): what :meth:`volume` and a plane's ``sample`` take."""
        from langslice.core.atlas.images import atlas_images

        return atlas_images(self._run.workspace.atlas)

    def planes(
        self,
        position_mm: Any = None,
        *,
        pitch_deg: Any = 0.0,
        yaw_deg: Any = 0.0,
        sections: Sequence[object] | None = None,
    ) -> AtlasPlanes:
        """Planes through the atlas, cut as the job's sections are
        (:class:`~langslice.core.atlas.planes.AtlasPlanes`): at *position_mm*
        (atlas millimetres along the slicing axis, the stack's convention) and
        cutting angles *pitch_deg* / *yaw_deg*, each a number for one plane or
        arrays (broadcast against each other) for many; or the planes
        *sections* (filenames) are placed on now. Nothing is written.

        What planes give (``help(planes)``): ``planes.sample(what, xy=None,
        order=1, device="cpu")`` reads ``"annotation"`` (ids), an atlas image
        (``"template"``, ``"nissl"``), :meth:`regions` (how much of each
        point each covers) or a volume of your own, on every pixel of the
        native grid or at native pixels ``xy``, on the CPU or a GPU, with a
        torch ``xy`` differentiably; ``planes.areas_mm2(regions)`` each
        region's area per plane; ``planes.pixel_to_um()`` the native pixels in
        atlas micrometres; ``planes.left_hemisphere()`` the animal's left.

        Three shapes of use::

            depths = np.arange(2.5, 15.0, 0.1)
            table = job.atlas.planes(depths[:, None], pitch_deg=np.array([0, 5, 10])[None, :])
            mm2 = table.areas_mm2(job.atlas.regions(["HF:left", "CPu:left"]))   # (125, 3, 2)

            f = job.section("s14.png").frame(stain=True)
            here = job.atlas.planes(8.2, pitch_deg=-11)
            labels = here.sample("annotation", xy=f.native_xy(M))   # the atlas on the section

            many = job.atlas.planes(positions, pitch_deg=pitches)   # (B,)
            values = many.sample("template", xy=xy, xy_per_plane=True, device="cuda")

        ``ToolError`` ``BAD_ARGUMENT`` for values that are not finite, or for
        both or neither of *position_mm* and *sections*."""
        atlas, state = self._run.workspace.atlas, self._run.state
        if (position_mm is None) == (sections is None):
            raise ToolError(
                RefusalCode.BAD_ARGUMENT, "give position_mm (with the angles) or sections"
            )
        try:
            if sections is None:
                return AtlasPlanes.at(atlas, state.plane, position_mm, pitch_deg, yaw_deg)
            records = [self._records.get(section) for section in sections]
            return AtlasPlanes.at(
                atlas,
                state.plane,
                [record.position_mm for record in records],
                [record.pitch_deg for record in records],
                [record.yaw_deg for record in records],
            )
        except (TypeError, ValueError) as exc:
            raise ToolError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc

    def regions(self, entries: Sequence[str | int]) -> Regions:
        """Atlas regions by name (:class:`~langslice.core.atlas.regions.Regions`):
        each of *entries* an acronym or id, descendants included, optionally
        one hemisphere of the animal (``"CTX:left"``, ``"CTX:right"``).
        ``regions.entries`` holds each one's ``ids``; ``regions.mask(labels)``
        and ``regions.masks(labels)`` the pixels of a label map they cover
        (pass ``regions.sides_on(planes)`` for one-sided entries);
        ``regions.merged()`` their union as one region;
        ``planes.sample(regions)`` and ``planes.areas_mm2(regions)`` read them
        on atlas planes. ``ToolError`` ``NOT_FOUND`` for a name the atlas does
        not have (:meth:`find` searches its names), ``BAD_ARGUMENT`` for an
        unknown side."""
        try:
            for entry in entries:
                split_side(entry)
        except ValueError as exc:
            raise ToolError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        try:
            return Regions.of(self._run.workspace.atlas, entries)
        except ValueError as exc:
            raise ToolError(RefusalCode.NOT_FOUND, str(exc)) from exc

    def find(self, text: str, *, limit: int = 40) -> list[dict[str, Any]]:
        """The atlas regions whose id, acronym or name matches *text*, best
        match first, at most *limit*: each ``{"acronym", "id", "name",
        "ancestry", "n_descendants"}``, what ``grep_atlas`` lists."""
        from langslice.core.atlas.search import grep_structures
        from langslice.core.atlas.tree import structure_table

        table = structure_table(self._run.workspace.atlas)
        rows, _total = grep_structures(table.values(), str(text), limit=int(limit))
        return rows

    def volume(self, kind: str = "template") -> np.ndarray:
        """The atlas's whole volume *kind* (``annotation`` or one of
        :attr:`images`) on its own grid, the atlas's axis order (read only:
        copy it before changing it)."""
        from langslice.core.atlas.images import atlas_images, atlas_volume

        atlas = self._run.workspace.atlas
        if kind == ANNOTATION:
            return np.asarray(atlas.annotation)
        if kind not in atlas_images(atlas):
            raise ToolError(
                RefusalCode.BAD_ARGUMENT,
                f"kind is annotation or one of {', '.join(atlas_images(atlas))}; got {kind!r}",
            )
        return atlas_volume(atlas, kind)

    def placement_of(
        self, normal_um: Sequence[float], point_um: Sequence[float]
    ) -> dict[str, float]:
        """The placement of the plane through *point_um* with normal
        *normal_um* (atlas micrometres, the atlas's axis order, as
        ``planes.pixel_to_um()`` gives a plane's points): ``position_mm``
        (where it crosses the volume's in-plane centre, the stack's position
        convention), ``pitch_deg`` and ``yaw_deg`` (the stack's cutting-angle
        convention). Nothing is written. ``ToolError`` ``BAD_ARGUMENT`` for a
        plane tilted past what a cutting angle can say."""
        from langslice.core.maps.imported import plane_angles, plane_position_mm

        atlas = self._run.workspace.atlas
        plane = self._run.state.plane
        normal = np.asarray(normal_um, dtype=np.float64)
        point = np.asarray(point_um, dtype=np.float64)
        if (
            normal.shape != (3,)
            or point.shape != (3,)
            or not (np.isfinite(normal).all() and np.isfinite(point).all())
            or not normal.any()
        ):
            raise ToolError(
                RefusalCode.BAD_ARGUMENT,
                "normal_um and point_um are three finite numbers, the normal not zero",
            )
        try:
            pitch, yaw = plane_angles(normal, atlas, plane)
        except ValueError as exc:
            raise ToolError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        return {
            "position_mm": float(plane_position_mm(point, normal, atlas, plane)),
            "pitch_deg": float(pitch),
            "yaw_deg": float(yaw),
        }
