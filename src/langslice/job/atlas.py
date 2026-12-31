"""The job's atlas (``job.atlas``): its facts, its planes, its regions and its volumes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from langslice.core.atlas.atlas import BrainAtlas, atlas_images, atlas_volume, resolve_image
from langslice.core.atlas.ontology import Ontology
from langslice.core.atlas.planes import ANNOTATION, AtlasPlanes, SlicePlane
from langslice.core.atlas.regions import RegionSet
from langslice.core.geometry.image import Image, homogeneous
from langslice.core.refusal import RefusedError
from langslice.core.space import Plane
from langslice.job.section import Records

if TYPE_CHECKING:
    import torch

    from langslice.core.atlas.sampler import AtlasSampler
    from langslice.job.run import Run

Values = float | Sequence[float] | np.ndarray


class Atlas:
    """The atlas the job registers to: ``job.atlas``."""

    def __init__(self, run: Run, records: Records) -> None:
        self._run = run
        self._records = records

    @property
    def _atlas(self) -> BrainAtlas:
        return self._run.workspace.atlas

    def __repr__(self) -> str:
        resolution = " x ".join(f"{v:g}" for v in self._atlas.resolution)
        return (
            f"Atlas({self.name}: {self.orientation}, shape {self.shape}, {resolution} um, "
            f"cut {self.slicing}; images {', '.join(self.images)})"
        )

    @property
    def name(self) -> str:
        """The BrainGlobe atlas name, such as ``allen_mouse_25um``."""
        return str(self._run.state.atlas)

    @property
    def orientation(self) -> str:
        """BrainGlobe's axis order (``asr``: anterior, superior, right at index 0)."""
        return self._atlas.orientation

    @property
    def slicing(self) -> Plane:
        """The plane the sections are cut along: ``coronal``, ``sagittal`` or ``horizontal``."""
        return self._run.state.plane

    @property
    def shape(self) -> tuple[int, int, int]:
        """The volume's shape in voxels, in the atlas's axis order."""
        return self._atlas.shape

    @property
    def images(self) -> tuple[str, ...]:
        """The atlas's images (``template``, its references, ``nissl``: its Nissl image, else its
        template), as :meth:`volume` and a plane's ``sample`` take them."""
        return atlas_images(self._atlas)

    def planes(
        self,
        position_mm: Values | None = None,
        *,
        pitch_deg: Values = 0.0,
        yaw_deg: Values = 0.0,
        sections: Sequence[object] | None = None,
    ) -> AtlasPlanes:
        """Planes cut as the sections are (:class:`~langslice.core.atlas.planes.AtlasPlanes`,
        see ``help``): at *position_mm* along the slicing axis and the cutting angles, numbers
        for one plane or arrays for many; or the planes *sections* are placed on now. E.g.
        ``job.atlas.planes(8.2, pitch_deg=-11).sample("annotation", xy=section.native_xy(M))``.
        ``RefusedError`` for values that are not finite, or both or neither of *position_mm* and
        *sections*."""
        atlas, plane = self._atlas, self._run.state.plane
        if (position_mm is None) == (sections is None):
            raise RefusedError("give position_mm (with the angles) or sections")
        try:
            if position_mm is not None:
                return AtlasPlanes.at(atlas, plane, position_mm, pitch_deg, yaw_deg)
            assert sections is not None
            records = [self._records.get(getattr(section, "id", section)) for section in sections]
            return AtlasPlanes.at(
                atlas,
                plane,
                [record.position_mm for record in records],
                [record.pitch_deg for record in records],
                [record.yaw_deg for record in records],
            )
        except (TypeError, ValueError) as exc:
            raise RefusedError(str(exc)) from exc

    def regions(self, entries: str | int | Iterable[str | int]) -> RegionSet:
        """Regions by acronym or id, descendants included, each optionally one hemisphere
        (``"CTX:left"``), as a :class:`~langslice.core.atlas.regions.RegionSet`: ``.ids``, each
        entry's ``.ids``, ``.mask(labels)`` / ``.masks(labels)`` (pass ``.sides_on(planes)`` for
        a side); ``planes.mask(regions)`` reads them on planes. ``RefusedError`` for an unknown
        side or name (listing the closest; :meth:`find` searches names)."""
        return RegionSet.of(self._atlas, entries)

    def find(self, text: str, *, limit: int = 40) -> RegionSet:
        """The regions whose id, acronym or name matches *text*, at most *limit*, best first (an
        id, an exact acronym, part of one, a name's start, part of a name), as a ``RegionSet``."""
        return RegionSet.of_ids(self._atlas, self._atlas.ontology.find(str(text), int(limit)))

    def volume(self, kind: str = "template") -> np.ndarray:
        """The whole volume *kind* (``annotation`` or one of :attr:`images`) on the atlas grid,
        read only (copy it before changing it)."""
        if kind == ANNOTATION:
            return self._atlas.annotation
        try:
            return atlas_volume(self._atlas, kind)
        except ValueError as exc:
            raise RefusedError(str(exc)) from exc

    def reslice(self, plane: SlicePlane, image: str | np.ndarray = "nissl") -> Image:
        """The atlas cut at *plane* (a ``SlicePlane``, such as ``section.slice_plane``) as an
        ``Image`` on the plane's native pixels placed in atlas micrometres, the moving image of a
        registration. *image* is one of :attr:`images`, ``annotation`` (exact ids) or a volume on
        the atlas grid (read bilinearly; integers by nearest voxel)."""
        atlas = self._atlas
        try:
            planes = plane.on(atlas, self._run.state.plane)
            if isinstance(image, str):
                kind = image if image == ANNOTATION else resolve_image(atlas, image)
                values = planes.sample(kind, order=0 if kind == ANNOTATION else 1)
            else:
                volume = np.asarray(image)
                whole = np.issubdtype(volume.dtype, np.integer) or volume.dtype == np.bool_
                values = planes.sample(volume, order=0 if whole else 1)
        except (TypeError, ValueError) as exc:
            raise RefusedError(str(exc)) from exc
        to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
        return Image(
            np.asarray(values).reshape(planes.grid_shape), homogeneous(to_um[:, :2], to_um[:, 2])
        )

    @property
    def tree(self) -> Ontology:
        """The region hierarchy (:class:`~langslice.core.atlas.ontology.Ontology`): ``parent``,
        ``depth``, ``acronym``, ``name``, ``colour`` by id; ``children``, ``descendants``,
        ``ancestors``."""
        return self._atlas.ontology

    def acronyms(self, ids: int | np.ndarray) -> np.ndarray:
        """Each region id of *ids* (any shape) as its acronym (``""`` for 0 and unknown ids)."""
        held = np.asarray(ids)
        found, back = np.unique(held, return_inverse=True)
        named = self.tree.acronym
        words = np.array([named.get(int(region), "") for region in found.tolist()], dtype=object)
        return words[back.reshape(-1)].reshape(held.shape)

    def sampler(
        self, *, images: Sequence[str] = ("template",), device: str | torch.device | None = None
    ) -> AtlasSampler:
        """The atlas as a differentiable function of points in atlas micrometres
        (:class:`~langslice.core.atlas.sampler.AtlasSampler`): *images* scaled to about
        ``[0, 1]`` and ``inside`` the brain, on *device* (the GPU when torch sees one)."""
        import torch

        from langslice.core.atlas.sampler import AtlasSampler

        for name in images:
            if name not in self.images:
                raise RefusedError(f"images are among {', '.join(self.images)}; got {name!r}")
        chosen = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return AtlasSampler(self._atlas, images, torch.device(chosen))
