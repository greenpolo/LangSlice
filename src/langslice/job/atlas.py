"""The job's atlas (``job.atlas``): its facts, its planes, its regions and its volumes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from langslice.core.atlas.images import atlas_images, atlas_volume, resolve_image
from langslice.core.atlas.ontology import Ontology, ontology_of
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

    def __repr__(self) -> str:
        resolution = " x ".join(f"{float(v):g}" for v in self._run.workspace.atlas.resolution)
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
        """BrainGlobe's three-letter axis order (``asr``: anterior to
        posterior, superior to inferior, right to left)."""
        return str(getattr(self._run.workspace.atlas, "orientation", ""))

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
        return atlas_images(self._run.workspace.atlas)

    def planes(
        self,
        position_mm: Values | None = None,
        *,
        pitch_deg: Values = 0.0,
        yaw_deg: Values = 0.0,
        sections: Sequence[object] | None = None,
    ) -> AtlasPlanes:
        """Planes through the atlas, cut as the job's sections are
        (:class:`~langslice.core.atlas.planes.AtlasPlanes`): at *position_mm* (atlas
        millimetres along the slicing axis, the stack's convention) and cutting angles
        *pitch_deg* / *yaw_deg*, each a number for one plane or arrays (broadcast against
        each other) for many; or the planes *sections* (filenames) are placed on now.
        Nothing is written.

        What planes give (``help(planes)``): ``planes.sample(what, xy=None, order=1)``
        reads ``"annotation"`` (ids), an atlas image (``"template"``, ``"nissl"``) or a
        volume of your own, on every pixel of the native grid or at native pixels ``xy``;
        ``planes.mask(regions)`` a boolean mask of :meth:`regions` with hemisphere sides
        applied; ``planes.slice_planes()`` each plane's position and angles;
        ``planes.pixel_to_um()`` the native pixels in atlas micrometres;
        ``planes.points_um(xy)`` native pixels as atlas micrometres (what :meth:`sampler`
        reads on the GPU, differentiably); ``planes.left_hemisphere()`` the animal's left.

        For example::

            section = job.section("s14.png")
            here = job.atlas.planes(8.2, pitch_deg=-11)
            labels = here.sample("annotation", xy=section.native_xy(M))   # the atlas on the section

        ``RefusedError`` for values that are not finite, or for both or
        neither of *position_mm* and *sections*.
        """
        atlas, plane = self._run.workspace.atlas, self._run.state.plane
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
        """Atlas regions by name (:class:`~langslice.core.atlas.regions.RegionSet`): each of
        *entries* an acronym or id, descendants included, optionally one hemisphere of the
        animal (``"<acronym>:left"``, ``"<acronym>:right"``). ``regions.ids`` is the
        sorted 1-D ``int64`` union of all entries' ids and ``regions.entries`` holds each
        entry's ``ids``; ``regions.mask(labels)`` and ``regions.masks(labels)`` the pixels
        of a label map they cover (pass ``regions.sides_on(planes)`` for one-sided
        entries); ``planes.mask(regions)`` reads them on atlas planes; :attr:`tree` walks
        the hierarchy. ``RefusedError`` for an unknown side, and for a name the atlas does
        not have (listing the closest structures; :meth:`find` searches its names).
        """
        return RegionSet.of(self._run.workspace.atlas, entries)

    def find(self, text: str, *, limit: int = 40) -> RegionSet:
        """The regions whose id, acronym or name matches *text*, best match
        first (an id, an exact acronym, part of an acronym, the start of a
        name, then any part of a name), at most *limit*, as a
        :class:`~langslice.core.atlas.regions.RegionSet`."""
        atlas = self._run.workspace.atlas
        return RegionSet.of_ids(atlas, ontology_of(atlas).find(str(text), int(limit)))

    def volume(self, kind: str = "template") -> np.ndarray:
        """The atlas's whole volume *kind* (``annotation`` or one of :attr:`images`) on its
        own grid, the atlas's axis order (read only: copy it before changing it)."""
        atlas = self._run.workspace.atlas
        if kind == ANNOTATION:
            return np.asarray(atlas.annotation)
        try:
            return atlas_volume(atlas, kind)
        except ValueError as exc:
            raise RefusedError(str(exc)) from exc

    def reslice(self, plane: SlicePlane, image: str | np.ndarray = "nissl") -> Image:
        """The atlas cut at *plane* (a :class:`~langslice.core.atlas.planes.SlicePlane`,
        or a ``Section``'s own, ``section.slice_plane``), as an
        :class:`~langslice.core.geometry.image.Image` on the plane's native
        pixels placed in atlas micrometres: the moving image of a
        registration. *image* is one of :attr:`images` (``nissl`` resolves to
        the template where the atlas has none), ``annotation`` (region ids, gathered exactly),
        or a volume of your own on the atlas grid (:meth:`volume`'s shape), read
        bilinearly, or by nearest voxel when it holds integers."""
        atlas = self._run.workspace.atlas
        if not isinstance(plane, SlicePlane):
            raise RefusedError("plane is a SlicePlane")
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
        """The atlas's region hierarchy
        (:class:`~langslice.core.atlas.ontology.Ontology`): ``parent``,
        ``depth``, ``acronym``, ``name`` and ``colour`` by region id, and
        ``children(id)``, ``descendants(id)``, ``ancestors(id)``."""
        return ontology_of(self._run.workspace.atlas)

    def acronyms(self, ids: int | np.ndarray) -> np.ndarray:
        """Each region id of *ids* (any shape, a label image too) as its
        acronym, an array of the same shape (``""`` for 0 and unknown ids)."""
        held = np.asarray(ids)
        found, back = np.unique(held, return_inverse=True)
        named = self.tree.acronym
        words = np.array([named.get(int(region), "") for region in found.tolist()], dtype=object)
        return words[back.reshape(-1)].reshape(held.shape)

    def sampler(
        self, *, images: Sequence[str] = ("template",), device: str | torch.device | None = None
    ) -> AtlasSampler:
        """The atlas as a differentiable function of 3-D points
        (:class:`langslice.core.atlas.sampler.AtlasSampler`): *images* read in
        ``[0, 1]``-ish and ``inside`` the brain, at any torch tensor of atlas
        micrometres, on *device* (the GPU when torch sees one)."""
        import torch

        from langslice.core.atlas.sampler import AtlasSampler

        for name in images:
            if name not in self.images:
                raise RefusedError(f"images are among {', '.join(self.images)}; got {name!r}")
        chosen = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return AtlasSampler(self._run.workspace.atlas, images, torch.device(chosen))
