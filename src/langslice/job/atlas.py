"""The job's atlas (``job.atlas``, ``ctx.atlas``): its facts, its planes, its
regions and its volumes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import HEMISPHERES, LEFT, AtlasPlanes, SlicePlane
from langslice.core.atlas.regions import RegionSet, split_side
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.geometry.image import Image, homogeneous
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.space import Plane
from langslice.job.section import Records

if TYPE_CHECKING:
    from langslice.core.atlas.extent import RegionExtent
    from langslice.job.run import Run


class Atlas:
    """The atlas the job registers to: ``job.atlas``, ``ctx.atlas``."""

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
        (:class:`~langslice.core.atlas.planes.AtlasPlanes`): at *position_mm* (atlas
        millimetres along the slicing axis, the stack's convention) and cutting angles
        *pitch_deg* / *yaw_deg*, each a number for one plane or arrays (broadcast against
        each other) for many; or the planes *sections* (filenames) are placed on now.
        Nothing is written.

        What planes give (``help(planes)``): ``planes.sample(what, xy=None, order=1,
        device="cpu")`` reads ``"annotation"`` (ids), an atlas image (``"template"``,
        ``"nissl"``), :meth:`regions` (how much of each point each covers) or a volume of
        your own, on every pixel of the native grid or at native pixels ``xy``, on the CPU
        or a GPU, with a torch ``xy`` differentiably; ``planes.masks(regions)`` and
        ``planes.mask(regions)`` boolean region masks with sides applied;
        ``planes.areas_mm2(regions, device="cpu")`` each region's area per plane;
        ``planes.slice_planes()`` each plane's position and angles;
        ``planes.pixel_to_um()`` the native pixels in atlas micrometres;
        ``planes.left_hemisphere()`` the animal's left.

        Three shapes of use::

            depths = np.arange(2.5, 15.0, 0.1)
            table = job.atlas.planes(depths[:, None], pitch_deg=np.array([0, 5, 10])[None, :])
            mm2 = table.areas_mm2(job.atlas.regions(["HF:left", "CPu:left"]))   # (125, 3, 2)

            section = job.section("s14.png")
            here = job.atlas.planes(8.2, pitch_deg=-11)
            labels = here.sample("annotation", xy=section.native_xy(M))   # the atlas on the section

            many = job.atlas.planes(positions, pitch_deg=pitches)   # (B,)
            values = many.sample("template", xy=xy, xy_per_plane=True, device="cuda")

        ``RefusedError`` ``BAD_ARGUMENT`` for values that are not finite, or for both or
        neither of *position_mm* and *sections*.
        """
        atlas, state = self._run.workspace.atlas, self._run.state
        if (position_mm is None) == (sections is None):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, "give position_mm (with the angles) or sections"
            )
        try:
            if sections is None:
                return AtlasPlanes.at(atlas, state.plane, position_mm, pitch_deg, yaw_deg)
            records = [self._records.get(getattr(section, "id", section)) for section in sections]
            return AtlasPlanes.at(
                atlas,
                state.plane,
                [record.position_mm for record in records],
                [record.pitch_deg for record in records],
                [record.yaw_deg for record in records],
            )
        except (TypeError, ValueError) as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc

    def regions(self, entries: str | int | Iterable[str | int]) -> RegionSet:
        """Atlas regions by name (:class:`~langslice.core.atlas.regions.RegionSet`): each of
        *entries* an acronym or id, descendants included, optionally one hemisphere of the
        animal (``"<acronym>:left"``, ``"<acronym>:right"``). ``regions.ids`` is the
        sorted 1-D ``int64`` union of all entries' ids and ``regions.entries`` holds each
        entry's ``ids``; ``regions.mask(labels)`` and ``regions.masks(labels)`` the pixels
        of a label map they cover (pass ``regions.sides_on(planes)`` or
        ``left_hemisphere=...`` for one-sided entries); ``regions.merged()`` their union
        as one region; ``planes.sample(regions)``, ``planes.masks(regions)``,
        ``planes.mask(regions)`` and ``planes.areas_mm2(regions)`` read them on atlas
        planes. ``RefusedError`` ``NOT_FOUND`` for a name the atlas does not have (listing
        closest structures; :meth:`find` searches its names), ``BAD_ARGUMENT`` for an
        unknown side.
        """
        items: list[str | int] = [entries] if isinstance(entries, (str, int)) else list(entries)
        try:
            for entry in items:
                split_side(entry)
        except ValueError as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        try:
            return RegionSet.of(self._run.workspace.atlas, items)
        except RefusedError as exc:
            details = {k: v for k, v in exc.facts.items() if k != "message"}
            raise RefusedError(RefusalCode.NOT_FOUND, exc.message or str(exc), **details) from exc

    def find(self, text: str, *, section: object = None, limit: int = 40) -> RegionSet:
        """The regions whose id, acronym or name matches *text*, best match
        first (an id, an exact acronym, part of an acronym, the start of a
        name, then any part of a name), at most *limit*, as a
        :class:`~langslice.core.atlas.regions.RegionSet` to walk on
        (``.children()``, ``.ancestors()``, ``.cover()``...). With *section*
        (a filename or a ``Section``), only the regions its current atlas plane
        shows, themselves or below them."""
        from langslice.core.atlas.search import grep_structures, plane_structure_ids
        from langslice.core.atlas.tree import structure_table

        atlas = self._run.workspace.atlas
        present: set[int] | None = None
        if section is not None:
            record = self._records.get(getattr(section, "id", section))
            present = plane_structure_ids(
                self._run.state, self._run.workspace, float(record.position_mm), record.angles
            )
        rows, _total = grep_structures(
            structure_table(atlas).values(), str(text), present, limit=int(limit)
        )
        kept = [int(row["id"]) for row in rows if present is None or row["in_section"]]
        return RegionSet.of(atlas, []).of_ids((sid, None) for sid in kept)

    def partition(self, partition: str) -> RegionSet:
        """A partition the atlas publishes of the whole brain, as a
        :class:`~langslice.core.atlas.regions.RegionSet`: ``"major_divisions"`` or
        ``"summary_structures"`` (Allen's lists and the same for the Kim and SilvaLab
        mouse atlases). ``RefusedError`` ``NOT_FOUND`` names the atlases that publish one
        when this one does not; ``regions.at_depth(n)``, ``.leaves()`` and ``.cover()``
        make a partition of your own.
        """
        atlas = self._run.workspace.atlas
        empty = RegionSet.of(atlas, [])
        try:
            listed = empty.ontology.partition(partition)
        except RefusedError as exc:
            details = {k: v for k, v in exc.facts.items() if k != "message"}
            raise RefusedError(RefusalCode.NOT_FOUND, exc.message or str(exc), **details) from exc
        return empty.of_ids((sid, None) for sid in listed)

    def volume(self, kind: str = "template", *, um: float | None = None) -> np.ndarray:
        """The atlas's whole volume *kind* (``annotation`` or one of :attr:`images`) on its
        own grid, the atlas's axis order (read only: copy it before changing it). *um*
        averages an image in blocks of whole voxels to about that many micrometres first,
        kept on disk for every process (``annotation`` is not averaged: read labels from
        :attr:`brainglobe`'s coarser levels or with nearest steps).
        """
        from langslice.core.atlas.averaged import averaged_volume, block_factors
        from langslice.core.atlas.images import atlas_images, atlas_volume

        atlas = self._run.workspace.atlas
        if kind == ANNOTATION:
            if um is not None:
                raise RefusedError(RefusalCode.BAD_ARGUMENT, "the annotation is not averaged")
            return np.asarray(atlas.annotation)
        if kind not in atlas_images(atlas):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"kind is annotation or one of {', '.join(atlas_images(atlas))}; got {kind!r}",
            )
        if um is None:
            return atlas_volume(atlas, kind)
        return averaged_volume(atlas, kind, block_factors(atlas, float(um)))

    def reslice(self, plane: SlicePlane, image: Any = "nissl") -> Image:
        """The atlas cut at *plane* (a :class:`~langslice.core.atlas.planes.SlicePlane`,
        or a ``Section``'s own, ``section.slice_plane``), as an
        :class:`~langslice.core.geometry.image.Image` on the plane's native
        pixels placed in atlas micrometres: the moving image of a
        registration. *image* is one of :attr:`images` (``nissl`` resolves to
        the template where the atlas has none; one added with
        :meth:`add_image` too), ``annotation`` (region ids, gathered exactly),
        or a volume of your own on the atlas grid (:meth:`volume`'s shape), read
        bilinearly, or by nearest voxel when it holds integers."""
        from langslice.core.atlas.images import resolve_image

        atlas = self._run.workspace.atlas
        if not isinstance(plane, SlicePlane):
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "plane is a SlicePlane")
        try:
            planes = plane.on(atlas, self._run.state.plane)
            if isinstance(image, str):
                kind = image if image == ANNOTATION else resolve_image(atlas, image)
                values = planes.sample(kind, order=0 if kind == ANNOTATION else 1)
            else:
                volume = np.asarray(image)
                if volume.shape != self.shape:
                    raise ValueError(f"a volume is the atlas's shape {self.shape}")
                whole = np.issubdtype(volume.dtype, np.integer) or volume.dtype == np.bool_
                values = planes.sample(volume, order=0 if whole else 1)
        except (TypeError, ValueError) as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
        return Image(
            np.asarray(values).reshape(planes.grid_shape), homogeneous(to_um[:, :2], to_um[:, 2])
        )

    @property
    def tree(self) -> Any:
        """The atlas's region hierarchy
        (:class:`~langslice.core.atlas.ontology.Ontology`): ``parent``,
        ``depth``, ``acronym``, ``name`` and ``colour`` by region id, and
        ``children(id)``, ``descendants(id)``, ``ancestors(id)``,
        ``leaves(id)``, ``at_depth(id, depth)``."""
        from langslice.core.atlas.ontology import ontology_of

        return ontology_of(self._run.workspace.atlas)

    def acronyms(self, ids: Any) -> np.ndarray:
        """Each region id of *ids* (any shape, a label image too) as its
        acronym, an array of the same shape (``""`` for 0 and unknown ids)."""
        held = np.asarray(ids)
        found, back = np.unique(held, return_inverse=True)
        named = self.tree.acronym
        words = np.array([named.get(int(region), "") for region in found.tolist()], dtype=object)
        return words[back.reshape(-1)].reshape(held.shape)

    @property
    def held(self) -> Any:
        """The atlas object LangSlice's own code reads
        (:class:`~langslice.core.atlas.held.HeldAtlas`): BrainGlobe's facts and whole volumes
        without ``brainglobe_atlasapi``, and the images added with :meth:`add_image`."""
        return self._run.workspace.atlas

    @property
    def brainglobe(self) -> Any:
        """The atlas as BrainGlobe gives it (``brainglobe_atlasapi``'s
        ``BrainGlobeAtlas``: ``structures``, ``hemispheres``, ``mesh_from_structure``
        ...), for what LangSlice does not wrap. The first read imports
        ``brainglobe_atlasapi`` (a second or two); the images added with :meth:`add_image`
        are known to it too."""
        from langslice.core.atlas.images import ADDED, added_images

        held = self._run.workspace.atlas
        own = getattr(held, "brainglobe", held)
        if own is not held:
            setattr(own, ADDED, added_images(held))
        return own

    def add_image(
        self,
        name: str,
        volume: Any = None,
        *,
        regions: Any = None,
        outside: float = 0.0,
    ) -> str:
        """Add an atlas image of your own under *name*: from then on every fit
        (``moving=name`` in ``register``, ``atlas_image=name`` in the other engines), plane
        (``planes.sample(name)``), frame, sampler and picture of this process reads it as one of
        the atlas's images. Give either
        *volume*, a whole volume on the atlas grid (:meth:`volume`'s shape), or *regions*,
        a value per region (``{"CTX": 0.8, "fiber tracts": 0.1, 1089: 0.5}``: acronyms,
        names or ids, each with its descendants, a later entry over an earlier one; an id the
        annotation holds but the region tree does not name paints its own voxels;
        ``"CTX:left"`` one hemisphere of the animal) painted through the annotation,
        *outside* everywhere else: a stain predicted from the atlas's regions to fit a
        section's stain against. Adding under the same name again replaces it. Returns
        *name*.
        """
        from langslice.core.atlas.images import add_image
        from langslice.core.atlas.sampling import compact_annotation

        atlas = self._run.workspace.atlas
        if (volume is None) == (regions is None):
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "give either volume or regions")
        if regions is not None:
            ids, index = compact_annotation(atlas)
            held_index = np.asarray(index)
            named = self.tree.acronym
            painted: list[tuple[Any, str | None, str, float]] = []
            for given, value in dict(regions).items():
                entry = int(given) if isinstance(given, np.integer) else given
                if isinstance(entry, int) and entry not in named:
                    painted.append((np.array([entry]), None, str(entry), float(value)))
                    continue
                for region in self.regions(entry).entries:
                    painted.append((region.ids, region.side, region.entry, float(value)))
            if all(side is None for _ids, side, _entry, _value in painted):
                by_id = np.full(len(ids), float(outside), dtype=np.float32)
                for region_ids, _side, _entry, value in painted:
                    by_id[np.isin(ids, region_ids)] = value
                volume = by_id[held_index]
            else:
                volume = np.full(held_index.shape, float(outside), dtype=np.float32)
                for region_ids, side, entry, value in painted:
                    covered = np.isin(ids, region_ids)[held_index]
                    if side is not None:
                        covered = _one_side(atlas, covered, side, entry)
                    volume[covered] = value
        try:
            return add_image(atlas, name, volume)
        except ValueError as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc

    def region_means(
        self,
        sections: Sequence[Any],
        *,
        image: str = "preprocessed",
        size: int | None = 256,
        tissue: Sequence[Any] | None = None,
        initial_transform: str | None = "current",
    ) -> tuple[dict[int, float], dict[int, int]]:
        """Each atlas region's mean value of the section image *image* (as stored: on a white
        slide, tissue is dark) where *sections* lie now, and how many pixels it was read from:
        ``(means, counts)`` by region id, regions no pixel fell on left out. Each section is read
        in its fixed image space at *size*
        pixels on the long edge (None: the fixed image grid) with the atlas's label image
        resampled through *initial_transform* (``"current"``: the placement with its
        deformation; None: the linear placement), every labelled pixel counted, or only those
        of *tissue* (one mask per section, a ``SectionMask`` or a bool array on its fixed
        image grid). ``add_image(name, regions=means)`` paints an atlas image from them;
        called on one section at a time, the means can be pooled or scaled per section first.
        """
        from langslice.job.masks import as_section_mask

        if tissue is not None and len(tissue) != len(sections):
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "give one tissue mask per section")
        sums: dict[int, float] = {}
        counts: dict[int, int] = {}
        for at, section in enumerate(sections):
            space = section.fixed_space(
                size=size, fixed=(image,), moving=(), initial_transform=initial_transform
            )
            kept = space.labels > 0
            if tissue is not None:
                kept &= space.mask(as_section_mask(tissue[at], section))
            found, back = np.unique(space.labels[kept], return_inverse=True)
            totals = np.bincount(back, weights=space.fixed[image][kept], minlength=len(found))
            pixels = np.bincount(back, minlength=len(found))
            for region, total, number in zip(found.tolist(), totals, pixels, strict=True):
                sums[region] = sums.get(region, 0.0) + float(total)
                counts[region] = counts.get(region, 0) + int(number)
        return {region: sums[region] / counts[region] for region in counts}, counts

    def sampler(
        self,
        *,
        images: Sequence[str] = ("template",),
        regions: Sequence[str] = (),
        device: Any = None,
        um: float | None = None,
        classes: RegionSet | None = None,
        exclude: RegionSet | str | Iterable[str] = (),
    ) -> Any:
        """The atlas as a differentiable function of 3-D points
        (:class:`langslice.core.atlas.sampler.AtlasSampler`): *images* read in
        ``[0, 1]``-ish, ``inside`` the brain, the distance in millimetres to
        each region of *regions*, and with *classes* (a region set, one class
        per entry, such as :meth:`partition`) each point's share of each class,
        at any torch tensor of atlas micrometres, on *device* (the GPU when
        torch sees one). *um* averages the volumes to about that many
        micrometres per voxel first. *exclude* (a region set, or names as
        :meth:`regions` takes them; both sides of each) reads those regions as
        outside the brain: ``inside`` 0 and the images 0 there, so tissue every
        section lacks (a removed olfactory bulb) does not pull a plane search."""
        import torch

        from langslice.core.atlas.images import atlas_volume
        from langslice.core.atlas.sampler import AtlasSampler

        atlas = self._run.workspace.atlas
        for name in images:
            if name not in self.images:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    f"images are among {', '.join(self.images)}; got {name!r}",
                )
        chosen = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return AtlasSampler(
            atlas,
            images=images,
            regions=regions,
            device=chosen,
            um=um,
            find_regions=lambda name: [int(i) for i in self.regions(name).ids],
            read_image=lambda name: atlas_volume(atlas, name),
            classes=classes,
            exclude=[
                int(i)
                for i in (exclude if isinstance(exclude, RegionSet) else self.regions(exclude)).ids
            ],
        )

    def extents(
        self,
        regions: RegionSet | str | Iterable[str],
        *,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
    ) -> list[RegionExtent]:
        """Where each region begins and ends along the slicing axis at cutting angles
        *pitch_deg* and *yaw_deg*: the position of the first and the last plane that cuts
        it (:class:`~langslice.core.atlas.extent.RegionExtent`, in the stack's positions),
        one per entry of *regions* (a region set, or names as :meth:`regions` takes them;
        ``"HF:left"`` counts one side). Comparing where a section first shows a structure
        with these says where it was cut; the two sides of one structure differ with the
        yaw.
        """
        from langslice.core.atlas.extent import region_extents

        held = regions if isinstance(regions, RegionSet) else self.regions(regions)
        try:
            return region_extents(
                self._run.workspace.atlas,
                self._run.state.plane,
                held,
                pitch_deg=float(pitch_deg),
                yaw_deg=float(yaw_deg),
            )
        except ValueError as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc

    def placement_of(
        self, normal_um: Sequence[float], point_um: Sequence[float]
    ) -> dict[str, float]:
        """The placement of the plane through *point_um* with normal
        *normal_um* (atlas micrometres, the atlas's axis order, as
        ``planes.pixel_to_um()`` gives a plane's points): ``position_mm``
        (where it crosses the volume's in-plane centre, the stack's position
        convention), ``pitch_deg`` and ``yaw_deg`` (the stack's cutting-angle
        convention). Nothing is written. ``RefusedError`` ``BAD_ARGUMENT`` for a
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
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "normal_um and point_um are three finite numbers, the normal not zero",
            )
        try:
            pitch, yaw = plane_angles(normal, atlas, plane)
        except ValueError as exc:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
        return {
            "position_mm": float(plane_position_mm(point, normal, atlas, plane)),
            "pitch_deg": float(pitch),
            "yaw_deg": float(yaw),
        }


def _one_side(atlas: Any, covered: np.ndarray, side: str, entry: str) -> np.ndarray:
    """*covered* limited to the hemisphere *side*; ``BAD_ARGUMENT`` for half a picture."""
    if side not in HEMISPHERES:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{entry!r} names a half of a picture; an atlas image takes a hemisphere "
            f"({' or '.join(HEMISPHERES)})",
        )
    voxels = np.nonzero(covered)
    if not voxels[0].size:
        return covered
    left = AtlasPlanes.at(atlas, "coronal", 0.0).left_of_voxels(np.stack(voxels).astype(np.float64))
    kept = left if side == LEFT else ~left
    limited = np.zeros_like(covered)
    limited[tuple(axis[kept] for axis in voxels)] = True
    return limited
