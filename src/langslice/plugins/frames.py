"""The atlas frames of a plugin context (``ctx.frames``): a section's plane, any
planes, regions, points.

:class:`Frames` gives the fit grid and the atlas plane a
section is placed on (:class:`FitFrame`), atlas planes at any placements
(:class:`~langslice.core.atlas.planes.AtlasPlanes`), atlas regions by name
(:class:`~langslice.core.atlas.regions.Regions`), the whole atlas volume, and
section points carried to atlas micrometres and back through the section's
registration.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.regions import Regions, split_side
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.plugins import ToolError
from langslice.core.refusal import RefusalCode
from langslice.core.stack.section import Section
from langslice.plugins.reads import Reads, Records
from langslice.tools.stale import section_inputs

if TYPE_CHECKING:
    from langslice.tools.run import Run


@dataclass(frozen=True)
class FitFrame:
    """A section and the atlas plane it is placed on, on the grid LangSlice's
    fits work on.

    ``image`` is the section as its orientation sets it, at its current plane,
    with no in-plane transform (RGB, ``uint8``). ``atlas`` holds the plane at
    the section's position and cutting angles on the native atlas grid:
    ``annotation`` (region ids) and the atlas's images asked for (``template``
    and any additional reference the BrainGlobe atlas ships, by its name).
    ``atlas_to_section`` (3x3 on ``[x, y, 1]``) maps native atlas pixel centres
    to ``image`` pixel centres. ``plane`` is that atlas plane
    (:class:`~langslice.core.atlas.planes.AtlasPlanes`, one plane):
    ``plane.pixel_to_um()`` says where its native pixels lie in atlas
    micrometres, ``plane.px_um`` and ``plane.grid_shape`` its grid, and
    ``plane.sample(what, xy=frame.native_xy())`` reads the atlas on the
    section's own grid (:meth:`native_xy`).
    ``placed_atlas_to_section`` is the same map under the section's stored
    in-plane transform (its current linear placement, where an engine that
    refines it starts), None while it has no transform. ``excluded`` is the
    native plane's pixels of the section's marked damage regions (sides
    included), the regions every native fit leaves out; None while the section
    has none marked. ``damage_zone`` is ``excluded`` widened by the margin the
    native fits also leave out of their comparison
    (:data:`langslice.core.fits.deformable.masks.EXCLUSION_MARGIN_MM`, scaled
    to the atlas's brain size); None with ``excluded``. ``section_image`` is
    the section image ``fit_frame(image=)`` asked for, on the same grid as
    ``image`` (RGB ``uint8``, three equal planes) and ``section_image_ref``
    what names it (``{name, kind, file, digest}``, a fit reply's
    ``inputs.section_image``); ``stain`` is the section's ``preprocessed``
    image the same way (``stain=True`` is ``image="preprocessed"``), the
    picture the native fits read by default; each None unless asked for.
    ``position_mm`` and ``angles`` ``(pitch_deg, yaw_deg)`` are the placement
    the plane was cut at. ``applied_map`` is the applied deformation as a
    ``(H, W, 2)`` map giving each ``image`` pixel's native atlas ``(x, y)``;
    None without a deformation. ``damage_margin_mm`` is the margin that
    widens ``excluded`` into ``damage_zone``. ``atlas_resolved`` maps each
    atlas image name asked for to the image it was read as (``"nissl"`` to
    ``template`` on an atlas whose template is a Nissl), and
    ``atlas_image_note`` says so in words; None otherwise. ``channels`` holds
    the further section images ``fit_frame(channels=)`` asked for, by name, on
    the same grid as ``image`` (gray ``uint8``, ``(H, W)``), for an engine that
    fits several images of the section at once, and ``channel_refs`` what names
    each (as ``section_image_ref``); both empty unless asked for.
    """

    id: str
    image: np.ndarray
    atlas: dict[str, np.ndarray]
    atlas_to_section: np.ndarray
    plane: AtlasPlanes
    position_mm: float
    angles: tuple[float, float]
    placed_atlas_to_section: np.ndarray | None = None
    applied_map: np.ndarray | None = None
    excluded: np.ndarray | None = None
    damage_zone: np.ndarray | None = None
    damage_margin_mm: float | None = None
    stain: np.ndarray | None = None
    section_image: np.ndarray | None = None
    section_image_ref: dict[str, Any] | None = None
    atlas_resolved: dict[str, str] = field(default_factory=dict)
    atlas_image_note: str | None = None
    channels: dict[str, np.ndarray] = field(default_factory=dict)
    channel_refs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def native_xy(self, matrix: Any = None) -> np.ndarray:
        """``(H, W, 2)``: the native atlas pixel ``[x, y]`` under each pixel of
        ``image``, what ``plane.sample(what, xy=...)`` takes to read the atlas
        on the section's grid (and the map ``deformation_from_map`` takes).

        *matrix* is a candidate placement: the 2x3 (or 3x3) map from fit-grid
        pixels to native pixels, the form ``transform_from_matrix`` takes and
        :attr:`TransformProposal.matrix
        <langslice.plugins.proposals.TransformProposal.matrix>` gives. None is
        the section as it stands: its applied deformation's map when it holds
        one, else its stored placement (``placed_atlas_to_section``), else the
        placement without a transform."""
        height, width = self.image.shape[:2]
        if matrix is None:
            if self.applied_map is not None:
                return np.asarray(self.applied_map, dtype=np.float64)
            placed = self.placed_atlas_to_section
            to_native = np.linalg.inv(self.atlas_to_section if placed is None else placed)
        else:
            to_native = np.asarray(matrix, dtype=np.float64)
            if to_native.shape not in ((2, 3), (3, 3)) or not np.isfinite(to_native).all():
                raise ToolError(
                    RefusalCode.BAD_ARGUMENT,
                    "matrix is the 2x3 map from fit-grid pixels to native atlas pixels",
                )
        y, x = np.mgrid[0:height, 0:width].astype(np.float64)
        return np.stack(
            [
                to_native[0, 0] * x + to_native[0, 1] * y + to_native[0, 2],
                to_native[1, 0] * x + to_native[1, 1] * y + to_native[1, 2],
            ],
            axis=-1,
        )


class Grids:
    """The fit grid of a section, and where the atlas plane lies on it.

    One per context: the grid of a section is made once per state of its
    inputs.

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
        self._made: dict[tuple[str, str], Any] = {}

    def of(self, record: Section) -> Any:
        """The fit grid of *record* with no in-plane transform
        (:func:`langslice.core.fits.deformation.fit_grid`); ``PRECONDITION``
        when the section cannot have one."""
        from langslice.core.fits import deformation
        from langslice.core.geometry.affine import IDENTITY_PARAMS

        key = (record.id, section_inputs(self._run.state, record))
        if key not in self._made:
            try:
                self._made[key] = deformation.fit_grid(
                    self._run.state, self._run.workspace, record, params=list(IDENTITY_PARAMS)
                )
            except ValueError as exc:
                raise ToolError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc
        return self._made[key]

    def placed(self, record: Section) -> np.ndarray:
        """3x3: native atlas pixels to fit-grid pixels under the section's
        current placement (its stored transform, else none);
        ``PRECONDITION`` when the placement cannot be made."""
        from langslice.core.fits import deformation

        if not record.transform:
            return np.asarray(self.of(record).placement.atlas_to_section, dtype=np.float64)
        try:
            grid = deformation.fit_grid(self._run.state, self._run.workspace, record)
        except ValueError as exc:
            raise ToolError(RefusalCode.PRECONDITION, f"{record.id}: {exc}") from exc
        return np.asarray(grid.placement.atlas_to_section, dtype=np.float64)


class Frames:
    """A section's atlas plane, any atlas plane, and points on them:
    ``ctx.frames``.

    Parameters
    ----------
    run
        The run the call belongs to: its job, workspace and spec.
    records
        How a section is found by filename.
    grids
        The fit grids of the context's sections.
    reads
        The context's reads, for the names of a section's images.
    """

    def __init__(self, run: Run, records: Records, grids: Grids, reads: Reads) -> None:
        self._run = run
        self._records = records
        self._grids = grids
        self._reads = reads

    def fit_frame(
        self,
        section: object,
        *,
        atlas: Sequence[str] = ("template", "annotation"),
        image: str | None = None,
        stain: bool = False,
        channels: Sequence[str] = (),
    ) -> FitFrame:
        """The section and its atlas plane on the fit grid (:class:`FitFrame`).
        Needs a position. *atlas* picks the atlas planes to sample:
        ``annotation`` and any of the atlas's images
        (:func:`langslice.core.atlas.images.atlas_images`), and ``"nissl"``,
        the atlas's Nissl image where it has one, else its template
        (:func:`langslice.core.atlas.images.default_image`), under the name
        asked for and under the image's own; a name the atlas does not have is
        skipped. *image* adds that section image on the grid: a raw channel,
        ``"preprocessed"`` or another made image (``ctx.reads.image_names``);
        ``ToolError`` ``NOT_FOUND`` for another. *stain* True is
        ``image="preprocessed"`` and also fills ``stain``. *channels* adds
        further section images on the grid, by name, the same way."""
        from langslice.core.atlas.brain_size import brain_scale
        from langslice.core.atlas.images import atlas_images, nissl_note, resolve_image
        from langslice.core.fits import deformation
        from langslice.core.fits.deformable.masks import (
            EXCLUSION_MARGIN_MM,
            dilate,
        )
        from langslice.core.sections.damage import exclusions

        record = self._records.get(section)
        grid = self._grids.of(record)
        oriented = grid.image.convert("RGB")
        placement = grid.placement
        workspace = self._run.workspace
        plane = placement.on(workspace.atlas)
        planes: dict[str, np.ndarray] = {}
        if "annotation" in atlas:
            planes["annotation"] = np.asarray(plane.sample(ANNOTATION))
        offered = set(atlas_images(workspace.atlas))
        resolved_names: dict[str, str] = {}
        for asked in atlas:
            if asked == "annotation" or asked in planes:
                continue
            try:
                kind = resolve_image(workspace.atlas, asked)
            except ValueError:
                continue
            if kind not in offered and asked not in offered:
                continue
            if kind not in planes:
                planes[kind] = np.asarray(plane.sample(kind), dtype=np.float32)
            planes[asked] = planes[kind]
            resolved_names[asked] = kind
        placed = self._grids.placed(record) if record.transform else None
        margin_mm = float(EXCLUSION_MARGIN_MM * brain_scale(workspace.atlas))
        applied = None
        if record.deformation:
            from langslice.core.fits.deformable.render import (
                composed_native_grid,
            )

            held = self._run.job.deformations.current(self._run.state, record)
            if held is not None and tuple(held.section_size) == oriented.size:
                applied = np.stack(composed_native_grid(held, 1), axis=-1)
        excluded = zone = None
        _, marked = exclusions(record)
        if marked:
            labels = planes.get("annotation")
            if labels is None:
                labels = np.asarray(plane.sample(ANNOTATION))
            lost = Regions.of(workspace.atlas, marked)
            excluded = lost.mask(labels, lost.sides_on(plane, placement.atlas_to_section))
            spacing_mm = float(np.mean(plane.px_um)) / 1000.0
            zone = dilate(excluded, margin_mm / spacing_mm)
        wanted = "preprocessed" if stain and image is None else image
        known = self._reads.image_names(record.id)

        def on_grid(name: str) -> tuple[np.ndarray, dict[str, Any]]:
            from langslice.core.sections.images import read_image

            if name not in known:
                raise ToolError(
                    RefusalCode.NOT_FOUND,
                    f"{record.id} has no section image {name!r}; its images: {', '.join(known)}",
                    images=list(known),
                )
            drawn = deformation.section_image(workspace, self._run.state, grid, name)[0]
            return np.asarray(drawn.convert("RGB")), read_image(workspace, record, name).payload()

        picture: np.ndarray | None = None
        reference: dict[str, Any] | None = None
        if wanted is not None:
            picture, reference = on_grid(wanted)
        preprocessed = (
            picture if wanted == "preprocessed" else (on_grid("preprocessed")[0] if stain else None)
        )
        extra = {name: on_grid(name) for name in dict.fromkeys(channels)}
        return FitFrame(
            id=record.id,
            image=np.asarray(oriented),
            atlas=planes,
            atlas_to_section=np.asarray(placement.atlas_to_section, dtype=np.float64),
            plane=plane,
            position_mm=float(placement.position_mm),
            angles=(float(placement.pitch_deg), float(placement.yaw_deg)),
            placed_atlas_to_section=placed,
            applied_map=applied,
            excluded=excluded,
            damage_zone=zone,
            damage_margin_mm=round(margin_mm, 4),
            stain=preprocessed,
            section_image=picture,
            section_image_ref=reference,
            atlas_resolved=resolved_names,
            atlas_image_note=nissl_note(workspace.atlas, "nissl")
            if "nissl" in resolved_names
            else None,
            channels={name: held[0][..., 0].copy() for name, held in extra.items()},
            channel_refs={name: held[1] for name, held in extra.items()},
        )

    def angles_from_plane(
        self,
        normal_um: Sequence[float],
        point_um: Sequence[float],
    ) -> dict[str, float]:
        """The placement of the plane through *point_um* with normal
        *normal_um* (atlas micrometres, the atlas's axis order, as
        ``FitFrame.plane.pixel_to_um()`` gives a plane's points): ``position_mm`` (where it crosses
        the volume's in-plane centre, the stack's position convention),
        ``pitch_deg`` and ``yaw_deg`` (the stack's cutting-angle convention).
        Nothing is written. ``ToolError`` ``BAD_ARGUMENT`` for a plane tilted
        past what a cutting angle can say."""
        from langslice.core.maps.imported import (
            plane_angles,
            plane_position_mm,
        )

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

    def planes(
        self,
        position_mm: Any = None,
        *,
        pitch_deg: Any = 0.0,
        yaw_deg: Any = 0.0,
        sections: Sequence[object] | None = None,
    ) -> AtlasPlanes:
        """Planes through the job's atlas, cut as its sections are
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
            table = c.frames.planes(depths[:, None], pitch_deg=np.array([0, 5, 10])[None, :])
            mm2 = table.areas_mm2(c.frames.regions(["HF:left", "CPu:left"]))   # (125, 3, 2)

            f = c.frames.fit_frame("s14.png", stain=True)
            here = c.frames.planes(8.2, pitch_deg=-11)
            labels = here.sample("annotation", xy=f.native_xy(M))   # the atlas on the section

            many = c.frames.planes(positions, pitch_deg=pitches)    # (B,)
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
        not have (``grep_atlas`` searches its names), ``BAD_ARGUMENT`` for an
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

    def atlas_volume(self, kind: str = "template") -> np.ndarray:
        """The atlas's whole volume *kind* (``annotation`` or one of its
        images) on its own grid, the atlas's axis order (read only: copy it
        before changing it)."""
        from langslice.core.atlas.images import atlas_images
        from langslice.core.atlas.images import atlas_volume as volume

        atlas = self._run.workspace.atlas
        if kind == "annotation":
            return np.asarray(atlas.annotation)
        if kind not in atlas_images(atlas):
            raise ToolError(
                RefusalCode.BAD_ARGUMENT,
                f"kind is annotation or one of {', '.join(atlas_images(atlas))}; got {kind!r}",
            )
        return volume(atlas, kind)

    def to_atlas_um(self, section: object, xy: Any, *, frame: str = "file") -> np.ndarray:
        """Section points *xy* (``(N, 2)`` ``[x, y]`` pixels: of the image file
        as stored with *frame* ``file``, the ``section_px`` of layers; of the
        fit grid, :attr:`FitFrame.image`, with ``fit``) in atlas micrometres,
        ``(N, 3)`` in the atlas's axis order, through the section's current
        registration, its deformation included; NaN outside the atlas volume."""
        from langslice.tools.looking.points import atlas_points

        record = self._records.get(section)
        return self._points(atlas_points, record.id, xy, frame).um

    def from_atlas_um(
        self,
        section: object,
        xyz_um: Any,
        *,
        frame: str = "file",
    ) -> np.ndarray:
        """Atlas points *xyz_um* (``(N, 3)`` micrometres, the atlas's axis
        order) as ``[x, y]`` pixels of the section (*frame* as
        :meth:`to_atlas_um`), each projected onto the section's atlas plane
        and carried back through its current registration, its deformation's
        inverse included. :meth:`plane_distance_um` says how far off the
        plane each point lies."""
        from langslice.tools.looking.points import section_points

        record = self._records.get(section)
        return self._points(section_points, record.id, xyz_um, frame).xy

    def plane_distance_um(self, section: object, xyz_um: Any) -> np.ndarray:
        """How far each atlas point *xyz_um* lies off the section's atlas
        plane, in micrometres, ``(N,)``."""
        from langslice.tools.looking.points import section_points

        record = self._records.get(section)
        return self._points(section_points, record.id, xyz_um, "file").off_plane_um

    def region_at(
        self,
        section: object,
        xy: Any,
        *,
        frame: str = "file",
    ) -> list[dict[str, Any] | None]:
        """The atlas region under each section point *xy* (*frame* as
        :meth:`to_atlas_um`) through the section's current registration:
        ``{"id", "acronym", "name"}`` per point, None outside the atlas."""
        from langslice.tools.looking.points import atlas_points

        record = self._records.get(section)
        found = self._points(atlas_points, record.id, xy, frame)
        structures = self._run.workspace.atlas.structures
        out: list[dict[str, Any] | None] = []
        for value in found.ids.tolist():
            if not value:
                out.append(None)
                continue
            try:
                entry = structures[int(value)]
                out.append(
                    {"id": int(value), "acronym": str(entry["acronym"]), "name": str(entry["name"])}
                )
            except KeyError:
                out.append({"id": int(value), "acronym": None, "name": None})
        return out

    def _points(self, function: Callable[..., Any], name: str, values: Any, frame: str) -> Any:
        return function(self._run.job, self._run.workspace, name, values, frame=frame)
