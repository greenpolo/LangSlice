"""A section's landmark pairs: set as one list (:func:`set_landmarks`) and applied as a
VisuAlign triangulation (:func:`landmark_triangulation`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

import numpy as np
from pydantic import TypeAdapter, ValidationError
from scipy.ndimage import distance_transform_edt

from langslice.core.atlas.ontology import structure_table
from langslice.core.atlas.planes import ANNOTATION, AtlasPlanes
from langslice.core.geometry.affine import orientation_fractions
from langslice.core.geometry.linear_placement import digest
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.geometry.triangulation import DegenerateMesh, PiecewiseAffine, visualign_mesh
from langslice.core.geometry.warp_fields import mesh_fields, sample_field
from langslice.core.maps.section_maps import render_sizes, section_frame
from langslice.core.pictures.frame import Frame, frames_of
from langslice.core.refusal import RefusedError
from langslice.core.stack import record_store
from langslice.core.stack.deformation import DeformationRef, FitSummary, Folds, LandmarkWarp, Step
from langslice.core.stack.landmarks import (
    AtlasEnd,
    AtlasPoint,
    FilePoint,
    Landmarks,
    Pair,
    PairPlane,
    PicturePoint,
    SectionEnd,
    stale,
)
from langslice.core.stack.record_build import deformation_record
from langslice.core.stack.stack import named_section
from langslice.job.changing.warps import damage_on_plane

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job

Role = Literal["atlas", "section"]
DELETE_ALL = "all"
MAX_PAIR_PICTURES = 4
INSIDE_MARGIN_PX = 1.5
"""How far inside the atlas outline, native pixels, the point an off-atlas refusal names is."""
MAX_FOLDS_LISTED = 8
METHOD = "landmark_triangulation"
ATLAS_ENDS: TypeAdapter[PicturePoint | AtlasPoint] = TypeAdapter(AtlasEnd)
SECTION_ENDS: TypeAdapter[PicturePoint | FilePoint] = TypeAdapter(SectionEnd)
FILE_UNIT = "fractions of the section's image file"
NATIVE_UNIT = "native atlas plane pixels"
DISPLACEMENT_NOTE = (
    "displacement_mm is the whole deformation now applied to the section (every step "
    "since its linear placement, the landmark warp included); step_displacement_mm, when "
    "present, is only the change this application made over the warp it replaced or "
    "was applied onto."
)
FOLDS_NOTE = (
    "Folded triangles are applied as VisuAlign does (outlined in magenta on the picture). A "
    "fold means the section points of these pairs are ordered differently from their atlas "
    "points; fix those pairs' endpoints if it is wrong."
)


End = TypeVar("End", covariant=True)


@dataclass(frozen=True)
class Placed(Generic[End]):
    """An endpoint as given, where it lands (*xy*: native atlas pixels or section fractions)
    and the picture frame it was read on."""

    end: End
    xy: tuple[float, float]
    panel: Frame | None = None


def _inside(xy: np.ndarray, limits: np.ndarray, lands: str, unit: str, role: Role) -> None:
    """Refuse *xy* outside ``[0, limits)``, the sentence starting with *lands*."""
    if np.isfinite(xy).all() and np.all(xy >= 0) and np.all(xy < limits):
        return
    broken = []
    for name, value, limit in zip("xy", xy.tolist(), limits.tolist(), strict=True):
        if not np.isfinite(value):
            broken.append(f"{name} is not finite")
        elif value < 0:
            broken.append(f"{name} {value:.4g} is below 0")
        elif value >= limit:
            broken.append(f"{name} {value:.4g} is not below {limit:g}")
    raise RefusedError(
        f"{lands} at ({xy[0]:.4g}, {xy[1]:.4g}) in {unit}, outside the {role} image "
        f"({'; '.join(broken)})."
    )


def _plane_words(plane: Mapping[str, Any]) -> str:
    return f"{plane.get('position_mm')} mm, angles {list(plane.get('angles') or [0, 0])}"


def _cut(workspace: Workspace, plane: PairPlane) -> AtlasPlanes:
    return AtlasPlanes.at(workspace.atlas, plane.plane, plane.position_mm, *plane.angles)


def _panel(job: Job, record: SectionRecord, point: PicturePoint, role: Role, here: str) -> Frame:
    """The frame of picture *point* that shows *record*'s *role* under the point."""
    seq = point.picture
    picture = job.views.lookup(seq)
    if picture is None:
        newest = job.views.latest()
        raise RefusedError(
            f"{here}: there is no saved picture {seq}"
            + (f" (the newest is {newest.seq})" if newest else "")
            + ". Use the picture number a look reply gave.",
            picture=seq,
        )
    recipe = picture.recipe
    every = frames_of(recipe)
    panels = [held for held in every if held.shown(role) == record.id]
    if not panels:
        others = sorted({name for held in every if (name := held.shown(role))})
        shows = "section's atlas plane" if role == "atlas" else "section"
        raise RefusedError(
            f"{here}: picture {seq} has no {role} geometry for {record.id}"
            + (f" (it has it for {', '.join(others)})" if others else "")
            + f"; use a picture of this {shows} or an overlay of it drawn with look "
            f"(sections=[{record.id!r}]).",
            picture=seq,
        )
    eligible = [held for held in panels if held.contains((point.x, point.y))]
    if not eligible:
        boxes = dict.fromkeys(
            f"x {x0}-{x1 - 1}, y {y0}-{y1 - 1}" for x0, y0, x1, y1 in (p.bounds for p in panels)
        )
        raise RefusedError(
            f"{here}: the point ({point.x:g}, {point.y:g}) in picture {seq} is outside the "
            "image content (in a caption/gutter, or off the picture); image content is "
            f"{' or '.join(boxes)} in picture {seq}. Choose a point inside it.",
            picture=seq,
        )
    drawn = ({} if recipe is None else recipe.registration_context).get("plane") or {}
    now = PairPlane.of(job.state, record).to_json()
    if role == "atlas" and drawn != now:
        raise RefusedError(
            f"{here}: picture {seq} was drawn at the atlas plane {_plane_words(drawn)}, but "
            f"{record.id} is now at {_plane_words(now)}. Draw its atlas plane again with look "
            f"(sections=[{record.id!r}]) and place the point on that picture.",
            picture=seq,
        )
    return eligible[0]


def _atlas_end(
    job: Job, workspace: Workspace, record: SectionRecord, given: object, here: str
) -> Placed[PicturePoint | AtlasPoint]:
    try:
        end = ATLAS_ENDS.validate_python(given)
    except ValidationError:
        raise RefusedError(
            f"{here}: an atlas endpoint is picture, x and y, or atlas_um: 3 finite numbers."
        ) from None
    if isinstance(end, PicturePoint):
        panel = _panel(job, record, end, "atlas", here)
        assert panel.atlas is not None
        native = panel.to_native([end.x, end.y])
        lands = f"{here}: the point ({end.x:g}, {end.y:g}) in picture {end.picture} lands"
        _inside(
            native,
            np.asarray(panel.atlas.native_size),
            f"{lands} on the atlas plane",
            NATIVE_UNIT,
            "atlas",
        )
        return Placed(end, (float(native[0]), float(native[1])), panel)
    cut = _cut(workspace, PairPlane.of(job.state, record))
    native, off = cut.onto_plane(np.asarray(end.atlas_um, dtype=np.float64))
    rows, cols = cut.sample(ANNOTATION).shape
    lands = f"{here}: atlas_um {list(end.atlas_um)} lands"
    _inside(native, np.array([cols, rows]), lands, NATIVE_UNIT, "atlas")
    placed = end.model_copy(update={"off_plane_um": round(float(off), 1)})
    return Placed(placed, (float(native[0]), float(native[1])))


def _section_end(
    job: Job, workspace: Workspace, record: SectionRecord, given: object, here: str
) -> Placed[PicturePoint | FilePoint]:
    try:
        end = SECTION_ENDS.validate_python(given)
    except ValidationError:
        raise RefusedError(
            f"{here}: a section endpoint is picture, x and y, or file_px: 2 finite numbers."
        ) from None
    if isinstance(end, FilePoint):
        size = np.asarray(render_sizes(workspace, record.id).file_size, dtype=np.float64)
        fraction = (np.asarray(end.file_px, dtype=np.float64) + 0.5) / size
        lands = f"{here}: file_px {list(end.file_px)} lands"
        _inside(fraction, np.ones(2), lands, FILE_UNIT, "section")
        return Placed(end, (float(fraction[0]), float(fraction[1])))
    panel = _panel(job, record, end, "section", here)
    assert panel.section is not None
    key = panel.section.warp_key
    warp = job.deformations.get(record.id, key) if key else None
    if key and warp is None:
        raise RefusedError(
            f"{here}: the warped view in picture {end.picture} needs its stored inverse "
            "mapping, which is gone; draw the section again with look.",
            picture=end.picture,
        )
    fraction = panel.to_section([end.x, end.y], warp)[0]
    route = " after the inverse of its current warp" if warp else ""
    lands = f"{here}: the point ({end.x:g}, {end.y:g}) in picture {end.picture} lands"
    try:
        _inside(fraction, np.ones(2), f"{lands} on the section{route}", FILE_UNIT, "section")
    except RefusedError as exc:
        raise RefusedError(
            f"{exc.message} A point inside the picture can still fall outside the image (margin "
            "around the section, or the warp carries it off). Coordinates are never clamped.",
            picture=end.picture,
        ) from None
    return Placed(end, (float(fraction[0]), float(fraction[1])), panel)


def _label_at(annotation: np.ndarray, native_xy: Sequence[float]) -> int:
    """The annotation id at native point *native_xy*; 0 off the plane."""
    c, r = int(np.rint(native_xy[0])), int(np.rint(native_xy[1]))
    inside = 0 <= r < annotation.shape[0] and 0 <= c < annotation.shape[1]
    return int(annotation[r, c]) if inside else 0


def _refuse_outside(
    cut: AtlasPlanes,
    annotation: np.ndarray,
    placed: Sequence[tuple[str, Placed[PicturePoint | AtlasPoint]]],
) -> None:
    """Refuse the atlas endpoints of *placed* off the atlas, naming the nearest point inside."""
    outside = [(label, end) for label, end in placed if not _label_at(annotation, end.xy)]
    if not outside:
        return
    inside = annotation != 0
    deep = np.asarray(distance_transform_edt(inside)) >= INSIDE_MARGIN_PX
    target = deep if deep.any() else inside
    nearest = np.asarray(
        distance_transform_edt(~target, return_distances=False, return_indices=True)
    )
    rows, cols = annotation.shape
    sentences = []
    for label, placed_end in outside:
        c, r = (
            int(np.clip(np.rint(v), 0, n - 1))
            for v, n in zip(placed_end.xy, (cols, rows), strict=True)
        )
        near = [float(nearest[1][r, c]), float(nearest[0][r, c])]
        end = placed_end.end
        if isinstance(end, PicturePoint):
            sentence = (
                f"{label}, atlas endpoint: the point ({end.x:g}, {end.y:g}) in picture "
                f"{end.picture} is outside the atlas, where no brain is drawn, so it would pair "
                "empty atlas with the tissue"
            )
            if target.any() and placed_end.panel is not None:
                px, py = placed_end.panel.from_native(near)
                sentence += (
                    f"; the nearest point inside it is ({px:.0f}, {py:.0f}) in picture "
                    f"{end.picture}"
                )
        else:
            given = list(end.atlas_um)
            sentence = (
                f"{label}, atlas endpoint: atlas_um {given} is outside the atlas on the "
                "section's plane, where no brain is drawn, so it would pair empty atlas with "
                "the tissue"
            )
            if target.any():
                um = np.round(cut.points_um([near]).reshape(3), 1).tolist()
                sentence += f"; the nearest point inside it is atlas_um {um}"
        sentences.append(sentence + ".")
    raise RefusedError(
        " ".join(sentences) + " Nothing was written. Send the pairs again with each atlas "
        "endpoint at the point inside the atlas given above; for a pair on the outline, put "
        "the atlas endpoint on the drawn border or just inside it.",
        pairs=[label for label, _end in outside],
    )


@dataclass(frozen=True)
class LandmarksEdited:
    """What :func:`set_landmarks` wrote, and the section's pairs as they are now."""

    section: str
    written: bool
    changed: tuple[str, ...]
    atlas_endpoint_regions: dict[str, str]
    pairs: tuple[Pair, ...]

    def reply(self) -> dict[str, Any]:
        """``status``, ``section``, ``written``, ``atlas_endpoint_regions`` when pairs were given,
        and ``landmarks``: each pair's id and endpoints as given."""
        reply: dict[str, Any] = {"status": "ok", "section": self.section, "written": self.written}
        if self.atlas_endpoint_regions:
            reply["atlas_endpoint_regions"] = self.atlas_endpoint_regions
        reply["landmarks"] = [
            {"id": pair.id, "atlas": pair.atlas.to_json(), "section": pair.section.to_json()}
            for pair in self.pairs
        ]
        return reply


def set_landmarks(
    job: Job,
    workspace: Workspace,
    section: str,
    pairs: Sequence[Mapping[str, object]] = (),
    delete: Sequence[str] = (),
) -> LandmarksEdited:
    """Replace the section's pairs with *pairs* (ids ``L1``, ``L2``, ... in list order),
    applying no deformation; ``delete=["all"]`` clears them; with neither nothing is written."""
    if list(delete) not in ([], [DELETE_ALL]):
        raise RefusedError(
            f'delete is ["{DELETE_ALL}"] or nothing: pairs is the section\'s whole list, '
            "so a pair is deleted by sending the list without it."
        )
    record = named_section(job.state, section)
    if not (pairs or delete):
        return LandmarksEdited(record.id, False, (), {}, record.pairs)
    placed: list[tuple[Placed[PicturePoint | AtlasPoint], Placed[PicturePoint | FilePoint]]] = []
    for index, given in enumerate(pairs):
        label = f"pairs[{index}]"
        if set(given) != {"atlas", "section"}:
            raise RefusedError(
                f"{label}: a pair is its atlas and section endpoints, no more; pairs is the "
                "section's whole list, so send every pair with both endpoints."
            )
        atlas = _atlas_end(job, workspace, record, given["atlas"], f"{label}, atlas endpoint")
        tissue = _section_end(
            job, workspace, record, given["section"], f"{label}, section endpoint"
        )
        placed.append((atlas, tissue))
    plane = PairPlane.of(job.state, record)
    regions: dict[str, str] = {}
    if placed:
        cut = _cut(workspace, plane)
        annotation = cut.sample(ANNOTATION)
        _refuse_outside(cut, annotation, [(f"pairs[{i}]", a) for i, (a, _) in enumerate(placed)])
        structures = structure_table(workspace.atlas)
        for index, (atlas, _tissue) in enumerate(placed):
            label = _label_at(annotation, atlas.xy)
            entry = structures.get(label)
            words = f"{entry['acronym']} ({entry['name']})" if entry else f"region {label}"
            regions[f"L{index + 1}"] = words
    made = tuple(
        Pair(
            id=f"L{index + 1}",
            atlas=atlas.end,
            atlas_native_xy=atlas.xy,
            section=tissue.end,
            section_fraction_xy=tissue.xy,
            plane=plane,
        )
        for index, (atlas, tissue) in enumerate(placed)
    )
    current = Landmarks(next_id=len(made) + 1, pairs=made) if made else None
    written = job.set_section(record.id, landmarks=current)
    return LandmarksEdited(record.id, written, tuple(p.id for p in made), regions, made)


@dataclass(frozen=True)
class LandmarksApplied:
    """What :func:`landmark_triangulation` applied, or found applied."""

    section: str
    written: bool
    built_from: tuple[str, ...]
    summary: FitSummary | None
    folds: Folds | None
    composed: bool = False
    replaced: bool = False

    def reply(self) -> dict[str, Any]:
        """``status``, ``section``, ``written``, ``landmark_count``, ``built_from``, ``composed``
        and ``replaced`` when written, the numbers and their note, and ``folds``."""
        reply: dict[str, Any] = {
            "status": "ok",
            "section": self.section,
            "written": self.written,
            "landmark_count": len(self.built_from),
            "built_from": list(self.built_from),
        }
        if self.written:
            reply |= {"composed": self.composed, "replaced": self.replaced}
        if self.summary is not None:
            reply |= self.summary.to_json()
        reply["displacement_note"] = DISPLACEMENT_NOTE
        if self.folds is not None:
            triangles = self.folds.triangles
            ids = sorted({i for tri in triangles for i in tri}, key=lambda s: (len(s), s))
            reply["folds"] = {
                "area_fraction": self.folds.area_fraction,
                "pairs": ids,
                "triangles": [list(tri) for tri in triangles[:MAX_FOLDS_LISTED]],
                "triangle_count": len(triangles),
                "note": FOLDS_NOTE,
            }
        return reply


def _mesh(
    names: Sequence[str], source: np.ndarray, target: np.ndarray, size: tuple[int, int]
) -> PiecewiseAffine:
    """The VisuAlign mesh of the pairs and the four fixed corners; invalid geometry is refused."""
    try:
        return visualign_mesh(source, target, size=size)
    except DegenerateMesh as exc:
        groups = "; ".join(
            ", ".join("a fixed corner" if i < 4 else names[i - 4] for i in group)
            for group in exc.vertices[:6]
        )
        message = (
            f"Pairs with the same section point cannot be triangulated ({groups}). Move one "
            "section endpoint of each group, or leave one pair out, then apply again."
            if exc.repeated
            else f"The section points of {groups} lie on one line, a zero-area triangle. Move "
            "one of those section endpoints off the line, or leave one pair out, then apply again."
        )
        raise RefusedError(
            message,
            pairs=sorted({names[i - 4] for group in exc.vertices for i in group if i >= 4}),
        ) from exc


def landmark_triangulation(job: Job, workspace: Workspace, section: str) -> LandmarksApplied:
    """Apply the section's pairs as a piecewise-affine warp composed onto its deformation; a
    landmark warp it holds is replaced on the deformation that one was built on."""
    record = named_section(job.state, section)
    pairs = record.pairs
    names = tuple(pair.id for pair in pairs)
    if len(pairs) < 3:
        raise RefusedError(
            f"{record.id} has {len(pairs)} saved pair(s); at least three corresponding pairs are "
            "required (set_landmarks writes them); add pairs, then apply again."
        )
    if stale_ids := [pair.id for pair in pairs if stale(job.state, record, pair)]:
        raise RefusedError(
            f"Pairs {', '.join(stale_ids)} were placed against an earlier atlas plane of "
            f"{record.id}. Draw its current atlas plane with look, then send the section's pairs "
            "again with set_landmarks, their atlas endpoints placed on that plane.",
            pairs=stale_ids,
        )
    revision = digest([[p.id, p.atlas_native_xy, p.section_fraction_xy] for p in pairs])
    held = record.deformation
    applied = None if held is None else held.landmark
    if held is not None and applied is not None and applied.revision == revision:
        return LandmarksApplied(record.id, False, names, held.summary, applied.folds)
    if record.transform is None:
        raise RefusedError(workspace.settings.missing_transform)
    current = job.deformations.current(job.state, record)
    if held is not None and current is None:
        raise RefusedError(
            "The current deformation cannot be read; write the section a new one first."
        )
    steps: tuple[Step, ...] = ()
    records: tuple[str, ...] = ()
    previous = current
    if held is not None:
        steps, records = held.steps, held.records
    if held is not None and applied is not None:
        steps, records = held.steps[:-1], held.records[1:]
        previous = job.deformations.get(record.id, records[0]) if records else None
        if records and previous is None:
            raise RefusedError(
                f"{record.id}: the deformation its landmark warp was built on is not saved; "
                "write the section a new deformation first."
            )
    try:
        frame = section_frame(job.state, workspace, record)
        size, mm = frame.fixed_size, frame.spacing_mm
        turn = AffineTransform(orientation_fractions(record.rotation_deg, record.flip))
        source = turn.transform_points([p.section_fraction_xy for p in pairs]) * size - 0.5
        to_pixels = AffineTransform(frame.placement.plane_to_pixels(mm))
        target = to_pixels.transform_points([p.atlas_native_xy for p in pairs])
        if previous is not None:
            target += sample_field(previous.inverse_field_mm, target) / previous.mm_per_px
        mesh = _mesh(names, source, target, size)
        forward_mm, inverse_mm = mesh_fields(mesh, size, mm)
        if not (np.isfinite(forward_mm).all() and np.isfinite(inverse_mm).all()):
            raise ValueError("The mesh does not cover the full section frame")
        result = deformation_record(
            workspace.atlas,
            frame.placement,
            mm,
            forward_mm,
            inverse_mm,
            method=METHOD,
            inverse_source="exact inverse on the same landmark triangles",
            facts={
                "mesh": {
                    "source_xy": mesh.source.tolist(),
                    "target_xy": mesh.target.tolist(),
                    "simplices": mesh.simplices.tolist(),
                }
            },
            previous=previous,
            landmark_warp=True,
            damage=damage_on_plane(job.state, workspace, record, frame),
        )
    except (ValueError, OSError) as exc:
        raise RefusedError(str(exc)) from exc
    folded = tuple(
        tuple(names[i - 4] for i in sorted(tri) if i >= 4) for tri in mesh.folded_triangles()
    )
    folds = None
    if folded:
        yy, xx = np.indices((size[1], size[0]), dtype=float)
        grid = np.stack([xx, yy], -1)
        folds = Folds(area_fraction=round(mesh.folded_fraction(grid), 5), triangles=folded)
    linear = record_store.linear_key(job.state, record)
    key = digest({"landmarks": revision, "linear": linear, "previous": records[:1]})
    job.deformations.put(key, result)
    job.deformations.save(record.id, key, result)
    numbers = record_store.summary(result, current)
    step = Step(
        method=METHOD,
        start="linear" if previous is None else "current",
        settings={"landmark_count": len(pairs)},
    )
    job.set_section(
        record.id,
        deformation=DeformationRef(
            key=key,
            linear_key=linear,
            steps=(*steps, step),
            records=(record_store.folder_name(key), *records),
            summary=numbers,
            inverse_source=result.inverse_source,
            landmark=LandmarkWarp(revision=revision, folds=folds),
        ),
    )
    return LandmarksApplied(
        section=record.id,
        written=True,
        built_from=names,
        summary=numbers,
        folds=folds,
        composed=previous is not None,
        replaced=applied is not None,
    )
