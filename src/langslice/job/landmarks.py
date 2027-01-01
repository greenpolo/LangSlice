"""A section's landmark pairs: set as one list (:func:`set_landmarks`) and applied as a
VisuAlign triangulation (:func:`landmark_triangulation`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Literal, TypeVar

import numpy as np
from pydantic import JsonValue, TypeAdapter, ValidationError
from scipy import ndimage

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
from langslice.core.stack.deformable_record import DeformableRecord, deformation_record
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
METHOD = "landmark_triangulation"
ATLAS_ENDS: TypeAdapter[PicturePoint | AtlasPoint] = TypeAdapter(AtlasEnd)
SECTION_ENDS: TypeAdapter[PicturePoint | FilePoint] = TypeAdapter(SectionEnd)
FILE_UNIT = "fractions of the section's image file"
NATIVE_UNIT = "native atlas plane pixels"
End_co = TypeVar("End_co", covariant=True)


@dataclass(frozen=True)
class Placed(Generic[End_co]):
    """An endpoint as given, where it lands (*xy*: native atlas pixels or section fractions)
    and the picture frame it was read on."""

    end: End_co
    xy: tuple[float, float]
    panel: Frame | None = None


def _inside(xy: np.ndarray, limits: np.ndarray, lands: str, unit: str, role: Role) -> None:
    """Refuse *xy* outside ``[0, limits)``, the sentence starting with *lands*."""
    if np.isfinite(xy).all() and np.all(xy >= 0) and np.all(xy < limits):
        return
    broken: list[str] = []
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


def _plane_words(plane: object) -> str:
    try:
        held = PairPlane.model_validate(plane)
    except ValidationError:
        return "no recorded plane"
    return f"{held.position_mm} mm, angles {list(held.angles)}"


def _cut(workspace: Workspace, plane: PairPlane) -> AtlasPlanes:
    return AtlasPlanes.at(workspace.atlas, plane.plane, plane.position_mm, *plane.angles)


def _panel(job: Job, record: SectionRecord, point: PicturePoint, role: Role, here: str) -> Frame:
    """The frame of picture *point* that shows *record*'s *role* under the point."""
    seq = point.picture
    picture = job.views.lookup(seq)
    if picture is None:
        raise RefusedError(f"{here}: there is no saved picture {seq}; use a number look gave.")
    recipe = picture.recipe
    panels = [held for held in frames_of(recipe) if held.shown(role) == record.id]
    if not panels:
        raise RefusedError(
            f"{here}: picture {seq} shows no {role} of {record.id}; use one look drew of it "
            f"(sections=[{record.id!r}]).",
            picture=seq,
        )
    eligible = [held for held in panels if held.contains((point.x, point.y))]
    if not eligible:
        boxes = " or ".join(
            dict.fromkeys(
                f"x {x0}-{x1 - 1}, y {y0}-{y1 - 1}" for x0, y0, x1, y1 in (p.bounds for p in panels)
            )
        )
        raise RefusedError(
            f"{here}: ({point.x:g}, {point.y:g}) is off the image content of picture {seq} "
            f"(a caption, gutter or past its edge); image content is {boxes}.",
            picture=seq,
        )
    context: Mapping[str, JsonValue] = {} if recipe is None else recipe.registration_context
    drawn = context.get("plane")
    now = PairPlane.of(job.state, record).to_json()
    if role == "atlas" and drawn != now:
        raise RefusedError(
            f"{here}: picture {seq} was drawn at the atlas plane {_plane_words(drawn)}, but "
            f"{record.id} is now at {_plane_words(now)}; place the point on a new look of it.",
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
    lands = f"{here}: the point lands"
    if isinstance(end, PicturePoint):
        panel = _panel(job, record, end, "atlas", here)
        native = panel.to_native([end.x, end.y])
        limits = np.zeros(2) if panel.atlas is None else np.asarray(panel.atlas.native_size)
        _inside(native, limits, f"{lands} on the atlas plane", NATIVE_UNIT, "atlas")
        return Placed(end, (float(native[0]), float(native[1])), panel)
    cut = _cut(workspace, PairPlane.of(job.state, record))
    native, off = cut.onto_plane(np.asarray(end.atlas_um, dtype=np.float64))
    rows, cols = cut.sample(ANNOTATION).shape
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
        _inside(fraction, np.ones(2), f"{here}: the point lands", FILE_UNIT, "section")
        return Placed(end, (float(fraction[0]), float(fraction[1])))
    panel = _panel(job, record, end, "section", here)
    key = None if panel.section is None else panel.section.warp_key
    warp = job.deformations.get(record.id, key) if key else None
    if key and warp is None:
        raise RefusedError(
            f"{here}: the warp picture {end.picture} was drawn under is gone; draw the section "
            "again with look.",
            picture=end.picture,
        )
    fraction = panel.to_section([end.x, end.y], warp)[0]
    lands = f"{here}: the point lands on the section{' through its warp' if warp else ''}"
    _inside(fraction, np.ones(2), lands, FILE_UNIT, "section")
    return Placed(end, (float(fraction[0]), float(fraction[1])), panel)


def _label_at(annotation: np.ndarray, native_xy: Sequence[float]) -> int:
    """The annotation id at native point *native_xy*; 0 off the plane."""
    c, r = int(np.rint(native_xy[0])), int(np.rint(native_xy[1]))
    inside = 0 <= r < annotation.shape[0] and 0 <= c < annotation.shape[1]
    return int(annotation[r, c]) if inside else 0


def _nearest_inside(annotation: np.ndarray) -> np.ndarray | None:
    """For every native pixel the ``(row, col)`` of the nearest one well inside the atlas."""
    inside = annotation != 0
    if not inside.any():
        return None
    distances: np.ndarray = np.asarray(ndimage.distance_transform_edt(inside))
    deep = distances >= INSIDE_MARGIN_PX
    target = deep if deep.any() else inside
    return np.asarray(
        ndimage.distance_transform_edt(~target, return_distances=False, return_indices=True)
    )


def _refuse_outside(
    cut: AtlasPlanes, annotation: np.ndarray, placed: Sequence[Placed[PicturePoint | AtlasPoint]]
) -> None:
    """Refuse the atlas endpoints of *placed* off the atlas, naming the nearest point inside."""
    outside = [(i, end) for i, end in enumerate(placed) if not _label_at(annotation, end.xy)]
    if not outside:
        return
    nearest = _nearest_inside(annotation)
    rows, cols = annotation.shape
    sentences: list[str] = []
    for index, held in outside:
        c, r = (
            int(np.clip(np.rint(v), 0, n - 1)) for v, n in zip(held.xy, (cols, rows), strict=True)
        )
        near = None if nearest is None else [float(nearest[1][r, c]), float(nearest[0][r, c])]
        end = held.end
        given = (
            f"({end.x:g}, {end.y:g}) in picture {end.picture}"
            if isinstance(end, PicturePoint)
            else f"atlas_um {list(end.atlas_um)}"
        )
        sentence = f"pairs[{index}]: the atlas endpoint {given} is off the atlas"
        if near is not None and isinstance(end, PicturePoint) and held.panel is not None:
            px, py = held.panel.from_native(near)
            sentence += f"; the nearest point inside is ({px:.0f}, {py:.0f})"
        elif near is not None and isinstance(end, AtlasPoint):
            um = np.round(cut.points_um([near]).reshape(3), 1).tolist()
            sentence += f"; the nearest point inside is atlas_um {um}"
        sentences.append(sentence + ".")
    raise RefusedError(
        " ".join(sentences) + " Nothing was written: send the pairs again with each atlas "
        "endpoint inside the atlas (on the drawn border, or just inside it, for the outline).",
        pairs=[f"pairs[{index}]" for index, _end in outside],
    )


@dataclass(frozen=True)
class LandmarksEdited:
    """What :func:`set_landmarks` wrote, and the section's pairs as they are now."""

    section: str
    written: bool
    changed: tuple[str, ...]
    atlas_endpoint_regions: dict[str, str]
    pairs: tuple[Pair, ...]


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
            f'delete is ["{DELETE_ALL}"] or nothing: pairs is the whole list, so a pair is '
            "deleted by sending the list without it."
        )
    record = named_section(job.state, section)
    if not (pairs or delete):
        return LandmarksEdited(
            section=record.id,
            written=False,
            changed=(),
            atlas_endpoint_regions={},
            pairs=record.pairs,
        )
    placed: list[tuple[Placed[PicturePoint | AtlasPoint], Placed[PicturePoint | FilePoint]]] = []
    for index, given in enumerate(pairs):
        if set(given) != {"atlas", "section"}:
            raise RefusedError(
                f"pairs[{index}]: a pair is its atlas and section endpoints, no more; pairs is "
                "the whole list, so send every pair with both."
            )
        here = f"pairs[{index}], atlas endpoint"
        atlas = _atlas_end(job, workspace, record, given["atlas"], here)
        here = f"pairs[{index}], section endpoint"
        placed.append((atlas, _section_end(job, workspace, record, given["section"], here)))
    plane = PairPlane.of(job.state, record)
    regions: dict[str, str] = {}
    if placed:
        cut = _cut(workspace, plane)
        annotation = cut.sample(ANNOTATION)
        _refuse_outside(cut, annotation, [atlas for atlas, _tissue in placed])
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
    return LandmarksEdited(
        section=record.id,
        written=written,
        changed=tuple(p.id for p in made),
        atlas_endpoint_regions=regions,
        pairs=made,
    )


@dataclass(frozen=True)
class LandmarksApplied:
    """What :func:`landmark_triangulation` applied (``written``) or found applied: the pairs it
    was ``built_from``, the deformation's ``summary`` (``displacement_mm`` the whole deformation
    since the linear placement, ``step_displacement_mm`` this warp's change over the one below),
    its folded triangles (``folds``, outlined in magenta: those pairs' section points are ordered
    unlike their atlas points), and whether it was ``composed`` onto a deformation or
    ``replaced`` a landmark warp."""

    section: str
    written: bool
    built_from: tuple[str, ...]
    summary: FitSummary | None
    folds: Folds | None
    composed: bool = False
    replaced: bool = False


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
        problem = (
            f"pairs with one section point ({groups})"
            if exc.repeated
            else f"section points on one line ({groups}), a zero-area triangle"
        )
        raise RefusedError(
            f"The pairs cannot be triangulated: {problem}. Move one of those section endpoints, "
            "or leave one pair out, then apply again.",
            pairs=sorted({names[i - 4] for group in exc.vertices for i in group if i >= 4}),
        ) from exc


@dataclass(frozen=True)
class _Below:
    """The deformation a landmark warp goes on (its steps, records and the record itself) and
    the section's current one."""

    steps: tuple[Step, ...]
    records: tuple[str, ...]
    previous: DeformableRecord | None
    current: DeformableRecord | None


def _below(job: Job, record: SectionRecord) -> _Below:
    """What the warp composes onto: the current deformation, or the one a landmark warp it holds
    was built on (which it replaces)."""
    held = record.deformation
    current = job.deformations.current(job.state, record)
    if held is None:
        return _Below((), (), current, current)
    if current is None:
        raise RefusedError(
            "The current deformation cannot be read; write the section a new one first."
        )
    if held.landmark is None:
        return _Below(held.steps, held.records, current, current)
    records = held.records[1:]
    previous = job.deformations.get(record.id, records[0]) if records else None
    if records and previous is None:
        raise RefusedError(
            f"{record.id}: the deformation its landmark warp was built on is not saved; write the "
            "section a new deformation first."
        )
    return _Below(held.steps[:-1], records, previous, current)


def _warp(
    job: Job, workspace: Workspace, record: SectionRecord, below: _Below
) -> tuple[DeformableRecord, PiecewiseAffine, tuple[int, int]]:
    """The landmark warp's record over the section's frame, its mesh and the frame's size."""
    pairs = record.pairs
    frame = section_frame(job.state, workspace, record)
    size, mm = frame.fixed_size, frame.spacing_mm
    turn = AffineTransform(orientation_fractions(record.rotation_deg, record.flip))
    source = turn.transform_points([p.section_fraction_xy for p in pairs]) * size - 0.5
    to_pixels = AffineTransform(frame.placement.plane_to_pixels(mm))
    target = to_pixels.transform_points([p.atlas_native_xy for p in pairs])
    previous = below.previous
    if previous is not None:
        target += sample_field(previous.inverse_field_mm, target) / previous.mm_per_px
    mesh = _mesh([p.id for p in pairs], source, target, size)
    forward_mm, inverse_mm = mesh_fields(mesh, size, mm)
    if not (np.isfinite(forward_mm).all() and np.isfinite(inverse_mm).all()):
        raise ValueError("The mesh does not cover the full section frame")
    triangles = {
        "source_xy": mesh.source.tolist(),
        "target_xy": mesh.target.tolist(),
        "simplices": mesh.simplices.tolist(),
    }
    result = deformation_record(
        workspace.atlas,
        frame.placement,
        mm,
        forward_mm,
        inverse_mm,
        method=METHOD,
        inverse_source="exact inverse on the same landmark triangles",
        facts={"mesh": triangles},
        previous=previous,
        landmark_warp=True,
        damage=damage_on_plane(job.state, workspace, record, frame),
    )
    return result, mesh, size


def landmark_triangulation(job: Job, workspace: Workspace, section: str) -> LandmarksApplied:
    """Apply the section's pairs as a piecewise-affine warp composed onto its deformation; a
    landmark warp it holds is replaced on the deformation that one was built on."""
    record = named_section(job.state, section)
    pairs = record.pairs
    names = tuple(pair.id for pair in pairs)
    if len(pairs) < 3:
        raise RefusedError(
            f"{record.id} has {len(pairs)} pair(s); a triangulation needs three (set_landmarks)."
        )
    if stale_ids := [pair.id for pair in pairs if stale(job.state, record, pair)]:
        raise RefusedError(
            f"Pairs {', '.join(stale_ids)} were placed on an earlier atlas plane of {record.id}: "
            "send them again with set_landmarks, the atlas endpoints on a new look of its plane.",
            pairs=stale_ids,
        )
    revision = digest([[p.id, p.atlas_native_xy, p.section_fraction_xy] for p in pairs])
    held = record.deformation
    applied = None if held is None else held.landmark
    if held is not None and applied is not None and applied.revision == revision:
        return LandmarksApplied(
            section=record.id,
            written=False,
            built_from=names,
            summary=held.summary,
            folds=applied.folds,
        )
    if record.transform is None:
        raise RefusedError(workspace.settings.missing_transform)
    below = _below(job, record)
    try:
        result, mesh, size = _warp(job, workspace, record, below)
    except (ValueError, OSError) as exc:
        raise RefusedError(str(exc)) from exc
    triangles: list[list[int]] = mesh.folded_triangles().tolist()
    folded = tuple(tuple(names[i - 4] for i in sorted(tri) if i >= 4) for tri in triangles)
    folds = None
    if folded:
        yy, xx = np.indices((size[1], size[0]), dtype=float)
        fraction = mesh.folded_fraction(np.stack([xx, yy], -1))
        folds = Folds(area_fraction=round(fraction, 5), triangles=folded)
    linear = record_store.linear_key(job.state, record)
    key = digest({"landmarks": revision, "linear": linear, "previous": below.records[:1]})
    job.deformations.put(key, result)
    job.deformations.save(record.id, key, result)
    numbers = record_store.summary(result, below.current)
    step = Step(
        method=METHOD,
        start="linear" if below.previous is None else "current",
        settings={"landmark_count": len(pairs)},
    )
    job.set_section(
        record.id,
        deformation=DeformationRef(
            key=key,
            linear_key=linear,
            steps=(*below.steps, step),
            records=(record_store.folder_name(key), *below.records),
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
        composed=below.previous is not None,
        replaced=applied is not None,
    )
