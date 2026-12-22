"""Edit persistent corresponding pairs; explicitly apply their triangulation."""

from __future__ import annotations

import copy
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from langslice.core.atlas.tree import structure_table
from langslice.core.geometry import landmarks as geometry
from langslice.core.jsonable import JsonObject
from langslice.core.pictures.frame import Frame, frames_of
from langslice.core.pictures.grid import source_frame
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.landmarks import Endpoint, Landmarks, Pair
from langslice.job.refusal import named_section

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job

logger = logging.getLogger(__name__)


DELETE_ALL = "all"
GIVEN = 0
"""The picture number of an endpoint given as coordinates (``file_px``, ``atlas_um``), placed on
no picture."""
COORDINATES = {"section": "file_px", "atlas": "atlas_um"}
"""The key of an endpoint given as coordinates, by role: image file pixels ``[x, y]`` for the
section end, atlas micrometres ``[x, y, z]`` (the atlas's axis order) for the atlas end."""


def landmark_section(job: Job, section: str) -> SectionRecord:
    """The section a landmark call names (a filename or its stem); ``NOT_FOUND`` if none."""
    return named_section(job.state, section)


def _span(low: float, high: float) -> str:
    return f"{int(np.floor(low))}-{int(np.ceil(high)) - 1}"


def _content(seq: int, frames: Sequence[Frame], frame: Any = None) -> str:
    """Where picture *seq*'s image content lies, from its frames' bounds."""
    boxes = []
    for held in frames:
        x0, y0, x1, y1 = held.bounds
        if frame is not None:
            x0, y0 = frame.to_source([x0 - 0.5, y0 - 0.5]) + 0.5
            x1, y1 = frame.to_source([x1 - 0.5, y1 - 0.5]) + 0.5
        text = f"x {_span(x0, x1)}, y {_span(y0, y1)}"
        if text not in boxes:
            boxes.append(text)
    return f"image content is {' or '.join(boxes)} in picture {seq}"


def _bounds_words(point: np.ndarray, limits: np.ndarray) -> str:
    """Which bound of ``0 <= x < width, 0 <= y < height`` each coordinate of *point* breaks."""
    broken = []
    for name, value, limit in zip("xy", point.tolist(), limits.tolist(), strict=True):
        if not np.isfinite(value):
            broken.append(f"{name} is not finite")
        elif value < 0:
            broken.append(f"{name} {value:.4g} is below 0")
        elif value >= limit:
            broken.append(f"{name} {value:.4g} is not below {limit:g}")
    return "; ".join(broken)


def _plane_words(plane: dict[str, Any]) -> str:
    angles = plane.get("angles") or [0, 0]
    return f"{plane.get('position_mm')} mm, angles {list(angles)}"


def _given_endpoint(
    job: Job,
    workspace: Workspace,
    record: SectionRecord,
    point: dict[str, Any],
    role: str,
    here: str,
) -> Endpoint:
    """The saved endpoint of *point*, given as coordinates (:data:`COORDINATES`): a section end
    as fractions of its image file, an atlas end projected onto the section's atlas plane now."""
    from langslice.core.atlas.planes import AtlasPlanes
    from langslice.core.maps.section_maps import render_sizes
    from langslice.job.looking.atlas import plane_annotation

    key = COORDINATES[role]
    size = 3 if role == "atlas" else 2
    if set(point) != {key}:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message=f"{here}: an endpoint is picture, x and y, or {key} alone.",
        )
    try:
        given = np.asarray(point[key], dtype=np.float64)
    except (TypeError, ValueError):
        given = np.empty(0)
    if given.shape != (size,) or not np.isfinite(given).all():
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message=f"{here}: {key} is {size} finite numbers.",
        )
    values = cast("list[float]", given.tolist())
    if role == "section":
        file_size = np.asarray(render_sizes(workspace, record.id).file_size, dtype=np.float64)
        canonical = (given + 0.5) / file_size
        limits, context, facts = np.ones(2), {}, {key: values}
        unit = "fractions of the section's image file"
    else:
        plane = geometry.plane_context(job.state, record)
        if record.position_mm is None:
            raise RefusedError(
                RefusalCode.PRECONDITION,
                message=f"{here}: {record.id} has no atlas plane yet; place it first.",
            )
        angles = plane["angles"]
        cut = AtlasPlanes.at(
            workspace.atlas, plane["plane"], float(plane["position_mm"]), angles[0], angles[1]
        )
        native, off = cut.onto_plane(given)
        canonical = np.asarray(native, dtype=np.float64)
        rows, cols = plane_annotation(workspace, plane).shape
        limits = np.array([cols, rows], dtype=np.float64)
        context = {"plane": plane}
        facts = {key: values, "off_plane_um": round(float(off), 1)}
        unit = "native atlas plane pixels"
    if np.any(canonical < 0) or np.any(canonical >= limits):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message=(
                f"{here}: {key} {values} lands at ({canonical[0]:.4g}, {canonical[1]:.4g}) in "
                f"{unit}, outside the {role} image ({_bounds_words(canonical, limits)})."
            ),
        )
    canonical_x, canonical_y = cast("list[float]", canonical.tolist())
    return Endpoint(
        canonical_xy=(canonical_x, canonical_y),
        picture=GIVEN,
        pixel_xy=(canonical_x, canonical_y) if role == "atlas" else (values[0], values[1]),
        registration_context=context,
        geometry=facts,
    )


def _endpoint(
    job: Job,
    workspace: Workspace,
    record: SectionRecord,
    point: dict[str, Any],
    role: str,
    label: str = "the pair",
) -> Endpoint:
    """The saved endpoint of *point* in *role*, placed on a picture or given as coordinates;
    *label* names its pair for refusals."""
    here = f"{label}, {role} endpoint"
    if not isinstance(point, dict):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message=f"{here}: an endpoint is an object with picture, x and y.",
        )
    if set(point) & set(COORDINATES.values()):
        if COORDINATES[role] not in point:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                message=f"{here}: a {role} endpoint given as coordinates is {COORDINATES[role]}.",
            )
        return _given_endpoint(job, workspace, record, point, role, here)
    try:
        seq, x, y = int(point["picture"]), float(point["x"]), float(point["y"])
        given = (x, y)
    except (KeyError, TypeError, ValueError):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message=f"{here}: an endpoint needs picture, x and y in pixels, or "
            f"{COORDINATES[role]}.",
        ) from None
    if point.get("picture") != seq or isinstance(point.get("picture"), bool):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, message=f"{here}: picture is a whole saved picture number."
        )
    if set(point) - {"picture", "x", "y"}:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, message=f"{here}: an endpoint accepts picture, x and y only."
        )
    picture = job.views.lookup(seq)
    if picture is None:
        raise RefusedError(
            RefusalCode.NOT_FOUND,
            picture=seq,
            message=f"{here}: there is no saved picture {seq}"
            + (
                f" (the newest is {newest.seq})"
                if (newest := job.views.latest(exclude_tool=None))
                else ""
            )
            + ". Use the picture number a look or zoom reply gave.",
        )
    recipe = picture.recipe or {}
    frame = source_frame(recipe)
    if frame is not None and np.isfinite([x, y]).all():
        x, y = (float(v) for v in frame.to_picture([x, y]))
    every = frames_of(recipe)
    panels = [held for held in every if held.shown(role) == record.id]
    if not panels:
        others = sorted({name for held in every if (name := held.shown(role))})
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            picture=seq,
            message=(
                f"{here}: picture {seq} has no {role} geometry for {record.id}"
                + (f" (it has it for {', '.join(others)})" if others else "")
                + "; use a picture "
                + (
                    "of this section's atlas plane or an overlay of it"
                    if role == "atlas"
                    else "of this section or an overlay of it"
                )
                + f" drawn with look (sections=[{record.id!r}])."
            ),
        )
    where = f"({given[0]:g}, {given[1]:g}) in picture {seq}"
    eligible = [held for held in panels if held.contains((x, y))]
    if not eligible or not np.isfinite([x, y]).all():
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            picture=seq,
            message=(
                f"{here}: the point {where} is outside the image content (in a caption/gutter, "
                f"or off the picture); {_content(seq, panels, frame)}. Choose a point inside it "
                "(on a zoom, the numbers its grid prints)."
            ),
        )
    panel = eligible[0]
    held = recipe.get("registration_context") or {}
    if role == "atlas":
        now = geometry.plane_context(job.state, record)
        if held.get("plane") != now:
            raise RefusedError(
                RefusalCode.STALE_INPUT,
                picture=seq,
                message=(
                    f"{here}: picture {seq} was drawn at the atlas plane "
                    f"{_plane_words(held.get('plane') or {})}, but {record.id} is now at "
                    f"{_plane_words(now)}. Draw its atlas plane again with look "
                    f"(sections=[{record.id!r}]) and place the point on that picture."
                ),
            )
        canonical = panel.to_native([x, y])
        assert panel.atlas is not None
        limits = np.asarray(panel.atlas.native_size)
        unit = "native atlas plane pixels"
        route = "on the atlas plane"
    else:
        warp = None
        assert panel.section is not None
        key = panel.section.warp_key
        if key:
            try:
                warp = job.deformations.get(record.id, key)
            except ValueError:
                logger.warning("Landmark view warp of %s unreadable", record.id, exc_info=True)
                warp = None
            if warp is None:
                raise RefusedError(
                    RefusalCode.IO_ERROR,
                    picture=seq,
                    message=f"{here}: the warped view in picture {seq} needs its stored "
                    "inverse mapping, which is gone; draw the section again with look.",
                )
        canonical = panel.to_section([x, y], warp)[0]
        limits = np.ones(2)
        unit = "fractions of the section's image file"
        route = (
            "on the section after the inverse of its current warp"
            if warp is not None
            else "on the section"
        )
    if not np.isfinite(canonical).all() or np.any(canonical < 0) or np.any(canonical >= limits):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            picture=seq,
            message=(
                f"{here}: the point {where} lands {route} at "
                f"({canonical[0]:.4g}, {canonical[1]:.4g}) in {unit}, outside the {role} image "
                f"({_bounds_words(canonical, limits)}). A point inside the picture can still "
                "fall outside the image (margin around the section, or the warp carries it "
                "off). Coordinates are never clamped."
            ),
        )
    canonical_x, canonical_y = cast("list[float]", canonical.tolist())
    context = copy.deepcopy(cast("JsonObject", held))
    panel_facts = panel.to_json()
    return Endpoint(
        canonical_xy=(canonical_x, canonical_y),
        picture=seq,
        pixel_xy=given,
        registration_context=context,
        geometry=panel_facts,
    )


def _atlas_regions(
    workspace: Workspace, plane: dict[str, Any], items: Sequence[Pair]
) -> dict[str, str]:
    """The ``ACRONYM (name)`` drawn at each of *items*' atlas endpoints on *plane*, by pair id."""
    from langslice.job.looking.atlas import (
        label_at,
        plane_annotation,
        region_words,
    )

    if not items:
        return {}
    annotation = plane_annotation(workspace, plane)
    structures = structure_table(workspace.atlas)
    return {
        item.id: region_words(structures, label_at(annotation, item.atlas_native_xy) or 0)
        for item in items
    }


INSIDE_MARGIN_PX = 1.5


def _refuse_outside(
    job: Job, workspace: Workspace, plane: dict[str, Any], placed: Sequence[tuple[str, Pair]]
) -> None:
    """Refuse (``BAD_ARGUMENT``) an atlas endpoint of *placed* off the atlas on *plane*."""
    from scipy.ndimage import distance_transform_edt

    from langslice.job.looking.atlas import label_at, plane_annotation

    if not placed:
        return
    annotation = plane_annotation(workspace, plane)
    outside = [
        (label, pair) for label, pair in placed if not label_at(annotation, pair.atlas_native_xy)
    ]
    if not outside:
        return
    inside = annotation != 0
    depth = np.asarray(distance_transform_edt(inside))
    deep = depth >= INSIDE_MARGIN_PX
    target = deep if deep.any() else inside
    nearest = np.asarray(
        distance_transform_edt(~target, return_distances=False, return_indices=True)
    )
    sentences = []
    for label, pair in outside:
        endpoint = pair.atlas
        if endpoint.picture == GIVEN:
            sentences.append(_outside_given(workspace, plane, label, pair, target, nearest))
            continue
        seq = endpoint.picture
        x, y = endpoint.pixel_xy
        sentence = (
            f"{label}, atlas endpoint: the point ({x:g}, {y:g}) in picture {seq} is "
            "outside the atlas, where no brain is drawn, so it would pair empty atlas "
            "with the tissue"
        )
        c, r = (
            int(np.clip(np.rint(v), 0, n - 1))
            for v, n in zip(
                pair.atlas_native_xy, (annotation.shape[1], annotation.shape[0]), strict=True
            )
        )
        if target.any():
            row, col = int(nearest[0][r, c]), int(nearest[1][r, c])
            px, py = Frame.from_json(endpoint.geometry).from_native([float(col), float(row)])
            picture = job.views.lookup(seq)
            frame = source_frame((picture.recipe or {}) if picture is not None else None)
            if frame is not None:
                px, py = (float(v) for v in frame.to_source([px, py]))
            sentence += f"; the nearest point inside it is ({px:.0f}, {py:.0f}) in picture {seq}"
        sentences.append(sentence + ".")
    raise RefusedError(
        RefusalCode.BAD_ARGUMENT,
        pairs=[label for label, _pair in outside],
        message=" ".join(sentences) + " Nothing was written. Send the pairs "
        "again with each atlas endpoint at the point inside the atlas given above; for "
        "a pair on the outline, put the atlas endpoint on the drawn border or just "
        "inside it.",
    )


def _outside_given(
    workspace: Workspace,
    plane: dict[str, Any],
    label: str,
    pair: Pair,
    target: np.ndarray,
    nearest: np.ndarray,
) -> str:
    """The sentence of an atlas endpoint given in atlas micrometres that lies off the atlas."""
    from langslice.core.atlas.planes import AtlasPlanes

    given = pair.atlas.geometry.get(COORDINATES["atlas"])
    sentence = (
        f"{label}, atlas endpoint: atlas_um {given} is outside the atlas on the section's "
        "plane, where no brain is drawn, so it would pair empty atlas with the tissue"
    )
    if not target.any():
        return sentence + "."
    rows, cols = target.shape
    c, r = (
        int(np.clip(np.rint(v), 0, n - 1))
        for v, n in zip(pair.atlas_native_xy, (cols, rows), strict=True)
    )
    angles = plane["angles"]
    cut = AtlasPlanes.at(
        workspace.atlas, plane["plane"], float(plane["position_mm"]), angles[0], angles[1]
    )
    inside = cut.points_um([[float(nearest[1][r, c]), float(nearest[0][r, c])]]).reshape(3)
    return sentence + f"; the nearest point inside it is atlas_um {np.round(inside, 1).tolist()}."


def _listing(job: Job, record: SectionRecord) -> list[dict[str, Any]]:
    states = geometry.pair_states(job.state, record)
    rows: list[dict[str, Any]] = []
    for pair in geometry.section_pairs(record):
        row: dict[str, Any] = {"id": pair.id}
        for role, endpoint in (("atlas", pair.atlas), ("section", pair.section)):
            if endpoint.picture == GIVEN:
                row[role] = dict(endpoint.geometry)
                continue
            x, y = endpoint.pixel_xy
            row[role] = {"picture": endpoint.picture, "x": round(x, 1), "y": round(y, 1)}
        row["state"] = states[pair.id]
        rows.append(row)
    return rows


def _edited_pair(
    job: Job,
    workspace: Workspace,
    section: SectionRecord,
    previous: Pair | None,
    pair_id: str,
    edit: JsonObject,
    label: str,
) -> Pair:
    atlas_end = None if previous is None else previous.atlas
    section_end = None if previous is None else previous.section
    if "atlas" in edit:
        given = cast("dict[str, Any]", edit["atlas"])
        atlas_end = _endpoint(job, workspace, section, given, "atlas", label)
    if "section" in edit:
        given = cast("dict[str, Any]", edit["section"])
        section_end = _endpoint(job, workspace, section, given, "section", label)
    assert atlas_end is not None and section_end is not None
    plane: JsonObject = {} if previous is None else previous.plane
    if "atlas" in edit:
        plane = geometry.plane_context(job.state, section)
    item = Pair(
        id=pair_id,
        atlas=atlas_end,
        atlas_native_xy=atlas_end.canonical_xy,
        section=section_end,
        section_fraction_xy=section_end.canonical_xy,
        plane=plane,
        stale=False,
    )
    if previous is not None:
        item = previous.model_copy(
            update={
                "atlas": item.atlas,
                "atlas_native_xy": item.atlas_native_xy,
                "section": item.section,
                "section_fraction_xy": item.section_fraction_xy,
                "plane": plane,
            }
        )
    return item.model_copy(update={"stale": geometry.stale(job.state, section, item)})


@dataclass(frozen=True)
class LandmarksEdited:
    """What :func:`set_landmarks` wrote, and the pairs as they are now."""

    section: str
    written: bool
    listing: bool
    changed: tuple[str, ...]
    deleted: tuple[str, ...]
    atlas_endpoint_regions: dict[str, str]
    landmarks: Sequence[JsonObject]
    warp: JsonObject

    def reply(self) -> dict[str, Any]:
        """The tool's reply: ``status``, ``section``, ``written``, a ``note`` for a listing,
        ``changed``, ``atlas_endpoint_regions``, ``deleted``, ``counts`` (pairs per state),
        ``landmarks`` (every pair for a listing, else only the pairs changed) and ``warp``; the
        empty ones left out.
        """
        reply: dict[str, Any] = {"status": "ok", "section": self.section, "written": self.written}
        if self.listing:
            reply["note"] = "No pairs or delete given: this is the listing; nothing was written."
        reply["changed"] = list(self.changed)
        if self.atlas_endpoint_regions:
            reply["atlas_endpoint_regions"] = self.atlas_endpoint_regions
        reply["deleted"] = list(self.deleted)
        states = [row["state"] for row in self.landmarks]
        reply["counts"] = {"total": len(states)} | {
            kind: states.count(kind) for kind in _PAIR_STATES
        }
        reply["landmarks"] = [
            row for row in self.landmarks if self.listing or row.get("id") in self.changed
        ]
        if self.warp:
            reply["warp"] = self.warp
        return reply


_PAIR_STATES = ("applied", "moved", "pending", "stale")


def set_landmarks(
    job: Job,
    workspace: Workspace,
    section: str,
    pairs: Sequence[dict[str, Any]] = (),
    delete: Sequence[str] = (),
) -> LandmarksEdited:
    """Atomically add/edit/delete pairs without applying any deformation.

    ``delete=["all"]`` clears the section's pairs (pair IDs are never reused). With no
    pairs and no delete nothing is written and the reply is the listing: one record per
    pair with its state (``applied``: in the landmark warp applied now; ``moved``: in it
    at other endpoints; ``pending``: saved but not in it; ``stale``: placed against an
    atlas plane the section has left), and ``warp``: the pairs the current warp was
    built from, those not in it, those deleted but still shaping it.
    """
    if (
        isinstance(pairs, (str, bytes))
        or not isinstance(pairs, Sequence)
        or any(not isinstance(pair, dict) for pair in pairs)
        or isinstance(delete, (str, bytes))
        or not isinstance(delete, Sequence)
        or any(not isinstance(pair_id, str) for pair_id in delete)
    ):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message="pairs is a list of objects; delete is a list of pair IDs.",
        )
    record = landmark_section(job, section)
    saved = record.landmarks or Landmarks()
    next_id = saved.next_id
    by_id = {pair.id: pair for pair in saved.pairs}
    if len(set(delete)) != len(delete) or len({p.get("id") for p in pairs if p.get("id")}) != sum(
        bool(p.get("id")) for p in pairs
    ):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message="A pair ID may be edited or deleted only once per batch.",
        )
    changed: list[str] = []
    placed: list[Pair] = []
    labels: list[str] = []
    deleted = list(by_id) if DELETE_ALL in delete else list(delete)
    if DELETE_ALL in delete and len(delete) > 1:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, message=f'delete ["{DELETE_ALL}"] stands alone.'
        )
    for pair_id in deleted:
        if pair_id not in by_id:
            raise RefusedError(
                RefusalCode.NOT_FOUND,
                id=pair_id,
                message=(
                    f"{record.id} has no pair {pair_id}; its pairs are "
                    f"{', '.join(by_id) or 'none'}."
                ),
            )
        del by_id[pair_id]
    for index, edit in enumerate(pairs):
        pair_id = str(edit.get("id") or "")
        label = f"pairs[{index}] ({pair_id or 'new pair'})"
        if pair_id and pair_id not in by_id:
            raise RefusedError(
                RefusalCode.NOT_FOUND,
                id=pair_id,
                message=(
                    f"{label}: {record.id} has no pair {pair_id}; its pairs are "
                    f"{', '.join(by_id) or 'none'}. Leave id out to add a pair."
                ),
            )
        if set(edit) - {"id", "atlas", "section"}:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                message=f"{label}: pair entries accept id, atlas and section only.",
            )
        if not any(role in edit for role in ("atlas", "section")):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, message=f"{label}: an edit needs at least one endpoint."
            )
        previous = by_id.get(pair_id)
        if not previous and (not edit.get("atlas") or not edit.get("section")):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                message=f"{label}: a new pair needs explicit atlas and section endpoints.",
            )
        if not pair_id:
            pair_id = f"L{next_id}"
            next_id += 1
        item = _edited_pair(job, workspace, record, previous, pair_id, edit, label)
        if "atlas" in edit:
            placed.append(item)
            labels.append(label)
        by_id[pair_id] = item
        changed.append(pair_id)
    _refuse_outside(
        job,
        workspace,
        geometry.plane_context(job.state, record),
        list(zip(labels, placed, strict=True)),
    )
    current = Landmarks(next_id=next_id, pairs=tuple(by_id.values()))
    before = job.snapshot()
    written = bool(pairs or delete) and record.landmarks != current
    if written:
        record.landmarks = current
        job.commit(before)
    return LandmarksEdited(
        section=record.id,
        written=written,
        listing=not (pairs or delete),
        changed=tuple(changed),
        deleted=tuple(deleted),
        atlas_endpoint_regions=_atlas_regions(
            workspace, geometry.plane_context(job.state, record), placed
        ),
        landmarks=_listing(job, record),
        warp=geometry.warp_report(job.state, record),
    )


MAX_PAIR_PICTURES = 4
