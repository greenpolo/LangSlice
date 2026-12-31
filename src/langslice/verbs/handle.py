"""The script door: ``langslice.open_job(folder)``, the job's tools as its methods, and the one
opener every door calls."""

from __future__ import annotations

import contextlib
import faulthandler
import functools
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

from pydantic import ConfigDict, JsonValue, with_config
from typing_extensions import TypedDict

from langslice.core.atlas.ontology import OVERLAY_DEPTH
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.requests import DEFAULT_EDGE_PX, clamp_resolution
from langslice.core.refusal import RefusedError
from langslice.core.stack.status import Angles, StatusRow
from langslice.core.workspace import Workspace
from langslice.job.atlas import Atlas
from langslice.job.changing.damage import DamageRegions
from langslice.job.folder.events import Door
from langslice.job.folder.layout import job_folder_for, locate_job_folder
from langslice.job.folder.opening import context, find, read_spec
from langslice.job.job import Job
from langslice.job.looking.look import LookMode, NotShown, ShownPicture
from langslice.job.picture import Picture, saved_picture
from langslice.job.pictures import Pictures
from langslice.job.registration import Registration
from langslice.job.run import Run
from langslice.job.script_run import log_script_start
from langslice.job.section import Reach, Records, Section, section_of
from langslice.job.settings.spec import JobSpec
from langslice.job.submit import Submitted
from langslice.job.writes import WriteResult, Writes
from langslice.verbs.events import ToolCall, ToolName, tool_call
from langslice.verbs.reference_card import write_card

if TYPE_CHECKING:
    from PIL import Image

    from langslice.core.atlas.atlas import BrainAtlas
    from langslice.job.exports.maps import SectionMaps
    from langslice.job.exports.placed import Progress, Skipped, Written
    from langslice.job.landmarks import LandmarksApplied, LandmarksEdited
    from langslice.job.looking.review import ReviewRow

logger = logging.getLogger(__name__)

OPEN_MAX_VIEW_EDGE = 1 << 15
DEFAULT_ATLAS_OPACITY = 0.5
Warp = Literal["applied", "none"]
SectionName = str | Section
T = TypeVar("T")


@with_config(ConfigDict(extra="forbid"))
class CuttingAngles(TypedDict, total=False):
    """Cutting angles for ``look``; a key left out keeps the stack's or the section's."""

    pitch_deg: float
    yaw_deg: float


@dataclass(frozen=True, kw_only=True)
class Reply:
    """A tool's answer. ``pictures`` are the pictures it drew, each saved
    (:class:`~langslice.job.picture.Picture`: ``path`` the file to open, ``number`` what
    ``set_landmarks`` names, ``image``, ``caption``)."""

    pictures: tuple[Picture, ...] = ()


@dataclass(frozen=True, kw_only=True)
class LookReply(Reply):
    """``look``'s answer: the pictures, those left out (MCP shows at most four) and the
    sections that could not be drawn."""

    not_shown: tuple[NotShown, ...] = ()
    render_failed: tuple[dict[str, str], ...] = ()
    resolution_note: str = ""


@dataclass(frozen=True, kw_only=True)
class StatusReply(Reply):
    """``status``'s answer: one row per section in stack order, the cutting angles (or
    ``"per section"``), the filenames after each interval break and the raw channels (one list,
    or each section's)."""

    rows: tuple[StatusRow, ...]
    cutting_angles_deg: Angles | Literal["per section"]
    interval_breaks: tuple[str, ...]
    raw_channels: list[str] | dict[str, list[str]]


@dataclass(frozen=True, kw_only=True)
class ReviewReply(Reply):
    """``review_comments``' answer: how many comments are open, and every comment."""

    open: int
    comments: tuple[ReviewRow, ...]
    not_shown: tuple[NotShown, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Shown(Reply, Generic[T]):
    """A landmark tool's answer: what it did (``result``), its pictures, and why they could not
    be drawn."""

    result: T
    render_failed: str = ""


@dataclass(frozen=True, kw_only=True)
class MapsExported:
    """``export_maps``' answer: the sections written and skipped, every file written."""

    written: tuple[str, ...]
    skipped: tuple[Skipped, ...]
    full_resolution: bool
    files: tuple[str, ...]
    seconds: float
    cells_skipped: tuple[Skipped, ...] = ()


@functools.cache
def tell_crashes() -> None:
    """Once, have a crash in native code write where the script was to standard error."""
    if faulthandler.is_enabled():
        return
    with contextlib.suppress(AttributeError, OSError, RuntimeError, ValueError):
        faulthandler.enable()


def _name(section: SectionName) -> str:
    return section.id if isinstance(section, Section) else str(section)


class JobHandle:
    """One open LangSlice job folder: ``job = langslice.open_job(folder)``.

    The job's tools are its methods (``look``, ``status``, ``mark_damage``, ``submit`` ...,
    ``help(job.look)`` for one); each returns a typed reply whose ``pictures`` are saved
    :class:`~langslice.job.picture.Picture` s, and a refused call raises
    :class:`~langslice.core.refusal.RefusedError` (``.message``).

    The job's things, for a method of your own: :attr:`atlas`, :attr:`sections` and
    :meth:`section`, :attr:`pictures`. A result of your own is a registration a section makes
    (``job.section(name).transform_from(matrix)``, ``.deformation_from(native_xy)``,
    ``.placed_at(position_mm)``, or ``langslice.register(section, method)``);
    ``registration.picture()`` draws it and :meth:`write` writes registrations as one write.
    :meth:`section_maps` gives a section's atlas coordinates and labels as arrays, :meth:`export`
    writes the job in another program's format. Every call is logged in ``logs/events.jsonl``.
    The job folder's ``AGENTS.md`` describes its files; ``help(langslice)`` lists the rest.
    """

    def __init__(
        self,
        job: Job,
        *,
        door: Door = "library",
        max_view_edge: int = OPEN_MAX_VIEW_EDGE,
        imported: dict[str, Any] | None = None,
    ) -> None:
        self.job = job
        self.door: Door = door
        self.imported = imported
        """The import report of :func:`create_job`'s *registration* file; None otherwise."""
        self.run = Run(
            job=job, workspace=self.workspace, spec=job.spec, max_view_edge=max_view_edge
        )
        records = Records(self.run)
        self._reach = Reach(self.run, records)
        self._atlas = Atlas(self.run, records)
        self._writes = Writes(self._reach)
        self._pictures = Pictures(self._reach)

    @property
    def workspace(self) -> Workspace:
        """The job's workspace: its atlas and section files."""
        workspace = self.job.workspace
        if workspace is None:
            raise ValueError("The job has no workspace")
        return workspace

    @property
    def folder(self) -> str:
        """The job folder."""
        return str(self.job.folder)

    @property
    def atlas(self) -> Atlas:
        """The job's atlas (:class:`~langslice.job.atlas.Atlas`): its facts, planes at any
        positions and cutting angles (``job.atlas.planes``), regions by name and its volumes."""
        return self._atlas

    @property
    def sections(self) -> list[Section]:
        """Every section as it stands now, in stack order
        (:class:`~langslice.job.section.Section`)."""
        self._reach.records.fresh()
        return [section_of(self._reach, record) for record in self.job.state.in_order()]

    def section(self, name: SectionName) -> Section:
        """One section as it stands now, by filename (the extension may be left off): its facts,
        images, fixed image grid (``.image()``), atlas plane (``.plane``) and points. Ask again
        after a write: a section's facts are as of when it was asked for."""
        return self._reach.section(_name(name))

    @property
    def pictures(self) -> Pictures:
        """Pictures of your own (:class:`~langslice.job.pictures.Pictures`): a registration's
        overlay, several pictures tiled into one sheet, a picture saved for you to open."""
        return self._pictures

    def write(
        self, registrations: Sequence[Registration], *, angles: Sequence[float] | None = None
    ) -> WriteResult:
        """Write *registrations* (a section's position, transform or deformation, made by
        ``job.section(name)``) as one write, and with *angles* ``(pitch_deg, yaw_deg)`` the
        stack's cutting angles. The answer has one row per registration, in order: ``ok``, or
        why it was not written (``help(Writes.write)`` has the rules)."""
        return self._writes.write(registrations, angles=angles)

    def writing(self) -> AbstractContextManager[Writes]:
        """``with job.writing():`` makes the writes inside one save, as the block ends."""
        return self._writes.writing()

    def _call(
        self, name: ToolName, targets: Sequence[str], arguments: Mapping[str, object]
    ) -> AbstractContextManager[ToolCall]:
        state = self.job.state
        ids = [record.id for ref in targets if (record := state.resolve(ref)) is not None]
        return tool_call(self.job, self.door, name, ids, arguments)

    def _edge(self, resolution: int) -> tuple[int | None, str]:
        """The long edge *resolution* asks for (0: None, the default size) held to the door's
        largest picture, and the reply's note when it was clamped."""
        if not resolution:
            return None, ""
        try:
            return clamp_resolution(resolution, self.run.max_view_edge, DEFAULT_EDGE_PX)
        except (TypeError, ValueError):
            raise RefusedError("resolution is a whole number of pixels.") from None

    def _every(self) -> list[str]:
        return [record.id for record in self.job.state.in_order()]

    def _saved(
        self, entries: Sequence[ShownPicture], images: Sequence[Image.Image]
    ) -> tuple[Picture, ...]:
        """The saved pictures *entries* number, with the *images* drawn for them."""
        return tuple(
            saved_picture(self.job, entry.number, image=image, caption=entry.caption)
            for entry, image in zip(entries, images, strict=False)
        )

    def look(
        self,
        mode: LookMode,
        sections: Sequence[SectionName] = (),
        positions_mm: Sequence[float] = (),
        images: Sequence[str] = (),
        atlas_layers: Sequence[str] = (),
        atlas_opacity: float = DEFAULT_ATLAS_OPACITY,
        warp: Warp = "applied",
        resolution: int = 0,
        depth: int = OVERLAY_DEPTH,
        cutting_angles: CuttingAngles | None = None,
        zoom: Sequence[float] = (),
        region: str = "",
    ) -> LookReply:
        """Draw pictures of sections and/or the atlas. Writes nothing.

        Captions state positions, angles, scale, and section image; pictures are numbered for
        job.set_landmarks.

        Args:
          mode: "section" (oriented whole image), "atlas" (at positions_mm, or named sections'
            planes), "overlay" (registered section + atlas_layers), "planes" (one section beside
            the atlas at each of positions_mm, all at one scale, to choose its depth and angles).
          sections: Filenames (extension optional; empty=all).
          positions_mm: Atlas mm along slicing axis ("atlas"/"planes", <=15 for planes).
          images: Image name (gray), or <=6 raw channels (colour); empty="preprocessed".
          atlas_layers: Atlas images and/or "borders"; empty="borders" (overlay) or "template"
            (atlas).
          atlas_opacity: 0-1 atlas opacity in "overlay".
          warp: "applied" (with deformation) or "none" (linear only).
          resolution: Long edge px (0=default).
          depth: Atlas ontology depth for "borders" (0=root; larger=finer).
          cutting_angles: Preview tilt for "atlas" with positions_mm, or "planes" (omitted key
            keeps stack's or the section's).
          zoom: [x0, y0, x1, y1] in pixels of this look's picture unzoomed (same mode, section
            or position and resolution), from its top-left: that box drawn again at more detail,
            from the image file where it can be. One section (atlas: one position). Zoom or
            region.
          region: Atlas acronym/id on one overlay (descendants included; "X:left"/"X:right" =
            one hemisphere of the animal; "X:shown_left"/"X:shown_right" or "X:shown_top"/
            "X:shown_bottom" = that half as the picture shows it): its whole extent, only its
            border drawn.

        Returns: The pictures drawn: in a script all of them; over MCP up to 4, the rest in
          not_shown.
        """
        from langslice.job.looking.look import look_pictures, look_requests

        names = [_name(section) for section in sections]
        given: dict[str, object] = {
            "mode": mode,
            "sections": list(names),
            "positions_mm": [float(value) for value in positions_mm],
            "images": [str(name) for name in images],
            "atlas_layers": [str(name) for name in atlas_layers],
            "atlas_opacity": atlas_opacity,
            "warp": warp,
            "resolution": resolution,
            "depth": depth,
            "cutting_angles": None if cutting_angles is None else dict(cutting_angles),
            "zoom": [float(value) for value in zoom],
            "region": region.strip(),
        }
        every = not names and mode != "atlas"
        with self._call("look", self._every() if every else names, given) as call:
            edge, note = self._edge(resolution)
            asked: dict[str, Any] = {
                "positions_mm": tuple(float(value) for value in positions_mm),
                "images": tuple(images),
                "atlas_layers": tuple(atlas_layers),
                "atlas_opacity": atlas_opacity,
                "warp": warp,
                "depth": depth,
                "cutting_angles": self._angles(cutting_angles),
                "zoom": tuple(float(value) for value in zoom),
                "region": region.strip(),
            }
            unset: dict[str, Any] = {
                "positions_mm": (),
                "images": (),
                "atlas_layers": (),
                "atlas_opacity": DEFAULT_ATLAS_OPACITY,
                "warp": "applied",
                "depth": OVERLAY_DEPTH,
                "cutting_angles": None,
                "zoom": (),
                "region": "",
            }
            fields = {key: value for key, value in asked.items() if value != unset[key]}
            requests = look_requests(self.job, mode, names, {**fields, "long_edge": edge})
            recipe: dict[str, JsonValue] = {"mode": mode, "sections": list(names)}
            if positions_mm:
                recipe["positions_mm"] = [float(value) for value in positions_mm]
            if zoom:
                recipe["zoom"] = [float(value) for value in zoom]
            if region.strip():
                recipe["region"] = region.strip()
            looked = look_pictures(
                self.job,
                self.workspace,
                requests,
                recipe,
                zoom=fields.get("zoom", ()),
                region=fields.get("region", ""),
            )
            pictures = self._saved(looked.entries, looked.pictures)
            call.shown(pictures)
            return LookReply(
                pictures=pictures,
                not_shown=tuple(looked.not_shown),
                render_failed=tuple(looked.failed),
                resolution_note=note,
            )

    def _angles(self, given: CuttingAngles | None) -> tuple[float, float] | None:
        if not given:
            return None
        pitch, yaw = self.job.state.view_angles
        try:
            return float(given.get("pitch_deg", pitch)), float(given.get("yaw_deg", yaw))
        except (TypeError, ValueError):
            raise RefusedError("cutting_angles takes numbers pitch_deg and yaw_deg.") from None

    def status(self) -> StatusReply:
        """Return stack state (sections, transforms, deformations, damage, raw channels,
        angles). Writes nothing.

        A section's id is its filename, the same in status, look and job.submit. While nothing
        is placed, the reply says so in one line instead of listing every row.
        """
        from langslice.job.looking.status import stack_status
        from langslice.verbs.prompt import raw_channels

        with self._call("status", self._every(), {}):
            table = stack_status(self.job)
            return StatusReply(
                rows=tuple(table.rows),
                cutting_angles_deg=table.cutting_angles_deg,
                interval_breaks=tuple(table.interval_breaks),
                raw_channels=raw_channels(self.workspace, self.job.state),
            )

    def review_comments(self) -> ReviewReply:
        """Read human review comments left in the LangSlice window. Writes nothing.

        Comments stay "open" until the section changes ("revised"). Returns overlays with yellow
        numbered boxes for open comments (plus box_px, look's zoom box on that overlay).
        """
        from langslice.job.looking.review import review_pictures

        with self._call("review_comments", [], {}) as call:
            reviewed = review_pictures(self.job, self.workspace)
            pictures = self._saved(reviewed.looked.entries, reviewed.looked.pictures)
            call.shown(pictures)
            return ReviewReply(
                open=sum(1 for row in reviewed.rows if row.state == "open"),
                comments=tuple(reviewed.rows),
                pictures=pictures,
                not_shown=tuple(reviewed.looked.not_shown),
            )

    def mark_damage(
        self, section: SectionName, regions: Sequence[str], note: str = "", resolution: int = 0
    ) -> DamageRegions:
        """Mark atlas regions missing or folded over other tissue. Every fit leaves marked
        regions out (deepslice leaves the section out of its vote); register takes damage=False
        to compare them. A fit of your own takes the same marks as
        langslice.damage_mask(section, planes), on any plane.

        Marks move with registration and take effect on the next fit (leaving current transform
        and deformation unchanged). Mark only large missing or folded regions (never fitted);
        not small tears, holes, low contrast, or intact shifted tissue (use landmarks for
        displaced pieces). One write.

        Args:
          section: Filename.
          regions: Acronyms/names/ids (descendants included; "X:left"/"X:right" = one
            hemisphere of the animal, on either side of the picture as the placement turns it;
            "X:shown_left"/"X:shown_right" or "X:shown_top"/"X:shown_bottom" = that half as the
            section's picture shows it). Replaces marks; empty clears.
          note: Damage note (user note stays first).
          resolution: Long edge px (0=default).

        Returns: What was marked, with a side-by-side shaded section and atlas preview.
        """
        from langslice.job.changing.damage import mark_damage

        name = _name(section)
        arguments: dict[str, object] = {
            "section": name,
            "regions": list(regions),
            "note": note,
            "resolution": resolution,
        }
        with self._call("mark_damage", [name], arguments) as call:
            edge, _note = self._edge(resolution)
            done = mark_damage(
                self.job,
                self.workspace,
                name,
                list(regions),
                note,
                picture_edge=edge or DEFAULT_EDGE_PX,
            )
            caption = (
                f"{done.id}: marked damage regions {', '.join(done.regions)} shaded on the "
                "section under its current registration (left) and on the atlas (right)"
            )
            drawn = [replace(picture, caption=caption) for picture in done.pictures]
            saved = self.job.views.write(tool="mark_damage", pictures=drawn, arguments=arguments)
            call.shown(saved)
            return replace(done, pictures=saved)

    def set_landmarks(
        self,
        section: SectionName,
        pairs: Sequence[Mapping[str, Mapping[str, Any]]] = (),
        delete: Sequence[str] = (),
        view: bool = True,
        resolution: int = 0,
    ) -> Shown[LandmarksEdited]:
        """Set a section's corresponding landmark pairs: *pairs* is its whole list and replaces
        the pairs it had. Does not apply a warp.

        Rules: at most 4 pairs with view=true; landmark_triangulation needs at least 3 pairs; an
        atlas endpoint must lie inside the atlas outline (not on blank ground) and a section
        endpoint on the section's tissue, both read on the picture they are drawn on. The pairs
        take the ids L1, L2, ... in list order, and the reply lists them all.

        Endpoints are x,y px from the named picture's top-left (including panel offsets; no
        fractions), a zoom's in its own pixels. Or give coordinates instead of a picture: a
        section endpoint {"file_px": [x, y]} (image file pixels), an atlas endpoint
        {"atlas_um": [x, y, z]} (projected onto the section's plane; the reply gives
        off_plane_um). Warped overlay points map back to the section. Refuses
        gutter/out-of-image/off-atlas points (off-atlas refusal gives nearest valid point).
        Atlas-only pictures require look(mode="atlas", sections=[section]). Plane changes flag
        atlas endpoints stale. Equal endpoints on an overlay anchor tissue in place. Omit both
        pairs and delete to list current pairs without writing. One write; run
        landmark_triangulation to apply.

        Args:
          section: Filename.
          pairs: Every pair of the section, each its atlas and section endpoints
            ({"atlas": {"picture": n, "x": x, "y": y}, "section": {...}}). Max 4 with view=true.
          delete: ["all"] to clear the pairs.
          view: Show atlas template / preprocessed crops per edited pair.
          resolution: Long edge px (0=default).
        """
        from langslice.core.pictures.landmarks import pair_picture
        from langslice.job.landmarks import MAX_PAIR_PICTURES
        from langslice.job.landmarks import set_landmarks as edited_landmarks
        from langslice.job.looking.look import save_pictures

        name = _name(section)
        given: list[dict[str, Any]] = [dict(pair) for pair in pairs]
        arguments: dict[str, object] = {
            "section": name,
            "pairs": given,
            "delete": list(delete),
            "view": view,
            "resolution": resolution,
        }
        with self._call("set_landmarks", [name], arguments) as call:
            edge, _note = self._edge(resolution)
            if view and len(pairs) > MAX_PAIR_PICTURES:
                raise RefusedError(
                    f"You sent {len(pairs)} pairs with view true, and a call draws one "
                    "picture per pair for at most four. Nothing was written. Send "
                    f"the same {len(pairs)} pairs again with view false (no pair "
                    "pictures; the pairs are listed in the reply).",
                )
            edited = edited_landmarks(self.job, self.workspace, name, given, delete)
            record = self.job.state.by_id(edited.section)
            if not view or not edited.changed or record is None:
                return Shown(result=edited)
            held = () if record.landmarks is None else record.landmarks.pairs
            try:
                drawn = [
                    pair_picture(
                        self.workspace,
                        self.job.state,
                        record,
                        pair,
                        store=self.job.deformations,
                        long_edge=edge or DEFAULT_EDGE_PX,
                    )
                    for pair in held
                    if pair.id in edited.changed
                ]
            except (RefusedError, *IMAGE_FAILURES) as exc:
                return Shown(result=edited, render_failed=str(exc))
            entries = save_pictures(self.job, "set_landmarks", drawn, {})
            pictures = self._saved(entries, [picture.image for picture in drawn])
            call.shown(pictures)
            return Shown(result=edited, pictures=pictures)

    def landmark_triangulation(
        self, section: SectionName, view: bool = True, resolution: int = 0
    ) -> Shown[LandmarksApplied]:
        """Apply a section's saved landmark pairs as a piecewise affine warp.

        VisuAlign Delaunay mesh over section points + 4 fixed corners 10% outside image;
        composes onto current deformation (re-running replaces this landmark step). Needs >=3
        pairs and linear placement; refuses repeated section points, zero-area triangles, and
        stale atlas planes. Anchor aligned tissue with equal-endpoint pairs so moves stay local.
        Folded triangles are applied and outlined in magenta. Editing pairs never warps until
        re-run.

        Args:
          section: Filename.
          view: Return overlay.
          resolution: Long edge px (0=default).
        """
        from langslice.job.landmarks import landmark_triangulation
        from langslice.job.looking.look import show_result

        name = _name(section)
        arguments: dict[str, object] = {"section": name, "view": view, "resolution": resolution}
        with self._call("landmark_triangulation", [name], arguments) as call:
            edge, _note = self._edge(resolution)
            applied = landmark_triangulation(self.job, self.workspace, name)
            if not view:
                return Shown(result=applied)
            shown = show_result(
                self.job,
                self.workspace,
                "landmark_triangulation",
                [applied.section],
                resolution=edge,
            )
            pictures = self._saved(shown.entries, shown.pictures)
            call.shown(pictures)
            failed = "; ".join(entry["message"] for entry in shown.failed)
            return Shown(result=applied, pictures=pictures, render_failed=failed)

    def submit(
        self, summary: str, notes: Sequence[str] = (), interval_breaks: Sequence[str] = ()
    ) -> Submitted:
        """End the run. Call once, last.

        Args:
          summary: 1-2 sentences on what you did.
          notes: Short observations to keep.
          interval_breaks: Filenames of sections AFTER a genuine spacing gap (empty if none).
        """
        from langslice.job.submit import submit

        arguments: dict[str, object] = {
            "summary": summary,
            "notes": list(notes),
            "interval_breaks": list(interval_breaks),
        }
        with self._call("submit", self._every(), arguments):
            return submit(
                self.job,
                summary=summary,
                notes=list(notes),
                interval_breaks=list(interval_breaks),
                workspace=self.workspace,
            )

    def export_maps(
        self, sections: Sequence[SectionName] = (), full_resolution: bool = False
    ) -> MapsExported:
        """Write per-section atlas maps and stack exports from current state. Changes no
        registration.

        Writes sections/<name>/{coords.tif, labels.tif, labels_fiji.tif, labels.csv,
        residual.tif, cells_ccf.csv} plus exports/{quicknii.json, visualign.json} and
        registration.json. Submit writes stack exports only; this writes per-section maps.
        Refused if all named sections are skipped.

        Args:
          sections: Filenames (empty=all).
          full_resolution: Write maps on original image pixels instead of working copy.
        """
        from langslice.job.exports.formats import export, write_stack
        from langslice.job.exports.placed import MapsFacts

        names = [_name(section) for section in sections]
        arguments: dict[str, object] = {"sections": names, "full_resolution": full_resolution}
        with self._call("export_maps", names, arguments):
            maps = export(
                self.job, self.workspace, "maps", sections=names, full_resolution=full_resolution
            )
            if maps.skipped and not maps.sections:
                raise RefusedError(
                    "Nothing was exported: each skipped section's reason is under skipped; place "
                    "the section first.",
                    skipped=[{"id": item.id, "reason": item.reason} for item in maps.skipped],
                )
            stack = write_stack(self.job, self.workspace)
            facts = maps.facts
            assert isinstance(facts, MapsFacts)
            files = [*maps.files, *(path for written in stack for path in written.files)]
            return MapsExported(
                written=tuple(maps.sections),
                skipped=tuple(maps.skipped),
                full_resolution=facts.full_resolution,
                files=tuple(str(path) for path in files),
                seconds=round(maps.seconds + sum(written.seconds for written in stack), 2),
                cells_skipped=tuple(facts.cells_skipped),
            )

    def section_maps(self, section: SectionName, *, full_resolution: bool = False) -> SectionMaps:
        """One section's maps in memory, written nowhere: the arrays ``export_maps`` writes to
        ``sections/<name>/`` (:class:`langslice.job.exports.maps.SectionMaps`): ``coords``
        ``(rows, cols, 3)`` float32 atlas micrometres (NaN outside the atlas), ``labels``
        ``(rows, cols)`` uint32 atlas ids, ``residual`` ``(rows, cols, 2)`` float32
        ``(d_row, d_col)`` grid pixels (None without a deformation), ``pixel_to_atlas_um`` (3x3
        on ``[row, col, 1]``: ``coords = pixel_to_atlas_um @ [row + d_row, col + d_col, 1]``),
        ``grid_size``, ``um_per_px``. The grid is the section's working copy, or with
        *full_resolution* the image file's own pixels. A section without a placement, or whose
        deformation cannot be read, raises ``ValueError``; an unknown name,
        :class:`~langslice.core.refusal.RefusedError`."""
        from langslice.job.exports.formats import section_maps

        return section_maps(
            self.job, self.workspace, _name(section), full_resolution=full_resolution
        )

    def export(
        self,
        format: str,
        *,
        progress: Progress | None = None,
        sections: Sequence[SectionName] = (),
        full_resolution: bool = False,
        compare: Sequence[str] = (),
    ) -> Written:
        """Write the job in *format*, under ``exports/`` (the per-section maps and
        ``registration.json`` in the job folder), from the stack as it stands; nothing in the
        state changes.

        The formats (:data:`langslice.job.exports.formats.FORMATS`):

        - ``abba``: ``exports/<image folder>.abba``, which ABBA 0.25 opens with File > Load
          State on its Allen CCFv3 atlas (``facts.warp_error_um``: each spline's distance from
          the deformation).
        - ``quicknii``, ``visualign``, ``pynutil``: both QUINT files and the section images
          they name; PyNutil reads ``visualign.json``.
        - ``dmc_brainmap``: ``exports/dmc_brainmap/<animal>/``, linear only (each deformation is
          named in ``facts.warps_left_out``).
        - ``qupath``: each section's atlas regions as ABBA writes them for QuPath's ABBA
          extension, in the QuPath project its image came from or in
          ``exports/qupath/project.qpproj``.
        - ``fiji``: each section's atlas regions as an ImageJ ROI set,
          ``exports/fiji/<name>.zip``.
        - ``napari``: each section's image with its atlas regions as a label image,
          ``exports/napari/<name>.ome.zarr``.
        - ``viewer``: ``exports/viewer/<job name>.zip`` for the run viewer page (copied beside
          it as ``index.html``); *compare* names other job folders of the same images, each a
          layer of borders.
        - ``maps``: each section's maps in ``sections/<name>/``, on the image files' own pixels
          with *full_resolution*.
        - ``registration``: ``registration.json``.

        *sections* (empty: every section) limits the QuPath, Fiji, napari, viewer and maps
        exports; *progress* is called ``(done, total)`` as they write their sections. Returns
        the :class:`~langslice.job.exports.placed.Written`: the file to open (``path``), every
        file, the sections written and skipped with why, and the format's ``facts``. An unknown
        format or section raises :class:`~langslice.core.refusal.RefusedError`.
        """
        from langslice.job.exports.formats import export
        from langslice.job.exports.placed import quiet

        return export(
            self.job,
            self.workspace,
            format,
            progress=quiet if progress is None else progress,
            sections=[_name(section) for section in sections],
            full_resolution=full_resolution,
            compare=compare,
        )

    def close(self) -> None:
        """Close the handle (a ``with`` block does). Every write and picture is on disk when its
        call returns, and the job stays usable."""

    def __enter__(self) -> JobHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<langslice job {self.folder} ({len(self.job.state.slices)} sections)>"


def open_folder(
    path: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
    emit: Callable[[str], None] | None = None,
    persist: bool = True,
    door: Door = "library",
    max_view_edge: int = OPEN_MAX_VIEW_EDGE,
) -> JobHandle:
    """Open the job *path* names (the job folder or its image folder) as it stands on disk;
    ``NoJob`` for a folder without one. *persist* False writes nothing, the reference card
    included."""
    folder = find(path)
    spec = read_spec(folder)
    workspace = context(spec, folder, atlas_loader=atlas_loader, emit=emit)
    job = Job.load(spec, workspace, folder=folder, persist=persist)
    if persist:
        write_card(job.layout)
    return JobHandle(job, door=door, max_view_edge=max_view_edge)


def create(
    spec: JobSpec,
    *,
    folder: str | os.PathLike[str] | None = None,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
    emit: Callable[[str], None] | None = None,
    door: Door = "library",
    imported: dict[str, Any] | None = None,
    max_view_edge: int = OPEN_MAX_VIEW_EDGE,
) -> JobHandle:
    """The job of *spec*'s image folder, made or continued (``spec.resume``), with its
    reference card."""
    if folder is None:
        folder = locate_job_folder(spec.image_folder, spec.job_dir, emit=emit or logger.info)
    workspace = context(spec, folder, atlas_loader=atlas_loader, emit=emit)
    job = Job.open(spec, workspace, folder=folder)
    write_card(job.layout)
    return JobHandle(job, door=door, imported=imported, max_view_edge=max_view_edge)


def with_registration(
    spec: JobSpec,
    registration: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
    emit: Callable[[str], None] | None = None,
) -> tuple[JobSpec, dict[str, Any]]:
    """*spec* with the linear registration in the file *registration* (QuickNII, VisuAlign or
    DeepSlice JSON) as its supplied inputs, and the import report (its ``warnings`` also said
    through *emit*). ``ValueError`` when its entries cannot be matched one to one, or when no
    section could be placed."""
    from langslice.job.imports.placements import registration_inputs

    path = Path(os.path.abspath(os.path.expanduser(os.fspath(registration))))
    if not path.is_file():
        raise ValueError(f"No registration file at {path}")
    folder = Path(spec.job_dir) if spec.job_dir else job_folder_for(spec.image_folder)
    imported = registration_inputs(
        path, context(spec, folder, atlas_loader=atlas_loader, emit=emit)
    )
    say = emit or logger.info
    for warning in imported.report["warnings"]:
        say(f"[registration] {warning}")
    supplied = {**spec.inputs.to_json(), **imported.inputs.to_json()}
    return spec.with_changes(inputs=supplied), imported.report


def open_job(
    folder: str | os.PathLike[str],
    *,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
    emit: Callable[[str], None] | None = None,
) -> JobHandle:
    """Open the job in *folder* (the job folder, or the image folder beside it). Create one
    with :func:`create_job`. *atlas_loader* replaces BrainGlobe's (tests, offline hosts)."""
    handle = open_folder(folder, atlas_loader=atlas_loader, emit=emit)
    tell_crashes()
    log_script_start(handle.job.layout)
    return handle


def create_job(
    images: str | os.PathLike[str],
    *,
    tasks: Sequence[str] | None = None,
    job_dir: str | os.PathLike[str] | None = None,
    positions: Mapping[str, float] | None = None,
    transforms: Mapping[str, Any] | None = None,
    angles: Mapping[str, Any] | None = None,
    orientation: Mapping[str, Mapping[str, Any]] | None = None,
    pixel_size_um: float | Mapping[str, float] | None = None,
    inputs: Mapping[str, Any] | None = None,
    registration: str | os.PathLike[str] | None = None,
    resume: bool = True,
    atlas_loader: Callable[[str], BrainAtlas] | None = None,
    emit: Callable[[str], None] | None = None,
    **settings: Any,
) -> JobHandle:
    """Create (or continue) the job of a folder of section images; the same handle as
    :func:`open_job`. The job folder is *job_dir*, else ``<images>/langslice``.

    The registration you supply, by section filename: *positions* (atlas millimetres along the
    slicing axis), *transforms* (six numbers ``[a, b, tx, c, d, ty]``, LangSlice's normalized
    in-plane affine on the oriented section, or a transform dictionary), *orientation*
    (``{"flip": bool, "rotation_deg": 0|90|180|270}``), the cutting *angles* (``{"pitch": deg,
    "yaw": deg}`` for the stack, or ``{filename: {...}}`` per section) and *pixel_size_um* (one
    number, or ``{filename: um}``); *inputs* takes any other key of ``JobSpec.inputs``. *tasks*
    None: every task, except ``position`` when *positions* names every section and
    ``transform`` when *transforms* does (:func:`langslice.job.settings.spec.default_tasks`).

    Or *registration*: a linear registration made elsewhere (QuickNII, VisuAlign or DeepSlice
    JSON), imported as every section's position, angles, orientation and transform (not with
    the four above); *tasks* None is then ``["nonlinear"]``. :attr:`JobHandle.imported` says
    what was placed. *resume* False starts over. *settings* are any :class:`JobSpec` fields
    (``atlas``, ``plane``, ``interval_um``...).
    """
    named = {
        "positions": positions,
        "transforms": transforms,
        "angles": angles,
        "orientation": orientation,
        "pixel_size_um": pixel_size_um,
    }
    given = {key: value for key, value in named.items() if value is not None}
    spec = JobSpec.make(
        images,
        tasks=tasks,
        inputs={**(inputs or {}), **given},
        registration=registration is not None,
        job_dir=job_dir,
        resume=resume,
        **settings,
    )
    imported: dict[str, Any] | None = None
    if registration is not None:
        spec, imported = with_registration(spec, registration, atlas_loader=atlas_loader, emit=emit)
    handle = create(spec, atlas_loader=atlas_loader, emit=emit, imported=imported)
    tell_crashes()
    log_script_start(handle.job.layout)
    return handle
