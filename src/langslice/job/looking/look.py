"""The ``look`` tool, and the pictures change tools show of what they wrote."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from PIL import Image
from pydantic import TypeAdapter, ValidationError

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.jsonable import JsonValue
from langslice.core.pictures import look as looks
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.requests import (
    OverlayRequest,
    PictureRequest,
    PlanesRequest,
    box_window,
    refused,
)
from langslice.core.pictures.sizes import AUTO_RESOLUTION, clamp_resolution
from langslice.core.refusal import RefusedError
from langslice.job.refusal import named_sections
from langslice.job.views import view_number

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job
    from langslice.job.run import Run

LOOK_TOOL = "look"
Shown = TypeVar("Shown")
LookMode = Literal["section", "atlas", "overlay", "planes"]
REQUESTS: TypeAdapter[PictureRequest] = TypeAdapter(PictureRequest)
MODE_FIELDS: dict[str, frozenset[str]] = {
    "section": frozenset({"images", "zoom"}),
    "overlay": frozenset(
        {"images", "atlas_layers", "atlas_opacity", "warp", "depth", "zoom", "region"}
    ),
    "atlas": frozenset({"positions_mm", "atlas_layers", "depth", "cutting_angles", "zoom"}),
    "planes": frozenset({"positions_mm", "cutting_angles"}),
}
"""The arguments each mode takes besides ``sections`` and ``resolution``."""


@dataclass(frozen=True)
class ShownPicture:
    """A saved picture a reply lists: its number and caption."""

    number: int
    caption: str

    def reply(self) -> dict[str, JsonValue]:
        """The reply's entry: ``id`` and ``caption``."""
        return {"id": self.number, "caption": self.caption}


@dataclass(frozen=True)
class NotShown:
    """A picture left out of a reply: what it shows and how to get it."""

    mode: str
    sections: tuple[str, ...]
    position_mm: float | None
    caption: str
    how: str

    def reply(self) -> dict[str, JsonValue]:
        """The reply's entry."""
        return {
            "mode": self.mode,
            "sections": list(self.sections),
            "positions_mm": [] if self.position_mm is None else [self.position_mm],
            "caption": self.caption,
            "how": self.how,
        }


@dataclass(frozen=True)
class Looked:
    """What a call showed: the pictures, their entries, the rest and the failures."""

    pictures: list[Image.Image] = field(default_factory=list[Image.Image])
    entries: list[ShownPicture] = field(default_factory=list[ShownPicture])
    not_shown: list[NotShown] = field(default_factory=list[NotShown])
    failed: list[dict[str, str]] = field(default_factory=list[dict[str, str]])


def save_pictures(
    job: Job,
    workspace: Workspace,
    tool: str,
    drawn: Sequence[Picture],
    arguments: Mapping[str, JsonValue],
) -> list[ShownPicture]:
    """Save *drawn* through the job's picture store, in order."""
    if not drawn:
        return []
    placed = any(picture.placed for picture in drawn)
    names = job.views.save(
        tool=tool,
        pictures=list(drawn),
        arguments=dict(arguments),
        atlas=workspace.atlas if placed else None,
    )
    return [
        ShownPicture(view_number(name), picture.caption)
        for name, picture in zip(names, drawn, strict=True)
    ]


def split_shown(job: Job, drawn: Sequence[Shown]) -> tuple[list[Shown], list[Shown]]:
    """The pictures a reply shows and the rest: all, or the first ``Job.picture_cap``."""
    cap = job.picture_cap
    if cap is None:
        return list(drawn), []
    return list(drawn[:cap]), list(drawn[cap:])


def not_shown(pictures: Sequence[Picture], mode: str, *, verb: str = "") -> list[NotShown]:
    """The pictures left out of a reply, each with the arguments that get it."""
    out: list[NotShown] = []
    for picture in pictures:
        held = picture.noted.get("position_mm")
        position = None if held is None else float(held)
        ask = f"mode={mode!r}" + (
            f", sections={list(picture.sections)!r}" if picture.sections else ""
        )
        if position is not None and not picture.sections:
            ask += f", positions_mm=[{position}]"
        how = (
            f"{verb} with {ask}"
            if verb
            else f"call again with {ask} (the other arguments as before)"
        )
        out.append(NotShown(mode, picture.sections, position, picture.caption, how))
    return out


def requested_edge(run: Run, resolution: float | None) -> tuple[int | None, str]:
    """``(edge, note)``: the long edge a tool's ``resolution`` asks for, clamped to what the model
    takes (None: the run's default), and the note when clamped; refused if not a number."""
    if not resolution or run.level != AUTO_RESOLUTION:
        return None, ""
    try:
        return clamp_resolution(resolution, run.max_view_edge)
    except (TypeError, ValueError):
        raise RefusedError("resolution is a whole number of pixels.") from None


def look_requests(
    job: Job, mode: LookMode, sections: Sequence[str], fields: Mapping[str, Any]
) -> list[PictureRequest]:
    """One request per picture of a ``look`` call: per section (``section``, ``overlay``, an
    ``atlas`` of named sections), per position (``atlas`` without sections), or one (``planes``).

    *fields* are the call's other arguments given (not at their defaults), ``long_edge`` among
    them; one another mode takes is refused, as is a section the stack does not know.
    """
    others = {key: value for key, value in fields.items() if key != "long_edge"}
    stray = sorted(set(others) - MODE_FIELDS[mode] - {"zoom", "region"})
    if stray:
        raise RefusedError(
            f"mode {mode!r} takes {', '.join(sorted(MODE_FIELDS[mode]))}; not "
            f"{', '.join(stray)}. Nothing was drawn."
        )
    state = job.state
    records = named_sections(state, sections, unique=False)
    drawn = {key: value for key, value in fields.items() if key not in ("zoom", "region")}
    rows: list[dict[str, Any]]
    if mode == "atlas" and records:
        if "positions_mm" in drawn or "cutting_angles" in drawn:
            raise RefusedError(
                "Name sections or give positions_mm and cutting_angles, not both: a section's "
                "atlas picture is at its own plane. Nothing was drawn."
            )
        rows = [{**drawn, "section": r.id, "position_mm": r.position_mm} for r in records]
    elif mode == "atlas":
        positions = drawn.pop("positions_mm", ())
        if not positions:
            raise RefusedError("atlas mode needs positions_mm or sections; nothing was drawn.")
        rows = [{**drawn, "position_mm": mm} for mm in positions]
    elif mode == "planes":
        if len(records) != 1:
            raise RefusedError("planes mode draws one section; name one.")
        rows = [{**drawn, "section": records[0].id}]
    else:
        chosen = records or sorted(state.slices, key=lambda record: record.index_original)
        rows = [{**drawn, "section": record.id} for record in chosen]
    try:
        return [REQUESTS.validate_python({**row, "kind": mode}) for row in rows]
    except ValidationError as error:
        raise refused(error) from None


def _zoomed(
    job: Job,
    workspace: Workspace,
    requests: Sequence[PictureRequest],
    zoom: Sequence[float],
    region: str,
) -> Picture:
    """The one picture of *requests* zoomed to *zoom* (pixels of its unzoomed picture) or to
    *region*'s extent on an overlay."""
    if len(requests) != 1 or isinstance(requests[0], PlanesRequest):
        raise RefusedError(
            "zoom and region draw part of one section's or one position's picture: name one "
            "section (one position for atlas mode). Nothing was drawn."
        )
    request = requests[0]
    state, store = job.state, job.deformations
    if region:
        if zoom or not isinstance(request, OverlayRequest):
            raise RefusedError("region zooms on one overlay; give it without zoom.")
        zoomed, base = looks.region_window(workspace, state, request, region, store=store)
        return looks.look(workspace, state, zoomed, store=store, base=base)
    base = looks.content_size(workspace, state, request, store=store)
    window = box_window(tuple(float(value) for value in zoom), base)
    try:
        zoomed = REQUESTS.validate_python({**request.model_dump(), "zoom": window})
    except ValidationError as error:
        raise refused(error) from None
    return looks.look(workspace, state, zoomed, store=store, base=base)


def look_pictures(
    job: Job,
    workspace: Workspace,
    requests: Sequence[PictureRequest],
    arguments: Mapping[str, JsonValue],
    *,
    zoom: Sequence[float] = (),
    region: str = "",
) -> Looked:
    """Draw, save and list the pictures of *requests* (one zoomed to *zoom* or *region* when
    either is given). At most ``Job.picture_cap`` are shown, the rest ``not_shown``."""
    if zoom or region:
        drawn = [_zoomed(job, workspace, requests, zoom, region)]
    else:
        drawn = looks.look_all(workspace, job.state, requests, store=job.deformations)
    shown, rest = split_shown(job, drawn)
    mode = str(arguments.get("mode") or "")
    return Looked(
        pictures=[picture.image for picture in shown],
        entries=save_pictures(job, workspace, LOOK_TOOL, shown, arguments),
        not_shown=not_shown(rest, mode),
    )


def show_result(
    job: Job,
    workspace: Workspace,
    tool: str,
    sections: Sequence[str],
    *,
    resolution: int | None = None,
) -> Looked:
    """The overlays a change tool shows of the *sections* it wrote, as ``look`` draws them, at
    *resolution* (None: the job's size). At most ``Job.picture_cap`` are shown, the rest
    ``not_shown``; a failure is ``failed``."""
    drawn: list[Picture] = []
    failed: list[dict[str, str]] = []
    for section in sections:
        request = OverlayRequest(section=section, long_edge=resolution)
        try:
            drawn.append(looks.look(workspace, job.state, request, store=job.deformations))
        except RefusedError as refusal:
            failed.append({"id": section, "message": str(refusal)})
        except IMAGE_FAILURES as exc:
            message = f"{exc}; check the section file opens, then try again."
            failed.append({"id": section, "message": message})
    shown, rest = split_shown(job, drawn)
    arguments: dict[str, JsonValue] = {"mode": "overlay", "sections": list(sections)}
    return Looked(
        pictures=[picture.image for picture in shown],
        entries=save_pictures(job, workspace, tool, shown, arguments),
        not_shown=not_shown(rest, "overlay", verb=LOOK_TOOL),
        failed=failed,
    )


__all__ = [
    "LOOK_TOOL",
    "Looked",
    "NotShown",
    "ShownPicture",
    "look_pictures",
    "look_requests",
    "not_shown",
    "save_pictures",
    "show_result",
]
