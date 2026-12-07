"""The pictures of a plugin context (``ctx.pictures``, ``job.pictures``): what ``look``
draws with a proposal applied, several pictures on one sheet, and a script's
pictures saved.

:func:`overlay_picture` draws a section's overlay as it stands or with a
proposal not yet written (``Section.overlay``). :class:`Pictures` draws the
positioning picture the same way, captions a picture for the agent, tiles
pictures into one sheet (:meth:`Pictures.sheet`) and, for a script, saves
pictures as numbered pictures of the job (:meth:`Pictures.show`). A tool's
pictures are saved when it returns them; nothing here writes the registration.
"""

from __future__ import annotations

import copy
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.jsonable import to_jsonable
from langslice.core.pictures.drawn import (
    PictureNote,
    collecting,
    is_collecting,
    note,
    note_for,
    note_of,
)
from langslice.core.plugins import SCRIPT_CALLER, ToolError
from langslice.core.refusal import RefusalCode

if TYPE_CHECKING:
    from langslice.plugins.proposal import Proposal
    from langslice.plugins.section import Reach
    from langslice.tools.changing.warps import MappedWarp

PROPOSAL_CAPTION = "proposal: {what} drawn as proposed, NOT written"
NOT_WRITTEN = "NOT written"
SNAPSHOT_RENDERER = "transport_snapshot"
ARRAY_PERCENTILE = 99.5


@dataclass(frozen=True)
class SavedPicture:
    """A picture a script saved in the job folder (:meth:`Pictures.show`):
    ``path`` (its ``view.jpg``, absolute), ``number`` (its picture number,
    what ``zoom``'s ``picture`` takes), ``caption`` and the ``image`` (PIL)."""

    path: Path
    number: int
    caption: str
    image: Image.Image


class DrawnNotes:
    """What each picture drawn outside a tool call shows, kept by the
    picture's identity (a PIL image compares by its pixels and cannot key a
    mapping) until the picture is dropped."""

    def __init__(self) -> None:
        self._held: dict[int, tuple[weakref.ref[Image.Image], PictureNote]] = {}

    def put(self, image: Image.Image, held: PictureNote) -> None:
        key = id(image)

        def drop(_gone: object) -> None:
            self._held.pop(key, None)

        self._held[key] = (weakref.ref(image, drop), held)

    def get(self, image: Image.Image) -> PictureNote | None:
        held = self._held.get(id(image))
        return held[1] if held is not None and held[0]() is image else None


def array_tile(array: np.ndarray) -> Image.Image:
    """An array as a picture to tile: ``uint8`` as it is (gray or RGB), a
    mask white on black, any other numbers stretched from 0 to their
    :data:`ARRAY_PERCENTILE` percentile above zero."""
    values = np.asarray(array)
    if values.ndim not in (2, 3) or (values.ndim == 3 and values.shape[2] != 3):
        raise ToolError(RefusalCode.BAD_ARGUMENT, "an array to tile is (H, W) or (H, W, 3) uint8")
    if values.dtype == np.bool_:
        values = values.astype(np.uint8) * 255
    elif values.dtype != np.uint8:
        numbers = np.nan_to_num(values.astype(np.float32))
        above = numbers[numbers > 0]
        top = float(np.percentile(above, ARRAY_PERCENTILE)) if above.size else 0.0
        values = (
            (np.clip(numbers / top, 0.0, 1.0) * 255.0).astype(np.uint8)
            if top > 0
            else np.zeros(numbers.shape, dtype=np.uint8)
        )
    return Image.fromarray(values).convert("RGB")


def _no_registration(image: Image.Image) -> None:
    """Mark the picture drawn of a proposal not written: its saved index line
    records no registration the section holds (``extra["registrations"]``
    empty, :meth:`langslice.job.pictures.ViewStore._registrations`)."""
    held = note_of(image)
    if held is not None:
        held.extra = {**held.extra, "registrations": {}}


def kept(
    drawn: DrawnNotes,
    draw: Callable[[], list[Image.Image]],
    *,
    proposal: str = "",
    framed: bool = True,
) -> list[Image.Image]:
    """The pictures *draw* makes, with what each shows.

    Inside a tool call the call's own block collects that
    (:func:`langslice.core.pictures.drawn.collecting`) and the tool door
    saves the pictures the tool returns. A script is in no tool call: what
    each picture shows is collected here and kept in *drawn* with the picture,
    so :meth:`Pictures.show` saves it as the tool door would. A picture of a
    *proposal* (what it proposes, in words) is marked as showing no
    registration the section holds; *framed* False drops its frame, for a
    proposal whose record is not in the job."""
    if is_collecting():
        return draw()
    with collecting() as notes:
        images = draw()
    for image in images:
        held = note_for(image, notes) or PictureNote()
        if proposal:
            held.extra = {**held.extra, "registrations": {}}
            held.recipe = {"renderer": SNAPSHOT_RENDERER, "args": {}, "proposal": proposal}
        if not framed:
            held.frame = held.panel = None
        drawn.put(image, held)
    return images


def overlay_picture(
    reach: Reach, section: str, proposal: Proposal | None, resolution: int | None
) -> Image.Image:
    """The overlay ``look`` draws of *section*, as it stands or with
    *proposal* applied and not written (``Section.overlay``)."""
    warped = proposal is not None and proposal.deformation is not None
    what = ""
    if proposal is not None:
        parts = {
            "transform": proposal.transform,
            "position_mm": proposal.plane_mm,
            "angles": proposal.at_angles,
        }
        named = [name for name, value in parts.items() if value is not None]
        what = "deformation" if warped else ", ".join(named) or "nothing"
    return kept(
        reach.drawn,
        lambda: [_overlay(reach, section, proposal, resolution)],
        proposal=what,
        framed=not warped,
    )[0]


def _overlay(
    reach: Reach, section: str, proposal: Proposal | None, resolution: int | None
) -> Image.Image:
    from langslice.core.pictures import look as looks

    record = reach.records.get(section)
    state = reach.run.state
    store = reach.run.job.deformations
    if proposal is not None:
        if proposal.id != record.id:
            raise ToolError(
                RefusalCode.BAD_ARGUMENT, f"the proposal is {proposal.id}'s, not {record.id}'s"
            )
        state = copy.deepcopy(state)
        held = state.by_id(record.id)
        assert held is not None
        if proposal.deformation is not None:
            store = _proposal_store(reach, proposal.deformation)
            held.deformation = proposal.reference()
        else:
            if proposal.transform is not None:
                held.transform = proposal.transform
            if proposal.plane_mm is not None:
                held.position_mm = float(proposal.plane_mm)
            if proposal.at_angles is not None:
                held.angles = proposal.at_angles
            held.deformation = None
        record = held
    edge = int(resolution) if resolution else None
    request = looks.LookRequest(mode="overlay", sections=(record.id,), long_edge=edge)
    drawn = looks.look(reach.run.workspace, state, request, store=store)
    if proposal is not None:
        _no_registration(drawn[0].image)
    return drawn[0].image


def _proposal_store(reach: Reach, warp: MappedWarp) -> Any:
    """A record store that holds *warp*'s record (in memory only) and reads
    every other from the job's."""
    from langslice.core.fits.deformation import RecordStore

    held = reach.run.job.deformations
    store = RecordStore(root=held.root, folder_of=held.folder_of)
    store.put(warp.key, warp.record)
    return store


class Pictures:
    """The job's pictures: the positioning picture, captions, several pictures
    on one sheet, a script's pictures saved (``job.pictures``, ``ctx.pictures``).

    Parameters
    ----------
    reach
        How the context reaches its job: the run, the records, the call and
        what the pictures drawn outside a tool call show.
    """

    def __init__(self, reach: Reach) -> None:
        self._reach = reach
        self._run = reach.run
        self._call = reach.call
        self._records = reach.records
        self._drawn = reach.drawn

    def positioning_picture(
        self,
        ids: Sequence[object],
        *,
        proposals: Sequence[Proposal] = (),
        angles: Sequence[float] | None = None,
        resolution: int | None = None,
        part: int | None = None,
    ) -> list[Image.Image]:
        """The positioning picture ``position_sections`` shows (``look`` mode
        ``positioning``: the sections in order beside the atlas planes at
        their positions, captioned), as it stands, or as proposed and not
        written: with *proposals* each section at the position its proposal
        gives (its candidate plane's, ``Proposal.at``, else the one it
        proposes), and with *angles* ``(pitch_deg, yaw_deg)`` the whole stack
        at those cutting angles. A proposed picture has a last caption band
        saying it is not written. A long stack is several pictures (parts of
        the stack): all are returned, in order, or with *part* (0-based) only
        that one. Sections without a position are left out of the atlas column
        as in ``look``. *resolution* is the long edge of each section's tile
        (None: the job's level). Nothing is saved or written here: a tool
        returns the pictures, a script saves them with :meth:`show`."""
        proposed = bool(proposals) or angles is not None
        return kept(
            self._drawn,
            lambda: self._positioning(ids, proposals, angles, resolution, part),
            proposal="positions and angles" if proposed else "",
        )

    def _positioning(
        self,
        ids: Sequence[object],
        proposals: Sequence[Proposal],
        angles: Sequence[float] | None,
        resolution: int | None,
        part: int | None,
    ) -> list[Image.Image]:
        from langslice.core.pictures import look as looks
        from langslice.tools.changing.positions import distinct_positions

        names = [self._records.get(ref).id for ref in ids]
        state = self._run.state
        proposed = bool(proposals) or angles is not None
        if proposed:
            state = copy.deepcopy(state)
            if angles is not None:
                for held in state.slices:
                    held.angles = (float(angles[0]), float(angles[1]))
                    held.deformation = None
            for proposal in proposals:
                held = state.by_id(self._records.get(proposal.id).id)
                assert held is not None
                if proposal.plane_mm is not None:
                    held.position_mm = float(proposal.plane_mm)
                if proposal.at_angles is not None:
                    held.angles = proposal.at_angles
                held.deformation = None
        records = [state.by_id(name) for name in names]
        positions = distinct_positions([r.position_mm for r in records if r is not None])
        edge = int(resolution) if resolution else None
        request = looks.LookRequest(
            mode="positioning",
            sections=tuple(names),
            positions_mm=tuple(positions),
            long_edge=edge,
            part=part,
        )
        drawn = looks.look(self._run.workspace, state, request, store=self._run.job.deformations)
        images = [picture.image for picture in drawn]
        if proposed:
            for image in images:
                _no_registration(image)
            images = [
                self.caption(image, PROPOSAL_CAPTION.format(what="positions and angles"))
                for image in images
            ]
        return images

    def caption(
        self, image: Image.Image, text: str, *, sections: Sequence[object] = ()
    ) -> Image.Image:
        """*image* with *text* in a caption band below it (pictures reach a
        model as bare attachments: what they show is said in the picture, and in the
        caption its entry in the reply's ``pictures`` carries). The captioned
        picture shows the sections *image* was drawn of (a
        ``section.overlay``'s section), or *sections* (filenames) for a
        picture of the caller's own: its saved index line names them and the
        registration each is drawn under, which ``restore_registration``'s
        list reads."""
        from langslice.core.pictures.captions import caption
        from langslice.core.pictures.drawn import annotate

        if not is_collecting():
            return self._captioned(image, text, sections)
        drawn = note_of(image)
        shown = tuple(str(name) for name in sections) or (
            tuple(drawn.sections) if drawn is not None else ()
        )
        fields: dict[str, Any] = {"caption": text}
        if shown:
            fields["sections"] = shown
            fields["mode"] = drawn.mode if drawn is not None and drawn.mode else "plugin"
        captioned = annotate(caption(image, text), **fields)
        if drawn is not None and "registrations" in drawn.extra:
            held = note_of(captioned)
            if held is not None:
                held.extra["registrations"] = dict(drawn.extra["registrations"])
        return captioned

    def _captioned(self, image: Image.Image, text: str, sections: Sequence[object]) -> Image.Image:
        """:meth:`caption` for a script's picture: the captioned picture keeps
        what *image* shows (its frame on the taller picture, its own caption
        after *text*)."""
        from langslice.core.pictures.captions import caption

        captioned = caption(image, text)
        drawn = self._drawn.get(image)
        named = tuple(str(name) for name in sections)
        if drawn is None:
            held = PictureNote(sections=named, mode="plugin" if named else None, caption=text)
        else:
            held = replace(
                drawn,
                sections=named or drawn.sections,
                mode=drawn.mode or ("plugin" if named or drawn.sections else None),
                panel=None if drawn.panel is None else replace(drawn.panel, size=captioned.size),
                caption=f"{text}: {drawn.caption}" if drawn.caption else text,
                extra=dict(drawn.extra),
            )
        self._drawn.put(captioned, held)
        return captioned

    def sheet(
        self,
        tiles: Sequence[Any],
        *,
        labels: Sequence[str] = (),
        title: str = "",
        long_edge: int | None = None,
    ) -> Image.Image:
        """Several pictures tiled into one, each scaled down whole under a
        header with its label: one picture to look at for a section against
        candidate planes, the atlas at several depths, or a stack at a glance.

        *tiles* are pictures (``section.overlay``'s, PIL images),
        :class:`SavedPicture` objects, or arrays (``uint8`` gray or RGB as they
        are, a mask white on black, other numbers stretched); at most
        :data:`langslice.core.pictures.sheet.MAX_TILES`. *labels* names them
        in order; *title* captions the sheet; *long_edge* bounds it (None:
        the largest picture this job shows). A sheet whose tiles are all
        saved pictures keeps their numbers, so a ``zoom`` box on it is a zoom
        on the picture under the box at its full detail; any other sheet is
        zoomed as the pixels it has. A sheet that holds a proposal's picture
        says in its caption that proposals are not written. Nothing is saved here: a tool returns
        the sheet, a script saves it with :meth:`show`.
        ``ToolError`` ``BAD_ARGUMENT`` for no tiles or too many."""
        from langslice.core.pictures import sheet as sheets

        if not tiles or len(tiles) > sheets.MAX_TILES:
            raise ToolError(
                RefusalCode.BAD_ARGUMENT,
                f"a sheet tiles 1 to {sheets.MAX_TILES} pictures; got {len(tiles)}: "
                "make several sheets",
            )
        names = [str(label) for label in labels]
        made: list[sheets.Tile] = []
        sections: dict[str, None] = {}
        proposed = False
        for place, tile in enumerate(tiles):
            label = names[place] if place < len(names) else ""
            if isinstance(tile, SavedPicture):
                made.append(sheets.Tile(tile.image, tile.number, label))
                continue
            image = tile if isinstance(tile, Image.Image) else array_tile(tile)
            drawn = note_of(image) if is_collecting() else self._drawn.get(image)
            sections.update(dict.fromkeys(drawn.sections if drawn is not None else ()))
            proposed = proposed or (drawn is not None and drawn.extra.get("registrations") == {})
            made.append(sheets.Tile(image, None, label))
        edge = int(long_edge) if long_edge else int(self._run.box.max_view_edge)
        heading = title or f"sheet of {len(made)} pictures"
        if proposed:
            heading += f"; proposals drawn as proposed, {NOT_WRITTEN}"
        tiled = sheets.tile(made, edge, title=heading)
        said = f"{heading}: each picture scaled to {tiled.scale:.2f} of its size"
        if any(names):
            said += ": " + "; ".join(name for name in names if name)
        held = PictureNote(
            sections=tuple(sections),
            mode=sheets.RENDERER,
            recipe=sheets.recipe(tiled) if all(t.number is not None for t in made) else None,
            caption=said,
            extra={"registrations": {}} if proposed else {},
        )
        if is_collecting():
            note(
                tiled.image,
                sections=held.sections,
                mode=held.mode,
                recipe=held.recipe,
                caption=held.caption,
                extra=dict(held.extra),
            )
        else:
            self._drawn.put(tiled.image, held)
        return tiled.image

    def atlas_um(self, picture: SavedPicture | str | Path) -> np.ndarray:
        """Every pixel of a saved *picture* in atlas micrometres, ``(rows,
        cols, 3)`` float32: the three channels are the atlas axes in the
        atlas's own order, voxel ``i``'s centre at ``i * resolution``; NaN
        where the picture shows no atlas plane (its caption band).
        *picture* is a :class:`SavedPicture`, or the path of a saved
        picture's ``view.json`` or of its folder (a tool reply's
        ``artifacts`` list them). ``ToolError`` ``NOT_FOUND`` for a path with
        no ``view.json``, ``PRECONDITION`` for a picture that shows no
        placement."""
        from langslice.core.pictures.layers import coordinate_map
        from langslice.job.pictures import VIEW_FILE

        where = Path(picture.path if isinstance(picture, SavedPicture) else picture)
        if where.name != VIEW_FILE:
            where = (where if where.is_dir() else where.parent) / VIEW_FILE
        if not where.is_file():
            raise ToolError(RefusalCode.NOT_FOUND, f"no saved picture at {where}")
        try:
            return coordinate_map(where)
        except ValueError as exc:
            raise ToolError(RefusalCode.PRECONDITION, str(exc)) from exc

    def show(
        self,
        pictures: Image.Image | Sequence[Image.Image],
        *,
        caption: str = "",
        sections: Sequence[object] = (),
    ) -> list[SavedPicture]:
        """Save a script's *pictures* (one, or several) as numbered pictures
        of the job, tool ``script``, written before this returns: each a
        :class:`SavedPicture` whose ``path`` opens it and whose ``number``
        ``zoom`` takes.

        A picture drawn here (``section.overlay``,
        :meth:`positioning_picture`, :meth:`sheet`, :meth:`caption`) is saved
        with what it shows, as ``look`` saves its own: its sections, its
        layers and frame for a placement picture, and for a proposal no
        registration and a caption band saying it is NOT written. *caption*
        adds a caption band to each first; *sections* (filenames) says which
        sections a picture of your own shows. A tool does not call this
        (``TOOL_OFF``): it returns its pictures and the tool door saves them
        with its reply."""
        from langslice.job.pictures import PICTURE_FILE, captured

        if not self._call.caller.is_script:
            raise ToolError(
                RefusalCode.TOOL_OFF,
                "a tool returns its pictures in its ToolResult; they are saved and "
                "numbered with its reply",
            )
        given = [pictures] if isinstance(pictures, Image.Image) else list(pictures)
        ready: list[Image.Image] = []
        for image in given:
            if caption:
                image = self.caption(image, caption, sections=sections)
            elif sections:
                known = self._drawn.get(image) or PictureNote(mode="plugin")
                self._drawn.put(image, replace(known, sections=tuple(str(s) for s in sections)))
            drawn = self._drawn.get(image)
            proposed = (
                None if drawn is None or drawn.recipe is None else drawn.recipe.get("proposal")
            )
            if proposed and NOT_WRITTEN not in (drawn.caption or "" if drawn else ""):
                image = self.caption(image, PROPOSAL_CAPTION.format(what=proposed))
            ready.append(image)
        notes = [self._drawn.get(image) for image in ready]
        proposals = [
            held.recipe["proposal"]
            for held in notes
            if held is not None and held.recipe is not None and held.recipe.get("proposal")
        ]
        arguments: dict[str, Any] = {
            "sections": list(
                dict.fromkeys(name for held in notes if held is not None for name in held.sections)
            )
        }
        if proposals:
            arguments["proposal"] = proposals[0]
        job, workspace = self._run.job, self._run.workspace
        with captured() as saved:
            with job.views.shown(SCRIPT_CALLER, atlas_of=lambda: workspace.atlas) as shown:
                for image, held in zip(ready, notes, strict=True):
                    if held is not None:
                        note(
                            image,
                            sections=held.sections,
                            mode=held.mode,
                            frame=held.frame,
                            panel=held.panel,
                            deformation=held.deformation,
                            extra=dict(held.extra),
                            warp=held.warp,
                            recipe=held.recipe,
                            caption=held.caption,
                        )
                shown.show(ready, arguments=to_jsonable(arguments), call_id=self._call.id)
        job.views.flush()
        captions = [*shown.captions, *([None] * len(ready))]
        return [
            SavedPicture(
                path=item.folder / PICTURE_FILE,
                number=item.seq,
                caption=str(captions[place] or ""),
                image=image,
            )
            for place, (item, image) in enumerate(zip(saved, ready, strict=False))
        ]
