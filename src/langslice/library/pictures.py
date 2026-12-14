"""The pictures of a plugin context (``ctx.pictures``, ``job.pictures``): what ``look``
draws with a proposal applied, several pictures on one sheet, and pictures
saved.

Every picture here is a :class:`~langslice.library.picture.Picture`, which
keeps what it shows with its image. :func:`overlay_picture` draws a section's
overlay as it stands or with a proposal not yet written (``Section.overlay``).
:class:`Pictures` draws the positioning picture the same way, captions a
picture for the agent, tiles pictures into one sheet (:meth:`Pictures.sheet`)
and saves pictures as numbered pictures of the job at once
(:meth:`Pictures.show`). A tool's pictures are saved when it returns them;
nothing here writes the registration.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from PIL import Image

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.jsonable import to_jsonable
from langslice.core.pictures.drawn import Drawn, PictureNote
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.library.picture import (
    Picture,
    as_picture,
    drawn,
    handed_over,
    reply_pictures,
    saved,
    saved_picture,
)
from langslice.library.proposal import drawn_reference

if TYPE_CHECKING:
    from langslice.library.proposal import Proposal
    from langslice.library.section import Reach
    from langslice.tools.changing.warps import MappedWarp

PROPOSAL_CAPTION = "proposal: {what} drawn as proposed, NOT written"
NOT_WRITTEN = "NOT written"
SNAPSHOT_RENDERER = "transport_snapshot"


def pictures_of(
    draw: Callable[[], list[Drawn]],
    *,
    proposal: str = "",
    framed: bool = True,
) -> list[Picture]:
    """The pictures *draw* makes, each with what it shows, so a tool's door
    and :meth:`Pictures.show` save it alike. A picture of a *proposal* (what
    it proposes, in words) is marked as showing no registration the section
    holds (its saved index line names none); *framed* False drops its frame,
    for a proposal whose record is not in the job."""
    made: list[Picture] = []
    for shown in draw():
        held = replace(shown.note, extra=dict(shown.note.extra))
        if proposal:
            held.extra = {**held.extra, "registrations": {}}
            held.recipe = {"renderer": SNAPSHOT_RENDERER, "args": {}, "proposal": proposal}
        if not framed:
            held.frame = held.panel = None
        made.append(drawn(shown.image, held))
    return made


def captioned(picture: Picture, text: str, sections: Sequence[object] = ()) -> Picture:
    """*picture* with *text* in a caption band below it, keeping what it
    shows: its frame on the taller picture, its own caption after *text*,
    and *sections* (filenames) in place of its own when given."""
    from langslice.core.pictures.captions import caption

    image = caption(picture.image, text)
    held = picture.shows
    named = tuple(str(name) for name in sections)
    if held is None:
        told = PictureNote(sections=named, mode="plugin" if named else None, caption=text)
    else:
        told = replace(
            held,
            sections=named or held.sections,
            mode=held.mode or ("plugin" if named or held.sections else None),
            panel=None if held.panel is None else replace(held.panel, size=image.size),
            caption=f"{text}: {held.caption}" if held.caption else text,
            extra=dict(held.extra),
            saved_as=None,
        )
    return drawn(image, told)


LOOK_OPTIONS = (
    "images",
    "atlas_layers",
    "atlas_opacity",
    "warp",
    "zoom",
    "highlight",
    "region_only",
    "layers",
    "masks",
    "depth",
)


def overlay_picture(
    reach: Reach,
    section: str,
    proposal: Proposal | None,
    resolution: int | None,
    look: dict[str, Any] | None = None,
) -> Picture:
    """The overlay ``look`` draws of *section*, as it stands or with
    *proposal* applied and not written (``Section.overlay``), with *look*'s
    options (:data:`LOOK_OPTIONS`, as ``look`` takes them)."""
    unknown = sorted(set(look or {}) - set(LOOK_OPTIONS))
    if unknown:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"overlay takes {', '.join(LOOK_OPTIONS)}; not {', '.join(unknown)}",
        )
    warped = proposal is not None and proposal.stored.warp is not None
    what = ""
    if proposal is not None:
        parts = {
            "transform": proposal.transform,
            "position_mm": proposal.plane_mm,
            "angles": proposal.at_angles,
        }
        named = [name for name, value in parts.items() if value is not None]
        what = "deformation" if warped else ", ".join(named) or "nothing"
    return pictures_of(
        lambda: [_overlay(reach, section, proposal, resolution, dict(look or {}))],
        proposal=what,
        framed=not warped,
    )[0]


def _overlay(
    reach: Reach,
    section: str,
    proposal: Proposal | None,
    resolution: int | None,
    look: dict[str, Any],
) -> Drawn:
    from langslice.core.pictures import look as looks

    record = reach.records.get(section)
    state = reach.run.state
    store = reach.run.job.deformations
    if proposal is not None:
        if proposal.id != record.id:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"the proposal is {proposal.id}'s, not {record.id}'s"
            )
        state = copy.deepcopy(state)
        held = state.by_id(record.id)
        assert held is not None
        warp, transform = proposal.stored.warp, proposal.stored.transform
        if warp is not None:
            store = _proposal_store(reach, warp)
            held.deformation = drawn_reference(warp)
        else:
            if transform is not None:
                held.transform = transform
            if proposal.plane_mm is not None:
                held.position_mm = float(proposal.plane_mm)
            if proposal.at_angles is not None:
                held.angles = proposal.at_angles
            held.deformation = None
        record = held
    edge = int(resolution) if resolution else None
    tuples = ("images", "atlas_layers", "zoom", "highlight", "layers", "masks")
    given: dict[str, Any] = {
        key: tuple(value) if key in tuples and value is not None else value
        for key, value in look.items()
    }
    request = replace(
        looks.LookRequest(mode="overlay", sections=(record.id,), long_edge=edge), **given
    )
    looked = looks.look(reach.run.workspace, state, request, store=store)
    return Drawn(looked[0].image, looked[0].note)


def _proposal_store(reach: Reach, warp: MappedWarp) -> Any:
    """A record store that holds *warp*'s record (in memory only) and reads
    every other from the job's."""
    from langslice.core.fits.deformation import RecordStore

    held = reach.run.job.deformations
    store = RecordStore(root=held.root, folder_of=held.folder_of)
    store.put(warp.key, warp.record)
    return store


def _several(pictures: Any) -> list[Any]:
    """*pictures* as a list: one picture, PIL image or array alone, or each
    of several."""
    if isinstance(pictures, (Picture, Image.Image)) or hasattr(pictures, "shape"):
        return [pictures]
    return list(pictures)


class Pictures:
    """The job's pictures: the positioning picture, captions, several pictures
    on one sheet, pictures saved at once (``job.pictures``, ``ctx.pictures``).

    Parameters
    ----------
    reach
        How the context reaches its job: the run, the records and the call.
    """

    def __init__(self, reach: Reach) -> None:
        self._run = reach.run
        self._call = reach.call
        self._records = reach.records

    def positioning_picture(
        self,
        ids: Sequence[object],
        *,
        proposals: Sequence[Proposal] = (),
        angles: Sequence[float] | None = None,
        resolution: int | None = None,
        part: int | None = None,
    ) -> list[Picture]:
        """The positioning picture (``look`` mode ``positioning``: the
        sections in order beside the atlas planes at their positions, captioned), as it stands, or
        as proposed and not written: with *proposals* each section at the position its proposal
        gives (its candidate plane's, ``Proposal.at``, else the one it
        proposes), and with *angles* ``(pitch_deg, yaw_deg)`` the whole stack
        at those cutting angles. A proposed picture has a last caption band
        saying it is not written. A long stack is several pictures (parts of
        the stack): all are returned, in order, or with *part* (0-based) only
        that one. Sections without a position are left out of the atlas column
        as in ``look``. *resolution* is the long edge of each section's tile
        (None: the job's level). Nothing is saved or written here: a tool
        returns the pictures, :meth:`show` saves them at once."""
        proposed = bool(proposals) or angles is not None
        made = pictures_of(
            lambda: self._positioning(ids, proposals, angles, resolution, part),
            proposal="positions and angles" if proposed else "",
        )
        if not proposed:
            return made
        said = PROPOSAL_CAPTION.format(what="positions and angles")
        return [captioned(picture, said) for picture in made]

    def _positioning(
        self,
        ids: Sequence[object],
        proposals: Sequence[Proposal],
        angles: Sequence[float] | None,
        resolution: int | None,
        part: int | None,
    ) -> list[Drawn]:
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
        looked = looks.look(self._run.workspace, state, request, store=self._run.job.deformations)
        return [Drawn(picture.image, picture.note) for picture in looked]

    def planes(
        self,
        section: object,
        *,
        positions_mm: Sequence[float],
        angles: Any = None,
        resolution: int | None = None,
    ) -> list[Picture]:
        """*section* beside the atlas plane at each of *positions_mm*, every
        tile at one scale with the section at its registered size (``look``
        mode ``planes``): one picture per pair of cutting angles in *angles*
        (one ``(pitch_deg, yaw_deg)``, several, or None for the section's
        own), at most 15 positions each. Not saved (:meth:`show` saves
        them)."""
        import numpy as np

        from langslice.core.pictures import look as looks

        name = self._records.get(getattr(section, "id", section)).id
        pairs: list[tuple[float, float] | None] = [None]
        if angles is not None:
            table = np.asarray(angles, dtype=np.float64)
            table = table[None, :] if table.ndim == 1 else table
            if table.ndim != 2 or table.shape[1] != 2 or not len(table):
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT,
                    "angles is one (pitch_deg, yaw_deg) pair or a list of them",
                )
            pairs = [(float(pitch), float(yaw)) for pitch, yaw in table]
        edge = int(resolution) if resolution else None
        made: list[Picture] = []
        for pair in pairs:
            request = looks.LookRequest(
                mode="planes",
                sections=(name,),
                positions_mm=tuple(float(value) for value in positions_mm),
                long_edge=edge,
                cutting_angles=pair,
            )
            made += pictures_of(
                lambda request=request: [
                    Drawn(shown.image, shown.note)
                    for shown in looks.look(self._run.workspace, self._run.state, request)
                ]
            )
        return made

    def caption(self, picture: Any, text: str, *, sections: Sequence[object] = ()) -> Picture:
        """*picture* (a :class:`~langslice.library.picture.Picture`, or a PIL
        image or array of your own) with *text* in a caption band below it:
        pictures reach a model as bare attachments, so what one shows is said
        in the picture, and in the caption its entry in the reply's
        ``pictures`` carries. The captioned picture keeps what *picture*
        shows (a ``section.overlay``'s section, frame and layers), or shows
        *sections* (filenames) for a picture of the caller's own: its saved
        index line names them and the registration each is drawn under, which
        ``section.history`` reads."""
        return captioned(as_picture(picture), text, sections)

    def sheets(
        self,
        tiles: Sequence[Any],
        *,
        labels: Sequence[str] = (),
        title: str = "",
        long_edge: int | None = None,
        per_sheet: int | None = None,
        columns: int | None = None,
    ) -> list[Picture]:
        """Any number of pictures as :meth:`sheet` pages of *per_sheet* each
        (None: :data:`langslice.core.pictures.sheet.MAX_TILES`), in order,
        *columns* as :meth:`sheet` takes it, each page's title saying
        which part of how many it is: ``job.pictures.show(job.pictures.sheets(
        pictures))`` saves them all."""
        from langslice.core.pictures import sheet as sheets

        if not tiles:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "sheets needs at least one picture")
        size = sheets.MAX_TILES if per_sheet is None else max(1, int(per_sheet))
        names = [str(label) for label in labels]
        pages = range(0, len(tiles), size)
        made: list[Picture] = []
        for page, start in enumerate(pages, start=1):
            heading = title or f"{len(tiles)} pictures"
            made.append(
                self.sheet(
                    list(tiles[start : start + size]),
                    labels=names[start : start + size],
                    title=f"{heading}, page {page} of {len(pages)}" if len(pages) > 1 else heading,
                    long_edge=long_edge,
                    columns=columns,
                )
            )
        return made

    def sheet(
        self,
        tiles: Sequence[Any],
        *,
        labels: Sequence[str] = (),
        title: str = "",
        long_edge: int | None = None,
        columns: int | None = None,
    ) -> Picture:
        """Several pictures tiled into one, each scaled down whole under a
        header with its label: one picture to look at for a section against
        candidate planes, the atlas at several depths, or a stack at a glance.

        *tiles* are pictures (``section.overlay``'s, a reply's, saved ones),
        PIL images, or arrays (``uint8`` gray or RGB as they are, a mask
        white on black, other numbers stretched), as many as you like (each
        is smaller the more there are). *labels* names them in order; *title*
        captions the sheet; *long_edge* bounds it (None: the largest picture
        this job shows); *columns* sets the columns (None: the sheet closest
        to square). A sheet whose tiles are all
        saved pictures keeps their numbers, so a ``zoom`` box on it is a zoom
        on the picture under the box at its full detail; any other sheet is
        zoomed as the pixels it has. A sheet that holds a proposal's picture
        says in its caption that proposals are not written. Nothing is saved
        here: a tool returns the sheet, :meth:`show` saves it at once.
        ``RefusedError`` ``BAD_ARGUMENT`` for no tiles."""
        from langslice.core.pictures import sheet as sheets

        if not tiles:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "a sheet tiles at least one picture")
        names = [str(label) for label in labels]
        made: list[sheets.Tile] = []
        sections: dict[str, None] = {}
        proposed = False
        for place, tile in enumerate(tiles):
            label = names[place] if place < len(names) else ""
            picture = as_picture(tile)
            held = picture.shows
            if picture.number is None and held is not None:
                sections.update(dict.fromkeys(held.sections))
                proposed = proposed or held.extra.get("registrations") == {}
            made.append(sheets.Tile(picture.image, picture.number, label))
        edge = int(long_edge) if long_edge else int(self._run.max_view_edge)
        heading = title or f"sheet of {len(made)} pictures"
        if proposed:
            heading += f"; proposals drawn as proposed, {NOT_WRITTEN}"
        tiled = sheets.tile(made, edge, title=heading, columns=columns)
        said = f"{heading}: each picture scaled to {tiled.scale:.2f} of its size"
        if any(names):
            said += ": " + "; ".join(name for name in names if name)
        return drawn(
            tiled.image,
            PictureNote(
                sections=tuple(sections),
                mode=sheets.RENDERER,
                recipe=sheets.recipe(tiled) if all(t.number is not None for t in made) else None,
                caption=said,
                extra={"registrations": {}} if proposed else {},
            ),
        )

    def labelled(
        self,
        picture: Any,
        *,
        regions: Any = None,
        depth: int | None = None,
        borders: bool = False,
        min_area_px: int | None = None,
    ) -> Picture:
        """*picture* (a placement picture: ``section.overlay``'s, a ``look``
        reply's, a saved one) with each atlas region's acronym written in it,
        once per part large enough (*min_area_px*): the regions of *regions*
        (a ``RegionSet`` or names), else the atlas's at *depth* (None: the
        overlay's own depth), each label under it read from the picture's
        atlas layer; *borders* draws where they meet too. ``RefusedError``
        ``PRECONDITION`` for a picture that shows no atlas plane."""
        from langslice.core.pictures.acronyms import ACRONYMS, with_acronyms, with_borders

        held = as_picture(picture)
        labels = _atlas_layer(held)
        image = held.image.convert("RGB")
        if labels.shape != (image.height, image.width):
            raise RefusedError(
                RefusalCode.PRECONDITION, "the picture's atlas layer does not fit it"
            )
        atlas = self._run.workspace.atlas
        grouped, names = region_labels(
            atlas,
            labels,
            regions,
            depth,
            sides_of=lambda chosen: _picture_sides(atlas, chosen, held),
        )
        if borders:
            image = with_borders(image, grouped)
        style = ACRONYMS if min_area_px is None else replace(ACRONYMS, min_area_px=min_area_px)
        note = None if held.shows is None else replace(held.shows, saved_as=None)
        return Picture(
            image=with_acronyms(image, grouped, names, style), caption=held.caption, shows=note
        )

    def zoom(
        self,
        picture: Picture | int,
        *,
        box: Sequence[float] = (),
        region: str = "",
        long_edge: int | None = None,
    ) -> Picture:
        """A box of *picture* drawn again at more detail, as ``zoom`` draws it,
        saved and returned: *box* ``[x0, y0, x1, y1]`` in the picture's pixels
        above its caption band, or *region* (an acronym, optionally with a
        side) for that region's whole extent on an overlay. *picture* is a
        :class:`Picture` (saved first if it is not) or a saved picture's
        number; *long_edge* bounds the new picture (None: the job's picture
        size). The box is redrawn from what the picture shows, from the stack
        as it was then; a picture with nothing to redraw from is cropped from
        its saved image. ``RefusedError`` as ``zoom`` is."""
        from langslice.core.pictures.sizes import picture_edge
        from langslice.tools.looking.zoom import zoom_picture

        if not box and not region:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "give a box or a region to zoom on")
        held = picture if isinstance(picture, int) else picture.number
        if held is None and not isinstance(picture, int):
            held = self.show(picture)[0].number
        self._records.fresh()
        edge = picture_edge(self._run.workspace) if long_edge is None else int(long_edge)
        done = zoom_picture(
            self._run.job,
            self._run.workspace,
            [float(value) for value in box],
            picture=held,
            region=region,
            size=edge,
        )
        made = reply_pictures(self._run.job, done.entries, done.pictures)
        if not made:
            raise RefusedError(RefusalCode.INTERNAL, "the zoom drew no picture")
        return made[0]

    def masks(self, section: Any, mask: Any = None, atlas_mask: Any = None) -> Picture:
        """*section* with its :class:`~langslice.library.masks.SectionMask`
        hatched beside its native atlas plane with its
        :class:`~langslice.library.masks.AtlasMask` hatched, so the two can be
        seen to match; not saved (:meth:`show` saves it)."""
        from langslice.library.masks import masks_picture

        return masks_picture(section, mask, atlas_mask)

    def saved(self, number: int) -> Picture:
        """The job's saved picture *number* (a number a reply's ``pictures``
        or ``tiled`` lists, or ``status`` names), read from its file.
        ``RefusedError`` ``NOT_FOUND`` for a number the job has no picture of."""
        self._records.fresh()
        return saved_picture(self._run.job, number)

    def show(
        self,
        pictures: Any,
        *,
        caption: str = "",
        sections: Sequence[object] = (),
    ) -> list[Picture]:
        """Save *pictures* (one, or several; a picture, a PIL image or an
        array each) as numbered pictures of the job, written before this
        returns: each comes back saved, its ``path`` the file to open and its
        ``number`` what ``zoom`` takes.

        A picture drawn by the job (``section.overlay``,
        :meth:`positioning_picture`, :meth:`sheet`, :meth:`caption`) is saved
        with what it shows, as ``look`` saves its own: its sections, its
        layers and frame for a placement picture, and for a proposal no
        registration and a caption band saying it is NOT written. *caption*
        adds a caption band to each first; *sections* (filenames) says which
        sections a picture of your own shows. A picture that is saved already
        comes back as it is.

        A script's pictures are saved as the tool ``script``. A tool's are
        saved under the tool's name; one it also returns in its
        ``ToolResult`` reaches the model under the number it has here and is
        not saved a second time, and one it does not return stays a picture
        of the job the model was not sent."""
        from langslice.job.pictures import captured

        given = [as_picture(item) for item in _several(pictures)]
        ready: list[Picture] = []
        for picture in given:
            if picture.number is not None:
                ready.append(picture)
                continue
            if caption:
                picture = captioned(picture, caption, sections)
            elif sections:
                held = picture.shows or PictureNote(mode="plugin")
                named = tuple(str(name) for name in sections)
                picture = drawn(picture.image, replace(held, sections=named))
            held = picture.shows
            proposed = None if held is None or held.recipe is None else held.recipe.get("proposal")
            if proposed and NOT_WRITTEN not in picture.caption:
                picture = captioned(picture, PROPOSAL_CAPTION.format(what=proposed))
            ready.append(picture)
        fresh = [picture for picture in ready if picture.number is None]
        if not fresh:
            return ready
        notes = [picture.shows for picture in fresh]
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
        with captured() as queued:
            with job.views.shown(self._call.caller.name, atlas_of=lambda: workspace.atlas) as shown:
                images = [handed_over(picture) for picture in fresh]
                shown.show(images, arguments=to_jsonable(arguments), call_id=self._call.id)
        job.views.flush()
        captions = [*shown.captions, *([None] * len(fresh))]
        folders = {item.name: item.folder for item in queued}
        landed = iter(
            saved(picture, name, folders[name], captions[place])
            for place, (picture, name) in enumerate(zip(fresh, shown.names, strict=False))
        )
        return [
            picture if picture.number is not None else next(landed, picture) for picture in ready
        ]


def _atlas_layer(held: Picture) -> Any:
    """The atlas id under every pixel of *held*: from its frame when it was
    drawn in this process, else its saved ``labels.tif``. ``PRECONDITION``
    for a picture that shows no atlas plane."""
    import numpy as np
    import tifffile

    from langslice.core.pictures.layers import labels_layer
    from langslice.job.pictures import LABELS_FILE

    panel = None if held.shows is None else held.shows.panel
    if panel is not None:
        return labels_layer(panel)
    saved_layer = None if held.path is None else held.path.parent / LABELS_FILE
    if saved_layer is not None and saved_layer.is_file():
        return np.asarray(tifffile.imread(saved_layer))
    raise RefusedError(
        RefusalCode.PRECONDITION,
        "the picture shows no atlas plane to name (a placement picture does)",
    )


def _picture_sides(atlas: Any, chosen: Any, held: Picture) -> Any:
    """The sides *chosen*'s one-sided entries need, on *held*'s own pixels
    (:class:`~langslice.core.atlas.regions.PlaneSides`), or None when no
    entry names a side. ``PRECONDITION`` when *held* has no frame to tell
    the sides by (a picture read back from its file)."""
    import numpy as np

    from langslice.core.atlas.regions import PlaneSides, has_sides
    from langslice.core.pictures.layers import native_layer

    if not has_sides(chosen.names):
        return None
    note = held.shows
    panel = None if note is None else note.panel
    frame = None if note is None else note.frame
    if panel is None or frame is None:
        raise RefusedError(
            RefusalCode.PRECONDITION,
            "a one-sided region needs the picture's frame: label a picture "
            "drawn in this script (section.overlay, a look reply), or name the "
            "region without a side",
        )
    cut = frame.cut
    planes = AtlasPlanes.at(atlas, cut.plane, cut.position_mm, cut.pitch_deg, cut.yaw_deg)
    linear = np.vstack([np.asarray(panel.section_matrix, dtype=np.float64), [0.0, 0.0, 1.0]])
    sides = chosen.sides_on(planes, np.linalg.inv(linear[:2, :2]) * panel.geometry.atlas_scale)
    if sides is None:
        return None
    first = None if sides.shown_first is None else native_layer(panel, sides.shown_first)
    return PlaneSides(native_layer(panel, sides.left), first, sides.shown_names)


def region_labels(
    atlas: Any,
    labels: Any,
    regions: Any,
    depth: int | None,
    *,
    sides_of: Callable[[Any], Any],
) -> tuple[Any, dict[int, str]]:
    """*labels* (atlas ids) grouped into *regions* (a ``RegionSet`` or
    names; a one-sided entry only on its side, *sides_of* giving the
    chosen regions' :class:`~langslice.core.atlas.regions.PlaneSides` on
    *labels*' pixels, or None when none names a side), else each id into its
    ancestor at *depth* (None:
    :data:`~langslice.core.atlas.levels.OVERLAY_DEPTH`; an id no deeper is
    its own group), and each group's acronym by its id."""
    import numpy as np

    from langslice.core.atlas.levels import OVERLAY_DEPTH
    from langslice.core.atlas.regions import RegionSet, restrict

    held = np.asarray(labels)
    if regions is None:
        tree = RegionSet.of(atlas, ["root"]).ontology
        level = OVERLAY_DEPTH if depth is None else int(depth)
        found = np.unique(held)
        groups = np.zeros(found.shape, dtype=np.int64)
        for place, region in enumerate(found.tolist()):
            own = tree.depth.get(int(region))
            above = [up for up in tree.ancestors(int(region)) if tree.depth[up] == level]
            groups[place] = above[0] if own is not None and own > level and above else region
        grouped = groups[np.searchsorted(found, held)]
        return grouped, _acronyms(atlas, grouped)
    if isinstance(regions, RegionSet):
        chosen = regions
    else:
        chosen = RegionSet.of(atlas, [regions] if isinstance(regions, (str, int)) else regions)
    sides = sides_of(chosen)
    if sides is None:
        grouped = np.asarray(chosen.member_of(held))
    else:
        grouped = np.zeros(held.shape, dtype=np.int64)
        taken = np.zeros(held.shape, dtype=bool)
        for k in sorted(range(len(chosen.entries)), key=lambda k: len(chosen.entries[k].ids)):
            region = chosen.entries[k]
            inside = restrict(np.isin(held, region.ids), region.side, sides) & ~taken
            grouped[inside] = k + 1
            taken |= inside
    return grouped, {k: region.name for k, region in enumerate(chosen.entries, start=1)}


def _acronyms(atlas: Any, grouped: Any) -> dict[int, str]:
    import numpy as np

    structures = atlas.structures
    return {
        int(region): str(structures[int(region)]["acronym"])
        for region in np.unique(grouped)
        if region and int(region) in structures
    }


def section_overlay(
    section: Any,
    proposal: Proposal | None,
    resolution: int | None,
    *,
    image: str | None = None,
    images: Sequence[str] | None = None,
    regions: Any = None,
    depth: int | None = None,
    acronyms: bool = True,
) -> Picture:
    """*section*'s own pixels, unwarped, with the atlas borders its
    registration (or *proposal*) puts on them (``Section.overlay(space=
    "section")``): each pixel's atlas region read through the registration,
    grouped as :func:`region_labels` groups them, the borders where groups
    meet and, with *acronyms*, each group's name."""
    import numpy as np

    from langslice.core.atlas.sampling import ANNOTATION
    from langslice.core.pictures.acronyms import with_acronyms, with_borders
    from langslice.core.pictures.captions import caption

    raster = section.raster(
        image, images=images, long_edge=None if resolution is None else int(resolution)
    )
    height, width = raster.array.shape[:2]
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
    native = section.map_points(
        np.stack([cols, rows], axis=-1), src=raster, dst="native", proposal=proposal
    )
    plane = section.plane_of(proposal)
    labels = np.asarray(plane.sample(ANNOTATION, xy=native, order=0)).reshape(height, width)
    atlas = section.reach.run.workspace.atlas

    def hemispheres(chosen: Any) -> Any:
        from langslice.core.atlas.regions import PlaneSides, has_sides, is_shown

        if not has_sides(chosen.names):
            return None
        if any(is_shown(region.side) for region in chosen.entries):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                "the section unwarped has no picture halves: name a hemisphere (left or right)",
            )
        left = np.asarray(plane.left_hemisphere(native)).reshape(height, width)
        return PlaneSides(left=left)

    grouped, names = region_labels(atlas, labels, regions, depth, sides_of=hemispheres)
    drawn_image = with_borders(Image.fromarray(raster.array), grouped)
    if acronyms:
        drawn_image = with_acronyms(drawn_image, grouped, names)
    said = f"{section.id}: the section as imaged, atlas borders through its registration"
    if proposal is not None:
        said = f"{section.id}: the section as imaged, atlas borders through a proposal, NOT written"
    note = PictureNote(sections=(section.id,), mode="section_space", caption=said)
    if proposal is not None:
        note.extra = {"registrations": {}}
    return drawn(caption(drawn_image, said), note)
