"""The pictures of a script's context (``ctx.pictures``, ``job.pictures``): what ``look``
draws with a registration applied, several pictures on one sheet, and pictures saved.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from PIL import Image

from langslice.core.jsonable import to_jsonable
from langslice.core.pictures.options import Look
from langslice.core.pictures.picture import Picture
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.caller import SCRIPT_CALLER
from langslice.job.picture import as_picture, reply_pictures, saved, saved_picture
from langslice.job.registration import drawn_reference

if TYPE_CHECKING:
    from langslice.job.changing.warps import MappedWarp
    from langslice.job.registration import Registration
    from langslice.job.section import Reach

UNWRITTEN_CAPTION = "registration: {what} drawn as it would be written, NOT written"
NOT_WRITTEN = "NOT written"
SNAPSHOT_RENDERER = "transport_snapshot"


def pictures_of(
    draw: Callable[[], list[Picture]],
    *,
    unwritten: str = "",
    framed: bool = True,
) -> list[Picture]:
    """The pictures *draw* makes, as a tool's door and :meth:`Pictures.show` save them."""
    made: list[Picture] = []
    for shown in draw():
        if unwritten:
            shown = replace(
                shown,
                noted={**shown.noted, "registrations": {}},
                recipe={"renderer": SNAPSHOT_RENDERER, "args": {}, "unwritten": unwritten},
            )
        if not framed:
            shown = replace(shown, frame=None, parts={})
        made.append(shown.unsaved())
    return made


def captioned(picture: Picture, text: str, sections: Sequence[object] = ()) -> Picture:
    """*picture* with *text* in a caption band, keeping its frame, caption and *sections*."""
    from langslice.core.pictures.captions import caption

    image = caption(picture.image, text)
    named = tuple(str(name) for name in sections) or picture.sections
    return replace(
        picture.unsaved(image),
        sections=named,
        mode=picture.mode or ("script" if named else None),
        caption=f"{text}: {picture.caption}" if picture.caption else text,
    )


LOOK_OPTIONS = (
    "images",
    "atlas_layers",
    "atlas_opacity",
    "warp",
    "zoom",
    "highlight",
    "region_only",
    "layers",
    "depth",
)


def overlay_picture(
    reach: Reach,
    section: str,
    registration: Registration | None,
    resolution: int | None,
    look: dict[str, Any] | None = None,
) -> Picture:
    """The overlay ``look`` draws of *section*, as it stands or with *registration* applied."""
    unknown = sorted(set(look or {}) - set(LOOK_OPTIONS))
    if unknown:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"overlay takes {', '.join(LOOK_OPTIONS)}; not {', '.join(unknown)}",
        )
    warped = registration is not None and registration.full_map is not None
    what = ""
    if registration is not None:
        parts = {
            "transform": registration.transform,
            "position_mm": registration.plane_mm,
            "angles": registration.at_angles,
        }
        named = [name for name, value in parts.items() if value is not None]
        what = "deformation" if warped else ", ".join(named) or "nothing"
    return pictures_of(
        lambda: [_overlay(reach, section, registration, resolution, dict(look or {}))],
        unwritten=what,
        framed=not warped,
    )[0]


def _overlay(
    reach: Reach,
    section: str,
    registration: Registration | None,
    resolution: int | None,
    look: dict[str, Any],
) -> Picture:
    from langslice.core.pictures import look as looks

    record = reach.records.get(section)
    state = reach.run.state
    store = reach.run.job.deformations
    if registration is not None:
        if registration.id != record.id:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"the registration is {registration.id}'s, not {record.id}'s",
            )
        state = copy.deepcopy(state)
        held = state.by_id(record.id)
        assert held is not None
        warp, transform = registration.warp, registration.transform
        if warp is not None:
            store = _drawn_store(reach, warp)
            held.deformation = drawn_reference(warp)
        else:
            if transform is not None:
                held.transform = transform
            if registration.plane_mm is not None:
                held.position_mm = float(registration.plane_mm)
            if registration.at_angles is not None:
                held.angles = registration.at_angles
            held.deformation = None
        record = held
    edge = int(resolution) if resolution else None
    tuples = ("images", "atlas_layers", "zoom", "highlight", "layers")
    given: dict[str, Any] = {
        key: tuple(value) if key in tuples and value is not None else value
        for key, value in look.items()
    }
    request = replace(Look(mode="overlay", sections=(record.id,), long_edge=edge), **given)
    looked = looks.look(reach.run.workspace, state, request, store=store)
    return looked[0]


def _drawn_store(reach: Reach, warp: MappedWarp) -> Any:
    from langslice.core.stack.record_store import RecordStore

    held = reach.run.job.deformations
    store = RecordStore(root=held.root, folder_of=held.folder_of)
    store.put(warp.key, warp.record)
    return store


def _several(pictures: Any) -> list[Any]:
    if isinstance(pictures, (Picture, Image.Image)) or hasattr(pictures, "shape"):
        return [pictures]
    return list(pictures)


class Pictures:
    """The job's pictures: the positioning picture, captions, several pictures on one sheet,
    pictures saved at once (``job.pictures``, ``ctx.pictures``).
    """

    def __init__(self, reach: Reach) -> None:
        self._run = reach.run
        self._call = reach.call
        self._records = reach.records

    def positioning_picture(
        self,
        ids: Sequence[object],
        *,
        registrations: Sequence[Registration] = (),
        angles: Sequence[float] | None = None,
        resolution: int | None = None,
        part: int | None = None,
    ) -> list[Picture]:
        """The positioning picture (``look`` mode ``positioning``: the sections in order
        beside the atlas planes at their positions, captioned), as it stands, or with
        registrations drawn, not written: with *registrations* each section at the position its
        registration gives (its candidate plane's, ``Registration.at``, else the one it moves the
        section to),
        and with *angles* ``(pitch_deg, yaw_deg)`` the whole stack at those cutting angles.
        An unwritten picture has a last caption band saying it is not written. A long stack
        is several pictures (parts of the stack): all are returned, in order, or with
        *part* (0-based) only that one. Sections without a position are left out of the
        atlas column as in ``look``. *resolution* is the long edge of each section's tile
        (None: the job's level). Nothing is saved or written here: a tool returns the
        pictures, :meth:`show` saves them at once.
        """
        unwritten = bool(registrations) or angles is not None
        made = pictures_of(
            lambda: self._positioning(ids, registrations, angles, resolution, part),
            unwritten="positions and angles" if unwritten else "",
        )
        if not unwritten:
            return made
        said = UNWRITTEN_CAPTION.format(what="positions and angles")
        return [captioned(picture, said) for picture in made]

    def _positioning(
        self,
        ids: Sequence[object],
        registrations: Sequence[Registration],
        angles: Sequence[float] | None,
        resolution: int | None,
        part: int | None,
    ) -> list[Picture]:
        from langslice.core.pictures import look as looks
        from langslice.job.changing.positions import distinct_positions

        names = [self._records.get(ref).id for ref in ids]
        state = self._run.state
        unwritten = bool(registrations) or angles is not None
        if unwritten:
            state = copy.deepcopy(state)
            if angles is not None:
                for held in state.slices:
                    held.angles = (float(angles[0]), float(angles[1]))
                    held.deformation = None
            for registration in registrations:
                held = state.by_id(self._records.get(registration.id).id)
                assert held is not None
                if registration.plane_mm is not None:
                    held.position_mm = float(registration.plane_mm)
                if registration.at_angles is not None:
                    held.angles = registration.at_angles
                held.deformation = None
        records = [state.by_id(name) for name in names]
        positions = distinct_positions([r.position_mm for r in records if r is not None])
        edge = int(resolution) if resolution else None
        request = Look(
            mode="positioning",
            sections=tuple(names),
            positions_mm=tuple(positions),
            long_edge=edge,
            part=part,
        )
        looked = looks.look(self._run.workspace, state, request, store=self._run.job.deformations)
        return looked

    def planes(
        self,
        section: object,
        *,
        positions_mm: Sequence[float],
        angles: Any = None,
        resolution: int | None = None,
    ) -> list[Picture]:
        """*section* beside the atlas plane at each of *positions_mm*, every tile at one
        scale with the section at its registered size (``look`` mode ``planes``): one
        picture per pair of cutting angles in *angles* (one ``(pitch_deg, yaw_deg)``,
        several, or None for the section's own), at most 15 positions each. Not saved
        (:meth:`show` saves them).
        """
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
            request = Look(
                mode="planes",
                sections=(name,),
                positions_mm=tuple(float(value) for value in positions_mm),
                long_edge=edge,
                cutting_angles=pair,
            )
            made += pictures_of(
                lambda request=request: looks.look(self._run.workspace, self._run.state, request)
            )
        return made

    def caption(self, picture: Any, text: str, *, sections: Sequence[object] = ()) -> Picture:
        """*picture* (a :class:`~langslice.job.picture.Picture`, or a PIL image or array of
        your own) with *text* in a caption band below it: pictures reach a model as bare
        attachments, so what one shows is said in the picture, and in the caption its entry
        in the reply's ``pictures`` carries. The captioned picture keeps what *picture*
        shows (a ``section.overlay``'s section, frame and layers), or shows *sections*
        (filenames) for a picture of the caller's own: its saved index line names them and
        the registration each is drawn under, which ``section.history`` reads.
        """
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
        """Any number of pictures as :meth:`sheet` pages of *per_sheet* each (None:
        :data:`langslice.core.pictures.sheet.MAX_TILES`), in order, *columns* as
        :meth:`sheet` takes it, each page's title saying which part of how many it is:
        ``job.pictures.show(job.pictures.sheets(pictures))`` saves them all.
        """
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
        """Several pictures tiled into one, each scaled down whole under a header with its
        label: one picture to look at for a section against candidate planes, the atlas at
        several depths, or a stack at a glance.

        *tiles* are pictures (``section.overlay``'s, a reply's, saved ones), PIL images, or
        arrays (``uint8`` gray or RGB as they are, a mask white on black, other numbers
        stretched), as many as you like (each is smaller the more there are). *labels*
        names them in order; *title* captions the sheet; *long_edge* bounds it (None: the
        largest picture this job shows); *columns* sets the columns (None: the sheet
        closest to square). A sheet whose tiles are all saved pictures keeps their numbers,
        so a ``zoom`` box on it is a zoom on the picture under the box at its full detail;
        any other sheet is zoomed as the pixels it has. A sheet that holds a registration's
        picture says in its caption that registrations are not written. Nothing is saved here:
        a tool returns the sheet, :meth:`show` saves it at once. ``RefusedError``
        ``BAD_ARGUMENT`` for no tiles.
        """
        from langslice.core.pictures import sheet as sheets

        if not tiles:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "a sheet tiles at least one picture")
        names = [str(label) for label in labels]
        made: list[sheets.Tile] = []
        sections: dict[str, None] = {}
        unwritten = False
        for place, tile in enumerate(tiles):
            label = names[place] if place < len(names) else ""
            picture = as_picture(tile)
            if picture.number is None:
                sections.update(dict.fromkeys(picture.sections))
                unwritten = unwritten or picture.noted.get("registrations") == {}
            made.append(sheets.Tile(picture.image, picture.number, label))
        edge = int(long_edge) if long_edge else int(self._run.max_view_edge)
        heading = title or f"sheet of {len(made)} pictures"
        if unwritten:
            heading += f"; registrations drawn as they would be written, {NOT_WRITTEN}"
        tiled = sheets.tile(made, edge, title=heading, columns=columns)
        said = f"{heading}: each picture scaled to {tiled.scale:.2f} of its size"
        if any(names):
            said += ": " + "; ".join(name for name in names if name)
        return Picture(
            tiled.image,
            sections=tuple(sections),
            mode=sheets.RENDERER,
            recipe=sheets.recipe(tiled) if all(t.number is not None for t in made) else None,
            caption=said,
            noted={"registrations": {}} if unwritten else {},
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
        """*picture* (a placement picture: ``section.overlay``'s, a ``look`` reply's, a saved
        one) with each atlas region's acronym written in it, once per part large enough
        (*min_area_px*): the regions of *regions* (a ``RegionSet`` or names), else the
        atlas's at *depth* (None: the overlay's own depth), each label under it read from
        the picture's atlas layer; *borders* draws where they meet too. ``RefusedError``
        ``PRECONDITION`` for a picture that shows no atlas plane.
        """
        from langslice.core.pictures.acronyms import ACRONYMS
        from langslice.core.pictures.frame import Frame
        from langslice.core.pictures.layer import Acronyms

        held = as_picture(picture)
        atlas = self._run.workspace.atlas
        labels = _atlas_layer(atlas, held)
        image = held.image.convert("RGB")
        if labels.shape != (image.height, image.width):
            raise RefusedError(
                RefusalCode.PRECONDITION, "the picture's atlas layer does not fit it"
            )
        grouped, names = region_labels(
            atlas,
            labels,
            regions,
            depth,
            sides_of=lambda chosen: _picture_sides(atlas, chosen, held),
        )
        style = ACRONYMS if min_area_px is None else replace(ACRONYMS, min_area_px=min_area_px)
        Acronyms(grouped, names, style, borders).paint(image, held.frame or Frame(image.size))
        return held.unsaved(image)

    def zoom(
        self,
        picture: Picture | int,
        *,
        box: Sequence[float] = (),
        region: str = "",
        long_edge: int | None = None,
    ) -> Picture:
        """A box of *picture* drawn again at more detail, as ``zoom`` draws it, saved and
        returned: *box* ``[x0, y0, x1, y1]`` in the picture's pixels above its caption
        band, or *region* (an acronym, optionally with a side) for that region's whole
        extent on an overlay. *picture* is a :class:`Picture` (saved first if it is not) or
        a saved picture's number; *long_edge* bounds the new picture (None: the job's
        picture size). The box is redrawn from what the picture shows, from the stack as it
        was then; a picture with nothing to redraw from is cropped from its saved image.
        ``RefusedError`` as ``zoom`` is.
        """
        from langslice.core.pictures.sizes import picture_edge
        from langslice.job.looking.zoom import zoom_picture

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
        """*section* with its :class:`~langslice.job.masks.SectionMask` hatched beside its
        native atlas plane with its :class:`~langslice.job.masks.AtlasMask` hatched, so the
        two can be seen to match; not saved (:meth:`show` saves it).
        """
        from langslice.job.masks import masks_picture

        return masks_picture(section, mask, atlas_mask)

    def saved(self, number: int) -> Picture:
        """The job's saved picture *number* (one a reply's ``pictures`` or ``tiled`` lists, or
        ``status`` names), read from its file. ``RefusedError`` ``NOT_FOUND`` for a number
        the job has no picture of.
        """
        self._records.fresh()
        return saved_picture(self._run.job, number)

    def show(
        self,
        pictures: Any,
        *,
        caption: str = "",
        sections: Sequence[object] = (),
    ) -> list[Picture]:
        """Save *pictures* (one, or several; a picture, a PIL image or an array each) as
        numbered pictures of the job, written before this returns: each comes back saved,
        its ``path`` the file to open and its ``number`` what ``zoom`` takes.

        A picture drawn by the job (``section.overlay``, :meth:`positioning_picture`,
        :meth:`sheet`, :meth:`caption`) is saved with what it shows, as ``look`` saves its
        own: its sections, its layers and frame for a placement picture, and for a registration
        no registration and a caption band saying it is NOT written. *caption* adds a
        caption band to each first; *sections* (filenames) says which sections a picture of
        your own shows. A picture that is saved already comes back as it is.

        A script's pictures are saved as the tool ``script``.
        """
        from langslice.job.views import captured

        given = [as_picture(item) for item in _several(pictures)]
        ready: list[Picture] = []
        for picture in given:
            if picture.number is not None:
                ready.append(picture)
                continue
            if caption:
                picture = captioned(picture, caption, sections)
            elif sections:
                named = tuple(str(name) for name in sections)
                picture = replace(picture, sections=named, mode=picture.mode or "script")
            unwritten = None if picture.recipe is None else picture.recipe.get("unwritten")
            if unwritten and NOT_WRITTEN not in picture.caption:
                picture = captioned(picture, UNWRITTEN_CAPTION.format(what=unwritten))
            ready.append(picture)
        fresh = [picture for picture in ready if picture.number is None]
        if not fresh:
            return ready
        registrations = [
            held.recipe["unwritten"]
            for held in fresh
            if held.recipe is not None and held.recipe.get("unwritten")
        ]
        arguments: dict[str, Any] = {
            "sections": list(dict.fromkeys(name for held in fresh for name in held.sections))
        }
        if registrations:
            arguments["unwritten"] = registrations[0]
        job, workspace = self._run.job, self._run.workspace
        with captured() as queued:
            with job.views.shown(SCRIPT_CALLER, atlas_of=lambda: workspace.atlas) as shown:
                shown.show(fresh, arguments=to_jsonable(arguments), call_id=self._call.id)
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


def _atlas_layer(atlas: Any, held: Picture) -> Any:
    """The atlas id under every pixel of *held*; ``PRECONDITION`` if it shows no atlas plane."""
    import numpy as np
    import tifffile

    from langslice.core.pictures.layers import labels_layer
    from langslice.job.views import LABELS_FILE

    if held.frame is not None and held.frame.atlas is not None:
        return labels_layer(atlas, held.frame, held.image.size)
    saved_layer = None if held.path is None else held.path.parent / LABELS_FILE
    if saved_layer is not None and saved_layer.is_file():
        return np.asarray(tifffile.imread(saved_layer))
    raise RefusedError(
        RefusalCode.PRECONDITION,
        "the picture shows no atlas plane to name (a placement picture does)",
    )


def _picture_sides(atlas: Any, chosen: Any, held: Picture) -> Any:
    """The sides *chosen*'s one-sided entries need on *held*'s pixels, or None."""

    from langslice.core.atlas.regions import PlaneSides, has_sides

    if not has_sides(chosen.names):
        return None
    frame = held.frame
    if frame is None or frame.atlas is None or frame.section is None:
        raise RefusedError(
            RefusalCode.PRECONDITION,
            "a one-sided region needs the picture's frame: label a picture "
            "drawn in this script (section.overlay, a look reply), or name the "
            "region without a side",
        )
    sides = chosen.sides_on(frame.atlas.on(atlas), frame.native_to_render())
    if sides is None:
        return None
    size = held.image.size
    first = None if sides.shown_first is None else frame.native_layer(sides.shown_first, size)
    return PlaneSides(frame.native_layer(sides.left, size), first, sides.shown_names)


def region_labels(
    atlas: Any,
    labels: Any,
    regions: Any,
    depth: int | None,
    *,
    sides_of: Callable[[Any], Any],
) -> tuple[Any, dict[int, str]]:
    """*labels* (atlas ids) grouped into *regions* (a ``RegionSet`` or names; a one-sided
    entry only on its side per *sides_of*), else each id into its ancestor at *depth*,
    and each group's acronym by its id.
    """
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
    registration: Registration | None,
    resolution: int | None,
    *,
    image: str | None = None,
    images: Sequence[str] | None = None,
    regions: Any = None,
    depth: int | None = None,
    acronyms: bool = True,
) -> Picture:
    """*section*'s own pixels, unwarped, with the atlas borders its registration (or
    *registration*) puts on them (``Section.overlay(space="section")``): the borders where
    :func:`region_labels` groups meet and, with *acronyms*, each group's name.
    """
    import numpy as np

    from langslice.core.atlas.sampling import ANNOTATION
    from langslice.core.pictures.captions import caption
    from langslice.core.pictures.frame import Frame
    from langslice.core.pictures.layer import Acronyms

    raster = section.raster(
        image, images=images, long_edge=None if resolution is None else int(resolution)
    )
    height, width = raster.array.shape[:2]
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
    native = section.transform_points(
        np.stack([cols, rows], axis=-1), src=raster, dst="native", registration=registration
    )
    plane = section.plane_of(registration)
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
    drawn_image = Image.fromarray(raster.array).convert("RGB")
    Acronyms(grouped, names if acronyms else {}, borders=True).paint(
        drawn_image, Frame(drawn_image.size)
    )
    said = f"{section.id}: the section as imaged, atlas borders through its registration"
    if registration is not None:
        said = (
            f"{section.id}: the section as imaged, atlas borders through a registration, "
            f"{NOT_WRITTEN}"
        )
    return Picture(
        caption(drawn_image, said),
        caption=said,
        sections=(section.id,),
        mode="section_space",
        noted={"registrations": {}} if registration is not None else {},
    )
