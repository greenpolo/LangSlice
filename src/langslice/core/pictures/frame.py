"""Where a picture's pixels are: one :class:`Frame`.

A frame is the grid of a picture's content (``size`` pixels whose top-left is
at ``origin`` of the picture; the caption band lies outside it) seen in the
two spaces a picture can show. ``atlas`` is the content as an
:class:`~langslice.core.geometry.image.Image` on the native atlas plane (its
affine takes a content pixel ``[x, y]`` to a native plane pixel; the plane is
the :class:`~langslice.core.atlas.planes.SlicePlane` the slicing axis cuts);
``section`` is the content as an ``Image`` on the section's oriented render
(its affine takes a content pixel to a pixel of the render of
``render_size`` the picture was drawn from), the turn and flip back to the
image file, and the applied deformation drawn, if any. Pixel centres are at
integers. A point is placed on any picture through its frame: landmark
endpoints, script layers, damage marks, labels and borders, saved or just
drawn. A zoom's frame is the frame it was cut from, :meth:`Frame.resampled`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from PIL import Image as PILImage

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.affine import orientation_fractions, pixel_center_map
from langslice.core.geometry.image import Image
from langslice.core.space import Plane


def _grid(size: tuple[int, int], to_space: Any) -> Image:
    """The ``(width, height)`` content grid whose affine is *to_space* (3x3)."""
    return Image.grid((int(size[1]), int(size[0])), np.asarray(to_space, dtype=np.float64))


def _apply(matrix: np.ndarray, points: Any) -> np.ndarray:
    held = np.asarray(points, dtype=np.float64)
    return (
        np.concatenate([held, np.ones((*held.shape[:-1], 1))], axis=-1)
        @ np.asarray(matrix, dtype=np.float64).T
    )[..., :2]


@dataclass(frozen=True, eq=False)
class AtlasView:
    """The atlas plane a frame shows: ``grid`` (content pixel -> native plane
    pixel) on the plane ``plane`` cuts along ``slicing_plane``, whose native
    grid is ``native_size`` ``(width, height)``; ``section`` the section whose
    own plane it is (None: a plane of no section's)."""

    slicing_plane: Plane
    plane: SlicePlane
    grid: Image
    native_size: tuple[int, int]
    section: str | None = None

    def on(self, atlas: Any) -> AtlasPlanes:
        """The plane of *atlas* the view shows."""
        return self.plane.on(atlas, self.slicing_plane)


@dataclass(frozen=True, eq=False)
class SectionView:
    """The section a frame shows: ``grid`` (content pixel -> pixel of the
    section's oriented render of ``render_size``), ``orientation`` (3x3, the
    oriented render's fractions -> fractions of the image file) and
    ``warp_key``: the applied deformation drawn on it (None: none drawn)."""

    id: str
    grid: Image
    render_size: tuple[int, int]
    orientation: np.ndarray
    warp_key: str | None = None


def section_view(
    section_id: str,
    rotation_deg: int,
    flip: bool,
    size: tuple[int, int],
    to_render: Any,
    render_size: tuple[int, int],
    warp_key: str | None = None,
) -> SectionView:
    """The view of a section turned *rotation_deg* and *flip*-ped: content
    pixels of *size* to pixels of its oriented render of *render_size*
    through *to_render* (3x3)."""
    return SectionView(
        section_id,
        _grid(size, to_render),
        (int(render_size[0]), int(render_size[1])),
        np.linalg.inv(orientation_fractions(rotation_deg, flip)),
        warp_key,
    )


@dataclass(frozen=True, eq=False)
class Frame:
    """Where one picture's content pixels are (module text)."""

    size: tuple[int, int]
    origin: tuple[int, int] = (0, 0)
    atlas: AtlasView | None = None
    section: SectionView | None = None

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        """``(x0, y0, x1, y1)``: the content in the picture's pixels."""
        x0, y0 = self.origin
        return (x0, y0, x0 + self.size[0], y0 + self.size[1])

    def contains(self, xy: Any) -> bool:
        """Whether picture pixel *xy* lies on the content."""
        x0, y0, x1, y1 = self.bounds
        return bool(x0 <= float(xy[0]) < x1 and y0 <= float(xy[1]) < y1)

    def _local(self, xy: Any) -> np.ndarray:
        return np.asarray(xy, dtype=np.float64) - np.asarray(self.origin, dtype=np.float64)

    def _atlas(self) -> AtlasView:
        if self.atlas is None:
            raise ValueError("this picture shows no atlas plane")
        return self.atlas

    def _section(self) -> SectionView:
        if self.section is None:
            raise ValueError("this picture shows no section")
        return self.section

    def to_native(self, xy: Any) -> np.ndarray:
        """Picture pixels ``(..., 2)`` as native atlas plane pixels."""
        return _apply(self._atlas().grid.affine, self._local(xy))

    def from_native(self, xy: Any) -> np.ndarray:
        """Native atlas plane pixels ``(..., 2)`` as picture pixels."""
        local = _apply(np.linalg.inv(self._atlas().grid.affine), xy)
        return local + np.asarray(self.origin, dtype=np.float64)

    def to_render(self, xy: Any, warp: Any = None) -> np.ndarray:
        """Picture pixels ``(N, 2)`` as pixels of the section's oriented
        render, back through *warp* (the applied deformation drawn)."""
        view = self._section()
        point = _apply(view.grid.affine, self._local(xy)).reshape(-1, 2)
        if warp is None:
            return point
        from langslice.core.fits.deformable.render import warp_source_points

        count = len(point)
        padded = np.zeros((-(-count // 1024) * 1024, 2))
        padded[:count] = point
        x, y = warp_source_points(
            warp,
            view.render_size,
            padded[:, 0].reshape(-1, 1024),
            padded[:, 1].reshape(-1, 1024),
        )
        return np.stack([x.ravel()[:count], y.ravel()[:count]], axis=1)

    def to_section(self, xy: Any, warp: Any = None) -> np.ndarray:
        """Picture pixels ``(N, 2)`` as fractions of the section's image file
        (0 to 1 edge to edge, unturned), back through *warp*."""
        view = self._section()
        point = self.to_render(xy, warp)
        size = np.asarray(view.render_size, dtype=np.float64)
        return _apply(view.orientation, (point + 0.5) / size)

    def from_section(self, fractions: Any, warp: Any = None) -> np.ndarray:
        """Fractions of the section's image file ``(N, 2)`` as picture pixels,
        through *warp* (the applied deformation drawn)."""
        view = self._section()
        held = np.asarray(fractions, dtype=np.float64).reshape(-1, 2)
        oriented = _apply(np.linalg.inv(view.orientation), held)
        size = np.asarray(view.render_size, dtype=np.float64)
        point = oriented * size - 0.5
        if warp is not None:
            from langslice.core.fits.deformable.fields import sample_field

            scaled = (point + 0.5) * np.asarray(warp.section_size) / size - 0.5
            shift = sample_field(warp.field_mm, scaled)
            point = point + shift / warp.mm_per_px * size / np.asarray(warp.section_size)
        local = _apply(np.linalg.inv(view.grid.affine), point)
        return local + np.asarray(self.origin, dtype=np.float64)

    def of_section(self, section_id: str) -> Frame:
        """This frame with its atlas plane named *section_id*'s own."""
        if self.atlas is None:
            return self
        return replace(self, atlas=replace(self.atlas, section=section_id))

    def native_to_render(self) -> np.ndarray:
        """2x2: a step on the native atlas plane as a step on the section's
        render (which way the placement turns and mirrors the section)."""
        return self._section().grid.affine[:2, :2] @ np.linalg.inv(
            self._atlas().grid.affine[:2, :2]
        )

    def shown(self, role: str) -> str | None:
        """The section whose ``section`` or own ``atlas`` plane (*role*) the
        frame shows; None when it shows none."""
        if role == "atlas":
            return None if self.atlas is None else self.atlas.section
        return None if self.section is None else self.section.id

    def shifted(self, dx: int, dy: int) -> Frame:
        """The frame of the same content placed *dx*, *dy* further on a
        larger picture."""
        return replace(self, origin=(self.origin[0] + int(dx), self.origin[1] + int(dy)))

    def resampled(
        self, to_old: Any, size: tuple[int, int], origin: tuple[int, int] = (0, 0)
    ) -> Frame:
        """The frame of a new content grid of *size* at *origin* whose pixel
        ``p`` is this content's pixel ``to_old @ p`` (3x3, content pixels both):
        a crop, a resize, or both."""
        held = np.asarray(to_old, dtype=np.float64)
        atlas = (
            None
            if self.atlas is None
            else replace(self.atlas, grid=_grid(size, self.atlas.grid.affine @ held))
        )
        section = (
            None
            if self.section is None
            else replace(self.section, grid=_grid(size, self.section.grid.affine @ held))
        )
        return Frame((int(size[0]), int(size[1])), origin, atlas, section)

    def cropped(self, box: tuple[int, int, int, int], size: tuple[int, int]) -> Frame:
        """The frame of *box* (content pixels) of this content, resized to
        *size*, pixel centres kept (as an image crop and resize places them)."""
        x0, y0, x1, y1 = box
        return self.resampled(pixel_center_map(size, (x1 - x0, y1 - y0), (x0, y0)), size)

    def pixel_to_atlas_um(self, atlas: Any) -> np.ndarray:
        """3x3: picture pixel ``[row, col, 1]`` -> atlas micrometres (the
        atlas's axis order)."""
        view = self._atlas()
        swap = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        shift = np.eye(3)
        shift[:2, 2] = (-self.origin[1], -self.origin[0])
        to_native = swap @ view.grid.affine @ swap @ shift
        return view.on(atlas).pixel_to_um("row_col") @ to_native

    def native_layer(self, grid: np.ndarray, picture_size: tuple[int, int]) -> np.ndarray:
        """*grid* (a value per native plane pixel) at every pixel of a picture
        of *picture_size*, nearest native pixel; zero (False) off the plane
        and off the content."""
        width, height = picture_size
        out = np.zeros((height, width), dtype=grid.dtype)
        x0, y0, x1, y1 = self.bounds
        affine = self._atlas().grid.affine
        rows = np.rint(affine[1, 1] * np.arange(y1 - y0) + affine[1, 2]).astype(np.int64)
        cols = np.rint(affine[0, 0] * np.arange(x1 - x0) + affine[0, 2]).astype(np.int64)
        keep_r = (rows >= 0) & (rows < grid.shape[0])
        keep_c = (cols >= 0) & (cols < grid.shape[1])
        block = grid[np.ix_(rows[keep_r], cols[keep_c])]
        target = out[y0 : y0 + len(rows), x0 : x0 + len(cols)]
        target[np.ix_(np.nonzero(keep_r)[0], np.nonzero(keep_c)[0])] = block
        return out

    def to_json(self) -> dict[str, Any]:
        """The frame as plain JSON (:meth:`from_json` reads it)."""
        out: dict[str, Any] = {"size": list(self.size), "origin": list(self.origin)}
        if self.atlas is not None:
            plane = self.atlas.plane
            out["atlas"] = {
                "plane": self.atlas.slicing_plane,
                "position_mm": float(plane.position_mm),
                "pitch_deg": float(plane.pitch_deg),
                "yaw_deg": float(plane.yaw_deg),
                "native_size": list(self.atlas.native_size),
                "pixel_to_native": self.atlas.grid.affine.tolist(),
                "section": self.atlas.section,
            }
        if self.section is not None:
            out["section"] = {
                "id": self.section.id,
                "render_size": list(self.section.render_size),
                "pixel_to_render": self.section.grid.affine.tolist(),
                "orientation": self.section.orientation.tolist(),
                "warp_key": self.section.warp_key,
            }
        return out

    @classmethod
    def from_json(cls, data: Any) -> Frame:
        """The frame :meth:`to_json` wrote."""
        size = (int(data["size"][0]), int(data["size"][1]))
        atlas = section = None
        if data.get("atlas"):
            held = data["atlas"]
            atlas = AtlasView(
                held["plane"],
                SlicePlane(
                    float(held["position_mm"]), float(held["pitch_deg"]), float(held["yaw_deg"])
                ),
                _grid(size, held["pixel_to_native"]),
                (int(held["native_size"][0]), int(held["native_size"][1])),
                held.get("section"),
            )
        if data.get("section"):
            held = data["section"]
            section = SectionView(
                str(held["id"]),
                _grid(size, held["pixel_to_render"]),
                (int(held["render_size"][0]), int(held["render_size"][1])),
                np.asarray(held["orientation"], dtype=np.float64),
                held.get("warp_key"),
            )
        origin = (int(data["origin"][0]), int(data["origin"][1]))
        return cls(size, origin, atlas, section)


def atlas_frame(slicing_plane: Plane, plane: SlicePlane, size: tuple[int, int]) -> Frame:
    """The frame of a whole native atlas plane image of *size*."""
    held = (int(size[0]), int(size[1]))
    return Frame(held, atlas=AtlasView(slicing_plane, plane, _grid(held, np.eye(3)), held))


def section_frame(section_id: str, rotation_deg: int, flip: bool, size: tuple[int, int]) -> Frame:
    """The frame of a whole oriented section render of *size*."""
    held = (int(size[0]), int(size[1]))
    return Frame(held, section=section_view(section_id, rotation_deg, flip, held, np.eye(3), held))


def frames_of(recipe: Any) -> list[Frame]:
    """The frames a picture's recipe holds (none for one without)."""
    return [Frame.from_json(item) for item in (recipe or {}).get("frames") or []]


@dataclass(frozen=True)
class Rendered:
    """A drawn image and its :class:`Frame` (``frame.size`` is the image's);
    *border_word* is how the atlas lines drawn on it are worded in a caption
    (``black, white-edged``), empty when none were drawn."""

    image: PILImage.Image
    frame: Frame
    border_word: str = ""

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    def cropped(
        self, image: PILImage.Image, box: tuple[int, int, int, int] | None = None
    ) -> Rendered:
        """*image*, cut from this one at *box* (None: the whole) and possibly
        resized, with the frame carried onto its pixels."""
        held = box or (0, 0, self.image.width, self.image.height)
        return replace(self, image=image, frame=self.frame.cropped(held, image.size))


def resized_recipe(
    recipe: dict[str, Any] | None, source: tuple[int, int], target: tuple[int, int]
) -> dict[str, Any] | None:
    """A saved picture's recipe after a door resizes the whole captioned
    image from *source* to *target*: its frames carried onto the new pixels.
    ``look`` recipes stay redrawable; any other becomes a snapshot whose next
    crop starts from the delivered image."""
    if recipe is None:
        return None
    out = dict(recipe)
    to_source = pixel_center_map(target, source)
    sx, sy = source[0] / target[0], source[1] / target[1]
    frames = []
    for frame in frames_of(recipe):
        x0, y0, x1, y1 = frame.bounds
        low = (round(x0 / sx), round(y0 / sy))
        size = (max(1, round(x1 / sx) - low[0]), max(1, round(y1 / sy) - low[1]))
        local = np.array([[1.0, 0.0, low[0]], [0.0, 1.0, low[1]], [0.0, 0.0, 1.0]])
        back = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
        frames.append(frame.resampled(back @ to_source @ local, size, low).to_json())
    if frames:
        out["frames"] = frames
    if out.get("shown"):
        out["shown"] = (np.asarray(out["shown"]) / [sx, sy]).tolist()
    if out.get("renderer") != "look":
        out["renderer"] = "transport_snapshot"
        out["args"] = {}
        out.pop("source_frames", None)
    return out


__all__ = [
    "AtlasView",
    "Frame",
    "Rendered",
    "SectionView",
    "atlas_frame",
    "frames_of",
    "resized_recipe",
    "section_frame",
    "section_view",
]
