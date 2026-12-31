"""Where a picture's pixels are: one :class:`Frame`."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from PIL import Image as PILImage
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.affine import orientation_fractions, pixel_center_map
from langslice.core.geometry.image import Image
from langslice.core.space import Plane

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas
    from langslice.core.stack.deformable_record import DeformableRecord


def _grid(size: tuple[int, int], to_space: npt.ArrayLike) -> Image:
    """The ``(width, height)`` content grid whose affine is *to_space* (3x3)."""
    return Image.grid((int(size[1]), int(size[0])), np.asarray(to_space, dtype=np.float64))


def _apply(matrix: np.ndarray, points: npt.ArrayLike) -> np.ndarray:
    held = np.asarray(points, dtype=np.float64)
    return (
        np.concatenate([held, np.ones((*held.shape[:-1], 1))], axis=-1)
        @ np.asarray(matrix, dtype=np.float64).T
    )[..., :2]


@dataclass(frozen=True, eq=False)
class AtlasView:
    """The atlas plane a frame shows: ``grid`` (content pixel -> native plane pixel) on the plane
    ``plane`` cuts along ``slicing_plane``, whose native grid is ``native_size``; ``section`` the
    section whose own plane it is (None: no section's).
    """

    slicing_plane: Plane
    plane: SlicePlane
    grid: Image
    native_size: tuple[int, int]
    section: str | None = None

    def on(self, atlas: BrainAtlas) -> AtlasPlanes:
        """The plane of *atlas* the view shows."""
        return self.plane.on(atlas, self.slicing_plane)


@dataclass(frozen=True, eq=False)
class SectionView:
    """The section a frame shows: ``grid`` (content pixel -> pixel of the oriented render of
    ``render_size``), ``orientation`` (3x3, render fractions -> file fractions) and ``warp_key``
    (the deformation drawn, None: none).
    """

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
    to_render: npt.ArrayLike,
    render_size: tuple[int, int],
    warp_key: str | None = None,
) -> SectionView:
    """The view of a section turned *rotation_deg* and *flip*-ped, through *to_render* (3x3)."""
    return SectionView(
        section_id,
        _grid(size, to_render),
        (int(render_size[0]), int(render_size[1])),
        np.linalg.inv(orientation_fractions(rotation_deg, flip)),
        warp_key,
    )


@dataclass(frozen=True, eq=False)
class Frame:
    """Where one picture's content pixels are."""

    size: tuple[int, int]
    origin: tuple[int, int] = (0, 0)
    atlas: AtlasView | None = None
    section: SectionView | None = None

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        """``(x0, y0, x1, y1)``: the content in the picture's pixels."""
        x0, y0 = self.origin
        return (x0, y0, x0 + self.size[0], y0 + self.size[1])

    def contains(self, xy: npt.ArrayLike) -> bool:
        """Whether picture pixel *xy* lies on the content."""
        x, y = np.asarray(xy, dtype=np.float64).reshape(2)
        x0, y0, x1, y1 = self.bounds
        return bool(x0 <= x < x1 and y0 <= y < y1)

    def _local(self, xy: npt.ArrayLike) -> np.ndarray:
        return np.asarray(xy, dtype=np.float64) - np.asarray(self.origin, dtype=np.float64)

    def _atlas(self) -> AtlasView:
        if self.atlas is None:
            raise ValueError("this picture shows no atlas plane")
        return self.atlas

    def _section(self) -> SectionView:
        if self.section is None:
            raise ValueError("this picture shows no section")
        return self.section

    def to_native(self, xy: npt.ArrayLike) -> np.ndarray:
        """Picture pixels ``(..., 2)`` as native atlas plane pixels."""
        return _apply(self._atlas().grid.affine, self._local(xy))

    def from_native(self, xy: npt.ArrayLike) -> np.ndarray:
        """Native atlas plane pixels ``(..., 2)`` as picture pixels."""
        local = _apply(np.linalg.inv(self._atlas().grid.affine), xy)
        return local + np.asarray(self.origin, dtype=np.float64)

    def to_render(self, xy: npt.ArrayLike, warp: DeformableRecord | None = None) -> np.ndarray:
        """Picture pixels ``(N, 2)`` as pixels of the section's oriented render, through *warp*."""
        view = self._section()
        point = _apply(view.grid.affine, self._local(xy)).reshape(-1, 2)
        if warp is None:
            return point
        from langslice.core.geometry.warp_fields import warp_source_points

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

    def to_section(self, xy: npt.ArrayLike, warp: DeformableRecord | None = None) -> np.ndarray:
        """Picture pixels ``(N, 2)`` as fractions of the section's image file, through *warp*."""
        view = self._section()
        point = self.to_render(xy, warp)
        size = np.asarray(view.render_size, dtype=np.float64)
        return _apply(view.orientation, (point + 0.5) / size)

    def from_section(
        self, fractions: npt.ArrayLike, warp: DeformableRecord | None = None
    ) -> np.ndarray:
        """Fractions of the section's image file ``(N, 2)`` as picture pixels, through *warp*."""
        view = self._section()
        held = np.asarray(fractions, dtype=np.float64).reshape(-1, 2)
        oriented = _apply(np.linalg.inv(view.orientation), held)
        size = np.asarray(view.render_size, dtype=np.float64)
        point = oriented * size - 0.5
        if warp is not None:
            from langslice.core.geometry.warp_fields import sample_field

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
        """2x2: a native-plane step as a step on the section's render."""
        return self._section().grid.affine[:2, :2] @ np.linalg.inv(
            self._atlas().grid.affine[:2, :2]
        )

    def shown(self, role: str) -> str | None:
        """The section whose ``section`` or own ``atlas`` plane (*role*) the frame shows."""
        if role == "atlas":
            return None if self.atlas is None else self.atlas.section
        return None if self.section is None else self.section.id

    def shifted(self, dx: int, dy: int) -> Frame:
        """The frame of the same content placed *dx*, *dy* further on a larger picture."""
        return replace(self, origin=(self.origin[0] + int(dx), self.origin[1] + int(dy)))

    def resampled(
        self, to_old: npt.ArrayLike, size: tuple[int, int], origin: tuple[int, int] = (0, 0)
    ) -> Frame:
        """The frame of a new content grid of *size* at *origin* (pixel ``p`` is ``to_old @ p``)."""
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
        """The frame of *box* (content pixels), resized to *size*, pixel centres kept."""
        x0, y0, x1, y1 = box
        return self.resampled(pixel_center_map(size, (x1 - x0, y1 - y0), (x0, y0)), size)

    def native_layer(self, grid: np.ndarray, picture_size: tuple[int, int]) -> np.ndarray:
        """*grid* (a value per native plane pixel) at every pixel of a picture; zero off-plane."""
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

    def to_json(self) -> dict[str, JsonValue]:
        """The frame as plain JSON (:meth:`from_json` reads it)."""
        return FrameModel.of(self).model_dump(mode="json", exclude_unset=True)

    @classmethod
    def from_json(cls, data: object) -> Frame:
        """The frame :meth:`to_json` wrote; ``ValidationError`` for anything else."""
        return FrameModel.model_validate(data).frame()


Matrix = tuple[tuple[float, float, float], ...]


class _AtlasJson(BaseModel):
    plane: Plane
    position_mm: float
    pitch_deg: float
    yaw_deg: float
    native_size: tuple[int, int]
    pixel_to_native: Matrix
    section: str | None = None


class _SectionJson(BaseModel):
    id: str
    render_size: tuple[int, int]
    pixel_to_render: Matrix
    orientation: Matrix
    warp_key: str | None = None


class FrameModel(BaseModel):
    """A :class:`Frame` as a saved picture's recipe holds it."""

    model_config = ConfigDict(frozen=True)
    size: tuple[int, int]
    origin: tuple[int, int] = (0, 0)
    atlas: _AtlasJson | None = None
    section: _SectionJson | None = None

    @classmethod
    def of(cls, frame: Frame) -> FrameModel:
        """*frame* as JSON fields."""
        parts: dict[str, _AtlasJson | _SectionJson] = {}
        if frame.atlas is not None:
            view, plane = frame.atlas, frame.atlas.plane
            parts["atlas"] = _AtlasJson(
                plane=view.slicing_plane,
                position_mm=float(plane.position_mm),
                pitch_deg=float(plane.pitch_deg),
                yaw_deg=float(plane.yaw_deg),
                native_size=view.native_size,
                pixel_to_native=view.grid.affine.tolist(),
                section=view.section,
            )
        if frame.section is not None:
            held = frame.section
            parts["section"] = _SectionJson(
                id=held.id,
                render_size=held.render_size,
                pixel_to_render=held.grid.affine.tolist(),
                orientation=held.orientation.tolist(),
                warp_key=held.warp_key,
            )
        return cls.model_validate({"size": frame.size, "origin": frame.origin, **parts})

    def frame(self) -> Frame:
        """The :class:`Frame` these fields describe."""
        atlas = section = None
        if self.atlas is not None:
            held = self.atlas
            atlas = AtlasView(
                held.plane,
                SlicePlane(held.position_mm, held.pitch_deg, held.yaw_deg),
                _grid(self.size, held.pixel_to_native),
                held.native_size,
                held.section,
            )
        if self.section is not None:
            view = self.section
            section = SectionView(
                view.id,
                _grid(self.size, view.pixel_to_render),
                view.render_size,
                np.asarray(view.orientation, dtype=np.float64),
                view.warp_key,
            )
        return Frame(self.size, self.origin, atlas, section)


class Recipe(BaseModel):
    """What drew a saved picture: its ``renderer``, its request as ``args`` (``args.zoom`` the
    window shown), its content size ``shown``, its ``frames``, the registration a picture of a
    section was drawn under, and what of a registration it draws ``unwritten``."""

    model_config = ConfigDict(frozen=True)
    renderer: str = ""
    args: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    shown: tuple[float, float] | None = None
    frames: tuple[FrameModel, ...] = ()
    registration_context: dict[str, Any] = Field(default_factory=dict[str, Any])
    unwritten: str = ""

    def to_json(self) -> dict[str, JsonValue]:
        """The recipe as a saved picture's files hold it."""
        return self.model_dump(mode="json", exclude_unset=True)


def atlas_frame(slicing_plane: Plane, plane: SlicePlane, size: tuple[int, int]) -> Frame:
    """The frame of a whole native atlas plane image of *size*."""
    held = (int(size[0]), int(size[1]))
    return Frame(held, atlas=AtlasView(slicing_plane, plane, _grid(held, np.eye(3)), held))


def section_frame(section_id: str, rotation_deg: int, flip: bool, size: tuple[int, int]) -> Frame:
    """The frame of a whole oriented section render of *size*."""
    held = (int(size[0]), int(size[1]))
    return Frame(held, section=section_view(section_id, rotation_deg, flip, held, np.eye(3), held))


def frames_of(recipe: Recipe | None) -> list[Frame]:
    """The frames a picture's recipe holds (none for one without)."""
    return [] if recipe is None else [held.frame() for held in recipe.frames]


@dataclass(frozen=True)
class Rendered:
    """A drawn image and its :class:`Frame`; *border_word* words the atlas lines drawn on it."""

    image: PILImage.Image
    frame: Frame
    border_word: str = ""

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    def cropped(
        self, image: PILImage.Image, box: tuple[int, int, int, int] | None = None
    ) -> Rendered:
        """*image* cut at *box* (None: whole) and possibly resized, with its frame."""
        held = box or (0, 0, self.image.width, self.image.height)
        return replace(self, image=image, frame=self.frame.cropped(held, image.size))


def resized_recipe(
    recipe: Recipe | None, source: tuple[int, int], target: tuple[int, int]
) -> Recipe | None:
    """A saved picture's recipe after a door resizes the captioned image from *source* to *target*.

    A ``look`` recipe keeps its request; any other becomes a snapshot of the delivered image.
    """
    if recipe is None:
        return None
    to_source = pixel_center_map(target, source)
    sx, sy = source[0] / target[0], source[1] / target[1]
    frames: list[FrameModel] = []
    for frame in frames_of(recipe):
        x0, y0, x1, y1 = frame.bounds
        low = (round(x0 / sx), round(y0 / sy))
        size = (max(1, round(x1 / sx) - low[0]), max(1, round(y1 / sy) - low[1]))
        local = np.array([[1.0, 0.0, low[0]], [0.0, 1.0, low[1]], [0.0, 0.0, 1.0]])
        back = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
        frames.append(FrameModel.of(frame.resampled(back @ to_source @ local, size, low)))
    update: dict[str, object] = {"frames": tuple(frames)} if frames else {}
    if recipe.shown is not None:
        update["shown"] = (recipe.shown[0] / sx, recipe.shown[1] / sy)
    if recipe.renderer != "look":
        update |= {"renderer": "transport_snapshot", "args": {}}
    return recipe.model_copy(update=update)
