"""The window's pictures of a section alone and of the atlas, from the core's renders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from PIL import Image

from langslice.core.pictures.look import atlas_image
from langslice.core.pictures.options import MAX_OVERLAY_CHANNELS
from langslice.core.sections.channels import colour_page
from langslice.core.sections.images import raw_names
from langslice.core.sections.renders import render_slice

if TYPE_CHECKING:
    from langslice.core.stack.record_store import RecordStore
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

Rgb = tuple[int, int, int]


class Opened(Protocol):
    """A job read for drawing: its workspace and its deformation records."""

    @property
    def workspace(self) -> Workspace:
        """Hold the job's images, atlas and caches."""
        ...

    @property
    def store(self) -> RecordStore:
        """Hold the sections' deformation records."""
        ...


@dataclass(frozen=True)
class BorderInk:
    """The atlas borders as a soft layer of one colour: a border pixel takes *colour* at *strength*
    times how much of it the line covers, full from *full_coverage*; a small picture's lines are
    fainter, the strength scaled by ``min(1, small_floor + long side / full_size_px)``."""

    colour: Rgb
    strength: float
    full_coverage: float = 0.43
    small_floor: float = 0.45
    full_size_px: float = 1600.0


@dataclass(frozen=True)
class Stage:
    """The dark look: the stage *ground* and the borders' ink."""

    ground: Rgb = (18, 18, 19)
    ink: BorderInk = BorderInk((232, 234, 250), 0.55)


@dataclass(frozen=True)
class Page:
    """The light look: the paper *ground* and the borders' ink."""

    ground: Rgb = (251, 250, 247)
    lines: BorderInk = BorderInk((44, 52, 120), 0.7)


@dataclass(frozen=True)
class SlideGround:
    """How the window tells a bright slide from a dark one, to pick ink that shows on it: the
    ground is the median of the picture's outermost *rim_px* pixels, bright when its grey (0 to
    255) is over *bright_median*."""

    rim_px: int = 3
    bright_median: float = 140.0


STAGE = Stage()
PAGE = Page()
SLIDE = SlideGround()


def raw_channels(opened: Opened, section: SectionRecord) -> tuple[str, ...]:
    """The section's raw channels, at most as many as are drawn together."""
    return tuple(raw_names(opened.workspace, section.id)[:MAX_OVERLAY_CHANNELS])


def render_channels(
    opened: Opened, section: SectionRecord, edge: int, channels: tuple[str, ...]
) -> Image.Image:
    """The section alone, oriented, at *edge*: raw channels in their colours, one in grey, a
    colour file's red, green and blue as the file's own colours."""
    look: dict[str, object] = {"overlay": list(channels)}
    if len(channels) == 1:
        look = {"image": channels[0]}
    elif colour_page(opened.workspace, section.id, channels):
        look = {"file": True}
    return render_slice(opened.workspace, section, long_edge=edge, look=look)


def draw_thumb(opened: Opened, section: SectionRecord, edge: int) -> Image.Image:
    """The section alone, oriented, from its raw channels."""
    return render_channels(opened, section, edge, raw_channels(opened, section))


def draw_atlas(opened: Opened, state: Stack, position_mm: float, edge: int) -> Image.Image:
    """The atlas template at *position_mm*, at the stack's view angles."""
    return atlas_image(opened.workspace, state, position_mm, edge)
