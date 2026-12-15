"""The window's pictures of a section alone and of the atlas, from the core's renders.

A section's thumbnail is its raw channels, oriented. The 3D view's cut-out is
a thumbnail in one of two tones cut to its tissue (:func:`cut_out`): ``calm``,
the main stain (:func:`main_channel`) as a cool grey on the dark stage, and
``paper``, a brightfield section in its own colours balanced to the paper or a
darkfield one as ink on paper. Both cut the tissue out of the scanner's floor
(:func:`langslice.core.sections.tissue.tissue_mask`) and compress its brightest
spots with one :class:`ToneCurve`. The window shows a section as its file holds
it, not the ``preprocessed`` image the fits read, whose contrast enhancement
makes a scanner's tile mosaic stand out. Read-only like every drawing of the
window.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from langslice.core.pictures.look import atlas_image
from langslice.core.pictures.options import MAX_OVERLAY_CHANNELS
from langslice.core.sections.images import raw_names
from langslice.core.sections.renders import render_slice
from langslice.core.sections.tissue import (
    SLIDE,
    is_brightfield,
    stain_of,
    tissue_alpha,
    tissue_mask,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from langslice.core.stack.record_store import RecordStore
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

NUCLEAR = re.compile(r"dapi|hoechst|nuc|nissl|draq|topro", re.IGNORECASE)
Rgb = tuple[int, int, int]
GREY_MAX = 255.0
ALPHA_MAX = 255
SMOOTHSTEP_CUBIC = 3.0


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
class ToneCurve:
    """How a stain's signal becomes a brightness from 0 to 1.

    The signal is stretched between its *low_percentile* and
    *high_percentile* over the tissue (the pixels whose weight is over
    *inside_weight*), at least *min_span* grey levels apart. A soft knee
    compresses the brightest spots instead of clipping them: the stretched
    value ``v`` becomes ``shoulder * v / (1 + knee * v)``, clipped to 1 and
    raised to *gamma*.
    """

    low_percentile: float = 4.0
    high_percentile: float = 99.0
    inside_weight: float = 0.5
    min_span: float = 1.0
    shoulder: float = 1.35
    knee: float = 0.35
    gamma: float = 0.95


@dataclass(frozen=True)
class BorderInk:
    """The atlas borders as a soft layer of one colour: a border pixel takes
    *colour* at *strength* times how much of it the line covers, full from
    *full_coverage*; a small picture's lines are fainter, the strength scaled
    by ``min(1, small_floor + long side / full_size_px)``."""

    colour: Rgb
    strength: float
    full_coverage: float = 0.43
    small_floor: float = 0.45
    full_size_px: float = 1600.0


@dataclass(frozen=True)
class Stage:
    """The dark look: the window's stage *ground*, the tissue's cool *tint* at
    full brightness, and the borders' ink."""

    ground: Rgb = (18, 18, 19)
    tint: Rgb = (206, 210, 232)
    ink: BorderInk = BorderInk((232, 234, 250), 0.55)


@dataclass(frozen=True)
class Page:
    """The light look: the paper *ground*, a darkfield stain's *ink* laid at
    *ink_strength*, and the borders' ink. A brightfield pixel whose darkness
    under the slide's white is under *stain_floor* is bare slide, drawn as
    paper; the stain comes in over *stain_knee* more, so a slide's faint tint
    and its tiles' shading go."""

    ground: Rgb = (251, 250, 247)
    ink: Rgb = (38, 40, 58)
    ink_strength: float = 0.88
    lines: BorderInk = BorderInk((44, 52, 120), 0.7)
    stain_floor: float = 0.03
    stain_knee: float = 0.12


@dataclass(frozen=True)
class EdgeFill:
    """How a cut-out's edge is made: the tissue is where the weight is at
    least *tissue_weight*, trimmed by *trim_px* (the mask is grown past the
    tissue over pixels dim enough to show as a dark rim) and softened by a
    Gaussian of *soft_px* into the alpha. Every pixel not *trim_px* deep takes
    the colour of the nearest one that is, blurred by *fill_blur_px*, so a
    linearly filtered texture pulls no ground colour into the edge."""

    tissue_weight: float = 0.5
    trim_px: float = 8.0
    soft_px: float = 1.2
    fill_blur_px: float = 3.0


TONE = ToneCurve()
STAGE = Stage()
PAGE = Page()
EDGE = EdgeFill()


def raw_channels(opened: Opened, section: Section) -> tuple[str, ...]:
    """The section's raw channels, at most as many as are drawn together."""
    return tuple(raw_names(opened.workspace, section.id)[:MAX_OVERLAY_CHANNELS])


def main_channel(names: list[str]) -> str:
    """The channel a fluorescent section is drawn from in one tone: one named
    for a nuclear or Nissl stain, else an RGB file's ``blue``, else the first."""
    for name in names:
        if NUCLEAR.search(name):
            return name
    return "blue" if "blue" in names else names[0]


def render_channels(
    opened: Opened, section: Section, edge: int, channels: tuple[str, ...]
) -> Image.Image:
    """The section alone, oriented, at *edge* (at most its working copy's):
    several raw channels in their colours, one in grey."""
    look: dict[str, object] = {"overlay": list(channels)}
    if len(channels) == 1:
        look = {"image": channels[0]}
    return render_slice(opened.workspace, section, long_edge=edge, look=look)


def draw_thumb(opened: Opened, section: Section, edge: int) -> Image.Image:
    """The section alone, oriented, from its raw channels."""
    return render_channels(opened, section, edge, raw_channels(opened, section))


def draw_atlas(opened: Opened, state: Stack, position_mm: float, edge: int) -> Image.Image:
    """The atlas template at *position_mm*, at the stack's view angles."""
    return atlas_image(opened.workspace, state, position_mm, edge)


def draw_cutout(opened: Opened, section: Section, edge: int, *, paper: bool) -> Image.Image:
    """The section's thumbnail in the calm or *paper* tone, cut to its tissue."""
    channel = (main_channel(raw_names(opened.workspace, section.id)),)
    if not paper:
        source = render_channels(opened, section, edge, channel)
        return cut_out(calm(source), tissue_alpha(source))
    source = draw_thumb(opened, section, edge)
    brightfield = is_brightfield(source)
    if not brightfield:
        source = render_channels(opened, section, edge, channel)
    return cut_out(on_paper(source, brightfield=brightfield), tissue_alpha(source))


def tone(signal: npt.NDArray[np.float32], weight: npt.NDArray[np.float32]) -> np.ndarray:
    """A stain's signal (0 to 255) as a brightness, 0 to 1, by :data:`TONE`
    over the tissue's *weight*."""
    inside = signal[weight > TONE.inside_weight]
    low = float(np.percentile(inside, TONE.low_percentile)) if inside.size else 0.0
    high = float(np.percentile(inside, TONE.high_percentile)) if inside.size else GREY_MAX
    stretched = np.clip((signal - low) / max(TONE.min_span, high - low), 0, None)
    kneed = TONE.shoulder * stretched / (1 + TONE.knee * stretched)
    return (np.clip(kneed, 0, 1) ** TONE.gamma).astype(np.float32)


def calm(section: Image.Image) -> Image.Image:
    """One channel's picture as the tissue tinted on the dark stage."""
    stain = stain_of(section)
    weight = tissue_mask(stain.signal, scanned=stain.scanned)
    ground = np.array(STAGE.ground, np.float32)
    tissue = tone(stain.signal, weight)[..., None] * np.array(STAGE.tint, np.float32)
    cover = weight[..., None]
    rgb = np.maximum(tissue * cover + ground * (1 - cover), ground)
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


def on_paper(section: Image.Image, *, brightfield: bool) -> Image.Image:
    """The tissue on the paper ground: a *brightfield* section in its own
    colours, else its one channel as ink."""
    rgb = np.asarray(section.convert("RGB")).astype(np.float32)
    ground = cast("npt.NDArray[np.bool_]", np.max(rgb, axis=2) <= SLIDE.unscanned_level)
    paper_rgb = np.array(PAGE.ground, np.float32)
    if brightfield:
        stain = stain_of(section)
        balanced = stain.balanced if stain.balanced is not None else rgb / GREY_MAX
        ramp = np.clip((stain.signal / GREY_MAX - PAGE.stain_floor) / PAGE.stain_knee, 0, 1)
        strength = (ramp * ramp * (SMOOTHSTEP_CUBIC - 2 * ramp))[..., None]
        tissue = paper_rgb * (1 - strength) + balanced * paper_rgb * strength
        mask = (~ground).astype(np.float32)
    else:
        grey = np.asarray(section.convert("L")).astype(np.float32)
        mask = tissue_mask(grey)
        ink = (PAGE.ink_strength * tone(grey, mask))[..., None]
        tissue = paper_rgb * (1 - ink) + np.array(PAGE.ink, np.float32) * ink
    weight = mask[..., None]
    cut = (tissue * weight + paper_rgb * (1 - weight)).astype(np.float32)
    return Image.fromarray(np.clip(cut, 0, 255).astype(np.uint8), "RGB")


def cut_out(painted: Image.Image, weight: npt.NDArray[np.float32]) -> Image.Image:
    """RGBA: *painted* cut to the tissue of *weight* (0 to 1, same grid) by
    :data:`EDGE`, the ground's colour replaced by the nearest tissue's."""
    rgb = np.asarray(painted.convert("RGB"))
    tissue = weight >= EDGE.tissue_weight
    depth = np.asarray(distance_transform_edt(tissue), dtype=np.float32)
    solid = depth >= EDGE.trim_px
    if not solid.any():
        solid = tissue
    if solid.any():
        nearest = distance_transform_edt(~solid, return_distances=False, return_indices=True)
        rows, columns = np.asarray(nearest, dtype=np.intp)
        blurred = cv2.GaussianBlur(rgb[rows, columns], (0, 0), EDGE.fill_blur_px)
        rgb = np.where(solid[..., None], rgb, blurred)
    alpha = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), EDGE.soft_px)
    coverage = np.rint(np.clip(alpha, 0, 1) * ALPHA_MAX).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, coverage]), "RGBA")
