"""Captions, fonts and the scale bar burned into pictures: a model gets a picture as a bare
attachment, so what binds it to its section rides in its pixels."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame

Font = ImageFont.FreeTypeFont | ImageFont.ImageFont
ANGLES_LABEL = " pitch {:.1f} yaw {:.1f}"
MEDIAN_ANGLES_LABEL = " at the median of the sections' cutting angles, pitch {:.1f} yaw {:.1f}"
CAPTION_PX = 14


def angles_label(angles: tuple[float, float], template: str = ANGLES_LABEL) -> str:
    """``(pitch, yaw)`` as a caption shows them; empty for the flat plane."""
    return template.format(*angles) if (angles[0] or angles[1]) else ""


def view_angles_label(angles: tuple[float, float], *, median: bool) -> str:
    """The angles of an atlas picture without a section; *median* says they are the median."""
    return MEDIAN_ANGLES_LABEL.format(*angles) if median else angles_label(angles)


@cache
def font(px: int) -> Font:
    """PIL's default font at *px* pixels, kept."""
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def caption_font() -> Font:
    """The font of the caption band."""
    return font(CAPTION_PX)


def caption(image: Image.Image, text: str, *, min_width: int = 0) -> Image.Image:
    """A copy of *image* with *text* (wrapped to fit) in a dark band below it, at least
    *min_width* wide. Never caption an image a fit measures: the band changes its pixels."""
    source = image.convert("RGB")
    width = max(source.width, int(min_width))
    face = caption_font()
    text = wrap_caption(text, face, width - 6)
    left, top, _right, bottom = ImageDraw.Draw(source).textbbox((0, 0), text, font=face)
    labelled = Image.new("RGB", (width, source.height + int(bottom - top + 6)), (0, 0, 0))
    labelled.paste(source, (0, 0))
    draw = ImageDraw.Draw(labelled)
    draw.text((3 - left, source.height + 3 - top), text, fill=(255, 255, 255), font=face)
    return labelled


def wrap_caption(text: str, face: Font, width: int) -> str:
    """*text* with every line broken to fit *width* pixels in *face*; fitting lines stay."""
    width = max(int(width), 24)

    def fits(piece: str) -> bool:
        return float(face.getlength(piece)) <= width

    out: list[str] = []
    for raw in text.split("\n"):
        if fits(raw):
            out.append(raw)
            continue
        line: str | None = None
        for word in raw.split(" "):
            candidate = word if line is None else f"{line} {word}"
            if fits(candidate):
                line = candidate
                continue
            if line is not None and line.strip():
                out.append(line.rstrip())
                line = word or None
            else:
                line = candidate.lstrip() or None
            while line is not None and not fits(line):
                cut = max((k for k in range(1, len(line) + 1) if fits(line[:k])), default=1)
                out.append(line[:cut])
                line = line[cut:] or None
        if line is not None and line.strip():
            out.append(line.rstrip())
    return "\n".join(out)


@dataclass(frozen=True)
class BarStyle:
    """The 1 mm scale bar: its offsets from the bottom left, the label's gap and font scale, the
    shortest bar drawn and its inks on a dark and a light picture."""

    left_px: int = 12
    bottom_px: int = 14
    label_gap_px: int = 6
    min_px: int = 4
    text: str = "1 mm"
    font_scale: float = 0.4
    dark_ink: tuple[int, int, int] = (235, 235, 235)
    light_ink: tuple[int, int, int] = (40, 40, 40)


BAR_STYLE = BarStyle()


@dataclass(frozen=True)
class ScaleBar:
    """Where a picture's 1 mm bar is drawn (``(x0, y0, x1, y1)``) and in what colour."""

    bar: tuple[int, int, int, int]
    color: tuple[int, int, int]

    def paint(self, image: Image.Image, frame: Frame) -> None:
        """The bar and its label drawn on *frame*'s content of *image*, in place."""
        x0, y0, x1, y1 = frame.bounds
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        window = np.ascontiguousarray(pixels[y0:y1, x0:x1])
        bx0, by0, bx1, by1 = self.bar
        cv2.rectangle(window, (bx0, by0), (bx1 - 1, by1 - 1), self.color, -1)
        cv2.putText(
            window,
            BAR_STYLE.text,
            (bx0, by0 - BAR_STYLE.label_gap_px),
            cv2.FONT_HERSHEY_SIMPLEX,
            BAR_STYLE.font_scale,
            self.color,
            1,
            cv2.LINE_AA,
        )
        pixels[y0:y1, x0:x1] = window
        image.paste(Image.fromarray(pixels, mode="RGB"))


def scale_bar(shape: tuple[int, ...], um_per_px: float, dark: bool) -> ScaleBar | None:
    """The 1 mm bar on a picture of *shape* at *um_per_px*, or None when it does not fit."""
    height, width = int(shape[0]), int(shape[1])
    length = int(round(1000.0 / float(um_per_px)))
    if length < BAR_STYLE.min_px or length > width:
        return None
    thickness = max(1, round(min(height, width) / 400))
    x0, y0 = BAR_STYLE.left_px, height - BAR_STYLE.bottom_px
    color = BAR_STYLE.dark_ink if dark else BAR_STYLE.light_ink
    return ScaleBar((x0, y0, x0 + length + 1, y0 + thickness + 1), color)
