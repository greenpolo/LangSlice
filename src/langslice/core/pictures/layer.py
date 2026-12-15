"""What is painted on a picture through its frame: the one :class:`Layer` protocol.

A picture is drawn in two stages. The section and atlas images are
rasterised together on the millimetre-true canvas
(:func:`langslice.core.pictures.canvas.physical_layers`), then cut and sized
to the content, so a zoom magnifies them. Everything else is a layer: it
paints on the picture's own pixels, in place, where the picture's
:class:`~langslice.core.pictures.frame.Frame` puts it, after the content is
sized (so lines and marks stay sharp at any zoom), and says what it drew.
The layers are the atlas borders (:class:`CasedLines`), the scale bar
(:class:`~langslice.core.pictures.captions.ScaleBar`), landmarks
(:class:`~langslice.core.geometry.landmarks.Landmarks`), a script's layers
(:class:`~langslice.core.pictures.section_layers.ScriptLayers`), damage marks
(:class:`~langslice.core.sections.damage.DamageHatch`), review boxes
(:class:`~langslice.core.pictures.review_boxes.ReviewBoxes`), acronyms
(:class:`Acronyms`) and a zoom's grid
(:class:`~langslice.core.pictures.grid.SourceFrame`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

from langslice.core.pictures.frame import Frame
from langslice.core.pictures.lines import lay_cased


class Layer(Protocol):
    """Something painted on a picture through its frame."""

    def paint(self, image: Image.Image, frame: Frame) -> Any:
        """Paint on *image* in place, on the pixels *frame* places; return
        what a reply tells of it (None: nothing)."""
        ...


def painted(image: Image.Image, frame: Frame, layers: Sequence[Layer]) -> list[Any]:
    """*layers* painted on *image* in order; what each says of itself."""
    return [layer.paint(image, frame) for layer in layers]


@dataclass(frozen=True, eq=False)
class CasedLines:
    """Atlas lines from their coverage on the frame's content (float32 in
    [0, 1], :func:`~langslice.core.pictures.lines.cased_coverage`): the
    casing, then the *core* colour, at *alpha*."""

    line: np.ndarray
    casing: np.ndarray
    core: str
    alpha: float = 1.0

    def paint(self, image: Image.Image, frame: Frame) -> None:
        if not self.line.any():
            return
        x0, y0, x1, y1 = frame.bounds
        pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        lay_cased(
            pixels[y0:y1, x0:x1], self.core, line=self.line, casing=self.casing, alpha=self.alpha
        )
        image.paste(Image.fromarray(pixels, mode="RGB"))


@dataclass(frozen=True, eq=False)
class Acronyms:
    """Each region of *labels* (the picture's size; 0 is none) named by
    *names* in *style*, with the borders where they meet when *borders*."""

    labels: np.ndarray
    names: Mapping[int, str]
    style: Any = None
    borders: bool = False

    def paint(self, image: Image.Image, frame: Frame) -> None:
        from langslice.core.pictures.acronyms import ACRONYMS, with_acronyms, with_borders

        held = image.convert("RGB")
        if self.borders:
            held = with_borders(held, self.labels)
        image.paste(with_acronyms(held, self.labels, self.names, self.style or ACRONYMS))


__all__ = ["Acronyms", "CasedLines", "Layer", "painted"]
