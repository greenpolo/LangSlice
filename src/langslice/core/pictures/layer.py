"""What is painted on a picture through its frame: the one :class:`PaintLayer` protocol."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

from langslice.core.pictures.frame import Frame
from langslice.core.pictures.lines import lay_cased


class PaintLayer(Protocol):
    """Something painted on a picture through its frame."""

    def paint(self, image: Image.Image, frame: Frame) -> Any:
        """Paint on *image* in place on the pixels *frame* places; return the reply's notes."""
        ...


def painted(image: Image.Image, frame: Frame, layers: Sequence[PaintLayer]) -> list[Any]:
    """*layers* painted on *image* in order; what each says of itself."""
    return [layer.paint(image, frame) for layer in layers]


@dataclass(frozen=True, eq=False)
class CasedLines:
    """Atlas lines from their coverage on the frame's content: casing, then *core*, at *alpha*."""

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
    """Each region of *labels* named by *names* in *style*, with the borders when *borders*."""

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


__all__ = ["Acronyms", "CasedLines", "PaintLayer", "painted"]
