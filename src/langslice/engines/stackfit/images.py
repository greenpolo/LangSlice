"""The sections of a stack as tensors on one grid: :class:`StackImages`.

Every section is read at one pixel size (``section.raster(um_per_px=...)``)
and padded to the largest, so a stack-wide loss is one batched expression.
Per section, ``(n, 1, H, W)``:

- ``stain``: the section image in ``[0, 1]``, tissue bright (a white slide's
  image is inverted, as the atlas's images are bright in tissue);
- ``tissue``: the tissue, soft: the caller's (*tissue*: a ``SectionMask``
  or a fit-grid array per section, or a function of the section and its
  raster) or LangSlice's tissue cut (``section.tissue_mask``);
- ``background``: background the image shows. A pixel within ``edge_px`` of
  the image's border is unobserved, not background: a crop edge, or a cut
  medial edge, says nothing about where the brain ends, so an outline loss
  counts neither tissue nor background there;
- ``valid``: 1 on the section's own pixels, 0 on the padding.

``digests`` holds each section as it was read, which the search's proposals
carry, so a write refuses a section that changed while the search ran.

``fit_xy`` ``(n, H, W, 2)`` is each pixel's fit-grid position, what a
section's in-plane map (:class:`~langslice.engines.stackfit.model.StackPlacement`)
starts from, and ``rasters`` the :class:`SectionRaster` of each, the grid a
deformation is proposed on.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from langslice.library.proposal import digest_now
from langslice.library.section import Section, SectionRaster


@dataclass(frozen=True)
class _Reading:
    """``white_border`` is the border median over which a slide is white
    (brightfield); ``edge_px`` the default unobserved margin."""

    white_border: float = 0.5
    edge_px: int = 3


READING = _Reading()


@dataclass
class StackImages:
    """The stack's sections as tensors (module text)."""

    ids: list[str]
    stain: torch.Tensor
    tissue: torch.Tensor
    background: torch.Tensor
    valid: torch.Tensor
    fit_xy: torch.Tensor
    rasters: list[SectionRaster]
    um_per_px: float
    image: str = "preprocessed"
    edge_px: int = READING.edge_px
    given_tissue: Any = None
    digests: dict[str, str] = field(default_factory=dict[str, str])

    @classmethod
    def read(
        cls,
        sections: Sequence[Section],
        *,
        um_per_px: float,
        image: str = "preprocessed",
        edge_px: int = READING.edge_px,
        device: Any = "cpu",
        tissue: Any = None,
    ) -> StackImages:
        """Read *sections* at *um_per_px*, their image *image*, onto *device*.

        *tissue* is each section's tissue: a dict ``{section id: mask}``
        (a ``SectionMask`` or a fit-grid array; a section without an entry
        gets LangSlice's cut), a function ``(section, raster) -> (H, W)``
        weights on the raster, or None for LangSlice's cut. A stack read some
        other way is built directly: every field is a tensor of the shapes
        above."""
        rasters = [section.raster(image, um_per_px=um_per_px) for section in sections]
        height = max(int(r.array.shape[0]) for r in rasters)
        width = max(int(r.array.shape[1]) for r in rasters)
        n = len(rasters)
        stain = np.zeros((n, 1, height, width), np.float32)
        tissues = np.zeros_like(stain)
        background = np.zeros_like(stain)
        valid = np.zeros_like(stain)
        fit_xy = np.zeros((n, height, width, 2), np.float32)
        for i, (section, raster) in enumerate(zip(sections, rasters, strict=True)):
            h, w = int(raster.array.shape[0]), int(raster.array.shape[1])
            gray = raster.array.astype(np.float32).mean(axis=-1) / 255.0
            border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
            if float(np.median(border)) > READING.white_border:
                gray = 1.0 - gray
            soft = _tissue(section, raster, image, tissue)
            y, x = np.mgrid[0:h, 0:w]
            seen = (x >= edge_px) & (x < w - edge_px) & (y >= edge_px) & (y < h - edge_px)
            stain[i, 0, :h, :w] = gray
            tissues[i, 0, :h, :w] = soft
            background[i, 0, :h, :w] = (soft < 0.5) & seen
            valid[i, 0, :h, :w] = 1.0
            xy1 = np.stack([x, y, np.ones_like(x)], axis=-1).astype(np.float64)
            fit_xy[i, :h, :w] = (xy1 @ raster.to_fit.T)[..., :2]
        return cls(
            ids=[section.id for section in sections],
            stain=torch.as_tensor(stain, device=device),
            tissue=torch.as_tensor(tissues, device=device),
            background=torch.as_tensor(background, device=device),
            valid=torch.as_tensor(valid, device=device),
            fit_xy=torch.as_tensor(fit_xy, device=device),
            rasters=rasters,
            um_per_px=float(um_per_px),
            image=image,
            edge_px=edge_px,
            given_tissue=tissue,
            digests={
                section.id: digest_now(section.reach, section.reach.records.get(section.id))
                for section in sections
            },
        )

    def at(self, sections: Sequence[Section], um_per_px: float) -> StackImages:
        """*sections* (the ones these images were read from) read again at
        *um_per_px*, from the same image with the same margin, on the same
        device."""
        return StackImages.read(
            sections,
            um_per_px=um_per_px,
            image=self.image,
            edge_px=self.edge_px,
            device=self.stain.device,
            tissue=self.given_tissue,
        )


def _tissue(section: Section, raster: SectionRaster, image: str, given: Any) -> np.ndarray:
    """The section's tissue on *raster*, soft: from *given* (as
    :meth:`StackImages.read` takes it) or LangSlice's tissue cut."""
    from langslice.library.masks import as_section_mask

    if callable(given):
        return np.asarray(given(section, raster), dtype=np.float32)
    own = given.get(section.id) if isinstance(given, dict) else None
    if own is None:
        return np.asarray(section.tissue_mask(image=image, grid=raster, soft=True), np.float32)
    return as_section_mask(own, section).on(raster)
