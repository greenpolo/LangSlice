"""The sections of a stack as tensors on one grid: :class:`StackImages`.

Every section is read at one pixel size (``section.raster(um_per_px=...)``)
and padded to the largest, so a stack-wide loss is one batched expression.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from langslice.core.geometry.image import Image
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.registration import digest_now
from langslice.job.section import Section


@dataclass(frozen=True)
class _Reading:
    """``white_border`` is the border median of a white slide; ``edge_px`` the unobserved margin."""

    white_border: float = 0.5
    edge_px: int = 3


READING = _Reading()


@dataclass
class StackImages:
    """The stack's sections as tensors, each ``(n, 1, H, W)`` per section:

    ``stain`` is the image in ``[0, 1]``, tissue bright (a white slide's image
    is inverted, as the atlas's are bright in tissue); ``tissue`` the pixels a
    loss compares, soft: the caller's tissue, or with none every observed pixel
    (no tissue is cut unless the caller cuts it; ``masked`` says whether one was
    given); ``background`` the background the caller's tissue leaves in view
    (zero with none); ``valid`` 1 on the section's own pixels, 0 on the padding. With
    ``damage`` (the default) a section's marked damage and its margin (``damage_zone``), where
    the section's placement lays them, weigh 0 in ``tissue`` and ``background``, so no loss
    compares them.
    A pixel within ``edge_px`` of the image's border is unobserved, not
    background: a crop edge says nothing about where the brain ends, so an
    outline loss counts neither there. ``digests`` holds each section as read,
    which the search's registrations carry, so a write refuses a section that
    changed while the search ran. ``fit_xy`` ``(n, H, W, 2)`` is each pixel's
    fixed image grid position and ``rasters`` the image of each (``section.raster``), the
    grid a deformation is made on.
    """

    ids: list[str]
    stain: torch.Tensor
    tissue: torch.Tensor
    background: torch.Tensor
    valid: torch.Tensor
    fit_xy: torch.Tensor
    rasters: list[Image]
    um_per_px: float
    image: str = "preprocessed"
    edge_px: int = READING.edge_px
    given_tissue: Any = None
    masked: bool = False
    damage: bool = True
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
        damage: bool = True,
    ) -> StackImages:
        """Read *sections* at *um_per_px*, their image *image*, onto *device*.

        *tissue* is each section's tissue, if the caller has one: a dict
        ``{section id: mask}`` or a list in the order of *sections* (each a ``SectionMask``
        or a fixed image grid array; a section without one compares every observed pixel), a
        function ``(section, raster) -> (H, W)`` weights on the raster, or None: no
        mask, every observed pixel compared, and the default loss then reads
        the whole section (:func:`~langslice.engines.stackfit.search.default_metric`).
        *damage* False compares a section's marked damage too.
        A stack read some other way is built directly with a tensor per field.
        """
        if isinstance(tissue, list | tuple) and len(tissue) != len(sections):
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "give one tissue mask per section")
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
            y, x = np.mgrid[0:h, 0:w]
            seen = (x >= edge_px) & (x < w - edge_px) & (y >= edge_px) & (y < h - edge_px)
            soft = _tissue(section, raster, tissue, i)
            kept = _undamaged(section, raster) if damage else 1.0
            stain[i, 0, :h, :w] = gray
            if soft is None:
                tissues[i, 0, :h, :w] = seen * kept
            else:
                tissues[i, 0, :h, :w] = soft * kept
                background[i, 0, :h, :w] = ((soft < 0.5) & seen) * kept
            valid[i, 0, :h, :w] = 1.0
            xy1 = np.stack([x, y, np.ones_like(x)], axis=-1).astype(np.float64)
            to_px = 1.0 / section.spacing_mm
            to_fit = np.diag([to_px, to_px, 1.0]) @ raster.affine
            fit_xy[i, :h, :w] = (xy1 @ to_fit.T)[..., :2]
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
            masked=tissue is not None,
            damage=damage,
            digests={
                section.id: digest_now(section.reach, section.reach.records.get(section.id))
                for section in sections
            },
        )

    def at(self, sections: Sequence[Section], um_per_px: float) -> StackImages:
        """*sections* read again at *um_per_px*, from the same image, margin and device."""
        return StackImages.read(
            sections,
            um_per_px=um_per_px,
            image=self.image,
            edge_px=self.edge_px,
            device=self.stain.device,
            tissue=self.given_tissue,
            damage=self.damage,
        )


def _undamaged(section: Section, raster: Image) -> np.ndarray | float:
    """``(H, W)`` weights on *raster*: 0 on the section's marked damage and its margin where its
    placement lays them; 1.0 while nothing is marked."""
    from langslice.job.masks import SectionMask, damage_zone

    zone = damage_zone(section)
    if zone is None:
        return 1.0
    return 1.0 - SectionMask.from_array(section, zone, grid="native").on(raster)


def _tissue(section: Section, raster: Image, given: Any, at: int) -> np.ndarray | None:
    """The section's tissue on *raster*, soft, from *given* (the *at*-th section's), or None
    where *given* has none."""
    from langslice.job.masks import as_section_mask

    if given is None:
        return None
    if callable(given):
        return np.asarray(given(section, raster), dtype=np.float32)
    if isinstance(given, dict):
        own = given.get(section.id)
    elif isinstance(given, list | tuple):
        own = given[at]
    else:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "tissue is a dict {section id: mask}, a list of masks in the sections' order or a "
            f"function (section, raster) -> weights; got {type(given).__name__}",
        )
    if own is None:
        return None
    return as_section_mask(own, section).on(raster)
