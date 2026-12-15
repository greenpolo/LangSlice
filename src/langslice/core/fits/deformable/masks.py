"""Where each image counts: the masks every fit is given.

Two kinds of mask:

- FOOTPRINT masks (:func:`footprint_masks`): every fit. Section (fixed)
  mask = placed atlas footprint widened by :data:`MASK_MARGIN_MM`; atlas
  (moving) mask = the same footprint minus the excluded regions and an
  :data:`EXCLUSION_MARGIN_MM` margin around them (the damage zone). The
  damage zone is atlas-side and always applied; it never masks the section.
- An EM SORTING mask, a section mask a script passes
  (``SectionMask``): a fit given one compares only the
  pixels whose P(match) is at least :data:`EM_MATCH_THRESHOLD`
  (:class:`langslice.engines._shared.stain.StainPreparation`,
  ``section_weights``); no fit makes one by itself.

Every distance here is the adult mouse brain's; a fit multiplies the
anatomy-sized ones (the margins) by the atlas's brain scale
(``core.atlas.brain_size.brain_scale``, 1.0 for the adult CCFv3 brain), passed
in as *scale*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from langslice.core.sections.mask_shapes import grown

MASK_MARGIN_MM = 0.2
EXCLUSION_MARGIN_MM = 0.1


@dataclass(frozen=True)
class Masks:
    """A fit's masks on the working grid; *damage_zone* is what no atlas mask
    covers (the excluded regions and their margin)."""

    fixed: np.ndarray
    moving: np.ndarray
    damage_zone: np.ndarray


def footprint_masks(
    placed: np.ndarray, excluded: np.ndarray, spacing_mm: float, scale: float = 1.0
) -> Masks:
    """The footprint masks of a fit whose placed atlas labels are *placed* and
    whose excluded pixels are *excluded* (both on the working grid), the
    margins times the brain *scale*."""
    footprint = grown(placed != 0, MASK_MARGIN_MM * scale / spacing_mm) > 0
    damage_zone = grown(excluded, EXCLUSION_MARGIN_MM * scale / spacing_mm) > 0
    return Masks(fixed=footprint, moving=footprint & ~damage_zone, damage_zone=damage_zone)


EM_MATCH_THRESHOLD = 0.5
