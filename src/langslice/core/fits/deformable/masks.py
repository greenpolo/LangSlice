"""The margins of the masks a deformable fit is given.

The section's (fixed) mask is the placed atlas footprint widened by
:data:`MASK_MARGIN_MM`; the atlas's (moving) mask is the same footprint minus
the excluded regions and an :data:`EXCLUSION_MARGIN_MM` margin around them (the
damage zone). The damage zone is atlas-side and always applied; it never masks
the section. A section mask a script passes (``SectionMask``) is applied by
:class:`langslice.engines._shared.stain.StainPreparation`; no fit makes one by
itself.

Both distances are the adult mouse brain's; a fit multiplies them by the
atlas's brain scale (``core.atlas.brain_size.brain_scale``, 1.0 for the adult
CCFv3 brain).
"""

from __future__ import annotations

MASK_MARGIN_MM = 0.2
EXCLUSION_MARGIN_MM = 0.1
