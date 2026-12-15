"""The margins of the masks the native fits leave out.

:data:`MASK_MARGIN_MM` widens the placed atlas footprint into the region a
native fit compares; :data:`EXCLUSION_MARGIN_MM` widens a section's marked
damage regions into the damage zone those fits leave out of the atlas side.
The stain-fit preparation's masks are the preprocessing step
:class:`langslice.engines._shared.stain.FootprintMasks`, with margins of its
own.

Every distance here is the adult mouse brain's; a fit multiplies them by the
atlas's brain scale (``core.atlas.brain_size.brain_scale``, 1.0 for the adult
CCFv3 brain).
"""

from __future__ import annotations

MASK_MARGIN_MM = 0.2
EXCLUSION_MARGIN_MM = 0.1
