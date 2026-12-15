"""What a long operation's result depends on, per section: checked before it applies.

A fit or an export computes outside the job's write
lock, from the state it read, so a running agent and CLI calls keep working
meanwhile. Before it applies, under the lock and after the job has reloaded
what others wrote (:meth:`langslice.job.job.Job.writing`), it compares
each section's :func:`section_inputs` with the value it computed from: an
unchanged section is applied, a changed one is refused as that section's
row (``STALE_INPUT``) and the others still apply.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections.images import images_digest
from langslice.core.stack.record_store import linear_key
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack


def section_inputs(
    state: Stack,
    record: Section,
    *,
    deformation: bool = False,
) -> str:
    """A digest of what a fit of *record* reads: its linear placement
    (position, plane, cutting angles, flip, rotation, transform), its made
    images (``{name: digest}``: remaking one makes the section stale), its
    damage (the marked regions, which the native fits leave out), and with
    *deformation* its applied deformation
    (a fit on top of it)."""
    held: dict[str, Any] = {
        "linear": linear_key(state, record),
        "images": images_digest(record),
        "damage": {"regions": list(record.damaged_regions)},
    }
    if deformation:
        held["deformation"] = record.deformation_key
    text = json.dumps(held, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def stale_refusal() -> RefusedError:
    """Return the refusal of a section whose inputs changed meanwhile.

    Returns
    -------
    RefusedError
        ``STALE_INPUT``, saying to run the fit again.
    """
    return RefusedError(
        RefusalCode.STALE_INPUT,
        "This section's placement, images or deformation changed while the "
        "fit ran; nothing was written for it. Run the fit again.",
    )
