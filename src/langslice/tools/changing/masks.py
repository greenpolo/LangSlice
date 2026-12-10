"""The ``make_mask`` verb: the sections' named section-side masks.

A mask is a weight image on the section's fit grid
(:mod:`langslice.core.sections.masks`) of one of two kinds, both the
three-class EM sorting of the tissue: ``em`` (made here, at the section's
current registration) and ``fit`` (copied from the deformation the section
holds, which saved the sorting its fit made). A fit takes a mask by its name
(``fireants_syn``, ``elastix_affine`` and the engines of tool plugins). Nothing
else makes a mask: no threshold and no drawn region; the damage marks are the
atlas side and never mask the section.

:func:`make_mask` writes ``Section.masks`` of each section named (one undo
step for the call) and the weights under the job folder
(``sections/<stem>/masks/<name>.npz``, never deleted: undo hides the state
reference). :func:`read` and :func:`section_weights` are what the fits and the
pictures read through. The tool's function (``make_mask_tool``) adds one row
per section and the picture of the masks made.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from langslice.core.refusal import RefusalCode, Refused

if TYPE_CHECKING:
    from langslice.core.sections.masks import MaskView
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.job.job import Job

NO_MASK = "none"


def read(job: Job, section: Section, name: str) -> MaskView:
    """The mask *name* of *section* with its weights (``NOT_FOUND`` when it
    has none by that name);
    :attr:`~langslice.core.sections.masks.MaskView.stale`
    says whether the section changed since."""
    from langslice.core.sections.masks import read_mask

    try:
        return read_mask(job.layout.folder, job.state, section, name)
    except KeyError as exc:
        raise Refused(
            RefusalCode.NOT_FOUND,
            message=f"{section.id} has no mask {name!r}"
            + job.spec.tools_on.say(
                "make_mask", "; make it with make_mask", "; status lists each section's masks"
            )
            + ".",
            masks=sorted(section.masks),
        ) from exc
    except ValueError as exc:
        raise Refused(RefusalCode.FIT_FAILED, message=str(exc)) from exc


def stale_mask(job: Job, section_id: str, name: str) -> str:
    """Return the ``STALE_INPUT`` message, worded for the job.

    Parameters
    ----------
    job
        The job (its disabled tools).
    section_id
        The section's filename.
    name
        The mask's name.

    Returns
    -------
    str
        What the refusal says.
    """
    again = job.spec.tools_on.say(
        "make_mask", "; make it again with make_mask", ", so it no longer fits the section"
    )
    return f"{section_id}'s mask {name!r} was made before the section changed{again}."


def section_weights(job: Job, section: Section, name: str) -> np.ndarray | None:
    """The weights the fit *name* names reads on *section*, a float array on
    its
    fit grid; None for ``"none"``. Refused: ``NOT_FOUND``, ``STALE_INPUT``
    (the section changed since the mask was made)."""
    from langslice.core.sections.masks import section_weights as weights_of

    label = str(name or NO_MASK).strip()
    if label == NO_MASK:
        return None
    view = read(job, section, label)
    if view.stale:
        raise Refused(
            RefusalCode.STALE_INPUT,
            message=stale_mask(job, section.id, label),
        )
    return weights_of(view)


def made_earlier(state: Stack, section: Section, name: str) -> bool:
    """Whether the mask *name* of *section* was made at an earlier registration
    (information for the reply and ``status``, never a refusal)."""
    from langslice.core.sections.masks import made_earlier as earlier

    entry = section.masks.get(name)
    return entry is not None and earlier(state, section, entry)
