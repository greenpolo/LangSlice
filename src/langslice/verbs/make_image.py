"""The ``make_image`` tool: a section image made from a recipe, and its picture."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.changing.images import ImageRecipe, make_section_image
from langslice.job.looking.look import show_result
from langslice.job.refusal import named_sections
from langslice.job.run import as_list, pictured, spread

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.job.run import Run


def make_image_tool(
    run: Run,
    name: str,
    sections: list[str],
    weights: dict[str, float],
    clahe_clip: float | None,
    clahe_tiles: int,
    n4: bool,
    contrast: list[float],
    gamma: float,
    invert: bool,
    delete: bool,
    cells: dict[str, float] | None = None,
    cell_kernel_um: float | None = None,
    *,
    view: bool = True,
) -> dict[str, object]:
    """Make, replace or delete a made image; return the ``make_image`` reply.

    The arguments are the declared ones as the model sent them
    (``verbs/descriptions/looking.py``); *run* is the run the tool is called in.
    The reply holds the image, the sections it was made for, its recipe (or
    ``deleted``), every section image of the stack and the pictures.
    """
    job = run.job
    ids = _section_ids(run, as_list(sections))
    try:
        exponent = _exponent(gamma)
    except (TypeError, ValueError):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "gamma is a number.") from None
    given = ImageRecipe(
        weights=dict(weights or {}),
        clahe_clip=clahe_clip,
        clahe_tiles=clahe_tiles,
        n4=bool(n4),
        contrast=as_list(contrast),
        gamma=exponent,
        invert=bool(invert),
        cells=dict(cells or {}),
        cell_kernel_um=cell_kernel_um if cells else None,
    )
    done = make_section_image(job, run.workspace, str(name), ids, given, delete=bool(delete))
    reply: dict[str, object] = {
        "status": "ok",
        "image": done.name,
        "sections": done.sections if done.stale else ids or "every section",
    }
    if done.deleted:
        reply["deleted"] = True
    else:
        reply["recipe"] = done.in_force
    reply["section_images"] = done.images
    if done.stale:
        reply["stale"] = {
            "sections": done.stale,
            "message": "the images these sections' image is made from changed while it was "
            "made; nothing was written for them. Make it again for them.",
        }
    if done.deleted or not run.shows(view):
        return reply
    made = [job.state.by_id(section) for section in done.sections]
    existing = [section for section in made if section is not None]
    spread_out: list[Section] = spread(existing, job.picture_cap)
    pictures = show_result(
        job,
        run.workspace,
        "make_image",
        "section",
        [section.id for section in spread_out],
        images=[done.name],
    )
    return pictured(reply, pictures)


def _section_ids(run: Run, named: list[str]) -> list[str] | None:
    """Return the filenames of the sections named; None when none is named."""
    if not named:
        return None
    return [section.id for section in named_sections(run.job.state, named)]


def _exponent(gamma: float | None) -> float | None:
    """Return a recipe's gamma as a number; 0 or None is none."""
    if not gamma:
        return None
    return float(gamma)
