"""The ``make_image`` tool: a section image made from a recipe, and its picture."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections import images
from langslice.core.sections.cells import DENSITY
from langslice.job.changing.images import ImageRecipe, make_section_image
from langslice.job.looking.look import show_result
from langslice.job.refusal import named_sections
from langslice.job.run import Run, as_list, pictured, spread

if TYPE_CHECKING:
    from langslice.core.stack.section import SectionRecord


def make_image(
    run: Run,
    name: str,
    sections: Sequence[str] = (),
    weights: Mapping[str, float] | None = None,
    cells: Mapping[str, float] | None = None,
    cell_kernel_um: float = DENSITY.blur_um,
    clahe_clip: float | None = None,
    clahe_tiles: int = images.DEFAULT_CLAHE_TILES,
    n4: bool = False,
    contrast: Sequence[float] = (),
    gamma: float = 0.0,
    invert: bool = False,
    delete: bool = False,
    view: bool = True,
    resolution: int = 0,
) -> dict[str, object]:
    """Make, replace, or delete a named grayscale section image (from images or cell maps).

    Order: N4, CLAHE, weighted blend (mid-gray mean), contrast, gamma, invert; a fit reads the
    exact image look draws. With cells, rasterizes Gaussian cell density instead of section
    images.

    Args:
      name: Name (not a raw channel; replaces existing).
      sections: Filenames (empty=all; can remake subset).
      weights: {image: weight}; empty=raw channels by tissue coverage.
      cells: {cell_channel: weight} instead of weights (no n4).
      cell_kernel_um: Cell Gaussian sigma in um (2-1000).
      clahe_clip: 0 (off) to 40; null=4 for images, 0 for cells.
      clahe_tiles: Tiles/side (1-32).
      n4: N4 illumination correction.
      contrast: [low, high] fractions (0-1) stretched to full range.
      gamma: 0.1-10 (<1 brightens, >1 darkens; 0 or 1=linear).
      invert: Invert brightness.
      delete: Remove image (ignores other args; "preprocessed" refused).
      view: Return previews (all sections).
      resolution: Long edge px (0=default).

    Returns: The image, the sections it was made for, its recipe (or ``deleted``), every section
      image of the stack and the pictures.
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
    spread_out: list[SectionRecord] = spread(existing, job.picture_cap)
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
    if not named:
        return None
    return [section.id for section in named_sections(run.job.state, named)]


def _exponent(gamma: float | None) -> float | None:
    if not gamma:
        return None
    return float(gamma)
