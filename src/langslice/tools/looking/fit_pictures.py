"""The pictures of a deformable fit: its borders.

:func:`draw_fits` draws, after
:func:`langslice.tools.fitting.deformable.fit_deformable` has applied the fits,
each
fit's final atlas borders on the image it read, through the core
(:mod:`langslice.core.pictures.deformation`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import numpy as np
from PIL import Image

from langslice.core.fits import deformation
from langslice.core.fits.deformable.render import drawn_border_coverage
from langslice.core.jsonable import JsonObject
from langslice.core.pictures import deformation as pictures_deformation
from langslice.core.pictures.canvas import (
    border_words,
    resolve_border_color,
    validate_border_thickness,
)
from langslice.core.sections import images as images_
from langslice.core.stack.section import Section
from langslice.tools.fitting.deformable import (
    DeformableFit,
    Fitted,
    fit_regions,
)
from langslice.tools.fitting.deformable_rows import DeformableRow

if TYPE_CHECKING:
    from langslice.core.pictures.options import DisplayOptions
    from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)


def draw_fits(
    workspace: Workspace,
    done: DeformableFit,
    options: DisplayOptions,
) -> DeformableFit:
    """*done* with its pictures: per drawn row, the final atlas borders on the
    image the fit read (:func:`langslice.core.pictures.deformation.picture`),
    titled
    with the section, engine, smoothness and what was fitted.
    Included or ``view.regions`` borders strong, excluded ones pink. Each
    drawn row gets ``image_indexes``; a picture that fails is listed in
    ``render_failed``.
    """
    parts: list[Image.Image] = []
    indexes: dict[str, tuple[int, ...]] = {}
    failed: list[dict[str, str]] = []
    thickness = validate_border_thickness(options.border_thickness)
    style = pictures_deformation.Style(
        zoom=() if options.full_view else tuple(options.zoom),
        highlight=() if options.regions is None else options.regions.names,
        marked=(),
        outlines=options.layer,
        color=(255, 255, 0),
        thickness=thickness,
        atlas_opacity=options.atlas_opacity,
        depth=options.depth,
        long_edge=options.long_edge,
    )
    for fitted in done.fitted:
        row, fit, outcome = fitted.row, fitted.fit, fitted.outcome
        applied = row.applied
        assert applied is not None
        record = fit.grid.record
        include, exclude = fit_regions(fit)
        fit_style = replace(style, highlight=style.highlight or include, marked=exclude)
        coverage = drawn_border_coverage(
            outcome,
            workspace.atlas,
            highlight=fit_style.highlight,
            marked=fit_style.marked,
            warped=True,
            outlines=fit_style.outlines,
            depth=fit_style.depth,
            width_px=fit_style.thickness,
        )
        core, _ = resolve_border_color(
            options.border_color,
            options.border_thickness,
            rgb=np.asarray(fit.image.convert("RGB")),
            coverage=coverage,
        )
        fit_style = replace(fit_style, core=core)
        first = len(parts)
        try:
            parts.append(
                pictures_deformation.picture(
                    workspace,
                    fit.image,
                    outcome,
                    warped=True,
                    style=fit_style,
                    atlas_images=options.atlas_images,
                    title=_fit_title(fitted, include, exclude),
                    note={
                        "sections": (record.id,),
                        "mode": options.mode,
                        "deformation": fitted.folder,
                        "caption": fit_caption(
                            record,
                            fit,
                            applied.numbers,
                            include,
                            exclude,
                            border_words(core),
                        ),
                    },
                )
            )
        except Exception as exc:
            logger.warning(
                "fit_deformable picture failed for %s",
                record.id,
                exc_info=True,
            )
            del parts[first:]
            failed.append({"id": record.id, "message": str(exc)})
            continue
        indexes[row.id] = tuple(range(first, len(parts)))
    return replace(
        done,
        rows=_indexed(done.rows, indexes),
        pictures=parts,
        render_failed=failed,
    )


def _indexed(
    rows: Sequence[DeformableRow], indexes: Mapping[str, tuple[int, ...]]
) -> list[DeformableRow]:
    """Return the rows, each drawn one with its pictures' indexes."""
    out: list[DeformableRow] = []
    for row in rows:
        at = indexes.get(row.id)
        if at is None:
            out.append(row)
        else:
            out.append(replace(row, image_indexes=at))
    return out


def _fit_title(fitted: Fitted, include: Sequence[str], exclude: Sequence[str]) -> str:
    """Return a fit picture's title.

    The section, the engine and smoothness, then what was fitted against
    what, from where, by which regions.
    """
    fit, outcome = fitted.fit, fitted.outcome
    heading = (
        f"{fit.grid.record.id}  applied: {outcome.engine['name']} "
        f"smoothness {fit.choice.smoothness_um:g} um"
    )
    start = "current" if fit.previous is not None else "linear"
    detail_line = f"{fit.choice.fit_section} vs {fit.choice.fit_atlas}, start {start}"
    if include:
        detail_line += f", include {','.join(include)}"
    if exclude:
        detail_line += f", exclude {','.join(exclude)}"
    return f"{heading}\n{detail_line}"


_FIT_SECTION_WORDS = {images_.PREPROCESSED: "the preprocessed image"}


def fit_caption(
    record: Section,
    fit: deformation.Job,
    numbers: JsonObject,
    include: Sequence[str],
    exclude: Sequence[str],
    border_word: str = "",
) -> str:
    """The index caption of a deformable fit's picture: the section, the
    fit (engine, smoothness, what it read against which atlas image), the
    position, the regions drawn thick or left out, the colour the fitted
    borders are drawn in, and the fit's *numbers* (``deformation.summary``)."""
    choice = fit.choice
    read = _FIT_SECTION_WORDS.get(choice.fit_section, choice.fit_section)
    at = f", at {record.position_mm:.2f} mm"
    moved = cast("dict[str, object]", numbers.get("displacement_mm") or {})
    facts = (
        (
            f"displacement median {moved.get('median')} mm, max {moved.get('max')} mm; "
            f"fold fraction {numbers.get('fold_fraction')}"
        )
        if moved
        else ""
    )
    engine = getattr(fit.result, "engine", {}).get("name")
    return (
        f"{record.id} deformation fit ({engine} smoothness {choice.smoothness_um:g} um, "
        f"{read} against the atlas {choice.fit_atlas}){at}; the fitted atlas borders "
        + (f"({border_word}) " if border_word else "")
        + "on the image the fit read"
        + (
            f"; regions {', '.join(include)} drawn thick, the other borders faint"
            if include
            else ""
        )
        + (f"; left out (second colour): {', '.join(exclude)}" if exclude else "")
        + (f"; {facts}" if facts else "")
    )
