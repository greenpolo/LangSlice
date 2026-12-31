"""The ``set_landmarks`` tool: landmark pairs written, and their pictures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.landmarks import pair_picture
from langslice.core.pictures.requests import DEFAULT_EDGE_PX
from langslice.core.refusal import RefusedError
from langslice.job.landmarks import MAX_PAIR_PICTURES
from langslice.job.landmarks import set_landmarks as edited_landmarks
from langslice.job.looking.look import Looked, save_pictures
from langslice.job.run import Run, pictured
from langslice.verbs.arguments import LandmarkPair


def set_landmarks(
    run: Run,
    section: str,
    pairs: Sequence[LandmarkPair] = (),
    delete: Sequence[str] = (),
    view: bool = True,
    resolution: int = 0,
) -> dict[str, Any]:
    """Set a section's corresponding landmark pairs: *pairs* is its whole list and replaces the
    pairs it had. Does not apply a warp.

    Rules: at most 4 pairs with view=true; landmark_triangulation needs at least 3 pairs; an
    atlas endpoint must lie inside the atlas outline (not on blank ground) and a section
    endpoint on the section's tissue, both read on the picture they are drawn on. The pairs
    take the ids L1, L2, ... in list order, and the reply lists them all.

    Endpoints are x,y px from the named picture's top-left (including panel offsets; no
    fractions), a zoom's in its own pixels. Or give
    coordinates instead of a picture: a section endpoint {"file_px": [x, y]} (image file
    pixels), an atlas endpoint {"atlas_um": [x, y, z]} (projected onto the section's plane; the
    reply gives off_plane_um). Warped overlay points map back to the section. Refuses
    gutter/out-of-image/off-atlas points (off-atlas refusal gives nearest valid point).
    Atlas-only pictures require look(mode="atlas", sections=[section]). Plane changes flag atlas
    endpoints stale. Equal endpoints on an overlay anchor tissue in place. Omit both pairs and
    delete to list current pairs without writing. One write; run landmark_triangulation to
    apply.

    Args:
      section: Filename.
      pairs: Every pair of the section, each its atlas and section endpoints. Max 4 with
        view=true.
      delete: ["all"] to clear the pairs.
      view: Show atlas template / preprocessed crops per edited pair.
      resolution: Long edge px (0=default).
    """
    job, workspace = run.job, run.workspace
    if view and len(pairs) > MAX_PAIR_PICTURES:
        raise RefusedError(
            f"You sent {len(pairs)} pairs with view true, and a call draws one "
            "picture per pair for at most four. Nothing was written. Send "
            f"the same {len(pairs)} pairs again with view false (no pair "
            "pictures; the pairs are listed in the reply).",
        )
    edited = edited_landmarks(
        job, workspace, section, cast("Sequence[dict[str, Any]]", pairs), delete
    )
    result = edited.reply()
    if not view or not edited.changed:
        return result

    record = job.state.by_id(edited.section)
    assert record is not None
    saved = () if record.landmarks is None else record.landmarks.pairs
    try:
        pictures = [
            pair_picture(
                workspace,
                job.state,
                record,
                pair,
                store=job.deformations,
                long_edge=resolution or DEFAULT_EDGE_PX,
            )
            for pair in saved
            if pair.id in edited.changed
        ]
        entries = save_pictures(job, "set_landmarks", pictures, {})
        looked = Looked(pictures=[p.image for p in pictures], entries=entries)
        return pictured(result, looked)
    except (RefusedError, *IMAGE_FAILURES) as exc:
        result["render_failed"] = str(exc)
        return result
