"""The ``set_landmarks`` tool: landmark pairs written, and their pictures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.landmarks import pair_picture
from langslice.core.refusal import RefusalCode, RefusedError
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
    """Add, update, or delete corresponding landmark pairs for a section. Does not apply a warp.

    Rules: at most 4 pairs per call with view=true; landmark_triangulation needs at least 3
    pairs in all; an atlas endpoint must lie inside the atlas outline (not on blank ground) and
    a section endpoint on the section's tissue, both read on the picture they are drawn on. The
    reply lists only the pairs this call changed, with a count of all.

    Endpoints are x,y px from whole-picture top-left (including panel offsets; no fractions). On
    a zoom, use grid numbers (whole-picture px), naming zoom or whole picture. Or give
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
      pairs: New pairs omit id; updates include id and any changed endpoint. Max 4 with
        view=true.
      delete: Pair IDs, or ["all"].
      view: Show atlas template / preprocessed crops per edited pair.
      resolution: Long edge px (0=default).
    """
    job, workspace = run.job, run.workspace
    if run.shows(view) and len(pairs) > MAX_PAIR_PICTURES:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"You sent {len(pairs)} pairs with view true, and a call draws one "
            "picture per pair for at most four. Nothing was written. Send "
            f"the same {len(pairs)} pairs again with view false (no pair "
            "pictures; the pairs are listed in the reply), or send them in "
            "calls of four or fewer.",
        )
    edited = edited_landmarks(
        job, workspace, section, cast("Sequence[dict[str, Any]]", pairs), delete
    )
    result = edited.reply()
    if not run.shows(view) or not edited.changed:
        return result

    record = job.state.by_id(edited.section)
    assert record is not None
    saved = () if record.landmarks is None else record.landmarks.pairs
    try:
        pictures = [
            pair_picture(workspace, job.state, record, pair, store=job.deformations)
            for pair in saved
            if pair.id in edited.changed
        ]
        entries = save_pictures(job, workspace, "set_landmarks", pictures, {})
        looked = Looked(pictures=[p.image for p in pictures], entries=entries)
        return pictured(result, looked)
    except (RefusedError, *IMAGE_FAILURES) as exc:
        result["render_failed"] = str(exc)
        return result
