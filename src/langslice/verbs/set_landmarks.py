"""The ``set_landmarks`` tool: landmark pairs written, and their pictures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.landmarks import pair_picture
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.landmarks import MAX_PAIR_PICTURES, set_landmarks
from langslice.job.looking.look import Looked, save_pictures
from langslice.job.run import Run, pictured

if TYPE_CHECKING:
    pass


def set_landmarks_tool(
    run: Run,
    section: str,
    pairs: list[dict[str, Any]],
    delete: list[str],
    *,
    view: bool = True,
) -> dict[str, Any]:
    """Run the ``set_landmarks`` tool: write the pairs, answer, picture.

    Parameters
    ----------
    run
        The run the tool is called in.
    section, pairs, delete, view
        The declared arguments as the model sent them
        (``verbs/descriptions/landmarks.py``).

    Returns
    -------
    dict
        The reply (:meth:`LandmarksEdited.reply`), with its pictures.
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
    edited = set_landmarks(job, workspace, section, pairs, delete)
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
