"""Three sections cut from the Allen slab at known positions: the job the library tests open."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from tests.allen_slab import SMOOTH_FIELD, AllenSlab, plane_of, render_section

SECTION_SHRINK = 0.6
PIXEL_SIZE_UM = 25.0 / SECTION_SHRINK
POSITIONS = {"s0.png": 0.6, "s1.png": 1.0, "s2.png": 1.4}
TRUE_PLACEMENT = np.array([[5 / 6, 0.0, 3.0 + 1 / 12], [0.0, 5 / 6, 1 / 12]])
"""The map from a slab job section's fixed image grid pixels to native atlas pixels
under no field: the section drawn at 25 um, shrunk by 0.6 and put on the
atlas plane at half scale three pixels across."""


def written_lines(job: Any) -> list[tuple[str, dict[str, Any]]]:
    """The history lines the job's writes appended, as ``(section folder,
    line)``: the opening lines (write 0) and the ``host`` lines are left out."""
    lines: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(Path(job.folder, "sections").glob("*/history.jsonl")):
        for text in path.read_text(encoding="utf-8").splitlines():
            line = json.loads(text)
            if line["step"] > 0 and line["by"] != "host":
                lines.append((path.parent.name, line))
    return lines


def registered(job: Any) -> Any:
    """What a registration is: every section's record and the cutting angles."""
    state = json.loads(Path(job.folder, "state.json").read_text(encoding="utf-8"))
    return {"sections": state["slices"], "angles": state["cutting_angles_deg"]}


def write_numbers(job: Any) -> set[int]:
    """The numbers of the writes that left a history line."""
    return {line["step"] for _, line in written_lines(job)}


def write_sections(folder: Path) -> None:
    """Three grey sections of the Allen slab, each cut at its own plane
    (``POSITIONS``), under a smooth known field."""
    atlas = AllenSlab()
    folder.mkdir(parents=True)
    for seed, (name, position_mm) in enumerate(POSITIONS.items()):
        drawn, _ = render_section(atlas, SMOOTH_FIELD(), seed=seed, plane=plane_of(position_mm))
        plane = cv2.GaussianBlur(np.asarray(drawn)[..., 0], (0, 0), 1.2)
        size = (
            round(plane.shape[1] * SECTION_SHRINK),
            round(plane.shape[0] * SECTION_SHRINK),
        )
        small = cv2.resize(plane, size, interpolation=cv2.INTER_AREA)
        Image.fromarray(np.stack([small] * 3, axis=-1)).save(folder / name)


@contextmanager
def jobs_on(atlas: Any, home: Path | str) -> Iterator[None]:
    """Every job opened inside opens *atlas* for its atlas name, with *home* as the
    user's home folder, so no test reads the user's own atlases or settings."""
    import langslice.verbs.jobs as jobs

    make_context = jobs.context

    def context_on_held_atlas(*args: Any, **more: Any) -> Any:
        more["atlas_loader"] = lambda _name: atlas
        return make_context(*args, **more)

    with (
        mock.patch.object(jobs, "context", context_on_held_atlas),
        mock.patch.dict("os.environ", {"HOME": str(home), "USERPROFILE": str(home)}),
    ):
        yield


@contextmanager
def slab_job(stand_in: Any = None, **kwargs: Any) -> Iterator[Any]:
    """A job on three sections of the Allen slab in a folder of its own, on
    the slab or on *stand_in*, the atlas object the job's atlas name opens."""
    import langslice

    held = AllenSlab() if stand_in is None else stand_in
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        jobs_on(held, root),
    ):
        folder = Path(root) / "stack"
        write_sections(folder)
        kwargs.setdefault("tasks", ["position", "transform", "nonlinear"])
        kwargs.setdefault("pixel_size_um", PIXEL_SIZE_UM)
        with langslice.create_job(folder, preprocess="none", **kwargs) as job:
            yield job


def fit_affine(job: Any, names: Iterable[str], **options: Any) -> Any:
    """Fit the Elastix affine on the stain-fit preparation to the sections
    *names* and write every fit, as a script does (``langslice.register``,
    then ``job.write``); every row must have been written."""
    from tests.registration_calls import elastix

    written = job.write(elastix([job.section(name) for name in names], **options))
    assert written.ok and all(row["status"] == "ok" for row in written.rows), written
    return written


def place_affine(job: Any, names: Iterable[str]) -> Any:
    """Write the sections *names* their true in-plane transform
    (:data:`TRUE_PLACEMENT`) as a script writes a fit, for a test that needs a
    written transform and not the fit that finds it."""
    written = job.write([job.section(name).transform_from(TRUE_PLACEMENT) for name in names])
    assert written.ok and all(row["status"] == "ok" for row in written.rows), written
    return written
