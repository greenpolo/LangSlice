"""Three synthetic sections with known positions: the job the library tests open."""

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

from tests.deformable_synthetic import SMOOTH_FIELD, SyntheticAtlas, plane_of, render_section

SECTION_SHRINK = 0.8
PIXEL_SIZE_UM = 25.0 / SECTION_SHRINK
POSITIONS = {"s0.png": 0.1, "s1.png": 0.15, "s2.png": 0.2}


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


def write_numbers(job: Any) -> set[int]:
    """The numbers of the writes that left a history line."""
    return {line["step"] for _, line in written_lines(job)}


def write_sections(folder: Path) -> None:
    """Three grey sections of the synthetic atlas, each cut at its own plane
    (``POSITIONS``), under a smooth known field."""
    atlas = SyntheticAtlas()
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
def synthetic_job(stand_in: Any = None, **kwargs: Any) -> Iterator[Any]:
    """A job on three synthetic sections in a folder of its own, on the
    synthetic atlas or on *stand_in*, the atlas object the job's atlas name
    opens."""
    import langslice
    import langslice.toolbox.jobs as jobs

    held = SyntheticAtlas() if stand_in is None else stand_in
    make_context = jobs.context

    def context_on_held_atlas(*args: object, **more: object) -> object:
        more["atlas_loader"] = lambda _name: held
        return make_context(*args, **more)

    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        mock.patch.object(jobs, "context", context_on_held_atlas),
        mock.patch.dict("os.environ", {"HOME": root, "USERPROFILE": root}),
    ):
        folder = Path(root) / "stack"
        write_sections(folder)
        kwargs.setdefault("tasks", ["position", "transform", "nonlinear"])
        with langslice.create_job(
            folder, pixel_size_um=PIXEL_SIZE_UM, preprocess="none", **kwargs
        ) as job:
            yield job


def synthetic_atlas(_name: str) -> SyntheticAtlas:
    """The synthetic atlas for any atlas name: the loader a kernel's child process
    imports by reference (``tests.synthetic_job:synthetic_atlas``)."""
    return SyntheticAtlas()


def fit_affine(job: Any, names: Iterable[str], **options: Any) -> Any:
    """Fit the Elastix affine on the stain-fit preparation to the sections
    *names* and write every fit, as a script does (``langslice.register``,
    then ``job.write``); every row must have been written."""
    from tests.registration_calls import elastix

    written = job.write(elastix([job.section(name) for name in names], **options))
    assert written.ok and all(row["status"] == "ok" for row in written.rows), written
    return written
