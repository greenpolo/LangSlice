"""Three sections cut from the Allen slab at known positions: the job the library tests open."""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Iterable, Iterator, Sequence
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


def state_json(folder: str | Path) -> dict[str, Any]:
    """The job folder's state as its files hold it, in one stack's JSON form."""
    from langslice.job.stack_files import stored_stack

    state = stored_stack(Path(folder))
    assert state is not None, f"no state in {folder}"
    return json.loads(json.dumps(state.to_json()))


def registered(job: Any) -> Any:
    """What a registration is: every section's record, its cutting angles among them."""
    return {"sections": state_json(job.folder)["slices"]}


@contextmanager
def counted_saves() -> Iterator[list[str]]:
    """Every save of a job's state made inside the block, by any job: one entry (the job
    folder) per save."""
    from langslice.job.stack_files import StackFiles

    save = StackFiles.save
    saves: list[str] = []

    def counted(files: StackFiles, state: Any) -> int:
        saves.append(str(files.layout.folder))
        return save(files, state)

    with mock.patch.object(StackFiles, "save", counted):
        yield saves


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


def opened_again(job: Any) -> Any:
    """*job*'s folder opened again read-only, as it stands on disk: the job and its context, for
    a test of what the job holds inside."""
    from langslice.verbs.jobs import open_folder

    return open_folder(job.folder, persist=False)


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
        with langslice.create_job(folder, **kwargs) as job:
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


def moved_placement(
    section: Any,
    *,
    shift_mm: Sequence[float] = (0.0, 0.0),
    rotate_deg: float = 0.0,
    scale: float | Sequence[float] = 1.0,
    shear: float = 0.0,
) -> np.ndarray:
    """*section*'s linear placement moved in its fixed image by *shift_mm* right and down,
    *rotate_deg*, *scale* and *shear* about the image centre: the matrix ``transform_from``
    takes."""
    sx, sy = (scale, scale) if isinstance(scale, (int, float)) else scale
    cos, sin = math.cos(math.radians(rotate_deg)), math.sin(math.radians(rotate_deg))
    linear = np.array(
        [[cos * sx, sin * sy + cos * shear * sx], [-sin * sx, cos * sy - sin * shear * sx]]
    )
    centre = np.asarray(section.fixed_size, dtype=np.float64) / 2
    step = np.eye(3)
    step[:2, :2] = linear
    step[:2, 2] = centre - linear @ centre + np.asarray(shift_mm) * 1000 / section.spacing_um
    placement = np.vstack([np.asarray(section.fixed_to_moving, dtype=np.float64)[:2], [0, 0, 1]])
    return placement @ step
