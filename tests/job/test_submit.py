"""Submit ends the run: what only a running engine call reads goes, the agent's own files stay."""

from __future__ import annotations

from pathlib import Path

import langslice
from langslice.job.folder.opening import read_spec
from langslice.job.submit import submit
from langslice.verbs.jobs import create
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM


def test_submit_removes_the_candidates_engine_calls_kept_and_leaves_scratch(images: Path) -> None:
    with langslice.create_job(
        images,
        pixel_size_um=PIXEL_SIZE_UM,
        preprocess="none",
        tasks=["position", "transform"],
        atlas_loader=lambda _name: AllenSlab(),
    ) as made:
        folder = Path(made.folder)
    job = create(read_spec(folder), folder=folder, atlas_loader=lambda _name: AllenSlab()).job
    try:
        kept = job.layout.partial_dir / "FireantsSyNRegistration-20261216-141048" / "00000.pkl"
        kept.parent.mkdir(parents=True)
        kept.write_bytes(b"x" * 1000)
        note = job.layout.scratch_dir / "notes.md"
        note.write_text("the third section is torn", encoding="utf-8")
        submit(job, summary="done")
        assert job.layout.logs_dir.is_dir() and not job.layout.partial_dir.exists()
        assert note.read_text(encoding="utf-8") == "the third section is torn"
    finally:
        job.close()
