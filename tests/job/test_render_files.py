"""A job's section renders are kept as files, so a script that starts in a
new process reads them instead of decoding every section image again, and a
changed image file is drawn again."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np

from langslice.core.workspace import KEPT_FILES, Workspace
from langslice.verbs.handle import opened_behind
from tests.synthetic_job import synthetic_job


def test_a_new_workspace_reads_the_kept_render_and_a_changed_image_is_drawn_again() -> None:
    with synthetic_job() as job:
        section = job.sections[0]
        first = section.raster(um_per_px=50.0)
        kept = sorted((Path(job.folder) / KEPT_FILES.folder).glob("*.png"))
        assert kept
        workspace = opened_behind(job).job.workspace
        workspace.render_cache.clear()
        workspace.render_scale.clear()
        workspace.source_cache.clear()
        with mock.patch.object(Workspace, "working_source", side_effect=AssertionError):
            again = job.sections[0].raster(um_per_px=50.0)
        assert np.array_equal(first.array, again.array)
        assert np.allclose(first.to_fit, again.to_fit)
        image = Path(workspace.image_path(section.id))
        held = image.stat()
        os.utime(image, ns=(held.st_atime_ns, held.st_mtime_ns + 10**9))
        workspace.render_cache.clear()
        workspace.source_cache.clear()
        job.sections[0].raster(um_per_px=50.0)
        assert len(list((Path(job.folder) / KEPT_FILES.folder).glob("*.png"))) > len(kept)
