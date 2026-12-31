"""A job's section renders are kept as files, so a script that starts in a
new process reads them instead of decoding every section image again, and a
changed image file is drawn again."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np

from langslice.core.sections.renders import render_slice
from langslice.core.workspace import KEPT_FILES, Workspace
from langslice.verbs.handle import opened_behind
from tests.slab_job import slab_job


def test_a_new_workspace_reads_the_kept_render_and_a_changed_image_is_drawn_again() -> None:
    with slab_job() as job:
        inner = opened_behind(job).job
        workspace = inner.workspace
        record = inner.state.slices[0]
        first = np.asarray(render_slice(workspace, record))
        kept = sorted((Path(job.folder) / KEPT_FILES.folder).glob("*.png"))
        assert kept
        workspace.render_cache.clear()
        workspace.render_scale.clear()
        workspace.channel_cache.clear()
        workspace.image_cache.clear()
        with mock.patch.object(Workspace, "section_channels", side_effect=AssertionError):
            again = np.asarray(render_slice(workspace, record))
        assert np.array_equal(first, again)
        image = Path(workspace.image_path(record.id))
        held = image.stat()
        os.utime(image, ns=(held.st_atime_ns, held.st_mtime_ns + 10**9))
        workspace.render_cache.clear()
        render_slice(workspace, record)
        assert len(list((Path(job.folder) / KEPT_FILES.folder).glob("*.png"))) > len(kept)
