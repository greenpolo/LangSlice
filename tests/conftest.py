"""Keep the tests off the user's own caches, recent lists and machine queues (switched off before
LangSlice is imported), and make the Allen slab job folder they open (``images``).

Property tests draw the same examples every run; ``LANGSLICE_HYPOTHESIS=explore`` draws new ones.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import settings

os.environ.setdefault("LANGSLICE_ATLAS_CACHE", "off")
os.environ.setdefault("LANGSLICE_RECENT_JOBS", "off")
os.environ.setdefault("LANGSLICE_RECENT_PROJECTS", "off")
os.environ.setdefault("LANGSLICE_WINDOW", "off")
os.environ.setdefault("LANGSLICE_CLAUDE_TRANSCRIPTS", "off")
os.environ.setdefault("LANGSLICE_CODEX_SESSIONS", "off")
os.environ.setdefault("LANGSLICE_SERVICE", "off")
os.environ.setdefault("LANGSLICE_COMPILE", "off")
os.environ.setdefault("LANGSLICE_ESTIMATES", "off")
_MACHINE_FILES = Path(tempfile.mkdtemp(prefix="langslice-test-machine-"))
atexit.register(shutil.rmtree, _MACHINE_FILES, ignore_errors=True)
os.environ.setdefault("LANGSLICE_SLOTS_FOLDER", str(_MACHINE_FILES / "slots"))

settings.register_profile("repeatable", derandomize=True, deadline=None)
settings.register_profile("explore", deadline=None)
settings.load_profile(os.environ.get("LANGSLICE_HYPOTHESIS", "repeatable"))


@pytest.fixture
def images(tmp_path: Path) -> Iterator[Path]:
    """Three sections of the Allen slab in a folder, opened on the slab."""
    from tests.allen_slab import AllenSlab
    from tests.slab_job import jobs_on, write_sections

    folder = tmp_path / "stack"
    write_sections(folder)
    with jobs_on(AllenSlab(), tmp_path / "home"):
        yield folder
