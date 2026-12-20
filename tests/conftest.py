"""Keep the test jobs off the user's own LangSlice settings, caches and machine
queues (the CPU queue's slots and the cache sharers live in a folder of the
run, deleted when it ends), and make the job on the Allen slab they open
(``images``).

The settings are switched off before any test imports LangSlice, so the
fixture imports LangSlice inside its body.

The property tests (``tests/properties``) draw the same examples on every run,
so a failure is a change in the code and never the luck of the draw;
``LANGSLICE_HYPOTHESIS=explore`` draws new ones.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

import pytest
from hypothesis import settings

os.environ.setdefault("LANGSLICE_ATLAS_CACHE", "off")
os.environ.setdefault("LANGSLICE_RECENT_JOBS", "off")
os.environ.setdefault("LANGSLICE_RECENT_PROJECTS", "off")
os.environ.setdefault("LANGSLICE_WINDOW", "off")
os.environ.setdefault("LANGSLICE_SETTINGS", "off")
os.environ.setdefault("LANGSLICE_CLAUDE_TRANSCRIPTS", "off")
os.environ.setdefault("LANGSLICE_CODEX_SESSIONS", "off")
os.environ.setdefault("LANGSLICE_SERVICE", "off")
os.environ.setdefault("LANGSLICE_MONITOR", "off")
os.environ.setdefault("LANGSLICE_COMPILE", "off")
os.environ.setdefault("LANGSLICE_ESTIMATES", "off")
_MACHINE_FILES = Path(tempfile.mkdtemp(prefix="langslice-test-machine-"))
atexit.register(shutil.rmtree, _MACHINE_FILES, ignore_errors=True)
os.environ.setdefault("LANGSLICE_SLOTS_FOLDER", str(_MACHINE_FILES / "slots"))
os.environ.setdefault("LANGSLICE_SHARERS_FOLDER", str(_MACHINE_FILES / "sharers"))

settings.register_profile("repeatable", derandomize=True, deadline=None)
settings.register_profile("explore", deadline=None)
settings.load_profile(os.environ.get("LANGSLICE_HYPOTHESIS", "repeatable"))


@pytest.fixture
def images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Three sections of the Allen slab in a folder, opened on the slab."""
    import langslice.verbs.jobs as jobs
    from tests.allen_slab import AllenSlab
    from tests.slab_job import write_sections

    atlas = AllenSlab()
    make_context = jobs.context

    def context_on_slab(*args: object, **kwargs: object) -> object:
        kwargs["atlas_loader"] = lambda _name: atlas
        return make_context(*args, **kwargs)

    monkeypatch.setattr(jobs, "context", context_on_slab)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    folder = tmp_path / "stack"
    write_sections(folder)
    return folder
