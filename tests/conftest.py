"""Keep the test jobs off the user's own LangSlice settings, caches and machine
queues (the CPU queue's slots and the cache sharers live in a folder of the
run), and
make the synthetic job they open (``images``).

The settings are switched off before any test imports LangSlice, so the
fixture imports LangSlice inside its body.

The property tests (``tests/properties``) draw the same examples on every run,
so a failure is a change in the code and never the luck of the draw;
``LANGSLICE_HYPOTHESIS=explore`` draws new ones.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest
from hypothesis import settings

os.environ.setdefault("LANGSLICE_ATLAS_CACHE", "off")
os.environ.setdefault("LANGSLICE_RECENT_JOBS", "off")
os.environ.setdefault("LANGSLICE_RECENT_PROJECTS", "off")
os.environ.setdefault("LANGSLICE_SETTINGS", "off")
os.environ.setdefault("LANGSLICE_CLAUDE_TRANSCRIPTS", "off")
os.environ.setdefault("LANGSLICE_SERVICE", "off")
os.environ.setdefault("LANGSLICE_MONITOR", "off")
os.environ.setdefault("LANGSLICE_COMPILE", "off")
os.environ["LANGSLICE_DETACH"] = "0"
_MACHINE_FILES = Path(tempfile.mkdtemp(prefix="langslice-test-machine-"))
os.environ.setdefault("LANGSLICE_SLOTS_FOLDER", str(_MACHINE_FILES / "slots"))
os.environ.setdefault("LANGSLICE_SHARERS_FOLDER", str(_MACHINE_FILES / "sharers"))

settings.register_profile("repeatable", derandomize=True, deadline=None)
settings.register_profile("explore", deadline=None)
settings.load_profile(os.environ.get("LANGSLICE_HYPOTHESIS", "repeatable"))


@pytest.fixture
def images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Three synthetic sections in a folder, opened on the synthetic atlas."""
    import langslice.toolbox.jobs as jobs
    from tests.deformable_synthetic import SyntheticAtlas
    from tests.synthetic_job import write_sections

    atlas = SyntheticAtlas()
    make_context = jobs.context

    def context_on_synthetic_atlas(*args: object, **kwargs: object) -> object:
        kwargs["atlas_loader"] = lambda _name: atlas
        return make_context(*args, **kwargs)

    monkeypatch.setattr(jobs, "context", context_on_synthetic_atlas)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    folder = tmp_path / "stack"
    write_sections(folder)
    return folder
