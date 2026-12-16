"""Each registering agent a launch starts works with its own copy of LangSlice's library."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import langslice.runtime
from langslice.cli.job import environment
from langslice.cli.job.calls import launch
from langslice.cli.job.launch import launch_prompt
from langslice.job import library_copy
from langslice.job.folder.layout import JobLayout
from tests.allen_slab import AllenSlab
from tests.slab_job import slab_job

RELEASE = Path(langslice.runtime.__file__).resolve().parent.parent
PROBE = (
    "import json, os, langslice, langslice.engines, langslice.runtime; "
    "print(json.dumps({'engines': langslice.engines.__file__, "
    "'runtime': langslice.runtime.__file__, "
    "'library': os.environ.get('LANGSLICE_LIBRARY'), "
    "'edited': hasattr(langslice.engines, 'EDITED_BY_AGENT')}))"
)


def slab(_name: str) -> AllenSlab:
    return AllenSlab()


def launch_agent(job_folder: str, own: Path) -> str:
    """Launch the agent whose own folder is *own* on the brain in *job_folder*, as a project's
    launch does."""
    library = library_copy.make_copy(own)
    return launch_prompt([job_folder], JobLayout(own), atlas_loader=slab, library=library)


def probe(own: Path) -> dict[str, Any]:
    """What the agent's own Python in *own* imports, run as the agent runs it (no PYTHONPATH)."""
    python = environment.python_of(own / "env")
    clean = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run(
        [str(python), "-c", PROBE],
        capture_output=True,
        text=True,
        env=clean,
        cwd=own,
        stdin=subprocess.DEVNULL,
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_launch_makes_the_agents_copy_of_the_library_and_names_it() -> None:
    with slab_job() as job:
        made = launch(str(job.folder), [], atlas_loader=slab)
        assert made.ok
        copy = Path(made.result["library"])
        assert copy == Path(job.folder) / "library" / "langslice"
        held = sorted(path.name for path in copy.iterdir() if path.is_dir())
        assert held == ["core", "engines", "job", "verbs"]
        assert (copy / "__main__.py").read_bytes() == (RELEASE / "__main__.py").read_bytes()
        assert (copy / "core" / "atlas").is_dir()
        release_init = (RELEASE / "__init__.py").read_text(encoding="utf-8").rstrip("\n")
        init = (copy / "__init__.py").read_text(encoding="utf-8")
        assert init.startswith(release_init)
        assert init.rstrip("\n").endswith(f"__path__.append({str(RELEASE)!r})")
        assert f"- The library in `{copy}` was built" in made.result["prompt"]


def test_the_agents_python_imports_its_copy_then_the_release() -> None:
    with slab_job() as job:
        assert launch(str(job.folder), [], atlas_loader=slab).ok
        own = Path(job.folder)
        found = probe(own)
        copy = (own / "library").resolve()
        assert Path(found["engines"]).resolve().is_relative_to(copy / "langslice" / "engines")
        assert Path(found["runtime"]).resolve().is_relative_to(RELEASE / "runtime")
        assert Path(found["library"]) == copy


def test_an_edit_in_one_agents_copy_reaches_no_other_and_a_relaunch_restores_the_release(
    tmp_path: Path,
) -> None:
    with slab_job() as job:
        first, second = tmp_path / "agents" / "a", tmp_path / "agents" / "b"
        for own in (first, second):
            launch_agent(job.folder, own)
        edited = library_copy.package_folder(first) / "engines" / "__init__.py"
        released = (RELEASE / "engines" / "__init__.py").read_text(encoding="utf-8")
        edited.write_text(f"{released}\nEDITED_BY_AGENT = True\n", encoding="utf-8")
        stray = library_copy.package_folder(first) / "core" / "agent_scratch.py"
        stray.write_text("VALUE = 1\n", encoding="utf-8")
        assert probe(first)["edited"]
        assert not probe(second)["edited"]
        assert library_copy.copy_hash(library_copy.library_folder(first)) != (
            library_copy.copy_hash(library_copy.library_folder(second))
        )

        launch_agent(job.folder, first)
        assert edited.read_text(encoding="utf-8") == released
        assert not stray.exists()
        assert not probe(first)["edited"]


def test_a_jobs_provenance_records_its_agents_copy_hash() -> None:
    with slab_job() as job:
        assert launch(str(job.folder), [], atlas_loader=slab).ok
        job.export("registration")
        held = json.loads(Path(job.folder, "registration.json").read_text(encoding="utf-8"))
        parent = library_copy.library_folder(job.folder)
        assert held["source"]["library_copy_hash"] == library_copy.copy_hash(parent)
        assert Path(held["source"]["library_copy"]) == (parent / "langslice").resolve()
