"""``langslice job FOLDER launch``: the registering agent's prompt, and the agent's own copy of
LangSlice's library, which its Python imports before the release."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

import langslice.runtime
from langslice.cli.job.calls import launch
from langslice.cli.job.envelope import RefusalError
from langslice.cli.job.environment import python_of
from langslice.cli.transcripts import FOLDER_PATTERNS
from langslice.runtime.machine import machine_words
from langslice.verbs.events import MCP_TOOLS
from tests.allen_slab import allen_slab
from tests.slab_job import slab_job

RELEASE = Path(langslice.runtime.__file__).resolve().parent.parent
PROBE = (
    "import json, os, langslice.engines, langslice.runtime; "
    "print(json.dumps({'engines': langslice.engines.__file__, "
    "'runtime': langslice.runtime.__file__, 'library': os.environ.get('LANGSLICE_LIBRARY'), "
    "'edited': hasattr(langslice.engines, 'EDITED_BY_AGENT')}))"
)


def launched(folder: Path) -> dict[str, str]:
    made = launch(str(folder), [], atlas_loader=allen_slab)
    assert made.ok and made.result["role"] == "register", made
    return made.result


def probe(own: Path) -> dict[str, str | bool | None]:
    """What the agent's own Python in *own* imports, run as the agent runs it (no PYTHONPATH)."""
    done = subprocess.run(
        [str(python_of(own / "env")), "-c", PROBE],
        capture_output=True,
        text=True,
        env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
        cwd=own,
        stdin=subprocess.DEVNULL,
        check=True,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_a_launch_gives_the_agent_its_prompt_and_its_own_copy_of_the_library() -> None:
    with slab_job() as job:
        folder = Path(job.folder)
        made = launched(folder)
        prompt = made["prompt"]
        assert str(folder) in prompt and machine_words() in prompt
        assert all(tool in prompt for tool in MCP_TOOLS)
        assert str(folder / "AGENTS.md") in prompt
        assert any(pattern.search(prompt) for pattern in FOLDER_PATTERNS)
        copy = Path(made["library"])
        assert copy == folder / "library" / "langslice" and f"`{copy}`" in prompt
        with pytest.raises(RefusalError):
            launch(str(folder), ["--role", "register"])


def test_an_edit_in_one_agents_copy_reaches_no_other_and_a_relaunch_restores_the_release() -> None:
    with slab_job() as first_job, slab_job() as second_job:
        first, second = Path(first_job.folder), Path(second_job.folder)
        copy = Path(launched(first)["library"])
        launched(second)
        released = (RELEASE / "engines" / "__init__.py").read_text(encoding="utf-8")
        edited = copy / "engines" / "__init__.py"
        edited.write_text(f"{released}\nEDITED_BY_AGENT = True\n", encoding="utf-8")
        stray = copy / "core" / "agent_scratch.py"
        stray.write_text("VALUE = 1\n", encoding="utf-8")
        found = probe(first)
        assert found["edited"] and Path(str(found["library"])) == copy.parent.resolve()
        assert Path(str(found["engines"])).resolve().is_relative_to(copy.resolve() / "engines")
        assert Path(str(found["runtime"])).resolve().is_relative_to(RELEASE / "runtime")
        assert not probe(second)["edited"]
        launched(first)
        assert edited.read_text(encoding="utf-8") == released and not stray.exists()
        assert not probe(first)["edited"]
