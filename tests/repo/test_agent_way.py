"""One registering agent: the MCP tools and a shell, launched the same way for
every job and told the machine it runs on. Beside it, only the fresh-eyes reviewer, which
registers nothing."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.cli.job.parsers import Refusal
from langslice.runtime import machine
from langslice.runtime.machine import machine_words

CONNECTORS = Path(__file__).resolve().parents[2] / "connectors"
PAST_RUN_LESSONS = (
    "In our experience the ends and the hardest-to-read sections are where a line goes wrong",
    "a 3-degree tilt changed a search's score an eighth as much as on two-photon",
    "places only sections imaged like that image",
    "compare its pictures with the start's before you write it",
    "comparing with neighbours is more reliable than a search over every orientation",
    "an affine shrinks the atlas onto what is left",
    "Generally a coarse mark (a whole region on one side) does as well as the lost subregions",
    "small losses (a frayed edge, a nick) move no fit",
    "marking a region that is mostly there makes the fit worse",
    "often where whole-section warps, B-splines included, cannot",
    "half an hour or more",
    "Zoom in on those structures and align them",
    "Rohlfing 2012",
    "Registration matches images, so the atlas a fit compares should look like the section",
    "leave them out only through `moving_mask=~AtlasMask.damage(section)`",
    "joined back with `section.pieces_deformation`",
    "take many times longer without a GPU",
)
"""Each practice the launch prompt says exactly once, as a principle rather than a run anecdote."""


def test_every_connector_has_one_registering_agent() -> None:
    for agents in CONNECTORS.glob("*/agents"):
        names = sorted(path.stem for path in agents.iterdir())
        assert names == ["register", "review"], agents
    for skill in CONNECTORS.glob("*/skills/register-brain/SKILL.md"):
        text = skill.read_text(encoding="utf-8")
        launching = text.split("## 2. Launch the agents")[1].split("\n## ")[0]
        assert "per agent" in launching
        assert "`register`" in launching or "`langslice:register`" in launching
        assert "scripting" not in launching


def test_the_machine_is_named_with_its_cores_memory_and_its_gpu_or_its_lack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(machine, "cpu_cores", lambda: 16)
    monkeypatch.setattr(machine, "memory_gib", lambda: 63.6)
    monkeypatch.setattr(machine, "first_gpu", lambda: ("RTX Test", 23.6))
    assert machine_words() == "16 CPU cores, 64 GB of memory and one GPU, the RTX Test, with 24 GB"
    monkeypatch.setattr(machine, "first_gpu", lambda: (None, 0.0))
    assert machine_words().endswith("no GPU that PyTorch can use, so GPU code runs on the CPU")
    monkeypatch.setattr(machine, "memory_gib", lambda: None)
    assert machine_words().startswith("16 CPU cores and no GPU")


def test_launch_gives_the_one_agent_its_prompt() -> None:
    from langslice.cli.job.calls import launch
    from langslice.cli.transcripts import FOLDER_PATTERNS
    from tests.allen_slab import AllenSlab
    from tests.slab_job import slab_job

    with slab_job() as job:
        made = launch(str(job.folder), [], atlas_loader=lambda _name: AllenSlab())
        assert made.ok and made.result["role"] == "register"
        prompt = made.result["prompt"]
        assert "start_job" in prompt
        assert str(job.folder) in prompt or Path(job.folder).name in prompt
        assert machine_words() in prompt
        assert "Your MCP tools are start_job, show_stack, look, zoom" in prompt
        assert "`job.TOOL(...)`" in prompt
        assert f"{Path(job.folder) / 'LIBRARY.md'}` documents every class and function" in prompt
        assert "help(name)" in prompt and "background mode" in prompt
        assert "langslice.gpu_turn" in prompt and "Read depths by eye" in prompt
        for lesson in PAST_RUN_LESSONS:
            assert prompt.count(lesson) == 1, lesson
        found = [match for pattern in FOLDER_PATTERNS if (match := pattern.search(prompt))]
        assert found, "the transcript hook finds no job folder in the launch prompt"
        with pytest.raises(Refusal):
            launch(str(job.folder), ["--role", "register"])
