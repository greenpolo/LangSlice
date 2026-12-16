"""One registering agent: the MCP tools and a shell, launched the same way for
every job and told the machine it runs on."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.cli.job.parsers import Refusal
from langslice.runtime import machine
from langslice.runtime.machine import machine_words

CONNECTORS = Path(__file__).resolve().parents[2] / "connectors"
PAST_RUN_LESSONS = (
    "a wrong cutting angle hid behind the structure that fitted",
    "half a millimetre or more off the anatomy on several brains",
    "5 key sections left the middle 0.6 mm off",
    "hardest-to-read sections are where past lines went wrong",
    "scores barely differed across several degrees",
    "fixed the orientations a search over every orientation had half wrong",
    "an affine shrinks the atlas onto what is left",
    "a coarse mark (a whole region on one side) did as well as the lost subregions",
    "small losses (a frayed edge, a nick) moved no fit",
    "marking a region that is mostly there made the fit worse",
    "10 to 20 pairs with anchors moved flaps",
    "placed a stack to 32 µm that way",
    "about half a minute",
    "in 8 of 12 past runs took half an hour or more",
    "left a lost olfactory bulb out of its depth search placed its sections to 32 µm",
)
"""Each evidence clause from past runs, which the launch prompt says exactly once."""


def test_every_connector_has_one_registering_agent() -> None:
    for agents in CONNECTORS.glob("*/agents"):
        names = sorted(path.stem for path in agents.iterdir())
        assert names == ["register"], agents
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
        assert f"{job.folder}/LIBRARY.md` documents every class and function" in prompt
        assert "when you need it" in prompt and "background mode" in prompt
        assert "langslice.gpu_turn" in prompt and "Read depths by eye" in prompt
        for lesson in PAST_RUN_LESSONS:
            assert prompt.count(lesson) == 1, lesson
        found = [match for pattern in FOLDER_PATTERNS if (match := pattern.search(prompt))]
        assert found, "the transcript hook finds no job folder in the launch prompt"
        with pytest.raises(Refusal):
            launch(str(job.folder), ["--role", "register"])
