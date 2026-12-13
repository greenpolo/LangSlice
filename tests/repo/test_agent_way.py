"""One registering agent: the MCP tools and a shell, launched the same way for
every job and told the machine it runs on; a format-3 job names the engines by
their private packages."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.cli.job.parsers import Refusal
from langslice.job.folder.layout import settings_3_to_4
from langslice.runtime import machine
from langslice.runtime.machine import machine_words

CONNECTORS = Path(__file__).resolve().parents[2] / "connectors"


def test_every_connector_has_one_registering_agent() -> None:
    for agents in CONNECTORS.glob("*/agents"):
        names = sorted(path.stem for path in agents.iterdir())
        assert names == ["register"], agents
    for skill in CONNECTORS.glob("*/skills/register-brain/SKILL.md"):
        text = skill.read_text(encoding="utf-8")
        launching = text.split("## 3.")[1].split("\n## ")[0]
        assert "Launch exactly one registration subagent" in launching
        assert "`register` subagent" in launching or "`langslice:register` subagent" in launching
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
    from tests.deformable_synthetic import SyntheticAtlas
    from tests.synthetic_job import synthetic_job

    with synthetic_job() as job:
        made = launch(str(job.folder), [], atlas_loader=lambda _name: SyntheticAtlas())
        assert made.ok and made.result["role"] == "register"
        prompt = made.result["prompt"]
        assert "start_job" in prompt
        assert str(job.folder) in prompt or Path(job.folder).name in prompt
        assert machine_words() in prompt
        with pytest.raises(Refusal):
            launch(str(job.folder), ["--role", "register"])


def test_a_format_3_job_names_the_engines_by_their_private_packages() -> None:
    old = "langslice.engines.deepslice.plugin:tools"
    new = "langslice.engines._deepslice.plugin:tools"
    held = settings_3_to_4({"plugins": [old, "mine:tools"], "plugin_config": {old: {"a": 1}}})
    assert held["plugins"] == [new, "mine:tools"] and held["plugin_config"] == {new: {"a": 1}}
