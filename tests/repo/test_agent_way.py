"""One registering agent: the MCP tools and a shell, launched the same way for
every job and told the machine it runs on; a format-3 job names the engines by
their private packages."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.cli.job.parsers import Refusal
from langslice.job.folder.layout import settings_3_to_4
from langslice.runtime.machine import machine_words

CONNECTORS = Path(__file__).resolve().parents[2] / "connectors"


def test_every_connector_has_one_registering_agent() -> None:
    for agents in CONNECTORS.glob("*/agents"):
        names = sorted(path.stem for path in agents.iterdir())
        assert names == ["register"], agents


def test_the_machine_is_named_with_its_cores_and_its_gpu_or_its_lack() -> None:
    words = machine_words()
    assert "CPU cores" in words
    assert "GPU" in words


def test_launch_gives_the_one_agent_its_prompt() -> None:
    from langslice.cli.job.calls import launch
    from tests.deformable_synthetic import SyntheticAtlas
    from tests.synthetic_job import synthetic_job

    with synthetic_job() as job:
        made = launch(str(job.folder), [], atlas_loader=lambda _name: SyntheticAtlas())
        assert made.ok and made.result["role"] == "register"
        assert "start_job" in made.result["prompt"]
        with pytest.raises(Refusal):
            launch(str(job.folder), ["--role", "register"])


def test_a_format_3_job_names_the_engines_by_their_private_packages() -> None:
    old = "langslice.engines.deepslice.plugin:tools"
    new = "langslice.engines._deepslice.plugin:tools"
    held = settings_3_to_4({"plugins": [old, "mine:tools"], "plugin_config": {old: {"a": 1}}})
    assert held["plugins"] == [new, "mine:tools"] and held["plugin_config"] == {new: {"a": 1}}
