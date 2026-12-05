"""How the registration agent works: scripts of its own by default, the tools alone when
the person asks, and the machine a scripting agent is told it runs on."""

from __future__ import annotations

from pathlib import Path

from langslice.core.hardware import machine_words
from langslice.hosts.gui.forms import generator, message

CONNECTORS = Path(__file__).resolve().parents[1] / "connectors"


def _form(**fields: object) -> message.Form:
    return message.Form.model_validate({"folder": "/data/brain", **fields})


def test_scripting_is_the_form_default_and_the_message_says_so() -> None:
    form = _form()
    assert form.agent == "scripting"
    assert generator.payload()["agent_ways"][0]["name"] == "scripting"
    made = message.evaluate(form)
    assert not made.problems
    assert "write and run its own scripts" in made.text


def test_the_tools_only_choice_reaches_the_message() -> None:
    made = message.evaluate(_form(agent="tools"))
    assert "with no scripts of its own" in made.text
    assert "write and run its own scripts" not in made.text


def test_an_unknown_way_of_working_stops_the_message() -> None:
    made = message.evaluate(_form(agent="telepathy"))
    assert made.text == ""
    assert "Choose how the registration agent works." in made.problems


def test_every_register_brain_skill_launches_the_scripting_agent_by_default() -> None:
    for skill in CONNECTORS.glob("*/skills/register-brain/SKILL.md"):
        rows = [
            line
            for line in skill.read_text(encoding="utf-8").splitlines()
            if line.startswith("| `")
        ]
        default = [line for line in rows if line.rstrip().endswith("| default |")]
        assert len(default) == 1, skill
        assert "scripting" in default[0], skill


def test_the_machine_is_named_with_its_cores_and_its_gpu_or_its_lack() -> None:
    words = machine_words()
    assert "CPU cores" in words
    assert "GPU" in words
